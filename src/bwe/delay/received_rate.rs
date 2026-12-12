use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::rtp_::{Bitrate, TwccSendRecord, TwccSeq};

/// The packets measured: those sent in this span before the newest received one was sent.
const WINDOW: Duration = Duration::from_millis(50);
/// The window's newest part, which must also show the queue, and whose rate is used.
const NEWEST: Duration = Duration::from_millis(25);
/// The window and its newest part each need this many packets...
const MIN_PACKETS: usize = 5;
/// ...of which this many were received.
const MIN_RECEIVED: usize = 2;
/// The packets must have arrived at under this share of the rate they were sent at.
const MAX_RATIO: f64 = 0.4;

/// The rate at which the remote receives while a queue on the path is overflowing.
///
/// When a path's capacity steps down under the send rate, the packets that get through arrive at
/// the new capacity and the rest are dropped. The acknowledged bitrate averages over a window and
/// reads the old rate for a second or more, so a decrease taken from it stays over the path. This
/// measures the received rate over the last 50 ms of packets by send time, counting a lost packet
/// as sent and not received, and gives it only when the window and its newest 25 ms both arrived
/// at under 0.4 of the rate they were sent. Bounded jitter and a burst after a stall do not.
#[derive(Debug, Default)]
pub(crate) struct ReceivedRate {
    /// Reported packets in sequence order, which is send order.
    packets: VecDeque<Reported>,
    /// The rate the last report gave, if it showed the queue.
    rate: Option<Bitrate>,
}

#[derive(Debug, Clone, Copy)]
struct Reported {
    seq: TwccSeq,
    sent: Instant,
    bytes: usize,
    received: Option<Instant>,
}

impl ReceivedRate {
    /// Take one TWCC report's records, received and lost.
    pub fn update(&mut self, records: &[&TwccSendRecord]) {
        for r in records {
            self.record(Reported {
                seq: r.seq(),
                sent: r.local_send_time(),
                bytes: r.size(),
                received: r.remote_recv_time(),
            });
        }

        // The newest packet this report says was received.
        let newest = records
            .iter()
            .filter(|r| r.remote_recv_time().is_some())
            .max_by_key(|r| r.seq());
        let Some(newest) = newest else {
            // No window to measure. Prune all the same, or a path that drops everything would
            // add packets without end. The next report can give some of these packets as
            // received after all, so a window that ends up to `WINDOW` before the last is kept.
            if let Some(end) = self.packets.back().and_then(|p| p.sent.checked_sub(WINDOW)) {
                self.prune(end);
            }
            self.rate = None;
            return;
        };
        let (newest_seq, newest_sent) = (newest.seq(), newest.local_send_time());
        self.prune(newest_sent);

        let window = self
            .packets
            .iter()
            .filter(|p| p.seq <= newest_seq && p.sent + WINDOW > newest_sent);
        let newest_part = window.clone().filter(|p| p.sent + NEWEST > newest_sent);

        self.rate = match (measure(window), measure(newest_part)) {
            (Some(w), Some(n))
                if w.send_span >= NEWEST && w.ratio() < MAX_RATIO && n.ratio() < MAX_RATIO =>
            {
                Some(n.received_rate())
            }
            _ => None,
        };
    }

    /// The rate the last report gave, if it showed the queue.
    pub fn rate(&self) -> Option<Bitrate> {
        self.rate
    }

    /// Drop the packets older than a window that ends at a packet sent at `end`.
    fn prune(&mut self, end: Instant) {
        while self.packets.front().is_some_and(|p| p.sent + WINDOW < end) {
            self.packets.pop_front();
        }
    }

    fn record(&mut self, p: Reported) {
        match self.packets.back() {
            Some(last) if p.seq <= last.seq => {
                // Reported again, for example lost and then received.
                if let Ok(i) = self.packets.binary_search_by_key(&p.seq, |q| q.seq) {
                    self.packets[i] = p;
                }
            }
            _ => self.packets.push_back(p),
        }
    }
}

struct Measure {
    sent_bytes: usize,
    send_span: Duration,
    received_bytes: usize,
    receive_span: Duration,
}

impl Measure {
    fn sent_rate(&self) -> f64 {
        (self.sent_bytes * 8) as f64 / self.send_span.as_secs_f64()
    }

    fn received_rate(&self) -> Bitrate {
        ((self.received_bytes * 8) as f64 / self.receive_span.as_secs_f64()).into()
    }

    fn ratio(&self) -> f64 {
        self.received_rate().as_f64() / self.sent_rate()
    }
}

/// Each rate counts the bytes of every packet but the first, over the span from the first to the
/// last: the first packet opens the span.
fn measure<'a>(packets: impl Iterator<Item = &'a Reported>) -> Option<Measure> {
    let mut count = 0;
    let mut first_sent: Option<&Reported> = None;
    let mut last_sent = None;
    let mut sent_bytes = 0;
    let mut received = 0;
    let mut first_received: Option<(Instant, usize)> = None;
    let mut last_received = None;
    let mut received_bytes = 0;

    for p in packets {
        count += 1;
        if first_sent.is_none() {
            first_sent = Some(p);
        } else {
            sent_bytes += p.bytes;
        }
        last_sent = Some(p.sent);

        let Some(at) = p.received else {
            continue;
        };
        received += 1;
        received_bytes += p.bytes;
        // Packets can arrive out of send order: the earliest arrival opens the span.
        if first_received.is_none_or(|(t, _)| at < t) {
            first_received = Some((at, p.bytes));
        }
        if last_received.is_none_or(|t| at > t) {
            last_received = Some(at);
        }
    }

    if count < MIN_PACKETS || received < MIN_RECEIVED {
        return None;
    }
    let (first_received, opening_bytes) = first_received?;
    let send_span = last_sent?.checked_duration_since(first_sent?.sent)?;
    let receive_span = last_received?.checked_duration_since(first_received)?;
    if send_span.is_zero() || receive_span.is_zero() {
        return None;
    }
    Some(Measure {
        sent_bytes,
        send_span,
        received_bytes: received_bytes - opening_bytes,
        receive_span,
    })
}

#[cfg(test)]
mod test {
    use std::time::{Duration, Instant};

    use super::ReceivedRate;
    use crate::rtp_::{Bitrate, TwccPacketId, TwccSendRecord};

    const SIZE: usize = 1200;

    /// Packets sent `send_us` apart from `start`, the ones `lost` returns true for lost, the
    /// others received `recv_us` apart in send order.
    fn report(
        start: Instant,
        n: u64,
        send_us: u64,
        recv_us: u64,
        lost: impl Fn(u64) -> bool,
    ) -> Vec<TwccSendRecord> {
        let mut received = 0;
        (0..n)
            .map(|i| {
                let sent = start + Duration::from_micros(i * send_us);
                let at = (!lost(i)).then(|| {
                    received += 1;
                    start + Duration::from_millis(55) + Duration::from_micros(received * recv_us)
                });
                TwccSendRecord::test_new(TwccPacketId::new(i), sent, SIZE, sent, at)
            })
            .collect()
    }

    /// The rate one report gives, in whole kbps.
    fn rate_of(records: &[TwccSendRecord]) -> Option<u64> {
        let mut r = ReceivedRate::default();
        r.update(&records.iter().collect::<Vec<_>>());
        r.rate().map(kbps)
    }

    fn kbps(rate: Bitrate) -> u64 {
        (rate.as_f64() / 1000.0).round() as u64
    }

    #[test]
    fn a_queue_that_drops_gives_the_rate_received() {
        // 6 Mbps sent, every fourth packet received at 1.5 Mbps, the rest dropped.
        let records = report(Instant::now(), 40, 1600, 6400, |i| i % 4 != 0);
        assert_eq!(rate_of(&records), Some(1500));
    }

    #[test]
    fn lost_packets_count_as_sent() {
        // The packets that get through were sent as far apart as they arrive, so without the
        // lost ones counted the ratio would be 1.
        let records = report(Instant::now(), 40, 1600, 6400, |i| i % 4 != 0);
        assert!(rate_of(&records).is_some());
        let received: Vec<_> = records
            .into_iter()
            .filter(|r| r.remote_recv_time().is_some())
            .collect();
        assert_eq!(rate_of(&received), None);
    }

    #[test]
    fn packets_that_arrive_as_fast_as_sent_give_no_rate() {
        assert_eq!(
            rate_of(&report(Instant::now(), 40, 1600, 1600, |_| false)),
            None
        );
        // A burst after a stall arrives faster than it was sent.
        assert_eq!(
            rate_of(&report(Instant::now(), 40, 1600, 400, |_| false)),
            None
        );
    }

    #[test]
    fn the_threshold_is_under_0_4_of_the_rate_sent() {
        // Sent 1600 us apart: received 3990 us apart is just over 0.4, 4010 us just under.
        assert_eq!(
            rate_of(&report(Instant::now(), 40, 1600, 3990, |_| false)),
            None
        );
        assert!(rate_of(&report(Instant::now(), 40, 1600, 4010, |_| false)).is_some());
    }

    #[test]
    fn the_rates_count_n_minus_1_intervals() {
        // 10 packets sent 3 ms apart and received 8 ms apart. The newest 25 ms holds the last 9,
        // received over 64 ms: 8 intervals of 1200 bytes is 1.2 Mbps, where 9 would be 1.35.
        let records = report(Instant::now(), 10, 3000, 8000, |_| false);
        assert_eq!(rate_of(&records), Some(1200));
    }

    #[test]
    fn the_newest_25_ms_must_also_show_the_queue() {
        // The first 25 ms arrived at 1.2 Mbps, the last 25 ms as fast as sent.
        let start = Instant::now();
        let records: Vec<_> = (0..32u64)
            .map(|i| {
                let sent = start + Duration::from_micros(i * 1600);
                let at = if i < 16 {
                    start + Duration::from_micros(55_000 + i * 8000)
                } else {
                    start + Duration::from_micros(55_000 + 16 * 8000 + (i - 16) * 1600)
                };
                TwccSendRecord::test_new(TwccPacketId::new(i), sent, SIZE, sent, Some(at))
            })
            .collect();
        assert_eq!(rate_of(&records), None);
    }

    #[test]
    fn the_rate_is_the_newest_25_ms() {
        // Sent at 6 Mbps; the first 25 ms arrived at 1 Mbps, the newest 25 ms at 1.5 Mbps.
        let start = Instant::now();
        let records: Vec<_> = (0..32u64)
            .map(|i| {
                let sent = start + Duration::from_micros(i * 1600);
                let at = if i < 16 {
                    55_000 + i * 9600
                } else {
                    55_000 + 15 * 9600 + (i - 15) * 6400
                };
                let at = start + Duration::from_micros(at);
                TwccSendRecord::test_new(TwccPacketId::new(i), sent, SIZE, sent, Some(at))
            })
            .collect();
        assert_eq!(rate_of(&records), Some(1500));
    }

    #[test]
    fn too_few_packets_or_too_short_a_window_give_no_rate() {
        // 4 packets: too few.
        assert_eq!(
            rate_of(&report(Instant::now(), 4, 8000, 40_000, |_| false)),
            None
        );
        // 20 packets sent over 19 ms: the window spans under 25 ms.
        assert_eq!(
            rate_of(&report(Instant::now(), 20, 1000, 6400, |_| false)),
            None
        );
        // 26 over 25 ms passes.
        assert!(rate_of(&report(Instant::now(), 26, 1000, 6400, |_| false)).is_some());
        // Only one received in the newest 25 ms: too few.
        let one = report(Instant::now(), 40, 1600, 6400, |i| {
            !(i == 39 || i % 4 == 0 && i <= 16)
        });
        assert_eq!(rate_of(&one), None);
    }

    #[test]
    fn a_packet_reported_again_replaces_its_first_report() {
        let start = Instant::now();
        let lost = report(start, 40, 1600, 6400, |_| true);
        let mut r = ReceivedRate::default();
        r.update(&lost.iter().collect::<Vec<_>>());
        assert_eq!(r.rate(), None);
        let found = report(start, 40, 1600, 6400, |i| i % 4 != 0);
        r.update(&found.iter().collect::<Vec<_>>());
        assert_eq!(r.rate().map(kbps), Some(1500));
        // Once each: the 5 sent more than 50 ms before the newest received one are gone.
        assert_eq!(r.packets.len(), 35);
    }

    #[test]
    fn a_report_with_nothing_received_gives_no_rate_and_still_prunes() {
        // One sequence of packets, 40 to a report: the first report shows the queue, every
        // later one is all lost.
        let records = report(Instant::now(), 4000, 1600, 6400, |i| i % 4 != 0 || i >= 40);
        let mut r = ReceivedRate::default();
        for (i, records) in records.chunks(40).enumerate() {
            r.update(&records.iter().collect::<Vec<_>>());
            assert_eq!(r.rate().map(kbps), (i == 0).then_some(1500), "report {i}");
            // 100 ms spans 63 packets sent 1.6 ms apart.
            assert!(r.packets.len() <= 63, "{} packets held", r.packets.len());
        }
    }

    #[test]
    fn a_late_report_is_measured_with_the_packets_a_report_with_nothing_received_gave() {
        // 80 packets reported lost, then the 41st to the 49th reported again as received at
        // 1.5 Mbps. The 49th was sent 49.6 ms before the last one, and its window reaches back
        // to the 18th. The nine alone span under 25 ms, which gives no rate.
        let start = Instant::now();
        let lost = report(start, 80, 1600, 6400, |_| true);
        let late = report(start, 49, 1600, 6400, |i| i < 40);
        let mut r = ReceivedRate::default();
        r.update(&lost.iter().collect::<Vec<_>>());
        r.update(&late[40..].iter().collect::<Vec<_>>());
        assert_eq!(r.rate().map(kbps), Some(1500));
        assert_eq!(rate_of(&late[40..]), None);
    }

    #[test]
    fn packets_sent_after_the_newest_received_one_are_not_measured() {
        // 40 packets arrive at just over 0.4 of the rate they were sent at. The 40 lost after
        // them were sent 16 times as fast: counted, they would put the ratio under 0.4.
        let start = Instant::now();
        let mut records = report(start, 40, 1600, 3990, |_| false);
        let last = start + Duration::from_micros(39 * 1600);
        records.extend((1..=40).map(|i| {
            let sent = last + Duration::from_micros(i * 100);
            TwccSendRecord::test_new(TwccPacketId::new(39 + i), sent, SIZE, sent, None)
        }));
        assert_eq!(rate_of(&records), None);
    }

    #[test]
    fn the_earliest_arrival_opens_the_receive_span() {
        // As in `the_rates_count_n_minus_1_intervals`, with the arrivals of the first two
        // packets of the newest 25 ms swapped. The span and the rate are the same.
        let start = Instant::now();
        let order = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9];
        let records: Vec<_> = (0..10u64)
            .map(|i| {
                let sent = start + Duration::from_millis(i * 3);
                let at = start + Duration::from_millis(55 + order[i as usize] * 8);
                TwccSendRecord::test_new(TwccPacketId::new(i), sent, SIZE, sent, Some(at))
            })
            .collect();
        assert_eq!(rate_of(&records), Some(1200));
    }
}
