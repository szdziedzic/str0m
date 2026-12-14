//! Packets lost because the path was down for a while.
//!
//! Their loss says nothing about the rate the path carries, so the loss controller is not told of
//! it. libwebrtc makes no such difference.

use std::collections::VecDeque;
use std::ops::RangeInclusive;
use std::time::Duration;

use crate::rtp_::{Bitrate, TwccSendRecord};

/// Packets lost in a row are an outage of the path, and not a sign of too high a rate, when the
/// first and the last were sent at least this far apart. In a model of a 6 Mbps video sender the
/// longest such run without an outage was 29 ms where a queue overflowed and 166 ms with loss in
/// bursts, jitter and a rate cap. In an outage of 500 ms it was 483 ms.
const MIN_OUTAGE: Duration = Duration::from_millis(300);
/// An outage loses at least this many packets. A sender of few packets can lose two that are
/// [`MIN_OUTAGE`] apart by chance.
const MIN_OUTAGE_PACKETS: usize = 10;
/// The send register keeps 1000 packets, so no report tells of more outages than this.
const MAX_KNOWN: usize = 1000 / MIN_OUTAGE_PACKETS;

/// The outages that the reports have shown.
#[derive(Default)]
pub struct Outages {
    /// The sequence numbers of each.
    known: VecDeque<RangeInclusive<u64>>,
    /// The last packet sent of those acknowledged.
    last_acked: Option<u64>,
}

/// What a report tells of outages.
#[derive(Default)]
pub struct Told {
    /// It is the first to show one.
    pub is_new: bool,
    /// An earlier report told of packets lost in one, and did not show that it was an outage.
    pub counted_before: bool,
}

impl Outages {
    /// Take the packets lost in an outage out of a report. `records` is in send order, and lacks
    /// the packets that an earlier report acknowledged. Without an outage it stays as it is. That
    /// is also so while there is no acknowledged bitrate, since then only loss lowers the estimate.
    ///
    /// Reports can overlap. A run of losses that overlaps or adjoins a known outage is part of it,
    /// however short it is.
    pub fn leave_out(
        &mut self,
        records: &mut Vec<&TwccSendRecord>,
        acked_bitrate: Option<Bitrate>,
    ) -> Told {
        let mut told = Told::default();
        let arrived = records.iter().filter(|r| !is_lost(r)).map(|r| *r.seq());
        self.last_acked = self.last_acked.max(arrived.max());
        if acked_bitrate.is_none() {
            return told;
        }

        // A packet that arrived ends a run of losses, and so does one that `records` lacks.
        let runs = records
            .chunk_by(|a, b| is_lost(a) && is_lost(b) && a.seq().is_next(b.seq()))
            .filter(|run| is_lost(run[0]));
        for run in runs {
            let (first, last) = (*run[0].seq(), *run[run.len() - 1].seq());
            let mut known = self.known.iter_mut();
            let known = known.find(|k| first <= *k.end() + 1 && *k.start() <= last + 1);
            if known.is_none() && !(is_outage(run) && self.last_acked > Some(last)) {
                continue;
            }

            let is_known =
                |r: &TwccSendRecord| known.as_ref().is_some_and(|k| k.contains(&*r.seq()));
            told.counted_before |= run.iter().any(|r| r.lost_before() && !is_known(r));
            if let Some(known) = known {
                *known = first.min(*known.start())..=last.max(*known.end());
            } else {
                told.is_new = true;
                self.known.push_back(first..=last);
                if self.known.len() > MAX_KNOWN {
                    self.known.pop_front();
                }
            }
        }

        records.retain(|r| !is_lost(r) || !self.known.iter().any(|k| k.contains(&*r.seq())));
        told
    }
}

fn is_lost(record: &TwccSendRecord) -> bool {
    record.remote_recv_time().is_none()
}

/// Whether `run`, packets lost in a row, is long enough for an outage.
fn is_outage(run: &[&TwccSendRecord]) -> bool {
    let sent = |i: usize| run[i].local_send_time();
    run.len() >= MIN_OUTAGE_PACKETS && sent(run.len() - 1) - sent(0) >= MIN_OUTAGE
}

#[cfg(test)]
mod test {
    use std::time::Instant;

    use super::*;
    use crate::rtp_::TwccPacketId;

    /// A packet of a report: when it was sent, in ms, and whether it arrived. `None` is a packet
    /// acknowledged before.
    type Packet = Option<(u64, bool)>;

    /// The sequence numbers left of a report of `packets`, the first of them `first`, and whether
    /// it shows a new outage. `None` if nothing is left out.
    fn left(outages: &mut Outages, first: u64, packets: &[Packet]) -> Option<(Vec<u64>, bool)> {
        let start = Instant::now();
        let ms = |ms| start + Duration::from_millis(ms);
        let records: Vec<_> = (first..)
            .zip(packets)
            .filter_map(|(id, packet)| {
                let (sent, arrived) = (*packet)?;
                let arrival = arrived.then_some(ms(sent + 55));
                let id = TwccPacketId::new(id);
                let now = ms(10_000);
                Some(TwccSendRecord::test_new(id, ms(sent), 1200, now, arrival))
            })
            .collect();
        let mut rest: Vec<_> = records.iter().collect();
        let told = outages.leave_out(&mut rest, Some(Bitrate::mbps(5)));
        let seqs = rest.iter().map(|r| *r.seq()).collect();
        (rest.len() < records.len()).then_some((seqs, told.is_new))
    }

    fn left_of(packets: &[Packet]) -> Option<(Vec<u64>, bool)> {
        left(&mut Outages::default(), 0, packets)
    }

    /// `n` packets lost in a row, the first at 100 ms and the last `span_ms` later.
    fn lost(n: u64, span_ms: u64) -> Vec<Packet> {
        (0..n)
            .map(|i| Some((100 + span_ms * i / (n - 1), false)))
            .collect()
    }

    #[test]
    fn an_outage_is_ten_packets_over_300_ms() {
        let report = |lost| [vec![Some((0, true))], lost, vec![Some((900, true))]].concat();

        assert_eq!(left_of(&report(lost(10, 300))), Some((vec![0, 11], true)));
        assert_eq!(left_of(&report(lost(9, 300))), None);
        assert_eq!(left_of(&report(lost(10, 299))), None);
    }

    #[test]
    fn a_packet_that_arrived_ends_a_run_of_losses() {
        let end = vec![Some((900, true))];
        for arrived in [Some((261, true)), None] {
            let mut report = [lost(18, 340), end.clone()].concat();
            assert_eq!(left_of(&report), Some((vec![18], true)));
            report[9] = arrived;
            assert_eq!(left_of(&report), None);
        }
        // An outage that ended in a packet acknowledged before.
        let report = [lost(18, 340), vec![None], end].concat();
        assert_eq!(left_of(&report), Some((vec![19], true)));
    }

    #[test]
    fn losses_outside_an_outage_count() {
        let before = vec![Some((0, false)), Some((10, true))];
        let after = [(900, true), (910, false), (920, true)].map(Some).to_vec();
        let rest = left_of(&[before, lost(20, 400), after].concat());
        assert_eq!(rest, Some((vec![0, 1, 22, 23, 24], true)));

        // Nothing has shown yet that these are over.
        let report = [vec![Some((0, true))], lost(20, 400)].concat();
        assert_eq!(left_of(&report), None);
    }

    /// Two outages with one arrival between them. The report of the first comes after that of the
    /// second, and the last one tells of both again and of a new one.
    #[test]
    fn each_outage_is_new_once() {
        let arrival = vec![Some((900, true))];
        let outage = [lost(20, 400), arrival].concat();
        let mut outages = Outages::default();
        assert_eq!(left(&mut outages, 21, &outage), Some((vec![41], true)));
        assert_eq!(left(&mut outages, 0, &outage), Some((vec![20], true)));

        let again = [lost(20, 400), vec![None]].concat();
        let both = [again.clone(), again].concat();
        assert_eq!(left(&mut outages, 0, &both), Some((vec![], false)));
        let all = [both.clone(), outage.clone()].concat();
        assert_eq!(left(&mut outages, 0, &all), Some((vec![62], true)));
        let mut outages = Outages::default();
        left(&mut outages, 21, &outage);
        // The new one is first, and the known one does not hide that.
        assert_eq!(left(&mut outages, 0, &both), Some((vec![], true)));
    }

    /// Losses before and after a known outage, with nothing received in between, are part of it.
    /// Beyond a packet that arrived they are not.
    #[test]
    fn a_known_outage_grows() {
        let mut outages = Outages::default();
        let arrival = vec![Some((900, true))];
        let outage = [lost(20, 400), arrival.clone()].concat();
        assert_eq!(left(&mut outages, 100, &outage), Some((vec![120], true)));

        assert_eq!(left(&mut outages, 95, &lost(5, 10)), Some((vec![], false)));
        assert_eq!(left(&mut outages, 92, &lost(3, 10)), Some((vec![], false)));
        assert_eq!(left(&mut outages, 88, &lost(3, 10)), None);
        assert_eq!(left(&mut outages, 121, &lost(3, 10)), None);

        // A packet of it that was only late counts as received.
        let late = [lost(5, 10), arrival, lost(5, 10)].concat();
        assert_eq!(left(&mut outages, 105, &late), Some((vec![110], false)));
    }

    /// No more than nine packets are lost in a row, at any rate. The reports overlap, repeat what
    /// was lost and come out of order. Nothing is left out, so the loss controller is told what it
    /// would be told without this module.
    #[test]
    fn a_report_without_a_run_of_ten_is_left_as_it_is() {
        let mut random = 1u64;
        let mut next = |n: u64| {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (random >> 33) % n
        };
        for every in [1, 2, 40, 200] {
            let mut run = 0;
            let packets: Vec<Packet> = (0..3000)
                .map(|i| {
                    run = if run < 9 && next(10) < 8 { run + 1 } else { 0 };
                    Some((i * every, run == 0))
                })
                .collect();
            let mut outages = Outages::default();
            for _ in 0..1000 {
                let first = next(2900) as usize;
                let report = &packets[first..first + 1 + next(100) as usize];
                assert_eq!(left(&mut outages, first as u64, report), None);
            }
        }
    }
}
