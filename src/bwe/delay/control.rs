use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::super::macros::{log_bitrate_estimate, log_delay_variation};
use super::super::{AckedPacket, BandwidthUsage};
use super::arrival_group::ArrivalGroupAccumulator;
use super::rate_control::RateControl;
use super::received_rate::ReceivedRate;
use super::trendline::TrendlineEstimator;
use crate::rtp_::{Bitrate, TwccSendRecord};
use crate::util::{MovingAverage, already_happened};

const MAX_RTT_HISTORY_WINDOW: usize = 32;
const UPDATE_INTERVAL: Duration = Duration::from_millis(25);
/// The maximum time we keep updating our estimate without receiving a TWCC report.
const MAX_TWCC_GAP: Duration = Duration::from_millis(500);
/// RFC 6298: Exponentially Weighted Moving Average smoothing factor for RTT (alpha = 1/8)
const RTT_SMOOTHING_FACTOR: f64 = 0.125;
/// The least the estimate can be lowered to.
const MIN_BITRATE: Bitrate = Bitrate::kbps(40);

/// Delay controller for googcc inspired BWE.
///
/// This controller attempts to estimate the available send bandwidth by looking at the variations
/// in packet arrival times for groups of packets sent together. Broadly, if the delay variation is
/// increasing this indicates overuse.
pub struct DelayController {
    arrival_group_accumulator: ArrivalGroupAccumulator,
    trendline_estimator: TrendlineEstimator,
    rate_control: RateControl,
    /// Last estimate produced, unlike [`next_estimate`] this will always have a value after the
    /// first estimate.
    last_estimate: Option<Bitrate>,
    /// Smoothed RTT using EWMA (RFC 6298, alpha = 1/8).
    smoothed_rtt: MovingAverage,
    /// History of the max RTT derived for each TWCC report (kept for fallback).
    max_rtt_history: VecDeque<Duration>,
    /// The rate the remote receives at while a queue on the path overflows.
    received_rate: ReceivedRate,

    /// The next time we should poll.
    next_timeout: Instant,
    /// The last time we ingested a TWCC report.
    last_twcc_report: Instant,
}

impl DelayController {
    pub fn new(initial_bitrate: Bitrate) -> Self {
        Self {
            arrival_group_accumulator: ArrivalGroupAccumulator::default(),
            trendline_estimator: TrendlineEstimator::new(20),
            rate_control: RateControl::new(initial_bitrate, MIN_BITRATE, Bitrate::gbps(10)),
            last_estimate: Some(initial_bitrate),
            smoothed_rtt: MovingAverage::new(RTT_SMOOTHING_FACTOR),
            max_rtt_history: VecDeque::default(),
            received_rate: ReceivedRate::default(),
            next_timeout: already_happened(),
            last_twcc_report: already_happened(),
        }
    }

    /// See [`TrendlineEstimator::set_delay_margin`].
    pub fn set_delay_margin(&mut self, enabled: bool) {
        self.trendline_estimator.set_delay_margin(enabled);
    }

    /// The setting of [`Self::set_delay_margin`].
    pub fn delay_margin(&self) -> bool {
        self.trendline_estimator.delay_margin()
    }

    /// Record a TWCC report: `records` are all its packets, received and lost, and `acked` the
    /// received ones in order of receive time.
    pub fn update(
        &mut self,
        records: &[&TwccSendRecord],
        acked: &[AckedPacket],
        acked_bitrate: Option<Bitrate>,
        probe_bitrate: Option<Bitrate>,
        now: Instant,
    ) -> Option<Bitrate> {
        let mut max_rtt = None;
        self.received_rate.update(records);

        for acked_packet in acked {
            max_rtt = max_rtt.max(Some(acked_packet.rtt()));
            if let Some(delay_variation) = self
                .arrival_group_accumulator
                .accumulate_packet(acked_packet)
            {
                log_delay_variation!(delay_variation.arrival_delta);

                // Got a new delay variation, add it to the trendline.
                //
                // IMPORTANT: Match WebRTC's TrendlineEstimator time base.
                // WebRTC calls Detect/UpdateThreshold with `arrival_time_ms` (remote receive time),
                // not the local "time we processed this feedback". Using the remote receive time
                // avoids threshold adaptation artifacts when many deltas are processed in one
                // feedback batch (e.g. TWCC reports).
                //
                // Note: We use remote timestamps for relative timing only (computing time deltas
                // between packets). Clock skew doesn't matter since we're measuring trends in
                // delay variations, not absolute times.
                self.trendline_estimator
                    .add_delay_observation(delay_variation, delay_variation.last_remote_recv_time);
            }
        }

        if let Some(rtt) = max_rtt {
            self.update_rtt(rtt);
        }

        let new_hypothesis = self.trendline_estimator.hypothesis();

        self.update_estimate(
            new_hypothesis,
            acked_bitrate,
            probe_bitrate,
            self.get_smoothed_rtt(),
            now,
        );
        self.last_twcc_report = now;

        self.last_estimate
    }

    pub fn poll_timeout(&self) -> Instant {
        self.next_timeout
    }

    pub fn handle_timeout(&mut self, acked_bitrate: Option<Bitrate>, now: Instant) {
        if !self.trendline_hypothesis_valid(now) {
            // We haven't received a TWCC report in a while. The trendline hypothesis can
            // no longer be considered valid. We need another TWCC report before we can update
            // estimates.
            let next_timeout_in = self
                .get_smoothed_rtt()
                .unwrap_or(MAX_TWCC_GAP)
                .min(UPDATE_INTERVAL);

            // Set this even if we didn't update, otherwise we get stuck in a poll -> handle loop
            // that starves the run loop.
            self.next_timeout = now + next_timeout_in;
            return;
        }

        self.update_estimate(
            self.trendline_estimator.hypothesis(),
            acked_bitrate,
            None,
            self.get_smoothed_rtt(),
            now,
        );
    }

    /// Lower the estimate to `bitrate`, or to the least the rate control allows, if it is above
    /// that, and return the estimate.
    pub fn lower_estimate_to(&mut self, bitrate: Bitrate, now: Instant) -> Option<Bitrate> {
        let bitrate = bitrate.max(MIN_BITRATE);
        if self.last_estimate.is_some_and(|e| e > bitrate) {
            // As for a probe's result, the rate control's state stays as it is.
            self.rate_control.set_probe_result(bitrate, now);
            self.last_estimate = Some(self.rate_control.estimated_bitrate());
        }
        self.last_estimate
    }

    /// Get the latest estimate.
    pub fn last_estimate(&self) -> Option<Bitrate> {
        self.last_estimate
    }

    /// The rate the last report gave the remote receiving at, if it showed a queue overflowing.
    #[cfg(test)]
    pub fn received_rate(&self) -> Option<Bitrate> {
        self.received_rate.rate()
    }

    /// Whether the delay-based detector currently signals overuse.
    ///
    /// This is useful for gating behaviors (like probing) that would otherwise
    /// re-excite the system while we're already congested.
    pub fn is_overusing(&self) -> bool {
        self.trendline_estimator.hypothesis() == BandwidthUsage::Overuse
    }

    /// Update smoothed RTT using EWMA (RFC 6298, alpha = 1/8).
    fn update_rtt(&mut self, rtt: Duration) {
        // Keep history as fallback in case smoothed RTT is not yet available
        while self.max_rtt_history.len() >= MAX_RTT_HISTORY_WINDOW {
            self.max_rtt_history.pop_front();
        }
        self.max_rtt_history.push_back(rtt);

        // Update smoothed RTT using EWMA: smoothed = (7/8) * smoothed + (1/8) * sample
        self.smoothed_rtt.update(rtt.as_secs_f64());
    }

    /// Get the current smoothed RTT, with fallback to mean of history if not yet available.
    fn get_smoothed_rtt(&self) -> Option<Duration> {
        // Try smoothed RTT first (EWMA)
        if let Some(avg_secs) = self.smoothed_rtt.get() {
            return Some(Duration::from_secs_f64(avg_secs));
        }

        // Fallback to mean of history during initialization
        if self.max_rtt_history.is_empty() {
            return None;
        }

        let sum = self
            .max_rtt_history
            .iter()
            .fold(Duration::ZERO, |acc, rtt| acc + *rtt);
        Some(sum / self.max_rtt_history.len() as u32)
    }

    fn update_estimate(
        &mut self,
        hypothesis: BandwidthUsage,
        observed_bitrate: Option<Bitrate>,
        probe_bitrate: Option<Bitrate>,
        mean_max_rtt: Option<Duration>,
        now: Instant,
    ) {
        // WebRTC's logic from delay_based_bwe.cc MaybeUpdateEstimate():
        // - If we have a probe result, apply it directly and skip delay-based updates
        // - Otherwise, apply normal delay-based rate control
        //
        // This prevents probe results from being immediately overridden by delay-based
        // decreases caused by the probe itself (probes cause temporary queuing delay).

        if let Some(probe_rate) = probe_bitrate {
            // Apply probe result directly, bypassing delay-based updates
            self.rate_control.set_probe_result(probe_rate, now);
            let estimated_rate = self.rate_control.estimated_bitrate();
            log_bitrate_estimate!(estimated_rate.as_f64());
            self.last_estimate = Some(estimated_rate);
        } else if let Some(mut observed_bitrate) = observed_bitrate {
            // On overuse after the path's capacity steps down, decrease from the rate the remote
            // receives at rather than from the acknowledged bitrate, which still reads the old
            // rate. This also stands in for it in the rate control's other uses on overuse.
            if hypothesis == BandwidthUsage::Overuse {
                if let Some(received) = self.received_rate.rate() {
                    observed_bitrate = observed_bitrate.min(received);
                }
            }
            // No probe result, apply normal delay-based rate control
            self.rate_control
                .update(hypothesis.into(), observed_bitrate, mean_max_rtt, now);
            let estimated_rate = self.rate_control.estimated_bitrate();

            log_bitrate_estimate!(estimated_rate.as_f64());
            self.last_estimate = Some(estimated_rate);
        }

        // Set this even if we didn't update, otherwise we get stuck in a poll -> handle loop
        // that starves the run loop.
        self.next_timeout = now + UPDATE_INTERVAL;
    }

    /// Whether the current trendline hypothesis is valid i.e. not too old.
    fn trendline_hypothesis_valid(&self, now: Instant) -> bool {
        now.duration_since(self.last_twcc_report)
            <= self
                .get_smoothed_rtt()
                .map(|rtt| rtt * 2)
                .unwrap_or(MAX_TWCC_GAP)
                .min(UPDATE_INTERVAL * 2)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::rtp_::TwccPacketId;

    const SIZE: usize = 1200;

    #[test]
    fn lower_estimate_to_never_raises_it() {
        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::mbps(6));
        let estimate = c.lower_estimate_to(Bitrate::mbps(8), now);
        assert_eq!(estimate, Some(Bitrate::mbps(6)));
        let estimate = c.lower_estimate_to(Bitrate::mbps(2), now);
        assert_eq!(estimate, Some(Bitrate::mbps(2)));
        assert_eq!(c.last_estimate(), estimate);

        let estimate = c.lower_estimate_to(Bitrate::kbps(28), now);
        assert_eq!(estimate, Some(Bitrate::kbps(40)));

        // It can start under the least that it can be lowered to.
        let mut c = DelayController::new(Bitrate::kbps(35));
        let estimate = c.lower_estimate_to(Bitrate::kbps(28), now);
        assert_eq!(estimate, Some(Bitrate::kbps(35)));
    }

    /// Give `c` one report of `n` packets sent at 6 Mbps and received at 1.5 Mbps, and return
    /// the time it came. The delay rises throughout: 200 packets are enough for the trendline to
    /// read overuse, 40 are not.
    fn step_report(c: &mut DelayController, n: u64, acked_bitrate: Option<Bitrate>) -> Instant {
        let start = Instant::now();
        let now = start + Duration::from_millis(110) + Duration::from_micros(n * 6400);
        let records: Vec<_> = (0..n)
            .map(|i| {
                let sent = start + Duration::from_micros(i * 1600);
                let at = start + Duration::from_millis(55) + Duration::from_micros(i * 6400);
                TwccSendRecord::test_new(TwccPacketId::new(i), sent, SIZE, now, Some(at))
            })
            .collect();
        let acked: Vec<_> = records
            .iter()
            .map(|r| AckedPacket {
                seq_no: r.seq(),
                size: r.size().into(),
                local_send_time: r.local_send_time(),
                remote_recv_time: r.remote_recv_time().unwrap(),
                local_recv_time: now,
            })
            .collect();
        let records: Vec<_> = records.iter().collect();
        c.update(&records, &acked, acked_bitrate, None, now);
        assert_eq!(c.received_rate(), Some(Bitrate::kbps(1500)));
        now
    }

    fn estimate(c: &DelayController) -> Bitrate {
        c.last_estimate().unwrap()
    }

    #[test]
    fn overuse_decreases_from_the_lower_of_the_acknowledged_and_the_received_rate() {
        // 0.85 times the received 1.5 Mbps, and 0.85 times the acknowledged 1 Mbps.
        for (acked, expected) in [(5000, 1275), (1000, 850)] {
            let mut c = DelayController::new(Bitrate::mbps(10));
            step_report(&mut c, 200, Some(Bitrate::kbps(acked)));
            assert!(c.is_overusing());
            assert_eq!(estimate(&c), Bitrate::kbps(expected), "{acked} kbps acked");
        }
    }

    #[test]
    fn a_timeout_after_the_report_decreases_from_the_received_rate() {
        // With no acknowledged bitrate at the report, the first decrease is on the timeout.
        let mut c = DelayController::new(Bitrate::mbps(10));
        let now = step_report(&mut c, 200, None);
        assert_eq!(estimate(&c), Bitrate::mbps(10));
        c.handle_timeout(Some(Bitrate::mbps(5)), now + UPDATE_INTERVAL);
        assert_eq!(estimate(&c), Bitrate::kbps(1275));
    }

    #[test]
    fn without_overuse_the_received_rate_is_not_used() {
        // The estimate may grow to 1.5 times the acknowledged 5 Mbps. Limited by the received
        // 1.5 Mbps it would stay at 3 Mbps.
        let mut c = DelayController::new(Bitrate::mbps(3));
        step_report(&mut c, 40, Some(Bitrate::mbps(5)));
        assert!(!c.is_overusing());
        assert!(estimate(&c) > Bitrate::mbps(3), "{}", estimate(&c));
    }
}
