//! Google Congestion Control (GoogCC) Bandwidth Estimation based on TWCC feedback.
//!
//! This implementation is ported from libWebRTC's GoogCC and goes beyond the simplified
//! IETF draft (<https://datatracker.ietf.org/doc/html/draft-ietf-rmcat-gcc-02>) to include
//! WebRTC's production features:
//!
//! - Delay-based control (trendline estimator with AIMD rate control)
//! - Loss-based control (with inherent loss rate estimation)
//! - Probe controller with state machine and multi-stage probing strategy
//! - ALR (Application Limited Region) detection and periodic probing
//! - Link capacity estimation from ALR probes
//!
//! The probe controller in particular closely matches WebRTC's `ProbeController` behavior
//! and default constants, enabling compatible bandwidth discovery with WebRTC endpoints.

use std::cmp::Ordering;
use std::fmt;
use std::time::{Duration, Instant};

use crate::Reason;
use crate::rtp_::{Bitrate, DataSize, TwccClusterId, TwccSendRecord, TwccSeq};
use crate::util::Soonest;

mod acked_bitrate_estimator;
mod alr_detector;
pub(crate) mod api;
mod delay;
mod link_capacity_estimator;
mod loss_controller;
mod macros;
mod probe;
mod smoother;
mod time;

use acked_bitrate_estimator::AckedBitrateEstimator;
use alr_detector::AlrDetector;
use delay::DelayController;
use link_capacity_estimator::LinkCapacityEstimator;
use loss_controller::{LossController, LossControllerState};
use macros::log_loss;
use smoother::EstimateSmoother;

pub(crate) use macros::{log_pacer_media_debt, log_pacer_padding_debt};
#[cfg(test)]
pub(crate) use probe::ProbeKind;
pub(crate) use probe::{BandwidthLimitedCause, ProbeEstimator};
pub(crate) use probe::{ProbeClusterState, ProbeControl};

#[cfg(feature = "_internal_test_exports")]
pub use probe::ProbeClusterConfig;
#[cfg(not(feature = "_internal_test_exports"))]
pub(crate) use probe::ProbeClusterConfig;

const INITIAL_BITRATE_WINDOW: Duration = Duration::from_millis(500);
const BITRATE_WINDOW: Duration = Duration::from_millis(150);
const STARTUP_PHASE: Duration = Duration::from_secs(2);

/// The estimate after an outage, as a share of the acknowledged bitrate once the report that shows
/// it is read. The path may have come back with less capacity. A probe finds out if it has more.
const ESTIMATE_AFTER_OUTAGE: f64 = 0.7;

pub struct Bwe {
    bwe: SendSideBandwidthEstimator,
    desired_bitrate: Bitrate,
    minimum_bitrate: Bitrate,
    smoother: EstimateSmoother,
}

impl Bwe {
    pub fn new(initial: Bitrate) -> Self {
        let send_side_bwe = SendSideBandwidthEstimator::new(initial);
        Bwe {
            bwe: send_side_bwe,
            desired_bitrate: Bitrate::ZERO,
            minimum_bitrate: Bitrate::ZERO,
            smoother: EstimateSmoother::new(),
        }
    }

    /// See [`RtcConfig::set_bwe_delay_margin`][crate::RtcConfig::set_bwe_delay_margin].
    pub fn set_delay_margin(&mut self, enabled: bool) {
        self.bwe.delay_controller.set_delay_margin(enabled);
    }

    /// The setting of [`Self::set_delay_margin`], read back from the detector.
    #[cfg(test)]
    pub fn delay_margin(&self) -> bool {
        self.bwe.delay_controller.delay_margin()
    }

    pub fn handle_timeout(&mut self, now: Instant, do_probe: bool) -> Option<ProbeClusterConfig> {
        let result = self.bwe.handle_timeout(self.desired_bitrate, do_probe, now);
        if let Some(estimate) = self.bwe.last_estimate() {
            self.smoother.record(now, estimate);
        }
        result
    }

    pub fn start_probe(&mut self, config: ProbeClusterConfig, now: Instant) -> bool {
        self.bwe.start_probe(config, now)
    }

    pub fn end_probe(&mut self, now: Instant, cluster_id: TwccClusterId) {
        self.bwe.end_probe(now, cluster_id);
    }

    pub fn reset(&mut self, init_bitrate: Bitrate) {
        self.bwe.reset(init_bitrate);
    }

    pub fn update<'t>(
        &mut self,
        records: impl Iterator<Item = &'t crate::rtp_::TwccSendRecord>,
        is_new_outage: bool,
        now: Instant,
    ) {
        self.bwe.update(records, is_new_outage, now);
    }

    pub fn poll_estimate(&mut self, smoothing: bool) -> Option<Bitrate> {
        self.smoother.poll(smoothing)
    }

    pub fn poll_timeout(&self) -> (Option<Instant>, Reason) {
        self.bwe.poll_timeout()
    }

    pub fn last_estimate(&self) -> Option<Bitrate> {
        self.bwe.last_estimate()
    }

    pub fn on_media_sent(&mut self, payload_size: DataSize, is_padding: bool, now: Instant) {
        if !is_padding {
            // Update ALR detector with media bytes sent
            self.bwe.on_media_sent(payload_size, now);
        }
    }

    pub fn is_overusing(&self) -> bool {
        self.bwe.is_overusing()
    }

    pub fn set_bitrate(&mut self, minimum: Bitrate, desired: Bitrate) {
        self.minimum_bitrate = minimum.min(desired);
        self.desired_bitrate = desired;
    }

    pub fn minimum_bitrate(&self) -> Bitrate {
        self.minimum_bitrate
    }
}

struct SendSideBandwidthEstimator {
    delay_controller: DelayController,
    loss_controller: LossController,
    acked_bitrate_estimator: AckedBitrateEstimator,
    probe_control: ProbeControl,
    probe_estimator: ProbeEstimator,
    // First nonempty transport feedback; starts loss estimation and enables ALR probing.
    started_at: Option<Instant>,
    alr_detector: AlrDetector,
    link_capacity_estimator: LinkCapacityEstimator,
    /// The estimate and its cause, as last given to the probe control.
    last_updated_estimate: Option<(Bitrate, BandwidthLimitedCause)>,
}

impl SendSideBandwidthEstimator {
    pub fn new(initial_bitrate: Bitrate) -> Self {
        let mut alr_detector = AlrDetector::new();
        alr_detector.set_estimated_bitrate(initial_bitrate);

        let mut loss_controller = LossController::new();
        loss_controller.set_bandwidth_estimate(initial_bitrate);

        Self {
            delay_controller: DelayController::new(initial_bitrate),
            loss_controller,
            acked_bitrate_estimator: AckedBitrateEstimator::new(
                INITIAL_BITRATE_WINDOW,
                BITRATE_WINDOW,
            ),
            probe_control: ProbeControl::new(),
            probe_estimator: ProbeEstimator::new(),
            started_at: None,
            alr_detector,
            link_capacity_estimator: LinkCapacityEstimator::new(),
            last_updated_estimate: None,
        }
    }

    /// Whether the delay-based detector currently signals overuse.
    ///
    /// This is useful for gating behaviors (like padding/probing) that would otherwise
    /// re-excite the system while we're already congested.
    pub fn is_overusing(&self) -> bool {
        self.delay_controller.is_overusing()
    }

    /// Update ALR detector with actual bytes sent.
    ///
    /// Should be called for media packets (not padding/probes).
    /// This is typically called from the session's packet sending logic.
    pub fn on_media_sent(&mut self, bytes: DataSize, now: Instant) {
        self.alr_detector.on_bytes_sent(bytes, now);
    }

    /// Record a packet from a TWCC report.
    pub fn update<'t>(
        &mut self,
        records: impl Iterator<Item = &'t TwccSendRecord>,
        is_new_outage: bool,
        now: Instant,
    ) {
        let mut send_records: Vec<_> = records.collect();
        if send_records.is_empty() {
            return;
        }
        let _ = self.started_at.get_or_insert(now);

        // Feed records to probe estimator for analysis and process any new probe results
        let mut latest_probe_result = None;
        for (config, bitrate) in self.probe_estimator.update(send_records.iter().copied()) {
            latest_probe_result = Some(bitrate);

            // Update link capacity estimator for every successful ALR probe, not just the latest.
            // The estimator internally takes the max of all probe results, building up knowledge
            // of proven link capacity. This differs from the delay controller, which only receives
            // the latest probe result (matching WebRTC's FetchAndResetLastEstimatedBitrate behavior).
            if config.is_alr_probe() {
                self.link_capacity_estimator.update_from_probe(bitrate, now);
            }
        }

        let mut acked_packets = vec![];

        let mut max_rtt = None;
        let mut count = 0;
        let mut lost = 0;
        for record in send_records.iter() {
            count += 1;
            let Ok(acked_packet) = (*record).try_into() else {
                lost += 1;
                continue;
            };
            acked_packets.push(acked_packet);
            max_rtt = max_rtt.max(record.rtt());
        }
        acked_packets.sort_by(AckedPacket::order_by_receive_time);

        for acked_packet in acked_packets.iter() {
            self.acked_bitrate_estimator
                .update(acked_packet.remote_recv_time, acked_packet.size);
        }

        let acked_bitrate = self.acked_bitrate_estimator.current_estimate();

        // Use the latest probe result from this update, if any
        let probe_result = latest_probe_result;

        let is_probe_result = probe_result.is_some();

        // Update delay controller with the latest probe result
        let maybe_estimate = self.delay_controller.update(
            &send_records,
            &acked_packets,
            acked_bitrate,
            probe_result,
            now,
        );

        let Some(mut delay_estimate) = maybe_estimate else {
            return;
        };

        // The loss of an outage says nothing about the rate the path carries, so the loss controller
        // is not told of it, and forgets what it was told before the outage showed. libwebrtc makes
        // no such difference. Without an acknowledged bitrate only loss lowers the estimate, so it
        // counts.
        if let Some(acked_bitrate) = acked_bitrate {
            send_records.retain(|r| !r.is_lost_in_outage());
            if is_new_outage {
                delay_estimate = self
                    .delay_controller
                    .lower_estimate_to(acked_bitrate * ESTIMATE_AFTER_OUTAGE, now)
                    .unwrap_or(delay_estimate);
                self.loss_controller.reset_observations();
                self.loss_controller.set_probe_result(delay_estimate);
            }
        }

        let loss = if count == 0 {
            0.0
        } else {
            lost as f64 / count as f64
        };
        log_loss!(loss);

        // During startup with no loss, use delay-based estimate directly
        if in_startup_phase(self.started_at, now) && loss <= 0.001 {
            self.loss_controller.set_bandwidth_estimate(delay_estimate);
            return;
        }

        // When probe succeeds, set bandwidth directly
        if is_probe_result {
            self.loss_controller.set_probe_result(delay_estimate);
        }

        if let Some(acked_bitrate) = acked_bitrate {
            self.loss_controller.set_acknowledged_bitrate(acked_bitrate);
        }

        // This corresponds to UpdateLossBasedEstimator + UpdateEstimate
        self.loss_controller
            .update_bandwidth_estimate(&send_records, delay_estimate);

        // Feed the (possibly combined) estimate into subcomponents wanting it.
        self.propagate_estimate();
    }

    pub fn poll_timeout(&self) -> (Option<Instant>, Reason) {
        let delay_timeout = Some(self.delay_controller.poll_timeout());
        let probe_timeout = Some(self.probe_control.poll_timeout());
        let probe_estimator_timeout = Some(self.probe_estimator.poll_timeout());
        (delay_timeout, Reason::BweDelayControl)
            .soonest((probe_timeout, Reason::BweProbeControl))
            .soonest((probe_estimator_timeout, Reason::BweProbeEstimator))
    }

    /// Handle periodic timeout for BWE components.
    pub fn handle_timeout(
        &mut self,
        desired_bitrate: Bitrate,
        do_probe: bool,
        now: Instant,
    ) -> Option<ProbeClusterConfig> {
        self.delay_controller
            .handle_timeout(self.acked_bitrate_estimator.current_estimate(), now);

        // Update probe control with desired bitrate.
        self.probe_control.set_desired_bitrate(desired_bitrate);

        // Empty media queues are application-limited too. Advance the budget
        // without charging probe/padding bytes, including before the first media.
        if do_probe {
            self.alr_detector.handle_timeout(now);
        }

        // Get ALR state and forward to both probe control and loss controller
        let alr_start_time = self.alr_detector.alr_start_time();
        // ALR probing requires feedback for at least one sent packet.
        if let Some(t) = alr_start_time.filter(|_| self.started_at.is_some()) {
            self.probe_control.set_alr_start_time(t);
        } else {
            self.probe_control.set_alr_stop_time(now);
        }

        self.loss_controller.set_alr_start_time(alr_start_time);

        // Get link capacity estimate and forward to loss controller.
        let link_capacity = self.link_capacity_estimator.capacity_estimate(now);
        self.loss_controller
            .set_link_capacity_estimate(link_capacity);

        // Clean up expired probe cluster state
        self.probe_estimator.handle_timeout(now);

        // Feed the current estimate into subcontrollers, if it changed.
        self.propagate_estimate();

        // If we can't probe, clear any pending/active probes
        if !do_probe {
            self.probe_estimator.clear_probes();
        }

        self.probe_control.enable(do_probe);

        // Timeout-driven probe logic (WebRTC `Process()` equivalent).
        self.probe_control.handle_timeout(now)
    }

    fn propagate_estimate(&mut self) {
        // Do we have a value?
        let Some(estimate) = self.last_estimate() else {
            return;
        };
        let cause = self.bandwidth_limited_cause();

        // Did either change? The probe control refuses probes on some causes. A cause that ends
        // while the estimate holds still must reach it, or it refuses until the estimate moves,
        // which without a probe may be never. WebRTC also passes the cause on when only the loss
        // state or the round trip changed, in `MaybeTriggerOnNetworkChanged()`.
        if self.last_updated_estimate == Some((estimate, cause)) {
            return;
        }

        self.probe_control.set_estimated_bitrate(estimate, cause);
        self.alr_detector.set_estimated_bitrate(estimate);

        // Don't update until this changes.
        self.last_updated_estimate = Some((estimate, cause));
    }

    fn bandwidth_limited_cause(&self) -> BandwidthLimitedCause {
        if self.delay_controller.is_overusing() {
            return BandwidthLimitedCause::DelayBasedLimitedDelayIncreased;
        }

        match self.loss_controller.loss_based_result().state {
            LossControllerState::DelayBased => BandwidthLimitedCause::DelayBasedLimited,
            LossControllerState::Increasing => BandwidthLimitedCause::LossLimitedBweIncreasing,
            LossControllerState::Decreasing => BandwidthLimitedCause::LossLimitedBwe,
        }
    }

    /// Get the latest estimate.
    pub fn last_estimate(&self) -> Option<Bitrate> {
        let delay_estimate = self.delay_controller.last_estimate();

        let loss_result = self.loss_controller.loss_based_result();

        // Only apply loss-based limiting when actively in a loss-limiting state
        match loss_result.state {
            LossControllerState::DelayBased => {
                // Loss controller defers to delay-based estimate
                delay_estimate
            }
            LossControllerState::Decreasing | LossControllerState::Increasing => {
                // Loss controller is actively limiting or recovering
                match (delay_estimate, loss_result.bandwidth_estimate) {
                    (Some(de), Some(le)) => Some(de.min(le)),
                    (None, le @ Some(_)) => le,
                    (de @ Some(_), None) => de,
                    (None, None) => None,
                }
            }
        }
    }

    /// Start analyzing a probe cluster.
    ///
    /// This should be called when the pacer starts sending a probe cluster,
    /// to tell the estimator which cluster to watch for in TWCC feedback.
    /// Returns `true` if the probe was started, `false` if rejected.
    pub fn start_probe(&mut self, config: ProbeClusterConfig, now: Instant) -> bool {
        self.probe_estimator.probe_start(config, now)
    }

    /// End a probe cluster and mark it for cleanup.
    ///
    /// This should be called when the pacer finishes sending a probe cluster.
    /// The estimator will continue collecting feedback for a cluster history period
    /// to allow late-arriving TWCC reports to refine the estimate.
    pub fn end_probe(&mut self, now: Instant, cluster_id: TwccClusterId) {
        self.probe_estimator.end_probe(now, cluster_id);
    }

    pub fn reset(&mut self, init_bitrate: Bitrate) {
        let delay_margin = self.delay_controller.delay_margin();
        *self = Self::new(init_bitrate);
        self.delay_controller.set_delay_margin(delay_margin);
    }
}

/// A RTP packet that has been sent and acknowledged by the receiver in a TWCC report.
#[derive(Debug, Copy, Clone)]
pub struct AckedPacket {
    /// The TWCC sequence number
    seq_no: TwccSeq,
    /// The size of the packets in bytes.
    size: DataSize,
    /// When we sent the packet
    local_send_time: Instant,
    /// When the packet was received at the remote, note this Instant is only usable with other
    /// instants of the same type i.e. those that represent a TWCC reported receive time for this
    /// session.
    remote_recv_time: Instant,
    /// The local time when received confirmation that the other side received the seq i.e. when we
    /// received the TWCC report for this packet.
    local_recv_time: Instant,
}

impl AckedPacket {
    fn rtt(&self) -> Duration {
        self.local_recv_time - self.local_send_time
    }

    fn order_by_receive_time(lhs: &Self, rhs: &Self) -> Ordering {
        if lhs.remote_recv_time != rhs.remote_recv_time {
            lhs.remote_recv_time.cmp(&rhs.remote_recv_time)
        } else if lhs.local_send_time != rhs.local_send_time {
            lhs.local_send_time.cmp(&rhs.local_send_time)
        } else {
            lhs.seq_no.cmp(&rhs.seq_no)
        }
    }
}

// NB: Extracted for lifetime reasons
fn in_startup_phase(started_at: Option<Instant>, now: Instant) -> bool {
    started_at
        .map(|s| now.duration_since(s) <= STARTUP_PHASE)
        .unwrap_or(false)
}

impl TryFrom<&TwccSendRecord> for AckedPacket {
    type Error = ();

    fn try_from(value: &TwccSendRecord) -> Result<Self, Self::Error> {
        let Some(remote_recv_time) = value.remote_recv_time() else {
            return Err(());
        };
        let Some(local_recv_time) = value.local_recv_time() else {
            return Err(());
        };

        Ok(Self {
            seq_no: value.seq(),
            size: value.size().into(),
            local_send_time: value.local_send_time(),
            remote_recv_time,
            local_recv_time,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BandwidthUsage {
    Overuse,
    Normal,
    Underuse,
}

impl fmt::Display for BandwidthUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BandwidthUsage::Overuse => write!(f, "overuse"),
            BandwidthUsage::Normal => write!(f, "normal"),
            BandwidthUsage::Underuse => write!(f, "underuse"),
        }
    }
}

#[cfg(test)]
mod test {
    use std::ops::Range;

    use super::BandwidthLimitedCause::{DelayBasedLimited, LossLimitedBwe};
    use super::*;
    use crate::rtp_::{Delta, PacketChunk, PacketStatus, RtcpPacket};
    use crate::rtp_::{Twcc, TwccPacketId, TwccSendRegister};

    #[test]
    fn alr_probing_waits_for_nonempty_transport_feedback() {
        let start = Instant::now();
        let desired = Bitrate::mbps(3);
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(300));

        // Initial discovery must work before feedback or media exists.
        assert!(bwe.handle_timeout(desired, true, start).is_some());
        assert!(bwe.handle_timeout(desired, true, start).is_some());
        for second in 1..=7 {
            let now = start + Duration::from_secs(second);
            bwe.update(std::iter::empty(), false, now);
            assert!(
                bwe.handle_timeout(desired, true, now).is_none(),
                "empty feedback must not authorize periodic ALR probes"
            );
        }
        assert!(bwe.alr_detector.alr_start_time().is_some());
        assert!(bwe.started_at.is_none());

        // Feedback for an actual sent packet authorizes ALR discovery.
        let now = start + Duration::from_secs(8);
        let record = TwccSendRecord::test_new(
            TwccPacketId::new(1u64),
            now - Duration::from_millis(20),
            240,
            now,
            Some(now - Duration::from_millis(10)),
        );
        bwe.update(std::iter::once(&record), false, now);
        let probe = bwe.handle_timeout(desired, true, now).unwrap();
        assert!(probe.is_alr_probe());

        // A reset starts discovery afresh, including the feedback requirement.
        bwe.reset(Bitrate::kbps(300));
        assert!(bwe.handle_timeout(desired, true, now).is_some());
        assert!(bwe.handle_timeout(desired, true, now).is_some());
        for second in 1..=7 {
            assert!(
                bwe.handle_timeout(desired, true, now + Duration::from_secs(second))
                    .is_none()
            );
        }
    }

    #[test]
    fn probing_resumes_when_overuse_ends_and_the_estimate_holds_still() {
        let start = Instant::now();
        let tick = Duration::from_millis(1);
        let desired = Bitrate::mbps(20);
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::mbps(2));

        // 1200-byte packets, reported every 62 ms. For the first 5 s, 2.4 Mbps on a path whose
        // delay starts to grow at 4 s, which reads as overuse. Then 240 kbps on a steady path: the
        // estimate is over 1.5 times that, so it does not rise.
        let quiet_from = Duration::from_secs(5);
        let mut ids = 0u64..;
        let mut unreported: Vec<TwccSendRecord> = vec![];
        let (mut next_send, mut next_report) = (Duration::ZERO, Duration::from_millis(62));
        let mut overused = false;
        let mut still: Option<(Bitrate, Duration)> = None;
        let mut probed_after = None;

        let mut t = Duration::ZERO;
        while t < Duration::from_secs(20) && probed_after.is_none() {
            let now = start + t;
            if t >= next_send {
                let quiet = t >= quiet_from;
                let growth = t.saturating_sub(Duration::from_secs(4)).mul_f64(0.5);
                let delay = Duration::from_millis(20) + if quiet { Duration::ZERO } else { growth };
                unreported.push(TwccSendRecord::test_new(
                    TwccPacketId::new(ids.next().unwrap()),
                    now,
                    1200,
                    now + delay,
                    Some(now + delay),
                ));
                bwe.on_media_sent(1200_usize.into(), now);
                next_send += Duration::from_millis(if quiet { 40 } else { 4 });
            }
            if t >= next_report {
                let arrived = unreported
                    .iter()
                    .take_while(|r| r.remote_recv_time().unwrap() <= now);
                let records: Vec<_> = unreported.drain(..arrived.count()).collect();
                bwe.update(records.iter(), false, now);
                next_report += Duration::from_millis(62);
            }
            let probe = bwe.handle_timeout(desired, true, now);

            if bwe.is_overusing() {
                overused = true;
                still = None;
            } else if overused && t > quiet_from + Duration::from_secs(1) {
                let estimate = bwe.last_estimate().unwrap();
                let &mut (held, since) = still.get_or_insert((estimate, t));
                if probe.is_some() {
                    probed_after = Some(t - since);
                } else {
                    assert_eq!(estimate, held, "the estimate has to hold still, at {t:?}");
                }
            }
            t += tick;
        }

        assert!(overused);
        let after = probed_after.expect("a probe after the overuse ended");
        assert!(after < Duration::from_secs(6), "{after:?}");
    }

    /// Sends a 1200-byte packet every `send_every`, reported every 62 ms, for 10 s. From 4 s to 6 s
    /// the path loses every `lose_every`th packet and its delay grows by `growth` seconds a second.
    /// Returns each change of the cause during which the estimate did not change, and checks after
    /// every timeout that the probe control holds the cause of that moment.
    fn causes_that_change_while_the_estimate_holds_still(
        send_every: Duration,
        lose_every: Option<u64>,
        growth: f64,
    ) -> Vec<(BandwidthLimitedCause, BandwidthLimitedCause)> {
        let start = Instant::now();
        let bad = Duration::from_secs(4)..Duration::from_secs(6);
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(300));

        let mut ids = 0u64..;
        let mut unreported: Vec<TwccSendRecord> = vec![];
        let (mut next_send, mut next_report) = (Duration::ZERO, Duration::from_millis(62));
        let mut last: Option<(Bitrate, BandwidthLimitedCause)> = None;
        let mut changes = vec![];

        let mut t = Duration::ZERO;
        while t < Duration::from_secs(10) {
            let now = start + t;
            if t >= next_send {
                let id = ids.next().unwrap();
                let is_bad = bad.contains(&t);
                let extra = if is_bad {
                    (t - bad.start).mul_f64(growth)
                } else {
                    Duration::ZERO
                };
                let arrival = now + Duration::from_millis(20) + extra;
                let is_lost = is_bad && lose_every.is_some_and(|n| id % n == n - 1);
                unreported.push(TwccSendRecord::test_new(
                    TwccPacketId::new(id),
                    now,
                    1200,
                    arrival,
                    (!is_lost).then_some(arrival),
                ));
                bwe.on_media_sent(1200_usize.into(), now);
                next_send += send_every;
            }
            if t >= next_report {
                let due = unreported
                    .iter()
                    .take_while(|r| r.local_recv_time().unwrap() <= now);
                let records: Vec<_> = unreported.drain(..due.count()).collect();
                bwe.update(records.iter(), false, now);
                next_report += Duration::from_millis(62);
            }
            bwe.handle_timeout(Bitrate::mbps(20), true, now);

            let estimate = bwe.last_estimate().unwrap();
            let cause = bwe.bandwidth_limited_cause();
            assert_eq!(bwe.probe_control.last_cause(), cause, "at {t:?}");
            if let Some((_, was)) = last.filter(|&(e, c)| e == estimate && c != cause) {
                changes.push((was, cause));
            }
            last = Some((estimate, cause));
            t += Duration::from_millis(1);
        }
        changes
    }

    #[test]
    fn probe_control_is_told_when_loss_ends_and_the_estimate_holds_still() {
        use BandwidthLimitedCause::*;
        let send_every = Duration::from_millis(40);
        let changes = causes_that_change_while_the_estimate_holds_still(send_every, Some(4), 0.0);
        assert!(
            changes.contains(&(LossLimitedBwe, DelayBasedLimited)),
            "{changes:?}"
        );
    }

    #[test]
    fn probe_control_is_told_when_overuse_begins_and_the_estimate_holds_still() {
        use BandwidthLimitedCause::*;
        let send_every = Duration::from_millis(4);
        let changes = causes_that_change_while_the_estimate_holds_still(send_every, None, 0.5);
        assert!(
            changes.contains(&(DelayBasedLimited, DelayBasedLimitedDelayIncreased)),
            "{changes:?}"
        );
    }

    /// Loss begins by lowering the estimate, while overuse is still its cause. The cause passes to
    /// loss when overuse ends with loss limiting the estimate, and then the estimate holds still.
    #[test]
    fn probe_control_is_told_when_loss_begins_and_the_estimate_holds_still() {
        use BandwidthLimitedCause::*;
        let send_every = Duration::from_millis(8);
        let changes = causes_that_change_while_the_estimate_holds_still(send_every, Some(5), 0.1);
        assert!(
            changes.contains(&(DelayBasedLimitedDelayIncreased, LossLimitedBwe)),
            "{changes:?}"
        );
    }

    /// A 6 Mbps sender of 1200-byte packets, with the remote reporting every packet up to the
    /// last it has received every 62 ms, and the report taking 55 ms back. `path` gives a
    /// packet's arrival at the remote from its send time, or `None` if the path drops it.
    /// `observe` sees the estimator every 100 us and returns true to stop.
    fn simulate_6_mbps(
        end: Duration,
        mut path: impl FnMut(Duration) -> Option<Duration>,
        mut observe: impl FnMut(Duration, &SendSideBandwidthEstimator) -> bool,
    ) {
        const SIZE: usize = 1200;
        let send_every = Duration::from_micros(1600);
        let report_every = Duration::from_millis(62);
        let back = Duration::from_millis(55);
        let tick = Duration::from_micros(100);

        let start = Instant::now();
        let at = |d: Duration| start + d;
        let desired = Bitrate::mbps(20);
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::mbps(10));

        // (id, sent, arrived at the remote)
        let mut sent: Vec<(u64, Duration, Option<Duration>)> = vec![];
        let mut next_send = Duration::ZERO;
        let mut next_report = report_every;
        // Reports on their way back: when they reach the sender, and the ids they cover.
        let mut in_flight: Vec<(Duration, std::ops::Range<usize>)> = vec![];
        let mut reported = 0;
        let mut next_timeout = Duration::ZERO;

        let mut t = Duration::ZERO;
        while t < end {
            if t >= next_send {
                sent.push((sent.len() as u64, t, path(t)));
                next_send += send_every;
            }
            if t >= next_report {
                let last = sent.iter().rposition(|p| p.2.is_some_and(|a| a <= t));
                if let Some(last) = last.filter(|&l| l >= reported) {
                    in_flight.push((t + back, reported..last + 1));
                    reported = last + 1;
                }
                next_report += report_every;
            }
            while in_flight.first().is_some_and(|r| r.0 <= t) {
                let (_, ids) = in_flight.remove(0);
                let records: Vec<_> = sent[ids]
                    .iter()
                    .map(|&(id, s, a)| {
                        TwccSendRecord::test_new(
                            TwccPacketId::new(id),
                            at(s),
                            SIZE,
                            at(t),
                            a.map(at),
                        )
                    })
                    .collect();
                bwe.update(records.iter(), false, at(t));
            }
            if t >= next_timeout {
                bwe.handle_timeout(desired, false, at(t));
                next_timeout = t + Duration::from_millis(25);
            }
            if observe(t, &bwe) {
                return;
            }
            t += tick;
        }
    }

    /// Packets of 1200 bytes sent at 4.8 Mbps. A test names the reports that come back.
    struct Replay {
        start: Instant,
        now: Instant,
        bwe: SendSideBandwidthEstimator,
        tx: TwccSendRegister,
        sent: u64,
        falls: u32,
    }

    impl Replay {
        /// The sequence number of packet 0. Those in the report wrap at packet 1636.
        const FIRST: u64 = 63_900;

        /// All of the first `received` packets arrive.
        fn new(received: u64) -> Self {
            let start = Instant::now();
            let mut replay = Self {
                start,
                now: start,
                bwe: SendSideBandwidthEstimator::new(Bitrate::mbps(12)),
                tx: TwccSendRegister::new(1000),
                sent: 0,
                falls: 0,
            };
            replay.received(0..received);
            replay
        }

        /// The sender gets a report of `packets`, 60 ms after it sent the last of them. Those in
        /// `lost` did not arrive, and the others did after 30 ms.
        fn report(&mut self, packets: Range<u64>, lost: Range<u64>) {
            let sent = |i: u64| Duration::from_millis(2) * i as u32;
            for i in self.sent..packets.end {
                let id = TwccPacketId::new(Self::FIRST + i);
                self.tx.register_seq(id, self.start + sent(i), 1200);
            }
            self.sent = self.sent.max(packets.end);

            let units = |i: u64| (sent(i) + Duration::from_millis(30)).as_micros() as u64 / 250;
            let reference = units(packets.start) / 256;
            let mut last = reference * 256;
            let mut twcc = Twcc {
                sender_ssrc: 1.into(),
                ssrc: 2.into(),
                base_seq: (Self::FIRST + packets.start) as u16,
                status_count: (packets.end - packets.start) as u16,
                reference_time: reference as u32,
                feedback_count: 0,
                chunks: [].into(),
                delta: [].into(),
            };
            for i in packets.clone() {
                let status = if lost.contains(&i) {
                    PacketStatus::NotReceived
                } else {
                    twcc.delta.push_back(Delta::Large((units(i) - last) as i16));
                    last = units(i);
                    PacketStatus::ReceivedLargeOrNegativeDelta
                };
                twcc.chunks.push_back(PacketChunk::Run(status, 1));
            }
            let mut buf = vec![0; 20_000];
            let len = twcc.write_to(&mut buf);
            let twcc = Twcc::try_from(&buf[4..len]).unwrap();

            self.now = self
                .now
                .max(self.start + sent(packets.end - 1) + Duration::from_millis(60));
            let before = self.estimate();
            let (is_new_outage, records) = self.tx.apply_report(twcc, self.now).unwrap();
            self.bwe.update(records, is_new_outage, self.now);
            self.falls += (self.estimate() < before) as u32;
        }

        fn received(&mut self, packets: Range<u64>) {
            for first in packets.clone().step_by(25) {
                self.report(first..(first + 25).min(packets.end), 0..0);
            }
        }

        /// A probe measured `bitrate`.
        fn probe(&mut self, bitrate: Bitrate) {
            let controller = &mut self.bwe.delay_controller;
            controller.update(&[], &[], None, Some(bitrate), self.now);
            self.bwe.loss_controller.set_probe_result(bitrate);
        }

        fn estimate(&self) -> Bitrate {
            self.bwe.last_estimate().unwrap()
        }

        fn acked(&self) -> Option<Bitrate> {
            self.bwe.acked_bitrate_estimator.current_estimate()
        }

        /// How many received and lost packets the loss controller holds.
        fn told(&self) -> (u64, u64) {
            self.bwe.loss_controller.packets_told()
        }

        #[track_caller]
        fn assert_estimate(&self, mbps: f64, cause: BandwidthLimitedCause) {
            let estimate = self.estimate().as_f64() / 1e6;
            assert!(
                (estimate - mbps).abs() < 0.01,
                "{estimate} Mbps, not {mbps}"
            );
            assert_eq!(self.bwe.bandwidth_limited_cause(), cause);
        }
    }

    /// Packets 1500 to 1899 are lost in an outage of 800 ms, at 4.8 Mbps. Reports tell of it in
    /// one piece or in several, in any order, once or twice, and after some of them a probe has
    /// raised the estimate. However they do, the estimate falls once, to 70 % of 4.8 Mbps, and the
    /// loss never limits it.
    #[test]
    fn an_outage_lowers_the_estimate_once_however_reports_tell_of_it() {
        // The report that shows the outage is the one before the probe.
        let cases: [(&[Range<u64>], &[Range<u64>]); 11] = [
            (&[1500..1901], &[]),
            (&[1500..1901], &[1500..1901, 1600..1901]),
            // It is in no report with all of its losses.
            (&[1500..1700, 1700..1901], &[]),
            (&[1500..1900, 1900..1901], &[]),
            (&[1500..1640, 1640..1760, 1760..1901], &[1500..1800]),
            // The first report that shows it names its end only.
            (&[1600..1901], &[1500..1901]),
            (&[1699..1700, 1700..1901], &[1500..1699]),
            // Too few packets over too short a time at first, then all of them.
            (&[1760..1901, 1500..1901], &[]),
            // The report of its end overtakes the one of its losses.
            (&[1900..1901, 1500..1900], &[]),
            // No report ever tells of the middle.
            (&[1500..1690, 1720..1901], &[]),
            (&[1720..1901], &[1500..1690]),
        ];

        for (first, later) in cases {
            let mut replay = Replay::new(1500);
            for packets in first {
                replay.report(packets.clone(), 1500..1900);
            }
            replay.assert_estimate(0.7 * 4.8, DelayBasedLimited);
            assert_eq!(replay.told().1, 0, "{first:?}");

            replay.probe(Bitrate::kbps(9_600));
            replay.falls = 0;
            for packets in later {
                replay.report(packets.clone(), 1500..1900);
            }
            replay.received(1901..2026);
            assert_eq!(replay.falls, 0, "{first:?}, then {later:?}");
            assert_eq!(replay.told().1, 0, "{first:?}, then {later:?}");
            assert!(replay.estimate() >= Bitrate::kbps(9_600));
            let cause = replay.bwe.bandwidth_limited_cause();
            assert_eq!(cause, DelayBasedLimited);
        }
    }

    /// Each of two outages lowers the estimate, also with one packet received between them.
    #[test]
    fn each_outage_lowers_the_estimate() {
        for between in [1, 500] {
            let mut replay = Replay::new(1500);
            replay.report(1500..1701, 1500..1700);
            replay.received(1701..1700 + between);
            replay.probe(Bitrate::kbps(9_600));
            replay.falls = 0;
            let second = 1700 + between;
            replay.report(second..second + 201, second..second + 200);
            assert_eq!(replay.falls, 1);
            let share = replay.estimate().as_f64() / replay.acked().unwrap().as_f64();
            assert!((share - 0.7).abs() < 1e-3, "{share}");
            assert_eq!(replay.told().1, 0);
        }

        // The report of the first comes after the one of the second.
        let mut replay = Replay::new(1500);
        replay.report(1800..2001, 1800..2000);
        replay.probe(Bitrate::kbps(9_600));
        replay.falls = 0;
        replay.report(1500..1800, 1500..1700);
        assert_eq!(replay.falls, 1);
        assert_eq!(replay.told().1, 0);
    }

    /// Ten seconds are lost, five times what the register holds. Reports name packets that it has
    /// dropped.
    #[test]
    fn an_outage_longer_than_the_register_lowers_the_estimate_once() {
        let mut replay = Replay::new(1500);
        for first in [1500, 3000, 5000, 5500] {
            let packets = if first == 1500 {
                1500..6501
            } else {
                first..6501
            };
            replay.report(packets, 1500..6500);
            assert_eq!(replay.falls, 1);
            replay.assert_estimate(0.7 * 4.8, DelayBasedLimited);
            assert_eq!(replay.told().1, 0);
        }
    }

    /// A packet of an outage arrives after it. It counts as received, and the report that tells of
    /// it names the losses after it again.
    #[test]
    fn a_late_packet_of_an_outage_counts_as_received() {
        let mut replay = Replay::new(1500);
        replay.report(1500..1901, 1500..1900);
        replay.received(1901..1951);
        let told = replay.told();
        replay.report(1700..1701, 0..0);
        assert_eq!(replay.told(), (told.0 + 1, 0));
        replay.report(1701..1901, 1701..1900);
        assert_eq!(replay.told(), (told.0 + 1, 0));
        assert_eq!(replay.falls, 1);
    }

    /// The outage is 318 ms long. A late packet divides it, and then no part of it is 300 ms long.
    /// What a report tells of it after that still belongs to it.
    #[test]
    fn an_outage_stays_one_when_a_late_packet_divides_it() {
        let mut replay = Replay::new(1500);
        replay.report(1500..1655, 1500..1660);
        replay.report(1656..1661, 1500..1660);
        replay.assert_estimate(0.7 * 4.8, DelayBasedLimited);
        replay.probe(Bitrate::kbps(9_600));
        replay.falls = 0;
        replay.report(1600..1601, 0..0);
        replay.report(1655..1656, 1655..1656);
        assert_eq!(replay.told().1, 0);
        assert_eq!(replay.falls, 0);
    }

    /// A report names more losses of a known outage. The real loss of which the loss controller was
    /// told since still counts.
    #[test]
    fn a_late_report_of_an_outage_clears_nothing() {
        let mut replay = Replay::new(1500);
        replay.report(1600..1901, 1500..1900);
        for first in (1901..2151).step_by(25) {
            replay.report(first..first + 25, first + 5..first + 10);
        }
        assert_eq!(replay.told().1, 50);
        replay.report(1500..1600, 1500..1600);
        assert_eq!(replay.told().1, 50);
    }

    /// All packets arrive, and the reports of 600 ms are lost. The first packet after them is lost
    /// too. That is no outage.
    #[test]
    fn missing_reports_are_no_outage() {
        let mut replay = Replay::new(1500);
        replay.report(1800..1850, 1800..1801);
        assert_eq!(replay.told().1, 1);
        assert!(replay.told().0 > 100, "{:?}", replay.told());
        replay.assert_estimate(12.0, DelayBasedLimited);
    }

    /// One packet in three is lost after an outage.
    #[test]
    fn loss_after_an_outage_limits_the_estimate() {
        let mut replay = Replay::new(1500);
        replay.report(1500..1901, 1500..1900);
        for i in (1901..2501).step_by(3) {
            replay.report(i..i + 3, i..i + 1);
        }
        assert_eq!(replay.bwe.bandwidth_limited_cause(), LossLimitedBwe);
        assert!(
            replay.estimate() < Bitrate::kbps(3_360),
            "{}",
            replay.estimate()
        );
    }

    /// Four packets in 25 are lost, and each report comes twice. The loss controller is told of
    /// each loss twice, as libwebrtc's is.
    #[test]
    fn loss_that_is_no_outage_counts_in_each_report() {
        let mut replay = Replay::new(1500);
        for first in (1500..1700).step_by(25) {
            replay.report(first..first + 25, first + 5..first + 9);
            replay.report(first..first + 25, first + 5..first + 9);
        }
        assert_eq!(replay.told().1, 8 * 4 * 2);
        assert_eq!(replay.bwe.bandwidth_limited_cause(), LossLimitedBwe);
        assert!(replay.falls > 0);
    }

    /// An outage starts right after the first packets. Until there is an acknowledged bitrate nothing
    /// but the loss lowers the estimate, so the loss counts.
    #[test]
    fn loss_counts_while_there_is_no_acknowledged_bitrate() {
        let mut replay = Replay::new(0);
        replay.report(0..5, 1..2);
        replay.report(5..220, 5..200);
        assert_eq!(replay.acked(), None);
        assert_eq!(replay.told().1, 1 + 195);
        assert_eq!(replay.bwe.bandwidth_limited_cause(), LossLimitedBwe);
    }

    /// The report of an outage comes after a reset, when the new estimator has counted real loss.
    /// The outage does not clear it.
    #[test]
    fn an_outage_from_before_a_reset_clears_nothing() {
        let mut replay = Replay::new(1500);
        replay.received(1900..1901);
        replay.bwe.reset(Bitrate::mbps(12));
        replay.tx.forget_outages();
        replay.received(1901..2301);
        for first in (2301..2551).step_by(25) {
            replay.report(first..first + 25, first + 5..first + 10);
        }
        assert!(replay.acked().is_some());
        assert_eq!(replay.told().1, 50);
        replay.report(1500..1901, 1500..1900);
        assert!(replay.told().1 >= 50, "{:?}", replay.told());
        assert_eq!(replay.bwe.bandwidth_limited_cause(), LossLimitedBwe);
    }

    /// A path that carries 6 Mbps steps down to 1.5 Mbps behind a 200 ms tail-drop queue, at a
    /// 110 ms round trip. The first decrease after the step is to under the path's new capacity:
    /// it is taken from the rate at which the remote received, not from the acknowledged bitrate,
    /// which still reads the old rate.
    #[test]
    fn first_decrease_after_a_step_down_is_under_the_new_capacity() {
        let one_way = Duration::from_millis(55);
        let step_at = Duration::from_secs(10);
        let after_step = Duration::from_micros(6400); // 1200 bytes at 1.5 Mbps
        let max_queue = Duration::from_millis(200);

        let mut queue_free_at = Duration::ZERO;
        let path = |t: Duration| {
            if t < step_at {
                return Some(t + one_way);
            }
            let free = queue_free_at.max(t);
            (free - t <= max_queue).then(|| {
                queue_free_at = free + after_step;
                queue_free_at + one_way
            })
        };

        let mut before_step = None;
        let mut first_cut = None;
        simulate_6_mbps(Duration::from_secs(12), path, |t, bwe| {
            let estimate = bwe.last_estimate().unwrap();
            if t < step_at {
                before_step = Some(estimate);
            } else if estimate.as_f64() < before_step.unwrap().as_f64() * 0.9 {
                first_cut = Some(estimate);
                return true;
            }
            false
        });

        let before_step = before_step.unwrap();
        let first_cut = first_cut.expect("the estimate never fell after the step");
        assert!(
            before_step > Bitrate::mbps(6),
            "estimate before the step: {before_step}"
        );
        assert!(
            first_cut <= Bitrate::kbps(1500),
            "first decrease after the step: {first_cut}"
        );
    }

    /// The same sender on a path with no capacity limit whose delay moves +-30 ms in straight
    /// lines between targets drawn every 100 ms, as the bench's relay draws jitter. Packets then
    /// arrive at no less than 1 / (1 + 0.6) of the rate they were sent, so the delay controller
    /// never has a received rate to decrease from.
    #[test]
    fn drifting_delay_never_gives_a_received_rate() {
        for seed in 1..=20u64 {
            // xorshift64*, for targets in [-30, 30] ms.
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut target = move || {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let r = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
                (r as f64 / (1u64 << 53) as f64) * 60.0 - 30.0
            };
            let tau = 100.0;
            let (mut from, mut to) = (target(), target());
            let mut segment = 0u64;
            let path = |t: Duration| {
                let ms = t.as_secs_f64() * 1000.0;
                while ms >= (segment + 1) as f64 * tau {
                    segment += 1;
                    from = to;
                    to = target();
                }
                let along = (ms - segment as f64 * tau) / tau;
                let offset = from + (to - from) * along;
                Some(t + Duration::from_secs_f64((55.0 + 30.0 + offset) / 1000.0))
            };

            simulate_6_mbps(Duration::from_secs(10), path, |t, bwe| {
                let rate = bwe.delay_controller.received_rate();
                assert_eq!(rate, None, "seed {seed}: a received rate at {t:?}");
                false
            });
        }
    }

    #[test]
    fn bitrate_targets_survive_estimator_reset() {
        let mut bwe = Bwe::new(Bitrate::kbps(300));
        bwe.set_bitrate(Bitrate::kbps(800), Bitrate::mbps(3));
        bwe.reset(Bitrate::kbps(200));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::kbps(800));
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(3));
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(200)));
    }

    #[test]
    fn delay_margin_survives_estimator_reset() {
        let mut bwe = Bwe::new(Bitrate::kbps(300));
        for enabled in [true, false] {
            bwe.set_delay_margin(enabled);
            bwe.reset(Bitrate::kbps(200));
            assert_eq!(bwe.delay_margin(), enabled);
        }
    }

    #[test]
    fn minimum_is_clamped_to_desired_and_can_be_cleared() {
        let mut bwe = Bwe::new(Bitrate::kbps(300));
        bwe.set_bitrate(Bitrate::mbps(2), Bitrate::mbps(1));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::mbps(1));
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(1));
        bwe.set_bitrate(Bitrate::ZERO, Bitrate::mbps(1));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::ZERO);
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(1));
    }
}
