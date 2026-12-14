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

/// Packets lost in a row are an outage of the path, and not a sign of too high a rate, when the
/// first and the last were sent at least this far apart. In a model of a 6 Mbps video sender the
/// longest such run without an outage was 29 ms where a queue overflowed and 166 ms with loss in
/// bursts, jitter and a rate cap. In an outage of 500 ms it was 483 ms.
const MIN_OUTAGE: Duration = Duration::from_millis(300);
/// An outage loses at least this many packets. A sender of few packets can lose two that are
/// [`MIN_OUTAGE`] apart by chance.
const MIN_OUTAGE_PACKETS: usize = 10;
/// The estimate after an outage, as a share of the acknowledged bitrate from before it. The path
/// may have come back with less capacity. A probe finds out if it has more.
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
        now: Instant,
    ) {
        self.bwe.update(records, now);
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
    /// The last packet sent of those acknowledged.
    last_acked: Option<TwccSeq>,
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
            last_acked: None,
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
    pub fn update<'t>(&mut self, records: impl Iterator<Item = &'t TwccSendRecord>, now: Instant) {
        let send_records: Vec<_> = records.collect();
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

        // The loss of an outage says nothing about the rate the path carries, so the loss
        // controller does not see it.
        let arrived = send_records
            .iter()
            .filter(|r| r.remote_recv_time().is_some());
        self.last_acked = self.last_acked.max(arrived.map(|r| r.seq()).max());
        let (counted, outage) = without_outages(&send_records, self.last_acked);
        if let Some(acked_bitrate) = acked_bitrate.filter(|_| outage) {
            delay_estimate = self
                .delay_controller
                .lower_estimate_to(acked_bitrate * ESTIMATE_AFTER_OUTAGE, now)
                .unwrap_or(delay_estimate);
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
            .update_bandwidth_estimate(&counted, delay_estimate);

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

/// The records of a report that the loss controller is told of, and whether the report shows an
/// outage that no earlier one did.
///
/// Reports can overlap. A loss that an earlier report told of is left out: it was counted then, or
/// it was part of an outage. An outage is over when a packet sent after it has arrived, up to
/// `last_acked`. `records` is in send order. It lacks the packets that an earlier report
/// acknowledged, and such a gap ends a run of losses too.
fn without_outages<'t>(
    records: &[&'t TwccSendRecord],
    last_acked: Option<TwccSeq>,
) -> (Vec<&'t TwccSendRecord>, bool) {
    let mut kept = Vec::with_capacity(records.len());
    let mut outage = false;

    let follows = |a: &&TwccSendRecord, b: &&TwccSendRecord| {
        a.remote_recv_time().is_none() && b.remote_recv_time().is_none() && *a.seq() + 1 == *b.seq()
    };
    // Each run of losses is a chunk, and so is each arrival.
    for run in records.chunk_by(follows) {
        let new = run.iter().filter(|r| !r.lost_before());
        if is_outage(run) && last_acked > run.last().map(|r| r.seq()) {
            outage |= new.count() > 0;
        } else {
            kept.extend(new);
        }
    }

    (kept, outage)
}

/// Whether `run`, packets lost in a row or one that arrived, is long enough for an outage.
fn is_outage(run: &[&TwccSendRecord]) -> bool {
    let (first, last) = (run[0], run[run.len() - 1]);
    let span = last
        .local_send_time()
        .saturating_duration_since(first.local_send_time());
    run.len() >= MIN_OUTAGE_PACKETS && span >= MIN_OUTAGE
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
    use super::*;
    use crate::rtp_::{TwccPacketId, TwccRecvRegister, TwccSendRegister};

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
            bwe.update(std::iter::empty(), now);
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
        bwe.update(std::iter::once(&record), now);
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
                bwe.update(records.iter(), now);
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
                bwe.update(records.iter(), now);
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
                bwe.update(records.iter(), at(t));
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

    /// The sequence numbers kept of a report of packets sent at the given times and received or
    /// not, and whether it shows an outage. `None` is a packet acknowledged before.
    fn kept(packets: &[Option<(u64, bool)>]) -> (Vec<u64>, bool) {
        let start = Instant::now();
        let ms = |ms| start + Duration::from_millis(ms);
        let records: Vec<_> = (0u64..)
            .zip(packets)
            .filter_map(|(id, packet)| {
                let (sent, received) = (*packet)?;
                let arrival = received.then_some(ms(sent + 55));
                let id = TwccPacketId::new(id);
                Some(TwccSendRecord::test_new(
                    id,
                    ms(sent),
                    1200,
                    ms(10_000),
                    arrival,
                ))
            })
            .collect();
        let arrived = records.iter().filter(|r| r.remote_recv_time().is_some());
        let last_acked = arrived.map(|r| r.seq()).max();
        let (kept, outage) = without_outages(&records.iter().collect::<Vec<_>>(), last_acked);
        (kept.iter().map(|r| *r.seq()).collect(), outage)
    }

    /// `n` packets lost in a row, the first at 100 ms and the last `span_ms` later.
    fn lost(n: u64, span_ms: u64) -> Vec<Option<(u64, bool)>> {
        (0..n)
            .map(|i| Some((100 + span_ms * i / (n - 1), false)))
            .collect()
    }

    #[test]
    fn an_outage_is_ten_packets_over_300_ms() {
        let report = |lost| [vec![Some((0, true))], lost, vec![Some((900, true))]].concat();

        assert_eq!(kept(&report(lost(10, 300))), (vec![0, 11], true));
        assert_eq!(kept(&report(lost(9, 300))), ((0..=10).collect(), false));
        assert_eq!(kept(&report(lost(10, 299))), ((0..=11).collect(), false));
    }

    #[test]
    fn a_packet_that_arrived_ends_a_run_of_losses() {
        let end = vec![Some((900, true))];
        for arrived in [Some((261, true)), None] {
            let mut report = [lost(18, 340), end.clone()].concat();
            assert_eq!(kept(&report), (vec![18], true));
            report[9] = arrived;
            let all = (0..=18).filter(|&i| i != 9 || arrived.is_some());
            assert_eq!(kept(&report), (all.collect(), false));
        }
        // An outage that ended in a packet acknowledged before.
        let report = [lost(18, 340), vec![None], end].concat();
        assert_eq!(kept(&report), (vec![19], true));
    }

    #[test]
    fn losses_outside_an_outage_count() {
        let before = vec![Some((0, false)), Some((10, true))];
        let after = [(900, true), (910, false), (920, true)].map(Some).to_vec();
        let (seqs, outage) = kept(&[before, lost(20, 400), after].concat());
        assert_eq!((seqs, outage), (vec![0, 1, 22, 23, 24], true));

        // Nothing has shown yet that these are over.
        let report = [vec![Some((0, true))], lost(20, 400)].concat();
        assert_eq!(kept(&report), ((0..=20).collect(), false));
    }

    /// A path that carries all that is sent loses everything for 700 ms, six times, with 2.3 s in
    /// between. The estimate falls to a share of what was delivered before, and loss never limits
    /// it.
    #[test]
    fn outages_lower_the_estimate_and_set_no_limit() {
        let one_way = Duration::from_millis(55);
        let first = Duration::from_secs(5);
        let down = |t: Duration| {
            t >= first
                && t < first + Duration::from_secs(18)
                && (t - first).as_millis() % 3000 < 700
        };
        let path = |t: Duration| (!down(t)).then_some(t + one_way);

        let mut before = Bitrate::ZERO;
        let mut falls = 0;
        simulate_6_mbps(Duration::from_secs(24), path, |t, bwe| {
            let state = bwe.loss_controller.loss_based_result().state;
            assert_eq!(state, LossControllerState::DelayBased, "at {t:?}");

            let estimate = bwe.last_estimate().unwrap();
            if estimate < before {
                falls += 1;
                let acked = bwe.acked_bitrate_estimator.current_estimate().unwrap();
                let share = estimate.as_f64() / acked.as_f64();
                // A timeout at the same moment can already have raised it by a step.
                let over = share / ESTIMATE_AFTER_OUTAGE - 1.0;
                assert!(
                    (-1e-6..0.001).contains(&over),
                    "{estimate}, {acked} at {t:?}"
                );
                assert!(acked > Bitrate::kbps(5_500), "{acked} at {t:?}");
            }
            before = estimate;
            false
        });
        assert_eq!(falls, 6);
    }

    /// After an outage the path drops one packet in three. That loss limits the estimate.
    #[test]
    fn loss_after_an_outage_still_limits_the_estimate() {
        let one_way = Duration::from_millis(55);
        let outage = Duration::from_millis(5_000)..Duration::from_millis(5_700);
        let path = |t: Duration| {
            let lost = outage.contains(&t) || t >= outage.end && t.as_micros() / 1600 % 3 == 0;
            (!lost).then_some(t + one_way)
        };

        let mut limited = false;
        simulate_6_mbps(Duration::from_secs(8), path, |_, bwe| {
            let state = bwe.loss_controller.loss_based_result().state;
            limited = state == LossControllerState::Decreasing;
            limited
        });
        assert!(limited);
    }

    /// Send `packets` of them, one every 1.5 ms, through the registers of both sides. The remote
    /// reports every 60 ms. `arrival` gives when a packet arrives, or `None` if the path drops it,
    /// and `back` how long a report takes, from the time it was sent. `observe` sees the estimator
    /// after each report. The packets in `probe` are a probe: they are twice as large, so sent at
    /// 12.8 Mbps instead of 6.4.
    fn simulate_registers(
        packets: u64,
        probe: std::ops::Range<u64>,
        arrival: impl Fn(u64) -> Option<Duration>,
        back: impl Fn(Duration) -> Duration,
        mut observe: impl FnMut(Duration, &SendSideBandwidthEstimator),
    ) {
        let start = Instant::now();
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::mbps(12));
        let config = ProbeClusterConfig::new(1.into(), Bitrate::mbps(12), ProbeKind::Initial);
        bwe.probe_estimator.probe_start(config, start);
        let mut tx = TwccSendRegister::new(1000);
        let mut rx = TwccRecvRegister::new(1000);
        let mut arrivals: Vec<_> = (0..packets)
            .filter_map(|i| Some((arrival(i)?, i)))
            .collect();
        arrivals.sort();
        let mut arrivals = arrivals.into_iter().peekable();
        let mut in_flight = vec![];

        for tick in 0..packets * 3 {
            let t = Duration::from_micros(tick * 500);
            if tick % 3 == 0 {
                let i = tick / 3;
                let (id, size) = if probe.contains(&i) {
                    (TwccPacketId::with_cluster(i, config.cluster()), 2400)
                } else {
                    (TwccPacketId::new(i), 1200)
                };
                tx.register_seq(id, start + t, size);
            }
            while let Some((at, i)) = arrivals.next_if(|a| a.0 <= t) {
                rx.update_seq(i.into(), start + at);
            }
            if tick % 120 == 0 {
                in_flight.extend(rx.build_report(1200).map(|report| (t + back(t), report)));
            }
            while let Some(i) = in_flight.iter().position(|r| r.0 <= t) {
                let (_, report) = in_flight.remove(i);
                bwe.update(tx.apply_report(report, start + t).unwrap(), start + t);
                observe(t, &bwe);
            }
        }
    }

    /// One packet in 22 is lost, and a packet from before the losses arrives 390 ms late. The
    /// report that tells of it goes over the losses again, and over the arrivals between them.
    #[test]
    fn losses_far_apart_are_no_outage_when_reports_overlap() {
        let ms = Duration::from_millis;
        let arrival = |i: u64| {
            let sent = Duration::from_micros(i * 1500);
            match i {
                2001 => Some(sent + ms(55 + 390)),
                2005..=2225 if (i - 2005) % 22 == 0 => None,
                _ => Some(sent + ms(55)),
            }
        };

        let mut before = None;
        simulate_registers(
            2600,
            0..0,
            arrival,
            |_| ms(55),
            |t, bwe| {
                let estimate = bwe.last_estimate().unwrap();
                let before = *before.get_or_insert(estimate);
                assert!(estimate >= before, "{estimate} after {before} at {t:?}");
            },
        );
    }

    /// Packets 2000 to 2439 are lost in an outage of 660 ms, but for the one in the middle, which
    /// arrives long after it. The report that tells of it covers only the second half of the outage
    /// again. The loss controller is told of no loss, and the estimate does not fall a second time.
    #[test]
    fn a_report_of_part_of_an_outage_does_not_count_it() {
        let ms = Duration::from_millis;
        let arrival = |i: u64| {
            let sent = Duration::from_micros(i * 1500);
            match i {
                2220 => Some(ms(4200)),
                2000..=2439 => None,
                _ => Some(sent + ms(55)),
            }
        };

        let (mut before, mut falls, mut told) = (Bitrate::ZERO, 0, 0);
        simulate_registers(
            3600,
            0..0,
            arrival,
            |_| ms(55),
            |_, bwe| {
                let estimate = bwe.last_estimate().unwrap();
                falls += (estimate < before) as u32;
                before = estimate;
                told = told.max(bwe.loss_controller.packets_told().1);
            },
        );
        assert_eq!((falls, told), (1, 0));
    }

    /// Packets 2000 to 2219 are lost in an outage of 330 ms, and the estimate falls. A probe raises
    /// it again, and then a packet from before the outage arrives. The report that tells of it goes
    /// over the outage again, and the estimate does not fall a second time.
    #[test]
    fn an_outage_told_of_again_does_not_lower_the_estimate() {
        let ms = Duration::from_millis;
        let arrival = |i: u64| {
            let sent = Duration::from_micros(i * 1500);
            match i {
                1998 => Some(ms(4200)),
                1999 => Some(ms(3390)),
                2000..=2219 => None,
                _ => Some(sent + ms(55)),
            }
        };

        let mut before = Bitrate::ZERO;
        let mut falls = vec![];
        simulate_registers(
            3200,
            2400..2420,
            arrival,
            |_| ms(55),
            |t, bwe| {
                let estimate = bwe.last_estimate().unwrap();
                if estimate < before {
                    falls.push((t, before, estimate));
                }
                before = estimate;
            },
        );
        assert_eq!(falls.len(), 1, "{falls:?}");
        assert!(falls[0].0 < ms(3600), "{falls:?}");
        assert!(before > Bitrate::mbps(12), "{before}");
    }

    /// The last packet lost in an outage of 660 ms was only late. The report that tells of its
    /// arrival overtakes the one that tells of the outage, which then ends in packets that were
    /// acknowledged before. A report by [`TwccRecvRegister`] begins at a packet that arrived, so
    /// the outage is in one only because a packet sent before it arrives after it.
    #[test]
    fn an_outage_sets_no_limit_when_reports_are_reordered() {
        let ms = Duration::from_millis;
        let arrival = |i: u64| {
            let sent = Duration::from_micros(i * 1500);
            match i {
                1999 => Some(ms(3716)),
                2000..=2438 => None,
                2439 => Some(sent + ms(55 + 10)),
                _ => Some(sent + ms(55)),
            }
        };

        for overtaken in [false, true] {
            let back = |t| ms(if overtaken && t == ms(3720) { 125 } else { 55 });
            simulate_registers(3600, 0..0, arrival, back, |t, bwe| {
                let state = bwe.loss_controller.loss_based_result().state;
                assert_eq!(state, LossControllerState::DelayBased, "at {t:?}");
                assert_eq!(bwe.loss_controller.packets_told().1, 0, "at {t:?}");
            });
        }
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
