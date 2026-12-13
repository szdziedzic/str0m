use std::collections::VecDeque;
use std::ops::RangeInclusive;
use std::time::{Duration, Instant};

use super::super::macros::{log_trendline_estimate, log_trendline_modified_trend};

use super::super::BandwidthUsage;
use super::super::time::{TimeDelta, Timestamp};
use super::arrival_group::InterGroupDelayDelta;

const SMOOTHING_COEF: f64 = 0.9;
const OVER_USE_THRESHOLD_DEFAULT_MS: f64 = 12.5;
const OVER_USE_TIME_THRESHOLD: Duration = Duration::from_millis(10);
const MAX_ADOPT_OFFSET_MS: f64 = 15.0;
const THRESHOLD_GAIN: f64 = 4.0;

const K_UP: f64 = 0.0087;
const K_DOWN: f64 = 0.039;

const DELAY_COUNT_RANGE: RangeInclusive<usize> = 60..=1000;

/// With the delay margin on: how far back the delay's floor is taken from.
const FLOOR_WINDOW_MS: f64 = 10_000.0;
/// With the delay margin on: how far back the delay's largest fall is taken from.
const FALL_WINDOW_MS: f64 = 1_000.0;
/// With the delay margin on: how far back the delay must have fallen twice for its falls to count
/// as drift. Longer than `FALL_WINDOW_MS`, so that a drift whose last second holds one long fall
/// still counts.
const DRIFT_WINDOW_MS: f64 = 2_000.0;
/// With the delay margin on: each of those two falls, and the rise between them, is at least this
/// part of the largest fall.
const DRIFT_FALL: f64 = 0.5;
/// With the delay margin on: overuse needs the delay above its floor by at least this many times
/// its largest fall.
const FALL_MARGIN: f64 = 2.0;
/// With the delay margin on: an observation received more than this after the newest one is
/// forgotten. Reordering makes far smaller steps back in receive time. A larger one comes from a
/// receive time that was reported wrongly, or from a receiver's clock that was set back.
const MAX_STEP_BACK_MS: f64 = 1_000.0;

pub struct TrendlineEstimator {
    /// The window size in packets
    window_size: usize,

    /// The first instant we saw, used as zero point.
    zero_time: Option<Timestamp>,

    /// The history of observed delay variations.
    history: VecDeque<Timing>,

    /// The total number of observed delay variations.
    num_delay_variations: usize,

    /// Accumulated delay.
    accumulated_delay: f64,

    /// Last smoothed delay.
    smoothed_delay: f64,

    /// The adaptive delay threshold.
    delay_threshold: f64,

    /// Previous trend
    previous_trend: f64,

    /// If we are overusing, this contains data about the overuse.
    overuse: Option<Overuse>,

    /// The last time we updated the adaptive threshold.
    last_threshold_update: Option<Instant>,

    /// Our current hypothesis about the bandwidth usage.
    hypothesis: BandwidthUsage,

    /// Whether overuse also needs the delay to have left its recent range; see
    /// [`Self::set_delay_margin`].
    delay_margin: bool,

    /// While `delay_margin` is set: the remote receive time and the delay of each observation in
    /// about the last `FLOOR_WINDOW_MS`, in the order they were observed.
    levels: VecDeque<(f64, f64)>,
}

impl TrendlineEstimator {
    pub fn new(window_size: usize) -> Self {
        Self {
            window_size,
            zero_time: None,
            history: VecDeque::default(),
            num_delay_variations: 0,
            accumulated_delay: 0.0,
            smoothed_delay: 0.0,
            delay_threshold: OVER_USE_THRESHOLD_DEFAULT_MS,
            previous_trend: 0.0,
            overuse: None,
            last_threshold_update: None,
            hypothesis: BandwidthUsage::Normal,
            delay_margin: false,
            levels: VecDeque::default(),
        }
    }

    /// Sets whether overuse also needs the delay to have left its recent range: to be above its
    /// least value in the last `FLOOR_WINDOW_MS` by at least `FALL_MARGIN` times its largest
    /// fall within the last `FALL_WINDOW_MS`.
    ///
    /// A path whose delay drifts, such as Wi-Fi or a cellular link, raises the trend for as long
    /// as a drift rises, as a queue does. A drift falls again and again within a range; a queue
    /// falls once, when the sender backs off and it drains. So the margin applies only while the
    /// delay falls repeatedly: at least twice in the last `DRIFT_WINDOW_MS`, with a rise between.
    /// Otherwise overuse is read as with the margin off.
    pub fn set_delay_margin(&mut self, enabled: bool) {
        self.delay_margin = enabled;
        if !enabled {
            self.levels.clear();
        }
    }

    /// The setting of [`Self::set_delay_margin`].
    pub fn delay_margin(&self) -> bool {
        self.delay_margin
    }

    pub fn add_delay_observation(&mut self, delay_variation: InterGroupDelayDelta, now: Instant) {
        if self.history.is_empty() {
            self.do_add_to_history(delay_variation, now);
            return;
        }

        self.do_add_to_history(delay_variation, now);
        while self.history.len() > self.window_size {
            let _ = self.history.pop_front();
        }

        if self.history.len() == self.window_size {
            assert!(
                self.history
                    .iter()
                    .zip(self.history.iter().skip(1))
                    .fold(true, |acc, (a, b)| {
                        acc && a.remote_recv_time_ms <= b.remote_recv_time_ms
                    }),
                "Out of order history {:?}",
                self.history
            );
            self.update_trendline(delay_variation, now);
        }
    }

    pub fn hypothesis(&self) -> BandwidthUsage {
        self.hypothesis
    }

    fn do_add_to_history(&mut self, variation: InterGroupDelayDelta, now: Instant) {
        let last_remote_recv_time = Timestamp::from(variation.last_remote_recv_time);

        let zero_time = *self.zero_time.get_or_insert(last_remote_recv_time);

        let delay_delta = variation.arrival_delta.as_secs_f64() * 1000.0
            - variation.send_delta.as_secs_f64() * 1000.0;

        self.num_delay_variations += 1;
        self.num_delay_variations = self.num_delay_variations.min(*DELAY_COUNT_RANGE.end());
        self.accumulated_delay += delay_delta;
        self.smoothed_delay =
            self.smoothed_delay * SMOOTHING_COEF + (1.0 - SMOOTHING_COEF) * self.accumulated_delay;

        let remote_recv_time = last_remote_recv_time - zero_time;
        let remote_recv_time_ms = remote_recv_time.as_secs_f64() * 1000.0;
        if self.delay_margin {
            // An entry from far ahead would stay at the front until receive times catch up with
            // it, and keep every later entry behind it.
            self.levels
                .retain(|(t, _)| *t <= remote_recv_time_ms + MAX_STEP_BACK_MS);
            self.levels
                .push_back((remote_recv_time_ms, self.accumulated_delay));
            // Trimmed from the front in the order observed: a group observed out of remote time
            // order leaves no earlier than the group observed before it.
            while self
                .levels
                .front()
                .is_some_and(|(t, _)| *t < remote_recv_time_ms - FLOOR_WINDOW_MS)
            {
                self.levels.pop_front();
            }
        }
        let timing = Timing {
            at: now,
            remote_recv_time_ms,
            smoothed_delay_ms: self.smoothed_delay,
        };

        let pos = self
            .history
            .iter()
            .rev()
            .position(|p| p.remote_recv_time_ms <= timing.remote_recv_time_ms)
            .unwrap_or(self.history.len());

        // we expect pos to be 0 more often than not
        self.history.insert(self.history.len() - pos, timing);
    }

    fn update_trendline(&mut self, variation: InterGroupDelayDelta, now: Instant) -> Option<()> {
        let trend = self.linear_fit().unwrap_or(self.previous_trend);
        trace!("Computed trend {:?}", trend);
        log_trendline_estimate!(trend);

        self.detect(trend, variation, now);

        Some(())
    }

    fn linear_fit(&self) -> Option<f64> {
        // Simple linear regression to compute slope.
        assert!(self.history.len() > 2);

        let (sum_x, sum_y) = self.history.iter().fold((0.0, 0.0), |acc, t| {
            (acc.0 + t.remote_recv_time_ms, acc.1 + t.smoothed_delay_ms)
        });

        let avg_x = sum_x / self.history.len() as f64;
        let avg_y = sum_y / self.history.len() as f64;

        let (numerator, denomenator) = self.history.iter().fold((0.0, 0.0), |acc, t| {
            let x = t.remote_recv_time_ms;
            let y = t.smoothed_delay_ms;

            let numerator = acc.0 + (x - avg_x) * (y - avg_y);
            let denomenator = acc.1 + (x - avg_x).powi(2);

            (numerator, denomenator)
        });

        if denomenator == 0.0 {
            return None;
        }

        Some(numerator / denomenator)
    }

    fn detect(&mut self, trend: f64, variation: InterGroupDelayDelta, now: Instant) {
        if self.num_delay_variations < 2 {
            self.update_hypothesis(BandwidthUsage::Normal);
            return;
        }

        let modified_trend = self.num_delay_variations.min(*DELAY_COUNT_RANGE.start()) as f64
            * trend
            * THRESHOLD_GAIN;

        log_trendline_modified_trend!(modified_trend, self.delay_threshold);

        if modified_trend > self.delay_threshold && self.delay_left_its_range() {
            let overuse = match &mut self.overuse {
                Some(o) => {
                    o.time_overusing += variation.send_delta;
                    o
                }
                None => {
                    let new_overuse = Overuse {
                        count: 0,
                        // Initialize the timer. Assume that we've been
                        // over-using half of the time since the previous
                        // sample.
                        time_overusing: variation.send_delta / 2,
                    };
                    self.overuse = Some(new_overuse);

                    self.overuse.as_mut().unwrap()
                }
            };

            overuse.count += 1;
            trace!(
                timeoverusing = ?overuse.time_overusing,
                trend,
                previous_trend = self.previous_trend,
                "Trendline Estimator: Maybe overusing"
            );

            if overuse.time_overusing > OVER_USE_TIME_THRESHOLD
                && overuse.count > 1
                && trend > self.previous_trend
            {
                self.overuse = None;

                self.update_hypothesis(BandwidthUsage::Overuse);
            }
        } else if modified_trend < -self.delay_threshold {
            self.overuse = None;
            self.update_hypothesis(BandwidthUsage::Underuse);
        } else {
            self.overuse = None;
            self.update_hypothesis(BandwidthUsage::Normal);
        }

        self.previous_trend = trend;
        self.update_threshold(modified_trend, now);
    }

    /// Whether the newest delay has left the range it drifts in. Always true with the margin off,
    /// and while the delay does not drift; see [`Self::falls_repeatedly`].
    fn delay_left_its_range(&self) -> bool {
        let Some(&(newest_t, newest)) = self.levels.back() else {
            return true;
        };
        let mut floor = f64::INFINITY;
        let mut highest = f64::NEG_INFINITY;
        // The most the delay dropped from one observation to a later one.
        let mut fall: f64 = 0.0;
        for &(t, delay) in &self.levels {
            floor = floor.min(delay);
            if t >= newest_t - FALL_WINDOW_MS {
                highest = highest.max(delay);
                fall = fall.max(highest - delay);
            }
        }
        newest - floor >= FALL_MARGIN * fall
            || !self.falls_repeatedly(newest_t - DRIFT_WINDOW_MS, DRIFT_FALL * fall)
    }

    /// Whether the delay has fallen by at least `least`, risen by as much and fallen by as much
    /// again since `from_ms`. A drifting delay does; a queue that drains once does not.
    fn falls_repeatedly(&self, from_ms: f64, least: f64) -> bool {
        let recent = self.levels.iter().filter(|(t, _)| *t >= from_ms);
        let mut falls = 0;
        let mut falling = false;
        // The highest delay since the last fall ended, or the lowest since it began.
        let mut turn = f64::NEG_INFINITY;
        for &(_, delay) in recent {
            if falling {
                turn = turn.min(delay);
                if delay - turn >= least {
                    falling = false;
                    turn = delay;
                }
            } else {
                turn = turn.max(delay);
                if turn - delay >= least {
                    falling = true;
                    turn = delay;
                    falls += 1;
                }
            }
        }
        falls >= 2
    }

    fn update_threshold(&mut self, modified_trend: f64, now: Instant) {
        if self.last_threshold_update.is_none() {
            self.last_threshold_update = Some(now);
        }
        let abs_modified_trend = modified_trend.abs();

        if abs_modified_trend > self.delay_threshold + MAX_ADOPT_OFFSET_MS {
            // Avoid adapting the threshold to big latency spikes, caused e.g.,
            // by a sudden capacity drop.
            self.last_threshold_update = Some(now);
            return;
        }

        let k = if abs_modified_trend < self.delay_threshold {
            K_DOWN
        } else {
            K_UP
        };
        let time_delta = now
            .saturating_duration_since(
                self.last_threshold_update
                    .expect("last_threshold_update must have been set"),
            )
            .as_millis() as f64;
        self.delay_threshold +=
            k * (abs_modified_trend - self.delay_threshold) * time_delta.min(100.0);
        self.last_threshold_update = Some(now);
        self.delay_threshold = self.delay_threshold.clamp(6.0, 600.0);

        trace!(
            "Adaptive delay variation threshold changed to: {}",
            self.delay_threshold
        );
    }

    fn update_hypothesis(&mut self, new_hypothesis: BandwidthUsage) {
        if self.hypothesis == new_hypothesis {
            return;
        }

        trace!("TrendLineEstimator: Setting hypothesis to {new_hypothesis}");
        self.hypothesis = new_hypothesis;
    }
}

#[derive(Debug)]
struct Timing {
    #[allow(unused)]
    at: Instant,
    remote_recv_time_ms: f64,
    smoothed_delay_ms: f64,
}

struct Overuse {
    count: usize,
    time_overusing: TimeDelta,
}

#[cfg(test)]
mod test {
    use super::super::super::AckedPacket;
    use super::super::arrival_group::ArrivalGroupAccumulator;
    use super::*;
    use crate::rtp_::DataSize;
    use std::time::{Duration, Instant};

    #[test]
    fn test_window_size_limit() {
        let now = Instant::now();
        let remote_recv_time_base = Instant::now();
        let mut estimator = TrendlineEstimator::new(20);

        estimator.add_delay_observation(
            delay_variation(duration_ms(1), duration_ms(1), remote_recv_time_base),
            now,
        );

        for _ in 0..25 {
            estimator.add_delay_observation(
                delay_variation(
                    duration_ms(11),
                    duration_ms(1),
                    remote_recv_time_base + duration_ms(350),
                ),
                now + duration_ms(500),
            );
        }

        assert_eq!(estimator.history.len(), 20);
    }

    #[test]
    fn test_overuse() {
        let now = Instant::now();
        let remote_recv_time_base = Instant::now();
        let mut estimator = TrendlineEstimator::new(20);

        for g in 0..5 {
            for i in 0..5 {
                estimator.add_delay_observation(
                    delay_variation(
                        duration_ms(1),
                        duration_ms(1),
                        remote_recv_time_base + Duration::from_micros(5_000 * g + i * 40),
                    ),
                    now + duration_ms(g * 100),
                );
            }
        }

        assert_eq!(estimator.hypothesis(), BandwidthUsage::Normal);
        assert_eq!(estimator.history.len(), 20);

        estimator.add_delay_observation(
            delay_variation(
                duration_ms(17),
                duration_ms(5),
                remote_recv_time_base + Duration::from_micros(25_000),
            ),
            now + duration_ms(600),
        );
        assert_eq!(
            estimator.hypothesis(),
            BandwidthUsage::Normal,
            "After getting an initial increasing delay the hypothesis should remain at normal"
        );

        estimator.add_delay_observation(
            delay_variation(
                duration_ms(18),
                duration_ms(5),
                remote_recv_time_base + Duration::from_micros(25_140),
            ),
            now + duration_ms(600),
        );
        assert_eq!(
            estimator.hypothesis(),
            BandwidthUsage::Normal,
            "After getting an a second increasing delay the hypothesis should remain at normal \
            because we the time overusing threshold hasn't been reached yet"
        );

        estimator.add_delay_observation(
            delay_variation(
                duration_ms(22),
                duration_ms(8),
                remote_recv_time_base + Duration::from_micros(25_250),
            ),
            now + duration_ms(600),
        );
        assert_eq!(
            estimator.hypothesis(),
            BandwidthUsage::Overuse,
            "After getting a third increasing delay the hypothesis should move to over because \
            we have been overusing for more than 10ms"
        );
    }

    /// One-way delay, in ms, that drifts in straight lines between targets in -30..=30 ms, a new
    /// target every 100 ms, as Wi-Fi does.
    fn drift(t_ms: f64) -> f64 {
        let target = |n: u64| {
            // A fixed pseudo-random sequence, so the test is the same on every run.
            let mut x = n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            (x % 61) as f64 - 30.0
        };
        let n = (t_ms / 100.0) as u64;
        let f = (t_ms - n as f64 * 100.0) / 100.0;
        target(n) + (target(n + 1) - target(n)) * f
    }

    /// Feeds one observation per 60 fps frame from `from_ms` to `to_ms`, each frame's one-way
    /// delay being `delay(t)`, and returns the times at which the hypothesis was overuse.
    fn feed(
        estimator: &mut TrendlineEstimator,
        base: Instant,
        from_ms: f64,
        to_ms: f64,
        delay: impl Fn(f64) -> f64,
    ) -> Vec<f64> {
        let frame = 1000.0 / 60.0;
        let mut overuse = vec![];
        let mut t = from_ms;
        while t < to_ms {
            let (prev, now) = (delay(t - frame), delay(t));
            let recv = base + Duration::from_micros(((t + now) * 1000.0) as u64);
            estimator.add_delay_observation(
                InterGroupDelayDelta {
                    send_delta: Duration::from_micros((frame * 1000.0) as u64).into(),
                    arrival_delta: Duration::from_micros(((frame + now - prev) * 1000.0) as u64)
                        .into(),
                    last_remote_recv_time: recv,
                },
                recv,
            );
            if estimator.hypothesis() == BandwidthUsage::Overuse {
                overuse.push(t);
            }
            t += frame;
        }
        overuse
    }

    fn with_margin(enabled: bool) -> TrendlineEstimator {
        let mut estimator = TrendlineEstimator::new(20);
        estimator.set_delay_margin(enabled);
        estimator
    }

    /// The time of the first overuse at or after `from_ms`, less `from_ms`.
    fn first_after(overuse: &[f64], from_ms: f64) -> Option<f64> {
        overuse
            .iter()
            .find(|t| **t >= from_ms)
            .map(|t| (t - from_ms).round())
    }

    #[test]
    fn delay_that_drifts_inside_a_band_is_not_overuse() {
        let base = Instant::now() + Duration::from_secs(1);
        let delay = |t| 100.0 + drift(t);
        let without = feed(&mut with_margin(false), base, 1000.0, 61_000.0, delay);
        let with = feed(&mut with_margin(true), base, 1000.0, 61_000.0, delay);
        // 3,600 observations.
        assert!(without.len() > 500, "without the margin: {}", without.len());
        assert!(with.len() <= 36, "with the margin: {}", with.len());
    }

    #[test]
    fn a_queue_that_builds_on_a_drifting_delay_is_overuse_within_300_ms() {
        let base = Instant::now() + Duration::from_secs(1);
        // From 30 s, 6 Mbps into a 4 Mbps link: the queue grows by 0.5 ms each ms.
        let delay = |t: f64| 100.0 + drift(t) + (t - 30_000.0).max(0.0) * 0.5;
        let overuse = feed(&mut with_margin(true), base, 1000.0, 31_000.0, delay);
        let first = first_after(&overuse, 30_000.0);
        assert!(
            first.is_some_and(|ms| ms <= 300.0),
            "{first:?} ms after the queue"
        );
    }

    #[test]
    fn a_slow_queue_on_a_drifting_delay_is_overuse_within_1_s() {
        let base = Instant::now() + Duration::from_secs(1);
        // From 30 s, 6 Mbps into a 5.4 Mbps link: the queue grows by 0.11 ms each ms.
        let delay = |t: f64| 100.0 + drift(t) + (t - 30_000.0).max(0.0) * 0.11;
        let overuse = feed(&mut with_margin(true), base, 1000.0, 33_000.0, delay);
        let first = first_after(&overuse, 30_000.0);
        assert!(
            first.is_some_and(|ms| ms <= 1000.0),
            "{first:?} ms after the queue"
        );
    }

    #[test]
    fn a_queue_that_keeps_growing_on_a_drifting_delay_stays_overuse() {
        let base = Instant::now() + Duration::from_secs(1);
        // From 30 s the queue grows by 0.03 ms each ms. Within a second, the drift hides it;
        // over 10 s it is 300 ms.
        let delay = |t: f64| 100.0 + drift(t) + (t - 30_000.0).max(0.0) * 0.03;
        let count = |enabled| {
            let overuse = feed(&mut with_margin(enabled), base, 1000.0, 40_000.0, delay);
            overuse.iter().filter(|t| **t >= 30_000.0).count()
        };
        let (without, with) = (count(false), count(true));
        assert!(
            with * 2 >= without,
            "overuse at {with} observations, {without} without"
        );
    }

    #[test]
    fn delay_that_never_falls_is_read_as_without_the_margin() {
        let base = Instant::now() + Duration::from_secs(1);
        // A queue built at 0.5 ms each ms from 20 s to `held` ms above the base, held until
        // `rise_at`, then rising by `slope` ms each ms; and a 15 s ramp.
        let held = |held: f64, rise_at: f64, slope: f64| {
            move |t: f64| {
                let built = ((t - 20_000.0).max(0.0) * 0.5).min(held);
                100.0 + built + (t - rise_at).max(0.0) * slope
            }
        };
        let ramp = |t: f64| 100.0 + (t - 20_000.0).clamp(0.0, 15_000.0) * 0.1;
        let cases: [(&str, Box<dyn Fn(f64) -> f64>, f64); 4] = [
            (
                "80 ms held 6 s, then 0.1",
                Box::new(held(80.0, 26_160.0, 0.1)),
                26_160.0,
            ),
            (
                "80 ms held 6 s, then 0.05",
                Box::new(held(80.0, 26_160.0, 0.05)),
                26_160.0,
            ),
            (
                "150 ms held 7 s, then 0.2",
                Box::new(held(150.0, 27_300.0, 0.2)),
                27_300.0,
            ),
            ("a 15 s ramp of 0.1, 12 s in", Box::new(ramp), 32_000.0),
        ];
        for (name, delay, rise_at) in cases {
            let without = feed(&mut with_margin(false), base, 1000.0, 40_000.0, &delay);
            let with = feed(&mut with_margin(true), base, 1000.0, 40_000.0, &delay);
            assert!(
                first_after(&without, rise_at).is_some(),
                "{name}: no overuse"
            );
            assert_eq!(with, without, "{name}");
        }
    }

    #[test]
    fn a_queue_that_drains_once_is_read_as_without_the_margin() {
        let base = Instant::now() + Duration::from_secs(1);
        // A queue builds to `peak` ms at 0.5 ms each ms from 20 s, drains at 0.8 ms each ms, as
        // after the sender backs off, and `pause` ms later builds again at `slope`.
        for (peak, pause, slope) in [
            (100.0, 0.0, 0.1),
            (100.0, 300.0, 0.1),
            (100.0, 700.0, 0.1),
            (50.0, 0.0, 0.1),
            (100.0, 0.0, 0.5),
            (200.0, 0.0, 0.1),
        ] {
            let full = 20_000.0 + peak / 0.5;
            let again = full + peak / 0.8 + pause;
            let delay = |t: f64| {
                let first = ((t - 20_000.0).max(0.0) * 0.5).min(peak);
                let drained = ((t - full).max(0.0) * 0.8).min(peak);
                100.0 + first - drained + (t - again).max(0.0) * slope
            };
            let without = feed(&mut with_margin(false), base, 1000.0, 23_000.0, delay);
            let with = feed(&mut with_margin(true), base, 1000.0, 23_000.0, delay);
            let name = format!("{peak} ms, {pause} ms, {slope}");
            assert!(first_after(&without, again).is_some(), "{name}: no overuse");
            assert_eq!(with, without, "{name}");
        }
    }

    #[test]
    fn the_margin_holds_at_its_edges() {
        let left = |levels: &[(f64, f64)]| {
            let mut estimator = with_margin(true);
            estimator.levels.extend(levels);
            estimator.delay_left_its_range()
        };
        let with_newest = |levels: &[(f64, f64)], t: f64, delay: f64| {
            let mut levels = levels.to_vec();
            levels.push((t, delay));
            left(&levels)
        };

        // Two falls of 20: twice that above the floor.
        let drift = [(0., 0.), (100., 20.), (200., 0.), (300., 20.), (400., 0.)];
        assert!(with_newest(&drift, 500., 40.));
        assert!(!with_newest(&drift, 500., 39.));

        // Falls of 40, then of 10 in the last second: twice 10.
        let calmer = [
            (0., 0.),
            (100., 40.),
            (200., 0.),
            (300., 40.),
            (400., 0.),
            (1400., 10.),
            (1500., 0.),
            (1600., 10.),
            (1700., 0.),
        ];
        assert!(with_newest(&calmer, 1800., 20.));
        assert!(!with_newest(&calmer, 1800., 19.));

        // The other of two falls at the edge of the drift window, and just out of it.
        let two_falls = |t: f64| [(t, 20.), (t + 100., 0.), (2300., 20.), (2400., 0.)];
        assert!(!with_newest(&two_falls(500.), 2500., 10.));
        assert!(with_newest(&two_falls(499.), 2500., 10.));

        // The other fall half as large, and just under half.
        let uneven = |other: f64| [(0., 0.), (100., other), (200., 0.), (300., 20.), (400., 0.)];
        assert!(!with_newest(&uneven(10.), 500., 10.));
        assert!(with_newest(&uneven(9.), 500., 10.));

        // Two falls of at least half of 20, with a rise of half of it between, and just under.
        let rise = |ms: f64| [(0., 20.), (100., 15. - ms), (200., 15.), (300., 0.)];
        assert!(!with_newest(&rise(10.), 400., 10.));
        assert!(with_newest(&rise(9.), 400., 10.));

        // The top of the largest fall, at 300, at the edge of the fall window, and just out of it.
        assert!(!with_newest(&drift, 1300., 10.));
        assert!(with_newest(&drift, 1301., 10.));
    }

    #[test]
    fn a_second_queue_four_seconds_after_a_first_is_overuse_as_soon() {
        let base = Instant::now() + Duration::from_secs(1);
        let queue = |t: f64, start: f64| {
            // 1 s growing by 0.5 ms each ms, then draining by 0.5 ms each ms.
            let up = (t - start).clamp(0.0, 1000.0) * 0.5;
            (up - (t - start - 1000.0).max(0.0) * 0.5).max(0.0)
        };
        let delay = |t: f64| 100.0 + queue(t, 30_000.0) + queue(t, 35_000.0);
        let overuse = feed(&mut with_margin(true), base, 1000.0, 36_000.0, delay);
        let first = first_after(&overuse, 30_000.0);
        let second = first_after(&overuse, 35_000.0);
        assert!(first.is_some_and(|ms| ms <= 250.0), "{first:?}");
        assert_eq!(second, first);
    }

    #[test]
    fn the_margin_keeps_only_the_floor_window() {
        let base = Instant::now() + Duration::from_secs(1);
        let mut estimator = with_margin(true);
        feed(&mut estimator, base, 1000.0, 61_000.0, |t| 100.0 + drift(t));
        // 60 observations a second for 10 s, and the one at the window's edge. The drift moves
        // when they are received by up to 60 ms, 4 observations.
        let kept = estimator.levels.len();
        assert!((596..=605).contains(&kept), "{kept}");

        // Turned off, it keeps none and adds none.
        estimator.set_delay_margin(false);
        assert!(estimator.levels.is_empty());
        feed(&mut estimator, base, 61_000.0, 62_000.0, |t| {
            100.0 + drift(t)
        });
        assert!(estimator.levels.is_empty());

        // One observation each 500 ms for 30 s: the one exactly 10 s old is kept.
        let mut estimator = with_margin(true);
        for n in 1..=60 {
            let recv = base + duration_ms(500 * n);
            estimator.add_delay_observation(
                InterGroupDelayDelta {
                    send_delta: duration_ms(500).into(),
                    arrival_delta: duration_ms(500).into(),
                    last_remote_recv_time: recv,
                },
                recv,
            );
        }
        assert_eq!(estimator.levels.len(), 21);
    }

    #[test]
    fn a_receive_time_far_ahead_does_not_hold_the_levels() {
        // A packet each 60 fps frame on a drifting delay for 35 s. With `jump`, the frame at 5 s
        // has a second packet, reported as received at 1,000 s.
        let base = Instant::now() + Duration::from_secs(1);
        let at = |ms: f64| base + Duration::from_micros((ms * 1000.0) as u64);
        let run = |jump: bool| {
            let mut groups = ArrivalGroupAccumulator::default();
            let mut estimator = with_margin(true);
            let mut seq = 0;
            let mut readings = vec![];
            for n in 0..35 * 60 {
                let sent = f64::from(n) * 1000.0 / 60.0;
                let received = sent + 100.0 + drift(sent);
                let mut packets = vec![(sent, received)];
                if jump && n == 5 * 60 {
                    packets.push((sent + 1.0, 1_000_000.0));
                }
                for (sent, received) in packets {
                    seq += 1;
                    let variation = groups.accumulate_packet(&AckedPacket {
                        seq_no: seq.into(),
                        size: DataSize::bytes(1200),
                        local_send_time: at(sent),
                        remote_recv_time: at(received),
                        local_recv_time: at(sent + 200.0),
                    });
                    if let Some(variation) = variation {
                        estimator.add_delay_observation(variation, at(sent + 200.0));
                    }
                }
                readings.push((estimator.levels.len(), estimator.delay_left_its_range()));
            }
            readings
        };
        let (without, with) = (run(false), run(true));
        assert!(
            with.iter().all(|(kept, _)| *kept <= 605),
            "{:?}",
            with.last()
        );
        // Once the levels hold 10 s from after the jump, they are read as if it had not been.
        assert_eq!(with[16 * 60..], without[16 * 60..]);
    }

    #[test]
    fn the_levels_forget_only_what_was_received_over_1_s_after_the_newest() {
        let base = Instant::now() + Duration::from_secs(1);
        let kept = |received: &[u64]| {
            let mut estimator = with_margin(true);
            for ms in received {
                let recv = base + duration_ms(*ms);
                estimator.add_delay_observation(
                    delay_variation(duration_ms(10), duration_ms(10), recv),
                    recv,
                );
            }
            let levels = estimator.levels.iter();
            // The first observation is the zero of remote time.
            levels.map(|(t, _)| *t as u64).collect::<Vec<_>>()
        };
        assert_eq!(
            kept(&[0, 2000, 3000, 2000, 2500]),
            [0, 2000, 3000, 2000, 2500]
        );
        assert_eq!(kept(&[0, 2000, 3000, 1999, 2500]), [0, 2000, 1999, 2500]);
    }

    fn duration_ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn delay_variation(
        recv_delta: Duration,
        send_delta: Duration,
        last_remote_recv_time: Instant,
    ) -> InterGroupDelayDelta {
        InterGroupDelayDelta {
            send_delta: send_delta.into(),
            arrival_delta: recv_delta.into(),
            last_remote_recv_time,
        }
    }

    #[test]
    fn test_history_insertion_regression_out_of_order() {
        // Test for algesten/str0m#698
        //
        // This test reproduces the scenario where a sample with a remote receive time
        // earlier than all existing history entries is added.
        // Prior to the fix, this appended the smallest (negative) element to the end
        // causing the monotonicity assert to fail when the window is full.

        let now = Instant::now();
        let zero_time_base = Instant::now();
        let mut estimator = TrendlineEstimator::new(8);

        // Add a few normal monotonically increasing values
        for offset_ms in [100, 200, 300, 400] {
            estimator.add_delay_observation(
                delay_variation(
                    duration_ms(10),
                    duration_ms(1),
                    zero_time_base + duration_ms(offset_ms),
                ),
                now,
            );
        }

        // Add some out-of-order samples that are earlier than the zero_time
        // (packet reordering is fun).
        for offset_ms in [50, 100, 25, 300] {
            estimator.add_delay_observation(
                delay_variation(
                    duration_ms(10),
                    duration_ms(1),
                    zero_time_base - duration_ms(offset_ms),
                ),
                now,
            );
        }

        // History should remain sorted.
        let ordered = estimator
            .history
            .iter()
            .zip(estimator.history.iter().skip(1))
            .all(|(a, b)| a.remote_recv_time_ms <= b.remote_recv_time_ms);
        assert!(
            ordered,
            "history should remain sorted by remote_recv_time_ms"
        );
    }
}
