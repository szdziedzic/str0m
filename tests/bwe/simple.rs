//! Simple BWE tests under different network conditions (cellular, WiFi).

use std::time::Duration;

use netem::{Bitrate, NetemConfig};
use str0m::RtcError;

use crate::common::{BweTestContext, Step, connect_with_bwe, for_seeds, median};
use crate::common::{init_crypto_default, init_log};

// Test bitrate layers
pub const LAYER_LOW: Bitrate = Bitrate::kbps(250);
pub const LAYER_MID: Bitrate = Bitrate::kbps(750);
pub const LAYER_TOP: Bitrate = Bitrate::kbps(1_500);

// Standard ramp-up test plan
pub const RAMP_UP_SINGLE: &[Step] = &[
    Step::Conditions {
        description: "Startup conditions",
        config: NetemConfig::new(),
    },
    Step::Media {
        description: "Low layer ramping up to mid",
        desired_bitrate: LAYER_MID,
        media_send_rate: LAYER_LOW,
    },
    Step::Run {
        description: "Wait for mid",
        duration: Duration::from_secs(20),
    },
    Step::Check {
        description: "Check enough for mid",
        at_least: Bitrate::kbps(750),
    },
    Step::Media {
        description: "Mid layer ramping up to top",
        desired_bitrate: LAYER_TOP,
        media_send_rate: LAYER_MID,
    },
    Step::Run {
        description: "Wait for top",
        duration: Duration::from_secs(20),
    },
    Step::Check {
        description: "Check enough for top",
        at_least: Bitrate::kbps(1_500),
    },
    Step::Media {
        description: "Top layer",
        desired_bitrate: LAYER_TOP,
        media_send_rate: LAYER_TOP,
    },
    Step::Run {
        description: "Ensure top stabilizes",
        duration: Duration::from_secs(10),
    },
    Step::Check {
        description: "Top is stable",
        at_least: Bitrate::kbps(1_500),
    },
];

#[test]
pub fn bwe_cellular() {
    init_log();
    init_crypto_default();

    // What is sent, what is desired, for how long, and the least the median estimate may be at
    // the end of it. Of 100 seeds, about 1 % of draws of ten had a lower median in the first
    // phase, and fewer in the others. Burst loss and jitter keep the estimate under the desired
    // rate: the jitter is as long as a probe, so a probe reads lower than its rate.
    let phases = [
        (LAYER_LOW, LAYER_MID, 75, Bitrate::kbps(550)),
        (LAYER_MID, LAYER_TOP, 40, Bitrate::kbps(1_100)),
        (LAYER_TOP, LAYER_TOP, 10, Bitrate::kbps(1_900)),
    ];

    let runs = for_seeds(1..=10, |seed| {
        let (mut l, mut r) = connect_with_bwe(LAYER_LOW, LAYER_MID);
        let mut ctx = BweTestContext::new(&mut l, &mut r);
        let config = NetemConfig::cellular().seed(seed);
        l.set_netem(config);
        r.set_netem(config);

        phases.map(|(sent, desired, secs, _)| {
            l.bwe().set_bitrate(Bitrate::ZERO, desired);
            ctx.set_media_send_rate(sent);
            ctx.run_for_duration(&mut l, &mut r, Duration::from_secs(secs))
                .unwrap()
                .expect("a BWE estimate")
        })
    });

    for (i, (sent, desired, _, at_least)) in phases.into_iter().enumerate() {
        let estimates: Vec<_> = runs.iter().map(|run| run[i]).collect();
        let estimate = median(estimates.iter().copied());
        assert!(
            estimate >= at_least,
            "sending {sent}, desired {desired}: median estimate {estimate} should be at least \
             {at_least}, of {estimates:?}"
        );
    }
}

#[test]
pub fn bwe_wifi_normal() -> Result<(), RtcError> {
    init_log();
    init_crypto_default();

    // WiFi: 100 Mbps link, 5ms latency, ~1% loss
    let mut plan = RAMP_UP_SINGLE.to_vec();
    plan[0] = Step::Conditions {
        description: "WiFi conditions",
        config: NetemConfig::wifi().seed(42),
    };

    let (mut l, mut r) = connect_with_bwe(LAYER_LOW, LAYER_MID);

    let mut ctx = BweTestContext::new(&mut l, &mut r);

    ctx.run_plan(&mut l, &mut r, RAMP_UP_SINGLE)?;

    Ok(())
}

#[test]
pub fn bwe_wifi_congested() -> Result<(), RtcError> {
    init_log();
    init_crypto_default();

    // Congested WiFi: 5 Mbps link, 10ms latency, ~10% loss
    let mut plan = RAMP_UP_SINGLE.to_vec();
    plan[0] = Step::Conditions {
        description: "Congested WiFi conditions",
        config: NetemConfig::congested().seed(42),
    };

    let (mut l, mut r) = connect_with_bwe(LAYER_LOW, LAYER_MID);

    let mut ctx = BweTestContext::new(&mut l, &mut r);

    ctx.run_plan(&mut l, &mut r, RAMP_UP_SINGLE)?;

    Ok(())
}
