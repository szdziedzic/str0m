use std::time::Instant;

use str0m::Rtc;
use str0m::change::SdpOffer;
use str0m::media::Mid;

mod common;

/// A receive-only video offer in the shape Chrome sends: H.264 with RTX, and `flexfec-03`.
const OFFER: &str = "\
    v=0\r\n\
    o=- 123456789 2 IN IP4 127.0.0.1\r\n\
    s=-\r\n\
    t=0 0\r\n\
    a=group:BUNDLE 0\r\n\
    a=msid-semantic:WMS *\r\n\
    a=fingerprint:sha-256 00:00:00:00:00:00:00:00\
    :00:00:00:00:00:00:00:00:00:00:00:00:00:00:00\
    :00:00:00:00:00:00:00:00:00\r\n\
    a=ice-ufrag:testufrag\r\n\
    a=ice-pwd:testpassword12345678\r\n\
    a=setup:actpass\r\n\
    m=video 9 UDP/TLS/RTP/SAVPF 102 103 49\r\n\
    c=IN IP4 0.0.0.0\r\n\
    a=mid:0\r\n\
    a=recvonly\r\n\
    a=rtcp-mux\r\n\
    a=rtpmap:102 H264/90000\r\n\
    a=rtcp-fb:102 nack\r\n\
    a=rtcp-fb:102 transport-cc\r\n\
    a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n\
    a=rtpmap:103 rtx/90000\r\n\
    a=fmtp:103 apt=102\r\n\
    a=rtpmap:49 flexfec-03/90000\r\n\
    a=rtcp-fb:49 goog-remb\r\n\
    a=rtcp-fb:49 transport-cc\r\n\
    a=fmtp:49 repair-window=10000000\r\n\
    ";

fn answer(flexfec: bool) -> (Rtc, String) {
    answer_to(flexfec, OFFER)
}

fn answer_to(flexfec: bool, offer: &str) -> (Rtc, String) {
    let rtc = Rtc::builder().enable_flexfec(flexfec);
    answer_with(rtc, offer)
}

fn answer_with(builder: str0m::RtcConfig, offer: &str) -> (Rtc, String) {
    let mut rtc = builder.build(Instant::now());
    let offer = SdpOffer::from_sdp_string(offer).expect("offer to parse");
    let answer = rtc
        .sdp_api()
        .accept_offer(offer)
        .expect("offer to be accepted");
    (rtc, answer.to_sdp_string())
}

fn ssrcs(sdp: &str, group: &str) -> Vec<u32> {
    let line = sdp
        .lines()
        .find_map(|l| l.strip_prefix(&format!("a=ssrc-group:{group} ")))
        .unwrap_or_else(|| panic!("no {group} group in:\n{sdp}"));
    line.split(' ').map(|s| s.parse().unwrap()).collect()
}

#[test]
fn an_offered_flexfec_is_answered_with_a_repair_ssrc() {
    let (mut rtc, sdp) = answer(true);

    assert!(
        sdp.contains("m=video 9 UDP/TLS/RTP/SAVPF 102 103 49\r\n"),
        "{sdp}"
    );
    assert!(sdp.contains("a=rtpmap:49 flexfec-03/90000\r\n"), "{sdp}");
    assert!(
        sdp.contains("a=fmtp:49 repair-window=10000000\r\n"),
        "{sdp}"
    );
    assert!(sdp.contains("a=rtcp-fb:49 transport-cc\r\n"), "{sdp}");

    let fid = ssrcs(&sdp, "FID");
    let fec = ssrcs(&sdp, "FEC-FR");
    assert_eq!(fec.len(), 2);
    assert_eq!(fec[0], fid[0], "the group names the main SSRC first");
    assert!(!fid.contains(&fec[1]), "the repair SSRC is a third one");
    assert!(sdp.contains(&format!("a=ssrc:{} cname:", fec[1])), "{sdp}");
    assert!(sdp.contains(&format!("a=ssrc:{} msid:", fec[1])), "{sdp}");

    let mid: Mid = "0".into();
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), Some(49.into()));
    let mut api = rtc.direct_api();
    let stream = api.stream_tx_by_mid(mid, None).unwrap();
    assert_eq!(stream.fec(), Some(fec[1].into()));
}

#[test]
fn the_answer_keeps_the_offered_repair_window() {
    let offer = OFFER.replace("repair-window=10000000", "repair-window=500000");
    let (_, sdp) = answer_to(true, &offer);
    assert!(sdp.contains("a=fmtp:49 repair-window=500000\r\n"), "{sdp}");
}

#[test]
fn flexfec_offered_without_a_repair_window_is_declined() {
    let offer = OFFER.replace("a=fmtp:49 repair-window=10000000\r\n", "");
    let (rtc, sdp) = answer_to(true, &offer);
    assert!(!sdp.contains("flexfec"), "{sdp}");
    assert!(!sdp.contains("FEC-FR"), "{sdp}");
    assert_eq!(rtc.media("0".into()).unwrap().fec_pt(), None);
}

#[test]
fn transport_cc_is_answered_for_the_repair_stream_only_when_offered() {
    let offer = OFFER.replace("a=rtcp-fb:49 transport-cc\r\n", "");
    let (_, sdp) = answer_to(true, &offer);
    assert!(sdp.contains("a=rtpmap:49 flexfec-03/90000\r\n"), "{sdp}");
    assert!(!sdp.contains("a=rtcp-fb:49 transport-cc"), "{sdp}");
}

#[test]
fn a_rejected_video_line_gets_no_repair_stream() {
    // H.264 offered to a peer that has only VP8: no payload type in common.
    let builder = Rtc::builder()
        .clear_codecs()
        .enable_vp8(true)
        .enable_flexfec(true);
    let (mut rtc, sdp) = answer_with(builder, OFFER);
    assert!(!sdp.contains("FEC-FR"), "{sdp}");
    let mid: Mid = "0".into();
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), None);
    let mut api = rtc.direct_api();
    if let Some(stream) = api.stream_tx_by_mid(mid, None) {
        assert_eq!(stream.fec(), None);
    }
}

#[test]
fn flexfec_is_not_answered_unless_enabled() {
    let (mut rtc, sdp) = answer(false);

    assert!(
        sdp.contains("m=video 9 UDP/TLS/RTP/SAVPF 102 103\r\n"),
        "{sdp}"
    );
    assert!(!sdp.contains("flexfec"), "{sdp}");
    assert!(!sdp.contains("FEC-FR"), "{sdp}");

    let mid: Mid = "0".into();
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), None);
    let mut api = rtc.direct_api();
    assert_eq!(api.stream_tx_by_mid(mid, None).unwrap().fec(), None);
}

/// Accepts `offer` on an `Rtc` that has already answered one, and returns the new answer.
fn reanswer(rtc: &mut Rtc, offer: &str) -> String {
    let offer = SdpOffer::from_sdp_string(offer).expect("offer to parse");
    let answer = rtc
        .sdp_api()
        .accept_offer(offer)
        .expect("offer to be accepted");
    answer.to_sdp_string()
}

/// [`OFFER`] without `flexfec-03`.
fn offer_without_flexfec() -> String {
    OFFER
        .replace("SAVPF 102 103 49", "SAVPF 102 103")
        .replace("a=rtpmap:49 flexfec-03/90000\r\n", "")
        .replace("a=rtcp-fb:49 goog-remb\r\n", "")
        .replace("a=rtcp-fb:49 transport-cc\r\n", "")
        .replace("a=fmtp:49 repair-window=10000000\r\n", "")
}

#[test]
fn a_re_offer_that_drops_flexfec_is_answered_without_it_and_keeps_the_repair_ssrc() {
    let (mut rtc, sdp) = answer(true);
    let repair = ssrcs(&sdp, "FEC-FR")[1];
    let mid: Mid = "0".into();

    let sdp = reanswer(&mut rtc, &offer_without_flexfec());
    assert!(!sdp.contains("flexfec"), "{sdp}");
    assert!(!sdp.contains("FEC-FR"), "{sdp}");
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), None);

    // FlexFEC offered again is answered with the repair SSRC of the first answer.
    let offer = OFFER.replace("repair-window=10000000", "repair-window=300000");
    let sdp = reanswer(&mut rtc, &offer);
    assert_eq!(ssrcs(&sdp, "FEC-FR")[1], repair);
    assert!(sdp.contains("a=fmtp:49 repair-window=300000\r\n"), "{sdp}");
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), Some(49.into()));
}

#[test]
fn a_re_offer_is_answered_with_its_own_repair_window() {
    let (mut rtc, _) = answer(true);
    let offer = OFFER.replace("repair-window=10000000", "repair-window=300000");
    let sdp = reanswer(&mut rtc, &offer);
    assert!(sdp.contains("a=fmtp:49 repair-window=300000\r\n"), "{sdp}");
    assert!(!sdp.contains("repair-window=10000000"), "{sdp}");
}

#[test]
fn flexfec_first_offered_in_a_re_offer_is_answered() {
    let (mut rtc, sdp) = answer_to(true, &offer_without_flexfec());
    let main = ssrcs(&sdp, "FID")[0];
    let sdp = reanswer(&mut rtc, OFFER);
    let fec = ssrcs(&sdp, "FEC-FR");
    assert_eq!(
        fec[0], main,
        "the stream already sending gets the repair SSRC"
    );
    let mut api = rtc.direct_api();
    let stream = api.stream_tx_by_mid("0".into(), None).unwrap();
    assert_eq!(stream.fec(), Some(fec[1].into()));
}

#[test]
fn a_line_first_inactive_gets_flexfec_once_it_receives() {
    let (mut rtc, sdp) = answer_to(true, &OFFER.replace("a=recvonly", "a=inactive"));
    assert!(!sdp.contains("FEC-FR"), "{sdp}");
    let sdp = reanswer(&mut rtc, OFFER);
    assert_eq!(ssrcs(&sdp, "FEC-FR").len(), 2, "{sdp}");
    let mid: Mid = "0".into();
    assert_eq!(rtc.media(mid).unwrap().fec_pt(), Some(49.into()));
}

#[test]
fn flexfec_is_declined_on_a_line_that_cannot_send_it() {
    let cases = [
        // Not at the 90 kHz clock FlexFEC-03 requires.
        OFFER.replace("flexfec-03/90000", "flexfec-03/48000"),
        // Described, but not a payload type of the m-line.
        OFFER.replace("SAVPF 102 103 49", "SAVPF 102 103"),
        // The offerer sends; this side only receives.
        OFFER.replace("a=recvonly", "a=sendonly"),
    ];
    for offer in cases {
        let (rtc, sdp) = answer_to(true, &offer);
        assert!(sdp.contains("a=rtpmap:102 H264/90000"), "{sdp}");
        assert!(!sdp.contains("FEC-FR"), "{sdp}");
        assert_eq!(rtc.media("0".into()).unwrap().fec_pt(), None, "{offer}");
    }
}

#[test]
fn flexfec_is_not_answered_on_an_audio_line() {
    let offer = OFFER
        .replace(
            "m=video 9 UDP/TLS/RTP/SAVPF 102 103 49",
            "m=audio 9 UDP/TLS/RTP/SAVPF 111 49",
        )
        .replace(
            "a=rtpmap:102 H264/90000\r\n\
             a=rtcp-fb:102 nack\r\n\
             a=rtcp-fb:102 transport-cc\r\n\
             a=fmtp:102 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n\
             a=rtpmap:103 rtx/90000\r\n\
             a=fmtp:103 apt=102\r\n",
            "a=rtpmap:111 opus/48000/2\r\n",
        );
    assert!(
        offer.contains("m=audio") && !offer.contains("H264"),
        "{offer}"
    );
    let (rtc, sdp) = answer_to(true, &offer);
    assert!(sdp.contains("a=rtpmap:111 opus/48000/2"), "{sdp}");
    assert!(!sdp.contains("flexfec"), "{sdp}");
    assert_eq!(rtc.media("0".into()).unwrap().fec_pt(), None);
}

mod send {
    use std::net::Ipv4Addr;
    use std::time::{Duration, Instant};

    use str0m::bwe::Bitrate;
    use str0m::change::{SdpAnswer, SdpOffer};
    use str0m::format::Codec;
    use str0m::media::{Direction, MediaKind, MediaTime, Mid};
    use str0m::rtp::rtcp::Rtcp;
    use str0m::rtp::{FEC_MAX_PAYLOAD, FecEncoder, RawPacket, RtpHeader, Ssrc};
    use str0m::{Event, Rtc, RtcError};
    use tracing::info_span;

    use super::common::{TestRtc, init_crypto_default, init_log, progress};

    /// Emits a copy of each media packet after its fixed header. With a `timer`, also one 4-byte
    /// payload that long after the last packet.
    struct Copier {
        timer: Option<Duration>,
        due: Option<Instant>,
    }

    /// A [`Copier`], with a timer of 50 ms if `timer`.
    fn copier(timer: bool) -> Option<Box<dyn FecEncoder>> {
        let timer = timer.then_some(Duration::from_millis(50));
        Some(Box::new(Copier { timer, due: None }))
    }

    impl FecEncoder for Copier {
        fn push(&mut self, now: Instant, packet: &[u8], emit: &mut dyn FnMut(&[u8])) {
            emit(&packet[12..]);
            self.due = self.timer.map(|t| now + t);
        }

        fn tick(&mut self, _now: Instant, emit: &mut dyn FnMut(&[u8])) {
            emit(&[1, 2, 3, 4]);
            self.due = None;
        }

        fn deadline(&self) -> Option<Instant> {
            self.due
        }

        fn forget(&mut self) {
            self.due = None;
        }
    }

    /// R receives video and offers `flexfec-03`; L sends and answers it.
    fn pair(estimate: Option<Bitrate>) -> Result<(TestRtc, TestRtc, Mid), RtcError> {
        pair_with(estimate, |sdp| sdp)
    }

    /// [`pair`], with R's offer passed through `rewrite` after `flexfec-03` is added.
    fn pair_with(
        estimate: Option<Bitrate>,
        rewrite: fn(String) -> String,
    ) -> Result<(TestRtc, TestRtc, Mid), RtcError> {
        init_log();
        init_crypto_default();
        let now = Instant::now();
        let rtc_l = Rtc::builder()
            .enable_flexfec(true)
            .enable_raw_packets(true)
            .enable_bwe(estimate)
            .build(now);
        let rtc_r = Rtc::builder().build(now);
        let mut l = TestRtc::new_with_rtc(info_span!("L"), rtc_l);
        let mut r = TestRtc::new_with_rtc(info_span!("R"), rtc_r);
        l.add_host_candidate((Ipv4Addr::new(1, 1, 1, 1), 1000).into());
        r.add_host_candidate((Ipv4Addr::new(2, 2, 2, 2), 2000).into());

        let mut change = r.sdp_api();
        let mid = change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);
        let (offer, pending) = change.apply().unwrap();
        let mut sdp = offer.to_sdp_string();
        let mline = sdp
            .lines()
            .find(|l| l.starts_with("m=video"))
            .unwrap()
            .to_string();
        sdp = sdp.replace(&format!("{mline}\r\n"), &format!("{mline} 49\r\n"));
        sdp = sdp.replace(
            &format!("a=mid:{mid}\r\n"),
            &format!("a=mid:{mid}\r\na=rtpmap:49 flexfec-03/90000\r\na=fmtp:49 repair-window=10000000\r\n"),
        );
        let sdp = rewrite(sdp);
        let answer = l
            .sdp_api()
            .accept_offer(SdpOffer::from_sdp_string(&sdp).unwrap())?;
        let answer = SdpAnswer::from_sdp_string(&answer.to_sdp_string()).unwrap();
        r.sdp_api().accept_answer(pending, answer)?;

        for _ in 0..1000 {
            if l.is_connected() && r.is_connected() && l.media(mid).is_some() {
                break;
            }
            progress(&mut l, &mut r)?;
        }
        assert!(l.is_connected() && r.is_connected());
        l.events.clear();
        r.events.clear();
        Ok((l, r, mid))
    }

    /// Writes `frames` H.264 frames of `size` bytes, one every 16 ms, then runs the pair for
    /// `tail`. Returns the RTP packets L sent, in order, before SRTP.
    fn send(
        l: &mut TestRtc,
        r: &mut TestRtc,
        mid: Mid,
        frames: u32,
        size: usize,
        tail: Duration,
    ) -> Result<Vec<(RtpHeader, Vec<u8>)>, RtcError> {
        let pt = l
            .codec_config()
            .find(|p| {
                p.spec().codec == Codec::H264 && p.spec().format.packetization_mode == Some(1)
            })
            .unwrap()
            .pt();
        for i in 0..frames {
            let mut frame = vec![0, 0, 0, 1, 0x65];
            frame.resize(5 + size, i as u8);
            let at = l.last;
            l.writer(mid)
                .unwrap()
                .write(pt, at, MediaTime::from_90khz(i as u64 * 1440), frame)?;
            let until = l.last + Duration::from_millis(16);
            while l.last < until {
                progress(l, r)?;
            }
        }
        let until = l.last + tail;
        while l.last < until {
            progress(l, r)?;
        }
        Ok(l.events
            .drain(..)
            .filter_map(|(_, e)| match e.as_raw_packet() {
                Some(RawPacket::RtpTx(h, b)) => Some((h.clone(), b.clone())),
                _ => None,
            })
            .collect())
    }

    fn fec_ssrc(l: &mut TestRtc, mid: Mid) -> Ssrc {
        l.direct_api()
            .stream_tx_by_mid(mid, None)
            .unwrap()
            .fec()
            .unwrap()
    }

    #[test]
    fn each_repair_packet_goes_out_on_the_fec_ssrc_after_its_media_packet() -> Result<(), RtcError>
    {
        let (mut l, mut r, mid) = pair(None)?;
        let fec = fec_ssrc(&mut l, mid);
        assert!(
            l.direct_api()
                .stream_tx_by_mid(mid, None)
                .unwrap()
                .set_fec_encoder(copier(true))
        );

        let sent = send(&mut l, &mut r, mid, 10, 3000, Duration::from_millis(200))?;
        let main = l.direct_api().stream_tx_by_mid(mid, None).unwrap().ssrc();
        let media: Vec<_> = sent.iter().filter(|(h, _)| h.ssrc == main).collect();
        let repair: Vec<_> = sent.iter().filter(|(h, _)| h.ssrc == fec).collect();

        // A copy for each media packet, and one from the timer after the last frame.
        assert!(media.len() >= 30, "{} media packets", media.len());
        assert_eq!(repair.len(), media.len() + 1);
        for (i, (h, b)) in repair.iter().enumerate() {
            assert_eq!(h.payload_type, 49.into());
            let first = repair[0].0.sequence_number;
            assert_eq!(
                h.sequence_number,
                first.wrapping_add(i as u16),
                "its own sequence numbers"
            );
            assert!(
                h.ext_vals.transport_cc.is_some(),
                "counted by transport feedback"
            );
            assert!(
                h.ext_vals.abs_send_time.is_some(),
                "send time written where negotiated"
            );
            if i < media.len() {
                assert_eq!(
                    &b[h.header_len..],
                    &media[i].1[12..],
                    "the packet as sent, after its fixed header"
                );
                assert_eq!(
                    h.timestamp, media[i].0.timestamp,
                    "the timestamp of the media packet it was made after"
                );
            }
        }
        // Every repair packet follows the media packet it was made from.
        let mut seen_media = 0;
        let mut seen_repair = 0;
        for (h, _) in &sent {
            if h.ssrc == fec {
                seen_repair += 1;
                assert!(seen_repair <= seen_media || seen_repair == media.len() + 1);
            } else if h.ssrc == main {
                seen_media += 1;
            }
        }
        let transport: Vec<u16> = sent
            .iter()
            .filter_map(|(h, _)| h.ext_vals.transport_cc)
            .collect();
        assert!(
            transport.windows(2).all(|w| w[1] == w[0].wrapping_add(1)),
            "one transport-wide sequence"
        );

        let bytes: usize = repair.iter().map(|(h, b)| b.len() - h.header_len).sum();
        let mut api = l.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        assert_eq!(stream.fec_sent(), (repair.len() as u64, bytes as u64));

        // The receiver takes the repair SSRC for no stream of its own, and gets the media.
        let frames = r
            .events
            .iter()
            .filter(|(_, e)| matches!(e, Event::MediaData(_)))
            .count();
        assert_eq!(frames, 10);
        assert!(r.direct_api().stream_rx(&fec).is_none());
        Ok(())
    }

    #[test]
    fn without_an_encoder_nothing_is_sent_on_the_fec_ssrc() -> Result<(), RtcError> {
        let (mut l, mut r, mid) = pair(None)?;
        let fec = fec_ssrc(&mut l, mid);
        let sent = send(&mut l, &mut r, mid, 10, 3000, Duration::from_millis(200))?;
        assert!(sent.len() >= 30);
        assert!(sent.iter().all(|(h, _)| h.ssrc != fec));

        // An encoder removed again sends nothing more.
        let mut api = l.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        stream.set_fec_encoder(copier(true));
        stream.set_fec_encoder(None);
        assert!(!stream.has_fec_encoder());
        let sent = send(&mut l, &mut r, mid, 10, 3000, Duration::from_millis(200))?;
        assert!(sent.iter().all(|(h, _)| h.ssrc != fec));
        assert_eq!(
            l.direct_api()
                .stream_tx_by_mid(mid, None)
                .unwrap()
                .fec_sent(),
            (0, 0)
        );
        Ok(())
    }

    #[test]
    fn a_stream_that_stops_sending_drops_its_encoder_and_queued_repair() -> Result<(), RtcError> {
        let (mut l, mut r, mid) = pair(None)?;
        let fec = fec_ssrc(&mut l, mid);
        l.direct_api()
            .stream_tx_by_mid(mid, None)
            .unwrap()
            .set_fec_encoder(copier(true));
        // The timer's repair packet is due 50 ms after the last frame; stop before it.
        send(&mut l, &mut r, mid, 3, 3000, Duration::ZERO)?;
        l.sdp_api().stop_media(mid);
        let until = l.last + Duration::from_millis(500);
        let mut after = 0;
        while l.last < until {
            progress(&mut l, &mut r)?;
            for (_, e) in l.events.drain(..) {
                if let Some(RawPacket::RtpTx(h, _)) = e.as_raw_packet() {
                    after += (h.ssrc == fec) as usize;
                }
            }
        }
        assert_eq!(after, 0, "repair packets sent after the stream stopped");
        let mut api = l.direct_api();
        assert!(!api.stream_tx_by_mid(mid, None).unwrap().has_fec_encoder());
        Ok(())
    }

    /// Emits one payload of `size` bytes per media packet.
    struct Sized(usize);

    impl FecEncoder for Sized {
        fn push(&mut self, _now: Instant, _packet: &[u8], emit: &mut dyn FnMut(&[u8])) {
            emit(&vec![9; self.0]);
        }
        fn tick(&mut self, _now: Instant, _emit: &mut dyn FnMut(&[u8])) {}
        fn deadline(&self) -> Option<Instant> {
            None
        }
        fn forget(&mut self) {}
    }

    #[test]
    fn a_repair_payload_over_the_limit_is_dropped() -> Result<(), RtcError> {
        for (size, sent) in [(FEC_MAX_PAYLOAD + 1, false), (FEC_MAX_PAYLOAD, true)] {
            let (mut l, mut r, mid) = pair(None)?;
            let fec = fec_ssrc(&mut l, mid);
            l.direct_api()
                .stream_tx_by_mid(mid, None)
                .unwrap()
                .set_fec_encoder(Some(Box::new(Sized(size))));
            let packets = send(&mut l, &mut r, mid, 2, 3000, Duration::from_millis(100))?;
            let repair = packets.iter().filter(|(h, _)| h.ssrc == fec).count();
            assert_eq!(repair > 0, sent, "{size} bytes");
        }
        Ok(())
    }

    #[test]
    fn a_repair_payload_at_the_limit_fits_behind_two_byte_header_extensions() -> Result<(), RtcError>
    {
        // An extension id over 14 puts every header extension block in the two-byte form.
        let (mut l, mut r, mid) = pair_with(None, |sdp| {
            let line = sdp
                .lines()
                .find(|l| l.starts_with("a=extmap:") && l.contains("abs-send-time"))
                .expect("abs-send-time offered")
                .to_string();
            let uri = line.split_once(' ').unwrap().1;
            sdp.replace(&line, &format!("a=extmap:15 {uri}"))
        })?;
        let fec = fec_ssrc(&mut l, mid);
        l.direct_api()
            .stream_tx_by_mid(mid, None)
            .unwrap()
            .set_fec_encoder(Some(Box::new(Sized(FEC_MAX_PAYLOAD))));
        let packets = send(&mut l, &mut r, mid, 2, 3000, Duration::from_millis(100))?;
        let repair: Vec<_> = packets.iter().filter(|(h, _)| h.ssrc == fec).collect();
        assert!(!repair.is_empty());
        for (h, b) in repair {
            assert_eq!(
                h.header_len, 28,
                "12 fixed bytes and a two-byte extension block"
            );
            assert_eq!(b.len() - h.header_len, FEC_MAX_PAYLOAD);
        }
        Ok(())
    }

    #[test]
    fn the_encoder_timer_wakes_the_sender_at_its_deadline() -> Result<(), RtcError> {
        let (mut l, mut r, mid) = pair(None)?;
        let fec = fec_ssrc(&mut l, mid);
        let main = l.direct_api().stream_tx_by_mid(mid, None).unwrap().ssrc();
        // Off the 10 ms steps the rest of the session wakes the sender at.
        let timer = Duration::from_millis(37);
        let encoder = Copier {
            timer: Some(timer),
            due: None,
        };
        l.direct_api()
            .stream_tx_by_mid(mid, None)
            .unwrap()
            .set_fec_encoder(Some(Box::new(encoder)));
        let pt = l
            .codec_config()
            .find(|p| {
                p.spec().codec == Codec::H264 && p.spec().format.packetization_mode == Some(1)
            })
            .unwrap()
            .pt();
        let mut frame = vec![0, 0, 0, 1, 0x65];
        frame.resize(3000, 7);
        let at = l.last;
        l.writer(mid)
            .unwrap()
            .write(pt, at, MediaTime::ZERO, frame)?;
        let mut last_media = None;
        let mut tick = None;
        let until = l.last + Duration::from_secs(1);
        while tick.is_none() && l.last < until {
            progress(&mut l, &mut r)?;
            for (t, e) in l.events.drain(..) {
                if let Some(RawPacket::RtpTx(h, b)) = e.as_raw_packet() {
                    if h.ssrc == main {
                        last_media = Some(t);
                    } else if h.ssrc == fec && b.len() - h.header_len == 4 {
                        tick = Some(t);
                    }
                }
            }
        }
        let tick = tick.expect("the timer's repair packet");
        let last_media = last_media.expect("the frame's media packets");
        assert_eq!(tick - last_media, timer);
        Ok(())
    }

    #[test]
    fn a_re_offer_that_drops_flexfec_drops_the_encoder_and_refuses_another() {
        let (mut rtc, _) = super::answer(true);
        let mid: Mid = "0".into();
        let mut api = rtc.direct_api();
        assert!(
            api.stream_tx_by_mid(mid, None)
                .unwrap()
                .set_fec_encoder(copier(false))
        );

        super::reanswer(&mut rtc, &super::offer_without_flexfec());
        let mut api = rtc.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        assert!(stream.fec().is_some(), "the repair SSRC is kept");
        assert!(!stream.has_fec_encoder());
        assert!(!stream.set_fec_encoder(copier(false)));
        assert!(!stream.has_fec_encoder());

        super::reanswer(&mut rtc, super::OFFER);
        let mut api = rtc.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        assert!(stream.set_fec_encoder(copier(false)));
    }

    #[test]
    fn a_re_offer_that_rejects_the_line_drops_flexfec_and_the_encoder() {
        let (mut rtc, _) = super::answer(true);
        let mid: Mid = "0".into();
        let mut api = rtc.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        assert!(stream.set_fec_encoder(copier(false)));

        // Port 0 outside the BUNDLE group rejects the line.
        let offer = super::OFFER
            .replace("a=group:BUNDLE 0\r\n", "a=group:BUNDLE\r\n")
            .replace("m=video 9 ", "m=video 0 ");
        let sdp = super::reanswer(&mut rtc, &offer);
        assert!(sdp.contains("m=video 0 "), "{sdp}");
        assert!(!sdp.contains("FEC-FR"), "{sdp}");
        assert_eq!(rtc.media(mid).unwrap().fec_pt(), None);
        let mut api = rtc.direct_api();
        let stream = api.stream_tx_by_mid(mid, None).unwrap();
        assert!(!stream.has_fec_encoder());
        assert!(!stream.set_fec_encoder(copier(false)));
    }

    #[test]
    fn closing_says_goodbye_for_the_fec_ssrc() -> Result<(), RtcError> {
        let (mut l, mut r, mid) = pair(None)?;
        let fec = fec_ssrc(&mut l, mid);
        l.rtc.close()?;
        let mut bye = false;
        for _ in 0..200 {
            if bye || !l.rtc.is_alive() {
                break;
            }
            progress(&mut l, &mut r)?;
            bye |= l.events.iter().any(|(_, e)| {
                matches!(
                    e.as_raw_packet(),
                    Some(RawPacket::RtcpTx(Rtcp::Goodbye(g))) if g.reports.iter().any(|s| *s == fec)
                )
            });
        }
        assert!(bye, "no RTCP BYE named the FEC SSRC");
        Ok(())
    }

    /// The time from the first RTP packet to the last, for frames sent through a pacer at
    /// 2 Mbps, with and without a copy of every packet.
    fn paced_span(copies: bool) -> Result<(Duration, usize, usize), RtcError> {
        let (mut l, mut r, mid) = pair(Some(Bitrate::kbps(2000)))?;
        let fec = fec_ssrc(&mut l, mid);
        let main = l.direct_api().stream_tx_by_mid(mid, None).unwrap().ssrc();
        if copies {
            l.direct_api()
                .stream_tx_by_mid(mid, None)
                .unwrap()
                .set_fec_encoder(copier(false));
        }
        // 300 kB in one go: over a second at 2 Mbps.
        let pt = l
            .codec_config()
            .find(|p| {
                p.spec().codec == Codec::H264 && p.spec().format.packetization_mode == Some(1)
            })
            .unwrap()
            .pt();
        let mut frame = vec![0, 0, 0, 1, 0x65];
        frame.resize(300_000, 7);
        let at = l.last;
        l.writer(mid)
            .unwrap()
            .write(pt, at, MediaTime::ZERO, frame)?;
        let mut times = vec![];
        let (mut media, mut repair) = (0, 0);
        let until = l.last + Duration::from_secs(6);
        while l.last < until {
            progress(&mut l, &mut r)?;
            for (t, e) in l.events.drain(..) {
                if let Some(RawPacket::RtpTx(h, _)) = e.as_raw_packet() {
                    if h.ssrc == fec {
                        repair += 1;
                    } else if h.ssrc == main {
                        media += 1;
                    } else {
                        continue;
                    }
                    times.push(t);
                }
            }
        }
        Ok((*times.last().unwrap() - times[0], media, repair))
    }

    #[test]
    fn repair_packets_are_paced_with_the_media() -> Result<(), RtcError> {
        let (alone, media_alone, none) = paced_span(false)?;
        let (both, media, repair) = paced_span(true)?;
        assert_eq!(none, 0);
        assert_eq!(media, media_alone);
        assert_eq!(repair, media);
        // Twice the bytes through the same pacer take at least about twice as long. Sent
        // beside the pacer, the copies add almost nothing to the span.
        let ratio = both.as_secs_f64() / alone.as_secs_f64();
        assert!(ratio > 1.7, "{alone:?} alone, {both:?} with copies");
        Ok(())
    }
}
