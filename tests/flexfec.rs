use std::time::Instant;

use str0m::Rtc;
use str0m::change::SdpOffer;
use str0m::media::Mid;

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
    let mut rtc = Rtc::builder().enable_flexfec(flexfec).build(Instant::now());
    let offer = SdpOffer::from_sdp_string(OFFER).expect("offer to parse");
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
