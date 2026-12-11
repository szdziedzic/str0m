//! FlexFEC repair packets on a send stream's third SSRC.
//!
//! The layout, which media packets each repair packet covers, is the application's: it
//! implements [`FecEncoder`]. str0m hands the encoder every media packet as it is sent, queues
//! what comes back on the stream, and sends it on the FlexFEC SSRC through the pacer, with its
//! own sequence numbers, transport-wide sequence numbers and the estimator's byte count.

use std::collections::VecDeque;
use std::fmt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::time::Instant;

use crate::io::DATAGRAM_MAX_PACKET_SIZE;
use crate::pacer::{QueuePriority, QueueSnapshot};
use crate::rtp_::{Pt, SeqNo, Ssrc};

/// The largest repair payload str0m sends. A repair packet's RTP header is at most 28 bytes: 12
/// fixed, and the transport-wide sequence number and send time in a two-byte extension block.
pub const FEC_MAX_PAYLOAD: usize = DATAGRAM_MAX_PACKET_SIZE - 28;

/// Makes repair packets from the media packets of one send stream.
///
/// Installed with [`StreamTx::set_fec_encoder`][crate::rtp::StreamTx::set_fec_encoder] on a
/// stream that has a FlexFEC SSRC (see
/// [`CodecConfig::enable_flexfec`][crate::format::CodecConfig::enable_flexfec]).
///
/// A payload longer than [`FEC_MAX_PAYLOAD`] bytes is dropped with a warning. Payloads should
/// also fit the path's MTU with the media: about 1,200 bytes.
pub trait FecEncoder: Send + Sync + UnwindSafe + RefUnwindSafe {
    /// Takes a media packet of the stream as it is sent: a whole RTP packet, header extensions
    /// included, before SRTP. Retransmissions and padding are not passed. `emit` takes the
    /// payload of each repair packet that is now complete, everything after its RTP header, in
    /// the order to send them. They are sent after this packet.
    fn push(&mut self, now: Instant, packet: &[u8], emit: &mut dyn FnMut(&[u8]));

    /// Called at or after [`FecEncoder::deadline`], when no media packet is due.
    fn tick(&mut self, now: Instant, emit: &mut dyn FnMut(&[u8]));

    /// When [`FecEncoder::tick`] has something to do, if anything.
    fn deadline(&self) -> Option<Instant>;

    /// The stream forgot the media packets sent so far
    /// ([`StreamTx::forget_sent_packets`][crate::rtp::StreamTx::forget_sent_packets]): they will
    /// not be sent again, so repair that needs them is of no use. Repair packets still queued
    /// were dropped. The next packet [`FecEncoder::push`] takes should start a new window.
    fn forget(&mut self);
}

/// A repair packet waiting to be sent.
struct Queued {
    payload: Vec<u8>,
    /// The RTP timestamp of the media packet it was made after.
    timestamp: u32,
    /// When the stream first saw it in a timeout, which makes it visible to the pacer. `None`
    /// until then.
    queued_at: Option<Instant>,
}

/// The FlexFEC side of a send stream.
pub(crate) struct FecTx {
    ssrc: Ssrc,
    pt: Option<Pt>,
    seq_no: SeqNo,
    encoder: Option<Box<dyn FecEncoder>>,
    queue: VecDeque<Queued>,
    /// Payload buffers of sent repair packets, reused.
    free: Vec<Vec<u8>>,
    /// Packets and payload bytes sent.
    sent: (u64, u64),
}

impl fmt::Debug for FecTx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FecTx")
            .field("ssrc", &self.ssrc)
            .field("pt", &self.pt)
            .field("encoder", &self.encoder.is_some())
            .field("queued", &self.queue.len())
            .field("sent", &self.sent)
            .finish()
    }
}

impl FecTx {
    pub(crate) fn new(ssrc: Ssrc) -> Self {
        FecTx {
            ssrc,
            pt: None,
            seq_no: SeqNo::default(),
            encoder: None,
            queue: VecDeque::new(),
            free: Vec::new(),
            sent: (0, 0),
        }
    }

    pub(crate) fn ssrc(&self) -> Ssrc {
        self.ssrc
    }

    /// The payload type FlexFEC was last negotiated with. Without one nothing can be sent, so the
    /// encoder and its queue are dropped.
    pub(crate) fn set_pt(&mut self, pt: Option<Pt>) {
        self.pt = pt;
        if pt.is_none() {
            self.set_encoder(None);
        }
    }

    pub(crate) fn has_pt(&self) -> bool {
        self.pt.is_some()
    }

    /// Replaces the encoder. Repair packets still queued are dropped: they were made by the
    /// encoder being replaced.
    pub(crate) fn set_encoder(&mut self, encoder: Option<Box<dyn FecEncoder>>) {
        self.encoder = encoder;
        while let Some(q) = self.queue.pop_front() {
            self.free.push(q.payload);
        }
    }

    /// Drops the encoder and the repair packets it queued: the media they cover will not be
    /// sent, or goes out under another SSRC.
    pub(crate) fn reset(&mut self) {
        self.set_encoder(None);
    }

    /// Drops the queued repair packets and tells the encoder the media sent so far is forgotten.
    /// The encoder stays.
    pub(crate) fn forget(&mut self) {
        while let Some(q) = self.queue.pop_front() {
            self.free.push(q.payload);
        }
        if let Some(encoder) = &mut self.encoder {
            encoder.forget();
        }
    }

    pub(crate) fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    pub(crate) fn sent(&self) -> (u64, u64) {
        self.sent
    }

    /// Hands a media packet that is being sent to the encoder.
    pub(crate) fn on_media_sent(&mut self, now: Instant, packet: &[u8], timestamp: u32) {
        let FecTx {
            encoder,
            queue,
            free,
            ..
        } = self;
        if let Some(encoder) = encoder {
            encoder.push(now, packet, &mut |p| enqueue(queue, free, p, timestamp));
        }
    }

    /// Runs the encoder's timer, then makes what it has queued visible to the pacer.
    pub(crate) fn handle_timeout(&mut self, now: Instant, timestamp: u32) {
        let FecTx {
            encoder,
            queue,
            free,
            ..
        } = self;
        if let Some(encoder) = encoder {
            if encoder.deadline().is_some_and(|d| d <= now) {
                encoder.tick(now, &mut |p| enqueue(queue, free, p, timestamp));
            }
        }
        for q in self.queue.iter_mut().rev() {
            if q.queued_at.is_some() {
                break;
            }
            q.queued_at = Some(now);
        }
    }

    /// Whether a timeout is needed now: a repair packet the pacer has not seen.
    pub(crate) fn need_timeout(&self) -> bool {
        self.queue.back().is_some_and(|q| q.queued_at.is_none())
    }

    /// When the encoder's timer is due.
    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.encoder.as_ref()?.deadline()
    }

    /// The next repair packet the pacer may send: its payload, timestamp, payload type and
    /// sequence number. [`FecTx::sent_one`] removes it once it is written.
    pub(crate) fn peek(&self) -> Option<(&[u8], u32, Pt, SeqNo)> {
        let q = self.queue.front().filter(|q| q.queued_at.is_some())?;
        Some((&q.payload, q.timestamp, self.pt?, self.seq_no))
    }

    /// The packet [`FecTx::peek`] returned was written with the sequence number it gave.
    pub(crate) fn sent_one(&mut self) {
        let q = self.queue.pop_front().expect("a peeked repair packet");
        self.sent.0 += 1;
        self.sent.1 += q.payload.len() as u64;
        self.free.push(q.payload);
        self.seq_no.inc();
    }

    pub(crate) fn queue_state(&self, now: Instant) -> Option<QueueSnapshot> {
        // Without a payload type nothing can be sent, so nothing is queued for the pacer.
        self.pt?;
        let mut seen = self
            .queue
            .iter()
            .filter_map(|q| Some((q.queued_at?, q.payload.len())));
        let (first, size) = seen.next()?;
        let mut snapshot = QueueSnapshot {
            created_at: now,
            byte_size: size,
            packet_count: 1,
            total_queue_time_origin: now.duration_since(first),
            first_unsent: Some(first),
            ..Default::default()
        };
        for (at, size) in seen {
            snapshot.byte_size += size;
            snapshot.packet_count += 1;
            snapshot.total_queue_time_origin += now.duration_since(at);
        }
        snapshot.update_priority(QueuePriority::Media);
        Some(snapshot)
    }
}

fn enqueue(queue: &mut VecDeque<Queued>, free: &mut Vec<Vec<u8>>, payload: &[u8], timestamp: u32) {
    if payload.len() > FEC_MAX_PAYLOAD {
        warn!(
            "Drop FlexFEC repair payload of {} bytes, over {FEC_MAX_PAYLOAD}",
            payload.len()
        );
        return;
    }
    let mut buf = free.pop().unwrap_or_default();
    buf.clear();
    buf.extend_from_slice(payload);
    queue.push_back(Queued {
        payload: buf,
        timestamp,
        queued_at: None,
    });
}

#[cfg(test)]
mod test {
    use std::time::Duration;

    use super::*;

    /// Emits `n` payloads of `len` bytes for each packet, and on `tick` one of 3 bytes.
    struct Fixed {
        n: usize,
        len: usize,
        due: Option<Instant>,
    }

    impl FecEncoder for Fixed {
        fn push(&mut self, _now: Instant, packet: &[u8], emit: &mut dyn FnMut(&[u8])) {
            for _ in 0..self.n {
                emit(&vec![packet[0]; self.len]);
            }
        }

        fn tick(&mut self, _now: Instant, emit: &mut dyn FnMut(&[u8])) {
            emit(&[9, 9, 9]);
            self.due = None;
        }

        fn deadline(&self) -> Option<Instant> {
            self.due
        }

        fn forget(&mut self) {}
    }

    fn fec(n: usize, len: usize, due: Option<Instant>) -> FecTx {
        let mut fec = FecTx::new(Ssrc::from(7));
        fec.set_pt(Some(Pt::from(49)));
        fec.set_encoder(Some(Box::new(Fixed { n, len, due })));
        fec
    }

    #[test]
    fn repair_packets_reach_the_pacer_and_the_queue_size_at_the_next_timeout() {
        let now = Instant::now();
        let mut fec = fec(2, 100, None);
        fec.on_media_sent(now, &[1; 20], 90);
        assert!(fec.need_timeout());
        assert!(fec.peek().is_none(), "not visible before a timeout");
        assert!(fec.queue_state(now).is_none());

        let later = now + Duration::from_millis(5);
        fec.handle_timeout(later, 0);
        assert!(!fec.need_timeout());
        let snapshot = fec.queue_state(later).unwrap();
        assert_eq!((snapshot.byte_size, snapshot.packet_count), (200, 2));
        assert_eq!(snapshot.priority, QueuePriority::Media);

        let (payload, timestamp, pt, seq_no) = fec.peek().unwrap();
        assert_eq!((payload.len(), timestamp, pt), (100, 90, Pt::from(49)));
        fec.sent_one();
        let (_, _, _, next) = fec.peek().unwrap();
        assert_eq!(*next, *seq_no + 1);
        fec.sent_one();
        assert!(fec.peek().is_none());
        assert!(fec.queue_state(later).is_none());
        assert_eq!(fec.sent(), (2, 200));
    }

    #[test]
    fn the_encoder_timer_runs_in_a_timeout_once_due() {
        let now = Instant::now();
        let due = now + Duration::from_millis(100);
        let mut fec = fec(1, 10, Some(due));
        assert_eq!(fec.deadline(), Some(due));
        fec.handle_timeout(now, 0);
        assert!(fec.peek().is_none(), "not due yet");
        fec.handle_timeout(due, 1234);
        let (payload, timestamp, _, _) = fec.peek().unwrap();
        assert_eq!((payload, timestamp), (&[9u8, 9, 9][..], 1234));
        assert_eq!(fec.deadline(), None);
    }

    #[test]
    fn without_a_payload_type_nothing_is_offered_to_the_pacer() {
        let now = Instant::now();
        let mut fec = fec(2, 100, None);
        fec.on_media_sent(now, &[1; 20], 0);
        fec.handle_timeout(now, 0);
        fec.pt = None;
        assert!(fec.queue_state(now).is_none());
        assert!(fec.peek().is_none());
    }

    #[test]
    fn a_negotiation_without_flexfec_drops_the_encoder_and_its_queue() {
        let now = Instant::now();
        let mut fec = fec(2, 100, None);
        fec.on_media_sent(now, &[1; 20], 0);
        fec.handle_timeout(now, 0);
        fec.set_pt(None);
        assert!(!fec.has_encoder());
        fec.set_pt(Some(Pt::from(49)));
        assert!(fec.peek().is_none(), "the queue went with the encoder");
    }

    #[test]
    fn replacing_the_encoder_drops_what_it_queued() {
        let now = Instant::now();
        let mut fec = fec(3, 10, None);
        fec.on_media_sent(now, &[1; 20], 0);
        fec.handle_timeout(now, 0);
        assert!(fec.peek().is_some());
        fec.set_encoder(None);
        assert!(fec.peek().is_none());
        assert!(!fec.has_encoder());
        fec.on_media_sent(now, &[1; 20], 0);
        fec.handle_timeout(now, 0);
        assert!(fec.peek().is_none(), "no encoder, nothing made");
        assert_eq!(fec.sent(), (0, 0));
    }

    #[test]
    fn buffers_are_reused() {
        let now = Instant::now();
        let mut fec = fec(4, 1000, None);
        for _ in 0..3 {
            fec.on_media_sent(now, &[1; 20], 0);
            fec.handle_timeout(now, 0);
            while fec.peek().is_some() {
                fec.sent_one();
            }
        }
        assert_eq!(fec.free.len(), 4, "four buffers serve every round");
    }
}
