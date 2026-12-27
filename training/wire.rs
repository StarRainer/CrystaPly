//! Single in-flight request. Framing and order are mirrored in training.wire.
use super::{Evaluator, Reply, Request, Result, Scheduler};
use crystaply_engine::TreePosition;
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

const LIMIT: usize = 32 * 1024 * 1024;

pub struct Layout<P: TreePosition> {
    pub require_reference: bool,
    pub side: u8,
    pub planes: u8,
    pub pad: u16,
    pub max_actions: usize,
    pub index: fn(P::Action) -> usize,
    pub features: fn(&P, u8) -> [u64; 16],
}

type Reference<'a, P> = &'a dyn Fn(&P, &mut [(<P as crystaply_engine::Game>::Action, f32)]) -> f32;

#[derive(Default)]
struct Profile {
    checked: u64,
    changed: u64,
    value_error: f32,
    logit_error: f32,
    min_changed_gap: Option<f32>,
    encoding: Duration,
    exchange: Duration,
    decoding: Duration,
}

pub struct Channel<'a, P: TreePosition> {
    input: io::StdinLock<'static>,
    output: io::StdoutLock<'static>,
    layout: Layout<P>,
    job: u64,
    batch: u64,
    check: Option<Reference<'a, P>>,
    profile: Profile,
}

impl<P: TreePosition> Channel<'_, P> {
    fn send(&mut self, kind: u8, data: &[u8]) -> Result<()> {
        if data.len() > LIMIT {
            return Err("oversized result frame".into());
        }
        self.output.write_all(&(data.len() as u32).to_le_bytes())?;
        self.output.write_all(&[kind])?;
        self.output.write_all(&self.job.to_le_bytes())?;
        self.output.write_all(data)?;
        self.output.flush()?;
        Ok(())
    }

    fn read_header(&mut self) -> Result<(u8, usize)> {
        let mut header = [0; 13];
        self.input.read_exact(&mut header)?;
        let length = u32::from_le_bytes(header[..4].try_into()?) as usize;
        let job = u64::from_le_bytes(header[5..].try_into()?);
        if job == 0 || (self.job != 0 && job != self.job) {
            return Err("bad job number".into());
        }
        self.job = job;
        Ok((header[4], length))
    }

    fn read(&mut self) -> Result<(u8, Vec<u8>)> {
        let (kind, length) = self.read_header()?;
        if length > LIMIT {
            return Err("oversized frame".into());
        }
        let mut data = vec![0; length];
        self.input.read_exact(&mut data)?;
        Ok((kind, data))
    }

    fn expect(&mut self, kind: u8) -> Result<Vec<u8>> {
        let (actual, data) = self.read()?;
        if actual != kind {
            return Err("unexpected frame".into());
        }
        Ok(data)
    }

    fn handshake(&mut self, model: &[u8]) -> Result<()> {
        // Bind both ends to every model byte even for equal-shaped networks.
        // In a teacher match the payload also includes the frozen checkpoint.
        let mut descriptor = b"CPB2".to_vec();
        descriptor.extend([self.layout.side, self.layout.planes, 1, 32]);
        descriptor.extend_from_slice(&self.layout.pad.to_le_bytes());
        descriptor.extend_from_slice(&(self.layout.max_actions as u16).to_le_bytes());
        let (kind, length) = self.read_header()?;
        if kind != b'H' || length.checked_sub(descriptor.len()) != Some(model.len()) {
            return Err("invalid handshake type or length".into());
        }
        let mut buffer = [0; 16 * 1024];
        for expected in [descriptor.as_slice(), model] {
            for chunk in expected.chunks(buffer.len()) {
                let received = &mut buffer[..chunk.len()];
                self.input.read_exact(received)?;
                if received != chunk {
                    return Err("model, precision, or feature layout mismatch".into());
                }
            }
        }
        self.send(b'K', &descriptor)
    }

    fn verify(&mut self, req: &Request<'_, P>, r: &Reply) -> Result<()> {
        let Some(reference) = self.check else {
            return Ok(());
        };
        let mut actions = req.leaf.actions.to_vec();
        let expected = reference(req.leaf.board, &mut actions);
        if !expected.is_finite() || actions.iter().any(|p| !p.1.is_finite()) {
            return Err("non-finite CPU reference".into());
        }
        let stats = &mut self.profile;
        stats.checked += 1;
        stats.value_error = stats.value_error.max((expected - r.value).abs());
        let mut best = 0;
        let mut actual = 0;
        for (i, (&(_, a), &b)) in actions.iter().zip(&r.logits).enumerate() {
            stats.logit_error = stats.logit_error.max((a - b).abs());
            if a > actions[best].1 {
                best = i;
            }
            if b > r.logits[actual] {
                actual = i;
            }
        }
        if actual != best {
            stats.changed += 1;
            let gap = actions[best].1 - actions[actual].1;
            stats.min_changed_gap = Some(stats.min_changed_gap.map_or(gap, |old| old.min(gap)));
        }
        if stats.value_error >= 2e-5 || stats.logit_error >= 2e-4 {
            return Err(format!(
                "prediction disagrees at tree {} request {} (value {}, logit {})",
                req.tree, req.leaf.sequence, stats.value_error, stats.logit_error
            )
            .into());
        }
        Ok(())
    }

    fn finish(&mut self, scheduler: &str) -> Result<()> {
        let stats = &self.profile;
        let gap = stats
            .min_changed_gap
            .map_or("null".to_owned(), |x| x.to_string());
        let report = format!(
            r#"{{"batches":{},"checked":{},"max_value_error":{},"max_logit_error":{},"top_changes":{},"min_changed_gap":{},"pack_ns":{},"exchange_ns":{},"decode_ns":{}}}"#,
            self.batch,
            stats.checked,
            stats.value_error,
            stats.logit_error,
            stats.changed,
            gap,
            stats.encoding.as_nanos(),
            stats.exchange.as_nanos(),
            stats.decoding.as_nanos()
        );
        self.send(
            b'Z',
            format!(r#"{{"wire":{report},"scheduler":{scheduler}}}"#).as_bytes(),
        )
    }
}

impl<P: TreePosition> Evaluator<P> for Channel<'_, P> {
    fn evaluate(&mut self, requests: &[Request<'_, P>]) -> Result<Vec<Reply>> {
        let start = Instant::now();
        self.batch = self.batch.checked_add(1).ok_or("too many batches")?;
        let width = requests
            .iter()
            .map(|q| q.leaf.actions.len())
            .max()
            .ok_or("empty batch")?;
        if width > self.layout.max_actions || width == 0 || requests.len() > 512 {
            return Err("invalid evaluation shape".into());
        }
        let mut frame = self.batch.to_le_bytes().to_vec();
        frame.extend_from_slice(&(requests.len() as u16).to_le_bytes());
        frame.extend_from_slice(&(width as u16).to_le_bytes());
        for (number, q) in requests.iter().enumerate() {
            frame.extend_from_slice(&q.tree.to_le_bytes());
            frame.extend_from_slice(&q.leaf.sequence.to_le_bytes());
            frame.extend_from_slice(&(q.leaf.actions.len() as u16).to_le_bytes());
            frame.extend_from_slice(&(number as u16).to_le_bytes());
        }
        let metadata = frame.len();
        for q in requests {
            for &(a, _) in q.leaf.actions {
                let id = u16::try_from((self.layout.index)(a))?;
                if id >= self.layout.pad {
                    return Err("invalid legal action".into());
                }
                frame.extend_from_slice(&id.to_le_bytes());
            }
            for _ in q.leaf.actions.len()..width {
                frame.extend_from_slice(&self.layout.pad.to_le_bytes());
            }
        }
        let identity = frame.len();
        for q in requests {
            let masks = (self.layout.features)(q.leaf.board, self.layout.planes);
            for plane in &masks[..self.layout.planes as usize] {
                frame.extend_from_slice(&plane.to_le_bytes());
            }
        }
        self.profile.encoding += start.elapsed();
        let start = Instant::now();
        self.send(b'E', &frame)?;
        let response = self.expect(b'R')?;
        self.profile.exchange += start.elapsed();
        let start = Instant::now();
        // The response must echo the actual policy indices used in projection.
        let scores = response
            .strip_prefix(&frame[..12])
            .and_then(|tail| tail.strip_prefix(&frame[metadata..identity]))
            .ok_or("unexpected batch, tree, sequence or policy indices")?;
        if scores.len() != requests.len() * (width + 5) * 4 {
            return Err("incorrect result length".into());
        }
        let mut replies = Vec::with_capacity(requests.len());
        for ((req, bytes), token) in requests
            .iter()
            .zip(scores.chunks_exact((width + 5) * 4))
            .zip(frame[12..metadata].chunks_exact(16))
        {
            // Tree, sequence, count and row travelled with the board through
            // the graph and were copied back in the same row as its scores.
            let mut row = bytes
                .strip_prefix(token)
                .ok_or("prediction row identity mismatch")?
                .chunks_exact(4)
                .map(|n| f32::from_le_bytes(n.try_into().unwrap()));
            let value = row.next().unwrap();
            let logits: Vec<_> = row.by_ref().take(req.leaf.actions.len()).collect();
            if !(-1.0..=1.0).contains(&value)
                || logits.iter().any(|s| !s.is_finite())
                || row.any(|s| s != -1e9)
            {
                return Err("invalid result or padding".into());
            }
            let reply = Reply {
                tree: req.tree,
                sequence: req.leaf.sequence,
                value,
                logits,
            };
            self.verify(req, &reply)?;
            replies.push(reply);
        }
        self.profile.decoding += start.elapsed();
        Ok(replies)
    }
}

pub fn serve<P: TreePosition>(
    model: &[u8],
    layout: Layout<P>,
    reference: Reference<'_, P>,
    mut args: impl Iterator<Item = String>,
    mut window: impl FnMut(&[u8], &mut Scheduler, &mut Channel<'_, P>) -> Result<Vec<u8>>,
) -> Result<()> {
    let mut pool = Scheduler::parse(&mut args, layout.max_actions)?;
    let check = match args.next().as_deref() {
        Some("check") => Some(reference),
        Some("run") if !layout.require_reference => None,
        Some("run") => return Err("native inference checks required".into()),
        _ => return Err("missing comparison mode".into()),
    };
    if args.next().is_some() {
        return Err("unexpected protocol option".into());
    }
    let mut channel = Channel {
        input: io::stdin().lock(),
        output: io::stdout().lock(),
        layout,
        job: 0,
        batch: 0,
        check,
        profile: Profile::default(),
    };
    channel.handshake(model)?;
    let mut expected = 1u64;
    loop {
        let (kind, data) = channel.read()?;
        if kind == b'F' && data.is_empty() && expected > 1 {
            if channel.input.read(&mut [0u8])? != 0 {
                return Err("trailing data after finish".into());
            }
            channel.finish(&pool.stats.report())?;
            return Ok(());
        }
        let id = expected.to_le_bytes();
        if kind != b'W' || !data.starts_with(&id) || data.len() <= 8 || channel.expect(b'G')? != id
        {
            return Err("invalid or incomplete task window".into());
        }
        match window(&data[8..], &mut pool, &mut channel) {
            Ok(result) => {
                channel.send(b'A', &result)?;
                channel.send(b'D', &id)?;
            }
            Err(error) => {
                channel.send(b'X', b"window failed")?;
                return Err(error);
            }
        }
        expected += 1;
    }
}
