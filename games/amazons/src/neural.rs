//! Single-position and batched inference for the 8x8 Amazons policy and value network.
//! Convolution weights include frozen batch normalization and are stored HWIO.
use crate::movegen::{neighbors, reach};
use crate::{Action, Board};
use crystaply_engine::neural::{LoadModel, PolicyRow, Projection, Residual};

/// Width-independent inference for a frozen network shared by CPU workers.
pub trait Predictor: Sync {
    fn predict(&self, board: &Board) -> Prediction;

    /// Fill legal logits and values for independent search trees in order.
    fn evaluate_batch(&self, rows: &mut [PolicyRow<'_, Board>]) {
        for row in rows {
            row.value = self.evaluate(row.board, &mut row.actions);
        }
    }

    /// Project predictions onto the current legal actions for PUCT.
    fn evaluate(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32 {
        let prediction = self.predict(board);
        for (action, logit) in actions {
            *logit = prediction.logit(*action);
        }
        prediction.value
    }
}

/// Select the compiled width from the file header once. Each network keeps
/// its specialized kernels, and the caller can release the source bytes.
pub fn load_model(bytes: &[u8]) -> Result<Box<dyn Predictor>, &'static str> {
    Box::<dyn Predictor>::from_weights(bytes)
}

impl LoadModel for Box<dyn Predictor> {
    fn load_width<const C: usize>(bytes: &[u8]) -> Result<Self, &'static str> {
        Ok(Box::new(Network::<C>::load(bytes)?))
    }
}

impl<const C: usize> Predictor for Network<C> {
    fn predict(&self, board: &Board) -> Prediction {
        Network::predict(self, board)
    }

    fn evaluate_batch(&self, rows: &mut [PolicyRow<'_, Board>]) {
        if self.inner.inputs() == 8 {
            self.inner.predict_batch::<8, 8, Board>(
                rows,
                feature_planes::<8>,
                projection::<8>,
                logit,
            );
        } else {
            self.inner.predict_batch::<8, 16, Board>(
                rows,
                feature_planes::<16>,
                projection::<16>,
                logit,
            );
        }
    }
}

/// Fixed-width evaluator. Use [`load_model`] when loading an exported file.
pub struct Network<const C: usize> {
    inner: Residual<C, 60>,
}

pub struct Prediction {
    scores: [[f32; 60]; 64],
    pub value: f32,
}

impl Prediction {
    /// Unnormalized logit. Only call on legal actions for this position.
    pub fn logit(&self, action: Action) -> f32 {
        logit(&self.scores, action)
    }
}

fn logit(scores: &[[f32; 60]], action: Action) -> f32 {
    match action {
        Action::Shoot { to } => scores[usize::from(to.index())][2],
        Action::Move { from, to } => {
            let (x, y) = from.xy();
            let (u, v) = to.xy();
            let dx = u as i8 - x as i8;
            let dy = v as i8 - y as i8;
            let direction = (dy.signum() + 1) * 3 + dx.signum() + 1;
            let ray = (direction - i8::from(direction > 4)) as usize;
            let distance = dx.unsigned_abs().max(dy.unsigned_abs()) as usize;
            let row = &scores[usize::from(from.index())];
            row[0] + scores[usize::from(to.index())][1] + row[3 + 7 * ray + distance - 1]
        }
    }
}

#[derive(Default)]
struct DistanceMap {
    first: [u64; 2],
    immediate: [u64; 2],
    seen: [u64; 2],
}

/// Flood both distance maps in lockstep. A tie contributes to neither side.
/// Previously visited empty squares still transmit a queen ray.
fn distance_map(mut a: u64, mut b: u64, empty: u64, queen: bool) -> DistanceMap {
    let mut seen_a = 0;
    let mut seen_b = 0;
    let mut result = DistanceMap::default();
    let step = |bits| {
        if queen {
            reach(bits, empty)
        } else {
            neighbors(bits) & empty
        }
    };
    let mut unclaimed = empty;
    loop {
        a = step(a) & !seen_a;
        b = step(b) & !seen_b;
        if a | b == 0 {
            break;
        }
        if unclaimed == empty {
            result.immediate = [a, b];
        }
        result.first[0] |= a & !b & unclaimed;
        result.first[1] |= b & !a & unclaimed;
        unclaimed &= !(a | b);
        seen_a |= a;
        seen_b |= b;
        if seen_a & seen_b == empty {
            break;
        }
    }
    result.seen = [seen_a, seen_b];
    result
}

/// Packed input masks shared by the native evaluator and offline inference.
pub fn feature_planes<const I: usize>(board: &Board) -> [u64; I] {
    assert!(I == 8 || I == 16);
    let mut out = [0; I];
    let (us, them, walls, shooter) = board.planes();
    let free = !(us | them | walls);
    let shot = shooter.map_or(0, |s| s.bit());
    let phase = if shot == 0 { 0 } else { u64::MAX };
    if I == 8 {
        out[..8].copy_from_slice(&[
            us,
            them,
            walls,
            shot,
            phase,
            reach(us, free),
            reach(them, free),
            free,
        ]);
        return out;
    }
    let queen = distance_map(us, them, free, true);
    let king = distance_map(us, them, free, false);
    out[..16].copy_from_slice(&[
        us,
        them,
        walls,
        shot,
        phase,
        queen.immediate[0],
        queen.immediate[1],
        free,
        king.immediate[0],
        king.immediate[1],
        queen.first[0],
        queen.first[1],
        king.first[0],
        king.first[1],
        queen.seen[0] & !queen.seen[1],
        queen.seen[1] & !queen.seen[0],
    ]);
    out
}

impl<const C: usize> Network<C> {
    pub fn load(bytes: &[u8]) -> Result<Self, &'static str> {
        let (inputs, global) = match bytes.get(..8).ok_or("short model")? {
            b"CPAZNET1" => (8, false),
            b"CPAZNET2" => (16, false),
            b"CPAZNET3" => (8, true),
            b"CPAZNET4" => (16, true),
            _ => return Err("unknown model format"),
        };
        Ok(Self {
            inner: Residual::load(bytes, inputs, global)?,
        })
    }

    pub fn predict(&self, board: &Board) -> Prediction {
        if self.inner.inputs() == 8 {
            self.forward(feature_planes::<8>(board))
        } else {
            self.forward(feature_planes::<16>(board))
        }
    }

    fn forward<const I: usize>(&self, masks: [u64; I]) -> Prediction {
        let mut scores = [[0.; 60]; 64];
        let value = self
            .inner
            .predict::<8, I>(masks, &mut scores, |i| projection(&masks, i));
        Prediction { scores, value }
    }
}

fn projection<const I: usize>(masks: &[u64; I], i: usize) -> Projection {
    // Only our queens need origin and direction scores during a move.
    if masks[3] != 0 {
        Projection::Single(2)
    } else if masks[0] & (1 << i) != 0 {
        Projection::All
    } else {
        Projection::Single(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_engine::Game;

    #[test]
    fn distance_planes_keep_shared_and_exclusive_squares_separate() {
        for queen in [true, false] {
            let rooms = distance_map(1, 1 << 7, 0b0110_1110, queen);
            assert_eq!(rooms.seen, [0b0000_1110, 0b0110_0000]);
            assert_eq!(rooms.first, rooms.seen);
            let shared = distance_map(1, 1 << 6, 0b0011_1110, queen);
            assert_eq!(shared.seen, [0b0011_1110; 2]);
            if queen {
                assert_eq!(shared.immediate, shared.seen);
                assert_eq!(shared.first, [0; 2]);
            } else {
                assert_eq!(shared.immediate, [2, 32]);
                assert_eq!(shared.first, [6, 48]);
            }
        }
    }

    #[test]
    fn wide_batches_preserve_moves_and_shots_across_two_chunks_and_a_tail() {
        let mut bytes = b"CPAZNET2".to_vec();
        bytes.extend_from_slice(&128u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let mut seed = 67890u32;
        let parameters = 145 * 128 + 2 * (9 * 128 + 1) * 128 + 129 * 60;
        for _ in 0..parameters {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bytes.extend_from_slice(&(seed as i32 as f32 / (1u64 << 36) as f32).to_le_bytes());
        }
        let model = load_model(&bytes).unwrap();
        let start = Board::default();
        let mut boards = vec![start];
        for action in start.legal_actions().take(16) {
            let Action::Move { from, .. } = action else {
                unreachable!()
            };
            let shot = start.after(action).unwrap();
            boards.push(shot);
            boards.push(shot.after(Action::Shoot { to: from }).unwrap());
        }
        assert_eq!(boards.len(), 33);
        let mut rows: Vec<_> = boards
            .iter()
            .map(|board| PolicyRow {
                board,
                value: f32::NAN,
                actions: board.legal_actions().map(|a| (a, f32::NAN)).collect(),
            })
            .collect();
        model.evaluate_batch(&mut rows);
        for (row, board) in rows.iter().zip(&boards) {
            let expected = model.predict(board);
            assert_eq!(row.board, board);
            assert!(row.value.is_finite());
            assert_eq!(row.value.to_bits(), expected.value.to_bits());
            assert_eq!(row.actions.len(), board.legal_actions().count());
            for (&(a, score), action) in row.actions.iter().zip(board.legal_actions()) {
                assert_eq!(a, action);
                assert!(score.is_finite());
                assert_eq!(score.to_bits(), expected.logit(a).to_bits());
            }
        }
    }

    #[test]
    fn context_loader_requires_complete_finite_projections() {
        let mut bytes = b"CPAZNET3".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.resize(16 + 4 * (73 * 16 + 2 * 145 * 16 + 17 * 60), 0);
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.resize(bytes.len() + 4 * 33 * 32, 0);
        assert!(Network::<16>::load(&bytes).is_ok());
        let last = bytes.len() - 4;
        bytes[last..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
    }

    #[test]
    fn exported_widths_load_and_reject_truncated_weights() {
        for width in [16u32, 24, 32, 48, 128] {
            let mut bytes = b"CPAZNET1".to_vec();
            bytes.extend_from_slice(&width.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let channels = width as usize;
            bytes.resize(16 + 4 * (73 * channels + (channels + 1) * 60), 0);
            let model = load_model(&bytes).unwrap();
            assert_eq!(model.predict(&Board::default()).value, 0.0);
            bytes.pop();
            assert!(load_model(&bytes).is_err());
        }
        assert!(load_model(b"CPAZNET1").is_err());
        assert!(load_model(b"CPAZNET1xxxx").is_err());
    }

    #[test]
    fn loader_checks_shapes_finite_parameters_and_trailing_data() {
        let mut bytes = b"CPAZNET1".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.resize(16 + 4 * (73 * 16 + 17 * 60), 0);
        let model = Network::<16>::load(&bytes).unwrap();
        assert_eq!(model.predict(&Board::default()).value, 0.0);
        assert!(Network::<24>::load(&bytes).is_err());
        bytes.push(0);
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.pop();
        bytes[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
    }
}
