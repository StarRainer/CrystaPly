//! Single-position inference for the 8x8 Amazons policy and value network.
//! Convolution weights include frozen batch normalization and are stored HWIO.
use crate::evaluation::{distance_map, reach};
use crate::{Action, Board};
use crystaply_engine::neural::Residual;

/// Width-independent inference for a frozen network shared by CPU workers.
pub trait Predictor: Sync {
    fn predict(&self, board: &Board) -> Prediction;
}

/// Select the compiled width from the file header once. Each network keeps
/// its specialized kernels, and the caller can release the source bytes.
pub fn load_model(bytes: &[u8]) -> Result<Box<dyn Predictor>, &'static str> {
    match bytes.get(8..12) {
        Some([16, 0, 0, 0]) => Ok(Box::new(Network::<16>::load(bytes)?)),
        Some([24, 0, 0, 0]) => Ok(Box::new(Network::<24>::load(bytes)?)),
        Some([32, 0, 0, 0]) => Ok(Box::new(Network::<32>::load(bytes)?)),
        Some([48, 0, 0, 0]) => Ok(Box::new(Network::<48>::load(bytes)?)),
        Some(_) => Err("unsupported model width"),
        None => Err("short model"),
    }
}

impl<const C: usize> Predictor for Network<C> {
    fn predict(&self, board: &Board) -> Prediction {
        Network::predict(self, board)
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
        match action {
            Action::Shoot { to } => self.scores[usize::from(to.index())][2],
            Action::Move { from, to } => {
                let (x, y) = from.xy();
                let (u, v) = to.xy();
                let dx = u as i8 - x as i8;
                let dy = v as i8 - y as i8;
                let direction = (dy.signum() + 1) * 3 + dx.signum() + 1;
                let ray = (direction - i8::from(direction > 4)) as usize;
                let distance = dx.unsigned_abs().max(dy.unsigned_abs()) as usize;
                let row = &self.scores[usize::from(from.index())];
                row[0] + self.scores[usize::from(to.index())][1] + row[3 + 7 * ray + distance - 1]
            }
        }
    }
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
        let (us, them, walls, shooter) = board.planes();
        let free = !(us | them | walls);
        let shot = shooter.map_or(0, |s| s.bit());
        let phase = if shot == 0 { 0 } else { u64::MAX };
        if self.inner.inputs() == 8 {
            return self.forward([
                us,
                them,
                walls,
                shot,
                phase,
                reach(us, free),
                reach(them, free),
                free,
            ]);
        }
        let queen = distance_map(us, them, free, true);
        let king = distance_map(us, them, free, false);
        self.forward([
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
        ])
    }

    fn forward<const I: usize>(&self, masks: [u64; I]) -> Prediction {
        let mut scores = [[0.; 60]; 64];
        let mut total = 0.0;
        // Only our four queens can use the source and direction logits.
        // The shot policy and all other squares need just one destination
        // channel and the value channel. Keep the dense accumulation order.
        let shooting = masks[3] != 0;
        let destination = if shooting { 2 } else { 1 };
        self.inner
            .forward::<8, I>(masks, |i, row, weights, mut out| {
                if !shooting && masks[0] & (1 << i) != 0 {
                    for (&a, w) in row.iter().zip(weights) {
                        for j in 0..60 {
                            out[j] += a * w[j];
                        }
                    }
                } else {
                    let (mut policy, mut value) = (out[destination], out[59]);
                    for (&a, w) in row.iter().zip(weights) {
                        policy += a * w[destination];
                        value += a * w[59];
                    }
                    out[destination] = policy;
                    out[59] = value;
                }
                total += out[59];
                scores[i] = out;
            });
        Prediction {
            scores,
            value: (total / 128.0).tanh(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for width in [16u32, 24, 32, 48] {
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
