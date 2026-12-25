//! Policy plane zero scores clones. The other 16 planes score jumps by
//! source offset. The final plane pools to a value for the side to move.
use super::{Action, Board, bootstrap};
use crystaply_engine::neural::Residual;

trait Predictor: Sync {
    fn predict(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32;
}

impl<const C: usize> Predictor for Residual<C, 18> {
    fn predict(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32 {
        let mut scores = [[0.; 18]; 49];
        let mut total = 0.;
        self.forward::<7, 8>(board.features(), |i, row, weights, mut out| {
            for (&a, w) in row.iter().zip(weights) {
                for j in 0..18 {
                    out[j] += a * w[j];
                }
            }
            scores[i] = out;
            total += out[17];
        });
        for (action, score) in actions {
            let index = action.policy_index();
            *score = scores[index % 49][index / 49];
        }
        // Convert the mean win logit to a signed expectation.
        (total / 98.).tanh()
    }
}

/// Share one frozen evaluator between workers. The default uses the
/// bootstrap policy so the first generation needs no weights.
#[derive(Default)]
pub struct Evaluator(Option<Box<dyn Predictor>>);

impl Evaluator {
    pub fn load(bytes: &[u8]) -> Result<Self, &'static str> {
        let global = match bytes.get(..8).ok_or("short model")? {
            b"CPAXNET1" => false,
            b"CPAXNET2" => true,
            _ => return Err("unknown Ataxx model"),
        };
        let model: Box<dyn Predictor> = match bytes.get(8..12) {
            Some([16, 0, 0, 0]) => Box::new(Residual::<16, 18>::load(bytes, 8, global)?),
            Some([24, 0, 0, 0]) => Box::new(Residual::<24, 18>::load(bytes, 8, global)?),
            Some([32, 0, 0, 0]) => Box::new(Residual::<32, 18>::load(bytes, 8, global)?),
            Some([48, 0, 0, 0]) => Box::new(Residual::<48, 18>::load(bytes, 8, global)?),
            _ => return Err("unsupported Ataxx model width"),
        };
        Ok(Self(Some(model)))
    }

    /// Write raw logits only for the actions selected by the rules engine.
    pub fn evaluate(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32 {
        match &self.0 {
            Some(model) => model.predict(board, actions),
            None => bootstrap(board, actions),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_engine::Game;

    #[test]
    fn load_and_project_all_widths() {
        for width in [16u32, 24, 32, 48] {
            let mut bytes = b"CPAXNET1".to_vec();
            bytes.extend_from_slice(&width.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.resize(16 + 4 * (73 + 18) * width as usize, 0);
            for i in 0..18 {
                bytes.extend_from_slice(&(i as f32 / 16.).to_le_bytes());
            }
            let board = Board::default();
            let mut actions: Vec<_> = board.legal_actions().map(|a| (a, -1.)).collect();
            let model = Evaluator::load(&bytes).unwrap();
            let value = model.evaluate(&board, &mut actions);
            assert!((value - (17_f32 / 32.).tanh()).abs() < 1e-6);
            for (a, score) in actions {
                assert_eq!(score, (a.policy_index() / 49) as f32 / 16.);
            }
            bytes.pop();
            assert!(Evaluator::load(&bytes).is_err());
        }
        assert!(Evaluator::load(b"CPAZNET1").is_err());
    }
}
