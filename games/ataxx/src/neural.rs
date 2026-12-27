//! Policy plane zero scores clones. The other 16 planes score jumps by
//! source offset. The final plane pools to a value for the side to move.
use super::{Action, Board, bootstrap};
use crystaply_engine::neural::{LoadModel, PolicyRow, Projection, Residual};

trait Predictor: Sync {
    fn batch(&self, rows: &mut [PolicyRow<'_, Board>]);
    fn predict(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32;
}

impl<const C: usize> Predictor for Residual<C, 18> {
    fn predict(&self, board: &Board, actions: &mut [(Action, f32)]) -> f32 {
        let mut scores = [[0.; 18]; 49];
        let masks = board.features();
        let value = self.predict::<7, 8>(masks, &mut scores, |i| projection(&masks, i));
        for (action, score) in actions {
            *score = logit(&scores, *action);
        }
        value
    }

    fn batch(&self, rows: &mut [PolicyRow<'_, Board>]) {
        self.predict_batch::<7, 8, Board>(rows, Board::features, projection, logit);
    }
}

fn projection(masks: &[u64; 8], i: usize) -> Projection {
    let bit = 1 << i;
    if masks[5] & bit != 0 {
        Projection::All
    } else if masks[3] & bit != 0 {
        Projection::Single(0)
    } else {
        Projection::ValueOnly
    }
}

fn logit(scores: &[[f32; 18]], action: Action) -> f32 {
    let index = action.policy_index();
    scores[index % 49][index / 49]
}

/// Share one frozen evaluator between workers. The default uses the
/// bootstrap policy so the first generation needs no weights.
#[derive(Default)]
pub struct Evaluator(Option<Box<dyn Predictor>>);

impl LoadModel for Evaluator {
    fn load_width<const C: usize>(bytes: &[u8]) -> Result<Self, &'static str> {
        let global = match bytes.get(..8).ok_or("short model")? {
            b"CPAXNET1" => false,
            b"CPAXNET2" => true,
            _ => return Err("unknown Ataxx model"),
        };
        let model = Residual::<C, 18>::load(bytes, 8, global)?;
        Ok(Self(Some(Box::new(model))))
    }
}

impl Evaluator {
    pub fn load(bytes: &[u8]) -> Result<Self, &'static str> {
        Self::from_weights(bytes)
    }

    /// Fill legal logits and values for independent search trees in order.
    pub fn evaluate_batch(&self, rows: &mut [PolicyRow<'_, Board>]) {
        match &self.0 {
            Some(model) => model.batch(rows),
            None => {
                for row in rows {
                    row.value = bootstrap(row.board, &mut row.actions);
                }
            }
        }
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
    fn wide_context_batches_preserve_each_legal_score_after_reuse() {
        let mut bytes = b"CPAXNET2".to_vec();
        bytes.extend_from_slice(&128u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let mut seed = 12345u32;
        let parameters = 73 * 128 + 2 * (9 * 128 + 1) * 128 + 129 * 18 + 257 * 256;
        for _ in 0..parameters {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bytes.extend_from_slice(&(seed as i32 as f32 / (1u64 << 36) as f32).to_le_bytes());
        }
        let model = Evaluator::load(&bytes).unwrap();
        let start = Board::default();
        let mut boards = vec![start.clone()];
        boards.extend(
            start
                .legal_actions()
                .map(|action| start.after(action).unwrap()),
        );
        assert_eq!(boards.len(), 17);
        let mut expected: Vec<_> = boards
            .iter()
            .map(|board| {
                let mut actions: Vec<_> = board.legal_actions().map(|a| (a, f32::NAN)).collect();
                let value = model.evaluate(board, &mut actions);
                (board, value, actions)
            })
            .collect();
        for count in [0, 1, 17, 3, 16] {
            expected.rotate_left(1);
            let mut rows: Vec<_> = expected[..count]
                .iter()
                .map(|&(board, _, _)| PolicyRow {
                    board,
                    value: f32::NAN,
                    actions: board.legal_actions().map(|a| (a, f32::NAN)).collect(),
                })
                .collect();
            model.evaluate_batch(&mut rows);
            for (row, (board, value, actions)) in rows.iter().zip(&expected) {
                assert_eq!(row.board, *board);
                assert!(row.value.is_finite());
                assert_eq!(row.value.to_bits(), value.to_bits());
                assert_eq!(row.actions.len(), actions.len());
                for ((a, score), (b, reference)) in row.actions.iter().zip(actions) {
                    assert_eq!(a, b);
                    assert!(score.is_finite());
                    assert_eq!(score.to_bits(), reference.to_bits());
                }
            }
        }
    }

    #[test]
    fn load_and_project_all_widths() {
        for width in [16u32, 24, 32, 48, 128] {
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
