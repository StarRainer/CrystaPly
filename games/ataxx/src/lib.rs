//! Botzone Ataxx on a 7×7 board. Each action is a complete turn.
//!
//! A clone identifies only the destination. A jump also identifies the
//! source because that square becomes empty. Use [Board::play] to validate
//! both coordinates from a replay, including a noncanonical clone source.

mod action;
mod board;
pub mod neural;

pub use self::action::{Action, POLICY_SIZE, Square, Symmetry, Turn};
pub use self::board::{Board, MAX_PLIES, Player};

/// Initial search prior and value before a neural model is available.
pub fn bootstrap(board: &Board, actions: &mut [(Action, f32)]) -> f32 {
    use crystaply_engine::TreePosition;
    for (action, logit) in actions {
        *logit = (board.material_gain(*action) as f32).ln_1p();
    }
    board.value()
}
