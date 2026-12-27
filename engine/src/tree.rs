//! Rules and root statistics for searches over individual actions.

use super::Game;

/// An exact score relative to the side to move.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[repr(i8)]
pub enum Outcome {
    Loss = -1,
    Draw = 0,
    Win = 1,
}

/// Games have finite turns. Positions may own a game-specific history.
pub trait TreePosition: Game + Clone {
    /// Only called for actions generated from this position.
    fn advance(&self, action: Self::Action) -> Self;

    /// Called only when no legal action remains. Scoring games can override
    /// the normal-play convention used by Amazons.
    fn no_moves(&self) -> Outcome {
        Outcome::Loss
    }

    /// A proof for the side to move at a turn boundary. Unknown positions
    /// must return None. The search still expands the root to obtain a turn.
    fn proven_win(&self) -> Option<bool> {
        None
    }

    /// Map a uniform integer to a legal action in iterator order.
    fn sample(&self, random: u64) -> Option<Self::Action> {
        let count = self.legal_actions().count();
        let rank = ((u128::from(random) * count as u128) >> 64) as usize;
        self.legal_actions().nth(rank)
    }
}

/// Root statistics for a single action, including unvisited legal alternatives.
pub struct Visits<A> {
    pub actions: Vec<(A, u32)>,
    pub value: f32,
}
