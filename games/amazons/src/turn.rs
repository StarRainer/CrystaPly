use crate::movegen::{squares, targets};
use crate::{Action, Board, Square};
use crystaply_engine::Game;

/// A queen move and a shot, in that order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Turn {
    pub from: Square,
    pub to: Square,
    pub arrow: Square,
}

impl Board {
    pub fn play(&self, turn: Turn) -> Option<Self> {
        self.after(Action::Move {
            from: turn.from,
            to: turn.to,
        })?
        .after(Action::Shoot { to: turn.arrow })
    }

    pub fn turns(&self) -> impl Iterator<Item = Turn> + '_ {
        let occupied = self.occupied();
        self.legal_actions()
            .filter_map(|action| match action {
                Action::Move { from, to } => Some((from, to)),
                Action::Shoot { .. } => None,
            })
            .flat_map(move |(from, to)| {
                let rays = targets(to, occupied ^ from.bit() ^ to.bit());
                squares(rays).map(move |arrow| Turn { from, to, arrow })
            })
    }
}
