use crate::Turn;
use crate::evaluation::{neighbors, reach};
use crate::movegen::{squares, targets};
use crystaply_engine::{Game, Position, TreePosition};

/// A zero-based square with (0, 0) at the top left.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Square(pub(crate) u8);

impl Square {
    pub fn new(x: u8, y: u8) -> Option<Self> {
        if x < 8 && y < 8 {
            Some(Self(y * 8 + x))
        } else {
            None
        }
    }

    pub fn xy(self) -> (u8, u8) {
        (self.0 % 8, self.0 / 8)
    }

    pub(crate) fn bit(self) -> u64 {
        1 << self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Player {
    Black,
    White,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Move { from: Square, to: Square },
    Shoot { to: Square },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Board {
    queens: [u64; 2],
    arrows: u64,
    player: Player,
    shooter: Option<Square>,
}

impl Default for Board {
    fn default() -> Self {
        // Black starts at (2,0), (5,0), (0,2) and (7,2). White mirrors it.
        let black = 0x0081_0024_u64;
        Self {
            queens: [black, black.swap_bytes()],
            arrows: 0,
            player: Player::Black,
            shooter: None,
        }
    }
}

impl Board {
    /// Piece masks in side-to-move order, obstacles and the pending shooter.
    pub fn planes(&self) -> (u64, u64, u64, Option<Square>) {
        let side = self.player as usize;
        (
            self.queens[side],
            self.queens[1 - side],
            self.arrows,
            self.shooter,
        )
    }

    pub(crate) fn pieces(&self, player: Player) -> u64 {
        self.queens[player as usize]
    }

    pub(crate) fn at_turn_start(&self) -> bool {
        self.shooter.is_none()
    }

    pub(crate) fn occupied(&self) -> u64 {
        self.queens[0] | self.queens[1] | self.arrows
    }
}

impl Game for Board {
    type Player = Player;
    type Action = Action;

    fn to_move(&self) -> Player {
        self.player
    }

    fn legal_actions(&self) -> impl Iterator<Item = Action> {
        let occupied = self.occupied();
        let sources = self
            .shooter
            .map_or(self.queens[self.player as usize], Square::bit);
        squares(sources).flat_map(move |from| {
            squares(targets(from, occupied)).map(move |to| match self.shooter {
                Some(_) => Action::Shoot { to },
                None => Action::Move { from, to },
            })
        })
    }

    fn after(&self, action: Action) -> Option<Self> {
        if !self.legal_actions().any(|candidate| candidate == action) {
            return None;
        }
        Some(self.advance(action))
    }
}

impl TreePosition for Board {
    fn sample(&self, random: u64) -> Option<Action> {
        let empty = !self.occupied();
        let sources = self.shooter.map_or(self.pieces(self.player), Square::bit);
        let mut masks = [(Square(0), 0_u64); 4];
        let mut total = 0;
        for (slot, from) in masks.iter_mut().zip(squares(sources)) {
            let targets = reach(from.bit(), empty);
            total += targets.count_ones();
            *slot = (from, targets);
        }
        let mut rank = ((u128::from(random) * u128::from(total)) >> 64) as u32;
        for (from, targets) in masks {
            let count = targets.count_ones();
            if rank < count {
                let to = squares(targets).nth(rank as usize)?;
                return Some(if self.shooter.is_some() {
                    Action::Shoot { to }
                } else {
                    Action::Move { from, to }
                });
            }
            rank -= count;
        }
        None
    }

    fn value(&self) -> f32 {
        if self.at_turn_start() && !self.can_play() {
            return -1.0;
        }
        let score = self.estimate() as f32;
        score / (score * score + 512.0 * 512.0).sqrt()
    }

    fn advance(&self, action: Action) -> Self {
        let mut next = *self;
        match action {
            Action::Move { from, to } => {
                next.queens[self.player as usize] ^= from.bit() | to.bit();
                next.shooter = Some(to);
            }
            Action::Shoot { to } => {
                next.arrows |= to.bit();
                next.shooter = None;
                next.player = match self.player {
                    Player::Black => Player::White,
                    Player::White => Player::Black,
                };
            }
        }
        next
    }
}

impl Position for Board {
    type Turn = Turn;

    fn moves(&self) -> impl Iterator<Item = Turn> + '_ {
        self.turns()
    }

    fn play_generated(&self, turn: Turn) -> Self {
        let mut next = *self;
        next.queens[self.player as usize] ^= turn.from.bit() | turn.to.bit();
        next.arrows |= turn.arrow.bit();
        next.player = match self.player {
            Player::Black => Player::White,
            Player::White => Player::Black,
        };
        debug_assert_eq!(self.play(turn), Some(next));
        next
    }

    fn static_score(&self) -> i32 {
        self.evaluate().expect("complete turn required")
    }

    fn can_play(&self) -> bool {
        self.at_turn_start() && neighbors(self.pieces(self.player)) & !self.occupied() != 0
    }

    fn legal(&self, turn: Turn) -> bool {
        let from = turn.from.bit();
        let to = turn.to.bit();
        let empty = !self.occupied();
        self.at_turn_start()
            && self.pieces(self.player) & from != 0
            && reach(from, empty) & to != 0
            && reach(to, empty ^ from ^ to) & turn.arrow.bit() != 0
    }

    fn priority(&self, turn: Turn) -> i32 {
        let opponent = self.queens[1 - self.player as usize];
        let empty = (!self.occupied() | turn.from.bit()) & !turn.arrow.bit();
        let pressure = (neighbors(turn.arrow.bit()) & opponent).count_ones();
        let access = (neighbors(turn.to.bit()) & empty).count_ones();
        let before = (neighbors(turn.from.bit()) & !self.occupied()).count_ones();
        (access + pressure * 2) as i32 - before as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_perspective_negates_static_score() {
        let mut board = Board::default();
        for i in 1..=56 {
            let turns: Vec<_> = board.turns().collect();
            if turns.is_empty() {
                break;
            }
            board = board.play(turns[i * 137 % turns.len()]).unwrap();
            let other = match board.player {
                Player::Black => Player::White,
                Player::White => Player::Black,
            };
            let flipped = Board {
                player: other,
                ..board
            };
            assert_eq!(board.evaluate().unwrap(), -flipped.evaluate().unwrap());
        }
    }
}
