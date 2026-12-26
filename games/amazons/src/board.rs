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

    /// Row-major bit index shared by training records and inference.
    pub fn index(self) -> u8 {
        self.0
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

impl Action {
    /// Flat action ID shared by the self-play and reanalysis formats.
    pub fn policy_index(self) -> usize {
        let (src, dst) = self.policy_indices();
        usize::from(src) * 64 + usize::from(dst)
    }

    /// The extra source row (64) represents a shot. Its origin is already
    /// fixed by the board. The flat policy index is `64 * source + target`.
    pub fn policy_indices(self) -> (u8, u8) {
        match self {
            Self::Move { from, to } => (from.index(), to.index()),
            Self::Shoot { to } => (64, to.index()),
        }
    }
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
    /// Restore a side-relative snapshot. Exactly one arrow has been placed
    /// per completed turn. A pending shot is still the mover's decision.
    pub fn from_planes(us: u64, them: u64, arrows: u64, shooter: Option<Square>) -> Option<Self> {
        if us.count_ones() != 4
            || them.count_ones() != 4
            || us & them != 0
            || (us | them) & arrows != 0
            || shooter.is_some_and(|s| us & s.bit() == 0 || targets(s, us | them | arrows) == 0)
        {
            return None;
        }
        let (player, queens) = if arrows.count_ones().is_multiple_of(2) {
            (Player::Black, [us, them])
        } else {
            (Player::White, [them, us])
        };
        Some(Self {
            queens,
            arrows,
            player,
            shooter,
        })
    }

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
    fn proven_win(&self) -> Option<bool> {
        if self.shooter.is_some() {
            return None;
        }
        let (us, them, walls, _) = self.planes();
        // Flood through queens as well as empty cells. A queen may later
        // vacate its square, so it cannot act as a permanent barrier.
        let ours = component(us, !walls);
        if ours & them != 0 {
            return None;
        }
        let a = ours ^ us;
        let b = component(them, !walls) ^ them;
        // Every complete turn consumes one empty square. When the two
        // upper bounds tie, the second player only needs to match the first.
        let mut remaining = 96;
        if a.count_ones() > b.count_ones() {
            can_fill(us, a, b.count_ones() + 1, &mut remaining).then_some(true)
        } else {
            can_fill(them, b, a.count_ones(), &mut remaining).then_some(false)
        }
    }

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

fn component(mut reached: u64, allowed: u64) -> u64 {
    loop {
        let next = reached | (neighbors(reached) & allowed);
        if next == reached {
            return reached;
        }
        reached = next;
    }
}

// Construct a legal solo sequence by taking adjacent steps and shooting
// back to the origin. Failure to find such a sequence proves nothing.
fn can_fill(queens: u64, free: u64, need: u32, remaining: &mut u32) -> bool {
    if need == 0 {
        return true;
    }
    if *remaining == 0 {
        return false;
    }
    *remaining -= 1;
    if (component(queens, free) & free).count_ones() < need {
        return false;
    }
    let mut options = neighbors(queens) & free;
    while options != 0 {
        // Visit the least connected square first.
        let to = squares(options)
            .min_by_key(|s| (neighbors(s.bit()) & free).count_ones())
            .unwrap()
            .bit();
        options ^= to;
        for from in squares(neighbors(to) & queens) {
            if can_fill(queens ^ from.bit() ^ to, free ^ to, need - 1, remaining) {
                return true;
            }
            if *remaining == 0 {
                return false;
            }
        }
    }
    false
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

    fn rooms(free: u64) -> Board {
        let queens = [0xf, 0xf << 56];
        Board {
            queens,
            arrows: !(free | queens[0] | queens[1]),
            player: Player::Black,
            shooter: None,
        }
    }

    #[test]
    fn independent_rooms_require_a_constructive_proof() {
        assert_eq!(Board::default().proven_win(), None);
        let tied = rooms(0x10 | (0x10 << 56));
        assert_eq!(tied.proven_win(), Some(false));
        let ahead = rooms(0x30 | (0x10 << 56));
        assert_eq!(ahead.proven_win(), Some(true));
        assert_eq!(
            Board {
                player: Player::White,
                ..ahead
            }
            .proven_win(),
            Some(false)
        );
        let first = ahead.legal_actions().next().unwrap();
        assert_eq!(ahead.advance(first).proven_win(), None);
        let adjacent = Board {
            queens: [15, 240],
            arrows: !0xff,
            player: Player::Black,
            shooter: None,
        };
        assert_eq!(adjacent.proven_win(), None);
        assert!(!can_fill(1, 6, 2, &mut 0));
    }

    #[test]
    fn room_proofs_agree_with_exhaustive_small_games() {
        fn wins(b: Board) -> bool {
            b.turns().any(|t| !wins(b.play(t).unwrap()))
        }
        let mut checked = 0;
        for a in 0..8 {
            for b in 0..8 {
                let board = rooms((a << 4) | (b << 60));
                if let Some(won) = board.proven_win() {
                    assert_eq!(won, wins(board));
                    checked += 1;
                }
            }
        }
        assert!(checked >= 48);
    }

    #[test]
    fn a_proven_win_still_returns_a_legal_move_and_shot() {
        use crystaply_engine::{Puct, policy_search};
        use std::time::Duration;
        let b = rooms(0x30 | (0x10 << 56));
        let result = policy_search(b, Duration::MAX, 100, Puct::default(), |p, _| {
            assert_eq!(p.to_move(), Player::Black);
            0.0
        })
        .unwrap();
        assert_eq!(result.solved, 1);
        assert_eq!(result.path.len(), 2);
        let next = b
            .after(result.path[0])
            .unwrap()
            .after(result.path[1])
            .unwrap();
        assert_eq!(next.proven_win(), Some(false));
    }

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
