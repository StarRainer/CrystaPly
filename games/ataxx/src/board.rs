use super::{Action, Square, Symmetry};
use crystaply_engine::{Game, Outcome, TreePosition};
use std::cmp::Ordering;

/// The Botzone judge ends the game when its two-log-entries-per-ply
/// input exceeds 800 entries, after the 401st move.
pub const MAX_PLIES: u16 = 401;

const FULL: u64 = (1 << 49) - 1;
const LEFT: u64 = FULL / 127;
const RIGHT: u64 = LEFT << 6;

// Closed Chebyshev neighborhood. Mask file boundaries before shifting.
const fn expand(bits: u64) -> u64 {
    let rows = bits | ((bits & !LEFT) >> 1) | ((bits & !RIGHT) << 1);
    (rows | (rows >> 7) | (rows << 7)) & FULL
}

const fn rings(jump: bool) -> [u64; 49] {
    let mut masks = [0; 49];
    let mut i = 0;
    while i < 49 {
        let bit = 1 << i;
        let inner = expand(bit);
        masks[i] = if jump {
            expand(inner) ^ inner
        } else {
            inner ^ bit
        };
        i += 1;
    }
    masks
}

const NEAR: [u64; 49] = rings(false);
const FAR: [u64; 49] = rings(true);

fn squares(mut mask: u64) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let square = Square(mask.trailing_zeros() as u8);
        mask &= mask - 1;
        Some(square)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Player {
    Black,
    White,
}

impl Player {
    pub fn opponent(self) -> Self {
        match self {
            Self::Black => Self::White,
            Self::White => Self::Black,
        }
    }
}

type Stones = [u64; 2];

/// Occupancy after conversion plus the judge's pre-conversion snapshots.
/// History matters for legality, so identical stones alone are not a position key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Board {
    stones: Stones,
    ply: u16,
    snapshot: Stones,
    previous: Vec<Stones>,
}

impl Default for Board {
    fn default() -> Self {
        let stones = [1 | (1 << 48), (1 << 6) | (1 << 42)];
        Self {
            stones,
            ply: 0,
            snapshot: stones,
            previous: Vec::new(),
        }
    }
}

impl Board {
    pub fn ply(&self) -> u16 {
        self.ply
    }

    pub fn pieces(&self, player: Player) -> u64 {
        self.stones[player as usize]
    }

    /// Own stones, opposing stones and empty squares, from the side to move.
    pub fn planes(&self) -> (u64, u64, u64) {
        let us = self.to_move();
        let own = self.pieces(us);
        let other = self.pieces(us.opponent());
        (own, other, FULL ^ (own | other))
    }

    /// Geometric reach does not include circular-move bans. Only the legal
    /// action mask, computed from the complete history, authorizes a move.
    pub(super) fn features(&self) -> [u64; 8] {
        let (us, them, empty) = self.planes();
        let jumps = |bits| squares(bits).fold(0, |union, s| union | FAR[s.index()]) & empty;
        [
            us,
            them,
            empty,
            expand(us) & empty,
            expand(them) & empty,
            jumps(us),
            jumps(them),
            FULL,
        ]
    }

    /// Immediate change in stone difference for a generated action.
    pub fn material_gain(&self, action: Action) -> u32 {
        let flips = NEAR[action.target.index()] & self.pieces(self.to_move().opponent());
        2 * flips.count_ones() + u32::from(action.source.is_none())
    }

    /// Count after the platform awards all remaining empty squares to the
    /// only mobile side. If both can move, only the ply limit ends play.
    pub fn final_counts(&self) -> Option<[u32; 2]> {
        let [black, white] = self.stones;
        let empty = FULL ^ (black | white);
        let mobile = self.stones.map(|bits| expand(expand(bits)) & empty != 0);
        if mobile == [true, true] && self.ply < MAX_PLIES {
            return None;
        }
        let mut count = self.stones.map(u64::count_ones);
        if mobile[0] != mobile[1] {
            count[usize::from(mobile[1])] += empty.count_ones();
        }
        Some(count)
    }

    /// Exact outcome from the side to move. The player with no physical
    /// move can still win on material. Botzone has no pass action.
    pub fn outcome(&self) -> Option<Outcome> {
        if let Some(count) = self.final_counts() {
            let us = self.to_move();
            return Some(
                match count[us as usize].cmp(&count[us.opponent() as usize]) {
                    Ordering::Less => Outcome::Loss,
                    Ordering::Equal => Outcome::Draw,
                    Ordering::Greater => Outcome::Win,
                },
            );
        }
        // A forced circular reply would be rejected by the judge.
        (self.revisited() && self.legal_actions().next().is_none()).then_some(Outcome::Loss)
    }

    /// Validate the supplied origin even for a clone that has other origins.
    pub fn play(&self, from: Square, to: Square) -> Option<Self> {
        if self.pieces(self.to_move()) & from.bit() == 0 {
            return None;
        }
        self.after(Action::from_squares(from, to)?)
    }

    /// Resolve a generated clone to a deterministic adjacent friendly stone.
    pub fn coordinates(&self, action: Action) -> Option<(Square, Square)> {
        let from = match action.source {
            Some(from) => from,
            None => squares(NEAR[action.target.index()] & self.pieces(self.to_move())).next()?,
        };
        self.legal_actions()
            .any(|a| a == action)
            .then_some((from, action.target))
    }

    pub fn transformed(&self, symmetry: Symmetry) -> Self {
        let transform = |pair: Stones| {
            pair.map(|bits| squares(bits).fold(0, |mask, s| mask | symmetry.square(s).bit()))
        };
        Self {
            stones: transform(self.stones),
            ply: self.ply,
            snapshot: transform(self.snapshot),
            previous: self.previous.iter().copied().map(transform).collect(),
        }
    }

    fn placed(&self, action: Action) -> Stones {
        let mut result = self.stones;
        result[self.to_move() as usize] ^=
            action.source.map_or(0, Square::bit) | action.target.bit();
        result
    }

    fn revisited(&self) -> bool {
        self.ply >= 3 && self.previous.contains(&self.snapshot)
    }

    fn circular(&self, action: Action) -> bool {
        let next = self.placed(action);
        self.previous
            .windows(2)
            .any(|pair| pair[0] == self.snapshot && pair[1] == next)
    }
}

impl Game for Board {
    type Player = Player;
    type Action = Action;

    fn to_move(&self) -> Player {
        if self.ply.is_multiple_of(2) {
            Player::Black
        } else {
            Player::White
        }
    }

    fn legal_actions(&self) -> impl Iterator<Item = Action> {
        let (mut own, _, empty) = self.planes();
        if self.final_counts().is_some() {
            own = 0;
        }
        // All adjacent origins for one clone lead to exactly the same snapshot.
        let clones = squares(expand(own) & empty).map(|target| Action {
            source: None,
            target,
        });
        let revisited = self.revisited();
        let jumps = squares(own)
            .flat_map(move |from| {
                squares(FAR[from.index()] & empty).map(move |target| Action {
                    source: Some(from),
                    target,
                })
            })
            .filter(move |&a| !revisited || !self.circular(a));
        clones.chain(jumps)
    }

    fn after(&self, action: Action) -> Option<Self> {
        self.legal_actions()
            .any(|a| a == action)
            .then(|| self.advance(action))
    }
}

impl TreePosition for Board {
    fn advance(&self, action: Action) -> Self {
        let us = self.to_move();
        // The judge records placement before converting the adjacent pieces.
        let snapshot = self.placed(action);
        let mut stones = snapshot;
        let captured = NEAR[action.target.index()] & self.pieces(us.opponent());
        stones[us as usize] |= captured;
        stones[us.opponent() as usize] ^= captured;
        // A clone increases total occupancy forever. Earlier transitions can
        // no longer repeat, even if the side to move eventually changes back.
        let mut previous = Vec::new();
        if action.source.is_some() {
            previous.reserve(self.previous.len() + 1);
            previous.extend_from_slice(&self.previous);
            previous.push(self.snapshot);
        }
        Self {
            stones,
            ply: self.ply + 1,
            snapshot,
            previous,
        }
    }

    fn no_moves(&self) -> Outcome {
        self.outcome().expect("terminal position")
    }

    fn value(&self) -> f32 {
        if let Some(outcome) = self.outcome() {
            return outcome as i8 as f32;
        }
        let (us, them, _) = self.planes();
        (us.count_ones() as f32 - them.count_ones() as f32) / 49.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(black: u64, white: u64, ply: u16) -> Board {
        let stones = [black, white];
        Board {
            stones,
            snapshot: stones,
            previous: vec![],
            ply,
        }
    }

    #[test]
    fn a_blocked_majority_wins_even_when_the_opponent_gets_all_empties() {
        let corner = expand(expand(1));
        let b = position(FULL ^ corner, corner ^ 1, 46);
        assert_eq!(b.final_counts(), Some([40, 9]));
        assert_eq!(b.outcome(), Some(Outcome::Win));
        assert_eq!(b.value(), 1.0);
        assert!(b.legal_actions().next().is_none());
        let other = position(corner ^ 1, FULL ^ corner, 46);
        assert_eq!(other.outcome(), Some(Outcome::Loss));
        assert!(other.legal_actions().next().is_none());
    }

    #[test]
    fn a_forced_circular_move_loses_even_with_a_material_majority() {
        // Only the corner is empty. Black can reach it by five different jumps.
        let white = NEAR[0];
        let mut board = position(FULL ^ white ^ 1, white, 60);
        let replies: Vec<_> = board.legal_actions().map(|a| board.placed(a)).collect();
        assert_eq!(replies.len(), 5);
        for next in replies {
            board.previous.extend([board.snapshot, next]);
        }
        assert_eq!(board.final_counts(), None);
        assert!(board.legal_actions().next().is_none());
        assert_eq!(board.outcome(), Some(Outcome::Loss));
    }

    #[test]
    fn limit_counts_stones_without_filling_empty_squares() {
        let b = Board {
            ply: 400,
            ..Board::default()
        };
        assert_eq!(b.outcome(), None);
        let draw = b.play(Square(0), Square(2)).unwrap();
        assert_eq!(draw.ply(), MAX_PLIES);
        assert_eq!(draw.final_counts(), Some([2, 2]));
        assert_eq!(draw.outcome(), Some(Outcome::Draw));
        assert!(draw.legal_actions().next().is_none());
        assert_eq!(
            b.play(Square(0), Square(1)).unwrap().outcome(),
            Some(Outcome::Loss)
        );
    }

    #[test]
    fn last_capture_converts_all_neighbors_after_the_snapshot() {
        let ring = NEAR[24];
        let b = position(1 << 10, ring, 12);
        let next = b.play(Square(10), Square(24)).unwrap();
        assert_eq!(next.snapshot, [1 << 24, ring]);
        assert_eq!(next.planes().0, 0);
        assert_eq!(next.outcome(), Some(Outcome::Loss));
        assert!(next.legal_actions().next().is_none());
    }
}
