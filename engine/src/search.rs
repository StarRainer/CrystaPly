//! Negamax over alternating, complete turns in a two-player game.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

/// Positions at a turn boundary. Each legal turn must transfer control.
/// Scores refer to the side to move and must lie strictly within +/- WIN.
pub trait Position: Copy + Eq + Hash {
    type Turn: Copy + Eq;
    /// Generate every legal turn. An empty iterator means a terminal loss.
    fn moves(&self) -> impl Iterator<Item = Self::Turn> + '_;
    /// Fast path for a legal turn on this position. Validate external input first.
    fn play_generated(&self, turn: Self::Turn) -> Self;
    /// A cheap ordering hint, with larger values searched first.
    fn priority(&self, _turn: Self::Turn) -> i32 {
        0
    }
    fn legal(&self, t: Self::Turn) -> bool {
        self.moves().any(|m| m == t)
    }
    /// Estimate a nonterminal position from the current player's perspective.
    fn static_score(&self) -> i32;
    fn can_play(&self) -> bool {
        self.moves().next().is_some()
    }
}

pub const WIN: i32 = 1_000_000;
const INF: i32 = WIN + 1;

/// Search stops at the first limit reached. `None` disables a limit.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub time: Option<Duration>,
    /// Maximum number of complete turns, including the root move.
    pub depth: u8,
    pub nodes: Option<u64>,
}

#[derive(Debug)]
pub struct Choice<T> {
    pub best: T,
    /// Deepest fully completed iteration, or zero for the legal fallback.
    pub depth: u8,
    /// Score for the root player. Absent when no iteration completed.
    pub score: Option<i32>,
    /// Includes work from an interrupted iteration.
    pub nodes: u64,
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry<P: Position> {
    board: P,
    best: P::Turn,
    score: i32,
    depth: u8,
    bound: Bound,
}

// Bound memory independently of search duration. Hash collisions can evict
// entries but must never decide the value or legality of a turn.
const SLOTS: usize = 1 << 15;
struct Search<P: Position> {
    table: Vec<Option<Entry<P>>>,
    killers: Vec<Option<P::Turn>>,

    deadline: Option<Instant>,
    limit: Option<u64>,
    nodes: u64,
}

struct Stopped;
type Line<T> = Result<(i32, Option<T>), Stopped>;

impl<P: Position> Search<P> {
    fn visit(&mut self) -> Result<(), Stopped> {
        if self.limit.is_some_and(|n| self.nodes >= n)
            || self.deadline.is_some_and(|end| Instant::now() >= end)
        {
            return Err(Stopped);
        }
        self.nodes += 1;
        Ok(())
    }

    fn negamax(
        &mut self,
        board: &P,
        depth: u8,
        mut alpha: i32,
        beta: i32,
        preferred: Option<P::Turn>,
    ) -> Line<P::Turn> {
        self.visit()?;
        if !board.can_play() {
            return Ok((-WIN, None));
        }
        if depth == 0 {
            return Ok((board.static_score(), None));
        }
        let mut hasher = DefaultHasher::new();
        board.hash(&mut hasher);
        let index = hasher.finish() as usize % SLOTS;
        let hit = self.table[index].filter(|e| e.board == *board);
        if let Some(e) = hit {
            let usable = match e.bound {
                Bound::Exact => true,
                Bound::Upper => e.score <= alpha,
                Bound::Lower => e.score >= beta,
            };
            if e.depth == depth && usable {
                return Ok((e.score, Some(e.best)));
            }
        }
        let original = alpha;
        let first = preferred
            .or_else(|| hit.map(|e| e.best))
            .or_else(|| self.killers[depth as usize].filter(|&m| board.legal(m)));
        let mut score = -INF;
        let mut best = None;
        if let Some(turn) = first {
            score = -self
                .negamax(&board.play_generated(turn), depth - 1, -beta, -alpha, None)?
                .0;
            best = Some(turn);
            alpha = alpha.max(score);
        }
        if alpha < beta {
            let rest = board.moves().filter(|&turn| Some(turn) != first);
            let mut examine = |turn| -> Result<bool, Stopped> {
                let child = board.play_generated(turn);
                // Scout the remaining moves against the current best. A
                // possible improvement inside the window needs a full search.
                let value = if depth > 1 && best.is_some() && beta > alpha + 1 {
                    let probe = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, None)?.0;
                    if probe > alpha && probe < beta {
                        -self.negamax(&child, depth - 1, -beta, -alpha, None)?.0
                    } else {
                        probe
                    }
                } else {
                    -self.negamax(&child, depth - 1, -beta, -alpha, None)?.0
                };
                if value > score {
                    score = value;
                    best = Some(turn);
                }
                alpha = alpha.max(value);
                Ok(alpha >= beta)
            };
            if depth == 1 {
                for turn in rest {
                    if examine(turn)? {
                        break;
                    }
                }
            } else {
                let mut ranked = rest.map(|t| (board.priority(t), t)).collect::<Vec<_>>();
                ranked.sort_unstable_by_key(|item| std::cmp::Reverse(item.0));
                for (_, turn) in ranked {
                    if examine(turn)? {
                        break;
                    }
                }
            }
        }
        if score >= beta {
            self.killers[depth as usize] = best;
        }
        let bound = if score >= beta {
            Bound::Lower
        } else if score <= original {
            Bound::Upper
        } else {
            Bound::Exact
        };
        if let Some(turn) = best {
            self.table[index] = Some(Entry {
                board: *board,
                best: turn,
                depth,
                score,
                bound,
            });
        }
        Ok((score, best))
    }
}

/// Keep the last completed iteration on interruption. A zero budget still
/// returns a legal fallback. No move is returned for a terminal position.
pub fn search<P: Position>(board: &P, limits: Limits) -> Option<Choice<P::Turn>> {
    let deadline = limits.time.and_then(|t| Instant::now().checked_add(t));
    let mut choice = Choice {
        best: board.moves().next()?,
        depth: 0,
        score: None,
        nodes: 0,
    };
    if limits.depth == 0 || limits.time == Some(Duration::ZERO) || limits.nodes == Some(0) {
        return Some(choice);
    }
    let mut worker = Search {
        table: vec![None; SLOTS],
        killers: vec![None; usize::from(limits.depth) + 1],
        deadline,
        nodes: 0,
        limit: limits.nodes,
    };
    for depth in 1..=limits.depth {
        let Ok((score, Some(best))) = worker.negamax(board, depth, -INF, INF, Some(choice.best))
        else {
            break;
        };
        choice.best = best;
        choice.score = Some(score);
        choice.depth = depth;
        if score.abs() == WIN {
            break;
        }
    }
    choice.nodes = worker.nodes;
    Some(choice)
}
