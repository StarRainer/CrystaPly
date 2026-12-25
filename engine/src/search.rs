//! Negamax over alternating, complete turns in a two-player game.

use std::time::{Duration, Instant};

/// Positions at a turn boundary. Each legal turn must transfer control.
/// Scores refer to the side to move and must lie strictly within +/- WIN.
pub trait Position: Sized {
    type Turn: Copy + Eq;
    fn moves(&self) -> impl Iterator<Item = Self::Turn> + '_;
    fn play_generated(&self, turn: Self::Turn) -> Self;
    fn static_score(&self) -> i32;
    fn can_play(&self) -> bool {
        self.moves().next().is_some()
    }
}

pub const WIN: i32 = 1_000_000;
const INF: i32 = WIN + 1;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub time: Option<Duration>,
    pub depth: u8,
    pub nodes: Option<u64>,
}

#[derive(Debug)]
pub struct Choice<T> {
    pub best: T,
    pub depth: u8,
    pub score: Option<i32>,
    pub nodes: u64,
}

struct Search {
    deadline: Option<Instant>,
    limit: Option<u64>,
    nodes: u64,
}

struct Stopped;
type Line<T> = Result<(i32, Option<T>), Stopped>;

impl Search {
    fn visit(&mut self) -> Result<(), Stopped> {
        if self.limit.is_some_and(|n| self.nodes >= n)
            || self.deadline.is_some_and(|end| Instant::now() >= end)
        {
            return Err(Stopped);
        }
        self.nodes += 1;
        Ok(())
    }

    fn negamax<P: Position>(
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
        let mut score = -INF;
        let mut best = None;
        for turn in preferred
            .into_iter()
            .chain(board.moves().filter(|&t| Some(t) != preferred))
        {
            let child = board.play_generated(turn);
            let value = -self.negamax(&child, depth - 1, -beta, -alpha, None)?.0;
            if value > score {
                score = value;
                best = Some(turn);
            }
            alpha = alpha.max(value);
            if alpha >= beta {
                break;
            }
        }
        Ok((score, best))
    }
}

/// Keep the last completed iteration on interruption. A zero budget still
/// returns a legal fallback. No move is returned for a terminal position.
pub fn search<P: Position>(board: &P, limits: Limits) -> Option<Choice<P::Turn>> {
    let mut worker = Search {
        deadline: limits.time.and_then(|t| Instant::now().checked_add(t)),
        nodes: 0,
        limit: limits.nodes,
    };
    let mut choice = Choice {
        best: board.moves().next()?,
        depth: 0,
        score: None,
        nodes: 0,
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
