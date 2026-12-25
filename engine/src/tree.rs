//! UCT on individual actions. Children store rewards for the player who
//! chose the action, including games with consecutive decisions by one side.

use super::Game;
use std::time::{Duration, Instant};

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
    /// Estimate in [-1,1] from the current player's perspective, including
    /// intermediate actions. Terminal positions must return the exact score.
    fn value(&self) -> f32;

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

#[derive(Clone, Copy)]
struct Edge<A> {
    action: A,
    sum: f32,
    prior: f32,
    visits: u32,
    start: u32,
    count: u16,
}

impl<A> Edge<A> {
    fn new(action: A) -> Self {
        Self {
            action,
            sum: 0.0,
            prior: 0.0,
            visits: 0,
            start: 0,
            count: 0,
        }
    }
    fn children(&self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + self.count as usize
    }
}

struct Tree<A> {
    edges: Vec<Edge<A>>,
    max_edges: usize,
    rng: u64,
    policy: Uct,
}

/// Policy for a bounded, single-threaded tree. A rollout step can cover
/// several actions. Player changes alone determine the score perspective.
#[derive(Clone, Copy)]
pub struct Uct {
    pub exploration: f32,
    pub expand_after: u32,
    pub static_fraction: f32,
    pub playout_min: u8,
    pub playout_max: u8,
    pub actions_per_step: u8,
}

impl Default for Uct {
    fn default() -> Self {
        Self {
            exploration: 1.0,
            expand_after: 1,
            static_fraction: 0.5,
            playout_min: 1,
            playout_max: 1,
            actions_per_step: 1,
        }
    }
}

impl<A: Copy> Tree<A> {
    fn draw(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }
    fn rollout<P: TreePosition<Action = A>>(&mut self, mut board: P) -> f32 {
        let perspective = board.to_move();
        let p = self.policy;
        let span = 1 + u128::from(p.playout_max.saturating_sub(p.playout_min));
        let steps = usize::from(p.playout_min) + ((u128::from(self.draw()) * span) >> 64) as usize;
        for _ in 0..steps * usize::from(p.actions_per_step) {
            let Some(action) = board.sample(self.draw()) else {
                break;
            };
            board = board.advance(action);
        }
        if board.to_move() == perspective {
            board.value()
        } else {
            -board.value()
        }
    }
    fn descend<P: TreePosition<Action = A>>(&mut self, index: usize, board: P) -> f32 {
        let node = self.edges[index];
        let wait = self.policy.expand_after.max(1);
        if node.visits < wait {
            if node.visits == 0 {
                self.edges[index].prior = board.value();
            }
            let prior = self.edges[index].prior;
            let mix = self.policy.static_fraction.clamp(0.0, 1.0);
            if mix == 1.0 {
                return prior;
            }
            return mix * prior + (1.0 - mix) * self.rollout(board);
        }
        if node.start == 0 {
            let start = self.edges.len();
            for a in board.legal_actions() {
                if self.edges.len() >= self.max_edges
                    || self.edges.len() - start == u16::MAX as usize
                {
                    self.edges.truncate(start);
                    return board.value();
                }
                self.edges.push(Edge::new(a));
            }
            self.edges[index].start = start as u32;
            self.edges[index].count = (self.edges.len() - start) as u16;
        }
        let node = self.edges[index];
        if node.count == 0 {
            return board.no_moves() as i8 as f32;
        }
        // Before expansion, visits measure simulations at this node.
        // After expansion, each visit samples one outgoing edge.
        let mut chosen = node.start as usize;
        if node.visits - wait < u32::from(node.count) {
            chosen += (node.visits - wait) as usize;
        } else {
            let exploration = (node.visits as f32).ln().sqrt() * self.policy.exploration;
            let mut best = f32::NEG_INFINITY;
            for i in node.children() {
                let edge = &self.edges[i];
                let inv = 1.0 / edge.visits as f32;
                let value = edge.sum * inv + exploration * inv.sqrt();
                if value > best {
                    best = value;
                    chosen = i;
                }
            }
        }
        let child = board.advance(self.edges[chosen].action);
        let same_player = child.to_move() == board.to_move();
        let reward = self.descend(chosen, child);
        let score = if same_player { reward } else { -reward };
        let edge = &mut self.edges[chosen];
        edge.sum += score;
        edge.visits += 1;
        score
    }
}

fn build<P: TreePosition>(
    board: P,
    budget: Duration,
    max_visits: u32,
    policy: Uct,
    seed: u64,
) -> Option<Tree<P::Action>> {
    let started = Instant::now();
    let first = board.legal_actions().next()?;
    // Reserve enough space to keep child ranges contiguous without resizing.
    let max_edges = if budget.is_zero() || max_visits == 0 {
        1
    } else {
        (64 * 1024 * 1024 / std::mem::size_of::<Edge<P::Action>>()).max(1)
    };
    let mut tree = Tree {
        edges: Vec::with_capacity(max_edges),
        max_edges,
        rng: seed.max(1),
        policy,
    };
    tree.edges.push(Edge::new(first));
    let root_count = policy.expand_after.max(1);
    tree.edges[0].visits = root_count;
    for _ in 0..max_visits.min(u32::MAX - root_count) {
        if started.elapsed() >= budget || tree.edges.len() == max_edges {
            break;
        }
        tree.descend(0, board.clone());
        tree.edges[0].visits += 1;
    }
    Some(tree)
}

/// Root statistics for a single action, including unvisited legal alternatives.
pub struct Visits<A> {
    pub actions: Vec<(A, u32)>,
    pub value: f32,
}

/// Deterministic self-play targets. The result is always relative to the root player.
pub fn tree_policy<P: TreePosition>(
    board: P,
    visits: u32,
    policy: Uct,
    seed: u64,
) -> Option<Visits<P::Action>> {
    if visits == 0 {
        return None;
    }
    let tree = build(board, Duration::MAX, visits, policy, seed)?;
    let mut sum = 0.0;
    let mut n = 0;
    let actions = tree.edges[0]
        .children()
        .map(|i| {
            let e = tree.edges[i];
            n += e.visits;
            sum += e.sum;
            (e.action, e.visits)
        })
        .collect();
    if n == 0 {
        return None;
    }
    Some(Visits {
        actions,
        value: sum / n as f32,
    })
}

/// Return the most visited sequence through the end of this player's turn.
/// A tiny budget falls back to legal actions before the tree reaches a reply.
pub fn tree_search<P: TreePosition>(
    mut board: P,
    budget: Duration,
    max_visits: u32,
    policy: Uct,
) -> Vec<P::Action> {
    let Some(tree) = build(board.clone(), budget, max_visits, policy, 0x616d617a6f6e73) else {
        return Vec::new();
    };
    let player = board.to_move();
    let mut path = Vec::new();
    let mut node = Some(0);
    while player == board.to_move() {
        node = node.and_then(|i| {
            tree.edges[i]
                .children()
                .filter(|&j| tree.edges[j].visits > 0)
                .max_by_key(|&j| tree.edges[j].visits)
        });
        let Some(action) = node
            .map(|i| tree.edges[i].action)
            .or_else(|| board.legal_actions().next())
        else {
            break;
        };
        path.push(action);
        board = board.advance(action);
    }
    path
}
