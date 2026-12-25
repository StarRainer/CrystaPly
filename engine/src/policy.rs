//! PUCT with a joint policy/value evaluator. A terminal loss is exact.
//! Values at each node belong to its player, even for multi-action turns.
use super::{TreePosition, Visits};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Puct {
    pub exploration: f32,
    pub first_play_reduction: f32,
}

impl Default for Puct {
    fn default() -> Self {
        Self {
            exploration: std::f32::consts::SQRT_2,
            first_play_reduction: 0.0,
        }
    }
}

pub struct PolicyResult<A> {
    /// A complete continuation to the end of this player's turn.
    pub path: Vec<A>,
    /// Visit counts for the first decision only.
    pub root: Visits<A>,
    /// -1 is a proved loss, 1 a proved win, 0 an unresolved position.
    pub solved: i8,
}

#[derive(Clone, Copy)]
struct Node<A> {
    action: A,
    prior: f32,
    sum: f32,
    visits: u32,
    start: u32,
    len: u16,
    flip: bool,
    solved: i8,
}

impl<A> Node<A> {
    fn new(action: A, prior: f32) -> Self {
        Self {
            action,
            prior,
            sum: 0.0,
            visits: 0,
            start: 0,
            len: 0,
            flip: false,
            solved: 0,
        }
    }

    fn children(&self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + self.len as usize
    }

    fn sign(&self) -> f32 {
        if self.flip { -1.0 } else { 1.0 }
    }

    fn proof(&self) -> i8 {
        if self.flip { -self.solved } else { self.solved }
    }
}

struct Search<A, F> {
    nodes: Vec<Node<A>>,
    work: Vec<(A, f32)>,
    eval: F,
    cfg: Puct,
    full: bool,
}

impl<A: Copy, F> Search<A, F> {
    fn expand<P: TreePosition<Action = A>>(&mut self, i: usize, board: P) -> f32
    where
        F: FnMut(&P, &mut [(A, f32)]) -> f32,
    {
        // Only short-circuit after a handoff. A proof in the middle of our
        // turn would leave the caller without the remaining actions.
        let proof = if self.nodes[i].flip {
            board.proven_win()
        } else {
            None
        };
        if let Some(won) = proof {
            let result = if won { 1 } else { -1 };
            self.nodes[i].solved = result;
            return f32::from(result);
        }
        self.work.clear();
        self.work.extend(board.legal_actions().map(|a| (a, 0.0)));
        if self.work.is_empty() {
            self.nodes[i].solved = -1;
            return -1.0;
        }
        if self.work.len() > u16::MAX as usize
            || self.nodes.len() + self.work.len()
                > 64 * 1024 * 1024 / std::mem::size_of::<Node<A>>()
        {
            self.full = true;
            return board.value();
        }
        let value = (self.eval)(&board, &mut self.work);
        let high = self
            .work
            .iter()
            .map(|e| e.1)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for (_, weight) in &mut self.work {
            *weight = (*weight - high).exp();
            total += *weight;
        }
        self.nodes[i].start = self.nodes.len() as u32;
        self.nodes[i].len = self.work.len() as u16;
        self.nodes.extend(
            self.work
                .iter()
                .map(|&(action, p)| Node::new(action, p / total)),
        );
        value
    }

    fn visit<P: TreePosition<Action = A>>(&mut self, i: usize, board: P) -> f32
    where
        F: FnMut(&P, &mut [(A, f32)]) -> f32,
    {
        let node = self.nodes[i];
        let value = if node.visits == 0 {
            self.expand(i, board)
        } else {
            let scale = self.cfg.exploration * (node.visits as f32).sqrt();
            let initial = node.sum / node.visits as f32 - self.cfg.first_play_reduction;
            let mut best = f32::NEG_INFINITY;
            let mut selected = node.start as usize;
            for k in node.children() {
                let child = &self.nodes[k];
                if child.solved != 0 {
                    continue;
                }
                let q = if child.visits == 0 {
                    initial
                } else {
                    child.sign() * child.sum / child.visits as f32
                };
                let score = q + scale * child.prior / (1 + child.visits) as f32;
                if score > best {
                    best = score;
                    selected = k;
                }
            }
            let next = board.advance(self.nodes[selected].action);
            self.nodes[selected].flip = next.to_move() != board.to_move();
            let sample = self.visit(selected, next);
            let edge = self.nodes[selected];
            if edge.proof() == 1 {
                self.nodes[i].solved = 1;
            } else if edge.proof() == -1 && node.children().all(|k| self.nodes[k].proof() == -1) {
                self.nodes[i].solved = -1;
            }
            sample * edge.sign()
        };
        let node = &mut self.nodes[i];
        node.sum += value;
        node.visits += 1;
        value
    }
}

/// Evaluate legal actions in iterator order. Write a logit for every action and
/// return a value in [-1,1] from the player to move. Expansion of the root
/// precedes the requested number of simulations.
pub fn policy_search<P: TreePosition>(
    mut board: P,
    budget: Duration,
    visits: u32,
    cfg: Puct,
    eval: impl FnMut(&P, &mut [(P::Action, f32)]) -> f32,
) -> Option<PolicyResult<P::Action>> {
    let started = Instant::now();
    let first = board.legal_actions().next()?;
    let mut search = Search {
        nodes: Vec::with_capacity((visits.min(1024) as usize + 1) * 32),
        work: Vec::new(),
        eval,
        cfg,
        full: false,
    };
    search.nodes.push(Node::new(first, 1.0));
    if !budget.is_zero() {
        search.visit(0, board);
        for _ in 0..visits.min(u32::MAX - 1) {
            if search.nodes[0].solved != 0 || search.full || started.elapsed() >= budget {
                break;
            }
            search.visit(0, board);
        }
    }
    let root = search.nodes[0];
    let actions = root
        .children()
        .map(|i| {
            let child = &search.nodes[i];
            (child.action, child.visits)
        })
        .collect();
    let value = if root.solved != 0 {
        root.solved as f32
    } else {
        root.sum / root.visits.max(1) as f32
    };
    let mut path = Vec::new();
    let player = board.to_move();
    let mut at = Some(0);
    while board.to_move() == player {
        at = at.and_then(|i| {
            search.nodes[i].children().max_by(|&a, &b| {
                let a = &search.nodes[a];
                let b = &search.nodes[b];
                (a.proof(), a.visits)
                    .cmp(&(b.proof(), b.visits))
                    .then_with(|| a.prior.total_cmp(&b.prior))
            })
        });
        let Some(action) = at
            .map(|i| search.nodes[i].action)
            .or_else(|| board.legal_actions().next())
        else {
            break;
        };
        path.push(action);
        board = board.advance(action);
    }
    Some(PolicyResult {
        path,
        root: Visits { actions, value },
        solved: root.solved,
    })
}
