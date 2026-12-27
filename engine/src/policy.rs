//! PUCT with a joint policy/value evaluator and exact terminal scores.
//! Values at each node belong to its player, even for multi-action turns.
mod exploration;
mod gumbel;
mod session;
pub use self::exploration::{RootNoise, RootPolicy};
use self::gumbel::Halving;
pub use self::session::{PolicySession, Reuse, Simulations, TurnSearch};
use super::{TreePosition, Visits};
use std::time::{Duration, Instant};

// Check raw predictions before softmax or backup can hide an invalid score.
fn valid_prediction(value: f32, mut logits: impl Iterator<Item = f32>) -> bool {
    (-1.0..=1.0).contains(&value) && logits.all(f32::is_finite)
}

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
    /// Optional training weights in the same order as the unmodified root visits.
    pub policy: Option<Vec<u32>>,
    /// -1 is a proved loss, 1 a proved win, 0 a draw or an unresolved position.
    pub solved: i8,
    /// Distinguishes a proved draw from an unresolved zero.
    pub proven_draw: bool,
    /// Search stopped before a leaf could be expanded. Only completed
    /// simulations contributed to the root statistics.
    pub capacity_limited: bool,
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
    solved: Option<i8>,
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
            solved: None,
        }
    }

    fn children(&self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + self.len as usize
    }

    fn sign(&self) -> f32 {
        if self.flip { -1.0 } else { 1.0 }
    }

    /// Mean of a visited action in its parent's perspective, with exact proofs.
    fn q(&self) -> f32 {
        debug_assert_ne!(self.visits, 0);
        self.proof()
            .map_or_else(|| self.sign() * self.sum / self.visits as f32, f32::from)
    }

    fn proof(&self) -> Option<i8> {
        self.solved
            .map(|score| if self.flip { -score } else { score })
    }
}

const NODE_BYTES: usize = 64 * 1024 * 1024;

// Only this state can survive a turn. In-flight leaves and clocks belong to a
// particular query and must never be carried into another search.
struct PolicyTree<A> {
    nodes: Vec<Node<A>>,
    cfg: Puct,
    full: bool,
    node_limit: usize,
}

impl<A: Copy> PolicyTree<A> {
    fn select(&self, node: Node<A>, priors: &[f32]) -> usize {
        let scale = self.cfg.exploration * (node.visits as f32).sqrt();
        let initial = node.sum / node.visits as f32 - self.cfg.first_play_reduction;
        let mut best = f32::NEG_INFINITY;
        let mut selected = node.start as usize;
        for k in node.children() {
            let child = &self.nodes[k];
            if child.solved.is_some() {
                continue;
            }
            let q = if child.visits == 0 {
                initial
            } else {
                child.sign() * child.sum / child.visits as f32
            };
            let prior = priors
                .get(k - node.start as usize)
                .copied()
                .unwrap_or(child.prior);
            let score = q + scale * prior / (1 + child.visits) as f32;
            if score > best {
                best = score;
                selected = k;
            }
        }
        selected
    }

    fn install(&mut self, i: usize, work: &mut [(A, f32)]) {
        let high = work.iter().map(|e| e.1).fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for (_, weight) in work.iter_mut() {
            *weight = (*weight - high).exp();
            total += *weight;
        }
        self.nodes[i].start = self.nodes.len() as u32;
        self.nodes[i].len = work.len() as u16;
        self.nodes
            .extend(work.iter().map(|&(action, p)| Node::new(action, p / total)));
    }

    fn backup(&mut self, path: &mut Vec<usize>, mut value: f32) {
        while let Some(i) = path.pop() {
            let node = &mut self.nodes[i];
            node.sum += value;
            node.visits += 1;
            let Some(&parent) = path.last() else { break };
            let edge = self.nodes[i];
            if edge.proof() == Some(1) {
                self.nodes[parent].solved = Some(1);
            } else if edge.solved.is_some() {
                // A draw is exact only once every alternative is resolved.
                self.nodes[parent].solved =
                    self.nodes[parent].children().try_fold(-1, |best, k| {
                        self.nodes[k].proof().map(|score| best.max(score))
                    });
            }
            value = self.nodes[parent]
                .solved
                .map_or(value * edge.sign(), f32::from);
        }
    }
}

/// A pending leaf. The sequence number is unique within this search only.
/// Callers that batch searches must also bind each row to its owning tree.
pub struct Evaluation<'a, P: TreePosition> {
    pub sequence: u32,
    pub board: &'a P,
    pub actions: &'a [(P::Action, f32)],
}

/// Observable states of an independent search. Drop the search on failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchState {
    Running,
    Waiting,
    Complete,
}

/// A fixed-visit PUCT search with at most one outstanding evaluation.
/// Root expansion is separate from the requested simulation count.
pub struct PolicySearch<P: TreePosition> {
    board: P,
    tree: PolicyTree<P::Action>,
    goal: u32,
    deadline: Option<Instant>,
    path: Vec<usize>,
    leaf: Option<P>,
    work: Vec<(P::Action, f32)>,
    policy: RootPolicy,
    halving: Option<Box<Halving>>,
    root_priors: Vec<f32>,
}

impl<P: TreePosition> PolicySearch<P> {
    pub fn new(board: P, visits: u32, cfg: Puct) -> Option<Self> {
        let first = board.legal_actions().next()?;
        let mut nodes = Vec::with_capacity((visits.min(1024) as usize + 1) * 32);
        nodes.push(Node::new(first, 1.0));
        let tree = PolicyTree {
            nodes,
            cfg,
            full: false,
            node_limit: NODE_BYTES / std::mem::size_of::<Node<P::Action>>(),
        };
        Some(Self::from_tree(board, tree, visits.saturating_add(1)))
    }

    fn from_tree(board: P, tree: PolicyTree<P::Action>, goal: u32) -> Self {
        Self {
            board,
            tree,
            goal,
            deadline: None,
            path: Vec::new(),
            leaf: None,
            work: Vec::new(),
            policy: RootPolicy::default(),
            halving: None,
            root_priors: Vec::new(),
        }
    }

    /// Configure exploration before the first simulation of this decision.
    pub fn with_root_policy(mut self, policy: RootPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Stop between simulations, after expanding the root. A pending external
    /// evaluation must still be applied before the result can be consumed.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Upper bound for node storage while growing the vector. Include the
    /// previous allocation as well as the doubled capacity. Callers account
    /// separately for position histories, per-leaf scratch and retained output.
    pub fn allocation_bound(visits: u32, max_actions: usize) -> usize {
        let node = std::mem::size_of::<Node<P::Action>>();
        let initial = (visits.min(1024) as usize + 1) * 32;
        let possible = (visits as usize)
            .saturating_add(1)
            .saturating_mul(max_actions)
            .saturating_add(1)
            .min(NODE_BYTES / node);
        node * (initial.max(3 * possible))
    }

    /// Whether a leaf exceeded the available node storage or child count.
    pub fn full(&self) -> bool {
        self.tree.full
    }

    fn done(&self) -> bool {
        let root = self.tree.nodes[0];
        root.visits >= self.goal || root.solved.is_some() || self.tree.full
    }

    fn select_root(&mut self, root: Node<P::Action>) -> usize {
        let edges = &self.tree.nodes[root.children()];
        let start = root.start as usize;
        if let Some((count, seed)) = self.policy.gumbel {
            let remaining = self.goal - root.visits;
            let halving = self
                .halving
                .get_or_insert_with(|| Box::new(Halving::new(edges, count, seed, remaining)));
            return start + halving.select(edges, remaining);
        }
        if let Some(noise) = self.policy.noise.take() {
            self.root_priors = noise.mix(edges);
        }
        if let Some(i) = self
            .policy
            .forced
            .and_then(|k| exploration::forced_edge(edges, &self.root_priors, k, root.visits - 1))
        {
            return start + i;
        }
        self.tree.select(root, &self.root_priors)
    }

    // Start one simulation. A terminal or proven leaf backs up immediately.
    // No visit or prior is committed while a network result is outstanding.
    fn descend(&mut self) {
        debug_assert!(self.path.is_empty() && !self.done());
        let mut i = 0;
        let mut next = None;
        self.path.push(i);
        while self.tree.nodes[i].visits > 0 {
            let node = self.tree.nodes[i];
            i = if i == 0 {
                self.select_root(node)
            } else if self.halving.is_some() {
                node.start as usize + gumbel::interior(&node, &self.tree.nodes[node.children()])
            } else {
                self.tree.select(node, &[])
            };
            let parent = next.as_ref().unwrap_or(&self.board);
            let child = parent.advance(self.tree.nodes[i].action);
            self.tree.nodes[i].flip = child.to_move() != parent.to_move();
            self.path.push(i);
            next = Some(child);
        }
        let board = next.as_ref().unwrap_or(&self.board);
        // A shortcut in the middle of a turn would leave the player without
        // a complete action sequence. Only check proofs after a handoff.
        let proof = if self.tree.nodes[i].flip {
            board.proven_win()
        } else {
            None
        };
        let value = if let Some(won) = proof {
            let result = if won { 1 } else { -1 };
            self.tree.nodes[i].solved = Some(result);
            f32::from(result)
        } else {
            self.work.clear();
            let available = self
                .tree
                .node_limit
                .saturating_sub(self.tree.nodes.len())
                .min(u16::MAX as usize);
            self.work
                .extend(board.legal_actions().take(available + 1).map(|a| (a, 0.0)));
            if self.work.is_empty() {
                let score = board.no_moves() as i8;
                self.tree.nodes[i].solved = Some(score);
                f32::from(score)
            } else if self.work.len() > available {
                // An unexpanded leaf has neither a prediction nor a proof.
                // Leave visits and values untouched, including at the root.
                self.tree.full = true;
                self.path.clear();
                return;
            } else {
                self.leaf = next;
                return;
            }
        };
        self.tree.backup(&mut self.path, value);
    }

    fn finish_leaf(&mut self, value: f32) {
        let i = *self.path.last().expect("pending evaluation");
        self.tree.install(i, &mut self.work);
        self.tree.backup(&mut self.path, value);
        self.leaf = None;
    }

    /// Advance at most one simulation. A scheduler can yield after each
    /// local proof to honor the first outstanding leaf's collection deadline.
    pub fn step(&mut self) -> SearchState {
        if self.path.is_empty() && !self.done() {
            // Latch expiry at this boundary. A clock read in done() could
            // change the answer between checking and starting a simulation.
            if self.tree.nodes[0].visits > 0
                && self.deadline.is_some_and(|end| Instant::now() >= end)
            {
                self.goal = self.tree.nodes[0].visits;
                return SearchState::Complete;
            }
            self.descend();
        }
        if !self.path.is_empty() {
            SearchState::Waiting
        } else if self.done() {
            SearchState::Complete
        } else {
            SearchState::Running
        }
    }

    /// Drive local proofs until evaluation is needed or the root is complete.
    /// Polling again before a reply returns the same request.
    pub fn request(&mut self) -> Option<Evaluation<'_, P>> {
        loop {
            match self.step() {
                SearchState::Waiting => break,
                SearchState::Complete => return None,
                SearchState::Running => continue,
            }
        }
        Some(Evaluation {
            sequence: self.tree.nodes[0].visits,
            board: self.leaf.as_ref().unwrap_or(&self.board),
            actions: &self.work,
        })
    }

    /// Apply exactly one response in the order exposed by the request.
    /// Invalid replies leave the pending leaf untouched.
    pub fn reply(&mut self, sequence: u32, value: f32, logits: &[f32]) -> Result<(), &'static str> {
        if self.path.is_empty() || self.tree.nodes[0].visits != sequence {
            return Err("unexpected search response");
        }
        if self.work.len() != logits.len() || !valid_prediction(value, logits.iter().copied()) {
            return Err("invalid policy or value");
        }
        for ((_, score), logit) in self.work.iter_mut().zip(logits) {
            *score = *logit;
        }
        self.finish_leaf(value);
        Ok(())
    }

    /// Fixed-visit callers cannot accidentally publish a pending search.
    pub fn into_result(self) -> Option<PolicyResult<P::Action>> {
        if !self.done() {
            return None;
        }
        Some(self.result())
    }

    fn run(
        &mut self,
        started: Instant,
        budget: Duration,
        mut eval: impl FnMut(&P, &mut [(P::Action, f32)]) -> f32,
    ) {
        if budget.is_zero() {
            return;
        }
        while !self.done() && (self.tree.nodes[0].visits == 0 || started.elapsed() < budget) {
            self.descend();
            if !self.path.is_empty() {
                let value = eval(self.leaf.as_ref().unwrap_or(&self.board), &mut self.work);
                assert!(
                    valid_prediction(value, self.work.iter().map(|&(_, score)| score)),
                    "invalid policy or value"
                );
                self.finish_leaf(value);
            }
        }
    }

    fn result(&self) -> PolicyResult<P::Action> {
        let mut board = self.board.clone();
        let root = self.tree.nodes[0];
        let actions = root
            .children()
            .map(|i| {
                let child = &self.tree.nodes[i];
                (child.action, child.visits)
            })
            .collect();
        let value = if let Some(score) = root.solved {
            f32::from(score)
        } else {
            root.sum / root.visits.max(1) as f32
        };
        let mut path = Vec::new();
        let edges = &self.tree.nodes[root.children()];
        let winner = self
            .halving
            .as_ref()
            .filter(|_| root.solved.is_none() && root.visits > 1)
            .map(|h| root.start as usize + h.winner(edges));
        let player = board.to_move();
        let mut at = Some(0);
        while board.to_move() == player {
            at = at.and_then(|i| {
                if i == 0 && winner.is_some() {
                    return winner;
                }
                self.tree.nodes[i].children().max_by(|&a, &b| {
                    let a = &self.tree.nodes[a];
                    let b = &self.tree.nodes[b];
                    (a.proof().unwrap_or(0), a.visits)
                        .cmp(&(b.proof().unwrap_or(0), b.visits))
                        .then_with(|| a.prior.total_cmp(&b.prior))
                })
            });
            let Some(action) = at
                .map(|i| self.tree.nodes[i].action)
                .or_else(|| board.legal_actions().next())
            else {
                break;
            };
            path.push(action);
            board = board.advance(action);
        }
        let policy = if self.policy.forced.is_none() && self.policy.gumbel.is_none() {
            None
        } else if root.solved.is_some() || edges.is_empty() || root.visits <= 1 {
            Some(edges.iter().map(|e| e.visits).collect())
        } else if self.halving.is_some() {
            Some(gumbel::target(&root, edges))
        } else {
            self.policy
                .forced
                .map(|k| exploration::prune(&root, edges, &self.root_priors, k, self.tree.cfg))
        };
        PolicyResult {
            policy,
            path,
            root: Visits { actions, value },
            solved: root.solved.unwrap_or(0),
            proven_draw: root.solved == Some(0),
            capacity_limited: self.tree.full,
        }
    }
}

/// Evaluate legal actions in iterator order. Write a logit for every action and
/// return a value in [-1,1] from the player to move. Expansion of the root
/// precedes the requested number of simulations.
///
/// # Panics
/// Panics if the evaluator returns a non-finite logit or a value outside
/// the closed interval from -1 to 1. Use [`PolicySearch::reply`] for
/// fallible external predictions.
pub fn policy_search<P: TreePosition>(
    board: P,
    budget: Duration,
    visits: u32,
    cfg: Puct,
    eval: impl FnMut(&P, &mut [(P::Action, f32)]) -> f32,
) -> Option<PolicyResult<P::Action>> {
    let started = Instant::now();
    let mut search = PolicySearch::new(board, visits, cfg)?;
    search.run(started, budget, eval);
    Some(search.result())
}
