//! Bounded reuse between full turns or adjacent self-play decisions.
use super::{
    Duration, Instant, NODE_BYTES, Node, PolicyResult, PolicySearch, PolicyTree, Puct, RootPolicy,
    TreePosition,
};

/// Fixed-work experiments can count either new simulations or all root edges.
#[derive(Clone, Copy)]
pub enum Simulations {
    New(u32),
    /// Reach at least this many child visits. Extra inherited visits remain
    /// visible to callers and must be reported separately in comparisons.
    Total(u32),
}

/// Why a request could or could not retain the previous tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reuse {
    First,
    Miss,
    Mismatch,
    Unexpanded,
    SolvedLeaf,
    Full,
    Capacity,
    Deadline,
    Overflow,
    /// The child already exceeds the next self-play target.
    OverBudget,
    Hit,
}

pub struct TurnSearch<A> {
    pub result: PolicyResult<A>,
    pub reuse: Reuse,
    /// Includes the first expansion, which visits no child.
    pub inherited: u32,
    pub simulations: u32,
    pub evaluations: u32,
    pub migration: Duration,
    /// Largest combined node storage during migration or at search end.
    pub tree_bytes: usize,
}

enum Transition<'a, A> {
    Turns(&'a [A]),
    Decision(Option<A>),
}

/// Own one evaluator and configuration for the lifetime of one game.
/// Dropping the session also discards all search evidence. The synchronous
/// API cannot hand off a tree containing an outstanding evaluation.
/// The evaluator must satisfy the [`super::policy_search`] contract.
pub struct PolicySession<P: TreePosition, E> {
    previous: Option<(P, PolicyTree<P::Action>)>,
    eval: E,
    cfg: Puct,
}

impl<A: Copy> PolicyTree<A> {
    fn bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<Node<A>>()
    }

    // Iterate in breadth-first order. Before its turn, each copied node
    // still holds its old child range. Sibling order never changes.
    fn extract(
        &self,
        at: usize,
        peak: &mut usize,
        expired: impl Fn() -> bool,
    ) -> Result<Self, Reuse> {
        let remaining = NODE_BYTES.saturating_sub(self.bytes()) / std::mem::size_of::<Node<A>>();
        if remaining == 0 {
            return Err(Reuse::Capacity);
        }
        let mut nodes = Vec::new();
        // Keep the old and new allocations within one migration allowance.
        // Any growth also has to allow a transient third allocation.
        nodes
            .try_reserve_exact(remaining.min(self.nodes.len()).min(8192))
            .map_err(|_| Reuse::Capacity)?;
        let node_bytes = std::mem::size_of::<Node<A>>();
        *peak = self.bytes() + nodes.capacity() * node_bytes;
        let mut root = self.nodes[at];
        root.action = self.nodes[root.start as usize].action;
        root.flip = false;
        root.prior = 1.0;
        nodes.push(root);
        let mut i: usize = 0;
        while i < nodes.len() {
            if i.is_multiple_of(64) && expired() {
                return Err(Reuse::Deadline);
            }
            let children = nodes[i].children();
            if !children.is_empty() {
                let required = nodes.len() + children.len();
                if required > nodes.capacity() {
                    let limit = remaining.saturating_sub(nodes.capacity());
                    if required > limit {
                        return Err(Reuse::Capacity);
                    }
                    let size = required.max(2 * nodes.capacity()).min(limit);
                    let previous = nodes.capacity();
                    nodes
                        .try_reserve_exact(size - nodes.len())
                        .map_err(|_| Reuse::Capacity)?;
                    *peak = self.bytes() + (previous + nodes.capacity()) * node_bytes;
                }
                nodes[i].start = nodes.len() as u32;
                nodes.extend_from_slice(&self.nodes[children]);
            }
            i += 1;
        }
        if expired() {
            return Err(Reuse::Deadline);
        }
        Ok(Self {
            nodes,
            cfg: self.cfg,
            full: false,
            node_limit: self.node_limit,
        })
    }
}

impl<P: TreePosition + Eq, E: FnMut(&P, &mut [(P::Action, f32)]) -> f32> PolicySession<P, E> {
    pub fn new(cfg: Puct, eval: E) -> Self {
        Self {
            previous: None,
            cfg,
            eval,
        }
    }

    fn promote(
        &mut self,
        current: &P,
        transition: Transition<'_, P::Action>,
        visits: Simulations,
        peak: &mut usize,
        expired: impl Fn() -> bool,
    ) -> Result<PolicyTree<P::Action>, Reuse> {
        let (mut board, tree) = self.previous.take().ok_or(Reuse::First)?;
        *peak = tree.bytes();
        if tree.full {
            return Err(Reuse::Full);
        }
        let (played, single) = match &transition {
            Transition::Turns(actions) => (*actions, false),
            Transition::Decision(None) => return Err(Reuse::First),
            Transition::Decision(Some(action)) => (std::slice::from_ref(action), true),
        };
        let mut index = 0;
        let original_player = board.to_move();
        let mut handoffs = 0;
        for &action in played {
            if expired() {
                return Err(Reuse::Deadline);
            }
            if handoffs == 2 {
                return Err(Reuse::Mismatch);
            }
            index = tree.nodes[index]
                .children()
                .find(|&i| tree.nodes[i].action == action)
                .ok_or(Reuse::Miss)?;
            if tree.nodes[index].visits == 0 {
                return Err(Reuse::Unexpanded);
            }
            let next = board.after(action).ok_or(Reuse::Mismatch)?;
            handoffs += usize::from(board.to_move() != next.to_move());
            board = next;
        }
        if board != *current || (!single && (handoffs != 2 || board.to_move() != original_player)) {
            return Err(Reuse::Mismatch);
        }
        let root = tree.nodes[index];
        if root.len == 0 {
            return Err(if root.solved.is_some() {
                Reuse::SolvedLeaf
            } else {
                Reuse::Unexpanded
            });
        }
        // A self-play budget can shrink after a deep search or before a shot.
        // Clipping visits would leave inconsistent values, proofs and children.
        if single && matches!(visits, Simulations::Total(n) if root.visits - 1 > n) {
            return Err(Reuse::OverBudget);
        }
        // MAX is the timed search sentinel. Leave room for every requested
        // visit when an explicit finite budget is used.
        if root.visits == u32::MAX
            || matches!(visits, Simulations::New(n) if n != u32::MAX && n.checked_add(root.visits).is_none())
        {
            return Err(Reuse::Overflow);
        }
        tree.extract(index, peak, expired)
    }

    /// Supply both actual, validated turns since the previous request.
    /// The time limit covers matching, compaction and all new evaluations.
    pub fn search(
        &mut self,
        board: P,
        played: &[P::Action],
        budget: Duration,
        visits: Simulations,
    ) -> Option<TurnSearch<P::Action>> {
        self.search_from(
            board,
            Transition::Turns(played),
            budget,
            visits,
            RootPolicy::default(),
            Instant::now(),
        )
    }

    /// Search the next self-play decision with a fixed total child-visit budget.
    /// Pass the action actually played, including intermediate actions that
    /// preserve the current player. None starts a fresh game. An over-budget
    /// child is discarded so the output remains a valid fixed-budget target.
    pub fn search_decision(
        &mut self,
        board: P,
        played: Option<P::Action>,
        visits: u32,
    ) -> Option<TurnSearch<P::Action>> {
        self.search_decision_with_policy(board, played, visits, RootPolicy::default())
    }

    /// Noise affects new simulations only. Sequential halving needs a fresh root.
    pub fn search_decision_with_policy(
        &mut self,
        board: P,
        played: Option<P::Action>,
        visits: u32,
        policy: RootPolicy,
    ) -> Option<TurnSearch<P::Action>> {
        self.search_from(
            board,
            Transition::Decision(played.filter(|_| policy.gumbel.is_none())),
            Duration::MAX,
            Simulations::Total(visits),
            policy,
            Instant::now(),
        )
    }

    fn search_from(
        &mut self,
        board: P,
        transition: Transition<'_, P::Action>,
        budget: Duration,
        visits: Simulations,
        policy: RootPolicy,
        started: Instant,
    ) -> Option<TurnSearch<P::Action>> {
        let mut peak = 0;
        let promoted = self.promote(&board, transition, visits, &mut peak, || {
            started.elapsed() >= budget
        });
        let (mut search, reuse, inherited) = match promoted {
            Ok(tree) => {
                let h = tree.nodes[0].visits;
                let goal = match visits {
                    Simulations::New(n) => h.saturating_add(n),
                    Simulations::Total(n) => n.saturating_add(1),
                };
                (PolicySearch::from_tree(board, tree, goal), Reuse::Hit, h)
            }
            Err(reason) => {
                let n = match visits {
                    Simulations::New(n) | Simulations::Total(n) => n,
                };
                (PolicySearch::new(board, n, self.cfg)?, reason, 0)
            }
        };
        search = search.with_root_policy(policy);
        let migration = started.elapsed();
        let mut evaluations = 0;
        if started.elapsed() < budget {
            search.run(started, budget, |b, a| {
                evaluations += 1;
                (self.eval)(b, a)
            });
        }
        let stats = TurnSearch {
            result: search.result(),
            reuse,
            inherited,
            migration,
            evaluations,
            simulations: search.tree.nodes[0].visits.saturating_sub(inherited.max(1)),
            tree_bytes: peak.max(search.tree.bytes()),
        };
        self.previous = Some((search.board, search.tree));
        Some(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Game;
    use super::*;
    use Simulations::New;

    // A single reply at each turn makes expansion counts deterministic.
    #[derive(Eq, PartialEq, Clone)]
    struct Line(u8);
    impl Game for Line {
        type Player = bool;
        type Action = u8;
        fn to_move(&self) -> bool {
            self.0 % 2 == 1
        }
        fn legal_actions(&self) -> impl Iterator<Item = u8> {
            (self.0 < 6).then_some(1).into_iter()
        }
        fn after(&self, a: u8) -> Option<Self> {
            (a == 1 && self.0 < 6).then(|| Self(self.0 + 1))
        }
    }
    impl TreePosition for Line {
        fn advance(&self, a: u8) -> Self {
            self.after(a).unwrap()
        }
    }
    fn eval(_: &Line, _: &mut [(u8, f32)]) -> f32 {
        0.
    }

    #[test]
    fn exhausted_time_skips_the_network_and_overshoot_is_visible() {
        let mut session = PolicySession::new(Puct::default(), eval);
        session.search(Line(0), &[], Duration::MAX, New(4)).unwrap();
        let step = session
            .search(Line(2), &[1, 1], Duration::MAX, Simulations::Total(1))
            .unwrap();
        assert_eq!((step.inherited, step.simulations), (3, 0));
        let cold = session
            .search_from(
                Line(4),
                Transition::Turns(&[1, 1]),
                Duration::from_millis(1),
                New(2),
                RootPolicy::default(),
                Instant::now() - Duration::from_secs(1),
            )
            .unwrap();
        assert_eq!(cold.reuse, Reuse::Deadline);
        assert_eq!(cold.evaluations, 0);
        assert_eq!(cold.result.path, [1]);
    }

    #[test]
    fn decision_budget_counts_only_child_visits_and_never_clips_a_tree() {
        let mut session = PolicySession::new(Puct::default(), eval);
        session.search_decision(Line(0), None, 4).unwrap();
        let hit = session.search_decision(Line(1), Some(1), 3).unwrap();
        assert_eq!((hit.reuse, hit.inherited), (Reuse::Hit, 4));
        assert_eq!((hit.simulations, hit.evaluations), (0, 0));
        assert_eq!(hit.result.root.actions, [(1, 3)]);
        let cold = session.search_decision(Line(2), Some(1), 1).unwrap();
        assert_eq!((cold.reuse, cold.inherited), (Reuse::OverBudget, 0));
        assert_eq!((cold.simulations, cold.evaluations), (1, 2));
        let restart = session.search_decision(Line(3), None, 1).unwrap();
        assert_eq!((restart.reuse, restart.inherited), (Reuse::First, 0));
    }

    #[test]
    fn solved_roots_with_actions_need_no_new_search() {
        let mut session = PolicySession::new(Puct::default(), eval);
        session.search(Line(0), &[], Duration::MAX, New(7)).unwrap();
        let r = session
            .search(Line(2), &[1, 1], Duration::MAX, New(20))
            .unwrap();
        assert_eq!(r.reuse, Reuse::Hit);
        assert_eq!(r.result.path, [1]);
        assert_eq!((r.result.solved, r.evaluations, r.simulations), (-1, 0, 0));
        assert!(
            session
                .search(Line(6), &[], Duration::MAX, New(3))
                .is_none()
        );
        assert!(session.previous.is_none());
    }

    #[test]
    fn storage_limit_skips_the_unexpanded_leaf_and_prevents_reuse() {
        let mut session = PolicySession::new(Puct::default(), eval);
        let mut search = PolicySearch::new(Line(0), 8, Puct::default()).unwrap();
        search.tree.node_limit = 3;
        let mut evaluations = 0;
        search.run(Instant::now(), Duration::MAX, |_, _| {
            evaluations += 1;
            0.5
        });
        assert!(search.full());
        assert_eq!(evaluations, 2);
        assert_eq!(search.tree.nodes[2].visits, 0);
        assert_eq!(search.tree.nodes[2].len, 0);
        let result = search.result();
        assert!(result.capacity_limited);
        assert_eq!(result.root.actions, [(1, 1)]);
        assert_eq!(result.root.value, 0.0);
        assert_eq!(result.path, [1]);
        session.previous = Some((search.board, search.tree));
        let r = session
            .search(Line(2), &[1, 1], Duration::MAX, New(3))
            .unwrap();
        assert_eq!((r.reuse, r.simulations, r.evaluations), (Reuse::Full, 3, 4));
    }

    #[test]
    fn miss_overflow_and_interrupted_migration_are_cold() {
        for (path, n, reason) in [
            ([1, 2], 2, Reuse::Miss),
            ([1, 1], u32::MAX - 1, Reuse::Overflow),
        ] {
            let mut session = PolicySession::new(Puct::default(), eval);
            session.search(Line(0), &[], Duration::MAX, New(4)).unwrap();
            let r = session
                .search(Line(2), &path, Duration::MAX, New(n))
                .unwrap();
            assert_eq!((r.reuse, r.inherited), (reason, 0));
        }
        let mut session = PolicySession::new(Puct::default(), eval);
        session.search(Line(0), &[], Duration::MAX, New(4)).unwrap();
        let calls = std::cell::Cell::new(0);
        let result = session.promote(&Line(2), Transition::Turns(&[1, 1]), New(1), &mut 0, || {
            calls.set(calls.get() + 1);
            calls.get() >= 4
        });
        assert!(matches!(result, Err(Reuse::Deadline)));
        assert!(session.previous.is_none());
    }
}
