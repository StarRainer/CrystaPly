//! Per-game, direct-mapped cache of native evaluator outputs before softmax.
use crystaply_engine::TreePosition;
use std::hash::{DefaultHasher, Hash, Hasher};

struct Entry<P: TreePosition> {
    board: P,
    actions: Vec<(P::Action, f32)>,
    value: f32,
}

pub struct EvaluationCache<P: TreePosition> {
    slots: Vec<Option<Entry<P>>>,
    pub hits: u64,
    pub calls: u64,
}

impl<P: TreePosition + Eq + Hash> EvaluationCache<P> {
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::new();
        slots.resize_with(capacity, || None);
        Self {
            slots,
            hits: 0,
            calls: 0,
        }
    }

    pub fn evaluate(
        &mut self,
        board: &P,
        actions: &mut [(P::Action, f32)],
        evaluate: impl FnOnce(&P, &mut [(P::Action, f32)]) -> f32,
    ) -> f32 {
        if self.slots.is_empty() {
            self.calls += 1;
            return evaluate(board, actions);
        }
        let mut hash = DefaultHasher::new();
        board.hash(&mut hash);
        let index = hash.finish() as usize % self.slots.len();
        let slot = &mut self.slots[index];
        // Hashing chooses a slot only. Compare complete game state (including
        // repetition history) and the ordered projection before copying logits.
        if let Some(entry) = slot
            && entry.board == *board
            && entry
                .actions
                .iter()
                .map(|a| a.0)
                .eq(actions.iter().map(|a| a.0))
        {
            self.hits += 1;
            actions.copy_from_slice(&entry.actions);
            return entry.value;
        }

        self.calls += 1;
        let value = evaluate(board, actions);
        if let Some(entry) = slot {
            entry.board.clone_from(board);
            entry.actions.clear();
            entry.actions.extend_from_slice(actions);
            entry.value = value;
        } else {
            *slot = Some(Entry {
                board: board.clone(),
                actions: actions.to_vec(),
                value,
            });
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_engine::Game;

    #[derive(Clone, Eq, Hash, PartialEq)]
    struct Position(u8);

    impl Game for Position {
        type Action = u8;
        type Player = bool;
        fn to_move(&self) -> bool {
            false
        }
        fn after(&self, _: u8) -> Option<Self> {
            None
        }
        fn legal_actions(&self) -> impl Iterator<Item = u8> {
            [1, 2].into_iter()
        }
    }
    impl TreePosition for Position {
        fn advance(&self, _: u8) -> Self {
            unreachable!()
        }
        fn value(&self) -> f32 {
            0.0
        }
    }

    #[test]
    fn collisions_and_changed_projections_cannot_reuse_predictions() {
        let mut cache = EvaluationCache::new(1);
        let mut actions = [(1, 0.0), (2, 0.0)];
        let value = cache.evaluate(&Position(1), &mut actions, |_, a| {
            a[0].1 = 2.5;
            a[1].1 = -1.0;
            0.25
        });
        actions[0].1 = 0.0; // Search overwrites its own copy during softmax.
        assert_eq!(
            cache.evaluate(&Position(1), &mut actions, |_, _| unreachable!()),
            value
        );
        assert_eq!(actions, [(1, 2.5), (2, -1.0)]);
        actions.reverse();
        assert_eq!(cache.evaluate(&Position(1), &mut actions, |_, _| 0.5), 0.5);
        assert_eq!(
            cache.evaluate(&Position(1), &mut actions[..1], |_, _| 0.75),
            0.75
        );
        assert_eq!(
            cache.evaluate(&Position(2), &mut actions[..1], |_, _| -0.5),
            -0.5
        );
        assert_eq!((cache.calls, cache.hits), (4, 1));
    }
}
