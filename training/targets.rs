//! One search decision, viewed by the player at the root. The game owns
//! action encoding, sampling and the final result of the played game.
use crystaply_engine::{Outcome, PolicyResult, Puct, TreePosition, Visits, policy_search};
use std::time::Duration;

pub struct SearchTarget<A> {
    pub root: Visits<A>,
    pub best_action: A,
    pub proof: Option<Outcome>,
    /// Requested simulations. A proof can stop search before this limit.
    pub budget: u32,
    pub capacity_limited: bool,
}

impl<A: Copy> SearchTarget<A> {
    /// The self-play teacher and the offline worker use identical fixed-visit search.
    pub fn search<P: TreePosition<Action = A>>(
        board: P,
        budget: u32,
        mut eval: impl FnMut(&P, &mut [(A, f32)]) -> f32,
    ) -> Self {
        let result = policy_search(
            board,
            Duration::MAX,
            budget,
            Puct::default(),
            |position, actions| {
                let value = eval(position, actions);
                // The synchronous teacher must reject the same invalid outputs as
                // the asynchronous scheduler before softmax or backup can hide them.
                assert!(
                    (-1.0..=1.0).contains(&value)
                        && actions.iter().all(|(_, score)| score.is_finite()),
                    "invalid teacher prediction"
                );
                value
            },
        )
        .expect("expected a nonterminal replay position");
        Self::from_policy(result, budget)
    }

    pub fn from_policy(result: PolicyResult<A>, budget: u32) -> Self {
        let proof = match (result.solved, result.proven_draw) {
            (1, false) => Some(Outcome::Win),
            (-1, false) => Some(Outcome::Loss),
            (0, true) => Some(Outcome::Draw),
            (0, false) => None,
            _ => unreachable!("inconsistent search proof"),
        };
        Self {
            root: result.root,
            capacity_limited: result.capacity_limited,
            best_action: result.path[0],
            proof,
            budget,
        }
    }

    /// Write the action count and the shared search header (training.targets.SEARCH).
    /// Each game appends its own action encoding and the untouched visits.
    pub fn write_header(&self, bytes: &mut Vec<u8>, action_id: impl Fn(A) -> u16) {
        debug_assert!(!self.capacity_limited || self.proof.is_none());
        let count = u16::try_from(self.root.actions.len()).expect("too many legal actions");
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(&self.root.value.to_le_bytes());
        bytes.extend_from_slice(&self.budget.to_le_bytes());
        // Signed win/draw/loss scores leave 2 available for unresolved roots.
        bytes.push(self.proof.map_or(2, |score| score as i8) as u8);
        bytes.extend_from_slice(&action_id(self.best_action).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_preserves_visits_and_distinguishes_draws_from_estimates() {
        for (solved, proven_draw, proof) in [
            (1, false, Some(Outcome::Win)),
            (-1, false, Some(Outcome::Loss)),
            (0, true, Some(Outcome::Draw)),
            (0, false, None),
        ] {
            let result = PolicyResult {
                root: Visits {
                    actions: vec![(10, 6), (20, 1)],
                    value: f32::from(solved),
                },
                path: vec![20, 30],
                solved,
                proven_draw,
                capacity_limited: false,
            };
            let target = SearchTarget::from_policy(result, 12);
            assert_eq!(target.proof, proof);
            assert_eq!(target.best_action, 20);
            assert_eq!(target.budget, 12);
            assert_eq!(target.root.actions, [(10, 6), (20, 1)]);
            let mut bytes = Vec::new();
            target.write_header(&mut bytes, |a| a);
            assert_eq!(&bytes[..2], &2_u16.to_le_bytes());
            assert_eq!(&bytes[2..6], &f32::from(solved).to_le_bytes());
            assert_eq!(&bytes[6..10], &12_u32.to_le_bytes());
            assert_eq!(bytes[10] as i8, if proof.is_none() { 2 } else { solved });
            assert_eq!(&bytes[11..], &20_u16.to_le_bytes());
        }
    }
}
