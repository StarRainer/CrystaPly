//! One search decision, viewed by the player at the root. The game owns
//! action encoding, sampling and the final result of the played game.
use crystaply_engine::{Outcome, PolicyResult, Visits};

pub struct SearchTarget<A> {
    pub root: Visits<A>,
    pub best_action: A,
    pub proof: Option<Outcome>,
    /// Requested simulations. A proof can stop search before this limit.
    pub budget: u32,
}

impl<A: Copy + Eq> SearchTarget<A> {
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
            best_action: result.path[0],
            proof,
            budget,
        }
    }

    /// The original shard format stores training counts, losing the raw
    /// visits when a win or draw forces a single recommended action.
    pub fn policy(&self) -> impl Iterator<Item = (A, u32)> {
        debug_assert!(self.budget > 0);
        let forced = matches!(self.proof, Some(Outcome::Win | Outcome::Draw));
        self.root.actions.iter().map(move |&(action, visits)| {
            let count = if forced {
                u32::from(action == self.best_action)
            } else {
                visits
            };
            (action, count)
        })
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
            };
            let target = SearchTarget::from_policy(result, 12);
            assert_eq!(target.proof, proof);
            assert_eq!(target.best_action, 20);
            assert_eq!(target.budget, 12);
            assert_eq!(target.root.actions, [(10, 6), (20, 1)]);
        }
    }
}
