//! Gumbel planning for small fixed budgets. See Danihelka et al. (ICLR 2022).
//! Values in both games already share the same bounded reward scale.
use super::{Node, exploration::Stream};

fn scale<A>(edges: &[Node<A>]) -> f32 {
    let max = edges.iter().map(|edge| edge.visits).max().unwrap_or(0);
    (50.0 + max as f32) * 0.1
}

/// Keep a single perturbation for each action throughout all elimination rounds.
pub(super) struct Halving {
    keys: Vec<f32>,
    active: Vec<usize>,
    cursor: usize,
    left: usize,
}

impl Halving {
    pub(super) fn new<A>(edges: &[Node<A>], count: usize, seed: u64, budget: u32) -> Self {
        let mut rng = Stream(seed);
        let keys: Vec<_> = edges
            .iter()
            .map(|edge| {
                let g = -(-rng.open_unit().ln()).ln();
                edge.prior.max(f32::MIN_POSITIVE).ln() + g as f32
            })
            .collect();
        let mut active: Vec<_> = (0..edges.len()).collect();
        active.sort_unstable_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b)));
        active.truncate(count.min(budget as usize));
        let left = Self::round(active.len(), budget);
        Self {
            keys,
            active,
            cursor: 0,
            left,
        }
    }

    fn round(n: usize, budget: u32) -> usize {
        if n <= 2 {
            return budget as usize;
        }
        let rounds = n.next_power_of_two().ilog2() as usize;
        n * (budget as usize / rounds / n).max(1)
    }

    pub(super) fn select<A>(&mut self, edges: &[Node<A>], remaining: u32) -> usize {
        // Proved children have exact values. Never descend into a solved leaf.
        self.active.retain(|&i| edges[i].solved.is_none());
        if self.active.is_empty() {
            let best = (0..edges.len())
                .filter(|&i| edges[i].solved.is_none())
                .max_by(|&a, &b| self.keys[a].total_cmp(&self.keys[b]))
                .expect("an unresolved root has an unresolved child");
            self.active.push(best);
            self.left = remaining as usize;
        }
        if self.left == 0 {
            let multiplier = scale(edges);
            let keys = &self.keys;
            let score = |i: usize| keys[i] + multiplier * edges[i].q();
            self.active
                .sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
            self.active.truncate(self.active.len().div_ceil(2));
            self.left = Self::round(self.active.len(), remaining);
            self.cursor = 0;
        }
        // Select a least-visited survivor, including after proof removal.
        let n = self.active.len();
        let at = (0..n)
            .map(|i| (self.cursor + i) % n)
            .min_by_key(|&i| edges[self.active[i]].visits)
            .unwrap();
        self.cursor = at + 1;
        self.left -= 1;
        self.active[at]
    }

    pub(super) fn winner<A>(&self, edges: &[Node<A>]) -> usize {
        let multiplier = scale(edges);
        let score = |i: usize| self.keys[i] + multiplier * edges[i].q();
        self.active
            .iter()
            .copied()
            .filter(|&i| edges[i].visits > 0 && edges[i].proof() != Some(-1))
            .max_by(|&a, &b| score(a).total_cmp(&score(b)))
            .unwrap_or_else(|| {
                (0..edges.len())
                    .filter(|&i| edges[i].visits > 0)
                    .max_by(|&a, &b| {
                        edges[a]
                            .proof()
                            .unwrap_or(0)
                            .cmp(&edges[b].proof().unwrap_or(0))
                            .then_with(|| score(a).total_cmp(&score(b)))
                    })
                    .unwrap()
            })
    }
}

// For an unresolved node, the initial network value equals its total minus
// all signed child backups. Mix that one estimate with the prior-weighted
// Q of visited actions. This avoids storing an extra value on every node.
fn improved<A>(parent: &Node<A>, edges: &[Node<A>]) -> Vec<f32> {
    let mut raw = parent.sum;
    let mut weighted = 0.0;
    let mut mass = 0.0;
    for edge in edges.iter().filter(|e| e.visits > 0) {
        raw -= edge.sign() * edge.sum;
        let p = edge.prior.max(f32::MIN_POSITIVE);
        weighted += p * edge.q();
        mass += p;
    }
    let visited = if mass > 0.0 { weighted / mass } else { 0.0 };
    let mixed =
        (raw.clamp(-1.0, 1.0) + (parent.visits - 1) as f32 * visited) / parent.visits as f32;
    let multiplier = scale(edges);
    let mut weights: Vec<_> = edges
        .iter()
        .map(|edge| {
            let q = if edge.visits > 0 { edge.q() } else { mixed };
            edge.prior.max(f32::MIN_POSITIVE).ln() + multiplier * q
        })
        .collect();
    let high = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for w in &mut weights {
        *w = (*w - high).exp();
        sum += *w;
    }
    for w in &mut weights {
        *w /= sum;
    }
    weights
}

pub(super) fn interior<A>(parent: &Node<A>, edges: &[Node<A>]) -> usize {
    let policy = improved(parent, edges);
    let score = |i: usize| policy[i] - edges[i].visits as f32 / parent.visits as f32;
    (0..edges.len())
        .filter(|&i| edges[i].solved.is_none())
        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        .unwrap()
}

pub(super) fn target<A>(parent: &Node<A>, edges: &[Node<A>]) -> Vec<u32> {
    // Quantize masses, not visits. Even unvisited actions can receive weight.
    let weights = improved(parent, edges);
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let mut cumulative = 0.0;
    let mut previous = 0;
    weights
        .into_iter()
        .map(|w| {
            cumulative += f64::from(w);
            let next = (cumulative / total * (1 << 24) as f64).round() as u32;
            let label = next - previous;
            previous = next;
            label
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halving_covers_distinct_candidates_then_spends_the_exact_budget() {
        for (k, budget) in [(1, 1), (4, 2), (5, 17), (8, 24), (16, 21)] {
            let mut edges = vec![Node::new((), 0.1); 10];
            let mut halving = Halving::new(&edges, k, 7, budget);
            let n = k.min(10).min(budget as usize);
            let initial = halving.active.clone();
            let expected = initial[0];
            for i in 0..budget {
                let index = halving.select(&edges, budget - i);
                assert!(initial.contains(&index));
                if i < n as u32 {
                    assert_eq!(edges[index].visits, 0);
                }
                edges[index].visits += 1;
            }
            assert_eq!(halving.winner(&edges), expected);
            assert_eq!(edges.iter().filter(|e| e.visits > 0).count(), n);
            if k == 8 {
                let mut visits: Vec<_> = edges.iter().map(|e| e.visits).collect();
                visits.sort_unstable();
                assert_eq!(visits, [0, 0, 1, 1, 1, 1, 3, 3, 7, 7]);
            }
        }
    }

    #[test]
    fn improved_policy_uses_the_player_at_the_parent_and_clean_priors() {
        let mut root = Node::new((), 1.0);
        root.visits = 3;
        let mut edges = vec![Node::new((), 1.0 / 3.0); 3];
        for edge in &mut edges[..2] {
            edge.visits = 1;
            edge.sum = 0.5;
        }
        // A shot follows a queen move without a sign change. The opponent's
        // evaluation after a handoff has the opposite interpretation.
        edges[1].flip = true;
        let weights = target(&root, &edges);
        assert!(weights[0] > weights[2] && weights[2] > weights[1]);
        assert_eq!(weights.iter().sum::<u32>(), 1 << 24);
        assert_eq!(interior(&root, &edges), 0);
        edges[0].solved = Some(-1);
        assert_eq!(interior(&root, &edges), 2);
    }

    #[test]
    fn solved_children_cannot_starve_the_remaining_actions() {
        let mut edges = vec![Node::new((), 0.25); 4];
        let mut halving = Halving::new(&edges, 2, 7, 8);
        for i in (5..=8).rev() {
            let index = halving.select(&edges, i);
            assert_eq!(edges[index].solved, None);
            edges[index].visits = 1;
            edges[index].solved = Some(-1);
        }
    }
}
