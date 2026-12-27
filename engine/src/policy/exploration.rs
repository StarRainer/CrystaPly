//! Root exploration is local to one decision. A reused tree keeps clean priors.
use super::{Node, Puct};

/// Independent exploration settings for one fixed-budget decision.
/// Default is plain PUCT. Gumbel starts with a fresh tree.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootPolicy {
    pub(super) noise: Option<RootNoise>,
    pub(super) forced: Option<f32>,
    pub(super) gumbel: Option<(usize, u64)>,
}

impl RootPolicy {
    /// Optional forced playouts require a positive finite multiplier.
    pub fn puct(noise: Option<RootNoise>, forced: Option<f32>) -> Result<Self, &'static str> {
        if forced.is_some_and(|k| !k.is_finite() || k <= 0.0) {
            return Err("invalid forced playout coefficient");
        }
        Ok(Self {
            noise,
            forced,
            gumbel: None,
        })
    }

    /// Sample at most `candidates` distinct legal actions before sequential halving.
    pub fn gumbel(candidates: usize, seed: u64) -> Result<Self, &'static str> {
        if !(1..=u16::MAX as usize).contains(&candidates) {
            return Err("invalid number of Gumbel candidates");
        }
        Ok(Self {
            gumbel: Some((candidates, seed)),
            ..Self::default()
        })
    }
}

fn quota(k: f32, prior: f32, total: u32) -> u32 {
    (k * prior * total as f32).sqrt().ceil() as u32
}

pub(super) fn forced_edge<A>(
    edges: &[Node<A>],
    priors: &[f32],
    k: f32,
    total: u32,
) -> Option<usize> {
    edges.iter().enumerate().position(|(i, edge)| {
        let p = priors.get(i).copied().unwrap_or(edge.prior);
        edge.solved.is_none() && edge.visits > 0 && edge.visits < quota(k, p, total)
    })
}

// Hold Q and the root scale fixed. Only the candidate edge's denominator
// changes. A binary search avoids a count-sized loop on deep searches.
pub(super) fn prune<A>(
    root: &Node<A>,
    edges: &[Node<A>],
    priors: &[f32],
    k: f32,
    cfg: Puct,
) -> Vec<u32> {
    let lead = (0..edges.len()).max_by_key(|&i| edges[i].visits).unwrap();
    let scale = cfg.exploration * (root.visits as f32).sqrt();
    let prior = |i: usize| priors.get(i).copied().unwrap_or(edges[i].prior);
    let score = |i: usize, n: u32| edges[i].q() + scale * prior(i) / (1.0 + n as f32);
    let threshold = score(lead, edges[lead].visits);
    edges
        .iter()
        .enumerate()
        .map(|(i, edge)| {
            let mut high = edge.visits;
            if i == lead || high == 0 {
                return high;
            }
            let mut low = high.saturating_sub(quota(k, prior(i), root.visits - 1));
            while low < high {
                let mid = low + (high - low) / 2;
                if score(i, mid) < threshold {
                    high = mid;
                } else {
                    low = mid + 1;
                }
            }
            if low == 1 { 0 } else { low }
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct RootNoise {
    weight: f32,
    total: f64,
    seed: u64,
}

impl RootNoise {
    /// Use a symmetric Dirichlet with shape `total / legal_actions` per edge.
    pub fn new(weight: f32, total: f64, seed: u64) -> Result<Self, &'static str> {
        if !(0.0..=1.0).contains(&weight) || !(1e-6..=1e6).contains(&total) {
            return Err("expected a noise weight in [0,1] and total concentration in [1e-6,1e6]");
        }
        Ok(Self {
            weight,
            total,
            seed,
        })
    }

    pub(super) fn mix<A>(self, edges: &[Node<A>]) -> Vec<f32> {
        if self.weight == 0.0 || edges.len() < 2 {
            return Vec::new();
        }
        // Normalize in log space. With wide roots, even the largest gamma
        // variate can underflow before normalization.
        let mut stream = Stream(self.seed);
        let shape = self.total / edges.len() as f64;
        let mut logs: Vec<_> = edges.iter().map(|_| stream.log_gamma(shape)).collect();
        let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut logs {
            *x = (*x - max).exp();
        }
        let sum: f64 = logs.iter().sum();
        edges
            .iter()
            .zip(logs)
            .map(|(edge, x)| (1.0 - self.weight) * edge.prior + self.weight * (x / sum) as f32)
            .collect()
    }
}

// SplitMix64. Independent from opening, budget and move draws.
pub(super) struct Stream(pub(super) u64);

impl Stream {
    pub(super) fn open_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }

    // Marsaglia and Tsang, boosting shapes below one before rejection sampling.
    fn log_gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            return self.log_gamma(shape + 1.0) + self.open_unit().ln() / shape;
        }
        let d = shape - 1.0 / 3.0;
        let c = (9.0 * d).sqrt().recip();
        loop {
            let x = (-2.0 * self.open_unit().ln()).sqrt()
                * (std::f64::consts::TAU * self.open_unit()).cos();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && self.open_unit().ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return (d * v).ln();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_only_surplus_visits_and_keep_the_leader() {
        let mut root = Node::new((), 1.0);
        root.visits = 16;
        let mut edges = vec![Node::new((), 0.25); 4];
        for (edge, (visits, score)) in
            edges
                .iter_mut()
                .zip([(8, 0.5), (3, -1.0), (3, 0.9), (1, -1.0)])
        {
            edge.visits = visits;
            edge.sum = score * visits as f32;
        }
        assert_eq!(forced_edge(&edges, &[], 2.0, 15), Some(3));
        assert_eq!(
            prune(&root, &edges, &[], 2.0, Puct::default()),
            [8, 0, 3, 0]
        );
        assert_eq!(edges.iter().map(|e| e.visits).sum::<u32>(), 15);
        edges[3].solved = Some(-1);
        assert_eq!(forced_edge(&edges, &[], 2.0, 15), None);
    }

    #[test]
    fn symmetric_noise_keeps_the_same_total_concentration_at_different_widths() {
        for k in [2, 16, 60] {
            let edges = vec![Node::new((), 1.0 / k as f32); k];
            let mut squares = 0.0;
            for seed in 0..2048 {
                let p = RootNoise::new(1.0, 10.0, seed).unwrap().mix(&edges);
                squares += p.iter().map(|x| x * x).sum::<f32>();
            }
            let expected = (1.0 + 10.0 / k as f32) / 11.0;
            assert!((squares / 2048.0 - expected).abs() < 0.01);
        }
    }

    #[test]
    fn noise_is_normalized_and_leaves_the_network_output_alone() {
        for k in [2, 16, 60, 361] {
            let edges = vec![Node::new((), 1.0 / k as f32); k];
            for total in [1e-6, 10.0, 1e6] {
                let noise = RootNoise::new(0.5, total, 7).unwrap();
                let p = noise.mix(&edges);
                assert_eq!(p, noise.mix(&edges));
                assert_ne!(p, RootNoise::new(0.5, total, 8).unwrap().mix(&edges));
                assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                assert!(p.iter().all(|x| *x >= 0.5 / k as f32));
                assert!(edges.iter().all(|e| e.prior == 1.0 / k as f32));
            }
        }
        assert!(
            RootNoise::new(0.5, 1.0, 0)
                .unwrap()
                .mix(&[Node::new((), 1.0)])
                .is_empty()
        );
        assert!(RootNoise::new(f32::NAN, 1.0, 0).is_err());
        assert!(RootNoise::new(0.5, f64::INFINITY, 0).is_err());
    }
}
