//! Helpers shared by game-specific Rust self-play generators.
#[path = "batch.rs"]
pub mod batch;
#[path = "evaluation_cache.rs"]
mod evaluation_cache;
#[path = "targets.rs"]
pub mod targets;

use batch::{
    Local, Scheduler, Task,
    wire::{self, Layout},
};
use crystaply_engine::neural::PolicyRow;
use crystaply_engine::{PolicySession, Puct, Reuse, RootNoise, RootPolicy, TreePosition};
use evaluation_cache::EvaluationCache;
use std::fs::File;
use std::hash::Hash;
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Duration;
use targets::SearchTarget;

pub fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

// Sample directly from the recorded search distribution.
pub fn choose<A: Copy>(actions: &[(A, u32)], rng: &mut u64) -> A {
    let total: u64 = actions.iter().map(|(_, n)| u64::from(*n)).sum();
    let mut sample = ((u128::from(next(rng)) * u128::from(total)) >> 64) as u64;
    for &(action, count) in actions {
        if sample < u64::from(count) {
            return action;
        }
        sample -= u64::from(count);
    }
    unreachable!("expected a nonempty search distribution")
}

#[derive(Clone, Copy, Default)]
pub struct Sampling {
    // Before this turn, spend a multiple of the base budget on one in N decisions.
    pub deepen: Option<(usize, u32, u32)>,
    // From this turn onward, sample one in N actions and otherwise take the mode.
    pub sharpen: Option<(usize, u32)>,
    pub temperature: Option<(usize, f64, f64)>,
    pub root_noise: Option<(f32, f64)>,
    pub gumbel: Option<usize>,
    pub forced_playouts: Option<f32>,
}

fn one_in(n: u32, rng: &mut u64) -> bool {
    (u128::from(next(rng)) * u128::from(n)) >> 64 == 0
}

impl Sampling {
    /// Parse a single optional model path and the shared scheduling switches.
    pub fn parse(
        mut args: impl Iterator<Item = String>,
        visits: u32,
        usage: &'static str,
    ) -> Result<(Option<String>, Self), Box<dyn std::error::Error>> {
        let mut model = None;
        let mut sampling = Sampling::default();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--deepen" if sampling.deepen.is_none() => {
                    let before = args.next().ok_or(usage)?.parse()?;
                    let n = args.next().ok_or(usage)?.parse()?;
                    let factor = args.next().ok_or(usage)?.parse()?;
                    if n == 0 || factor == 0 || visits.checked_mul(factor).is_none() {
                        return Err(usage.into());
                    }
                    sampling.deepen = Some((before, n, factor));
                }
                "--gumbel" if sampling.gumbel.is_none() => {
                    let count = args.next().ok_or(usage)?.parse()?;
                    RootPolicy::gumbel(count, 0)?;
                    sampling.gumbel = Some(count);
                }
                "--forced-playouts" if sampling.forced_playouts.is_none() => {
                    let k = args.next().ok_or(usage)?.parse()?;
                    RootPolicy::puct(None, Some(k))?;
                    sampling.forced_playouts = Some(k);
                }
                "--root-noise" if sampling.root_noise.is_none() => {
                    let weight = args.next().ok_or(usage)?.parse()?;
                    let total = args.next().ok_or(usage)?.parse()?;
                    RootNoise::new(weight, total, 0)?;
                    sampling.root_noise = Some((weight, total));
                }
                "--temperature" if sampling.temperature.is_none() && sampling.sharpen.is_none() => {
                    let at = args.next().ok_or(usage)?.parse()?;
                    let early: f64 = args.next().ok_or(usage)?.parse()?;
                    let late: f64 = args.next().ok_or(usage)?.parse()?;
                    if [early, late].iter().any(|&t| !t.is_finite() || t < 0.0) {
                        return Err("temperatures must be finite and nonnegative".into());
                    }
                    sampling.temperature = Some((at, early, late));
                }
                "--sharpen" if sampling.sharpen.is_none() && sampling.temperature.is_none() => {
                    let after = args.next().ok_or(usage)?.parse()?;
                    let n = args.next().ok_or(usage)?.parse()?;
                    if n == 0 {
                        return Err(usage.into());
                    }
                    sampling.sharpen = Some((after, n));
                }
                _ if model.is_none() && !arg.starts_with("--") => model = Some(arg),
                _ => return Err(usage.into()),
            }
        }
        if sampling.gumbel.is_some()
            && (sampling.root_noise.is_some()
                || sampling.forced_playouts.is_some()
                || sampling.sharpen.is_some()
                || sampling.temperature.is_some())
        {
            return Err("Gumbel selects its own candidates and final action".into());
        }
        Ok((model, sampling))
    }

    pub fn extended(self) -> bool {
        self.gumbel.is_some() || self.forced_playouts.is_some()
    }

    pub fn policy(self, game: u64, decision: usize) -> RootPolicy {
        // Separate streams per absolute decision, including both phases of a turn.
        let seed = game.wrapping_mul(0xd6e8feb86659fd93)
            ^ (decision as u64).wrapping_mul(0xa0761d6478bd642f);
        if let Some(count) = self.gumbel {
            return RootPolicy::gumbel(count, seed).expect("validated candidate count");
        }
        let noise = self.root_noise.map(|(weight, total)| {
            RootNoise::new(weight, total, seed).expect("validated root noise")
        });
        RootPolicy::puct(noise, self.forced_playouts).expect("validated PUCT settings")
    }

    pub fn budget(self, turn: usize, base: u32, rng: &mut u64) -> u32 {
        match self.deepen {
            Some((before, n, factor)) if turn < before && one_in(n, rng) => base * factor,
            _ => base,
        }
    }

    pub fn select<A: Copy>(self, turn: usize, actions: &[(A, u32)], rng: &mut u64) -> A {
        if let Some((at, early, late)) = self.temperature {
            let tau = if turn < at { early } else { late };
            if tau == 1.0 {
                return choose(actions, rng);
            }
            // Draw once even for greedy play so changing temperature alone
            // does not shift the next budget draw.
            let draw = (next(rng) >> 11) as f64 / (1u64 << 53) as f64;
            let &(best, max) = actions.iter().max_by_key(|a| a.1).unwrap();
            if tau == 0.0 {
                return best;
            }
            let weight = |count: u32| (f64::from(count) / f64::from(max)).powf(tau.recip());
            let mut sample = draw * actions.iter().map(|a| weight(a.1)).sum::<f64>();
            for &(action, count) in actions {
                sample -= weight(count);
                if sample < 0.0 {
                    return action;
                }
            }
            return best;
        }
        match self.sharpen {
            Some((after, n)) if turn >= after && !one_in(n, rng) => {
                actions.iter().max_by_key(|entry| entry.1).unwrap().0
            }
            _ => choose(actions, rng),
        }
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn temperature_uses_visit_powers_without_touching_the_targets() {
        let policy = Sampling {
            temperature: Some((4, 0.5, 0.0)),
            ..Sampling::default()
        };
        let mut rng = 13;
        let actions = [(0, 0), (1, 1), (2, 2)];
        let mut count = [0; 3];
        for _ in 0..10000 {
            count[policy.select(3, &actions, &mut rng)] += 1;
            assert_eq!(policy.select(4, &actions, &mut rng), 2);
        }
        assert_eq!(count[0], 0);
        assert!((7800..8200).contains(&count[2]));
        assert_eq!(actions, [(0, 0), (1, 1), (2, 2)]);
    }
}

/// The Python training cache stores game IDs as signed 64-bit integers.
pub fn valid_game_range(start: u64, games: usize) -> bool {
    games > 0
        && start
            .checked_add(games as u64)
            .is_some_and(|end| end <= 1 << 63)
}

/// Write each game contiguously. IDs are independent of worker scheduling.
pub fn generate(
    path: String,
    magic: &[u8; 8],
    start: u64,
    games: usize,
    workers: usize,
    play: impl Fn(u64) -> Vec<u8> + Sync,
) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(magic)?;
    let began = std::time::Instant::now();
    let workers = workers.min(games);
    std::thread::scope(|scope| -> std::io::Result<()> {
        // Each producer can run at most one completed game ahead. A slow
        // first game never changes the physical order of the shard.
        let mut inputs = Vec::new();
        for slot in 0..workers {
            let (tx, rx) = mpsc::sync_channel(1);
            inputs.push(rx);
            let play = &play;
            scope.spawn(move || {
                for i in (slot..games).step_by(workers) {
                    if tx.send(play(start + i as u64)).is_err() {
                        break;
                    }
                }
            });
        }
        for i in 0..games {
            let game = inputs[i % workers]
                .recv()
                .map_err(|_| std::io::Error::other("generator exited early"))?;
            out.write_all(&game)?;
            if (i + 1) % 100 == 0 || i + 1 == games {
                out.flush()?;
                eprintln!(
                    "{}/{} games in {:.1}s",
                    i + 1,
                    games,
                    began.elapsed().as_secs_f32()
                );
            }
        }
        Ok(())
    })?;
    out.flush()?;
    Ok(())
}

pub trait Episode<P: TreePosition>: Task<P, Played = P::Action> {
    fn finish(self) -> Vec<u8>;
}

#[derive(Default)]
pub struct SearchStats {
    decisions: u64,
    hits: u64,
    over_budget: u64,
    inherited: u64,
    simulations: u64,
    evaluations: u64,
    cache_hits: u64,
}

impl SearchStats {
    fn merge(&mut self, game: Self) {
        self.decisions += game.decisions;
        self.hits += game.hits;
        self.over_budget += game.over_budget;
        self.inherited += game.inherited;
        self.simulations += game.simulations;
        self.evaluations += game.evaluations;
        self.cache_hits += game.cache_hits;
    }

    fn report(&self, reuse: bool, capacity: usize) {
        println!(
            r#"{{"reuse_tree":{},"decisions":{},"hits":{},"over_budget":{},"inherited":{},"simulations":{},"evaluations":{},"eval_cache":{},"cache_hits":{}}}"#,
            reuse,
            self.decisions,
            self.hits,
            self.over_budget,
            self.inherited,
            self.simulations,
            self.evaluations,
            capacity,
            self.cache_hits
        );
    }
}

/// One model, RNG stream and session per game. Only completed searches survive
/// a decision. The evaluator may be shared across games, the tree never is.
pub fn play_puct<P: TreePosition + Eq + Hash>(
    mut game: impl Episode<P>,
    evaluate: impl Fn(&P, &mut [(P::Action, f32)]) -> f32,
    reuse: bool,
    capacity: usize,
    stats: &mut SearchStats,
) -> Vec<u8> {
    let mut cache = EvaluationCache::new(capacity);
    let cached = |b: &P, actions: &mut [(P::Action, f32)]| cache.evaluate(b, actions, &evaluate);
    let mut session = PolicySession::new(Puct::default(), targets::checked(cached));
    let mut played = None;
    while let Some((board, budget)) = game.next() {
        let turn = session
            .search_decision_with_policy(board, played, budget, game.root_policy())
            .expect("expected a nonterminal decision");
        stats.decisions += 1;
        stats.hits += u64::from(turn.reuse == Reuse::Hit);
        stats.over_budget += u64::from(turn.reuse == Reuse::OverBudget);
        // The first visit expands the root without visiting a child.
        stats.inherited += u64::from(turn.inherited.saturating_sub(1));
        stats.simulations += u64::from(turn.simulations);
        let target = SearchTarget::from_policy(turn.result, budget);
        let action = game.accept(target, Duration::ZERO);
        played = reuse.then_some(action);
    }
    drop(session);
    stats.evaluations += cache.calls;
    stats.cache_hits += cache.hits;
    game.finish()
}

pub struct Options {
    pub path: String,
    pub start: u64,
    pub games: usize,
    pub visits: u32,
    pub workers: usize,
    pub model: Option<Vec<u8>>,
    pub sampling: Sampling,
    pub reuse_tree: bool,
    pub eval_cache: usize,
    backend: Vec<String>,
}

impl Options {
    pub fn parse(usage: &'static str) -> batch::Result<Self> {
        let mut args = std::env::args().skip(1);
        let path = args.next().ok_or(usage)?;
        let start = args.next().ok_or(usage)?.parse()?;
        let games = args.next().ok_or(usage)?.parse()?;
        let visits = args.next().ok_or(usage)?.parse()?;
        let workers = args.next().ok_or(usage)?.parse()?;
        if !valid_game_range(start, games) || visits == 0 || workers == 0 {
            return Err(usage.into());
        }
        let mut rest: Vec<_> = args.collect();
        let backend = rest
            .iter()
            .position(|v| matches!(v.as_str(), "--batch-cpu" | "--remote"))
            .map(|i| rest.split_off(i))
            .unwrap_or_default();
        let reuse_tree = if let Some(index) = rest.iter().position(|arg| arg == "--reuse-tree") {
            rest.remove(index);
            true
        } else {
            false
        };
        let mut eval_cache = 0;
        if let Some(index) = rest.iter().position(|arg| arg == "--eval-cache") {
            rest.remove(index);
            eval_cache = rest.get(index).ok_or(usage)?.parse()?;
            rest.remove(index);
            if eval_cache > 1024 {
                return Err("evaluation cache exceeds 1024 entries per game".into());
            }
        }
        if (reuse_tree || eval_cache != 0) && !backend.is_empty() {
            return Err("reuse requires native CPU self-play".into());
        }
        let (file, sampling) = Sampling::parse(rest.into_iter(), visits, usage)?;
        if (sampling.root_noise.is_some() || sampling.extended()) && file.is_none() {
            return Err("root exploration requires a neural model".into());
        }
        if sampling.gumbel.is_some() && reuse_tree {
            return Err("Gumbel needs a fresh root".into());
        }
        if !backend.is_empty() && (workers != 1 || file.is_none()) {
            return Err("batch generation requires a model and one worker".into());
        }
        let model = file.map(std::fs::read).transpose()?;
        Ok(Self {
            path,
            start,
            games,
            visits,
            workers,
            model,
            sampling,
            reuse_tree,
            eval_cache,
            backend,
        })
    }

    pub fn batched(&self) -> bool {
        !self.backend.is_empty()
    }

    pub fn generate_puct<P: TreePosition + Eq + Hash, T: Episode<P>>(
        &self,
        magic: &[u8; 8],
        evaluate: impl Fn(&P, &mut [(P::Action, f32)]) -> f32 + Sync,
        create: impl Fn(u64, u32, Sampling) -> T + Sync,
    ) -> batch::Result<()> {
        let total = Mutex::new(SearchStats::default());
        generate(
            self.path.clone(),
            magic,
            self.start,
            self.games,
            self.workers,
            |id| {
                let mut stats = SearchStats::default();
                let game = create(id, self.visits, self.sampling);
                let bytes = play_puct(
                    game,
                    &evaluate,
                    self.reuse_tree,
                    self.eval_cache,
                    &mut stats,
                );
                total.lock().unwrap().merge(stats);
                bytes
            },
        )?;
        total
            .into_inner()
            .unwrap()
            .report(self.reuse_tree, self.eval_cache);
        Ok(())
    }

    pub fn generate_batches<P: TreePosition, T: Episode<P>>(
        &self,
        magic: &[u8; 8],
        layout: Layout<P>,
        evaluate: impl Fn(&P, &mut [(P::Action, f32)]) -> f32,
        evaluate_batch: impl Fn(&mut [PolicyRow<'_, P>]),
        create: impl Fn(u64, u32, Sampling) -> T,
    ) -> batch::Result<()> {
        let model = self.model.as_ref().ok_or("missing batch teacher")?;
        let mut out = BufWriter::new(File::create_new(&self.path)?);
        out.write_all(magic)?;
        let mut backend = self.backend.iter().cloned();
        let end = self.start + self.games as u64;
        let mut cursor = self.start;
        // Include all retained episode buffers at their maximum encoded size,
        // vector growth and the largest possible pre-conversion history.
        let stride = if self.sampling.extended() { 10 } else { 6 };
        let per_game = if layout.side == 7 {
            401 * (15 + stride * layout.max_actions) + 11
        } else {
            112 * (49 + stride * layout.max_actions)
        };
        let retained = 3 * per_game + 32 * 1024;
        let mut play = |start: u64, n: usize, pool: &mut Scheduler| {
            if start != cursor
                || !(1..=512).contains(&n)
                || n as u64 > end - cursor
                || n * retained > pool.memory
            {
                return Err("invalid or oversized generation window");
            }
            cursor += n as u64;
            Ok((start..cursor)
                .map(|id| create(id, self.visits, self.sampling))
                .collect::<Vec<_>>())
        };
        match backend.next().as_deref() {
            Some("--remote") => {
                wire::serve(model, layout, &evaluate, backend, |frame, pool, channel| {
                    let mut parts = std::str::from_utf8(frame)?.split_whitespace();
                    let start = parts.next().ok_or("missing first game")?.parse()?;
                    let count = parts.next().ok_or("missing game count")?.parse()?;
                    if parts.next().is_some() {
                        return Err("extra game arguments".into());
                    }
                    let mut episodes = play(start, count, pool)?;
                    pool.run(&mut episodes, channel, count * retained)?;
                    for game in episodes {
                        out.write_all(&game.finish())?;
                    }
                    out.flush()?;
                    Ok(frame.to_vec())
                })?;
            }
            Some("--batch-cpu") => {
                let mut pool = Scheduler::parse(&mut backend, layout.max_actions)?;
                if backend.next().is_some() {
                    return Err("invalid batch options".into());
                }
                let limit = pool.roots.min(512).min(pool.memory / retained / 2).max(1);
                for start in (self.start..end).step_by(limit) {
                    let count = limit.min((end - start) as usize);
                    let mut episodes = play(start, count, &mut pool)?;
                    pool.run(&mut episodes, &mut Local(&evaluate_batch), count * retained)?;
                    for game in episodes {
                        out.write_all(&game.finish())?;
                    }
                }
                eprintln!("{}", pool.stats.report());
            }
            _ => return Err("missing generation backend".into()),
        }
        if cursor != end {
            return Err("incomplete generation".into());
        }
        out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::valid_game_range;

    #[test]
    fn game_ids_must_fit_the_training_cache() {
        assert!(valid_game_range(i64::MAX as u64, 1));
        assert!(!valid_game_range(i64::MAX as u64, 2));
        assert!(!valid_game_range(u64::MAX, 1));
        assert!(!valid_game_range(0, 0));
    }
}
