//! Helpers shared by game-specific Rust self-play generators.
#[path = "targets.rs"]
pub mod targets;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};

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
                "--sharpen" if sampling.sharpen.is_none() => {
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
        Ok((model, sampling))
    }

    pub fn budget(self, turn: usize, base: u32, rng: &mut u64) -> u32 {
        match self.deepen {
            Some((before, n, factor)) if turn < before && one_in(n, rng) => base * factor,
            _ => base,
        }
    }

    pub fn select<A: Copy>(self, turn: usize, actions: &[(A, u32)], rng: &mut u64) -> A {
        match self.sharpen {
            Some((after, n)) if turn >= after && !one_in(n, rng) => {
                actions.iter().max_by_key(|entry| entry.1).unwrap().0
            }
            _ => choose(actions, rng),
        }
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
    let counter = AtomicUsize::new(0);
    let began = std::time::Instant::now();
    std::thread::scope(|scope| -> std::io::Result<()> {
        let (tx, rx) = mpsc::sync_channel(workers);
        for _ in 0..workers.min(games) {
            let tx = tx.clone();
            let counter = &counter;
            let play = &play;
            scope.spawn(move || {
                loop {
                    let i = counter.fetch_add(1, Ordering::Relaxed);
                    if i >= games {
                        break;
                    }
                    if tx.send(play(start + i as u64)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (i, game) in rx.iter().enumerate() {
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
