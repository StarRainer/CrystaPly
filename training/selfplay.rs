//! Helpers shared by game-specific Rust self-play generators.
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
