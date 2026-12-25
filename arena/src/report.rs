use crate::{decode, opening};
use crystaply_amazons::Board;
use crystaply_engine::Game;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Record {
    seed: u64,
    pair: u64,
    plies: usize,
    black: usize,
    winner: usize,
    limit: u64,
    reason: String,
}

fn replay(data: &str) -> Result<Record> {
    let mut lines = data.lines();
    let header: Vec<_> = lines.next().ok_or("empty game")?.split('\t').collect();
    let [
        "pair",
        pair,
        "black",
        black,
        "seed",
        seed,
        "limit_ms",
        limit,
    ] = header[..]
    else {
        return Err("bad header".into());
    };
    let (seed, pair, black, limit) = (
        seed.parse()?,
        pair.parse()?,
        black.parse::<usize>()?,
        limit.parse::<u64>()?,
    );
    if black > 1 {
        return Err("invalid color".into());
    }
    let mut board = Board::default();
    let mut player = black;
    let mut prefix = Vec::new();
    let mut playing = false;
    while let Some(line) = lines.next() {
        let fields: Vec<_> = line.split('\t').collect();
        let turn = match fields[..] {
            ["opening", text] if !playing && prefix.len() < 8 => {
                let t = decode(text).ok_or("invalid opening")?;
                prefix.push(t);
                t
            }
            ["move", id, elapsed, text] if id.parse::<usize>()? == player => {
                playing = true;
                if elapsed.parse::<u128>()? > u128::from(limit) * 1000 {
                    return Err("late move accepted".into());
                }
                decode(text).ok_or("invalid turn")?
            }
            ["result", id, reason] => {
                let winner = id.parse::<usize>()?;
                let terminal = board.legal_actions().next().is_none();
                if lines.next().is_some()
                    || winner != 1 - player
                    || terminal != (reason == "Terminal")
                    || !matches!(reason, "Terminal" | "Timeout" | "Illegal" | "Protocol")
                {
                    return Err("inconsistent result".into());
                }
                if opening(seed, pair, prefix.len()).1 != prefix {
                    return Err("opening mismatch".into());
                }
                return Ok(Record {
                    seed,
                    pair,
                    black,
                    winner,
                    plies: prefix.len(),
                    limit,
                    reason: reason.into(),
                });
            }
            _ => return Err("invalid replay row".into()),
        };
        board = board.play(turn).ok_or("illegal turn")?;
        player = 1 - player;
    }
    Err("missing result".into())
}

// Resample entire opening pairs. Two games from one opening are dependent.
fn interval(scores: &[u32]) -> (f64, f64) {
    let mut samples = Vec::with_capacity(10000);
    let mut state = 1u64;
    for _ in 0..10000 {
        let mut wins = 0u64;
        for _ in scores {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            wins += u64::from(scores[(state >> 32) as usize % scores.len()]);
        }
        samples.push(wins);
    }
    samples.sort_unstable();
    let scale = 50.0 / scores.len() as f64;
    (samples[249] as f64 * scale, samples[9749] as f64 * scale)
}

pub fn report(dir: &Path) -> Result<()> {
    let mut games = BTreeMap::new();
    let mut setup = None;
    let mut faults = [0; 2];
    let mut wins = [0; 2];
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|s| s != "tsv") {
            continue;
        }
        let r =
            replay(&fs::read_to_string(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
        let settings = (r.seed, r.plies, r.limit);
        if *setup.get_or_insert(settings) != settings {
            return Err("mixed setups".into());
        }
        if r.reason != "Terminal" {
            faults[1 - r.winner] += 1;
            println!("pair={} loser={} reason={}", r.pair, 1 - r.winner, r.reason);
        }
        let pair = games.entry(r.pair).or_insert([None; 2]);
        if pair[r.black].replace(r.winner).is_some() {
            return Err("duplicate game".into());
        }
        wins[r.winner] += 1;
    }
    if games.is_empty() {
        return Err("no games".into());
    }
    let mut scores = Vec::new();
    for pair in games.values() {
        let [Some(a), Some(b)] = *pair else {
            return Err("unpaired game".into());
        };
        scores.push((a == 0) as u32 + (b == 0) as u32);
    }
    println!(
        "pairs={} A={} B={} faults_A={} faults_B={} score={:.2}%",
        scores.len(),
        wins[0],
        wins[1],
        faults[0],
        faults[1],
        wins[0] as f64 * 50.0 / scores.len() as f64
    );
    if scores.len() >= 2 && !scores.iter().all(|&x| x == scores[0]) {
        let (lo, hi) = interval(&scores);
        println!("paired bootstrap 95% interval [{lo:.2}%, {hi:.2}%]");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faults_and_truncated_games() {
        let h = "pair\t3\tblack\t0\tseed\t4\tlimit_ms\t50\n";
        for reason in ["Timeout", "Illegal", "Protocol"] {
            assert!(replay(&format!("{h}result\t1\t{reason}")).is_ok());
        }
        for row in [
            "",
            "result\t0\tTimeout",
            "result\t1\tTerminal",
            "move\t1\t1\t2 0 0 0 1 0",
            "move\t0\t51000\t2 0 0 0 1 0\nresult\t0\tIllegal",
        ] {
            assert!(replay(&format!("{h}{row}")).is_err());
        }
    }

    #[test]
    fn resampling_keeps_sides_together() {
        assert_eq!(interval(&[1, 1, 1, 1]), (50.0, 50.0));
        assert_eq!(interval(&[0, 2]), (0.0, 100.0));
    }
}
