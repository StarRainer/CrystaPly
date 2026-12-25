//! Paired, reproducible Amazons matches between local, trusted executables.

mod process;
mod report;

use crystaply_amazons::{Board, Player, Square, Turn};
use crystaply_engine::Game;
use process::{Bot, Fault};
use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

const USAGE: &str = "crystaply-arena BOT_A BOT_B OUTPUT_DIR [--keep-a] [--keep-b] \
[--pairs N] [--start N] [--seed N] [--plies 0..8] [--timeout-ms N]";

struct Options {
    bots: [Bot; 2],
    out: PathBuf,
    start: u64,
    pairs: u64,
    plies: usize,
    seed: u64,
    timeout: Duration,
}

fn parse() -> Result<Options, Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mut bot = || -> Result<Bot, Box<dyn std::error::Error>> {
        Ok(Bot {
            executable: fs::canonicalize(args.next().ok_or(USAGE)?)?,
            keep: false,
        })
    };
    let mut opts = Options {
        bots: [bot()?, bot()?],
        out: args.next().ok_or(USAGE)?.into(),
        start: 0,
        pairs: 1,
        plies: 2,
        seed: 1,
        timeout: Duration::from_secs(1),
    };
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match flag.as_str() {
            "--keep-a" => opts.bots[0].keep = true,
            "--keep-b" => opts.bots[1].keep = true,
            "--start" => opts.start = value()?.parse()?,
            "--pairs" => opts.pairs = value()?.parse()?,
            "--plies" => opts.plies = value()?.parse()?,
            "--seed" => opts.seed = value()?.parse()?,
            "--timeout-ms" => opts.timeout = Duration::from_millis(value()?.parse()?),
            _ => return Err(USAGE.into()),
        }
    }
    if opts.pairs == 0
        || opts.plies > 8
        || opts.timeout.is_zero()
        || opts.start.checked_add(opts.pairs).is_none()
    {
        return Err(USAGE.into());
    }
    Ok(opts)
}

fn decode(line: &str) -> Option<Turn> {
    let mut words = line.split_whitespace();
    let mut square = || Square::new(words.next()?.parse().ok()?, words.next()?.parse().ok()?);
    let turn = Turn {
        from: square()?,
        to: square()?,
        arrow: square()?,
    };
    words.next().is_none().then_some(turn)
}

fn encode(turn: Turn) -> String {
    let (x, y) = turn.from.xy();
    let (u, v) = turn.to.xy();
    let (a, b) = turn.arrow.xy();
    format!("{x} {y} {u} {v} {a} {b}")
}

fn request(history: &[Turn], short: bool) -> String {
    if short {
        return format!("{}\n", encode(*history.last().unwrap()));
    }
    let mut input = format!("{}\n", history.len() / 2 + 1);
    if history.len().is_multiple_of(2) {
        input.push_str("-1 -1 -1 -1 -1 -1\n");
    }
    for &turn in history {
        input.push_str(&encode(turn));
        input.push('\n');
    }
    input
}

// Independent per-pair streams keep the positions unchanged when a run is split.
fn opening(seed: u64, pair: u64, plies: usize) -> (Board, Vec<Turn>) {
    let mut state = pair.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(seed);
    let mut board = Board::default();
    let mut history = Vec::new();
    for _ in 0..plies {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let options: Vec<_> = board.turns().collect();
        if options.is_empty() {
            break;
        }
        let turn = options[(state >> 32) as usize % options.len()];
        board = board.play(turn).unwrap();
        history.push(turn);
    }
    (board, history)
}

fn game(
    opts: &Options,
    pair: u64,
    black: usize,
    log: &mut impl Write,
) -> io::Result<(usize, Option<Fault>)> {
    let (mut board, mut history) = opening(opts.seed, pair, opts.plies);
    writeln!(
        log,
        "pair\t{pair}\tblack\t{black}\tseed\t{}\tlimit_ms\t{}",
        opts.seed,
        opts.timeout.as_millis()
    )?;
    for &turn in &history {
        writeln!(log, "opening\t{}", encode(turn))?;
    }
    let mut sessions = [opts.bots[0].start()?, opts.bots[1].start()?];
    let mut started = [false; 2];
    loop {
        let id = if board.to_move() == Player::Black {
            black
        } else {
            1 - black
        };
        if board.legal_actions().next().is_none() {
            return Ok((1 - id, None));
        }
        let bot = &opts.bots[id];
        let input = request(&history, started[id] && bot.keep);
        started[id] = true;
        let (line, elapsed) = match sessions[id].ask(bot, &input, opts.timeout)? {
            Ok(reply) => reply,
            Err(fault) => return Ok((1 - id, Some(fault))),
        };
        let Some(turn) = decode(&line) else {
            return Ok((1 - id, Some(Fault::Protocol)));
        };
        let Some(next) = board.play(turn) else {
            return Ok((1 - id, Some(Fault::Illegal)));
        };
        writeln!(log, "move\t{id}\t{}\t{}", elapsed.as_micros(), encode(turn))?;
        history.push(turn);
        board = next;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if env::args().nth(1).as_deref() == Some("--report") {
        let dir = PathBuf::from(env::args().nth(2).ok_or(USAGE)?);
        return report::report(&dir);
    }
    if env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}\ncrystaply-arena --report OUTPUT_DIR");
        return Ok(());
    }
    let opts = parse()?;
    fs::create_dir_all(&opts.out)?;
    let mut wins = [0u64; 2];
    let mut faults = [0u64; 2];
    for pair in opts.start..opts.start + opts.pairs {
        for black in [0, 1] {
            let mut file = File::create_new(opts.out.join(format!("{pair}-{black}.tsv")))?;
            let (winner, fault) = game(&opts, pair, black, &mut file)?;
            wins[winner] += 1;
            if fault.is_some() {
                faults[1 - winner] += 1;
            }
            let reason = fault.map_or_else(|| "Terminal".to_owned(), |f| format!("{f:?}"));
            writeln!(file, "result\t{winner}\t{reason}")?;
            println!("pair={pair} black={black} winner={winner} reason={reason}");
        }
    }
    println!(
        "A={} B={} score={:.2}% faults_A={} faults_B={}",
        wins[0],
        wins[1],
        wins[0] as f64 * 100.0 / (wins[0] + wins[1]) as f64,
        faults[0],
        faults[1]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_framing_and_strict_parsing() {
        assert_eq!(request(&[], false), "1\n-1 -1 -1 -1 -1 -1\n");
        let (board, h) = opening(17, 4, 2);
        let (again, same) = opening(17, 4, 2);
        assert_eq!((board, &h), (again, &same));
        assert_eq!(request(&h, false).lines().count(), 4);
        assert_eq!(request(&h[..1], false), format!("1\n{}\n", encode(h[0])));
        assert_eq!(decode(&request(&h, true)), Some(h[1]));
        assert!(decode("1 2 3 4 5 8").is_none());
        assert!(decode("1 2 3 4 5 6 7").is_none());
        assert!(decode("0 0").is_none());
    }
}
