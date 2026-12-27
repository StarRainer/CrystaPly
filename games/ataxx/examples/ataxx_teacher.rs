//! Paired offline Rust searches with optional external teacher inference.
use crystaply_ataxx::{Action, Board, Player, Turn, neural::Evaluator};
use crystaply_engine::{Game, Puct, policy_search};
use std::fmt::Write;
use std::fs::File;
use std::io::{self, BufRead, Write as _};
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "../../../training/batch.rs"]
mod batch;
#[allow(dead_code)]
#[path = "../../../training/targets.rs"]
mod targets;
use batch::{Result, Task, wire::Layout};
use targets::SearchTarget;
#[path = "support/layout.rs"]
mod layout;
#[path = "support/record.rs"]
mod record;

#[derive(Clone, Copy)]
struct Match<'a> {
    native: &'a Evaluator,
    visits: u32,
    limit: Option<Duration>,
    capture: bool,
}

struct GameLog<'a> {
    setup: Match<'a>,
    board: Board,
    teacher: Player,
    calls: u32,
    moves: String,
    evidence: Vec<u8>,
    fault: Option<(&'static str, i8)>,
}

impl GameLog<'_> {
    fn native_turn(&mut self, model: &Evaluator) {
        let started = Instant::now();
        let mut calls = 0;
        let result = policy_search(
            self.board.clone(),
            self.setup.limit.unwrap_or(Duration::MAX),
            self.setup.visits,
            Puct::default(),
            |b, actions| {
                calls += 1;
                model.evaluate(b, actions)
            },
        )
        .expect("nonterminal native turn");
        self.record(
            SearchTarget::from_policy(result, self.setup.visits),
            started.elapsed(),
            calls,
        );
    }

    fn record(&mut self, target: SearchTarget<Action>, elapsed: Duration, calls: u32) {
        // Both callers have stopped the turn clock. Keep each tree's evidence
        // with its own game, even when external replies arrive interleaved.
        if self.setup.capture {
            record::searched(&mut self.evidence, target.best_action, &target);
        }
        let native = self.teacher != self.board.to_move();
        let score = if native { 1 } else { -1 };
        let visits: u32 = target.root.actions.iter().map(|p| p.1).sum();
        let coordinates = self.board.coordinates(target.best_action);
        write!(self.moves, ";{} ", u8::from(native)).unwrap();
        if let Some((from, to)) = coordinates {
            write!(self.moves, "{}", Turn { from, to }).unwrap();
        } else {
            // Preserve the attempted turn in the log even if a faulty search
            // returned a clone with no legal origin.
            self.moves.push_str("-1 -1 -1 -1");
        }
        write!(
            self.moves,
            " {} {visits} {calls} {}",
            elapsed.as_micros(),
            u8::from(target.capacity_limited),
        )
        .unwrap();
        // Batched searches share queue time. Only isolated games use a wall clock.
        if self.setup.limit.is_some() && elapsed >= Duration::from_secs(1) {
            self.fault = Some(("timeout", score));
        } else if let Some(next) = coordinates.and_then(|(from, to)| self.board.play(from, to)) {
            self.board = next;
        } else {
            self.fault = Some(("illegal", score));
        }
    }

    fn result(&self) -> Result<(&'static str, i8)> {
        if let Some(fault) = self.fault {
            return Ok(fault);
        }
        let value = self.board.outcome().ok_or("incomplete game")? as i8;
        Ok((
            "normal",
            if self.board.to_move() == self.teacher {
                value
            } else {
                -value
            },
        ))
    }
}

impl Task<Board> for GameLog<'_> {
    type Played = ();

    fn next(&mut self) -> Option<(Board, u32)> {
        while self.fault.is_none() && self.board.outcome().is_none() {
            if self.board.to_move() == self.teacher {
                return Some((self.board.clone(), self.setup.visits));
            }
            self.native_turn(self.setup.native);
        }
        None
    }

    fn time_limit(&self) -> Option<Duration> {
        self.setup.limit
    }

    fn evaluated(&mut self) {
        self.calls += 1;
    }

    fn accept(&mut self, target: SearchTarget<Action>, elapsed: Duration) {
        let calls = std::mem::take(&mut self.calls);
        self.record(target, elapsed, calls);
    }
}

fn opening(moves: &str) -> Result<Board> {
    let mut board = Board::default();
    if moves != "-" {
        for text in moves.split(',') {
            let turn: Turn = text.parse()?;
            board = board
                .play(turn.from, turn.to)
                .ok_or("invalid opening move")?;
        }
    }
    if board.outcome().is_some() {
        return Err("terminal opening".into());
    }
    Ok(board)
}

fn pair<'a>(text: &str, setup: Match<'a>) -> Result<[GameLog<'a>; 2]> {
    let board = opening(text)?;
    Ok([Player::Black, Player::White].map(|teacher| GameLog {
        setup,
        board: board.clone(),
        teacher,
        calls: 0,
        moves: String::new(),
        evidence: Vec::new(),
        fault: None,
    }))
}

fn report(
    out: &mut String,
    first: usize,
    games: &[GameLog<'_>],
    capture: &mut Option<File>,
) -> Result<()> {
    for (index, game) in games.iter().enumerate() {
        let (reason, score) = game.result()?;
        // Emit only completed games, in the order of the public match log.
        // The parent verifies and binds the opening, result and model IDs.
        if game.fault.is_none()
            && let Some(file) = capture
        {
            let number = (2 * first + index) as u64;
            file.write_all(&number.to_le_bytes())?;
            file.write_all(&u32::try_from(game.evidence.len())?.to_le_bytes())?;
            file.write_all(&game.evidence)?;
        }
        writeln!(
            out,
            "{} {} {score} {reason}{}",
            first + index / 2,
            index % 2,
            game.moves
        )?;
    }
    Ok(())
}

fn native_matches(setup: Match<'_>, teacher: &Evaluator, mut capture: Option<File>) -> Result<()> {
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let mut games = pair(&line?, setup)?;
        for game in &mut games {
            while game.fault.is_none() && game.board.outcome().is_none() {
                game.native_turn(if game.board.to_move() == game.teacher {
                    teacher
                } else {
                    setup.native
                });
            }
        }
        let mut out = String::new();
        report(&mut out, index, &games, &mut capture)?;
        print!("{out}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let candidate = std::fs::read(args.next().ok_or("missing teacher")?)?;
    let native = std::fs::read(args.next().ok_or("missing native model")?)?;
    let model = Evaluator::load(&native)?;
    let visits: u32 = args.next().ok_or("missing visits")?.parse()?;
    let millis: u64 = args.next().ok_or("missing time")?.parse()?;
    if (visits == 0) == (millis == 0) || millis >= 1000 {
        return Err("choose one visit or time budget below the hard deadline".into());
    }
    let mode = args.next();
    let mut capture = None;
    let mode = if mode.as_deref() == Some("--record-targets") {
        let path = args.next().ok_or("missing target path")?;
        capture = Some(File::create_new(path)?);
        args.next()
    } else {
        mode
    };
    let setup = Match {
        capture: capture.is_some(),
        native: &model,
        visits: if millis == 0 { visits } else { u32::MAX },
        limit: (millis != 0).then(|| Duration::from_millis(millis)),
    };
    match mode.as_deref() {
        Some("--native") if args.next().is_none() => {
            return native_matches(setup, &Evaluator::load(&candidate)?, capture);
        }
        Some("--remote") => {}
        _ => return Err("invalid teacher backend".into()),
    }
    let mut binding = (native.len() as u64).to_le_bytes().to_vec();
    binding.extend_from_slice(&native);
    binding.extend_from_slice(&candidate);
    let mut first = 0;
    let layout = layout::layout(&native);
    // Board history and move log, plus vector growth for captured evidence.
    let per_game = 64 * 1024
        + if setup.capture {
            2 * record::max_moves_bytes(layout.max_actions, 6)
        } else {
            0
        };
    batch::wire::serve(
        &binding,
        layout,
        &|b, actions| model.evaluate(b, actions),
        args,
        |data, pool, channel| {
            let mut games = Vec::new();
            for text in std::str::from_utf8(data)?.lines() {
                if games.len() >= 32 {
                    return Err("too many opening pairs".into());
                }
                games.extend(pair(text, setup)?);
            }
            let retained = games.len() * per_game;
            pool.run(&mut games, channel, retained)?;
            let mut out = String::new();
            report(&mut out, first, &games, &mut capture)?;
            first += games.len() / 2;
            Ok(out.into_bytes())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn illegal_recommendation_loses_for_the_moving_side() {
        let mut weights = b"CPAXNET1".to_vec();
        weights.extend_from_slice(&16u32.to_le_bytes());
        weights.resize(16 + 4 * (73 * 16 + 17 * 18), 0);
        let setup = Match {
            native: &Evaluator::load(&weights).unwrap(),
            visits: 1,
            limit: None,
            capture: true,
        };
        let mut games = pair("-", setup).unwrap();
        let invalid = Action::from_policy(0).unwrap();
        for (index, game) in games.iter_mut().enumerate() {
            let target = SearchTarget {
                root: crystaply_engine::Visits {
                    actions: vec![(invalid, 1)],
                    value: 0.,
                },
                best_action: invalid,
                proof: None,
                policy: None,
                budget: 1,
                capacity_limited: false,
            };
            game.record(target, Duration::ZERO, 1);
            assert_eq!(
                game.result().unwrap(),
                ("illegal", if index == 0 { -1 } else { 1 })
            );
            assert!(game.moves.contains("-1 -1 -1 -1"));
            assert!(game.next().is_none());
        }
    }

    #[test]
    fn replays_complete_opening_history() {
        assert_eq!(opening("-").unwrap(), Board::default());
        assert_eq!(opening("0 0 1 0,0 6 1 6").unwrap().ply(), 2);
        assert!(opening("0 0 2 0,6 0 4 0,2 0 0 0,4 0 6 0,0 0 2 0").is_err());
        assert!(opening("0 0 2 0,0 6 2 4,2 0 4 0,2 4 4 2,4 0 5 1").is_err());
    }
}
