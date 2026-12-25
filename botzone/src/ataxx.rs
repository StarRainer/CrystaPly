//! Botzone Ataxx player. Load optional model weights once per process.

mod protocol;
mod settings;

use settings::PlayerConfig;

use crystaply_ataxx::{Board, Square, neural::Evaluator};
use crystaply_engine::{Puct, policy_search};
use std::io;
use std::time::{Duration, Instant};

fn apply_line(board: Board, line: &str, first: bool) -> Result<Board, &'static str> {
    if first && line.split_whitespace().eq(["-1"; 4]) {
        return Ok(board);
    }
    let mut fields = line.split_whitespace();
    let mut coord = || fields.next()?.parse::<u8>().ok();
    let mut square = || Square::new(coord()?, coord()?);
    let from = square().ok_or("invalid source")?;
    let to = square().ok_or("invalid destination")?;
    if fields.next().is_some() {
        return Err("expected four coordinates");
    }
    board.play(from, to).ok_or("illegal move in Ataxx history")
}

fn choose(
    board: Board,
    budget: Duration,
    search: Puct,
    evaluator: &Evaluator,
) -> Result<String, &'static str> {
    let result = policy_search(board.clone(), budget, u32::MAX, search, |b, a| {
        evaluator.evaluate(b, a)
    })
    .ok_or("no legal Ataxx move")?;
    let (from, to) = board
        .coordinates(result.path[0])
        .ok_or("invalid search result")?;
    let (x0, y0) = from.xy();
    let (x1, y1) = to.xy();
    Ok(format!("{x0} {y0} {x1} {y1}"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let PlayerConfig {
        model,
        settings,
        keep_running,
    } = PlayerConfig::load()?;
    let evaluator = match model {
        Some(bytes) => Evaluator::load(&bytes)?,
        None => Evaluator::default(),
    };
    protocol::play(
        io::stdin().lock(),
        io::stdout().lock(),
        start,
        keep_running,
        apply_line,
        |board, clock| {
            choose(
                board,
                settings.budget.saturating_sub(clock.elapsed()),
                settings.search,
                &evaluator,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_engine::Game;

    fn run(input: &str, keep: bool) -> Result<String, Box<dyn std::error::Error>> {
        let mut output = Vec::new();
        protocol::play(
            input.as_bytes(),
            &mut output,
            Instant::now(),
            keep,
            apply_line,
            |board, _| {
                choose(
                    board,
                    Duration::ZERO,
                    Puct::default(),
                    &Evaluator::default(),
                )
            },
        )?;
        Ok(String::from_utf8(output)?)
    }

    #[test]
    fn persistent_matches_restarts_for_both_colors() {
        for first in ["-1 -1 -1 -1", "0 0 1 1"] {
            let mut history = format!("{first}\n");
            let mut requests = format!("1\n{history}\r\n\n");
            let mut expected = String::new();
            let mut board = apply_line(Board::default(), first, true).unwrap();
            for round in 1..=6 {
                let input = format!("{round}\n{history}");
                let line = run(&input, false).unwrap();
                assert_eq!(line.lines().count(), 1);
                board = apply_line(board, &line, false).unwrap();
                expected.push_str(&format!("{line}{}\n", protocol::MARKER));
                history.push_str(&line);
                if round < 6 {
                    let reply = choose(
                        board.clone(),
                        Duration::ZERO,
                        Puct::default(),
                        &Evaluator::default(),
                    )
                    .unwrap();
                    board = apply_line(board, &reply, false).unwrap();
                    history.push_str(&format!("{reply}\n"));
                    requests.push_str(&format!("{reply}\r\n"));
                }
            }
            assert_eq!(run(&requests, true).unwrap(), expected);
        }
    }

    #[test]
    fn malformed_and_circular_histories_fail_before_search() {
        for input in [
            "0\n",
            "2\n-1 -1 -1 -1\n",
            "1\n0 0 7 1\n",
            "1\n0 0 1 1 2\n",
            "1\n0 0 0 0\n",
            "1\n6 0 5 1\n",
            "1\n0 0 1\n",
            "3\n0 0 2 0\n6 0 4 0\n2 0 0 0\n4 0 6 0\n0 0 2 0\n",
        ] {
            assert!(run(input, false).is_err());
        }
        let extra = "1\n-1 -1 -1 -1\n-1 -1 -1 -1\n";
        assert!(run(extra, true).is_err());
        assert!(run(extra, false).is_ok());
    }

    #[test]
    fn search_returns_one_legal_complete_turn() {
        let board = Board::default();
        let line = choose(
            board.clone(),
            Duration::from_millis(5),
            Puct::default(),
            &Evaluator::default(),
        )
        .unwrap();
        let next = apply_line(board.clone(), &line, false).unwrap();
        assert_ne!(board.to_move(), next.to_move());
    }
}
