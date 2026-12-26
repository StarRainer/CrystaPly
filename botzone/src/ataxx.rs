//! Botzone Ataxx player. Load optional model weights once per process.

mod protocol;
mod settings;

use settings::PlayerConfig;

use crystaply_ataxx::{Action, Board, Turn, neural::Evaluator};
use crystaply_engine::{PolicySession, Puct, Simulations, policy_search};
use std::io;
use std::time::{Duration, Instant};

fn apply_line(board: Board, line: &str, first: bool) -> Result<Board, &'static str> {
    if first && line.split_whitespace().eq(["-1"; 4]) {
        return Ok(board);
    }
    let Turn { from, to } = line.parse()?;
    board.play(from, to).ok_or("illegal move in Ataxx history")
}

fn choose(
    board: Board,
    budget: Duration,
    search: Puct,
    evaluator: &Evaluator,
) -> Result<Turn, &'static str> {
    let result = policy_search(board.clone(), budget, u32::MAX, search, |b, a| {
        evaluator.evaluate(b, a)
    })
    .ok_or("no legal Ataxx move")?;
    coordinates(&board, result.path[0])
}

fn coordinates(board: &Board, action: Action) -> Result<Turn, &'static str> {
    let (from, to) = board.coordinates(action).ok_or("invalid search result")?;
    Ok(Turn { from, to })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let config = PlayerConfig::load()?;
    let reuse = config.reuse_tree();
    let PlayerConfig {
        model,
        settings,
        keep_running,
    } = config;
    let evaluator = match model {
        Some(bytes) => Evaluator::load(&bytes)?,
        None => Evaluator::default(),
    };
    let mut session = reuse.then(|| {
        PolicySession::new(settings.search, |b: &Board, a: &mut [(Action, f32)]| {
            evaluator.evaluate(b, a)
        })
    });
    protocol::play(
        io::stdin().lock(),
        io::stdout().lock(),
        start,
        keep_running,
        apply_line,
        |board, clock, history: Option<[Turn; 2]>| {
            if let Some(session) = &mut session {
                // apply_line checked the source before collapsing equivalent clones.
                let actions = history.map(|turns| {
                    turns.map(|m| Action::from_squares(m.from, m.to).expect("validated turn"))
                });
                let path = actions.as_ref().map_or(&[][..], |a| a.as_slice());
                let turn = session
                    .search(
                        board.clone(),
                        path,
                        settings.budget.saturating_sub(clock.elapsed()),
                        Simulations::New(u32::MAX),
                    )
                    .ok_or("no legal Ataxx move")?;
                return coordinates(&board, turn.result.path[0]);
            }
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
            |board, _, _| {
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
                    board = apply_line(board, &reply.to_string(), false).unwrap();
                    history.push_str(&format!("{reply}\n"));
                    requests.push_str(&format!("{reply}\r\n"));
                }
            }
            assert_eq!(run(&requests, true).unwrap(), expected);
        }
    }

    #[test]
    fn only_validated_turns_are_passed_to_subtree_matching() {
        let mut rounds = 0;
        protocol::play(
            "1\n-1 -1 -1 -1\n6 0 5 1\n".as_bytes(),
            Vec::new(),
            Instant::now(),
            true,
            apply_line,
            |board, _, history: Option<[Turn; 2]>| {
                rounds += 1;
                if rounds == 1 {
                    assert_eq!(history, None);
                    "0 0 1 0".parse()
                } else {
                    let [own, reply] = history.unwrap();
                    assert_eq!(own.to_string(), "0 0 1 0");
                    assert_eq!(reply.to_string(), "6 0 5 1");
                    let clone = |from| {
                        Action::from_squares(from, "0 0 1 1".parse::<Turn>().unwrap().to).unwrap()
                    };
                    assert_eq!(clone(own.from), clone(own.to));
                    assert!(apply_line(board.clone(), "2 0 1 1", false).is_err());
                    assert_eq!(
                        apply_line(board.clone(), "0 0 1 1", false),
                        apply_line(board, "1 0 1 1", false)
                    );
                    "1 0 1 1".parse()
                }
            },
        )
        .unwrap();
        assert_eq!(rounds, 2);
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
        let next = apply_line(board.clone(), &line.to_string(), false).unwrap();
        assert_ne!(board.to_move(), next.to_move());
    }
}
