//! A search player for Amazons in Botzone's Simple I/O mode.

mod protocol;
mod settings;

use settings::PlayerConfig;

use crystaply_amazons::{
    Action, Board, Turn,
    neural::{Predictor, load_model},
};
use crystaply_engine::{PolicySession, Puct, Simulations, policy_search};
use std::io;
use std::time::{Duration, Instant};

fn apply_line(board: Board, line: &str, first: bool) -> Result<Board, &'static str> {
    // Only Black's first history entry may stand for an absent opponent.
    if first && line.split_whitespace().eq(["-1"; 6]) {
        return Ok(board);
    }
    board.play(line.parse()?).ok_or("illegal turn in history")
}

fn choose(
    board: Board,
    budget: Duration,
    search: Puct,
    model: &dyn Predictor,
) -> Result<Turn, &'static str> {
    let result = policy_search(board, budget, u32::MAX, search, |b, a| model.evaluate(b, a))
        .ok_or("no legal turn")?;
    Turn::try_from(result.path.as_slice())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let config = PlayerConfig::load()?;
    let reuse = config.reuse_tree();
    let PlayerConfig {
        model: bytes,
        settings,
        keep_running,
    } = config;
    let model = load_model(&bytes)?;
    drop(bytes);
    let mut session = reuse.then(|| {
        PolicySession::new(settings.search, |b: &Board, a: &mut [(Action, f32)]| {
            model.evaluate(b, a)
        })
    });
    protocol::play(
        io::stdin().lock(),
        io::stdout().lock(),
        started,
        keep_running,
        apply_line,
        |board, clock, history: Option<[Turn; 2]>| {
            let budget = settings.budget.saturating_sub(clock.elapsed());
            let Some(session) = &mut session else {
                return choose(board, budget, settings.search, model.as_ref());
            };
            let actions = history.map(|turns| turns.map(Turn::actions));
            let path = actions.as_ref().map_or(&[][..], |a| a.as_flattened());
            let turn = session
                .search(board, path, budget, Simulations::New(u32::MAX))
                .ok_or("no legal turn")?;
            Turn::try_from(turn.result.path.as_slice())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::protocol::MARKER;
    use super::*;
    use crystaply_amazons::Player;
    use crystaply_engine::Game;

    fn position(input: &str) -> Result<Board, Box<dyn std::error::Error>> {
        protocol::read_position(&mut input.as_bytes(), apply_line)
    }

    #[test]
    fn persistent_turns_match_restarts_for_both_colors() {
        for first in ["-1 -1 -1 -1 -1 -1", "2 0 0 0 2 0"] {
            let initial = format!("1\n{first}\n");
            let mut history = format!("{first}\n");
            let mut requests = format!("{initial}\r\n\n");
            let mut expected = String::new();
            let mut board = position(&initial).unwrap();
            let us = board.to_move();
            let mut positions = Vec::new();
            for round in 1..=4 {
                assert_eq!(board.to_move(), us);
                assert_eq!(position(&format!("{round}\n{history}")).unwrap(), board);
                positions.push(board);
                let turn = board.turns().next().unwrap();
                let line = turn.to_string();
                history.push_str(&format!("{line}\n"));
                expected.push_str(&format!("{line}\n{MARKER}\n"));
                board = board.play(turn).unwrap();
                if round < 4 {
                    let opponent = board.turns().next().unwrap();
                    let line = opponent.to_string();
                    history.push_str(&format!("{line}\n"));
                    requests.push_str(&format!("{line}\r\n"));
                    board = board.play(opponent).unwrap();
                }
            }
            let mut output = Vec::new();
            let mut positions = positions.into_iter();
            let old = Instant::now() - Duration::from_secs(1);
            let mut first_request = true;
            protocol::play(
                requests.as_bytes(),
                &mut output,
                old,
                true,
                apply_line,
                |board, started, _| {
                    assert_eq!(positions.next(), Some(board));
                    assert_eq!(started == old, first_request);
                    first_request = false;
                    Ok(board.turns().next().unwrap())
                },
            )
            .unwrap();
            assert_eq!(positions.next(), None);
            assert_eq!(output, expected.as_bytes());
        }
    }

    #[test]
    fn single_request_stops_and_persistent_rejects_invalid_continuations() {
        for bad in ["-1 -1 -1 -1 -1 -1", "1 2", "2 0 2 0 2 0"] {
            let input = format!("1\n-1 -1 -1 -1 -1 -1\n{bad}\n");
            for keep in [false, true] {
                let mut output = Vec::new();
                let result = protocol::play(
                    input.as_bytes(),
                    &mut output,
                    Instant::now(),
                    keep,
                    apply_line,
                    |board, _, _| Ok(board.turns().next().unwrap()),
                );
                assert_eq!(result.is_err(), keep);
                let text = String::from_utf8(output).unwrap();
                assert_eq!(text.lines().count(), if keep { 2 } else { 1 });
                assert_eq!(text.contains(MARKER), keep);
            }
        }
    }

    fn predictor() -> Box<dyn Predictor> {
        let mut bytes = b"CPAZNET1".to_vec();
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.resize(16 + 4 * (73 * 16 + 17 * 60), 0);
        load_model(&bytes).unwrap()
    }

    #[test]
    fn neural_turns_are_legal_even_at_the_deadline() {
        let model = predictor();
        for ms in [0, 10] {
            let turn = choose(
                Board::default(),
                Duration::from_millis(ms),
                Puct::default(),
                model.as_ref(),
            )
            .unwrap();
            assert_eq!(
                Board::default().play(turn).unwrap().to_move(),
                Player::White
            );
        }
        assert!(load_model(&[]).is_err());
    }

    #[test]
    fn replies_can_be_replayed_by_either_player() {
        let model = predictor();
        let reply = |board| choose(board, Duration::ZERO, Puct::default(), model.as_ref()).unwrap();
        let black = reply(position("1\n-1 -1 -1 -1 -1 -1\n").unwrap());
        let board = position(&format!("1\n{black}")).unwrap();
        assert_eq!(board.to_move(), Player::White);
        let white = reply(board);
        let next = position(&format!("2\n-1 -1 -1 -1 -1 -1\n{black}\n{white}")).unwrap();
        assert_eq!(next.to_move(), Player::Black);
    }

    #[test]
    fn rejects_truncated_or_illegal_history() {
        for input in [
            "0",
            "1\n0 2 0",
            "2\n-1 -1 -1 -1 -1 -1",
            "1\n0 2 0 5 0 2",
            "1\n8 0 1 1 2 2",
        ] {
            assert!(position(input).is_err());
        }
    }
}
