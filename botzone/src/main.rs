//! A search player for Amazons in Botzone's Simple I/O mode.

use crystaply_amazons::{Action, Board, Square, Turn, neural::Network};
use crystaply_engine::{Limits, Puct, TreePosition, Uct, policy_search, search, tree_search};
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};

// Bind the storage path and protocol when preparing a submission.
const BOTZONE_DATA: Option<&str> = None;
const BOTZONE_KEEP_RUNNING: bool = false;
const MARKER: &str = ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<";

fn apply_line(board: Board, line: &str, first: bool) -> Result<Board, &'static str> {
    let mut fields = line.split_whitespace();
    let mut coords = [0_i16; 6];
    for coord in &mut coords {
        *coord = fields
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or("expected six coordinates")?;
    }
    if fields.next().is_some() {
        return Err("unexpected extra coordinate");
    }
    if first && coords == [-1; 6] {
        return Ok(board);
    }
    let square = |x, y| Square::new(u8::try_from(x).ok()?, u8::try_from(y).ok()?);
    let [x0, y0, x1, y1, x2, y2] = coords;
    board
        .play(Turn {
            from: square(x0, y0).ok_or("invalid source")?,
            to: square(x1, y1).ok_or("invalid destination")?,
            arrow: square(x2, y2).ok_or("invalid arrow")?,
        })
        .ok_or("illegal turn in history")
}

fn read_position(input: &mut impl BufRead) -> Result<Board, Box<dyn std::error::Error>> {
    let mut line = String::new();
    input.read_line(&mut line)?;
    let history_len = line
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|round| round.checked_mul(2))
        .and_then(|count| count.checked_sub(1))
        .ok_or("invalid round number")?;
    let mut board = Board::default();
    for index in 0..history_len {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Err("incomplete move history".into());
        }
        board = apply_line(board, &line, index == 0)?;
    }
    Ok(board)
}

fn search_parameter(key: &str, fallback: f32) -> Result<f32, &'static str> {
    match std::env::var(key) {
        Err(std::env::VarError::NotPresent) => Ok(fallback),
        Ok(raw) => raw
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or("expected a finite nonnegative PUCT parameter"),
        Err(_) => Err("invalid PUCT parameter"),
    }
}

#[derive(Clone, Copy)]
struct NeuralSettings {
    budget: Duration,
    search: Puct,
    policy: bool,
    value: bool,
}

fn local_settings(budget: Duration) -> Result<NeuralSettings, &'static str> {
    let (policy, value) = match std::env::var("CRYSTAPLY_NN_MODE").as_deref() {
        Ok("policy") => (true, false),
        Ok("value") => (false, true),
        Ok("both") | Err(std::env::VarError::NotPresent) => (true, true),
        _ => return Err("invalid neural search mode"),
    };
    let defaults = Puct::default();
    let search = Puct {
        exploration: search_parameter("CRYSTAPLY_PUCT_EXPLORATION", defaults.exploration)?,
        first_play_reduction: search_parameter(
            "CRYSTAPLY_PUCT_FPU",
            defaults.first_play_reduction,
        )?,
    };
    Ok(NeuralSettings {
        budget,
        search,
        policy,
        value,
    })
}

// CRC-32 detects accidental corruption and mismatched files in shared storage.
fn resource_crc(model: &[u8], settings: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in model.iter().chain(settings) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn stored_settings(model: &[u8], bytes: &[u8]) -> Result<NeuralSettings, &'static str> {
    use std::convert::TryInto;

    let (body, tail) = bytes
        .split_first_chunk::<20>()
        .ok_or("short search config")?;
    if &body[..4] != b"CPS1" || tail != resource_crc(model, body).to_le_bytes() {
        return Err("invalid or mismatched Botzone resources");
    }
    let exploration = f32::from_le_bytes(body[4..8].try_into().unwrap());
    let first_play_reduction = f32::from_le_bytes(body[8..12].try_into().unwrap());
    let millis = u64::from_le_bytes(body[12..20].try_into().unwrap());
    if millis == 0
        || [exploration, first_play_reduction]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err("invalid search settings");
    }
    Ok(NeuralSettings {
        budget: Duration::from_millis(millis),
        search: Puct {
            exploration,
            first_play_reduction,
        },
        policy: true,
        value: true,
    })
}

fn neural<const C: usize>(
    board: Board,
    model: &Network<C>,
    started: Instant,
    settings: NeuralSettings,
) -> Result<Turn, &'static str> {
    let NeuralSettings {
        budget,
        search,
        policy,
        value,
    } = settings;
    let result = policy_search(
        board,
        budget.saturating_sub(started.elapsed()),
        u32::MAX,
        search,
        |position, actions| {
            let output = model.predict(position);
            if policy {
                for (action, logit) in actions {
                    *logit = output.logit(*action);
                }
            }
            if value {
                output.value
            } else {
                position.value()
            }
        },
    )
    .ok_or("no legal turn")?;
    let [Action::Move { from, to }, Action::Shoot { to: arrow }] = result.path[..] else {
        return Err("incomplete turn");
    };
    Ok(Turn { from, to, arrow })
}

fn reply(board: Board, budget: Duration, use_tree: bool) -> Option<Turn> {
    if use_tree {
        let path = tree_search(board, budget, u32::MAX, Uct::default());
        let [Action::Move { from, to }, Action::Shoot { to: arrow }] = path[..] else {
            return None;
        };
        Some(Turn { from, to, arrow })
    } else {
        let limits = Limits {
            time: Some(budget),
            depth: 56,
            nodes: None,
        };
        Some(search(&board, limits)?.best)
    }
}

fn format_turn(turn: Turn) -> String {
    let (x0, y0) = turn.from.xy();
    let (x1, y1) = turn.to.xy();
    let (x2, y2) = turn.arrow.xy();
    format!("{x0} {y0} {x1} {y1} {x2} {y2}")
}

fn play(
    mut input: impl BufRead,
    mut output: impl Write,
    mut started: Instant,
    keep_running: bool,
    mut choose: impl FnMut(Board, Instant) -> Result<Turn, &'static str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut board = read_position(&mut input)?;
    let mut line = String::new();
    loop {
        let turn = choose(board, started)?;
        board = board.play(turn).ok_or("illegal reply")?;
        writeln!(output, "{}", format_turn(turn))?;
        if !keep_running {
            return Ok(output.flush()?);
        }
        writeln!(output, "{MARKER}")?;
        output.flush()?;

        // The first request can end in empty data and globaldata lines.
        loop {
            line.clear();
            if input.read_line(&mut line)? == 0 {
                return Ok(());
            }
            if !line.trim().is_empty() {
                break;
            }
        }
        // Botzone may suspend the process while it waits for the opponent.
        started = Instant::now();
        board = apply_line(board, &line, false)?;
    }
}

fn play_neural<const C: usize>(
    bytes: &[u8],
    started: Instant,
    settings: NeuralSettings,
    keep_running: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = Network::<C>::load(bytes)?;
    play(
        io::stdin().lock(),
        io::stdout().lock(),
        started,
        keep_running,
        |board, clock| neural(board, &model, clock, settings),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let (bytes, settings, keep_running) = if let Some(directory) = BOTZONE_DATA {
        let path = std::path::Path::new(directory);
        let bytes = std::fs::read(path.join("model.bin"))?;
        let settings = stored_settings(&bytes, &std::fs::read(path.join("search.cfg"))?)?;
        (bytes, settings, BOTZONE_KEEP_RUNNING)
    } else {
        let keep_running = std::env::var("CRYSTAPLY_KEEP_RUNNING").as_deref() == Ok("1");
        let budget = std::env::var("CRYSTAPLY_TIME_MS").map_or(Ok(900), |s| s.parse::<u64>())?;
        let use_tree = match std::env::var("CRYSTAPLY_SEARCH").as_deref() {
            Ok("uct") => true,
            Ok("alpha-beta") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("CRYSTAPLY_SEARCH must be alpha-beta or uct".into()),
        };
        let budget = Duration::from_millis(budget);
        let Some(path) = std::env::var_os("CRYSTAPLY_NN_MODEL") else {
            return play(
                io::stdin().lock(),
                io::stdout().lock(),
                started,
                keep_running,
                |board, clock| {
                    reply(board, budget.saturating_sub(clock.elapsed()), use_tree)
                        .ok_or("no legal turn")
                },
            );
        };
        (std::fs::read(path)?, local_settings(budget)?, keep_running)
    };
    match bytes.get(8..12) {
        Some([16, 0, 0, 0]) => play_neural::<16>(&bytes, started, settings, keep_running),
        Some([24, 0, 0, 0]) => play_neural::<24>(&bytes, started, settings, keep_running),
        Some([32, 0, 0, 0]) => play_neural::<32>(&bytes, started, settings, keep_running),
        Some([48, 0, 0, 0]) => play_neural::<48>(&bytes, started, settings, keep_running),
        _ => Err("unsupported model width".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_amazons::Player;
    use crystaply_engine::Game;

    fn position(input: &str) -> Result<Board, Box<dyn std::error::Error>> {
        read_position(&mut input.as_bytes())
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
                let line = format_turn(turn);
                history.push_str(&format!("{line}\n"));
                expected.push_str(&format!("{line}\n{MARKER}\n"));
                board = board.play(turn).unwrap();
                if round < 4 {
                    let opponent = board.turns().next().unwrap();
                    let line = format_turn(opponent);
                    history.push_str(&format!("{line}\n"));
                    requests.push_str(&format!("{line}\r\n"));
                    board = board.play(opponent).unwrap();
                }
            }
            let mut output = Vec::new();
            let mut positions = positions.into_iter();
            let old = Instant::now() - Duration::from_secs(1);
            let mut first_request = true;
            play(
                requests.as_bytes(),
                &mut output,
                old,
                true,
                |board, started| {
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
                let result = play(
                    input.as_bytes(),
                    &mut output,
                    Instant::now(),
                    keep,
                    |board, _| Ok(board.turns().next().unwrap()),
                );
                assert_eq!(result.is_err(), keep);
                let text = String::from_utf8(output).unwrap();
                assert_eq!(text.lines().count(), if keep { 2 } else { 1 });
                assert_eq!(text.contains(MARKER), keep);
            }
        }
    }

    #[test]
    fn storage_requires_a_matching_model_and_valid_config() {
        assert_eq!(resource_crc(b"1234", b"56789"), 0xcbf4_3926);
        let config = |explore: f32, reduction: f32, ms: u64| {
            let mut raw = b"CPS1".to_vec();
            raw.extend(explore.to_le_bytes());
            raw.extend(reduction.to_le_bytes());
            raw.extend(ms.to_le_bytes());
            raw.extend(resource_crc(b"dummy", &raw).to_le_bytes());
            raw
        };
        let bytes = config(3.25, 0.0625, 7);
        let settings = stored_settings(b"dummy", &bytes).unwrap();
        assert_eq!(settings.budget, Duration::from_millis(7));
        assert_eq!(settings.search.exploration, 3.25);
        assert_eq!(settings.search.first_play_reduction, 0.0625);
        assert!(settings.policy && settings.value);
        assert!(stored_settings(b"other", &bytes).is_err());
        for bad in [
            config(f32::NAN, 0., 7),
            config(1., -1., 7),
            config(1., 0., 0),
            bytes[..19].to_vec(),
        ] {
            assert!(stored_settings(b"dummy", &bad).is_err());
        }
    }

    #[test]
    fn neural_turns_are_legal_even_at_the_deadline() {
        let mut bytes = b"CPAZNET1".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.resize(16 + 4 * (73 * 16 + 17 * 60), 0);
        let model = Network::<16>::load(&bytes).unwrap();
        for ms in [0, 10] {
            let turn = neural::<16>(
                Board::default(),
                &model,
                Instant::now(),
                local_settings(Duration::from_millis(ms)).unwrap(),
            )
            .unwrap();
            assert_eq!(
                Board::default().play(turn).unwrap().to_move(),
                Player::White
            );
        }
        assert!(Network::<16>::load(&[]).is_err());
    }

    #[test]
    fn replies_can_be_replayed_by_either_player() {
        for use_tree in [false, true] {
            let opening = "1\n-1 -1 -1 -1 -1 -1\n";
            let black = format_turn(
                reply(
                    position(opening).unwrap(),
                    Duration::from_millis(10),
                    use_tree,
                )
                .unwrap(),
            );
            let board = position(&format!("1\n{black}")).unwrap();
            assert_eq!(board.to_move(), Player::White);
            let white = format_turn(reply(board, Duration::from_millis(10), use_tree).unwrap());
            let next = position(&format!("2\n-1 -1 -1 -1 -1 -1\n{black}\n{white}")).unwrap();
            assert_eq!(next.to_move(), Player::Black);
        }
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
