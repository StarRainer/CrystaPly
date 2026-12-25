//! A search player for Amazons in Botzone's single-request Simple I/O mode.

use crystaply_amazons::{Action, Board, Square, Turn, neural::Network};
use crystaply_engine::{Game, Limits, Puct, TreePosition, Uct, policy_search, search, tree_search};
use std::io;
use std::time::{Duration, Instant};

// The offline packager sets only this directory for storage-backed submissions.
const BOTZONE_DATA: Option<&str> = None;

fn position(input: &str) -> Result<Board, &'static str> {
    let mut lines = input.lines();
    let history_len = lines
        .next()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .and_then(|round| round.checked_mul(2))
        .and_then(|count| count.checked_sub(1))
        .ok_or("invalid round number")?;
    let mut board = Board::default();
    for index in 0..history_len {
        let mut fields = lines
            .next()
            .ok_or("incomplete move history")?
            .split_whitespace();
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
        if index == 0 && coords == [-1; 6] {
            continue;
        }
        let square = |x, y| Square::new(u8::try_from(x).ok()?, u8::try_from(y).ok()?);
        let [x0, y0, x1, y1, x2, y2] = coords;
        let from = square(x0, y0).ok_or("invalid source")?;
        let to = square(x1, y1).ok_or("invalid destination")?;
        let arrow = square(x2, y2).ok_or("invalid arrow")?;
        board = board
            .after(Action::Move { from, to })
            .and_then(|moved| moved.after(Action::Shoot { to: arrow }))
            .ok_or("illegal turn in history")?;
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
    bytes: &[u8],
    started: Instant,
    settings: NeuralSettings,
) -> Result<String, &'static str> {
    let model = Network::<C>::load(bytes)?;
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
    Ok(format_turn(Turn { from, to, arrow }))
}

fn reply(board: Board, budget: Duration, use_tree: bool) -> Option<String> {
    let turn = if use_tree {
        let path = tree_search(board, budget, u32::MAX, Uct::default());
        let [Action::Move { from, to }, Action::Shoot { to: arrow }] = path[..] else {
            return None;
        };
        Turn { from, to, arrow }
    } else {
        let limits = Limits {
            time: Some(budget),
            depth: 56,
            nodes: None,
        };
        search(&board, limits)?.best
    };
    Some(format_turn(turn))
}

fn format_turn(turn: Turn) -> String {
    let (x0, y0) = turn.from.xy();
    let (x1, y1) = turn.to.xy();
    let (x2, y2) = turn.arrow.xy();
    format!("{x0} {y0} {x1} {y1} {x2} {y2}")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let input = io::read_to_string(io::stdin())?;
    let board = position(&input)?;
    let response = if let Some(directory) = BOTZONE_DATA {
        let path = std::path::Path::new(directory);
        let bytes = std::fs::read(path.join("model.bin"))?;
        let settings = stored_settings(&bytes, &std::fs::read(path.join("search.cfg"))?)?;
        neural_reply(board, &bytes, started, settings)?
    } else {
        local_reply(board, started)?
    };
    println!("{response}");
    Ok(())
}

fn neural_reply(
    board: Board,
    bytes: &[u8],
    started: Instant,
    settings: NeuralSettings,
) -> Result<String, &'static str> {
    match bytes.get(8..12) {
        Some([16, 0, 0, 0]) => neural::<16>(board, bytes, started, settings),
        Some([24, 0, 0, 0]) => neural::<24>(board, bytes, started, settings),
        Some([32, 0, 0, 0]) => neural::<32>(board, bytes, started, settings),
        Some([48, 0, 0, 0]) => neural::<48>(board, bytes, started, settings),
        _ => Err("unsupported model width"),
    }
}

fn local_reply(board: Board, started: Instant) -> Result<String, Box<dyn std::error::Error>> {
    let budget = std::env::var("CRYSTAPLY_TIME_MS").map_or(Ok(900), |s| s.parse::<u64>())?;
    let use_tree = match std::env::var("CRYSTAPLY_SEARCH").as_deref() {
        Ok("uct") => true,
        Ok("alpha-beta") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("CRYSTAPLY_SEARCH must be alpha-beta or uct".into()),
    };
    let budget = Duration::from_millis(budget);
    let response = if let Some(path) = std::env::var_os("CRYSTAPLY_NN_MODEL") {
        let bytes = std::fs::read(path)?;
        neural_reply(board, &bytes, started, local_settings(budget)?)?
    } else {
        reply(board, budget.saturating_sub(started.elapsed()), use_tree).ok_or("no legal turn")?
    };
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystaply_amazons::Player;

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
        for ms in [0, 10] {
            let turn = neural::<16>(
                Board::default(),
                &bytes,
                Instant::now(),
                local_settings(Duration::from_millis(ms)).unwrap(),
            )
            .unwrap();
            assert_eq!(
                position(&format!("1\n{turn}")).unwrap().to_move(),
                Player::White
            );
        }
        assert!(
            neural::<16>(
                Board::default(),
                &[],
                Instant::now(),
                local_settings(Duration::ZERO).unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn replies_can_be_replayed_by_either_player() {
        for use_tree in [false, true] {
            let opening = "1\n-1 -1 -1 -1 -1 -1\n";
            let black = reply(
                position(opening).unwrap(),
                Duration::from_millis(10),
                use_tree,
            )
            .unwrap();
            let board = position(&format!("1\n{black}")).unwrap();
            assert_eq!(board.to_move(), Player::White);
            let white = reply(board, Duration::from_millis(10), use_tree).unwrap();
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
