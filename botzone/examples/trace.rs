//! Replay actual full turns, independently of the player's recommendations.
//! Read one move per line, with blank lines between games. Both seats search.
use crystaply_amazons as az;
use crystaply_ataxx as ax;
use crystaply_engine::{PolicySession, Puct, Simulations, TreePosition, policy_search};
use std::io::{self, BufRead};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Run {
    reuse: bool,
    budget: Duration,
    visits: Simulations,
    verify: bool,
}

fn replay<P, E>(
    run: Run,
    eval: E,
    decode: impl Fn(&P, &str) -> Result<(P, Vec<P::Action>)>,
    action_id: impl Fn(P::Action) -> usize,
) -> Result<()>
where
    P: TreePosition + Eq + Default,
    E: Fn(&P, &mut [(P::Action, f32)]) -> f32,
{
    let cfg = Puct::default();
    let fresh = || PolicySession::new(cfg, &eval);
    let mut sessions = [fresh(), fresh()];
    let mut board = P::default();
    let mut game = 0;
    let mut ply = 0;
    let mut recent = [Vec::new(), Vec::new()];
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            if ply > 0 {
                game += 1;
                board = P::default();
                sessions = [fresh(), fresh()];
                recent = [Vec::new(), Vec::new()];
                ply = 0;
            }
            continue;
        }
        let seat = ply % 2;
        let start = Instant::now();
        let (result, reason, inherited, simulations, evaluations, migration, bytes) = if run.reuse {
            let step = sessions[seat]
                .search(board.clone(), &recent[seat], run.budget, run.visits)
                .ok_or("move after termination")?;
            (
                step.result,
                Some(step.reuse),
                step.inherited,
                step.simulations,
                step.evaluations,
                step.migration.as_nanos(),
                Some(step.tree_bytes),
            )
        } else {
            let mut calls = 0;
            let n = match run.visits {
                Simulations::New(n) | Simulations::Total(n) => n,
            };
            let result = policy_search(board.clone(), run.budget, n, cfg, |p, a| {
                calls += 1;
                eval(p, a)
            })
            .ok_or("move after termination")?;
            let simulations = result.root.actions.iter().map(|r| r.1).sum();
            (result, None, 0, simulations, calls, 0, None)
        };
        let elapsed = start.elapsed().as_nanos();
        let reason = reason.map_or_else(|| String::from("Cold"), |r| format!("{r:?}"));
        let overshoot =
            matches!(run.visits, Simulations::Total(n) if inherited.saturating_sub(1)>n);
        let mut proposed = board.clone();
        for &a in &result.path {
            if proposed.to_move() != board.to_move() {
                return Err("recommendation extends beyond a turn".into());
            }
            proposed = proposed.after(a).ok_or("illegal recommendation")?;
        }
        if proposed.to_move() == board.to_move() {
            return Err("incomplete recommendation".into());
        }
        if run.verify {
            let net = inherited.saturating_sub(1);
            let expected = match run.visits {
                Simulations::New(n) => net.checked_add(n).ok_or("counter overflow")?,
                Simulations::Total(n) => net.max(n),
            };
            let cold = policy_search(board.clone(), Duration::MAX, expected, cfg, &eval).unwrap();
            if result.capacity_limited
                || cold.capacity_limited
                || result.path != cold.path
                || result.root.actions != cold.root.actions
                || result.root.value.to_bits() != cold.root.value.to_bits()
                || result.solved != cold.solved
                || result.proven_draw != cold.proven_draw
            {
                return Err(format!("cold reference failed at game {game} turn {ply}").into());
            }
        }
        let recommendation: Vec<_> = result.path.into_iter().map(&action_id).collect();
        let solved = result.solved != 0 || result.proven_draw;
        let (next, actions) = decode(&board, &line)?;
        let checked = actions.iter().try_fold(board.clone(), |b, &a| b.after(a));
        if checked.as_ref() != Some(&next) || next.to_move() == board.to_move() {
            return Err("position disagrees with scripted path".into());
        }
        let actual: Vec<_> = actions.iter().copied().map(&action_id).collect();
        recent[seat].clear();
        for path in &mut recent {
            path.extend_from_slice(&actions);
        }
        if ply == 0 {
            recent[1].clear();
        }
        let memory = bytes.map_or_else(|| String::from("null"), |n| n.to_string());
        println!(
            r#"{{"game":{game},"ply":{ply},"reason":"{reason}","inherited":{inherited},"simulations":{simulations},"evaluations":{evaluations},"migration_ns":{migration},"elapsed_ns":{elapsed},"tree_bytes":{memory},"solved":{solved},"overshoot":{overshoot},"full":{},"recommendation":{recommendation:?},"actual":{actual:?}}}"#,
            result.capacity_limited
        );
        board = next;
        ply += 1;
    }
    if game == 0 && ply == 0 {
        return Err("empty trajectory".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let usage = "trace GAME MODEL cold|reuse new|total|ms N [--verify]";
    let mut args = std::env::args().skip(1);
    let game = args.next().ok_or(usage)?;
    let bytes = std::fs::read(args.next().ok_or(usage)?)?;
    let reuse = match args.next().as_deref() {
        Some("cold") => false,
        Some("reuse") => true,
        _ => return Err(usage.into()),
    };
    let mode = args.next().ok_or(usage)?;
    let n: u32 = args.next().ok_or(usage)?.parse()?;
    let verify = match args.next().as_deref() {
        None => false,
        Some("--verify") if mode != "ms" => true,
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let (budget, visits) = match mode.as_str() {
        "new" => (Duration::MAX, Simulations::New(n)),
        "total" => (Duration::MAX, Simulations::Total(n)),
        "ms" => (Duration::from_millis(n.into()), Simulations::New(u32::MAX)),
        _ => return Err(usage.into()),
    };
    let run = Run {
        reuse,
        budget,
        visits,
        verify,
    };
    match game.as_str() {
        "amazons" => {
            let model = az::neural::load_model(&bytes)?;
            replay(
                run,
                |b, a| model.evaluate(b, a),
                |b, line| {
                    let turn: az::Turn = line.parse()?;
                    Ok((
                        b.play(turn).ok_or("illegal Amazons turn")?,
                        turn.actions().to_vec(),
                    ))
                },
                az::Action::policy_index,
            )
        }
        "ataxx" => {
            let model = ax::neural::Evaluator::load(&bytes)?;
            replay(
                run,
                |b, a| model.evaluate(b, a),
                |b, line| {
                    let ax::Turn { from, to } = line.parse()?;
                    let next = b.play(from, to).ok_or("illegal Ataxx turn")?;
                    Ok((next, vec![ax::Action::from_squares(from, to).unwrap()]))
                },
                ax::Action::policy_index,
            )
        }
        _ => Err(usage.into()),
    }
}
