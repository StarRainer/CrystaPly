use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

const MARKER: &str = ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<";
const LIMIT: usize = 8192;

struct Worker {
    child: Child,
    replies: Receiver<io::Result<String>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn response(reader: &mut impl BufRead, keep: bool) -> io::Result<String> {
    let mut first = String::new();
    let mut left = LIMIT;
    loop {
        let mut line = String::new();
        let n = reader.by_ref().take(left as u64).read_line(&mut line)?;
        if n == left || !line.ends_with('\n') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing, truncated or oversized reply",
            ));
        }
        left -= n;
        if first.is_empty() {
            first = line;
            if !keep {
                return Ok(first);
            }
        } else if line.trim() == MARKER {
            return Ok(first);
        }
    }
}

pub struct Bot {
    pub executable: PathBuf,
    pub keep: bool,
}

impl Bot {
    fn spawn(&self) -> io::Result<Worker> {
        let mut child = Command::new(&self.executable)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let (tx, replies) = mpsc::sync_channel(1);
        let keep = self.keep;
        thread::spawn(move || {
            loop {
                let message = response(&mut output, keep);
                let done = message.is_err() || !keep;
                if tx.send(message).is_err() || done {
                    break;
                }
            }
        });
        Ok(Worker { child, replies })
    }

    pub fn session(&self) -> Session<'_> {
        Session {
            bot: self,
            active: None,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Fault {
    Timeout,
    Protocol,
    Illegal,
}

pub struct Session<'a> {
    bot: &'a Bot,
    active: Option<Worker>,
}

impl Session<'_> {
    pub fn is_running(&self) -> bool {
        self.active.is_some()
    }

    pub fn ask(
        &mut self,
        request: &str,
        limit: Duration,
    ) -> io::Result<Result<(String, Duration), Fault>> {
        // A bot may start its own clock at process entry. Spawn it only on its turn.
        let mut single = None;
        let slot = if self.bot.keep {
            &mut self.active
        } else {
            &mut single
        };
        let worker = match slot {
            Some(running) => running,
            None => slot.insert(self.bot.spawn()?),
        };
        let started = Instant::now();
        let input = worker.child.stdin.as_mut().unwrap();
        if input.write_all(request.as_bytes()).is_err() {
            return Ok(Err(Fault::Protocol));
        }
        if !self.bot.keep {
            drop(worker.child.stdin.take());
        }
        let result = worker
            .replies
            .recv_timeout(limit.saturating_sub(started.elapsed()));
        let elapsed = started.elapsed();
        Ok(match result {
            Err(RecvTimeoutError::Timeout) => Err(Fault::Timeout),
            Ok(Ok(_)) if elapsed > limit => Err(Fault::Timeout),
            Ok(Ok(line)) => Ok((line, elapsed)),
            _ => Err(Fault::Protocol),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_waits_for_its_first_request_before_launching() {
        for keep in [true, false] {
            let bot = Bot {
                executable: PathBuf::from("missing-player/no-such-bot"),
                keep,
            };
            let mut session = bot.session();
            assert!(!session.is_running());
            assert!(session.ask("1\n", Duration::from_secs(1)).is_err());
            assert!(!session.is_running());
        }
    }

    #[test]
    fn eof_cannot_complete_a_turn_or_marker() {
        assert!(response(&mut &b"2 0 0 0 2 0"[..], false).is_err());
        let truncated = format!("2 0 0 0 2 0\n{MARKER}");
        assert!(response(&mut truncated.as_bytes(), true).is_err());
        let complete = format!("2 0 0 0 2 0\r\n{MARKER}\r\n");
        assert_eq!(
            response(&mut complete.as_bytes(), true).unwrap(),
            "2 0 0 0 2 0\r\n"
        );
    }

    #[test]
    fn persistent_messages_are_framed_and_bounded() {
        let data = format!("first\ndebug\n{MARKER}\nsecond\n{MARKER}\n");
        let mut bytes = data.as_bytes();
        assert_eq!(response(&mut bytes, true).unwrap().trim(), "first");
        assert_eq!(response(&mut bytes, true).unwrap().trim(), "second");
        assert!(response(&mut &b"missing marker\n"[..], true).is_err());
        assert!(response(&mut &[b'a'; LIMIT][..], false).is_err());
    }
}
