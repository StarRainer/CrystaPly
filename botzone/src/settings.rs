//! Settings shared by the local players and standalone Botzone builds.
//! A storage-backed build reads only the bound files, never local overrides.

use crystaply_engine::Puct;
use std::time::Duration;

// Bind the storage path and protocol when preparing a submission.
pub const BOTZONE_DATA: Option<&str> = None;
const BOTZONE_KEEP_RUNNING: bool = false;

#[derive(Clone, Copy)]
pub struct Settings {
    pub budget: Duration,
    pub search: Puct,
}

pub struct PlayerConfig {
    pub model: Vec<u8>,
    pub settings: Settings,
    pub keep_running: bool,
}

impl PlayerConfig {
    pub fn reuse_tree(&self) -> bool {
        self.keep_running && std::env::var("CRYSTAPLY_REUSE_TREE").as_deref() == Ok("1")
    }

    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        if let Some(directory) = BOTZONE_DATA {
            let path = std::path::Path::new(directory);
            let model = std::fs::read(path.join("model.bin"))?;
            let settings = stored_settings(&model, &std::fs::read(path.join("search.cfg"))?)?;
            return Ok(Self {
                model,
                settings,
                keep_running: BOTZONE_KEEP_RUNNING,
            });
        }
        let path = std::env::var_os("CRYSTAPLY_NN_MODEL")
            .filter(|path| !path.is_empty())
            .ok_or("CRYSTAPLY_NN_MODEL must point to an exported model")?;
        let model = std::fs::read(path)
            .map_err(|error| format!("cannot read CRYSTAPLY_NN_MODEL: {error}"))?;
        let keep_running = std::env::var("CRYSTAPLY_KEEP_RUNNING").as_deref() == Ok("1");
        let millis = std::env::var("CRYSTAPLY_TIME_MS").map_or(Ok(900), |s| s.parse::<u64>())?;
        Ok(Self {
            model,
            keep_running,
            settings: Settings {
                budget: Duration::from_millis(millis),
                search: local_search()?,
            },
        })
    }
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

fn local_search() -> Result<Puct, &'static str> {
    let defaults = Puct::default();
    Ok(Puct {
        exploration: search_parameter("CRYSTAPLY_PUCT_EXPLORATION", defaults.exploration)?,
        first_play_reduction: search_parameter(
            "CRYSTAPLY_PUCT_FPU",
            defaults.first_play_reduction,
        )?,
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

fn stored_settings(model: &[u8], bytes: &[u8]) -> Result<Settings, &'static str> {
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
    Ok(Settings {
        budget: Duration::from_millis(millis),
        search: Puct {
            exploration,
            first_play_reduction,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
