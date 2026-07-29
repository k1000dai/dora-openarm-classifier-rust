// Copyright 2026 Enactic, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! CLI/env configuration parsing, matching `main.py:81-119` (node,
//! CLI > env > default precedence on every flag) and `server.py:73-84`
//! (server, CLI-only -- confirmed no environment-variable fallback exists
//! upstream for any server flag).
//!
//! Parsing is a pure function over explicit `args`/`env` maps rather than
//! reading `std::env` directly, so precedence can be asserted
//! deterministically in parallel tests without mutating process state.

use std::collections::{HashMap, HashSet};

/// A resolved configuration for the `dora-openarm-classifier` node binary.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeConfig {
    /// The yes/no success question asked about each image.
    pub question: String,
    /// URL of a `dora-openarm-classifier-server` to score against remotely.
    /// `None` selects local (sidecar-backed) scoring.
    pub server_url: Option<String>,
    /// Sliding-window size in frames.
    pub window: usize,
    /// `P_yes` threshold for `SUCCESS`.
    pub threshold: f64,
    /// `|gripper joint|` above which a gripper counts as open.
    pub gripper_threshold: f64,
    /// Max inference rate; `0.0` means no limit.
    pub classify_hz: f64,
    /// Rust-port addition (no upstream equivalent, no env fallback):
    /// force a deterministic [`crate::scorer::mock::MockScorer`] instead of
    /// any real backend. Test/dry-run only.
    pub mock: bool,
}

/// A resolved configuration for the `dora-openarm-classifier-server` binary.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    /// Bind host.
    pub host: String,
    /// Bind port.
    pub port: u16,
    /// Model id override; `None` uses the sidecar's own default.
    pub model_id: Option<String>,
    /// Rust-port addition: force [`crate::scorer::mock::MockScorer`].
    pub mock: bool,
}

/// A configuration parsing failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `--question` was not passed and `QUESTION` is not set, matching
    /// argparse's `required=(QUESTION env unset)` behavior.
    #[error("--question is required (pass --question or set the QUESTION environment variable)")]
    MissingQuestion,
    /// A flag's value failed to parse as its expected type.
    #[error("invalid value for {flag}: {message}")]
    InvalidValue {
        /// The flag whose value failed to parse.
        flag: String,
        /// The underlying parse error, as text.
        message: String,
    },
}

/// Flags recognized as booleans (no value token follows them).
const BOOLEAN_FLAGS: &[&str] = &["--mock"];

fn scan(args: &[String]) -> (HashMap<String, String>, HashSet<String>) {
    let mut values = HashMap::new();
    let mut flags = HashSet::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if let Some((key, value)) = arg.split_once('=') {
            values.insert(key.to_string(), value.to_string());
        } else if BOOLEAN_FLAGS.contains(&arg.as_str()) {
            flags.insert(arg.clone());
        } else if let Some(value) = args.get(i + 1) {
            values.insert(arg.clone(), value.clone());
            i += 1;
        }
        i += 1;
    }
    (values, flags)
}

fn resolve_str(
    cli: &HashMap<String, String>,
    env: &HashMap<String, String>,
    cli_key: &str,
    env_key: &str,
) -> Option<String> {
    cli.get(cli_key)
        .cloned()
        .or_else(|| env.get(env_key).cloned())
}

fn parse_numeric<T: std::str::FromStr>(
    cli: &HashMap<String, String>,
    env: &HashMap<String, String>,
    cli_key: &str,
    env_key: &str,
    default: T,
) -> Result<T, ConfigError>
where
    T::Err: std::fmt::Display,
{
    let Some(raw) = resolve_str(cli, env, cli_key, env_key) else {
        return Ok(default);
    };
    raw.parse::<T>().map_err(|err| ConfigError::InvalidValue {
        flag: cli_key.to_string(),
        message: err.to_string(),
    })
}

impl NodeConfig {
    /// Parses a [`NodeConfig`] from explicit CLI args and an env map,
    /// following upstream's CLI > env > default precedence on every flag.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::MissingQuestion`] if `--question` is absent
    /// from both `args` and `env["QUESTION"]`, or [`ConfigError::InvalidValue`]
    /// if a numeric flag's value fails to parse.
    pub fn parse(args: &[String], env: &HashMap<String, String>) -> Result<Self, ConfigError> {
        let (cli, flags) = scan(args);

        let question = resolve_str(&cli, env, "--question", "QUESTION")
            .ok_or(ConfigError::MissingQuestion)?;
        let server_url = resolve_str(&cli, env, "--server-url", "SERVER_URL");
        let window = parse_numeric(&cli, env, "--window", "WINDOW", 5)?;
        let threshold = parse_numeric(&cli, env, "--threshold", "THRESHOLD", 0.5)?;
        let gripper_threshold =
            parse_numeric(&cli, env, "--gripper-threshold", "GRIPPER_THRESHOLD", 0.2)?;
        let classify_hz = parse_numeric(&cli, env, "--classify-hz", "CLASSIFY_HZ", 0.0)?;
        let mock = flags.contains("--mock");

        Ok(Self {
            question,
            server_url,
            window,
            threshold,
            gripper_threshold,
            classify_hz,
            mock,
        })
    }
}

impl ServerConfig {
    /// Parses a [`ServerConfig`] from explicit CLI args. `env` is accepted
    /// for interface symmetry with [`NodeConfig::parse`] but deliberately
    /// **not** consulted for `host`/`port`/`model-id`/`mock` -- upstream
    /// `server.py` has no environment-variable fallback for any flag, and
    /// the Rust port preserves that asymmetry exactly.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidValue`] if `--port` fails to parse as
    /// a `u16`.
    pub fn parse(args: &[String], _env: &HashMap<String, String>) -> Result<Self, ConfigError> {
        let (cli, flags) = scan(args);
        let empty = HashMap::new();

        let host = resolve_str(&cli, &empty, "--host", "")
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let port = parse_numeric(&cli, &empty, "--port", "", 8000u16)?;
        let model_id = resolve_str(&cli, &empty, "--model-id", "");
        let mock = flags.contains("--mock");

        Ok(Self {
            host,
            port,
            model_id,
            mock,
        })
    }
}
