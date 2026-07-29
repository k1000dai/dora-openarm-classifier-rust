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

//! Bundled Python sidecar scorer: spawns a subprocess running the vendored
//! `TOPReward` model (`sidecar/main.py`) and speaks a small JSON-lines
//! protocol over its stdin/stdout. See `sidecar/README.md` for the full
//! protocol description and the reasoning for this boundary (Qwen3-VL has
//! no Rust/candle/ONNX implementation).

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};

use super::{ScoreResult, Scorer, ScorerError};

#[derive(Serialize)]
struct SidecarRequest<'a> {
    question: &'a str,
    image_b64: String,
}

#[derive(Deserialize)]
struct SidecarResponse {
    p_yes: Option<f64>,
    p_no: Option<f64>,
    score: Option<f64>,
    error: Option<String>,
}

struct Inner {
    /// Kept alive so the process is killed when the scorer is dropped;
    /// never read after spawn, but must not be dropped early.
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// A scorer backed by a spawned Python sidecar process (see module docs).
pub struct SidecarScorer {
    inner: Mutex<Inner>,
}

impl SidecarScorer {
    /// Spawns `{python} {script} [--model-id MODEL_ID]` with piped
    /// stdin/stdout, and blocks until the sidecar's `SIDECAR_READY`
    /// handshake line arrives.
    ///
    /// # Errors
    ///
    /// Returns [`ScorerError::Other`] if the process cannot be spawned, or
    /// if it exits (or its stdout closes) before printing the ready line.
    pub fn spawn(python: &str, script: &Path, model_id: Option<&str>) -> Result<Self, ScorerError> {
        let mut command = Command::new(python);
        command.arg(script);
        if let Some(model_id) = model_id {
            command.arg("--model-id").arg(model_id);
        }
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        let mut child = command
            .spawn()
            .map_err(|err| ScorerError::Other(format!("failed to spawn sidecar: {err}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ScorerError::Other("sidecar stdin not piped".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ScorerError::Other("sidecar stdout not piped".to_string()))?;
        let mut stdout = BufReader::new(stdout);

        wait_for_ready(&mut stdout)?;

        Ok(Self {
            inner: Mutex::new(Inner {
                child,
                stdin,
                stdout,
            }),
        })
    }
}

fn wait_for_ready(stdout: &mut BufReader<ChildStdout>) -> Result<(), ScorerError> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = stdout
            .read_line(&mut line)
            .map_err(|err| ScorerError::Other(format!("reading sidecar startup output: {err}")))?;
        if n == 0 {
            return Err(ScorerError::Other(
                "sidecar process exited before signaling ready".to_string(),
            ));
        }
        if line.trim() == "SIDECAR_READY" {
            return Ok(());
        }
        // Any other line (e.g. "Loading model...") is a startup log; keep reading.
    }
}

impl Scorer for SidecarScorer {
    fn score(&self, image_bytes: &[u8], question: &str) -> Result<ScoreResult, ScorerError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| ScorerError::Other("sidecar IO mutex poisoned".to_string()))?;

        let request = SidecarRequest {
            question,
            image_b64: BASE64.encode(image_bytes),
        };
        let request_line = serde_json::to_string(&request)
            .map_err(|err| ScorerError::Other(format!("encoding sidecar request: {err}")))?;

        writeln!(inner.stdin, "{request_line}")
            .map_err(|err| ScorerError::Other(format!("writing to sidecar stdin: {err}")))?;
        inner
            .stdin
            .flush()
            .map_err(|err| ScorerError::Other(format!("flushing sidecar stdin: {err}")))?;

        let mut response_line = String::new();
        let n = inner
            .stdout
            .read_line(&mut response_line)
            .map_err(|err| ScorerError::Other(format!("reading sidecar stdout: {err}")))?;
        if n == 0 {
            return Err(ScorerError::Other(
                "sidecar process closed stdout".to_string(),
            ));
        }

        let response: SidecarResponse = serde_json::from_str(response_line.trim())
            .map_err(|err| ScorerError::Other(format!("parsing sidecar response: {err}")))?;
        if let Some(error) = response.error {
            return Err(ScorerError::Other(error));
        }
        let score = response
            .score
            .ok_or_else(|| ScorerError::MissingField("score".to_string()))?;

        Ok(ScoreResult {
            p_yes: response.p_yes.unwrap_or(0.0),
            p_no: response.p_no.unwrap_or(0.0),
            score,
        })
    }
}

impl Drop for SidecarScorer {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.lock() {
            let _ = inner.child.kill();
            let _ = inner.child.wait();
        }
    }
}
