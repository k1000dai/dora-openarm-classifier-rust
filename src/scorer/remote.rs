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

//! `--server-url` remote HTTP scorer client, matching `main.py:58-73`
//! exactly: `POST {base_url}/classify` multipart with `question` +
//! `threshold` (inert, but sent for byte-for-byte parity with upstream,
//! since a real `dora-openarm-classifier-server` accepts and ignores it)
//! text fields and an `image` file field (fixed filename `image.jpeg`,
//! fixed content-type `image/jpeg`), 10s timeout; `GET {base_url}/health`,
//! 5s timeout, for the startup connectivity check.

use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::blocking::multipart::{Form, Part};
use serde::Deserialize;

use super::{ScoreResult, Scorer, ScorerError};

#[derive(Debug, Deserialize)]
struct ClassifyResponse {
    p_yes: Option<f64>,
    p_no: Option<f64>,
    score: Option<f64>,
}

/// Scores frames by `POST`ing to a running `dora-openarm-classifier-server`.
pub struct RemoteScorer {
    base_url: String,
    threshold: f64,
    client: Client,
}

impl RemoteScorer {
    /// Builds a client for `base_url` (e.g. `http://127.0.0.1:8000`).
    /// `threshold` is the node's `--threshold` value, sent as the inert
    /// `threshold` form field on every request, matching upstream.
    #[must_use]
    pub fn new(base_url: impl Into<String>, threshold: f64) -> Self {
        Self {
            base_url: base_url.into(),
            threshold,
            client: Client::new(),
        }
    }

    /// `GET {base_url}/health`, 5s timeout. Matches upstream: any reachable
    /// response (even a non-2xx status) counts as "connected"; only a
    /// transport-level failure is an error.
    ///
    /// # Errors
    ///
    /// Returns [`ScorerError::Transport`] if the request cannot be sent at
    /// all (connection refused, DNS failure, timeout).
    pub fn health_check(&self) -> Result<(), ScorerError> {
        self.client
            .get(format!("{}/health", self.base_url))
            .timeout(Duration::from_secs(5))
            .send()
            .map(|_| ())
            .map_err(|err| ScorerError::Transport(err.to_string()))
    }
}

impl Scorer for RemoteScorer {
    fn score(&self, image_bytes: &[u8], question: &str) -> Result<ScoreResult, ScorerError> {
        let image_part = Part::bytes(image_bytes.to_vec())
            .file_name("image.jpeg")
            .mime_str("image/jpeg")
            .map_err(|err| ScorerError::Other(err.to_string()))?;
        let form = Form::new()
            .text("question", question.to_string())
            .text("threshold", self.threshold.to_string())
            .part("image", image_part);

        let response = self
            .client
            .post(format!("{}/classify", self.base_url))
            .multipart(form)
            .timeout(Duration::from_secs(10))
            .send()
            .map_err(|err| ScorerError::Transport(err.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(ScorerError::Http {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: ClassifyResponse = response
            .json()
            .map_err(|err| ScorerError::Other(err.to_string()))?;
        let score = parsed
            .score
            .ok_or_else(|| ScorerError::MissingField("score".to_string()))?;

        Ok(ScoreResult {
            p_yes: parsed.p_yes.unwrap_or(0.0),
            p_no: parsed.p_no.unwrap_or(0.0),
            score,
        })
    }
}
