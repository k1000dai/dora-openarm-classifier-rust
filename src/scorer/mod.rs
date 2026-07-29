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

//! The `Scorer` abstraction: real backends only. `RemoteScorer` talks to a
//! running `dora-openarm-classifier-server`; `SidecarScorer` spawns the
//! bundled Python process; `MockScorer` is explicit-opt-in test/dry-run
//! only and is never selected by default by either binary.

pub mod mock;
pub mod remote;
pub mod sidecar;

/// The three raw values upstream's `TOPRewardScorer.score()` returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreResult {
    /// Raw P(yes) mass.
    pub p_yes: f64,
    /// Raw P(no) mass.
    pub p_no: f64,
    /// Normalized `P(yes) / (P(yes) + P(no))`, or `0.0` if both are zero.
    pub score: f64,
}

/// A scoring failure. Unlike upstream (which silently returns `None` on a
/// non-200 remote response, or lets a `KeyError` crash the whole process on
/// a malformed response), every failure here is a recoverable [`Result`];
/// callers choose the drop-and-continue policy explicitly.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScorerError {
    /// A transport-level failure (connection refused, DNS, timeout).
    #[error("transport error: {0}")]
    Transport(String),
    /// The server responded with a non-2xx status.
    #[error("server returned {status}: {body}")]
    Http {
        /// HTTP status code.
        status: u16,
        /// Raw response body (matching upstream's `response.content` log).
        body: String,
    },
    /// The response body was missing an expected field.
    #[error("response missing field: {0}")]
    MissingField(String),
    /// Any other backend-specific failure (e.g. a sidecar process error).
    #[error("{0}")]
    Other(String),
}

/// Scores a single frame against a yes/no question. Implementations must
/// never silently substitute a fake score outside of the explicit,
/// test-only [`mock::MockScorer`].
pub trait Scorer {
    /// Scores `image_bytes` (already-encoded image bytes, passed through
    /// verbatim) against `question`.
    ///
    /// # Errors
    ///
    /// Returns a [`ScorerError`] on any transport, HTTP, or backend failure.
    fn score(&self, image_bytes: &[u8], question: &str) -> Result<ScoreResult, ScorerError>;
}
