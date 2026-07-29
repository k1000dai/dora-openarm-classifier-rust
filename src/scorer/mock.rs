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

//! A deterministic, no-model scorer for explicit `--mock` test/dry-run use
//! only. Neither binary selects this by default -- see
//! [`crate::config::NodeConfig::mock`] / [`crate::config::ServerConfig::mock`],
//! which are only ever `true` when the caller passed `--mock` explicitly.

use super::{ScoreResult, Scorer, ScorerError};

/// Derives a score deterministically from the request's byte length and
/// question text, so repeated calls with the same input are reproducible
/// in tests without any model, network, or subprocess involved.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockScorer;

impl Scorer for MockScorer {
    fn score(&self, image_bytes: &[u8], question: &str) -> Result<ScoreResult, ScorerError> {
        let mut hash: u64 = 1_469_598_103_934_665_603; // FNV-1a offset basis
        for byte in image_bytes.iter().chain(question.as_bytes()) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(1_099_511_628_211); // FNV-1a prime
        }
        #[allow(clippy::cast_precision_loss)]
        let score = (hash % 1000) as f64 / 1000.0;
        Ok(ScoreResult {
            p_yes: score,
            p_no: 1.0 - score,
            score,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::MockScorer;
    use crate::scorer::Scorer;

    #[test]
    fn deterministic_for_identical_input() {
        let scorer = MockScorer;
        let a = scorer.score(&[1, 2, 3], "q").unwrap();
        let b = scorer.score(&[1, 2, 3], "q").unwrap();
        assert!((a.score - b.score).abs() < f64::EPSILON);
    }

    #[test]
    fn score_is_within_unit_range() {
        let scorer = MockScorer;
        let result = scorer.score(b"some bytes", "a question").unwrap();
        assert!((0.0..1.0).contains(&result.score));
        assert!((result.p_yes + result.p_no - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn different_input_generally_differs() {
        let scorer = MockScorer;
        let a = scorer.score(&[1, 2, 3], "q").unwrap();
        let b = scorer.score(&[4, 5, 6], "q").unwrap();
        assert!((a.score - b.score).abs() > f64::EPSILON);
    }
}
