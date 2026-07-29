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

//! Behavior tests for `SidecarScorer`'s IPC framing (spawn, the
//! `SIDECAR_READY` handshake, JSON-lines request/response, and the
//! error-does-not-crash-the-process policy), exercised against a
//! torch-free fake script (`tests/fixtures/fake_sidecar.py`) rather than
//! the real model -- this session has no GPU and does not install
//! torch/transformers. See sidecar/README.md for what remains untested.
#![allow(clippy::float_cmp)]

use std::path::PathBuf;
use std::process::Command;

use dora_openarm_classifier_rust::scorer::Scorer;
use dora_openarm_classifier_rust::scorer::sidecar::SidecarScorer;

fn python3_available() -> bool {
    Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn fake_sidecar_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_sidecar.py")
}

macro_rules! require_python3 {
    () => {
        if !python3_available() {
            eprintln!(
                "skipping sidecar_protocol test: python3 not found on PATH \
                 (the real sidecar is exercised only when python3 is available)"
            );
            return;
        }
    };
}

#[test]
fn spawns_and_completes_ready_handshake() {
    require_python3!();
    let scorer = SidecarScorer::spawn("python3", &fake_sidecar_path(), None)
        .expect("fake sidecar should spawn and become ready");
    drop(scorer);
}

#[test]
fn request_response_matches_fake_deterministic_formula() {
    require_python3!();
    let scorer = SidecarScorer::spawn("python3", &fake_sidecar_path(), None).unwrap();
    let image_bytes = [7u8; 400];
    let result = scorer.score(&image_bytes, "is it done?").unwrap();
    // The fake computes score = min(1.0, len(decoded_bytes)/1000).
    assert_eq!(result.score, 0.4);
    assert_eq!(result.p_no, 0.6);
}

#[test]
fn model_process_is_reused_across_multiple_requests() {
    require_python3!();
    let scorer = SidecarScorer::spawn("python3", &fake_sidecar_path(), None).unwrap();
    let first = scorer.score(&[1u8; 200], "q1").unwrap();
    let second = scorer.score(&[1u8; 800], "q2").unwrap();
    assert_eq!(first.score, 0.2);
    assert_eq!(second.score, 0.8);
}

#[test]
fn a_bad_frame_does_not_crash_the_sidecar_process() {
    require_python3!();
    let scorer = SidecarScorer::spawn("python3", &fake_sidecar_path(), None).unwrap();

    let ok_before = scorer.score(&[1u8; 100], "q").unwrap();
    assert_eq!(ok_before.score, 0.1);

    // The fake script raises on this exact sentinel question, exercising
    // its {"error": ...} response path over the real public API (no
    // wire-level corruption needed).
    let err = scorer.score(&[1u8; 100], "__trigger_error__");
    assert!(err.is_err(), "sentinel question must produce an error");

    // The process must still be usable for a subsequent good request --
    // one bad frame never poisons the sidecar.
    let ok_after = scorer.score(&[1u8; 300], "q").unwrap();
    assert_eq!(ok_after.score, 0.3);
}
