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

//! Behavior tests for the gripper-gated sticky success latch, including
//! the upstream quirk where losing arm data reverts an already-latched
//! session to a vision-only comparison that ignores the latch.
#![allow(clippy::float_cmp)]

use dora_openarm_classifier_rust::position::PositionSample;
use dora_openarm_classifier_rust::verdict::{LatchState, Verdict};

const THRESHOLD: f64 = 0.5;
// 0.25 is exactly representable in both f32 and f64, so the boundary test
// below compares truly equal values rather than two different roundings
// of the inexact decimal 0.2.
const GRIPPER_THRESHOLD: f64 = 0.25;

fn open_right() -> PositionSample {
    let mut v = vec![0.0; 8];
    v[7] = 0.5; // |0.5| > 0.2
    PositionSample::flat(v)
}

fn open_left() -> PositionSample {
    let mut v = vec![0.0; 8];
    v[7] = -0.5; // sign-agnostic
    PositionSample::flat(v)
}

fn closed_right() -> PositionSample {
    let mut v = vec![0.0; 8];
    v[7] = 0.1; // |0.1| < 0.2
    PositionSample::flat(v)
}

fn closed_left() -> PositionSample {
    let mut v = vec![0.0; 8];
    v[7] = -0.1;
    PositionSample::flat(v)
}

fn boundary_right() -> PositionSample {
    let mut v = vec![0.0; 8];
    // 0.25_f32 == GRIPPER_THRESHOLD (0.25_f64) exactly; exactly-equal must
    // NOT count as open, since the gripper check is strict `>`.
    v[7] = 0.25;
    PositionSample::flat(v)
}

fn short(len: usize) -> PositionSample {
    PositionSample::flat(vec![0.0; len])
}

#[test]
fn no_position_data_is_vision_only_above_threshold() {
    let mut latch = LatchState::default();
    let outcome = latch.compute(0.6, THRESHOLD, GRIPPER_THRESHOLD, None, None);
    assert_eq!(outcome.verdict, Verdict::Success);
    assert!(outcome.grip_info.is_none());
}

#[test]
fn no_position_data_is_vision_only_below_threshold() {
    let mut latch = LatchState::default();
    let outcome = latch.compute(0.4, THRESHOLD, GRIPPER_THRESHOLD, None, None);
    assert_eq!(outcome.verdict, Verdict::Fail);
}

#[test]
fn short_position_data_falls_back_to_vision_only() {
    let mut latch = LatchState::default();
    let right = short(4);
    let left = open_left();
    let outcome = latch.compute(0.6, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(outcome.verdict, Verdict::Success);
    assert!(outcome.grip_info.is_none());
    assert!(
        !latch.is_latched(),
        "vision-only branch must not touch the latch"
    );
}

#[test]
fn closed_grippers_fail_even_above_threshold() {
    let mut latch = LatchState::default();
    let right = closed_right();
    let left = closed_left();
    let outcome = latch.compute(0.9, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(outcome.verdict, Verdict::Fail);
    assert!(!latch.is_latched());
    let grip = outcome.grip_info.unwrap();
    assert!(!grip.open);
}

#[test]
fn gripper_exactly_at_threshold_does_not_count_as_open() {
    let mut latch = LatchState::default();
    let right = boundary_right();
    let left = open_left();
    let outcome = latch.compute(0.9, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(outcome.verdict, Verdict::Fail);
    assert!(!outcome.grip_info.unwrap().open);
}

#[test]
fn open_grippers_and_agg_at_threshold_latches_success() {
    // agg == threshold uses >=, so it DOES latch (unlike the strict-> gripper check).
    let mut latch = LatchState::default();
    let right = open_right();
    let left = open_left();
    let outcome = latch.compute(
        THRESHOLD,
        THRESHOLD,
        GRIPPER_THRESHOLD,
        Some(&right),
        Some(&left),
    );
    assert_eq!(outcome.verdict, Verdict::Success);
    assert!(latch.is_latched());
}

#[test]
fn latch_is_sticky_after_score_drops_below_threshold() {
    let mut latch = LatchState::default();
    let right = open_right();
    let left = open_left();
    let first = latch.compute(0.9, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(first.verdict, Verdict::Success);

    let second = latch.compute(0.1, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(
        second.verdict,
        Verdict::Success,
        "latch stays sticky even as agg drops"
    );
}

#[test]
fn latch_never_sets_when_grippers_closed_even_above_threshold() {
    let mut latch = LatchState::default();
    let right = closed_right();
    let left = closed_left();
    latch.compute(
        0.99,
        THRESHOLD,
        GRIPPER_THRESHOLD,
        Some(&right),
        Some(&left),
    );
    assert!(!latch.is_latched());
}

#[test]
fn losing_arm_data_after_latch_reverts_to_vision_only_ignoring_latch() {
    // The documented upstream quirk: the sticky latch only manifests in the
    // arm-aware branch. Once arm data becomes unavailable again, verdict
    // computation falls back to a pure vision-only threshold comparison
    // that does NOT consult `latched`, even though it remains true
    // internally.
    let mut latch = LatchState::default();
    let right = open_right();
    let left = open_left();
    let latched_outcome =
        latch.compute(0.9, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(latched_outcome.verdict, Verdict::Success);
    assert!(latch.is_latched());

    // Arm data becomes short/unavailable again; vision score is now low.
    let short_right = short(4);
    let fallback = latch.compute(
        0.1,
        THRESHOLD,
        GRIPPER_THRESHOLD,
        Some(&short_right),
        Some(&left),
    );
    assert_eq!(
        fallback.verdict,
        Verdict::Fail,
        "vision-only fallback must ignore the still-true latch"
    );
    assert!(latch.is_latched(), "the latch itself is never cleared");

    // Valid arm data returns; the never-cleared latch makes it SUCCESS again.
    let recovered = latch.compute(0.1, THRESHOLD, GRIPPER_THRESHOLD, Some(&right), Some(&left));
    assert_eq!(recovered.verdict, Verdict::Success);
}
