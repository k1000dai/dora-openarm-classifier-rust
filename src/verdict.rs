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

//! Gripper-gated sticky success latch, matching `main.py:194-212` exactly.
//!
//! Two independent verdict branches exist:
//!
//! - **Arm-aware**: reachable only when both `right`/`left` position
//!   samples are present and each has `len_for_gate() >= 8` (see
//!   [`crate::position`] for why struct-wrapped positions never satisfy
//!   this). Computes `grippers_open` (strict `>` on both sides) and may
//!   *set* `latched` (using `agg >= threshold`, non-strict) but never
//!   clears it. Verdict here is `Success` iff `latched`.
//! - **Vision-only fallback**: taken whenever the arm-aware preconditions
//!   fail. Verdict is a bare `agg >= threshold` comparison and does **not**
//!   consult `latched` at all -- so a session that already latched
//!   `Success` can still report `Fail` on a frame that (temporarily or
//!   permanently) loses arm data, even though the latch itself is never
//!   reset and a later frame with valid arm data will read `Success`
//!   again. This is a deliberate, preserved upstream quirk.

use crate::position::PositionSample;

/// The per-frame classification verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// `agg >= threshold` (vision-only) or the sticky latch is set (arm-aware).
    Success,
    /// Neither of the above.
    Fail,
}

impl Verdict {
    /// The exact upstream metadata string (`"SUCCESS"` / `"FAIL"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Success => "SUCCESS",
            Self::Fail => "FAIL",
        }
    }
}

/// Gripper state for the console log line (`grip(r=... l=... OPEN/closed)`),
/// only populated when the arm-aware branch was taken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GripInfo {
    /// Right gripper joint value (index 7 of the right position sample).
    pub gr: f32,
    /// Left gripper joint value (index 7 of the left position sample).
    pub gl: f32,
    /// `true` iff both `|gr|` and `|gl|` exceed the gripper threshold.
    pub open: bool,
}

/// The outcome of one [`LatchState::compute`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerdictOutcome {
    /// The computed verdict for this frame.
    pub verdict: Verdict,
    /// `Some` only when the arm-aware branch was taken.
    pub grip_info: Option<GripInfo>,
}

/// Sticky, process-lifetime success latch. Once set by the arm-aware
/// branch, it is never cleared -- see module docs for the interaction with
/// the vision-only fallback branch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LatchState {
    latched: bool,
}

impl LatchState {
    /// Whether the latch has ever been set.
    #[must_use]
    pub fn is_latched(&self) -> bool {
        self.latched
    }

    /// Computes the verdict for one frame, given the current window-median
    /// aggregate score and the most recently latched right/left arm
    /// positions (each `None` if that input has never arrived).
    pub fn compute(
        &mut self,
        agg: f64,
        threshold: f64,
        gripper_threshold: f64,
        right: Option<&PositionSample>,
        left: Option<&PositionSample>,
    ) -> VerdictOutcome {
        let arm_data = right
            .zip(left)
            .filter(|(r, l)| r.len_for_gate() >= 8 && l.len_for_gate() >= 8);

        let Some((right, left)) = arm_data else {
            let verdict = if agg >= threshold {
                Verdict::Success
            } else {
                Verdict::Fail
            };
            return VerdictOutcome {
                verdict,
                grip_info: None,
            };
        };

        // Guarded by the `>= 8` filter above, so these are always `Some`.
        let gr = right.gripper().unwrap_or(0.0);
        let gl = left.gripper().unwrap_or(0.0);
        let open =
            f64::from(gr.abs()) > gripper_threshold && f64::from(gl.abs()) > gripper_threshold;

        if !self.latched && open && agg >= threshold {
            self.latched = true;
        }

        let verdict = if self.latched {
            Verdict::Success
        } else {
            Verdict::Fail
        };

        VerdictOutcome {
            verdict,
            grip_info: Some(GripInfo { gr, gl, open }),
        }
    }
}
