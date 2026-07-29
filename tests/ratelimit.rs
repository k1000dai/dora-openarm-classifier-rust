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

//! Behavior tests for the `--classify-hz` rate limiter, matching
//! `main.py:120,178-181` exactly.

use std::cell::Cell;
use std::time::Duration;

use dora_openarm_classifier_rust::ratelimit::{Clock, RateLimiter};

/// A test clock whose elapsed time is advanced explicitly, rather than
/// wall-clock, for deterministic assertions.
struct FakeClock {
    elapsed: Cell<Duration>,
}

impl FakeClock {
    fn new() -> Self {
        Self {
            elapsed: Cell::new(Duration::ZERO),
        }
    }

    fn advance(&self, by: Duration) {
        self.elapsed.set(self.elapsed.get() + by);
    }
}

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        self.elapsed.get()
    }
}

#[test]
fn zero_hz_never_drops() {
    let clock = FakeClock::new();
    let mut limiter = RateLimiter::new(0.0, clock);
    assert!(limiter.allow());
    assert!(limiter.allow());
    assert!(limiter.allow());
}

#[test]
fn frames_faster_than_interval_are_dropped() {
    // classify_hz = 10 -> min_interval = 100ms.
    let clock = FakeClock::new();
    let mut limiter = RateLimiter::new(10.0, clock);
    assert!(limiter.allow(), "first frame always allowed");
    limiter.clock().advance(Duration::from_millis(50));
    assert!(!limiter.allow(), "arrives before the 100ms interval");
}

#[test]
fn frame_after_interval_is_allowed_and_reference_updates() {
    let clock = FakeClock::new();
    let mut limiter = RateLimiter::new(10.0, clock);
    assert!(limiter.allow());
    limiter.clock().advance(Duration::from_millis(150));
    assert!(limiter.allow(), "arrives after the 100ms interval");
}

#[test]
fn dropped_frame_does_not_reset_reference() {
    let clock = FakeClock::new();
    let mut limiter = RateLimiter::new(10.0, clock);
    assert!(limiter.allow()); // reference = t0
    limiter.clock().advance(Duration::from_millis(50));
    assert!(!limiter.allow(), "dropped at t0+50ms"); // reference unchanged
    limiter.clock().advance(Duration::from_millis(40));
    // t0+90ms: still less than the 100ms interval since the *original*
    // reference (t0), not the dropped attempt at t0+50ms.
    assert!(!limiter.allow());
    limiter.clock().advance(Duration::from_millis(20));
    // t0+110ms: now past the interval since t0.
    assert!(limiter.allow());
}
