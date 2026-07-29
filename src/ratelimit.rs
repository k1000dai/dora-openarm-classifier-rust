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

//! `--classify-hz` rate limiting, matching `main.py:120,178-181` exactly:
//! `classify_hz <= 0` never drops; otherwise a frame arriving less than
//! `1/classify_hz` seconds after the last *allowed* frame is dropped, and a
//! dropped frame does not move the reference point.

use std::time::{Duration, Instant};

/// A source of monotonic elapsed time, injectable for deterministic tests.
pub trait Clock {
    /// Time elapsed since some fixed, clock-specific starting point.
    fn now(&self) -> Duration;
}

/// The real monotonic clock (`std::time::Instant`-backed).
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    /// Creates a clock whose `now()` is elapsed time since construction.
    #[must_use]
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }
}

/// Drops frames arriving faster than a configured rate.
pub struct RateLimiter<C: Clock> {
    min_interval: Duration,
    last_allowed: Option<Duration>,
    clock: C,
}

impl<C: Clock> RateLimiter<C> {
    /// Builds a limiter for `classify_hz` frames/second (`<= 0.0` disables
    /// limiting entirely, matching upstream's `min_interval = 0.0` case).
    pub fn new(classify_hz: f64, clock: C) -> Self {
        let min_interval = if classify_hz > 0.0 {
            Duration::from_secs_f64(1.0 / classify_hz)
        } else {
            Duration::ZERO
        };
        Self {
            min_interval,
            last_allowed: None,
            clock,
        }
    }

    /// Returns a reference to the underlying clock (primarily so tests
    /// using a fake clock can advance it after construction).
    pub fn clock(&self) -> &C {
        &self.clock
    }

    /// Returns `true` if a frame arriving now should be processed, and
    /// records this instant as the new reference point. Returns `false`
    /// (dropping the frame) without moving the reference point if it
    /// arrived too soon after the last allowed frame.
    pub fn allow(&mut self) -> bool {
        let now = self.clock.now();
        if self.min_interval > Duration::ZERO {
            if let Some(last) = self.last_allowed {
                if now.saturating_sub(last) < self.min_interval {
                    return false;
                }
            }
        }
        self.last_allowed = Some(now);
        true
    }
}
