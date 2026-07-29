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

//! Behavior tests for the numpy-compatible sliding median.
//!
//! Exact float equality is intentional here: every expected value below is
//! a sum/average of small exactly-representable floats, so `==` is the
//! correct assertion, not `assert!((a - b).abs() < eps)`.
#![allow(clippy::float_cmp)]

use dora_openarm_classifier_rust::median::numpy_median;

#[test]
fn odd_length_returns_middle_element() {
    assert_eq!(numpy_median(&[5.0, 1.0, 3.0]), 3.0);
}

#[test]
fn even_length_averages_two_middle_elements() {
    // sorted [1,1,3,4] -> (1+3)/2 = 2.0, numpy-compatible.
    assert_eq!(numpy_median(&[3.0, 1.0, 4.0, 1.0]), 2.0);
}

#[test]
fn two_elements_is_their_mean() {
    assert_eq!(numpy_median(&[1.0, 3.0]), 2.0);
}

#[test]
fn single_element_is_itself() {
    assert_eq!(numpy_median(&[7.5]), 7.5);
}

#[test]
fn already_sorted_input() {
    assert_eq!(numpy_median(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3.0);
}

#[test]
fn window_shorter_than_configured_size() {
    // Only 3 of a configured 5 slots filled: median computed over what's there.
    assert_eq!(numpy_median(&[0.2, 0.9, 0.5]), 0.5);
}
