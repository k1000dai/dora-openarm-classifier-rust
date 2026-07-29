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

//! numpy-compatible median, matching `np.median` on a `deque` of scores.

/// Computes the median of `values`, matching `numpy.median` exactly:
/// for an odd count, the middle element after sorting; for an even count,
/// the arithmetic mean of the two middle elements after sorting (numpy
/// never picks just one of the two for an even-length input).
///
/// # Panics
///
/// Panics if `values` is empty (mirrors `np.median([])`, which is itself
/// undefined/warns in numpy; the classifier never calls this on an empty
/// window since a score is always appended before the median is read).
#[must_use]
pub fn numpy_median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "numpy_median called on an empty slice");
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    }
}
