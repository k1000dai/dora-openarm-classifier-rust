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

//! Arrow image-input and `result`-output helpers, matching
//! `main.py:183,220-224` exactly: image bytes are passed through verbatim
//! (encoding-agnostic, matching `.to_numpy().tobytes()`), and the result
//! output is always a length-1 `Float32Array` plus `verdict`/`frame`
//! metadata.

use arrow::array::{Array, ArrayRef, Float32Array, UInt8Array};

use crate::verdict::Verdict;

/// Failure extracting bytes from an `image` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ArrowIoError {
    /// The array was not a `UInt8Array`.
    #[error("expected a UInt8Array for the image input")]
    UnsupportedImageType,
}

/// Extracts raw bytes from an `image` input array, matching upstream's
/// `event["value"].to_numpy(zero_copy_only=False).tobytes()` -- a verbatim,
/// encoding-agnostic passthrough of whatever bytes arrived (JPEG or
/// otherwise; width/height/encoding metadata is not consulted here, matching
/// upstream not reading it either).
///
/// # Errors
///
/// Returns [`ArrowIoError::UnsupportedImageType`] if `array` is not a
/// `UInt8Array`.
pub fn extract_image_bytes(array: &ArrayRef) -> Result<Vec<u8>, ArrowIoError> {
    array
        .as_any()
        .downcast_ref::<UInt8Array>()
        .map(|bytes| bytes.values().to_vec())
        .ok_or(ArrowIoError::UnsupportedImageType)
}

/// The `result` output's metadata, dora-agnostic so both the node adapter
/// (`MetadataParameters`) and the HTTP server (JSON body) can each project
/// it into their own representation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResultMetadata {
    /// `"SUCCESS"` or `"FAIL"`.
    pub verdict: &'static str,
    /// 1-based frame counter, incremented once per emitted frame.
    pub frame: u32,
}

/// Builds the `result` output array and metadata, matching
/// `pa.array([agg], type=pa.float32())` + `metadata={"verdict": ..., "frame": n}`.
/// `agg` is narrowed to `f32` only here, never earlier, matching upstream
/// computing the median in `float64` and narrowing solely at output time.
#[must_use]
pub fn build_result_output(
    agg: f64,
    verdict: Verdict,
    frame: u32,
) -> (Float32Array, ResultMetadata) {
    // Deliberate narrowing, matching `pa.array([agg], type=pa.float32())`:
    // upstream computes the median in float64 and only narrows here.
    #[allow(clippy::cast_possible_truncation)]
    let array = Float32Array::from(vec![agg as f32]);
    let metadata = ResultMetadata {
        verdict: verdict.as_str(),
        frame,
    };
    (array, metadata)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{ArrowIoError, build_result_output, extract_image_bytes};
    use crate::verdict::Verdict;
    use arrow::array::{ArrayRef, Int32Array, UInt8Array};

    #[test]
    fn image_bytes_round_trip_exactly() {
        let bytes = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x01, 0x02];
        let array: ArrayRef = Arc::new(UInt8Array::from(bytes.clone()));
        assert_eq!(extract_image_bytes(&array).unwrap(), bytes);
    }

    #[test]
    fn image_bytes_unsupported_type_is_an_error() {
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        assert_eq!(
            extract_image_bytes(&array),
            Err(ArrowIoError::UnsupportedImageType)
        );
    }

    #[test]
    fn result_output_is_len_one_float32_narrowed_at_the_end() {
        let (array, metadata) = build_result_output(0.123_456_789, Verdict::Success, 7);
        assert_eq!(array.len(), 1);
        assert!((array.value(0) - 0.123_456_79_f32).abs() < f32::EPSILON);
        assert_eq!(metadata.verdict, "SUCCESS");
        assert_eq!(metadata.frame, 7);
    }

    #[test]
    fn result_output_fail_verdict() {
        let (_, metadata) = build_result_output(0.1, Verdict::Fail, 1);
        assert_eq!(metadata.verdict, "FAIL");
    }
}
