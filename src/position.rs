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

//! Arm-position extraction, replicating pyarrow's `Array.to_numpy()`
//! outer-length semantics exactly.
//!
//! Upstream (`main.py`) does, for each of `position`/`position_right`/
//! `position_left`:
//!
//! ```python
//! if isinstance(value, pa.StructArray):
//!     value = value.field("qpos")
//! last_pos = value.to_numpy(zero_copy_only=False)
//! ```
//!
//! then indexes/slices `last_pos` and compares `len(last_pos) >= 8`. This
//! looks innocuous, but pyarrow's `to_numpy(zero_copy_only=False)` behaves
//! very differently depending on the array's Arrow type:
//!
//! - A flat primitive `Float32Array` of length N converts to a normal
//!   N-length numpy array; `[:8]`/`[8:]` slice it as expected.
//! - A `List<Float32>` (or `FixedSizeList<Float32>`) array -- which is
//!   exactly what `StructArray.field("qpos")` is on real hardware, per the
//!   project-wide wire contract -- converts to an **object-dtype array
//!   whose length is the number of *rows* (list elements), not the number
//!   of floats inside them**. Verified empirically against real pyarrow in
//!   this session: a length-1 struct wrapping a 16-float `qpos` list
//!   produces a length-1 object array, so `right = last_pos[:8]` stays
//!   length 1 and `left = last_pos[8:]` becomes length 0 -- both of which
//!   fail the `>= 8` gripper-gating gate. The same happens for a top-level
//!   `List<Float32>` "position" input, with no struct involved at all.
//!
//! The practical upstream consequence: gripper gating is only ever
//! reachable when positions arrive as flat primitive arrays. Struct- or
//! list-wrapped position input (the real-hardware wire format) always
//! forces the vision-only fallback verdict branch. This module preserves
//! that quirk exactly rather than "fixing" it.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float32Array, StructArray};
use arrow::datatypes::DataType;

/// An extracted arm-position sample, modeling pyarrow's two observed
/// `to_numpy(zero_copy_only=False)` shapes.
#[derive(Debug, Clone, PartialEq)]
pub enum PositionSample {
    /// A flat, directly-indexable float vector (from a primitive
    /// `Float32Array` input) -- pyarrow's "normal" case.
    Flat(Vec<f32>),
    /// The numpy-object-array quirk: an array whose *row* count (not its
    /// float count) is what `len()` reports. `usize` is that row count.
    RowWrapped(usize),
}

/// Failure extracting a position sample from an unexpected Arrow shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PositionError {
    /// The array (or a struct's `qpos` field) was not `Float32`,
    /// `List<Float32>`/`LargeList<Float32>`, or `FixedSizeList<Float32>`.
    #[error("unsupported Arrow type for a position input")]
    UnsupportedType,
    /// A `StructArray` input had no `qpos` field.
    #[error("StructArray position input has no `qpos` field")]
    MissingQposField,
}

impl PositionSample {
    /// Builds a flat sample directly (e.g. for callers assembling test
    /// fixtures or defaults without going through Arrow extraction).
    #[must_use]
    pub fn flat(values: Vec<f32>) -> Self {
        Self::Flat(values)
    }

    /// The length as observed by upstream's `len(last_pos)` gate check.
    #[must_use]
    pub fn len_for_gate(&self) -> usize {
        match self {
            Self::Flat(values) => values.len(),
            Self::RowWrapped(row_count) => *row_count,
        }
    }

    /// The gripper joint value (index 7), only ever available when this is
    /// a flat sample with at least 8 elements -- matching upstream, which
    /// only reads index 7 after the `len(...) >= 8` gate passes, and a
    /// row-wrapped sample can never satisfy that gate on its own.
    #[must_use]
    pub fn gripper(&self) -> Option<f32> {
        match self {
            Self::Flat(values) if values.len() >= 8 => Some(values[7]),
            _ => None,
        }
    }

    /// Splits a combined (bimanual, nominally 16-dim) sample into
    /// right/left halves the way `last_pos[:8]` / `last_pos[8:]` do in
    /// Python: numpy-style clipped slicing, generalized so the row-wrapped
    /// case's always-1/always-0 split falls out of the same arithmetic
    /// rather than being hardcoded.
    #[must_use]
    pub fn split_combined(&self) -> (Self, Self) {
        match self {
            Self::Flat(values) => {
                let split = values.len().min(8);
                let right = values[..split].to_vec();
                let left = values[split..].to_vec();
                (Self::Flat(right), Self::Flat(left))
            }
            Self::RowWrapped(row_count) => {
                let right = (*row_count).min(8);
                let left = row_count.saturating_sub(8);
                (Self::RowWrapped(right), Self::RowWrapped(left))
            }
        }
    }
}

fn is_float32_list_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _)
            if field.data_type() == &DataType::Float32
    )
}

fn extract_from_leaf(array: &ArrayRef) -> Result<PositionSample, PositionError> {
    if let Some(flat) = array.as_any().downcast_ref::<Float32Array>() {
        return Ok(PositionSample::Flat(flat.values().to_vec()));
    }
    if is_float32_list_type(array.data_type()) {
        return Ok(PositionSample::RowWrapped(array.len()));
    }
    Err(PositionError::UnsupportedType)
}

/// Extracts a [`PositionSample`] from a raw dora input value, replicating
/// upstream's `isinstance(value, pa.StructArray)` unwrap-then-`to_numpy()`
/// sequence (see module docs for the outer-length quirk this preserves).
///
/// # Errors
///
/// Returns [`PositionError::MissingQposField`] if given a `StructArray`
/// without a `qpos` field, or [`PositionError::UnsupportedType`] if the
/// (possibly struct-unwrapped) array is neither a `Float32Array` nor a
/// `Float32`-typed `List`/`LargeList`/`FixedSizeList`.
pub fn extract_position(array: &ArrayRef) -> Result<PositionSample, PositionError> {
    if let Some(struct_array) = array.as_any().downcast_ref::<StructArray>() {
        let field: ArrayRef = struct_array
            .column_by_name("qpos")
            .cloned()
            .ok_or(PositionError::MissingQposField)?;
        return extract_from_leaf(&Arc::clone(&field));
    }
    extract_from_leaf(array)
}
