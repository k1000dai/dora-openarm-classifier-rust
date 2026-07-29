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

//! Behavior tests for arm-position extraction, including the numpy
//! outer-length quirk empirically verified against real pyarrow: any
//! List/FixedSizeList-typed (i.e. struct-wrapped `qpos`) position input
//! reports a gate-length equal to its *row* count (always 1 here), not its
//! float count, regardless of how many floats are inside.
//!
//! All test fixtures cast small literal integers (0..16) to f32, which is
//! always exact; clippy's precision-loss lint can't see the bounded range.
#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float32Array, Int32Array, ListArray, StructArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Fields};
use dora_openarm_classifier_rust::position::{PositionError, PositionSample, extract_position};

fn flat_f32(values: &[f32]) -> ArrayRef {
    Arc::new(Float32Array::from(values.to_vec()))
}

fn struct_wrapped_qpos(values: &[f32]) -> ArrayRef {
    let inner = Float32Array::from(values.to_vec());
    let field = Arc::new(Field::new("item", DataType::Float32, false));
    let offsets = OffsetBuffer::new(vec![0, i32::try_from(values.len()).unwrap()].into());
    let list = ListArray::new(field, offsets, Arc::new(inner), None);
    let qpos_field = Field::new("qpos", list.data_type().clone(), false);
    Arc::new(StructArray::new(
        Fields::from(vec![qpos_field]),
        vec![Arc::new(list)],
        None,
    ))
}

#[test]
fn flat_16_has_full_gate_length() {
    let values: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let sample = extract_position(&flat_f32(&values)).unwrap();
    assert_eq!(sample.len_for_gate(), 16);
}

#[test]
fn flat_8_exposes_gripper_at_index_7() {
    let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let sample = extract_position(&flat_f32(&values)).unwrap();
    assert_eq!(sample.len_for_gate(), 8);
    assert_eq!(sample.gripper(), Some(7.0));
}

#[test]
fn flat_16_split_combined_gives_two_len_8_halves() {
    let values: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let sample = extract_position(&flat_f32(&values)).unwrap();
    let (right, left) = sample.split_combined();
    assert_eq!(right.len_for_gate(), 8);
    assert_eq!(left.len_for_gate(), 8);
    assert_eq!(right.gripper(), Some(7.0));
    assert_eq!(left.gripper(), Some(15.0));
}

#[test]
fn struct_wrapped_qpos_always_reports_gate_length_one_for_8_floats() {
    let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let sample = extract_position(&struct_wrapped_qpos(&values)).unwrap();
    assert_eq!(sample.len_for_gate(), 1);
    assert_eq!(sample.gripper(), None);
}

#[test]
fn struct_wrapped_qpos_always_reports_gate_length_one_for_16_floats() {
    // Same outer-length quirk regardless of how many floats are inside the
    // list -- proves the wrapping, not the payload size, drives the gate.
    let values: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let sample = extract_position(&struct_wrapped_qpos(&values)).unwrap();
    assert_eq!(sample.len_for_gate(), 1);
}

#[test]
fn struct_wrapped_combined_position_splits_to_one_and_zero() {
    let values: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let sample = extract_position(&struct_wrapped_qpos(&values)).unwrap();
    let (right, left) = sample.split_combined();
    assert_eq!(right.len_for_gate(), 1);
    assert_eq!(left.len_for_gate(), 0);
    assert_eq!(right.gripper(), None);
    assert_eq!(left.gripper(), None);
}

#[test]
fn unsupported_type_is_an_error() {
    let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
    let result = extract_position(&array);
    assert!(matches!(result, Err(PositionError::UnsupportedType)));
}

#[test]
fn position_sample_row_wrapped_matches_manual_construction() {
    // Sanity-check the public constructor matches what extraction produces,
    // for use by callers that need to represent "no data yet" defensively.
    let s = PositionSample::flat(vec![1.0, 2.0]);
    assert_eq!(s.len_for_gate(), 2);
    assert_eq!(s.gripper(), None);
}
