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

//! Rust port of `dora-openarm-classifier`.
//!
//! This crate is a pure, dora-agnostic library of the classifier's decision
//! logic (sliding-window median, arm-position extraction, gripper-gated
//! sticky success latch, rate limiting, config parsing, and a `Scorer`
//! abstraction), plus two thin binaries that adapt that logic to a dora-rs
//! node (`dora-openarm-classifier`) and to an HTTP server
//! (`dora-openarm-classifier-server`).
//!
//! Qwen3-VL (the vision-language model the upstream Python node scores
//! frames with) has no Rust, candle, or ONNX implementation. Rather than
//! silently substituting a fake score, both binaries delegate real scoring
//! to either a remote `dora-openarm-classifier-server` (`RemoteScorer`) or a
//! bundled Python sidecar process (`SidecarScorer`, see `sidecar/`). A
//! `MockScorer` exists strictly for explicit `--mock` test/dry-run use and
//! is never selected by default.

pub mod arrow_io;
pub mod config;
pub mod http_server;
pub mod median;
pub mod position;
pub mod ratelimit;
pub mod scorer;
pub mod verdict;
