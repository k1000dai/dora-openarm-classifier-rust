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

//! Behavior tests for CLI/env precedence, matching `main.py:81-119` and
//! `server.py:73-84` exactly -- including the confirmed asymmetry that the
//! server binary's flags have NO environment-variable fallback at all.
#![allow(clippy::float_cmp)]

use std::collections::HashMap;

use dora_openarm_classifier_rust::config::{ConfigError, NodeConfig, ServerConfig};

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

// --- NodeConfig ---

#[test]
fn question_required_error_when_absent_from_cli_and_env() {
    let result = NodeConfig::parse(&args(&[]), &env(&[]));
    assert!(matches!(result, Err(ConfigError::MissingQuestion)));
}

#[test]
fn question_from_env_only() {
    let cfg = NodeConfig::parse(&args(&[]), &env(&[("QUESTION", "is it done?")])).unwrap();
    assert_eq!(cfg.question, "is it done?");
}

#[test]
fn question_cli_overrides_env() {
    let cfg = NodeConfig::parse(
        &args(&["--question", "cli question"]),
        &env(&[("QUESTION", "env question")]),
    )
    .unwrap();
    assert_eq!(cfg.question, "cli question");
}

#[test]
fn node_defaults_when_absent() {
    let cfg = NodeConfig::parse(&args(&["--question", "q"]), &env(&[])).unwrap();
    assert_eq!(cfg.server_url, None);
    assert_eq!(cfg.window, 5);
    assert_eq!(cfg.threshold, 0.5);
    assert_eq!(cfg.gripper_threshold, 0.2);
    assert_eq!(cfg.classify_hz, 0.0);
    assert!(!cfg.mock);
}

#[test]
fn node_env_overrides_defaults() {
    let cfg = NodeConfig::parse(
        &args(&["--question", "q"]),
        &env(&[
            ("SERVER_URL", "http://example.invalid"),
            ("WINDOW", "9"),
            ("THRESHOLD", "0.75"),
            ("GRIPPER_THRESHOLD", "0.3"),
            ("CLASSIFY_HZ", "2.0"),
        ]),
    )
    .unwrap();
    assert_eq!(cfg.server_url.as_deref(), Some("http://example.invalid"));
    assert_eq!(cfg.window, 9);
    assert_eq!(cfg.threshold, 0.75);
    assert_eq!(cfg.gripper_threshold, 0.3);
    assert_eq!(cfg.classify_hz, 2.0);
}

#[test]
fn node_cli_overrides_env_for_every_flag() {
    let cfg = NodeConfig::parse(
        &args(&[
            "--question",
            "q",
            "--server-url",
            "http://cli.invalid",
            "--window",
            "7",
            "--threshold",
            "0.9",
            "--gripper-threshold",
            "0.4",
            "--classify-hz",
            "3.5",
            "--mock",
        ]),
        &env(&[
            ("SERVER_URL", "http://env.invalid"),
            ("WINDOW", "9"),
            ("THRESHOLD", "0.75"),
            ("GRIPPER_THRESHOLD", "0.3"),
            ("CLASSIFY_HZ", "2.0"),
        ]),
    )
    .unwrap();
    assert_eq!(cfg.server_url.as_deref(), Some("http://cli.invalid"));
    assert_eq!(cfg.window, 7);
    assert_eq!(cfg.threshold, 0.9);
    assert_eq!(cfg.gripper_threshold, 0.4);
    assert_eq!(cfg.classify_hz, 3.5);
    assert!(cfg.mock);
}

#[test]
fn node_invalid_numeric_string_is_an_error() {
    let result = NodeConfig::parse(
        &args(&["--question", "q", "--window", "not-a-number"]),
        &env(&[]),
    );
    assert!(matches!(result, Err(ConfigError::InvalidValue { .. })));
}

#[test]
fn node_mock_flag_default_false_no_env_fallback() {
    let cfg = NodeConfig::parse(&args(&["--question", "q"]), &env(&[("MOCK", "true")])).unwrap();
    assert!(
        !cfg.mock,
        "--mock has no env fallback, unlike upstream flags"
    );
}

// --- ServerConfig ---

#[test]
fn server_defaults_when_absent() {
    let cfg = ServerConfig::parse(&args(&[]), &env(&[])).unwrap();
    assert_eq!(cfg.host, "127.0.0.1");
    assert_eq!(cfg.port, 8000);
    assert_eq!(cfg.model_id, None);
    assert!(!cfg.mock);
}

#[test]
fn server_ignores_env_even_when_set_confirmed_asymmetry() {
    // Upstream server.py reads no env vars at all for these flags, unlike
    // main.py. Set the matching env vars and confirm the CLI defaults win.
    let cfg = ServerConfig::parse(
        &args(&[]),
        &env(&[
            ("HOST", "10.0.0.1"),
            ("PORT", "9999"),
            ("MODEL_ID", "some/model"),
        ]),
    )
    .unwrap();
    assert_eq!(cfg.host, "127.0.0.1");
    assert_eq!(cfg.port, 8000);
    assert_eq!(cfg.model_id, None);
}

#[test]
fn server_cli_overrides() {
    let cfg = ServerConfig::parse(
        &args(&[
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--model-id",
            "org/model",
            "--mock",
        ]),
        &env(&[]),
    )
    .unwrap();
    assert_eq!(cfg.host, "0.0.0.0");
    assert_eq!(cfg.port, 9000);
    assert_eq!(cfg.model_id.as_deref(), Some("org/model"));
    assert!(cfg.mock);
}
