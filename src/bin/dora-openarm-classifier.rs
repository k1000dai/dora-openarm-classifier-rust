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

//! Dora adapter for the classifier node. Thin by design: all decision
//! logic (median, position extraction, verdict/latch, rate limiting,
//! config parsing, scoring) lives in the library; this binary only pumps
//! the dora event stream and prints the same console banner upstream does.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use dora_node_api::dora_core::config::DataId;
use dora_node_api::{DoraNode, Event, MetadataParameters, Parameter};

use dora_openarm_classifier_rust::arrow_io::{build_result_output, extract_image_bytes};
use dora_openarm_classifier_rust::config::NodeConfig;
use dora_openarm_classifier_rust::median::numpy_median;
use dora_openarm_classifier_rust::position::{PositionSample, extract_position};
use dora_openarm_classifier_rust::ratelimit::{RateLimiter, SystemClock};
use dora_openarm_classifier_rust::scorer::Scorer;
use dora_openarm_classifier_rust::scorer::mock::MockScorer;
use dora_openarm_classifier_rust::scorer::remote::RemoteScorer;
use dora_openarm_classifier_rust::scorer::sidecar::SidecarScorer;
use dora_openarm_classifier_rust::verdict::LatchState;

fn default_sidecar_script() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/sidecar/main.py"))
}

fn sidecar_python() -> String {
    std::env::var("DORA_OPENARM_CLASSIFIER_SIDECAR_PYTHON")
        .unwrap_or_else(|_| "python3".to_string())
}

fn sidecar_script() -> PathBuf {
    std::env::var("DORA_OPENARM_CLASSIFIER_SIDECAR_SCRIPT")
        .map_or_else(|_| default_sidecar_script(), PathBuf::from)
}

fn build_scorer(config: &NodeConfig) -> eyre::Result<Arc<dyn Scorer + Send + Sync>> {
    if config.mock {
        println!("Loading mock scorer (--mock, test/dry-run only) ...");
        return Ok(Arc::new(MockScorer));
    }

    if let Some(server_url) = &config.server_url {
        println!("Connecting to server: {server_url}");
        let remote = RemoteScorer::new(server_url.clone(), config.threshold);
        if let Err(error) = remote.health_check() {
            println!("Cannot connect to server: {server_url}: {error}");
            println!("Make sure server is running: dora-openarm-classifier-server");
            return Err(eyre::eyre!(error));
        }
        return Ok(Arc::new(remote));
    }

    println!("Loading Qwen3-VL (bundled Python sidecar) ...");
    let sidecar = SidecarScorer::spawn(&sidecar_python(), &sidecar_script(), None)?;
    Ok(Arc::new(sidecar))
}

fn dora_metadata(
    result: &dora_openarm_classifier_rust::arrow_io::ResultMetadata,
) -> MetadataParameters {
    let mut metadata = MetadataParameters::new();
    metadata.insert(
        "verdict".to_string(),
        Parameter::String(result.verdict.to_string()),
    );
    metadata.insert(
        "frame".to_string(),
        Parameter::Integer(i64::from(result.frame)),
    );
    metadata
}

fn main() -> eyre::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env: HashMap<String, String> = std::env::vars().collect();
    let config = NodeConfig::parse(&args, &env)?;

    let scorer = build_scorer(&config)?;

    println!("Ready:");
    println!("  window: {}", config.window);
    println!("  threshold: {:.0}%", config.threshold * 100.0);
    println!("  question: {}", config.question);

    let mut score_window: VecDeque<f64> = VecDeque::with_capacity(config.window.max(1));
    let mut last_right: Option<PositionSample> = None;
    let mut last_left: Option<PositionSample> = None;
    let mut latch = LatchState::default();
    let mut rate_limiter = RateLimiter::new(config.classify_hz, SystemClock::new());
    let mut frame: u32 = 0;

    let (mut node, mut events) = DoraNode::init_from_env()?;

    while let Some(event) = events.recv() {
        let Event::Input { id, data, .. } = event else {
            continue;
        };

        match id.as_str() {
            "position" => {
                if let Ok(sample) = extract_position(&data) {
                    let (right, left) = sample.split_combined();
                    last_right = Some(right);
                    last_left = Some(left);
                }
            }
            "position_right" => {
                if let Ok(sample) = extract_position(&data) {
                    last_right = Some(sample);
                }
            }
            "position_left" => {
                if let Ok(sample) = extract_position(&data) {
                    last_left = Some(sample);
                }
            }
            "image" => {
                if !rate_limiter.allow() {
                    continue;
                }
                let Ok(image_bytes) = extract_image_bytes(&data) else {
                    continue;
                };
                let score = match scorer.score(&image_bytes, &config.question) {
                    Ok(result) => result.score,
                    Err(error) => {
                        println!("ERROR: scoring failed: {error}");
                        continue;
                    }
                };

                score_window.push_back(score);
                while score_window.len() > config.window.max(1) {
                    score_window.pop_front();
                }
                let contiguous = score_window.make_contiguous();
                let agg = numpy_median(contiguous);

                let outcome = latch.compute(
                    agg,
                    config.threshold,
                    config.gripper_threshold,
                    last_right.as_ref(),
                    last_left.as_ref(),
                );

                frame += 1;
                let grip_info = outcome.grip_info.map_or_else(String::new, |grip| {
                    format!(
                        "  grip(r={:+.2} l={:+.2} {})",
                        grip.gr,
                        grip.gl,
                        if grip.open { "OPEN" } else { "closed" }
                    )
                });
                println!(
                    "frame {frame:03}  P_yes={:5.1}%  window_median={:5.1}%{grip_info}  -> {}",
                    score * 100.0,
                    agg * 100.0,
                    outcome.verdict.as_str()
                );

                let (array, metadata) = build_result_output(agg, outcome.verdict, frame);
                node.send_output(
                    DataId::from("result".to_string()),
                    dora_metadata(&metadata),
                    array,
                )?;
            }
            _ => {}
        }
    }

    Ok(())
}
