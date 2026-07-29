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

//! Standalone classification server, matching `server.py:70-100`: loads
//! the model once (here, spawns the bundled Python sidecar once) and
//! serves `/health` + `/classify` over HTTP so `dora-openarm-classifier`
//! doesn't have to hold the model in memory itself. No mock backend is
//! ever selected unless `--mock` is passed explicitly.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use dora_openarm_classifier_rust::config::ServerConfig;
use dora_openarm_classifier_rust::http_server::build_router;
use dora_openarm_classifier_rust::scorer::Scorer;
use dora_openarm_classifier_rust::scorer::mock::MockScorer;
use dora_openarm_classifier_rust::scorer::sidecar::SidecarScorer;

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

fn build_scorer(config: &ServerConfig) -> eyre::Result<Arc<dyn Scorer + Send + Sync>> {
    if config.mock {
        println!("Loading mock scorer (--mock, test/dry-run only) ...");
        return Ok(Arc::new(MockScorer));
    }

    println!("Loading model...");
    let sidecar = SidecarScorer::spawn(
        &sidecar_python(),
        &sidecar_script(),
        config.model_id.as_deref(),
    )?;
    println!("Ready!");
    Ok(Arc::new(sidecar))
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env: HashMap<String, String> = std::env::vars().collect();
    let config = ServerConfig::parse(&args, &env)?;

    let scorer = build_scorer(&config)?;
    let app = build_router(scorer);

    let listener = tokio::net::TcpListener::bind((config.host.as_str(), config.port)).await?;
    println!("Listening on http://{}", listener.local_addr()?);
    axum::serve(listener, app).await?;

    Ok(())
}
