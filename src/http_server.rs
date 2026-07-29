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

//! The `dora-openarm-classifier-server` HTTP surface, matching
//! `server.py:53-67` exactly: `GET /health` always `200 {"status":"healthy"}`;
//! `POST /classify` multipart with required `question`/`image` fields,
//! `200 {p_yes,p_no,score}` on success, `422` if either required field is
//! missing, `500` if the scorer backend fails. An undeclared `threshold`
//! field (which the upstream client sends but no server parameter
//! consumes) is accepted and ignored -- axum's `Multipart` extractor
//! iterates parts by name, so an unrecognized field is naturally ignored
//! without any explicit allow-list logic.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post};
use serde_json::json;

use crate::scorer::Scorer;

type SharedScorer = Arc<dyn Scorer + Send + Sync>;

/// Builds the server's axum [`Router`], generic over any [`Scorer`]
/// backend (real sidecar, remote, or -- for tests/`--mock` -- a mock).
pub fn build_router(scorer: SharedScorer) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/classify", post(classify))
        .with_state(scorer)
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "healthy"}))
}

async fn classify(
    State(scorer): State<SharedScorer>,
    mut multipart: Multipart,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let mut question: Option<String> = None;
    let mut image: Option<Vec<u8>> = None;

    loop {
        let field = multipart
            .next_field()
            .await
            .map_err(|err| validation_error(format!("failed to read multipart field: {err}")))?;
        let Some(field) = field else { break };
        match field.name() {
            Some("question") => {
                let text = field
                    .text()
                    .await
                    .map_err(|err| validation_error(format!("invalid question field: {err}")))?;
                question = Some(text);
            }
            Some("image") => {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|err| validation_error(format!("invalid image field: {err}")))?;
                image = Some(bytes.to_vec());
            }
            // Any other field (e.g. the client's inert `threshold`) is
            // accepted and ignored, matching upstream's FastAPI behavior.
            _ => {}
        }
    }

    let question = question.ok_or_else(|| validation_error("missing field: question"))?;
    let image = image.ok_or_else(|| validation_error("missing field: image"))?;

    let result = scorer.score(&image, &question).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": err.to_string()})),
        )
    })?;

    Ok(Json(json!({
        "p_yes": result.p_yes,
        "p_no": result.p_no,
        "score": result.score,
    })))
}

fn validation_error(message: impl Into<String>) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({"detail": message.into()})),
    )
}
