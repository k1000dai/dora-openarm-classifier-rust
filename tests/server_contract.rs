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

//! Contract tests for the axum server app, matching `server.py:53-67`
//! exactly -- including that an undeclared `threshold` field must be
//! accepted and ignored, never a `422`.

use std::sync::Arc;

use dora_openarm_classifier_rust::http_server::build_router;
use dora_openarm_classifier_rust::scorer::mock::MockScorer;
use dora_openarm_classifier_rust::scorer::{ScoreResult, Scorer, ScorerError};

async fn spawn_test_server_with(scorer: Arc<dyn Scorer + Send + Sync>) -> String {
    let app = build_router(scorer);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn spawn_test_server() -> String {
    spawn_test_server_with(Arc::new(MockScorer)).await
}

struct AlwaysFailsScorer;

impl Scorer for AlwaysFailsScorer {
    fn score(&self, _image_bytes: &[u8], _question: &str) -> Result<ScoreResult, ScorerError> {
        Err(ScorerError::Other("scorer backend failed".to_string()))
    }
}

#[tokio::test]
async fn health_returns_200_and_healthy_status() {
    let base = spawn_test_server().await;
    let response = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["status"], "healthy");
}

#[tokio::test]
async fn classify_with_question_and_image_returns_200_with_score_fields() {
    let base = spawn_test_server().await;
    let form = reqwest::multipart::Form::new()
        .text("question", "is it done?")
        .part(
            "image",
            reqwest::multipart::Part::bytes(vec![1, 2, 3])
                .file_name("image.jpeg")
                .mime_str("image/jpeg")
                .unwrap(),
        );
    let response = reqwest::Client::new()
        .post(format!("{base}/classify"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    assert!(body["p_yes"].is_number());
    assert!(body["p_no"].is_number());
    assert!(body["score"].is_number());
}

#[tokio::test]
async fn classify_accepts_and_ignores_undeclared_threshold_field() {
    let base = spawn_test_server().await;
    let form = reqwest::multipart::Form::new()
        .text("question", "is it done?")
        .text("threshold", "0.5")
        .part(
            "image",
            reqwest::multipart::Part::bytes(vec![1, 2, 3])
                .file_name("image.jpeg")
                .mime_str("image/jpeg")
                .unwrap(),
        );
    let response = reqwest::Client::new()
        .post(format!("{base}/classify"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        200,
        "an extra threshold field must not be rejected"
    );
}

#[tokio::test]
async fn classify_missing_question_is_422() {
    let base = spawn_test_server().await;
    let form = reqwest::multipart::Form::new().part(
        "image",
        reqwest::multipart::Part::bytes(vec![1, 2, 3])
            .file_name("image.jpeg")
            .mime_str("image/jpeg")
            .unwrap(),
    );
    let response = reqwest::Client::new()
        .post(format!("{base}/classify"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 422);
}

#[tokio::test]
async fn classify_scorer_error_is_500() {
    let base = spawn_test_server_with(Arc::new(AlwaysFailsScorer)).await;
    let form = reqwest::multipart::Form::new()
        .text("question", "is it done?")
        .part(
            "image",
            reqwest::multipart::Part::bytes(vec![1, 2, 3])
                .file_name("image.jpeg")
                .mime_str("image/jpeg")
                .unwrap(),
        );
    let response = reqwest::Client::new()
        .post(format!("{base}/classify"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 500);
}

#[tokio::test]
async fn classify_missing_image_is_422() {
    let base = spawn_test_server().await;
    let form = reqwest::multipart::Form::new().text("question", "is it done?");
    let response = reqwest::Client::new()
        .post(format!("{base}/classify"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 422);
}
