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

//! Golden tests for `RemoteScorer`'s multipart request shape and response
//! handling, matching `main.py:58-73` exactly. Uses a minimal hand-rolled
//! `std::net::TcpListener` capture server rather than pulling in a new
//! dev-dependency, since this repo has no prior HTTP-testing precedent to
//! follow.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use dora_openarm_classifier_rust::scorer::remote::RemoteScorer;
use dora_openarm_classifier_rust::scorer::{Scorer, ScorerError};

struct CapturedRequest {
    request_line: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn read_request(stream: &mut TcpStream) -> CapturedRequest {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let n = stream.read(&mut chunk).expect("read request headers");
        assert!(n != 0, "connection closed before headers completed");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or_default().to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut chunk).expect("read request body");
        assert!(n != 0, "connection closed before body completed");
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);

    CapturedRequest {
        request_line,
        headers,
        body,
    }
}

struct MultipartPart {
    headers: HashMap<String, String>,
    content: Vec<u8>,
}

fn extract_boundary(content_type: &str) -> String {
    let marker = "boundary=";
    let idx = content_type
        .find(marker)
        .expect("multipart Content-Type must declare a boundary");
    content_type[idx + marker.len()..]
        .trim()
        .trim_matches('"')
        .to_string()
}

fn parse_multipart(content_type: &str, body: &[u8]) -> Vec<MultipartPart> {
    let boundary = extract_boundary(content_type);
    let delimiter = format!("--{boundary}").into_bytes();

    let mut boundary_positions = Vec::new();
    let mut search_start = 0;
    while let Some(pos) = find_subslice(&body[search_start..], &delimiter) {
        boundary_positions.push(search_start + pos);
        search_start += pos + delimiter.len();
    }

    let mut parts = Vec::new();
    for window in boundary_positions.windows(2) {
        let start = window[0] + delimiter.len();
        let end = window[1];
        let mut segment = &body[start..end];
        if let Some(stripped) = segment.strip_prefix(b"\r\n") {
            segment = stripped;
        }
        if let Some(stripped) = segment.strip_suffix(b"\r\n") {
            segment = stripped;
        }
        let Some(hdr_end) = find_subslice(segment, b"\r\n\r\n") else {
            continue;
        };
        let header_text = String::from_utf8_lossy(&segment[..hdr_end]).to_string();
        let content = segment[hdr_end + 4..].to_vec();
        let mut headers = HashMap::new();
        for line in header_text.lines() {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        parts.push(MultipartPart { headers, content });
    }
    parts
}

fn part_named<'a>(parts: &'a [MultipartPart], name: &str) -> &'a MultipartPart {
    let needle = format!("name=\"{name}\"");
    parts
        .iter()
        .find(|p| {
            p.headers
                .get("content-disposition")
                .is_some_and(|cd| cd.contains(&needle))
        })
        .unwrap_or_else(|| panic!("no multipart part named {name}"))
}

/// Spawns a one-shot capture server that records exactly one request and
/// replies with `status_line`/`response_body`, then closes.
fn spawn_capture_server(
    status_line: &'static str,
    response_body: &'static str,
) -> (String, mpsc::Receiver<CapturedRequest>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept one connection");
        let request = read_request(&mut stream);
        let response = format!(
            "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            response_body.len(),
            response_body
        );
        stream.write_all(response.as_bytes()).unwrap();
        stream.flush().unwrap();
        let _ = tx.send(request);
    });
    (format!("http://{addr}"), rx)
}

#[test]
fn classify_request_has_exact_multipart_fields() {
    let (url, rx) = spawn_capture_server("200 OK", r#"{"p_yes":0.8,"p_no":0.2,"score":0.8}"#);
    let scorer = RemoteScorer::new(url, 0.5);

    let image_bytes = vec![0xFFu8, 0xD8, 0xFF, 0x01, 0x02, 0x03];
    let result = scorer.score(&image_bytes, "is it done?").unwrap();
    assert!((result.score - 0.8).abs() < f64::EPSILON);

    let request = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.request_line, "POST /classify HTTP/1.1");
    let content_type = request.headers.get("content-type").unwrap();
    assert!(content_type.starts_with("multipart/form-data"));

    let parts = parse_multipart(content_type, &request.body);

    let question_part = part_named(&parts, "question");
    assert_eq!(question_part.content, b"is it done?");

    let threshold_part = part_named(&parts, "threshold");
    let threshold_value: f64 = String::from_utf8(threshold_part.content.clone())
        .unwrap()
        .parse()
        .unwrap();
    assert!((threshold_value - 0.5).abs() < f64::EPSILON);

    let image_part = part_named(&parts, "image");
    let disposition = image_part.headers.get("content-disposition").unwrap();
    assert!(disposition.contains("filename=\"image.jpeg\""));
    let image_content_type = image_part.headers.get("content-type").unwrap();
    assert_eq!(image_content_type, "image/jpeg");
    assert_eq!(image_part.content, image_bytes);
}

#[test]
fn non_200_response_is_an_http_error() {
    let (url, _rx) = spawn_capture_server("500 Internal Server Error", "boom");
    let scorer = RemoteScorer::new(url, 0.5);
    let result = scorer.score(&[1, 2, 3], "q");
    match result {
        Err(ScorerError::Http { status, body }) => {
            assert_eq!(status, 500);
            assert_eq!(body, "boom");
        }
        other => panic!("expected Http error, got {other:?}"),
    }
}

#[test]
fn missing_score_key_is_an_error_not_a_panic() {
    let (url, _rx) = spawn_capture_server("200 OK", r#"{"p_yes":0.8,"p_no":0.2}"#);
    let scorer = RemoteScorer::new(url, 0.5);
    let result = scorer.score(&[1, 2, 3], "q");
    assert!(matches!(result, Err(ScorerError::MissingField(_))));
}

#[test]
fn health_check_treats_any_reachable_response_as_ok_even_non_2xx() {
    let (url, _rx) = spawn_capture_server("404 Not Found", "{}");
    let scorer = RemoteScorer::new(url, 0.5);
    assert!(scorer.health_check().is_ok());
}

#[test]
fn health_check_fails_on_transport_error() {
    // Bind and immediately drop, to get a port nothing is listening on.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let scorer = RemoteScorer::new(format!("http://{addr}"), 0.5);
    assert!(matches!(
        scorer.health_check(),
        Err(ScorerError::Transport(_))
    ));
}
