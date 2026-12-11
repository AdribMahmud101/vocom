use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    thread,
};

#[test]
fn forwards_prompt_and_returns_response() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let mock = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = stream.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
            if let Some(i) = request.windows(4).position(|x| x == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&request[..i]).to_lowercase();
                let size: usize = headers
                    .lines()
                    .find_map(|l| {
                        l.strip_prefix("content-length: ")
                            .and_then(|n| n.parse().ok())
                    })
                    .unwrap();
                if request.len() >= i + 4 + size {
                    break;
                }
            }
        }
        let req = String::from_utf8(request).unwrap();
        assert!(req.starts_with("POST /v1/chat/completions "));
        assert!(req.contains("hello from test"));
        let body = r#"{"choices":[{"message":{"content":"Hello back."}}]}"#;
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
    });
    let output = Command::new(env!("CARGO_BIN_EXE_fusion-llm"))
        .env("VOCOM_LLM_URL", format!("http://{address}"))
        .arg("hello from test")
        .output()
        .unwrap();
    mock.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "Hello back."
    );
}

#[test]
fn preserves_recent_conversation_for_the_next_request() {
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("history.json");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let mock = thread::spawn(move || {
        for turn in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = stream.read(&mut buf).unwrap();
                assert_ne!(n, 0);
                request.extend_from_slice(&buf[..n]);
                if let Some(i) = request.windows(4).position(|x| x == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..i]).to_lowercase();
                    let size: usize = headers
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length: ")
                                .and_then(|n| n.parse().ok())
                        })
                        .unwrap();
                    if request.len() >= i + 4 + size {
                        break;
                    }
                }
            }
            let req = String::from_utf8(request).unwrap();
            if turn == 1 {
                assert!(req.contains("My name is Ada"));
                assert!(req.contains("Hello Ada"));
                assert!(req.contains("What is my name?"));
            }
            let body = r#"{"choices":[{"message":{"content":"Hello Ada"}}]}"#;
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        }
    });
    for prompt in ["My name is Ada", "What is my name?"] {
        let result = Command::new(env!("CARGO_BIN_EXE_fusion-llm"))
            .env("VOCOM_LLM_URL", format!("http://{address}"))
            .env("VOCOM_HISTORY_FILE", &history)
            .arg(prompt)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    mock.join().unwrap();
}
