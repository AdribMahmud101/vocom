use std::{
    io::{Read, Write},
    net::TcpStream,
    process::{Child, Command, Stdio},
    thread,
    time::Duration,
};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn serves_audio_probe_and_rejects_unknown_paths() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let _server = Server(
        Command::new(env!("CARGO_BIN_EXE_vocom-edge"))
            .args(["--port", &port.to_string()])
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let request = |path: &str| {
        let mut stream = (0..100)
            .find_map(|_| match TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => Some(s),
                Err(_) => {
                    thread::sleep(Duration::from_millis(20));
                    None
                }
            })
            .expect("server started");
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    };
    let page = request("/");
    assert!(page.starts_with("HTTP/1.1 200"));
    assert!(page.contains("getUserMedia"));
    assert!(request("/missing").starts_with("HTTP/1.1 404"));
}

#[cfg(unix)]
#[test]
fn accepts_a_local_wav_and_returns_the_turn_output() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let runner = dir.path().join("runner");
    fs::write(&runner, "#!/bin/sh\ncp \"$2\" \"$5\"\n").unwrap();
    fs::set_permissions(&runner, fs::Permissions::from_mode(0o700)).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let _server = Server(
        Command::new(env!("CARGO_BIN_EXE_vocom-edge"))
            .args(["--port", &port.to_string()])
            .env("VOCOM_TURN_BIN", runner)
            .env("VOCOM_ASR_MODEL", "asr")
            .env("VOCOM_TTS_MODEL", "tts")
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let mut stream = (0..100)
        .find_map(|_| match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => Some(s),
            Err(_) => {
                thread::sleep(Duration::from_millis(20));
                None
            }
        })
        .unwrap();
    let body = b"RIFF\x04\x00\x00\x00WAVE";
    write!(stream, "POST /turn HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    stream.write_all(body).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    assert!(response.starts_with(b"HTTP/1.1 200"));
    assert!(response.ends_with(body));

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(stream, "POST /turn HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://example.com\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    stream.write_all(body).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    assert!(response.starts_with(b"HTTP/1.1 403"));
}
