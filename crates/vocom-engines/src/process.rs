//! Cancellable subprocess execution shared by the pragmatic engine adapters.

use std::{
    ffi::OsString,
    io::Write,
    process::{Command, Output, Stdio},
    thread,
    time::Duration,
};

use vocom_core::{CancelToken, Result, VocomError};

const POLL_INTERVAL: Duration = Duration::from_millis(10);

pub(crate) fn binary_from_env(key: &str, fallback: &str) -> OsString {
    std::env::var_os(key).unwrap_or_else(|| OsString::from(fallback))
}

/// Run a short-lived engine, optionally feeding stdin. `try_wait` polling lets
/// cancellation kill the child instead of leaving model inference running in
/// the background after a barge-in.
pub(crate) fn run_cancellable(
    command: &mut Command,
    input: Option<&[u8]>,
    cancel: Option<&CancelToken>,
) -> Result<Output> {
    check_cancelled(cancel)?;
    if input.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }

    let mut child = command
        .spawn()
        .map_err(|error| VocomError::Engine(format!("could not start engine: {error}")))?;

    if let Some(input) = input {
        if check_cancelled(cancel).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(VocomError::Cancelled);
        }
        let write_result = child
            .stdin
            .take()
            .ok_or_else(|| VocomError::Engine("could not open engine stdin".into()))
            .and_then(|mut stdin| {
                stdin
                    .write_all(input)
                    .map_err(|error| VocomError::Engine(format!("stdin write failed: {error}")))?;
                Ok(())
            });
        if let Err(error) = write_result {
            let _ = child.kill();
            let output = child.wait_with_output();
            let detail = output
                .as_ref()
                .ok()
                .map(stderr_detail)
                .unwrap_or_else(|| "no engine diagnostics".into());
            return Err(VocomError::Engine(format!(
                "could not write engine stdin: {error}; {detail}"
            )));
        }
    }

    loop {
        if check_cancelled(cancel).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(VocomError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => thread::sleep(POLL_INTERVAL),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(VocomError::Engine(format!(
                    "could not wait for engine: {error}"
                )));
            }
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|error| VocomError::Engine(format!("could not collect engine output: {error}")))?;
    check_cancelled(cancel)?;
    if !output.status.success() {
        return Err(VocomError::Engine(format!(
            "engine exited {}: {}",
            output.status,
            stderr_detail(&output)
        )));
    }
    Ok(output)
}

fn check_cancelled(cancel: Option<&CancelToken>) -> Result<()> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        Err(VocomError::Cancelled)
    } else {
        Ok(())
    }
}

fn stderr_detail(output: &Output) -> String {
    let bytes = &output.stderr;
    let bytes = &bytes[..bytes.len().min(16 * 1024)];
    let text = String::from_utf8_lossy(bytes);
    let text = text.trim();
    if text.is_empty() {
        "no engine diagnostics".into()
    } else {
        text.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pre_cancelled_process_is_never_started() {
        let cancel = CancelToken::new();
        cancel.cancel();
        let result = run_cancellable(
            &mut Command::new("/definitely/missing"),
            None,
            Some(&cancel),
        );
        assert!(matches!(result, Err(VocomError::Cancelled)));
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_kills_a_running_child() {
        use std::{fs, os::unix::fs::PermissionsExt, sync::Arc, time::Instant};

        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("slow-engine");
        let marker = dir.path().join("started");
        fs::write(
            &binary,
            format!("#!/bin/sh\n: > '{}'\nsleep 10\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();

        let cancel = Arc::new(CancelToken::new());
        let worker_cancel = Arc::clone(&cancel);
        let worker = thread::spawn(move || {
            run_cancellable(
                &mut Command::new(binary),
                None,
                Some(worker_cancel.as_ref()),
            )
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !marker.exists() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(marker.exists(), "fake engine did not start");

        let started_cancel = Instant::now();
        cancel.cancel();
        let result = worker.join().unwrap();
        assert!(matches!(result, Err(VocomError::Cancelled)));
        assert!(started_cancel.elapsed() < Duration::from_secs(2));
    }
}
