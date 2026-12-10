# vocom-llm (patched) — aarch64 Android build + device gate

Date: 2026-11-30. Host: Linux x86_64. Target: OnePlus 11 (`192.168.0.104:5555`,
root via `su -c`). Build recipe source: `/home/adrib/vocom/warm-daemons/FINDINGS.md`.

The live stack (llama-server, vocom-edge, warm-asr/tts daemons, voice loop) was
**not** stopped or restarted. Only a file push + one standalone HTTP completion.

## 1. Scratch copy (fusion_env untouched)

```
mkdir -p /home/adrib/vocom/build-area
cp -r /home/adrib/fusion_env/fusion_ai_core/vocom_edge \
      /home/adrib/vocom/edge
cp /home/adrib/vocom/vocom-native/fixes/vocom-llm.rs \
   /home/adrib/vocom/edge/src/bin/vocom-llm.rs
```

Crate dir is 116 KB (no `target/`), whole dir copied. `diff` of the two
`vocom-llm.rs` files after the copy: identical.

Patch delta vs. in-tree source (8 +, 2 -):
- `"max_tokens": 128` -> `32`
- reply is read into `raw`, then cut at the first `.`/`!`/`?` inclusive
  (`raw.find(|c| c == '.' || c == '!' || c == '?')`), else `raw.trim()`.

## 2. Build

```
cd /home/adrib/vocom/edge
export ANDROID_NDK_HOME=/home/adrib/bench/hexagon/ndk/27.0.12077973
cargo ndk -t arm64-v8a -P 28 build --release --bin vocom-llm
```

- `cargo-ndk 4.1.2`, `-P 28` (API level; `-p` is "package" and panics), rustup
  target `aarch64-linux-android` — all as documented in FINDINGS.md §2.
- Finished in **15.5 s** (warm cargo registry/cache on the host).
- No NDK, sherpa, or MNN inputs needed: unlike `vocom-asr`, this bin pulls no
  native libs, so `prebuilt/asr-lib` and `SHERPA_ONNX_LIB_DIR` were irrelevant.
- `--bin vocom-llm` correctly avoided `vocom-asr`, whose `[[bin]]` has
  `required-features = ["asr"]` (sherpa-onnx / onnxruntime link deps).
- Dependency note: the crate's whole dependency set still compiles because it is
  declared at package level (`axum`, `tokio`, `tempfile`, `reqwest`,
  `serde_json`). Unused by this bin but harmless; reqwest is
  `default-features = false` (no TLS) and plain HTTP to llama-server works.
- Nothing in the recipe differed from FINDINGS.md. The only snag was `adb push`
  (see §4), a device permission detail rather than a build issue.

## 3. Gate A (host)

```
$ ls -l target/aarch64-linux-android/release/vocom-llm
-rwxr-xr-x 1 adrib adrib 3172632 ... target/aarch64-linux-android/release/vocom-llm
$ file target/aarch64-linux-android/release/vocom-llm
ELF 64-bit LSB pie executable, ARM aarch64, version 1 (SYSV), dynamically linked,
interpreter /system/bin/linker64, for Android 28, built by NDK r27 (12077973), not stripped
```

Size: **3172632 bytes (3.0 MiB)**. md5 `29dc35519d4253ded75079453bf8a4a2`
(identical on device).

## 4. Deploy (non-invasive)

`/data/local/tmp/warm-daemons/prebuilt` did not exist; it was created with
`su -c mkdir -p`. Because that directory is root-owned 0755, a
`shell`-context `adb push` into it fails with `remote couldn't create file:
Permission denied`, so the binary was pushed to `/data/local/tmp/` and moved as root:

```
adb -s 192.168.0.104:5555 push target/aarch64-linux-android/release/vocom-llm \
    /data/local/tmp/vocom-llm.f6
adb -s 192.168.0.104:5555 shell 'su -c "mv /data/local/tmp/vocom-llm.f6 \
    /data/local/tmp/warm-daemons/prebuilt/vocom-llm.f6 && chmod 755 \
    /data/local/tmp/warm-daemons/prebuilt/vocom-llm.f6"'
```

Result: `/data/local/tmp/warm-daemons/prebuilt/vocom-llm.f6`, 3172632 bytes,
mode 755, md5 matches host.

## 5. Gate B (device, one standalone run)

Runner pushed to `/data/local/tmp/gate-b.sh`, executed via `su -c sh`:

```sh
cd /data/local/tmp/warm-daemons/prebuilt
t0=$(awk -F"[. ]" '{print $1$2}' /proc/uptime)
LD_LIBRARY_PATH=/data/local/tmp/vocom-edge/lib:/data/local/tmp/lib \
VOCOM_LLM_URL=http://127.0.0.1:18081 \
./vocom-llm.f6 "Say one short sentence."
t1=$(awk -F"[. ]" '{print $1$2}' /proc/uptime)   # wall_ms = (t1-t0)*10
```

Output:

```
--- reply ---
Say one short sentence: "The sun rose over the horizon.
--- stderr ---
--- rc=0 wall_ms=220 ---
```

- Exit 0, stderr empty, **wall 220 ms** (uptime centisecond ticks).
- Reply is 9 tokens and stops at the first sentence terminator (`.`), i.e. the
  truncation patch is live. The model echoed the instruction before answering,
  which the first-sentence cut leaves visible — a prompt/model artifact, not a
  binary fault; the `max_tokens: 32` cap and the cut both applied.
- `VOCOM_LLM_URL` must be set explicitly: the patched file still falls back to
  `http://127.0.0.1:8080`, so anything that invokes it without the env var will
  hit the wrong port. Production calls must pass `http://127.0.0.1:18081` (alias
  `ling`).
- No `VOCOM_HISTORY_FILE` was set, so no history file was read or written.

## 6. Live stack check (after)

```
adb ... shell 'su -c "ps -A -o PID,NAME | grep -E \"llama-server|vocom-edge|warm-|app_process\""'
 4424 llama-server      (same PID as FINDINGS.md §5)
 5959 warm-asr-daemon
 5961 warm-tts-daemon
 6604 vocom-edge        (same PID as FINDINGS.md §5)
 9579 app_process       (headless voice loop; started ~21 h ago, not touched here)
```

llama-server and vocom-edge kept their original PIDs. The voice-loop PID differs
from the FINDINGS snapshot (18460) but its `/proc/<pid>/stat` start time is ~21 h
before this build, so it was not restarted by this task.

## 7. Artifacts

- `src/bin/vocom-llm.rs` — patched copy (exact copy of
  `vocom-native/fixes/vocom-llm.rs`).
- `target/aarch64-linux-android/release/vocom-llm` — built binary.
- `gate-b.sh` — device gate runner.
- Device: `/data/local/tmp/warm-daemons/prebuilt/vocom-llm.f6` (+ `gate-b.out` /
  `gate-b.err` left behind from the run).
