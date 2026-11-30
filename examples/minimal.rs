//! P0 smoke gate (SPEC.md §6): scripted frames through the pipeline —
//! state machine, adaptive VAD turn, barge-in pause→cut, clean finish.

use vocom_core::{Event, Pipeline, PipelineConfig, State};

fn loud() -> Vec<i16> {
    vec![9000; 882]
}
fn silence() -> Vec<i16> {
    vec![0; 882]
}

fn main() {
    let mut p = Pipeline::new(PipelineConfig::default());

    // Lifecycle.
    assert_eq!(p.start(), vec![Event::StateChanged(State::Listening)]);

    // 60 idle frames: adaptive noise floor settles, no false trigger
    // (proven constants — the startup false-trigger bug is fixed by init_noise).
    for _ in 0..60 {
        assert!(p.on_audio_in(&silence()).is_empty());
    }

    // User speaks 600 ms, then 800 ms of silence → exactly one confirmed turn.
    for _ in 0..30 {
        p.on_audio_in(&loud());
    }
    let mut ended = false;
    for _ in 0..40 {
        for e in p.on_audio_in(&silence()) {
            if matches!(e, Event::TurnEnded { .. }) {
                ended = true;
            }
        }
    }
    assert!(ended, "turn must end after silence");
    assert_eq!(p.state(), State::Thinking);
    let _captured = p.take_turn_pcm();
    p.record_user("hello vocom");

    // Host ran the engines (P4); now plays a reply.
    let ev = p.announce_reply("Hello, this is the Vocom native core speaking now.");
    assert_eq!(p.state(), State::Speaking);
    assert!(ev.iter().any(|e| matches!(e, Event::ReplyStarted { .. })));

    // Barge-in: first loud frame flushes playback (mechanical budget <150 ms).
    let ev = p.on_audio_in(&loud());
    assert!(ev.iter().any(|e| matches!(e, Event::FlushPlayback)));
    assert_eq!(p.state(), State::PausedSpeaking);

    // Speech continues past confirm_ms → Cut; context truncated to played text.
    let mut cut = false;
    for _ in 0..20 {
        for e in p.on_audio_in(&loud()) {
            if matches!(e, Event::InterruptionConfirmed { .. }) {
                cut = true;
            }
        }
    }
    assert!(cut, "confirmed speech must cut the reply");
    assert_eq!(p.state(), State::Listening);
    assert_eq!(p.history().len(), 1);

    // Uninterrupted reply keeps the full text in context.
    p.record_user("second turn");
    p.announce_reply("Second reply played in full.");
    let ev = p.on_reply_finished();
    assert!(ev.iter().any(|e| matches!(e, Event::ReplyFinished)));
    assert_eq!(p.state(), State::Listening);
    assert_eq!(p.history()[1].assistant, "Second reply played in full.");

    assert_eq!(p.shutdown(), vec![Event::StateChanged(State::Idle)]);
    println!("P0 SMOKE PASS: state machine + adaptive VAD + barge-in semantics OK");
}
