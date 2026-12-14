//! Pipeline state machine (SPEC.md §2). Engine execution is Phase 4; this
//! scaffold implements the state graph, adaptive VAD, barge-in decisions and
//! played-text history truncation — the parts already proven on-device.

use crate::bargein::{truncate_played_text, BargeinConfig, BargeinDecision, BargeinTracker};
use crate::frames::{Event, State, DEFAULT_RATE, FRAME_MS};
use crate::traits::{CancelToken, Turn, Vad, VadEvent};
use crate::turn::{AdaptiveVad, TurnConfig};

/// Proven quiet-gate re-arm window (PROVEN_CONTRACT.md: 700 ms).
const QUIET_GATE_MS: u32 = 700;

#[derive(Clone, Debug)]
pub struct PipelineConfig {
    pub turn: TurnConfig,
    pub bargein: BargeinConfig,
    pub frame_ms: u32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            turn: TurnConfig::default(),
            bargein: BargeinConfig::default(),
            frame_ms: FRAME_MS,
        }
    }
}

pub struct Pipeline {
    state: State,
    frame_ms: u32,
    vad: AdaptiveVad,
    bargein: BargeinTracker,
    history: Vec<Turn>,
    capturing: bool,
    speech_ms: u32,
    /// Captured post-AEC PCM of the turn in flight (Listening).
    turn_pcm: Vec<i16>,
    /// The reply being played, and how much of it has been heard.
    reply: Option<String>,
    played_ms: u32,
    total_ms: u32,
    /// P2 quiet-gate re-arm: after a reply, ignore VAD until the mic stays
    /// quiet for `QUIET_GATE_MS`.
    quiet_gate: bool,
    quiet_ms: u32,
    /// Cancel token for the in-flight turn (P4).
    cancel: CancelToken,
}

impl Pipeline {
    pub fn new(cfg: PipelineConfig) -> Self {
        let frame_ms = cfg.frame_ms.max(1);
        Self {
            state: State::Idle,
            frame_ms,
            vad: AdaptiveVad::new(cfg.turn, frame_ms),
            bargein: BargeinTracker::new(cfg.bargein),
            history: Vec::new(),
            capturing: false,
            speech_ms: 0,
            turn_pcm: Vec::new(),
            reply: None,
            played_ms: 0,
            total_ms: 0,
            quiet_gate: false,
            quiet_ms: 0,
            cancel: CancelToken::new(),
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn history(&self) -> &[Turn] {
        &self.history
    }

    /// Captured turn audio (post-AEC PCM) for the host to run through ASR.
    pub fn take_turn_pcm(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.turn_pcm)
    }

    pub fn start(&mut self) -> Vec<Event> {
        self.state = State::Listening;
        self.quiet_gate = false;
        self.quiet_ms = 0;
        self.cancel = CancelToken::new();
        vec![Event::StateChanged(State::Listening)]
    }

    pub fn shutdown(&mut self) -> Vec<Event> {
        self.state = State::Idle;
        vec![Event::StateChanged(State::Idle)]
    }

    /// One post-AEC mic frame. The host owns audio I/O + AEC (SPEC.md §5);
    /// the returned events are the host's to-do list.
    pub fn on_audio_in(&mut self, pcm: &[i16]) -> Vec<Event> {
        let mut out = Vec::new();
        match self.state {
            State::Idle => {}
            State::Thinking => {
                // P4: barge-in during Thinking. Reuse the barge-in tracker's
                // pause/cut/resume timing; no playback to flush here.
                let loud = self.vad.frame_is_loud(pcm);
                match self.bargein.feed(self.frame_ms, loud) {
                    BargeinDecision::Ignore => {}
                    BargeinDecision::Pause => {}
                    BargeinDecision::Cut => {
                        self.cancel.cancel();
                        let kept = self.truncate_reply();
                        if self.reply.is_some() {
                            self.record_assistant(&kept);
                            self.reply = None;
                            self.played_ms = 0;
                            self.total_ms = 0;
                        }
                        self.state = State::Listening;
                        out.push(Event::InterruptionConfirmed { kept });
                        out.push(Event::StateChanged(State::Listening));
                    }
                    BargeinDecision::Resume => {
                        out.push(Event::InterruptionRecovered);
                    }
                }
            }
            State::Listening => {
                // P2 quiet-gate re-arm: after a reply, do not arm VAD until
                // the mic stays below max(0.02, noise*3) for 700 ms.
                if self.quiet_gate {
                    if self.vad.is_quiet(pcm) {
                        self.quiet_ms += self.frame_ms;
                    } else {
                        self.quiet_ms = 0;
                    }
                    if self.quiet_ms >= QUIET_GATE_MS {
                        self.quiet_gate = false;
                        self.quiet_ms = 0;
                    }
                    return out;
                }
                match self.vad.feed(pcm) {
                VadEvent::SpeechStart => {
                    self.capturing = true;
                    self.speech_ms = self.frame_ms;
                    self.turn_pcm.clear();
                    // TODO(P2): prepend the 80 ms pre-roll buffer.
                    self.turn_pcm.extend_from_slice(pcm);
                }
                VadEvent::None => {
                    if self.capturing {
                        self.speech_ms += self.frame_ms;
                        self.turn_pcm.extend_from_slice(pcm);
                    }
                }
                VadEvent::SpeechEnd => {
                    self.capturing = false;
                    self.bargein.reset();
                    self.cancel = CancelToken::new();
                    self.state = State::Thinking;
                    out.push(Event::TurnEnded {
                        speech_ms: self.speech_ms,
                    });
                    out.push(Event::StateChanged(State::Thinking));
                }
                }
            },
            State::Speaking | State::PausedSpeaking => {
                // Full duplex: VAD stays hot on the AEC-cleaned stream.
                let loud = self.vad.frame_is_loud(pcm);
                match self.bargein.feed(self.frame_ms, loud) {
                    BargeinDecision::Ignore => {}
                    BargeinDecision::Pause => {
                        if self.state == State::Speaking {
                            self.state = State::PausedSpeaking;
                            out.push(Event::FlushPlayback);
                        }
                    }
                    BargeinDecision::Cut => {
                        self.cancel.cancel();
                        let kept = self.truncate_reply();
                        self.record_assistant(&kept);
                        self.reply = None;
                        self.played_ms = 0;
                        self.total_ms = 0;
                        self.state = State::Listening;
                        out.push(Event::InterruptionConfirmed { kept });
                        out.push(Event::StateChanged(State::Listening));
                    }
                    BargeinDecision::Resume => {
                        self.state = State::Speaking;
                        out.push(Event::InterruptionRecovered);
                        out.push(Event::ResumePlayback);
                        // TODO(P2): quiet-gate re-arm (proven HeadlessVoice
                        // fix) before trusting VAD again after resume.
                    }
                }
            }
        }
        out
    }

    /// Host ran ASR → record the user text before the LLM call.
    pub fn record_user(&mut self, text: &str) {
        self.history.push(Turn {
            user: text.to_string(),
            assistant: String::new(),
        });
    }

    /// Host finished ASR+LLM+TTS and begins playing the reply.
    pub fn announce_reply(&mut self, text: &str) -> Vec<Event> {
        self.reply = Some(text.to_string());
        self.played_ms = 0;
        self.total_ms = 0;
        self.bargein.reset();
        self.state = State::Speaking;
        vec![
            Event::StateChanged(State::Speaking),
            Event::ReplyStarted {
                rate: DEFAULT_RATE,
            },
        ]
    }

    /// Append a streaming reply chunk to the in-flight reply text (P4
    /// streaming path). The host reports playback progress separately via
    /// [`Self::on_playback_progress`].
    pub fn reply_chunk(&mut self, text: &str) {
        match &mut self.reply {
            Some(existing) => {
                if !existing.is_empty() && !text.is_empty() {
                    existing.push(' ');
                }
                existing.push_str(text);
            }
            None => self.reply = Some(text.to_string()),
        }
    }

    /// Alias for the streaming reply path.
    pub fn on_reply_chunk(&mut self, text: &str) {
        self.reply_chunk(text);
    }

    /// Host progress report from the playback clock — drives truncation math.
    pub fn on_playback_progress(&mut self, played_ms: u32, total_ms: u32) {
        self.played_ms = played_ms;
        self.total_ms = total_ms;
    }

    /// The reply finished uninterrupted — full text enters the context.
    pub fn on_reply_finished(&mut self) -> Vec<Event> {
        if let Some(text) = self.reply.take() {
            self.record_assistant(&text);
        }
        self.state = State::Listening;
        self.quiet_gate = true;
        self.quiet_ms = 0;
        vec![Event::ReplyFinished, Event::StateChanged(State::Listening)]
    }

    /// Cancel token for the in-flight turn (P4). Shared (cloned) so the host
    /// and the pipeline observe the same flag.
    pub fn cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    /// Alias for [`Self::cancel_token`].
    pub fn turn_cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    /// Alias for [`Self::cancel_token`].
    pub fn current_cancel_token(&self) -> CancelToken {
        self.cancel.clone()
    }

    fn record_assistant(&mut self, text: &str) {
        if let Some(last) = self.history.last_mut() {
            last.assistant = text.to_string();
        }
    }

    fn truncate_reply(&self) -> String {
        match (&self.reply, self.total_ms) {
            (Some(t), n) if n > 0 => truncate_played_text(t, self.played_ms as f64 / n as f64),
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_gate_rearm() {
        let mut p = Pipeline::new(PipelineConfig::default());
        p.start();
        for _ in 0..60 {
            p.on_audio_in(&vec![0i16; 882]);
        }
        p.record_user("hi");
        p.announce_reply("one two three four");
        p.on_playback_progress(100, 200);
        let ev = p.on_reply_finished();
        assert!(ev.iter().any(|e| matches!(e, Event::ReplyFinished)));

        // Immediately loud: must not start a turn while the quiet gate is armed.
        for _ in 0..5 {
            assert!(p.on_audio_in(&vec![9000i16; 882]).is_empty());
        }

        // 700 ms of quiet re-arms listening.
        for _ in 0..35 {
            p.on_audio_in(&vec![0i16; 882]);
        }

        // Now a real turn can be captured and ended.
        for _ in 0..3 {
            p.on_audio_in(&vec![9000i16; 882]);
        }
        let mut ended = false;
        for _ in 0..40 {
            for e in p.on_audio_in(&vec![0i16; 882]) {
                if matches!(e, Event::TurnEnded { .. }) {
                    ended = true;
                }
            }
        }
        assert!(ended, "turn must end after quiet-gate re-arm");
    }

    #[test]
    fn streaming_reply_truncation_on_bargein() {
        let mut p = Pipeline::new(PipelineConfig::default());
        p.start();
        for _ in 0..60 {
            p.on_audio_in(&vec![0i16; 882]);
        }
        p.record_user("hi");
        p.announce_reply("one two three four");
        p.on_playback_progress(10, 20);
        p.reply_chunk("five six");

        let mut cut = false;
        for _ in 0..20 {
            for e in p.on_audio_in(&vec![9000i16; 882]) {
                if matches!(e, Event::InterruptionConfirmed { .. }) {
                    cut = true;
                }
            }
        }
        assert!(cut, "confirmed speech must cut the reply");
        // played ratio 0.5 of "one two three four five six" -> 3 words
        assert_eq!(p.history()[0].assistant, "one two three");
    }

    #[test]
    fn thinking_bargein_cut() {
        let mut p = Pipeline::new(PipelineConfig::default());
        p.start();
        for _ in 0..60 {
            p.on_audio_in(&vec![0i16; 882]);
        }
        for _ in 0..30 {
            p.on_audio_in(&vec![9000i16; 882]);
        }
        let mut ended = false;
        for _ in 0..40 {
            for e in p.on_audio_in(&vec![0i16; 882]) {
                if matches!(e, Event::TurnEnded { .. }) {
                    ended = true;
                }
            }
        }
        assert!(ended);
        assert_eq!(p.state(), State::Thinking);
        p.record_user("hi");

        let ct = p.cancel_token();
        assert!(!ct.is_cancelled());

        let mut cut = false;
        for _ in 0..20 {
            for e in p.on_audio_in(&vec![9000i16; 882]) {
                if matches!(e, Event::InterruptionConfirmed { .. }) {
                    cut = true;
                }
            }
        }
        assert!(cut, "confirmed speech must cancel the in-flight turn");
        assert!(ct.is_cancelled());
        assert_eq!(p.state(), State::Listening);
    }

    #[test]
    fn thinking_bargein_recovered() {
        let mut p = Pipeline::new(PipelineConfig::default());
        p.start();
        for _ in 0..60 {
            p.on_audio_in(&vec![0i16; 882]);
        }
        for _ in 0..30 {
            p.on_audio_in(&vec![9000i16; 882]);
        }
        let mut ended = false;
        for _ in 0..40 {
            for e in p.on_audio_in(&vec![0i16; 882]) {
                if matches!(e, Event::TurnEnded { .. }) {
                    ended = true;
                }
            }
        }
        assert!(ended);
        assert_eq!(p.state(), State::Thinking);
        p.record_user("hi");

        for _ in 0..3 {
            p.on_audio_in(&vec![9000i16; 882]);
        }
        let mut recovered = false;
        for _ in 0..20 {
            for e in p.on_audio_in(&vec![0i16; 882]) {
                if matches!(e, Event::InterruptionRecovered) {
                    recovered = true;
                }
            }
        }
        assert!(recovered, "brief interruption must recover");
        assert_eq!(p.state(), State::Thinking);
    }
}
