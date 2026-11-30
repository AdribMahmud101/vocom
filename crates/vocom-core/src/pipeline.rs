//! Pipeline state machine (SPEC.md §2). Engine execution is Phase 4; this
//! scaffold implements the state graph, adaptive VAD, barge-in decisions and
//! played-text history truncation — the parts already proven on-device.

use crate::bargein::{truncate_played_text, BargeinConfig, BargeinDecision, BargeinTracker};
use crate::frames::{Event, State, DEFAULT_RATE, FRAME_MS};
use crate::traits::{Turn, Vad, VadEvent};
use crate::turn::{AdaptiveVad, TurnConfig};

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
            // TODO(P4): accept barge-in during Thinking (abort LLM instead of
            // flushing TTS — Thinking has no audio to flush).
            State::Idle | State::Thinking => {}
            State::Listening => match self.vad.feed(pcm) {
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
                    self.state = State::Thinking;
                    out.push(Event::TurnEnded {
                        speech_ms: self.speech_ms,
                    });
                    out.push(Event::StateChanged(State::Thinking));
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
        self.state = State::Speaking;
        vec![
            Event::StateChanged(State::Speaking),
            Event::ReplyStarted {
                rate: DEFAULT_RATE,
            },
        ]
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
        vec![Event::ReplyFinished, Event::StateChanged(State::Listening)]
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
