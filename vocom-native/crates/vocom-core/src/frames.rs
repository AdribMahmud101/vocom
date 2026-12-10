//! Data contracts: audio frames, pipeline states, control intents and events.
//! Event mirrors the VoiceEvent JSON tags behind `vocom_sdk.h`; JSON mapping
//! stays in the sdk crate, not here.

/// One audio frame = [`FRAME_MS`] of mono 16-bit PCM at the pipeline rate.
pub const FRAME_MS: u32 = 20;
/// Proven device rate (HeadlessVoice loop; Supertonic output is 44.1 kHz).
pub const DEFAULT_RATE: u32 = 44_100;

/// Pipeline states. Full duplex (SPEC.md §2): capture never stops; `Speaking`
/// means the agent holds the floor, not that the mic is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    Listening,
    Thinking,
    Speaking,
    /// Playback paused pending a barge-in decision (resume vs cut).
    PausedSpeaking,
}

/// Control intents. Travel on a **priority channel**: control always beats
/// audio on the bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// User turn confirmed (VAD) — freeze capture, run the turn.
    EndTurn,
    /// Over-threshold speech while Speaking — pause playback NOW
    /// (mechanical barge-in budget <150 ms, SPEC.md §3.3).
    PauseSpeaking,
    /// Barge-in ruled a backchannel — resume from the interruption point.
    ResumeSpeaking,
    /// Barge-in confirmed — cut: abort LLM, drop TTS queue, go Listening.
    Interrupt,
    Shutdown,
}

/// Units flowing on the pipeline bus.
#[derive(Clone, Debug)]
pub enum Frame {
    /// Post-AEC mic frame.
    AudioIn(Vec<i16>),
    /// Speaker frame — hosts must also hand it to the EchoCanceller as the
    /// sample-aligned reference.
    AudioOut(Vec<i16>),
    Control(Control),
}

/// Events emitted to the host. The host owns audio I/O and engine execution.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    StateChanged(State),
    /// A user turn ended; captured speech length in ms.
    TurnEnded { speech_ms: u32 },
    /// The host should begin playing the reply.
    ReplyStarted { rate: u32 },
    /// Streaming TTS chunk (P4).
    ReplyChunk { pcm: Vec<i16> },
    /// The reply finished uninterrupted.
    ReplyFinished,
    /// Mechanical barge-in stop: flush playback NOW (<150 ms budget).
    FlushPlayback,
    /// Backchannel ruled out — resume playback from the interruption point.
    ResumePlayback,
    /// Barge-in confirmed; `kept` is the reply text actually heard
    /// (truncated — context preservation rule, SPEC.md §3.3).
    InterruptionConfirmed { kept: String },
    /// Brief interruption ruled a backchannel; playback resumed.
    InterruptionRecovered,
    Error(String),
}
