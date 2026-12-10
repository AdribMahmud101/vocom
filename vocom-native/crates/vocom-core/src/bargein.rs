//! Barge-in semantics: brisvox-style pause-and-resume + played-text
//! truncation (SPEC.md §3.3). Deliberately two-stage:
//! **pause fast** (≤100 ms mechanical stop), **decide slow** (≤400 ms).

#[derive(Clone, Debug)]
pub struct BargeinConfig {
    /// Loud speech must persist this long before we Cut — backchannels
    /// (coughs, "mm") die inside this window.
    pub confirm_ms: u32,
    /// A pause this old without confirmation → Resume from interruption point.
    pub resume_window_ms: u32,
}

impl Default for BargeinConfig {
    fn default() -> Self {
        Self {
            confirm_ms: 350,
            resume_window_ms: 400,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BargeinDecision {
    /// Nothing to do.
    Ignore,
    /// Over-threshold speech — pause playback NOW (mechanical budget).
    Pause,
    /// Confirmed speech — cut the reply, abort LLM/TTS, go Listening.
    Cut,
    /// Backchannel — resume playback from the interruption point.
    Resume,
}

pub struct BargeinTracker {
    cfg: BargeinConfig,
    paused: bool,
    loud_ms: u32,
    paused_ms: u32,
}

impl BargeinTracker {
    pub fn new(cfg: BargeinConfig) -> Self {
        Self {
            cfg,
            paused: false,
            loud_ms: 0,
            paused_ms: 0,
        }
    }

    /// Reset tracker state (e.g. on entering a new turn / Thinking).
    pub fn reset(&mut self) {
        self.paused = false;
        self.loud_ms = 0;
        self.paused_ms = 0;
    }

    /// Context-preservation helper exposed as an associated function so callers
    /// can write `BargeinTracker::truncate_played_text(text, ratio)` (SPEC.md
    /// §3.3). Delegates to the free function.
    pub fn truncate_played_text(text: &str, played_ratio: f64) -> String {
        truncate_played_text(text, played_ratio)
    }

    /// One frame per call while Speaking/PausedSpeaking. `active` is the
    /// post-AEC VAD opinion for that frame.
    pub fn feed(&mut self, frame_ms: u32, active: bool) -> BargeinDecision {
        if !self.paused {
            if active {
                self.paused = true;
                self.loud_ms = frame_ms;
                self.paused_ms = 0;
                BargeinDecision::Pause
            } else {
                BargeinDecision::Ignore
            }
        } else if active {
            self.loud_ms += frame_ms;
            if self.loud_ms >= self.cfg.confirm_ms {
                self.paused = false;
                self.loud_ms = 0;
                self.paused_ms = 0;
                BargeinDecision::Cut
            } else {
                BargeinDecision::Pause
            }
        } else {
            self.paused_ms += frame_ms;
            if self.paused_ms >= self.cfg.resume_window_ms {
                self.paused = false;
                self.loud_ms = 0;
                self.paused_ms = 0;
                BargeinDecision::Resume
            } else {
                BargeinDecision::Pause
            }
        }
    }
}

/// Keep only the words the user actually heard: `played_ratio` is
/// played_ms / total_ms of the reply. The LLM context must match reality —
/// this is the canonical context-preservation rule (brisvox played-text
/// truncation). Word-count approximation is sufficient for TTS-paced audio.
pub fn truncate_played_text(text: &str, played_ratio: f64) -> String {
    let ratio = played_ratio.clamp(0.0, 1.0);
    let words: Vec<&str> = text.split_whitespace().collect();
    let keep = ((words.len() as f64) * ratio).round() as usize;
    words.into_iter().take(keep).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_then_cut_and_resume() {
        let mut b = BargeinTracker::new(BargeinConfig::default());
        assert_eq!(b.feed(20, false), BargeinDecision::Ignore);
        // First loud frame pauses.
        assert_eq!(b.feed(20, true), BargeinDecision::Pause);
        // 340 ms of continued speech: still paused (< 350).
        for _ in 0..16 {
            assert_eq!(b.feed(20, true), BargeinDecision::Pause);
        }
        // 360 ms: cut.
        assert_eq!(b.feed(20, true), BargeinDecision::Cut);

        // Backchannel path: loud frame, then quiet within the window → resume.
        assert_eq!(b.feed(20, true), BargeinDecision::Pause);
        for _ in 0..19 {
            assert_eq!(b.feed(20, false), BargeinDecision::Pause);
        }
        assert_eq!(b.feed(20, false), BargeinDecision::Resume);
    }

    #[test]
    fn truncation() {
        assert_eq!(truncate_played_text("one two three four", 0.5), "one two");
        assert_eq!(
            truncate_played_text("one two three four", 1.0),
            "one two three four"
        );
        assert_eq!(truncate_played_text("hello world", 0.0), "");
    }
}
