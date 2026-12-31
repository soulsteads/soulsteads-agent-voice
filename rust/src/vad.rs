//! Shared 20 ms endpoint detector for saved audio and live microphone frames.
use anyhow::{Result, ensure};
use earshot::{VoiceActivityDetector as Vad, VoiceActivityProfile as Mode};
use serde::Deserialize;
use std::collections::VecDeque;

#[derive(Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    mode: u8,
    onset_ms: usize,
    silence_ms: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: 2,
            onset_ms: 100,
            silence_ms: 500,
        }
    }
}
impl Settings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.mode <= 3
                && (20..=500).contains(&self.onset_ms)
                && (100..=3000).contains(&self.silence_ms)
                && self.onset_ms.is_multiple_of(20)
                && self.silence_ms.is_multiple_of(20),
            "Invalid VAD settings"
        );
        Ok(())
    }
}

pub enum Event {
    Started,
    Stopped(Vec<i16>),
}
pub struct Detector {
    vad: Vad,
    settings: Settings,
    pre: VecDeque<i16>,
    speech: Vec<i16>,
    pending: Vec<i16>,
    count: usize,
}
impl Detector {
    pub fn new(settings: Settings) -> Self {
        let mode = match settings.mode {
            0 => Mode::QUALITY,
            1 => Mode::LBR,
            2 => Mode::AGGRESSIVE,
            _ => Mode::VERY_AGGRESSIVE,
        };
        Self {
            vad: Vad::new(mode),
            settings,
            pre: VecDeque::new(),
            speech: vec![],
            pending: vec![],
            count: 0,
        }
    }
    pub fn feed(&mut self, pcm: &[i16]) -> Vec<Event> {
        let mut events = Vec::new();
        self.pending.extend_from_slice(pcm);
        let (frames, rest) = self.pending.as_chunks::<320>();
        let onset = self.settings.onset_ms / 20;
        for frame in frames {
            let voiced = self.vad.predict_16khz(frame).unwrap_or(false);
            if self.speech.is_empty() {
                self.pre.extend(frame);
                if self.pre.len() > (onset + 10) * 320 {
                    self.pre.drain(..320);
                }
                self.count = if voiced { self.count + 1 } else { 0 };
                if self.count >= onset {
                    self.speech.extend(self.pre.drain(..));
                    self.count = 0;
                    events.push(Event::Started);
                }
            } else {
                self.speech.extend(frame);
                self.count = if voiced { 0 } else { self.count + 1 };
                if self.count >= self.settings.silence_ms / 20 || self.speech.len() >= 60 * 16000 {
                    self.count = 0;
                    events.push(Event::Stopped(std::mem::take(&mut self.speech)));
                }
            }
        }
        self.pending = rest.to_vec();
        events
    }
    pub fn filter(mut self, pcm: &[i16]) -> Vec<i16> {
        let mut result = Vec::new();
        for chunk in pcm.chunks(16000) {
            for event in self.feed(chunk) {
                if let Event::Stopped(data) = event {
                    result.extend(data)
                }
            }
        }
        if !self.speech.is_empty() {
            result.extend(self.speech);
            result.extend(self.pending);
        }
        result
    }
}
