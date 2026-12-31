//! Shared 20 ms endpoint detector for saved audio and live microphone frames.
use anyhow::{Result, ensure};
use earshot::{VoiceActivityDetector as Vad, VoiceActivityProfile as Mode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;

const FRAME: usize = 320;
const MS: usize = 20;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    mode: u8,
    onset_ms: usize,
    silence_ms: usize,
    pre_roll_ms: usize,
    tail_ms: Option<usize>,
    max_speech_ms: usize,
    min_rms: u16,
    interrupt_ms: Option<usize>,
    interrupt_min_rms: Option<u16>,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: 2,
            onset_ms: 100,
            silence_ms: 500,
            pre_roll_ms: 200,
            tail_ms: None,
            max_speech_ms: 60000,
            min_rms: 0,
            interrupt_ms: None,
            interrupt_min_rms: None,
        }
    }
}
impl Settings {
    pub fn validate(self) -> Result<()> {
        ensure!(self.mode <= 3, "VAD mode must be 0–3");
        for (field, ms, min, max) in [
            ("onset_ms", self.onset_ms, 20, 500),
            ("silence_ms", self.silence_ms, 100, 3000),
            ("pre_roll_ms", self.pre_roll_ms, 0, 1000),
            ("tail_ms", self.tail_ms.unwrap_or(0), 0, self.silence_ms),
            ("interrupt_ms", self.interrupt_ms.unwrap_or(0), 0, 1000),
            ("max_speech_ms", self.max_speech_ms, 1000, 60000),
        ] {
            ensure!(
                (min..=max).contains(&ms) && ms.is_multiple_of(MS),
                "{field} must be {min}–{max} in 20 ms steps"
            );
        }
        ensure!(
            self.min_rms <= 32767 && self.interrupt_min_rms.unwrap_or(0) <= 32767,
            "RMS thresholds must be 0–32767"
        );
        ensure!(
            self.max_speech_ms
                >= self.pre_roll_ms + self.onset_ms.max(self.interrupt_ms.unwrap_or(0)),
            "max_speech_ms must cover pre-roll and onset"
        );
        Ok(())
    }

    // Partial overrides inherit the operator settings, not hard-coded defaults.
    pub fn overlay(self, patch: &Value) -> Result<Self> {
        let Value::Object(fields) = patch else {
            anyhow::bail!("Expected a VAD object")
        };
        let mut merged = serde_json::to_value(self)?;
        for (key, value) in fields {
            merged[key] = value.clone();
        }
        let next: Self = serde_json::from_value(merged)?;
        next.validate()?;
        Ok(next)
    }
}

#[derive(Debug, PartialEq)]
pub enum Event {
    Started,
    Stopped(Vec<i16>),
}
pub struct Detector {
    vad: Vad,
    pub settings: Settings,
    pre: VecDeque<i16>,
    speech: Vec<i16>,
    pending: Vec<i16>,
    count: usize,
    during_reply: bool,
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
            during_reply: false,
        }
    }
    pub fn speaking(&self) -> bool {
        !self.speech.is_empty()
    }

    pub fn feed(&mut self, pcm: &[i16], replying: bool) -> Vec<Event> {
        self.process(pcm, replying, true)
    }
    fn process(&mut self, pcm: &[i16], mut replying: bool, live: bool) -> Vec<Event> {
        let mut events = Vec::new();
        self.pending.extend_from_slice(pcm);
        let (frames, rest) = self.pending.as_chunks::<FRAME>();
        let s = self.settings;
        for frame in frames {
            let idle = self.speech.is_empty();
            let interrupt = idle && replying;
            if idle && self.during_reply != interrupt {
                self.count = 0;
                self.pre.clear();
                self.during_reply = interrupt;
            }
            if interrupt && s.interrupt_ms == Some(0) {
                continue;
            }
            let floor = if interrupt {
                s.interrupt_min_rms.unwrap_or(s.min_rms)
            } else {
                s.min_rms
            };
            // Always update Earshot's noise model, even below the energy gate.
            let voiced = self.vad.predict_16khz(frame).unwrap_or(false)
                && (floor == 0
                    || frame.iter().map(|&v| i64::from(v).pow(2)).sum::<i64>()
                        >= i64::from(floor).pow(2) * FRAME as i64);
            if idle {
                let onset = if interrupt {
                    s.interrupt_ms.unwrap_or(s.onset_ms)
                } else {
                    s.onset_ms
                } / MS;
                self.pre.extend(frame);
                if self.pre.len() > (onset + s.pre_roll_ms / MS) * FRAME {
                    self.pre.drain(..FRAME);
                }
                self.count = if voiced { self.count + 1 } else { 0 };
                if self.count >= onset {
                    self.speech.extend(self.pre.drain(..));
                    self.count = 0;
                    replying = false;
                    events.push(Event::Started);
                }
            } else {
                self.speech.extend(frame);
                self.count = if voiced { 0 } else { self.count + 1 };
            }
            if !self.speech.is_empty()
                && (self.count >= s.silence_ms / MS || self.speech.len() >= s.max_speech_ms * 16)
            {
                let discard = self
                    .count
                    .saturating_sub(s.tail_ms.unwrap_or(s.silence_ms) / MS);
                self.speech.truncate(self.speech.len() - discard * FRAME);
                self.count = 0;
                events.push(Event::Stopped(std::mem::take(&mut self.speech)));
                replying = live;
            }
        }
        self.pending = rest.to_vec();
        events
    }
    pub fn finish(&mut self) -> Option<Event> {
        let mut old = std::mem::replace(self, Self::new(self.settings));
        if !old.speaking() {
            return None;
        }
        old.speech.extend(old.pending);
        Some(Event::Stopped(old.speech))
    }
    pub fn filter(mut self, pcm: &[i16]) -> Vec<i16> {
        let mut result = Vec::new();
        // Saved files have no assistant playback and always use normal onset.
        for chunk in pcm.chunks(16000) {
            for event in self.process(chunk, false, false) {
                if let Event::Stopped(data) = event {
                    result.extend(data)
                }
            }
        }
        if let Some(Event::Stopped(data)) = self.finish() {
            result.extend(data)
        }
        result
    }
}

pub fn preview(pcm: &[i16], settings: Settings) -> Value {
    let mut normal = Detector::new(settings);
    let mut interrupt = Detector::new(settings);
    let mut first = None;
    let mut barge_in = None;
    let mut turns = 0;
    let mut kept = 0;
    for (i, frame) in pcm.chunks(FRAME).enumerate() {
        for event in normal.feed(frame, false) {
            match event {
                Event::Started => {
                    first.get_or_insert((i + 1) * MS);
                    turns += 1;
                }
                Event::Stopped(data) => kept += data.len(),
            }
        }
        if barge_in.is_none() && interrupt.feed(frame, true).contains(&Event::Started) {
            barge_in = Some((i + 1) * MS);
        }
    }
    if let Some(Event::Stopped(data)) = normal.finish() {
        kept += data.len();
    }
    serde_json::json!({"speech_started_ms":first,"interruption_ms":barge_in,"turns":turns,
        "retained_ms":kept/16,"duration_ms":pcm.len()/16,"vad":settings})
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tune(patch: Value) -> Settings {
        Settings::default().overlay(&patch).unwrap()
    }
    fn tone(frames: usize) -> Vec<i16> {
        (0..frames * FRAME)
            .map(|i| ((i as f32 * 0.18).sin() * 13000.) as i16)
            .collect()
    }
    #[test]
    fn overrides_inherit_and_validate() {
        let s = tune(json!({"mode":1,"onset_ms":60,"tail_ms":200}));
        let next = s.overlay(&json!({"interrupt_ms":180})).unwrap();
        assert_eq!(next.mode, 1);
        assert_eq!(next.onset_ms, 60);
        for patch in [
            json!({"silence_ms":120}),
            json!({"min_rms":32768}),
            json!({"interrupt_ms":21}),
            json!({"pre_roll_ms":1020}),
            json!({"onsett_ms":40}),
            json!(false),
        ] {
            assert!(s.overlay(&patch).is_err(), "{patch}");
        }
        assert_eq!(next.overlay(&json!({"interrupt_ms":null})).unwrap(), s);
    }

    #[test]
    fn reject_clicks_and_require_stronger_sustained_speech_during_replies() {
        let s = tune(
            json!({"mode":0,"onset_ms":20,"min_rms":50,"interrupt_min_rms":1000,"interrupt_ms":80}),
        );
        let loud = tone(4);
        let quiet: Vec<_> = loud.iter().map(|x| x / 16).collect();
        let mut live = Detector::new(s);
        assert!(live.feed(&quiet, true).is_empty());
        assert!(live.feed(&loud[..FRAME], true).is_empty());
        assert!(live.feed(&[0; FRAME], true).is_empty());
        assert!(live.feed(&loud[..3 * FRAME], true).is_empty());
        assert_eq!(live.feed(&loud[3 * FRAME..], true), [Event::Started]);
        assert_eq!(Detector::new(s).feed(&quiet, false), [Event::Started]);
        let off = s.overlay(&json!({"interrupt_ms":0})).unwrap();
        assert!(Detector::new(off).feed(&loud, true).is_empty());
        assert!(!Detector::new(off).filter(&loud).is_empty());
    }

    #[test]
    fn endpoint_waits_for_silence_but_trims_tail_and_preserves_pre_roll() {
        let s = tune(
            json!({"mode":0,"onset_ms":20,"min_rms":100,"silence_ms":100,"tail_ms":20,"pre_roll_ms":40}),
        );
        let mut d = Detector::new(s);
        let voice = tone(3);
        assert!(d.feed(&[0; FRAME * 8], false).is_empty());
        assert_eq!(d.feed(&voice, false), [Event::Started]);
        assert!(d.feed(&[0; FRAME * 4], false).is_empty());
        let expected = [vec![0; 2 * FRAME], voice, vec![0; FRAME]].concat();
        assert_eq!(d.feed(&[0; FRAME], false), [Event::Stopped(expected)]);
        assert!(d.finish().is_none());
    }

    #[test]
    fn flush_keeps_partial_frame_once_and_resets_detector() {
        let mut d = Detector::new(tune(json!({"mode":0,"onset_ms":20})));
        let x = tone(2);
        for buf in x[..FRAME + 9].chunks(11) {
            d.feed(buf, false);
        }
        assert_eq!(d.finish(), Some(Event::Stopped(x[..FRAME + 9].to_vec())));
        assert_eq!(d.finish(), None);
        assert!(d.feed(&[0; FRAME * 2], false).is_empty());
    }
}
