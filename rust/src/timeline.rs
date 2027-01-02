//! Emission spans use original 16 kHz sample positions. An RNN-T frame can
//! emit several pieces and CTC repeats can stretch a single piece.
use serde_json::{Value, json};
use std::fmt::Write;

#[derive(Default)]
pub struct Timeline {
    text: String,
    words: Vec<Word>,
}

struct Word {
    offset: usize,
    start: usize,
    end: usize,
}

fn seconds(sample: usize) -> f64 {
    sample as f64 / 16000.
}

impl Timeline {
    pub fn text(&self) -> &str {
        self.text.trim()
    }

    pub fn emit(&mut self, piece: &str, start: usize, end: usize) {
        for c in piece.chars() {
            if c.is_whitespace() {
                if !self.text.is_empty() && !self.text.ends_with(' ') {
                    self.text.push(' ');
                }
            } else {
                if self.text.is_empty() || self.text.ends_with(' ') {
                    self.words.push(Word {
                        offset: self.text.len(),
                        start,
                        end,
                    });
                } else {
                    self.extend(end);
                }
                self.text.push(c);
            }
        }
    }

    pub fn extend(&mut self, end: usize) {
        if !self.text.ends_with(' ')
            && let Some(last) = self.words.last_mut()
        {
            last.end = last.end.max(end);
        }
    }

    fn slice(&self, first: usize, stop: usize) -> &str {
        let end = self
            .words
            .get(stop)
            .map_or(self.text.len(), |word| word.offset);
        self.text[self.words[first].offset..end].trim_end()
    }

    fn segments(&self) -> impl Iterator<Item = (usize, usize, &str)> {
        let mut i = 0;
        std::iter::from_fn(move || {
            let first = self.words.get(i)?;
            let from = i;
            i += 1;
            while let Some(next) = self.words.get(i) {
                let last = &self.words[i - 1];
                // Do not split simultaneous emissions into overlapping cues.
                if next.start >= last.end
                    && (next.start - last.end >= 12_800
                        || next.end - first.start > 96_000
                        || self.slice(from, i + 1).chars().take(85).count() > 84
                        || self
                            .slice(i - 1, i)
                            .ends_with(['.', '!', '?', '。', '！', '？']))
                {
                    break;
                }
                i += 1;
            }
            Some((first.start, self.words[i - 1].end, self.slice(from, i)))
        })
    }

    pub fn verbose(&self, samples: usize, language: &str, words: bool, segments: bool) -> Value {
        let mut result = json!({"task":"transcribe","text":self.text(),"duration":seconds(samples),
            "language":if matches!(language,""|"auto") {"und"} else {language}});
        if words {
            result["words"] = self.words.iter().enumerate().map(|(i,w)|
                json!({"word":self.slice(i,i+1),"start":seconds(w.start),"end":seconds(w.end)})).collect();
        }
        if segments {
            result["segments"] = self.segments().enumerate().map(|(id,(start,end,text))|
                json!({"id":id,"start":seconds(start),"end":seconds(end),"text":text})).collect();
        }
        result
    }

    pub fn subtitles(&self, vtt: bool) -> String {
        let mut out = String::new();
        if vtt {
            out.push_str("WEBVTT\n\n");
        }
        let clock = |ms: usize| {
            format!(
                "{:02}:{:02}:{:02}{}{:03}",
                ms / 3600000,
                ms / 60000 % 60,
                ms / 1000 % 60,
                if vtt { '.' } else { ',' },
                ms % 1000
            )
        };
        for (i, (start, end, text)) in self.segments().enumerate() {
            if !vtt {
                writeln!(out, "{}", i + 1).unwrap();
            }
            let safe = text
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            writeln!(
                out,
                "{} --> {}\n{}\n",
                clock(start / 16),
                clock(end.div_ceil(16)),
                safe
            )
            .unwrap();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subwords_simultaneous_emissions_and_tail() {
        let mut t = Timeline::default();
        t.emit("  He", 1280, 2560);
        t.emit("llo.  there ", 2560, 3840);
        t.emit(" café", 32000, 33280);
        t.extend(33281);
        assert_eq!(t.text(), "Hello. there café");
        let j = t.verbose(33281, "auto", true, true);
        assert_eq!(j["language"], "und");
        assert_eq!(
            j["words"][0],
            json!({"word":"Hello.","start":0.08,"end":0.24})
        );
        assert_eq!(j["segments"][0]["text"], "Hello. there");
        assert_eq!(j["words"][2]["end"], j["duration"]);
        assert_eq!(
            t.subtitles(false),
            "1\n00:00:00,080 --> 00:00:00,240\nHello. there\n\n2\n00:00:02,000 --> 00:00:02,081\ncafé\n\n"
        );
    }

    #[test]
    fn empty_and_escaped_cues() {
        let mut t = Timeline::default();
        assert_eq!(t.subtitles(true), "WEBVTT\n\n");
        assert_eq!(t.verbose(100, "en", false, true)["segments"], json!([]));
        t.emit("猫 & <dog>", 60 * 16000, 61 * 16000);
        assert_eq!(
            t.subtitles(true),
            "WEBVTT\n\n00:01:00.000 --> 00:01:01.000\n猫 &amp; &lt;dog&gt;\n\n"
        );
    }
}
