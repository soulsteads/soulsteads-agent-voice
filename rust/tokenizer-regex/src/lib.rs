//! Compatibility surface used by Hugging Face tokenizers 0.22 and 0.23.
//! Mercury enables the onig feature unconditionally. Cargo features are additive,
//! so requesting tokenizers' own fancy-regex backend cannot turn it off.
//! Match that backend's UTF-8 byte ranges and stop on regex evaluation errors.
#![forbid(unsafe_code)]

#[derive(Debug)]
pub struct Regex(fancy_regex::Regex);

pub struct FindMatches<'r, 't>(fancy_regex::Matches<'r, 't>);

impl Regex {
    pub fn new(pattern: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Self(fancy_regex::Regex::new(pattern)?))
    }

    pub fn find_iter<'r, 't>(&'r self, text: &'t str) -> FindMatches<'r, 't> {
        FindMatches(self.0.find_iter(text))
    }
}

impl Iterator for FindMatches<'_, '_> {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<Self::Item> {
        let found = self.0.next()?.ok()?;
        Some((found.start(), found.end()))
    }
}

#[test]
fn unicode_byte_offsets_and_lookahead() {
    let re = Regex::new(r"\p{L}+|\s+(?!\S)").unwrap();
    let text = "áé  東京";
    let ranges: Vec<_> = re.find_iter(text).collect();
    assert_eq!(ranges, [(0, 4), (4, 5), (6, 12)]);
}
