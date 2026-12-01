//! Splits model output into the pieces the streaming endpoints send one by one.
//!
//! Real Ollama streams one model token per chunk. Qwen models cut text with a
//! pre-tokenizer regex and then split rare words further with BPE:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! [`tokenize`] implements that regex by hand, one alternative per branch of
//! `next_token`, so a space travels with the word after it (`" plan"`),
//! punctuation and digits stand alone, and line breaks stick together. Without
//! a BPE vocabulary, long words are cut into even pieces instead.
//!
//! The split is lossless: joining the tokens always gives back the input.

/// English contractions the Qwen regex keeps as their own token (`don` + `'t`).
const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];
/// Words with up to this many letters stay whole, like common words in BPE.
const MAX_WHOLE_WORD: usize = 8;
/// Longer words are split into pieces of at most this many letters.
const MAX_PIECE: usize = 6;

/// Splits `text` into model-like tokens.
///
/// ```
/// use ollama_mock_rs::tokens::tokenize;
///
/// assert_eq!(tokenize("Hello, world!"), ["Hello", ",", " world", "!"]);
/// ```
#[must_use]
pub fn tokenize(text: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let (kind, len) = next_token(rest);
        let (token, tail) = rest.split_at(len);
        match kind {
            Kind::Word => push_word(token, &mut tokens),
            Kind::Other => tokens.push(token),
        }
        rest = tail;
    }
    tokens
}

/// Makes newlines and tabs visible in log lines.
#[must_use]
pub fn printable(token: &str) -> String {
    token.replace('\n', "\\n").replace('\t', "\\t")
}

/// What `next_token` found: only words get split further.
enum Kind {
    Word,
    Other,
}

/// Returns the kind and byte length of the token at the start of `rest`,
/// trying the regex alternatives in order. `rest` must not be empty.
fn next_token(rest: &str) -> (Kind, usize) {
    let mut chars = rest.chars();
    let first = chars.next().expect("next_token needs a non-empty string");
    let second = chars.next();

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = contraction_len(rest) {
        return (Kind::Other, len);
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+  (a word, with an optional space or symbol in front)
    if first.is_alphabetic() {
        return (Kind::Word, letters_len(rest));
    }
    if !first.is_numeric() && !is_newline(first) && second.is_some_and(char::is_alphabetic) {
        let prefix = first.len_utf8();
        return (Kind::Word, prefix + letters_len(&rest[prefix..]));
    }
    // \p{N}  (one digit at a time)
    if first.is_numeric() {
        return (Kind::Other, first.len_utf8());
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*  (punctuation, with an optional space and trailing line breaks)
    let space = usize::from(first == ' ');
    let symbols = prefix_len(&rest[space..], is_symbol);
    if symbols > 0 {
        let end = space + symbols;
        return (Kind::Other, end + prefix_len(&rest[end..], is_newline));
    }
    // Everything else starts with whitespace.
    (Kind::Other, whitespace_len(rest))
}

/// Length of a contraction such as `'ll` at the start of `rest`, if any.
fn contraction_len(rest: &str) -> Option<usize> {
    let after = rest.strip_prefix('\'')?;
    CONTRACTIONS
        .into_iter()
        .find(|suffix| {
            after
                .get(..suffix.len())
                .is_some_and(|candidate| candidate.eq_ignore_ascii_case(suffix))
        })
        .map(|suffix| 1 + suffix.len())
}

/// Length of the whitespace token at the start of `rest`.
fn whitespace_len(rest: &str) -> usize {
    let run = &rest[..prefix_len(rest, char::is_whitespace)];
    // \s*[\r\n]+  (everything up to and including the last line break)
    if let Some(index) = run.rfind(is_newline) {
        return index + 1;
    }
    // \s+(?!\S)  (leave the last space for the word that follows)
    let last = run.chars().next_back().map_or(0, char::len_utf8);
    if run.len() < rest.len() && run.len() > last {
        return run.len() - last;
    }
    // \s+
    run.len()
}

/// Pushes `word` whole, or cut into even pieces when it is long.
/// The space or symbol in front, if any, stays with the first piece.
fn push_word<'a>(word: &'a str, tokens: &mut Vec<&'a str>) {
    let prefix = word
        .chars()
        .next()
        .filter(|first| !first.is_alphabetic())
        .map_or(0, char::len_utf8);
    // Byte offset of every letter, so we only ever cut between characters.
    let letters: Vec<usize> = word[prefix..]
        .char_indices()
        .map(|(offset, _)| prefix + offset)
        .collect();
    if letters.len() <= MAX_WHOLE_WORD {
        tokens.push(word);
        return;
    }
    let pieces = letters.len().div_ceil(MAX_PIECE);
    let (base, extra) = (letters.len() / pieces, letters.len() % pieces);
    let (mut start, mut taken) = (0, 0);
    for piece in 0..pieces {
        taken += base + usize::from(piece < extra);
        let end = letters.get(taken).copied().unwrap_or(word.len());
        tokens.push(&word[start..end]);
        start = end;
    }
}

/// Byte length of the longest prefix of `text` whose characters match `matches`.
fn prefix_len(text: &str, matches: impl Fn(char) -> bool) -> usize {
    text.char_indices()
        .find(|&(_, ch)| !matches(ch))
        .map_or(text.len(), |(offset, _)| offset)
}

fn letters_len(text: &str) -> usize {
    prefix_len(text, char::is_alphabetic)
}

fn is_newline(ch: char) -> bool {
    ch == '\r' || ch == '\n'
}

fn is_symbol(ch: char) -> bool {
    !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_no_tokens_for_empty_text() {
        assert_eq!(tokenize(""), Vec::<&str>::new());
    }

    #[test]
    fn attaches_the_space_to_the_following_word() {
        assert_eq!(tokenize("alpha beta"), ["alpha", " beta"]);
    }

    #[test]
    fn leaves_extra_spaces_before_the_last_one_on_their_own() {
        assert_eq!(tokenize("alpha  beta\n"), ["alpha", " ", " beta", "\n"]);
        assert_eq!(tokenize("a    b"), ["a", "   ", " b"]);
    }

    #[test]
    fn keeps_trailing_whitespace_together() {
        assert_eq!(tokenize("done  "), ["done", "  "]);
    }

    #[test]
    fn splits_punctuation_and_single_digits() {
        assert_eq!(
            tokenize("Release plan: qwen3.5:2b is"),
            [
                "Release", " plan", ":", " qwen", "3", ".", "5", ":", "2", "b", " is"
            ]
        );
    }

    #[test]
    fn glues_a_symbol_to_the_word_after_it() {
        assert_eq!(tokenize("(mock) e-mail"), ["(mock", ")", " e", "-mail"]);
    }

    #[test]
    fn keeps_a_space_with_the_punctuation_after_it() {
        assert_eq!(tokenize("wait ..."), ["wait", " ..."]);
    }

    #[test]
    fn separates_english_contractions() {
        assert_eq!(tokenize("I'm sure it's"), ["I", "'m", " sure", " it", "'s"]);
        assert_eq!(tokenize("YOU'LL"), ["YOU", "'LL"]);
    }

    #[test]
    fn keeps_line_breaks_with_the_punctuation_before_them() {
        assert_eq!(tokenize("Done.\n\nNext"), ["Done", ".\n\n", "Next"]);
    }

    #[test]
    fn groups_blank_lines_into_one_token() {
        assert_eq!(tokenize("one\n\n  two"), ["one", "\n\n", " ", " two"]);
    }

    #[test]
    fn splits_long_words_into_even_pieces() {
        assert_eq!(tokenize(" checklist"), [" check", "list"]);
        assert_eq!(tokenize("momentum"), ["momentum"]);
        assert_eq!(
            tokenize("internationalization"),
            ["inter", "natio", "naliz", "ation"]
        );
    }

    #[test]
    fn treats_polish_letters_as_letters() {
        assert_eq!(tokenize("zażółć gęślą"), ["zażółć", " gęślą"]);
        assert_eq!(tokenize("Gżegżółkowościami"), ["Gżegżó", "łkowoś", "ciami"]);
    }

    #[test]
    fn makes_newlines_and_tabs_printable() {
        assert_eq!(printable("line one\n\tline two"), "line one\\n\\tline two");
    }

    #[test]
    fn joining_the_tokens_always_gives_back_the_input() {
        for text in [
            "",
            " ",
            "\n",
            "\r\n",
            "  leading",
            "trailing \t ",
            "a\r\nb",
            "1234",
            "3.14159",
            "'",
            "''",
            "rock'n'roll",
            "🙂 emoji 🙂",
            "日本語のテキストです",
            "e\u{301}cole",
            "-internationalization",
            "a!!!\n\n\nb",
            "$100.00/mo",
            "  \n  \n  ",
        ] {
            let tokens = tokenize(text);
            assert_eq!(tokens.concat(), text, "{text:?}");
            assert!(tokens.iter().all(|token| !token.is_empty()), "{text:?}");
        }
    }

    #[test]
    fn splits_numbers_into_single_digits() {
        assert_eq!(tokenize("2026"), ["2", "0", "2", "6"]);
        assert_eq!(tokenize("v2 x"), ["v", "2", " x"]);
    }

    #[test]
    fn keeps_line_endings_together() {
        assert_eq!(tokenize("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(tokenize("a\n\r\nb"), ["a", "\n\r\n", "b"]);
    }

    #[test]
    fn glues_a_tab_or_leading_space_to_the_word_after_it() {
        assert_eq!(tokenize("a\tb"), ["a", "\tb"]);
        assert_eq!(tokenize("  hi"), [" ", " hi"]);
    }

    #[test]
    fn handles_apostrophes_that_are_not_contractions() {
        assert_eq!(tokenize("'"), ["'"]);
        assert_eq!(tokenize("'sup"), ["'s", "up"]);
        assert_eq!(tokenize("rock'n'roll"), ["rock", "'n", "'roll"]);
    }

    #[test]
    fn treats_emoji_as_symbols() {
        assert_eq!(tokenize("🙂 ok"), ["🙂", " ok"]);
        assert_eq!(tokenize("ok 🙂"), ["ok", " 🙂"]);
    }

    #[test]
    fn keeps_words_up_to_eight_letters_whole() {
        assert_eq!(tokenize("abcdefgh"), ["abcdefgh"]);
        assert_eq!(tokenize("abcdefghi"), ["abcde", "fghi"]);
        assert_eq!(tokenize("abcdefghijkl"), ["abcdef", "ghijkl"]);
        assert_eq!(tokenize("abcdefghijklm"), ["abcde", "fghi", "jklm"]);
    }

    #[test]
    fn keeps_the_prefix_with_the_first_piece_of_a_long_word() {
        assert_eq!(tokenize(" abcdefghi"), [" abcde", "fghi"]);
        assert_eq!(tokenize("-abcdefghi"), ["-abcde", "fghi"]);
    }

    #[test]
    fn splits_long_non_latin_words_between_characters() {
        assert_eq!(tokenize("日本語"), ["日本語"]);
        assert_eq!(
            tokenize("日本語のテキストです"),
            ["日本語のテ", "キストです"]
        );
    }

    #[test]
    fn leaves_other_characters_printable_as_they_are() {
        assert_eq!(printable(""), "");
        assert_eq!(printable("a\rb"), "a\rb");
    }
}
