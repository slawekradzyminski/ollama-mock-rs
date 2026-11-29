//! Every text the mock can stream must survive tokenization unchanged.

use ollama_mock_rs::tokens::tokenize;
use serde_json::Value;

const SCENARIO_FILES: [&str; 3] = [
    include_str!("../scenarios/generate-scenarios.json"),
    include_str!("../scenarios/chat-scenarios.json"),
    include_str!("../scenarios/chat-dialog-scenarios.json"),
];

/// Collects every string anywhere in a JSON document.
fn strings(value: &Value, found: &mut Vec<String>) {
    match value {
        Value::String(text) => found.push(text.clone()),
        Value::Array(items) => items.iter().for_each(|item| strings(item, found)),
        Value::Object(fields) => fields.values().for_each(|field| strings(field, found)),
        _ => {}
    }
}

#[test]
fn tokenizing_any_scenario_text_is_lossless() {
    let mut texts = Vec::new();
    for file in SCENARIO_FILES {
        let json: Value = serde_json::from_str(file).expect("scenario file is valid JSON");
        strings(&json, &mut texts);
    }
    assert!(
        texts.len() > 20,
        "expected many scenario texts, got {}",
        texts.len()
    );

    for text in &texts {
        let tokens = tokenize(text);
        assert!(
            tokens.iter().all(|token| !token.is_empty()),
            "empty token in {text:?}"
        );
        assert_eq!(tokens.concat(), *text, "tokens: {tokens:?}");
    }
}
