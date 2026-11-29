//! Loads the real `scenarios/` directory the server ships with.

use std::path::Path;

use ollama_mock_rs::Scenarios;
use ollama_mock_rs::scenarios::Chunk;

fn shipped() -> Scenarios {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scenarios");
    Scenarios::load(&dir).expect("shipped scenarios are valid")
}

#[test]
fn loads_every_shipped_scenario() {
    let scenarios = shipped();

    assert_eq!(scenarios.generate.len(), 3);
    assert_eq!(scenarios.dialog.len(), 4);
    assert_eq!(scenarios.tools.len(), 7);
}

#[test]
fn finds_a_generate_scenario_with_thinking_before_the_answer() {
    let scenarios = shipped();

    let scenario = scenarios
        .generate
        .find("summarize the release plan")
        .expect("release plan scenario");

    assert!(matches!(scenario.chunks.first(), Some(Chunk::Thinking(_))));
    assert!(
        matches!(scenario.chunks.last(), Some(Chunk::Response(text)) if text.starts_with("Release plan:"))
    );
}

#[test]
fn lists_supported_prompts_as_written() {
    let scenarios = shipped();

    let prompts: Vec<&str> = scenarios.generate.prompts().collect();

    assert_eq!(prompts[0], "Summarize the release plan");
    assert_eq!(prompts.len(), 3);
}
