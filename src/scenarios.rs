//! Canned answers loaded from `scenarios/*.json` at startup.
//! Compare with `GenerateScenarioRepository` and `ChatDialogueScenarioRepository`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

pub const GENERATE_FILE: &str = "generate-scenarios.json";
pub const DIALOG_FILE: &str = "chat-dialog-scenarios.json";

/// One piece of a canned answer. In JSON each chunk is an object with exactly
/// one key, which is serde's default encoding for an enum:
/// `{"thinking": "..."}` or `{"response": "..."}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Chunk {
    Thinking(String),
    Response(String),
}

/// A prompt and the chunks the mock answers it with.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub prompt: String,
    pub chunks: Vec<Chunk>,
}

/// Shape of a scenario file: `{"scenarios": [...]}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioFile {
    scenarios: Vec<Scenario>,
}

/// The scenarios of one file, looked up by prompt.
#[derive(Debug, Default)]
pub struct ScenarioSet {
    /// In file order, for the "only these prompts are supported" message.
    scenarios: Vec<Scenario>,
    /// Normalized prompt to index in `scenarios`.
    index: HashMap<String, usize>,
}

impl ScenarioSet {
    /// Builds a set, rejecting duplicate prompts and scenarios without an answer.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::DuplicatePrompt`] or
    /// [`ScenarioError::NoResponse`]; `path` is only used in the error.
    pub fn new(path: &Path, scenarios: Vec<Scenario>) -> Result<Self, ScenarioError> {
        let mut index = HashMap::with_capacity(scenarios.len());
        for (position, scenario) in scenarios.iter().enumerate() {
            if !scenario
                .chunks
                .iter()
                .any(|chunk| matches!(chunk, Chunk::Response(_)))
            {
                return Err(ScenarioError::NoResponse {
                    path: path.to_path_buf(),
                    prompt: scenario.prompt.clone(),
                });
            }
            match index.entry(normalize(&scenario.prompt)) {
                Entry::Vacant(slot) => {
                    slot.insert(position);
                }
                Entry::Occupied(_) => {
                    return Err(ScenarioError::DuplicatePrompt {
                        path: path.to_path_buf(),
                        prompt: scenario.prompt.clone(),
                    });
                }
            }
        }
        Ok(Self { scenarios, index })
    }

    /// Parses the JSON text of a scenario file.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::Parse`] for JSON that does not match the
    /// expected shape, or any error from [`ScenarioSet::new`].
    pub fn from_json(path: &Path, json: &str) -> Result<Self, ScenarioError> {
        let file: ScenarioFile =
            serde_json::from_str(json).map_err(|source| ScenarioError::Parse {
                path: path.to_path_buf(),
                source,
            })?;
        Self::new(path, file.scenarios)
    }

    /// Reads and parses a scenario file.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::Read`] when the file cannot be read, or any
    /// error from [`ScenarioSet::from_json`].
    pub fn load(path: &Path) -> Result<Self, ScenarioError> {
        let json = fs::read_to_string(path).map_err(|source| ScenarioError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json(path, &json)
    }

    /// Finds the scenario for `prompt`, ignoring case and surrounding whitespace.
    #[must_use]
    pub fn find(&self, prompt: &str) -> Option<&Scenario> {
        self.index
            .get(&normalize(prompt))
            .map(|&position| &self.scenarios[position])
    }

    /// The supported prompts, as written in the file and in file order.
    pub fn prompts(&self) -> impl Iterator<Item = &str> {
        self.scenarios
            .iter()
            .map(|scenario| scenario.prompt.as_str())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.scenarios.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scenarios.is_empty()
    }
}

/// Every scenario the server knows. Tool scenarios arrive in lesson 6.
#[derive(Debug, Default)]
pub struct Scenarios {
    /// For `/api/generate`.
    pub generate: ScenarioSet,
    /// For `/api/chat` without tools.
    pub dialog: ScenarioSet,
}

impl Scenarios {
    /// Loads every scenario file from `dir`.
    ///
    /// # Errors
    ///
    /// Returns the first [`ScenarioError`] found. A missing file is an error,
    /// unlike in the Java mock, which starts with no scenarios instead.
    pub fn load(dir: &Path) -> Result<Self, ScenarioError> {
        Ok(Self {
            generate: ScenarioSet::load(&dir.join(GENERATE_FILE))?,
            dialog: ScenarioSet::load(&dir.join(DIALOG_FILE))?,
        })
    }
}

/// Matches the Java mock: `prompt.trim().toLowerCase(Locale.ROOT)`.
fn normalize(prompt: &str) -> String {
    prompt.trim().to_lowercase()
}

/// Why the scenarios could not be loaded.
#[derive(Debug)]
pub enum ScenarioError {
    Read {
        path: PathBuf,
        source: io::Error,
    },
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    DuplicatePrompt {
        path: PathBuf,
        prompt: String,
    },
    NoResponse {
        path: PathBuf,
        prompt: String,
    },
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, .. } => write!(f, "cannot read {}", path.display()),
            Self::Parse { path, .. } => {
                write!(f, "{} is not a valid scenario file", path.display())
            }
            Self::DuplicatePrompt { path, prompt } => {
                write!(
                    f,
                    "{} has the prompt {prompt:?} more than once",
                    path.display()
                )
            }
            Self::NoResponse { path, prompt } => write!(
                f,
                "{}: the scenario for {prompt:?} has no response chunk",
                path.display()
            ),
        }
    }
}

impl std::error::Error for ScenarioError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
            Self::DuplicatePrompt { .. } | Self::NoResponse { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path() -> &'static Path {
        Path::new("test.json")
    }

    fn scenario(prompt: &str, chunks: Vec<Chunk>) -> Scenario {
        Scenario {
            prompt: prompt.into(),
            chunks,
        }
    }

    fn answer(text: &str) -> Vec<Chunk> {
        vec![Chunk::Response(text.into())]
    }

    #[test]
    fn parses_thinking_and_response_chunks() {
        let json = r#"{"scenarios": [
            {"prompt": "Hi", "chunks": [{"thinking": "hmm"}, {"response": "Hello"}]}
        ]}"#;

        let set = ScenarioSet::from_json(path(), json).unwrap();

        assert_eq!(
            set.find("Hi"),
            Some(&scenario(
                "Hi",
                vec![
                    Chunk::Thinking("hmm".into()),
                    Chunk::Response("Hello".into())
                ]
            ))
        );
    }

    #[test]
    fn finds_prompts_ignoring_case_and_surrounding_whitespace() {
        let set =
            ScenarioSet::new(path(), vec![scenario("Summarize the plan", answer("ok"))]).unwrap();

        assert!(set.find("  SUMMARIZE the plan \n").is_some());
        assert!(set.find("Summarize the plan please").is_none());
    }

    #[test]
    fn lists_prompts_as_written_in_file_order() {
        let set = ScenarioSet::new(
            path(),
            vec![
                scenario("Second", answer("2")),
                scenario("First", answer("1")),
            ],
        )
        .unwrap();

        assert_eq!(set.prompts().collect::<Vec<_>>(), ["Second", "First"]);
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn rejects_duplicate_prompts() {
        let error = ScenarioSet::new(
            path(),
            vec![scenario("Hi", answer("1")), scenario(" hi ", answer("2"))],
        )
        .unwrap_err();

        assert!(
            matches!(&error, ScenarioError::DuplicatePrompt { prompt, .. } if prompt == " hi ")
        );
        assert_eq!(
            error.to_string(),
            r#"test.json has the prompt " hi " more than once"#
        );
    }

    #[test]
    fn rejects_a_scenario_without_a_response() {
        let only_thinking = vec![Chunk::Thinking("hmm".into())];

        let error = ScenarioSet::new(path(), vec![scenario("Hi", only_thinking)]).unwrap_err();

        assert!(matches!(error, ScenarioError::NoResponse { .. }));
    }

    #[test]
    fn rejects_invalid_json_and_unknown_chunk_kinds() {
        for json in [
            "not json",
            r#"{"scenarios": [{"prompt": "Hi", "chunks": [{"reply": "x"}]}]}"#,
            r#"{"scenarios": [{"prompt": "Hi", "chunks": [{"response": "x", "thinking": "y"}]}]}"#,
            r#"{"scenarios": [{"prompt": "Hi", "chunks": [], "extra": 1}]}"#,
        ] {
            let error = ScenarioSet::from_json(path(), json).unwrap_err();
            assert!(
                matches!(error, ScenarioError::Parse { .. }),
                "{json}: {error}"
            );
        }
    }

    #[test]
    fn reports_a_missing_file_with_its_path() {
        let error = Scenarios::load(Path::new("no/such/dir")).unwrap_err();

        assert!(
            matches!(&error, ScenarioError::Read { source, .. } if source.kind() == io::ErrorKind::NotFound)
        );
        assert_eq!(
            error.to_string(),
            "cannot read no/such/dir/generate-scenarios.json"
        );
    }
}
