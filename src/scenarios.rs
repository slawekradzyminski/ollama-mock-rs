//! Canned answers loaded from `scenarios/*.json` at startup. Compare with
//! `GenerateScenarioRepository`, `ChatDialogueScenarioRepository` and
//! `ChatScenarioRepository`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::DeserializeOwned;

pub const GENERATE_FILE: &str = "generate-scenarios.json";
pub const DIALOG_FILE: &str = "chat-dialog-scenarios.json";
pub const TOOLS_FILE: &str = "chat-scenarios.json";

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

/// What every kind of scenario has: a prompt to be found by, and its own rules
/// for what makes it valid.
pub trait Prompted {
    fn prompt(&self) -> &str;

    /// Checks the scenario on load, so a broken file stops startup.
    ///
    /// # Errors
    ///
    /// Returns a [`ScenarioError`] naming `path` and the scenario's prompt.
    fn validate(&self, path: &Path) -> Result<(), ScenarioError>;
}

impl Prompted for Scenario {
    fn prompt(&self) -> &str {
        &self.prompt
    }

    fn validate(&self, path: &Path) -> Result<(), ScenarioError> {
        if self
            .chunks
            .iter()
            .any(|chunk| matches!(chunk, Chunk::Response(_)))
        {
            Ok(())
        } else {
            Err(ScenarioError::NoResponse {
                path: path.to_path_buf(),
                prompt: self.prompt.clone(),
            })
        }
    }
}

/// What starts a stage of a tool scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Trigger {
    /// The user asked the scenario's prompt.
    User,
    /// A tool result came back; the stage's `toolName` says which tool.
    Tool,
}

/// A tool-calling conversation: what to do when the user asks, and after each
/// tool result.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolScenario {
    pub name: String,
    pub prompt: String,
    pub stages: Vec<Stage>,
}

/// One step of a tool scenario: text to say, a tool to call, or both.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Stage {
    pub trigger: Trigger,
    /// For `Trigger::Tool`: the tool whose result starts this stage.
    #[serde(default)]
    pub tool_name: Option<String>,
    /// Accepted for compatibility; the Java mock never streams it either.
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub response: Option<String>,
    /// When set, the answer is composed from the tool results instead of
    /// `response`.
    #[serde(default)]
    pub grounded: Option<GroundedAnswer>,
    #[serde(default)]
    pub tool_call: Option<ToolCallTemplate>,
}

/// A final answer built from the tool results, so the mock never names a
/// product the catalog did not return. See `grounded.rs`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GroundedAnswer {
    /// Comes before the listed products.
    #[serde(default)]
    pub list_intro: Option<String>,
    /// Replaces the list when no product matches.
    #[serde(default)]
    pub empty_answer: Option<String>,
    /// Keeps only products at or below this price, when they carry a price.
    #[serde(default)]
    pub max_price: Option<f64>,
    /// Appended unchanged.
    #[serde(default)]
    pub closing: Option<String>,
}

/// A tool call to issue. An argument value `{{firstListedProductId}}` is
/// replaced with the id of the first product a `list_products` result returned.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCallTemplate {
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

impl ToolScenario {
    /// The stage that answers the user's prompt.
    #[must_use]
    pub fn user_stage(&self) -> Option<&Stage> {
        self.stages
            .iter()
            .find(|stage| stage.trigger == Trigger::User)
    }

    /// The stage that follows a result of `tool_name`, ignoring case.
    #[must_use]
    pub fn tool_stage(&self, tool_name: &str) -> Option<&Stage> {
        let wanted = tool_name.to_lowercase();
        self.stages.iter().find(|stage| {
            stage.trigger == Trigger::Tool
                && stage
                    .tool_name
                    .as_deref()
                    .is_some_and(|name| name.trim().to_lowercase() == wanted)
        })
    }
}

impl Prompted for ToolScenario {
    fn prompt(&self) -> &str {
        &self.prompt
    }

    fn validate(&self, path: &Path) -> Result<(), ScenarioError> {
        let invalid = |reason: &'static str| ScenarioError::InvalidScenario {
            path: path.to_path_buf(),
            prompt: self.prompt.clone(),
            reason,
        };
        if self.user_stage().is_none() {
            return Err(invalid("it has no stage with trigger \"user\""));
        }
        for stage in &self.stages {
            if stage.trigger == Trigger::Tool && stage.tool_name.is_none() {
                return Err(invalid("a stage with trigger \"tool\" has no toolName"));
            }
            if stage.response.is_none() && stage.grounded.is_none() && stage.tool_call.is_none() {
                return Err(invalid(
                    "a stage has no response, grounded answer or toolCall",
                ));
            }
        }
        Ok(())
    }
}

/// Shape of a scenario file: `{"scenarios": [...]}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioFile<S> {
    scenarios: Vec<S>,
}

/// The scenarios of one file, looked up by prompt. `S = Scenario` is a default
/// type parameter: plain `ScenarioSet` means `ScenarioSet<Scenario>`.
#[derive(Debug)]
pub struct ScenarioSet<S = Scenario> {
    /// In file order, for the "only these prompts are supported" message.
    scenarios: Vec<S>,
    /// Normalized prompt to index in `scenarios`.
    index: HashMap<String, usize>,
}

/// Written by hand: `#[derive(Default)]` would demand `S: Default`, although
/// an empty set needs no scenario value at all.
impl<S> Default for ScenarioSet<S> {
    fn default() -> Self {
        Self {
            scenarios: Vec::new(),
            index: HashMap::new(),
        }
    }
}

impl<S: Prompted> ScenarioSet<S> {
    /// Builds a set, rejecting duplicate prompts and invalid scenarios.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::DuplicatePrompt`] or the error of
    /// [`Prompted::validate`]; `path` is only used in the error.
    pub fn new(path: &Path, scenarios: Vec<S>) -> Result<Self, ScenarioError> {
        let mut index = HashMap::with_capacity(scenarios.len());
        for (position, scenario) in scenarios.iter().enumerate() {
            scenario.validate(path)?;
            match index.entry(normalize(scenario.prompt())) {
                Entry::Vacant(slot) => {
                    slot.insert(position);
                }
                Entry::Occupied(_) => {
                    return Err(ScenarioError::DuplicatePrompt {
                        path: path.to_path_buf(),
                        prompt: scenario.prompt().to_string(),
                    });
                }
            }
        }
        Ok(Self { scenarios, index })
    }

    /// Finds the scenario for `prompt`, ignoring case and surrounding whitespace.
    #[must_use]
    pub fn find(&self, prompt: &str) -> Option<&S> {
        self.index
            .get(&normalize(prompt))
            .map(|&position| &self.scenarios[position])
    }

    /// The supported prompts, as written in the file and in file order.
    pub fn prompts(&self) -> impl Iterator<Item = &str> {
        self.scenarios.iter().map(Prompted::prompt)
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

/// Loading needs one more ability: building `S` from JSON. `DeserializeOwned`
/// means "deserializable without borrowing from the input text", which we need
/// because the text is dropped after parsing.
impl<S: Prompted + DeserializeOwned> ScenarioSet<S> {
    /// Parses the JSON text of a scenario file.
    ///
    /// # Errors
    ///
    /// Returns [`ScenarioError::Parse`] for JSON that does not match the
    /// expected shape, or any error from [`ScenarioSet::new`].
    pub fn from_json(path: &Path, json: &str) -> Result<Self, ScenarioError> {
        let file: ScenarioFile<S> =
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
}

/// Every scenario the server knows.
#[derive(Debug, Default)]
pub struct Scenarios {
    /// For `/api/generate`.
    pub generate: ScenarioSet,
    /// For `/api/chat` without tools.
    pub dialog: ScenarioSet,
    /// For `/api/chat/tools` and `/api/chat` with tools.
    pub tools: ScenarioSet<ToolScenario>,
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
            tools: ScenarioSet::load(&dir.join(TOOLS_FILE))?,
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
    InvalidScenario {
        path: PathBuf,
        prompt: String,
        reason: &'static str,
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
            Self::InvalidScenario {
                path,
                prompt,
                reason,
            } => write!(
                f,
                "{}: the scenario for {prompt:?} is invalid: {reason}",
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
            Self::DuplicatePrompt { .. }
            | Self::NoResponse { .. }
            | Self::InvalidScenario { .. } => None,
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
            // `S = Scenario` is only a default for type positions; in an
            // expression with nothing to infer from, name the type.
            let error = ScenarioSet::<Scenario>::from_json(path(), json).unwrap_err();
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

    fn tools(json: &str) -> Result<ScenarioSet<ToolScenario>, ScenarioError> {
        ScenarioSet::from_json(path(), json)
    }

    const TOOL_SCENARIO: &str = r#"{"scenarios": [{"name": "n", "prompt": "Phones?", "stages": [
        {"trigger": "user", "toolCall": {"name": "list_products", "arguments": {"limit": 5}}},
        {"trigger": "tool", "toolName": " List_Products ", "response": "Here they are."}
    ]}]}"#;

    #[test]
    fn parses_tool_scenarios_and_finds_their_stages() {
        let set = tools(TOOL_SCENARIO).unwrap();
        let scenario = set.find("phones?").unwrap();

        let user = scenario.user_stage().unwrap();
        assert_eq!(user.tool_call.as_ref().unwrap().name, "list_products");
        assert_eq!(user.tool_call.as_ref().unwrap().arguments["limit"], 5);
        assert_eq!(
            scenario
                .tool_stage("LIST_PRODUCTS")
                .unwrap()
                .response
                .as_deref(),
            Some("Here they are.")
        );
        assert!(scenario.tool_stage("get_product_snapshot").is_none());
    }

    #[test]
    fn rejects_unknown_triggers_and_fields() {
        let unknown_trigger =
            TOOL_SCENARIO.replace(r#""trigger": "tool""#, r#""trigger": "timer""#);
        let unknown_field = TOOL_SCENARIO.replace(r#""response""#, r#""reply""#);

        assert!(matches!(
            tools(&unknown_trigger),
            Err(ScenarioError::Parse { .. })
        ));
        assert!(matches!(
            tools(&unknown_field),
            Err(ScenarioError::Parse { .. })
        ));
    }

    #[test]
    fn rejects_tool_scenarios_that_cannot_run() {
        let no_user_stage = TOOL_SCENARIO.replace(
            r#""trigger": "user""#,
            r#""trigger": "tool", "toolName": "x""#,
        );
        let no_tool_name = TOOL_SCENARIO.replace(r#""toolName": " List_Products ", "#, "");
        let nothing_to_do = TOOL_SCENARIO.replace(r#", "response": "Here they are.""#, "");

        for (json, reason) in [
            (no_user_stage, "it has no stage with trigger \"user\""),
            (
                no_tool_name,
                "a stage with trigger \"tool\" has no toolName",
            ),
            (
                nothing_to_do,
                "a stage has no response, grounded answer or toolCall",
            ),
        ] {
            let error = tools(&json).unwrap_err();
            assert!(
                matches!(&error, ScenarioError::InvalidScenario { reason: r, .. } if *r == reason),
                "{error}"
            );
        }
    }

    #[test]
    fn an_empty_set_finds_nothing() {
        let set = ScenarioSet::<Scenario>::from_json(path(), r#"{"scenarios": []}"#).unwrap();

        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert!(set.find("anything").is_none());
        assert_eq!(set.prompts().count(), 0);
    }

    #[test]
    fn matches_non_ascii_prompts_ignoring_case() {
        let set = ScenarioSet::new(path(), vec![scenario("Zażółć gęślą", answer("ok"))]).unwrap();

        assert!(set.find("ZAŻÓŁĆ GĘŚLĄ").is_some());
        let duplicate = ScenarioSet::new(
            path(),
            vec![
                scenario("zażółć", answer("1")),
                scenario("ZAŻÓŁĆ", answer("2")),
            ],
        );
        assert!(matches!(
            duplicate,
            Err(ScenarioError::DuplicatePrompt { .. })
        ));
    }

    #[test]
    fn keeps_inner_whitespace_significant() {
        let set =
            ScenarioSet::new(path(), vec![scenario("Summarize the plan", answer("ok"))]).unwrap();

        assert!(set.find("Summarize  the plan").is_none());
    }

    #[test]
    fn accepts_a_blank_response_chunk_as_a_response() {
        assert!(ScenarioSet::new(path(), vec![scenario("Hi", answer("  "))]).is_ok());
    }

    #[test]
    fn rejects_files_without_the_scenarios_list_or_with_wrong_types() {
        for json in [
            "{}",
            r#"{"scenarios": {}}"#,
            r#"{"scenarios": [{"prompt": 1, "chunks": []}]}"#,
            r#"{"scenarios": [{"prompt": "Hi", "chunks": [{"response": 1}]}]}"#,
            r#"{"scenarios": [], "version": 2}"#,
        ] {
            let error = ScenarioSet::<Scenario>::from_json(path(), json).unwrap_err();
            assert!(
                matches!(error, ScenarioError::Parse { .. }),
                "{json}: {error}"
            );
        }
    }

    #[test]
    fn explains_every_load_error_with_the_path() {
        use std::error::Error;

        let parse = ScenarioSet::<Scenario>::from_json(path(), "[").unwrap_err();
        assert_eq!(parse.to_string(), "test.json is not a valid scenario file");
        assert!(parse.source().is_some());

        let no_response = ScenarioSet::new(
            path(),
            vec![scenario("Hi", vec![Chunk::Thinking("x".into())])],
        )
        .unwrap_err();
        assert_eq!(
            no_response.to_string(),
            r#"test.json: the scenario for "Hi" has no response chunk"#
        );
        assert!(no_response.source().is_none());

        let invalid =
            tools(&TOOL_SCENARIO.replace(r#", "response": "Here they are.""#, "")).unwrap_err();
        assert_eq!(
            invalid.to_string(),
            r#"test.json: the scenario for "Phones?" is invalid: a stage has no response, grounded answer or toolCall"#
        );
    }

    #[test]
    fn finds_tool_stages_only_by_trigger_tool() {
        let json = r#"{"scenarios": [{"name": "n", "prompt": "P", "stages": [
            {"trigger": "user", "toolName": "list_products", "response": "first"},
            {"trigger": "user", "response": "second"},
            {"trigger": "tool", "toolName": "list_products", "response": "after list"}
        ]}]}"#;
        let set = tools(json).unwrap();
        let scenario = set.find("P").unwrap();

        assert_eq!(
            scenario.user_stage().unwrap().response.as_deref(),
            Some("first")
        );
        assert_eq!(
            scenario
                .tool_stage("list_products")
                .unwrap()
                .response
                .as_deref(),
            Some("after list")
        );
    }

    #[test]
    fn accepts_stages_with_only_a_grounded_answer() {
        let json = r#"{"scenarios": [{"name": "n", "prompt": "P", "stages": [
            {"trigger": "user", "grounded": {"maxPrice": 1500, "closing": "Bye."}}
        ]}]}"#;
        let set = tools(json).unwrap();
        let grounded = set
            .find("P")
            .unwrap()
            .user_stage()
            .unwrap()
            .grounded
            .clone();

        assert_eq!(
            grounded,
            Some(GroundedAnswer {
                list_intro: None,
                empty_answer: None,
                max_price: Some(1500.0),
                closing: Some("Bye.".into()),
            })
        );
    }

    #[test]
    fn defaults_tool_call_arguments_to_empty() {
        let json = r#"{"scenarios": [{"name": "n", "prompt": "P", "stages": [
            {"trigger": "user", "toolCall": {"name": "list_products"}}
        ]}]}"#;
        let set = tools(json).unwrap();
        let call = set
            .find("P")
            .unwrap()
            .user_stage()
            .unwrap()
            .tool_call
            .clone();

        assert_eq!(
            call,
            Some(ToolCallTemplate {
                name: "list_products".into(),
                arguments: serde_json::Map::new(),
            })
        );
    }

    #[test]
    fn rejects_unknown_grounded_fields() {
        let json = r#"{"scenarios": [{"name": "n", "prompt": "P", "stages": [
            {"trigger": "user", "grounded": {"intro": "x"}}
        ]}]}"#;

        assert!(matches!(tools(json), Err(ScenarioError::Parse { .. })));
    }
}
