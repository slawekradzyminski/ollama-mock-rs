//! The models this mock pretends to have pulled. Compare with `ModelCatalog.java`.

/// Extra models accepted besides the default. The frontend's default model and
/// the Docker Model Runner names stay accepted, so the UI works out of the box.
pub const DEFAULT_EXTRA_MODELS: [&str; 2] = [
    "hf.co/prism-ml/Bonsai-27B-gguf:Q1_0",
    "hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
];

/// Returns the model name a reply is attributed to: the default model when
/// `requested` is blank, `requested` itself when it is known, and `None`
/// otherwise.
///
/// Like real Ollama, a name without a tag means `:latest`, and case does not
/// matter, so `Llama3` matches `llama3:latest`.
///
/// Both inputs are borrowed and the result points into one of them, so the
/// signature needs one named lifetime `'a` that covers all of them.
pub fn resolve<'a>(
    default_model: &'a str,
    extra_models: &'a [String],
    requested: &'a str,
) -> Option<&'a str> {
    if requested.trim().is_empty() {
        return Some(default_model);
    }
    let wanted = with_tag(requested);
    std::iter::once(default_model)
        .chain(extra_models.iter().map(String::as_str))
        .any(|known| with_tag(known) == wanted)
        .then_some(requested)
}

/// `"Llama3"` becomes `"llama3:latest"`; a tag after the last `/` is kept.
fn with_tag(model: &str) -> String {
    let model = model.trim().to_lowercase();
    let name_start = model.rfind('/').map_or(0, |slash| slash + 1);
    if model[name_start..].contains(':') {
        model
    } else {
        model + ":latest"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extra() -> Vec<String> {
        DEFAULT_EXTRA_MODELS.map(String::from).to_vec()
    }

    #[test]
    fn uses_the_default_model_when_none_is_requested() {
        assert_eq!(resolve("qwen3.5:2b", &extra(), ""), Some("qwen3.5:2b"));
        assert_eq!(resolve("qwen3.5:2b", &extra(), "  "), Some("qwen3.5:2b"));
    }

    #[test]
    fn accepts_known_models_as_written() {
        let extra = extra();
        assert_eq!(
            resolve("qwen3.5:2b", &extra, "QWEN3.5:2B"),
            Some("QWEN3.5:2B")
        );
        assert_eq!(
            resolve("qwen3.5:2b", &extra, "hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"),
            Some("hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M")
        );
    }

    #[test]
    fn treats_a_missing_tag_as_latest() {
        assert_eq!(
            resolve("llama3", &[], "llama3:latest"),
            Some("llama3:latest")
        );
        assert_eq!(resolve("llama3:latest", &[], "Llama3"), Some("Llama3"));
        assert_eq!(resolve("llama3", &[], "llama3:8b"), None);
    }

    #[test]
    fn looks_for_the_tag_only_after_the_last_slash() {
        let extra = vec!["localhost:5000/team/model".to_string()];
        assert_eq!(
            resolve("qwen3.5:2b", &extra, "localhost:5000/team/model:latest"),
            Some("localhost:5000/team/model:latest")
        );
    }

    #[test]
    fn rejects_unknown_models() {
        assert_eq!(resolve("qwen3.5:2b", &extra(), "m"), None);
        assert_eq!(resolve("qwen3.5:2b", &extra(), "qwen3.5"), None);
    }

    #[test]
    fn ignores_surrounding_whitespace_but_echoes_the_name_as_sent() {
        assert_eq!(
            resolve("qwen3.5:2b", &[], " qwen3.5:2b "),
            Some(" qwen3.5:2b ")
        );
    }

    #[test]
    fn compares_namespaced_names_ignoring_case() {
        let extra = extra();

        assert_eq!(
            resolve("qwen3.5:2b", &extra, "HF.CO/Unsloth/qwen3.5-2b-gguf:q4_k_m"),
            Some("HF.CO/Unsloth/qwen3.5-2b-gguf:q4_k_m")
        );
        assert_eq!(
            resolve("qwen3.5:2b", &extra, "hf.co/unsloth/Qwen3.5-2B-GGUF"),
            None
        );
    }
}
