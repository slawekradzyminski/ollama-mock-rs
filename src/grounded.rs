//! Builds tool-chat answers from the tool messages of the current turn: the
//! products a `list_products` result returned and the product a
//! `get_product_snapshot` result described. Nothing outside those results is
//! named. Compare with `ToolAnswerComposer.java`.
//!
//! Tool results arrive as JSON text whose shape we do not control, so they are
//! read as `serde_json::Value` rather than into structs.

use serde_json::{Map, Value, json};

use crate::chat::IncomingMessage;
use crate::scenarios::GroundedAnswer;
use crate::stream::has_text;

pub const LIST_PRODUCTS: &str = "list_products";
pub const PRODUCT_SNAPSHOT: &str = "get_product_snapshot";
/// Argument placeholder for the id of the first product `list_products` returned.
pub const FIRST_LISTED_PRODUCT_ID: &str = "{{firstListedProductId}}";

/// The answer for `answer`'s scenario, built from the results in `turn`.
#[must_use]
pub fn compose(answer: &GroundedAnswer, turn: &[IncomingMessage]) -> String {
    let mut sentences = Vec::new();
    if let Some(result) = latest_tool_result(turn, LIST_PRODUCTS) {
        sentences.push(describe_list(answer, &result));
    }
    if let Some(result) = latest_tool_result(turn, PRODUCT_SNAPSHOT) {
        sentences.push(describe_snapshot(&result));
    }
    if sentences.is_empty() {
        sentences.push(
            "No tool result was returned, so there is nothing from the catalog to report.".into(),
        );
    }
    if let Some(closing) = trimmed(answer.closing.as_deref()) {
        sentences.push(closing.to_string());
    }
    sentences.join(" ")
}

/// `arguments` with every [`FIRST_LISTED_PRODUCT_ID`] replaced by the id of
/// the first product the latest `list_products` result returned. `None` when
/// a placeholder is used but there is no such product.
#[must_use]
pub fn resolve_arguments(
    arguments: &Map<String, Value>,
    turn: &[IncomingMessage],
) -> Option<Map<String, Value>> {
    let placeholder = Value::from(FIRST_LISTED_PRODUCT_ID);
    if !arguments.values().any(|value| *value == placeholder) {
        return Some(arguments.clone());
    }
    let result = latest_tool_result(turn, LIST_PRODUCTS)?;
    // Only a whole-number id can be passed on; anything else counts as no product.
    let id = Value::from(listed_products(&result).first()?.get("id")?.as_i64()?);
    Some(
        arguments
            .iter()
            .map(|(key, value)| {
                let value = if *value == placeholder {
                    id.clone()
                } else {
                    value.clone()
                };
                (key.clone(), value)
            })
            .collect(),
    )
}

fn describe_list(answer: &GroundedAnswer, result: &Value) -> String {
    if let Some(error) = error_of(result) {
        return format!("The catalog lookup failed: {}.", strip_period(&error));
    }
    let matching: Vec<&Value> = listed_products(result)
        .iter()
        .filter(|product| within_price(product, answer.max_price))
        .collect();
    if matching.is_empty() {
        return trimmed(answer.empty_answer.as_deref())
            .unwrap_or("The catalog returned no matching products.")
            .to_string();
    }
    let intro = trimmed(answer.list_intro.as_deref()).unwrap_or("The catalog returned:");
    let names: Vec<String> = matching
        .iter()
        .map(|product| describe_product(product))
        .collect();
    let unpriced = matching.iter().any(|product| !product["price"].is_number());
    let caveat = match (answer.max_price, unpriced) {
        // `{}` prints 1500.0 as "1500", like Java's `stripTrailingZeros`.
        (Some(max_price), true) => format!(
            " The catalog list has no prices, so I cannot confirm which of them cost under ${max_price}."
        ),
        _ => String::new(),
    };
    format!("{intro} {}.{caveat}", join_names(&names))
}

fn describe_snapshot(result: &Value) -> String {
    if let Some(error) = error_of(result) {
        return format!(
            "The product snapshot lookup failed: {}.",
            strip_period(&error)
        );
    }
    format!(
        "Snapshot for {}: priced at {} with {} unit(s) in stock.",
        text(result, "name"),
        price(&result["price"]),
        text(result, "stockQuantity")
    )
}

/// `list_products` returns ids and names only; price and stock are added when
/// a result carries them.
fn describe_product(product: &Value) -> String {
    let mut details = Vec::new();
    if product["price"].is_number() {
        details.push(price(&product["price"]));
    }
    if let Some(stock) = product["stockQuantity"].as_number() {
        details.push(format!("{stock} in stock"));
    }
    let name = text(product, "name");
    if details.is_empty() {
        name
    } else {
        format!("{name} ({})", details.join(", "))
    }
}

/// The `products` array of a result, or nothing. `value["key"]` on a
/// `serde_json::Value` never panics: a missing key gives `Value::Null`.
fn listed_products(result: &Value) -> &[Value] {
    result["products"].as_array().map_or(&[], Vec::as_slice)
}

/// Without a price a product cannot be excluded; the answer then says the
/// prices are unconfirmed.
fn within_price(product: &Value, max_price: Option<f64>) -> bool {
    match (max_price, product["price"].as_f64()) {
        (Some(max), Some(price)) => price <= max,
        _ => true,
    }
}

/// The newest result of `tool_name` in `turn`, parsed.
fn latest_tool_result(turn: &[IncomingMessage], tool_name: &str) -> Option<Value> {
    turn.iter()
        .rev()
        .find(|message| {
            is_role(message, "tool")
                && message
                    .tool_name
                    .as_deref()
                    .is_some_and(|name| name.eq_ignore_ascii_case(tool_name))
        })
        .map(|message| parse(message.content.as_deref()))
}

pub(crate) fn is_role(message: &IncomingMessage, role: &str) -> bool {
    message
        .role
        .as_deref()
        .is_some_and(|actual| actual.eq_ignore_ascii_case(role))
}

/// A tool result as a JSON object; anything else becomes `{"error": ...}`,
/// which the answer then reports.
fn parse(content: Option<&str>) -> Value {
    let Some(content) = content.filter(|content| has_text(content)) else {
        return json!({ "error": "the tool returned no content" });
    };
    match serde_json::from_str::<Value>(content) {
        Ok(object @ Value::Object(_)) => object,
        Ok(_) => json!({ "error": "the tool result is not a JSON object" }),
        Err(_) => json!({ "error": "the tool result is not valid JSON" }),
    }
}

fn error_of(result: &Value) -> Option<String> {
    let error = &result["error"];
    (!error.is_null()).then(|| value_text(error))
}

/// `"A"`, `"A and B"`, `"A, B and C"`.
fn join_names(names: &[String]) -> String {
    match names {
        [] => String::new(),
        [only] => only.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// `$999.00`; a non-number is "an unknown price".
fn price(value: &Value) -> String {
    value
        .as_f64()
        .map_or_else(|| "an unknown price".into(), |price| format!("${price:.2}"))
}

/// A field as text, or "unknown" when it is missing or `null`.
fn text(node: &Value, field: &str) -> String {
    match &node[field] {
        Value::Null => "unknown".into(),
        value => value_text(value),
    }
}

/// Strings without their quotes; anything else as JSON.
fn value_text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

fn strip_period(message: &str) -> &str {
    message.strip_suffix('.').unwrap_or(message)
}

fn trimmed(text: Option<&str>) -> Option<&str> {
    text.map(str::trim).filter(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, content: &str) -> IncomingMessage {
        IncomingMessage {
            role: Some("tool".into()),
            content: Some(content.into()),
            tool_name: Some(name.into()),
        }
    }

    fn answer() -> GroundedAnswer {
        GroundedAnswer {
            list_intro: Some("In stock:".into()),
            empty_answer: Some("Nothing in stock.".into()),
            max_price: None,
            closing: None,
        }
    }

    const PHONES: &str = r#"{"products": [
        {"id": 7, "name": "iPhone 15"},
        {"id": 9, "name": "iPhone 15 Pro", "price": 1199.5, "stockQuantity": 3}
    ]}"#;

    #[test]
    fn lists_the_returned_products_and_describes_the_snapshot() {
        let turn = [
            tool("list_products", PHONES),
            tool(
                "get_product_snapshot",
                r#"{"id": 7, "name": "iPhone 15", "price": 999, "stockQuantity": 12}"#,
            ),
        ];

        assert_eq!(
            compose(&answer(), &turn),
            "In stock: iPhone 15 and iPhone 15 Pro ($1199.50, 3 in stock). \
             Snapshot for iPhone 15: priced at $999.00 with 12 unit(s) in stock."
        );
    }

    #[test]
    fn uses_the_newest_result_and_appends_the_closing() {
        let turn = [
            tool("list_products", r#"{"products": [{"name": "Old"}]}"#),
            tool(
                "LIST_PRODUCTS",
                r#"{"products": [{"name": "A"}, {"name": "B"}, {"name": "C"}]}"#,
            ),
        ];
        let answer = GroundedAnswer {
            closing: Some("  Done. ".into()),
            ..answer()
        };

        assert_eq!(compose(&answer, &turn), "In stock: A, B and C. Done.");
    }

    #[test]
    fn falls_back_when_nothing_matches_or_nothing_came_back() {
        let empty = [tool("list_products", r#"{"products": []}"#)];
        let defaults = GroundedAnswer {
            list_intro: None,
            empty_answer: None,
            max_price: None,
            closing: None,
        };

        assert_eq!(compose(&answer(), &empty), "Nothing in stock.");
        assert_eq!(
            compose(&defaults, &empty),
            "The catalog returned no matching products."
        );
        assert_eq!(
            compose(&answer(), &[]),
            "No tool result was returned, so there is nothing from the catalog to report."
        );
    }

    #[test]
    fn filters_by_price_and_admits_when_prices_are_missing() {
        let turn = [tool(
            "list_products",
            r#"{"products": [
                {"name": "Cheap", "price": 999.99},
                {"name": "Pricey", "price": 1500.01},
                {"name": "Mystery"}
            ]}"#,
        )];
        let answer = GroundedAnswer {
            max_price: Some(1500.0),
            ..answer()
        };

        assert_eq!(
            compose(&answer, &turn),
            "In stock: Cheap ($999.99) and Mystery. \
             The catalog list has no prices, so I cannot confirm which of them cost under $1500."
        );
    }

    #[test]
    fn reports_broken_tool_results() {
        for (content, reason) in [
            ("", "the tool returned no content"),
            ("[1, 2]", "the tool result is not a JSON object"),
            ("{oops", "the tool result is not valid JSON"),
            (r#"{"error": "catalog offline."}"#, "catalog offline"),
        ] {
            let turn = [tool("list_products", content)];
            assert_eq!(
                compose(&answer(), &turn),
                format!("The catalog lookup failed: {reason}."),
                "{content:?}"
            );
        }
        let turn = [tool(
            "get_product_snapshot",
            r#"{"name": "X", "price": "n/a"}"#,
        )];
        assert_eq!(
            compose(&answer(), &turn),
            "Snapshot for X: priced at an unknown price with unknown unit(s) in stock."
        );
    }

    #[test]
    fn replaces_the_placeholder_with_the_first_listed_id() {
        let arguments = json!({ "productId": FIRST_LISTED_PRODUCT_ID, "verbose": true });
        let arguments = arguments.as_object().unwrap();

        assert_eq!(
            resolve_arguments(arguments, &[tool("list_products", PHONES)]),
            json!({ "productId": 7, "verbose": true })
                .as_object()
                .cloned()
        );
        assert_eq!(
            resolve_arguments(arguments, &[tool("list_products", r#"{"products": []}"#)]),
            None
        );
        assert_eq!(resolve_arguments(arguments, &[]), None);
    }

    #[test]
    fn keeps_arguments_without_a_placeholder() {
        let arguments = json!({ "category": "electronics", "limit": 25 });

        assert_eq!(
            resolve_arguments(arguments.as_object().unwrap(), &[]),
            arguments.as_object().cloned()
        );
    }

    #[test]
    fn needs_a_whole_number_id_for_the_placeholder() {
        let arguments = json!({ "productId": FIRST_LISTED_PRODUCT_ID });
        let turn = [tool(
            "list_products",
            r#"{"products": [{"id": 7.5, "name": "Half"}]}"#,
        )];

        assert_eq!(
            resolve_arguments(arguments.as_object().unwrap(), &turn),
            None
        );
    }

    #[test]
    fn formats_prices_with_two_decimals() {
        assert_eq!(price(&json!(999)), "$999.00");
        assert_eq!(price(&json!(1199.5)), "$1199.50");
        assert_eq!(price(&json!("n/a")), "an unknown price");
    }
}
