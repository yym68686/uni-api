//! Read-only projections of configured channel order. This module never invokes

//! route scheduling, key selection, rate admission, or upstream requests.

use crate::config::snapshot::ApiKey;
use crate::config::snapshot::Provider;
use crate::config::snapshot::Snapshot;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::Arc;

type Entry = (Arc<Provider>, String);

pub(crate) fn key_id(token: &str) -> String {
    format!("key-{:x}", Sha256::digest(token.as_bytes()))
}

// The first configured key is the dashboard connection credential. This grants
// catalog inspection, diagnostics and process-local routing controls. It does
// not grant persistent configuration mutation or unrelated administrator APIs.
pub(crate) fn can_inspect_all(snapshot: &Snapshot, caller: &ApiKey) -> bool {
    snapshot
        .api_key_order
        .first()
        .is_some_and(|token| token == caller.token.as_ref())
        || caller.role.eq_ignore_ascii_case("admin")
        || caller.role.to_ascii_lowercase().starts_with("admin-")
}

pub(crate) fn visible_keys(snapshot: &Snapshot, caller: &ApiKey, internal: bool) -> Vec<Value> {
    key_directory(snapshot)
        .into_iter()
        .map(|mut key| {
            key["is_current"] = json!(key["key_id"].as_str() == Some(&key_id(&caller.token)));
            key
        })
        .filter(|key| {
            key["enabled"] == true
                || (internal
                    && !snapshot
                        .routing
                        .deleted(key["key_id"].as_str().unwrap_or_default()))
        })
        .collect()
}

pub(crate) fn key_directory(snapshot: &Snapshot) -> Vec<Value> {
    snapshot.api_key_order.iter().enumerate()
        .filter_map(|(index, token)| {
            snapshot.api_keys.get(token)?;
            // Never return a complete credential, including unusually short keys.
            let prefix = if token.chars().count() > 14 {
                format!("{}…{}", token.chars().take(7).collect::<String>(), token.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect::<String>())
            } else { "••••".to_owned() };
            Some(json!({"key_id":key_id(token),"prefix":prefix,"position":index+1,"enabled":snapshot.routing.enabled(token)}))
        }).collect()
}

pub(crate) fn entries(
    snapshot: &Snapshot,
    caller: &ApiKey,
    selected_id: Option<&str>,
) -> Result<Vec<Entry>, u16> {
    if !can_inspect_all(snapshot, caller) {
        return Err(403);
    }
    if let Some(id) = selected_id.filter(|id| !id.is_empty()) {
        let selected = snapshot
            .api_key_order
            .iter()
            .filter_map(|token| snapshot.api_keys.get(token))
            .find(|key| key_id(&key.token) == id)
            .ok_or(404u16)?;
        return Ok(ordered_entries(snapshot, selected)
            .into_iter()
            .filter(|(p, model)| visible(snapshot, selected, model, p))
            .collect());
    }
    Ok(snapshot
        .providers
        .iter()
        .flat_map(|p| provider_entries(p, None))
        .collect())
}

fn provider_entries(provider: &Arc<Provider>, model: Option<&str>) -> Vec<Entry> {
    let models: BTreeSet<_> = provider
        .models
        .keys()
        .filter(|name| model.is_none_or(|wanted| name.as_str() == wanted))
        .cloned()
        .collect();
    models
        .into_iter()
        .map(|name| (provider.clone(), name))
        .collect()
}

#[derive(Default)]
struct Expansion {
    entries: Vec<Entry>,
    seen_entries: BTreeSet<(String, String)>,
    expanded_keys: BTreeSet<(String, Option<String>)>,
}

impl Expansion {
    fn append(&mut self, entries: Vec<Entry>) {
        for (provider, model) in entries {
            if self
                .seen_entries
                .insert((provider.name.to_string(), model.clone()))
            {
                self.entries.push((provider, model));
            }
        }
    }
    fn walk(&mut self, snapshot: &Snapshot, key: &ApiKey, only_model: Option<&str>) {
        // Memoizing each key/model pair preserves first occurrence order, avoids
        // exponential expansion of shared subgraphs, and terminates cycles.
        if !self
            .expanded_keys
            .insert((key.token.to_string(), only_model.map(str::to_owned)))
        {
            return;
        }
        let rules: Vec<&str> = key
            .preferences
            .get("__route_graph")
            .and_then(Value::as_array)
            .map(|rules| rules.iter().filter_map(Value::as_str).collect())
            .unwrap_or_else(|| key.model_rules.iter().map(String::as_str).collect());
        for rule in rules {
            let rule = rule.trim();
            if rule == "all" {
                for provider in snapshot.providers.iter() {
                    self.append(provider_entries(provider, only_model));
                }
            } else if let Some(model) = rule.strip_prefix('<').and_then(|v| v.strip_suffix('>')) {
                self.global_model(snapshot, model, only_model);
            } else if let Some((alias, requested)) = rule.split_once('/') {
                if requested != "*" && only_model.is_some_and(|wanted| wanted != requested) {
                    continue;
                }
                let model = if requested == "*" {
                    only_model
                } else {
                    Some(requested)
                };
                if let Some(child) = snapshot.api_keys.get(alias) {
                    self.walk(snapshot, child, model);
                } else if let Some(provider) = snapshot.providers_by_name.get(alias) {
                    self.append(provider_entries(provider, model));
                }
            } else {
                self.global_model(snapshot, rule, only_model);
            }
        }
    }
    fn global_model(&mut self, snapshot: &Snapshot, model: &str, only_model: Option<&str>) {
        if only_model.is_some_and(|wanted| wanted != model) {
            return;
        }
        for provider in snapshot.providers.iter() {
            self.append(provider_entries(provider, Some(model)));
        }
    }
}

pub(crate) fn ordered_entries(snapshot: &Snapshot, key: &ApiKey) -> Vec<Entry> {
    let mut entries = legacy_entries(snapshot, key);
    snapshot
        .routing
        .replace_catalog(snapshot, key, &mut entries);
    entries
}

pub(crate) fn visible(snapshot: &Snapshot, key: &ApiKey, model: &str, provider: &Provider) -> bool {
    snapshot.routing.explicit(&key_id(&key.token), model)
        || crate::control::channels::temporary_allowed(provider, key)
}

pub(crate) fn legacy_entries(snapshot: &Snapshot, key: &ApiKey) -> Vec<Entry> {
    let mut expansion = Expansion::default();
    expansion.walk(snapshot, key, None);
    expansion.entries
}

// Internal imports use their destination's legacy order, not its public
// assignments. Managed (and retired) keys have no legacy serving rules;
// their owned copies are still valid internal configuration.
pub(crate) fn internal_entries(snapshot: &Snapshot, id: &str) -> Vec<Entry> {
    let mut expansion = Expansion::default();
    if let Some(key) = snapshot
        .api_keys
        .values()
        .find(|key| key_id(&key.token) == id)
    {
        expansion.append(
            legacy_entries(snapshot, key)
                .into_iter()
                .filter(|(provider, _)| crate::control::channels::temporary_allowed(provider, key))
                .collect(),
        );
    }
    for provider in snapshot.providers.iter().filter(|provider| {
        provider
            .preferences
            .get("__temporary_key_id")
            .and_then(Value::as_str)
            == Some(id)
    }) {
        expansion.append(provider_entries(provider, None));
    }
    expansion.entries
}
