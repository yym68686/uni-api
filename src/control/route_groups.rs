use crate::config::snapshot::{ApiKey, Provider, Snapshot};
use crate::control::channels::Controls;
use crate::runtime::state::GatewayRuntime;
use axum::http::{HeaderMap, StatusCode};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub(crate) const PATH: &str = "/v1/route-groups";
pub(crate) const KEY_SECRET_PATH: &str = "/v1/route-groups/key-secret";
type Failure = (StatusCode, String);

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Routing {
    #[serde(default)]
    groups: BTreeMap<String, Group>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    legacy_names: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    access_programs_groups: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    token_verification_groups: BTreeMap<String, TokenVerification>,
    #[serde(default)]
    keys: BTreeMap<String, Key>,
    #[serde(default)]
    last_operation: String,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenVerification {
    enabled: bool,
    api_key: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TokenVerificationUpdate {
    enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    api_key: Option<String>,
}

fn valid_openai_key(key: &str) -> bool {
    key.starts_with("sk-")
        && key.len() > 3
        && key.len() <= 512
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Group {
    name: String,
    model: String,
    channels: Vec<String>,
    #[serde(default)]
    disabled: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    imported_owner: String,
}

impl Group {
    // Project the group's real provider mapping onto this caller's public name.
    // Protocol selection, request conversion and cooldowns then see the same
    // upstream as a direct request. Never modify the shared provider catalog.
    fn provider(&self, snapshot: &Snapshot, name: &str, public: &str) -> Option<Arc<Provider>> {
        let provider = snapshot.providers_by_name.get(name)?;
        let upstream = provider.models.get(&self.model)?;
        if provider.models.get(public) == Some(upstream) {
            return Some(provider.clone());
        }
        let mut projected = (**provider).clone();
        Arc::make_mut(&mut projected.models).insert(public.to_owned(), upstream.clone());
        Some(Arc::new(projected))
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    token: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    disabled: bool,
    #[serde(default)]
    deleted: bool,
    // An explicit null removes authorization even for a legacy wildcard rule.
    #[serde(default)]
    models: BTreeMap<String, Option<String>>,
    // Pausing a model must not remove its binding or materialize a legacy route.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    disabled_models: BTreeSet<String>,
}

#[derive(Deserialize)]
pub(crate) struct Mutation {
    revision: String,
    operation_id: String,
    #[serde(flatten)]
    action: Action,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    SaveGroup {
        #[serde(default)]
        id: String,
        name: String,
        model: String,
        channels: Vec<String>,
        #[serde(default)]
        disabled: BTreeSet<String>,
    },
    RemoveGroup {
        id: String,
    },
    RenameGroup {
        id: String,
        model: String,
        name: String,
    },
    SetGroupAccessPrograms {
        id: String,
        model: String,
        enabled: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_verification: Option<TokenVerificationUpdate>,
    },
    CreateKey {
        name: String,
    },
    RenameKey {
        id: String,
        name: String,
    },
    CreateChannel {
        id: String,
        model: String,
        definition: Value,
    },
    KeyStatus {
        id: String,
        enabled: bool,
    },
    ModelStatus {
        id: String,
        model: String,
        enabled: bool,
    },
    DeleteKey {
        id: String,
    },
    Assign {
        id: String,
        model: String,
        group: Option<String>,
        // Cross-model assignment requires an explicit target. Older clients
        // retain the same-model invariant, including stale mutation retries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group_model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enabled: Option<bool>,
    },
}

fn bad(message: &str) -> Failure {
    (StatusCode::BAD_REQUEST, message.into())
}

fn valid_label(label: &str, max: usize) -> bool {
    !label.is_empty() && label.len() <= max && !label.chars().any(char::is_control)
}

fn legacy_group_id(key: &str, model: &str) -> String {
    format!(
        "default-{}",
        crate::control::settings::digest(&(key, model))
    )
}

impl Routing {
    pub(crate) fn is_empty(&self) -> bool {
        self.groups.is_empty()
            && self.legacy_names.is_empty()
            && self.access_programs_groups.is_empty()
            && self.token_verification_groups.is_empty()
            && self.keys.is_empty()
            && self.last_operation.is_empty()
    }

    pub(crate) fn digest(&self) -> String {
        if self.is_empty() {
            String::new()
        } else {
            crate::control::settings::digest(self)
        }
    }

    pub(crate) fn is_managed_key(&self, token: &str) -> bool {
        self.keys
            .get(&crate::routing::catalog::key_id(token))
            .is_some_and(|key| !key.token.is_empty())
    }

    pub(crate) fn deleted(&self, id: &str) -> bool {
        self.keys.get(id).is_some_and(|key| key.deleted)
    }

    pub(crate) fn knows_key(&self, id: &str) -> bool {
        self.keys
            .get(id)
            .is_some_and(|key| !key.token.is_empty() || key.deleted)
    }

    pub(crate) fn enabled(&self, token: &str) -> bool {
        self.keys.is_empty()
            || self
                .keys
                .get(&crate::routing::catalog::key_id(token))
                .is_none_or(|key| !key.disabled && !key.deleted)
    }

    pub(crate) fn install_keys(&self, snapshot: &mut Snapshot) {
        for key in self.keys.values().filter(|key| !key.token.is_empty()) {
            let token = &key.token;
            Arc::make_mut(&mut snapshot.api_key_order).push(token.clone());
            Arc::make_mut(&mut snapshot.api_keys).insert(
                token.clone(),
                Arc::new(ApiKey {
                    token: token.as_str().into(),
                    model_rules: Arc::default(),
                    role: "user".into(),
                    preferences: Arc::default(),
                    weights: Arc::default(),
                    native_supported: true,
                }),
            );
        }
    }

    fn assignment(&self, key_id: &str, model: &str) -> Option<Option<&Group>> {
        let key = self.keys.get(key_id)?;
        if key.disabled_models.contains(model) {
            return Some(None);
        }
        let selected = key.models.get(model)?;
        Some(selected.as_ref().and_then(|id| self.groups.get(id)))
    }

    pub(crate) fn explicit(&self, key_id: &str, model: &str) -> bool {
        self.assignment(key_id, model).is_some()
    }

    pub(crate) fn overrides(&self, key_id: &str) -> impl Iterator<Item = &String> {
        self.keys
            .get(key_id)
            .into_iter()
            .flat_map(|key| key.models.keys().chain(&key.disabled_models))
    }

    pub(crate) fn providers(
        &self,
        snapshot: &Snapshot,
        key: &ApiKey,
        model: &str,
    ) -> Option<Vec<Arc<crate::config::snapshot::Provider>>> {
        if self.keys.is_empty() || key.preferences.contains_key("__diagnostic_provider") {
            return None;
        }
        let group = self.assignment(&crate::routing::catalog::key_id(&key.token), model)?;
        Some(
            group
                .into_iter()
                .flat_map(|group| {
                    group
                        .channels
                        .iter()
                        .filter_map(move |name| group.provider(snapshot, name, model))
                })
                .collect(),
        )
    }

    pub(crate) fn replace_catalog(
        &self,
        snapshot: &Snapshot,
        key: &ApiKey,
        entries: &mut Vec<(Arc<crate::config::snapshot::Provider>, String)>,
    ) {
        let id = crate::routing::catalog::key_id(&key.token);
        let Some(key) = self.keys.get(&id) else {
            return;
        };
        entries.retain(|(_, model)| {
            !key.models.contains_key(model) && !key.disabled_models.contains(model)
        });
        entries.extend(self.group_entries(snapshot, &id));
    }

    pub(crate) fn group_entries<'a>(
        &'a self,
        snapshot: &'a Snapshot,
        id: &str,
    ) -> impl Iterator<Item = (Arc<crate::config::snapshot::Provider>, String)> + 'a {
        self.keys.get(id).into_iter().flat_map(move |key| {
            key.models
                .iter()
                .filter(|(model, _)| !key.disabled_models.contains(*model))
                .filter_map(|(model, id)| self.groups.get(id.as_ref()?).map(|group| (model, group)))
                .flat_map(move |(model, group)| {
                    group.channels.iter().filter_map(move |name| {
                        Some((group.provider(snapshot, name, model)?, model.clone()))
                    })
                })
        })
    }

    pub(crate) fn disabled(&self, id: &str, model: &str, provider: &str) -> bool {
        self.assignment(id, model)
            .flatten()
            .is_some_and(|group| group.disabled.contains(provider))
    }

    pub(crate) fn target_disabled(
        &self,
        controls: &Controls,
        id: &str,
        model: &str,
        provider: &str,
    ) -> bool {
        self.assignment(id, model).flatten().is_some_and(|group| {
            group.model != model && controls.disabled("", &group.model, provider)
        })
    }

    pub(crate) fn group_id(&self, token: &str, model: &str) -> Option<&str> {
        if self.keys.is_empty() {
            return None;
        }
        let key = self.keys.get(&crate::routing::catalog::key_id(token))?;
        if key.disabled_models.contains(model) {
            return None;
        }
        key.models.get(model)?.as_deref()
    }

    pub(crate) fn require_access_programs(&self, token: &str, model: &str) -> bool {
        if self.access_programs_groups.is_empty() {
            return false;
        }
        let key_id = crate::routing::catalog::key_id(token);
        match self.keys.get(&key_id) {
            Some(key) if key.disabled_models.contains(model) => false,
            Some(key) if key.models.contains_key(model) => key.models[model]
                .as_ref()
                .is_some_and(|id| self.access_programs_groups.contains(id)),
            _ => self
                .access_programs_groups
                .contains(&legacy_group_id(&key_id, model)),
        }
    }

    pub(crate) fn token_verification_key(&self, token: &str, model: &str) -> Option<&str> {
        if self.token_verification_groups.is_empty() {
            return None;
        }
        let key_id = crate::routing::catalog::key_id(token);
        let legacy;
        let id = match self.keys.get(&key_id) {
            Some(key) if key.disabled || key.deleted || key.disabled_models.contains(model) => {
                return None;
            }
            Some(key) if key.models.contains_key(model) => key.models[model].as_deref()?,
            _ => {
                legacy = legacy_group_id(&key_id, model);
                &legacy
            }
        };
        let settings = self.token_verification_groups.get(id)?;
        settings.enabled.then_some(settings.api_key.as_str())
    }

    fn public_token_verification(&self, group: &str) -> Value {
        let settings = self.token_verification_groups.get(group);
        json!({
            "enabled":settings.is_some_and(|s| s.enabled),
            "key_configured":settings.is_some_and(|s| !s.api_key.is_empty())
        })
    }

    pub(crate) fn revision(&self) -> Option<&str> {
        (!self.last_operation.is_empty()).then_some(self.last_operation.as_str())
    }

    fn materialize(
        &mut self,
        base: &Snapshot,
        snapshot: &Snapshot,
        controls: &Controls,
        id: &str,
        model: &str,
    ) -> bool {
        if self.groups.contains_key(id) {
            return true;
        }
        let resolved = snapshot.api_keys.values().find_map(|caller| {
            let owner = crate::routing::catalog::key_id(&caller.token);
            if self.keys.get(&owner).is_some_and(|key| key.deleted)
                || id != legacy_group_id(&owner, model)
            {
                return None;
            }
            defaults(base, snapshot, controls, caller, &owner)
                .remove(model)
                .map(|group| (owner, group))
        });
        let Some((owner, group)) = resolved else {
            return false;
        };
        self.legacy_names.remove(id);
        self.keys
            .entry(owner)
            .or_default()
            .models
            .insert(model.into(), Some(id.into()));
        self.groups.insert(id.into(), group);
        true
    }

    pub(crate) fn needs_provider(&self, name: &str) -> bool {
        self.groups
            .values()
            .any(|group| group.channels.iter().any(|channel| channel == name))
    }

    pub(crate) fn remove_provider(&mut self, name: &str) -> bool {
        let mut removed = false;
        for group in self.groups.values_mut() {
            let length = group.channels.len();
            group.channels.retain(|channel| channel != name);
            removed |= group.channels.len() != length;
            removed |= group.disabled.remove(name);
        }
        removed
    }

    pub(crate) fn validate(&self, base: &Snapshot, effective: &Snapshot) -> Result<(), Failure> {
        for settings in self.token_verification_groups.values() {
            if (settings.enabled || !settings.api_key.is_empty())
                && !valid_openai_key(&settings.api_key)
            {
                return Err(bad("Invalid OpenAI API key"));
            }
        }
        for (id, key) in &self.keys {
            let original = base
                .api_keys
                .values()
                .find(|caller| crate::routing::catalog::key_id(&caller.token) == *id);
            if !key.token.is_empty()
                && (base.api_keys.contains_key(&key.token)
                    || crate::routing::catalog::key_id(&key.token) != *id
                    || key.deleted
                    || !key.token.starts_with("sk-uni-")
                    || key.token.len() != 71)
            {
                return Err(bad("Invalid managed API key"));
            }
            if (key.disabled || key.deleted)
                && original.is_some_and(|caller| protected(base, caller))
            {
                return Err(bad("The source administrator credential is protected"));
            }
            for (model, group) in &key.models {
                if !valid_label(model, 512)
                    || group
                        .as_ref()
                        .is_some_and(|id| !self.groups.contains_key(id))
                {
                    return Err(bad("API key references an unavailable model group"));
                }
            }
            if key
                .disabled_models
                .iter()
                .any(|model| !valid_label(model, 512))
            {
                return Err(bad("Invalid disabled model"));
            }
        }
        if self
            .legacy_names
            .values()
            .any(|name| !valid_label(name, 520))
        {
            return Err(bad("Invalid routing group name"));
        }
        for (id, group) in &self.groups {
            if !group.imported_owner.is_empty()
                && (*id != imported_group_id(&group.imported_owner, &group.model)
                    || !group.channels.is_empty()
                    || !group.disabled.is_empty())
            {
                return Err(bad("Invalid imported routing group"));
            }
            if !valid_label(&group.name, 520)
                || !valid_label(&group.model, 512)
                || group.channels.iter().collect::<BTreeSet<_>>().len() != group.channels.len()
                || group
                    .disabled
                    .iter()
                    .any(|name| !group.channels.contains(name))
                || group.channels.iter().any(|name| {
                    effective
                        .providers_by_name
                        .get(name)
                        .is_none_or(|provider| !provider.models.contains_key(&group.model))
                })
            {
                return Err(bad(
                    "Group contains an invalid or unavailable channel or model",
                ));
            }
        }
        Ok(())
    }
}

fn protected(base: &Snapshot, key: &ApiKey) -> bool {
    base.api_key_order
        .first()
        .is_some_and(|token| token == key.token.as_ref())
        || key.role.to_ascii_lowercase().contains("admin")
}

fn defaults(
    base: &Snapshot,
    snapshot: &Snapshot,
    controls: &Controls,
    key: &ApiKey,
    id: &str,
) -> BTreeMap<String, Group> {
    let mut routes = BTreeMap::<String, Group>::new();
    let profile = snapshot.routing.keys.get(id);
    for (provider, model) in crate::routing::catalog::legacy_entries(snapshot, key) {
        if !crate::control::channels::temporary_allowed(&provider, key)
            || profile.is_some_and(|key| key.models.contains_key(&model))
        {
            continue;
        }
        let disabled = controls.disabled(id, &model, &provider.name);
        let group = routes.entry(model.clone()).or_insert_with(|| Group {
            name: snapshot
                .routing
                .legacy_names
                .get(&legacy_group_id(id, &model))
                .cloned()
                .unwrap_or_else(|| format!("{model}default")),
            model,
            channels: Vec::new(),
            disabled: BTreeSet::new(),
            imported_owner: String::new(),
        });
        if disabled {
            group.disabled.insert(provider.name.to_string());
        }
        group.channels.push(provider.name.to_string());
    }
    for group in routes.values_mut() {
        if let Some(order) = controls.order(id, &group.model) {
            let priority: BTreeMap<_, _> = order
                .iter()
                .enumerate()
                .map(|(i, name)| (name, i))
                .collect();
            group
                .channels
                .sort_by_key(|name| priority.get(name).copied().unwrap_or(usize::MAX));
        }
    }
    if !base.api_keys.contains_key(key.token.as_ref()) {
        routes.clear();
    }
    routes
}

fn imported_group_id(key: &str, model: &str) -> String {
    format!(
        "imported-{}",
        crate::control::settings::digest(&(key, model))
    )
}

// Only channel copies that actually belong to the destination Key qualify.
// This inventory is administrative: it is not an authorization or serving rule.
fn owned_imports(
    snapshot: &Snapshot,
    controls: &Controls,
) -> BTreeMap<String, BTreeMap<String, Group>> {
    let mut keys = BTreeMap::<String, BTreeMap<String, Group>>::new();
    for provider in snapshot.providers.iter() {
        let Some(owner) = provider
            .preferences
            .get("__temporary_key_id")
            .and_then(Value::as_str)
            .filter(|owner| !owner.is_empty())
        else {
            continue;
        };
        let groups = keys.entry(owner.to_owned()).or_default();
        for model in provider.models.keys() {
            let group = groups.entry(model.clone()).or_insert_with(|| Group {
                name: format!("{model}default"),
                model: model.clone(),
                channels: Vec::new(),
                disabled: BTreeSet::new(),
                imported_owner: owner.to_owned(),
            });
            group.channels.push(provider.name.to_string());
            if controls.disabled(owner, model, &provider.name) {
                group.disabled.insert(provider.name.to_string());
            }
        }
    }
    for (owner, groups) in &mut keys {
        for (model, group) in groups {
            if let Some(order) = controls.order(owner, model) {
                let ranks: BTreeMap<_, _> = order
                    .iter()
                    .enumerate()
                    .map(|(rank, channel)| (channel, rank))
                    .collect();
                group
                    .channels
                    .sort_by_key(|channel| ranks.get(channel).copied().unwrap_or(usize::MAX));
            }
        }
    }
    keys
}

impl Routing {
    pub(crate) fn pause_new_imports(
        &mut self,
        previous: &Snapshot,
        next: &Snapshot,
        controls: &Controls,
    ) {
        let mut owned = owned_imports(next, controls);
        for token in previous.api_key_order.iter() {
            let id = crate::routing::catalog::key_id(token);
            let Some(caller) = previous.api_keys.get(token) else {
                continue;
            };
            let Some(imports) = owned.remove(&id) else {
                continue;
            };
            let before: BTreeSet<_> = crate::routing::catalog::ordered_entries(previous, caller)
                .into_iter()
                .filter(|(provider, model)| {
                    crate::routing::catalog::visible(previous, caller, model, provider)
                })
                .map(|(_, model)| model)
                .collect();
            for model in imports.into_keys().filter(|model| !before.contains(model)) {
                // Keep any explicit assignment as the operator set it.
                let key = self.keys.entry(id.clone()).or_default();
                if !key.models.contains_key(&model) {
                    key.disabled_models.insert(model);
                }
            }
        }
    }

    pub(crate) fn resolve_imported_groups(
        &self,
        snapshot: &Snapshot,
        controls: &Controls,
    ) -> Option<Self> {
        if !self
            .groups
            .values()
            .any(|group| !group.imported_owner.is_empty())
        {
            return None;
        }
        let owned = owned_imports(snapshot, controls);
        let mut effective = self.clone();
        for group in effective
            .groups
            .values_mut()
            .filter(|group| !group.imported_owner.is_empty())
        {
            if let Some(import) = owned
                .get(&group.imported_owner)
                .and_then(|models| models.get(&group.model))
            {
                group.channels.clone_from(&import.channels);
                group.disabled.clone_from(&import.disabled);
            }
        }
        Some(effective)
    }
}

fn public(base: &Snapshot, snapshot: &Snapshot, controls: &Controls) -> Value {
    let routing = &snapshot.routing;
    let directory = crate::routing::catalog::key_directory(snapshot);
    let key_ids: BTreeSet<_> = directory
        .iter()
        .filter_map(|key| key["key_id"].as_str())
        .chain(routing.keys.keys().map(String::as_str))
        .collect();
    let mut groups: Vec<_> = routing.groups.iter().map(|(id, group)| {
        let mut value = json!({
            "id":id, "name":group.name, "model":group.model, "channels":group.channels, "disabled":group.disabled,
            "require_access_programs":routing.access_programs_groups.contains(id),
            "token_verification":routing.public_token_verification(id)
        });
        // Freezing a group stops it following a Key's live routes. Its ID still
        // records its origin, which need not be the Key currently using it.
        let source = if !group.imported_owner.is_empty() {
            Some(group.imported_owner.as_str())
        } else if id.starts_with("default-") {
            key_ids.iter().copied().find(|key| legacy_group_id(key, &group.model) == *id)
        } else if id.starts_with("imported-") {
            key_ids.iter().copied().find(|key| imported_group_id(key, &group.model) == *id)
        } else {
            None
        };
        if let Some(source) = source {
            value["source_key_id"] = json!(source);
        }
        value
    }).collect();
    let mut keys = Vec::new();
    let mut owned = owned_imports(snapshot, controls);
    for key in directory {
        let position = key["position"].as_u64().expect("key position") as usize - 1;
        let token = snapshot.api_key_order[position].as_str();
        let Some(caller) = snapshot.api_keys.get(token) else {
            continue;
        };
        let id = key["key_id"].as_str().expect("caller key id");
        let profile = routing.keys.get(id);
        if profile.is_some_and(|key| key.deleted) {
            continue;
        }
        let mut models = profile.map(|key| key.models.clone()).unwrap_or_default();
        for (model, group) in defaults(base, snapshot, controls, caller, id) {
            let group_id = legacy_group_id(id, &model);
            models.insert(model, Some(group_id.clone()));
            groups.push(json!({
                "id":group_id, "name":group.name, "model":group.model, "channels":group.channels,
                "disabled":group.disabled, "legacy_key_id":id, "source_key_id":id,
                "require_access_programs":routing.access_programs_groups.contains(&group_id),
                "token_verification":routing.public_token_verification(&group_id)
            }));
        }
        let imported: BTreeMap<_, _> = owned
            .remove(id)
            .unwrap_or_default()
            .into_iter()
            .filter(|(model, _)| models.get(model).and_then(Option::as_ref).is_none())
            .map(|(model, group)| {
                (
                    model.clone(),
                    json!({
                        "id": imported_group_id(id, &model), "name":group.name, "model":model,
                        "channels":group.channels, "disabled":group.disabled, "source_key_id":id,
                    }),
                )
            })
            .collect();
        keys.push(json!({
            "id":id, "name":profile.map(|key| key.name.as_str()).filter(|name| !name.is_empty()).map(str::to_owned)
                .unwrap_or_else(|| format!("Key {}", position+1)),
            "prefix":key["prefix"], "enabled":routing.enabled(token), "protected":protected(base, caller),
            "managed":routing.is_managed_key(token),
            "models":models, "imported_models":imported, "disabled_models":profile.map(|key| &key.disabled_models)
                .map_or_else(|| json!([]), |disabled| json!(disabled))
        }));
    }
    let providers: BTreeMap<_, _> = snapshot
        .providers
        .iter()
        .map(|provider| {
            (
                provider.name.to_string(),
                provider.models.keys().collect::<BTreeSet<_>>(),
            )
        })
        .collect();
    let startup_restore = std::env::var("UNI_API_CONTROL_RESTORE_URL")
        .is_ok_and(|url| !url.trim().is_empty())
        && std::env::var("UNI_API_CONTROL_RESTORE_TOKEN")
            .is_ok_and(|token| !token.trim().is_empty());
    json!({"cross_model_groups":true,"revision":controls.revision(base),"last_operation":routing.last_operation,"groups":groups,"keys":keys,"providers":providers,"startup_restore":startup_restore})
}

fn authorize(base: &Snapshot, snapshot: &Snapshot, headers: &HeaderMap) -> Result<(), Failure> {
    let token = crate::routing::access::extract_api_key(headers).ok_or((
        StatusCode::FORBIDDEN,
        "Administrator credential required".into(),
    ))?;
    if snapshot.caller(&token).is_none()
        || base.api_keys.get(&token).is_none_or(|caller| {
            base.api_keys.len() != 1 && !caller.role.to_ascii_lowercase().contains("admin")
        })
    {
        return Err((
            StatusCode::FORBIDDEN,
            "Administrator credential required".into(),
        ));
    }
    Ok(())
}

impl GatewayRuntime {
    pub(crate) async fn route_groups(&self, headers: &HeaderMap) -> Result<Value, Failure> {
        let controls = self.channel_controls.read().await;
        let base = self.base_snapshot().await.ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let snapshot = controls.overlay(base.clone());
        authorize(&base, &snapshot, headers)?;
        Ok(public(&base, &snapshot, &controls))
    }

    pub(crate) async fn calling_key_secret(
        &self,
        headers: &HeaderMap,
        key_id: &str,
    ) -> Result<Value, Failure> {
        let controls = self.channel_controls.read().await;
        let base = self.base_snapshot().await.ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let snapshot = controls.overlay(base.clone());
        authorize(&base, &snapshot, headers)?;
        let secret = snapshot
            .api_key_order
            .iter()
            .find(|token| crate::routing::catalog::key_id(token) == key_id)
            .filter(|token| {
                snapshot.api_keys.contains_key(token.as_str()) && !snapshot.routing.deleted(key_id)
            })
            .ok_or((StatusCode::NOT_FOUND, "API key not found".into()))?;
        Ok(json!({"id": key_id, "secret": secret}))
    }

    pub(crate) async fn change_route_groups(
        &self,
        headers: &HeaderMap,
        input: Mutation,
    ) -> Result<Value, Failure> {
        let mut controls = self.channel_controls.write().await;
        let base_guard = self.current.read().await;
        let base = base_guard.clone().ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let snapshot = controls.overlay(base.clone());
        authorize(&base, &snapshot, headers)?;
        if input.revision != controls.revision(&base) {
            return Err((StatusCode::CONFLICT, "Configuration changed".into()));
        }
        if !valid_label(&input.operation_id, 128) {
            return Err(bad("Invalid routing operation"));
        }
        let mut next = (*controls.routing).clone();
        if next.last_operation == input.operation_id {
            return Err((
                StatusCode::CONFLICT,
                "Routing operation already applied".into(),
            ));
        }
        let mut candidate = controls.clone();
        let find_key = |id: &str| {
            snapshot
                .api_keys
                .values()
                .find(|caller| crate::routing::catalog::key_id(&caller.token) == id)
                .filter(|_| !next.keys.get(id).is_some_and(|key| key.deleted))
                .ok_or_else(|| bad("API key not found"))
        };
        let mut created = None;
        match input.action {
            Action::SaveGroup {
                id,
                name,
                model,
                channels,
                disabled,
            } => {
                let id = if id.is_empty() {
                    format!(
                        "group-{}",
                        crate::control::settings::digest(&input.operation_id)
                    )
                } else if let Some(previous) = next.groups.get(&id) {
                    if previous.model != model {
                        return Err(bad("A group's model cannot be changed"));
                    }
                    id
                } else {
                    let owner = snapshot
                        .api_keys
                        .values()
                        .find_map(|caller| {
                            let key_id = crate::routing::catalog::key_id(&caller.token);
                            (id == legacy_group_id(&key_id, &model)
                                && defaults(&base, &snapshot, &controls, caller, &key_id)
                                    .contains_key(&model))
                            .then_some(key_id)
                        })
                        .ok_or_else(|| bad("Routing group not found"))?;
                    next.keys
                        .entry(owner)
                        .or_default()
                        .models
                        .insert(model.clone(), Some(id.clone()));
                    id
                };
                if !next.groups.contains_key(&id)
                    && id.starts_with("group-")
                    && channels
                        .iter()
                        .any(|name| !snapshot.providers_by_name.contains_key(name))
                {
                    return Err(bad("Channel not found"));
                }
                next.legacy_names.remove(&id);
                next.groups.insert(
                    id,
                    Group {
                        name,
                        model,
                        channels,
                        disabled,
                        imported_owner: String::new(),
                    },
                );
            }
            Action::RenameGroup { id, model, name } => {
                if !valid_label(&name, 520) || !valid_label(&model, 512) {
                    return Err(bad("Invalid routing group name or model"));
                }
                if let Some(group) = next.groups.get_mut(&id) {
                    if group.model != model {
                        return Err(bad("A group's model cannot be changed"));
                    }
                    group.name = name;
                } else if snapshot.api_keys.values().any(|caller| {
                    let owner = crate::routing::catalog::key_id(&caller.token);
                    id == legacy_group_id(&owner, &model)
                        && !next.keys.get(&owner).is_some_and(|key| key.deleted)
                        && defaults(&base, &snapshot, &controls, caller, &owner)
                            .contains_key(&model)
                }) {
                    // Display metadata must not materialize a legacy route, whose
                    // order and membership still follow the live route rules.
                    if name == format!("{model}default") {
                        next.legacy_names.remove(&id);
                    } else {
                        next.legacy_names.insert(id, name);
                    }
                } else {
                    return Err(bad("Routing group not found"));
                }
            }
            Action::SetGroupAccessPrograms {
                id,
                model,
                enabled,
                token_verification,
            } => {
                let exists = if let Some(group) = next.groups.get(&id) {
                    group.model == model
                } else {
                    snapshot.api_keys.values().any(|caller| {
                        let owner = crate::routing::catalog::key_id(&caller.token);
                        id == legacy_group_id(&owner, &model)
                            && !next.keys.get(&owner).is_some_and(|key| key.deleted)
                            && defaults(&base, &snapshot, &controls, caller, &owner)
                                .contains_key(&model)
                    })
                };
                if !exists {
                    return Err(bad("Routing group not found"));
                }
                if let Some(update) = token_verification {
                    let mut settings = next
                        .token_verification_groups
                        .remove(&id)
                        .unwrap_or_default();
                    settings.enabled = update.enabled;
                    if let Some(api_key) = update.api_key {
                        settings.api_key = api_key;
                    }
                    if (settings.enabled || !settings.api_key.is_empty())
                        && !valid_openai_key(&settings.api_key)
                    {
                        return Err(bad("Invalid OpenAI API key"));
                    }
                    if !settings.api_key.is_empty() {
                        next.token_verification_groups.insert(id.clone(), settings);
                    }
                }
                if enabled {
                    next.access_programs_groups.insert(id);
                } else {
                    next.access_programs_groups.remove(&id);
                }
            }
            Action::RemoveGroup { id } => {
                if next.keys.values().any(|key| {
                    key.models
                        .values()
                        .any(|group| group.as_deref() == Some(&id))
                }) {
                    return Err(bad("The routing group is still assigned to a key"));
                }
                if next.groups.remove(&id).is_none() {
                    return Err(bad("Routing group not found"));
                }
                next.access_programs_groups.remove(&id);
                next.token_verification_groups.remove(&id);
            }
            Action::CreateKey { name } => {
                if !valid_label(&name, 100) {
                    return Err(bad("Invalid API key name"));
                }
                let mut bytes = [0; 32];
                SystemRandom::new().fill(&mut bytes).map_err(|_| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Credential generation failed".into(),
                    )
                })?;
                let token = format!("sk-uni-{}", hex::encode(bytes));
                let id = crate::routing::catalog::key_id(&token);
                next.keys.insert(
                    id.clone(),
                    Key {
                        token: token.clone(),
                        name,
                        ..Key::default()
                    },
                );
                created = Some(json!({"id":id,"secret":token}));
            }
            Action::CreateChannel {
                id,
                model,
                definition,
            } => {
                if !next.materialize(&base, &snapshot, &controls, &id, &model) {
                    return Err(bad("Routing group not found"));
                }
                let group = next.groups.get_mut(&id).expect("materialized group");
                if !group.imported_owner.is_empty() {
                    *group = snapshot.routing.groups[&id].clone();
                    group.imported_owner.clear();
                }
                if group.model != model {
                    return Err(bad("Routing group's model changed"));
                }
                let name = definition
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !crate::control::settings::valid_created_name(name)
                    || snapshot.providers_by_name.contains_key(name)
                {
                    return Err(bad("Invalid or duplicate channel name"));
                }
                let name = name.to_owned();
                let channel =
                    crate::control::settings::compile_unowned(&definition).map_err(|e| bad(&e))?;
                if !channel.models.contains_key(&group.model) {
                    return Err(bad("The channel does not provide this group's model"));
                }
                group.channels.push(name.clone());
                candidate
                    .temporary_documents
                    .insert(name.clone(), definition);
                candidate.temporary.insert(name, channel);
            }
            Action::KeyStatus { id, enabled } => {
                if protected(&base, find_key(&id)?) {
                    return Err(bad("The source administrator credential is protected"));
                }
                next.keys.entry(id).or_default().disabled = !enabled;
            }
            Action::RenameKey { id, name } => {
                find_key(&id)?;
                if !valid_label(&name, 100) || name.trim().is_empty() {
                    return Err(bad("Invalid API key name"));
                }
                next.keys.entry(id).or_default().name = name;
            }
            Action::DeleteKey { id } => {
                if protected(&base, find_key(&id)?) {
                    return Err(bad("The source administrator credential is protected"));
                }
                let record = next.keys.entry(id).or_default();
                record.deleted = true;
                record.token.clear();
                record.models.clear();
                record.disabled_models.clear();
            }
            Action::ModelStatus { id, model, enabled } => {
                let caller = find_key(&id)?;
                if !valid_label(&model, 512) {
                    return Err(bad("Invalid model"));
                }
                let assigned = match next.keys.get(&id).and_then(|key| key.models.get(&model)) {
                    Some(group) => group.is_some(),
                    None => defaults(&base, &snapshot, &controls, caller, &id).contains_key(&model),
                };
                // Allow clearing a pause after an inherited model disappeared, but
                // never report an unassigned or missing model as newly disabled.
                let clearing_pause = enabled
                    && next
                        .keys
                        .get(&id)
                        .is_some_and(|key| key.disabled_models.contains(&model));
                if !(assigned || clearing_pause) {
                    return Err(bad("The API key has no route for this model"));
                }
                let key = next.keys.entry(id).or_default();
                if enabled {
                    key.disabled_models.remove(&model);
                } else {
                    key.disabled_models.insert(model);
                }
            }
            Action::Assign {
                id,
                model,
                group,
                group_model,
                enabled,
            } => {
                find_key(&id)?;
                if !valid_label(&model, 512) {
                    return Err(bad("Invalid model"));
                }
                let mut enabled = enabled;
                if let Some(selected) = &group {
                    let target = group_model.as_deref().unwrap_or(&model);
                    if !valid_label(target, 512) {
                        return Err(bad("Invalid routing group model"));
                    }
                    if !next.groups.contains_key(selected)
                        && selected == &imported_group_id(&id, target)
                    {
                        let mut imported = owned_imports(&snapshot, &controls)
                            .remove(&id)
                            .and_then(|mut groups| groups.remove(target))
                            .ok_or_else(|| {
                                bad("No imported channels for this model and API key")
                            })?;
                        imported.channels.clear();
                        imported.disabled.clear();
                        next.groups.insert(selected.clone(), imported);
                        if target == model {
                            enabled = Some(enabled.unwrap_or(false));
                        }
                    } else if !next.materialize(&base, &snapshot, &controls, selected, target) {
                        return Err(bad("Routing group not found"));
                    }
                    if next.groups[selected].model != target {
                        return Err(bad("Routing group model mismatch"));
                    }
                    if target != model
                        && !next
                            .keys
                            .get(&id)
                            .is_some_and(|k| k.models.contains_key(&model))
                    {
                        // The implicit source disappears from defaults after an
                        // override. Keep its order and settings for switching back.
                        next.materialize(
                            &base,
                            &snapshot,
                            &controls,
                            &legacy_group_id(&id, &model),
                            &model,
                        );
                    }
                }
                let key = next.keys.entry(id).or_default();
                if group.is_none() || enabled == Some(true) {
                    key.disabled_models.remove(&model);
                } else if enabled == Some(false) {
                    key.disabled_models.insert(model.clone());
                }
                key.models.insert(model, group);
            }
        }
        next.last_operation = input.operation_id;
        candidate.routing = Arc::new(next);
        candidate.sequence += 1;
        let effective = candidate.overlay(base.clone());
        candidate.routing.validate(&base, &effective)?;
        *controls = candidate;
        let mut result = public(&base, &effective, &controls);
        if let Some(created) = created {
            result["created"] = created;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing::catalog::key_id;

    fn auth(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", format!("Bearer {token}").parse().unwrap());
        headers
    }

    async fn fixture() -> GatewayRuntime {
        let config = json!({
            "providers": [
                {"provider":"first","base_url":"https://unused.invalid/v1/chat/completions","api":"upstream-one","model":["m","n"]},
                {"provider":"second","base_url":"https://unused.invalid/v1/chat/completions","api":"upstream-two","model":["m"]}
            ],
            "api_keys":[
                {"api":"admin-fixture","role":"admin","model":["first/*","second/*"]},
                {"api":"caller-a","model":["second/*","first/*"]},
                {"api":"caller-b","model":["first/*"]}
            ]
        });
        let compiled = crate::config::compiler::compile_config_document(config, true).unwrap();
        let runtime = GatewayRuntime::new();
        let snapshot = runtime
            .build_snapshot(GatewayRuntime::decode_snapshot(&compiled).unwrap())
            .await;
        *runtime.current.write().await = Some(snapshot);
        runtime
    }

    async fn mutate(
        runtime: &GatewayRuntime,
        operation: &str,
        mut change: Value,
    ) -> Result<Value, Failure> {
        let headers = auth("admin-fixture");
        change["revision"] = runtime.route_groups(&headers).await.unwrap()["revision"].clone();
        change["operation_id"] = json!(operation);
        runtime
            .change_route_groups(&headers, serde_json::from_value(change).unwrap())
            .await
    }

    #[tokio::test]
    async fn access_programs_setting_preserves_the_legacy_route() {
        let gateway = fixture().await;
        let owner = key_id("caller-a");
        let id = legacy_group_id(&owner, "m");
        let change = |enabled| {
            json!({
                "action":"set_group_access_programs","id":id,"model":"m","enabled":enabled,
            })
        };
        let view = mutate(&gateway, "enable-access-programs", change(true))
            .await
            .unwrap();
        let group = view["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == id)
            .unwrap();
        assert_eq!(group["channels"], json!(["second", "first"]));
        assert_eq!(group["legacy_key_id"], owner);
        assert_eq!(group["require_access_programs"], true);
        {
            let controls = gateway.channel_controls.read().await;
            let restored: Routing =
                serde_json::from_value(serde_json::to_value(&*controls.routing).unwrap()).unwrap();
            assert!(!restored.explicit(&owner, "m"));
            assert!(restored.require_access_programs("caller-a", "m"));
            assert!(!restored.require_access_programs("caller-b", "m"));
        }
        mutate(&gateway, "disable-access-programs", change(false))
            .await
            .unwrap();
        let controls = gateway.channel_controls.read().await;
        assert!(!controls.routing.require_access_programs("caller-a", "m"));
        assert!(!controls.routing.explicit(&owner, "m"));
    }

    #[tokio::test]
    async fn token_verification_is_opt_in_scoped_and_redacted() {
        let gateway = fixture().await;
        let id = legacy_group_id(&key_id("caller-a"), "m");
        let key = "sk-fixture-openai";
        let update = |enabled, api_key: Option<&str>| {
            let mut action = json!({"action":"set_group_access_programs","id":id,"model":"m","enabled":false,
                "token_verification":{"enabled":enabled}});
            if let Some(key) = api_key {
                action["token_verification"]["api_key"] = json!(key);
            }
            action
        };
        assert!(mutate(&gateway, "missing-key", update(true, None))
            .await
            .is_err());
        let view = mutate(&gateway, "enable-verification", update(true, Some(key)))
            .await
            .unwrap();
        assert!(!view.to_string().contains(key));
        assert_eq!(
            view["groups"]
                .as_array()
                .unwrap()
                .iter()
                .find(|group| group["id"] == id)
                .unwrap()["token_verification"],
            json!({"enabled":true,"key_configured":true})
        );
        {
            let state = gateway.channel_controls.read().await;
            let restored: Routing =
                serde_json::from_value(serde_json::to_value(&*state.routing).unwrap()).unwrap();
            assert_eq!(restored.token_verification_key("caller-a", "m"), Some(key));
            assert_eq!(restored.token_verification_key("caller-b", "m"), None);
        }
        mutate(&gateway, "disable-verification", update(false, None))
            .await
            .unwrap();
        assert!(gateway
            .channel_controls
            .read()
            .await
            .routing
            .token_verification_key("caller-a", "m")
            .is_none());
        mutate(&gateway, "reenable-verification", update(true, None))
            .await
            .unwrap();
        mutate(&gateway, "clear-verification", update(false, Some("")))
            .await
            .unwrap();
        assert!(mutate(&gateway, "reenable-after-clear", update(true, None))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn imported_models_are_private_until_enabled_and_follow_channel_changes() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let created = mutate(
            &gateway,
            "create",
            json!({"action":"create_key","name":"new"}),
        )
        .await
        .unwrap();
        let id = created["created"]["id"].as_str().unwrap();
        let secret = created["created"]["secret"].as_str().unwrap();
        let legacy = key_id("caller-a");
        let apply = |name: &str, owner: &str, models: &[&str]| {
            serde_json::from_value::<crate::control::channels::RetainedChannel>(json!({
            "provider":name, "api_key_id":owner, "base_url":"https://unused.invalid/v1/responses", "api_key":"fixture", "models":models
        })).unwrap()
        };
        let restore = |channels, rules| {
            let gateway = &gateway;
            async move {
                let base = gateway.base_snapshot().await.unwrap();
                let controls = gateway.channel_controls.read().await;
                let revision = controls.revision(&base);
                let mut snapshot = controls.retained();
                drop(controls);
                snapshot.temporary_channels = channels;
                snapshot.rules = rules;
                gateway
                    .restore_controls_with_policy(
                        crate::control::channels::RestoreMutation { revision, snapshot },
                        true,
                    )
                    .await
                    .unwrap();
            }
        };
        let read = |view: &Value, id: &str| {
            view["keys"]
                .as_array()
                .unwrap()
                .iter()
                .find(|key| key["id"] == id)
                .unwrap()
                .clone()
        };
        let first = apply("sub2api-fixture-one", id, &["new-model"]);
        let legacy_import = apply("sub2api-fixture-legacy", &legacy, &["m", "legacy-new"]);
        restore(vec![first.clone(), legacy_import.clone()], vec![]).await;
        let view = gateway.route_groups(&admin).await.unwrap();
        let offered = read(&view, id);
        let group = offered["imported_models"]["new-model"]["id"]
            .as_str()
            .unwrap();
        assert_eq!(offered["imported_models"]["new-model"]["source_key_id"], id);
        assert!(offered["models"].as_object().unwrap().is_empty());
        assert!(read(&view, &legacy)["imported_models"]["new-model"].is_null());
        assert_eq!(
            read(&view, &legacy)["disabled_models"],
            json!(["legacy-new"])
        );
        assert!(gateway
            .models_for_headers(&auth(secret))
            .await
            .unwrap()
            .is_empty());
        assert_eq!(
            gateway.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["m", "n"]
        );
        assert!(mutate(
            &gateway,
            "wrong-owner",
            json!({"action":"assign","id":legacy,"model":"new-model","group":group,"enabled":true})
        )
        .await
        .is_err());
        let enabled = mutate(
            &gateway,
            "enabled",
            json!({"action":"assign","id":id,"model":"new-model","group":group,"enabled":true}),
        )
        .await
        .unwrap();
        assert_eq!(read(&enabled, id)["models"]["new-model"], group);
        assert!(enabled["groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| { entry["id"] == group && entry["source_key_id"] == id }));
        assert_eq!(
            gateway.models_for_headers(&auth(secret)).await.unwrap(),
            ["new-model"]
        );
        let second = apply("sub2api-fixture-two", id, &["new-model"]);
        let ordering = serde_json::from_value(json!({"api_key_id":id,"model":"new-model","order":["sub2api-fixture-two","sub2api-fixture-one"]})).unwrap();
        restore(
            vec![first, second.clone(), legacy_import.clone()],
            vec![ordering],
        )
        .await;
        let view = gateway.route_groups(&admin).await.unwrap();
        let channels = |view: &Value| {
            view["groups"]
                .as_array()
                .unwrap()
                .iter()
                .find(|candidate| candidate["id"] == group)
                .unwrap()["channels"]
                .clone()
        };
        assert_eq!(
            channels(&view),
            json!(["sub2api-fixture-two", "sub2api-fixture-one"])
        );
        restore(vec![second, legacy_import], vec![]).await;
        assert_eq!(
            channels(&gateway.route_groups(&admin).await.unwrap()),
            json!(["sub2api-fixture-two"])
        );
        let paused = mutate(
            &gateway,
            "paused",
            json!({"action":"model_status","id":id,"model":"new-model","enabled":false}),
        )
        .await
        .unwrap();
        assert_eq!(read(&paused, id)["models"]["new-model"], group);
        assert!(gateway
            .models_for_headers(&auth(secret))
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn pause_and_rename_preserve_the_binding_and_are_retained() {
        let gateway = fixture().await;
        let id = key_id("caller-a");
        let admin_id = key_id("admin-fixture");
        let old_group = legacy_group_id(&id, "m");
        let pause =
            |enabled| json!({"action":"model_status","id":id,"model":"m","enabled":enabled});
        let paused = mutate(&gateway, "pause", pause(false)).await.unwrap();
        let key = |view: &Value, id: &str| {
            view["keys"]
                .as_array()
                .unwrap()
                .iter()
                .find(|k| k["id"] == id)
                .unwrap()
                .clone()
        };
        assert_eq!(key(&paused, &id)["models"]["m"], old_group);
        assert_eq!(key(&paused, &id)["disabled_models"], json!(["m"]));
        assert_eq!(
            gateway.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["n"]
        );
        assert_eq!(
            gateway.models_for_headers(&auth("caller-b")).await.unwrap(),
            ["m", "n"]
        );
        let check_routes = |snapshot: &Snapshot| {
            crate::routing::planner::matching_providers(
                snapshot,
                snapshot.caller("caller-a").unwrap(),
                "m",
                0,
                None,
                None,
                "/v1/chat/completions",
            )
        };
        assert!(check_routes(&gateway.snapshot().await.unwrap())
            .unwrap()
            .is_empty());
        let renamed = mutate(
            &gateway,
            "rename",
            json!({"action":"rename_key","id":admin_id,"name":"管理 Key"}),
        )
        .await
        .unwrap();
        let mut expected = key(&paused, &admin_id);
        expected["name"] = json!("管理 Key");
        assert_eq!(key(&renamed, &admin_id), expected);
        assert_eq!(renamed["groups"], paused["groups"]);
        let retained = gateway.channel_controls.read().await.retained();
        let fresh = fixture().await;
        let base = fresh.base_snapshot().await.unwrap();
        let revision = fresh.channel_controls.read().await.revision(&base);
        fresh
            .restore_controls_authorized(crate::control::channels::RestoreMutation {
                revision,
                snapshot: retained,
            })
            .await
            .unwrap();
        assert_eq!(
            fresh.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["n"]
        );
        assert_eq!(
            key(
                &fresh.route_groups(&auth("admin-fixture")).await.unwrap(),
                &admin_id
            ),
            expected
        );
        let restored = mutate(&fresh, "resume", pause(true)).await.unwrap();
        assert_eq!(key(&restored, &id)["disabled_models"], json!([]));
        assert_eq!(key(&restored, &id)["models"]["m"], old_group);
        let snapshot = fresh.snapshot().await.unwrap();
        assert!(!snapshot.routing.explicit(&id, "m"));
        assert_eq!(
            check_routes(&snapshot)
                .unwrap()
                .iter()
                .map(|p| p.name.as_ref())
                .collect::<Vec<_>>(),
            ["second", "first"]
        );
    }

    #[tokio::test]
    async fn moving_a_paused_model_does_not_enable_it() {
        let gateway = fixture().await;
        let id = key_id("caller-a");
        let group = mutate(
            &gateway,
            "group",
            json!({"action":"save_group","name":"备用","model":"m","channels":["first"]}),
        )
        .await
        .unwrap();
        let selected = group["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "备用")
            .unwrap()["id"]
            .as_str()
            .unwrap();
        mutate(
            &gateway,
            "off",
            json!({"action":"model_status","id":id,"model":"m","enabled":false}),
        )
        .await
        .unwrap();
        mutate(
            &gateway,
            "move",
            json!({"action":"assign","id":id,"model":"m","group":selected}),
        )
        .await
        .unwrap();
        assert_eq!(
            gateway.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["n"]
        );
        mutate(
            &gateway,
            "on",
            json!({"action":"model_status","id":id,"model":"m","enabled":true}),
        )
        .await
        .unwrap();
        let snapshot = gateway.snapshot().await.unwrap();
        assert_eq!(snapshot.routing.group_id("caller-a", "m"), Some(selected));
        assert_eq!(
            gateway.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["m", "n"]
        );
    }

    #[tokio::test]
    async fn rename_changes_only_the_label_for_legacy_and_managed_groups() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let caller = key_id("caller-a");
        let id = legacy_group_id(&caller, "m");
        let view = gateway.route_groups(&admin).await.unwrap();
        let renamed = mutate(
            &gateway,
            "rename",
            json!({"action":"rename_group","id":id,"model":"m","name":"preferred"}),
        )
        .await
        .unwrap();
        let find = |view: &Value| {
            view["groups"]
                .as_array()
                .unwrap()
                .iter()
                .find(|g| g["id"] == id)
                .cloned()
                .unwrap()
        };
        let mut expected = find(&view);
        expected["name"] = json!("preferred");
        assert_eq!(find(&renamed), expected);
        assert_eq!(renamed["keys"], view["keys"]);
        assert!(!gateway
            .snapshot()
            .await
            .unwrap()
            .routing
            .explicit(&caller, "m"));
        assert!(mutate(
            &gateway,
            "stale-model",
            json!({"action":"rename_group","id":id,"model":"n","name":"wrong"})
        )
        .await
        .is_err());

        let retained = gateway.channel_controls.read().await.retained();
        let fresh = fixture().await;
        let base = fresh.base_snapshot().await.unwrap();
        let revision = fresh.channel_controls.read().await.revision(&base);
        fresh
            .restore_controls_authorized(crate::control::channels::RestoreMutation {
                revision,
                snapshot: retained,
            })
            .await
            .unwrap();
        assert_eq!(find(&fresh.route_groups(&admin).await.unwrap()), expected);
        assert!(!fresh
            .snapshot()
            .await
            .unwrap()
            .routing
            .explicit(&caller, "m"));

        let managed = mutate(
            &fresh,
            "assign",
            json!({"action":"assign","id":key_id("caller-b"),"model":"m","group":id}),
        )
        .await
        .unwrap();
        assert_eq!(find(&managed)["name"], "preferred");
        let renamed = mutate(
            &fresh,
            "rename-managed",
            json!({"action":"rename_group","id":id,"model":"m","name":"shared"}),
        )
        .await
        .unwrap();
        let mut expected = find(&managed);
        expected["name"] = json!("shared");
        assert_eq!(find(&renamed), expected);
        assert_eq!(renamed["keys"], managed["keys"]);
    }

    #[tokio::test]
    async fn only_admin_can_read_one_current_calling_key_secret() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let caller = key_id("caller-a");
        assert_eq!(
            gateway.calling_key_secret(&admin, &caller).await.unwrap(),
            json!({"id":caller,"secret":"caller-a"})
        );
        assert_eq!(
            gateway
                .calling_key_secret(&auth("caller-a"), &caller)
                .await
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            gateway
                .calling_key_secret(&admin, "nonexistent")
                .await
                .unwrap_err()
                .0,
            StatusCode::NOT_FOUND
        );
        let directory = gateway.route_groups(&admin).await.unwrap();
        assert!(!directory.to_string().contains("caller-a"));
        assert!(!directory.to_string().contains("admin-fixture"));
    }

    #[tokio::test]
    async fn cross_model_group_projects_channels_once_and_preserves_independent_access() {
        let gateway = fixture().await;
        let id = key_id("caller-a");
        let target = legacy_group_id(&id, "m");
        let original = legacy_group_id(&id, "n");
        let assignment = |group: &str, model: &str| {
            json!({
                "action":"assign","id":id,"model":"n","group":group,"group_model":model
            })
        };
        // A mismatched/stale target must never materialize the wrong group.
        assert!(mutate(&gateway, "wrong", assignment(&target, "n"))
            .await
            .is_err());
        let shared = mutate(&gateway, "share", assignment(&target, "m"))
            .await
            .unwrap();
        assert_eq!(shared["cross_model_groups"], true);
        let key = shared["keys"]
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["id"] == id)
            .unwrap();
        assert_eq!(key["models"]["n"], target);
        assert_eq!(key["models"]["m"], target);
        assert!(shared["groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g["id"] == original && g["channels"] == json!(["first"])));
        let live = gateway.snapshot().await.unwrap();
        let caller = live.caller("caller-a").unwrap();
        let routes = crate::routing::planner::matching_providers(
            &live,
            caller,
            "n",
            0,
            None,
            None,
            "/v1/chat/completions",
        )
        .unwrap();
        assert_eq!(
            routes
                .iter()
                .map(|p| (p.name.as_ref(), p.models["n"].as_str()))
                .collect::<Vec<_>>(),
            [("second", "m"), ("first", "m")]
        );
        assert_eq!(live.providers_by_name["first"].models["n"], "n");
        assert!(!live.providers_by_name["second"].models.contains_key("n"));
        assert_eq!(
            live.routing.group_id("caller-a", "n"),
            Some(target.as_str())
        );
        assert!(!live.routing.explicit(&key_id("caller-b"), "n"));
        let (catalog, _, _) = gateway
            .channel_catalog(&auth("admin-fixture"), "all", false, Some(&id))
            .await
            .unwrap();
        assert_eq!(
            catalog
                .iter()
                .filter(|row| row["model"] == "n" && row["upstream_model"] == "m")
                .count(),
            2
        );
        mutate(
            &gateway,
            "pause-target",
            json!({"action":"model_status","id":id,"model":"m","enabled":false}),
        )
        .await
        .unwrap();
        assert_eq!(
            gateway.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["n"]
        );
        mutate(&gateway, "edit", json!({"action":"save_group","id":target,"model":"m","name":"shared","channels":["first","second"],"disabled":["first"]})).await.unwrap();
        let fresh = fixture().await;
        let base = fresh.base_snapshot().await.unwrap();
        let revision = fresh.channel_controls.read().await.revision(&base);
        fresh
            .restore_controls_authorized(crate::control::channels::RestoreMutation {
                revision,
                snapshot: gateway.channel_controls.read().await.retained(),
            })
            .await
            .unwrap();
        assert!(!fresh.channel_enabled("caller-a", "n", "first").await);
        assert!(fresh.channel_enabled("caller-a", "n", "second").await);
        assert_eq!(
            fresh.models_for_headers(&auth("caller-a")).await.unwrap(),
            ["n"]
        );
        mutate(&fresh, "restore", assignment(&original, "n"))
            .await
            .unwrap();
        let restored = fresh.snapshot().await.unwrap();
        assert_eq!(
            restored
                .routing
                .providers(&restored, restored.caller("caller-a").unwrap(), "n")
                .unwrap()[0]
                .models["n"],
            "n"
        );
    }

    #[tokio::test]
    async fn projects_exact_legacy_order_then_shares_and_restores() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let view = gateway.route_groups(&admin).await.unwrap();
        let id = key_id("caller-a");
        let default = legacy_group_id(&id, "m");
        let before = view["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["id"] == default)
            .unwrap();
        assert_eq!(before["name"], "mdefault");
        assert_eq!(before["source_key_id"], id);
        assert_eq!(before["channels"], json!(["second", "first"]));
        assert!(!view.to_string().contains("upstream-two"));
        assert_eq!(
            gateway.route_groups(&auth("caller-a")).await.unwrap_err().0,
            StatusCode::FORBIDDEN
        );
        mutate(&gateway, "save", json!({"action":"save_group","id":default,"model":"m","name":"mdefault","channels":["second","first"],"disabled":["first"]})).await.unwrap();
        let shared = mutate(
            &gateway,
            "share",
            json!({"action":"assign","id":key_id("caller-b"),"model":"m","group":default}),
        )
        .await
        .unwrap();
        let materialized = shared["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["id"] == default)
            .unwrap();
        assert_eq!(materialized["source_key_id"], id);
        assert!(materialized["legacy_key_id"].is_null());
        let live = gateway.snapshot().await.unwrap();
        for token in ["caller-a", "caller-b"] {
            let key = live.caller(token).unwrap();
            let routes = crate::routing::planner::matching_providers(
                &live,
                key,
                "m",
                0,
                None,
                None,
                "/v1/chat/completions",
            )
            .unwrap();
            assert_eq!(
                routes.iter().map(|p| p.name.as_ref()).collect::<Vec<_>>(),
                ["second", "first"]
            );
            assert!(live.routing.disabled(&key_id(token), "m", "first"));
            assert_eq!(
                gateway.models_for_headers(&auth(token)).await.unwrap(),
                ["m", "n"]
            );
        }
        assert!(mutate(
            &gateway,
            "remove",
            json!({"action":"remove_group","id":default})
        )
        .await
        .is_err());
        let retained = gateway.channel_controls.read().await.retained();
        let fresh = fixture().await;
        let base = fresh.base_snapshot().await.unwrap();
        let rev = fresh.channel_controls.read().await.revision(&base);
        fresh
            .restore_controls_authorized(crate::control::channels::RestoreMutation {
                revision: rev,
                snapshot: retained,
            })
            .await
            .unwrap();
        assert_eq!(
            fresh.route_groups(&admin).await.unwrap()["groups"],
            gateway.route_groups(&admin).await.unwrap()["groups"]
        );
    }

    #[tokio::test]
    async fn lifecycle_cannot_widen_wildcards_or_repeat_creation() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let created = mutate(
            &gateway,
            "create",
            json!({"action":"create_key","name":"service"}),
        )
        .await
        .unwrap();
        let token = created["created"]["secret"].as_str().unwrap();
        let id = created["created"]["id"].as_str().unwrap();
        let headers = auth(token);
        let directory = gateway.route_groups(&admin).await.unwrap();
        let keys = directory["keys"].as_array().unwrap();
        assert!(keys
            .iter()
            .any(|key| key["id"] == id && key["managed"] == true));
        assert!(keys
            .iter()
            .any(|key| key["id"] == key_id("admin-fixture") && key["managed"] == false));
        assert!(gateway
            .models_for_headers(&headers)
            .await
            .unwrap()
            .is_empty());
        assert!(!gateway
            .route_groups(&admin)
            .await
            .unwrap()
            .to_string()
            .contains(token));
        assert!(mutate(
            &gateway,
            "create",
            json!({"action":"create_key","name":"service"})
        )
        .await
        .is_err());
        let group = mutate(
            &gateway,
            "group",
            json!({"action":"save_group","model":"m","name":"shared","channels":[]}),
        )
        .await
        .unwrap();
        let group_id = group["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["name"] == "shared")
            .unwrap()["id"]
            .as_str()
            .unwrap();
        mutate(&gateway,"channel",json!({"action":"create_channel","id":group_id,"model":"m","definition":{
            "provider":"new", "base_url":"https://unused.invalid/v1/chat/completions","api":"private-upstream", "model":["m"]
        }})).await.unwrap();
        mutate(
            &gateway,
            "assign",
            json!({"action":"assign","id":id,"model":"m","group":group_id}),
        )
        .await
        .unwrap();
        assert_eq!(gateway.models_for_headers(&headers).await.unwrap(), ["m"]);
        let snapshot = gateway.snapshot().await.unwrap();
        assert!(crate::routing::planner::matching_providers(
            &snapshot,
            snapshot.caller("admin-fixture").unwrap(),
            "m",
            0,
            None,
            None,
            "/v1/chat/completions"
        )
        .unwrap()
        .iter()
        .all(|p| p.name.as_ref() != "new"));
        mutate(
            &gateway,
            "off",
            json!({"action":"key_status","id":id,"enabled":false}),
        )
        .await
        .unwrap();
        assert_eq!(gateway.models_for_headers(&headers).await, Err(403));
        assert!(mutate(
            &gateway,
            "protect",
            json!({"action":"delete_key","id":key_id("admin-fixture")})
        )
        .await
        .is_err());
        mutate(
            &gateway,
            "on",
            json!({"action":"key_status","id":id,"enabled":true}),
        )
        .await
        .unwrap();
        assert_eq!(gateway.models_for_headers(&headers).await.unwrap(), ["m"]);
        mutate(&gateway, "delete", json!({"action":"delete_key","id":id}))
            .await
            .unwrap();
        assert_eq!(gateway.models_for_headers(&headers).await, Err(403));
        assert!(gateway
            .snapshot()
            .await
            .unwrap()
            .routing
            .needs_provider("new"));
        assert!(
            !serde_json::to_string(&gateway.channel_controls.read().await.retained())
                .unwrap()
                .contains(token)
        );
    }

    #[tokio::test]
    async fn deleting_temporary_channel_detaches_it_from_assigned_groups() {
        let gateway = fixture().await;
        let admin = auth("admin-fixture");
        let caller = key_id("caller-a");
        let mut view = gateway.route_groups(&admin).await.unwrap();
        let imported = crate::control::channels::ImportMutation {
            revision: view["revision"].as_str().unwrap().into(),
            action: String::new(),
            api_key_id: caller.clone(),
            provider: "sub2api-delete-me".into(),
            base_url: "https://example.com/v1/responses".into(),
            api_key: "fixture-secret".into(),
            models: vec!["m".into()],
            position: 1,
        };
        gateway
            .import_temporary_channel(&admin, imported)
            .await
            .unwrap();
        view = mutate(
            &gateway,
            "delete-group",
            json!({
                "action":"save_group",
                "name":"shared",
                "model":"m",
                "channels":["sub2api-delete-me","second"],
                "disabled":["sub2api-delete-me"]
            }),
        )
        .await
        .unwrap();
        let group = view["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["name"] == "shared")
            .unwrap();
        let group_id = group["id"].as_str().unwrap().to_owned();
        view = mutate(
            &gateway,
            "assign-delete-group",
            json!({"action":"assign","id":caller,"model":"m","group":group_id}),
        )
        .await
        .unwrap();
        assert!(gateway
            .channel_controls
            .read()
            .await
            .routing
            .needs_provider("sub2api-delete-me"));

        let revision = gateway.route_groups(&admin).await.unwrap()["revision"]
            .as_str()
            .unwrap()
            .to_owned();
        gateway
            .import_temporary_channel(
                &admin,
                crate::control::channels::ImportMutation {
                    revision,
                    action: "delete".into(),
                    api_key_id: caller.clone(),
                    provider: "sub2api-delete-me".into(),
                    base_url: String::new(),
                    api_key: String::new(),
                    models: Vec::new(),
                    position: 0,
                },
            )
            .await
            .unwrap();

        let after = gateway.route_groups(&admin).await.unwrap();
        let group = after["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["id"] == group_id)
            .unwrap();
        assert_eq!(group["channels"], json!(["second"]));
        assert_eq!(group["disabled"], json!([]));
        assert_eq!(
            after["keys"]
                .as_array()
                .unwrap()
                .iter()
                .find(|key| key["id"] == caller)
                .unwrap()["models"]["m"],
            json!(group_id)
        );
        let snapshot = gateway.snapshot().await.unwrap();
        assert!(!snapshot.providers_by_name.contains_key("sub2api-delete-me"));
        assert!(gateway
            .channel_controls
            .read()
            .await
            .routing
            .groups
            .values()
            .all(|group| !group.channels.contains(&"sub2api-delete-me".to_string())));
        assert!(!view.to_string().contains("fixture-secret"));
    }
}
