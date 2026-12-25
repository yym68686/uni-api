//! Process-local routing intent. Never written to configuration or persistent

//! storage; a new GatewayRuntime starts with no overrides and a new revision.

use crate::config::snapshot::Provider;
use crate::config::snapshot::Snapshot;
use crate::routing::catalog::entries;
use crate::runtime::state::GatewayRuntime;
use axum::http::{HeaderMap, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Rule {
    #[serde(default)]
    pub api_key_id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub order: Vec<String>,
    #[serde(default)]
    pub disabled: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Mutation {
    pub revision: String,
    pub action: String,
    #[serde(default)]
    pub api_key_id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub order: Vec<String>,
    #[serde(default)]
    pub disabled: Vec<String>,
}

type OverlayCache = Arc<Mutex<Option<(String, u64, Arc<Snapshot>)>>>;

#[derive(Clone)]
struct BootstrapReceipt {
    snapshot_id: String,
    applied_revision: String,
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct AudioTarget {
    provider: String,
    model: String,
    native: bool,
}

impl AudioTarget {
    fn new(provider: &Provider, model: &str) -> Self {
        Self {
            provider: provider.name.to_string(),
            model: model.to_owned(),
            native: crate::protocols::responses::media::native(provider),
        }
    }
}

pub(crate) struct Controls {
    pub(crate) routing: Arc<crate::control::route_groups::Routing>,
    instance: String,
    pub(crate) sequence: u64,
    rules: BTreeMap<(String, String), Rule>,
    pub(crate) temporary: BTreeMap<String, Arc<Provider>>,
    overlay_cache: OverlayCache,
    pub(crate) settings: BTreeMap<String, crate::control::settings::ProviderSettings>,
    pub(crate) temporary_documents: BTreeMap<String, Value>,
    pub(crate) settings_operations: BTreeMap<String, (String, Arc<Value>)>,
    bootstrap_restore: Option<BootstrapReceipt>,
    // Runtime observations are never channel settings. A new revision drops them.
    audio_denials: (String, BTreeMap<AudioTarget, Instant>),
}

// A validation candidate must never poison the serving snapshot cache.
impl Clone for Controls {
    fn clone(&self) -> Self {
        Self {
            routing: self.routing.clone(),
            instance: self.instance.clone(),
            sequence: self.sequence,
            rules: self.rules.clone(),
            temporary: self.temporary.clone(),
            settings: self.settings.clone(),
            temporary_documents: self.temporary_documents.clone(),
            settings_operations: self.settings_operations.clone(),
            bootstrap_restore: self.bootstrap_restore.clone(),
            audio_denials: Default::default(),
            overlay_cache: Arc::new(Mutex::new(None)),
        }
    }
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            routing: Arc::default(),
            instance: format!(
                "{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ),
            sequence: 0,
            settings: BTreeMap::new(),
            temporary_documents: BTreeMap::new(),
            settings_operations: BTreeMap::new(),
            bootstrap_restore: None,
            audio_denials: Default::default(),
            rules: BTreeMap::new(),
            temporary: BTreeMap::new(),
            overlay_cache: Arc::new(Mutex::new(None)),
        }
    }
}

impl Controls {
    pub(crate) fn audio_denied(
        &self,
        snapshot: &Snapshot,
        provider: &Provider,
        model: &str,
    ) -> bool {
        !self.audio_denials.1.is_empty()
            && self.audio_denials.0 == self.revision(snapshot)
            && self
                .audio_denials
                .1
                .get(&AudioTarget::new(provider, model))
                .is_some_and(|until| *until > Instant::now())
    }

    pub(crate) fn routing_intent(&self) -> Self {
        let mut intent = self.routing_rules();
        for rule in intent.rules.values_mut() {
            rule.disabled.clear();
        }
        intent
    }

    // Scheduling only needs routing rules, never full provider intent or audit
    // payloads. Keep request-path work independent of settings history size.
    pub(crate) fn routing_rules(&self) -> Self {
        Self {
            routing: Arc::default(),
            instance: self.instance.clone(),
            sequence: self.sequence,
            rules: self.rules.clone(),
            temporary: BTreeMap::new(),
            settings: BTreeMap::new(),
            temporary_documents: BTreeMap::new(),
            settings_operations: BTreeMap::new(),
            overlay_cache: self.overlay_cache.clone(),
            audio_denials: Default::default(),
            bootstrap_restore: None,
        }
    }
    pub(crate) fn revision(&self, snapshot: &Snapshot) -> String {
        format!("{}:{}:{}", self.instance, self.sequence, snapshot.revision)
    }
    pub(crate) fn settings_definitions(&self, base: &Snapshot) -> BTreeMap<String, Value> {
        let mut definitions = self.temporary_documents.clone();
        for name in self.settings.keys() {
            if let Some(p) = self.temporary.get(name) {
                definitions
                    .entry(name.clone())
                    .or_insert_with(|| crate::control::settings::document(base, p));
            }
        }
        definitions
    }
    pub(crate) fn export(&self, base: &Snapshot) -> Value {
        let mut export = json!({"revision":self.revision(base),"channel_settings":self.settings,"digest":crate::control::settings::digest(&self.settings),"temporary_definitions":self.settings_definitions(base)});
        if !self.routing.is_empty() {
            export["routing"] = json!(self.routing.as_ref());
        }
        export
    }
    pub(crate) fn retained(&self) -> RetainedSnapshot {
        RetainedSnapshot {
            routing: self.routing.as_ref().clone(),
            version: 2,
            rules: self.rules.values().cloned().collect(),
            channel_settings: self.settings.clone(),
            temporary_channels: self
                .temporary
                .values()
                .map(|p| RetainedChannel {
                    provider: p.name.to_string(),
                    api_key_id: p
                        .preferences
                        .get("__temporary_key_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    base_url: p.base_url.to_string(),
                    api_key: p
                        .api_keys
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "__full_definition__".into()),
                    models: p
                        .models
                        .keys()
                        .cloned()
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect(),
                    definition: self.temporary_documents.get(p.name.as_ref()).cloned(),
                })
                .collect(),
        }
    }
    pub(crate) fn management_read_copy(&self) -> Self {
        Self {
            routing: self.routing.clone(),
            instance: self.instance.clone(),
            sequence: self.sequence,
            rules: self.rules.clone(),
            temporary: self.temporary.clone(),
            overlay_cache: self.overlay_cache.clone(),
            settings: self.settings.clone(),
            temporary_documents: self.temporary_documents.clone(),
            settings_operations: BTreeMap::new(),
            audio_denials: self.audio_denials.clone(),
            bootstrap_restore: self.bootstrap_restore.clone(),
        }
    }
    fn effective_temporary(&self, p: &Arc<Provider>, base: &Snapshot) -> Arc<Provider> {
        if let Some(setting) = self.settings.get(p.name.as_ref()) {
            let raw = self
                .temporary_documents
                .get(p.name.as_ref())
                .cloned()
                .unwrap_or_else(|| crate::control::settings::document(base, p));
            crate::control::settings::compile(
                &crate::control::settings::merge(&raw, &setting.set, &setting.remove),
                p,
            )
            .unwrap_or_else(|_| setting.compiled.clone().unwrap_or_else(|| p.clone()))
        } else {
            p.clone()
        }
    }
    pub(crate) fn view(&self, snapshot: &Snapshot) -> Value {
        let bootstrap = self.bootstrap_restore.as_ref().map(|b| {
            json!({"snapshot_id":b.snapshot_id,"applied_revision":b.applied_revision,"unchanged":b.applied_revision == self.revision(snapshot)})
        });
        json!({"revision":self.revision(snapshot),"instance_id":self.instance,"config_revision":snapshot.revision.as_ref(),"bootstrap_restore":bootstrap,"storage":"process_memory","channel_definitions":!self.temporary_documents.is_empty(),"channel_definitions_digest":crate::control::settings::digest(&self.settings_definitions(snapshot)),"channel_settings":true,"automatic_engine":true,"model_upstream_protocols":true,"compaction_ultrafast_only":true,"channel_request_capabilities":true,"channel_settings_digest":crate::control::settings::digest(&self.settings),"routing_digest":self.routing.digest(),"temporary_channel_import":true,"temporary_channel_management":true,"temporary_channel_restore":true,"reset_on_restart":true,"expires_at":null,"rules":self.rules.values().collect::<Vec<_>>(),"temporary_channels":self.temporary.values().map(|p|json!({"provider":p.name.as_ref(),"identity_changed":self.settings.get(p.name.as_ref()).is_some_and(crate::control::settings::identity_changed),"api_key_id":p.preferences.get("__temporary_key_id"),"models":self.effective_temporary(p,snapshot).models.keys().cloned().collect::<BTreeSet<_>>()})).collect::<Vec<_>>()})
    }
    pub fn overlay(&self, base: Arc<Snapshot>) -> Arc<Snapshot> {
        if self.temporary.is_empty() && self.settings.is_empty() && self.routing.is_empty() {
            return base;
        }
        let mut cache = self.overlay_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((revision, sequence, snapshot)) = cache.as_ref() {
            if revision == base.revision.as_ref() && *sequence == self.sequence {
                return snapshot.clone();
            }
        }
        let mut snapshot = (*base).clone();
        snapshot.preferences = Arc::new(crate::control::global_settings::overlay(
            &base.preferences,
            self.settings.get(crate::control::global_settings::SCOPE),
        ));
        let mut providers = (*base.providers).clone();
        let mut by_name = (*base.providers_by_name).clone();
        let mut keys = (*base.api_keys).clone();
        for provider in self.temporary.values() {
            if by_name.contains_key(provider.name.as_ref()) {
                continue;
            }
            let owner = provider
                .preferences
                .get("__temporary_key_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if owner.is_empty() {
                providers.push(provider.clone());
                by_name.insert(provider.name.to_string(), provider.clone());
                continue;
            }
            let Some(token) = base
                .api_key_order
                .iter()
                .find(|token| crate::routing::catalog::key_id(token) == owner)
            else {
                // Keep managed/retired-key copies available for management
                // and explicit groups without granting any serving rules.
                if self.routing.knows_key(owner) {
                    providers.push(provider.clone());
                    by_name.insert(provider.name.to_string(), provider.clone());
                }
                continue;
            };
            let Some(key) = keys.get(token) else { continue };
            let mut key = (**key).clone();
            let rule = format!("{}/*", provider.name);
            let mut rules = (*key.model_rules).clone();
            rules.push(rule.clone());
            key.model_rules = Arc::new(rules);
            let mut preferences = (*key.preferences).clone();
            if let Some(graph) = preferences
                .get_mut("__route_graph")
                .and_then(Value::as_array_mut)
            {
                graph.push(Value::String(rule));
            }
            key.preferences = Arc::new(preferences);
            keys.insert(token.clone(), Arc::new(key));
            providers.push(provider.clone());
            by_name.insert(provider.name.to_string(), provider.clone());
        }
        for provider in &mut providers {
            if let Some(settings) = self.settings.get(provider.name.as_ref()) {
                let raw = self
                    .temporary_documents
                    .get(provider.name.as_ref())
                    .cloned()
                    .unwrap_or_else(|| crate::control::settings::document(&base, provider));
                let effective =
                    crate::control::settings::merge(&raw, &settings.set, &settings.remove);
                let next =
                    crate::control::settings::compile(&effective, provider).unwrap_or_else(|_| {
                        settings
                            .compiled
                            .clone()
                            .unwrap_or_else(|| provider.clone())
                    });
                by_name.insert(provider.name.to_string(), next.clone());
                *provider = next;
            }
        }
        snapshot.providers = Arc::new(providers);
        snapshot.providers_by_name = Arc::new(by_name);
        snapshot.api_keys = Arc::new(keys);
        snapshot.routing = self.routing.clone();
        self.routing.install_keys(&mut snapshot);
        if let Some(routing) = self.routing.resolve_imported_groups(&snapshot, self) {
            snapshot.routing = Arc::new(routing);
        }
        let snapshot = Arc::new(snapshot);
        *cache = Some((base.revision.to_string(), self.sequence, snapshot.clone()));
        snapshot
    }
    pub(crate) fn remove_settings_copy(&mut self, name: &str) -> bool {
        if self.routing.needs_provider(name)
            || !self.temporary.contains_key(name)
            || !self.temporary_documents.contains_key(name)
        {
            return false;
        }
        self.temporary.remove(name);
        self.temporary_documents.remove(name);
        self.settings.remove(name);
        self.rules.retain(|_, r| {
            r.order.retain(|p| p != name);
            r.disabled.retain(|p| p != name);
            !r.order.is_empty() || !r.disabled.is_empty()
        });
        true
    }
    fn reset_temporary(&mut self, key: &str, model: &str) {
        let previous_names: BTreeSet<_> = self.temporary.keys().cloned().collect();
        self.temporary.retain(|_, provider| {
            let owner = provider
                .preferences
                .get("__temporary_key_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if owner.is_empty() || self.routing.needs_provider(&provider.name) {
                return true;
            }
            if !key.is_empty() && owner != key {
                return true;
            }
            if model.is_empty() {
                return false;
            }
            let mut p = (**provider).clone();
            let mut models = (*p.models).clone();
            models.remove(model);
            p.models = Arc::new(models);
            *provider = Arc::new(p);
            !provider.models.is_empty()
        });
        self.settings
            .retain(|name, _| !previous_names.contains(name) || self.temporary.contains_key(name));
        self.temporary_documents
            .retain(|name, _| self.temporary.contains_key(name));
    }
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
    fn applicable<'a>(&'a self, key: &'a str, model: &'a str) -> impl Iterator<Item = &'a Rule> {
        self.rules.values().filter(move |r| {
            (r.api_key_id.is_empty() || r.api_key_id == key)
                && (r.model.is_empty() || r.model == model)
        })
    }
    pub fn disabled(&self, key: &str, model: &str, provider: &str) -> bool {
        self.applicable(key, model)
            .any(|r| r.disabled.iter().any(|p| p == provider))
    }
    // More specific scope wins for ordering: key+model > key > model > global.
    pub fn order(&self, key: &str, model: &str) -> Option<&[String]> {
        [(key, model), (key, ""), ("", model), ("", "")]
            .into_iter()
            .filter_map(|(k, m)| self.rules.get(&(k.to_owned(), m.to_owned())))
            .find(|r| !r.order.is_empty())
            .map(|r| r.order.as_slice())
    }
    pub fn apply(
        &self,
        key: &str,
        model: &str,
        mut providers: Vec<Arc<Provider>>,
    ) -> Vec<Arc<Provider>> {
        providers.retain(|p| !self.disabled(key, model, p.name.as_ref()));
        if let Some(order) = self.order(key, model) {
            let ranks: HashMap<_, _> = order
                .iter()
                .enumerate()
                .map(|(i, p)| (p.as_str(), i))
                .collect();
            let mut seen = BTreeSet::new();
            providers.retain(|p| seen.insert(p.name.to_string()));
            providers.sort_by_key(|p| ranks.get(p.name.as_ref()).copied().unwrap_or(usize::MAX));
        }
        providers
    }
}

impl GatewayRuntime {
    pub(crate) async fn observe_audio(
        &self,
        snapshot: &Snapshot,
        provider: &Provider,
        model: &str,
        supported: bool,
        probe_revision: Option<&str>,
    ) {
        let Some(expected) = probe_revision.map(str::to_owned).or_else(|| {
            self.request_rules
                .as_ref()
                .filter(|_| !self.is_diagnostic())
                .map(|pinned| pinned.revision(snapshot))
        }) else {
            return;
        };
        let mut controls = self.channel_controls.write().await;
        let revision = controls.revision(snapshot);
        if expected != revision
            || self
                .base_snapshot()
                .await
                .is_none_or(|base| base.revision != snapshot.revision)
        {
            return;
        }
        if controls.audio_denials.0 != revision {
            controls.audio_denials = (revision, BTreeMap::new());
        }
        let now = Instant::now();
        let denied = &mut controls.audio_denials.1;
        denied.retain(|_, until| *until > now);
        let target = AudioTarget::new(provider, model);
        if supported {
            denied.remove(&target);
        } else {
            denied.insert(target, now + Duration::from_secs(300));
        }
    }

    pub(crate) async fn controls_view(&self, headers: &HeaderMap) -> Result<Value, u16> {
        self.authorize_catalog(headers).await?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let controls = self.channel_controls.read().await;
        let mut view = controls.view(&snapshot);
        // Never send legacy audio_denials, which old consoles persist as manual opt-outs.
        if controls.audio_denials.0 == controls.revision(&snapshot) {
            let now = Instant::now();
            view["audio_quarantines"] = json!(controls
                .audio_denials
                .1
                .iter()
                .filter_map(|(target, until)| until.checked_duration_since(now).map(
                    |remaining| json!({
                        "provider":target.provider, "model":target.model,
                        "protocol":if target.native {"responses"} else {"chat"},
                        "remaining_ms":remaining.as_millis()
                    })
                ))
                .collect::<Vec<_>>());
        }
        Ok(view)
    }
    pub(crate) async fn mutate_controls(
        &self,
        headers: &HeaderMap,
        input: Mutation,
    ) -> Result<Value, (StatusCode, String)> {
        self.authorize_catalog(headers).await.map_err(|status| {
            (
                StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                "Platform administrator key required".into(),
            )
        })?;
        let snapshot = self.snapshot().await.ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let bad = |text: &str| (StatusCode::BAD_REQUEST, text.to_owned());
        if !["set", "reset", "reset_all"].contains(&input.action.as_str()) {
            return Err(bad("Invalid action"));
        }
        if input.model.len() > 512 || input.api_key_id.len() > 128 {
            return Err(bad("Control scope too large"));
        }
        if !input.api_key_id.is_empty()
            && !input.model.is_empty()
            && snapshot.routing.explicit(&input.api_key_id, &input.model)
        {
            return Err(bad("Edit this model in its routing group"));
        }
        if input.action == "set" {
            let caller = snapshot
                .api_keys
                .values()
                .find(|k| crate::routing::catalog::can_inspect_all(&snapshot, k))
                .ok_or(bad("Administrator unavailable"))?;
            let allowed = entries(&snapshot, caller, Some(&input.api_key_id))
                .map_err(|_| bad("Selected API key does not exist"))?;
            let names: BTreeSet<_> = allowed
                .into_iter()
                .filter(|(_, m)| input.model.is_empty() || m == &input.model)
                .map(|(p, _)| p.name.to_string())
                .collect();
            if names.is_empty() {
                return Err(bad("No channels in selected scope"));
            }
            for list in [&input.order, &input.disabled] {
                if list.iter().collect::<BTreeSet<_>>().len() != list.len()
                    || list.iter().any(|p| !names.contains(p))
                {
                    return Err(bad("Unknown, duplicate or unauthorized channel in scope"));
                }
            }
        }
        let mut state = self.channel_controls.write().await;
        if input.revision != state.revision(&snapshot) {
            return Err((
                StatusCode::CONFLICT,
                "Controls or configuration changed, or instance restarted; refresh before applying"
                    .into(),
            ));
        }
        let scope = (input.api_key_id.clone(), input.model.clone());
        let audit = json!({"order":input.order,"disabled":input.disabled});
        match input.action.as_str() {
            "reset_all" => {
                state.rules.clear();
                state.reset_temporary("", "");
            }
            "reset" => {
                state.rules.remove(&scope);
                state.reset_temporary(&input.api_key_id, &input.model);
            }
            _ => {
                if input.order.is_empty() && input.disabled.is_empty() {
                    state.rules.remove(&scope);
                } else {
                    state.rules.insert(
                        scope,
                        Rule {
                            api_key_id: input.api_key_id.clone(),
                            model: input.model.clone(),
                            order: input.order,
                            disabled: input.disabled,
                        },
                    );
                }
            }
        }
        state.sequence += 1;
        eprintln!(
            "{}",
            json!({"event_type":"channel_controls_changed","action":input.action,"api_key_id":input.api_key_id,"model":input.model,"revision":state.revision(&snapshot),"rule_count":state.rules.len(),"change":audit})
        );
        Ok(state.view(&snapshot))
    }
}

// A temporary provider is authorized for exactly one destination API key.
// Wildcard and nested-key expansion must not widen that scope.
pub(crate) fn temporary_allowed(
    provider: &Provider,
    key: &crate::config::snapshot::ApiKey,
) -> bool {
    provider
        .preferences
        .get("__temporary_key_id")
        .and_then(Value::as_str)
        .is_none_or(|owner| {
            (!owner.is_empty() && owner == crate::routing::catalog::key_id(&key.token))
                || key
                    .preferences
                    .get("__diagnostic_provider")
                    .and_then(Value::as_str)
                    == Some(provider.name.as_ref())
        })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ImportMutation {
    pub revision: String,
    pub api_key_id: String,
    pub provider: String,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub position: usize,
}

impl GatewayRuntime {
    pub(crate) async fn import_temporary_channel(
        &self,
        headers: &HeaderMap,
        input: ImportMutation,
    ) -> Result<Value, (StatusCode, String)> {
        self.authorize_catalog(headers).await.map_err(|s| {
            (
                StatusCode::from_u16(s).unwrap_or(StatusCode::FORBIDDEN),
                "Platform administrator key required".into(),
            )
        })?;
        let snapshot = self.snapshot().await.ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let bad = |m: &str| (StatusCode::BAD_REQUEST, m.to_string());
        if input.action == "delete" || input.action == "replace" {
            return self.manage_temporary_channel(snapshot, input).await;
        }
        if !input.action.is_empty() {
            return Err(bad("Invalid action"));
        }

        if !input.provider.starts_with("sub2api-")
            || input.provider.len() > 100
            || !input
                .provider
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-')
            || input.api_key.is_empty()
            || input.api_key.len() > 8192
            || input.api_key.contains(['\r', '\n'])
            || input.models.is_empty()
            || input.position == 0
        {
            return Err(bad("Invalid temporary channel"));
        }
        if input
            .models
            .iter()
            .any(|m| m.is_empty() || m.len() > 256 || m.contains('/') || m.contains(['\r', '\n']))
            || input.models.iter().collect::<BTreeSet<_>>().len() != input.models.len()
        {
            return Err(bad("Invalid models"));
        }
        let url = url::Url::parse(&input.base_url).map_err(|_| bad("Invalid upstream address"))?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || !url.path().ends_with("/v1/responses")
        {
            return Err(bad("Invalid Responses address"));
        }
        if snapshot.routing.deleted(&input.api_key_id)
            || !snapshot
                .api_key_order
                .iter()
                .any(|token| crate::routing::catalog::key_id(token) == input.api_key_id)
        {
            return Err(bad("Selected API key does not exist"));
        }
        let entries = crate::routing::catalog::internal_entries(&snapshot, &input.api_key_id);
        let mut state = self.channel_controls.write().await;
        if input.revision != state.revision(&snapshot) {
            return Err((
                StatusCode::CONFLICT,
                "Controls changed; refresh before adding".into(),
            ));
        }
        if let Some(existing) = snapshot.providers_by_name.get(&input.provider) {
            if !state.temporary.contains_key(&input.provider)
                || existing
                    .preferences
                    .get("__temporary_key_id")
                    .and_then(Value::as_str)
                    != Some(input.api_key_id.as_str())
            {
                return Err(bad("Provider name already in use"));
            }
        }
        // Keep other already imported models when adding another tested subset.
        let mut models = state
            .temporary
            .get(&input.provider)
            .map(|p| (*p.models).clone())
            .unwrap_or_default();
        for model in &input.models {
            models.insert(model.clone(), model.clone());
        }
        let provider = Arc::new(Provider {
            name: input.provider.clone().into(),
            base_url: input.base_url.into(),
            engine: "gpt".into(),
            engine_mode: "explicit".into(),
            api_keys: Arc::new(vec![input.api_key]),
            project_id: None,
            private_key: None,
            client_email: None,
            aws_access_key: None,
            aws_secret_key: None,
            aws_session_token: None,
            cf_account_id: None,
            region: "global".into(),
            models: Arc::new(models),
            preferences: Arc::new(serde_json::Map::from_iter([(
                "__temporary_key_id".into(),
                json!(input.api_key_id),
            )])),
            excluded_endpoints: Arc::new(Vec::new()),
            only_request_types: Arc::new(Vec::new()),
            excluded_request_types: Arc::new(Vec::new()),
            excluded_request_rules: Arc::new(Vec::new()),
            cursor: Arc::new(AtomicUsize::new(0)),
        });
        let mut orders = Vec::new();
        for model in &input.models {
            let mut names = entries
                .iter()
                .filter(|(p, m)| m == model && p.name.as_ref() != input.provider)
                .map(|(p, _)| p.name.to_string())
                .collect::<Vec<_>>();
            if let Some(order) = state.order(&input.api_key_id, model) {
                let ranks: HashMap<_, _> = order.iter().enumerate().map(|(i, n)| (n, i)).collect();
                names.sort_by_key(|n| ranks.get(n).copied().unwrap_or(usize::MAX));
            }
            if input.position > names.len() + 1 {
                return Err(bad("Position exceeds this model's channel count"));
            }
            names.insert(input.position - 1, input.provider.clone());
            orders.push((model.clone(), names));
        }
        state.temporary.insert(input.provider.clone(), provider);
        for (model, order) in orders {
            let rule = state
                .rules
                .entry((input.api_key_id.clone(), model.clone()))
                .or_insert_with(|| Rule {
                    api_key_id: input.api_key_id.clone(),
                    model,
                    ..Rule::default()
                });
            rule.order = order;
            rule.disabled.retain(|p| p != &input.provider);
        }
        state.sequence += 1;
        eprintln!(
            "{}",
            json!({"event_type":"temporary_channel_added","provider":input.provider,"api_key_id":input.api_key_id,"models":input.models,"position":input.position})
        );
        Ok(state.view(&snapshot))
    }
}

impl GatewayRuntime {
    async fn manage_temporary_channel(
        &self,
        snapshot: Arc<Snapshot>,
        input: ImportMutation,
    ) -> Result<Value, (StatusCode, String)> {
        let bad = |m: &str| (StatusCode::BAD_REQUEST, m.to_string());
        let mut state = self.channel_controls.write().await;
        if input.revision != state.revision(&snapshot) {
            return Err((
                StatusCode::CONFLICT,
                "Controls changed; refresh before editing".into(),
            ));
        }
        let existing = state.temporary.get(&input.provider).cloned().ok_or((
            StatusCode::NOT_FOUND,
            "Temporary channel no longer exists".into(),
        ))?;
        if input.action != "delete" && state.routing.needs_provider(&input.provider) {
            return Err(bad(
                "Edit the routing group before editing its channels here",
            ));
        }
        if existing
            .preferences
            .get("__temporary_key_id")
            .and_then(Value::as_str)
            != Some(input.api_key_id.as_str())
        {
            return Err(bad("Temporary channel belongs to another key"));
        }
        let mut orders = Vec::new();
        if input.action == "replace" {
            if input.models.is_empty()
                || input.position == 0
                || input.models.iter().any(|m| {
                    m.is_empty() || m.len() > 256 || m.contains('/') || m.contains(['\r', '\n'])
                })
                || input.models.iter().collect::<BTreeSet<_>>().len() != input.models.len()
            {
                return Err(bad("Invalid models or position"));
            }
            let available = crate::routing::catalog::internal_entries(&snapshot, &input.api_key_id);
            for model in &input.models {
                let mut names = available
                    .iter()
                    .filter(|(p, m)| m == model && p.name.as_ref() != input.provider)
                    .map(|(p, _)| p.name.to_string())
                    .collect::<Vec<_>>();
                if let Some(order) = state.order(&input.api_key_id, model) {
                    let ranks: HashMap<_, _> =
                        order.iter().enumerate().map(|(i, n)| (n, i)).collect();
                    names.sort_by_key(|n| ranks.get(n).copied().unwrap_or(usize::MAX));
                }
                if input.position > names.len() + 1 {
                    return Err(bad("Position exceeds model channel count"));
                }
                names.insert(input.position - 1, input.provider.clone());
                orders.push((model.clone(), names));
            }
        }
        // Remove only this provider from affected orders/disable lists. Preserve
        // other providers and their settings, even in the same key/model scope.
        let removed: BTreeSet<_> = existing
            .models
            .keys()
            .filter(|m| input.action == "delete" || !input.models.contains(m))
            .cloned()
            .collect();
        state.rules.retain(|_, rule| {
            if input.action == "delete" || (!rule.model.is_empty() && removed.contains(&rule.model))
            {
                rule.order.retain(|p| p != &input.provider);
                rule.disabled.retain(|p| p != &input.provider);
            }
            !rule.order.is_empty() || !rule.disabled.is_empty()
        });
        if input.action == "delete" {
            let mut routing = (*state.routing).clone();
            routing.remove_provider(&input.provider);
            state.routing = Arc::new(routing);
            state.temporary.remove(&input.provider);
            state.settings.remove(&input.provider);
            state.temporary_documents.remove(&input.provider);
        } else {
            // Model management changes only model intent, preserving credentials,
            // aliases for retained models, and unrelated advanced overrides.
            if let Some(settings) = state.settings.get_mut(&input.provider) {
                settings.set.remove("/model");
                settings.remove.retain(|p| p != "/model");
            }
            if let Some(raw) = state.temporary_documents.get_mut(&input.provider) {
                raw["model"] = json!(input
                    .models
                    .iter()
                    .map(|m| json!({existing.models.get(m).unwrap_or(m):m}))
                    .collect::<Vec<_>>());
            }
            let mut provider = (*existing).clone();
            provider.models = Arc::new(
                input
                    .models
                    .iter()
                    .map(|m| {
                        (
                            m.clone(),
                            existing.models.get(m).cloned().unwrap_or_else(|| m.clone()),
                        )
                    })
                    .collect(),
            );
            state
                .temporary
                .insert(input.provider.clone(), Arc::new(provider));
            for (model, order) in orders {
                let rule = state
                    .rules
                    .entry((input.api_key_id.clone(), model.clone()))
                    .or_insert_with(|| Rule {
                        api_key_id: input.api_key_id.clone(),
                        model,
                        ..Rule::default()
                    });
                rule.order = order;
            }
        }
        state.sequence += 1;
        eprintln!(
            "{}",
            json!({"event_type":"temporary_channel_managed","action":input.action,"provider":input.provider,"api_key_id":input.api_key_id,"models":input.models})
        );
        Ok(state.view(&snapshot))
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RetainedChannel {
    pub provider: String,
    pub api_key_id: String,
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<Value>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RetainedSnapshot {
    #[serde(
        default,
        skip_serializing_if = "crate::control::route_groups::Routing::is_empty"
    )]
    pub(crate) routing: crate::control::route_groups::Routing,
    pub version: u8,
    #[serde(default)]
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub(crate) temporary_channels: Vec<RetainedChannel>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub channel_settings: BTreeMap<String, crate::control::settings::ProviderSettings>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RestoreMutation {
    pub revision: String,
    pub snapshot: RetainedSnapshot,
}

impl GatewayRuntime {
    pub(crate) async fn restore_controls(
        &self,
        headers: &HeaderMap,
        input: RestoreMutation,
    ) -> Result<Value, (StatusCode, String)> {
        self.restore_channel_import(headers, input, false).await
    }

    pub(crate) async fn restore_channel_import(
        &self,
        headers: &HeaderMap,
        input: RestoreMutation,
        keep_new_models_private: bool,
    ) -> Result<Value, (StatusCode, String)> {
        self.authorize_catalog(headers).await.map_err(|s| {
            (
                StatusCode::from_u16(s).unwrap_or(StatusCode::FORBIDDEN),
                "Platform administrator key required".into(),
            )
        })?;
        self.restore_controls_with_policy(input, keep_new_models_private)
            .await
    }

    // Managed configuration has its own transport authentication and does not
    // add the bootstrap credential to the model-serving key directory.
    pub(crate) async fn restore_controls_authorized(
        &self,
        input: RestoreMutation,
    ) -> Result<Value, (StatusCode, String)> {
        self.restore_controls_with_policy(input, false).await
    }

    pub(crate) async fn restore_controls_with_policy(
        &self,
        input: RestoreMutation,
        keep_new_models_private: bool,
    ) -> Result<Value, (StatusCode, String)> {
        let base = self.base_snapshot().await.ok_or((
            StatusCode::SERVICE_UNAVAILABLE,
            "Configuration unavailable".into(),
        ))?;
        let bad = |s: &str| (StatusCode::BAD_REQUEST, s.to_string());
        if ![1, 2].contains(&input.snapshot.version) {
            return Err(bad("Invalid retained configuration"));
        }
        let mut state = self.channel_controls.write().await;
        if state.revision(&base) != input.revision {
            return Err((
                StatusCode::CONFLICT,
                "Controls changed before restoration".into(),
            ));
        }
        // Construct and validate the whole overlay before touching serving state.
        let mut candidate = Controls {
            routing: if input.snapshot.routing.is_empty() {
                state.routing.clone()
            } else {
                Arc::new(input.snapshot.routing)
            },
            instance: state.instance.clone(),
            sequence: state.sequence + 1,
            bootstrap_restore: state.bootstrap_restore.clone(),
            ..Controls::default()
        };
        for p in input.snapshot.temporary_channels {
            if !(p.provider.starts_with("sub2api-") || p.definition.is_some())
                || !crate::control::settings::valid_created_name(&p.provider)
                || base.providers_by_name.contains_key(&p.provider)
                || candidate.temporary.contains_key(&p.provider)
                || p.api_key.is_empty()
                || p.api_key.len() > if p.definition.is_some() { 16384 } else { 8192 }
                || p.api_key.contains(['\r', '\n'])
                || p.models.is_empty()
                || p.models.iter().any(|m| {
                    m.is_empty()
                        || m.len() > 256
                        || (p.definition.is_none() && m.contains('/'))
                        || m.contains(['\r', '\n'])
                })
                || p.models.iter().collect::<BTreeSet<_>>().len() != p.models.len()
            {
                return Err(bad("Invalid retained temporary channel"));
            }
            if !(base
                .api_keys
                .values()
                .any(|k| crate::routing::catalog::key_id(&k.token) == p.api_key_id)
                || candidate.routing.knows_key(&p.api_key_id)
                || p.api_key_id.is_empty() && p.definition.is_some())
            {
                return Err(bad("Retained API key no longer exists"));
            }
            let url = url::Url::parse(&p.base_url).map_err(|_| bad("Invalid retained address"))?;
            if !matches!(url.scheme(), "http" | "https")
                || url.host_str().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
                || (p.definition.is_none() && url.query().is_some())
                || url.fragment().is_some()
                || (p.definition.is_none() && !url.path().ends_with("/v1/responses"))
            {
                return Err(bad("Invalid retained address"));
            }
            let provider = Arc::new(Provider {
                name: p.provider.clone().into(),
                base_url: p.base_url.into(),
                engine: "gpt".into(),
                engine_mode: "explicit".into(),
                api_keys: Arc::new(vec![p.api_key]),
                project_id: None,
                private_key: None,
                client_email: None,
                aws_access_key: None,
                aws_secret_key: None,
                aws_session_token: None,
                cf_account_id: None,
                region: "global".into(),
                models: Arc::new(p.models.into_iter().map(|m| (m.clone(), m)).collect()),
                preferences: Arc::new(serde_json::Map::from_iter([(
                    "__temporary_key_id".into(),
                    json!(p.api_key_id),
                )])),
                excluded_endpoints: Arc::new(Vec::new()),
                only_request_types: Arc::new(Vec::new()),
                excluded_request_types: Arc::new(Vec::new()),
                excluded_request_rules: Arc::new(Vec::new()),
                cursor: Arc::new(AtomicUsize::new(0)),
            });
            let provider = if let Some(raw) = p.definition {
                let built =
                    crate::control::settings::compile(&raw, &provider).map_err(|e| bad(&e))?;
                candidate
                    .temporary_documents
                    .insert(p.provider.clone(), raw);
                built
            } else {
                provider
            };
            candidate.temporary.insert(p.provider, provider);
        }
        for (name, mut setting) in input.snapshot.channel_settings {
            if name == crate::control::global_settings::SCOPE {
                crate::control::global_settings::validate_intent(&setting).map_err(|e| bad(&e))?;
                let merged =
                    crate::control::global_settings::overlay(&base.preferences, Some(&setting));
                crate::control::global_settings::validate(
                    &crate::control::global_settings::document(&merged),
                )
                .map_err(|e| bad(&e))?;
                candidate.settings.insert(name, setting);
                continue;
            }
            let provider = candidate
                .temporary
                .get(&name)
                .or_else(|| base.providers_by_name.get(&name))
                .ok_or(bad("Configured channel no longer exists"))?;
            let raw = candidate
                .temporary_documents
                .get(&name)
                .cloned()
                .unwrap_or_else(|| crate::control::settings::document(&base, provider));
            setting.compiled = Some(
                crate::control::settings::compile(
                    &crate::control::settings::merge(&raw, &setting.set, &setting.remove),
                    provider,
                )
                .map_err(|e| bad(&e))?,
            );
            candidate.settings.insert(name, setting);
        }
        let overlay = candidate.overlay(base.clone());
        candidate.routing.validate(&base, &overlay)?;
        let caller = overlay
            .api_keys
            .values()
            .find(|k| crate::routing::catalog::can_inspect_all(&overlay, k))
            .ok_or(bad("Administrator unavailable"))?;
        // Build each key's catalog once. Restoring many model scopes must not
        // rescan all providers and models for every individual rule.
        let mut catalogs: HashMap<String, HashMap<String, BTreeSet<String>>> = HashMap::new();
        for rule in input.snapshot.rules {
            if rule.model.len() > 512 || rule.api_key_id.len() > 128 {
                return Err(bad("Retained rule too large"));
            }
            if !catalogs.contains_key(&rule.api_key_id) {
                let allowed = if rule.api_key_id.is_empty() {
                    entries(&overlay, caller, None).map_err(|_| bad("Retained key unavailable"))?
                } else {
                    if !candidate.routing.knows_key(&rule.api_key_id)
                        && !overlay
                            .api_key_order
                            .iter()
                            .any(|token| crate::routing::catalog::key_id(token) == rule.api_key_id)
                    {
                        return Err(bad("Retained key unavailable"));
                    }
                    crate::routing::catalog::internal_entries(&overlay, &rule.api_key_id)
                };
                let mut models: HashMap<String, BTreeSet<String>> = HashMap::new();
                for (provider, model) in allowed {
                    models
                        .entry(model)
                        .or_default()
                        .insert(provider.name.to_string());
                    models
                        .entry(String::new())
                        .or_default()
                        .insert(provider.name.to_string());
                }
                catalogs.insert(rule.api_key_id.clone(), models);
            }
            let names = catalogs
                .get(&rule.api_key_id)
                .and_then(|models| models.get(&rule.model));
            for values in [&rule.order, &rule.disabled] {
                if values.iter().collect::<BTreeSet<_>>().len() != values.len()
                    || values
                        .iter()
                        .any(|p| !names.is_some_and(|names| names.contains(p)))
                {
                    return Err(bad("Retained rule references an unavailable channel"));
                }
            }
            let scope = (rule.api_key_id.clone(), rule.model.clone());
            if candidate.rules.contains_key(&scope) {
                return Err(bad("Duplicate retained rule"));
            }
            if !rule.order.is_empty() || !rule.disabled.is_empty() {
                candidate.rules.insert(scope, rule);
            }
        }
        if keep_new_models_private {
            let mut routing = (*candidate.routing).clone();
            routing.pause_new_imports(&state.overlay(base.clone()), &overlay, &candidate);
            candidate.routing = Arc::new(routing);
        }
        // The preliminary overlay was built before restored routing/ordering rules.
        candidate
            .overlay_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if self
            .base_snapshot()
            .await
            .is_none_or(|latest| latest.revision != base.revision)
        {
            return Err((
                StatusCode::CONFLICT,
                "Configuration changed during restoration".into(),
            ));
        }
        *state = candidate;
        eprintln!(
            "{}",
            json!({"event_type":"channel_controls_restored","channels":state.temporary.len(),"rules":state.rules.len()})
        );
        Ok(state.view(&base))
    }
    // Optional control-plane intent is fetched before opening the model-serving
    // socket. Standalone uni-api remains database-free and unchanged by default.
    pub(crate) async fn restore_controls_on_start(&self) -> Result<(), String> {
        let Ok(url) = std::env::var("UNI_API_CONTROL_RESTORE_URL") else {
            return Ok(());
        };
        if url.trim().is_empty() {
            return Ok(());
        }
        let token = std::env::var("UNI_API_CONTROL_RESTORE_TOKEN")
            .map_err(|_| "Restore credential missing")?;
        let parsed = url::Url::parse(&url).map_err(|_| "Invalid restore URL")?;
        if !matches!(parsed.scheme(), "https" | "http")
            || parsed.host_str().is_none()
            || !parsed.username().is_empty()
            || parsed.password().is_some()
        {
            return Err("Invalid restore URL".into());
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(20))
            .build()
            .map_err(|_| "Restore client unavailable")?;
        let mut headers = HeaderMap::new();
        headers.insert(
            "authorization",
            format!("Bearer {token}")
                .parse()
                .map_err(|_| "Invalid restore credential")?,
        );
        loop {
            let attempt = async {
                let response = client
                    .get(&url)
                    .header("X-Uni-Channel-Settings-Version", "1")
                    .header("X-Uni-Route-Groups-Version", "1")
                    .header("X-Uni-Upstream-Stream-Mode", "1")
                    .header("X-Uni-Unknown-Upstream-400-Retries", "1")
                    .header("X-Uni-All-Upstream-400-Retries", "1")
                    .header(
                        "X-Uni-All-Upstream-400-Retries-Max",
                        crate::routing::unknown_400::MAX_RETRIES.to_string(),
                    )
                    .bearer_auth(&token)
                    .send()
                    .await
                    .map_err(|_| "Restore service unavailable")?;
                if !response.status().is_success() {
                    return Err("Restore service rejected request");
                }
                use futures_util::StreamExt;
                let mut stream = response.bytes_stream();
                let mut bytes = Vec::new();
                while let Some(part) = stream.next().await {
                    let part = part.map_err(|_| "Restore response interrupted")?;
                    if bytes.len().saturating_add(part.len()) > crate::control::config_body_limit() {
                        return Err("Restore snapshot too large");
                    };
                    bytes.extend_from_slice(&part);
                }
                #[derive(Deserialize)]
                struct Bootstrap {
                    enabled: bool,
                    snapshot: Option<RetainedSnapshot>,
                    snapshot_id: Option<String>,
                }
                let payload: Bootstrap =
                    serde_json::from_slice(&bytes).map_err(|_| "Invalid restore response")?;
                if !payload.enabled {
                    return Ok(());
                }
                let snapshot = payload.snapshot.ok_or("Restore snapshot missing")?;
                // Only the authenticated startup response can supply a receipt;
                // runtime restoration must never reset the unchanged fence.
                let snapshot_id = payload.snapshot_id.filter(|id| {
                    id.len() == 64 && id.bytes().all(|c| c.is_ascii_hexdigit())
                });
                let view = self
                    .controls_view(&headers)
                    .await
                    .map_err(|_| "Restore authentication failed")?;
                let restored = self.restore_controls(
                    &headers,
                    RestoreMutation {
                        revision: view["revision"].as_str().unwrap_or_default().into(),
                        snapshot,
                    },
                )
                .await
                .map_err(|_| "Retained configuration validation failed")?;
                if let Some(snapshot_id) = snapshot_id {
                    let applied_revision = restored["revision"].as_str().unwrap_or_default().to_string();
                    self.channel_controls.write().await.bootstrap_restore = Some(BootstrapReceipt {
                        snapshot_id: snapshot_id.clone(), applied_revision: applied_revision.clone(),
                    });
                    eprintln!("{}", json!({"event_type":"channel_controls_bootstrapped","snapshot_id":snapshot_id,"applied_revision":applied_revision}));
                }
                Ok(())
            }
            .await;
            match attempt {
                Ok(()) => return Ok(()),
                Err(reason) => {
                    eprintln!("channel_controls_restore_waiting reason={reason}");
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                }
            }
        }
    }
}
