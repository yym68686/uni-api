//! Optional offline boot. The encrypted cache is NOT its own authorization:
//! a separate trusted, read-only source must attest the current three epochs.
use super::{build_candidate, snapshot_bundle, AppState, Bundle, ManagedConfig, SyncError};
use crate::config::credentials;
use crate::runtime::upstream_rotation;
use ring::{
    aead,
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, sync::Mutex};
use tokio::fs;

#[derive(Copy, Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Epochs {
    revision: u64,
    credential_revision: u64,
    upstream_generation: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    revision: u64,
    bundle: Bundle,
    callers: credentials::Policy,
    upstream: upstream_rotation::Policy,
}

impl Checkpoint {
    fn epochs(&self) -> Option<Epochs> {
        Some(Epochs {
            revision: self.revision,
            credential_revision: self.callers.revision,
            upstream_generation: self.upstream.recovery_generation()?,
        })
    }
}

pub(super) struct Store {
    path: PathBuf,
    authority: PathBuf,
    key: aead::LessSafeKey,
    source: [u8; 32],
    saved: Mutex<Option<Epochs>>,
    recovered: std::sync::atomic::AtomicBool,
}

impl Store {
    pub(super) fn from_env(url: &reqwest::Url, token: &str) -> Result<Option<Self>, String> {
        let Some(dir) = std::env::var_os("UNI_API_MANAGED_RECOVERY_DIR") else {
            return Ok(None);
        };
        let dir = PathBuf::from(dir);
        let authority = PathBuf::from(
            std::env::var_os("UNI_API_MANAGED_RECOVERY_AUTHORITY")
                .ok_or("missing independent recovery authority")?,
        );
        if !dir.is_absolute() || !authority.is_absolute() || authority.starts_with(&dir) {
            return Err("recovery requires separate absolute paths".into());
        }
        let secret =
            std::env::var("UNI_API_MANAGED_RECOVERY_KEY").map_err(|_| "missing recovery key")?;
        let bytes = hex::decode(&secret).map_err(|_| "invalid recovery key")?;
        if secret == token {
            return Err("recovery key must be dedicated".into());
        }
        let key = aead::UnboundKey::new(&aead::AES_256_GCM, &bytes)
            .map_err(|_| "invalid recovery key")?;
        let source = Sha256::new()
            .chain_update(b"uni-api/recovery/v1\0")
            .chain_update(url.as_str())
            .chain_update([0])
            .chain_update(token)
            .finalize()
            .into();
        Ok(Some(Self {
            path: dir.join("managed.v1"),
            authority,
            key: aead::LessSafeKey::new(key),
            source,
            saved: Mutex::default(),
            recovered: Default::default(),
        }))
    }

    pub(super) async fn authorized(&self) -> bool {
        if !self.recovered.load(std::sync::atomic::Ordering::Acquire) {
            return true;
        }
        let Some(approved) = self.approved().await else {
            return false;
        };
        *self.saved.lock().unwrap() == Some(approved)
    }

    async fn approved(&self) -> Option<Epochs> {
        if fs::metadata(&self.authority).await.ok()?.len() > 1024 {
            return None;
        }
        serde_json::from_slice(&fs::read(&self.authority).await.ok()?).ok()
    }

    pub(super) async fn deny(&self) {
        *self.saved.lock().unwrap() = None;
        let _ = fs::remove_file(&self.path).await;
    }

    pub(super) async fn save(&self, managed: &ManagedConfig, state: &AppState, revision: u64) {
        self.recovered
            .store(false, std::sync::atomic::Ordering::Release);
        let upstream = state.runtime.upstream.policy();
        let Some(upstream_generation) = upstream.recovery_generation() else {
            self.deny().await;
            return;
        };
        let callers = managed.credentials.policy();
        let epochs = Epochs {
            revision,
            credential_revision: callers.revision,
            upstream_generation,
        };
        if *self.saved.lock().unwrap() == Some(epochs) {
            return;
        }
        let Some(bundle) = snapshot_bundle(&state.runtime).await else {
            return;
        };
        let data = Checkpoint {
            revision,
            bundle,
            callers,
            upstream,
        };
        if self.write(data).await.is_ok() {
            *self.saved.lock().unwrap() = Some(epochs);
        } else {
            eprintln!(r#"{{"event_type":"managed_recovery_write_failed"}}"#);
        }
    }

    async fn write(&self, value: Checkpoint) -> Result<(), ()> {
        use tokio::io::AsyncWriteExt;
        let mut bytes = serde_json::to_vec(&value).map_err(|_| ())?;
        if bytes.len() > super::config_limit() {
            return Err(());
        }
        let mut nonce = [0; 12];
        SystemRandom::new().fill(&mut nonce).map_err(|_| ())?;
        self.key
            .seal_in_place_append_tag(
                aead::Nonce::assume_unique_for_key(nonce),
                aead::Aad::from(self.source),
                &mut bytes,
            )
            .map_err(|_| ())?;
        let tmp = self.path.with_extension(hex::encode(nonce));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&tmp).await.map_err(|_| ())?;
        let result = async {
            file.write_all(&nonce).await?;
            file.write_all(&bytes).await?;
            file.sync_all().await?;
            fs::rename(&tmp, &self.path).await
        }
        .await;
        if result.is_err() {
            let _ = fs::remove_file(tmp).await;
        }
        result.map_err(|_| ())
    }

    pub(super) async fn restore(
        &self,
        managed: &ManagedConfig,
        state: &AppState,
    ) -> Result<(), SyncError> {
        let invalid = SyncError::Invalid;
        let authority = self.approved().await.ok_or(invalid)?;
        let meta = fs::symlink_metadata(&self.path)
            .await
            .map_err(|_| invalid)?;
        if !meta.is_file() || meta.len() > super::config_limit() as u64 + 28 {
            return Err(invalid);
        }
        let mut data = fs::read(&self.path).await.map_err(|_| invalid)?;
        let (nonce, cipher) = data.split_at_mut_checked(12).ok_or(invalid)?;
        let plain = self
            .key
            .open_in_place(
                aead::Nonce::try_assume_unique_for_key(nonce).map_err(|_| invalid)?,
                aead::Aad::from(self.source),
                cipher,
            )
            .map_err(|_| invalid)?;
        let checkpoint: Checkpoint = serde_json::from_slice(plain).map_err(|_| invalid)?;
        if checkpoint.revision == 0
            || checkpoint.epochs() != Some(authority)
            || !state.runtime.upstream.accepts(&checkpoint.upstream)
        {
            return Err(invalid);
        }
        let candidate = build_candidate(state, checkpoint.bundle, false).await?;
        let snapshot = candidate.snapshot().await.ok_or(invalid)?;
        checkpoint
            .upstream
            .verify(&snapshot, checkpoint.revision)
            .map_err(|_| invalid)?;
        if self.approved().await != Some(authority) {
            return Err(invalid);
        }
        managed
            .credentials
            .install(checkpoint.callers)
            .map_err(|_| invalid)?;
        state.runtime.upstream.install(checkpoint.upstream, "ready");
        managed
            .install(state, candidate, checkpoint.revision)
            .await?;
        *self.saved.lock().unwrap() = Some(authority);
        self.recovered
            .store(true, std::sync::atomic::Ordering::Release);
        eprintln!(
            r#"{{"event_type":"managed_configuration_recovered","revision":{}}}"#,
            checkpoint.revision
        );
        Ok(())
    }
}
