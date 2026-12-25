//! Preset voices shipped as text files under `gguf/voices/` in the model repository.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use native_worker_rpc::{VoiceInfo, WorkerError};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    default: Option<String>,
    #[serde(default)]
    voices: Vec<ManifestVoice>,
}

#[derive(Deserialize)]
struct ManifestVoice {
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    label: String,
}

/// Speaker embedding plus codec frames that condition the model on one voice.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceRef {
    pub speaker_emb: Vec<f32>,
    pub codes: Vec<Vec<i64>>,
}

/// Preset voices of the loaded model.
#[derive(Default)]
pub struct Voices {
    infos: Vec<VoiceInfo>,
    refs: HashMap<String, VoiceRef>,
    aliases: HashMap<String, String>,
}

impl Voices {
    /// Read `gguf/voices/manifest.json` and every voice it lists.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let root = model_dir.join("gguf").join("voices");
        let raw = fs::read_to_string(root.join("manifest.json")).map_err(|e| {
            WorkerError::Runtime(format!("missing VieNeu voices in {}: {e}", root.display()))
        })?;
        let manifest: Manifest = serde_json::from_str(&raw)?;
        let mut voices = Self::default();
        for (idx, voice) in manifest.voices.into_iter().enumerate() {
            let dir = root.join(&voice.id);
            let voice_ref = VoiceRef {
                speaker_emb: parse_numbers(&fs::read_to_string(dir.join("speaker.emb.txt"))?)?,
                codes: fs::read_to_string(dir.join("ref_codes.txt"))?
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(parse_numbers)
                    .collect::<Result<_, _>>()?,
            };
            let name = if voice.name.is_empty() { voice.id.clone() } else { voice.name };
            for alias in [&voice.id, &name] {
                voices.aliases.insert(slugify(alias), voice.id.clone());
            }
            voices.infos.push(VoiceInfo {
                id: voice.id.clone(),
                name,
                description: match voice.label.split_once('—') {
                    Some((_, description)) => description.trim().to_string(),
                    None => voice.label,
                },
                language: "vi".to_string(),
                is_default: manifest.default.as_ref().map_or(idx == 0, |id| *id == voice.id),
            });
            voices.refs.insert(voice.id, voice_ref);
        }
        Ok(voices)
    }

    pub fn infos(&self) -> &[VoiceInfo] {
        &self.infos
    }

    /// Find a voice by id or display name, falling back to the default voice.
    pub fn resolve(&self, requested: Option<&str>) -> Result<VoiceRef, WorkerError> {
        let default = self.infos.iter().find(|v| v.is_default).or(self.infos.first());
        requested
            .map(str::trim)
            .and_then(|key| {
                self.refs
                    .get(key)
                    .or_else(|| self.refs.get(self.aliases.get(&slugify(key))?))
            })
            .or_else(|| self.refs.get(&default?.id))
            .cloned()
            .ok_or_else(|| WorkerError::Runtime("the model has no preset voices".into()))
    }
}

fn parse_numbers<T: std::str::FromStr>(raw: &str) -> Result<Vec<T>, WorkerError> {
    raw.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse()
                .map_err(|_| WorkerError::Runtime(format!("invalid number '{token}' in voice file")))
        })
        .collect()
}

/// Lowercase ASCII key without Vietnamese diacritics: `Đức Trí` becomes `duc_tri`.
fn slugify(text: &str) -> String {
    text.replace(['đ', 'Đ'], "d")
        .nfd()
        .filter(|c| !('\u{0300}'..='\u{036F}').contains(c))
        .collect::<String>()
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("_")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_voice(root: &Path, id: &str, first_code: i64) {
        let dir = root.join("gguf/voices").join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("speaker.emb.txt"), "0.5, -0.25\n").unwrap();
        fs::write(dir.join("ref_codes.txt"), format!("{first_code} 2\n\n3 4\n")).unwrap();
    }

    #[test]
    fn resolves_voices_by_id_name_and_default() {
        let root = std::env::temp_dir().join(format!("vs_vieneu_voices_{}", std::process::id()));
        write_voice(&root, "duc_tri", 1);
        write_voice(&root, "mai_anh", 9);
        fs::write(
            root.join("gguf/voices/manifest.json"),
            r#"{"default":"mai_anh","voices":[{"id":"duc_tri","name":"Đức Trí"},{"id":"mai_anh"}]}"#,
        )
        .unwrap();

        let voices = Voices::load(&root).unwrap();
        fs::remove_dir_all(&root).unwrap();

        let duc_tri = voices.resolve(Some("duc_tri")).unwrap();
        assert_eq!(duc_tri.speaker_emb, [0.5, -0.25]);
        assert_eq!(duc_tri.codes, [[1, 2], [3, 4]]);
        assert_eq!(voices.resolve(Some("Đức Trí")).unwrap(), duc_tri);
        assert_eq!(voices.resolve(None).unwrap().codes[0][0], 9);
        assert_eq!(voices.resolve(Some("__default__")).unwrap().codes[0][0], 9);
        assert!(voices.infos()[1].is_default);
    }
}
