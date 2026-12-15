pub mod codec;
pub mod patch;
pub mod prepare;
pub mod profile;
pub mod wrap;

#[cfg(test)]
mod tests;

pub use codec::*;
pub use patch::*;
pub use prepare::*;
pub use profile::*;
pub use wrap::*;

use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Default location of a game's declarative Western-into-Eastern insertion profile.
pub fn insertion_profile_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("insertion_profile.toml")
}

/// Default working/output directory for insertion artifacts.
pub fn insertion_dir(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("insert")
}

/// Strict ASCII identifier guard for slugs, target IDs, and line IDs used in filenames.
pub fn is_safe_id(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

/// Resolve a possibly-relative path against `base_dir` (usually the project or profile directory).
pub fn resolve_rel_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// Load a TOML or JSON `InsertionProfile`, merging an optional `series_profile` parent beneath it.
pub fn load_profile_merged(path: &Path) -> Result<InsertionProfile> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("reading insertion profile {}", path.display()))?;
    let child = parse_profile_str(&raw, path)?;
    let Some(ref parent_rel) = child.series_profile else {
        return Ok(child);
    };
    let parent_base = path.parent().unwrap_or_else(|| Path::new("."));
    let parent_path = resolve_rel_path(parent_base, parent_rel);
    let parent_raw = fs::read_to_string(&parent_path).with_context(|| {
        format!(
            "reading linked series insertion profile {}",
            parent_path.display()
        )
    })?;
    let parent = parse_profile_str(&parent_raw, &parent_path)?;
    // Merge raw JSON values so explicit child overrides win while omitted fields inherit from series.
    let mut base_val = serde_json::to_value(&parent)?;
    let child_raw_val: serde_json::Value = if is_json_path(path) {
        serde_json::from_str(&raw)?
    } else {
        let tv: toml::Value = toml::from_str(&raw)?;
        serde_json::to_value(tv)?
    };
    deep_merge_json(&mut base_val, child_raw_val);
    let mut merged: InsertionProfile = serde_json::from_value(base_val)
        .context("parsing merged series + game insertion profile")?;
    // Union parent + child quirks keyed by id (child overrides matching id).
    let mut by_id: BTreeMap<String, GameQuirk> = parent
        .game
        .quirks
        .into_iter()
        .map(|q| (q.id.clone(), q))
        .collect();
    for q in child.game.quirks {
        by_id.insert(q.id.clone(), q);
    }
    merged.game.quirks = by_id.into_values().collect();
    Ok(merged)
}

fn is_json_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

fn parse_profile_str(raw: &str, path: &Path) -> Result<InsertionProfile> {
    if is_json_path(path) {
        serde_json::from_str(raw)
            .with_context(|| format!("parsing JSON insertion profile {}", path.display()))
    } else {
        toml::from_str(raw)
            .with_context(|| format!("parsing TOML insertion profile {}", path.display()))
    }
}

fn deep_merge_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                if v.is_null() {
                    continue;
                }
                match b.get_mut(&k) {
                    Some(bv) => deep_merge_json(bv, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

/// Serialize `InsertionProfile` as clean pretty TOML.
pub fn serialize_profile_toml(profile: &InsertionProfile) -> Result<String> {
    toml::to_string_pretty(profile).context("serializing insertion profile to TOML")
}

/// Load a per-line slot list JSON (`{ "slots": [...] }`, `[...]`, or `{ "L1": { ... } }`),
/// preserving exact array order for sequential `table_start + idx * stride` pointer tables.
pub fn load_slot_list(path: &Path) -> Result<Vec<SlotOverride>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("reading slot map {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing JSON slot map {}", path.display()))?;
    let mut out = Vec::new();
    let arr = val
        .get("slots")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    if let Some(items) = arr {
        for item in items {
            let mut slot: SlotOverride = serde_json::from_value(item.clone())?;
            if slot.line_id.is_empty()
                && let Some(id) = item.get("id").and_then(|v| v.as_str())
            {
                slot.line_id = id.to_string();
            }
            // A slot without an id still occupies its row of a sequential pointer table.
            out.push(slot);
        }
        return Ok(out);
    }
    if val.is_object() {
        let OrderedSlots(named) = serde_json::from_str(&raw)
            .with_context(|| format!("parsing slot map {}", path.display()))?;
        for (k, mut slot) in named {
            if slot.line_id.is_empty() {
                slot.line_id = k;
            }
            out.push(slot);
        }
    }
    Ok(out)
}

/// `{ "L1": {...}, "L2": {...} }` in file order (`serde_json::Value` would sort "L10" before "L2").
struct OrderedSlots(Vec<(String, SlotOverride)>);

impl<'de> serde::Deserialize<'de> for OrderedSlots {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct InOrder;
        impl<'de> serde::de::Visitor<'de> for InOrder {
            type Value = OrderedSlots;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map of line_id to slot")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<OrderedSlots, A::Error> {
                let mut v = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    v.push(entry);
                }
                Ok(OrderedSlots(v))
            }
        }
        d.deserialize_map(InOrder)
    }
}
