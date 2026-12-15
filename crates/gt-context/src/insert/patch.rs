use super::codec::parse_hex;
use super::prepare::PreparedEntry;
use super::profile::{ByteRange, SizeFieldSpec, SlotOverride, TargetSpec};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetApplyReport {
    pub target_id: String,
    pub kind: String,
    pub lines_written: usize,
    pub deduplicated_hits: usize,
    pub bytes_written: usize,
    pub bytes_saved_by_dedup: usize,
    pub regions_remaining_bytes: usize,
    pub appended_bytes: usize,
    pub orig_size: usize,
    pub new_size: usize,
    pub verified_readback: usize,
    /// Bytes this target owns in the output, off limits to the next target patching the same file.
    #[serde(skip)]
    pub written_ranges: Vec<ByteRange>,
}

#[derive(Clone, Copy)]
enum IntKind {
    U8,
    U16Le,
    U16Be,
    U24Le,
    U24Be,
    U32Le,
    U32Be,
    I32Le,
    I32Be,
}

impl IntKind {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "u8" => Ok(Self::U8),
            "u16_le" => Ok(Self::U16Le),
            "u16_be" => Ok(Self::U16Be),
            "u24_le" => Ok(Self::U24Le),
            "u24_be" => Ok(Self::U24Be),
            "u32_le" => Ok(Self::U32Le),
            "u32_be" => Ok(Self::U32Be),
            "i32_le" => Ok(Self::I32Le),
            "i32_be" => Ok(Self::I32Be),
            other => bail!("unsupported integer/pointer kind '{other}'"),
        }
    }

    fn width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16Le | Self::U16Be => 2,
            Self::U24Le | Self::U24Be => 3,
            Self::U32Le | Self::U32Be | Self::I32Le | Self::I32Be => 4,
        }
    }

    fn write_signed(self, buf: &mut [u8], val: i64, or_mask: u64) -> Result<()> {
        match self {
            Self::U8 => {
                let u = u64::try_from(val).map_err(|_| anyhow!("u8 underflow: {val}"))? | or_mask;
                buf[0] = u8::try_from(u).map_err(|_| anyhow!("u8 overflow: {u:#x}"))?;
            }
            Self::U16Le | Self::U16Be => {
                let u = u64::try_from(val).map_err(|_| anyhow!("u16 underflow: {val}"))? | or_mask;
                let v = u16::try_from(u).map_err(|_| anyhow!("u16 overflow: {u:#x}"))?;
                buf.copy_from_slice(&(if matches!(self, Self::U16Le) { v.to_le_bytes() } else { v.to_be_bytes() }));
            }
            Self::U24Le | Self::U24Be => {
                let u = u64::try_from(val).map_err(|_| anyhow!("u24 underflow: {val}"))? | or_mask;
                if u > 0xFF_FFFF {
                    bail!("u24 overflow: {u:#x}");
                }
                let b = (u as u32).to_le_bytes();
                if matches!(self, Self::U24Le) {
                    buf.copy_from_slice(&b[0..3]);
                } else {
                    buf[0] = b[2];
                    buf[1] = b[1];
                    buf[2] = b[0];
                }
            }
            Self::U32Le | Self::U32Be => {
                let u = u64::try_from(val).map_err(|_| anyhow!("u32 underflow: {val}"))? | or_mask;
                let v = u32::try_from(u).map_err(|_| anyhow!("u32 overflow: {u:#x}"))?;
                buf.copy_from_slice(&(if matches!(self, Self::U32Le) { v.to_le_bytes() } else { v.to_be_bytes() }));
            }
            Self::I32Le | Self::I32Be => {
                let v = i32::try_from(val).map_err(|_| anyhow!("i32 out of range: {val}"))?;
                let masked = (v as u32) | (or_mask as u32);
                buf.copy_from_slice(&(if matches!(self, Self::I32Le) { masked.to_le_bytes() } else { masked.to_be_bytes() }));
            }
        }
        Ok(())
    }

    fn read_u64(self, buf: &[u8]) -> u64 {
        match self {
            Self::U8 => buf[0] as u64,
            Self::U16Le => u16::from_le_bytes([buf[0], buf[1]]) as u64,
            Self::U16Be => u16::from_be_bytes([buf[0], buf[1]]) as u64,
            Self::U24Le => buf[0] as u64 | ((buf[1] as u64) << 8) | ((buf[2] as u64) << 16),
            Self::U24Be => ((buf[0] as u64) << 16) | ((buf[1] as u64) << 8) | buf[2] as u64,
            Self::U32Le | Self::I32Le => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
            Self::U32Be | Self::I32Be => u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
        }
    }
}

struct RegionAllocator {
    regions: Vec<(usize, usize)>,
    reserved: Vec<ByteRange>,
    allow_append: bool,
    max_file_size: Option<usize>,
    appended_bytes: usize,
}

impl RegionAllocator {
    fn new(regions: &[ByteRange], reserved: &[ByteRange], allow_append: bool, max_file_size: Option<usize>) -> Self {
        Self {
            regions: regions.iter().map(|r| (r.start, r.end)).collect(),
            reserved: reserved.to_vec(),
            allow_append,
            max_file_size,
            appended_bytes: 0,
        }
    }

    fn alloc(&mut self, len: usize, align: usize, buf: &mut Vec<u8>, pad_byte: u8) -> Result<usize> {
        let a = align.max(1);
        for (cur, end) in &mut self.regions {
            let mut pos = align_up(*cur, a)?;
            while let Some(res) = find_overlapping_reserved(&self.reserved, pos, len) {
                pos = align_up(res.end, a)?;
            }
            let stop = pos.checked_add(len).ok_or_else(|| anyhow!("region offset overflow"))?;
            if stop <= *end {
                *cur = stop;
                return Ok(pos);
            }
        }
        if !self.allow_append {
            bail!(
                "out of free-space regions for {len}-byte string (remaining {}B, allow_append=false)",
                self.remaining_bytes()
            );
        }
        let mut pos = align_up(buf.len(), a)?;
        while let Some(res) = find_overlapping_reserved(&self.reserved, pos, len) {
            pos = align_up(res.end, a)?;
        }
        let stop = pos.checked_add(len).ok_or_else(|| anyhow!("append offset overflow"))?;
        if let Some(max_sz) = self.max_file_size
            && stop > max_sz
        {
            bail!("append to {stop:#x} exceeds max_file_size {max_sz:#x}");
        }
        if stop > buf.len() {
            self.appended_bytes += stop - buf.len();
            buf.resize(stop, pad_byte);
        }
        Ok(pos)
    }

    fn remaining_bytes(&self) -> usize {
        self.regions.iter().map(|(c, e)| e.saturating_sub(*c)).sum()
    }
}

fn find_overlapping_reserved(reserved: &[ByteRange], start: usize, len: usize) -> Option<ByteRange> {
    let end = start.saturating_add(len);
    reserved
        .iter()
        .copied()
        .find(|r| start < r.end && end > r.start)
}

fn align_up(v: usize, align: usize) -> Result<usize> {
    let a = align.max(1);
    let rem = v % a;
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(a - rem)
            .ok_or_else(|| anyhow!("alignment overflow at {v:#x}"))
    }
}

fn check_not_reserved(start: usize, len: usize, reserved: &[ByteRange], label: &str) -> Result<()> {
    let end = start.checked_add(len).ok_or_else(|| anyhow!("{label}: offset overflow"))?;
    for r in reserved {
        if start < r.end && end > r.start {
            bail!(
                "{label} write {start:#x}..{end:#x} overlaps reserved range {:#x}..{:#x}",
                r.start, r.end
            );
        }
    }
    Ok(())
}

/// Lookup table of `PreparedEntry` keyed by `(scene_id, line_id)` with unambiguous `line_id` fallback.
#[derive(Default)]
pub struct PreparedIndex<'a> {
    by_scene: BTreeMap<(&'a str, &'a str), &'a PreparedEntry>,
    unique_by_id: BTreeMap<&'a str, &'a PreparedEntry>,
    ambiguous_ids: BTreeSet<&'a str>,
}

impl<'a> PreparedIndex<'a> {
    pub fn build(entries: &'a [PreparedEntry]) -> Self {
        let mut idx = Self::default();
        for e in entries {
            idx.by_scene.insert((&e.scene_id, &e.line_id), e);
            if idx.ambiguous_ids.contains(e.line_id.as_str()) {
                continue;
            }
            if idx.unique_by_id.contains_key(e.line_id.as_str()) {
                idx.unique_by_id.remove(e.line_id.as_str());
                idx.ambiguous_ids.insert(&e.line_id);
            } else {
                idx.unique_by_id.insert(&e.line_id, e);
            }
        }
        idx
    }

    pub fn resolve(&self, slot: &SlotOverride, target_id: &str) -> Result<Option<&'a PreparedEntry>> {
        if let Some(ref sid) = slot.scene_id {
            return Ok(self.by_scene.get(&(sid.as_str(), slot.line_id.as_str())).copied());
        }
        if self.ambiguous_ids.contains(slot.line_id.as_str()) {
            bail!(
                "target '{}' slot '{}' matches multiple scenes; specify 'scene_id' in slot_map.json",
                target_id, slot.line_id
            );
        }
        Ok(self.unique_by_id.get(slot.line_id.as_str()).copied())
    }
}

/// Apply one declarative binary `TargetSpec` to `source_bytes` and verify every written entry on read-back.
/// `slots` order is preserved for sequential `table_start + idx * stride` pointer tables.
pub fn apply_binary_target(
    target: &TargetSpec,
    source_bytes: &[u8],
    slots: &[SlotOverride],
    prepared: &PreparedIndex<'_>,
) -> Result<(Vec<u8>, TargetApplyReport)> {
    let mut out = source_bytes.to_vec();
    let orig_size = source_bytes.len();
    match target.kind.as_str() {
        "fixed_slots" => apply_fixed_slots(target, &mut out, orig_size, slots, prepared),
        "pointer_table" | "length_prefixed" => {
            apply_relocatable(target, &mut out, orig_size, slots, prepared)
        }
        other => bail!("target '{}' unsupported binary kind '{other}'", target.id),
    }
}

/// Original text of the lines that stay as they are: it must be neither cleared nor written over.
pub fn untranslated_ranges(
    target: &TargetSpec,
    slots: &[SlotOverride],
    prepared: &PreparedIndex<'_>,
) -> Result<Vec<ByteRange>> {
    let mut ranges = Vec::new();
    for slot in slots {
        let (start, len) = if target.kind == "fixed_slots" {
            (slot.offset, slot.max_bytes.or(slot.orig_len))
        } else {
            (slot.orig_offset, slot.orig_len)
        };
        if let (Some(start), Some(len)) = (start, len)
            && let Some(end) = start.checked_add(len)
            && prepared.resolve(slot, &target.id)?.is_none()
        {
            ranges.push(ByteRange { start, end });
        }
    }
    Ok(ranges)
}

fn apply_fixed_slots(
    target: &TargetSpec,
    out: &mut [u8],
    orig_size: usize,
    slots: &[SlotOverride],
    prepared: &PreparedIndex<'_>,
) -> Result<(Vec<u8>, TargetApplyReport)> {
    let mut written = 0usize;
    let mut bytes_written = 0usize;
    let mut checks: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut written_ranges = Vec::new();
    for slot in slots {
        let lid = &slot.line_id;
        let Some(entry) = prepared.resolve(slot, &target.id)? else {
            continue;
        };
        let off = slot
            .offset
            .ok_or_else(|| anyhow!("fixed_slots target '{}' slot '{lid}' missing offset", target.id))?;
        let cap = slot
            .max_bytes
            .or(slot.orig_len)
            .ok_or_else(|| anyhow!("fixed_slots target '{}' slot '{lid}' missing max_bytes", target.id))?;
        let bytes = parse_hex(&entry.hex_bytes)?;
        if bytes.len() > cap {
            bail!(
                "target '{}' slot '{lid}': {} bytes > fixed capacity {} bytes",
                target.id,
                bytes.len(),
                cap
            );
        }
        let end = off.checked_add(cap).ok_or_else(|| anyhow!("slot '{lid}' offset overflow"))?;
        if end > out.len() {
            bail!("target '{}' slot '{lid}' {off:#x}..{end:#x} past EOF {:#x}", target.id, out.len());
        }
        check_not_reserved(off, cap, &target.reserved_ranges, lid)?;
        out[off..off + bytes.len()].copy_from_slice(&bytes);
        out[off + bytes.len()..end].fill(target.pad_byte);
        written_ranges.push(ByteRange { start: off, end });
        written += 1;
        bytes_written += bytes.len();
        checks.push((off, bytes));
    }
    for (off, expected) in &checks {
        if &out[*off..*off + expected.len()] != expected.as_slice() {
            bail!("target '{}' read-back mismatch at {off:#x}", target.id);
        }
    }
    Ok((
        out.to_vec(),
        TargetApplyReport {
            target_id: target.id.clone(),
            kind: target.kind.clone(),
            lines_written: written,
            deduplicated_hits: 0,
            bytes_written,
            bytes_saved_by_dedup: 0,
            regions_remaining_bytes: 0,
            appended_bytes: 0,
            orig_size,
            new_size: out.len(),
            verified_readback: checks.len(),
            written_ranges,
        },
    ))
}

struct ReadbackExpect {
    line_id: String,
    ptr_off: Option<usize>,
    base: i64,
    or_mask: u64,
    data_off: usize,
    payload: Vec<u8>,
}

fn apply_relocatable(
    target: &TargetSpec,
    out: &mut Vec<u8>,
    orig_size: usize,
    slots: &[SlotOverride],
    prepared: &PreparedIndex<'_>,
) -> Result<(Vec<u8>, TargetApplyReport)> {
    if target.shift > 31 {
        bail!("target '{}' shift {} exceeds max 31", target.id, target.shift);
    }
    let is_lp = target.kind == "length_prefixed";
    let ptr_kind = IntKind::parse(&target.pointer_kind)?;
    let lp_kind = if is_lp {
        Some(IntKind::parse(
            target.length_kind.as_deref().unwrap_or("u16_le"),
        )?)
    } else {
        None
    };

    let mut reserved = target.reserved_ranges.clone();
    reserved.extend(untranslated_ranges(target, slots, prepared)?);
    if let Some(fill) = target.clear_old_byte {
        for slot in slots {
            if let (Some(start), Some(len)) = (slot.orig_offset, slot.orig_len)
                && let Some(end) = start.checked_add(len)
                && end <= out.len()
                && prepared.resolve(slot, &target.id)?.is_some()
                && find_overlapping_reserved(&reserved, start, len).is_none()
            {
                out[start..end].fill(fill);
            }
        }
    }

    let mut written_ranges = Vec::new();
    let mut alloc = RegionAllocator::new(
        &target.regions,
        &reserved,
        target.allow_append,
        target.max_file_size,
    );
    let mut dedup: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut written = 0usize;
    let mut dedup_hits = 0usize;
    let mut bytes_written = 0usize;
    let mut bytes_saved = 0usize;
    let mut checks: Vec<ReadbackExpect> = Vec::new();

    for (idx, slot) in slots.iter().enumerate() {
        let lid = &slot.line_id;
        let Some(entry) = prepared.resolve(slot, &target.id)? else {
            continue;
        };
        let raw_bytes = parse_hex(&entry.hex_bytes)?;
        let payload = if let Some(lk) = lp_kind {
            let len_val = if target.length_includes_terminator {
                raw_bytes.len()
            } else {
                entry.payload_len
            };
            let mut framed = vec![0u8; lk.width() + raw_bytes.len()];
            lk.write_signed(&mut framed[..lk.width()], len_val as i64, 0)
                .with_context(|| format!("length_prefixed header for '{lid}'"))?;
            framed[lk.width()..].copy_from_slice(&raw_bytes);
            framed
        } else {
            raw_bytes
        };

        let ptr_locs: Vec<usize> = if let Some(ref list) = slot.pointer_offsets {
            list.clone()
        } else if let Some(p) = slot.pointer_offset {
            vec![p]
        } else if target.stride > 0 || target.table_end > target.table_start {
            let st = if target.stride > 0 {
                target.stride
            } else {
                ptr_kind.width()
            };
            let p = target.table_start + idx * st;
            if target.table_end > 0 && p + ptr_kind.width() > target.table_end {
                bail!("target '{}' slot '{lid}' pointer {p:#x} past table_end {:#x}", target.id, target.table_end);
            }
            vec![p]
        } else if is_lp && let Some(off) = slot.offset {
            // Sequential/in-place length-prefixed record without an external pointer table.
            let cap = slot.max_bytes.or(slot.orig_len).unwrap_or(payload.len());
            if payload.len() > cap || off + cap > out.len() {
                bail!("target '{}' in-place length_prefixed slot '{lid}' overflow", target.id);
            }
            check_not_reserved(off, cap, &reserved, lid)?;
            out[off..off + payload.len()].copy_from_slice(&payload);
            out[off + payload.len()..off + cap].fill(target.pad_byte);
            written_ranges.push(ByteRange { start: off, end: off + cap });
            written += 1;
            bytes_written += payload.len();
            checks.push(ReadbackExpect {
                line_id: lid.clone(),
                ptr_off: None,
                base: 0,
                or_mask: 0,
                data_off: off,
                payload,
            });
            continue;
        } else {
            bail!(
                "target '{}' slot '{lid}' needs pointer_offset, pointer_offsets, or table_start/stride",
                target.id
            );
        };

        let data_off = if target.deduplicate
            && let Some(&existing) = dedup.get(&payload)
        {
            dedup_hits += 1;
            bytes_saved += payload.len();
            existing
        } else {
            let pos = alloc.alloc(payload.len(), target.align, out, target.pad_byte)?;
            let end = pos + payload.len();
            if end > out.len() {
                bail!("target '{}' allocated {pos:#x}..{end:#x} past EOF {:#x}", target.id, out.len());
            }
            check_not_reserved(pos, payload.len(), &reserved, lid)?;
            out[pos..end].copy_from_slice(&payload);
            written_ranges.push(ByteRange { start: pos, end });
            bytes_written += payload.len();
            if target.deduplicate {
                dedup.insert(payload.clone(), pos);
            }
            pos
        };

        let or_mask = slot.or_mask.unwrap_or(target.or_mask);
        for &p_off in &ptr_locs {
            let pw = ptr_kind.width();
            if p_off + pw > out.len() {
                bail!("target '{}' pointer {p_off:#x} past EOF for '{lid}'", target.id);
            }
            check_not_reserved(p_off, pw, &reserved, lid)?;
            written_ranges.push(ByteRange { start: p_off, end: p_off + pw });
            let base = slot.base_offset.unwrap_or(target.base_offset)
                + match target.base_mode.as_str() {
                    "table_start" => target.table_start as i64,
                    "pointer_self" => p_off as i64,
                    "table_end" => target.table_end as i64,
                    _ => 0,
                };
            let diff = (data_off as i64) - base;
            let mask_low = (1i64 << target.shift) - 1;
            if target.shift > 0 && (diff & mask_low) != 0 {
                bail!(
                    "target '{}' slot '{lid}' offset {data_off:#x} - base {base:#x} not aligned to 1<<{}",
                    target.id, target.shift
                );
            }
            let stored = (diff >> target.shift) + target.bias;
            ptr_kind
                .write_signed(&mut out[p_off..p_off + pw], stored, or_mask)
                .with_context(|| format!("writing pointer for '{lid}' at {p_off:#x}"))?;

            if let Some(ref sf) = target.size_field {
                written_ranges.push(write_size_field(sf, out, p_off, entry, &reserved, lid)?);
            }
            checks.push(ReadbackExpect {
                line_id: lid.clone(),
                ptr_off: Some(p_off),
                base,
                or_mask,
                data_off,
                payload: payload.clone(),
            });
        }
        written += 1;
    }

    // Mandatory read-back verification of every written pointer & payload slice.
    for chk in &checks {
        if let Some(p_off) = chk.ptr_off {
            let raw_u = ptr_kind.read_u64(&out[p_off..p_off + ptr_kind.width()]);
            let unmasked = raw_u & !chk.or_mask;
            let signed = if matches!(ptr_kind, IntKind::I32Le | IntKind::I32Be) {
                (unmasked as u32 as i32) as i64
            } else {
                unmasked as i64
            };
            let resolved = ((signed - target.bias) << target.shift) + chk.base;
            if resolved != chk.data_off as i64 {
                bail!(
                    "target '{}' read-back pointer mismatch for '{}' at {p_off:#x}: resolved {resolved:#x}, expected {:#x}",
                    target.id, chk.line_id, chk.data_off
                );
            }
        }
        if &out[chk.data_off..chk.data_off + chk.payload.len()] != chk.payload.as_slice() {
            bail!(
                "target '{}' read-back payload mismatch for '{}' at {:#x}",
                target.id, chk.line_id, chk.data_off
            );
        }
    }

    if let Some(max_sz) = target.max_file_size
        && out.len() > max_sz
    {
        bail!("target '{}' output {}B exceeds max_file_size {}B", target.id, out.len(), max_sz);
    }

    Ok((
        out.clone(),
        TargetApplyReport {
            target_id: target.id.clone(),
            kind: target.kind.clone(),
            lines_written: written,
            deduplicated_hits: dedup_hits,
            bytes_written,
            bytes_saved_by_dedup: bytes_saved,
            regions_remaining_bytes: alloc.remaining_bytes(),
            appended_bytes: alloc.appended_bytes,
            orig_size,
            new_size: out.len(),
            verified_readback: checks.len(),
            written_ranges,
        },
    ))
}

fn write_size_field(
    sf: &SizeFieldSpec,
    out: &mut [u8],
    p_off: usize,
    entry: &PreparedEntry,
    reserved: &[ByteRange],
    lid: &str,
) -> Result<ByteRange> {
    let sk = IntKind::parse(&sf.kind)?;
    let off = usize::try_from((p_off as i64) + sf.offset_delta)
        .map_err(|_| anyhow!("size_field offset underflow for '{lid}'"))?;
    if off + sk.width() > out.len() {
        bail!("size_field offset {off:#x} past EOF for '{lid}'");
    }
    check_not_reserved(off, sk.width(), reserved, lid)?;
    let val = match sf.units.as_str() {
        "chars" => entry.wrapped_text.chars().count(),
        "code_units" => entry.code_units,
        _ => {
            if sf.include_terminator {
                entry.byte_len
            } else {
                entry.payload_len
            }
        }
    };
    let end = off + sk.width();
    sk.write_signed(&mut out[off..end], val as i64, 0)
        .with_context(|| format!("writing size_field for '{lid}'"))?;
    Ok(ByteRange { start: off, end })
}

/// Apply prepared wrapped text into a flat (`{line_id: text}`) or nested (`{scene_id: {line_id: text}}`) JSON map.
pub fn apply_json_map(
    target_id: &str,
    source_json: &str,
    layout: &str,
    entries: &[PreparedEntry],
) -> Result<(String, TargetApplyReport)> {
    let mut val: serde_json::Value = if source_json.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(source_json)
            .with_context(|| format!("parsing json_map target '{target_id}'"))?
    };
    let mut written = 0usize;
    if layout == "nested" {
        let root = val
            .as_object_mut()
            .ok_or_else(|| anyhow!("json_map target '{target_id}' root must be a JSON object"))?;
        for e in entries {
            let sc = root
                .entry(e.scene_id.clone())
                .or_insert_with(|| serde_json::json!({}));
            if let Some(obj) = sc.as_object_mut() {
                obj.insert(e.line_id.clone(), serde_json::Value::String(e.wrapped_text.clone()));
                written += 1;
            }
        }
    } else {
        let root = val
            .as_object_mut()
            .ok_or_else(|| anyhow!("json_map target '{target_id}' root must be a JSON object"))?;
        for e in entries {
            root.insert(e.line_id.clone(), serde_json::Value::String(e.wrapped_text.clone()));
            written += 1;
        }
    }
    let out_str = serde_json::to_string_pretty(&val)? + "\n";
    let report = TargetApplyReport {
        target_id: target_id.into(),
        kind: "json_map".into(),
        lines_written: written,
        deduplicated_hits: 0,
        bytes_written: out_str.len(),
        bytes_saved_by_dedup: 0,
        regions_remaining_bytes: 0,
        appended_bytes: 0,
        orig_size: source_json.len(),
        new_size: out_str.len(),
        verified_readback: written,
        written_ranges: Vec::new(),
    };
    Ok((out_str, report))
}
