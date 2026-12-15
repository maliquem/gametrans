use super::*;
use crate::lint::FontMetrics;
use gt_core::{Scene, SceneCategory, SceneLine, SceneState, TargetLang, blake3_hex};
use std::collections::BTreeMap;
use std::fs;
use tempfile::tempdir;

fn make_scene(id: &str, cat: SceneCategory, state: SceneState, lines: Vec<(&str, &str)>) -> Scene {
    let mut state_by_lang = BTreeMap::new();
    state_by_lang.insert(TargetLang::En, state);
    state_by_lang.insert(TargetLang::PtBr, state);
    Scene {
        id: id.into(),
        file_path: "test.json".into(),
        order_index: 0,
        arc_id: None,
        category: cat,
        is_key_scene: false,
        lines: lines
            .into_iter()
            .enumerate()
            .map(|(i, (lid, src))| SceneLine {
                line_id: lid.into(),
                speaker_id: None,
                source: src.into(),
                box_index: i as u32,
                max_px: None,
                max_lines: None,
                tags: crate::scanner::extract_tags(src),
                notes: None,
                locked_by_user: false,
            })
            .collect(),
        source_blake3: blake3_hex(id),
        state_by_lang,
    }
}

#[test]
fn presets_validate_and_series_merge_inherits_and_overrides() {
    for &p in PRESET_NAMES {
        let prof = InsertionProfile::from_preset(p, "test", "Test", "ja").unwrap();
        let (errs, _) = prof.validate();
        assert!(errs.is_empty(), "preset {p} errors: {errs:?}");
        let toml_s = serialize_profile_toml(&prof).unwrap();
        let back: InsertionProfile = toml::from_str(&toml_s).unwrap();
        assert_eq!(back.encoding.kind, prof.encoding.kind);
    }

    let tmp = tempdir().unwrap();
    let series_p = tmp.path().join("series_insert.toml");
    fs::write(
        &series_p,
        r#"
[game]
platform = "PS1"
[[game.quirks]]
id = "q_shared"
severity = "high"
summary = "Shared engine quirk"
[encoding]
kind = "shift_jis"
string_align = 4
[normalization]
fold_dashes = "-"
"#,
    )
    .unwrap();
    let game_p = tmp.path().join("insertion_profile.toml");
    fs::write(
        &game_p,
        r#"
series_profile = "series_insert.toml"
[game]
slug = "g2"
[[game.quirks]]
id = "q_game"
severity = "critical"
summary = "Game 2 only"
verified = true
[normalization]
width_mode = "to_fullwidth"
"#,
    )
    .unwrap();
    let merged = load_profile_merged(&game_p).unwrap();
    assert_eq!(merged.encoding.kind, "shift_jis");
    assert_eq!(merged.encoding.string_align, 4);
    assert_eq!(merged.normalization.fold_dashes, "-");
    assert_eq!(merged.normalization.width_mode, "to_fullwidth");
    assert_eq!(merged.game.quirks.len(), 2);
}

#[test]
fn normalize_handles_typography_cjk_fullwidth_and_diacritics_preserving_tags() {
    let mut cfg = NormalizationProfile::default();
    cfg.width_mode = "to_fullwidth".into();
    cfg.diacritics = "strip".into();
    let (out, tags) = normalize_text("“Olá”—%s…「！」", &cfg);
    // Tag %s stays halfwidth ASCII while prose becomes fullwidth Shift-JIS friendly.
    assert!(out.contains("%s"), "tag corrupted: {out}");
    assert!(out.contains('Ｏ'), "expected fullwidth O: {out}");
    assert!(out.contains('－'), "expected fullwidth dash: {out}");
    assert!(!out.contains('á'), "expected stripped diacritic: {out}");
    assert!(tags.contains(&"strip_diacritics".to_string()));
    assert!(tags.contains(&"to_fullwidth".to_string()));
}

#[test]
fn tbl_codec_dte_raw_escapes_and_roundtrip_work() {
    let tmp = tempdir().unwrap();
    let tbl_p = tmp.path().join("game.tbl");
    fs::write(
        &tbl_p,
        "; sample tbl\n*FE00=\\n\n/FFA0=<END>\n0000= \n0100=H\n0200=i\n0300=!\n8000=th\n8100=e\n0400=é\n",
    )
    .unwrap();
    let mut enc = EncodingProfile::default();
    enc.kind = "tbl".into();
    enc.tbl_path = Some("game.tbl".into());
    enc.unit_bytes = 2;
    enc.terminator_hex = Some("FFA0".into());
    enc.string_align = 4;
    let codec = TextCodec::from_profile(&enc, tmp.path()).unwrap();
    let r = codec.encode_and_verify("the é\nHi![RAW:BEEF]<END>").unwrap();
    assert!(r.unmapped_chars.is_empty(), "{:?}", r.unmapped_chars);
    assert!(!r.embedded_terminator);
    assert!(r.roundtrip_ok, "{:?}", r.roundtrip_diff);
    assert_eq!(r.bytes.len() % 4, 0);
    // DTE `th` -> 8000 (2 bytes instead of 4), `e` -> 8100.
    assert_eq!(&r.bytes[0..4], &[0x80, 0x00, 0x81, 0x00]);
    // Embedded terminator inside body MUST be caught.
    let bad = codec.encode_and_verify("Hi<END>!<END>").unwrap();
    assert!(bad.embedded_terminator);
    // Shift-JIS rejects PT-BR `é` cleanly instead of silently dropping.
    let mut sj = EncodingProfile::default();
    sj.kind = "shift_jis".into();
    let sjc = TextCodec::from_profile(&sj, tmp.path()).unwrap();
    let sjr = sjc.encode_and_verify("Café").unwrap();
    assert_eq!(sjr.unmapped_chars, vec!['é']);
    // DTE miner ranks frequent bigrams/trigrams.
    let corpus = vec!["the hero takes the sword to the gate"; 10];
    let dte = suggest_dte_entries(corpus.iter().copied(), 1, 5, 2, 4);
    assert!(dte.iter().any(|c| c.text == "the" || c.text == "the "));
}

#[test]
fn prepare_checks_tag_order_pairs_diacritics_expansion_wrap_and_gates() {
    let tmp = tempdir().unwrap();
    let mut prof = InsertionProfile::from_preset("ps1_sjis_jp", "g", "G", "ja").unwrap();
    prof.normalization.width_mode = "keep".into();
    prof.tags.ordered_tags = vec!["%s".into(), "%d".into()];
    prof.tags.paired_tags = vec![["{COLOR:*}".into(), "{/COLOR}".into()]];
    prof.tags.leading_tags = vec!["<S0>".into()];
    prof.tags.trailing_tags = vec!["<END>".into()];
    prof.wrap.mode = "auto_px".into();
    prof.wrap.prefer_balanced = true;
    prof.boxes.get_mut("dialogue").unwrap().max_px = Some(100);
    prof.boxes.get_mut("dialogue").unwrap().max_lines = Some(2);
    prof.boxes.get_mut("dialogue").unwrap().can_add_pages = false;
    prof.font.default_glyph_px = 8;
    prof.font.space_px = 4;

    let sc = make_scene(
        "s1",
        SceneCategory::Dialogue,
        SceneState::Reviewed,
        vec![
            ("L1", "<S0>{COLOR:01}%sを%d個{/COLOR}<END>"),
            ("L2", "回復薬"),
        ],
    );
    let tr = BTreeMap::from([
        // Reordered %d/%s (SOV->SVO bug) + unclosed COLOR + missing trailing <END>!
        ("L1".into(), "<S0>{COLOR:01}Got %d of %s".into()),
        // PT-BR diacritic in Shift-JIS + overflows 100px x 2 lines without can_add_pages.
        ("L2".into(), "Poção de Cura Extraordinariamente Longa".into()),
    ]);
    let (rep, _) = prepare_insertion(
        &prof,
        tmp.path(),
        TargetLang::PtBr,
        &[sc],
        &tr,
        &BTreeMap::new(),
        None,
        &GlobalGateContext {
            fmv_manifest_present: true,
            fmv_approved: false,
            check_review_state: true,
            max_issues_in_report: 100,
        },
    )
    .unwrap();
    assert!(!rep.passed);
    assert!(!rep.gate_passed);
    assert!(rep.fmv_unapproved);
    assert!(!rep.unverified_critical_quirks.is_empty());
    assert!(rep.counts_by_code.contains_key("TAG_ORDER_CHANGED"));
    assert!(rep.counts_by_code.contains_key("TAG_UNBALANCED_PAIR"));
    assert!(rep.counts_by_code.contains_key("TAG_TRAILING_MOVED"));
    assert!(rep.counts_by_code.contains_key("DISALLOWED_DIACRITIC"));
    assert!(rep.counts_by_code.contains_key("LINE_OVERFLOW"));
}

#[test]
fn font_metrics_tracking_kerning_and_tag_widths_work() {
    let mut fm = FontMetrics {
        default_glyph_px: 10,
        space_px: 4,
        tracking_px: 1,
        default_var_px: 40,
        ..Default::default()
    };
    fm.kerning.insert("AV".into(), -2);
    fm.tag_widths_px.insert("<FIRE>".into(), 12);
    // A(10) + track(1) + kern(-2) + V(10) = 19
    assert_eq!(fm.measure_line_px("AV"), 19);
    // <FIRE>(12) + track(1) + %s(40) = 53
    assert_eq!(fm.measure_line_px("<FIRE>%s"), 53);
    // Zero-width tag stays 0.
    assert_eq!(fm.measure_line_px("<TRED>A"), 10);
}

#[test]
fn binary_patch_pointer_table_dedup_reserved_and_fixed_slots() {
    let make_entry = |lid: &str, bytes: &[u8]| PreparedEntry {
        scene_id: "s1".into(),
        line_id: lid.into(),
        box_name: "default".into(),
        encoding: "utf8".into(),
        protected: false,
        source: "x".into(),
        raw_translation: "x".into(),
        normalized_text: "x".into(),
        wrapped_text: "x".into(),
        pages: vec![],
        hex_bytes: format_hex(bytes),
        byte_len: bytes.len(),
        payload_len: bytes.len().saturating_sub(1),
        code_units: bytes.len(),
        max_line_px: 8,
        max_line_chars: 1,
        line_count: 1,
        page_count: 1,
        box_w_px: 8,
        box_h_px: 14,
        expansion_ratio: 1.0,
        normalizations: vec![],
        max_bytes: None,
        ok: true,
    };
    let e1 = make_entry("L1", b"Hello\0");
    let e2 = make_entry("L2", b"Hello\0"); // duplicate of L1
    let e3 = make_entry("L3", b"World!\0");
    let mut prepared = BTreeMap::new();
    prepared.insert("L1".into(), &e1);
    prepared.insert("L2".into(), &e2);
    prepared.insert("L3".into(), &e3);

    // Pointer table at 0x00 (3 x u32_le, stride 4), reserved code island at 0x10..0x20, region 0x0C..0x40.
    let mut target = TargetSpec {
        id: "script".into(),
        kind: "pointer_table".into(),
        pointer_kind: "u32_le".into(),
        base_mode: "file_start".into(),
        base_offset: 0,
        or_mask: 0x8000_0000,
        table_start: 0,
        table_end: 0x0C,
        align: 4,
        deduplicate: true,
        regions: vec![ByteRange { start: 0x0C, end: 0x40 }],
        reserved_ranges: vec![ByteRange { start: 0x10, end: 0x20 }],
        ..Default::default()
    };
    let mut slots = BTreeMap::new();
    slots.insert("L1".into(), SlotOverride { line_id: "L1".into(), pointer_offset: Some(0), ..Default::default() });
    slots.insert("L2".into(), SlotOverride { line_id: "L2".into(), pointer_offset: Some(4), ..Default::default() });
    slots.insert("L3".into(), SlotOverride { line_id: "L3".into(), pointer_offset: Some(8), ..Default::default() });
    let src = vec![0xAAu8; 0x40];
    let (patched, rep) = apply_binary_target(&target, &src, &slots, &prepared).unwrap();
    assert_eq!(rep.lines_written, 3);
    assert_eq!(rep.deduplicated_hits, 1);
    // Reserved code island untouched!
    assert!(patched[0x10..0x20].iter().all(|&b| b == 0xAA));
    // L1 skips 0x0C (6B would overlap 0x10) -> placed at 0x20; L2 shares 0x20; L3 at 0x28 (aligned 4).
    let p1 = u32::from_le_bytes(patched[0..4].try_into().unwrap());
    let p2 = u32::from_le_bytes(patched[4..8].try_into().unwrap());
    let p3 = u32::from_le_bytes(patched[8..12].try_into().unwrap());
    assert_eq!(p1, 0x8000_0020);
    assert_eq!(p2, 0x8000_0020);
    assert_eq!(p3, 0x8000_0028);

    // Fixed slot overflow fails loudly.
    target.kind = "fixed_slots".into();
    let bad_slots = BTreeMap::from([(
        "L1".into(),
        SlotOverride { line_id: "L1".into(), offset: Some(0x20), max_bytes: Some(4), ..Default::default() },
    )]);
    assert!(apply_binary_target(&target, &src, &bad_slots, &prepared).is_err());
}
