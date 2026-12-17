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
fn series_profile_inherits_disc_vision_gate_and_bin() {
    let tmp = tempdir().unwrap();
    let series_p = tmp.path().join("series_insert.toml");
    fs::write(
        &series_p,
        r#"
[disc]
format = "iso_2048"
xdelta3_bin = "C:/tools/xdelta3.exe"
agy_vision_bin = "C:/tools/agy-vision.exe"
require_vision_gate = true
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
[disc]
preserve_sector_count = true
"#,
    )
    .unwrap();
    let merged = load_profile_merged(&game_p).unwrap();
    let disc = merged.disc.expect("disc profile inherited");
    assert_eq!(disc.format, "iso_2048");
    assert!(disc.preserve_sector_count);
    assert_eq!(disc.xdelta3_bin.as_deref(), Some("C:/tools/xdelta3.exe"));
    assert_eq!(disc.agy_vision_bin.as_deref(), Some("C:/tools/agy-vision.exe"));
    assert!(disc.require_vision_gate);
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
    let mut tr = TranslationLookup::default();
    // Reordered %d/%s (SOV->SVO bug) + unclosed COLOR + missing trailing <END>!
    tr.insert_scoped("s1".into(), "L1".into(), "<S0>{COLOR:01}Got %d of %s".into());
    // PT-BR diacritic in Shift-JIS + overflows 100px x 2 lines without can_add_pages.
    tr.insert_scoped("s1".into(), "L2".into(), "Poção de Cura Extraordinariamente Longa".into());
    let (rep, _) = prepare_insertion(
        &prof,
        tmp.path(),
        TargetLang::PtBr,
        &[sc],
        &tr,
        &[],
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
    let entries = vec![
        make_entry("L1", b"Hello\0"),
        make_entry("L2", b"Hello\0"), // duplicate of L1
        make_entry("L3", b"World!\0"),
    ];
    let prepared = PreparedIndex::build(&entries);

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
    let slots = vec![
        SlotOverride { line_id: "L1".into(), pointer_offset: Some(0), ..Default::default() },
        SlotOverride { line_id: "L2".into(), pointer_offset: Some(4), ..Default::default() },
        SlotOverride { line_id: "L3".into(), pointer_offset: Some(8), ..Default::default() },
    ];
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

    // Regression (#4): shift >= 32 returns Err without panicking.
    let mut bad_shift = target.clone();
    bad_shift.shift = 64;
    assert!(apply_binary_target(&bad_shift, &src, &slots, &prepared).is_err());

    // Regression (#5): array order preserved when using sequential table_start + idx * stride.
    let seq_entries = vec![
        make_entry("L1", b"1\0"),
        make_entry("L2", b"2\0"),
        make_entry("L10", b"10\0"),
    ];
    let seq_idx = PreparedIndex::build(&seq_entries);
    let seq_slots = vec![
        SlotOverride { line_id: "L1".into(), ..Default::default() },
        SlotOverride { line_id: "L2".into(), ..Default::default() },
        SlotOverride { line_id: "L10".into(), ..Default::default() },
    ];
    let seq_target = TargetSpec {
        id: "seq".into(),
        kind: "pointer_table".into(),
        pointer_kind: "u32_le".into(),
        table_start: 0,
        table_end: 12,
        stride: 4,
        align: 1,
        regions: vec![ByteRange { start: 12, end: 64 }],
        ..Default::default()
    };
    let (seq_out, _) = apply_binary_target(&seq_target, &src, &seq_slots, &seq_idx).unwrap();
    let sp1 = u32::from_le_bytes(seq_out[4..8].try_into().unwrap()) as usize;
    assert_eq!(&seq_out[sp1..sp1 + 2], b"2\0", "slot 1 must be L2, not L10");

    // Lines without a prepared entry keep their original bytes: not cleared, not reused as free space.
    let one = vec![make_entry("L1", b"Hi\0")];
    let keep_target = TargetSpec {
        id: "keep".into(),
        kind: "pointer_table".into(),
        pointer_kind: "u32_le".into(),
        align: 1,
        clear_old_byte: Some(0),
        regions: vec![ByteRange { start: 8, end: 64 }],
        ..Default::default()
    };
    let keep_slots = vec![
        SlotOverride { line_id: "KEPT".into(), pointer_offset: Some(4), orig_offset: Some(8), orig_len: Some(8), ..Default::default() },
        SlotOverride { line_id: "L1".into(), pointer_offset: Some(0), orig_offset: Some(16), orig_len: Some(8), ..Default::default() },
    ];
    let (kept, _) = apply_binary_target(&keep_target, &src, &keep_slots, &PreparedIndex::build(&one)).unwrap();
    assert!(kept[4..16].iter().all(|&b| b == 0xAA), "untranslated line lost its text or pointer");
    assert_eq!(&kept[16..24], b"Hi\0\0\0\0\0\0");

    // Fixed slot overflow fails loudly.
    target.kind = "fixed_slots".into();
    let bad_slots = vec![SlotOverride {
        line_id: "L1".into(),
        offset: Some(0x20),
        max_bytes: Some(4),
        ..Default::default()
    }];
    assert!(apply_binary_target(&target, &src, &bad_slots, &prepared).is_err());
}

#[test]
fn regressions_scene_collision_crlf_tbl_override_dte_tags_and_default_box() {
    let tmp = tempdir().unwrap();
    // #3: same-length extra_entries override updates both encode and decode maps.
    fs::write(tmp.path().join("t.tbl"), "0100=A\n0200=B\n0300=h\n0400=e\n0500=r\n0600=o\n0700=<\n0800=>\n0900= \n").unwrap();
    let mut enc = EncodingProfile {
        kind: "tbl".into(),
        tbl_path: Some("t.tbl".into()),
        unit_bytes: 2,
        ..Default::default()
    };
    enc.extra_entries.insert("0100".into(), "Á".into());
    enc.dte_table.insert("8000".into(), "he".into());
    let codec = TextCodec::from_profile(&enc, tmp.path()).unwrap();
    let r_ov = codec.encode_and_verify("ÁB").unwrap();
    assert!(r_ov.roundtrip_ok, "{:?}", r_ov.roundtrip_diff);
    assert_eq!(&r_ov.bytes[0..2], &[0x01, 0x00]);
    // #12: DTE "he" must NOT match inside unmapped tag <hero>, only outside it.
    let r_tag = codec.encode_and_verify("he <hero>").unwrap();
    assert_eq!(&r_tag.bytes[0..2], &[0x80, 0x00]); // outside uses DTE
    assert_ne!(&r_tag.bytes[6..8], &[0x80, 0x00]); // inside <hero> stays literal 'h' (0300)
    assert_eq!(&r_tag.bytes[6..8], &[0x03, 0x00]);
    assert_eq!(codec.tags_without_code("he <hero>"), ["<hero>"]);

    // #1, #2, #9: identical L0001 across 2 scenes stay isolated, crlf does not add phantom \r px,
    // and explicit box_name = "default" bypasses dialogue category box.
    let mut prof = InsertionProfile::from_preset("pc_utf8", "g", "G", "ja").unwrap();
    prof.normalization.line_endings = "crlf".into();
    prof.wrap.mode = "auto_px".into();
    prof.font.default_glyph_px = 10;
    prof.boxes.get_mut("dialogue").unwrap().max_px = Some(20);
    let sc1 = make_scene("s1", SceneCategory::Dialogue, SceneState::Reviewed, vec![("L0001", "あ")]);
    let sc2 = make_scene("s2", SceneCategory::Dialogue, SceneState::Reviewed, vec![("L0001", "い")]);
    let mut tr = TranslationLookup::default();
    tr.insert_scoped("s1".into(), "L0001".into(), "AB\nCD".into());
    tr.insert_scoped("s2".into(), "L0001".into(), "LONG_DEFAULT_BOX".into());
    let slots = vec![SlotOverride {
        scene_id: Some("s2".into()),
        line_id: "L0001".into(),
        box_name: Some("default".into()),
        ..Default::default()
    }];
    let (rep, entries) = prepare_insertion(
        &prof,
        tmp.path(),
        TargetLang::En,
        &[sc1, sc2],
        &tr,
        &slots,
        None,
        &GlobalGateContext::default(),
    )
    .unwrap();
    assert!(rep.passed, "unexpected issues: {:?}", rep.issues);
    assert_eq!(entries[0].max_line_px, 20); // no phantom \r width
    assert_eq!(entries[0].hex_bytes, "41420D0A4344"); // crlf applied after wrap
    assert_eq!(entries[1].box_name, "default");
    assert_eq!(entries[1].raw_translation, "LONG_DEFAULT_BOX");

    // #1: ambiguous line_id without scene_id rejected in PreparedIndex::resolve.
    let pidx = PreparedIndex::build(&entries);
    let ambig = SlotOverride { line_id: "L0001".into(), ..Default::default() };
    assert!(pidx.resolve(&ambig, "t").is_err());

    // #6: big-endian hex range for Shift-JIS slots 889F..88A1.
    let range = expand_hex_slot_range("889F", "88A1", true, 16).unwrap();
    assert_eq!(range, vec![vec![0x88, 0x9F], vec![0x88, 0xA0], vec![0x88, 0xA1]]);

    // #7: quote_indent_px applies only to page 0 line 0; line.speaker_id triggers speaker_line_cost.
    let mut prof7 = InsertionProfile::from_preset("pc_utf8", "g", "G", "ja").unwrap();
    prof7.wrap.mode = "auto_px".into();
    prof7.wrap.allow_page_split = false;
    prof7.font.default_glyph_px = 10;
    prof7.font.space_px = 10;
    let db = prof7.boxes.get_mut("dialogue").unwrap();
    db.max_px = Some(50);
    db.max_lines = Some(2);
    db.quote_indent_px = 10;
    db.speaker_line_cost = 1;
    let mut sc7 = make_scene("s7", SceneCategory::Dialogue, SceneState::Reviewed, vec![("L1", "あ")]);
    sc7.lines[0].speaker_id = Some("hero".into());
    let mut tr7 = TranslationLookup::default();
    // Line 0 fits 40px ("AA B" = 40 + 10 indent = 50px); line 1 gets full 50px ("CCCCC" = 50px, would overflow if indent repeated!).
    // With speaker_line_cost=1, 2 body lines + 1 speaker = 3 > max_lines(2) -> LINE_OVERFLOW.
    tr7.insert_scoped("s7".into(), "L1".into(), "AA B CCCCC".into());
    let slots7 = vec![SlotOverride { line_id: "L1".into(), has_quote: true, ..Default::default() }];
    let (rep7, ent7) = prepare_insertion(&prof7, tmp.path(), TargetLang::En, &[sc7], &tr7, &slots7, None, &GlobalGateContext::default()).unwrap();
    assert!(!rep7.counts_by_code.contains_key("WIDTH_OVERFLOW"), "{:?}", rep7.issues);
    assert!(rep7.counts_by_code.contains_key("LINE_OVERFLOW"));
    assert_eq!(ent7[0].line_count, 3);
}

#[test]
fn slot_list_keeps_file_order_and_rows_without_id() {
    let tmp = tempdir().unwrap();
    let p = tmp.path().join("slots.json");
    let ids = |raw: &str| -> Vec<String> {
        fs::write(&p, raw).unwrap();
        load_slot_list(&p).unwrap().into_iter().map(|s| s.line_id).collect()
    };
    assert_eq!(ids(r#"{"L1":{},"L2":{},"L10":{}}"#), ["L1", "L2", "L10"]);
    assert_eq!(ids(r#"[{"id":"L1"},{},{"line_id":"L3"}]"#), ["L1", "", "L3"]);
}
