use crate::error::{CoreError, CoreResult};
use crate::types::*;
use chrono::Utc;
use redb::{Database, ReadableTable, TableDefinition};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static PROCESS_DB_POOL_ENABLED: AtomicBool = AtomicBool::new(false);
static PROCESS_DB_POOL: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Database>>>> = OnceLock::new();

fn db_pool() -> &'static Mutex<BTreeMap<PathBuf, Arc<Database>>> {
    PROCESS_DB_POOL.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn pool_key(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Enable or disable in-process `Arc<Database>` handle pooling (enabled automatically in `gametrans mcp`
/// so concurrent/rapid JSON-RPC calls share one `redb::Database` handle without OS lock contention).
pub fn enable_process_db_pool(enabled: bool) {
    PROCESS_DB_POOL_ENABLED.store(enabled, Ordering::SeqCst);
    if !enabled {
        clear_process_db_pool();
    }
}

/// Release all pooled `Arc<Database>` handles when an MCP server returns to idle `stdin` wait,
/// allowing sibling MCP processes and CLI commands to access `project.redb` concurrently without OS lock contention.
pub fn clear_process_db_pool() {
    if let Ok(mut guard) = db_pool().lock() {
        guard.clear();
    }
}

// ---- Project DB tables ----
const T_META: TableDefinition<&str, &[u8]> = TableDefinition::new("meta");
const EDITORIAL: TableDefinition<&str, &[u8]> = TableDefinition::new("editorial_v1");
const T_BIBLE: TableDefinition<&str, &[u8]> = TableDefinition::new("bible");
const T_SCENES: TableDefinition<&str, &[u8]> = TableDefinition::new("scenes");
const T_GLOSSARY: TableDefinition<&str, &[u8]> = TableDefinition::new("glossary");
const T_VOICES: TableDefinition<&str, &[u8]> = TableDefinition::new("voices");
const T_RELATIONS: TableDefinition<&str, &[u8]> = TableDefinition::new("relations");
const T_GOLD: TableDefinition<&str, &[u8]> = TableDefinition::new("gold_samples");
const T_CALLBACKS: TableDefinition<&str, &[u8]> = TableDefinition::new("callbacks");
const T_STEP1: TableDefinition<&str, &[u8]> = TableDefinition::new("step1_fidelity");
const T_STEP2: TableDefinition<&str, &[u8]> = TableDefinition::new("step2_localization");
const T_LINT: TableDefinition<&str, &[u8]> = TableDefinition::new("lint_reports");
const T_STEP3: TableDefinition<&str, &[u8]> = TableDefinition::new("step3_audit");
const T_STEP4: TableDefinition<&str, &[u8]> = TableDefinition::new("step4_tiebreak");
const T_GRAPHICS: TableDefinition<&str, &[u8]> = TableDefinition::new("graphic_assets");
const T_TEXTURES: TableDefinition<&str, &[u8]> = TableDefinition::new("textures");
const T_TEX_LAYOUTS: TableDefinition<&str, &[u8]> = TableDefinition::new("texture_layouts");
const T_TEX_JOBS: TableDefinition<&str, &[u8]> = TableDefinition::new("texture_jobs");
const T_ATLAS_JOBS: TableDefinition<&str, &[u8]> = TableDefinition::new("atlas_jobs");
const T_NB3_CACHE: TableDefinition<&str, &[u8]> = TableDefinition::new("nb3_cache");
const T_CRUTCHES: TableDefinition<&str, &[u8]> = TableDefinition::new("crutch_hits");
const T_BACKUPS: TableDefinition<&str, &[u8]> = TableDefinition::new("backup_receipts");

// ---- Series DB tables ----
const S_META: TableDefinition<&str, &[u8]> = TableDefinition::new("series_meta");
const S_BIBLE: TableDefinition<&str, &[u8]> = TableDefinition::new("series_bible");
const S_GLOSSARY: TableDefinition<&str, &[u8]> = TableDefinition::new("series_glossary");
const S_VOICES: TableDefinition<&str, &[u8]> = TableDefinition::new("series_voices");
const S_RELATIONS: TableDefinition<&str, &[u8]> = TableDefinition::new("series_relations");
const S_CALLBACKS: TableDefinition<&str, &[u8]> = TableDefinition::new("series_callbacks");
const S_BACKUPS: TableDefinition<&str, &[u8]> = TableDefinition::new("series_backups");

fn enc<T: Serialize>(value: &T) -> CoreResult<Vec<u8>> {
    Ok(postcard::to_allocvec(value)?)
}

fn dec<T: DeserializeOwned>(bytes: &[u8]) -> CoreResult<T> {
    Ok(postcard::from_bytes(bytes)?)
}

fn lang_key(scene_id: &str, lang: TargetLang) -> String {
    format!("{scene_id}|{}", lang.as_str())
}

fn crutch_key(log: &CrutchHitLog) -> String {
    format!("{:08}|{}|{}", log.scene_order, log.scene_id, log.target_lang.as_str())
}

fn relation_key(edge: &RelationEdge) -> String {
    format!("{}|{}|{}", edge.from_speaker, edge.to_speaker, edge.arc_id)
}

fn read_one<T: DeserializeOwned>(
    db: &Database,
    table_def: TableDefinition<&str, &[u8]>,
    key: &str,
) -> CoreResult<Option<T>> {
    let rtx = db.begin_read()?;
    let table = rtx.open_table(table_def)?;
    match table.get(key)? {
        Some(v) => Ok(Some(dec(v.value())?)),
        None => Ok(None),
    }
}

fn read_all<T: DeserializeOwned>(
    db: &Database,
    table_def: TableDefinition<&str, &[u8]>,
) -> CoreResult<Vec<T>> {
    let rtx = db.begin_read()?;
    let table = rtx.open_table(table_def)?;
    let mut out = Vec::new();
    for item in table.iter()? {
        let (_, v) = item?;
        out.push(dec(v.value())?);
    }
    Ok(out)
}

fn open_redb_with_retry(path: &Path) -> CoreResult<Database> {
    let mut wait_ms = 20u64;
    for attempt in 1..=10 {
        match Database::create(path) {
            Ok(db) => return Ok(db),
            Err(redb::DatabaseError::DatabaseAlreadyOpen) if attempt < 10 => {
                std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                wait_ms = (wait_ms * 2).min(200);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Database::create(path)?)
}

#[derive(serde::Deserialize)]
struct LegacyBibleData {
    tone_overview: String,
    era_setting: String,
    core_themes: Vec<String>,
    leitmotifs: Vec<String>,
    arc_tones: BTreeMap<String, String>,
    prose_guidelines: String,
    style_anchors: Vec<String>,
    forbidden_anachronisms_en: Vec<String>,
    forbidden_anachronisms_pt: Vec<String>,
    custom_slop_blacklist_en: Vec<String>,
    custom_slop_blacklist_pt: Vec<String>,
    en_contractions_policy: String,
    cjk_honorifics_policy: String,
    technical_rules: String,
}

#[derive(serde::Deserialize)]
struct LegacyVoiceProfile {
    speaker_id: String,
    display_name_en: String,
    display_name_pt: String,
    formality: String,
    vocabulary: String,
    cadence: String,
    verbal_tics: Vec<String>,
    pronouns_cjk: String,
    uses_en_contractions: Option<bool>,
    signature_lines_en: Vec<String>,
    signature_lines_pt: Vec<String>,
    notes: String,
    locked_by_user: bool,
    scope: KnowledgeScope,
}

#[derive(serde::Deserialize)]
struct LegacyRelationEdge {
    from_speaker: String,
    to_speaker: String,
    arc_id: String,
    tone: String,
    address_en: String,
    address_pt: String,
    notes: String,
}

fn dec_bible_compat(bytes: &[u8]) -> CoreResult<BibleData> {
    if let Ok(b) = dec::<BibleData>(bytes) {
        return Ok(b);
    }
    let old: LegacyBibleData = dec(bytes)?;
    Ok(BibleData {
        tone_overview: old.tone_overview,
        era_setting: old.era_setting,
        core_themes: old.core_themes,
        leitmotifs: old.leitmotifs,
        arc_tones: old.arc_tones,
        prose_guidelines: old.prose_guidelines,
        style_anchors: old.style_anchors,
        forbidden_anachronisms_en: old.forbidden_anachronisms_en,
        forbidden_anachronisms_pt: old.forbidden_anachronisms_pt,
        custom_slop_blacklist_en: old.custom_slop_blacklist_en,
        custom_slop_blacklist_pt: old.custom_slop_blacklist_pt,
        en_contractions_policy: old.en_contractions_policy,
        pt_register_policy: String::new(),
        cjk_honorifics_policy: old.cjk_honorifics_policy,
        technical_rules: old.technical_rules,
    })
}

fn dec_voice_compat(bytes: &[u8]) -> CoreResult<VoiceProfile> {
    if let Ok(v) = dec::<VoiceProfile>(bytes) {
        return Ok(v);
    }
    let old: LegacyVoiceProfile = dec(bytes)?;
    Ok(VoiceProfile {
        speaker_id: old.speaker_id,
        display_name_en: old.display_name_en,
        display_name_pt: old.display_name_pt,
        formality: old.formality,
        vocabulary: old.vocabulary,
        cadence: old.cadence,
        verbal_tics: old.verbal_tics,
        pronouns_cjk: old.pronouns_cjk,
        uses_en_contractions: old.uses_en_contractions,
        signature_lines_en: old.signature_lines_en,
        signature_lines_pt: old.signature_lines_pt,
        notes: old.notes,
        locked_by_user: old.locked_by_user,
        scope: old.scope,
        grammatical_gender: None,
        uses_pt_oral_reductions: None,
    })
}

fn dec_relation_compat(bytes: &[u8]) -> CoreResult<RelationEdge> {
    if let Ok(r) = dec::<RelationEdge>(bytes) {
        return Ok(r);
    }
    let old: LegacyRelationEdge = dec(bytes)?;
    Ok(RelationEdge {
        from_speaker: old.from_speaker,
        to_speaker: old.to_speaker,
        arc_id: old.arc_id,
        tone: old.tone,
        address_en: old.address_en,
        address_pt: old.address_pt,
        notes: old.notes,
        pt_address_pronoun: None,
    })
}

fn read_one_with<T>(
    db: &Database,
    table_def: TableDefinition<&str, &[u8]>,
    key: &str,
    decode: fn(&[u8]) -> CoreResult<T>,
) -> CoreResult<Option<T>> {
    let rtx = db.begin_read()?;
    let table = rtx.open_table(table_def)?;
    match table.get(key)? {
        Some(v) => Ok(Some(decode(v.value())?)),
        None => Ok(None),
    }
}

fn read_all_with<T>(
    db: &Database,
    table_def: TableDefinition<&str, &[u8]>,
    decode: fn(&[u8]) -> CoreResult<T>,
) -> CoreResult<Vec<T>> {
    let rtx = db.begin_read()?;
    let table = rtx.open_table(table_def)?;
    let mut out = Vec::new();
    for item in table.iter()? {
        let (_, v) = item?;
        out.push(decode(v.value())?);
    }
    Ok(out)
}

fn lease_storage_key(task_key: &str) -> String {
    format!("lease/{task_key}")
}

#[derive(serde::Deserialize)]
struct LegacyTextureRecord {
    id: String,
    source_path: String,
    extracted_png: String,
    format: TextureFormat,
    width: u32,
    height: u32,
    bpp: u8,
    has_alpha: bool,
    ps2_alpha: bool,
    clut_index: u16,
    container_path: Option<String>,
    container_offset: Option<u64>,
    container_len: Option<u64>,
    blake3: String,
    silhouette_hash: String,
    layout_key: String,
    tile_group_id: Option<String>,
    is_169_candidate: bool,
    ocr_has_text: Option<bool>,
    ocr_stage: OcrStage,
    ocr_confidence: f32,
    ocr_boxes: Vec<TextBBox>,
    ocr_full_text: String,
    scene_id: Option<String>,
}

#[derive(serde::Deserialize)]
struct LegacyTileSlice {
    texture_id: String,
    file_path: String,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

#[derive(serde::Deserialize)]
struct LegacyTileAssemblySpec {
    group_id: String,
    width: u32,
    height: u32,
    assembled_orig_path: String,
    assembled_trans_path: Option<String>,
    slices: Vec<LegacyTileSlice>,
}

#[derive(serde::Deserialize)]
struct LegacyUvQaMetrics {
    uv_iou: f32,
    bbox_shift_pct: f32,
    atst_noise_pixels: usize,
    chroma_residue_pixels: usize,
    status: String,
    uv_diff_path: Option<String>,
    center_mad_169: Option<f32>,
}

fn upgrade_qa_map(m: BTreeMap<TargetLang, LegacyUvQaMetrics>) -> BTreeMap<TargetLang, UvQaMetrics> {
    m.into_iter()
        .map(|(k, q)| {
            (
                k,
                UvQaMetrics {
                    uv_iou: q.uv_iou,
                    bbox_shift_pct: q.bbox_shift_pct,
                    atst_noise_pixels: q.atst_noise_pixels,
                    chroma_residue_pixels: q.chroma_residue_pixels,
                    status: q.status,
                    uv_diff_path: q.uv_diff_path,
                    center_mad_169: q.center_mad_169,
                    ..Default::default()
                },
            )
        })
        .collect()
}

#[derive(serde::Deserialize)]
struct LegacyTileSliceV2 {
    texture_id: String,
    file_path: String,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    src_x: u32,
    src_y: u32,
    src_w: u32,
    src_h: u32,
    flip_x: bool,
    flip_y: bool,
}

#[derive(serde::Deserialize)]
struct LegacyTileAssemblySpecV2 {
    group_id: String,
    width: u32,
    height: u32,
    assembled_orig_path: String,
    assembled_trans_path: Option<String>,
    slices: Vec<LegacyTileSliceV2>,
}

fn upgrade_ts_v2(ts: LegacyTileAssemblySpecV2) -> TileAssemblySpec {
    TileAssemblySpec {
        group_id: ts.group_id,
        width: ts.width,
        height: ts.height,
        assembled_orig_path: ts.assembled_orig_path,
        assembled_trans_path: ts.assembled_trans_path,
        slices: ts
            .slices
            .into_iter()
            .map(|s| TileSlice {
                texture_id: s.texture_id,
                file_path: s.file_path,
                x: s.x,
                y: s.y,
                w: s.w,
                h: s.h,
                src_x: s.src_x,
                src_y: s.src_y,
                src_w: s.src_w,
                src_h: s.src_h,
                flip_x: s.flip_x,
                flip_y: s.flip_y,
                ..Default::default()
            })
            .collect(),
    }
}

#[derive(serde::Deserialize)]
struct LegacyTextureLayoutV2 {
    id: u32,
    key: String,
    description: String,
    rep_texture_id: String,
    arquivo_rep: String,
    variantes: Vec<String>,
    width: u32,
    height: u32,
    has_alpha: bool,
    ps2_alpha: bool,
    font_used: String,
    tile_assembly: Option<LegacyTileAssemblySpecV2>,
    extra_tile_assemblies: Vec<LegacyTileAssemblySpecV2>,
    classification_locked: bool,
    source_text: String,
    translated_en: Option<String>,
    translated_pt_br: Option<String>,
    translated_path: Option<String>,
    translated_paths: BTreeMap<TargetLang, String>,
    recreation_tier: RecreationTier,
    review_status: LayoutReviewStatus,
    review_status_by_lang: BTreeMap<TargetLang, LayoutReviewStatus>,
    round: u32,
    round_by_lang: BTreeMap<TargetLang, u32>,
    previous_feedback: Option<String>,
    previous_feedback_by_lang: BTreeMap<TargetLang, String>,
    latest_feedback: Option<String>,
    propagated_variants: Vec<String>,
    propagated_variants_by_lang: BTreeMap<TargetLang, Vec<String>>,
    texture_type: TextureTypeId,
    upscale_engine: UpscaleEngine,
    is_169_outpaint: bool,
    anchor_x: u32,
    wide_w: u32,
    uv_qa_by_lang: BTreeMap<TargetLang, LegacyUvQaMetrics>,
}

#[derive(serde::Deserialize)]
struct LegacyAtlasCell {
    layout_key: String,
    rep_texture_id: String,
    cell_x: u32,
    cell_y: u32,
    cell_w: u32,
    cell_h: u32,
    orig_w: u32,
    orig_h: u32,
    target_w: u32,
    target_h: u32,
    is_widescreen: bool,
    anchor_x: u32,
    wide_w: u32,
}

#[derive(serde::Deserialize)]
struct LegacyAtlasJob {
    atlas_id: String,
    wave_index: u32,
    target_lang: TargetLang,
    texture_type: TextureTypeId,
    engine: UpscaleEngine,
    scale: u32,
    grid_cols: u32,
    grid_rows: u32,
    canvas_w: u32,
    canvas_h: u32,
    chroma_mode: ChromaMode,
    chroma_rgb: [u8; 3],
    gutter_px: u32,
    input_png: String,
    expected_raw_output: String,
    prompt: String,
    cache_key: String,
    cached_hit: bool,
    status: String,
    cells: Vec<LegacyAtlasCell>,
    updated_at: chrono::DateTime<Utc>,
}

#[derive(serde::Deserialize)]
struct LegacyTextureLayout {
    id: u32,
    key: String,
    description: String,
    rep_texture_id: String,
    arquivo_rep: String,
    variantes: Vec<String>,
    width: u32,
    height: u32,
    has_alpha: bool,
    ps2_alpha: bool,
    font_used: String,
    tile_assembly: Option<LegacyTileAssemblySpec>,
    source_text: String,
    translated_en: Option<String>,
    translated_pt_br: Option<String>,
    translated_path: Option<String>,
    translated_paths: BTreeMap<TargetLang, String>,
    recreation_tier: RecreationTier,
    review_status: LayoutReviewStatus,
    review_status_by_lang: BTreeMap<TargetLang, LayoutReviewStatus>,
    round: u32,
    round_by_lang: BTreeMap<TargetLang, u32>,
    previous_feedback: Option<String>,
    previous_feedback_by_lang: BTreeMap<TargetLang, String>,
    latest_feedback: Option<String>,
    propagated_variants: Vec<String>,
    propagated_variants_by_lang: BTreeMap<TargetLang, Vec<String>>,
    texture_type: TextureTypeId,
    upscale_engine: UpscaleEngine,
    is_169_outpaint: bool,
    anchor_x: u32,
    wide_w: u32,
    uv_qa_by_lang: BTreeMap<TargetLang, LegacyUvQaMetrics>,
}

fn dec_texture_compat(bytes: &[u8]) -> CoreResult<TextureRecord> {
    if let Ok(rec) = dec::<TextureRecord>(bytes) {
        return Ok(rec);
    }
    let old: LegacyTextureRecord = dec(bytes)?;
    Ok(TextureRecord {
        id: old.id,
        source_path: old.source_path,
        extracted_png: old.extracted_png,
        format: old.format,
        width: old.width,
        height: old.height,
        bpp: old.bpp,
        has_alpha: old.has_alpha,
        ps2_alpha: old.ps2_alpha,
        clut_index: old.clut_index,
        vram_x: None,
        vram_y: None,
        container_group: None,
        container_path: old.container_path,
        container_offset: old.container_offset,
        container_len: old.container_len,
        blake3: old.blake3,
        silhouette_hash: old.silhouette_hash,
        layout_key: old.layout_key,
        tile_group_id: old.tile_group_id,
        is_169_candidate: old.is_169_candidate,
        ocr_has_text: old.ocr_has_text,
        ocr_stage: old.ocr_stage,
        ocr_confidence: old.ocr_confidence,
        ocr_boxes: old.ocr_boxes,
        ocr_full_text: old.ocr_full_text,
        scene_id: old.scene_id,
    })
}

fn dec_layout_compat(bytes: &[u8]) -> CoreResult<TextureLayout> {
    if let Ok(lyt) = dec::<TextureLayout>(bytes) {
        return Ok(lyt);
    }
    if let Ok(v2) = dec::<LegacyTextureLayoutV2>(bytes) {
        return Ok(TextureLayout {
            id: v2.id,
            key: v2.key,
            description: v2.description,
            rep_texture_id: v2.rep_texture_id,
            arquivo_rep: v2.arquivo_rep,
            variantes: v2.variantes,
            width: v2.width,
            height: v2.height,
            has_alpha: v2.has_alpha,
            ps2_alpha: v2.ps2_alpha,
            font_used: v2.font_used,
            tile_assembly: v2.tile_assembly.map(upgrade_ts_v2),
            extra_tile_assemblies: v2.extra_tile_assemblies.into_iter().map(upgrade_ts_v2).collect(),
            classification_locked: v2.classification_locked,
            source_text: v2.source_text,
            translated_en: v2.translated_en,
            translated_pt_br: v2.translated_pt_br,
            translated_path: v2.translated_path,
            translated_paths: v2.translated_paths,
            recreation_tier: v2.recreation_tier,
            review_status: v2.review_status,
            review_status_by_lang: v2.review_status_by_lang,
            round: v2.round,
            round_by_lang: v2.round_by_lang,
            previous_feedback: v2.previous_feedback,
            previous_feedback_by_lang: v2.previous_feedback_by_lang,
            latest_feedback: v2.latest_feedback,
            propagated_variants: v2.propagated_variants,
            propagated_variants_by_lang: v2.propagated_variants_by_lang,
            texture_type: v2.texture_type,
            upscale_engine: v2.upscale_engine,
            is_169_outpaint: v2.is_169_outpaint,
            anchor_x: v2.anchor_x,
            wide_w: v2.wide_w,
            uv_qa_by_lang: upgrade_qa_map(v2.uv_qa_by_lang),
            series_id: None,
            display_aspect: None,
        });
    }
    let old: LegacyTextureLayout = dec(bytes)?;
    Ok(TextureLayout {
        id: old.id,
        key: old.key,
        description: old.description,
        rep_texture_id: old.rep_texture_id,
        arquivo_rep: old.arquivo_rep,
        variantes: old.variantes,
        width: old.width,
        height: old.height,
        has_alpha: old.has_alpha,
        ps2_alpha: old.ps2_alpha,
        font_used: old.font_used,
        tile_assembly: old.tile_assembly.map(|ts| TileAssemblySpec {
            group_id: ts.group_id,
            width: ts.width,
            height: ts.height,
            assembled_orig_path: ts.assembled_orig_path,
            assembled_trans_path: ts.assembled_trans_path,
            slices: ts
                .slices
                .into_iter()
                .map(|s| TileSlice {
                    texture_id: s.texture_id,
                    file_path: s.file_path,
                    x: s.x,
                    y: s.y,
                    w: s.w,
                    h: s.h,
                    ..Default::default()
                })
                .collect(),
        }),
        extra_tile_assemblies: Vec::new(),
        classification_locked: false,
        source_text: old.source_text,
        translated_en: old.translated_en,
        translated_pt_br: old.translated_pt_br,
        translated_path: old.translated_path,
        translated_paths: old.translated_paths,
        recreation_tier: old.recreation_tier,
        review_status: old.review_status,
        review_status_by_lang: old.review_status_by_lang,
        round: old.round,
        round_by_lang: old.round_by_lang,
        previous_feedback: old.previous_feedback,
        previous_feedback_by_lang: old.previous_feedback_by_lang,
        latest_feedback: old.latest_feedback,
        propagated_variants: old.propagated_variants,
        propagated_variants_by_lang: old.propagated_variants_by_lang,
        texture_type: old.texture_type,
        upscale_engine: old.upscale_engine,
        is_169_outpaint: old.is_169_outpaint,
        anchor_x: old.anchor_x,
        wide_w: old.wide_w,
        uv_qa_by_lang: upgrade_qa_map(old.uv_qa_by_lang),
        series_id: None,
        display_aspect: None,
    })
}

fn dec_atlas_job_compat(bytes: &[u8]) -> CoreResult<AtlasJob> {
    if let Ok(job) = dec::<AtlasJob>(bytes) {
        return Ok(job);
    }
    let old: LegacyAtlasJob = dec(bytes)?;
    Ok(AtlasJob {
        atlas_id: old.atlas_id,
        wave_index: old.wave_index,
        target_lang: old.target_lang,
        texture_type: old.texture_type,
        engine: old.engine,
        scale: old.scale,
        grid_cols: old.grid_cols,
        grid_rows: old.grid_rows,
        canvas_w: old.canvas_w,
        canvas_h: old.canvas_h,
        chroma_mode: old.chroma_mode,
        chroma_rgb: old.chroma_rgb,
        gutter_px: old.gutter_px,
        input_png: old.input_png,
        expected_raw_output: old.expected_raw_output,
        prompt: old.prompt,
        cache_key: old.cache_key,
        cached_hit: old.cached_hit,
        status: old.status,
        cells: old
            .cells
            .into_iter()
            .map(|c| AtlasCell {
                layout_key: c.layout_key,
                rep_texture_id: c.rep_texture_id,
                cell_x: c.cell_x,
                cell_y: c.cell_y,
                cell_w: c.cell_w,
                cell_h: c.cell_h,
                orig_w: c.orig_w,
                orig_h: c.orig_h,
                target_w: c.target_w,
                target_h: c.target_h,
                is_widescreen: c.is_widescreen,
                anchor_x: c.anchor_x,
                wide_w: c.wide_w,
                is_anchor: false,
                macro_region: None,
                active_trim: None,
            })
            .collect(),
        updated_at: old.updated_at,
        anchor_png: None,
        series_id: None,
        aspect_ratio: None,
        image_size: None,
        mask_mode: None,
        color_lock: ColorLockMode::Auto,
    })
}

/// Shared franchise/universe knowledge store (`series.redb`).
pub struct SeriesDb {
    path: PathBuf,
    db: Database,
}

impl SeriesDb {
    pub fn open(path: impl AsRef<Path>) -> CoreResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::Storage(format!("mkdir {}: {e}", parent.display())))?;
        }
        let db = open_redb_with_retry(&path)?;
        let this = Self { path, db };
        this.ensure_tables()?;
        Ok(this)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn ensure_tables(&self) -> CoreResult<()> {
        let wtx = self.db.begin_write()?;
        {
            let _ = wtx.open_table(S_META)?;
            let _ = wtx.open_table(S_BIBLE)?;
            let _ = wtx.open_table(S_GLOSSARY)?;
            let _ = wtx.open_table(S_VOICES)?;
            let _ = wtx.open_table(S_RELATIONS)?;
            let _ = wtx.open_table(S_CALLBACKS)?;
            let _ = wtx.open_table(S_BACKUPS)?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn init_meta(&self, meta: &SeriesMeta) -> CoreResult<()> {
        let bytes = enc(meta)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_META)?;
            t.insert("meta", bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn get_meta(&self) -> CoreResult<Option<SeriesMeta>> {
        read_one(&self.db, S_META, "meta")
    }

    pub fn register_game(&self, game_slug: &str) -> CoreResult<()> {
        let Some(mut meta) = self.get_meta()? else {
            return Err(CoreError::NotInitialized);
        };
        if !meta.games.iter().any(|g| g == game_slug) {
            meta.games.push(game_slug.to_string());
            meta.updated_at = Utc::now();
            self.init_meta(&meta)?;
        }
        Ok(())
    }

    pub fn save_bible(&self, bible: &BibleData) -> CoreResult<()> {
        let bytes = enc(bible)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_BIBLE)?;
            t.insert("bible", bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn get_bible(&self) -> CoreResult<BibleData> {
        Ok(read_one_with(&self.db, S_BIBLE, "bible", dec_bible_compat)?.unwrap_or_default())
    }

    pub fn upsert_glossary(&self, entry: GlossaryEntry) -> CoreResult<()> {
        self.write_glossary(entry, false)
    }

    pub fn write_glossary(&self, mut entry: GlossaryEntry, allow_override_locked: bool) -> CoreResult<()> {
        if !allow_override_locked
            && let Some(old) = read_one::<GlossaryEntry>(&self.db, S_GLOSSARY, &entry.source)?
            && old.locked_by_user
        {
            if old.en != entry.en || old.pt_br != entry.pt_br {
                return Err(CoreError::LockedConflict(format!("series term '{}' is locked", entry.source)));
            }
            entry.locked_by_user = true;
        }
        entry.scope = KnowledgeScope::Series;
        let bytes = enc(&entry)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_GLOSSARY)?;
            t.insert(entry.source.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_glossary(&self) -> CoreResult<Vec<GlossaryEntry>> {
        read_all(&self.db, S_GLOSSARY)
    }

    pub fn upsert_voice(&self, voice: VoiceProfile) -> CoreResult<()> {
        self.write_voice(voice, false)
    }

    pub fn write_voice(&self, mut voice: VoiceProfile, allow_override_locked: bool) -> CoreResult<()> {
        voice.scope = KnowledgeScope::Series;
        if !allow_override_locked
            && let Some(old) = read_one_with(&self.db, S_VOICES, &voice.speaker_id, dec_voice_compat)?
            && old.locked_by_user && old != voice
        {
            return Err(CoreError::LockedConflict(format!("series voice '{}' is locked", voice.speaker_id)));
        }
        let bytes = enc(&voice)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_VOICES)?;
            t.insert(voice.speaker_id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_voices(&self) -> CoreResult<Vec<VoiceProfile>> {
        read_all_with(&self.db, S_VOICES, dec_voice_compat)
    }

    pub fn upsert_relation(&self, edge: RelationEdge) -> CoreResult<()> {
        let key = relation_key(&edge);
        let bytes = enc(&edge)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_RELATIONS)?;
            t.insert(key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_relations(&self) -> CoreResult<Vec<RelationEdge>> {
        read_all_with(&self.db, S_RELATIONS, dec_relation_compat)
    }

    pub fn upsert_callback(&self, mut cb: CallbackEntry) -> CoreResult<()> {
        cb.scope = KnowledgeScope::Series;
        let bytes = enc(&cb)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_CALLBACKS)?;
            t.insert(cb.id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_callbacks(&self) -> CoreResult<Vec<CallbackEntry>> {
        read_all(&self.db, S_CALLBACKS)
    }

    pub fn record_backup(&self, receipt: &BackupReceipt) -> CoreResult<()> {
        let key = format!("{}|{}", receipt.created_at.timestamp_millis(), receipt.id);
        let bytes = enc(receipt)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(S_BACKUPS)?;
            t.insert(key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }
}

/// Game-level pure-Rust ACID database (`project.redb`).
pub struct ProjectDb {
    path: PathBuf,
    db: Arc<Database>,
}

impl ProjectDb {
    pub fn open(path: impl AsRef<Path>) -> CoreResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::Storage(format!("mkdir {}: {e}", parent.display())))?;
        }
        if PROCESS_DB_POOL_ENABLED.load(Ordering::SeqCst) {
            if path.exists() {
                let key = pool_key(&path);
                if let Ok(guard) = db_pool().lock()
                    && let Some(existing) = guard.get(&key)
                {
                    return Ok(Self {
                        path,
                        db: Arc::clone(existing),
                    });
                }
            }
            let db = Arc::new(open_redb_with_retry(&path)?);
            let this = Self {
                path: path.clone(),
                db: Arc::clone(&db),
            };
            this.ensure_tables()?;
            let key = pool_key(&path);
            if let Ok(mut guard) = db_pool().lock() {
                guard.insert(key, db);
            }
            return Ok(this);
        }
        let db = Arc::new(open_redb_with_retry(&path)?);
        let this = Self { path, db };
        this.ensure_tables()?;
        Ok(this)
    }

    /// Evict this database path from the process-wide MCP pool so dropping `Self` releases OS file locks
    /// immediately (required on Windows right before zipping `project.redb` for Prisma backup).
    pub fn evict_from_pool(&self) {
        if let Ok(mut guard) = db_pool().lock() {
            guard.remove(&self.path);
            guard.remove(&pool_key(&self.path));
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn ensure_tables(&self) -> CoreResult<()> {
        let wtx = self.db.begin_write()?;
        {
            let _ = wtx.open_table(T_META)?;
            let _ = wtx.open_table(EDITORIAL)?;
            let _ = wtx.open_table(T_BIBLE)?;
            let _ = wtx.open_table(T_SCENES)?;
            let _ = wtx.open_table(T_GLOSSARY)?;
            let _ = wtx.open_table(T_VOICES)?;
            let _ = wtx.open_table(T_RELATIONS)?;
            let _ = wtx.open_table(T_GOLD)?;
            let _ = wtx.open_table(T_CALLBACKS)?;
            let _ = wtx.open_table(T_STEP1)?;
            let _ = wtx.open_table(T_STEP2)?;
            let _ = wtx.open_table(T_LINT)?;
            let _ = wtx.open_table(T_STEP3)?;
            let _ = wtx.open_table(T_STEP4)?;
            let _ = wtx.open_table(T_GRAPHICS)?;
            let _ = wtx.open_table(T_TEXTURES)?;
            let _ = wtx.open_table(T_TEX_LAYOUTS)?;
            let _ = wtx.open_table(T_TEX_JOBS)?;
            let _ = wtx.open_table(T_ATLAS_JOBS)?;
            let _ = wtx.open_table(T_NB3_CACHE)?;
            let _ = wtx.open_table(T_CRUTCHES)?;
            let _ = wtx.open_table(T_BACKUPS)?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn editorial<T: DeserializeOwned>(&self, key: &str) -> CoreResult<Option<T>> {
        read_one(&self.db, EDITORIAL, key)
    }

    pub fn save_editorial<T: Serialize>(&self, key: &str, data: &T) -> CoreResult<()> {
        let tx = self.db.begin_write()?;
        tx.open_table(EDITORIAL)?.insert(key, enc(data)?.as_slice())?;
        tx.commit()?;
        Ok(())
    }

    pub fn reopen_editorial(&self, ids: &[String]) -> CoreResult<()> {
        self.reopen_editorial_selective(ids, &[])
    }

    /// Selectively reopen full scenes (Step 1 + all languages) and/or specific `(scene_id, lang)` pairs
    /// without discarding Step 1 or unaffected sibling languages.
    pub fn reopen_editorial_selective(
        &self,
        full_scene_ids: &[String],
        lang_only: &[(String, TargetLang)],
    ) -> CoreResult<()> {
        let langs = self.get_meta()?.target_langs;
        let full_set: std::collections::BTreeSet<&str> =
            full_scene_ids.iter().map(String::as_str).collect();
        let tx = self.db.begin_write()?;
        for id in full_scene_ids {
            let mut scene = self.get_scene(id)?;
            let archive = format!(
                "history/{}/{}",
                id,
                Utc::now().timestamp_nanos_opt().unwrap_or_default()
            );
            if let Some(step1) = self.get_step1(id)? {
                tx.open_table(EDITORIAL)?
                    .insert(archive.as_str(), enc(&step1)?.as_slice())?;
            }
            tx.open_table(T_STEP1)?.remove(id.as_str())?;
            let _ = tx
                .open_table(EDITORIAL)?
                .remove(lease_storage_key(&format!("{id}|step1")).as_str());
            for lang in &langs {
                scene.state_by_lang.insert(*lang, SceneState::Pending);
                let key = lang_key(id, *lang);
                if let Some(draft) = self.get_step2(id, *lang)? {
                    let history = (
                        &draft,
                        self.get_lint(id, *lang)?,
                        self.get_step3(id, *lang)?,
                        self.get_step4(id, *lang)?,
                    );
                    tx.open_table(EDITORIAL)?.insert(
                        format!("{archive}/{}", lang.as_str()).as_str(),
                        enc(&history)?.as_slice(),
                    )?;
                    tx.open_table(EDITORIAL)?
                        .insert(format!("previous/{key}").as_str(), enc(&draft)?.as_slice())?;
                }
                for table in [T_STEP2, T_LINT, T_STEP3, T_STEP4] {
                    tx.open_table(table)?.remove(key.as_str())?;
                }
                for step_lbl in ["step2", "blind", "step3", "step4"] {
                    let _ = tx.open_table(EDITORIAL)?.remove(
                        lease_storage_key(&format!("{id}|{step_lbl}|{}", lang.as_str())).as_str(),
                    );
                }
            }
            tx.open_table(T_SCENES)?
                .insert(id.as_str(), enc(&scene)?.as_slice())?;
        }

        // Group language-only reopens by scene_id so multiple updates to one scene coalesce cleanly.
        let mut by_scene: BTreeMap<&str, Vec<TargetLang>> = BTreeMap::new();
        for (id, lang) in lang_only {
            if full_set.contains(id.as_str()) {
                continue;
            }
            let list = by_scene.entry(id.as_str()).or_default();
            if !list.contains(lang) {
                list.push(*lang);
            }
        }
        for (id, target_langs) in by_scene {
            let mut scene = self.get_scene(id)?;
            let has_s1 = self.get_step1(id)?.is_some();
            let reset_state = if has_s1 {
                SceneState::Step1Done
            } else {
                SceneState::Pending
            };
            let archive = format!(
                "history/{}/{}",
                id,
                Utc::now().timestamp_nanos_opt().unwrap_or_default()
            );
            for lang in target_langs {
                scene.state_by_lang.insert(lang, reset_state);
                let key = lang_key(id, lang);
                if let Some(draft) = self.get_step2(id, lang)? {
                    let history = (
                        &draft,
                        self.get_lint(id, lang)?,
                        self.get_step3(id, lang)?,
                        self.get_step4(id, lang)?,
                    );
                    tx.open_table(EDITORIAL)?.insert(
                        format!("{archive}/{}", lang.as_str()).as_str(),
                        enc(&history)?.as_slice(),
                    )?;
                    tx.open_table(EDITORIAL)?
                        .insert(format!("previous/{key}").as_str(), enc(&draft)?.as_slice())?;
                }
                for table in [T_STEP2, T_LINT, T_STEP3, T_STEP4] {
                    tx.open_table(table)?.remove(key.as_str())?;
                }
                for step_lbl in ["step2", "blind", "step3", "step4"] {
                    let _ = tx.open_table(EDITORIAL)?.remove(
                        lease_storage_key(&format!("{id}|{step_lbl}|{}", lang.as_str())).as_str(),
                    );
                }
            }
            tx.open_table(T_SCENES)?
                .insert(id, enc(&scene)?.as_slice())?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Atomically claim a time-bounded lease on a scene step for multi-agent parallel execution.
    pub fn try_claim_lease(
        &self,
        task_key: &str,
        scene_id: &str,
        step: &str,
        target_lang: Option<TargetLang>,
        agent_id: &str,
        ttl_secs: u64,
    ) -> CoreResult<Option<SceneLease>> {
        let now_ms = Utc::now().timestamp_millis();
        let expires_at_ms = now_ms + (ttl_secs.max(1) as i64) * 1000;
        let skey = lease_storage_key(task_key);
        let wtx = self.db.begin_write()?;
        let existing: Option<SceneLease> = {
            let t = wtx.open_table(EDITORIAL)?;
            match t.get(skey.as_str())? {
                Some(g) => dec(g.value()).ok(),
                None => None,
            }
        };
        if let Some(ref cur) = existing
            && cur.expires_at_ms > now_ms
            && cur.agent_id != agent_id
        {
            return Ok(None);
        }
        let lease = SceneLease {
            task_key: task_key.to_string(),
            scene_id: scene_id.to_string(),
            step: step.to_string(),
            target_lang,
            agent_id: agent_id.to_string(),
            expires_at_ms,
        };
        {
            let mut t = wtx.open_table(EDITORIAL)?;
            t.insert(skey.as_str(), enc(&lease)?.as_slice())?;
        }
        wtx.commit()?;
        Ok(Some(lease))
    }

    /// Check whether `task_key` is currently leased by a DIFFERENT agent.
    pub fn is_leased_by_other(
        &self,
        task_key: &str,
        requester_agent: Option<&str>,
    ) -> CoreResult<bool> {
        let skey = lease_storage_key(task_key);
        let Some(lease) = self.editorial::<SceneLease>(&skey)? else {
            return Ok(false);
        };
        let now_ms = Utc::now().timestamp_millis();
        if lease.expires_at_ms <= now_ms {
            return Ok(false);
        }
        Ok(requester_agent != Some(lease.agent_id.as_str()))
    }

    /// Release a specific task lease (or all leases for a scene/language).
    pub fn release_scene_leases(
        &self,
        scene_id: &str,
        target_lang: Option<TargetLang>,
    ) -> CoreResult<()> {
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(EDITORIAL)?;
            if let Some(lang) = target_lang {
                for step_lbl in ["step2", "blind", "step3", "step4"] {
                    let k = lease_storage_key(&format!("{scene_id}|{step_lbl}|{}", lang.as_str()));
                    let _ = t.remove(k.as_str());
                }
            } else {
                let _ = t.remove(lease_storage_key(&format!("{scene_id}|step1")).as_str());
                for lang in [TargetLang::En, TargetLang::PtBr] {
                    for step_lbl in ["step2", "blind", "step3", "step4"] {
                        let k =
                            lease_storage_key(&format!("{scene_id}|{step_lbl}|{}", lang.as_str()));
                        let _ = t.remove(k.as_str());
                    }
                }
            }
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn save_meta(&self, meta: &ProjectMeta) -> CoreResult<()> {
        let bytes = enc(meta)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_META)?;
            t.insert("meta", bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn get_meta(&self) -> CoreResult<ProjectMeta> {
        read_one(&self.db, T_META, "meta")?.ok_or(CoreError::NotInitialized)
    }

    pub fn open_linked_series(&self) -> CoreResult<Option<SeriesDb>> {
        let meta = self.get_meta()?;
        match meta.series_db_path {
            Some(ref p) if !p.is_empty() => Ok(Some(SeriesDb::open(p)?)),
            _ => Ok(None),
        }
    }

    // ---- Knowledge (Bible, Glossary, Voices, Relations, Gold Samples, Callbacks) ----

    pub fn save_bible(&self, bible: &BibleData) -> CoreResult<()> {
        let bytes = enc(bible)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_BIBLE)?;
            t.insert("bible", bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn get_bible(&self) -> CoreResult<BibleData> {
        Ok(read_one_with(&self.db, T_BIBLE, "bible", dec_bible_compat)?.unwrap_or_default())
    }

    pub fn upsert_glossary(&self, mut entry: GlossaryEntry, allow_override_locked: bool) -> CoreResult<()> {
        if !allow_override_locked
            && let Some(existing) = read_one::<GlossaryEntry>(&self.db, T_GLOSSARY, &entry.source)?
            && existing.locked_by_user
        {
            if existing.en != entry.en || existing.pt_br != entry.pt_br {
                return Err(CoreError::LockedConflict(format!(
                    "glossary term '{}' is locked by user (EN='{}', PT-BR='{}')",
                    existing.source, existing.en, existing.pt_br
                )));
            }
            entry.locked_by_user = true;
        }
        // Also guard against overriding a series-locked term silently.
        if !allow_override_locked
            && let Some(series) = self.open_linked_series()?
            && let Some(st) = series.list_glossary()?.into_iter().find(|g| g.source == entry.source)
            && st.locked_by_user
            && (st.en != entry.en || st.pt_br != entry.pt_br)
        {
            return Err(CoreError::LockedConflict(format!(
                "glossary term '{}' is locked in shared series (EN='{}', PT-BR='{}')",
                st.source, st.en, st.pt_br
            )));
        }
        let bytes = enc(&entry)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_GLOSSARY)?;
            t.insert(entry.source.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_glossary(&self) -> CoreResult<Vec<GlossaryEntry>> {
        read_all(&self.db, T_GLOSSARY)
    }

    pub fn promote_glossary_to_series(&self, source_term: &str, lock: bool) -> CoreResult<GlossaryEntry> {
        let series = self.open_linked_series()?.ok_or_else(|| {
            CoreError::InvalidArgument("project is not linked to a shared series".into())
        })?;
        let mut entry = read_one::<GlossaryEntry>(&self.db, T_GLOSSARY, source_term)?
            .ok_or_else(|| CoreError::InvalidArgument(format!("term not found: {source_term}")))?;
        entry.scope = KnowledgeScope::Series;
        if lock {
            entry.locked_by_user = true;
        }
        series.upsert_glossary(entry.clone())?;
        Ok(entry)
    }

    pub fn upsert_voice(&self, voice: VoiceProfile, allow_override_locked: bool) -> CoreResult<()> {
        if !allow_override_locked
            && let Some(existing) = read_one_with(&self.db, T_VOICES, &voice.speaker_id, dec_voice_compat)?
            && existing.locked_by_user
            && existing != voice
        {
            return Err(CoreError::LockedConflict(format!(
                "voice '{}' is locked by user",
                existing.speaker_id
            )));
        }
        if !allow_override_locked
            && let Some(series) = self.open_linked_series()?
            && let Some(mut old) = read_one_with(&series.db, S_VOICES, &voice.speaker_id, dec_voice_compat)?
            && old.locked_by_user
        {
            old.scope = voice.scope;
            if old != voice {
                return Err(CoreError::LockedConflict(format!("series voice '{}' is locked", voice.speaker_id)));
            }
        }
        let bytes = enc(&voice)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_VOICES)?;
            t.insert(voice.speaker_id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_voices(&self) -> CoreResult<Vec<VoiceProfile>> {
        read_all_with(&self.db, T_VOICES, dec_voice_compat)
    }

    pub fn promote_voice_to_series(&self, speaker_id: &str, lock: bool) -> CoreResult<VoiceProfile> {
        let series = self.open_linked_series()?.ok_or_else(|| {
            CoreError::InvalidArgument("project is not linked to a shared series".into())
        })?;
        let mut voice = read_one_with(&self.db, T_VOICES, speaker_id, dec_voice_compat)?
            .ok_or_else(|| CoreError::InvalidArgument(format!("voice not found: {speaker_id}")))?;
        voice.scope = KnowledgeScope::Series;
        if lock {
            voice.locked_by_user = true;
        }
        series.upsert_voice(voice.clone())?;
        Ok(voice)
    }

    pub fn upsert_relation(&self, edge: RelationEdge) -> CoreResult<()> {
        let key = relation_key(&edge);
        let bytes = enc(&edge)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_RELATIONS)?;
            t.insert(key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_relations(&self) -> CoreResult<Vec<RelationEdge>> {
        read_all_with(&self.db, T_RELATIONS, dec_relation_compat)
    }

    pub fn upsert_gold_sample(&self, sample: GoldSample) -> CoreResult<()> {
        let bytes = enc(&sample)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_GOLD)?;
            t.insert(sample.id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_gold_samples(&self) -> CoreResult<Vec<GoldSample>> {
        read_all(&self.db, T_GOLD)
    }

    pub fn upsert_callback(&self, cb: CallbackEntry) -> CoreResult<()> {
        let bytes = enc(&cb)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_CALLBACKS)?;
            t.insert(cb.id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_callbacks(&self) -> CoreResult<Vec<CallbackEntry>> {
        read_all(&self.db, T_CALLBACKS)
    }

    /// Merge shared Series knowledge (base) with Game knowledge (extension/specialization).
    /// Locked Series terms are always respected.
    pub fn merged_knowledge(&self) -> CoreResult<MergedKnowledge> {
        let mut merged = MergedKnowledge::default();
        merged.editorial = self.editorial("settings")?.unwrap_or_default();
        let game_bible = self.get_bible()?;

        let mut glossary_map: BTreeMap<String, GlossaryEntry> = BTreeMap::new();
        let mut voices_map: BTreeMap<String, VoiceProfile> = BTreeMap::new();
        let mut rel_map: BTreeMap<String, RelationEdge> = BTreeMap::new();
        let mut cb_map: BTreeMap<String, CallbackEntry> = BTreeMap::new();

        if let Some(series) = self.open_linked_series()? {
            if let Some(sm) = series.get_meta()? {
                merged.series_name = Some(sm.name);
            }
            let sb = series.get_bible()?;
            merged.bible = merge_bibles(&sb, &game_bible);

            for g in series.list_glossary()? {
                glossary_map.insert(g.source.clone(), g);
            }
            for v in series.list_voices()? {
                voices_map.insert(v.speaker_id.clone(), v);
            }
            for r in series.list_relations()? {
                rel_map.insert(relation_key(&r), r);
            }
            for c in series.list_callbacks()? {
                cb_map.insert(c.id.clone(), c);
            }
        } else {
            merged.bible = game_bible;
        }

        for g in self.list_glossary()? {
            match glossary_map.get_mut(&g.source) {
                Some(series_entry) if series_entry.locked_by_user => {
                    for alias in g.aliases {
                        if !series_entry.aliases.contains(&alias) {
                            series_entry.aliases.push(alias);
                        }
                    }
                }
                _ => {
                    glossary_map.insert(g.source.clone(), g);
                }
            }
        }
        for v in self.list_voices()? {
            if !voices_map.get(&v.speaker_id).is_some_and(|series| series.locked_by_user) {
                voices_map.insert(v.speaker_id.clone(), v);
            }
        }
        for r in self.list_relations()? {
            rel_map.insert(relation_key(&r), r);
        }
        for c in self.list_callbacks()? {
            cb_map.insert(c.id.clone(), c);
        }

        merged.glossary = glossary_map.into_values().collect();
        merged.voices = voices_map;
        merged.relations = rel_map.into_values().collect();
        merged.gold_samples = self.list_gold_samples()?;
        merged.callbacks = cb_map.into_values().collect();
        Ok(merged)
    }

    // ---- Scenes & Graphic Assets ----

    pub fn upsert_scenes(&self, scenes: &[Scene]) -> CoreResult<usize> {
        let wtx = self.db.begin_write()?;
        let mut count = 0usize;
        {
            let mut t = wtx.open_table(T_SCENES)?;
            for s in scenes {
                // Preserve existing state_by_lang if source hash is unchanged.
                let mut to_store = s.clone();
                if let Some(existing_bytes) = t.get(s.id.as_str())? {
                    let existing: Scene = dec(existing_bytes.value())?;
                    if existing.source_blake3 == s.source_blake3 {
                        to_store.state_by_lang = existing.state_by_lang;
                        to_store.is_key_scene = existing.is_key_scene || s.is_key_scene;
                        if to_store.arc_id.is_none() {
                            to_store.arc_id = existing.arc_id;
                        }
                    }
                }
                let bytes = enc(&to_store)?;
                t.insert(to_store.id.as_str(), bytes.as_slice())?;
                count += 1;
            }
        }
        wtx.commit()?;
        Ok(count)
    }

    pub fn get_scene(&self, scene_id: &str) -> CoreResult<Scene> {
        read_one(&self.db, T_SCENES, scene_id)?
            .ok_or_else(|| CoreError::SceneNotFound(scene_id.to_string()))
    }

    pub fn list_scenes(&self) -> CoreResult<Vec<Scene>> {
        let mut scenes: Vec<Scene> = read_all(&self.db, T_SCENES)?;
        scenes.sort_by(|a, b| a.order_index.cmp(&b.order_index).then(a.id.cmp(&b.id)));
        Ok(scenes)
    }

    pub fn upsert_graphic_assets(&self, assets: &[GraphicAsset]) -> CoreResult<usize> {
        let wtx = self.db.begin_write()?;
        let mut count = 0usize;
        {
            let mut t = wtx.open_table(T_GRAPHICS)?;
            for a in assets {
                let bytes = enc(a)?;
                t.insert(a.path.as_str(), bytes.as_slice())?;
                count += 1;
            }
        }
        wtx.commit()?;
        Ok(count)
    }

    pub fn list_graphic_assets(&self) -> CoreResult<Vec<GraphicAsset>> {
        read_all(&self.db, T_GRAPHICS)
    }

    // ---- Strict Anti-Shortcut Pipeline State Machine ----

    pub fn get_step1(&self, scene_id: &str) -> CoreResult<Option<Step1Fidelity>> {
        read_one(&self.db, T_STEP1, scene_id)
    }

    pub fn get_step2(&self, scene_id: &str, lang: TargetLang) -> CoreResult<Option<Step2Localization>> {
        read_one(&self.db, T_STEP2, &lang_key(scene_id, lang))
    }

    pub fn get_lint(&self, scene_id: &str, lang: TargetLang) -> CoreResult<Option<LintReport>> {
        read_one(&self.db, T_LINT, &lang_key(scene_id, lang))
    }

    pub fn get_step3(&self, scene_id: &str, lang: TargetLang) -> CoreResult<Option<Step3Audit>> {
        read_one(&self.db, T_STEP3, &lang_key(scene_id, lang))
    }

    pub fn get_step4(&self, scene_id: &str, lang: TargetLang) -> CoreResult<Option<Step4Tiebreak>> {
        read_one(&self.db, T_STEP4, &lang_key(scene_id, lang))
    }

    /// Persist Step 1 (Fidelity & CJK analysis) once for all target languages of the scene.
    pub fn submit_step1(&self, step1: Step1Fidelity) -> CoreResult<Scene> {
        let meta = self.get_meta()?;
        let mut scene = self.get_scene(&step1.scene_id)?;
        if step1.summary.trim().is_empty() || step1.tone_profile.trim().is_empty() {
            return Err(CoreError::GateViolation(
                "Step 1 requires non-empty summary and tone_profile".into(),
            ));
        }

        for lang in &meta.target_langs {
            let entry = scene.state_by_lang.entry(*lang).or_insert(SceneState::Pending);
            if *entry == SceneState::Pending {
                *entry = SceneState::Step1Done;
            }
        }

        let s1_bytes = enc(&step1)?;
        let sc_bytes = enc(&scene)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t1 = wtx.open_table(T_STEP1)?;
            t1.insert(step1.scene_id.as_str(), s1_bytes.as_slice())?;
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
            let _ = wtx
                .open_table(EDITORIAL)?
                .remove(lease_storage_key(&format!("{}|step1", scene.id)).as_str());
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Persist Step 2 (Literary Localization). Hard-blocks if Step 1 is missing.
    pub fn submit_step2(&self, step2: Step2Localization) -> CoreResult<Scene> {
        if self.get_step1(&step2.scene_id)?.is_none() {
            return Err(CoreError::GateViolation(format!(
                "cannot submit Step 2 for '{}' before Step 1 (Fidelity) is persisted",
                step2.scene_id
            )));
        }
        let mut scene = self.get_scene(&step2.scene_id)?;
        // Ensure every line_id in scene is translated (no silent omissions).
        for line in &scene.lines {
            if !step2.lines.contains_key(&line.line_id) {
                return Err(CoreError::GateViolation(format!(
                    "Step 2 for '{}' missing line_id '{}'",
                    step2.scene_id, line.line_id
                )));
            }
        }
        if step2.lines.len() != scene.lines.len() {
            return Err(CoreError::GateViolation(format!(
                "Step 2 for '{}' requires exactly the source line IDs",
                step2.scene_id
            )));
        }

        scene.state_by_lang.insert(step2.target_lang, SceneState::Step2Done);
        let key = lang_key(&step2.scene_id, step2.target_lang);
        let s2_bytes = enc(&step2)?;
        let sc_bytes = enc(&scene)?;
        let audited = match self.get_step3(&step2.scene_id, step2.target_lang)? {
            Some(audit) => self.get_step2(&step2.scene_id, step2.target_lang)?.map(|draft| (draft, audit)),
            None => None,
        };
        let wtx = self.db.begin_write()?;
        // The new draft drops the verdict below, so an audited draft goes to the history first.
        if let Some((draft, audit)) = audited {
            let archive = format!(
                "history/{}/{}/{}",
                step2.scene_id,
                Utc::now().timestamp_nanos_opt().unwrap_or_default(),
                step2.target_lang.as_str()
            );
            let history = (
                &draft,
                self.get_lint(&step2.scene_id, step2.target_lang)?,
                audit,
                self.get_step4(&step2.scene_id, step2.target_lang)?,
            );
            let mut t = wtx.open_table(EDITORIAL)?;
            t.insert(archive.as_str(), enc(&history)?.as_slice())?;
            t.insert(format!("previous/{key}").as_str(), enc(&draft)?.as_slice())?;
        }
        {
            let mut t2 = wtx.open_table(T_STEP2)?;
            t2.insert(key.as_str(), s2_bytes.as_slice())?;
            // A verdict belongs to one draft in one language, even when the new one looks similar.
            wtx.open_table(T_LINT)?.remove(key.as_str())?;
            wtx.open_table(T_STEP3)?.remove(key.as_str())?;
            wtx.open_table(T_STEP4)?.remove(key.as_str())?;
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
            let _ = wtx.open_table(EDITORIAL)?.remove(
                lease_storage_key(&format!("{}|step2|{}", scene.id, step2.target_lang.as_str()))
                    .as_str(),
            );
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Record deterministic 0-token Rust lint result. Hard-blocks if Step 2 is missing.
    pub fn record_lint(&self, report: LintReport) -> CoreResult<Scene> {
        if self.get_step2(&report.scene_id, report.target_lang)?.is_none() {
            return Err(CoreError::GateViolation(format!(
                "cannot record Lint for '{}' ({}) before Step 2 is persisted",
                report.scene_id,
                report.target_lang.as_str()
            )));
        }
        let mut scene = self.get_scene(&report.scene_id)?;
        let current = scene.state_by_lang.get(&report.target_lang).copied();
        let next_state = if !report.passed {
            SceneState::LintFailed
        } else if let Some(st @ (SceneState::Reviewed | SceneState::Audited | SceneState::Step4Conflict)) = current {
            st
        } else if self.get_step3(&report.scene_id, report.target_lang)?
            .is_some_and(|a| !a.approved && !a.has_real_conflict)
        {
            // Running text_lint alone cannot resolve an editorial rejection.
            SceneState::Step1Done
        } else {
            SceneState::LintPassed
        };
        scene.state_by_lang.insert(report.target_lang, next_state);

        let key = lang_key(&report.scene_id, report.target_lang);
        let r_bytes = enc(&report)?;
        let sc_bytes = enc(&scene)?;
        let wtx = self.db.begin_write()?;
        {
            let mut tl = wtx.open_table(T_LINT)?;
            tl.insert(key.as_str(), r_bytes.as_slice())?;
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Persist Step 3 (Auditor). Hard-blocks unless Step 1, Step 2 AND passing Rust Lint exist!
    pub fn submit_step3(&self, audit: Step3Audit) -> CoreResult<Scene> {
        if self.get_step1(&audit.scene_id)?.is_none() {
            return Err(CoreError::GateViolation(format!(
                "cannot submit Step 3 for '{}' without Step 1",
                audit.scene_id
            )));
        }
        if self.get_step2(&audit.scene_id, audit.target_lang)?.is_none() {
            return Err(CoreError::GateViolation(format!(
                "cannot submit Step 3 for '{}' ({}) without Step 2",
                audit.scene_id,
                audit.target_lang.as_str()
            )));
        }
        match self.get_lint(&audit.scene_id, audit.target_lang)? {
            Some(ref lint) if lint.passed => {}
            Some(_) => {
                return Err(CoreError::GateViolation(format!(
                    "cannot submit Step 3 for '{}' ({}): deterministic Rust Lint failed; fix in Step 2 first",
                    audit.scene_id,
                    audit.target_lang.as_str()
                )));
            }
            None => {
                return Err(CoreError::GateViolation(format!(
                    "cannot submit Step 3 for '{}' ({}): deterministic Rust Lint has not been run yet",
                    audit.scene_id,
                    audit.target_lang.as_str()
                )));
            }
        }

        let mut scene = self.get_scene(&audit.scene_id)?;
        if scene.state_by_lang.get(&audit.target_lang) == Some(&SceneState::Step4Conflict) {
            return Err(CoreError::GateViolation(
                "Resolve the outstanding Step 4 conflict before approving this draft.".into(),
            ));
        }
        if scene.state_by_lang.get(&audit.target_lang) == Some(&SceneState::Step1Done) {
            return Err(CoreError::GateViolation(
                "Step 3 rejected this draft. Submit revised Step 2 first.".into(),
            ));
        }
        if audit.approved && (audit.has_real_conflict || audit.issues.iter().any(|i| i.blocks_approval)) {
            return Err(CoreError::GateViolation(
                "Step 3 cannot approve a blocking issue or unresolved conflict".into(),
            ));
        }
        if audit.issues.iter().any(|i| !scene.lines.iter().any(|l| l.line_id == i.line_id))
            || (audit.has_real_conflict && audit.issues.is_empty())
        {
            return Err(CoreError::GateViolation(
                "Step 3 must identify conflicts and cite existing line IDs".into(),
            ));
        }
        let next_state = if audit.has_real_conflict {
            SceneState::Step4Conflict
        } else if audit.approved {
            SceneState::Reviewed
        } else {
            // Reproved by Auditor: return to Step1Done so Step 2 must revise and re-lint.
            SceneState::Step1Done
        };
        scene.state_by_lang.insert(audit.target_lang, next_state);

        let key = lang_key(&audit.scene_id, audit.target_lang);
        let s3_bytes = enc(&audit)?;
        let sc_bytes = enc(&scene)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t3 = wtx.open_table(T_STEP3)?;
            t3.insert(key.as_str(), s3_bytes.as_slice())?;
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
            let mut te = wtx.open_table(EDITORIAL)?;
            for step_lbl in ["blind", "step3"] {
                let _ = te.remove(
                    lease_storage_key(&format!(
                        "{}|{step_lbl}|{}",
                        scene.id,
                        audit.target_lang.as_str()
                    ))
                    .as_str(),
                );
            }
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Persist Step 4 (Blind 3-vote tie-breaker). Only valid when Step 3 flagged a real conflict.
    pub fn submit_step4(
        &self,
        tiebreak: Step4Tiebreak,
        validate: impl FnOnce(&Scene, &Step2Localization) -> (LintReport, CrutchHitLog),
    ) -> CoreResult<Scene> {
        let mut scene = self.get_scene(&tiebreak.scene_id)?;
        let current = scene
            .state_by_lang
            .get(&tiebreak.target_lang)
            .copied()
            .unwrap_or(SceneState::Pending);
        if current != SceneState::Step4Conflict {
            return Err(CoreError::GateViolation(format!(
                "Step 4 is demand-only on real conflict; '{}' ({}) is in state '{}'",
                tiebreak.scene_id,
                tiebreak.target_lang.as_str(),
                current.as_str()
            )));
        }
        if tiebreak.votes.len() != 3 {
            return Err(CoreError::GateViolation(format!(
                "Step 4 requires exactly 3 blind votes (2x writer + 1x master), got {}",
                tiebreak.votes.len()
            )));
        }

        let audit = self.get_step3(&scene.id, tiebreak.target_lang)?
            .ok_or_else(|| CoreError::GateViolation("missing Step 3 conflict".into()))?;
        let disputed: std::collections::BTreeSet<_> =
            audit.issues.iter().map(|issue| &issue.line_id).collect();
        if disputed.is_empty()
            || !tiebreak.winning_lines.keys().eq(disputed.iter().copied())
            || tiebreak.votes.iter().any(|v| !v.chosen_lines.keys().eq(disputed.iter().copied()))
        {
            return Err(CoreError::GateViolation(
                "Step 4 votes and winners must cover exactly the disputed line IDs".into(),
            ));
        }

        // Tentative votes stay in Step 4 until resolved. Never export a tentative line.
        let mut updated_s2 = self
            .get_step2(&tiebreak.scene_id, tiebreak.target_lang)?
            .ok_or_else(|| CoreError::GateViolation("missing Step 2 for Step 4 update".into()))?;
        if !tiebreak.needs_user_decision {
            for (line_id, text) in &tiebreak.winning_lines {
                updated_s2.lines.insert(line_id.clone(), text.clone());
            }
        }
        let (lint, crutches) = validate(&scene, &updated_s2);
        if !lint.passed {
            return Err(CoreError::GateViolation(format!(
                "Step 4 failed lint, draft unchanged: {:?}", lint.hard_errors
            )));
        }

        let next_state = if tiebreak.needs_user_decision {
            SceneState::Step4Conflict
        } else {
            SceneState::Reviewed
        };
        scene.state_by_lang.insert(tiebreak.target_lang, next_state);

        let key = lang_key(&tiebreak.scene_id, tiebreak.target_lang);
        let s4_bytes = enc(&tiebreak)?;
        let s2_bytes = enc(&updated_s2)?;
        let sc_bytes = enc(&scene)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t4 = wtx.open_table(T_STEP4)?;
            t4.insert(key.as_str(), s4_bytes.as_slice())?;
            wtx.open_table(T_LINT)?.insert(key.as_str(), enc(&lint)?.as_slice())?;
            wtx.open_table(T_CRUTCHES)?.insert(crutch_key(&crutches).as_str(), enc(&crutches)?.as_slice())?;
            let mut t2 = wtx.open_table(T_STEP2)?;
            t2.insert(key.as_str(), s2_bytes.as_slice())?;
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
            let _ = wtx.open_table(EDITORIAL)?.remove(
                lease_storage_key(&format!(
                    "{}|step4|{}",
                    scene.id,
                    tiebreak.target_lang.as_str()
                ))
                .as_str(),
            );
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Reject an existing draft (including an already Reviewed/Audited scene) from human HTML TSV review,
    /// archiving the draft into `previous/` and returning the scene to `Step1Done` with `Step3Audit` feedback.
    pub fn reject_for_editorial_revision(
        &self,
        scene_id: &str,
        lang: TargetLang,
        feedback: &str,
        reviewer_model: &str,
    ) -> CoreResult<Scene> {
        let mut scene = self.get_scene(scene_id)?;
        let draft = self.get_step2(scene_id, lang)?.ok_or_else(|| {
            CoreError::GateViolation(format!(
                "cannot record editorial rejection for '{scene_id}' ({}) without Step 2 draft",
                lang.as_str()
            ))
        })?;
        let first_line_id = scene
            .lines
            .first()
            .map(|l| l.line_id.clone())
            .unwrap_or_else(|| "L1".into());
        let note = if feedback.trim().is_empty() {
            "Ajuste solicitado na revisão editorial HTML."
        } else {
            feedback.trim()
        };
        let rejection = Step3Audit {
            scene_id: scene_id.to_string(),
            target_lang: lang,
            approved: false,
            has_real_conflict: false,
            issues: vec![AuditIssue {
                line_id: first_line_id,
                kind: "editorial_review".into(),
                detail: note.to_string(),
                blocks_approval: true,
            }],
            summary: note.to_string(),
            model_used: reviewer_model.to_string(),
            created_at: Utc::now(),
        };
        scene.state_by_lang.insert(lang, SceneState::Step1Done);
        let key = lang_key(scene_id, lang);
        let archive = format!(
            "history/{}/{}/{}",
            scene_id,
            Utc::now().timestamp_nanos_opt().unwrap_or_default(),
            lang.as_str()
        );
        let history = (
            &draft,
            self.get_lint(scene_id, lang)?,
            self.get_step3(scene_id, lang)?,
            self.get_step4(scene_id, lang)?,
        );
        let wtx = self.db.begin_write()?;
        {
            let mut te = wtx.open_table(EDITORIAL)?;
            te.insert(archive.as_str(), enc(&history)?.as_slice())?;
            te.insert(format!("previous/{key}").as_str(), enc(&draft)?.as_slice())?;
            for step_lbl in ["step2", "blind", "step3", "step4"] {
                let _ = te.remove(
                    lease_storage_key(&format!("{scene_id}|{step_lbl}|{}", lang.as_str())).as_str(),
                );
            }
            wtx.open_table(T_STEP4)?.remove(key.as_str())?;
            wtx.open_table(T_STEP3)?
                .insert(key.as_str(), enc(&rejection)?.as_slice())?;
            wtx.open_table(T_SCENES)?
                .insert(scene.id.as_str(), enc(&scene)?.as_slice())?;
        }
        wtx.commit()?;
        Ok(scene)
    }

    /// Mark a scene as globally audited after mandatory Global Pass confirms all gates.
    pub fn mark_audited(&self, scene_id: &str, lang: TargetLang) -> CoreResult<Scene> {
        let mut scene = self.get_scene(scene_id)?;
        let current = scene
            .state_by_lang
            .get(&lang)
            .copied()
            .unwrap_or(SceneState::Pending);
        if current != SceneState::Reviewed && current != SceneState::Audited {
            return Err(CoreError::GateViolation(format!(
                "cannot mark '{}' ({}) as audited from state '{}'; must be 'revisado'",
                scene_id,
                lang.as_str(),
                current.as_str()
            )));
        }
        if self.get_step1(scene_id)?.is_none()
            || self.get_step2(scene_id, lang)?.is_none()
            || self.get_step3(scene_id, lang)?.is_none()
        {
            return Err(CoreError::GateViolation(format!(
                "cannot mark '{}' ({}) audited: incomplete checkpoint history",
                scene_id,
                lang.as_str()
            )));
        }
        scene.state_by_lang.insert(lang, SceneState::Audited);
        let sc_bytes = enc(&scene)?;
        let wtx = self.db.begin_write()?;
        {
            let mut ts = wtx.open_table(T_SCENES)?;
            ts.insert(scene.id.as_str(), sc_bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(scene)
    }

    // ---- Sliding-window Crutch Log & Backup Receipts ----

    pub fn record_crutch_hits(&self, log: &CrutchHitLog) -> CoreResult<()> {
        let key = crutch_key(log);
        let bytes = enc(log)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_CRUTCHES)?;
            t.insert(key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    /// Aggregate crutch phrase frequencies in the last `window_scenes` prior to `current_order`.
    pub fn recent_crutch_counts(
        &self,
        lang: TargetLang,
        current_order: u32,
        window_scenes: u32,
    ) -> CoreResult<BTreeMap<String, u32>> {
        let all: Vec<CrutchHitLog> = read_all(&self.db, T_CRUTCHES)?;
        let min_order = current_order.saturating_sub(window_scenes);
        let mut totals: BTreeMap<String, u32> = BTreeMap::new();
        for item in all {
            if item.target_lang == lang
                && item.scene_order < current_order
                && item.scene_order >= min_order
            {
                for (phrase, count) in item.hits {
                    *totals.entry(phrase).or_insert(0) += count;
                }
            }
        }
        Ok(totals)
    }

    pub fn record_backup(&self, receipt: &BackupReceipt) -> CoreResult<()> {
        let key = format!("{}|{}", receipt.created_at.timestamp_millis(), receipt.id);
        let bytes = enc(receipt)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_BACKUPS)?;
            t.insert(key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_backups(&self) -> CoreResult<Vec<BackupReceipt>> {
        read_all(&self.db, T_BACKUPS)
    }

    // ---- Texture Extraction, OCR, Layout Clustering & Recreation Jobs ----

    pub fn upsert_textures(&self, items: &[TextureRecord]) -> CoreResult<usize> {
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_TEXTURES)?;
            for item in items {
                let bytes = enc(item)?;
                t.insert(item.id.as_str(), bytes.as_slice())?;
            }
        }
        wtx.commit()?;
        Ok(items.len())
    }

    pub fn list_textures(&self) -> CoreResult<Vec<TextureRecord>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_TEXTURES)?;
        let mut items = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            items.push(dec_texture_compat(v.value())?);
        }
        items.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(items)
    }

    pub fn get_texture(&self, id: &str) -> CoreResult<Option<TextureRecord>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_TEXTURES)?;
        match table.get(id)? {
            Some(v) => Ok(Some(dec_texture_compat(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn upsert_layout(&self, layout: &TextureLayout) -> CoreResult<()> {
        let bytes = enc(layout)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_TEX_LAYOUTS)?;
            t.insert(layout.key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn upsert_layouts(&self, layouts: &[TextureLayout]) -> CoreResult<usize> {
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_TEX_LAYOUTS)?;
            for l in layouts {
                let bytes = enc(l)?;
                t.insert(l.key.as_str(), bytes.as_slice())?;
            }
        }
        wtx.commit()?;
        Ok(layouts.len())
    }

    /// Atomically replace extracted textures and layouts for a fresh source scan while
    /// preserving any existing user edits (`translations`, `review_status_by_lang`,
    /// `translated_paths`, `source_text`, `classification_locked`) on surviving layout keys,
    /// and the OCR reading of textures whose pixels did not change.
    pub fn replace_textures_and_layouts(
        &self,
        items: &[TextureRecord],
        layouts: &[TextureLayout],
    ) -> CoreResult<()> {
        let existing_layouts: std::collections::BTreeMap<String, TextureLayout> = self
            .list_layouts()?
            .into_iter()
            .map(|l| (l.key.clone(), l))
            .collect();
        let existing_textures: std::collections::BTreeMap<String, TextureRecord> = self
            .list_textures()?
            .into_iter()
            .map(|t| (t.id.clone(), t))
            .collect();

        let wtx = self.db.begin_write()?;
        {
            wtx.delete_table(T_TEXTURES)?;
            wtx.delete_table(T_TEX_LAYOUTS)?;
            let mut t_tex = wtx.open_table(T_TEXTURES)?;
            for item in items {
                let mut merged = item.clone();
                if let Some(prev) = existing_textures.get(&item.id)
                    && prev.blake3 == item.blake3
                    && item.ocr_stage == OcrStage::None
                {
                    merged.ocr_has_text = prev.ocr_has_text;
                    merged.ocr_stage = prev.ocr_stage;
                    merged.ocr_confidence = prev.ocr_confidence;
                    merged.ocr_boxes = prev.ocr_boxes.clone();
                    merged.ocr_full_text = prev.ocr_full_text.clone();
                    merged.scene_id = prev.scene_id.clone();
                }
                t_tex.insert(item.id.as_str(), enc(&merged)?.as_slice())?;
            }
            let mut t_lyt = wtx.open_table(T_TEX_LAYOUTS)?;
            for l in layouts {
                let mut merged = l.clone();
                if let Some(prev) = existing_layouts.get(&l.key) {
                    if !prev.source_text.is_empty() && merged.source_text.is_empty() {
                        merged.source_text = prev.source_text.clone();
                    }
                    if prev.translated_en.is_some() && merged.translated_en.is_none() {
                        merged.translated_en = prev.translated_en.clone();
                    }
                    if prev.translated_pt_br.is_some() && merged.translated_pt_br.is_none() {
                        merged.translated_pt_br = prev.translated_pt_br.clone();
                    }
                    if prev.translated_path.is_some() && merged.translated_path.is_none() {
                        merged.translated_path = prev.translated_path.clone();
                    }
                    if !prev.translated_paths.is_empty() && merged.translated_paths.is_empty() {
                        merged.translated_paths = prev.translated_paths.clone();
                    }
                    if !prev.review_status_by_lang.is_empty()
                        && merged.review_status_by_lang.is_empty()
                    {
                        merged.review_status_by_lang = prev.review_status_by_lang.clone();
                    }
                    if prev.classification_locked {
                        merged.texture_type = prev.texture_type;
                        merged.upscale_engine = prev.upscale_engine;
                        merged.classification_locked = true;
                    }
                    if !prev.round_by_lang.is_empty() && merged.round_by_lang.is_empty() {
                        merged.round = prev.round;
                        merged.round_by_lang = prev.round_by_lang.clone();
                    }
                    if !prev.previous_feedback_by_lang.is_empty()
                        && merged.previous_feedback_by_lang.is_empty()
                    {
                        merged.previous_feedback = prev.previous_feedback.clone();
                        merged.previous_feedback_by_lang = prev.previous_feedback_by_lang.clone();
                        merged.latest_feedback = prev.latest_feedback.clone();
                    }
                    if !prev.propagated_variants_by_lang.is_empty()
                        && merged.propagated_variants_by_lang.is_empty()
                    {
                        merged.propagated_variants = prev.propagated_variants.clone();
                        merged.propagated_variants_by_lang = prev.propagated_variants_by_lang.clone();
                    }
                    if !prev.uv_qa_by_lang.is_empty() && merged.uv_qa_by_lang.is_empty() {
                        merged.uv_qa_by_lang = prev.uv_qa_by_lang.clone();
                    }
                    if prev.series_id.is_some() && merged.series_id.is_none() {
                        merged.series_id = prev.series_id.clone();
                    }
                    if prev.display_aspect.is_some() && merged.display_aspect.is_none() {
                        merged.display_aspect = prev.display_aspect.clone();
                    }
                }
                let bytes = enc(&merged)?;
                t_lyt.insert(merged.key.as_str(), bytes.as_slice())?;
            }
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_layouts(&self) -> CoreResult<Vec<TextureLayout>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_TEX_LAYOUTS)?;
        let mut items = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            items.push(dec_layout_compat(v.value())?);
        }
        items.sort_by_key(|l| l.id);
        Ok(items)
    }

    pub fn get_layout(&self, key: &str) -> CoreResult<Option<TextureLayout>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_TEX_LAYOUTS)?;
        match table.get(key)? {
            Some(v) => Ok(Some(dec_layout_compat(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn upsert_tex_job(&self, job: &TextureJob) -> CoreResult<()> {
        let bytes = enc(job)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_TEX_JOBS)?;
            t.insert(job.job_id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_tex_jobs(&self) -> CoreResult<Vec<TextureJob>> {
        let mut items: Vec<TextureJob> = read_all(&self.db, T_TEX_JOBS)?;
        items.sort_by(|a, b| a.job_id.cmp(&b.job_id));
        Ok(items)
    }

    pub fn upsert_atlas_job(&self, job: &AtlasJob) -> CoreResult<()> {
        let bytes = enc(job)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_ATLAS_JOBS)?;
            t.insert(job.atlas_id.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn replace_atlas_jobs_for_lang(
        &self,
        lang: TargetLang,
        jobs: &[AtlasJob],
    ) -> CoreResult<usize> {
        let existing = self.list_atlas_jobs()?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_ATLAS_JOBS)?;
            for old in existing {
                if old.target_lang == lang {
                    t.remove(old.atlas_id.as_str())?;
                }
            }
            for job in jobs {
                let bytes = enc(job)?;
                t.insert(job.atlas_id.as_str(), bytes.as_slice())?;
            }
        }
        wtx.commit()?;
        Ok(jobs.len())
    }

    pub fn get_atlas_job(&self, atlas_id: &str) -> CoreResult<Option<AtlasJob>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_ATLAS_JOBS)?;
        match table.get(atlas_id)? {
            Some(v) => Ok(Some(dec_atlas_job_compat(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn list_atlas_jobs(&self) -> CoreResult<Vec<AtlasJob>> {
        let rtx = self.db.begin_read()?;
        let table = rtx.open_table(T_ATLAS_JOBS)?;
        let mut items = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            items.push(dec_atlas_job_compat(v.value())?);
        }
        items.sort_by(|a, b| a.wave_index.cmp(&b.wave_index).then_with(|| a.atlas_id.cmp(&b.atlas_id)));
        Ok(items)
    }

    pub fn get_nb3_cache(&self, cache_key: &str) -> CoreResult<Option<Nb3CacheEntry>> {
        read_one(&self.db, T_NB3_CACHE, cache_key)
    }

    pub fn put_nb3_cache(&self, entry: &Nb3CacheEntry) -> CoreResult<()> {
        let bytes = enc(entry)?;
        let wtx = self.db.begin_write()?;
        {
            let mut t = wtx.open_table(T_NB3_CACHE)?;
            t.insert(entry.cache_key.as_str(), bytes.as_slice())?;
        }
        wtx.commit()?;
        Ok(())
    }

    pub fn list_nb3_cache(&self) -> CoreResult<Vec<Nb3CacheEntry>> {
        let mut items: Vec<Nb3CacheEntry> = read_all(&self.db, T_NB3_CACHE)?;
        items.sort_by(|a, b| a.cache_key.cmp(&b.cache_key));
        Ok(items)
    }

    pub fn last_backup(&self) -> CoreResult<Option<BackupReceipt>> {
        Ok(self.list_backups()?.into_iter().last())
    }

    pub fn status_summary(&self) -> CoreResult<ProjectStatusSummary> {
        let meta = self.get_meta()?;
        let scenes = self.list_scenes()?;
        let graphics = self.list_graphic_assets()?;
        let textures = self.list_textures()?;
        let layouts = self.list_layouts()?;
        let textures_with_text = textures.iter().filter(|t| t.ocr_has_text == Some(true)).count();
        let layouts_approved = layouts
            .iter()
            .filter(|l| l.review_status == LayoutReviewStatus::Approved)
            .count();
        let game_gloss = self.list_glossary()?;
        let series_gloss = match self.open_linked_series()? {
            Some(s) => s.list_glossary()?.len(),
            None => 0,
        };
        let merged = self.merged_knowledge()?;

        let mut total_lines = 0usize;
        let mut total_chars = 0usize;
        let mut states_by_lang: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();

        for lang in &meta.target_langs {
            states_by_lang.insert(lang.as_str().to_string(), BTreeMap::new());
        }

        for sc in &scenes {
            total_lines += sc.lines.len();
            total_chars += sc.char_count();
            for lang in &meta.target_langs {
                let st = sc
                    .state_by_lang
                    .get(lang)
                    .copied()
                    .unwrap_or(SceneState::Pending);
                let bucket = states_by_lang
                    .entry(lang.as_str().to_string())
                    .or_default();
                *bucket.entry(st.as_str().to_string()).or_insert(0) += 1;
            }
        }

        Ok(ProjectStatusSummary {
            project_slug: meta.slug,
            project_name: meta.name,
            series_slug: meta.series_slug,
            source_lang: meta.source_lang,
            target_langs: meta.target_langs,
            total_scenes: scenes.len(),
            total_lines,
            total_chars,
            graphic_assets: graphics.len(),
            extracted_textures: textures.len(),
            textures_with_text,
            texture_layouts: layouts.len(),
            layouts_approved,
            glossary_terms_game: game_gloss.len(),
            glossary_terms_series: series_gloss,
            voice_profiles: merged.voices.len(),
            gold_samples: merged.gold_samples.len(),
            callbacks: merged.callbacks.len(),
            states_by_lang,
            creative_direction_approved: meta.creative_direction_approved,
            cost_approved: meta.cost_approved,
            last_backup: self.last_backup()?,
        })
    }
}

fn merge_bibles(series: &BibleData, game: &BibleData) -> BibleData {
    let pick = |g: &str, s: &str| {
        if g.trim().is_empty() {
            s.to_string()
        } else if s.trim().is_empty() {
            g.to_string()
        } else {
            format!("[Series] {s}\n[Game] {g}")
        }
    };
    let merge_vec = |a: &[String], b: &[String]| {
        let mut out = a.to_vec();
        for item in b {
            if !out.contains(item) {
                out.push(item.clone());
            }
        }
        out
    };
    let mut arc_tones = series.arc_tones.clone();
    for (k, v) in &game.arc_tones {
        arc_tones.insert(k.clone(), v.clone());
    }
    BibleData {
        tone_overview: pick(&game.tone_overview, &series.tone_overview),
        era_setting: pick(&game.era_setting, &series.era_setting),
        core_themes: merge_vec(&series.core_themes, &game.core_themes),
        leitmotifs: merge_vec(&series.leitmotifs, &game.leitmotifs),
        arc_tones,
        prose_guidelines: pick(&game.prose_guidelines, &series.prose_guidelines),
        style_anchors: merge_vec(&series.style_anchors, &game.style_anchors),
        forbidden_anachronisms_en: merge_vec(
            &series.forbidden_anachronisms_en,
            &game.forbidden_anachronisms_en,
        ),
        forbidden_anachronisms_pt: merge_vec(
            &series.forbidden_anachronisms_pt,
            &game.forbidden_anachronisms_pt,
        ),
        custom_slop_blacklist_en: merge_vec(
            &series.custom_slop_blacklist_en,
            &game.custom_slop_blacklist_en,
        ),
        custom_slop_blacklist_pt: merge_vec(
            &series.custom_slop_blacklist_pt,
            &game.custom_slop_blacklist_pt,
        ),
        en_contractions_policy: if game.en_contractions_policy.is_empty() {
            series.en_contractions_policy.clone()
        } else {
            game.en_contractions_policy.clone()
        },
        pt_register_policy: if game.pt_register_policy.is_empty() {
            series.pt_register_policy.clone()
        } else {
            game.pt_register_policy.clone()
        },
        cjk_honorifics_policy: if game.cjk_honorifics_policy.is_empty() {
            series.cjk_honorifics_policy.clone()
        } else {
            game.cjk_honorifics_policy.clone()
        },
        technical_rules: pick(&game.technical_rules, &series.technical_rules),
    }
}
