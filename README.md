<p align="center">
  <img src="docs/assets/logo.png" alt="GameTrans Logo" width="160" />
</p>

<h1 align="center">GameTrans</h1>

<p align="center">
  <strong>Lightweight pure-Rust game localization companion (MCP + CLI)</strong><br />
  CJK (<code>JA</code> / <code>ZH</code> / <code>KO</code>) &rarr; <code>EN</code> &amp; <code>PT-BR</code> literary translation &bull; Native texture extraction &amp; 2-stage OCR &bull; Economical 4&times; upscaling &bull; FMV/Undub alignment &bull; Western-into-Eastern ROM/ISO insertion &amp; Prisma Drive backup
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust" alt="Rust Edition 2024" />
  <img src="https://img.shields.io/badge/MCP-47%20Tools%20%7C%205%20Profiles-22d3ee" alt="MCP 47 Tools" />
  <img src="https://img.shields.io/badge/Database-redb%20(ACID)-38bdf8" alt="redb ACID" />
  <img src="https://img.shields.io/badge/Targets-PS1%20%7C%20PS2%20%7C%20Retro%20%7C%20PC-64748b" alt="Supported Targets" />
</p>

<p align="center">
  <a href="#why-gametrans">Why GameTrans</a> &bull;
  <a href="#agent-integration-mcp--multi-provider">Agent Integration</a> &bull;
  <a href="#how-agents-translate-a-game-end-to-end-workflows">End-to-End Workflows</a> &bull;
  <a href="#complete-function-reference-47-mcp-tools">47 MCP Tools</a> &bull;
  <a href="#cli-reference">CLI Reference</a> &bull;
  <a href="#workspace-architecture">Architecture</a> &bull;
  <a href="#building--runtime-requirements">Build</a>
</p>

---

**GameTrans** (`gametrans.exe`) is a single-binary, pure-Rust localization engine built to work side-by-side with AI coding agents (**Antigravity**, **Claude Code**, **Codex CLI**, **Gemini CLI**, or any stdio MCP client). Instead of feeding entire game scripts, glossaries, and raw asset dumps into LLM context windows, GameTrans keeps state in an embedded ACID `redb` database, compiles surgical per-scene context packs via Aho-Corasick, runs deterministic zero-token validation in Rust, and enforces an anti-shortcut quality pipeline from raw disc image to playable patched output.

---

## Why GameTrans

- **50&ndash;80% Token Savings via Surgical Context Packs:** `scene_context_pack` scans each scene with SIMD `aho-corasick` and injects *only* the glossary terms, active speaker voices, arc-specific character relations, Gold Samples, narrative callbacks, and previous-scene memory turns relevant to that scene &mdash; while keeping a static `GAME BIBLE CORE` prefix optimized for provider prompt caching.
- **Anti-Shortcut State Machine (`redb`):** Every scene is tracked per target language (`en` and `pt-BR` translated directly in parallel from `ja`/`zh`/`ko`, never cascaded) through a strict gate:
  `Pending` &rarr; **Step 1** (CJK Fidelity &amp; Invariants) &rarr; **Step 2** (Literary Localization) &rarr; **0-Token Rust Lint** &rarr; **Step 3** (Audit) &rarr; **Step 4** (3-Vote Tiebreak on conflict) &rarr; `Reviewed` / `Audited`.
- **Zero-Token Deterministic Rust Checks:** `text_lint` catches tag mismatches, SOV&rarr;SVO placeholder reordering, real pixel VWF width overflows (`tracking`, `kerning`, `tag_widths`), unmapped glyphs, residual CJK characters, locked glossary/series violations, AI translation clichés (`slop_lint`), and cross-line verbal crutches before spending a single auditor token.
- **Two-Layer Series Continuity:** Share locked terminology, character voices, and insertion profiles across sequels/trilogies via `series.redb` &rarr; `project.redb`, with `editorial(action="impact")` detecting cross-project edits.
- **Explicit Cost Gate:** Paid API commands (`batch_run`, `vwf_shorten_overflows`, Stage 2 OCR, `tier2_aistudio`, `aistudio_api` waves) refuse to run until you review `cost_estimate` and explicitly approve (`--approve` / `approve=true`). CLI subscription roles and local models always run at `US$ 0.00` API cost.
- **Full Asset & Disc Pipeline:** Native `ISO9660`/`UDF` and `BIN+CUE MODE2/2352` extraction (`TIM`, `TM2` with PS2 CSM1 &amp; `0..128` alpha, `DDS`, carver, CLUT deduplication, fragmented tile assembly), 2-stage CJK OCR, 3-tier texture recreation &amp; economical `1024&times;1024` Nano Banana 3 grid upscaling, Demucs + Whisper + Silero VAD FMV/Undub alignment, Western text/font binary injection, and EDC/ECC-verified ISO rebuilding + `xdelta3` patching.

---

## Agent Integration (MCP &amp; Multi-Provider)

### 1. Print Ready-to-Paste MCP Config

Run `gametrans setup-mcp` to generate configuration snippets for your agent host:

```bash
gametrans setup-mcp --target all --profile full
```

Example `.mcp.json` / `mcpServers` entry:

```json
{
  "mcpServers": {
    "gametrans": {
      "command": "C:/path/to/gametrans.exe",
      "args": ["mcp"]
    }
  }
}
```

Or register directly in **Claude Code** / **Codex**:

```bash
# Claude Code (full 47-tool surface)
claude mcp add gametrans -- gametrans.exe mcp --profile full

# Scoped subagent profile (saves context tokens on tool schemas)
claude mcp add gametrans-editorial -- gametrans.exe mcp --profile editorial
```

```toml
# Codex (~/.codex/config.toml)
[mcp_servers.gametrans]
command = "C:\\path\\to\\gametrans.exe"
args = ["mcp", "--profile", "full"]
```

### 2. Scoped MCP Profiles for Subagents

Specialized agents do not need all 47 tool schemas loaded at once. Start `gametrans mcp --profile <name>` to expose only the relevant surface:

| Profile | Exposed Tools | Best Used For |
| :--- | :--- | :--- |
| `full` *(default)* | All 47 tools | Main orchestrator agent |
| `editorial` | 22 tools (`series_*`, `project_*`, `bible_sync`, `glossary_*`, `scene_*`, `text_lint`, `vitality_report`, `batch_run`, `editorial`, `review_editorial_html`, `export_translation_pack`, `vwf_shorten_overflows`, `backup_sync`) | Script translators, continuity editors, and auditors |
| `textures` | 18 tools (`project_status`, `cost_estimate`, `providers_config`, `tex_*`, `insert_qa_vision`, `backup_sync`) | Texture extraction, OCR, recreation, upscaling, and visual QA |
| `fmv` | 9 tools (`project_status`, `project_scan`, `scene_next`, `scene_submit_step`, `text_lint`, `fmv_*`) | Undub / FMV vocal separation and forced subtitle alignment |
| `insert` | 13 tools (`project_status`, `text_lint`, `vwf_shorten_overflows`, `export_translation_pack`, `tex_export_pack`, `insert_*`, `disc_pack`, `backup_sync`) | Font atlases, encoding/wrapping, binary patching, visual QA, and disc rebuilding |

### 3. Collision-Free Parallel Subagents

Multiple writer or auditor subagents can work concurrently against the same `project.redb` (protected by an `Arc<Database>` pool and lock retry):

- Pass a unique `agent_id` (and optional `lease_secs` and `limit`) to `scene_next` so each agent claims an atomic lease on distinct scenes without duplicate work.
- Pass `limit > 1` to pull a small batch of independent scenes in a single MCP call.

### 4. Role-Based Multi-Provider Routing (`.gametrans/gametrans.toml`)

GameTrans maps six logical roles (`fast`, `writer`, `key_writer`, `master`, `vision_ocr`, `image_edit`) aligned with `agy-toolkit`'s empirically benchmarked `model-router` Pareto ladder independently to either HTTP APIs or local CLI subscriptions via `providers_config`:

| Role | Responsibilities | Default Target | Supported Backends |
| :--- | :--- | :--- | :--- |
| `fast` | Step 3 General Auditor, blind reading checks, global sweeps | Gemini (`gemini-helium-medium`, batch + cache) | **APIs:** Gemini (Batch + Context Cache), Anthropic (Cache), OpenAI, OpenAI-Compat (Qwen/Ollama) |
| `writer` | Step 1 CJK fidelity, Step 2 general scenes (~88% volume), `vwf_shorten_overflows` | Gemini (`gemini-helium-high`, batch + cache) | **CLIs (`$0` API cost):** `claude`, `codex`, `gemini`, `agy`, `custom` |
| `key_writer` | Step 2/3 key scenes, poetry/wordplay (`kakekotoba`/`shuangguan`/`duilian`), cross-scene voice pass, 2× Step 4 votes | Gemini (`gemini-4-neon-high`, batch + cache) | Any API or CLI backend |
| `master` | Bible/Glossary bootstrap + 1× Step 4 master tiebreak vote | Gemini (`gemini-4-carbon-high`) | Any API or CLI backend |
| `vision_ocr` | Stage 2 OCR escalation on stylized/kanji crops | Local OpenAI-Compat (`qwen2.5-vl:7b` @ `127.0.0.1:11434/v1`) | Ollama / Qwen VL / Gemini Vision |
| `image_edit` | Artistic texture recreation &amp; upscaling | Gemini Image (`gemini-2.5-flash-image-preview`) | AI Studio API or Antigravity `image-generator` waves |

---

## How Agents Translate a Game (End-to-End Workflows)

### Workflow A: Literary Script Localization (`JA` / `ZH` / `KO` &rarr; `EN` &amp; `PT-BR`)

```text
series_init (optional) ─▶ project_init ─▶ project_scan ─▶ project_sample (<3K tokens)
       │
       ▼
insert_init + insert_rules ─▶ bible_sync + glossary_upsert + gold_samples_manage
       │
       ▼
cost_estimate (approve=true if using paid API)
       │
       ▼
  ┌──▶ scene_next(agent_id, limit) ─▶ scene_context_pack
  │        │
  │        ▼
  │    Step 1 (CJK fidelity & invariants, shared)
  │        │
  │        ▼
  │    Step 2 (EN & PT-BR directly from original) ──▶ 0-token Rust text_lint
  │        │                                               │ (on hard error: rewrite)
  │        ▼                                               ▼
  │    [optional blind review] ──▶ Step 3 Audit ──▶ [Step 4 3-vote tiebreak if conflict]
  └── (repeat / batch_run)
       │
       ▼
vitality_report ─▶ review_editorial_html (TSV import) ─▶ export_translation_pack ─▶ backup_sync
```

1. **Initialize &amp; Scan:** Create an optional franchise DB with `series_init`, initialize the game with `project_init`, and index all scripts/assets (`json`, `csv`, `tsv`, `po`, `txt`, plus graphic assets) with `project_scan`.
2. **Align Creative Direction Early:** Call `project_sample` to extract a compact (`<3K` token) pack of top speakers, recurring CJK terms, and contrasting excerpts. Use this to confirm franchise continuity and tone with the user before writing the Bible.
3. **Lock Insertion Rules &amp; Bible:**
   - Call `insert_init` + `insert_rules` *before* translating so `text_lint` and `scene_context_pack` enforce box pixel widths, charset limits, and ignored/ordered tags from line 1.
   - Populate `bible_sync` with `prose_guidelines`, `cjk_honorifics_policy`, `arc_tones`, `pt_register_policy`, character `VoiceProfile`s (including `grammatical_gender` and `uses_pt_oral_reductions`), bidirectional `RelationEdge`s (`pt_address_pronoun`), and narrative `callbacks`.
   - Register mandatory names/terms in `glossary_upsert` (with `aliases` and `locked`) and user-approved **Gold Samples** (*Cenas-Farol*) in `gold_samples_manage`.
4. **Check &amp; Approve Cost:** Run `cost_estimate`. If paid APIs are configured, get user confirmation and pass `approve=true`.
5. **Translate via Agent Loop or Batch:**
   - **Interactive Agent Loop:** Agents claim scenes with `scene_next(agent_id="writer-1", limit=5)`, pull minimal context with `scene_context_pack`, and submit `step1` &rarr; `step2` &rarr; `step3` (and `step4` on real fidelity-vs-style conflicts) via `scene_submit_step`. `step2` automatically runs `text_lint`.
   - **Automated Batch / CLI Loop:** Run `batch_run(mode="run")` using configured APIs/CLIs, or `batch_run(mode="export_jsonl")` &rarr; submit to Gemini/Anthropic/OpenAI Batch API (50% off) &rarr; ingest via `batch_run(mode="import_jsonl")` through the exact same FSM and lint gates.
   - **Continuity &amp; Blind QA (`editorial`):** Configure branching route predecessors (`parents`), approved term `variants`, optional `blind_review` (`action="blind"` / `"feedback"`), and blinded A/B scoring (`compare` / `ballot` / `score` / `result`).
6. **Global Vitality, Human Review &amp; Export:**
   - Run `vitality_report` for 0-token lexical diversity (`MATTR-100`), repeated trigrams, and the **Blinded Voice Test** (dialogue stripped of speaker labels).
   - Generate a standalone dark-theme side-by-side HTML review page (`CJK | Step 1 | EN | PT-BR`) via `review_editorial_html`, then re-import the exported TSV (`import_tsv_path`). Approved scenes promote to `Audited`; rejected scenes re-queue to Step 2 with reviewer feedback; stale edits are safely skipped into `ignored_rows`.
   - Run `export_translation_pack` (exports `Reviewed`/`Audited` scenes only by default; set `include_drafts=true` if needed) which automatically triggers a Prisma Drive backup.

---

### Workflow B: Texture Extraction, 2-Stage OCR, Recreation &amp; 4&times; Upscaling

1. **Extract &amp; Assemble:**
   - `tex_extract` natively extracts textures from `ISO9660`/`UDF`, PS1 `BIN+CUE MODE2/2352`, `TIM`, `TM2`/`TIM2`, `DDS`, `PNG`/`TGA`/`BMP`/`WEBP`, or unknown binaries via `carve_unknown_binaries` + `container_profile` (`zlib`/`lzss`/`rle`), deduplicating CLUT palette variants by silhouette hash into unique representative layouts.
   - If scenario/UI backgrounds are fragmented into tiles, run `tex_assemble` (`config`, `probe_grid`, or `vram_auto` 2D VRAM stitching) to rebuild full-screen layouts with cyan grid previews.
   - Run `tex_classify` to sort layouts into `T1..T8`, `Sprite`, or `Skip3D` (isolating sprites and bulky 3D textures away from Nano Banana 3).
2. **2-Stage CJK OCR (`tex_ocr_run`):**
   - **Stage 0 (0 tokens):** Parallel edge/stroke pre-filter discards blank/terrain/UV textures (`nao/`).
   - **Stage 1 (0 tokens):** Local PaddleOCR ONNX (`onnxruntime.dll`) / external CLI reads clear text (supporting vertical rotation).
   - **Stage 2 (surgical crops):** Low-confidence or stylized kanji crops escalate to `role.vision_ocr` (Qwen VL local or Gemini Vision), saving each read immediately, skipping already-read layouts unless `force=true`, and ingesting confirmed text into `project.redb` as `Graphic` scenes inheriting Bible &amp; Glossary.
3. **Hybrid Texture Recreation (`tex_recreate`):**
   - **Tier 1 (0 tokens, pure Rust `cosmic-text` + `tiny-skia`):** `tier1_rust`, `tier1_batch` (batch by `series_id` with `font_presets.toml`), `sdf_font` (2&times;&ndash;8&times; Euclidean SDF bitmap font upscaler), and `font_grid` (uniform TrueType T8 atlas with EN + PT-BR accents).
   - **Tier 2 (`tier2_aistudio`) &amp; Tier 3 (`tier3_next_job` / `tier3_submit`):** AI-assisted recreation for complex painted logos and ornate UI banners.
4. **Economical Nano Banana 3 Upscaling &amp; Colab HD:**
   - `tex_upscale_plan` selects a 1-per-type pilot or full waves, deduplicates CLUTs by highest contrast, picks conflict-free adaptive chroma-key (`Green`/`Magenta`/`Cyan`/`Blue`/`Luma`/`Opaque`), packs cells into `1024&times;1024` grids (`4&times;4`, `3&times;3`, `2&times;2`, `2-up`, `1&times;1`, or `16:9` only when `target_runtime="recomp"`), tiles large scenes with cosine-feather overlap, checks an immutable BLAKE3 cache, and emits chunked `run_workflow` scripts.
   - `tex_upscale_run_wave` executes via `antigravity_workflow` (1 wakeup/wave) or `aistudio_api` (rate-limited with backoff).
   - `tex_upscale_ingest` runs 0-token deterministic cleanup: edge-only chroma despill + `ATST` cutoff (`alpha < 20 -> 0`), SAD shift alignment, cosine-feather stitching, tunable OKLab `color_lock`, CLUT luminance propagation, and combined QA (`UV IoU`, `&Delta;E`, `&Delta;L`, `mask_residue`, `seam_jump`).
   - For bulky 3D textures, `tex_colab_pack` exports a lightweight upload zip (`export_upload`) and validates returned HD packs (`audit_hd`).
5. **Visual Review &amp; Dual-Track Export:**
   - Generate an interactive dark-theme RGBA checkerboard conference page with `tex_review_html`, import decisions via `tex_review_import_tsv`, verify tile slicing with `tex_disassemble`, and export via `tex_export_pack`:
     - **Track A:** `1&times;` native `TIM`/`TM2` (replaces pixels in-place preserving VRAM coordinates, palettes, headers, and byte sizes)
     - **Track B:** `4&times;` HD `4:3` for emulators / tiled scenes
     - **Track C:** Full `16:9` + wings + `recomp_widescreen_manifest.json` (`target_runtime="recomp"`)

---

### Workflow C: FMV &amp; Undub Subtitle Alignment

Never ask an LLM to guess timestamps on raw audio files. Use the 4-step deterministic `fmv_*` pipeline:

1. `fmv_init` &mdash; Register voiced FMVs (lossless WAV preferred to avoid ~26 ms MP3 seek drift), exact FPS, dimensions, and optional draft cues into `.gametrans/fmv/manifest.json`.
2. `fmv_align` &mdash; Runs Demucs (`htdemucs`) vocal isolation + Whisper (`large-v3` `fp16` with `LayerNorm` `fp32` for 6 GB GPUs) + Silero VAD block-windowed forced alignment (with raw-audio fallback for shouts/whispers) and slices short MP3s of suspect cues.
3. `fmv_review_html` &mdash; Standalone HTML audio + subtitle preview with `&plusmn;0.1 s` nudges, cue looping, *Omitir* (skip) toggle, and JSON export.
4. `fmv_apply_edits` &mdash; Imports user timing/skip edits (preserving skipped `line_id`s so `project.redb` never shifts), checks strict frame-level non-overlap, exports `fmv_scenes.json`, and (when `approve=true`) writes `fmv_index.json` + per-language `.srt` files.

---

### Workflow D: Western-into-Eastern Insertion &amp; Disc Rebuilding

For full platform rules and quirks, see [docs/REGRAS_INSERCAO_OCIDENTAL.md](docs/REGRAS_INSERCAO_OCIDENTAL.md).

1. `insert_init` &mdash; Creates `.gametrans/insertion_profile.toml` from 8 presets (`ps1_sjis_jp`, `ps1_custom_tbl`, `ps2_sjis_iso`, `ps2_utf8_iso`, `retro_8_16bit`, `handheld_nds_psp`, `pc_utf8`, `custom`), with optional `series_profile` inheritance and `[[game.quirks]]` tracking.
2. `insert_rules` &mdash; Audits active risks (e.g., PT-BR accents in Shift-JIS without `.tbl` remap, `vertical_rl` tategaki text, non-indexed SOV&rarr;SVO placeholders, fixed-width overflow, unverified `critical` quirks, unapproved FMVs).
3. `insert_font_plan` &mdash; Audits corpus character coverage, ranks DTE/MTE compression pairs, remaps missing Western accents into spare `.tbl` slots or a hex range (`remapped.tbl` + `glyph_remap.json`), and renders a TrueType RGBA atlas + tight VWF `font_widths.json` + raw `1/2/4/8bpp` packed tile binary (`atlas.bin`).
4. `insert_prepare` &mdash; Deterministic 0-token pass: normalizes typography/width/diacritics, validates tags/order/anchors/eastern leaks/custom regex rules, performs pixel/char/balanced/page wrapping, encodes (`UTF-8`, `UTF-16`, `Shift-JIS`, `EUC-JP`, `GBK`, `GB18030`, `Big5`, `EUC-KR`, `Win-1252`, `ASCII`, Thingy `.tbl` + DTE/MTE + raw escapes `[RAW:XXXX]`), verifies encode&rarr;decode round-trip and forbidden bytes, enforces global gates (`gate_passed=true`), and emits `prepared_<lang>.json`.
5. `vwf_shorten_overflows` &mdash; Automatically sends *only* lines exceeding `max_px`/`max_lines` to `role.writer` until zero overflows remain.
6. `insert_apply` &mdash; Patches `[[targets]]` declaratively (`fixed_slots`, `pointer_table` `u16/u24/u32/i32` LE/BE with `shift`/`bias`/`or_mask`/`deduplicate`/`reserved_ranges`/`size_field`, `length_prefixed`, `json_map`) with optional `zlib`/`lzss`/`rle` compression, untranslated-line preservation, clean-source read-only guard, and mandatory `verified_readback`.
7. `insert_qa_vision` &mdash; Bridges to `agy-vision` (`av-l10n`) over `.gametrans/vision/qa_ledger.redb`: `plan` (generates anti-shortcut checkpoints from `prepared_<lang>.json` with auto-discovered `font_atlas`, `font_widths`, `allow_eastern_chars`, `platform_alpha_mode`, `source_glyph_sheets`, and `fmv/manifest.json`), `check`, `run_scene` (links captured PNGs directly to planned scaffolds), `run_batch`, `status`, `waive`, `gallery`, and `ocr_status`.
8. `disc_pack` &mdash;
   - `inspect`: Lists `ISO_2048` / `MODE2/2352` geometry, LBAs, sectors, and Form 2 flags.
   - `rebuild`: Streaming ISO9660 / Mode 2/2352 rebuilder preserving Form 2 (`XA`/`STR`/`IKI`) sectors bit-for-bit, shifting interleaved subdirectories, updating Path Tables L/M, enforcing `fixed_lba_files`, regenerating ECMA-130 EDC/ECC P-Q and MSF BCD, and emitting `.cue`.
   - `verify`: Validates 100% of Mode 2 sectors (sync, MSF, mode, duplicated subheader, EDC, ECC P/Q), ISO bounds, fixed LBAs, and `raw_unchanged_files` bit parity.
   - `xdelta`: Enforces the `agy-vision` anti-shortcut gate (when `.gametrans/vision/qa_ledger.redb` exists or `[disc].require_vision_gate = true`, unless `skip_vision_gate=true`), then creates an `.xdelta` patch via `xdelta3` with mandatory decode round-trip BLAKE3 verification.

---

### Workflow E: Deduplicated Google Drive Backup via Prisma

- `backup_sync` packages deterministic zips (`translation`, `textures`, `series`, or `full`), verifies the archive by BLAKE3 read-back, skips unchanged packs, and streams live over the Windows Named Pipe `\\.\pipe\prisma-link-{SID}` (or atomically writes to `%APPDATA%\Prisma\backup\GameTranslation\` as fallback).
- `backup_restore` verifies pack integrity and unpacks strictly into a new or empty directory without ever overwriting existing files.

---

## Complete Function Reference (47 MCP Tools)

<details>
<summary><strong>1. Project, Series &amp; Configuration (7 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `series_init` | `series-init` | Create shared `series.redb` + Bible/Glossary Markdown for sequels/trilogies. |
| `project_init` | `init` | Create `project.redb` + `gametrans.toml`, optionally linked to a `series.redb`. |
| `project_scan` | `scan` | Parallel (`rayon`) scan of text scripts and graphic assets; updates `redb` &amp; `inventario.md`. |
| `project_sample` | `sample` | Extract `<3K` token sample pack (top speakers, CJK terms, contrasting excerpts). |
| `project_status` | `status` | Compact progress summary across scenes, languages, series terms, and last Prisma backup. |
| `cost_estimate` | `estimate` | Compute Standard vs. Batch US$/R$ estimate and approve (`approve=true` / `--approve`) paid API spend. |
| `providers_config` | &mdash; | Read or patch role routing (`fast`, `writer`, `master`, `vision_ocr`, `image_edit`) in `gametrans.toml`. |

</details>

<details>
<summary><strong>2. Knowledge &amp; Surgical Context (5 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `bible_sync` | &mdash; | Update Localization Bible, character `VoiceProfile`s, arc `RelationEdge`s, and `CallbackEntry` hooks (`to_series` supported). |
| `glossary_upsert` | &mdash; | Insert/update aligned CJK &rarr; EN + PT-BR terms with alias matching and user/series lock protection. |
| `glossary_promote_to_series` | &mdash; | Promote game glossary terms and/or character voices into the shared `series.redb`. |
| `gold_samples_manage` | &mdash; | Upsert or list user-approved Gold Standard scenes (*Cenas-Farol*) defining the game's literary DNA. |
| `scene_context_pack` | `context` | Compile minimal per-scene Aho-Corasick context pack and report empirical token savings. |

</details>

<details>
<summary><strong>3. Translation, Quality &amp; Editorial Continuity (6 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `editorial` | `editorial` | Manage route `parents`, `variants`, `blind`/`feedback`, blinded A/B `compare`/`ballot`/`score`/`result`, `impact`, `previous` drafts, and `import_tsv`. |
| `scene_next` | &mdash; | Fetch next pending scene(s) with `editorial_direction`, `context`, and atomic multi-agent leases (`agent_id`, `lease_secs`, `limit`). |
| `scene_submit_step` | &mdash; | Submit `step1`, `step2` (auto-lints), `step3`, `step4` (3-vote tiebreak), or `mark_audited`. |
| `text_lint` | `lint` | Run 0-token deterministic Rust checks (tags, VWF px, charset, CJK leaks, glossary, AI slop, sliding-window crutches). |
| `vitality_report` | `vitality` | 0-token lexical diversity (`MATTR-100`), rhythm contrast, repeated trigrams, and Blinded Voice Test. |
| `batch_run` | `batch` | Run locked pipeline (`mode="run"`), export 50%-off Batch JSONL (`export_jsonl`), or ingest Batch responses (`import_jsonl`). |

</details>

<details>
<summary><strong>4. Textures, 2-Stage OCR, Upscaling &amp; Colab (12 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `tex_extract` | `tex-extract` | Native extractor (`ISO9660`/`UDF`, `BIN+CUE`, `TIM`, `TM2`, `DDS`, carver, CLUT silhouette clustering). |
| `tex_assemble` | `tex-assemble` | Reassemble fragmented scenario tiles (`config`, `probe_grid`, `vram_auto`) with cyan grid previews. |
| `tex_disassemble` | `tex-disassemble` | Slice assembled layouts back to individual tiles with inverse rotation/flip &amp; round-trip verification. |
| `tex_classify` | `tex-classify` | Sort layouts into `T1..T8`, `Sprite`, and `Skip3D` category folders (isolating sprites). |
| `tex_ocr_run` | `tex-ocr` | 2-stage CJK OCR (0-token pre-filter &rarr; PaddleOCR ONNX &rarr; Qwen VL / Gemini Vision) + scene ingestion. |
| `tex_recreate` | `tex-recreate` | 3-tier recreation (`tier1_rust`, `tier1_batch`, `sdf_font`, `font_grid`, `tier2_aistudio`, `tier3_next_job`/`submit`). |
| `tex_upscale_plan` | `tex-upscale-plan` | Economical NB3 planner: pilot/CLUT dedup, chroma-key selection, `1024&times;1024` grids, macro-tiling, BLAKE3 cache. |
| `tex_upscale_run_wave` | `tex-upscale-run-wave` | Run planned wave via `antigravity_workflow` (1 wakeup/wave) or rate-limited `aistudio_api`. |
| `tex_upscale_ingest` | `tex-upscale-ingest` | 0-token post-processing: edge despill + ATST, SAD shift, cosine stitching, OKLab color-lock, UV IoU QA. |
| `tex_review_html` | `tex-review-html` | Dark-theme RGBA checkerboard conference HTML with previous-feedback history and TSV export. |
| `tex_review_import_tsv` | `tex-import-tsv` | Import texture conference TSV, freezing approved layouts and re-queuing rejected ones with feedback. |
| `tex_colab_pack` | `tex-colab` | Export lightweight Colab upload zip (`export_upload`) or run 0-token HD/16:9 audit (`audit_hd`). |

</details>

<details>
<summary><strong>5. FMV &amp; Undub Alignment (4 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `fmv_init` | `fmv-init` | Register voiced FMVs, FPS, dimensions, and draft cues into `.gametrans/fmv/manifest.json`. |
| `fmv_align` | `fmv-align` | Run Demucs + Whisper + Silero VAD block-windowed forced alignment and slice suspect cues. |
| `fmv_review_html` | `fmv-review-html` | Generate standalone HTML audio + subtitle preview with `&plusmn;0.1 s` nudges and omit toggles. |
| `fmv_apply_edits` | `fmv-apply-edits` | Import timing/skip edits, validate frame-level non-overlap, and emit `fmv_index.json` + `.srt` (`approve=true`). |

</details>

<details>
<summary><strong>6. Western-into-Eastern Insertion &amp; Disc Packing (7 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `insert_init` | `insert-init` | Create/validate `.gametrans/insertion_profile.toml` (8 platform presets + series inheritance). |
| `insert_rules` | `insert-rules` | Inspect active quirks, project risks (Shift-JIS accents, tategaki, SOV&rarr;SVO, VWF), and insertion guide. |
| `insert_font_plan` | `insert-font-plan` | Audit corpus glyphs, rank DTE/MTE pairs, remap `.tbl` slots, and pack TrueType RGBA + `1/2/4/8bpp` atlas. |
| `insert_prepare` | `insert-prepare` | Normalize, validate tags/order/leaks, wrap, encode + round-trip check, and emit gated `prepared_<lang>.json`. |
| `insert_apply` | `insert-apply` | Patch `fixed_slots`, `pointer_table`, `length_prefixed`, or `json_map` targets with compression &amp; read-back verify. |
| `insert_qa_vision` | `insert-qa-vision` | Bridge to `agy-vision` (`plan`/`check`/`run_scene`/`run_batch`/`status`/`waive`/`gallery`/`ocr_status`) over `qa_ledger.redb`. |
| `disc_pack` | `disc-pack` | `inspect`, raw-aware `rebuild` (`ISO9660` / `MODE2/2352`), EDC/ECC `verify`, and vision-gated BLAKE3-verified `xdelta`. |

</details>

<details>
<summary><strong>7. Human Review, VWF Shortening, Export &amp; Backup (6 tools)</strong></summary>

| MCP Tool | CLI Subcommand | Purpose |
| :--- | :--- | :--- |
| `review_editorial_html` | `review-html` / `review-import-tsv` | Generate side-by-side HTML (`CJK | Step 1 | EN | PT-BR`) and re-import per-language TSV decisions. |
| `export_translation_pack` | `export` | Export reviewed/audited EN &amp; PT-BR packs (`--include-drafts` optional) + trigger Prisma backup. |
| `tex_export_pack` | `tex-export` | Export Track A (`1&times;` `TIM`/`TM2`), Track B (`4&times;` HD `4:3`), and Track C (`16:9` Recomp) + Prisma backup. |
| `vwf_shorten_overflows` | `vwf-shorten` | Iteratively send *only* VWF-overflowing lines to `role.writer` until zero overflows remain. |
| `backup_sync` | `backup` | Create deterministic BLAKE3-verified pack (`translation` / `textures` / `series` / `full`) and send to Prisma. |
| `backup_restore` | `restore` | Verify backup `.zip` integrity and extract strictly into a new or empty directory. |

</details>

---

## CLI Reference

Every workflow can also be scripted directly from the terminal (`gametrans --help` for full flags):

```bash
# 1. Start MCP server (or print agent config)
gametrans setup-mcp --target all --profile full
gametrans mcp --profile editorial

# 2. Initialize, scan, align direction, and estimate cost
gametrans init --project-dir . --slug mygame --name "My Game" --source-lang ja --source-dir ./extracted
gametrans scan --project-dir .
gametrans sample --project-dir . --max-excerpts 5
gametrans insert-init --project-dir . --preset ps1_sjis_jp
gametrans estimate --project-dir .
gametrans estimate --project-dir . --approve

# 3. Run translation, lint, vitality, human review, and export
gametrans batch --project-dir . --mode run --limit-scenes 10
gametrans lint --project-dir . --lang pt-BR
gametrans vitality --project-dir . --lang pt-BR
gametrans review-html --project-dir .
gametrans review-import-tsv --project-dir . --tsv revisao_editorial_mygame.tsv
gametrans export --project-dir .

# 4. Textures, OCR, 4x upscaling, FMV, and disc packaging
gametrans tex-extract --project-dir . --source ./game.bin
gametrans tex-ocr --project-dir .
gametrans tex-upscale-plan --project-dir . --pilot-only
gametrans tex-export --project-dir . --target-runtime emulator
gametrans disc-pack --action verify --source ./patched.bin
```

---

## Workspace Architecture

GameTrans is organized as a 7-crate Rust workspace (Edition 2024):

| Crate | Responsibility |
| :--- | :--- |
| [`crates/gt-core`](crates/gt-core) | Embedded ACID `redb` + `postcard` storage (`series.redb`, `project.redb`, `nb3_cache`), anti-shortcut FSM, and Standard/Batch cost estimator. |
| [`crates/gt-context`](crates/gt-context) | Parallel `rayon` script/asset scanner, `<3K`-token sampler, `aho-corasick` surgical context compiler, 0-token `text_lint` + `vitality_report`, Markdown sync, and the `insert/` engine (8 presets, `.tbl`/DTE/MTE codecs, typography normalizer, pixel/balanced wrapping, SOV&rarr;SVO checks, declarative binary patcher). |
| [`crates/gt-llm`](crates/gt-llm) | HTTP backends (Gemini, Anthropic, OpenAI, OpenAI-compat/Qwen/Ollama), Batch JSONL export/import, CLI backends (`claude`, `codex`, `gemini`, `agy`), Vision OCR, AI Studio image editing, `run_scene_locked`, and `shorten_vwf_overflows`. |
| [`crates/gt-prisma`](crates/gt-prisma) | Deterministic BLAKE3-deduplicated zip packaging, Windows Named Pipe client (`\\.\pipe\prisma-link-{SID}`), and atomic fallback sync/restore. |
| [`crates/gt-tex`](crates/gt-tex) | `TIM`/`TM2`/`DDS`/PC codecs, `ISO9660`/`UDF` &amp; `MODE2/2352` reader + streaming EDC/ECC `disc_write` rebuilder, `font_pack` (`1/2/4/8bpp` VWF atlas), `LZSS`/`RLE`/`Zlib`, binary carver, CLUT silhouette dedup, tile assembly/disassembly, `cosmic-text`+`tiny-skia` renderer, Nano Banana 3 planner/ingestor, HTML/TSV conference, Colab audit, and 3-track exporter. |
| [`crates/gt-ocr`](crates/gt-ocr) | 0-token edge pre-filter, dynamic `onnxruntime.dll` (`libloading`) PaddleOCR CTC + vertical CJK engine, Stage 2 surgical crop escalation, and `redb` ingestion. |
| [`crates/gt-cli`](crates/gt-cli) | Single binary (`gametrans.exe`) bundling the `clap` CLI, stdio JSON-RPC 2.0 MCP server (47 tools, 5 profiles), standalone HTML templates (`templates/`), embedded insertion guide, and `agy-vision` QA bridge (`vision_ops.rs`). |

---

## Building &amp; Runtime Requirements

### Build from Source

```bash
git clone https://github.com/maliquem/gametrans.git
cd gametrans
cargo build --release
```

The release binary is output to `target/release/gametrans.exe` (on Windows, [`.cargo/config.toml`](.cargo/config.toml) configures the `x86_64-pc-windows-gnullvm` target with `x86_64-w64-mingw32-clang.exe` and `llvm-ar.exe`; standard MSVC or Linux/macOS Rust toolchains can override or remove that target block as needed).

### Optional Runtime Integrations

| Variable / Dependency | Used By | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `QWEN_VL_API_KEY` | `gt-llm` | Optional HTTP API provider credentials (not needed when using CLI subscription roles or local models). |
| `ORT_DYLIB_PATH` / `GAMETRANS_STAGE1_OCR_CMD` | `gt-ocr` | Path to `onnxruntime.dll` (or external Stage 1 OCR CLI) for local 0-token PaddleOCR ONNX inference. |
| `GAMETRANS_AUDIO_PYTHON` | `fmv_align` | Python environment with Demucs, Whisper, and Silero VAD (`setup_venv=true` or shared audio venv). |
| `XDELTA3_BIN` | `disc_pack xdelta` | Path to `xdelta3` binary when generating and BLAKE3-verifying `.xdelta` patches. |
| `AGY_VISION_BIN` | `insert_qa_vision` / `disc_pack xdelta` | Optional override path to `agy-vision` executable (defaults to newest build in sibling `agy-vision`, local installs, or `PATH`). |
| `GAMETRANS_DISABLE_PRISMA_PIPE` | `gt-prisma` | Set to `1` to bypass the `prisma-link` Named Pipe probe (e.g., in CI/tests). |

---

## Documentation

- [Editorial Quality &amp; Review Guide (PT-BR)](docs/QUALIDADE_EDITORIAL.md) &mdash; Scene review methodology, blinded readings, A/B comparisons, and TSV re-import.
- [Western-into-Eastern Insertion Rules (PT-BR)](docs/REGRAS_INSERCAO_OCIDENTAL.md) &mdash; Platform presets, `.tbl`/DTE/MTE, SOV&rarr;SVO placeholders, VWF wrapping, font atlases, and `disc_pack` guarantees.
- [Architecture &amp; Milestone Plan (PT-BR)](docs/PLANO.md) &mdash; Internal design decisions, crate layout, and phase guarantees.
