# Plano — gametrans (c:\src\GameTranslation)

Serve: binário único puro Rust (`gametrans.exe`, release) com servidor MCP (38 ferramentas) + CLI para tradução literária CJK->EN/PT-BR, extração nativa de texturas (substituindo ETE + montagem VRAM 2D/TSV/JSON/probe + desmontagem verificada), classificação com isolamento de sprites (`tex_classify`), OCR 2 estágios (`ort load-dynamic`), upscale econômico Nano Banana 3 (`/upscale-nanobanana`: `target_runtime` emulator/recomp, OKLab color-lock, despill só na borda, alinhamento SAD, série + `STYLE ANCHOR`, macro-tiling com overlap, `wave_XX.py` com checkpoint, SDF/TrueType `font_presets.toml`), exportação em 3 trilhas (`1×` / `4×` / `16:9` Recomp) e backup automático no Google Drive via Prisma.
Estado: Fases 0–4 e refinamento completo de Upscale NB3 (cor OKLab, consistência de fontes, cenários pré-renderizados, trava `target_runtime`, `conferencia.html` 1-por-vez com blink `B`) concluídos.
Próximo passo: copiar/reinstalar `gametrans.exe` release em `~/.cargo/bin/gametrans.exe` (após reiniciar o MCP) e validar em um cenário real desmontado.

## 1. Decidido (decisão dela, 2026-12-13)

- Stack pura Rust moderna e leve: banco ACID embarcado `redb` (`series.redb` + `project.redb`), `postcard`, `blake3`, `aho-corasick`, `rayon`, `tokio`, `image`, `flate2` (`rust_backend`), `cosmic-text` + `tiny-skia`, `libloading`, Rust Edition 2024.
- Escopo de idiomas: CJK (`ja`, `zh`, `ko`) -> destino exclusivo `en` (primário) e `pt-BR` em paralelo direto do original (sem cascata).
- Padrão literário: fidelidade estrita + elevação natural da prosa seca CJK, DNA único por jogo (`style_anchors` + Cenas-Farol), anti-monotonia (`tone_profile`/`beats`/`vitality_report`), anti-clichê (`slop_lint` + rastreador de muletas 0-token), trava técnica anti-atalho (`P1->P2->Lint->P3->P4->Audited`).
- Séries/franquias: herança em 2 camadas (`series.redb` -> `project.redb`) com promoção de termos/vozes e trava inter-jogos.
- Direção criativa interativa: `project_scan` + `project_sample` (<3K tokens) permitem checar franquia/continuação e alinhar direção criativa com a usuária antes da Bíblia.
- Multi-agente e multi-provedor: MCP `stdio` + CLI JSON abertos para qualquer agente; papéis (`fast`, `writer`, `master`, `vision_ocr`, `image_edit`) alternam livremente entre API (Gemini/Batch/Cache, Anthropic/Cache, OpenAI, OpenAI-compat/Qwen/Ollama) e CLI direta (`claude`, `codex`, `gemini`, `agy`, custom).
- Extração nativa de texturas (substitui ETE): ISO9660/UDF, BIN+CUE Mode 2/2352, `game.toml` (`zlib`/`lzss`/`rle`), `TIM`, `TM2`/`TIM2` (CSM1 + alfa PS2 `0..128`), `DDS`/`PNG`/`TGA`/`BMP`/`WEBP`, carver genérico, dedup CLUT por silhueta, montagem/fatiamento de tiles.
- OCR 2 estágios: Estágio 0 pré-filtro 0-token -> Estágio 1 PaddleOCR ONNX/CTC local (CJK + rotação vertical) -> Estágio 2 recortes cirúrgicos para Qwen VL ou Gemini Vision -> ingestão direta em `project.redb` herdando Bíblia/Glossário.
- Recriação híbrida 3 camadas + Upscale Econômico Nano Banana 3 (`/upscale-nanobanana`): classificação `T1..T8` + `Skip3D` (reserva NB3 para 2D/UI/retratos/16:9 e manda 3D volumoso para Colab/local), amostra piloto 1/tipo, dedup exato+CLUT (escolhendo variante de maior contraste), chroma-key adaptativo zero-conflito (`Green`/`Magenta`/`Cyan`/`Blue`/`Luma`/`Opaque`), empacotamento em grade `1024×1024` (`4×4` -93,7%, `3×3` -88,9%, `2×2` -75%, `2-up` -50%, `1×1`, `16:9`), cache imutável BLAKE3 em `redb` (`cache_index.json`), orquestração em ondas `8–12` via `run_workflow` (1 wakeup/onda) ou AI Studio API com backoff, extração RGBA com despill + corte rígido `ATST` (`alpha < 20 -> 0`), propagação CLUT preservando luminância HD, medição `UV IoU`/`shift`/`uv_diff.png` e conferência HTML com alternador de fundo e zoom 1:1.
- Backup automático no Google Drive via Prisma: cliente Named Pipe `\\.\pipe\prisma-link-{SID}` (protocolo exato de `maliquem/Prisma`: usa `cap::BACKUP_PACK` quando presente ou `cap::SAVES` `SaveBackup` já existente no Prisma!) + gravação atômica `.tmp -> rename` na pasta monitorada do Prisma (`%APPDATA%\Prisma\backup\GameTranslation\`).

## 2. Arquitetura de Crates (7 crates)

| Crate | Responsabilidade |
| :--- | :--- |
| `crates/gt-core` | Banco ACID `redb` + `postcard` (`series.redb` + `project.redb`), tabelas de cenas, conhecimento, texturas, layouts, `atlas_jobs` e cache imutável `nb3_cache`, máquina de estados anti-atalho, estimador de custos. |
| `crates/gt-context` | Scanner paralelo (`rayon`), amostragem editorial `<3K` tokens, sync Markdown, compilador cirúrgico `aho-corasick`, Lint 0-token (VWF/tags/CJK/glossário/`slop_lint`/muletas), `vitality_report`. |
| `crates/gt-llm` | Backends HTTP (Gemini, Anthropic, OpenAI, OpenAI-compat/Qwen/Ollama) + Batch JSONL + CLIs (`claude`, `codex`, `gemini`, `agy`), Vision OCR (`invoke_vision_ocr`), AI Studio Nano Banana (`invoke_image_edit`), `run_scene_locked`, `shorten_vwf_overflows`. |
| `crates/gt-prisma` | Zip determinístico + BLAKE3 dedup, cliente Named Pipe `prisma-link-{SID}` (`cap::BACKUP_PACK` + `cap::SAVES` live Drive upload) e fallback atômico na pasta monitorada do Prisma. |
| `crates/gt-tex` | Decodificadores/codificadores `TIM`/`TM2`/`DDS`/PC, ISO9660/UDF + BIN+CUE Mode 2, `LZSS`/`RLE`/`Zlib`, carver, dedup CLUT (maior contraste), tiles, `cosmic-text`+`tiny-skia`, módulo `/upscale-nanobanana` (`T1..T8`, chroma zero-conflito, atlas `1024×1024`, ondas `run_workflow`, despill/ATST `<20`, `UV IoU`+`uv_diff.png`, propagação CLUT YCbCr/afim), conferência HTML/TSV, auditoria Colab HD e exportação Dual-Track 1×(4:3)/4×(16:9). |
| `crates/gt-ocr` | Pré-filtro 0-token (bordas/componentes), runtime dinâmico `onnxruntime.dll` (`libloading`) + CTC/rotação vertical CJK, escalonamento cirúrgico Estágio 2 (Qwen VL / Gemini Vision) e ingestão em `project.redb`. |
| `crates/gt-cli` | Binário único `gametrans.exe`: CLI `clap` + servidor MCP `stdio` JSON-RPC 2.0 (38 ferramentas) + `templates/{revisao_editorial.html,conferencia.html,fmv_review.html,fmv_align_worker.py}`. |

## 3. Fases e Estado

- **Fase 0 — Fundação & Ambiente [pronta]:** toolchain `stable-x86_64-pc-windows-gnullvm` (Rust 1.100.1 / LLVM 23) com `.cargo/config.toml` -> `x86_64-w64-mingw32-clang.exe` + `llvm-ar.exe`.
- **Fase 1 — MVP Literário CJK + Multi-Provedor + MCP [pronta]:** commit `d7ce8ea`; banco 2 camadas, compilador cirúrgico, Lint 0-token, multi-provedor API/CLI, HTML editorial, backup Prisma.
- **Fase 2 — Extração Nativa de Texturas + OCR 2 Estágios [pronta]:** `gt-tex` + `gt-ocr` + `tex_extract` + `tex_ocr_run` + testes unitários e E2E MCP.
- **Fase 3 — Recriação Híbrida + Conferência + Colab + Backup [pronta]:** `tex_recreate` (Tier 1/2/3), `tex_review_html`, `tex_review_import_tsv`, `tex_colab_pack` (upload leve + auditoria pós-Colab 0-token), skills `/ocr` e `/traducao` integradas.
- **Fase 4 — Prisma `prisma-link` Live + `/inserir-iso` Dual-Track & VWF [pronta]:** `gt-prisma` conectado ao pipe exato `\\.\pipe\prisma-link-{SID}` (usando `cap::SAVES` ao vivo hoje + `cap::BACKUP_PACK` futuro), `tex_export_pack` (Trilha A 1× fatiada/`TIM`/`TM2` + Trilha B 4× HD + backup automático Prisma), `vwf_shorten_overflows` e skill `/inserir-iso` integrada.

## 4. Contrato MCP (38 ferramentas)

- Projeto/Config (7): `series_init`, `project_init`, `project_scan`, `project_sample`, `project_status`, `cost_estimate`, `providers_config`.
- Conhecimento/Contexto (5): `bible_sync`, `glossary_upsert`, `glossary_promote_to_series`, `gold_samples_manage`, `scene_context_pack`.
- Tradução/Qualidade (5): `scene_next`, `scene_submit_step`, `text_lint`, `vitality_report`, `batch_run`.
- Texturas/OCR/Upscale NB3/Cenários/Colab (12): `tex_extract`, `tex_assemble`, `tex_disassemble`, `tex_classify`, `tex_ocr_run`, `tex_recreate` (`tier1_rust`/`tier1_batch`/`sdf_font`/`font_grid`/`tier2_aistudio`/`tier3_*`), `tex_upscale_plan`, `tex_upscale_run_wave`, `tex_upscale_ingest`, `tex_review_html`, `tex_review_import_tsv`, `tex_colab_pack`.
- Undub/FMV (4): `fmv_init`, `fmv_align` (Demucs `htdemucs` + Whisper `large-v3` fp16/`LayerNorm` fp32 + Silero VAD por blocos com fallback em áudio cru e recorte de suspeitas), `fmv_review_html` (preview WAV com `±0,1 s`, loop e `Omitir`), `fmv_apply_edits` (trava anti-sobreposição por frame + gate `approve=true` para exportar `fmv_index.json` e `.srt`).
- Revisão/Export/Inserir-ISO/Backup (5): `review_editorial_html`, `export_translation_pack`, `tex_export_pack`, `vwf_shorten_overflows`, `backup_sync`.
