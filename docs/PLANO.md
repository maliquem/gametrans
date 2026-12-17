# Plano — gametrans (c:\src\GameTranslation)

Serve: binário único puro Rust (`gametrans.exe`, release) com servidor MCP (47 ferramentas) + CLI para tradução literária CJK->EN/PT-BR, extração nativa de texturas (substituindo ETE + montagem VRAM 2D/TSV/JSON/probe + desmontagem verificada), classificação com isolamento de sprites (`tex_classify`), OCR 2 estágios (`ort load-dynamic`), upscale econômico Nano Banana 3 (`/upscale-nanobanana`), alinhamento/Undub de FMVs (`fmv_*`), inserção completa de texto ocidental em jogos orientais + QA visual `agy-vision` (`insert_qa_vision`) + empacotamento/verificação ISO9660/Mode 2/2352 (`insert_*`, `disc_pack`, `docs/REGRAS_INSERCAO_OCIDENTAL.md`), exportação em 3 trilhas (`1×` / `4×` / `16:9` Recomp) e backup automático no Google Drive via Prisma.
Estado: Fases 0–5 concluídas (incluindo Undub/FMV e inserção ocidental com perfis por jogo, `.tbl`/DTE/MTE, empacotamento de fontes e `disc_pack`).
Próximo passo: testar num jogo real a extração e exportação de texturas, a montagem do disco e o ciclo de backup e restauração. Projeto extraído antes de 2026-12-15 precisa de `tex_extract` de novo.

## 1. Decidido (decisão dela, 2026-12-13)

Para preparar a bíblia, revisar diálogos e comparar versões, consulte o [guia de qualidade editorial](QUALIDADE_EDITORIAL.md).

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
| `crates/gt-context` | Scanner paralelo (`rayon`), amostragem editorial `<3K` tokens, sync Markdown, compilador cirúrgico `aho-corasick`, Lint 0-token (VWF com `tracking`/`kerning`/`tag_widths`, tags ignoradas, leaks orientais, glossário, `slop_lint`, muletas), `vitality_report` e motor `insert/` (perfis `.gametrans/insertion_profile.toml` com herança de série + 8 presets + quirks, codec UTF-8/UTF-16/Shift-JIS/EUC-JP/GBK/GB18030/Big5/EUC-KR/Win-1252/ASCII/Thingy `.tbl`/DTE/MTE + escapes brutos + round-trip, normalização tipográfica/fullwidth/diacríticos, word-wrap pixel/char/balanceado/paginado, regras SOV->SVO e patcher declarativo `fixed_slots`/`pointer_table`/`length_prefixed`/`json_map`). |
| `crates/gt-llm` | Backends HTTP (Gemini, Anthropic, OpenAI, OpenAI-compat/Qwen/Ollama) + Batch JSONL + CLIs (`claude`, `codex`, `gemini`, `agy`), Vision OCR (`invoke_vision_ocr`), AI Studio Nano Banana (`invoke_image_edit`), `run_scene_locked`, `shorten_vwf_overflows`. |
| `crates/gt-prisma` | Zip determinístico + BLAKE3 dedup, cliente Named Pipe `prisma-link-{SID}` (`cap::BACKUP_PACK` + `cap::SAVES` live Drive upload) e fallback atômico na pasta monitorada do Prisma. |
| `crates/gt-tex` | Decodificadores/codificadores `TIM`/`TM2`/`DDS`/PC, ISO9660/UDF + BIN+CUE Mode 2, `disc_write` (rebuilder streaming ISO9660/Mode 2/2352 preservando Form 2 bruto, ECMA-130 EDC/ECC P-Q, MSF BCD, Path Tables L/M, trava `fixed_lba_files`), `font_pack` (atlas TrueType + larguras VWF tight + tiles `1/2/4/8bpp`), `LZSS`/`RLE`/`Zlib`, carver, dedup CLUT, tiles, `cosmic-text`+`tiny-skia`, módulo `/upscale-nanobanana`, conferência HTML/TSV, auditoria Colab HD e exportação Dual-Track. |
| `crates/gt-ocr` | Pré-filtro 0-token (bordas/componentes), runtime dinâmico `onnxruntime.dll` (`libloading`) + CTC/rotação vertical CJK, escalonamento cirúrgico Estágio 2 (Qwen VL / Gemini Vision) e ingestão em `project.redb`. |
| `crates/gt-cli` | Binário único `gametrans.exe`: CLI `clap` + servidor MCP `stdio` JSON-RPC 2.0 (47 ferramentas) + `templates/{revisao_editorial.html,conferencia.html,fmv_review.html,fmv_align_worker.py}` + `docs/REGRAS_INSERCAO_OCIDENTAL.md` embutido + ponte `agy-vision` (`vision_ops.rs`). |

## 3. Fases e Estado

- **Fase 0 — Fundação & Ambiente [pronta]:** toolchain `stable-x86_64-pc-windows-gnullvm` (Rust 1.100.1 / LLVM 23) com `.cargo/config.toml` -> `x86_64-w64-mingw32-clang.exe` + `llvm-ar.exe`.
- **Fase 1 — MVP Literário CJK + Multi-Provedor + MCP [pronta]:** commit `d7ce8ea`; banco 2 camadas, compilador cirúrgico, Lint 0-token, multi-provedor API/CLI, HTML editorial, backup Prisma.
- **Fase 2 — Extração Nativa de Texturas + OCR 2 Estágios [pronta]:** `gt-tex` + `gt-ocr` + `tex_extract` + `tex_ocr_run` + testes unitários e E2E MCP.
- **Fase 3 — Recriação Híbrida + Conferência + Colab + Backup [pronta]:** `tex_recreate` (Tier 1/2/3), `tex_review_html`, `tex_review_import_tsv`, `tex_colab_pack` (upload leve + auditoria pós-Colab 0-token), skills `/ocr` e `/traducao` integradas.
- **Fase 4 — Prisma `prisma-link` Live + `/inserir-iso` Dual-Track & VWF [pronta]:** `gt-prisma` conectado ao pipe exato `\\.\pipe\prisma-link-{SID}` (usando `cap::SAVES` ao vivo hoje + `cap::BACKUP_PACK` futuro), `tex_export_pack` (Trilha A 1× fatiada/`TIM`/`TM2` + Trilha B 4× HD + backup automático Prisma), `vwf_shorten_overflows` e skill `/inserir-iso` integrada.
- **Fase 5 — Inserção Ocidental em Jogos Orientais + `disc_pack` [pronta]:** `gt-context/src/insert/*`, `gt-tex/src/{font_pack,disc_write}.rs`, `gt-cli/src/insert_ops.rs`, `docs/REGRAS_INSERCAO_OCIDENTAL.md` (decisão dela, 2026-12-15); 6 novas ferramentas MCP/CLI + integração em `text_lint` e `scene_context_pack`. UDF puro sem PVD no setor 16 fica como limite explícito (`shortcut:` em `disc_write.rs`).

## 4. Contrato MCP (47 ferramentas)

- Projeto/Config (7): `series_init`, `project_init`, `project_scan`, `project_sample`, `project_status`, `cost_estimate`, `providers_config`.
- Conhecimento/Contexto (5): `bible_sync`, `glossary_upsert`, `glossary_promote_to_series`, `gold_samples_manage`, `scene_context_pack`.
- Tradução/Qualidade (6): `editorial`,  `scene_next`, `scene_submit_step`, `text_lint`, `vitality_report`, `batch_run`.
- Texturas/OCR/Upscale NB3/Cenários/Colab (12): `tex_extract`, `tex_assemble`, `tex_disassemble`, `tex_classify`, `tex_ocr_run`, `tex_recreate` (`tier1_rust`/`tier1_batch`/`sdf_font`/`font_grid`/`tier2_aistudio`/`tier3_*`), `tex_upscale_plan`, `tex_upscale_run_wave`, `tex_upscale_ingest`, `tex_review_html`, `tex_review_import_tsv`, `tex_colab_pack`.
- Undub/FMV (4): `fmv_init`, `fmv_align` (Demucs `htdemucs` + Whisper `large-v3` fp16/`LayerNorm` fp32 + Silero VAD por blocos com fallback em áudio cru e recorte de suspeitas), `fmv_review_html` (preview WAV com `±0,1 s`, loop e `Omitir`), `fmv_apply_edits` (trava anti-sobreposição por frame + gate `approve=true` para exportar `fmv_index.json` e `.srt`).
- Inserção Ocidental & Disco (7): `insert_init` (cria/valida `.gametrans/insertion_profile.toml` com 8 presets + `series_profile` + `regras_insercao.md`), `insert_rules` (regras, quirks e detector de riscos: PT-BR em Shift-JIS, tategaki, SOV->SVO, fonte fixa, FMV pendente), `insert_font_plan` (auditoria de glifos, sugestões DTE/MTE, remap `.tbl`, atlas PNG + `font_widths.json` + tiles `1/2/4/8bpp`), `insert_prepare` (normalização, validação completa, wrap/paginação, encode + round-trip, gates e `prepared_<lang>.json`), `insert_apply` (aplica `fixed_slots`/`pointer_table`/`length_prefixed`/`json_map` com compressão `zlib`/`lzss`/`rle`, proteção de fonte limpa e releitura), `insert_qa_vision` (ponte `agy-vision` `av-l10n` sobre `.gametrans/vision/qa_ledger.redb`: `plan`/`check`/`run_scene`/`run_batch`/`status`/`waive`/`gallery`/`ocr_status`), `disc_pack` (`inspect`/`rebuild`/`verify`/`xdelta` para ISO9660 e PS1 `MODE2/2352`, com gate anti-atalho `agy-vision` antes do `.xdelta`).
- Revisão/Export/Inserir-ISO/Backup (6): `review_editorial_html`, `export_translation_pack`, `tex_export_pack`, `vwf_shorten_overflows`, `backup_sync`, `backup_restore`.

## 5. Garantias (revisão de 2026-12-15)

- Custo: `batch_run`, `vwf_shorten_overflows`, OCR Estágio 2, `tier2_aistudio` e onda `aistudio_api` recusam rodar com API paga até `gametrans estimate --approve` (MCP: `cost_estimate` com `approve=true`).
- Custo: papéis por CLI ou locais não pedem aprovação.
- Custo: a aprovação vale para os modelos pagos configurados naquele momento; modelo novo pede outra aprovação, cena nova não.
- Texturas: `native_missing` e `warning` em `tex_export_pack` listam as que saíram sem `.tim`/`.tm2`.
- API: limite de 600 s por chamada; até 4 tentativas em 408, 429, 5xx ou falha de conexão, respeitando `Retry-After` até 60 s.
- API: chamada que passou do tempo não é repetida, porque pode já ter sido cobrada.
- `batch_run`: cena que falha vai para `failed_scenes` e para o fim da fila; o lote segue.
- `batch_run`: para cedo (`stopped_early`) só quando o provedor está indisponível (sem chave, sem rede, cota, recusa).
- `batch_run`: cena à espera de voto dela aparece em `awaiting_user_decision` e não ocupa o limite.
- Texto auditado que muda: rascunho, lint e auditoria vão para o histórico; `editorial` com `action=previous` devolve o rascunho anterior.
- `vwf_shorten_overflows`: `review_again` lista as cenas aprovadas que mudaram.
- OCR: layouts já lidos são pulados, mesmo depois de extrair de novo; `force=true` relê e paga de novo.
- OCR: cada leitura paga é salva na hora.
- Exportação (decisão dela, 2026-12-15): `export_translation_pack` leva só cenas revisadas ou auditadas; `left_out` lista as outras; `include_drafts=true` (CLI: `--include-drafts`) inclui tudo.
- Conferência de texturas: o TSV tem a coluna `imagem`; linha sem ela, de imagem que mudou ou de outro idioma vai para `ignored_rows`.
- Backup `full`: pasta `.gametrans` inteira, documentos, `dist` e série.
- Backup `textures`: banco e tudo o que foi pago ou traduzido em `.gametrans/textures`; fica fora só o que `tex_extract` e `tex_upscale_plan` recriam (`atlas_inputs`/`inputs`).
- Backup: o zip é relido e comparado por BLAKE3 antes de valer.
- `backup_restore`: confere o pacote e desempacota só em pasta nova ou vazia; o banco guarda caminhos absolutos, então o projeto precisa voltar à pasta de origem.
- Opções ligadas por padrão na CLI aceitam `=false` (ex.: `--auto-backup=false`).

## 6. Refinamentos Multi-Agente & Qualidade Editorial (2026-12-15)

- **Continuidade ativa por padrão:** `route_context` propaga `approved_memory` automaticamente entre cenas do mesmo arquivo/arco mesmo sem `editorial.parents` explícito, e `PrevSceneTail` entrega também as últimas falas traduzidas (`translated_last_lines`) da cena anterior.
- **Metadados estruturados PT-BR:** `pt_register_policy` em `BibleData`, `grammatical_gender` e `uses_pt_oral_reductions` em `VoiceProfile`, e `pt_address_pronoun` em `RelationEdge` (com decodificadores `postcard` retrocompatíveis em `series.redb` e `project.redb`).
- **Orquestração multi-agente sem colisão:** `gametrans mcp --profile <full|editorial|textures|fmv|insert>`, pool `Arc<Database>` em sessão MCP + retry anti-lock, leases atômicos (`agent_id` + `lease_secs`) e pull em lote (`limit`) em `scene_next`, e sync debounced de `inventario.md`.
- **Ciclos fechados (TSV Editorial & Batch JSONL):** `review_editorial_html` com decisão por idioma (`en`/`pt-BR`), hash anti-stale `draft_hash` e importação via `import_tsv_path` / `gametrans review-import-tsv` / `editorial(action=import_tsv)`; `batch_run(mode=import_jsonl)` ingerindo respostas Gemini, Anthropic e OpenAI Batch API pelas travas anti-atalho.
- **Lint unificado, OCR tight, MATTR e prefixo cacheável:** `lint_scene` aplica diretamente `InsertionProfile` (`ordered_tags`, `max_bytes`, `speaker_line_cost`, `.tbl`, `page_token`), case-folding Unicode completo em PT-BR e verificação de `CallbackEntry`; `gt-ocr` usa `b.w` da `TextBBox`; `scanner` fatia arquivos planos `>40` linhas; `vitality_report` remove tags e calcula `mattr_100`; `editorial::track` reabre seletivamente apenas o idioma alterado; `prompts` posicionam `GAME BIBLE CORE` no prefixo estático e `Step 3` escala para `writer` + paridade EN/PT-BR em `is_key_scene`.
