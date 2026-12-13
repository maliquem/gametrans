# Plano — gametrans (c:\src\GameTranslation)

Serve: binário único Rust (`gametrans`) com servidor MCP + CLI para auxiliar agentes na tradução CJK->EN/PT-BR, extração nativa de texturas, OCR 2 estágios, recriação híbrida e backup automático no Google Drive via Prisma.
Estado: Fases 0 e 1 concluídas e validadas (`gametrans.exe` 7,07 MB release, 8/8 testes verdes, MCP registrado, skill `/traducao` integrada).
Próximo passo: Fase 2 — `crates/gt-tex` (extrator nativo ISO/BIN+CUE/TIM/TM2/CLUT/DDS/carver + dedup + tiles) e `crates/gt-ocr` (PaddleOCR ONNX CJK/vertical + crops Estágio 2) (seção 3.2).

## 1. Decidido (decisão dela, 2026-12-13)

- Banco e stack pura Rust (decisão dela, 2026-12-13): priorizar tecnologias modernas, rápidas e leves 100% Rust — banco embarcado ACID `redb` (single-file `.redb`, copy-on-write B-trees, zero C/SQLite), serialização binária `postcard`, hash `blake3`, busca SIMD `aho-corasick`+`memchr`, TLS `rustls`, paralelismo `rayon`+`tokio`, edição Rust 2024.
- Nome e formato: workspace Rust em `c:\src\GameTranslation`, binário único `gametrans.exe` (CLI `clap` + MCP `stdio`).
- Escopo de idiomas: origem CJK (`ja`, `zh`, `ko`) -> destino exclusivo `en` (primário) e `pt-BR`, em paralelo direto do original (sem cascata).
- Nível editorial: fidelidade estrita à intenção + elevação literária natural (combater secura CJK), DNA único por jogo (`style_profile.toml` + Cenas-Farol), anti-monotonia (`beats`/temperatura por cena) e anti-clichê (`slop_lint` + repetição de muletas 0-token).
- Séries/universos compartilhados: herança em 2 camadas (`series.db` + `biblia_serie.md`/`glossario_serie.md` -> `project.db`), com promoção de termos e trava inter-jogos.
- Direção criativa interativa: após `project_scan`, gera pacote de amostragem editorial para o agente checar franquia/continuação e alinhar direção com a usuária antes de congelar Bíblia e Cenas-Farol.
- Multi-agente e multi-provedor: MCP/CLI aberto para qualquer agente (Antigravity, Claude Code, Codex, Gemini CLI); papéis (`fast`, `writer`, `master`, `vision_ocr`, `image_edit`) rodam por crédito de API (Gemini/Batch/Cache, Anthropic/Batch, OpenAI/Batch, OpenAI-compat/Qwen/Ollama) ou direto por CLI (`claude`, `codex`, `gemini`, `agy`, custom).
- Extração de texturas: 100% nativa em Rust (substituindo o ETE perdido no HD); importação de manifestos ETE antigos só como fallback opcional.
- OCR: Estágio 1 PaddleOCR ONNX local (`ort`, 0 tokens, CJK/vertical) + Estágio 2 configurável (Qwen VL ou Gemini Vision só em crops difíceis).
- Recriação de texturas: híbrido em 3 camadas — Render tipográfico Rust 0-token -> AI Studio Image API (lotes) + ponte MCP Nano Banana do Antigravity (peças-chave).
- Backup automático no Google Drive: via Prisma (`maliquem/Prisma`) ao fechar packs de texturas e tradução; canal principal via pipe `prisma-link` (`cap::BACKUP_PACK`), fallback automático na pasta monitorada pelo Backup do Prisma ("sempre que tiver algo novo").
- Skill `/traducao`: será atualizada após o MVP + registro MCP para invocar `gametrans` automaticamente.
- Ordem de entrega: faseado F0 -> F1 -> F2 -> F3 -> F4.

## 2. Arquitetura de Crates

| Crate | Responsabilidade |
| :--- | :--- |
| `crates/gt-core` | Banco embarcado puro Rust `redb` + `postcard` (`series.redb` + `project.redb`), máquina de estados anti-atalho (`P1->P2->Lint->P3->P4->Global`), callbacks, `locked_by_user`, estimador de custos (API Padrão/Batch vs. CLI). |
| `crates/gt-context` | Scanner paralelo (`rayon`), pacote de amostragem editorial, Bíblia/Glossário/Vozes/Relações por arco + sync Markdown, Cenas-Farol, compilador cirúrgico (`aho-corasick` + `prev_scene_tail` + `callbacks`), lint 0-token (tags, VWF px, glifos, sobras CJK, glossário, `slop_lint`, muletas em janela deslizante, relatório de vitalidade). |
| `crates/gt-llm` | Trait `ProviderBackend`, HTTP (`reqwest`) Gemini/Anthropic/OpenAI/OpenAI-compat (Standard, Batch, Context Cache), runner CLI (`claude`, `codex`, `gemini`, `agy`, custom), prompts CJK (`ja`/`zh`/`ko`) -> `en`/`pt-BR` com `invariants` e `beats`. |
| `crates/gt-prisma` | Empacotamento determinístico (SHA-256 digest + zip), fallback pasta monitorada do Prisma (F1) e cliente Named Pipe `prisma-link` (`cap::BACKUP_PACK`, F4). |
| `crates/gt-tex` | F2/F3: leitura ISO/BIN+CUE/dumps, decodificadores `TIM`/`TM2`/`CLUT`/`PNG`/`TGA`/`DDS`, carver, dedup CLUT, tiles, render `tiny-skia`+`cosmic-text`, RGBA/alfa PS2, HTML/TSV, auditoria pós-Colab. |
| `crates/gt-ocr` | F2: pré-filtro 0-token, PaddleOCR ONNX (`ort`), recorte de crops e escalonamento Estágio 2. |
| `crates/gt-cli` | Binário único `gametrans.exe`: CLI `clap`, servidor MCP `stdio` JSON-RPC 2.0, `setup-mcp`, gerador HTML editorial (`templates/revisao_editorial.html`). |

## 3. Fases e Estado (Falta)

### 3.0 Fase 0 — Fundação & Ambiente [pronta]
- Toolchain `stable-x86_64-pc-windows-gnullvm` (Rust 1.100.1 / LLVM 23) com `.cargo/config.toml` apontando para `x86_64-w64-mingw32-clang.exe` + `llvm-ar.exe` (`retcomm` LLVM-MinGW UCRT).
- Descartado: `x86_64-pc-windows-gnu` (GNU `ld.exe` causou `0xc0000005` na tabela de imports com `windows-sys`/`schannel`).

### 3.1 Fase 1 — MVP Literário CJK + Multi-Provedor + MCP [pronta]
- Entregue: `gt-core` (`redb` 2.6 + `postcard` + `blake3`, `SeriesDb` + `ProjectDb`, trava anti-atalho `P1->P2->Lint->P3->P4->Audited`, `cost_estimate`), `gt-context` (`scan`, amostragem editorial, sync Markdown, compilador cirúrgico `aho-corasick`, `lint` 0-token VWF/tags/CJK/glossário/`slop_lint`/muletas, `vitality_report`), `gt-llm` (APIs Gemini/Anthropic/OpenAI/OpenAI-compat + Batch JSONL + CLIs `claude`/`codex`/`gemini`/`agy`, prompts CJK->EN/PT-BR), `gt-prisma` (zip BLAKE3 + detecção pipe `prisma-link` + fallback atômico pasta Prisma), `gt-cli` (`gametrans.exe` CLI + servidor MCP 20 ferramentas + `setup-mcp` + `templates/revisao_editorial.html`).
- Medido: `cargo test --workspace` 8/8 passed (10 suítes, 3,74s, 0 warnings); `gametrans.exe` release = 7,07 MB em `C:\Users\raissa\.cargo\bin\gametrans.exe`.
- Integração: registrado em `C:\Users\raissa\.gemini\config\mcp_config.json` e invocado automaticamente pela skill `C:\Users\raissa\.gemini\config\plugins\agy-toolkit\skills\traducao\SKILL.md`.

### 3.2 Fase 2 — Extração Nativa de Texturas + OCR 2 Estágios [pendente]
- `gt-tex` (extrator): ISO9660/UDF, BIN+CUE Mode 2/2352, `TIM`, `TM2`/`TIM2` (deswizzle GS + alfa PS2 `0..128`), `CLUT`, `PNG`/`TGA`/`DDS`, carver, `manifest_texturas.json`, dedup silhueta/CLUT, montagem/fatiamento de tiles.
- `gt-ocr`: pré-filtro 0-token, PaddleOCR ONNX (`ort`, CJK/vertical), crops + Estágio 2 (Qwen VL / Gemini Vision).

### 3.3 Fase 3 — Recriação Híbrida + Conferência + Backup Automático [pendente]
- `gt-tex` (recriação): render tipográfico Rust (`tiny-skia` + `cosmic-text`), AI Studio Image API (Nano Banana), fila MCP para Nano Banana nativo, recuperação RGBA/anti-halo/alfa PS2, propagação CLUT, HTML/TSV (`templates/conferencia.html`), auditoria pós-Colab e disparo de backup ao fechar pack de texturas.

### 3.4 Fase 4 — Extensão `prisma-link` no Prisma + `/inserir-iso` [pendente]
- Adicionar `cap::BACKUP_PACK` em `maliquem/Prisma` (`crates/prisma-link`, `src/link.rs`, `src/backup/`) e ligar em `gt-prisma`.
- Exportação Trilha A (1× fatiado/CLUT/alfa PS2) + Trilha B (4× HD RGBA) e loop de encurtamento automático VWF.

## 4. Contrato MCP (Fase 1)

Ferramentas implementadas na Fase 1 (JSON compacto, zero dump bruto):
- Projeto/Config: `project_init`, `series_init`, `project_scan`, `project_sample`, `project_status`, `cost_estimate`, `providers_config`
- Conhecimento/Estilo: `bible_sync`, `glossary_upsert`, `glossary_promote_to_series`, `gold_samples_manage`, `scene_context_pack`
- Tradução/Qualidade: `scene_next`, `scene_submit_step`, `text_lint`, `vitality_report`, `batch_run`
- Revisão/Export/Backup: `review_editorial_html`, `export_translation_pack`, `backup_sync`
