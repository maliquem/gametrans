# Regras de Inserção de Texto Ocidental em Jogos Orientais (gametrans)

Serve: guia e checklist técnico oficial do `gametrans` para inserir idiomas ocidentais (EN, PT-BR e variantes latinas) em jogos orientais (JA, ZH, KO) respeitando as particularidades de cada jogo.
Estado: ativo e integrado às 7 ferramentas MCP/CLI (`insert_init`, `insert_rules`, `insert_font_plan`, `insert_prepare`, `insert_apply`, `insert_qa_vision`, `disc_pack`), além de `text_lint` e `scene_context_pack`.
Próximo passo: rodar `insert_init --preset <plataforma>` antes da tradução, preencher `[game].quirks`, `[boxes.*]` e `[encoding]` em `.gametrans/insertion_profile.toml`, e só gerar patch final com `insert_prepare` (`gate_passed=true`).

## 1. Regra-mãe e ordem do fluxo

1. Nunca alterar a ROM, ISO, BIN+CUE ou arquivo limpo original; gravar sempre em saída separada (validado por `insert_apply` e `disc_pack`).
2. Capturar particularidades antes de traduzir: rodar `insert_init --preset <nome>` e `insert_rules` para que `text_lint` e `scene_context_pack` já apliquem tags ignoradas, charset, largura e quirks durante a tradução.
3. Ordem obrigatória: `insert_init` -> `insert_rules` -> (tradução P1..P3) -> `insert_font_plan` -> `insert_prepare` -> `vwf_shorten_overflows` (se houver estouro) -> `insert_apply` (ou adaptador fino do jogo consumindo `prepared_<lang>.json`) -> `disc_pack rebuild` -> `disc_pack verify` -> `insert_qa_vision` (`plan` -> `check` / `run_scene` / `run_batch` -> `gallery`) -> `disc_pack xdelta`.
4. Particularidades críticas ficam em `[[game.quirks]]` com `severity = "critical"`; enquanto `verified = false`, `insert_prepare` bloqueia o gate de entrega (`gate_passed = false`).
5. Franquias herdam um perfil comum via `series_profile = "../_series/<serie>/insertion_profile.toml"`; o jogo sobrescreve apenas o que muda (quirks são unidos por `id`).

## 2. Escolha de ROM base, direção e encoding

- **ROM base (`base_rom_region`):** preferir `us`/`eu` para retradução/PT-BR quando existir (fonte VWF/ASCII e caixas já preparadas; aplicar Undub JP por cima). Usar `jp` apenas quando exclusivo do Japão ou se a versão ocidental perdeu conteúdo estrutural.
- **Direção (`writing_direction`):** jogos com texto vertical (`vertical_rl` / tategaki) não aceitam texto ocidental horizontal sem patch de renderização ou rotação de glifos 90°; registrar como quirk `critical`.
- **Shift-JIS / EUC-JP / GBK / Big5 / EUC-KR vs. PT-BR:** Shift-JIS não possui acentos do português (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`). Nunca deixar `diacritics = "strip"` em silêncio — ou remarcar slots ociosos de kanji em `.tbl` + injetar glifos via `insert_font_plan`, ou usar `diacritics = "error"` até concluir a fonte.
- **Fullwidth vs. Halfwidth (`width_mode`):** motores JP puros de PS1/PS2/Saturn frequentemente só desenham Shift-JIS 2 bytes (`to_fullwidth`, `Ａ-Ｚ０-９`). Mesmo em jogos com VWF no diálogo, telas de **Memory Card / Save / BIOS** costumam exigir Shift-JIS fullwidth (`[boxes.save_slot]`).
- **Tabela customizada (`.tbl`):** formato Thingy/Atlas (`HEX=CHAR`, `*HEX=\n`, `/HEX=<END>`, multi-byte para DTE/MTE). Escapes brutos suportados: `[RAW:XXXX]`, `{RAW:XXXX}`, `[U+XXXX]`.
- **Zero corrupção silenciosa:** todo caractere fora do encoding ou de `allowed_charset` falha `UNMAPPED_GLYPH` / `FONT_MISSING_GLYPH`; nunca substituir caractere desconhecido por espaço.
- **Round-trip obrigatório:** toda string codificada passa por `encode -> decode` e checagem de terminador embutido (`forbid_embedded_terminator`) e bytes proibidos (`forbidden_bytes`, ex.: lead bytes de opcode ou `0x00`/`0xFF`).

| Preset | Plataforma | Encoding padrão | Alinhamento | Pontos de atenção |
| :--- | :--- | :--- | :--- | :--- |
| `ps1_sjis_jp` | PS1 (JP) | `shift_jis` (`to_fullwidth`) | 4 B | VWF/halfwidth, acentos PT-BR, save fullwidth, Mode 2/2352, LBA |
| `ps1_custom_tbl` | PS1 (`.tbl`) | `tbl` (`u16`) | 4 B | `.tbl` + `font_widths.json`, Form 2 XA/IKI bruto, EDC/ECC |
| `ps2_sjis_iso` | PS2 (JP) | `shift_jis` | 16 B | Acentos PT-BR em TM2 (alfa `0..128`), ISO9660/UDF, LBA |
| `ps2_utf8_iso` | PS2 | `utf8` | 16 B | Alfa TM2 `0..128`, ISO9660/UDF, UDF puro exige escritor futuro |
| `retro_8_16bit` | NES/SNES/MD/GBA/PCE | `tbl` (`u8`) | 1 B | Expansão 1,5–3×, DTE/MTE, bancos de ROM, 1/2/4bpp |
| `handheld_nds_psp` | NDS/PSP | `utf8` | 4 B | Caixa estreita (`~220 px`), checar Shift-JIS/UTF-16 por jogo |
| `pc_utf8` | PC/Unity/Unreal/VN | `utf8` | 1 B | JSON/CSV/PO, acentos nativos, soft-wrap ou quebra manual |
| `custom` | Outro | `utf8` | 1 B | Base limpa para preencher manualmente |

## 3. Normalização tipográfica (Ocidental -> fonte do jogo)

- Remover invisíveis (`U+200B..U+200D`, `U+FEFF`, `U+00AD`) e converter `NBSP` (`U+00A0`) em espaço comum.
- Dobrar aspas tipográficas (`‘’` -> `'`, `“”` -> `"`), travessões (`—` -> `--` ou `-`, `–` -> `-`) e reticências (`…` -> `...`) fora de tags quando a fonte não os tiver.
- Converter pontuação CJK (`「」『』、。！？・　【】〜`) respeitando `allow_eastern_chars` (ex.: manter `「`, `・`, `▼`, `○×△□` quando usados pela engine).
- Manter tags intactas durante `replace_map`, `strip_diacritics` e conversão fullwidth/halfwidth (`%s`, `{COLOR:01}`, `<VAR0>` nunca viram fullwidth).
- Overrides por idioma vão em `[normalization.by_lang."pt-BR"]` e por contexto em `[boxes.<nome>]` (`width_mode_override`, `diacritics_override`, `encoding_override`).
- Bloquear sobras orientais com `RESIDUAL_EASTERN_CHAR` (Hiragana, Katakana half/fullwidth, Kanji/Hanzi, Hangul/Jamo, pontuação CJK e ASCII fullwidth inesperado).

## 4. Tags, placeholders e ordem SOV -> SVO

- Japonês/coreano (SOV) frequentemente inverte a ordem de argumentos ao ir para EN/PT-BR (SVO): `%sを%d個` vs. `Pegou %d %s`. Se o placeholder **não** for indexado (`%s`, `%d`, `<VAR>`), listá-lo em `[tags].ordered_tags`; `TAG_ORDER_CHANGED` evita crash/troca de tipo em `printf` e scripts.
- Declarar pares balanceados em `[tags].paired_tags` (ex.: `["{COLOR:*}", "{/COLOR}"]`).
- Declarar âncoras em `leading_tags` / `trailing_tags` (ex.: `<START0>`, `<END>`, `{SPK:*}`).
- Declarar tags de layout livres em `ignored_tags` (ex.: `{PAGE}`, `<LINE>`) para não disparar `TAG_MISMATCH` ao repaginar.
- Orçar largura real de variáveis e ícones inline em `var_widths_px`, `default_var_px` e `icon_widths_px` (nunca assumir `0 px` para `<VAR0>` ou `<FIRE>`).
- Detectar escapes literais vazados (`\n`, `\r`, `\t`) com `forbid_literal_escapes = true` e espaços de borda em fragmentos concatenados (`preserve_edge_whitespace = true`).

## 5. Expansão de texto, quebra de linha e caixas

- Texto ocidental expande tipicamente `1,5×–3,0×` sobre CJK; nunca quebrar palavra no meio como CJK.
- Separar contextos em `[boxes.*]`: `dialogue`, `cutscene`, `menu`, `item`, `skill`, `battle`, `save_slot`, `subtitle`.
- Descontar linha de nome do falante (`speaker_line_cost`) e recuo de aspas/retrato (`quote_indent_px`) na primeira página/linha.
- Usar `wrap.mode = "auto_px"` com `font_widths.json` (suporta `tracking_px`, `kerning` e `tag_widths_px`) ou `"auto_chars"` em fonte monoespaçada. Ativar `prefer_balanced = true` para evitar linhas órfãs em diálogos/legendas.
- **Falas dubladas / menus / escolhas:** manter `can_add_pages = false` para não dessincronizar áudio, temporizadores de espera ou cursor de escolha.
- **Caixas dinâmicas (ex.: LoD, VP):** consumir `box_w_px`, `box_h_px`, `max_line_px`, `max_line_chars` e `line_count` emitidos em `prepared_<lang>.json` para atualizar cabeçalhos/argumentos `OP_PUSH` **sem inserir ou remover instruções de bytecode** (preservando 100% dos offsets de jump).
- **Mitigação de espaço:** 1) `vwf_shorten_overflows` (encurta só linhas estouradas); 2) `deduplicate = true` em `[[targets]]`; 3) DTE/MTE sugerido por `insert_font_plan`; 4) realocação em `regions` livres ou `allow_append = true`; 5) VWF/fonte condensada.

## 6. Fontes e injeção de glifos (`insert_font_plan`)

- Auditar frequência real de caracteres do corpus traduzido (EN + PT-BR + opcional ES/FR) antes de editar a fonte.
- `generate_remap = true` atribui glifos ausentes a slots ociosos do `.tbl` ou à faixa `start_hex..end_hex` e gera `remapped.tbl` + `glyph_remap.json`.
- `render_atlas = true` gera grade RGBA TrueType, mede larguras reais (tight bounding box + `advance_pad_px`) em `font_widths.json` e empacota tiles brutos `1bpp`/`2bpp`/`4bpp`/`8bpp` (`msb_first` configurável) em `atlas.bin`.
- Em PS1 (`TIM`) e PS2 (`TM2`), respeitar transparência (índice 0) e escala de alfa PS2 (`0..128`).

## 7. Reinserção binária e adaptadores por jogo

- **Declarativo (`insert_apply`):** suporta `fixed_slots`, `pointer_table` (`u16/u24/u32/i32` LE/BE, `file_start`/`table_start`/`pointer_self`/`table_end`, `shift`, `bias`, `or_mask`, `stride`, `size_field`), `length_prefixed` (`u8/u16/u32`) e `json_map` (`flat`/`nested`).
- **Compressão:** `none`, `zlib`, `lzss`, `rle` (PackBits) com round-trip obrigatório e trava `max_compressed_size`.
- **Fala sem tradução:** o texto original dela fica no lugar e o espaço não é reaproveitado, nem por outro `[[targets]]` do mesmo arquivo.
- **Vários `[[targets]]` com a mesma saída:** são aplicados em sequência sobre o mesmo arquivo; precisam ter a mesma origem, compressão e tipo, e um filtro não pode deixar um deles de fora.
- **Ordem dos slots:** segue a ordem do arquivo de slots, não a alfabética.
- **Texturas `TIM`/`TM2`:** a exportação troca só os pixels no arquivo original, mantendo posição na VRAM, paletas, registros e tamanho. Projeto extraído antes de 2026-12-15 precisa rodar `tex_extract` de novo.
- **Segurança:** `reserved_ranges` bloqueia sobreposição com código/dados; `allow_append` respeita `max_file_size`; todo ponteiro/slot gravado passa por releitura obrigatória (`verified_readback`).
- **Engines proprietárias (ex.: BPE/MRG do LoD, SLZ/bytecode do VP):** registrar comando/notas em `[hook]` (apenas metadado; não executado automaticamente) e fazer o script fino do jogo ler `prepared_<lang>.json` + `report.json` (`gate_passed == true`).

## 8. Imagem de disco, Undub/FMV e patch (`disc_pack`)

- `disc_pack inspect`: lista geometria (`ISO_2048` / `MODE2/2352`), arquivos, LBA, tamanho, setores e flag Form 2.
- `disc_pack rebuild`: preserva setores Form 2 (XA/STR/IKI) bit-a-bit, desloca subdiretórios intercalados atualizando `.`/`..` e Path Tables L/M, trava `fixed_lba_files`, respeita `preserve_sector_count`, regenera MSF BCD + EDC + ECC P/Q em Mode 2/2352 e gera `.cue`.
- `disc_pack rebuild`: arquivos que dividem setores continuam dividindo; trocar só um deles é recusado. Arquivo vazio não ocupa setor.
- `disc_pack rebuild`: com faixa de áudio na imagem, recusa deslocar setores ou gerar `.cue`; com música em arquivos separados, recusa gerar `.cue`.
- `disc_pack rebuild`: `--generate-cue=false` e `--preserve-sector-count=false` valem mais que o perfil.
- `disc_pack verify`: confere 100% dos setores Mode 2 (sync, MSF, modo, subheader duplicado, EDC, ECC P/Q), limites ISO9660, `fixed_lba_files` e paridade bit-a-bit de `raw_unchanged_files` (suporta `*`, ex.: `XA/*`, ignorando apenas o cabeçalho MSF quando realocado).
- **FMV / Undub:** se existir `.gametrans/fmv/manifest.json`, `insert_prepare` exige `approved = true` (`fmv_apply_edits --approve`). Nunca pular `line_id` renumerando; pular entradas `skip: true`.
- `disc_pack xdelta`: executa o gate anti-atalho via `agy-vision` (`suite-status` sobre `.gametrans/vision/qa_ledger.redb` e a imagem modificada; obrigatório se `[disc].require_vision_gate = true` ou se o ledger existir) exigindo todas as cenas aprovadas/dispensadas (`ready_for_gallery == true` e hash BLAKE3 atual, sem `Pending`/`Stale`/`Failed`, salvo `--skip-vision-gate` em testes intermediários); em seguida gera `.xdelta` via `xdelta3` e executa decodificação obrigatória validando igualdade BLAKE3 exata com o arquivo modificado.
- `insert_qa_vision`: ponte para o `agy-vision` (`plan` -> `check` / `run_scene` / `run_batch` -> `status` -> `waive` -> `gallery` -> `ocr_status`), auto-conectando `prepared_<lang>.json`, `font_atlas.png`, `font_widths.json`, `allow_eastern_chars`, `platform_alpha_mode`, `extracted/jp_font_sheets/*.png` e `.gametrans/fmv/manifest.json` ao ledger `.gametrans/vision/qa_ledger.redb`.
