# Como revisar uma cena jogável

O teste mais útil é ler a conversa em ordem, uma caixa por vez, sem olhar os nomes. Se duas falas puderem trocar de personagem sem mudar o efeito, confira o vocabulário, a relação e o ritmo no original. Uma resposta curta pode ser exatamente o que a cena pede.

## Antes de traduzir

1. Use `project_sample` para escolher cenas de contraste. Inclua uma conversa cotidiana, uma mudança de poder entre personagens, uma piada e uma revelação. Separe um trecho de interface para avaliar concisão.
2. Em `bible_sync`, registre a época, o tom do jogo e a política de tratamento em `prose_guidelines` e `cjk_honorifics_policy`. Defina as exceções por arco em `arc_tones`. Use `default` para a regra geral.
3. Descreva cada voz por escolhas observáveis. Em vez de apenas “orgulhosa”, registre que a personagem dá ordens curtas em público, evita pedir desculpas e usa perguntas indiretas quando está com medo. Guarde exemplos aprovados em `signature_lines_en` e `signature_lines_pt`. Um exemplo mostra uma possibilidade de ritmo. Repeti-lo em toda cena vira um bordão.
4. Cadastre as relações nos dois sentidos quando forem assimétricas. O capitão chama a guarda pelo nome, mas ela pode continuar dizendo “senhor”. Registre a mudança de tratamento no arco em que acontece. Para um retorno narrativo, use `callbacks` com o gatilho original, a fala canônica em cada idioma e a cena de origem.
5. Em `glossary_upsert`, distinga nomes e termos obrigatórios das preferências de estilo. `aliases` reúne grafias do original. O verificador procura palavras inteiras no destino, ignorando maiúsculas e minúsculas. Flexões e plurais não são inferidos. Se a palavra puder variar, prefira um termo local sem trava e documente as formas em `notes`. Reserve a série para termos que precisam ser uniformes.
6. Em `gold_samples_manage`, indique explicitamente `approved_by_user`. Vincule exemplos aprovados a uma cena ou a uma etiqueta de tom específica, como `dry_comedy`. Em `why_it_works`, descreva a decisão que merece ser repetida.

## Três testes de interpretação

Exemplos fictícios. As escolhas dependem da situação indicada. Escreva as duas versões diretamente do original.

| Original e situação | Inglês | Português brasileiro | O que conferir |
| --- | --- | --- | --- |
| JA · 「……来たか。」 Alguém ouve passos atrás da porta. A identidade fica oculta. | …So you're here. | …Então veio. | A leitura pressupõe que o falante se dirige a quem chegou. Se o interlocutor for incerto, registre a dúvida antes de escolher a pessoa verbal. |
| ZH · 「师兄，你先走。」 Dois discípulos em fuga. A bíblia usa nomes no diálogo íntimo e o colega mais velho se chama Lin. | Lin, go on ahead. | Lin, vai na frente. | A relação é de escola. Não inventar parentesco de sangue, despedida ou promessa de sacrifício. |
| KO · 「기다리세요.」 → 「기다려!」 Uma guarda abandona a deferência ao capitão. | Please wait, sir. → Wait! | Espere, senhor. → Espera! | O tratamento, a construção da frase e o ritmo marcam a ruptura. Conservar a virada na segunda caixa. |

## Durante a revisão pelo MCP

- **Passo 1.** Em `cjk_notes`, cite o `line_id` da mudança. Use o ID exato em `addressee` quando souber quem escuta, mesmo que essa pessoa fique calada. Se o original mantiver a identidade em aberto, use `null` e explique a dúvida em `subtext`. Registre em `invariants` o que o jogador ainda não pode saber.
- **Passo 2.** Leia `editorial_direction` e `context` de `scene_next`. Defina o que cada pessoa tenta conseguir ao falar. Preserve falhas, hesitações e ambiguidades intencionais. Compare as pausas com `box_index`. Use `translator_notes` para justificar uma adaptação que possa parecer erro. Entregue todos os IDs da cena uma única vez.
- **Passo 3.** Leia primeiro apenas o destino. Depois confronte intenção, informação, tratamento e termos com o original e a bíblia. Confira os avisos de `lint` em contexto. Um vício de linguagem pode ser intencional. Em cada problema, indique o trecho, a evidência e uma alternativa que caiba na caixa. Reserve `blocks_approval` para defeitos que exigem correção.
- **Reescrita.** Após uma recusa, consulte `previous_step2`, `previous_audit` e `previous_lint`. Reenvie o mapa completo, preservando falas alheias ao problema. No fluxo automático, a reescrita ocorre na próxima execução da cena. Um novo rascunho precisa de nova validação e revisão.
- **Desempate.** Use `has_real_conflict` para conflitos reais entre fidelidade e solução literária. Os três votos e o mapa vencedor devem cobrir os IDs em disputa. Se houver decisão humana pendente, consulte `previous_tiebreak`. A proposta provisória não substitui o rascunho.

## Como medir se melhorou

Reserve cenas inéditas, fora das Cenas-Farol. Compare duas versões anônimas por idioma, com a mesma bíblia, os mesmos limites de caixa e o mesmo original. Alterne a ordem das versões. Registre por cena qual venceu, se houve empate e qual fala determinou a escolha.

| Critério | Evidência útil |
| --- | --- |
| Fidelidade | Quem age, o que sabe, o que esconde e quando o jogador descobre. |
| Voz e relação | Quem parece estar falando, com quem e em que momento muda a distância entre eles. |
| Naturalidade | Onde a leitura em voz alta tropeça, soa explicativa ou denuncia uma tradução literal. |
| Continuidade | Nomes, formas de tratamento e ecos narrativos em relação às cenas anteriores. |
| Ritmo e caixa | Pausas, corte da piada, limite de linhas e espaço para variáveis. |

Conte separadamente erros de sentido, revelações antecipadas e violações de termos obrigatórios. Uma preferência de estilo não compensa esses defeitos. Antes da entrega, confira o estado de todas as cenas e rode `text_lint` nos dois idiomas. A exportação de tradução leva só as cenas revisadas ou auditadas e lista as demais em `left_out`. Para incluir rascunhos, use `include_drafts`.

## Como usar a ferramenta editorial

No MCP, chame `editorial` com `project_dir` e os campos dos exemplos abaixo. Na CLI, grave cada pedido em um arquivo JSON UTF-8 e execute `gametrans editorial --project-dir . --request pedido.json`. Todos os dados ficam no banco do projeto.

### Rotas, formas aprovadas e leitura independente

```json
{
  "action": "configure",
  "parents": {"inicio": null, "ponte": "inicio", "porto": "inicio", "farol": "porto"},
  "variants": [
    {"source":"遺物","lang":"pt-BR","forms":["Relíquias"],"arc_id":"ruinas"},
    {"source":"遺物","lang":"en","forms":["Relics"],"scene_id":"farol"}
  ],
  "blind_review": true
}
```

Consulte `{"action":"settings"}` antes de editar. Cada seção enviada substitui a seção anterior por inteiro. Omita as seções que deseja manter. Use IDs e termos já cadastrados. As variantes são aprovadas explicitamente e devem ser revistas quando a tradução canônica mudar. Sem arco ou cena, uma variante vale para o projeto inteiro. Com os dois filtros, precisa atender a ambos.

Cada cena tem no máximo um predecessor, que deve aparecer antes dela na ordem do projeto. Se o mapa estiver vazio, vale a sequência de arquivos. Com um mapa configurado, uma cena ausente ou com predecessor nulo começa uma sequência isolada. Para uma convergência sem história comum segura, use nulo. No exemplo, o farol recupera falas de porto e início, nunca de ponte. A memória consulta até 16 cenas anteriores e inclui até quatro falas revisadas ou auditadas por idioma de personagens presentes.

A leitura às cegas vem desligada. Quando ativada, `scene_next` entrega uma etapa `blind` após a validação técnica. Passe apenas `task` e `reading` a um leitor que não viu o original. Também é possível obter essa leitura com `{"action":"blind","scene_id":"farol","target_lang":"pt-BR"}`. Registre o parecer usando o identificador devolvido.

```json
{"action":"feedback","scene_id":"farol","target_lang":"pt-BR","draft_id":"blind/…","feedback":"L2 soa formal demais depois da interrupção em L1. Testar uma ordem curta."}
```

O passo 3 recebe o parecer para conferir com o original. A execução automática usa uma chamada adicional ao papel `fast` por rascunho sem parecer. A exportação JSONL do passo 3 omite rascunhos que ainda aguardam a leitura obrigatória.

### Impacto das mudanças

Ao editar a bíblia, termos, exemplos, perfis ou rotas, ou repetir a varredura, confira `reopened`. Mudanças compartilhadas (fala original, arco, bíblia base ou glossário) reabrem a análise compartilhada e os dois idiomas; ajustes específicos de um idioma (`variants`, `gold_samples`, listas de slop/anacronismos, `pt_address_pronoun`, `uses_pt_oral_reductions`) reabrem apenas o idioma afetado, preservando o Passo 1 e o idioma irmão. Uma regra global pode afetar todas as cenas. O texto anterior deixa a tradução ativa e fica disponível em `{"action":"previous","scene_id":"farol","target_lang":"pt-BR"}`. Revise as cenas reabertas antes de exportar.

Para detectar edições feitas em outro projeto da série, execute `{"action":"impact"}` em cada projeto vinculado antes e depois da edição. A primeira execução registra a referência das cenas já analisadas. As próximas reabrem as cenas alteradas. O campo `last_affected` guarda a última lista não vazia.

### Comparar dois textos sem identificar os autores

```json
{"action":"compare","id":"farol-01","scene_id":"farol","target_lang":"pt-BR","first":{"L1":"Espere, senhor.","L2":"Espere!"},"second":{"L1":"Espere, senhor.","L2":"Espera!"}}
```

Inclua todos os IDs da cena. Omita `first` para usar a tradução salva. Entregue a outro leitor a cédula retornada ou consulte `{"action":"ballot","id":"farol-01"}`. A ordem é sorteada uma vez. O leitor avalia as duas versões de 1 a 5 em voz, naturalidade, ritmo e clareza e justifica a decisão com uma fala.

```json
{"action":"score","id":"farol-01","line_id":"L2","evidence":"A mudança de tratamento em B torna a segunda ordem mais urgente.","scores":{"A":{"voice":3,"naturalness":4,"timing":4,"clarity":5},"B":{"voice":5,"naturalness":5,"timing":4,"clarity":5}}}
```

Cada ID aceita uma avaliação. Use outro ID para um novo leitor. Após a pontuação, `{"action":"result","id":"farol-01"}` revela a ordem, a soma com pesos iguais, o vencedor de estilo ou empate, o original e os erros técnicos de cada versão. Confira a fidelidade antes de adotar a vencedora. A comparação não altera a tradução.

### Revisão humana por HTML/TSV e subagentes paralelos

- Em `bible_sync`, preencha `pt_register_policy` na Bíblia, `grammatical_gender` e `uses_pt_oral_reductions` em cada `VoiceProfile`, e `pt_address_pronoun` em `RelationEdge` para travar concordância de gênero e regime de 2ª pessoa em PT-BR.
- Ao rodar subagentes paralelos no MCP, inicie o servidor com `gametrans mcp --profile editorial` e passe `agent_id` (e opcionalmente `lease_secs` e `limit`) em `scene_next` para que cada agente reserve cenas distintas sem colisão.
- Após revisar `revisao_editorial_<slug>.html` e exportar o TSV, reimporte as decisões por idioma com `review_editorial_html` (`import_tsv_path`), `editorial` (`{"action":"import_tsv","tsv_path":"..."}`) ou `gametrans review-import-tsv --tsv ...`: cenas aprovadas sobem para `auditado`, cenas recusadas voltam para reescrita no Passo 2 com o parecer em `previous_audit`, e linhas cujo rascunho mudou após gerar o HTML vão para `ignored_rows`.
