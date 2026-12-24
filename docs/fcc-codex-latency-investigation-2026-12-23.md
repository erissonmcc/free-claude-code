# Investigação e Plano de Otimização de Latência: FCC Codex vs Codex Nativo (`gpt-6.3-astra`)

Data: `2026-12-23`
Repositório analisado: `/data/data/com.termux/files/home/free-claude-code`
Branch: `codex/intelligent-context-management` (`HEAD 196bf520`, com alterações locais não commitadas preservadas)

---

## 1. Resumo executivo

Nas medições reais dos rollouts de `2026-12-23` (mesmo modelo `gpt-6.3-astra`, mesmo esforço `xhigh`, mesma versão do CLI `0.177.4`, contexto `<= 90k` tokens), o **FCC Codex é 1,8x a 2,0x mais lento por turno** que o Codex nativo direto na OpenAI:

- Codex nativo (`01a2a4cc`, `xhigh`, `avg_in = 58.169`): `p50 = 4,67 s`, `p90 = 9,67 s`, média `5,51 s` (`tool_output -> próximo item do modelo`).
- FCC Codex (`01a2a2a0`, `xhigh`, `avg_in = 57.284`): `p50 = 9,29 s`, `p90 = 16,07 s`, média `11,02 s`.
- FCC Codex (`01a2a162`, `xhigh`, `avg_in = 72.507`): `p50 = 8,44 s`, `p90 = 12,60 s`, média `8,85 s`.
- FCC Codex (`01a27f1c`, `low`, `avg_in = 56.099`): `p50 = 6,97 s`, `p90 = 24,00 s`, média `12,88 s` — mais lento até em `low` do que o nativo em `xhigh`.

O microbenchmark direto no pipeline Python do FCC revelou **até `8,23 s` de CPU síncrona bloqueante na `MainThread`** em payloads grandes (`11,85 MB`, 1.633 itens) e **`2,05 s`** em payloads textuais de `912,6 KB` (236 itens), onde apenas **`~277 ms` (3,4%)** no cenário de `11,85 MB` são trabalho realmente necessário.

Além da CPU bloqueante pré-upstream, existem quatro causas arquiteturais:

1. Bufferização completa da resposta SSE antes de enviar bytes ao Codex (`transport.py:355-399`).
2. `parallel_tool_calls = False` forçado em todo turno (`local_skills.py:345` e `local_video.py:79`), resultando em `0/634` lotes paralelos nas sessões FCC medidas.
3. Remoção de `tool_mode: "code_mode_only"`, `shell_type: "unified_exec"` e `multi_agent_v2_in_code_mode` no catálogo do FCC (`harnesses/codex_model_catalog.py:30-37, 91, 110-138`), impedindo o Astra 6.3 de agrupar múltiplos comandos/leituras em um único `exec` JS via `codex-code-mode-host`.
4. Transporte exclusivamente `HTTP/1.1` (`httpx2` sem pacote `h2` instalado), mais `deepcopy` repetido em cada evento SSE em `core/openai_responses/native.py:94, 104`.

---

## 2. Metodologia e evidências medidas

### 2.1 Comparação de rollouts reais (`tool_output -> próximo item do modelo`)

Fontes:
- `~/.codex/sessions/2026/12/23/rollout-2026-12-23T21-26-39-01a2a4cc-9055-7cb0-a30a-c22f2cb6366b.jsonl` (nativo `openai`)
- `~/.codex/sessions/2026/12/23/rollout-2026-12-23T05-31-54-01a2a162-7869-7073-9ae0-5c48dda11c9b.jsonl` (FCC via app-server)
- `~/.codex/sessions/2026/12/23/rollout-2026-12-23T11-19-44-01a2a2a0-e929-75d2-af1c-a1fbd8f8cfb5.jsonl` (FCC)
- `~/.codex/sessions/2026/12/22/rollout-2026-12-22T13-10-39-01a29de0-1b33-7cf0-932d-76bd36595348.jsonl` (FCC `max`)
- `~/.codex-fcc/sessions/2026/12/16/rollout-2026-12-16T13-48-10-01a27f1c-4d01-77b1-9862-8d72cf54504c.jsonl` (FCC `low`)

Visão completa (todos os tamanhos de contexto):

| Sessão | Provider | Model | Effort | Respostas | `avg_in` | Cache | `p50` | `p90` | Média | Paralelo |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `01a2a4cc` | `openai` | `gpt-6.3-astra` | `xhigh` | 62 | 58.696 | 97,5% | 4,80 s | 10,59 s | 5,92 s | code mode (`exec` multi-tool: 5/44) |
| `01a2a2a0` | `fcc` | `openai/gpt-6.3-astra` | `xhigh` | 34 | 103.660 | 93,0% | 13,24 s | 24,51 s | 14,54 s | 0/32 |
| `01a2a162` | `fcc` | `openai/gpt-6.3-astra` | `xhigh` | 487 | 214.319 | 96,5% | 15,49 s | 25,90 s | 18,33 s | 0/472 |
| `01a29de0` | `fcc` | `openai/gpt-6.3-astra` | `max` | 288 | 185.875 | 95,8% | 15,45 s | 36,78 s | 21,32 s | 0/278 |
| `01a27f1c` | `fcc` | `openai/gpt-6.3-astra` | `low` | 135 | 60.866 | 98,0% | 7,11 s | 24,61 s | 12,60 s | 0/130 |

Controle por tamanho de contexto (`in <= 90k` tokens):

| Sessão | Provider | Effort | `avg_in` | `n` | `min` | `p50` | `p90` | Média |
|---|---|---|---|---:|---:|---:|---:|---:|
| `01a2a4cc` | `openai` | `xhigh` | 58.169 | 55 | 2,85 s | 4,67 s | 9,67 s | 5,51 s |
| `01a2a162` | `fcc` | `xhigh` | 72.507 | 44 | 3,33 s | 8,44 s | 12,60 s | 8,85 s |
| `01a2a2a0` | `fcc` | `xhigh` | 57.284 | 13 | 6,99 s | 9,29 s | 16,07 s | 11,02 s |
| `01a27f1c` | `fcc` | `low` | 56.099 | 113 | 3,36 s | 6,97 s | 24,00 s | 12,88 s |

Degradação do FCC com o tamanho do contexto (`01a2a162`, `xhigh`):

- `0k–100k`: `n = 45`, `p50 = 8,44 s`, `p90 = 14,49 s`, média `9,49 s`
- `100k–200k`: `n = 189`, `p50 = 14,66 s`, `p90 = 26,59 s`, média `17,44 s`
- `200k–400k`: `n = 236`, `p50 = 17,15 s`, `p90 = 28,12 s`, média `20,73 s`

### 2.2 Telemetria do proxy (`~/.fcc/logs/server.log`, 304 ciclos completos)

- `auth1 -> auth2` (`routes.py:305` -> `provider.py:227`): `n = 314`, `min = 28,2 ms`, `p50 = 635,7 ms`, `p90 = 840,6 ms`, `max = 1.792,1 ms`, média `595,1 ms`.
- `auth2 -> native_req` (`provider.py:227` -> `local_video.setup` em `transport.py:292`): `n = 313`, `min = 47,6 ms`, `p50 = 987,2 ms`, `p90 = 2.257,8 ms`, `max = 5.074,1 ms`, média `1.207,4 ms`.
- `local_pre_upstream` total (`auth1 -> native_req`): `n = 304`, `min = 0,11 s`, `p50 = 1,81 s`, `p90 = 3,13 s`, `max = 6,72 s`, média `1,94 s`.
- `native_req -> upstream_200_headers` (inclui `local_skills.setup`, `restore_media_history`, `prepare_history`, `prepare_outbound_context`, serialização e TTFB da OpenAI): `p50 = 4,15 s`, `p90 = 9,26 s`, `max = 12,92 s`, média `5,12 s`.
- `upstream_200 -> round0_complete`: `p50 = 5,11 s`, `p90 = 12,84 s`, `max = 132,18 s`, média `7,48 s`.
- `round0_done -> http_200_end`: `n = 306`, `min = 2,0 ms`, `p50 = 5,9 ms`, `p90 = 11,8 ms`, `max = 50,8 ms`, média `7,1 ms` (prova de bufferização completa até o fim do stream).
- `total_turn_proxy`: `p50 = 13,30 s`, `p90 = 20,91 s`, `max = 145,27 s`, média `14,81 s`.
- Concorrência no início das requisições: `297/315` com apenas 1 requisição em voo (`18` com 2).
- `HTTP/1.1`: 941 respostas upstream no log (nenhuma `HTTP/2`).
- Ciclos com mais de 1 rodada interna (skill/vídeo/visual): apenas `9/304` (3%).

### 2.3 Microbenchmark do pipeline Python do FCC (`.venv/bin/python`)

Medições isoladas usando itens reais de `01a2a162`:

| Etapa | `912,6 KB` (236 itens, texto) | `11,85 MB` (1.633 itens, completo) | Local no código |
|---|---:|---:|---|
| `json.loads` | 5,4 ms | 50,5 ms | ingress FastAPI |
| `OpenAIResponsesRequest.model_validate` | 16,9 ms | 79,9 ms | `core/openai_responses/models.py` |
| `assistant_context_messages` | — | 0,0 ms | `graphics.py:1113` |
| `req.model_copy(deep=True)` | 5,3 ms | não medido | `application/execution.py:289` |
| `estimate_responses_input_tokens(req)` | **571,3 ms** | **1.183,0 ms** | `application/execution.py:290` (valor descartado em `transport.py:212: del input_tokens`) |
| `req.model_dump(mode="json")` (#1) | **163,1 ms** | **1.750,5 ms** | `providers/openai_responses/transport.py:264` (só para `validate_history`) |
| `validate_history(dumped)` | 0,4 ms | 3,6 ms | `providers/history_replay.py:32` |
| `ResponsesToolAdapter` | 4,5 ms | 19,4 ms | `providers/openai_responses/transport.py:270` |
| `build_native_responses_request` (`model_dump` #2) | **93,8 ms** | **949,6 ms** | `core/openai_responses/native.py:33` |
| `fcc_video.setup` | 41,1 ms | 15,7 ms | `providers/openai_responses/local_video.py:63` |
| `fcc_skills.setup` (128 `SKILL.md` sem cache) | **725,5 ms** | **646,8 ms** | `providers/openai_responses/local_skills.py:280` |
| `fcc_visual.setup` | 0,3 ms | 0,3 ms | `providers/openai_responses/local_visual.py:77` |
| `prepare_history` | 17,0 ms | 18,8 ms | `core/history_replay.py` |
| `context_runtime` `_estimate_messages` (`codex_managed=True`) | **399,3 ms** | **3.421,7 ms** | `application/context_runtime.py:100-104` |
| `outbound json.dumps` | 8,1 ms | 89,3 ms | OpenAI SDK / `httpx2` |
| **TOTAL in-process** | **2.051,9 ms** | **8.229,1 ms** | — |

Benchmark complementar de `local_skills.catalog("/data/data/com.termux/files/home/Koda")`:
- Leitura completa + parse YAML de 128 skills: `462,8 ms` (1ª), `248,5 ms` (2ª) e `646–725 ms` dentro de `setup()`.
- Apenas `stat()` em 141 arquivos `SKILL.md`: **`5,3 ms`**.

---

## 3. Causas raiz identificadas (por impacto)

1. **Desperdício de CPU síncrona na `MainThread` (`2–8 s` por turno)**:
   - `application/execution.py:290` chama `estimate_responses_input_tokens(routed.request)` (`571–1.183 ms`), mas `transport.py:212` executa `del input_tokens` — o resultado nunca é usado no fluxo nativo de Responses.
   - `application/execution.py:289` faz `routed.request.model_copy(deep=True)` mesmo quando há apenas 1 candidato e o `build_native_responses_request` gera um novo dict via `model_dump`.
   - `providers/openai_responses/transport.py:264` executa `validate_history(request.model_dump(mode="json"))` (`163–1.750 ms`) apenas para validar carriers de replay em `input` (validação que leva `0,4–3,6 ms`), e logo depois `core/openai_responses/native.py:33` chama `request.model_dump(mode="json", exclude_none=True)` pela segunda vez (`94–950 ms`).
   - `application/context_runtime.py:95-104` ainda executa `self._estimate_messages((body,))` (com `redact_inline_images` + `json.dumps` + `tiktoken`) mesmo quando `codex_managed == True` (`399–3.422 ms`), além de rodar de forma síncrona no event loop.
   - `providers/openai_responses/local_skills.py:128-180, 286` varre e parseia YAML de 128 `SKILL.md` em todo turno, sem cache e de forma síncrona no event loop (`248–725 ms`).

2. **Bufferização total da resposta SSE (`transport.py:355-399`)**:
   - Sempre que `definitions` não está vazio (o que ocorre em todo turno por causa de `native_skills`), o loop acumula `chunks.append(chunk)` até `response.completed` e só então faz `yield`.
   - Como `97%` dos turnos (`295/304`) não interceptam nenhuma ferramenta local, o usuário e o Codex ficam esperando o turno inteiro (`p50 = 5,11 s`, `p90 = 12,84 s`, `max = 132,18 s`) antes de receber o primeiro byte.

3. **Paralelismo de ferramentas desativado globalmente**:
   - `local_skills.py:345` e `local_video.py:79` forçam `"parallel_tool_calls": False` porque `transport.py:453` rejeita chamadas mistas (`local` + cliente) no mesmo turno.
   - Resultado observado: `0/634` lotes paralelos nas 3 sessões FCC medidas.

4. **Diferenças de catálogo (`code_mode_only` e `unified_exec`)**:
   - Em `~/.codex/models_cache.json`, o `gpt-6.3-astra` nativo expõe `tool_mode: "code_mode_only"`, `shell_type: "unified_exec"`, `multi_agent_version: "v2"`, `multi_agent_reasoning_effort: "xhigh"`, `multi_agent_v2_in_code_mode` e `max_context_window: 872000`.
   - Em `harnesses/codex_model_catalog.py:30-37, 91, 110-138`, o FCC exclui `code_mode_only`, `multi_agent_v2_in_code_mode` e rebaixa `shell_type` para `"shell_command"`. Isso explica por que no Codex nativo o Astra 6.3 empacota helpers JS, buscas e comandos em uma única chamada `exec`.

5. **Overhead adicional de menor escala / infra**:
   - `core/openai_responses/native.py:94, 104` faz `deepcopy(dict(payload))` e `deepcopy(response)` em cada evento SSE.
   - `providers/openai_codex/provider.py:69-85` usa `httpx2.AsyncHTTPTransport` em `HTTP/1.1`; `h2` não está instalado na `.venv` do FCC.
   - O `fcc-server` ainda mantém um arquivo `fcc.db` de ~451 MB e a migração/otimização anterior de `code_items_user_sent_at` (registrada na memória do projeto) depende de restart quando ocioso.

### O que não foi isolado

- A parcela exata de `auth1 -> auth2` (`635,7 ms` p50) entre `model_copy`, `assistant_context_messages`, agendamento do event loop e possíveis pausas de GC/CPU no `MainThread` sob `fcc-server` real.
- Qual protocolo exato (WebSocket vs HTTP/2) o Codex nativo negociou na sessão `01a2a4cc` (confirmamos apenas que o binário contém suporte a `responses_websockets`/`responses_websockets_v2`, e que `prefer_websockets` não consta no `models_cache.json`).

---

## 4. Plano de otimização (fases, trade-offs e verificação)

Princípios: alterações mínimas e cirúrgicas, preservar mudanças locais não commitadas, manter todos os contratos de segurança/validação de skills, vídeo e visuais privados do Koda.

### Fase 1 — Eliminar CPU bloqueante desperdiçada no caminho quente (baixo risco, alto impacto imediato)

1. **`application/execution.py:289-290`**
   - Não calcular `estimate_responses_input_tokens(routed.request)` quando o provider primário é `openai` (ou tornar o cálculo lazy/0 quando `responses_token_counter` não é usado pelo transporte nativo — aliás, `stream_responses` em `transport.py:212` literalmente executa `del input_tokens` para TODOS os providers!).
   - Evitar `routed.request.model_copy(deep=True)` quando há um único candidato ou compartilhar o objeto imutável já validado (manter `model_copy(update=..., deep=True)` apenas para fallback se `index > 0`).
   - Trade-off: nenhum impacto funcional porque `input_tokens` é descartado em `OpenAIResponsesTransport.stream_responses` (`del input_tokens`). Verificar se algum outro provider de `stream_responses` usa `input_tokens`.

2. **`providers/openai_responses/transport.py:264` + `core/openai_responses/native.py:33`**
   - Validar carriers de replay diretamente sobre o dict já produzido por `build_native_responses_request()` (1 único `model_dump(mode="json", exclude_none=True)`), ou sobre `{"input": request.input}` antes do dump completo.
   - Reduz `163–1.750 ms` de dump duplicado em todo turno para `~0 ms` extra.
   - Trade-off: nenhum; a validação `validate_history` continua rodando antes de credenciais e inferência.

3. **`application/context_runtime.py:95-104`**
   - Quando `codex_managed == True` (Codex nativo gerenciando o próprio contexto/compactação com `prompt_cache_key` e `session-id`), pular a chamada cara de `tiktoken` + `json.dumps` em `_estimate_messages((body,))` e registrar apenas estimativa leve ou `0` (o uso real é gravado via `record_provider_usage` ao fim do stream com os tokens autoritativos da OpenAI!).
   - Trade-off: durante o pequeno intervalo em voo de um turno gerenciado pelo Codex, `estimated_input_before/after` não executará `tiktoken` (economizando `399–3.422 ms` por turno).

4. **`providers/openai_responses/local_skills.py:128-180, 286`**
   - Adicionar cache em memória para entradas de `SKILL.md` indexado por `(manifest_path, mtime_ns, size)` e cache de listagem de diretório por `(root, dir_mtime_ns)` (protegido por `threading.Lock`).
   - Executar `fcc_skills.manual_invocation` / `fcc_skills.setup` fora da thread principal (`await asyncio.to_thread(...)`) quando necessário ou manter rápido em `< 10 ms` após cache quente.
   - Trade-off: adição/edição de `SKILL.md` é detectada imediatamente pelo `stat()` (`~5 ms` para 141 arquivos), mantendo segurança contra symlinks/alterações.

5. **`core/openai_responses/native.py:94, 104`**
   - Evitar `deepcopy` completo do payload/response em eventos incrementais que não possuem mutação aninhada; copiar apenas o nível superior (`dict(payload)`) e o sub-dict `response` (`dict(response)`) quando presentes.
   - Trade-off: reduz pressão de GC e CPU em streams com centenas de deltas.

### Fase 2 — Reduzir espera percebida (streaming em tempo real em `transport.py`)

- Em `providers/openai_responses/transport.py:346-400`:
  - Quando `manual_skill` **não** estiver ativo (caso comum), fazer passthrough em tempo real de `response.created`, `response.in_progress`, eventos de `reasoning`, `message` e tool calls **que não estejam em `definitions`** (nem sejam privados de `local_visual`), segurando somente:
    - eventos de itens cujo `name` pertence a `definitions` (ou `visual_enabled` privado), e
    - o evento terminal `response.completed` caso exista chance de interceptação local.
  - Se o turno for **somente cliente / texto** (`calls` sem nenhuma ferramenta em `definitions`), ao final apenas emite `response.completed` — Codex já recebeu todo o texto e argumentos em tempo real!
  - Se o turno começar com uma ferramenta local (ex.: `Skill`, `video_*`, `compose_message`, `preview_miniapp`), segura o turno como hoje, executa localmente e continua o loop interno.
- Trade-off: complexidade moderada de máquina de estados SSE para garantir que `sequence_number` e `output_index` nunca quebrem e que `compose_message`/`preview_miniapp` jamais vazem para o chat do Codex/Koda. Validar com todos os testes de `test_fcc_local_skills.py`, `test_fcc_local_video.py`, `test_fcc_local_visual.py` e novos testes de streaming real-time!

### Fase 3 — Melhorias estruturais para avaliar na sequência (escopo maior, após validar Fases 1–2)

1. **`parallel_tool_calls` seguro**:
   - Permitir que o modelo chame múltiplas ferramentas de cliente em paralelo (sem forçar `parallel_tool_calls = False` em `local_skills.py:345`). Exige adaptar `transport.py:453` para lidar com chamadas mistas (local + cliente), ancorando o histórico oculto nos itens de cliente (padrão já usado em `transport.py:434-445` para visuais privados).
2. **`HTTP/2` / `h2`**:
   - Avaliar instalação de `h2` e `http2=True` no `httpx2.AsyncHTTPTransport` de `providers/openai_codex/provider.py` (com teste de compatibilidade com `chatgpt.com/backend-api/codex/responses` e fallback seguro).
3. **`code_mode_only` + `unified_exec`**:
   - Não será alterado nesta rodada porque o próprio código do FCC documenta a exclusão intencional para preservar o roteamento de ferramentas locais (`Skill`, `video_*`, `compose_message`). Reavaliar apenas se as Fases 1–2 + paralelismo não forem suficientes.

---

## 5. Critérios de sucesso e validação

1. Microbenchmark no mesmo payload de `912,6 KB` e `11,85 MB`: reduzir o overhead CPU total pré-upstream em **> 80%** (de `2.052 ms` / `8.229 ms` para `< 250 ms` / `< 500 ms` com cache de skills quente).
2. Cache de `local_skills.catalog()` invalida corretamente ao criar, editar ou remover `SKILL.md`.
3. `stream_responses` não executa `estimate_responses_input_tokens` nem duplo `model_dump(mode="json")`.
4. `RequestContextRuntime.prepare` pula `tiktoken` quando `codex_managed == True`.
5. Streaming em tempo real entrega deltas de texto/reasoning/tool calls de cliente antes de `response.completed` quando não há interceptação local, preservando ocultação de `compose_message`/`preview_miniapp` e comportamento de `manual_skill`.
6. Suítes pytest relevantes (`test_fcc_local_skills.py`, `test_fcc_local_video.py`, `test_fcc_local_visual.py`, `test_openai_responses_transport.py`, `test_context_runtime.py`, `test_openai_codex_provider.py`, e novos testes de regressão) 100% aprovadas.
7. Se o `fcc-server` estiver ocioso, validar reinício controlado e comparar `/health` e tempos em `server.log`.

---

## 6. Resultados obtidos após implementação (Fases 1 e 2)

### 6.1 Arquivos alterados

- `src/free_claude_code/application/execution.py`: remove `model_copy(deep=True)` desnecessário quando `index == 0` sem fallbacks e pula `estimate_responses_input_tokens` para `provider_id == "openai"`.
- `src/free_claude_code/core/openai_responses/tool_adaptation.py`: evita `model_copy(deep=True)` quando `policy == ResponsesToolPolicy()`.
- `src/free_claude_code/core/openai_responses/native.py`: substitui `model_dump(mode="json", exclude_none=True)` recursivo em `build_native_responses_request` por cópia rasa dos campos não nulos (copiando `input` apenas se um item `id` incompatível precisar ser removido), e substitui `deepcopy` em `NativeResponsesRelay.project()` por cópias rasas.
- `src/free_claude_code/application/context_runtime.py`: pula `tiktoken` / `_estimate_messages` quando `codex_managed == True`.
- `src/free_claude_code/providers/openai_responses/local_skills.py`: cache em memória thread-safe de listagem de diretórios (`_DIR_CACHE`, validado por `st_mtime_ns`) e de metadados/preview de `SKILL.md` (`_SKILL_CACHE`, validado por `(st_mtime_ns, st_size)`).
- `src/free_claude_code/providers/openai_responses/transport.py`: move `validate_history(body)` para depois de `build_native_responses_request` (eliminando o 1º `model_dump`), roda `fcc_skills.manual_invocation` / `fcc_skills.setup` via `asyncio.to_thread`, e habilita streaming SSE em tempo real no fluxo nativo de Responses (com allowlist explícita `_LIVE_RESPONSES_EVENTS`, retenção de `response.completed` e ocultação de chamadas locais/privadas, mantendo `manual_skill` bufferizado na rodada 0).
- `tests/providers/test_fcc_latency_optimizations.py`: 5 novos testes de regressão cobrindo cache/invalidação de skills, cópia seletiva em `build_native_responses_request`, pulo de estimativa de tokens para `openai`, pulo de `_estimate_messages` em `codex_managed`, e entrega de `response.output_text.delta` antes de `response.completed`.

### 6.2 Comparação antes x depois (microbenchmark in-process)

| Etapa | `912,6 KB` antes | `912,6 KB` depois | `11,85 MB` antes | `11,85 MB` depois |
|---|---:|---:|---:|---:|
| `estimate_responses_input` | 571,3 ms | **0,0 ms** | 1.183,0 ms | **0,0 ms** |
| `req.model_dump` duplicado (#1) | 163,1 ms | **0,0 ms** | 1.750,5 ms | **0,0 ms** |
| `ResponsesToolAdapter` | 4,5 ms | **0,2 ms** | 19,4 ms | **0,5 ms** |
| `build_native + validate` | 94,2 ms | **0,6 ms** | 953,2 ms | **2,0 ms** |
| `fcc_skills.setup` (warm) | 725,5 ms | **36,3 ms** | 646,8 ms | **42,8 ms** |
| `context_runtime.prepare` (`codex_managed`) | 399,3 ms | **0,4 ms** | 3.421,7 ms | **0,3 ms** |
| **TOTAL in-process** | **2.051,9 ms** | **75,4 ms (-96,3%)** | **8.229,1 ms** | **232,1 ms (-97,2%)** |

### 6.3 Testes executados

- `tests/providers/test_fcc_latency_optimizations.py` + `tests/application/test_execution.py`: **48/48 aprovados** (`3,20 s`).
- `tests/providers/test_fcc_local_skills.py`, `test_fcc_local_video.py`, `test_fcc_local_visual.py`, `test_openai_responses_transport.py`, `test_openai_codex_provider.py`, `tests/application/test_context_runtime.py`, `tests/harnesses/test_codex_model_catalog.py`: **178/179 aprovados** (com exceção de `test_catalog_and_read_only_policy`, falha pré-existente porque o teste não faz mock de `_roots` e os 128 skills reais do ambiente excedem o limite alfabético de 10.000 chars antes de `project-design`).

---

## 7. Revisão das Fases 1–2 e implementação da Fase 3

### 7.1 Problemas encontrados na revisão das Fases 1–2 e corrigidos

1. **Vazamento de preâmbulo SSE (`response.created`/`response.in_progress`) em rodadas interceptadas (`transport.py`)**:
   - Na implementação inicial da Fase 2, `response.created` era emitido imediatamente antes de saber se o item 0 era uma ferramenta local (`Skill`, `video_*`, `preview_miniapp`, `compose_message`), o que podia causar divergência de `response.id`, perda de itens no `response.completed.response.output` em continuações ou commit prematuro do HTTP 200 antes de um erro/reparo.
   - Correção: `response.created` e `response.in_progress` ficam retidos em `preamble_chunks` até o primeiro item público chegar. Em rodadas que começam direto com ferramenta local, zero bytes saem antes da continuação. Quando há continuação após itens já emitidos ao vivo, `_rewrite_continuation_chunk` preserva `live_response_id`, ajusta `output_index` e `sequence_number` e pré-pende os itens concluídos ao vivo em `response.completed.response.output`.
2. **Chave de cache de symlink em `local_skills.py`**:
   - `_SKILL_CACHE` passou a usar `(manifest, folder_name)` em vez de apenas `manifest`, evitando colisão quando dois symlinks com nomes de pasta diferentes apontam para o mesmo `SKILL.md` sem campo `name:` no frontmatter.
3. **Expiração curta de conexões keep-alive (`5,0 s`) no pool da OpenAI**:
   - `httpx2.AsyncHTTPTransport` usa `keepalive_expiry=5.0` por padrão, fechando a conexão TLS com `chatgpt.com` sempre que um comando local demora mais de 5 s.

### 7.2 Implementações da Fase 3

1. **`parallel_tool_calls` seguro e suporte a chamadas mistas (local + cliente)**:
   - Removido o override global `parallel_tool_calls = False` de `local_skills.py:380` e `local_video.py:79`; `parallel_tool_calls = False` só é forçado na rodada 0 de `manual_skill` explícito e restaurado na rodada 1 (`transport.py`).
   - Em `transport.py`, quando o modelo mistura ferramenta local (`Skill`/`video_*`) com ferramenta do cliente no mesmo lote (`mixed_client`), o FCC executa as ferramentas locais imediatamente, ancora o histórico oculto nos itens do cliente via `remember_media_history`, remove os eventos/itens locais do SSE e de `response.completed` com `_rewrite_mixed_chunk` (ajustando `output_index` e `sequence_number`) e retorna somente as chamadas de cliente ao Codex.
2. **`HTTP/2` + keep-alive de `60 s` em `OpenAICodexProvider`**:
   - Instalado `h2==4.4.1` na `.venv` e declarado `"h2>=4.1.0"` em `pyproject.toml`.
   - `providers/openai_codex/provider.py` configura `httpx2.AsyncHTTPTransport(proxy=config.proxy, http2=_HTTP2_AVAILABLE, limits=httpx2.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0))`. Validado ao vivo contra `https://chatgpt.com/`: `Negotiated: HTTP/2 200`.
3. **`code_mode_only` + `unified_exec` + `multi_agent_v2_in_code_mode` para `openai/gpt-6.3-astra`**:
   - Sonda com o binário real `codex 0.177.4` confirmou que o Astra 6.3 (`use_responses_lite: True`) envia suas ferramentas em `input[0]` (`additional_tools`, namespaces `functions`/`clock`/`collaboration`) com `parallel_tool_calls: False` e `tools: []`, obtendo execução múltipla/paralela via sandbox JS `exec` (`codex-code-mode-host`), enquanto ferramentas de gateway do FCC (`Skill`, `video_*`, `compose_message`) continuam injetadas independentemente em `body["tools"]`.
   - `harnesses/codex_model_catalog.py` agora publica `shell_type: "unified_exec"`, `tool_mode: "code_mode_only"`, `multi_agent_version: "v2"`, `multi_agent_reasoning_effort: "xhigh"` e inclui `multi_agent_v2_in_code_mode` (mantendo apenas `literature_search_query` excluída).

### 7.3 Validação pós-Fase 3

- `tests/providers/test_fcc_latency_optimizations.py` + `tests/cli/test_codex_model_catalog.py` + `tests/harnesses/test_codex_model_catalog.py`: **22/22 aprovados** (`5,13 s`), incluindo sonda com binário real `codex 0.177.4` e testes de chamadas mistas (`skill_first=True/False`) com restauração de histórico na requisição seguinte.
- Suíte completa dos módulos tocados (`execution`, `context_runtime`, `openai_responses_transport`, `openai_codex_provider`, `fcc_local_skills`, `fcc_local_video`, `fcc_local_visual`, `codex_model_catalog`, `cli/test_codex_model_catalog`, `fcc_latency_optimizations`): **234/235 aprovados** (apenas a falha pré-existente `test_catalog_and_read_only_policy` sem mock de `_roots`).
- `fcc-server` reiniciado ocioso (`PID 31324`, `{"status":"healthy"}`) e `~/.fcc/codex-model-catalog.json` regenerado automaticamente com `shell_type: unified_exec`, `tool_mode: code_mode_only`, `multi_agent_version: v2`, `multi_agent_reasoning_effort: xhigh` e `multi_agent_v2_in_code_mode`.

---

## 8. Revisão final (Fases 1–3) e validação em turno real

### 8.1 Correções da revisão final

Na revisão linha a linha de `transport.py`, foram corrigidos 3 edge cases em continuações multi-item após emissão ao vivo (`round 0` emitindo `reasoning` + `Skill`, seguido de `round 1` com múltiplos itens):

1. `round_started_live` agora é fixado no início de cada iteração de `while True:` (evitando reescrever a própria rodada que deu flush no preâmbulo).
2. `round_output_offset` é fixado no início da rodada (evitando incremento duplo de `output_index` a partir do 2º item dentro da mesma rodada de continuação).
3. `prior_done_items` é congelado no início da rodada (evitando duplicar os itens da própria rodada final em `response.completed.response.output`).

Regressão coberta em `test_live_continuation_keeps_response_id_output_indices_and_no_duplicates` (`211/211` testes passando em `12,29 s`; `py_compile` OK em todos os 9 módulos).

### 8.2 Resultado do turno real ao vivo (`fcc-codex exec --ephemeral --json`)

Executado em `/data/data/com.termux/files/home/Koda` com `openai/gpt-6.3-astra` (`effort=low`), pedindo 3 checagens somente leitura (`pwd`, `git status --short --branch`, contagem em `scripts/`):

- **Agrupamento de comandos (`code_mode_only` + `unified_exec`)**: o Astra 6.3 agrupou as 3 checagens em 1 único `command_execution` (`+6,53 s` -> `+7,82 s`), concluindo o turno completo (`turn.completed`, 2 inferências + 3 checagens) em **`14,67 s`**.
- **Overhead local pré-upstream (`auth -> native_req`)**:
  - Antes (p50 em `server.log`): `1.810 ms` (`avg = 1.940 ms`).
  - Turno real 1: **`6 ms`** (`19:01:34.842 -> 19:01:34.848`).
  - Turno real 2: **`9 ms`** (`19:01:41.116 -> 19:01:41.125`).
- **Conexão e TTFB upstream (`native_req -> upstream headers`)**:
  - Antes (p50 em `server.log`, `HTTP/1.1`): `4,15 s` (`p90 = 9,26 s`).
  - Turno real 1: **`1,23 s`** com **`HTTP/2 200 OK`**.
  - Turno real 2 (pool quente `keepalive_expiry=60s`): **`1,01 s`** com **`HTTP/2 200 OK`**.
- **Streaming SSE ao vivo (sem bufferizar o turno inteiro)**:
  - Turno real 1: resposta HTTP 200 iniciada às `19:01:37.299`, **`3,06 s` antes** do fim do stream (`19:01:40.363`); `agent_message` intermediário chegou ao Codex em `+5,23 s` antes do fim do tool call.
  - Turno real 2: resposta HTTP 200 iniciada às `19:01:44.975`, **`1,77 s` antes** do fim do stream (`19:01:46.743`).

Observação: o `fcc-server` em execução (`PID 31324`) já possui todas as Fases 1–3 ativas; apenas a correção final dos 3 edge cases de continuação em `transport.py` (salva em disco e verificada por testes) entrará em memória no próximo reinício do servidor.

---

## 9. Revisão independente (subagente) e correções aplicadas

Um subagente revisor independente (`research`, somente leitura) auditou todos os arquivos alterados nas Fases 1–3 e apontou achados concretos que foram corrigidos e cobertos por testes:

1. **C1 — Chamadas mistas sem sessão vinculada (`/v1/responses`)**: quando não há `bind_request_session` (`fcc_video.request_session(req_id) is None`), `transport.py` agora força `parallel_tool_calls = False` e rejeita `mixed_client`, evitando perda silenciosa de resultados de `Skill`/`video_*`. Na rota com sessão (`/s/{id}/v1/responses`), chamadas mistas continuam suportadas com `remember_media_history`.
2. **C2 — Allowlist rígida `_LIVE_RESPONSES_EVENTS`**: substituída por retenção apenas de eventos terminais (`_DEFERRED_TERMINAL_EVENTS`), permitindo que `response.web_search_call.*`, `response.output_text.annotation.added`, `response.refusal.*` e demais eventos não terminais fluam ao vivo na ordem exata de `sequence_number`.
3. **C3 — Conflito com `StreamDeliveryState` / `PublicResponseStream` em continuações pós-emissão ao vivo**: rodadas internas após `round_started_live` agora executam sob `_mask_stream_delivery(...)` (`bind_stream_delivery(None)`), mantendo `state.attempt_revision` estável (`== 1`), evitando `_replacement = True` no `PublicResponseStream` e bloqueando `public_recovery()`/fallback após `429`/`5xx` em continuação.
4. **H1 — Rascunho privado em `visual_enabled`**: `live_allowed` passou a exigir `not visual_enabled`, impedindo vazamento de texto/raciocínio de rodadas de ensaio (`preview_miniapp`) ou reparo de `compose_message`, e `anchors` inclui `prior_done_items` quando aplicável.
5. **H2 — Retry 500 de 300 s e itens intercalados**: retry de áudio 300 s agora é bloqueado se `round_emitted_any` for `True`; `live_open_indices` garante que itens já abertos ao vivo recebam seu `output_item.done` mesmo após `local_seen=True`.
6. **M1 — `response.incomplete`, `hidden_ids` e `item.type`**: `prepend_output` aplicado também em `response.incomplete`, `hidden_ids` filtrado em `_rewrite_mixed_chunk`, e checagem de `item["type"] in ("function_call", "custom_tool_call")` alinhada.
7. **M2 — Isolamento de cache em `local_skills.py`**: `_DIR_CACHE` armazena `tuple(children)`, `_cached_skill_entry` retorna `dict(meta)` isolado, e a evicção só ocorre para chaves novas (`key not in cache`).
8. **M4 / L1 / L2 / L3**: adicionado kill-switch `FCC_CODEX_DISABLE_CODE_MODE=1` em `codex_model_catalog.py`; `execution.py` valida `routed.request.model == target.provider_model`; `context_runtime.py` aceita `session-id` ou `session_id` e chama `clear_context_usage_estimate()`; `pyproject.toml` restringe `"h2>=4.1.0,<5"`.

Validação final: `16/16` em `test_fcc_latency_optimizations.py` (`2,63 s`, total `216/216` nas 9 suítes) e `fcc-server` reiniciado ocioso (`PID 30218`, `{"status":"healthy"}`).




