const {test} = require('node:test');
const assert = require('node:assert/strict');
const {progressSummaries} = require('../../src/free_claude_code/runtime/claude_progress_summaries.cjs');
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
test('summarizes changing analysis and tool calls using summaryModel and userPrompt', async () => {
  const events=[], requests=[];
  const summaries = progressSummaries({
    options: {model:'heavy-model'},
    summaryModel: 'github_copilot/mai-code-2-flash',
    userPrompt: 'Criar jogo da cobrinha',
    publish: event=>events.push(event),
    query: async function* (request) {
      requests.push(request);
      yield {type:'result',subtype:'success',result:requests.length===1?'Planejando controles do jogo':'Ajustando cores do jogo'};
    },
  });
  try {
    summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{thinking:'Planning the snake game controls and keyboard input'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
    await pause(180);
    summaries.accept({type:'assistant',message:{content:[{type:'tool_use',name:'Edit',input:{file_path:'index.html',old_string:'a',new_string:'b'}}]}});
    await pause(25);
    assert.equal(events.length,2);
    assert.equal(requests[0].options.model,'github_copilot/mai-code-2-flash');
    assert.ok(requests[0].prompt.includes('Criar jogo da cobrinha'));
    assert.ok(requests[1].prompt.includes('Progressos anteriores exibidos:\n- Planejando controles do jogo'));
    assert.ok(requests[1].prompt.includes('Edit: index.html'));
    assert.deepEqual(requests[0].options.tools,[]);
    assert.equal(requests[0].options.persistSession,false);
  } finally {summaries.stop();}
});
test('unchanged activity makes no repeated model calls and stopped work emits nothing', async () => {
  let calls=0;
  const summaries=progressSummaries({options:{},publish:()=>{throw Error('stale');}, query:async function*(){calls++; yield {type:'result',subtype:'success',result:''};}});
  summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}});
  summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{thinking:'A sufficiently long public activity description'}}});
  summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
  await pause(180); summaries.stop(); await pause(15);
  assert.equal(calls,1);
});
test('triggers immediately on each tool call and thinking block without any timer', async () => {
  const events=[], requests=[];
  const summaries = progressSummaries({
    options: {model:'heavy'},
    summaryModel: 'nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b',
    userPrompt: 'Corrigir seletor de modelo',
    publish: event=>events.push(event),
    query: async function* (request) {
      requests.push(request);
      yield {type:'result',subtype:'success',result:requests.length===1?'Analisando seletor de modelo':'Editando NativeProjectsScreen.kt'};
    },
  });
  try {
    summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{thinking:'Checking why model menu closes'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
    await pause(20);
    summaries.accept({type:'assistant',message:{content:[{type:'tool_use',name:'Edit',input:{file_path:'NativeProjectsScreen.kt'}}]}});
    await pause(20);
    assert.deepEqual(events.map(e=>e.summary),['Analisando seletor de modelo','Editando NativeProjectsScreen.kt']);
  } finally {summaries.stop();}
});

test('replaces stale thoughts on new thinking block, prioritizes current tool input, and blocks A->B->A summary cycles', async () => {
  const events=[], requests=[];
  const replies = [
    'Analisando rota de login',
    'Editando auth_controller.py',
    'Analisando rota de login.', // cycle/duplicate of earlier summary (with punctuation) -> must be suppressed
    'Executando testes de auth',
  ];
  let idx = 0;
  const summaries = progressSummaries({
    options: {model:'heavy'},
    summaryModel: 'fast',
    userPrompt: 'Corrigir autenticação',
    publish: event=>events.push(event),
    query: async function* (request) {
      requests.push(request);
      yield {type:'result',subtype:'success',result:replies[idx++] || ''};
    },
  });
  try {
    // 1. Old thinking block
    summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{thinking:'OLD_THOUGHT_TOKEN checking old login route'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
    await pause(30);

    // 2. Tool call streamed with partial_json
    summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'tool_use',name:'Edit'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{partial_json:'{"file_path":"auth_controller.py"}'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
    await pause(30);

    // 3. New thinking block must NOT include OLD_THOUGHT_TOKEN; repeated summary must be suppressed
    summaries.accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_delta',delta:{thinking:'NEW_THOUGHT_TOKEN now verifying auth tests'}}});
    summaries.accept({type:'stream_event',event:{type:'content_block_stop'}});
    await pause(30);

    // 4. Next tool call emits fresh summary
    summaries.accept({type:'assistant',message:{content:[{type:'tool_use',name:'Bash',input:{command:'pytest tests/test_auth.py'}}]}});
    await pause(30);

    assert.equal(requests.length, 4);
    assert.ok(requests[1].prompt.includes('AÇÃO ATUAL AGORA (prioridade máxima - ferramenta em execução):\nEdit: auth_controller.py'));
    assert.ok(requests[2].prompt.includes('NEW_THOUGHT_TOKEN'));
    assert.ok(!requests[2].prompt.includes('OLD_THOUGHT_TOKEN'));
    assert.deepEqual(events.map(e=>e.summary), [
      'Analisando rota de login',
      'Editando auth_controller.py',
      'Executando testes de auth',
    ]);
  } finally {summaries.stop();}
});

test('strips tool name prefixes like Bash: or Edit: from published progress labels', async () => {
  const events = [];
  const replies = ['Bash: rodando testes unitários', 'Edit: ajustando sidebar'];
  let idx = 0;
  const summaries = progressSummaries({
    options: {model:'heavy'},
    summaryModel: 'fast',
    userPrompt: 'Testar projeto',
    publish: event => events.push(event),
    query: async function* () {
      yield {type:'result',subtype:'success',result:replies[idx++] || ''};
    },
  });
  try {
    summaries.accept({type:'assistant',message:{content:[{type:'tool_use',name:'Bash',input:{command:'pytest'}}]}});
    await pause(30);
    summaries.accept({type:'assistant',message:{content:[{type:'tool_use',name:'Edit',input:{file_path:'Sidebar.kt'}}]}});
    await pause(30);
    assert.deepEqual(events.map(e => e.summary), [
      'Rodando testes unitários',
      'Ajustando sidebar',
    ]);
  } finally {summaries.stop();}
});
