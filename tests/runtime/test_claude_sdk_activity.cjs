const {test} = require('node:test');
const assert = require('node:assert/strict');
const {sdkActivityTracker,activityLabel}=require('../../src/free_claude_code/runtime/claude_sdk_activity.cjs');
const begin=(id,name)=>({type:'stream_event',event:{type:'content_block_start',content_block:{type:'tool_use',id,name}}});
const tool=(id,name)=>({type:'assistant',message:{content:[{type:'tool_use',id,name,input:{description:'Criar a pasta do novo projeto'}}]}});
const result=id=>({type:'user',message:{content:[{type:'tool_result',tool_use_id:id,content:'ok'}]}});

test('stream events begin a tool before complete assistant tool blocks, without leaking descriptions',()=>{
 const accept=sdkActivityTracker();
 assert.deepEqual(accept(begin('tool-1','Bash')),[{type:'sdk_progress',phase:'tool',summary:'Executando comando',heartbeat:false}]);
 assert.deepEqual(accept(tool('tool-1','Bash')),[]);
 assert.deepEqual(accept({type:'tool_progress',tool_use_id:'tool-1',tool_name:'Bash',elapsed_time_seconds:30,heartbeat:true}),[
 {type:'sdk_progress',phase:'tool',summary:'Executando comando',heartbeat:true}]);
 assert.deepEqual(accept(result('tool-1')),[{type:'sdk_progress',phase:'thinking',summary:'Pensando...',heartbeat:false}]);
});

test('subsequent tool calls renew progress even when category is unchanged',()=>{
 const accept=sdkActivityTracker();
 assert.equal(accept(tool('a','Read'))[0].summary,'Lendo arquivos');
 assert.equal(accept(tool('b','Read'))[0].summary,'Lendo arquivos');
 assert.equal(accept(result('a'))[0].summary,'Lendo arquivos');
 assert.equal(accept(result('b'))[0].summary,'Pensando...');
});

test('thinking, task start, partial stream and unrelated SDK messages keep progress event-only',()=>{
 const accept=sdkActivityTracker();
 assert.deepEqual(accept({type:'stream_event',event:{type:'content_block_delta',delta:{type:'thinking_delta',thinking:'private'}}}),[]);
 assert.deepEqual(accept({type:'stream_event',event:{type:'content_block_start',content_block:{type:'thinking'}}}),[]);
 assert.deepEqual(accept({type:'system',subtype:'task_started',task_id:'t'}),[
 {type:'sdk_progress',phase:'tool',summary:'Executando subagente',heartbeat:false}]);
 assert.deepEqual(accept({type:'system',subtype:'task_progress',task_id:'t',description:'sensitive',summary:undefined}),[
 {type:'sdk_progress',phase:'tool',summary:'Acompanhando subagente',heartbeat:true}]);
 assert.deepEqual(accept({type:'system',subtype:'task_progress',task_id:'t',summary:'Generated summary'}),[]);
});

test('tool-name mapping remains generic and reveals neither command nor args',()=>{
 assert.equal(activityLabel('mcp__phone__read_file'),'Lendo arquivos');
 assert.equal(activityLabel('WebSearch'),'Pesquisando na web');
 assert.equal(activityLabel('UnknownTool'),'Usando ferramenta');
});
