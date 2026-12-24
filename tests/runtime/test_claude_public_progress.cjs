const {test} = require('node:test');
const assert = require('node:assert/strict');
const {createPublicProgressServer, PROGRESS_INSTRUCTIONS} = require('../../src/free_claude_code/runtime/claude_public_progress.cjs');
const sdk = {createSdkMcpServer: config => config, tool: (name, description, schema, handler) => ({name, handler})};
const z = {string: () => ({min() {return this;}, max() {return this;}})};
test('publishes model-authored contextual labels without tool-name templates', async () => {
  const events=[];
  const server=createPublicProgressServer(sdk,z,event=>events.push(event));
  const update=server.tools[0].handler;
  await update({label:'Inspecionando testes de Markdown em streaming'});
  await update({label:'Inspecionando testes de Markdown em streaming'});
  await update({label:'Ajustando mock do Reanimated nos testes'});
  assert.deepEqual(events.map(event=>event.summary),['Inspecionando testes de Markdown em streaming','Ajustando mock do Reanimated nos testes']);
  assert.ok(PROGRESS_INSTRUCTIONS.includes('actual task context'));
});
test('rejects invalid or sensitive labels without publishing', async () => {
  const events=[];
  const update=createPublicProgressServer(sdk,z,event=>events.push(event)).tools[0].handler;
  for (const label of ['a', 'x'.repeat(56), 'password=secret value']) assert.equal((await update({label})).isError,true);
  assert.equal(events.length,0);
});
