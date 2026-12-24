// SDK history may split one assistant message into one record per content block.
// Resolve the visible message ID + block index to that record's UUID.
function selectedAssistant(messages, itemId) {
  const match = /^text:(.+):(\d+)$/.exec(itemId || '');
  if (!match) return [];
  const [, nativeId, rawIndex] = match;
  const blockIndex = Number(rawIndex);
  const topLevel = messages.map((entry, index) => ({entry, index})).filter(({entry}) =>
    entry.type === 'assistant' && !entry.parent_tool_use_id);

  const byUuid = topLevel.filter(({entry}) => entry.uuid === nativeId &&
    (entry.message?.content || []).some((block, index) => index === blockIndex && block.type === 'text'));
  if (byUuid.length) return byUuid;

  const matches = [];
  let offset = 0;
  let currentMessageId;
  for (const candidate of topLevel) {
    const {entry} = candidate;
    const messageId = entry.message?.id;
    if (messageId !== nativeId) {
      currentMessageId = undefined;
      offset = 0;
      continue;
    }
    if (currentMessageId !== messageId) {
      currentMessageId = messageId;
      offset = 0;
    }
    const content = entry.message?.content || [];
    const localIndex = blockIndex - offset;
    if (localIndex >= 0 && localIndex < content.length && content[localIndex].type === 'text') {
      matches.push(candidate);
    }
    offset += content.length;
  }
  return matches;
}

// Resolve the visible block to the SDK transcript UUID; never fall back to the latest turn.
async function forkAtMessage(sdk, request) {
  const messages = await sdk.getSessionMessages(request.sessionId, {dir: request.cwd});
  const candidates = selectedAssistant(messages, request.itemId);
  if (candidates.length !== 1) throw new Error('Não foi possível localizar esta resposta no histórico nativo. A conversa original foi preservada.');
  return sdk.forkSession(request.sessionId, {dir: request.cwd, upToMessageId: candidates[0].entry.uuid, title: request.title});
}
module.exports = {forkAtMessage};

async function forkBeforeTurn(sdk, request) {
  const messages = (await sdk.getSessionMessages(request.sessionId, {dir: request.cwd})).filter(entry => !entry.parent_tool_use_id);
  const selected = selectedAssistant(messages, request.itemId);
  if (selected.length !== 1) throw new Error('A resposta selecionada não foi localizada no histórico nativo.');
  const prompt = request.prompt.startsWith('/fast ') ? request.prompt.slice(6).trim() : request.prompt;
  const text = entry => typeof entry.message?.content === 'string' ? entry.message.content :
    (entry.message?.content || []).filter(block=>block.type === 'text').map(block=>block.text).join('');
  let user = selected[0].index - 1;
  while (user >= 0 && !(messages[user].type === 'user' && text(messages[user]) === prompt)) user--;
  if (user < 0) throw new Error('A pergunta original não foi localizada. O histórico foi preservado.');
  if (user === 0) return {sessionId:null}; // First turn: begin a fresh native session.
  return sdk.forkSession(request.sessionId, {dir:request.cwd, upToMessageId:messages[user-1].uuid, title:request.title});
}
module.exports.forkBeforeTurn = forkBeforeTurn;
