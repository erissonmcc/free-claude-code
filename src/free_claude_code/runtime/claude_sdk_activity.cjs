'use strict';

/**
 * Observable activity from the Claude Agent SDK stream, not guessed reasoning
 * and not the `description` supplied as a tool input. The Work panel owns that
 * description. SDK model-generated summaries are forwarded separately.
 */
const aliases={read_file:'Read',write_file:'Write',edit_file:'Edit',search_files:'Grep',
  run_command:'Bash',list_directory:'LS',find_files:'Glob'};
const categories = {
  Bash: 'Executando comando', commandExecution: 'Executando comando',
  Read: 'Lendo arquivos', FileRead: 'Lendo arquivos',
  Write: 'Criando arquivos', FileWrite: 'Criando arquivos',
  Edit: 'Editando arquivos', FileEdit: 'Editando arquivos', MultiEdit: 'Editando arquivos',
  Glob: 'Procurando arquivos', Grep: 'Pesquisando no código', LS: 'Listando arquivos',
  WebSearch: 'Pesquisando na web', WebFetch: 'Consultando página',
  Skill: 'Usando skill', Agent: 'Executando subagente', Task: 'Executando tarefa',
  TaskOutput: 'Acompanhando tarefa',
};
function activityLabel(name) {
  if (typeof name !== 'string') return 'Usando ferramenta';
  const short = name.split('__').pop();
  return categories[aliases[short] || short] || 'Usando ferramenta';
}

function sdkActivityTracker() {
  const activeTools = new Map();
  let phase = 'thinking';
  let lastTool = '';
  const event = (phase, summary, heartbeat = false) => ({type:'sdk_progress', phase, summary, heartbeat});
  const toolStarted = (id, name, heartbeat = false) => {
    const key = typeof id === 'string' && id ? id : `tool:${name}`;
    const label = activityLabel(name);
    const duplicate = activeTools.get(key) === label;
    activeTools.set(key,label);
    lastTool = key;
    phase = 'tool';
    return duplicate && !heartbeat ? null : event('tool',label,heartbeat);
  };
  return message => {
    if (!message || typeof message !== 'object') return [];
    if (message.type === 'stream_event') {
      const source = message.event;
      if (source?.type === 'content_block_start') {
        if (source.content_block?.type === 'tool_use') {
          const id=source.content_block.id;
          const label=toolStarted(id,source.content_block.name);
          return label ? [label] : [];
        }
        if (source.content_block?.type === 'thinking' && !activeTools.size && phase !== 'thinking') {
          phase='thinking';
          return [event('thinking','Pensando...')];
        }
      }
      return [];
    }
    if (message.type === 'assistant') {
      const updates=[];
      for (const block of message.message?.content || []) {
        if (block.type === 'tool_use') {
          const label=toolStarted(block.id,block.name);
          if(label)updates.push(label);
        }
      }
      return updates;
    }
    if (message.type === 'tool_progress') {
      // SDK emits a heartbeat for long-running tools. Renew the on-screen
      // timestamp so the label does not expire while a command is still busy.
      const label=toolStarted(message.tool_use_id,message.tool_name,true);
      return label ? [label] : [];
    }
    if (message.type === 'user') {
      let completed=false;
      for (const block of message.message?.content || []) {
        if (block.type === 'tool_result') {
          const id=block.tool_use_id;
          if (typeof id === 'string') activeTools.delete(id);
          completed=true;
        }
      }
      if (!completed) return [];
      if (activeTools.size) {
        const label=activeTools.get(lastTool) || [...activeTools.values()].at(-1);
        return [event('tool',label,true)];
      }
      phase='thinking';
      return [event('thinking','Pensando...')];
    }
    if (message.type === 'system' && message.subtype === 'task_started') {
      return [event('tool','Executando subagente')];
    }
    if (message.type === 'system' && message.subtype === 'task_progress' && !message.summary) {
      return [event('tool','Acompanhando subagente',true)];
    }
    return [];
  };
}
module.exports={sdkActivityTracker,activityLabel};
