'use strict';
const PROGRESS_TOOL = 'mcp__progress__update';
const TOOL_PREFIX_RE = /^(?:bash|read|fileread|write|filewrite|edit|fileedit|multiedit|grep|glob|ls|webfetch|websearch|agent|task|skill|notebookedit|todowrite|tool|run_command|view_file|read_file|write_file|edit_file|mcp__[\w-]+)\s*[:\-–—]\s*/iu;
const PROGRESS_INSTRUCTIONS = 'Use mcp__progress__update before starting a meaningful work step and whenever switching to a new step, including analysis, comparison, and planning phases. Write a VERY SHORT public progress label in the user language (3 to 6 words, max 55 characters) stating ONLY the single action happening right now (e.g., "Lendo rotas do servidor", "Corrigindo filtro de skills", "Rodando testes unitários"). Never mention or prefix tool names like "Bash:", "Edit:", or "Read:". Never write full sentences, recap previous steps, combine multiple actions, or include private reasoning, secrets, or claims of work not performed. Replace the label by calling mcp__progress__update again whenever you move to a different action. Author each label from the actual task context; do not use generic tool categories or templates. This tool updates a separate progress indicator; continue using native tools normally. Do not call it for every token or repeat an unchanged step.';
function createPublicProgressServer(sdk, z, publish) {
  let previous = '';
  return sdk.createSdkMcpServer({name: 'progress', version: '1.0.0', tools: [sdk.tool(
    'update', 'Update the public progress indicator with a very short label (3-6 words, max 55 chars) for ONLY the current action.',
    {label: z.string().min(6).max(55)},
    async ({label}) => {
      let clean = label.replace(/\s+/gu, ' ').trim();
      while (TOOL_PREFIX_RE.test(clean)) clean = clean.replace(TOOL_PREFIX_RE, '').trim();
      if (clean) clean = clean.charAt(0).toUpperCase() + clean.slice(1);
      if (clean.length < 6 || clean.length > 55 || /https?:\/\/|(?:api[_-]?key|password|secret|token)\s*[:=]/iu.test(clean)) {
        return {isError: true, content: [{type: 'text', text: 'Provide a very short public label (6-55 chars, 3-6 words) for only the current action, without sensitive data.'}]};
      }
      if (clean !== previous) {previous = clean; publish({type: 'sdk_progress', phase: 'tool', summary: clean});}
      return {content: [{type: 'text', text: 'Progress updated.'}]};
    }, {annotations: {readOnlyHint: true, destructiveHint: false}})]});
}
module.exports = {PROGRESS_TOOL, PROGRESS_INSTRUCTIONS, createPublicProgressServer};
