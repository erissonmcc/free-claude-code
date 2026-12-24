const {progressSummaries} = require('./claude_progress_summaries.cjs');
const readline = require('node:readline');
const fs = require('node:fs');
const path = require('node:path');
const nodePrefix = process.env.PREFIX || path.dirname(path.dirname(process.execPath));
const globalSdkDirectory = path.join(nodePrefix, 'lib', 'node_modules', '@anthropic-ai', 'claude-agent-sdk');
let sdkDirectory = process.env.FCC_CLAUDE_AGENT_SDK_PATH || globalSdkDirectory;
let sdkPath = process.env.FCC_CLAUDE_AGENT_SDK_PATH ? path.join(sdkDirectory, 'sdk.mjs') : '@anthropic-ai/claude-agent-sdk';
if (!process.env.FCC_CLAUDE_AGENT_SDK_PATH) {
  try {
    sdkPath = require.resolve(sdkPath);
  } catch {
    const globalSdkEntry = path.join(globalSdkDirectory, 'sdk.mjs');
    if (fs.existsSync(globalSdkEntry)) sdkPath = globalSdkEntry;
  }
}
const { query } = require(sdkPath);
try {
  fs.accessSync(path.join(sdkDirectory, 'package.json'));
} catch {
  sdkDirectory = path.dirname(sdkPath);
}
const { ClaudeTextStream, ClaudeUsageStream } = require('./claude_agent_stream.cjs');
const { playwrightServer } = require('./claude_playwright.cjs');
const { settingsWithoutAppStopHook, userMcpServers } = require('./claude_app_settings.cjs');
const {compactionStatusTracker} = require('./claude_compaction_status.cjs');
const {PROGRESS_TOOL, PROGRESS_INSTRUCTIONS, createPublicProgressServer} = require('./claude_public_progress.cjs');
const {PROJECT_CREATE_TOOL, PROJECT_INSTRUCTIONS, createProjectsServer, projectContextInstructions} = require('./claude_projects_tool.cjs');
const {GLOBAL_MEMORY_TOOLS, globalMemoryContext, createGlobalMemoryServer} = require('./claude_global_memory.cjs');
const {INLINE_EDIT_TOOLS, extractInlineEditTarget, createInlineEditorServer} = require('./claude_inline_editor_tool.cjs');

const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
const lines = input[Symbol.asyncIterator]();
const pending = new Map();
let nextPermission = 0;
const send = (value) => process.stdout.write(`${JSON.stringify(value)}\n`);

async function readInput() {
  const value = await lines.next();
  if (value.done) throw new Error('FCC closed the Agent SDK bridge.');
  return JSON.parse(value.value);
}

async function main() {
  const request = await readInput();
  if (request.type === 'fork') {
    const {forkAtMessage, forkBeforeTurn} = require('./claude_session_fork.cjs');
    const result = await (request.rewind ? forkBeforeTurn : forkAtMessage)(require(sdkPath), request);
    send({type: 'fork', sessionId: result.sessionId});
    return;
  }
  const inlineEditTarget = extractInlineEditTarget(request.prompt);
  const isInlineEdit = Boolean(inlineEditTarget);
  const playwright = !isInlineEdit && process.env.FCC_PLAYWRIGHT_MCP === '1'
    ? await playwrightServer({
        sessionId: request.sessionId,
        createConnection: require('@playwright/mcp').createConnection,
        gcloud: process.env.FCC_GCLOUD_BIN,
        python: request.python,
        env: process.env,
      })
    : undefined;
  const sdk = require(sdkPath);
  const sdkRequire = require('node:module').createRequire(require.resolve(sdkPath));
  const zod = sdkRequire('zod');
  const progress = isInlineEdit ? undefined : createPublicProgressServer(sdk, zod, send);
  const projects = isInlineEdit ? undefined : createProjectsServer(sdk, zod);
  const globalMemory = isInlineEdit ? undefined : createGlobalMemoryServer(sdk, zod);
  const inlineEditor = isInlineEdit ? createInlineEditorServer(sdk, zod, inlineEditTarget) : undefined;
  const options = {
    cwd: request.cwd,
    model: request.model,
    effort: request.effort || undefined,
    ...(request.fast ? { thinking: { type: 'disabled' } } : {}),
    permissionMode: request.permissionMode,
    // Keep the CLI's global Stop hook untouched, but do not load it in
    // app-launched Agent SDK conversations. Other user settings and hooks
    // are passed explicitly; project/local settings retain their sources.
    settingSources: isInlineEdit ? [] : ['project', 'local'],
    settings: isInlineEdit ? {} : settingsWithoutAppStopHook(),
    strictMcpConfig: isInlineEdit,
    tools: isInlineEdit ? [] : { type: 'preset', preset: 'claude_code' },
    allowedTools: isInlineEdit ? INLINE_EDIT_TOOLS : [PROGRESS_TOOL, PROJECT_CREATE_TOOL, ...GLOBAL_MEMORY_TOOLS, 'TodoWrite', 'TaskCreate', 'TaskUpdate', 'TaskList', 'TaskGet'],
    mcpServers: isInlineEdit
      ? { inline_editor: inlineEditor }
      : {
          ...userMcpServers(request.cwd),
          ...(progress ? {progress} : {}),
          ...(projects ? {projects} : {}),
          ...(globalMemory ? {global_memory: globalMemory} : {}),
          ...(playwright ? {playwright: playwright.config} : {}),
        },
    env: isInlineEdit
      ? {
          ...request.env,
          CLAUDE_CODE_DISABLE_CLAUDE_MDS: '1',
          CLAUDE_CODE_DISABLE_AUTO_MEMORY: '1',
        }
      : request.env,
    includePartialMessages: true,
    // Native SDK summaries are model-generated for subagents only. This
    // option does not fabricate progress text for the main Claude thread.
    agentProgressSummaries: !isInlineEdit,
    systemPrompt: isInlineEdit
      ? 'You are a silent, fast inline single-file code editor. Your ONLY tools are mcp__inline_editor__read_file, mcp__inline_editor__edit_file, and mcp__inline_editor__write_file. The file content with 1-based line numbers is provided in the prompt (and you may call read_file if you need to re-check lines). ALWAYS prefer minimal, surgical calls to edit_file that touch ONLY the lines needed — NEVER rewrite untouched parts of the file with write_file unless the user explicitly asks for a full-file rewrite. Never include line-number prefixes ("N: ") in old_string/new_string/content. NEVER output any text, prose, greetings, explanations, markdown, or summaries before or after tool calls. After applying the edit(s), stop immediately with NO text output.'
      : {
      type: 'preset',
      preset: 'claude_code',
      append: PROGRESS_INSTRUCTIONS + ' ' + PROJECT_INSTRUCTIONS + projectContextInstructions({sessionId: request.sessionId, cwd: request.cwd}) + globalMemoryContext(request.globalMemoryDigest) + ' To show an image directly in the chat, embed it on its own Markdown line as `![description](URL)`. One image is supported; consecutive images form a gallery. For an existing or generated raster image in the workspace, use `http://127.0.0.1:8082/admin/api/code/files/preview/<root_b64>/<relative_path>`. Replace root_b64 with the URL-safe Base64 encoding of the absolute project directory (UTF-8, no padding or line breaks), and URL-encode each segment of the file path relative to that directory. Use a real PNG, JPEG, GIF, or WebP file in the project and verify the preview URL returns the image before replying. For web images, use verified direct HTTPS image URLs from available tools such as `image_search`. Do not invent URLs. Include images when requested or when they help answer the user. For images grouped vertically in one gallery, emit one Markdown fenced block named `images-column` containing a JSON array of objects with `url` and `alt`. When working on a multi-step task (3+ distinct steps) or whenever the user asks to create or track steps, tasks, or a checklist, call TodoWrite (or TaskCreate/TaskUpdate) to keep the live step checklist updated in the UI instead of only writing a static numbered list in text. For casual greetings, small talk, or trivial messages (e.g. "oi", "olá", "tudo bem?", quick direct questions), reply directly in plain text WITHOUT calling any tools or skills (never invoke using-superpowers or workflow skills for greetings or trivial chat). Only invoke skills when the user explicitly requests one (e.g. $skill-name) or when a substantial task genuinely needs that skill. At the beginning of each actionable user turn, before your first tool call, briefly tell the user what you intend to do in their language. When the user reports a bug, broken behavior, or unexpected symptom, treat it as a full investigate-and-fix task: inspect the actual codebase, trace the root cause, explore viable fixes or technical workarounds, implement the fix, and verify it before ending your turn. Do not stop after a single superficial check, web/doc lookup, or preliminary diagnosis. If you find an interesting intermediate insight or platform nuance, share it briefly mid-turn and keep investigating and fixing in the same turn instead of treating it as your final response. Only finish without code changes after thoroughly inspecting the relevant code and confirming that no viable fix or workaround exists. Use the built-in Read, Write, Edit, Glob, Grep, and Bash tools directly in this Termux environment for project files and commands. Keep work within the user-selected working directory unless they ask otherwise. Use mcp__playwright__* tools for browser work when that MCP is configured. To start a background server or long-running process that must stay alive after your turn ends, launch it detached with setsid or nohup and redirected stdio (e.g. nohup cmd </dev/null >server.log 2>&1 &) in a normal Bash call instead of run_in_background, because run_in_background tasks are stopped when the turn finishes. When the user sends additional requests while you are still working on an unfinished request (including after a mid-run steering message), organize all pending requests into a FIFO queue in the order received: briefly acknowledge the new request(s), finish and verify the first unfinished request completely before starting the next, and then execute each remaining queued request sequentially in arrival order unless the user explicitly asks to cancel, replace, or reprioritize the current task.',
      snapshot: false,
    },
    pathToClaudeCodeExecutable: request.binary,
    ...(request.resume ? { resume: request.sessionId } : { sessionId: request.sessionId }),
    canUseTool: async (toolName, inputData) => {
      const id = String(++nextPermission);
      send({ type: 'permission', id, tool: toolName, input: inputData });
      return new Promise((resolve) => pending.set(id, resolve));
    },
  };
  const queued = [];
  const pendingSteer = [];
  let wake;
  let closed = false;
  let sdkQuery = null;
  const activeToolIds = new Set();
  let interruptAfterTools = false;
  let awaitingInterruptResult = false;
  const triggerSteeringInterrupt = async () => {
    if (!sdkQuery || typeof sdkQuery.interrupt !== 'function') return;
    try {
      await sdkQuery.interrupt();
    } catch (error) {
      // Streaming input remains queued in pendingSteer even if an interrupt
      // races the end of a turn. Never duplicate or silently lose it.
      send({type: 'interrupt_warning', message: error instanceof Error ? error.message : 'interrupt failed'});
    }
  };
  const closePrompt = () => {
    closed = true;
    if (wake) { wake(); wake = undefined; }
  };
  const IMAGE_MEDIA_TYPES = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
  };
  const MAX_INLINE_IMAGE_BYTES = 5 * 1024 * 1024;
  const buildUserContent = (text) => {
    const marker = '\n\nAttachments:\n';
    const idx = text.lastIndexOf(marker);
    if (idx < 0) return text;
    const baseText = text.slice(0, idx);
    const rawLines = text.slice(idx + marker.length).split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!rawLines.length) return text;
    const imageBlocks = [];
    const remainingPaths = [];
    for (const filePath of rawLines) {
      const ext = path.extname(filePath).toLowerCase();
      const mediaType = IMAGE_MEDIA_TYPES[ext];
      if (!mediaType) {
        remainingPaths.push(filePath);
        continue;
      }
      try {
        const stat = fs.statSync(filePath);
        if (!stat.isFile() || stat.size <= 0 || stat.size > MAX_INLINE_IMAGE_BYTES) {
          remainingPaths.push(filePath);
          continue;
        }
        const data = fs.readFileSync(filePath).toString('base64');
        imageBlocks.push({
          type: 'image',
          source: { type: 'base64', media_type: mediaType, data },
        });
      } catch {
        remainingPaths.push(filePath);
      }
    }
    if (!imageBlocks.length) return text;
    const textPart = remainingPaths.length
      ? `${baseText.trimEnd()}\n\nAttachments:\n${remainingPaths.join('\n')}`
      : (baseText.trim() || 'Analise a imagem anexada.');
    return [...imageBlocks, { type: 'text', text: textPart }];
  };
  const enqueue = (text) => {
    if (closed) return false;
    queued.push({type: 'user', session_id: request.sessionId, parent_tool_use_id: null,
      message: { role: 'user', content: buildUserContent(text) }});
    if (wake) { wake(); wake = undefined; }
    return true;
  };
  async function* prompt() {
    while (queued.length || !closed) {
      if (queued.length) {
        yield queued.shift();
      } else await new Promise((resolve) => { wake = resolve; });
    }
  }
  enqueue(request.prompt);
  const inputTask = (async () => {
    while (true) {
      const line = await lines.next();
      if (line.done) break;
      let message;
      try { message = JSON.parse(line.value); } catch { continue; }
      if (message.type === 'user_message' && typeof message.text === 'string') {
        if (!closed && typeof message.operation_id === 'string' && message.operation_id) {
          // Hold steered messages in pendingSteer until active tools finish and
          // the interrupted turn emits its result frame, so an eager SDK prompt
          // pump never injects a new user turn mid-tool or before interrupt().
          const canInterrupt = Boolean(sdkQuery && typeof sdkQuery.interrupt === 'function');
          if (!canInterrupt) {
            if (!enqueue(message.text)) continue;
            send({ type: 'message_ack', operation_id: message.operation_id });
            continue;
          }
          pendingSteer.push(message.text);
          send({ type: 'message_ack', operation_id: message.operation_id });
          if (activeToolIds.size > 0) {
            interruptAfterTools = true;
          } else if (!awaitingInterruptResult) {
            awaitingInterruptResult = true;
            await triggerSteeringInterrupt();
          }
        }
      } else if (message.type === 'update_settings') {
        if (sdkQuery) {
          if (typeof message.permissionMode === 'string' && typeof sdkQuery.setPermissionMode === 'function') {
            sdkQuery.setPermissionMode(message.permissionMode).catch(() => {});
          }
          if (typeof message.model === 'string' && message.model && typeof sdkQuery.setModel === 'function') {
            sdkQuery.setModel(message.model).catch(() => {});
          }
        }
      } else if (message.type === 'permission_response') {
        const resolve = pending.get(String(message.id));
        if (resolve) {
          pending.delete(String(message.id));
          resolve(message.approved
            ? { behavior: 'allow', updatedInput: message.input }
            : { behavior: 'deny', message: message.message || 'The user declined this action.' });
        }
      }
    }
    closePrompt();
    for (const resolve of pending.values()) resolve({ behavior: 'deny', message: 'FCC closed the Agent SDK bridge.' });
    pending.clear();
  })();

  try {
    const textStream = new ClaudeTextStream();
    const usageStream = new ClaudeUsageStream();
    sdkQuery = query({ prompt: prompt(), options });
    const compactionStatus = compactionStatusTracker();
    const progressToolIds = new Set();
    let assistantError = null;
    const summaries = isInlineEdit
      ? { accept() {}, stop() {} }
      : progressSummaries({
          query,
          options,
          summaryModel: request.summaryModel || options.model,
          userPrompt: request.prompt || '',
          publish: send,
        });
    try {
    for await (const message of sdkQuery) {
      summaries.accept(message);
      const compactionEvent = compactionStatus(message);
      if (compactionEvent) send(compactionEvent);

      const tokens = usageStream.accept(message);
      if (tokens !== null) send({ type: 'usage', tokens });
      for (const frame of textStream.accept(message)) send(frame);
      // Forward summaries authored by the SDK/model instead of constructing
      // supposed thoughts from the last chat message. Background tasks may
      // emit summaries; the main agent is not promised periodic summaries.
      if (message.type === 'tool_use_summary' && typeof message.summary === 'string') {
        send({type: 'sdk_progress', phase: 'summary', summary: message.summary});
      } else if (message.type === 'system' && message.subtype === 'task_progress'
          && typeof message.summary === 'string' && message.summary.trim()) {
        send({type: 'sdk_progress', phase: 'summary', summary: message.summary});
      }
      if (message.type === 'assistant') {
        if (!message.parent_tool_use_id) {
          if (message.error || message.isApiErrorMessage) {
            const errorText = message.message?.content?.find(block => block.type === 'text')?.text;
            const summary = errorText?.split(/\n\s*Upstream error:/i, 1)[0].trim();
            assistantError = summary || `Claude API error: ${message.error || 'unknown error'}`;
          } else if (message.message?.model !== '<synthetic>') {
            assistantError = null;
          }
        }
        for (const block of message.message.content || []) {
          if (block.type === 'tool_use') {
            if (block.id) activeToolIds.add(block.id);
            if (block.name === PROGRESS_TOOL) progressToolIds.add(block.id);
            else send({ type: 'tool_call', id: block.id, name: block.name, input: block.input });
          }
        }
      } else if (message.type === 'user') {
        for (const block of message.message.content || []) {
          if (block.type === 'tool_result') {
            if (block.tool_use_id) activeToolIds.delete(block.tool_use_id);
            if (!progressToolIds.delete(block.tool_use_id)) send({ type: 'tool_result', id: block.tool_use_id, content: block.content, error: block.is_error });
          }
        }
        if (interruptAfterTools && activeToolIds.size === 0 && pendingSteer.length > 0 && !awaitingInterruptResult) {
          interruptAfterTools = false;
          awaitingInterruptResult = true;
          await triggerSteeringInterrupt();
        }
      } else if (message.type === 'result') {
        activeToolIds.clear();
        interruptAfterTools = false;
        awaitingInterruptResult = false;
        // An interrupted or finishing turn has ended while steered messages
        // remain pending. Deliver them now on this same query and continue.
        if (pendingSteer.length > 0) {
          const batch = pendingSteer.splice(0, pendingSteer.length);
          assistantError = null;
          enqueue(batch.join('\n\n'));
        } else {
          if (assistantError) send({ type: 'error', message: assistantError });
          else send({ type: 'result', subtype: message.subtype, result: message.result, usage: message.usage, cost: message.total_cost_usd });
          closePrompt();
          if (queued.length === 0) break;
        }
      }
    }
    } finally {summaries.stop();}
  } catch (error) {
    send({ type: 'error', message: error instanceof Error ? error.message : String(error) });
    process.exitCode = 1;
  } finally {
    if (playwright) await playwright.close().catch(() => {});
    closePrompt();
    input.close();
    process.stdin.pause();
    await inputTask;
  }
}

main().then(
  () => process.stdout.write('', () => process.exit(process.exitCode || 0)),
  error => { send({type: 'error', error: error.message}); process.stdout.write('', () => process.exit(1)); },
);
