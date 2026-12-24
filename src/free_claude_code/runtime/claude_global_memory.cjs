'use strict';

const GLOBAL_MEMORY_TOOLS = [
  'mcp__global_memory__search',
  'mcp__global_memory__get',
  'mcp__global_memory__save',
];

const GLOBAL_MEMORY_BASE = 'http://127.0.0.1:8082/admin/api/code/memory/global';

function globalMemoryContext(digest) {
  const clean = typeof digest === 'string' ? digest.trim() : '';
  if (!clean) {
    return ' You have global memory tools (`mcp__global_memory__search`, `mcp__global_memory__get`, `mcp__global_memory__save`). Use `save` only for durable user preferences or recurring facts (never secrets or project-specific temporary details). Full-memory listing is intentionally unavailable.';
  }
  return `\n\n${clean}\n\nTo inspect details of a specific memory, call \`mcp__global_memory__get\` with its ID or \`mcp__global_memory__search\` with a non-empty term. Full-memory listing is intentionally unavailable. Use \`mcp__global_memory__save\` only for durable user preferences/facts (never secrets).`;
}

function createGlobalMemoryServer(sdk, z) {
  return sdk.createSdkMcpServer({
    name: 'global_memory',
    version: '1.0.0',
    tools: [
      sdk.tool(
        'search',
        'Search the user global memory by non-empty term. Returns at most a bounded subset of matches (never the whole memory).',
        {
          query: z.string().min(1).max(200),
          limit: z.number().int().min(1).max(20).optional(),
        },
        async ({ query, limit }) => {
          const url = `${GLOBAL_MEMORY_BASE}/search?q=${encodeURIComponent(query)}&limit=${limit || 10}`;
          const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
          const body = await res.text();
          return { isError: !res.ok, content: [{ type: 'text', text: body }] };
        },
        { annotations: { readOnlyHint: true, destructiveHint: false } },
      ),
      sdk.tool(
        'get',
        'Fetch one specific global memory entry by its exact ID (e.g. gm-1a2b3c4d).',
        { id: z.string().min(1).max(64) },
        async ({ id }) => {
          const url = `${GLOBAL_MEMORY_BASE}/entry?id=${encodeURIComponent(id)}`;
          const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
          const body = await res.text();
          return { isError: !res.ok, content: [{ type: 'text', text: body }] };
        },
        { annotations: { readOnlyHint: true, destructiveHint: false } },
      ),
      sdk.tool(
        'save',
        'Save a durable user preference, profile fact, or standing instruction into global memory. Never save secrets, tokens, or project-specific temporary debug notes.',
        {
          title: z.string().min(1).max(120),
          content: z.string().min(1).max(4000),
        },
        async ({ title, content }) => {
          const res = await fetch(`${GLOBAL_MEMORY_BASE}/entry`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title, content, source: 'agent' }),
            signal: AbortSignal.timeout(5000),
          });
          const body = await res.text();
          return { isError: !res.ok, content: [{ type: 'text', text: body }] };
        },
        { annotations: { readOnlyHint: false, destructiveHint: false } },
      ),
    ],
  });
}

module.exports = { GLOBAL_MEMORY_TOOLS, globalMemoryContext, createGlobalMemoryServer };
