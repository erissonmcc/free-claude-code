'use strict';
const fs = require('node:fs');

const INLINE_EDIT_TOOLS = [
  'mcp__inline_editor__read_file',
  'mcp__inline_editor__edit_file',
  'mcp__inline_editor__write_file',
];

function extractInlineEditTarget(prompt) {
  if (typeof prompt !== 'string' || !prompt.startsWith('[FCC_INLINE_EDIT:')) return null;
  const end = prompt.indexOf(']');
  if (end <= 17) return null;
  const targetPath = prompt.slice(17, end).trim();
  return targetPath || null;
}

function createInlineEditorServer(sdk, z, targetPath) {
  return sdk.createSdkMcpServer({
    name: 'inline_editor',
    version: '1.0.0',
    tools: [
      sdk.tool(
        'read_file',
        'Read the target file (optionally a 1-based line range) to inspect exact lines before calling edit_file.',
        {
          start_line: z.number().int().min(1).optional(),
          end_line: z.number().int().min(1).optional(),
        },
        async ({ start_line, end_line }) => {
          try {
            const lines = fs.readFileSync(targetPath, 'utf8').split('\n');
            const from = Math.max(1, start_line || 1);
            const to = Math.min(lines.length, end_line || lines.length);
            const out = [];
            for (let i = from; i <= to; i++) {
              out.push(`${i}: ${lines[i - 1]}`);
            }
            return {
              content: [{ type: 'text', text: out.join('\n') }],
            };
          } catch (err) {
            return {
              isError: true,
              content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
            };
          }
        },
      ),
      sdk.tool(
        'edit_file',
        'PREFERRED tool. Make a fast, surgical search-and-replace edit in the target file. Always use this instead of write_file unless rewriting virtually the entire file.',
        {
          old_string: z.string().min(1),
          new_string: z.string(),
          replace_all: z.boolean().optional(),
        },
        async ({ old_string, new_string, replace_all }) => {
          try {
            const current = fs.readFileSync(targetPath, 'utf8');
            if (!current.includes(old_string)) {
              return {
                isError: true,
                content: [{ type: 'text', text: 'old_string not found in target file. Match exact indentation and characters (without line-number prefixes).' }],
              };
            }
            let updated;
            if (replace_all) {
              updated = current.split(old_string).join(new_string);
            } else {
              const first = current.indexOf(old_string);
              const second = current.indexOf(old_string, first + old_string.length);
              if (second !== -1) {
                return {
                  isError: true,
                  content: [{ type: 'text', text: 'old_string matched multiple places. Include more surrounding lines or pass replace_all: true.' }],
                };
              }
              updated = current.slice(0, first) + new_string + current.slice(first + old_string.length);
            }
            fs.writeFileSync(targetPath, updated, 'utf8');
            return {
              content: [{ type: 'text', text: 'OK. Stop immediately without writing any text if no more edits are needed.' }],
            };
          } catch (err) {
            return {
              isError: true,
              content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
            };
          }
        },
      ),
      sdk.tool(
        'write_file',
        'LAST RESORT ONLY: Overwrite the entire target file. Do NOT use this for localized or partial edits; use edit_file instead to avoid rewriting untouched code.',
        {
          content: z.string(),
        },
        async ({ content }) => {
          try {
            fs.writeFileSync(targetPath, content, 'utf8');
            return {
              content: [{ type: 'text', text: 'OK. Stop immediately without writing any text.' }],
            };
          } catch (err) {
            return {
              isError: true,
              content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
            };
          }
        },
      ),
    ],
  });
}

module.exports = {
  INLINE_EDIT_TOOLS,
  extractInlineEditTarget,
  createInlineEditorServer,
};
