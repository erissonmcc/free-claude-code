'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const {
  PROJECT_CREATE_TOOL,
  createProjectsServer,
  projectContextInstructions,
} = require('../../src/free_claude_code/runtime/claude_projects_tool.cjs');

test('create_project tool requires name, description, and existing folder path and persists project', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'fcc-projects-tool-'));
  const projectsFile = path.join(tmpRoot, 'projects.json');
  const projectDir = path.join(tmpRoot, 'LiveVault');
  fs.mkdirSync(projectDir);

  const prev = process.env.FCC_PROJECTS_FILE;
  process.env.FCC_PROJECTS_FILE = projectsFile;
  try {
    const fakeSdk = {
      createSdkMcpServer: (config) => config,
      tool: (name, description, schema, handler) => ({ name, description, schema, handler }),
    };
    const fakeZ = {
      string: () => ({ min: () => ({ max: () => ({}) }) }),
    };
    const server = createProjectsServer(fakeSdk, fakeZ);
    assert.equal(server.name, 'projects');
    assert.equal(PROJECT_CREATE_TOOL, 'mcp__projects__create_project');
    const tool = server.tools.find((t) => t.name === 'create_project');
    assert.ok(tool);

    // Reject missing description
    const missingDesc = await tool.handler({ name: 'LiveVault', description: '   ', path: projectDir });
    assert.equal(missingDesc.isError, true);

    // Reject non-existent directory
    const missingDir = await tool.handler({
      name: 'LiveVault',
      description: 'App de streaming',
      path: path.join(tmpRoot, 'does-not-exist'),
    });
    assert.equal(missingDir.isError, true);

    // Succeed with valid name, description, and folder
    const ok = await tool.handler({
      name: 'LiveVault',
      description: 'App de streaming e catálogo pessoal',
      path: projectDir,
    });
    assert.notEqual(ok.isError, true);
    const body = JSON.parse(ok.content[0].text);
    assert.equal(body.created, true);
    assert.equal(body.project.name, 'LiveVault');
    assert.equal(body.project.description, 'App de streaming e catálogo pessoal');
    assert.equal(body.project.cwd, fs.realpathSync(projectDir));

    const persisted = JSON.parse(fs.readFileSync(projectsFile, 'utf8'));
    assert.equal(persisted.projects.length, 1);
    assert.equal(persisted.projects[0].id, body.project.id);

    // Only explicit membership supplies project context, even for legacy projects
    const ctxByCwd = projectContextInstructions({ sessionId: 's-any', cwd: projectDir });
    assert.equal(ctxByCwd, '');
    persisted.projects[0].auto_include_folder_chats = true;
    fs.writeFileSync(projectsFile, JSON.stringify(persisted));
    assert.equal(projectContextInstructions({ sessionId: 's-any', cwd: projectDir }), '');
    persisted.projects[0].session_ids = ['s-linked'];
    fs.writeFileSync(projectsFile, JSON.stringify(persisted));
    const ctxLinked = projectContextInstructions({ sessionId: 's-linked', cwd: projectDir });
    assert.match(ctxLinked, /Active Project Context/);

    const ctxUnrelated = projectContextInstructions({ sessionId: 's-other', cwd: tmpRoot });
    assert.equal(ctxUnrelated, '');
  } finally {
    if (prev === undefined) delete process.env.FCC_PROJECTS_FILE;
    else process.env.FCC_PROJECTS_FILE = prev;
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
