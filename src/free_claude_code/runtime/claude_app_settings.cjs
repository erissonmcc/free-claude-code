'use strict';
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');

/**
 * Load the user's regular Claude settings for sessions launched by this app,
 * except for the user's Stop hook. The separate Claude Code CLI keeps its
 * original settings and hooks, and no on-disk settings are modified.
 * The SDK loads local/project settings normally and receives this sanitized
 * user configuration as an inline flag settings layer.
 */
function settingsWithoutAppStopHook(home = os.homedir()) {
  const filename = path.join(home, '.claude', 'settings.json');
  let settings = {};
  try {
    const loaded = JSON.parse(fs.readFileSync(filename, 'utf8'));
    if (loaded && typeof loaded === 'object' && !Array.isArray(loaded)) settings = loaded;
  } catch (error) {
    if (error?.code !== 'ENOENT') throw error;
  }
  const hooks = settings.hooks && typeof settings.hooks === 'object'
    && !Array.isArray(settings.hooks) ? {...settings.hooks} : {};
  delete hooks.Stop;
  return {autoCompactEnabled: true, ...settings, hooks: {...hooks, Stop: []}};
}

function readJsonObject(filename) {
  try {
    const loaded = JSON.parse(fs.readFileSync(filename, 'utf8'));
    return loaded && typeof loaded === 'object' && !Array.isArray(loaded) ? loaded : {};
  } catch {
    return {};
  }
}

/**
 * Load user-level (~/.claude.json) and project-level (<cwd>/.mcp.json) MCP
 * server definitions so Claude Agent SDK sessions launched by the app expose
 * the same MCP tools configured in Claude Code CLI.
 */
function userMcpServers(cwd, home = os.homedir()) {
  const servers = {};
  const claudeJson = readJsonObject(path.join(home, '.claude.json'));
  if (claudeJson.mcpServers && typeof claudeJson.mcpServers === 'object' && !Array.isArray(claudeJson.mcpServers)) {
    Object.assign(servers, claudeJson.mcpServers);
  }
  if (cwd && claudeJson.projects && typeof claudeJson.projects === 'object') {
    const resolvedCwd = path.resolve(cwd);
    const projectEntry = claudeJson.projects[cwd] || claudeJson.projects[resolvedCwd];
    if (projectEntry && projectEntry.mcpServers && typeof projectEntry.mcpServers === 'object' && !Array.isArray(projectEntry.mcpServers)) {
      Object.assign(servers, projectEntry.mcpServers);
    }
  }
  if (cwd) {
    const projectMcp = readJsonObject(path.join(cwd, '.mcp.json'));
    if (projectMcp.mcpServers && typeof projectMcp.mcpServers === 'object' && !Array.isArray(projectMcp.mcpServers)) {
      Object.assign(servers, projectMcp.mcpServers);
    }
  }
  return servers;
}

module.exports = {settingsWithoutAppStopHook, userMcpServers};
