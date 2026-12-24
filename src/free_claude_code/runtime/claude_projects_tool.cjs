'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const PROJECT_CREATE_TOOL = 'mcp__projects__create_project';
const PROJECT_INSTRUCTIONS =
  'Use mcp__projects__create_project whenever the user asks to create or register a project in the app. You must provide name, description, and path (an existing directory path for the project).';

function projectsFilePath() {
  const override = (process.env.FCC_PROJECTS_FILE || '').trim();
  if (override) {
    return override.startsWith('~')
      ? path.join(os.homedir(), override.slice(1))
      : path.resolve(override);
  }
  return path.join(os.homedir(), '.fcc', 'projects.json');
}

function resolveProjectDirectory(rawPath) {
  const trimmed = String(rawPath || '').trim();
  if (!trimmed || trimmed.includes('\0')) {
    throw new Error('Pasta do projeto inválida.');
  }
  const expanded = trimmed === '~'
    ? os.homedir()
    : trimmed.startsWith('~/')
      ? path.join(os.homedir(), trimmed.slice(2))
      : trimmed;
  let resolved;
  try {
    resolved = fs.realpathSync(expanded);
  } catch {
    throw new Error(`Pasta do projeto não encontrada: ${trimmed}`);
  }
  let stat;
  try {
    stat = fs.statSync(resolved);
  } catch {
    throw new Error(`Não foi possível acessar a pasta do projeto: ${trimmed}`);
  }
  if (!stat.isDirectory()) {
    throw new Error('O caminho informado não é uma pasta.');
  }
  return resolved.length > 1 ? resolved.replace(/\/+$/u, '') : resolved;
}

function readProjects(filePath) {
  if (!fs.existsSync(filePath)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    if (!parsed || !Array.isArray(parsed.projects)) return [];
    return parsed.projects.filter(
      (entry) =>
        entry &&
        typeof entry === 'object' &&
        typeof entry.id === 'string' &&
        entry.id.trim() &&
        typeof entry.name === 'string' &&
        entry.name.trim() &&
        typeof entry.cwd === 'string' &&
        entry.cwd.trim()
    );
  } catch {
    return [];
  }
}

function writeProjects(filePath, projects) {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tempPath = path.join(dir, `.projects-${process.pid}-${crypto.randomUUID()}.tmp`);
  const payload = `${JSON.stringify({ version: 1, projects }, null, 2)}\n`;
  try {
    fs.writeFileSync(tempPath, payload, 'utf8');
    fs.renameSync(tempPath, filePath);
  } catch (error) {
    try {
      fs.unlinkSync(tempPath);
    } catch {}
    throw error;
  }
}

function createProjectRecord({ name, description, path: folderPath }) {
  const cleanName = String(name || '').trim();
  const cleanDescription = String(description || '').trim();
  if (!cleanName || cleanName.length > 120) {
    throw new Error('Informe um nome válido para o projeto (1 a 120 caracteres).');
  }
  if (!cleanDescription || cleanDescription.length > 2000) {
    throw new Error('Informe uma descrição válida para o projeto (1 a 2000 caracteres).');
  }
  const cwd = resolveProjectDirectory(folderPath);
  const filePath = projectsFilePath();
  const projects = readProjects(filePath);
  const now = Date.now();
  const project = {
    id: crypto.randomUUID(),
    name: cleanName,
    description: cleanDescription,
    cwd,
    created_at: now,
    updated_at: now,
    auto_include_folder_chats: false,
    session_ids: [],
    unlinked_session_ids: [],
  };
  projects.unshift(project);
  writeProjects(filePath, projects);
  return project;
}

function createProjectsServer(sdk, z) {
  return sdk.createSdkMcpServer({
    name: 'projects',
    version: '1.0.0',
    tools: [
      sdk.tool(
        'create_project',
        'Create and save a project in FCC Projects so it appears in the app sidebar. Requires project name, description, and existing folder path.',
        {
          name: z.string().min(1).max(120),
          description: z.string().min(1).max(2000),
          path: z.string().min(1).max(4096),
        },
        async ({ name, description, path: folderPath }) => {
          try {
            const project = createProjectRecord({ name, description, path: folderPath });
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({ created: true, project }),
                },
              ],
            };
          } catch (error) {
            return {
              isError: true,
              content: [
                {
                  type: 'text',
                  text: error instanceof Error ? error.message : String(error),
                },
              ],
            };
          }
        },
        { annotations: { readOnlyHint: false, destructiveHint: false } }
      ),
    ],
  });
}

function findProjectForConversation({ sessionId } = {}) {
  const cleanSid = String(sessionId || '').trim();
  if (!cleanSid) return null;
  return readProjects(projectsFilePath()).find(
    (entry) => Array.isArray(entry.session_ids) && entry.session_ids.includes(cleanSid) &&
      !(Array.isArray(entry.unlinked_session_ids) && entry.unlinked_session_ids.includes(cleanSid))
  ) || null;
}

function projectContextInstructions({ sessionId, cwd } = {}) {
  const project = findProjectForConversation({ sessionId, cwd });
  if (!project) return '';
  const name = String(project.name || '').trim().replace(/\s+/gu, ' ');
  const description = String(project.description || '').trim().replace(/\s+/gu, ' ');
  const folder = String(project.cwd || '').trim();
  const sources = Array.isArray(project.sources)
    ? project.sources
        .map((s) => (s && typeof s.name === 'string' ? s.name.trim() : ''))
        .filter(Boolean)
    : [];
  const parts = [
    `Active Project Context: This conversation belongs to the project "${name}" (project folder: ${folder}).`,
  ];
  if (description) {
    parts.push(`Project description: ${description}`);
  }
  if (sources.length) {
    parts.push(`Project sources in folder: ${sources.join(', ')}.`);
  }
  return ` ${parts.join(' ')}`;
}

module.exports = {
  PROJECT_CREATE_TOOL,
  PROJECT_INSTRUCTIONS,
  createProjectRecord,
  createProjectsServer,
  findProjectForConversation,
  projectContextInstructions,
  projectsFilePath,
};
