'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {settingsWithoutAppStopHook} = require('../../src/free_claude_code/runtime/claude_app_settings.cjs');

test('filters only the user Stop hook for app-launched SDK sessions', () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'fcc-hook-test-'));
  const file = path.join(home, '.claude', 'settings.json');
  try {
    fs.mkdirSync(path.dirname(file));
    const raw = {env: {CLAUDE_CODE_MAX_OUTPUT_TOKENS: '3000'},
      enabledPlugins: {'name@source': true},
      hooks: {Stop: [{hooks: [{type:'command', command:'do-not-run'}]}],
        PreCompact: [{hooks: [{type:'command', command:'keep-this'}]}],
        SessionStart: [{matcher:'compact', hooks:[{type:'command', command:'keep-that'}]}]}};
    fs.writeFileSync(file, JSON.stringify(raw));
    const result = settingsWithoutAppStopHook(home);
    assert.deepEqual(result.hooks.Stop, []);
    assert.deepEqual(result.hooks.PreCompact, raw.hooks.PreCompact);
    assert.deepEqual(result.hooks.SessionStart, raw.hooks.SessionStart);
    assert.deepEqual(result.env, raw.env);
    assert.deepEqual(result.enabledPlugins, raw.enabledPlugins);
    assert.deepEqual(JSON.parse(fs.readFileSync(file, 'utf8')), raw, 'never edit user-global settings');
  } finally {fs.rmSync(home, {recursive:true, force:true});}
});

test('uses empty Stop hook array with no global user settings', () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'fcc-hook-test-'));
  try {assert.deepEqual(settingsWithoutAppStopHook(home), {hooks: {Stop: []}});}
  finally {fs.rmSync(home, {recursive:true, force:true});}
});

test('the app still retains its manual stop-response action', () => {
  const header = fs.readFileSync(path.join(__dirname, '../../../Claude-Code/src/components/Header/Header.tsx'), 'utf8');
  assert.match(header, /Parar resposta/);
  assert.match(header, /onPress: onStop/);
});
