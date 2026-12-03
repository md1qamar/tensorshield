import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildGgufBuffer,
  buildSarifReport,
  formatReport,
  GgufValueType,
  runOfflineDemo,
  SAFE_CHAT_TEMPLATES,
  scanTarget,
} from '../src/index.js';
import { runCli } from '../src/cli.js';

function withTempDir(fn: (dir: string) => void): void {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tensorshield-cli-test-'));
  try {
    fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test('scanTarget and SARIF 2.1.0 formatter produce valid schema and threshold exit codes', () => {
  withTempDir((dir) => {
    const cleanGguf = path.join(dir, 'clean.gguf');
    fs.writeFileSync(
      cleanGguf,
      buildGgufBuffer({
        metadata: [
          { key: 'general.architecture', valueType: GgufValueType.STRING, value: 'llama' },
          { key: 'tokenizer.chat_template', valueType: GgufValueType.STRING, value: SAFE_CHAT_TEMPLATES.chatml },
        ],
        tensors: [{ name: 'w', dimensions: [4n], ggmlType: 0, data: Buffer.alloc(16) }],
      }),
    );

    const cleanReport = scanTarget(cleanGguf, { failOn: 'low' });
    assert.equal(cleanReport.passed, true);
    assert.equal(cleanReport.summary.totalFindings, 0);

    const dirtyGguf = path.join(dir, 'dirty.gguf');
    fs.writeFileSync(
      dirtyGguf,
      buildGgufBuffer({
        metadata: [
          { key: 'tokenizer.chat_template', valueType: GgufValueType.STRING, value: '{{ self._TemplateReference__context }}' },
        ],
        tensors: [{ name: 'w', dimensions: [4n], ggmlType: 0, data: Buffer.alloc(16) }],
      }),
    );

    const dirtyReport = scanTarget(dir, { failOn: 'high' });
    assert.equal(dirtyReport.passed, false);
    assert.equal(dirtyReport.summary.totalFiles, 2);
    assert.equal(dirtyReport.summary.flaggedFiles, 1);

    const sarif = buildSarifReport(dirtyReport) as { version: string; runs: Array<{ results: unknown[] }> };
    assert.equal(sarif.version, '2.1.0');
    assert.ok(sarif.runs[0].results.length >= 1);

    const md = formatReport(dirtyReport, 'md');
    assert.ok(md.includes('TensorShield Scan Report (FAIL)'));

    const sarifOut = path.join(dir, 'out.sarif');
    const codeFail = runCli(['scan', dir, '--format', 'sarif', '--out', sarifOut, '--fail-on', 'high']);
    assert.equal(codeFail, 1);
    assert.ok(fs.existsSync(sarifOut));

    const cleanOut = path.join(dir, 'sanitized.gguf');
    const codeSanitize = runCli(['sanitize', dirtyGguf, '--out', cleanOut, '--template', 'chatml']);
    assert.equal(codeSanitize, 0);

    const codePass = runCli(['scan', cleanOut, '--fail-on', 'low']);
    assert.equal(codePass, 0);
  });
});

test('runOfflineDemo completes cleanly and verifies GGUF sanitization', () => {
  const demo = runOfflineDemo();
  assert.equal(demo.passedAfterSanitize, true);
  assert.ok(demo.text.includes('TensorShield Offline Attack Lab Demo'));
  assert.ok(demo.text.includes('TS-PKL-001'));
  assert.ok(demo.text.includes('TS-TPL-001'));
  assert.ok(demo.text.includes('Tensor SHA-256 verified identical: true'));
});
