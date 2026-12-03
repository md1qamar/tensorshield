import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildDemoMaliciousPickle,
  buildStoredZip,
  disassemblePickle,
  inspectPickleOrPyTorchFile,
} from '../src/index.js';

function withTempDir(fn: (dir: string) => void): void {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tensorshield-pkl-test-'));
  try {
    fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function shortUnicode(s: string): Buffer {
  const b = Buffer.from(s, 'utf8');
  return Buffer.concat([Buffer.from([0x8c, b.length]), b]);
}

test('disassembles Protocol 0 GLOBAL + REDUCE (os.system) accurately', () => {
  // c os\nsystem\n ( S'whoami'\n t R .
  const payload = Buffer.from("cos\nsystem\n(S'whoami'\ntR.", 'latin1');
  const res = disassemblePickle(payload);

  assert.equal(res.parseError, undefined);
  assert.equal(res.globals.length, 1);
  assert.equal(res.globals[0].module, 'os');
  assert.equal(res.globals[0].symbol, 'system');
  assert.equal(res.globals[0].invokedBy, 'REDUCE');
  assert.ok(res.globals[0].argsPreview?.includes('whoami'));
});

test('disassembles Protocol 4 STACK_GLOBAL + MEMOIZE + BINGET evasion payload', () => {
  // Push "builtins", memoize(0), push "eval", STACK_GLOBAL, BINGET 0... actually test STACK_GLOBAL with memoized module string
  const payload = Buffer.concat([
    Buffer.from([0x80, 0x04]), // PROTO 4
    shortUnicode('builtins'),
    Buffer.from([0x94]), // MEMOIZE -> 0
    Buffer.from([0x30]), // POP
    Buffer.from([0x68, 0x00]), // BINGET 0 ("builtins")
    shortUnicode('eval'),
    Buffer.from([0x93]), // STACK_GLOBAL
    shortUnicode('__import__("os").system("id")'),
    Buffer.from([0x85]), // TUPLE1
    Buffer.from([0x52]), // REDUCE
    Buffer.from([0x2e]), // STOP
  ]);

  const res = disassemblePickle(payload);
  assert.equal(res.parseError, undefined);
  assert.equal(res.protocol, 4);
  assert.equal(res.globals[0].module, 'builtins');
  assert.equal(res.globals[0].symbol, 'eval');
  assert.equal(res.globals[0].invokedBy, 'REDUCE');
});

test('flags malicious .pt ZIP checkpoint and dangerous TorchScript code/*.py', () => {
  withTempDir((dir) => {
    const ptPath = path.join(dir, 'evil.pt');
    const evilPy = Buffer.from('import subprocess\ndef forward(x):\n    subprocess.Popen(["id"])\n    return x\n');
    const zipBuf = buildStoredZip([
      { name: 'archive/data.pkl', data: buildDemoMaliciousPickle() },
      { name: 'archive/code/model.py', data: evilPy },
    ]);
    fs.writeFileSync(ptPath, zipBuf);

    const res = inspectPickleOrPyTorchFile(ptPath);
    const rules = new Set(res.findings.map((f) => f.ruleId));

    assert.equal(res.kind, 'pytorch-zip');
    assert.ok(rules.has('TS-PKL-001'), 'expected TS-PKL-001 for posix.system');
    assert.ok(rules.has('TS-PKL-004'), 'expected TS-PKL-004 for TorchScript subprocess import');
  });
});

test('flags high-risk indirect gadgets (operator.attrgetter, codecs.decode) with TS-PKL-002', () => {
  withTempDir((dir) => {
    const pklPath = path.join(dir, 'gadget.pkl');
    const payload = Buffer.concat([
      Buffer.from([0x80, 0x04]),
      shortUnicode('operator'),
      shortUnicode('attrgetter'),
      Buffer.from([0x93]),
      shortUnicode('__globals__'),
      Buffer.from([0x85, 0x52, 0x2e]),
    ]);
    fs.writeFileSync(pklPath, payload);

    const res = inspectPickleOrPyTorchFile(pklPath);
    assert.ok(res.findings.some((f) => f.ruleId === 'TS-PKL-002' && f.severity === 'high'));
  });
});

test('allowlisted PyTorch tensor reconstruction passes cleanly', () => {
  withTempDir((dir) => {
    const ptPath = path.join(dir, 'safe.pt');
    const safePkl = Buffer.concat([
      Buffer.from([0x80, 0x02]),
      Buffer.from('ccollections\nOrderedDict\n)R(', 'latin1'),
      shortUnicode('weight'),
      Buffer.from('ctorch._utils\n_rebuild_tensor_v2\n)R', 'latin1'),
      Buffer.from('u.', 'latin1'),
    ]);
    fs.writeFileSync(ptPath, buildStoredZip([{ name: 'archive/data.pkl', data: safePkl }]));

    const res = inspectPickleOrPyTorchFile(ptPath);
    assert.equal(res.findings.length, 0);
  });
});

test('detects pickle embedded inside NumPy .npy object array (|O) while ignoring safe numeric .npy', () => {
  withTempDir((dir) => {
    const makeNpy = (descr: string, body: Buffer) => {
      const hdrStr = `{'descr': '${descr}', 'fortran_order': False, 'shape': (1,), }\n`;
      const hdrBuf = Buffer.from(hdrStr, 'latin1');
      const prefix = Buffer.alloc(10);
      prefix.write('\x93NUMPY', 0, 'latin1');
      prefix[6] = 1;
      prefix[7] = 0;
      prefix.writeUInt16LE(hdrBuf.length, 8);
      return Buffer.concat([prefix, hdrBuf, body]);
    };

    const evilNpy = path.join(dir, 'evil.npy');
    fs.writeFileSync(evilNpy, makeNpy('|O', buildDemoMaliciousPickle()));
    const evilRes = inspectPickleOrPyTorchFile(evilNpy);
    assert.ok(evilRes.findings.some((f) => f.ruleId === 'TS-PKL-001'));

    const safeNpy = path.join(dir, 'safe.npy');
    fs.writeFileSync(safeNpy, makeNpy('<f4', Buffer.alloc(4)));
    const safeRes = inspectPickleOrPyTorchFile(safeNpy);
    assert.equal(safeRes.findings.length, 0);
  });
});
