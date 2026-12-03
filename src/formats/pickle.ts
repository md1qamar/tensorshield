import fs from 'node:fs';
import { Finding } from '../types.js';
import { hasZipMagic, listZipEntriesFromFile, readZipEntryFromFile } from './zip.js';

export interface PickleGlobalRef {
  offset: number;
  opcode: 'GLOBAL' | 'STACK_GLOBAL' | 'INST';
  module: string;
  symbol: string;
  invokedBy?: 'REDUCE' | 'NEWOBJ' | 'NEWOBJ_EX' | 'BUILD' | 'OBJ' | 'INST';
  argsPreview?: string;
}

export interface PickleInspection {
  protocol: number;
  opcodeCount: number;
  globals: PickleGlobalRef[];
  parseError?: string;
}

type StackValue =
  | { kind: 'mark' }
  | { kind: 'global'; module: string; symbol: string }
  | { kind: 'scalar'; value: string | number | boolean | null }
  | { kind: 'bytes'; length: number }
  | { kind: 'seq'; items: StackValue[] }
  | { kind: 'call'; target: string; argsPreview: string }
  | { kind: 'unknown' };

const CRITICAL_MODULES = new Set([
  'os',
  'posix',
  'nt',
  'subprocess',
  'pty',
  'commands',
  'popen2',
  'runpy',
  'ctypes',
]);

const CRITICAL_MODULE_SYMBOLS = new Set([
  'builtins.eval',
  'builtins.exec',
  'builtins.compile',
  'builtins.__import__',
  'builtins.open',
  '__builtin__.eval',
  '__builtin__.exec',
  '__builtin__.compile',
  '__builtin__.__import__',
  '__builtin__.open',
  'importlib.import_module',
  'marshal.loads',
  'types.CodeType',
  'types.FunctionType',
  'webbrowser.open',
  'webbrowser.open_new',
]);

const HIGH_RISK_MODULES = new Set([
  'socket',
  'urllib',
  'urllib.request',
  'http.client',
  'requests',
  'httpx',
  'shutil',
  'pip',
  'pickle',
  '_pickle',
  'cPickle',
  'dill',
  'cloudpickle',
]);

const HIGH_RISK_MODULE_SYMBOLS = new Set([
  'builtins.getattr',
  '__builtin__.getattr',
  'operator.attrgetter',
  'operator.methodcaller',
  'codecs.decode',
  'torch.serialization._load',
  'torch.serialization.load',
  'torch.hub.load',
]);

const SAFE_ALLOWLIST_PREFIXES = [
  'torch.',
  'collections.OrderedDict',
  'collections.defaultdict',
  'numpy.core.multiarray._reconstruct',
  'numpy._core.multiarray._reconstruct',
  'numpy.dtype',
  'codecs.encode',
  'builtins.set',
  'builtins.frozenset',
  'builtins.slice',
  'builtins.bytearray',
  '__builtin__.set',
];

function isSafeAllowlisted(module: string, symbol: string): boolean {
  const full = `${module}.${symbol}`;
  if (CRITICAL_MODULES.has(module) || CRITICAL_MODULE_SYMBOLS.has(full)) return false;
  if (HIGH_RISK_MODULES.has(module) || HIGH_RISK_MODULE_SYMBOLS.has(full)) return false;
  for (const prefix of SAFE_ALLOWLIST_PREFIXES) {
    if (prefix.endsWith('.')) {
      if (full.startsWith(prefix)) return true;
    } else if (full === prefix) {
      return true;
    }
  }
  return false;
}

function previewStackValue(val: StackValue | undefined): string {
  if (!val) return '?';
  switch (val.kind) {
    case 'scalar':
      return JSON.stringify(val.value);
    case 'global':
      return `${val.module}.${val.symbol}`;
    case 'seq':
      return `(${val.items.slice(0, 4).map(previewStackValue).join(', ')})`;
    case 'call':
      return `${val.target}(${val.argsPreview})`;
    case 'bytes':
      return `<${val.length} bytes>`;
    default:
      return '<obj>';
  }
}

function readLine(buf: Buffer, pos: number): { text: string; nextPos: number } {
  const nl = buf.indexOf(0x0a, pos);
  if (nl < 0) {
    throw new Error(`Unterminated line-based pickle operand at offset ${pos}`);
  }
  return {
    text: buf.subarray(pos, nl).toString('utf8').replace(/\r$/, ''),
    nextPos: nl + 1,
  };
}

function popMark(stack: StackValue[]): StackValue[] {
  const items: StackValue[] = [];
  while (stack.length > 0) {
    const top = stack.pop()!;
    if (top.kind === 'mark') {
      items.reverse();
      return items;
    }
    items.push(top);
  }
  items.reverse();
  return items;
}

/**
 * Pure-TypeScript zero-execution Pickle bytecode disassembler (protocols 0-5).
 * Simulates the Pickle VM stack and memo to recover `STACK_GLOBAL` targets and
 * `REDUCE`/`NEWOBJ`/`BUILD` call arguments statically.
 */
export function disassemblePickle(buf: Buffer): PickleInspection {
  let pos = 0;
  let protocol = 0;
  let opcodeCount = 0;
  const stack: StackValue[] = [];
  const memo = new Map<number, StackValue>();
  let nextMemoId = 0;
  const globals: PickleGlobalRef[] = [];

  const pushMemo = (id: number) => {
    const top = stack[stack.length - 1] ?? { kind: 'unknown' };
    memo.set(id, top);
  };

  try {
    while (pos < buf.length) {
      const opOffset = pos;
      const op = buf[pos++];
      opcodeCount++;

      if (op === 0x2e) {
        // STOP '.'
        break;
      }

      switch (op) {
        case 0x80: {
          // PROTO
          if (pos >= buf.length) throw new Error('Truncated PROTO operand');
          protocol = buf[pos++];
          break;
        }
        case 0x95: {
          // FRAME (8-byte LE uint64)
          if (pos + 8 > buf.length) throw new Error('Truncated FRAME operand');
          pos += 8;
          break;
        }
        case 0x28: // MARK '('
          stack.push({ kind: 'mark' });
          break;
        case 0x30: // POP '0'
          stack.pop();
          break;
        case 0x31: // POP_MARK '1'
          popMark(stack);
          break;
        case 0x32: // DUP '2'
          stack.push(stack[stack.length - 1] ?? { kind: 'unknown' });
          break;
        case 0x4e: // NONE 'N'
          stack.push({ kind: 'scalar', value: null });
          break;
        case 0x88: // NEWTRUE
          stack.push({ kind: 'scalar', value: true });
          break;
        case 0x89: // NEWFALSE
          stack.push({ kind: 'scalar', value: false });
          break;
        case 0x29: // EMPTY_TUPLE ')'
        case 0x5d: // EMPTY_LIST ']'
        case 0x7d: // EMPTY_DICT '}'
        case 0x8f: // EMPTY_SET
          stack.push({ kind: 'seq', items: [] });
          break;
        case 0x85: { // TUPLE1
          const a = stack.pop() ?? { kind: 'unknown' };
          stack.push({ kind: 'seq', items: [a] });
          break;
        }
        case 0x86: { // TUPLE2
          const b = stack.pop() ?? { kind: 'unknown' };
          const a = stack.pop() ?? { kind: 'unknown' };
          stack.push({ kind: 'seq', items: [a, b] });
          break;
        }
        case 0x87: { // TUPLE3
          const c = stack.pop() ?? { kind: 'unknown' };
          const b = stack.pop() ?? { kind: 'unknown' };
          const a = stack.pop() ?? { kind: 'unknown' };
          stack.push({ kind: 'seq', items: [a, b, c] });
          break;
        }
        case 0x74: // TUPLE 't'
        case 0x6c: // LIST 'l'
        case 0x64: // DICT 'd'
        case 0x91: // FROZENSET
          stack.push({ kind: 'seq', items: popMark(stack) });
          break;
        case 0x61: // APPEND 'a'
        case 0x73: { // SETITEM 's'
          if (op === 0x73) stack.pop();
          stack.pop();
          break;
        }
        case 0x65: // APPENDS 'e'
        case 0x75: // SETITEMS 'u'
        case 0x90: // ADDITEMS
          popMark(stack);
          break;
        case 0x4b: { // BININT1 'K'
          if (pos >= buf.length) throw new Error('Truncated BININT1');
          stack.push({ kind: 'scalar', value: buf[pos++] });
          break;
        }
        case 0x4d: { // BININT2 'M'
          if (pos + 2 > buf.length) throw new Error('Truncated BININT2');
          stack.push({ kind: 'scalar', value: buf.readUInt16LE(pos) });
          pos += 2;
          break;
        }
        case 0x4a: { // BININT 'J'
          if (pos + 4 > buf.length) throw new Error('Truncated BININT');
          stack.push({ kind: 'scalar', value: buf.readInt32LE(pos) });
          pos += 4;
          break;
        }
        case 0x47: { // BINFLOAT 'G'
          if (pos + 8 > buf.length) throw new Error('Truncated BINFLOAT');
          stack.push({ kind: 'scalar', value: buf.readDoubleBE(pos) });
          pos += 8;
          break;
        }
        case 0x8a: { // LONG1
          if (pos >= buf.length) throw new Error('Truncated LONG1');
          const n = buf[pos++];
          if (pos + n > buf.length) throw new Error('Truncated LONG1 bytes');
          pos += n;
          stack.push({ kind: 'scalar', value: 0 });
          break;
        }
        case 0x8b: { // LONG4
          if (pos + 4 > buf.length) throw new Error('Truncated LONG4');
          const n = buf.readInt32LE(pos);
          pos += 4;
          if (n < 0 || pos + n > buf.length) throw new Error('Invalid LONG4 length');
          pos += n;
          stack.push({ kind: 'scalar', value: 0 });
          break;
        }
        case 0x55: // SHORT_BINSTRING 'U'
        case 0x8c: { // SHORT_BINUNICODE
          if (pos >= buf.length) throw new Error('Truncated short string length');
          const n = buf[pos++];
          if (pos + n > buf.length) throw new Error('Truncated short string payload');
          const text = buf.subarray(pos, pos + n).toString(op === 0x55 ? 'latin1' : 'utf8');
          pos += n;
          stack.push({ kind: 'scalar', value: text });
          break;
        }
        case 0x54: // BINSTRING 'T'
        case 0x58: { // BINUNICODE 'X'
          if (pos + 4 > buf.length) throw new Error('Truncated string length');
          const n = buf.readUInt32LE(pos);
          pos += 4;
          if (pos + n > buf.length) throw new Error('Truncated string payload');
          const text = buf.subarray(pos, pos + n).toString(op === 0x54 ? 'latin1' : 'utf8');
          pos += n;
          stack.push({ kind: 'scalar', value: text });
          break;
        }
        case 0x8d: { // BINUNICODE8
          if (pos + 8 > buf.length) throw new Error('Truncated BINUNICODE8');
          const n = Number(buf.readBigUInt64LE(pos));
          pos += 8;
          if (n < 0 || pos + n > buf.length) throw new Error('Invalid BINUNICODE8 length');
          const text = buf.subarray(pos, pos + Math.min(n, 4096)).toString('utf8');
          pos += n;
          stack.push({ kind: 'scalar', value: text });
          break;
        }
        case 0x43: { // SHORT_BINBYTES 'C'
          if (pos >= buf.length) throw new Error('Truncated SHORT_BINBYTES');
          const n = buf[pos++];
          if (pos + n > buf.length) throw new Error('Truncated SHORT_BINBYTES payload');
          pos += n;
          stack.push({ kind: 'bytes', length: n });
          break;
        }
        case 0x42: { // BINBYTES 'B'
          if (pos + 4 > buf.length) throw new Error('Truncated BINBYTES');
          const n = buf.readUInt32LE(pos);
          pos += 4;
          if (pos + n > buf.length) throw new Error('Truncated BINBYTES payload');
          pos += n;
          stack.push({ kind: 'bytes', length: n });
          break;
        }
        case 0x8e: // BINBYTES8
        case 0x96: { // BYTEARRAY8
          if (pos + 8 > buf.length) throw new Error('Truncated BINBYTES8/BYTEARRAY8');
          const n = Number(buf.readBigUInt64LE(pos));
          pos += 8;
          if (n < 0 || pos + n > buf.length) throw new Error('Invalid BINBYTES8/BYTEARRAY8 length');
          pos += n;
          stack.push({ kind: 'bytes', length: n });
          break;
        }
        case 0x49: // INT 'I'
        case 0x4c: // LONG 'L'
        case 0x46: // FLOAT 'F'
        case 0x53: // STRING 'S'
        case 0x56: // UNICODE 'V'
        case 0x50: { // PERSID 'P'
          const line = readLine(buf, pos);
          pos = line.nextPos;
          const cleaned = op === 0x53 ? line.text.replace(/^['"]|['"]$/g, '') : line.text;
          stack.push({ kind: 'scalar', value: cleaned });
          break;
        }
        case 0x51: // BINPERSID 'Q'
          stack.pop();
          stack.push({ kind: 'unknown' });
          break;
        case 0x97: // NEXT_BUFFER
        case 0x98: // READONLY_BUFFER
          stack.push({ kind: 'unknown' });
          break;
        case 0x70: { // PUT 'p'
          const line = readLine(buf, pos);
          pos = line.nextPos;
          pushMemo(Number.parseInt(line.text, 10) || 0);
          break;
        }
        case 0x71: { // BINPUT 'q'
          if (pos >= buf.length) throw new Error('Truncated BINPUT');
          pushMemo(buf[pos++]);
          break;
        }
        case 0x72: { // LONG_BINPUT 'r'
          if (pos + 4 > buf.length) throw new Error('Truncated LONG_BINPUT');
          pushMemo(buf.readUInt32LE(pos));
          pos += 4;
          break;
        }
        case 0x94: { // MEMOIZE
          pushMemo(nextMemoId++);
          break;
        }
        case 0x67: { // GET 'g'
          const line = readLine(buf, pos);
          pos = line.nextPos;
          const idx = Number.parseInt(line.text, 10) || 0;
          stack.push(memo.get(idx) ?? { kind: 'unknown' });
          break;
        }
        case 0x68: { // BINGET 'h'
          if (pos >= buf.length) throw new Error('Truncated BINGET');
          stack.push(memo.get(buf[pos++]) ?? { kind: 'unknown' });
          break;
        }
        case 0x6a: { // LONG_BINGET 'j'
          if (pos + 4 > buf.length) throw new Error('Truncated LONG_BINGET');
          stack.push(memo.get(buf.readUInt32LE(pos)) ?? { kind: 'unknown' });
          pos += 4;
          break;
        }
        case 0x82: // EXT1
          if (pos >= buf.length) throw new Error('Truncated EXT1');
          pos += 1;
          globals.push({ offset: opOffset, opcode: 'GLOBAL', module: 'copyreg', symbol: 'EXT1' });
          stack.push({ kind: 'unknown' });
          break;
        case 0x83: // EXT2
          if (pos + 2 > buf.length) throw new Error('Truncated EXT2');
          pos += 2;
          globals.push({ offset: opOffset, opcode: 'GLOBAL', module: 'copyreg', symbol: 'EXT2' });
          stack.push({ kind: 'unknown' });
          break;
        case 0x84: // EXT4
          if (pos + 4 > buf.length) throw new Error('Truncated EXT4');
          pos += 4;
          globals.push({ offset: opOffset, opcode: 'GLOBAL', module: 'copyreg', symbol: 'EXT4' });
          stack.push({ kind: 'unknown' });
          break;
        case 0x63: // GLOBAL 'c'
        case 0x69: { // INST 'i'
          const modLine = readLine(buf, pos);
          const symLine = readLine(buf, modLine.nextPos);
          pos = symLine.nextPos;
          const ref: PickleGlobalRef = {
            offset: opOffset,
            opcode: op === 0x63 ? 'GLOBAL' : 'INST',
            module: modLine.text,
            symbol: symLine.text,
            ...(op === 0x69 ? { invokedBy: 'INST' as const, argsPreview: popMark(stack).map(previewStackValue).join(', ') } : {}),
          };
          globals.push(ref);
          stack.push({ kind: 'global', module: modLine.text, symbol: symLine.text });
          break;
        }
        case 0x93: { // STACK_GLOBAL
          const symVal = stack.pop();
          const modVal = stack.pop();
          const mod = modVal?.kind === 'scalar' && typeof modVal.value === 'string' ? modVal.value : '<dynamic>';
          const sym = symVal?.kind === 'scalar' && typeof symVal.value === 'string' ? symVal.value : '<dynamic>';
          globals.push({ offset: opOffset, opcode: 'STACK_GLOBAL', module: mod, symbol: sym });
          stack.push({ kind: 'global', module: mod, symbol: sym });
          break;
        }
        case 0x52: // REDUCE 'R'
        case 0x81: { // NEWOBJ
          const args = stack.pop();
          const cls = stack.pop();
          const invokedBy = op === 0x52 ? 'REDUCE' : 'NEWOBJ';
          const argsPreview = previewStackValue(args);
          if (cls?.kind === 'global') {
            const match = [...globals].reverse().find((g) => g.module === cls.module && g.symbol === cls.symbol);
            if (match && !match.invokedBy) {
              match.invokedBy = invokedBy;
              match.argsPreview = argsPreview;
            }
            stack.push({ kind: 'call', target: `${cls.module}.${cls.symbol}`, argsPreview });
          } else {
            stack.push({ kind: 'unknown' });
          }
          break;
        }
        case 0x92: { // NEWOBJ_EX
          stack.pop(); // kwargs
          const args = stack.pop();
          const cls = stack.pop();
          const argsPreview = previewStackValue(args);
          if (cls?.kind === 'global') {
            const match = [...globals].reverse().find((g) => g.module === cls.module && g.symbol === cls.symbol);
            if (match && !match.invokedBy) {
              match.invokedBy = 'NEWOBJ_EX';
              match.argsPreview = argsPreview;
            }
            stack.push({ kind: 'call', target: `${cls.module}.${cls.symbol}`, argsPreview });
          } else {
            stack.push({ kind: 'unknown' });
          }
          break;
        }
        case 0x62: { // BUILD 'b'
          stack.pop();
          break;
        }
        case 0x6f: { // OBJ 'o'
          const items = popMark(stack);
          const cls = items[0];
          if (cls?.kind === 'global') {
            const match = [...globals].reverse().find((g) => g.module === cls.module && g.symbol === cls.symbol);
            if (match && !match.invokedBy) {
              match.invokedBy = 'OBJ';
              match.argsPreview = items.slice(1).map(previewStackValue).join(', ');
            }
          }
          stack.push({ kind: 'unknown' });
          break;
        }
        default:
          throw new Error(`Unknown pickle opcode 0x${op.toString(16).padStart(2, '0')} at offset ${opOffset}`);
      }
    }
  } catch (err) {
    return {
      protocol,
      opcodeCount,
      globals,
      parseError: err instanceof Error ? err.message : String(err),
    };
  }

  return { protocol, opcodeCount, globals };
}

function classifyPickleGlobals(inspection: PickleInspection, file: string, locationPrefix: string): Finding[] {
  const findings: Finding[] = [];

  if (inspection.parseError) {
    findings.push({
      ruleId: 'TS-PKL-003',
      title: 'Malformed or truncated Pickle stream',
      severity: 'medium',
      category: 'pickle-format',
      file,
      location: locationPrefix,
      evidence: inspection.parseError,
      remediation: 'Verify file integrity or convert weights to .safetensors.',
    });
  }

  for (const g of inspection.globals) {
    const full = `${g.module}.${g.symbol}`;
    const loc = `${locationPrefix}@0x${g.offset.toString(16)}`;
    const ev = `${g.opcode} ${full}${g.argsPreview ? `(${g.argsPreview})` : ''}`;

    if (CRITICAL_MODULES.has(g.module) || CRITICAL_MODULE_SYMBOLS.has(full)) {
      findings.push({
        ruleId: 'TS-PKL-001',
        title: `Arbitrary code-execution Pickle opcode: ${full}`,
        severity: 'critical',
        category: 'pickle-rce',
        file,
        location: loc,
        evidence: ev,
        remediation: 'Do NOT load this checkpoint with torch.load() or pickle.loads(). Delete it or convert from verified Safetensors.',
      });
    } else if (HIGH_RISK_MODULES.has(g.module) || HIGH_RISK_MODULE_SYMBOLS.has(full)) {
      findings.push({
        ruleId: 'TS-PKL-002',
        title: `High-risk Pickle reflection/network/eval gadget: ${full}`,
        severity: 'high',
        category: 'pickle-gadget',
        file,
        location: loc,
        evidence: ev,
        remediation: 'Inspect the checkpoint payload and migrate to Safetensors or GGUF.',
      });
    } else if (!isSafeAllowlisted(g.module, g.symbol)) {
      findings.push({
        ruleId: 'TS-PKL-003',
        title: `Unverified non-allowlisted Pickle callable: ${full}`,
        severity: 'medium',
        category: 'pickle-untrusted',
        file,
        location: loc,
        evidence: ev,
        remediation: 'Prefer Safetensors or weights_only=True loading after verifying the callable.',
      });
    }
  }

  return findings;
}

const TORCHSCRIPT_DANGEROUS_PY = /\bimport\s+(?:os|subprocess|socket|ctypes|urllib|http|requests|shutil|pty)\b|\b(?:os\.system|subprocess\.|eval\s*\(|exec\s*\(|__import__\s*\()/;

/** Checks a `.npy` buffer; returns embedded pickle bytes if dtype is Python object (`|O`). */
function extractNpyObjectPickle(buf: Buffer): Buffer | null {
  if (buf.length < 12 || buf.subarray(0, 6).toString('latin1') !== '\x93NUMPY') {
    return null;
  }
  const major = buf[6];
  const headerLen = major >= 2 ? buf.readUInt32LE(8) : buf.readUInt16LE(8);
  const headerStart = major >= 2 ? 12 : 10;
  if (headerStart + headerLen > buf.length) return null;
  const headerText = buf.subarray(headerStart, headerStart + headerLen).toString('latin1');
  if (/'descr'\s*:\s*['"]\|?O['"]/.test(headerText)) {
    return buf.subarray(headerStart + headerLen);
  }
  return null;
}

/**
 * Inspects a `.pt`, `.pth`, `.bin`, `.ckpt`, `.pkl`, `.npy`, or `.npz` file
 * without ever executing Python or Pickle bytecode.
 */
export function inspectPickleOrPyTorchFile(filePath: string): {
  kind: 'pickle' | 'pytorch-zip' | 'numpy';
  details: Record<string, unknown>;
  findings: Finding[];
} {
  const fd = fs.openSync(filePath, 'r');
  let head: Buffer;
  let size: number;
  try {
    size = fs.fstatSync(fd).size;
    head = Buffer.allocUnsafe(Math.min(size, 64));
    fs.readSync(fd, head, 0, head.length, 0);
  } finally {
    fs.closeSync(fd);
  }

  if (hasZipMagic(head)) {
    const { entries, eocdOffset, fileSize } = listZipEntriesFromFile(filePath);
    const findings: Finding[] = [];
    const pklEntries = entries.filter((e) => e.name.endsWith('.pkl'));
    const pyEntries = entries.filter((e) => e.name.endsWith('.py'));
    const npyEntries = entries.filter((e) => e.name.endsWith('.npy'));
    let totalOpcodes = 0;
    let totalGlobals = 0;

    for (const entry of pklEntries) {
      const pklBuf = readZipEntryFromFile(filePath, entry);
      const inspection = disassemblePickle(pklBuf);
      totalOpcodes += inspection.opcodeCount;
      totalGlobals += inspection.globals.length;
      findings.push(...classifyPickleGlobals(inspection, filePath, `zip:${entry.name}`));
    }

    for (const entry of npyEntries) {
      const npyBuf = readZipEntryFromFile(filePath, entry);
      const embedded = extractNpyObjectPickle(npyBuf);
      if (embedded) {
        const inspection = disassemblePickle(embedded);
        totalOpcodes += inspection.opcodeCount;
        totalGlobals += inspection.globals.length;
        findings.push(...classifyPickleGlobals(inspection, filePath, `zip:${entry.name}[npy-object]`));
      }
    }

    for (const entry of pyEntries) {
      const src = readZipEntryFromFile(filePath, entry, 1024 * 1024).toString('utf8');
      const match = TORCHSCRIPT_DANGEROUS_PY.exec(src);
      if (match) {
        findings.push({
          ruleId: 'TS-PKL-004',
          title: 'Dangerous import or execution call inside TorchScript archive code',
          severity: 'high',
          category: 'torchscript-code',
          file: filePath,
          location: `zip:${entry.name}`,
          evidence: match[0],
          remediation: 'Audit the embedded TorchScript Python source before calling torch.jit.load().',
        });
      }
    }

    // Check for trailing polyglot bytes past EOCD comment
    const trailingBytes = fileSize - (eocdOffset + 22);
    if (trailingBytes > 64 * 1024) {
      findings.push({
        ruleId: 'TS-PKL-003',
        title: 'Large trailing payload appended after ZIP archive EOCD',
        severity: 'medium',
        category: 'polyglot',
        file: filePath,
        location: `offset:${eocdOffset + 22}`,
        evidence: `${trailingBytes} trailing bytes`,
        remediation: 'Inspect trailing bytes for polyglot payloads.',
      });
    }

    const kind = filePath.toLowerCase().endsWith('.npz') ? 'numpy' : 'pytorch-zip';
    return {
      kind,
      details: {
        zipEntries: entries.length,
        pickleEntries: pklEntries.map((e) => e.name),
        torchScriptFiles: pyEntries.map((e) => e.name),
        totalOpcodes,
        totalGlobals,
      },
      findings,
    };
  }

  // Raw .npy or raw pickle file (cap raw read at 32 MB to avoid OOM on raw bin files)
  const rawMax = Math.min(size, 32 * 1024 * 1024);
  const rawBuf = Buffer.allocUnsafe(rawMax);
  const rawFd = fs.openSync(filePath, 'r');
  try {
    fs.readSync(rawFd, rawBuf, 0, rawMax, 0);
  } finally {
    fs.closeSync(rawFd);
  }

  if (head.subarray(0, 6).toString('latin1') === '\x93NUMPY') {
    const embedded = extractNpyObjectPickle(rawBuf);
    if (!embedded) {
      return {
        kind: 'numpy',
        details: { objectPickle: false },
        findings: [],
      };
    }
    const inspection = disassemblePickle(embedded);
    return {
      kind: 'numpy',
      details: { objectPickle: true, protocol: inspection.protocol, opcodeCount: inspection.opcodeCount },
      findings: classifyPickleGlobals(inspection, filePath, 'npy-object'),
    };
  }

  const inspection = disassemblePickle(rawBuf);
  return {
    kind: 'pickle',
    details: {
      protocol: inspection.protocol,
      opcodeCount: inspection.opcodeCount,
      globalCount: inspection.globals.length,
    },
    findings: classifyPickleGlobals(inspection, filePath, 'pickle'),
  };
}
