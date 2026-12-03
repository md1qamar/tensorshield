import crypto from 'node:crypto';
import fs from 'node:fs';
import { analyzeChatTemplate, analyzeMetadataText } from '../analyzers/chatTemplate.js';
import { scanHiddenUnicode } from '../analyzers/unicode.js';
import { Finding } from '../types.js';
import {
  alignUp,
  BinaryFdReader,
  computeTensorByteSize,
  DEFAULT_ALIGNMENT,
  GGML_TYPES,
  GGUF_MAGIC,
  GgufDocument,
  GgufMetadataEntry,
  GgufTensorInfo,
  GgufValue,
  GgufValueType,
} from './ggufTypes.js';

const MAX_KV_COUNT = 2_000_000n;
const MAX_TENSOR_COUNT = 1_000_000n;
const MAX_STRING_BYTES = 16 * 1024 * 1024;
const MAX_ARRAY_ITEMS = 2_000_000;

export interface GgufInspection {
  document: GgufDocument | null;
  architecture?: string;
  modelName?: string;
  chatTemplatePresent: boolean;
  trailingBytes: number;
  findings: Finding[];
}

function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

function readGgufString(reader: BinaryFdReader, version: number): string {
  const lenBig = version === 1 ? BigInt(reader.readU32()) : reader.readU64();
  if (lenBig > BigInt(MAX_STRING_BYTES) || lenBig > BigInt(reader.fileSize - reader.offset)) {
    throw new Error(`GGUF string length ${lenBig} exceeds safe/file bounds at offset ${reader.offset}`);
  }
  const len = Number(lenBig);
  return reader.readExact(len).toString('utf8');
}

function readGgufValue(reader: BinaryFdReader, valueType: GgufValueType, version: number, depth = 0): GgufValue {
  if (depth > 8) {
    throw new Error('GGUF nested array depth limit exceeded');
  }
  switch (valueType) {
    case GgufValueType.UINT8:
      return reader.readU8();
    case GgufValueType.INT8:
      return reader.readI8();
    case GgufValueType.UINT16:
      return reader.readU16();
    case GgufValueType.INT16:
      return reader.readI16();
    case GgufValueType.UINT32:
      return reader.readU32();
    case GgufValueType.INT32:
      return reader.readI32();
    case GgufValueType.FLOAT32:
      return reader.readF32();
    case GgufValueType.BOOL:
      return reader.readU8() !== 0;
    case GgufValueType.STRING:
      return readGgufString(reader, version);
    case GgufValueType.UINT64:
      return reader.readU64();
    case GgufValueType.INT64:
      return reader.readI64();
    case GgufValueType.FLOAT64:
      return reader.readF64();
    case GgufValueType.ARRAY: {
      const elemType = reader.readU32() as GgufValueType;
      const lenBig = version === 1 ? BigInt(reader.readU32()) : reader.readU64();
      if (lenBig > BigInt(MAX_ARRAY_ITEMS) || lenBig > BigInt(reader.fileSize - reader.offset)) {
        throw new Error(`GGUF array length ${lenBig} exceeds bounds`);
      }
      const len = Number(lenBig);
      const items: GgufValue[] = [];
      for (let i = 0; i < len; i++) {
        items.push(readGgufValue(reader, elemType, version, depth + 1));
      }
      return { elemType, items };
    }
    default:
      throw new Error(`Unknown GGUF value_type ${valueType}`);
  }
}

/** Parses GGUF v1/v2/v3 header, metadata KVs, and tensor infos using streaming FD reads. */
export function parseGgufFile(filePath: string): GgufDocument {
  const fd = fs.openSync(filePath, 'r');
  try {
    const fileSize = fs.fstatSync(fd).size;
    if (fileSize < 16) {
      throw new Error(`File too small (${fileSize} bytes) to be a valid GGUF binary`);
    }

    const reader = new BinaryFdReader(fd, fileSize);
    const magic = reader.readU32();
    if (magic !== GGUF_MAGIC) {
      throw new Error(`Invalid GGUF magic 0x${magic.toString(16).padStart(8, '0')}`);
    }

    const version = reader.readU32();
    if (version < 1 || version > 3) {
      throw new Error(`Unsupported GGUF version ${version} (expected 1..3)`);
    }

    const tensorCount = version === 1 ? BigInt(reader.readU32()) : reader.readU64();
    const metadataKvCount = version === 1 ? BigInt(reader.readU32()) : reader.readU64();

    if (tensorCount > MAX_TENSOR_COUNT || metadataKvCount > MAX_KV_COUNT) {
      throw new Error(`GGUF header counts exceed safety limits (tensors=${tensorCount}, kv=${metadataKvCount})`);
    }

    const metadata: GgufMetadataEntry[] = [];
    let alignment = DEFAULT_ALIGNMENT;

    for (let i = 0n; i < metadataKvCount; i++) {
      const key = readGgufString(reader, version);
      const valueType = reader.readU32() as GgufValueType;
      const value = readGgufValue(reader, valueType, version);
      metadata.push({ key, valueType, value });

      if (key === 'general.alignment' && (typeof value === 'number' || typeof value === 'bigint')) {
        alignment = Number(value);
      }
    }

    const tensors: GgufTensorInfo[] = [];
    for (let i = 0n; i < tensorCount; i++) {
      const name = readGgufString(reader, version);
      const nDimensions = reader.readU32();
      if (nDimensions > 8) {
        throw new Error(`Tensor "${name}" has invalid nDimensions=${nDimensions}`);
      }
      const dimensions: bigint[] = [];
      for (let d = 0; d < nDimensions; d++) {
        dimensions.push(version === 1 ? BigInt(reader.readU32()) : reader.readU64());
      }
      const ggmlType = reader.readU32();
      const offset = reader.readU64();
      const computedByteSize = computeTensorByteSize(dimensions, ggmlType);
      tensors.push({ name, nDimensions, dimensions, ggmlType, offset, computedByteSize });
    }

    const effectiveAlign = isPowerOfTwo(alignment) ? alignment : DEFAULT_ALIGNMENT;
    const tensorDataOffset = alignUp(reader.offset, effectiveAlign);

    return {
      version,
      tensorCount,
      metadataKvCount,
      alignment,
      metadata,
      tensors,
      tensorDataOffset,
      fileSize,
    };
  } finally {
    fs.closeSync(fd);
  }
}

function detectPolyglotMagic(fd: number, offset: number, length: number): string | null {
  if (length < 2) return null;
  const probe = Buffer.allocUnsafe(Math.min(length, 16));
  fs.readSync(fd, probe, 0, probe.length, offset);
  if (probe[0] === 0x50 && probe[1] === 0x4b && (probe[2] === 0x03 || probe[2] === 0x05)) {
    return 'ZIP archive signature (PK)';
  }
  if (probe.length >= 4 && probe[0] === 0x7f && probe.subarray(1, 4).toString('ascii') === 'ELF') {
    return 'ELF executable signature';
  }
  if (probe[0] === 0x4d && probe[1] === 0x5a) {
    return 'PE/MZ executable signature';
  }
  if (probe[0] === 0x23 && probe[1] === 0x21) {
    return 'Shebang (#!) script signature';
  }
  return null;
}

/**
 * Inspects a `.gguf` file without loading model weights into memory:
 * checks header integrity, metadata KVs, chat templates, tokenizer tokens,
 * tensor alignment/bounds/overlaps, and trailing polyglot payloads.
 */
export function inspectGguf(filePath: string): GgufInspection {
  const findings: Finding[] = [];
  let doc: GgufDocument;

  try {
    doc = parseGgufFile(filePath);
  } catch (err) {
    findings.push({
      ruleId: 'TS-GGUF-001',
      title: 'Malformed or unsafe GGUF header/structure',
      severity: 'critical',
      category: 'gguf-format',
      file: filePath,
      evidence: err instanceof Error ? err.message : String(err),
      remediation: 'Reject corrupted or weaponized GGUF file before passing to llama.cpp or Ollama.',
    });
    return {
      document: null,
      chatTemplatePresent: false,
      trailingBytes: 0,
      findings,
    };
  }

  let architecture: string | undefined;
  let modelName: string | undefined;
  let chatTemplatePresent = false;
  const seenKeys = new Set<string>();

  if (!isPowerOfTwo(doc.alignment)) {
    findings.push({
      ruleId: 'TS-GGUF-004',
      title: 'Invalid general.alignment value in GGUF metadata',
      severity: 'medium',
      category: 'gguf-metadata',
      file: filePath,
      location: 'general.alignment',
      evidence: `alignment=${doc.alignment} (must be a positive power of 2)`,
      remediation: 'Normalize alignment to 32 via `tensorshield sanitize`.',
    });
  }

  for (const entry of doc.metadata) {
    if (seenKeys.has(entry.key)) {
      findings.push({
        ruleId: 'TS-GGUF-004',
        title: `Duplicate GGUF metadata key "${entry.key}"`,
        severity: 'medium',
        category: 'gguf-metadata',
        file: filePath,
        location: entry.key,
        remediation: 'Deduplicate metadata keys with `tensorshield sanitize`.',
      });
    }
    seenKeys.add(entry.key);

    if (entry.key === 'general.architecture' && typeof entry.value === 'string') {
      architecture = entry.value;
    } else if (entry.key === 'general.name' && typeof entry.value === 'string') {
      modelName = entry.value;
    }

    if (
      (entry.key === 'tokenizer.chat_template' || entry.key.startsWith('tokenizer.chat_template.')) &&
      typeof entry.value === 'string'
    ) {
      chatTemplatePresent = true;
      findings.push(...analyzeChatTemplate(entry.value, filePath, entry.key));
    } else if (typeof entry.value === 'string') {
      findings.push(...analyzeMetadataText(entry.value, filePath, entry.key));
    } else if (
      entry.key === 'tokenizer.ggml.tokens' &&
      typeof entry.value === 'object' &&
      entry.value !== null &&
      'items' in entry.value
    ) {
      // Sample/scan tokens for hidden Unicode smuggling
      for (let i = 0; i < entry.value.items.length; i++) {
        const tok = entry.value.items[i];
        if (typeof tok === 'string' && scanHiddenUnicode(tok).length > 0) {
          findings.push({
            ruleId: 'TS-GGUF-006',
            title: 'Invisible Unicode characters inside tokenizer vocabulary token',
            severity: 'high',
            category: 'unicode-smuggling',
            file: filePath,
            location: `tokenizer.ggml.tokens[${i}]`,
            evidence: JSON.stringify(tok),
            remediation: 'Audit or strip poisoned vocabulary tokens.',
          });
          break;
        }
      }
    }
  }

  // Validate tensor offsets, alignment, overlaps, and bounds
  const effectiveAlign = BigInt(isPowerOfTwo(doc.alignment) ? doc.alignment : DEFAULT_ALIGNMENT);
  const tensorDataStart = BigInt(doc.tensorDataOffset);
  const fileSizeBig = BigInt(doc.fileSize);
  const intervals: Array<{ name: string; start: bigint; end: bigint }> = [];
  let maxEnd = 0n;

  for (const t of doc.tensors) {
    if (t.nDimensions === 0 || t.nDimensions > 4) {
      findings.push({
        ruleId: 'TS-GGUF-005',
        title: `Unusual tensor rank (${t.nDimensions}D) on "${t.name}"`,
        severity: 'medium',
        category: 'gguf-integrity',
        file: filePath,
        location: `tensor:${t.name}`,
        remediation: 'Verify tensor dimensions.',
      });
    }

    if (!(t.ggmlType in GGML_TYPES)) {
      findings.push({
        ruleId: 'TS-GGUF-005',
        title: `Unknown ggml_type (${t.ggmlType}) on tensor "${t.name}"`,
        severity: 'medium',
        category: 'gguf-integrity',
        file: filePath,
        location: `tensor:${t.name}`,
        remediation: 'Ensure your runtime supports this quantization type.',
      });
    }

    if (t.offset % effectiveAlign !== 0n) {
      findings.push({
        ruleId: 'TS-GGUF-002',
        title: `Unaligned tensor data offset for "${t.name}"`,
        severity: 'medium',
        category: 'gguf-integrity',
        file: filePath,
        location: `tensor:${t.name}`,
        evidence: `offset=${t.offset} not divisible by alignment=${effectiveAlign}`,
        remediation: 'Re-align tensor layout using `tensorshield sanitize`.',
      });
    }

    const byteSize = t.computedByteSize ?? 0n;
    const absStart = tensorDataStart + t.offset;
    const absEnd = absStart + byteSize;
    if (absEnd > fileSizeBig) {
      findings.push({
        ruleId: 'TS-GGUF-002',
        title: `Tensor "${t.name}" exceeds GGUF file size`,
        severity: 'critical',
        category: 'gguf-integrity',
        file: filePath,
        location: `tensor:${t.name}`,
        evidence: `absEnd=${absEnd} > fileSize=${fileSizeBig}`,
        remediation: 'Reject truncated or malformed GGUF file.',
      });
    }

    const relEnd = t.offset + byteSize;
    if (relEnd > maxEnd) maxEnd = relEnd;
    intervals.push({ name: t.name, start: t.offset, end: relEnd });
  }

  intervals.sort((a, b) => (a.start < b.start ? -1 : a.start > b.start ? 1 : 0));
  for (let i = 1; i < intervals.length; i++) {
    const prev = intervals[i - 1];
    const curr = intervals[i];
    if (curr.start < prev.end) {
      findings.push({
        ruleId: 'TS-GGUF-002',
        title: `Overlapping GGUF tensor byte ranges: "${prev.name}" and "${curr.name}"`,
        severity: 'high',
        category: 'gguf-integrity',
        file: filePath,
        location: `tensor:${curr.name}`,
        evidence: `[${prev.start}, ${prev.end}) overlaps [${curr.start}, ${curr.end})`,
        remediation: 'Rebuild clean offsets with `tensorshield sanitize`.',
      });
      break;
    }
  }

  // Check trailing payload beyond aligned tensor data
  const expectedMinEnd = alignUp(Number(tensorDataStart + maxEnd), Number(effectiveAlign));
  const rawEnd = Number(tensorDataStart + maxEnd);
  let trailingBytes = 0;

  if (doc.fileSize > expectedMinEnd) {
    trailingBytes = doc.fileSize - expectedMinEnd;
    const fd = fs.openSync(filePath, 'r');
    let sig: string | null = null;
    try {
      sig = detectPolyglotMagic(fd, expectedMinEnd, trailingBytes) ?? detectPolyglotMagic(fd, rawEnd, doc.fileSize - rawEnd);
    } finally {
      fs.closeSync(fd);
    }
    findings.push({
      ruleId: 'TS-GGUF-003',
      title: sig
        ? `Trailing polyglot payload after GGUF tensors (${sig})`
        : 'Trailing unreferenced bytes appended after GGUF tensor data',
      severity: sig ? 'critical' : 'high',
      category: 'polyglot',
      file: filePath,
      location: `offset:${expectedMinEnd}`,
      evidence: `${trailingBytes} trailing bytes${sig ? ` (${sig})` : ''}`,
      remediation: 'Strip trailing unreferenced bytes using `tensorshield sanitize`.',
    });
  }

  return {
    document: doc,
    architecture,
    modelName,
    chatTemplatePresent,
    trailingBytes,
    findings,
  };
}

/** Streams each tensor's raw bytes from disk to compute per-tensor SHA-256 checksums. */
export function computeGgufTensorHashes(filePath: string, doc: GgufDocument): Record<string, string> {
  const hashes: Record<string, string> = {};
  const fd = fs.openSync(filePath, 'r');
  const chunk = Buffer.allocUnsafe(64 * 1024);

  try {
    for (const tensor of doc.tensors) {
      const size = Number(tensor.computedByteSize ?? 0n);
      const start = doc.tensorDataOffset + Number(tensor.offset);
      const hash = crypto.createHash('sha256');
      let remaining = size;
      let cursor = start;

      while (remaining > 0) {
        const toRead = Math.min(chunk.length, remaining);
        const n = fs.readSync(fd, chunk, 0, toRead, cursor);
        if (n <= 0) break;
        hash.update(chunk.subarray(0, n));
        cursor += n;
        remaining -= n;
      }

      hashes[tensor.name] = hash.digest('hex');
    }
  } finally {
    fs.closeSync(fd);
  }

  return hashes;
}
