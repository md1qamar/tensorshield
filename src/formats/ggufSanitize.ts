import fs from 'node:fs';
import { SAFE_CHAT_TEMPLATES, SafeTemplatePreset, analyzeChatTemplate, analyzeMetadataText } from '../analyzers/chatTemplate.js';
import { stripHiddenUnicode } from '../analyzers/unicode.js';
import { computeGgufTensorHashes, inspectGguf, parseGgufFile } from './gguf.js';
import {
  alignUp,
  DEFAULT_ALIGNMENT,
  GGUF_MAGIC,
  GgufMetadataEntry,
  GgufValue,
  GgufValueType,
} from './ggufTypes.js';

export interface GgufBuildTensorSpec {
  name: string;
  dimensions: bigint[];
  ggmlType: number;
  data: Buffer;
}

export interface GgufSanitizeOptions {
  inputPath: string;
  outputPath: string;
  templateMode?: 'keep-if-safe' | 'strip' | SafeTemplatePreset;
  strictMetadata?: boolean;
  verifyHashes?: boolean;
}

export interface GgufSanitizeResult {
  inputPath: string;
  outputPath: string;
  inputBytes: number;
  outputBytes: number;
  bytesTrimmed: number;
  removedMetadataKeys: string[];
  modifiedMetadataKeys: string[];
  tensorCount: number;
  hashesVerified: boolean;
  cleanAfterSanitize: boolean;
}

const STANDARD_METADATA_PREFIXES = [
  'general.',
  'tokenizer.',
  'llama.',
  'gemma.',
  'gemma2.',
  'gemma3.',
  'qwen.',
  'qwen2.',
  'mistral.',
  'phi.',
  'phi3.',
  'deepseek.',
  'gpt2.',
  'falcon.',
  'mpt.',
  'starcoder.',
  'command-r.',
];

function isStandardMetadataKey(key: string): boolean {
  return STANDARD_METADATA_PREFIXES.some((prefix) => key.startsWith(prefix));
}

function encodeGgufString(str: string): Buffer {
  const strBuf = Buffer.from(str, 'utf8');
  const lenBuf = Buffer.allocUnsafe(8);
  lenBuf.writeBigUInt64LE(BigInt(strBuf.length), 0);
  return Buffer.concat([lenBuf, strBuf]);
}

function encodeGgufValue(valueType: GgufValueType, value: GgufValue): Buffer {
  switch (valueType) {
    case GgufValueType.UINT8: {
      const b = Buffer.allocUnsafe(1);
      b.writeUInt8(Number(value), 0);
      return b;
    }
    case GgufValueType.INT8: {
      const b = Buffer.allocUnsafe(1);
      b.writeInt8(Number(value), 0);
      return b;
    }
    case GgufValueType.UINT16: {
      const b = Buffer.allocUnsafe(2);
      b.writeUInt16LE(Number(value), 0);
      return b;
    }
    case GgufValueType.INT16: {
      const b = Buffer.allocUnsafe(2);
      b.writeInt16LE(Number(value), 0);
      return b;
    }
    case GgufValueType.UINT32: {
      const b = Buffer.allocUnsafe(4);
      b.writeUInt32LE(Number(value), 0);
      return b;
    }
    case GgufValueType.INT32: {
      const b = Buffer.allocUnsafe(4);
      b.writeInt32LE(Number(value), 0);
      return b;
    }
    case GgufValueType.FLOAT32: {
      const b = Buffer.allocUnsafe(4);
      b.writeFloatLE(Number(value), 0);
      return b;
    }
    case GgufValueType.BOOL:
      return Buffer.from([value ? 1 : 0]);
    case GgufValueType.STRING:
      return encodeGgufString(String(value));
    case GgufValueType.UINT64: {
      const b = Buffer.allocUnsafe(8);
      b.writeBigUInt64LE(BigInt(value as bigint | number), 0);
      return b;
    }
    case GgufValueType.INT64: {
      const b = Buffer.allocUnsafe(8);
      b.writeBigInt64LE(BigInt(value as bigint | number), 0);
      return b;
    }
    case GgufValueType.FLOAT64: {
      const b = Buffer.allocUnsafe(8);
      b.writeDoubleLE(Number(value), 0);
      return b;
    }
    case GgufValueType.ARRAY: {
      const arr = value as { elemType: GgufValueType; items: GgufValue[] };
      const head = Buffer.allocUnsafe(12);
      head.writeUInt32LE(arr.elemType, 0);
      head.writeBigUInt64LE(BigInt(arr.items.length), 4);
      return Buffer.concat([head, ...arr.items.map((item) => encodeGgufValue(arr.elemType, item))]);
    }
  }
}

function encodeMetadataSection(metadata: GgufMetadataEntry[]): Buffer {
  const parts: Buffer[] = [];
  for (const entry of metadata) {
    parts.push(encodeGgufString(entry.key));
    const typeBuf = Buffer.allocUnsafe(4);
    typeBuf.writeUInt32LE(entry.valueType, 0);
    parts.push(typeBuf);
    parts.push(encodeGgufValue(entry.valueType, entry.value));
  }
  return Buffer.concat(parts);
}

/**
 * Builds a complete GGUF v3 binary in memory (used for fixtures, tests, and offline demos).
 */
export function buildGgufBuffer(options: {
  metadata: GgufMetadataEntry[];
  tensors: GgufBuildTensorSpec[];
  alignment?: number;
  trailingBytes?: Buffer;
}): Buffer {
  const alignment = options.alignment ?? DEFAULT_ALIGNMENT;
  const header = Buffer.allocUnsafe(24);
  header.writeUInt32LE(GGUF_MAGIC, 0);
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(BigInt(options.tensors.length), 8);
  header.writeBigUInt64LE(BigInt(options.metadata.length), 16);

  const metaBuf = encodeMetadataSection(options.metadata);

  let relOffset = 0;
  const tensorInfoParts: Buffer[] = [];
  const tensorDataParts: Buffer[] = [];

  for (const t of options.tensors) {
    tensorInfoParts.push(encodeGgufString(t.name));
    const dimsHead = Buffer.allocUnsafe(4 + t.dimensions.length * 8 + 4 + 8);
    dimsHead.writeUInt32LE(t.dimensions.length, 0);
    let cursor = 4;
    for (const d of t.dimensions) {
      dimsHead.writeBigUInt64LE(d, cursor);
      cursor += 8;
    }
    dimsHead.writeUInt32LE(t.ggmlType, cursor);
    dimsHead.writeBigUInt64LE(BigInt(relOffset), cursor + 4);
    tensorInfoParts.push(dimsHead);

    const alignedSize = alignUp(t.data.length, alignment);
    const padded = Buffer.alloc(alignedSize, 0);
    t.data.copy(padded);
    tensorDataParts.push(padded);
    relOffset += alignedSize;
  }

  const tensorInfoBuf = Buffer.concat(tensorInfoParts);
  const headerTotal = header.length + metaBuf.length + tensorInfoBuf.length;
  const dataStart = alignUp(headerTotal, alignment);
  const preDataPad = Buffer.alloc(dataStart - headerTotal, 0);

  const parts = [header, metaBuf, tensorInfoBuf, preDataPad, ...tensorDataParts];
  if (options.trailingBytes && options.trailingBytes.length > 0) {
    parts.push(options.trailingBytes);
  }
  return Buffer.concat(parts);
}

/**
 * Rebuilds a clean GGUF v3 file from an existing GGUF file:
 * - Strips or replaces poisoned `tokenizer.chat_template*` entries
 * - Strips invisible Unicode and suspicious metadata payloads
 * - Recomputes clean aligned tensor offsets and zeroes padding
 * - Drops trailing polyglot payloads past the final tensor
 * - Streams tensor bytes chunk-by-chunk and verifies tensor SHA-256 integrity
 */
export function sanitizeGguf(options: GgufSanitizeOptions): GgufSanitizeResult {
  const doc = parseGgufFile(options.inputPath);
  const templateMode = options.templateMode ?? 'keep-if-safe';
  const verifyHashes = options.verifyHashes ?? true;
  const alignment = doc.alignment > 0 && (doc.alignment & (doc.alignment - 1)) === 0 ? doc.alignment : DEFAULT_ALIGNMENT;

  const beforeHashes = verifyHashes ? computeGgufTensorHashes(options.inputPath, doc) : null;

  const removedMetadataKeys: string[] = [];
  const modifiedMetadataKeys: string[] = [];
  const cleanMeta: GgufMetadataEntry[] = [];
  const seen = new Set<string>();
  let wroteReplacementTemplate = false;

  for (const entry of doc.metadata) {
    if (seen.has(entry.key)) {
      removedMetadataKeys.push(`${entry.key} (duplicate)`);
      continue;
    }
    seen.add(entry.key);

    if (entry.key === 'general.alignment') {
      const valNum = Number(entry.value);
      if (!Number.isInteger(valNum) || valNum <= 0 || (valNum & (valNum - 1)) !== 0) {
        modifiedMetadataKeys.push(entry.key);
        cleanMeta.push({ key: entry.key, valueType: GgufValueType.UINT32, value: alignment });
        continue;
      }
    }

    if (options.strictMetadata && !isStandardMetadataKey(entry.key)) {
      removedMetadataKeys.push(entry.key);
      continue;
    }

    if (entry.key === 'tokenizer.chat_template' || entry.key.startsWith('tokenizer.chat_template.')) {
      if (templateMode === 'strip') {
        removedMetadataKeys.push(entry.key);
        continue;
      }
      if (templateMode !== 'keep-if-safe') {
        if (entry.key === 'tokenizer.chat_template') {
          cleanMeta.push({
            key: entry.key,
            valueType: GgufValueType.STRING,
            value: SAFE_CHAT_TEMPLATES[templateMode],
          });
          modifiedMetadataKeys.push(entry.key);
          wroteReplacementTemplate = true;
        } else {
          removedMetadataKeys.push(entry.key);
        }
        continue;
      }
      // keep-if-safe: keep only if zero findings, otherwise strip
      const tplFindings = typeof entry.value === 'string' ? analyzeChatTemplate(entry.value, options.inputPath, entry.key) : [];
      if (tplFindings.length > 0) {
        removedMetadataKeys.push(entry.key);
        continue;
      }
      cleanMeta.push(entry);
      continue;
    }

    if (entry.key === 'tokenizer.ggml.tokens' && typeof entry.value === 'object' && entry.value !== null && 'items' in entry.value) {
      let modified = false;
      const cleanedItems = entry.value.items.map((item) => {
        if (typeof item !== 'string') return item;
        const stripped = stripHiddenUnicode(item);
        if (stripped !== item) modified = true;
        return stripped;
      });
      if (modified) modifiedMetadataKeys.push(entry.key);
      cleanMeta.push({
        key: entry.key,
        valueType: entry.valueType,
        value: { elemType: entry.value.elemType, items: cleanedItems },
      });
      continue;
    }

    if (typeof entry.value === 'string') {
      const metaFindings = analyzeMetadataText(entry.value, options.inputPath, entry.key);
      const hasExecPayload = metaFindings.some((f) => f.ruleId === 'TS-META-002');
      if (hasExecPayload) {
        removedMetadataKeys.push(entry.key);
        continue;
      }
      const stripped = stripHiddenUnicode(entry.value);
      if (stripped !== entry.value) {
        modifiedMetadataKeys.push(entry.key);
        cleanMeta.push({ key: entry.key, valueType: entry.valueType, value: stripped });
        continue;
      }
    }

    cleanMeta.push(entry);
  }

  if (templateMode !== 'strip' && templateMode !== 'keep-if-safe' && !wroteReplacementTemplate) {
    cleanMeta.push({
      key: 'tokenizer.chat_template',
      valueType: GgufValueType.STRING,
      value: SAFE_CHAT_TEMPLATES[templateMode],
    });
    modifiedMetadataKeys.push('tokenizer.chat_template');
  }

  // Ensure valid alignment entry if present or needed
  const header = Buffer.allocUnsafe(24);
  header.writeUInt32LE(GGUF_MAGIC, 0);
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(BigInt(doc.tensors.length), 8);
  header.writeBigUInt64LE(BigInt(cleanMeta.length), 16);

  const metaBuf = encodeMetadataSection(cleanMeta);

  // Recalculate clean aligned tensor offsets
  let newRelOffset = 0n;
  const tensorPlan: Array<{
    name: string;
    srcOffset: number;
    byteSize: number;
    alignedSize: number;
    newRelOffset: bigint;
  }> = [];
  const tensorInfoParts: Buffer[] = [];

  for (const t of doc.tensors) {
    const byteSize = Number(t.computedByteSize ?? 0n);
    const alignedSize = alignUp(byteSize, alignment);

    tensorInfoParts.push(encodeGgufString(t.name));
    const dimsHead = Buffer.allocUnsafe(4 + t.dimensions.length * 8 + 4 + 8);
    dimsHead.writeUInt32LE(t.dimensions.length, 0);
    let cursor = 4;
    for (const d of t.dimensions) {
      dimsHead.writeBigUInt64LE(d, cursor);
      cursor += 8;
    }
    dimsHead.writeUInt32LE(t.ggmlType, cursor);
    dimsHead.writeBigUInt64LE(newRelOffset, cursor + 4);
    tensorInfoParts.push(dimsHead);

    tensorPlan.push({
      name: t.name,
      srcOffset: doc.tensorDataOffset + Number(t.offset),
      byteSize,
      alignedSize,
      newRelOffset,
    });
    newRelOffset += BigInt(alignedSize);
  }

  const tensorInfoBuf = Buffer.concat(tensorInfoParts);
  const headerEnd = header.length + metaBuf.length + tensorInfoBuf.length;
  const dataStart = alignUp(headerEnd, alignment);
  const preDataPad = Buffer.alloc(dataStart - headerEnd, 0);

  const inFd = fs.openSync(options.inputPath, 'r');
  const outFd = fs.openSync(options.outputPath, 'w');
  const chunk = Buffer.allocUnsafe(64 * 1024);

  try {
    fs.writeSync(outFd, header);
    fs.writeSync(outFd, metaBuf);
    fs.writeSync(outFd, tensorInfoBuf);
    if (preDataPad.length > 0) fs.writeSync(outFd, preDataPad);

    for (const tp of tensorPlan) {
      let remaining = tp.byteSize;
      let cursor = tp.srcOffset;
      while (remaining > 0) {
        const toRead = Math.min(chunk.length, remaining);
        const n = fs.readSync(inFd, chunk, 0, toRead, cursor);
        if (n <= 0) {
          throw new Error(`Unexpected EOF copying tensor "${tp.name}"`);
        }
        fs.writeSync(outFd, chunk, 0, n);
        cursor += n;
        remaining -= n;
      }
      const padLen = tp.alignedSize - tp.byteSize;
      if (padLen > 0) {
        fs.writeSync(outFd, Buffer.alloc(padLen, 0));
      }
    }
  } finally {
    fs.closeSync(inFd);
    fs.closeSync(outFd);
  }

  const outSize = fs.statSync(options.outputPath).size;
  let hashesVerified = true;
  if (beforeHashes) {
    const afterDoc = parseGgufFile(options.outputPath);
    const afterHashes = computeGgufTensorHashes(options.outputPath, afterDoc);
    for (const [name, digest] of Object.entries(beforeHashes)) {
      if (afterHashes[name] !== digest) {
        hashesVerified = false;
        break;
      }
    }
  }

  const recheck = inspectGguf(options.outputPath);
  return {
    inputPath: options.inputPath,
    outputPath: options.outputPath,
    inputBytes: doc.fileSize,
    outputBytes: outSize,
    bytesTrimmed: doc.fileSize - outSize,
    removedMetadataKeys,
    modifiedMetadataKeys,
    tensorCount: doc.tensors.length,
    hashesVerified,
    cleanAfterSanitize: recheck.findings.length === 0,
  };
}
