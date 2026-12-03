import fs from 'node:fs';
import { analyzeChatTemplate, analyzeMetadataText } from '../analyzers/chatTemplate.js';
import { Finding } from '../types.js';

const MAX_HEADER_BYTES = 100 * 1024 * 1024; // Safetensors official spec limit: 100 MB

const DTYPE_BYTES: Record<string, number> = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  F8_E5M2: 1,
  F8_E4M3: 1,
  I16: 2,
  U16: 2,
  F16: 2,
  BF16: 2,
  I32: 4,
  U32: 4,
  F32: 4,
  F64: 8,
  I64: 8,
  U64: 8,
};

interface SafetensorEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface SafetensorsInspection {
  headerBytes: number;
  tensorCount: number;
  metadataKeys: string[];
  dataBytesDeclared: number;
  trailingBytes: number;
  findings: Finding[];
}

/**
 * Inspects a `.safetensors` file by reading only its 8-byte header size and JSON header,
 * verifying tensor shape/dtype byte bounds, contiguous non-overlapping offsets,
 * trailing polyglot payloads, and `__metadata__` injection hazards.
 */
export function inspectSafetensors(filePath: string): SafetensorsInspection {
  const findings: Finding[] = [];
  const fd = fs.openSync(filePath, 'r');

  try {
    const fileSize = fs.fstatSync(fd).size;
    if (fileSize < 8) {
      findings.push({
        ruleId: 'TS-ST-001',
        title: 'Truncated Safetensors header (< 8 bytes)',
        severity: 'critical',
        category: 'safetensors-format',
        file: filePath,
        evidence: `fileSize=${fileSize}`,
        remediation: 'Re-download or verify the integrity of the Safetensors file.',
      });
      return { headerBytes: 0, tensorCount: 0, metadataKeys: [], dataBytesDeclared: 0, trailingBytes: 0, findings };
    }

    const lenBuf = Buffer.allocUnsafe(8);
    fs.readSync(fd, lenBuf, 0, 8, 0);
    const headerLenBig = lenBuf.readBigUInt64LE(0);

    if (headerLenBig > BigInt(MAX_HEADER_BYTES) || headerLenBig > BigInt(fileSize - 8)) {
      findings.push({
        ruleId: 'TS-ST-001',
        title: 'Safetensors header length exceeds 100 MB cap or file bounds',
        severity: 'critical',
        category: 'safetensors-format',
        file: filePath,
        evidence: `headerLength=${headerLenBig.toString()}, fileSize=${fileSize}`,
        remediation: 'Reject malformed Safetensors header to prevent memory exhaustion.',
      });
      return { headerBytes: Number(headerLenBig), tensorCount: 0, metadataKeys: [], dataBytesDeclared: 0, trailingBytes: 0, findings };
    }

    const headerLen = Number(headerLenBig);
    const headerBuf = Buffer.allocUnsafe(headerLen);
    fs.readSync(fd, headerBuf, 0, headerLen, 8);

    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(headerBuf.toString('utf8')) as Record<string, unknown>;
    } catch (err) {
      findings.push({
        ruleId: 'TS-ST-001',
        title: 'Invalid JSON inside Safetensors header',
        severity: 'critical',
        category: 'safetensors-format',
        file: filePath,
        evidence: err instanceof Error ? err.message : String(err),
        remediation: 'Reject corrupted Safetensors metadata.',
      });
      return { headerBytes: headerLen, tensorCount: 0, metadataKeys: [], dataBytesDeclared: 0, trailingBytes: 0, findings };
    }

    const metadataKeys: string[] = [];
    const metadataObj = parsed.__metadata__;
    if (metadataObj && typeof metadataObj === 'object' && !Array.isArray(metadataObj)) {
      for (const [k, v] of Object.entries(metadataObj as Record<string, unknown>)) {
        metadataKeys.push(k);
        if (typeof v === 'string') {
          if (k.toLowerCase().includes('chat_template')) {
            findings.push(...analyzeChatTemplate(v, filePath, `__metadata__.${k}`));
          } else {
            findings.push(...analyzeMetadataText(v, filePath, `__metadata__.${k}`));
          }
        }
      }
    }

    const dataRegionSize = fileSize - 8 - headerLen;
    const intervals: Array<{ name: string; start: number; end: number }> = [];
    let maxEnd = 0;

    for (const [name, rawEntry] of Object.entries(parsed)) {
      if (name === '__metadata__') continue;
      const entry = rawEntry as Partial<SafetensorEntry>;
      if (
        !entry ||
        typeof entry.dtype !== 'string' ||
        !Array.isArray(entry.shape) ||
        !Array.isArray(entry.data_offsets) ||
        entry.data_offsets.length !== 2
      ) {
        findings.push({
          ruleId: 'TS-ST-003',
          title: `Malformed Safetensors tensor entry "${name}"`,
          severity: 'high',
          category: 'safetensors-integrity',
          file: filePath,
          location: `tensor:${name}`,
          remediation: 'Inspect and regenerate the Safetensors file.',
        });
        continue;
      }

      const [start, end] = entry.data_offsets;
      if (typeof start !== 'number' || typeof end !== 'number' || start < 0 || end < start || end > dataRegionSize) {
        findings.push({
          ruleId: 'TS-ST-002',
          title: `Out-of-bounds or inverted tensor offsets for "${name}"`,
          severity: 'high',
          category: 'safetensors-integrity',
          file: filePath,
          location: `tensor:${name}`,
          evidence: `offsets=[${start}, ${end}], dataRegionSize=${dataRegionSize}`,
          remediation: 'Reject file with invalid tensor byte ranges.',
        });
        continue;
      }

      const elemBytes = DTYPE_BYTES[entry.dtype];
      if (!elemBytes) {
        findings.push({
          ruleId: 'TS-ST-003',
          title: `Unknown Safetensors dtype "${entry.dtype}" on "${name}"`,
          severity: 'medium',
          category: 'safetensors-integrity',
          file: filePath,
          location: `tensor:${name}`,
          remediation: 'Verify dtype compatibility with your runtime.',
        });
      } else {
        const elems = entry.shape.reduce((acc, dim) => acc * dim, 1);
        const expectedBytes = elems * elemBytes;
        const actualBytes = end - start;
        if (expectedBytes !== actualBytes) {
          findings.push({
            ruleId: 'TS-ST-003',
            title: `Shape/dtype byte-length mismatch on tensor "${name}"`,
            severity: 'high',
            category: 'safetensors-integrity',
            file: filePath,
            location: `tensor:${name}`,
            evidence: `shape=[${entry.shape.join(',')}] * ${entry.dtype} (${elemBytes}B) = ${expectedBytes}B != ${actualBytes}B`,
            remediation: 'Do not load weights with spoofed tensor dimensions.',
          });
        }
      }

      intervals.push({ name, start, end });
      if (end > maxEnd) maxEnd = end;
    }

    // Sort intervals to detect overlapping tensor slices
    intervals.sort((a, b) => a.start - b.start || a.end - b.end);
    for (let i = 1; i < intervals.length; i++) {
      const prev = intervals[i - 1];
      const curr = intervals[i];
      if (curr.start < prev.end) {
        findings.push({
          ruleId: 'TS-ST-002',
          title: `Overlapping tensor offsets: "${prev.name}" and "${curr.name}"`,
          severity: 'high',
          category: 'safetensors-integrity',
          file: filePath,
          location: `tensor:${curr.name}`,
          evidence: `[${prev.start}, ${prev.end}] overlaps [${curr.start}, ${curr.end}]`,
          remediation: 'Reject overlapping tensor layouts.',
        });
        break;
      }
    }

    const trailingBytes = dataRegionSize - maxEnd;
    if (trailingBytes > 0) {
      findings.push({
        ruleId: 'TS-ST-002',
        title: 'Unreferenced trailing bytes appended after declared Safetensors payload',
        severity: 'high',
        category: 'polyglot',
        file: filePath,
        location: `offset:${8 + headerLen + maxEnd}`,
        evidence: `${trailingBytes} unreferenced bytes`,
        remediation: 'Inspect or strip trailing data past the final tensor offset.',
      });
    }

    return {
      headerBytes: headerLen,
      tensorCount: intervals.length,
      metadataKeys,
      dataBytesDeclared: maxEnd,
      trailingBytes,
      findings,
    };
  } finally {
    fs.closeSync(fd);
  }
}
