import fs from 'node:fs';

export const GGUF_MAGIC = 0x46554747; // "GGUF" in little-endian u32
export const DEFAULT_ALIGNMENT = 32;

export enum GgufValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

export interface GgmlTypeInfo {
  name: string;
  blockSize: number;
  typeSize: number;
}

export const GGML_TYPES: Record<number, GgmlTypeInfo> = {
  0: { name: 'F32', blockSize: 1, typeSize: 4 },
  1: { name: 'F16', blockSize: 1, typeSize: 2 },
  2: { name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { name: 'Q8_0', blockSize: 32, typeSize: 34 },
  9: { name: 'Q8_1', blockSize: 32, typeSize: 36 },
  10: { name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { name: 'Q8_K', blockSize: 256, typeSize: 292 },
  16: { name: 'IQ2_XXS', blockSize: 256, typeSize: 66 },
  17: { name: 'IQ2_XS', blockSize: 256, typeSize: 74 },
  18: { name: 'IQ3_XXS', blockSize: 256, typeSize: 98 },
  19: { name: 'IQ1_S', blockSize: 256, typeSize: 50 },
  20: { name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  21: { name: 'IQ3_S', blockSize: 256, typeSize: 110 },
  22: { name: 'IQ2_S', blockSize: 256, typeSize: 82 },
  23: { name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  24: { name: 'I8', blockSize: 1, typeSize: 1 },
  25: { name: 'I16', blockSize: 1, typeSize: 2 },
  26: { name: 'I32', blockSize: 1, typeSize: 4 },
  27: { name: 'I64', blockSize: 1, typeSize: 8 },
  28: { name: 'F64', blockSize: 1, typeSize: 8 },
  29: { name: 'IQ1_M', blockSize: 256, typeSize: 56 },
  30: { name: 'BF16', blockSize: 1, typeSize: 2 },
  34: { name: 'TQ1_0', blockSize: 256, typeSize: 54 },
  35: { name: 'TQ2_0', blockSize: 256, typeSize: 66 },
  39: { name: 'MXFP4', blockSize: 32, typeSize: 17 },
};

export type GgufScalar = number | bigint | boolean | string;

export type GgufValue =
  | GgufScalar
  | { elemType: GgufValueType; items: GgufValue[] };

export interface GgufMetadataEntry {
  key: string;
  valueType: GgufValueType;
  value: GgufValue;
}

export interface GgufTensorInfo {
  name: string;
  nDimensions: number;
  dimensions: bigint[];
  ggmlType: number;
  offset: bigint; // relative to tensor_data start
  computedByteSize: bigint | null;
}

export interface GgufDocument {
  version: number;
  tensorCount: bigint;
  metadataKvCount: bigint;
  alignment: number;
  metadata: GgufMetadataEntry[];
  tensors: GgufTensorInfo[];
  tensorDataOffset: number;
  fileSize: number;
}

/** Computes aligned byte offset >= offset for a positive power-of-2 alignment. */
export function alignUp(offset: number, alignment: number): number {
  const rem = offset % alignment;
  return rem === 0 ? offset : offset + (alignment - rem);
}

/** Computes expected byte size of a tensor from its dimensions and ggml_type. */
export function computeTensorByteSize(dimensions: bigint[], ggmlType: number): bigint | null {
  const info = GGML_TYPES[ggmlType];
  if (!info) return null;
  if (dimensions.length === 0) return BigInt(info.typeSize);
  let elems = 1n;
  for (const d of dimensions) {
    if (d < 0n) return null;
    elems *= d;
  }
  const blockSize = BigInt(info.blockSize);
  const blocks = (elems + blockSize - 1n) / blockSize;
  return blocks * BigInt(info.typeSize);
}

/** Buffered random-access reader over an open file descriptor so large GGUFs never load fully into RAM. */
export class BinaryFdReader {
  private readonly fd: number;
  readonly fileSize: number;
  private pos = 0;
  private cacheStart = 0;
  private cacheEnd = 0;
  private readonly cache = Buffer.allocUnsafe(64 * 1024);

  constructor(fd: number, fileSize: number) {
    this.fd = fd;
    this.fileSize = fileSize;
  }

  get offset(): number {
    return this.pos;
  }

  readExact(length: number): Buffer {
    if (length < 0 || this.pos + length > this.fileSize) {
      throw new Error(`Unexpected EOF reading ${length} bytes at offset ${this.pos} (fileSize=${this.fileSize})`);
    }
    if (length === 0) return Buffer.alloc(0);

    // Large slice directly from fd
    if (length > this.cache.length) {
      const out = Buffer.allocUnsafe(length);
      let readTotal = 0;
      while (readTotal < length) {
        const n = fs.readSync(this.fd, out, readTotal, length - readTotal, this.pos + readTotal);
        if (n <= 0) throw new Error(`Short read at offset ${this.pos + readTotal}`);
        readTotal += n;
      }
      this.pos += length;
      return out;
    }

    if (this.pos < this.cacheStart || this.pos + length > this.cacheEnd) {
      const toRead = Math.min(this.cache.length, this.fileSize - this.pos);
      const n = fs.readSync(this.fd, this.cache, 0, toRead, this.pos);
      if (n < length) {
        throw new Error(`Short read at offset ${this.pos}`);
      }
      this.cacheStart = this.pos;
      this.cacheEnd = this.pos + n;
    }

    const rel = this.pos - this.cacheStart;
    const slice = Buffer.from(this.cache.subarray(rel, rel + length));
    this.pos += length;
    return slice;
  }

  readU8(): number {
    return this.readExact(1)[0];
  }

  readI8(): number {
    return this.readExact(1).readInt8(0);
  }

  readU16(): number {
    return this.readExact(2).readUInt16LE(0);
  }

  readI16(): number {
    return this.readExact(2).readInt16LE(0);
  }

  readU32(): number {
    return this.readExact(4).readUInt32LE(0);
  }

  readI32(): number {
    return this.readExact(4).readInt32LE(0);
  }

  readU64(): bigint {
    return this.readExact(8).readBigUInt64LE(0);
  }

  readI64(): bigint {
    return this.readExact(8).readBigInt64LE(0);
  }

  readF32(): number {
    return this.readExact(4).readFloatLE(0);
  }

  readF64(): number {
    return this.readExact(8).readDoubleLE(0);
  }
}
