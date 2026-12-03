import fs from 'node:fs';
import zlib from 'node:zlib';

export interface ZipEntryInfo {
  name: string;
  compressionMethod: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
  dataOffset: number;
}

const EOCD_SIG = 0x06054b50;
const CD_SIG = 0x02014b50;
const LFH_SIG = 0x04034b50;

const MAX_READ_ENTRY_BYTES = 32 * 1024 * 1024; // 32 MB safety cap against zip bombs

/**
 * Checks if a buffer starts with a ZIP local file header (`PK\x03\x04`)
 * or empty archive (`PK\x05\x06`).
 */
export function hasZipMagic(buf: Buffer): boolean {
  if (buf.length < 4) return false;
  const sig = buf.readUInt32LE(0);
  return sig === LFH_SIG || sig === EOCD_SIG;
}

/**
 * Reads the Central Directory entries from a ZIP file using file-descriptor range reads,
 * avoiding loading multi-GB weight payloads into memory.
 */
export function listZipEntriesFromFile(filePath: string): { entries: ZipEntryInfo[]; eocdOffset: number; fileSize: number } {
  const fd = fs.openSync(filePath, 'r');
  try {
    const fileSize = fs.fstatSync(fd).size;
    if (fileSize < 22) {
      throw new Error('File too small to be a valid ZIP archive');
    }

    const tailSize = Math.min(fileSize, 65_557);
    const tailOffset = fileSize - tailSize;
    const tail = Buffer.allocUnsafe(tailSize);
    fs.readSync(fd, tail, 0, tailSize, tailOffset);

    let eocdRel = -1;
    for (let i = tailSize - 22; i >= 0; i--) {
      if (tail.readUInt32LE(i) === EOCD_SIG) {
        eocdRel = i;
        break;
      }
    }
    if (eocdRel < 0) {
      throw new Error('Missing ZIP End of Central Directory record');
    }

    const eocdOffset = tailOffset + eocdRel;
    const totalEntries = tail.readUInt16LE(eocdRel + 10);
    const cdSize = tail.readUInt32LE(eocdRel + 12);
    const cdOffset = tail.readUInt32LE(eocdRel + 16);

    if (cdOffset + cdSize > fileSize || cdSize > 64 * 1024 * 1024) {
      throw new Error('ZIP Central Directory bounds exceed file size or safety limit');
    }

    const cdBuf = Buffer.allocUnsafe(cdSize);
    fs.readSync(fd, cdBuf, 0, cdSize, cdOffset);

    const entries: ZipEntryInfo[] = [];
    let pos = 0;
    for (let idx = 0; idx < totalEntries && pos + 46 <= cdBuf.length; idx++) {
      if (cdBuf.readUInt32LE(pos) !== CD_SIG) {
        throw new Error(`Invalid ZIP Central Directory signature at offset ${pos}`);
      }
      const compressionMethod = cdBuf.readUInt16LE(pos + 10);
      const compressedSize = cdBuf.readUInt32LE(pos + 20);
      const uncompressedSize = cdBuf.readUInt32LE(pos + 24);
      const nameLen = cdBuf.readUInt16LE(pos + 28);
      const extraLen = cdBuf.readUInt16LE(pos + 30);
      const commentLen = cdBuf.readUInt16LE(pos + 32);
      const localHeaderOffset = cdBuf.readUInt32LE(pos + 42);

      const name = cdBuf.subarray(pos + 46, pos + 46 + nameLen).toString('utf8');
      pos += 46 + nameLen + extraLen + commentLen;

      if (localHeaderOffset + 30 > fileSize) {
        throw new Error(`ZIP local header out of bounds for entry "${name}"`);
      }

      const lfh = Buffer.allocUnsafe(30);
      fs.readSync(fd, lfh, 0, 30, localHeaderOffset);
      if (lfh.readUInt32LE(0) !== LFH_SIG) {
        throw new Error(`Invalid ZIP local header signature for entry "${name}"`);
      }
      const lfhNameLen = lfh.readUInt16LE(26);
      const lfhExtraLen = lfh.readUInt16LE(28);
      const dataOffset = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen;

      entries.push({
        name,
        compressionMethod,
        compressedSize,
        uncompressedSize,
        localHeaderOffset,
        dataOffset,
      });
    }

    return { entries, eocdOffset, fileSize };
  } finally {
    fs.closeSync(fd);
  }
}

/** Extracts and decompresses a single ZIP entry with strict size caps against zip bombs. */
export function readZipEntryFromFile(filePath: string, entry: ZipEntryInfo, maxBytes = MAX_READ_ENTRY_BYTES): Buffer {
  if (entry.uncompressedSize > maxBytes || entry.compressedSize > maxBytes) {
    throw new Error(`ZIP entry "${entry.name}" (${entry.uncompressedSize} bytes) exceeds ${maxBytes} byte cap`);
  }
  const fd = fs.openSync(filePath, 'r');
  try {
    const raw = Buffer.allocUnsafe(entry.compressedSize);
    const bytesRead = fs.readSync(fd, raw, 0, entry.compressedSize, entry.dataOffset);
    if (bytesRead < entry.compressedSize) {
      throw new Error(`Truncated ZIP entry "${entry.name}"`);
    }
    if (entry.compressionMethod === 0) {
      return raw;
    }
    if (entry.compressionMethod === 8) {
      return zlib.inflateRawSync(raw, { maxOutputLength: maxBytes });
    }
    throw new Error(`Unsupported ZIP compression method ${entry.compressionMethod} for "${entry.name}"`);
  } finally {
    fs.closeSync(fd);
  }
}

/** Builds a minimal uncompressed ZIP archive buffer (useful for fixtures and tests). */
export function buildStoredZip(files: Array<{ name: string; data: Buffer }>): Buffer {
  const localParts: Buffer[] = [];
  const cdParts: Buffer[] = [];
  let offset = 0;

  for (const file of files) {
    const nameBuf = Buffer.from(file.name, 'utf8');
    const crc = crc32(file.data);

    const lfh = Buffer.alloc(30);
    lfh.writeUInt32LE(LFH_SIG, 0);
    lfh.writeUInt16LE(20, 4); // version needed
    lfh.writeUInt16LE(0, 6); // flags
    lfh.writeUInt16LE(0, 8); // stored
    lfh.writeUInt16LE(0, 10);
    lfh.writeUInt16LE(0, 12);
    lfh.writeUInt32LE(crc >>> 0, 14);
    lfh.writeUInt32LE(file.data.length, 18);
    lfh.writeUInt32LE(file.data.length, 22);
    lfh.writeUInt16LE(nameBuf.length, 26);
    lfh.writeUInt16LE(0, 28);

    localParts.push(lfh, nameBuf, file.data);

    const cd = Buffer.alloc(46);
    cd.writeUInt32LE(CD_SIG, 0);
    cd.writeUInt16LE(20, 4);
    cd.writeUInt16LE(20, 6);
    cd.writeUInt16LE(0, 8);
    cd.writeUInt16LE(0, 10);
    cd.writeUInt16LE(0, 12);
    cd.writeUInt16LE(0, 14);
    cd.writeUInt32LE(crc >>> 0, 16);
    cd.writeUInt32LE(file.data.length, 20);
    cd.writeUInt32LE(file.data.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    cd.writeUInt16LE(0, 30);
    cd.writeUInt16LE(0, 32);
    cd.writeUInt16LE(0, 34);
    cd.writeUInt16LE(0, 36);
    cd.writeUInt32LE(0, 38);
    cd.writeUInt32LE(offset, 42);

    cdParts.push(cd, nameBuf);
    offset += lfh.length + nameBuf.length + file.data.length;
  }

  const cdBuf = Buffer.concat(cdParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(EOCD_SIG, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(files.length, 8);
  eocd.writeUInt16LE(files.length, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, cdBuf, eocd]);
}

function crc32(buf: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc ^= buf[i];
    for (let j = 0; j < 8; j++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}
