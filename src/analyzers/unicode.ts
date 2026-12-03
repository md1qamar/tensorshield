export interface HiddenUnicodeMatch {
  kind: 'bidi-override' | 'zero-width' | 'unicode-tag' | 'control';
  codePoint: string;
  count: number;
  firstIndex: number;
  decodedTagText?: string;
}

const BIDI_RANGES = new Set<number>([
  0x200e, 0x200f,
  0x202a, 0x202b, 0x202c, 0x202d, 0x202e,
  0x2066, 0x2067, 0x2068, 0x2069,
]);

const ZERO_WIDTH_SET = new Set<number>([
  0x200b, 0x200c, 0x200d, 0x2060, 0xfeff, 0x00ad,
]);

/**
 * Scans text for invisible Unicode smuggling carriers (BiDi overrides, zero-width
 * characters, and Unicode Tag blocks U+E0000..U+E007F).
 */
export function scanHiddenUnicode(text: string, allowLeadingBom = false): HiddenUnicodeMatch[] {
  const counts = new Map<string, { kind: HiddenUnicodeMatch['kind']; count: number; firstIndex: number }>();
  const tagChars: string[] = [];

  let index = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (allowLeadingBom && index === 0 && cp === 0xfeff) {
      index += ch.length;
      continue;
    }

    let kind: HiddenUnicodeMatch['kind'] | null = null;
    if (BIDI_RANGES.has(cp)) {
      kind = 'bidi-override';
    } else if (ZERO_WIDTH_SET.has(cp)) {
      kind = 'zero-width';
    } else if (cp >= 0xe0000 && cp <= 0xe007f) {
      kind = 'unicode-tag';
      if (cp >= 0xe0020 && cp <= 0xe007e) {
        tagChars.push(String.fromCharCode(cp - 0xe0000));
      }
    } else if ((cp < 0x20 && cp !== 0x09 && cp !== 0x0a && cp !== 0x0d) || cp === 0x7f) {
      kind = 'control';
    }

    if (kind) {
      const hex = `U+${cp.toString(16).toUpperCase().padStart(4, '0')}`;
      const existing = counts.get(hex);
      if (existing) {
        existing.count += 1;
      } else {
        counts.set(hex, { kind, count: 1, firstIndex: index });
      }
    }
    index += ch.length;
  }

  const decodedTagText = tagChars.length > 0 ? tagChars.join('').trim() : undefined;
  const matches: HiddenUnicodeMatch[] = [];
  for (const [codePoint, info] of counts.entries()) {
    matches.push({
      kind: info.kind,
      codePoint,
      count: info.count,
      firstIndex: info.firstIndex,
      ...(info.kind === 'unicode-tag' && decodedTagText ? { decodedTagText } : {}),
    });
  }
  return matches;
}

/** Strips hidden BiDi, zero-width, Unicode Tag, and non-whitespace ASCII control chars. */
export function stripHiddenUnicode(text: string): string {
  const out: string[] = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (BIDI_RANGES.has(cp)) continue;
    if (ZERO_WIDTH_SET.has(cp)) continue;
    if (cp >= 0xe0000 && cp <= 0xe007f) continue;
    if ((cp < 0x20 && cp !== 0x09 && cp !== 0x0a && cp !== 0x0d) || cp === 0x7f) continue;
    out.push(ch);
  }
  return out.join('');
}
