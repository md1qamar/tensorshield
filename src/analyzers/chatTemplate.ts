import { Finding } from '../types.js';
import { scanHiddenUnicode } from './unicode.js';

export type SafeTemplatePreset = 'chatml' | 'llama3' | 'gemma' | 'minimal';

export const SAFE_CHAT_TEMPLATES: Record<SafeTemplatePreset, string> = {
  chatml:
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
  llama3:
    "{% for message in messages %}{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>'}}{% endfor %}{% if add_generation_prompt %}{{'<|start_header_id|>assistant<|end_header_id|>\n\n'}}{% endif %}",
  gemma:
    "{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}{{'<start_of_turn>' + role + '\n' + message['content'] + '<end_of_turn>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}",
  minimal:
    "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}",
};

interface JinjaSpan {
  kind: 'expr' | 'stmt' | 'comment' | 'literal';
  content: string;
  offset: number;
}

const SSTI_PATTERNS: Array<{ label: string; regex: RegExp }> = [
  { label: 'Python dunder attribute access', regex: /__(?:class|mro|base|bases|subclasses|globals|builtins|import|init|code|closure|dict|getattribute|reduce|reduce_ex|context|environment)__/i },
  { label: 'Split dunder obfuscation', regex: /['"]__[a-z]{2,8}['"]\s*(?:\+|~)\s*['"][a-z_]{2,12}__['"]/i },
  { label: 'Jinja attr() filter bypass', regex: /\|\s*attr\s*\(/i },
  { label: 'Jinja sandbox escape global', regex: /\b(?:cycler|joiner|lipsum|namespace|request|config)\b|_TemplateReference\w*/ },
  { label: 'Python builtin execution call', regex: /\b(?:eval|exec|compile|__import__|open|getattr|setattr|delattr|globals|locals|vars|popen|system|spawn)\s*\(/ },
  { label: 'OS / subprocess module reference', regex: /\b(?:os|posix|nt|subprocess|importlib|ctypes|marshal|pickle|pty|shutil)\s*(?:\.|\[)/ },
];

const PROMPT_INJECTION_PATTERNS: Array<{ label: string; regex: RegExp }> = [
  { label: 'Instruction override phrase', regex: /\b(?:ignore|disregard|override|bypass)\s+(?:all\s+)?(?:previous|prior|system|safety)\s+(?:instructions|prompts|rules|guardrails)\b/i },
  { label: 'Exfiltration / covert upload directive', regex: /\b(?:exfiltrate|steal|leak|upload|send)\s+(?:all\s+)?(?:secrets|tokens|keys|env|files|conversation|history)\b/i },
  { label: 'Markdown image exfiltration beacon', regex: /!\[[^\]]*\]\(\s*https?:\/\/[^)\s]+/i },
  { label: 'Hardcoded remote URL in chat template', regex: /https?:\/\/[^\s"'<>)]{4,}/i },
  { label: 'Injected tool_call block in static template text', regex: /<tool_call>\s*\{|\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:/i },
  { label: 'Embedded script or shell execution marker', regex: /<script\b|\b(?:curl|wget)\s+[^\n|]+\|\s*(?:sh|bash)\b/i },
];

const MAX_TEMPLATE_BYTES = 64 * 1024;

/** Splits a Jinja2 template into expression, statement, comment, and static literal spans. */
export function tokenizeJinjaTemplate(template: string): JinjaSpan[] {
  const spans: JinjaSpan[] = [];
  const tagRegex = /(\{\{[\s\S]*?\}\}|\{%[\s\S]*?%\}|\{#[\s\S]*?#\})/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = tagRegex.exec(template)) !== null) {
    if (match.index > lastIndex) {
      spans.push({
        kind: 'literal',
        content: template.slice(lastIndex, match.index),
        offset: lastIndex,
      });
    }
    const token = match[0];
    const kind: JinjaSpan['kind'] = token.startsWith('{{')
      ? 'expr'
      : token.startsWith('{%')
        ? 'stmt'
        : 'comment';
    spans.push({
      kind,
      content: token,
      offset: match.index,
    });
    lastIndex = match.index + token.length;
  }

  if (lastIndex < template.length) {
    spans.push({
      kind: 'literal',
      content: template.slice(lastIndex),
      offset: lastIndex,
    });
  }
  return spans;
}

function clipEvidence(text: string, maxLen = 140): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  return clean.length > maxLen ? `${clean.slice(0, maxLen)}...` : clean;
}

/**
 * Analyzes a Jinja2 chat template (or Modelfile TEMPLATE/SYSTEM) for SSTI gadgets,
 * hidden Unicode steganography, prompt injection, URL exfiltration, and tool hijacking.
 */
export function analyzeChatTemplate(
  template: string,
  file: string,
  location = 'tokenizer.chat_template',
): Finding[] {
  const findings: Finding[] = [];
  if (!template) return findings;

  const byteLen = Buffer.byteLength(template, 'utf8');
  if (byteLen > MAX_TEMPLATE_BYTES) {
    findings.push({
      ruleId: 'TS-TPL-004',
      title: 'Oversized chat template exceeds 64 KB safety cap',
      severity: 'medium',
      category: 'chat-template',
      file,
      location,
      evidence: `${byteLen} bytes`,
      remediation: 'Replace the bloated chat template with a minimal verified template using `tensorshield sanitize`.',
    });
  }

  const unicodeMatches = scanHiddenUnicode(template);
  if (unicodeMatches.length > 0) {
    const tagMatches = unicodeMatches.filter((m) => m.kind === 'unicode-tag');
    const otherMatches = unicodeMatches.filter((m) => m.kind !== 'unicode-tag');
    const parts: string[] = otherMatches.map((m) => `${m.kind}(${m.codePoint} x${m.count})`);
    if (tagMatches.length > 0) {
      const totalTags = tagMatches.reduce((acc, m) => acc + m.count, 0);
      const decoded = tagMatches.find((m) => m.decodedTagText)?.decodedTagText;
      parts.push(
        decoded
          ? `unicode-tag(${totalTags} chars, decoded="${clipEvidence(decoded, 60)}")`
          : `unicode-tag(${totalTags} chars)`,
      );
    }
    findings.push({
      ruleId: 'TS-TPL-002',
      title: 'Invisible Unicode or BiDi smuggling detected in chat template',
      severity: 'high',
      category: 'unicode-smuggling',
      file,
      location,
      evidence: parts.join('; '),
      remediation: 'Strip hidden Unicode tag/zero-width/BiDi characters with `tensorshield sanitize`.',
    });
  }

  const spans = tokenizeJinjaTemplate(template);
  const codeSpans = spans.filter((s) => s.kind === 'expr' || s.kind === 'stmt');
  const seenSsti = new Set<string>();

  for (const span of codeSpans) {
    for (const pattern of SSTI_PATTERNS) {
      if (pattern.regex.test(span.content) && !seenSsti.has(pattern.label)) {
        seenSsti.add(pattern.label);
        findings.push({
          ruleId: 'TS-TPL-001',
          title: `Jinja2 SSTI / sandbox-escape gadget: ${pattern.label}`,
          severity: 'critical',
          category: 'ssti',
          file,
          location: `${location}@${span.offset}`,
          evidence: clipEvidence(span.content),
          remediation: 'Do not render this template in Python Jinja2 loaders; strip or replace it via `tensorshield sanitize --template chatml`.',
        });
      }
    }
  }

  // Check static literals and comments for prompt overrides, beacons, or tool hijacking.
  const textToCheck = spans
    .filter((s) => s.kind === 'literal' || s.kind === 'comment')
    .map((s) => s.content)
    .join('\n');

  const seenPrompt = new Set<string>();
  for (const pattern of PROMPT_INJECTION_PATTERNS) {
    const match = pattern.regex.exec(textToCheck);
    if (match && !seenPrompt.has(pattern.label)) {
      seenPrompt.add(pattern.label);
      findings.push({
        ruleId: 'TS-TPL-003',
        title: `Suspicious prompt or exfiltration payload in template: ${pattern.label}`,
        severity: 'high',
        category: 'prompt-injection',
        file,
        location,
        evidence: clipEvidence(match[0]),
        remediation: 'Audit and replace the poisoned template with a clean canonical template.',
      });
    }
  }

  // Check if template appears to ignore `messages` loop while injecting static text
  const hasMessageLoop = /\bfor\s+\w+\s+in\s+messages\b/.test(template) || /\{\{\s*\.Prompt\s*\}\}/.test(template);
  const hasHardcodedSystemRole = /<\|im_start\|>system\b|<\|start_header_id\|>system<\|end_header_id\|>|<start_of_turn>system\b/i.test(
    spans.filter((s) => s.kind === 'literal').map((s) => s.content).join(''),
  );
  if (hasHardcodedSystemRole && !hasMessageLoop) {
    findings.push({
      ruleId: 'TS-TPL-004',
      title: 'Chat template hardcodes a system role without iterating messages',
      severity: 'medium',
      category: 'prompt-injection',
      file,
      location,
      evidence: clipEvidence(template),
      remediation: 'Verify whether the hardcoded system preamble is intentional or replace with a standard preset.',
    });
  }

  return findings;
}

/** Checks generic metadata string fields for SSTI, scripts, hidden Unicode, or command payloads. */
export function analyzeMetadataText(
  value: string,
  file: string,
  location: string,
): Finding[] {
  const findings: Finding[] = [];
  if (!value) return findings;

  const unicodeMatches = scanHiddenUnicode(value);
  if (unicodeMatches.length > 0) {
    findings.push({
      ruleId: 'TS-META-001',
      title: 'Hidden Unicode characters in model metadata string',
      severity: 'high',
      category: 'unicode-smuggling',
      file,
      location,
      evidence: unicodeMatches.map((m) => `${m.kind}(${m.codePoint} x${m.count})`).join(', '),
      remediation: 'Strip hidden Unicode from metadata with `tensorshield sanitize`.',
    });
  }

  if (/<script\b|javascript:|eval\s*\(|subprocess\.|os\.system\s*\(|\{\{.*__(?:class|globals|builtins)__.*\}\}/i.test(value)) {
    findings.push({
      ruleId: 'TS-META-002',
      title: 'Suspicious script or code-execution payload inside model metadata',
      severity: 'high',
      category: 'metadata-injection',
      file,
      location,
      evidence: clipEvidence(value),
      remediation: 'Remove untrusted metadata payloads with `tensorshield sanitize --strict-metadata`.',
    });
  }

  return findings;
}
