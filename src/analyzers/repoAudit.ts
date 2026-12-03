import fs from 'node:fs';
import { Finding } from '../types.js';
import { analyzeChatTemplate, analyzeMetadataText } from './chatTemplate.js';
import { scanHiddenUnicode } from './unicode.js';

const DANGEROUS_PY_PATTERN =
  /\b(?:os\.system|os\.popen|subprocess\.(?:Popen|run|call|check_output)|eval\s*\(|exec\s*\(|__import__\s*\(|urllib\.request|requests\.(?:get|post)|socket\.socket|ctypes\.)/;

/** Audits HuggingFace `config.json` for `auto_map` / `custom_pipelines` remote-code execution vectors. */
export function inspectHfConfig(filePath: string): { details: Record<string, unknown>; findings: Finding[] } {
  const findings: Finding[] = [];
  const raw = fs.readFileSync(filePath, 'utf8');
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(raw) as Record<string, unknown>;
  } catch (err) {
    findings.push({
      ruleId: 'TS-HF-003',
      title: 'Malformed HuggingFace config.json',
      severity: 'medium',
      category: 'hf-config',
      file: filePath,
      evidence: err instanceof Error ? err.message : String(err),
      remediation: 'Fix invalid JSON in config.json.',
    });
    return { details: {}, findings };
  }

  const autoMap = parsed.auto_map;
  if (autoMap && typeof autoMap === 'object' && !Array.isArray(autoMap)) {
    const entries = Object.entries(autoMap as Record<string, unknown>);
    if (entries.length > 0) {
      findings.push({
        ruleId: 'TS-HF-001',
        title: 'HuggingFace config.json defines auto_map (executes custom Python when trust_remote_code=True)',
        severity: 'high',
        category: 'remote-code-exec',
        file: filePath,
        location: 'auto_map',
        evidence: entries.map(([k, v]) => `${k} -> ${String(v)}`).join('; '),
        remediation: 'Audit all referenced Python modules before loading with trust_remote_code=True, or use built-in Transformers architectures.',
      });
    }
  }

  if (parsed.custom_pipelines && typeof parsed.custom_pipelines === 'object') {
    findings.push({
      ruleId: 'TS-HF-001',
      title: 'HuggingFace config.json defines custom_pipelines (remote code execution risk)',
      severity: 'high',
      category: 'remote-code-exec',
      file: filePath,
      location: 'custom_pipelines',
      evidence: JSON.stringify(parsed.custom_pipelines).slice(0, 140),
      remediation: 'Inspect custom pipeline Python files before loading.',
    });
  }

  return {
    details: {
      modelType: parsed.model_type ?? null,
      architectures: parsed.architectures ?? null,
      hasAutoMap: Boolean(autoMap),
    },
    findings,
  };
}

/** Audits HuggingFace `tokenizer_config.json` for poisoned chat templates and hidden Unicode tokens. */
export function inspectTokenizerConfig(filePath: string): { details: Record<string, unknown>; findings: Finding[] } {
  const findings: Finding[] = [];
  const raw = fs.readFileSync(filePath, 'utf8');
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(raw) as Record<string, unknown>;
  } catch (err) {
    findings.push({
      ruleId: 'TS-HF-003',
      title: 'Malformed tokenizer_config.json',
      severity: 'medium',
      category: 'tokenizer-config',
      file: filePath,
      evidence: err instanceof Error ? err.message : String(err),
      remediation: 'Fix invalid JSON in tokenizer_config.json.',
    });
    return { details: {}, findings };
  }

  const checkTpl = (tpl: unknown, loc: string) => {
    if (typeof tpl === 'string') {
      findings.push(...analyzeChatTemplate(tpl, filePath, loc));
    } else if (Array.isArray(tpl)) {
      for (const item of tpl) {
        if (item && typeof item === 'object' && 'template' in item && typeof (item as { template: unknown }).template === 'string') {
          const name = 'name' in item ? String((item as { name: unknown }).name) : 'variant';
          findings.push(...analyzeChatTemplate((item as { template: string }).template, filePath, `${loc}.${name}`));
        }
      }
    }
  };

  checkTpl(parsed.chat_template, 'chat_template');
  if (parsed.additional_chat_templates && typeof parsed.additional_chat_templates === 'object') {
    for (const [k, v] of Object.entries(parsed.additional_chat_templates as Record<string, unknown>)) {
      checkTpl(v, `additional_chat_templates.${k}`);
    }
  }

  if (parsed.added_tokens_decoder && typeof parsed.added_tokens_decoder === 'object') {
    for (const [id, tokenObj] of Object.entries(parsed.added_tokens_decoder as Record<string, unknown>)) {
      if (tokenObj && typeof tokenObj === 'object' && 'content' in tokenObj) {
        const content = String((tokenObj as { content: unknown }).content);
        if (scanHiddenUnicode(content).length > 0) {
          findings.push({
            ruleId: 'TS-TPL-002',
            title: 'Hidden Unicode characters in added_tokens_decoder token',
            severity: 'high',
            category: 'unicode-smuggling',
            file: filePath,
            location: `added_tokens_decoder.${id}`,
            evidence: JSON.stringify(content),
            remediation: 'Remove invisible Unicode tokens from tokenizer_config.json.',
          });
        }
      }
    }
  }

  return {
    details: {
      hasChatTemplate: Boolean(parsed.chat_template),
      tokenizerClass: parsed.tokenizer_class ?? null,
    },
    findings,
  };
}

/** Audits Ollama `Modelfile` directives (FROM, SYSTEM, TEMPLATE, ADAPTER) for unsafe paths and prompt overrides. */
export function inspectModelfile(filePath: string): { details: Record<string, unknown>; findings: Finding[] } {
  const findings: Finding[] = [];
  const text = fs.readFileSync(filePath, 'utf8');
  const lines = text.split(/\r?\n/);

  const directives: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const rawLine = lines[i].trim();
    i++;
    if (!rawLine || rawLine.startsWith('#')) continue;

    const match = /^([A-Z]+)\s+([\s\S]*)$/.exec(rawLine);
    if (!match) continue;
    const directive = match[1];
    let arg = match[2];
    directives.push(directive);

    // Handle triple-quoted multi-line blocks """..."""
    if (arg.startsWith('"""')) {
      const rest = arg.slice(3);
      if (rest.includes('"""')) {
        arg = rest.slice(0, rest.indexOf('"""'));
      } else {
        const chunks = [rest];
        while (i < lines.length) {
          const next = lines[i++];
          const endIdx = next.indexOf('"""');
          if (endIdx >= 0) {
            chunks.push(next.slice(0, endIdx));
            break;
          }
          chunks.push(next);
        }
        arg = chunks.join('\n');
      }
    }

    if (directive === 'TEMPLATE') {
      findings.push(...analyzeChatTemplate(arg, filePath, `Modelfile:TEMPLATE@L${i}`));
    } else if (directive === 'SYSTEM') {
      findings.push(...analyzeMetadataText(arg, filePath, `Modelfile:SYSTEM@L${i}`));
      findings.push(...analyzeChatTemplate(arg, filePath, `Modelfile:SYSTEM@L${i}`));
    } else if (directive === 'FROM' || directive === 'ADAPTER') {
      const trimmed = arg.trim();
      if (/^https?:\/\//i.test(trimmed)) {
        findings.push({
          ruleId: 'TS-MF-001',
          title: `Modelfile ${directive} references unpinned HTTP/HTTPS URL`,
          severity: 'medium',
          category: 'supply-chain',
          file: filePath,
          location: `Modelfile:${directive}@L${i}`,
          evidence: trimmed,
          remediation: 'Download and verify local weight checksums before referencing them in Modelfile.',
        });
      }
      if (trimmed.includes('..') || /^\/(?:etc|root|proc|sys)\b/i.test(trimmed)) {
        findings.push({
          ruleId: 'TS-MF-002',
          title: `Suspicious path traversal or system path in Modelfile ${directive}`,
          severity: 'high',
          category: 'path-traversal',
          file: filePath,
          location: `Modelfile:${directive}@L${i}`,
          evidence: trimmed,
          remediation: 'Use relative paths inside the verified model directory.',
        });
      }
    }
  }

  return {
    details: { directives: [...new Set(directives)] },
    findings,
  };
}

/** Inspects custom Python files placed inside a model directory (e.g., modeling_*.py for trust_remote_code). */
export function inspectModelPythonFile(filePath: string): { details: Record<string, unknown>; findings: Finding[] } {
  const findings: Finding[] = [];
  const src = fs.readFileSync(filePath, 'utf8');
  const match = DANGEROUS_PY_PATTERN.exec(src);
  if (match) {
    findings.push({
      ruleId: 'TS-HF-002',
      title: 'Model-directory Python module contains execution or network API calls',
      severity: 'critical',
      category: 'remote-code-exec',
      file: filePath,
      evidence: match[0],
      remediation: 'Do not load this model directory with trust_remote_code=True.',
    });
  }
  return { details: { lineCount: src.split(/\r?\n/).length }, findings };
}
