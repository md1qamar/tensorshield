#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { SafeTemplatePreset } from './analyzers/chatTemplate.js';
import { runOfflineDemo } from './demo.js';
import { inspectGguf } from './formats/gguf.js';
import { sanitizeGguf } from './formats/ggufSanitize.js';
import { inspectPickleOrPyTorchFile, disassemblePickle } from './formats/pickle.js';
import { inspectSafetensors } from './formats/safetensors.js';
import { formatReport, OutputFormat } from './reporters.js';
import { scanTarget, TOOL_VERSION } from './scanner.js';
import { FailOnLevel } from './types.js';

const USAGE = `TensorShield v${TOOL_VERSION} — Zero-LLM local LLM model-file security auditor & GGUF rebuilder

Usage:
  tensorshield scan <file-or-dir> [options]
  tensorshield inspect <model-file> [--format pretty|json]
  tensorshield sanitize <input.gguf> --out <clean.gguf> [options]
  tensorshield demo

Scan Options:
  --format <pretty|json|sarif|md>     Output format (default: pretty)
  --fail-on <critical|high|medium|low|none>
                                      Exit 1 if any finding >= level (default: high)
  --out <path>                        Write formatted report to file

Sanitize Options:
  --out <path>                        Required output path for clean .gguf
  --template <keep-if-safe|strip|chatml|llama3|gemma|minimal>
                                      Chat template policy (default: keep-if-safe)
  --strict-metadata                   Drop non-standard custom GGUF metadata keys
  --no-hash-verify                    Skip per-tensor SHA-256 equality check

Exit Codes:
  0  Passed (or demo/sanitize succeeded cleanly)
  1  Security/integrity policy gate failed
  2  CLI usage or file I/O error
`;

function takeFlag(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx < 0 || idx + 1 >= args.length) return undefined;
  return args[idx + 1];
}

function handleInspect(target: string, format: string): number {
  const resolved = path.resolve(target);
  if (!fs.existsSync(resolved)) {
    console.error(`File not found: ${resolved}`);
    return 2;
  }

  const lower = resolved.toLowerCase();
  let result: unknown;

  if (lower.endsWith('.gguf')) {
    const info = inspectGguf(resolved);
    result = {
      format: 'gguf',
      version: info.document?.version ?? null,
      architecture: info.architecture ?? null,
      modelName: info.modelName ?? null,
      alignment: info.document?.alignment ?? null,
      tensorDataOffset: info.document?.tensorDataOffset ?? null,
      metadataCount: info.document?.metadata.length ?? 0,
      tensorCount: info.document?.tensors.length ?? 0,
      trailingBytes: info.trailingBytes,
      metadataKeys: info.document?.metadata.map((m) => m.key) ?? [],
      tensors: info.document?.tensors.map((t) => ({
        name: t.name,
        dimensions: t.dimensions.map((d) => Number(d)),
        ggmlType: t.ggmlType,
        offset: Number(t.offset),
        byteSize: t.computedByteSize ? Number(t.computedByteSize) : null,
      })),
      findings: info.findings,
    };
  } else if (lower.endsWith('.safetensors')) {
    result = { format: 'safetensors', ...inspectSafetensors(resolved) };
  } else if (lower.endsWith('.pkl') || lower.endsWith('.pickle')) {
    const buf = fs.readFileSync(resolved);
    result = { format: 'pickle', ...disassemblePickle(buf) };
  } else {
    result = inspectPickleOrPyTorchFile(resolved);
  }

  if (format === 'json') {
    console.log(JSON.stringify(result, null, 2));
  } else {
    console.log(JSON.stringify(result, null, 2));
  }
  return 0;
}

export function runCli(argv: string[]): number {
  const cmd = argv[0];
  if (!cmd || cmd === '--help' || cmd === '-h' || cmd === 'help') {
    console.log(USAGE);
    return 0;
  }

  if (cmd === '--version' || cmd === '-v') {
    console.log(TOOL_VERSION);
    return 0;
  }

  if (cmd === 'demo') {
    const res = runOfflineDemo();
    console.log(res.text);
    return res.passedAfterSanitize ? 0 : 1;
  }

  const args = argv.slice(1);
  const positional = args.find((a, idx) => !a.startsWith('-') && (idx === 0 || !['--format', '--fail-on', '--out', '--template'].includes(args[idx - 1])));

  if (cmd === 'inspect') {
    if (!positional) {
      console.error('Error: `inspect` requires a <model-file> argument.');
      return 2;
    }
    const format = takeFlag(args, '--format') ?? 'json';
    return handleInspect(positional, format);
  }

  if (cmd === 'scan') {
    if (!positional) {
      console.error('Error: `scan` requires a <file-or-dir> argument.');
      return 2;
    }
    if (!fs.existsSync(positional)) {
      console.error(`Error: Target does not exist: ${positional}`);
      return 2;
    }
    const format = (takeFlag(args, '--format') ?? 'pretty') as OutputFormat;
    const failOn = (takeFlag(args, '--fail-on') ?? 'high') as FailOnLevel;
    const outPath = takeFlag(args, '--out');

    const report = scanTarget(positional, { failOn });
    const formatted = formatReport(report, format);

    if (outPath) {
      fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
      fs.writeFileSync(outPath, formatted + '\n', 'utf8');
    }
    console.log(formatted);
    return report.passed ? 0 : 1;
  }

  if (cmd === 'sanitize') {
    const outPath = takeFlag(args, '--out');
    if (!positional || !outPath) {
      console.error('Error: `sanitize` requires <input.gguf> and --out <clean.gguf>.');
      return 2;
    }
    if (!fs.existsSync(positional)) {
      console.error(`Error: Input file not found: ${positional}`);
      return 2;
    }

    const templateMode = (takeFlag(args, '--template') ?? 'keep-if-safe') as 'keep-if-safe' | 'strip' | SafeTemplatePreset;
    const strictMetadata = args.includes('--strict-metadata');
    const verifyHashes = !args.includes('--no-hash-verify');

    const res = sanitizeGguf({
      inputPath: positional,
      outputPath: outPath,
      templateMode,
      strictMetadata,
      verifyHashes,
    });

    console.log(JSON.stringify(res, null, 2));
    return res.hashesVerified && res.cleanAfterSanitize ? 0 : 1;
  }

  console.error(`Unknown command: ${cmd}\n`);
  console.error(USAGE);
  return 2;
}

if (process.argv[1]) {
  try {
    const entryHref = pathToFileURL(fs.realpathSync(process.argv[1])).href;
    if (entryHref === import.meta.url) {
      process.exitCode = runCli(process.argv.slice(2));
    }
  } catch {
    // Imported or invoked dynamically without a resolvable script path.
  }
}
