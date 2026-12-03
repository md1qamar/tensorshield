import fs from 'node:fs';
import path from 'node:path';
import { analyzeChatTemplate } from './analyzers/chatTemplate.js';
import {
  inspectHfConfig,
  inspectModelPythonFile,
  inspectModelfile,
  inspectTokenizerConfig,
} from './analyzers/repoAudit.js';
import { inspectGguf } from './formats/gguf.js';
import { inspectPickleOrPyTorchFile } from './formats/pickle.js';
import { inspectSafetensors } from './formats/safetensors.js';
import {
  ArtifactKind,
  ArtifactSummary,
  FailOnLevel,
  Finding,
  meetsThreshold,
  ScanReport,
  Severity,
} from './types.js';

export const TOOL_VERSION = '0.1.0';

const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'dist-test', '__pycache__', '.venv', 'venv']);
const WEIGHT_PICKLE_EXTS = new Set(['.pt', '.pth', '.bin', '.ckpt', '.pkl', '.pickle', '.npy', '.npz']);

function detectKind(filePath: string): ArtifactKind | null {
  const base = path.basename(filePath).toLowerCase();
  const ext = path.extname(base);

  if (ext === '.gguf') return 'gguf';
  if (ext === '.safetensors') return 'safetensors';
  if (WEIGHT_PICKLE_EXTS.has(ext)) return 'pickle';
  if (ext === '.jinja') return 'jinja-template';
  if (base === 'modelfile' || base.startsWith('modelfile.')) return 'modelfile';
  if (base === 'config.json') return 'hf-config';
  if (base === 'tokenizer_config.json') return 'tokenizer-config';
  if (ext === '.py') return 'python-code';
  return null;
}

function collectModelFiles(targetPath: string): string[] {
  const resolved = path.resolve(targetPath);
  const stat = fs.statSync(resolved);
  if (stat.isFile()) return [resolved];

  const out: string[] = [];
  let hasModelManifest = false;

  const walk = (dir: string) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (SKIP_DIRS.has(entry.name)) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile()) {
        const lower = entry.name.toLowerCase();
        if (lower === 'config.json' || lower === 'tokenizer_config.json' || lower.endsWith('.gguf') || lower.endsWith('.safetensors')) {
          hasModelManifest = true;
        }
        if (detectKind(full)) {
          out.push(full);
        }
      }
    }
  };

  walk(resolved);
  // Only scan .py files when inside a directory that actually contains model artifacts (avoids flagging unrelated app code if scanning mixed folders, unless a .py file was passed directly)
  return hasModelManifest ? out : out.filter((f) => detectKind(f) !== 'python-code');
}

function scanSingleFile(filePath: string, kind: ArtifactKind): { summary: ArtifactSummary; findings: Finding[] } {
  const sizeBytes = fs.statSync(filePath).size;

  try {
    let details: Record<string, unknown> = {};
    let findings: Finding[] = [];
    let resolvedKind: ArtifactKind = kind;

    switch (kind) {
      case 'gguf': {
        const res = inspectGguf(filePath);
        findings = res.findings;
        details = {
          version: res.document?.version ?? null,
          architecture: res.architecture ?? null,
          modelName: res.modelName ?? null,
          tensorCount: res.document ? Number(res.document.tensorCount) : 0,
          metadataCount: res.document ? Number(res.document.metadataKvCount) : 0,
          chatTemplatePresent: res.chatTemplatePresent,
          trailingBytes: res.trailingBytes,
        };
        break;
      }
      case 'safetensors': {
        const res = inspectSafetensors(filePath);
        findings = res.findings;
        details = {
          headerBytes: res.headerBytes,
          tensorCount: res.tensorCount,
          metadataKeys: res.metadataKeys,
          trailingBytes: res.trailingBytes,
        };
        break;
      }
      case 'pickle': {
        const res = inspectPickleOrPyTorchFile(filePath);
        resolvedKind = res.kind;
        details = res.details;
        findings = res.findings;
        break;
      }
      case 'hf-config': {
        const res = inspectHfConfig(filePath);
        details = res.details;
        findings = res.findings;
        break;
      }
      case 'tokenizer-config': {
        const res = inspectTokenizerConfig(filePath);
        details = res.details;
        findings = res.findings;
        break;
      }
      case 'modelfile': {
        const res = inspectModelfile(filePath);
        details = res.details;
        findings = res.findings;
        break;
      }
      case 'jinja-template': {
        const text = fs.readFileSync(filePath, 'utf8');
        findings = analyzeChatTemplate(text, filePath, path.basename(filePath));
        details = { length: text.length };
        break;
      }
      case 'python-code': {
        const res = inspectModelPythonFile(filePath);
        details = res.details;
        findings = res.findings;
        break;
      }
      default:
        break;
    }

    return {
      summary: {
        file: filePath,
        kind: resolvedKind,
        sizeBytes,
        status: findings.length > 0 ? 'flagged' : 'clean',
        details,
        findingCount: findings.length,
      },
      findings,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const finding: Finding = {
      ruleId: 'TS-IO-001',
      title: 'Failed to inspect model artifact cleanly',
      severity: 'high',
      category: 'parse-error',
      file: filePath,
      evidence: message,
      remediation: 'Verify file format and readability before loading.',
    };
    return {
      summary: {
        file: filePath,
        kind,
        sizeBytes,
        status: 'error',
        details: { error: message },
        findingCount: 1,
      },
      findings: [finding],
    };
  }
}

/**
 * Scans a model file or directory of model artifacts and returns a structured security report.
 */
export function scanTarget(targetPath: string, options: { failOn?: FailOnLevel } = {}): ScanReport {
  const failOn: FailOnLevel = options.failOn ?? 'high';
  const resolvedTarget = path.resolve(targetPath);
  const files = collectModelFiles(resolvedTarget);

  const artifacts: ArtifactSummary[] = [];
  const findings: Finding[] = [];

  // Check if directory ships unsafe pickle alongside safetensors or without safetensors
  const hasSafetensors = files.some((f) => f.toLowerCase().endsWith('.safetensors'));

  for (const file of files) {
    const kind = detectKind(file);
    if (!kind) continue;
    const res = scanSingleFile(file, kind);
    artifacts.push(res.summary);
    findings.push(...res.findings);

    if ((res.summary.kind === 'pickle' || res.summary.kind === 'pytorch-zip') && res.findings.length === 0 && !hasSafetensors) {
      const legacyFinding: Finding = {
        ruleId: 'TS-HF-004',
        title: 'Pickle-based PyTorch checkpoint used without Safetensors alternative',
        severity: 'low',
        category: 'supply-chain',
        file,
        remediation: 'Prefer converting weights to .safetensors or .gguf to eliminate pickle deserialization risk.',
      };
      findings.push(legacyFinding);
      res.summary.findingCount += 1;
      res.summary.status = 'flagged';
    }
  }

  const bySeverity: Record<Severity, number> = {
    critical: 0,
    high: 0,
    medium: 0,
    low: 0,
    info: 0,
  };

  for (const f of findings) {
    bySeverity[f.severity] += 1;
  }

  const passed = !findings.some((f) => meetsThreshold(f.severity, failOn));

  return {
    tool: 'tensorshield',
    version: TOOL_VERSION,
    scannedAt: new Date().toISOString(),
    target: resolvedTarget,
    failOn,
    passed,
    summary: {
      totalFiles: artifacts.length,
      flaggedFiles: artifacts.filter((a) => a.status === 'flagged').length,
      errorFiles: artifacts.filter((a) => a.status === 'error').length,
      totalFindings: findings.length,
      bySeverity,
    },
    artifacts,
    findings,
  };
}
