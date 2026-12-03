import path from 'node:path';
import { Finding, ScanReport, Severity } from './types.js';

export type OutputFormat = 'pretty' | 'json' | 'sarif' | 'md';

function relDisplay(file: string, target: string): string {
  const baseDir = target.endsWith(path.sep) ? target : path.dirname(target);
  const rel = path.relative(baseDir, file);
  return rel && !rel.startsWith('..') ? rel.replace(/\\/g, '/') : path.basename(file);
}

function sevBadge(sev: Severity): string {
  return sev.toUpperCase().padEnd(8);
}

function toSarifLevel(sev: Severity): 'error' | 'warning' | 'note' {
  if (sev === 'critical' || sev === 'high') return 'error';
  if (sev === 'medium') return 'warning';
  return 'note';
}

/** Formats a ScanReport in pretty terminal text, JSON, Markdown, or SARIF 2.1.0. */
export function formatReport(report: ScanReport, format: OutputFormat): string {
  switch (format) {
    case 'json':
      return JSON.stringify(report, null, 2);
    case 'sarif':
      return JSON.stringify(buildSarifReport(report), null, 2);
    case 'md':
      return formatMarkdown(report);
    case 'pretty':
    default:
      return formatPretty(report);
  }
}

function formatPretty(report: ScanReport): string {
  const lines: string[] = [];
  const verdict = report.passed ? 'PASS' : 'FAIL';
  lines.push(`TensorShield v${report.version} | ${verdict} (fail-on: ${report.failOn})`);
  lines.push(`Target: ${report.target}`);
  lines.push(
    `Scanned: ${report.summary.totalFiles} artifact(s) | Flagged: ${report.summary.flaggedFiles} | Findings: ${report.summary.totalFindings} ` +
      `(critical=${report.summary.bySeverity.critical}, high=${report.summary.bySeverity.high}, medium=${report.summary.bySeverity.medium}, low=${report.summary.bySeverity.low})`,
  );
  lines.push('');

  if (report.artifacts.length > 0) {
    lines.push('Artifacts:');
    for (const art of report.artifacts) {
      const name = relDisplay(art.file, report.target);
      const status = art.status === 'clean' ? '[CLEAN]' : art.status === 'error' ? '[ERROR]' : `[FLAGGED:${art.findingCount}]`;
      lines.push(`  ${status.padEnd(13)} ${name} (${art.kind}, ${art.sizeBytes} bytes)`);
    }
    lines.push('');
  }

  if (report.findings.length === 0) {
    lines.push('No security or integrity hazards detected.');
    return lines.join('\n');
  }

  lines.push('Findings:');
  for (const f of report.findings) {
    const loc = f.location ? ` (${f.location})` : '';
    const fileLabel = relDisplay(f.file, report.target);
    lines.push(`  [${sevBadge(f.severity)}] ${f.ruleId} ${f.title}`);
    lines.push(`             at ${fileLabel}${loc}`);
    if (f.evidence) lines.push(`             evidence: ${f.evidence}`);
    lines.push(`             fix: ${f.remediation}`);
  }

  return lines.join('\n');
}

function formatMarkdown(report: ScanReport): string {
  const lines: string[] = [];
  lines.push(`# TensorShield Scan Report (${report.passed ? 'PASS' : 'FAIL'})`);
  lines.push('');
  lines.push(`- **Target:** \`${report.target}\``);
  lines.push(`- **Artifacts scanned:** ${report.summary.totalFiles}`);
  lines.push(`- **Findings:** ${report.summary.totalFindings} (critical: ${report.summary.bySeverity.critical}, high: ${report.summary.bySeverity.high}, medium: ${report.summary.bySeverity.medium}, low: ${report.summary.bySeverity.low})`);
  lines.push('');

  if (report.findings.length > 0) {
    lines.push('| Severity | Rule | File | Location | Finding |');
    lines.push('| --- | --- | --- | --- | --- |');
    for (const f of report.findings) {
      lines.push(
        `| ${f.severity.toUpperCase()} | \`${f.ruleId}\` | \`${relDisplay(f.file, report.target)}\` | \`${f.location ?? '-'}\` | ${f.title} |`,
      );
    }
  } else {
    lines.push('All inspected model artifacts passed with zero findings.');
  }

  return lines.join('\n');
}

/** Builds a SARIF 2.1.0 object suitable for GitHub Code Scanning uploads. */
export function buildSarifReport(report: ScanReport): Record<string, unknown> {
  const rulesMap = new Map<string, Finding>();
  for (const f of report.findings) {
    if (!rulesMap.has(f.ruleId)) rulesMap.set(f.ruleId, f);
  }

  return {
    $schema: 'https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json',
    version: '2.1.0',
    runs: [
      {
        tool: {
          driver: {
            name: 'tensorshield',
            version: report.version,
            informationUri: 'https://github.com/md1qamar/tensorshield',
            rules: [...rulesMap.values()].map((f) => ({
              id: f.ruleId,
              name: f.category,
              shortDescription: { text: f.title },
              help: { text: f.remediation },
            })),
          },
        },
        results: report.findings.map((f) => ({
          ruleId: f.ruleId,
          level: toSarifLevel(f.severity),
          message: {
            text: f.evidence ? `${f.title} — ${f.evidence}` : f.title,
          },
          locations: [
            {
              physicalLocation: {
                artifactLocation: {
                  uri: relDisplay(f.file, report.target),
                },
              },
              logicalLocations: f.location ? [{ fullyQualifiedName: f.location }] : undefined,
            },
          ],
        })),
      },
    ],
  };
}
