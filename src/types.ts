export type Severity = 'critical' | 'high' | 'medium' | 'low' | 'info';

export type FailOnLevel = Severity | 'none';

export type ArtifactKind =
  | 'gguf'
  | 'safetensors'
  | 'pickle'
  | 'pytorch-zip'
  | 'numpy'
  | 'tokenizer-config'
  | 'hf-config'
  | 'modelfile'
  | 'jinja-template'
  | 'python-code';

export interface Finding {
  ruleId: string;
  title: string;
  severity: Severity;
  category: string;
  file: string;
  location?: string;
  evidence?: string;
  remediation: string;
}

export interface ArtifactSummary {
  file: string;
  kind: ArtifactKind;
  sizeBytes: number;
  status: 'clean' | 'flagged' | 'error';
  details: Record<string, unknown>;
  findingCount: number;
}

export interface ScanSummary {
  totalFiles: number;
  flaggedFiles: number;
  errorFiles: number;
  totalFindings: number;
  bySeverity: Record<Severity, number>;
}

export interface ScanReport {
  tool: 'tensorshield';
  version: string;
  scannedAt: string;
  target: string;
  failOn: FailOnLevel;
  passed: boolean;
  summary: ScanSummary;
  artifacts: ArtifactSummary[];
  findings: Finding[];
}

export const SEVERITY_ORDER: Record<Severity, number> = {
  critical: 4,
  high: 3,
  medium: 2,
  low: 1,
  info: 0,
};

/** Returns true if a severity meets or exceeds the configured threshold. */
export function meetsThreshold(severity: Severity, threshold: FailOnLevel): boolean {
  if (threshold === 'none') return false;
  return SEVERITY_ORDER[severity] >= SEVERITY_ORDER[threshold];
}
