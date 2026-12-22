export type PrimitiveValue = string | number | boolean | null;
export type DataRow = Record<string, PrimitiveValue>;

export interface DatasetInfo {
  rows: number;
  columns: string[];
  dtypes: Record<string, string>;
  summary: Record<string, Record<string, PrimitiveValue>>;
  preview: DataRow[];
  missing_values: Record<string, { count: number; percentage: number }>;
  duplicate_rows: number;
  numeric_columns: string[];
  categorical_columns: string[];
  memory_usage_mb: number;
}

export interface CleaningReport {
  empty_rows_dropped: number;
  empty_columns_dropped: number;
  duplicate_rows_removed: number;
  non_data_rows_dropped?: number;
  numeric_nans_filled: number;
  categorical_nans_filled: number;
  columns_renamed: Record<string, string>;
  filesize_reduced_mb?: number;
  row_triage?: Record<string, PrimitiveValue>;
}

interface ComparisonValues {
  before: number;
  after: number;
  delta: number;
}

export interface ComparisonReport {
  summary: Record<"rows" | "cols" | "completeness" | "uniqueness", ComparisonValues> &
    Partial<Record<"missing" | "duplicates", ComparisonValues>>;
  columns: Record<string, {
    column_before?: string | null;
    dtype_before: string;
    dtype_after: string;
    metrics: (ComparisonValues & { metric: string })[];
  }>;
  removed_columns?: Record<string, string>;
  added_columns?: Record<string, string>;
}

interface RowExampleCell {
  column: string;
  before: string;
  after?: string;
  rule?: string;
}

export interface RowComparisonExample {
  source_row: number;
  cells: RowExampleCell[];
  changed_cells?: number;
  reason?: string;
}

export type RowComparisonResponse =
  | { status: "unavailable" | "expired" }
  | {
      status: "ready";
      expires_at: number;
      edited_count: number;
      removed_count: number;
      edited: RowComparisonExample[];
      removed: RowComparisonExample[];
    };

export interface AnalysisSummary {
  [col: string]: {
    count?: number;
    mean?: number;
    std?: number;
    min?: number;
    max?: number;
    [statKey: string]: number | string | undefined;
  };
}

export interface StrongCorrelation {
  column_a: string;
  column_b: string;
  r_value: number;
  direction: "positive" | "negative";
  strength: "strong" | "very_strong" | "perfect";
}

export interface OutlierInfo {
  count: number;
  percentage: number;
  lower_bound: number;
  upper_bound: number;
  indices: number[];
  sample_values: number[];
}

export interface CategoricalStats {
  count: number;
  percentage: number;
}

export interface CategoricalDistribution {
  categories: Record<string, CategoricalStats>;
}

export interface ColumnConfidence {
  column: string;
  completeness: number;
  consistency: number;
  validity: number;
  stability: number;
  overall: number;
  grade: string;
  issues: string[];
}

export interface MLReadiness {
  score: number;
  status: "Ready" | "Needs Cleaning" | "Not Ready";
  reasons: string[];
  recommendation: string;
  column_context: string;
}

export interface ConfidenceScores {
  columns: ColumnConfidence[];
  dataset_confidence: number;
  dataset_grade: string;
  high_confidence_count: number;
  low_confidence_count: number;
  critical_issues: string[];
  ml_readiness?: MLReadiness;
}

export interface ClusterPoint {
  id: number;
  x: number;
  y: number;
  cluster: number;
  label?: string | null;
}

export interface ClusterFeatureDiff {
  feature: string;
  cluster_mean: number;
  population_mean: number;
  index_ratio: number;
  direction: "higher" | "lower" | "average";
}

export interface ClusterPersona {
  cluster_id: number;
  name: string;
  size: number;
  share_pct: number;
  distinguishing_features: ClusterFeatureDiff[];
  summary: string;
}

export interface ClusteringResult {
  ran: boolean;
  reason?: string;
  optimal_k: number;
  silhouette_score: number;
  explained_variance_pct: number;
  pc_loadings?: {
    pc1_top_drivers: string[];
    pc2_top_drivers: string[];
  };
  personas: ClusterPersona[];
  points: ClusterPoint[];
}

export interface AnalysisResult {
  metadata: Record<string, PrimitiveValue>;
  summary: AnalysisSummary;
  correlation: Record<string, Record<string, number>>;
  strong_correlations: StrongCorrelation[];
  outliers: Record<string, OutlierInfo>;
  categorical_distribution: Record<string, CategoricalDistribution>;
  column_quality_flags: Record<string, string[]>;
  advanced_stats?: Record<string, { skewness: number; kurtosis: number }>;
  multicollinearity?: Array<{ features: [string, string]; correlation: number; severity: "high" | "medium" }>;
  time_series_analysis?: {
    primary_time_col?: string;
    is_sorted?: boolean;
    drift_detected?: Array<{ column: string; shift_pct: number; mean_p1: number; mean_p2: number }>;
    has_time_series?: boolean;
    time_column?: string;
    analyses?: Record<string, { trend?: { direction?: string; strength?: string } }>;
  };
  confidence_scores?: ConfidenceScores;
  ml_readiness?: MLReadiness;
  unsupervised_learning?: ClusteringResult;
  timing_ms: number;
  insights?: string | InsightResult; // Optional: Can be string or object depending on merge
  snowflake_meta?: {
    query_id?: string;
    total_rows?: number;
    total_bytes?: number;
    truncated?: boolean;
    sampled?: boolean;
    profile?: Record<string, PrimitiveValue>;
  };
}

export interface ChartReport {
  charts_generated: string[];
  charts_failed: Record<string, string>[];
  total_images: number;
  timing_ms: number;
}

export interface ChartItem {
  column?: string;
  columns?: string;
  image: string;
  narrative?: string;
}

export interface Charts {
  correlation_heatmap?: string | { image: string; narrative: string };
  distributions?: ChartItem[];
  bar_charts?: ChartItem[];
  pie_charts?: ChartItem[];
  trend_charts?: ChartItem[];
  boxplots?: ChartItem[];
  scatter_plot?: { columns: string; image: string; narrative: string };
  donut_chart?: { column: string; image: string; narrative: string };
}

export interface InsightResult {
  insights_text: string;
  model_used: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  response_time_ms: number;
  retries_attempted: number;
  success: boolean;
  fallback_reason: string;
}

export interface ApiResponse {
  filename: string;
  info: DatasetInfo;
  cleaning_report: CleaningReport;
  comparison_report?: ComparisonReport;
  analysis: AnalysisResult;
  charts: Charts;
  insights: InsightResult;
}

export interface GenerateReportRequest {
  filename: string;
  analysis: AnalysisResult;
  charts: Charts;
}

// ─── Phase 3: Interactive Cleaning Types ───

export interface QualityIssue {
  id?: string;
  type:
    | "missing_values"
    | "type_mismatch"
    | "outliers"
    | "high_cardinality"
    | "class_imbalance"
    | "partial_duplicates"
    | "masked_nulls"
    | "dirty_numeric"
    | "date_text"
    | "constant_column"
    | "text_whitespace"
    | (string & {});
  column: string;
  count: number;
  severity: "low" | "medium" | "high" | "critical" | "none" | (string & {});
  suggestion: string;
  label?: string;
  action?: CleaningRule["action"];
  rationale?: string;
  confidence_score?: number;
  target_pillar?: "Completeness" | "Validity" | "Consistency" | "Stability" | (string & {});
  impact_estimate?: string;
  before_sample?: (string | number | null)[];
  after_sample?: (string | number | null)[];
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  inferred_type: "numeric" | "datetime" | "string";
  missing_count: number;
  missing_percentage: number;
  distribution?: { label: string; count: number; min: number; max: number }[];
}

export interface SuggestionSummary {
  total: number;
  high_confidence_count: number;
  clean_ready?: boolean;
}

export interface InspectionReport {
  total_rows: number;
  columns: ColumnProfile[];
  issues: QualityIssue[];
  preview: DataRow[];
  suggestion_summary?: SuggestionSummary;
}

export interface CleaningRule {
  action:
    | "drop_rows"
    | "fill_mean"
    | "fill_median"
    | "fill_mode"
    | "fill_value"
    | "fill_group_median"
    | "replace_outliers_median"
    | "cap_outliers"
    | "flag_outliers"
    | "coerce_numeric"
    | "clean_masked_nulls"
    | "drop_column"
    | "clean_text"
    | "fix_mojibake"
    | "standardize_categories"
    | "cast_boolean"
    | "parse_date"
    | "nullify_sentinel"
    | "nullify_out_of_range"
    | "nullify_invalid_regex"
    | "add_missing_indicator"
    | "log1p_transform"
    | "hash_pii"
    | "keep_as_text"
    | "winsorize"
    | "default"
    | "none"
    | (string & {});
  value?: string | number;
}

export interface CleaningRulesMap {
  [columnName: string]: CleaningRule;
}

// Issue Ledger Types
export interface Issue {
  id: string;
  issue_type: string;
  severity: 'critical' | 'high' | 'medium' | 'low';
  column: string | null;
  affected_rows: number;
  affected_pct: number;
  description: string;
  suggested_fix: string;
  fix_code: string;
  status: 'pending' | 'approved' | 'rejected' | 'modified';
  user_note: string;
}

export interface IssueLedgerData {
  issues: Issue[];
  summary: {
    pending: number;
    approved: number;
    rejected: number;
    modified: number;
    total: number;
  };
  locked: boolean;
  locked_at: string | null;
  created_at: string;
}

export interface InspectionResult {
  filename: string;
  quality_report: InspectionReport;
  issue_ledger?: IssueLedgerData;
  preview: DataRow[];
  raw_file_path: string;
  stage: "INSPECTION";
  snowflake_meta?: AnalysisResult["snowflake_meta"];
}

// ─── Snowflake Integration Types ─────────────────────────────────────────────

export interface SnowflakeConnectParams {
  account: string;
  user: string;
  warehouse?: string;
  database?: string;
  schema?: string;
  role?: string;
  auth_type: "key_pair" | "password";
  private_key_pem?: string;
  private_key_passphrase?: string;
  password?: string;
  use_mock?: boolean;
}

export interface SnowflakeConnectResponse {
  session_id: string;
  account: string;
  user: string;
  warehouse?: string | null;
  database?: string | null;
  schema?: string | null;
  role?: string | null;
  max_extract_bytes: number;
  message: string;
}

export interface SnowflakeSelection {
  database: string;
  schema: string;
  table: string;
  columns?: string[];
  date_column?: string;
  start_date?: string;
  end_date?: string;
  sampled?: boolean;
}

export interface SnowflakeProfile {
  name: string;
  account: string;
  warehouse?: string | null;
  database?: string | null;
  schema?: string | null;
  role?: string | null;
}

export interface SnowflakeDatabase {
  name: string;
  comment?: string;
}

export interface SnowflakeSchema {
  name: string;
  database: string;
  comment?: string;
}

export interface SnowflakeObject {
  name: string;
  type: "TABLE" | "VIEW";
  database: string;
  schema: string;
  row_count?: number | null;
  bytes?: number | null;
  comment?: string;
}

export interface SnowflakePreviewResponse {
  columns: string[];
  rows: Record<string, PrimitiveValue>[];
  total_rows_returned: number;
  read_access: boolean;
  query: string;
}

export interface SnowflakeImportResponse {
  task_id: string;
  filename: string;
  status: string;
  message: string;
}

export type ExportFormat = "csv" | "parquet" | "excel" | "xlsx" | "html";

export interface IssueMutationResponse extends IssueLedgerData {
  message?: string;
  issue_id?: string;
  fix_code?: string;
  count?: number;
}

export interface RecentDatasetItem {
  grade?: string;
  score?: number;
  task_id: string;
  filename: string;
  rows?: number;
  columns_count?: number;
  columns?: string[];
  numeric_columns?: string[];
  categorical_columns?: string[];
  created_at: string;
}

export interface GoldenQueryItem {
  id: string;
  task_id: string;
  question: string;
  sql_query: string;
  description: string;
  created_at: string;
}

export interface SnowflakeDeleteResponse {
  task_id: string;
  status: string;
  deleted_files: number;
  message: string;
}

