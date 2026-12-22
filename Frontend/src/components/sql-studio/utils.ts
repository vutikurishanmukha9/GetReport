import type { DataRow, DatasetInfo, PrimitiveValue } from "@/types/api";
import type { QueryRecipe, RecipeCategory, SchemaTypeFilter, SqlSchemaColumn } from "./types";

export function isFiniteNumber(value: PrimitiveValue): value is number {
  return (
    value !== null &&
    value !== undefined &&
    value.constructor === Number &&
    Number.isFinite(value)
  );
}

export function classifySqlColumnType(colType: string): SchemaTypeFilter {
  const upper = (colType || "").trim().toUpperCase();
  if (/^(?:U?(?:TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT)|U?INT(?:1|2|4|8|16|32|64|128)?|FLOAT(?:4|8|32|64)?|DOUBLE(?: PRECISION)?|REAL|(?:DECIMAL|NUMERIC)(?:\([^)]*\))?)$/.test(upper)) {
    return "numeric";
  }
  if (/^(?:VARCHAR|TEXT|STRING|UTF8|CHAR(?:ACTER)?(?: VARYING)?)(?:\(\d+\))?$/.test(upper)) {
    return "text";
  }
  if (isCalendarType(upper) || /^(?:TIME(?:_NS|TZ)?(?: WITH(?:OUT)? TIME ZONE)?|DURATION(?:\([^)]*\))?|INTERVAL)$/.test(upper)) {
    return "temporal";
  }
  return "all";
}

export function quoteSqlIdentifier(identifier: string): string {
  return `"${identifier.replace(/"/g, '""')}"`;
}

export function formatSqlLiteral(rawSample: string, colType: string): string {
  const category = classifySqlColumnType(colType);
  if (category === "numeric") {
    const parsed = Number(rawSample);
    if (rawSample.trim() !== "" && Number.isFinite(parsed)) {
      return rawSample.trim();
    }
  }
  return `'${rawSample.replace(/'/g, "''")}'`;
}

export function formatSqlStatement(rawSql: string): string {
  const trimmed = rawSql.trim();
  if (!trimmed) return "";

  // Temporarily shield single-quoted strings so whitespace/keywords inside literals stay intact
  const stringTokens: string[] = [];
  const shielded = trimmed.replace(/'(?:''|[^'])*'/g, (match) => {
    const token = `__SQL_STR_${stringTokens.length}__`;
    stringTokens.push(match);
    return token;
  });

  const normalized = shielded.replace(/\s+/g, " ");
  const majorClauses = [
    "FROM",
    "INNER JOIN",
    "LEFT JOIN",
    "RIGHT JOIN",
    "FULL JOIN",
    "CROSS JOIN",
    "JOIN",
    "WHERE",
    "GROUP BY",
    "HAVING",
    "ORDER BY",
    "LIMIT",
    "OFFSET",
    "UNION ALL",
    "UNION",
  ];

  let out = normalized;
  for (const clause of majorClauses) {
    const pattern = new RegExp(`\\s+(${clause})\\b`, "gi");
    out = out.replace(pattern, `\n${clause}`);
  }
  out = out.replace(/\s+\b(AND|OR)\b/gi, "\n  $1");

  return out.replace(/__SQL_STR_(\d+)__/g, (_m, idxText: string) => {
    const idx = Number(idxText);
    return stringTokens[idx] ?? "";
  });
}

export function extractSqlTemplateParams(sql: string): string[] {
  const seen = new Set<string>();
  const matches = sql.matchAll(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g);
  for (const m of matches) {
    if (m[1]) seen.add(m[1]);
  }
  return Array.from(seen);
}

export function coerceParamValue(raw: string): PrimitiveValue {
  const trimmed = raw.trim();
  if (trimmed === "") return "";
  if (trimmed.toLowerCase() === "null") return null;
  if (trimmed.toLowerCase() === "true") return true;
  if (trimmed.toLowerCase() === "false") return false;
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    const num = Number(trimmed);
    if (Number.isFinite(num)) return num;
  }
  return raw;
}

export function sanitizeCsvCell(val: PrimitiveValue): string {
  if (val === null || val === undefined) return '""';
  let str = String(val);
  if (/^[=+\-@\t\r]/.test(str)) {
    str = "'" + str;
  }
  return `"${str.replace(/"/g, '""')}"`;
}

export function formatResultAsMarkdown(columns: string[], records: DataRow[], maxRows: number = 100): string {
  if (columns.length === 0) return "";
  const escapeMd = (v: PrimitiveValue) =>
    v === null || v === undefined ? "_null_" : String(v).replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const header = `| ${columns.map(escapeMd).join(" | ")} |`;
  const divider = `| ${columns.map(() => "---").join(" | ")} |`;
  const rows = records.slice(0, maxRows).map((r) => `| ${columns.map((c) => escapeMd(r[c])).join(" | ")} |`);
  return [header, divider, ...rows].join("\n");
}

export function getSqlErrorHint(errorMessage: string): string {
  const lower = errorMessage.toLowerCase();
  if (lower.includes("security violation") || lower.includes("not permitted")) {
    return "Only single read-only analytical statements (SELECT, WITH, DESCRIBE, EXPLAIN, SHOW) are permitted against the registered view.";
  }
  if (lower.includes("missing parameter")) {
    return "Fill in all detected {{ variable }} parameter values above the editor before executing.";
  }
  if (lower.includes("referenced column") || lower.includes("not found") || lower.includes("binder error")) {
    return 'Click any column name in the left Schema Inspector to insert exact double-quoted identifiers (e.g. "column_name").';
  }
  return "Verify DuckDB syntax, ensure double quotes around column names with spaces, or run DESCRIBE dataset; to inspect schema.";
}

const ID_TOKEN_SET = new Set([
  "id",
  "uuid",
  "guid",
  "pk",
  "fk",
  "key",
  "index",
  "idx",
  "ssn",
  "pan",
  "token",
  "hash",
  "email",
  "phone",
  "mobile",
  "tel",
  "zip",
  "zipcode",
  "postal",
  "pincode",
]);

const METRIC_PRIORITY_TOKENS = [
  "revenue",
  "sales",
  "amount",
  "total",
  "profit",
  "income",
  "spend",
  "cost",
  "price",
  "salary",
  "value",
  "score",
  "rating",
  "quantity",
  "qty",
  "count",
  "margin",
  "rate",
  "duration",
  "age",
];

const FREE_TEXT_HINTS = [
  "description",
  "desc",
  "comment",
  "comments",
  "note",
  "notes",
  "memo",
  "message",
  "feedback",
  "address",
  "street",
  "url",
  "link",
  "website",
  "bio",
  "body",
  "text",
  "summary",
  "review",
  "title",
  "name",
  "fullname",
  "username",
];

const NON_MEASURE_NUMERIC_TOKENS = new Set([
  "year",
  "month",
  "day",
  "quarter",
  "week",
  "hour",
  "minute",
  "second",
  "code",
  "pin",
  "pincode",
  "zip",
  "zipcode",
  "postal",
  "lat",
  "lon",
  "lng",
  "latitude",
  "longitude",
  "coord",
  "flag",
  "binary",
  "rank",
  "index",
  "idx",
  "version",
  "ver",
  "port",
  "ext",
]);

const ADDITIVE_MEASURE_TOKENS = new Set([
  "revenue",
  "sales",
  "amount",
  "amt",
  "total",
  "subtotal",
  "profit",
  "income",
  "earnings",
  "spend",
  "spending",
  "cost",
  "expense",
  "expenses",
  "budget",
  "fee",
  "fees",
  "tax",
  "discount",
  "salary",
  "payroll",
  "payment",
  "payments",
  "quantity",
  "qty",
  "units",
  "volume",
  "count",
  "orders",
  "transactions",
  "visits",
  "sessions",
  "clicks",
  "impressions",
  "conversions",
  "hours",
  "minutes",
  "distance",
  "bytes",
  "size",
  "balance",
  "value",
]);

const NON_ADDITIVE_MEASURE_TOKENS = new Set([
  "rate",
  "pct",
  "percent",
  "percentage",
  "ratio",
  "margin",
  "score",
  "rating",
  "stars",
  "age",
  "price",
  "unit",
  "avg",
  "mean",
  "median",
  "temp",
  "temperature",
  "humidity",
  "pressure",
  "speed",
  "velocity",
  "height",
  "weight",
  "bmi",
  "gpa",
  "probability",
  "prob",
  "confidence",
  "share",
  "yield",
  "duration",
  "latency",
  "ms",
  "seconds",
  "churn",
]);

const DATE_NAME_HINTS = ["date", "time", "timestamp", "created", "updated", "modified", "ordered", "shipped", "month", "year", "day", "period", "dob"];
const ISO_DATE_SAMPLE_RE = /^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?/;

function tokenizeColumnName(name: string): string[] {
  return name
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

export function isSqlIdentifierColumn(name: string): boolean {
  const lower = name.toLowerCase().trim();
  if (lower === "row_id" || lower === "record_id" || lower === "user_id" || lower === "__row_id__") {
    return true;
  }
  const tokens = tokenizeColumnName(name);
  if (tokens.some((t) => ID_TOKEN_SET.has(t))) return true;
  return lower.endsWith("_id") || lower.endsWith("_uuid") || lower.endsWith("_guid") || lower.endsWith("_key");
}

function isNonMeasureNumericColumn(name: string): boolean {
  const tokens = tokenizeColumnName(name);
  return tokens.some((t) => NON_MEASURE_NUMERIC_TOKENS.has(t));
}

export function isAdditiveMeasureColumn(name: string): boolean {
  const tokens = tokenizeColumnName(name);
  // Explicit non-additive wins (e.g., "discount_rate", "unit_price", "profit_margin", "order_pct")
  if (tokens.some((t) => NON_ADDITIVE_MEASURE_TOKENS.has(t))) return false;
  return tokens.some((t) => ADDITIVE_MEASURE_TOKENS.has(t));
}

function isFreeTextColumn(name: string): boolean {
  const tokens = tokenizeColumnName(name);
  return tokens.some((t) => FREE_TEXT_HINTS.includes(t));
}

function isGoodCategoryByData(col: SqlSchemaColumn, info?: DatasetInfo): boolean {
  const nameLower = col.name.toLowerCase();
  // Prefer rejecting columns explicitly containing long text or all-unique previews
  const previewRows = info?.preview ?? [];
  if (previewRows.length >= 4) {
    const vals = previewRows
      .map((r) => r[col.name])
      .filter((v) => v !== null && v !== undefined && String(v).trim() !== "")
      .map((v) => String(v).trim());
    if (vals.length >= 4) {
      const avgLen = vals.reduce((acc, s) => acc + s.length, 0) / vals.length;
      if (avgLen > 38) return false;
      const uniqueCount = new Set(vals).size;
      // If every single value across >= 6 preview rows is distinct, treat as high-cardinality (e.g. names/codes)
      if (vals.length >= 6 && uniqueCount === vals.length && !["region", "dept", "department", "category", "segment", "status", "country", "state", "city", "product"].some((h) => nameLower.includes(h))) {
        return false;
      }
    }
  }
  const samples = col.sample_values ?? [];
  if (samples.length > 0) {
    const avgSampleLen = samples.reduce((acc, s) => acc + String(s).trim().length, 0) / samples.length;
    if (avgSampleLen > 38) return false;
  }
  return true;
}

function isBinaryNumericColumn(col: SqlSchemaColumn, info?: DatasetInfo): boolean {
  const previewRows = info?.preview ?? [];
  if (previewRows.length >= 5) {
    const nums = previewRows
      .map((r) => r[col.name])
      .filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)))
      .map((v) => Number(v));
    if (nums.length >= 5 && new Set(nums).size <= 2 && nums.every((n) => n === 0 || n === 1)) {
      return true;
    }
  }
  return false;
}

function metricPriorityScore(name: string): number {
  const tokens = tokenizeColumnName(name);
  for (let i = 0; i < METRIC_PRIORITY_TOKENS.length; i += 1) {
    if (tokens.includes(METRIC_PRIORITY_TOKENS[i])) return i;
  }
  return METRIC_PRIORITY_TOKENS.length;
}

function isTemporalColumn(col: SqlSchemaColumn): boolean {
  if (isCalendarType(col.type)) return true;
  if (classifySqlColumnType(col.type) !== "text") return false;
  const tokens = tokenizeColumnName(col.name);
  const nameLooksTemporal = tokens.some((t) => DATE_NAME_HINTS.includes(t));
  const samples = col.sample_values ?? [];
  const isoHits = samples.filter((s) => ISO_DATE_SAMPLE_RE.test(String(s).trim())).length;
  return nameLooksTemporal && samples.length > 0 && isoHits >= Math.ceil(samples.length / 2);
}

function isCalendarType(type: string): boolean {
  return /^(?:DATE|DATETIME(?:\([^)]*\))?|TIMESTAMP(?:_S|_MS|_NS|_US|TZ)?(?: WITH(?:OUT)? TIME ZONE)?)$/i.test(type.trim());
}

function safeAlias(name: string): string {
  const clean = name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return clean || "metric";
}

function temporalExpr(col: SqlSchemaColumn): string {
  const quoted = quoteSqlIdentifier(col.name);
  return isCalendarType(col.type) ? quoted : `TRY_CAST(${quoted} AS TIMESTAMP)`;
}

function measureExpr(col: SqlSchemaColumn, qualifier = ""): string {
  const reference = `${qualifier}${quoteSqlIdentifier(col.name)}`;
  return /^(?:FLOAT|DOUBLE|REAL)/i.test(col.type.trim())
    ? `CASE WHEN ISFINITE(${reference}) THEN ${reference} END`
    : reference;
}

function uniqueAlias(base: string, used: Set<string>): string {
  let alias = base;
  let suffix = 1;
  while (used.has(alias.toLowerCase())) alias = `${base}_${suffix++}`;
  used.add(alias.toLowerCase());
  return alias;
}

export const RECIPE_CATEGORY_LABELS: ReadonlyArray<{ id: "all" | RecipeCategory; label: string }> = [
  { id: "all", label: "All" },
  { id: "explore", label: "Explore" },
  { id: "quality", label: "Quality" },
  { id: "aggregate", label: "Aggregate" },
  { id: "trend", label: "Trend" },
  { id: "stats", label: "Stats" },
  { id: "window", label: "Window" },
  { id: "template", label: "Params" },
];

export function buildSqlRecipes(
  schemaColumnsList: SqlSchemaColumn[],
  tableName: string,
  info?: DatasetInfo,
): QueryRecipe[] {
  const tableRef = quoteSqlIdentifier(tableName.trim() ? tableName : "dataset");

  const effectiveCols: SqlSchemaColumn[] =
    schemaColumnsList.length > 0
      ? schemaColumnsList
      : (info?.columns ?? []).map((name) => ({
          name,
          type: info?.dtypes?.[name] || (info?.numeric_columns?.includes(name) ? "DOUBLE" : "VARCHAR"),
          nullable: true,
          sample_values: [],
        }));

  const idCols = effectiveCols.filter((c) => isSqlIdentifierColumn(c.name));
  const dateCols = effectiveCols.filter((c) => isTemporalColumn(c));
  const columnNames = new Set(effectiveCols.map((c) => c.name));
  const dateColNames = new Set(dateCols.map((c) => c.name));

  // Only keep real quantitative measures (exclude IDs, calendar parts, zip/coords, and 0/1 flags)
  const measureCols = effectiveCols
    .filter(
      (c) =>
        classifySqlColumnType(c.type) === "numeric" &&
        !isSqlIdentifierColumn(c.name) &&
        !isNonMeasureNumericColumn(c.name) &&
        !isBinaryNumericColumn(c, info),
    )
    .sort((a, b) => {
      // Prioritize additive business metrics over non-additive metrics, then by keyword rank
      const addA = isAdditiveMeasureColumn(a.name) ? 0 : 1;
      const addB = isAdditiveMeasureColumn(b.name) ? 0 : 1;
      if (addA !== addB) return addA - addB;
      return metricPriorityScore(a.name) - metricPriorityScore(b.name);
    });

  // Only keep genuine categorical dimensions (no IDs, no dates, no free-text/names/high-card previews)
  const catCols = effectiveCols.filter(
    (c) =>
      (classifySqlColumnType(c.type) === "text" || c.type.toUpperCase().includes("BOOL")) &&
      !dateColNames.has(c.name) &&
      !isSqlIdentifierColumn(c.name) &&
      !isFreeTextColumn(c.name) &&
      isGoodCategoryByData(c, info),
  );

  const firstCat = catCols[0];
  const secondCat = catCols.length > 1 ? catCols[1] : undefined;
  const firstMeasure = measureCols[0];
  const secondMeasure = measureCols.length > 1 ? measureCols[1] : undefined;
  const firstMeasureAdditive = firstMeasure ? isAdditiveMeasureColumn(firstMeasure.name) : false;
  const firstDate = dateCols[0];
  const firstId = idCols.find((column) => /^(?:id|uuid|guid|row_id|record_id|__row_id__)$/i.test(column.name));

  const hasMissingMeta = Boolean(info?.missing_values && Object.keys(info.missing_values).length > 0);
  const missingEntries = Object.entries(info?.missing_values ?? {})
    .filter(([name, meta]) => columnNames.has(name) && meta && (meta.count > 0 || meta.percentage > 0))
    .sort((a, b) => b[1].percentage - a[1].percentage);
  const worstNullCol = missingEntries[0]?.[0];

  const list: QueryRecipe[] = [
    {
      id: "preview",
      label: "Preview 25 Rows",
      category: "explore",
      sql: `SELECT *\nFROM ${tableRef}\nLIMIT 25;`,
      description: "Browse the first 25 records in the cleaned dataset",
    },
    {
      id: "count",
      label: "Row Count",
      category: "explore",
      sql: `SELECT COUNT(*) AS total_rows\nFROM ${tableRef};`,
      description: "Count all records in the cleaned dataset",
    },
    {
      id: "describe",
      label: "Describe Columns",
      category: "explore",
      sql: `DESCRIBE ${tableRef};`,
      description: "Physical column types, nullability, and defaults",
    },
  ];

  // Dynamic distinct cardinality across up to 6 meaningful columns
  if (effectiveCols.length >= 2) {
    const chosen = Array.from(
      new Map(
        [...catCols.slice(0, 2), ...measureCols.slice(0, 2), ...dateCols.slice(0, 1), ...idCols.slice(0, 1)].map(
          (c) => [c.name, c],
        ),
      ).values(),
    ).slice(0, 6);
    if (chosen.length >= 2) {
      const aliases = new Set(["total_rows"]);
      const selectLines = chosen.map((c) =>
        `  COUNT(DISTINCT ${quoteSqlIdentifier(c.name)}) AS ${uniqueAlias(`${safeAlias(c.name)}_distinct`, aliases)}`,
      );
      list.push({
        id: "cardinality",
        label: "Distinct Counts",
        category: "explore",
        sql: `SELECT\n  COUNT(*) AS total_rows,\n${selectLines.join(",\n")}\nFROM ${tableRef};`,
        description: `Cardinality summary across ${chosen.length} key columns`,
      });
    }
  }

  // Quality & Audit: ONLY emit checks that are actually relevant (no spam on clean datasets!)
  if (missingEntries.length > 0) {
    const auditTargets = missingEntries.slice(0, 5).map(([name]) => name);
    const unionParts = auditTargets.map((name) => {
      const q = quoteSqlIdentifier(name);
      const literalName = `'${name.replace(/'/g, "''")}'`;
      return `  SELECT ${literalName} AS column_name,\n    COUNT(*) - COUNT(${q}) AS null_count,\n    ROUND((COUNT(*) - COUNT(${q})) * 100.0 / NULLIF(COUNT(*), 0), 2) AS null_pct\n  FROM ${tableRef}`;
    });
    list.push({
      id: "null_audit",
      label: `Null Audit (${auditTargets.length})`,
      category: "quality",
      sql: `${unionParts.join("\n  UNION ALL\n")}\nORDER BY null_count DESC;`,
      description: `Missingness breakdown across columns with detected nulls (worst: ${worstNullCol})`,
    });

    const qWorst = quoteSqlIdentifier(worstNullCol);
    list.push({
      id: "filter_nulls",
      label: `Missing: ${worstNullCol}`,
      category: "quality",
      sql: `SELECT *\nFROM ${tableRef}\nWHERE ${qWorst} IS NULL\nLIMIT 50;`,
      description: `Inspect rows where ${worstNullCol} is NULL (${missingEntries[0][1].percentage.toFixed(1)}% missing)`,
    });
  } else if (!hasMissingMeta && effectiveCols.length > 0) {
    const auditTargets = effectiveCols.slice(0, 6).map((c) => c.name);
    const unionParts = auditTargets.map((name) => {
      const q = quoteSqlIdentifier(name);
      const literalName = `'${name.replace(/'/g, "''")}'`;
      return `  SELECT ${literalName} AS column_name,\n    COUNT(*) - COUNT(${q}) AS null_count,\n    ROUND((COUNT(*) - COUNT(${q})) * 100.0 / NULLIF(COUNT(*), 0), 2) AS null_pct\n  FROM ${tableRef}`;
    });
    list.push({
      id: "null_audit",
      label: "Null Audit",
      category: "quality",
      sql: `${unionParts.join("\n  UNION ALL\n")}\nORDER BY null_count DESC;`,
      description: `Check null counts across ${auditTargets.length} columns`,
    });
  }

  if (firstId) {
    const q = quoteSqlIdentifier(firstId.name);
    list.push({
      id: "duplicate_ids",
      label: `Dup IDs: ${firstId.name}`,
      category: "quality",
      sql: `SELECT ${q},\n  COUNT(*) AS occurrences\nFROM ${tableRef}\nWHERE ${q} IS NOT NULL\nGROUP BY ${q}\nHAVING COUNT(*) > 1\nORDER BY occurrences DESC\nLIMIT 50;`,
      description: `Verify identifier uniqueness in ${firstId.name}`,
    });
  }

  // Only suggest duplicate-row scan when duplicates exist or audit metadata isn't loaded yet
  if (info?.duplicate_rows > 0 && effectiveCols.length > 0) {
    const occurrences = uniqueAlias("duplicate_count", new Set(effectiveCols.map((column) => column.name.toLowerCase())));
    list.push({
      id: "duplicate_rows",
      label: `Duplicates (${info.duplicate_rows})`,
      category: "quality",
      sql: `SELECT *,\n  COUNT(*) AS ${occurrences}\nFROM ${tableRef}\nGROUP BY ALL\nHAVING COUNT(*) > 1\nORDER BY ${occurrences} DESC\nLIMIT 50;`,
      description: "Find records whose values match across every column",
    });
  }

  // Aggregation / breakdown recipes (strictly additive-aware!)
  if (firstCat) {
    const quotedCat = quoteSqlIdentifier(firstCat.name);
    list.push({
      id: "top_categories",
      label: `Top ${firstCat.name}`,
      category: "aggregate",
      sql: `SELECT ${quotedCat},\n  COUNT(*) AS row_count,\n  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_share\nFROM ${tableRef}\nGROUP BY ${quotedCat}\nORDER BY 2 DESC\nLIMIT 15;`,
      description: `Group distribution and % share across ${firstCat.name}`,
    });
  }

  if (firstCat && firstMeasure) {
    const qCat = quoteSqlIdentifier(firstCat.name);
    const qNum = measureExpr(firstMeasure);
    const mAlias = safeAlias(firstMeasure.name);
    if (firstMeasureAdditive) {
      list.push({
        id: "cat_x_measure",
        label: `${firstMeasure.name} by ${firstCat.name}`,
        category: "aggregate",
        sql: `SELECT ${qCat},\n  COUNT(*) AS row_count,\n  ROUND(SUM(${qNum}), 2) AS total_${mAlias},\n  ROUND(AVG(${qNum}), 2) AS avg_${mAlias},\n  ROUND(MEDIAN(${qNum}), 2) AS median_${mAlias}\nFROM ${tableRef}\nGROUP BY ${qCat}\nORDER BY 3 DESC NULLS LAST\nLIMIT 20;`,
        description: `Total, average, and median ${firstMeasure.name} grouped by ${firstCat.name}`,
      });
    } else {
      list.push({
        id: "cat_x_measure",
        label: `Avg ${firstMeasure.name} by ${firstCat.name}`,
        category: "aggregate",
        sql: `SELECT ${qCat},\n  COUNT(*) AS row_count,\n  ROUND(AVG(${qNum}), 2) AS avg_${mAlias},\n  ROUND(MEDIAN(${qNum}), 2) AS median_${mAlias},\n  ROUND(MIN(${qNum}), 2) AS min_${mAlias},\n  ROUND(MAX(${qNum}), 2) AS max_${mAlias}\nFROM ${tableRef}\nGROUP BY ${qCat}\nORDER BY 3 DESC NULLS LAST\nLIMIT 20;`,
        description: `Average, median, and range of ${firstMeasure.name} by ${firstCat.name}`,
      });
    }
  }

  if (firstCat && secondCat) {
    const qCat1 = quoteSqlIdentifier(firstCat.name);
    const qCat2 = quoteSqlIdentifier(secondCat.name);
    let metricLine = "";
    if (firstMeasure) {
      const qNum = measureExpr(firstMeasure);
      const mAlias = safeAlias(firstMeasure.name);
      if (firstMeasureAdditive) {
        metricLine = `,\n  ROUND(SUM(${qNum}), 2) AS total_${mAlias}`;
      } else {
        metricLine = `,\n  ROUND(AVG(${qNum}), 2) AS avg_${mAlias}`;
      }
    }
    list.push({
      id: "cross_tab",
      label: `${firstCat.name} × ${secondCat.name}`,
      category: "aggregate",
      sql: `SELECT ${qCat1},\n  ${qCat2},\n  COUNT(*) AS row_count${metricLine}\nFROM ${tableRef}\nGROUP BY ${qCat1}, ${qCat2}\nORDER BY ${firstMeasure ? 4 : 3} DESC NULLS LAST\nLIMIT 30;`,
      description: `Two-way breakdown across ${firstCat.name} and ${secondCat.name}`,
    });
  }

  // Temporal / Trend recipes (strictly additive-aware!)
  if (firstDate) {
    const dExpr = temporalExpr(firstDate);
    let metricLine = "";
    if (firstMeasure) {
      const qNum = measureExpr(firstMeasure);
      const mAlias = safeAlias(firstMeasure.name);
      metricLine = firstMeasureAdditive
        ? `,\n  ROUND(SUM(${qNum}), 2) AS total_${mAlias},\n  ROUND(AVG(${qNum}), 2) AS avg_${mAlias}`
        : `,\n  ROUND(AVG(${qNum}), 2) AS avg_${mAlias},\n  ROUND(MEDIAN(${qNum}), 2) AS median_${mAlias}`;
    }
    list.push({
      id: "trend_monthly",
      label: `Monthly Trend: ${firstDate.name}`,
      category: "trend",
      sql: `SELECT\n  DATE_TRUNC('month', ${dExpr}) AS month_bucket,\n  COUNT(*) AS row_count${metricLine}\nFROM ${tableRef}\nWHERE ${dExpr} IS NOT NULL\nGROUP BY 1\nORDER BY 1 ASC;`,
      description: `Monthly rollup over ${firstDate.name}`,
    });

    list.push({
      id: "date_range",
      label: `Date Range: ${firstDate.name}`,
      category: "trend",
      sql: `SELECT\n  MIN(${dExpr}) AS earliest_date,\n  MAX(${dExpr}) AS latest_date,\n  COUNT(DISTINCT CAST(${dExpr} AS DATE)) AS active_days,\n  COUNT(*) AS total_rows\nFROM ${tableRef}\nWHERE ${dExpr} IS NOT NULL;`,
      description: `Coverage window and active days in ${firstDate.name}`,
    });
  }

  // Statistical & Outlier recipes (ONE robust Tukey 1.5x IQR outlier query — no duplicates!)
  if (firstMeasure) {
    const quoted = measureExpr(firstMeasure);
    const rowMeasure = measureExpr(firstMeasure, "t.");
    const fences = uniqueAlias("fences", new Set([tableName.toLowerCase()]));
    list.push({
      id: "quantiles",
      label: `Stats: ${firstMeasure.name}`,
      category: "stats",
      sql: `SELECT\n  COUNT(${quoted}) AS valid_count,\n  ROUND(MIN(${quoted}), 2) AS min_val,\n  ROUND(QUANTILE_CONT(${quoted}, 0.25), 2) AS p25,\n  ROUND(MEDIAN(${quoted}), 2) AS median,\n  ROUND(AVG(${quoted}), 2) AS mean_val,\n  ROUND(QUANTILE_CONT(${quoted}, 0.75), 2) AS p75,\n  ROUND(MAX(${quoted}), 2) AS max_val,\n  ROUND(STDDEV_SAMP(${quoted}), 2) AS std_dev\nFROM ${tableRef};`,
      description: `Summary statistics, quartiles, and spread for ${firstMeasure.name}`,
    });
    list.push({
      id: "outliers",
      label: `Outliers: ${firstMeasure.name}`,
      category: "stats",
      sql: `WITH ${fences} AS (\n  SELECT\n    QUANTILE_CONT(${quoted}, 0.25) AS q1,\n    QUANTILE_CONT(${quoted}, 0.75) AS q3,\n    QUANTILE_CONT(${quoted}, 0.75) - QUANTILE_CONT(${quoted}, 0.25) AS iqr\n  FROM ${tableRef}\n)\nSELECT t.*\nFROM ${tableRef} AS t, ${fences} AS f\nWHERE f.iqr > 0\n  AND (\n    ${rowMeasure} < f.q1 - 1.5 * f.iqr\n    OR ${rowMeasure} > f.q3 + 1.5 * f.iqr\n  )\nORDER BY ${rowMeasure} DESC\nLIMIT 25;`,
      description: `Robust Tukey 1.5x IQR outlier rows for ${firstMeasure.name}`,
    });
  }

  if (firstMeasure && secondMeasure) {
    const q1 = measureExpr(firstMeasure);
    const q2 = measureExpr(secondMeasure);
    list.push({
      id: "correlation",
      label: `Corr: ${firstMeasure.name} vs ${secondMeasure.name}`,
      category: "stats",
      sql: `SELECT\n  COUNT(*) FILTER (WHERE ${q1} IS NOT NULL AND ${q2} IS NOT NULL) AS paired_rows,\n  ROUND(CORR(${q1}, ${q2}), 4) AS pearson_r,\n  ROUND(COVAR_SAMP(${q1}, ${q2}), 4) AS sample_cov\nFROM ${tableRef};`,
      description: `Pearson correlation between ${firstMeasure.name} and ${secondMeasure.name}`,
    });
  }

  // Window recipes (Pareto & Running Total ONLY for additive measures!)
  if (firstCat && firstMeasure && firstMeasureAdditive) {
    const qCat = quoteSqlIdentifier(firstCat.name);
    const qNum = measureExpr(firstMeasure);
    const totals = uniqueAlias("totals", new Set([tableName.toLowerCase()]));
    list.push({
      id: "pareto",
      label: `Pareto: ${firstCat.name}`,
      category: "window",
      sql: `WITH ${totals} AS (\n  SELECT ${qCat} AS category_value,\n    SUM(${qNum}) AS group_total\n  FROM ${tableRef}\n  GROUP BY 1\n  HAVING SUM(${qNum}) > 0\n)\nSELECT category_value AS ${qCat},\n  ROUND(group_total, 2) AS contribution,\n  ROUND(SUM(group_total) OVER (ORDER BY group_total DESC, category_value ROWS UNBOUNDED PRECEDING) * 100.0 / SUM(group_total) OVER (), 2) AS cumulative_pct\nFROM ${totals}\nORDER BY 2 DESC, 1\nLIMIT 25;`,
      description: `Cumulative share of positive ${firstMeasure.name} totals by ${firstCat.name}`,
    });
  }

  if (firstCat && firstMeasure) {
    const qCat = quoteSqlIdentifier(firstCat.name);
    const qNum = measureExpr(firstMeasure);
    const rank = uniqueAlias("group_rank", new Set(effectiveCols.map((column) => column.name.toLowerCase())));
    const ranked = uniqueAlias("ranked", new Set([tableName.toLowerCase()]));
    list.push({
      id: "top_per_group",
      label: `Top 3 per ${firstCat.name}`,
      category: "window",
      sql: `WITH ${ranked} AS (\n  SELECT *,\n    ROW_NUMBER() OVER (PARTITION BY ${qCat} ORDER BY ${qNum} DESC) AS ${rank}\n  FROM ${tableRef}\n  WHERE (${qNum}) IS NOT NULL\n)\nSELECT *\nFROM ${ranked}\nWHERE ${rank} <= 3\nORDER BY ${qCat}, ${rank};`,
      description: `Top 3 records inside each ${firstCat.name} by ${firstMeasure.name}`,
    });
  }

  if (firstDate && firstMeasure && firstMeasureAdditive) {
    const dExpr = temporalExpr(firstDate);
    const qNum = measureExpr(firstMeasure);
    const daily = uniqueAlias("daily", new Set([tableName.toLowerCase()]));
    list.push({
      id: "running_total",
      label: `Running Total (${firstDate.name})`,
      category: "window",
      sql: `WITH ${daily} AS (\n  SELECT CAST(${dExpr} AS DATE) AS dt,\n    SUM(${qNum}) AS day_total\n  FROM ${tableRef}\n  WHERE ${dExpr} IS NOT NULL AND (${qNum}) IS NOT NULL\n  GROUP BY 1\n)\nSELECT dt,\n  ROUND(day_total, 2) AS day_total,\n  ROUND(SUM(day_total) OVER (ORDER BY dt ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_total\nFROM ${daily}\nORDER BY 1 ASC;`,
      description: `Cumulative ${firstMeasure.name} over ${firstDate.name}`,
    });
  }

  // Single focused interactive template matching the dataset's primary axis
  if (firstCat) {
    const qCat = quoteSqlIdentifier(firstCat.name);
    list.push({
      id: "param_search_cat",
      label: `Filter ${firstCat.name} ({{ value }})`,
      category: "template",
      sql: `SELECT *\nFROM ${tableRef}\nWHERE CAST(${qCat} AS VARCHAR) ILIKE '%' || {{ value }} || '%'\nLIMIT 50;`,
      description: `Interactive parameterized filter on ${firstCat.name}`,
    });
  } else if (firstMeasure) {
    const qNum = measureExpr(firstMeasure);
    list.push({
      id: "param_min_measure",
      label: `${firstMeasure.name} >= {{ min_val }}`,
      category: "template",
      sql: `SELECT *\nFROM ${tableRef}\nWHERE (${qNum}) >= TRY_CAST({{ min_val }} AS DOUBLE)\nORDER BY ${qNum} DESC\nLIMIT 50;`,
      description: `Interactive numeric threshold filter on ${firstMeasure.name}`,
    });
  }

  return list;
}
