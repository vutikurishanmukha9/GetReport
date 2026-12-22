import { useId, useState } from "react";
import { ArrowRight } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { ComparisonReport } from "@/types/api";
import { RowComparisonExamples } from "./RowComparisonExamples";

const summaryMetrics = [
  { key: "rows", label: "Rows", percentage: false },
  { key: "cols", label: "Columns", percentage: false },
  { key: "missing", label: "Missing cells", percentage: false },
  { key: "duplicates", label: "Duplicate rows", percentage: false },
  { key: "completeness", label: "Completeness", percentage: true },
  { key: "uniqueness", label: "Row uniqueness", percentage: true },
] as const;

const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const deltaFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2, signDisplay: "exceptZero" });

function formatMissing(count: number | undefined, rows: number) {
  if (count === undefined) return "—";
  const countLabel = numberFormat.format(count);
  return rows > 0 ? `${countLabel} (${numberFormat.format(count / rows * 100)}%)` : countLabel;
}

export function BeforeAfterTab({
  comparison,
  columnNames,
  taskId,
}: {
  comparison?: ComparisonReport;
  columnNames?: Record<string, string>;
  taskId?: string | null;
}) {
  const [search, setSearch] = useState("");
  const headingId = useId();

  if (!comparison) {
    return (
      <Card className="p-5 sm:p-6">
        <h2 className="text-lg font-semibold">Cleaning impact</h2>
        <p className="mt-1 text-sm text-muted-foreground">A before-and-after comparison is unavailable for this audit.</p>
      </Card>
    );
  }

  const { summary } = comparison;
  const originalNames = new Map(Object.entries(columnNames ?? {}).map(([before, after]) => [after, before]));
  const columnEntries = [
    ...Object.entries(comparison.columns).map(([name, column]) => ({
      ...column,
      name,
      originalName: column.column_before ?? originalNames.get(name),
      missing: column.metrics.find((metric) => metric.metric === "missing_count"),
      status: "Compared",
    })),
    ...Object.entries(comparison.removed_columns ?? {}).map(([name, dtype_before]) => ({
      name, dtype_before, dtype_after: "-", originalName: undefined, missing: undefined, status: "Removed",
    })),
    ...Object.entries(comparison.added_columns ?? {}).map(([name, dtype_after]) => ({
      name, dtype_before: "-", dtype_after, originalName: undefined, missing: undefined, status: "Added",
    })),
  ].sort((a, b) => a.name.localeCompare(b.name));
  const query = search.trim().toLowerCase();
  const visibleColumns = columnEntries.filter(({ name, originalName }) =>
    name.toLowerCase().includes(query) || originalName?.toLowerCase().includes(query),
  );
  const hasBeforeCells = summary.rows.before > 0 && summary.cols.before > 0;
  const hasAfterCells = summary.rows.after > 0 && summary.cols.after > 0;

  return (
    <div className="min-w-0 space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight">Cleaning impact</h2>
        <p className="mt-1 text-sm text-muted-foreground">Compare the input to this audit with the dataset produced by the cleaning run.</p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {summaryMetrics.map(({ key, label, percentage }) => {
          const values = summary[key];
          if (!values) return null;
          const before = !percentage || hasBeforeCells ? `${numberFormat.format(values.before)}${percentage ? "%" : ""}` : "—";
          const after = !percentage || hasAfterCells ? `${numberFormat.format(values.after)}${percentage ? "%" : ""}` : "—";
          const delta = !percentage || (hasBeforeCells && hasAfterCells)
            ? `${deltaFormat.format(values.delta)}${percentage ? " pp" : ""}`
            : "—";

          return (
            <Card key={key} className="min-w-0 p-4">
              <h3 className="font-semibold">{label}</h3>
              <dl className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 tabular-nums">
                <div>
                  <dt className="text-xs text-muted-foreground">Before</dt>
                  <dd className="mt-1 font-medium">{before}</dd>
                </div>
                <ArrowRight aria-hidden="true" className="h-4 w-4 shrink-0 text-muted-foreground" />
                <div>
                  <dt className="text-xs text-muted-foreground">After</dt>
                  <dd className="mt-1 font-semibold">{after}</dd>
                </div>
                <div className="ml-auto">
                  <dt className="text-xs text-muted-foreground">Change</dt>
                  <dd className="mt-1 text-sm font-medium">{delta}</dd>
                </div>
              </dl>
            </Card>
          );
        })}
      </div>
      <p className="text-xs text-muted-foreground">Completeness measures non-null cells. Percentage changes are shown in percentage points (pp).</p>

      {taskId && <RowComparisonExamples taskId={taskId} />}

      <Card className="min-w-0">
        <div className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5">
          <div>
            <h3 id={headingId} className="font-semibold">Column comparison</h3>
            <p className="mt-1 text-sm text-muted-foreground">Column names, data types, and missing values across the two versions.</p>
          </div>
          {columnEntries.length > 0 && (
            <Input
              type="search"
              className="sm:max-w-56"
              aria-label="Search comparison columns"
              placeholder="Search columns"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          )}
        </div>
        {visibleColumns.length > 0 ? (
          <Table aria-labelledby={headingId} scrollLabel="Column comparison table" className="min-w-[34rem] border-t">
            <TableHeader>
              <TableRow>
                <TableHead scope="col">Column</TableHead>
                <TableHead scope="col">Type before</TableHead>
                <TableHead scope="col">Type after</TableHead>
                <TableHead scope="col" className="text-right">Missing before</TableHead>
                <TableHead scope="col" className="text-right">Missing after</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {visibleColumns.map(({ name, originalName, missing, dtype_before, dtype_after, status }) => (
                  <TableRow key={`${status}:${name}`}>
                    <th scope="row" className="max-w-56 break-words p-4 text-left font-medium">
                      {name}
                      {originalName && originalName !== name && (
                        <div className="text-xs font-normal text-muted-foreground">Before {originalName}</div>
                      )}
                      {status !== "Compared" && <div className="text-xs font-normal text-muted-foreground">{status}</div>}
                    </th>
                    <TableCell>{dtype_before}</TableCell>
                    <TableCell>{dtype_after}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatMissing(missing?.before, summary.rows.before)}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatMissing(missing?.after, summary.rows.after)}</TableCell>
                  </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : (
          <p role="status" className="border-t p-4 text-sm text-muted-foreground">
            {columnEntries.length ? "No columns match your search." : "No column-level comparisons are available for this audit."}
          </p>
        )}
      </Card>
    </div>
  );
}
