import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight, Copy, Search } from "lucide-react";
import { Button } from "@/components/ui/button";
import { COLOR_PALETTES } from "./constants";

interface ExploreDataTableProps {
  dimension: string;
  secondaryDimension: string;
  metricLabel?: string;
  colorPalette: string;
  tableSearch: string;
  onSearchChange: (val: string) => void;
  tableSortCol: string;
  tableSortDir: "asc" | "desc";
  onSortClick: (col: string) => void;
  tablePage: number;
  onPageChange: (updater: number | ((p: number) => number)) => void;
  tablePageSize: number;
  onPageSizeChange: (size: number) => void;
  totalPages: number;
  filteredRecordsCount: number;
  paginatedRecords: any[];
  totalMetricSum: number;
  totalRowCount: number;
  onFilterValueClick: (val: any) => void;
  onCopyRowJson: (row: any) => void;
}

export function ExploreDataTable({
  dimension,
  secondaryDimension,
  metricLabel,
  colorPalette,
  tableSearch,
  onSearchChange,
  tableSortCol,
  tableSortDir,
  onSortClick,
  tablePage,
  onPageChange,
  tablePageSize,
  onPageSizeChange,
  totalPages,
  filteredRecordsCount,
  paginatedRecords,
  totalMetricSum,
  totalRowCount,
  onFilterValueClick,
  onCopyRowJson,
}: ExploreDataTableProps) {
  const paletteColors = COLOR_PALETTES.find((p) => p.id === colorPalette)?.preview ?? COLOR_PALETTES[0].preview;
  const sortDirection = (column: string) => tableSortCol === column
    ? (tableSortDir === "asc" ? "ascending" : "descending")
    : undefined;
  const sortIcon = (column: string) => {
    const Icon = tableSortCol !== column ? ArrowUpDown : tableSortDir === "asc" ? ArrowUp : ArrowDown;
    return <Icon className="size-3 shrink-0" aria-hidden="true" />;
  };

  return (
    <div className="flex-1 flex flex-col space-y-3 min-h-[420px]">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 pb-2">
        <div className="relative flex-1 max-w-sm">
          <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-muted-foreground" />
          <input
            type="text"
            aria-label="Search BI results"
            placeholder={`Search ${dimension} or values...`}
            value={tableSearch}
            onChange={(e) => onSearchChange(e.target.value)}
            className="w-full pl-9 pr-3 py-1.5 text-xs bg-muted border border-input rounded-md text-foreground placeholder:text-muted-foreground font-sans"
          />
        </div>

        <div className="flex items-center gap-2 self-end sm:self-auto">
          <span className="text-[11px] text-muted-foreground font-sans">Rows per page:</span>
          <select
            aria-label="Rows per page"
            value={tablePageSize}
            onChange={(e) => onPageSizeChange(Number(e.target.value))}
            className="bg-muted border border-border rounded-lg px-2 py-1 text-xs text-foreground font-mono"
          >
            <option value={10}>10</option>
            <option value={25}>25</option>
            <option value={50}>50</option>
            <option value={100}>100</option>
          </select>
        </div>
      </div>

      <div className="data-scroll flex-1 rounded-md border bg-card" tabIndex={0} role="region" aria-label="BI query results">
        <table className="w-full text-left text-xs font-sans">
          <thead className="bg-muted text-foreground uppercase text-[10.5px] font-semibold tracking-wider border-b border-border">
            <tr>
              <th className="py-2.5 px-3 w-12 text-center text-muted-foreground">#</th>
              <th className="py-2.5 px-3" scope="col" aria-sort={sortDirection(dimension)}>
                <button
                  type="button"
                  onClick={() => onSortClick(dimension)}
                  className="w-full flex items-center gap-1.5 text-left cursor-pointer hover:text-foreground transition select-none"
                >
                  <span>{dimension}</span>
                  {sortIcon(dimension)}
                </button>
              </th>
              {secondaryDimension && (
                <th className="py-2.5 px-3" scope="col" aria-sort={sortDirection(secondaryDimension)}>
                  <button
                    type="button"
                    onClick={() => onSortClick(secondaryDimension)}
                    className="w-full flex items-center gap-1.5 text-left cursor-pointer hover:text-foreground transition select-none"
                  >
                    <span>{secondaryDimension}</span>
                    {sortIcon(secondaryDimension)}
                  </button>
                </th>
              )}
              <th className="py-2.5 px-3 min-w-[200px]" scope="col" aria-sort={sortDirection("value")}>
                <button
                  type="button"
                  onClick={() => onSortClick("value")}
                  className="w-full flex items-center gap-1.5 text-left cursor-pointer hover:text-foreground transition select-none"
                >
                  <span>{metricLabel || "Metric Value"} &amp; Share</span>
                  {sortIcon("value")}
                </button>
              </th>
              <th className="py-2.5 px-3 text-right" scope="col" aria-sort={sortDirection("count")}>
                <button
                  type="button"
                  onClick={() => onSortClick("count")}
                  className="w-full flex items-center justify-end gap-1.5 cursor-pointer hover:text-foreground transition select-none"
                >
                  <span>Records</span>
                  {sortIcon("count")}
                </button>
              </th>
              <th className="py-2.5 px-3 text-right w-16">Action</th>
            </tr>
          </thead>

          <tbody className="divide-y divide-border text-foreground">
            {paginatedRecords.length > 0 ? (
              paginatedRecords.map((row: any, idx: number) => {
                const globalIdx = (tablePage - 1) * tablePageSize + idx + 1;
                const rowVal =
                  row.value !== null && row.value !== undefined && row.value.constructor === Number && Number.isFinite(row.value)
                    ? Number(row.value)
                    : 0;
                const pctOfTotal = totalMetricSum > 0 ? (Math.abs(rowVal) / totalMetricSum) * 100 : 0;
                const stableRowKey = `${String(row[dimension] ?? "")}::${secondaryDimension ? String(row[secondaryDimension] ?? "") : ""}::${String(row.value ?? "")}::${String(row.count ?? "")}`;

                return (
                  <tr key={stableRowKey} className="hover:bg-accent transition group">
                    <td className="py-2.5 px-3 text-center text-muted-foreground font-mono text-[11px]">{globalIdx}</td>
                    <td className="py-2.5 px-3 font-medium text-foreground">
                      <button
                        type="button"
                        onClick={() => onFilterValueClick(row[dimension])}
                        className="text-left hover:text-success transition cursor-pointer flex items-center gap-1.5"
                        title={`Filter by ${dimension} = "${row[dimension]}"`}
                      >
                        <span>{row[dimension] ?? "—"}</span>
                      </button>
                    </td>
                    {secondaryDimension && (
                      <td className="py-2.5 px-3 text-foreground font-mono text-[11px]">
                        {row[secondaryDimension] ?? "—"}
                      </td>
                    )}
                    <td className="py-2.5 px-3">
                      <div className="space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-bold text-foreground font-mono text-[11.5px] tabular-nums">
                            {row.value !== null && row.value !== undefined && row.value.constructor === Number && Number.isFinite(row.value)
                              ? Number(row.value).toLocaleString(undefined, { maximumFractionDigits: 2 })
                              : row.value ?? "—"}
                          </span>
                          <span className="text-[10px] text-muted-foreground font-mono font-medium">
                            {totalMetricSum > 0 ? `${pctOfTotal.toFixed(1)}%` : ""}
                          </span>
                        </div>
                        <div className="w-full h-1.5 bg-secondary rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.min(100, Math.max(3, pctOfTotal))}%`,
                              backgroundColor: paletteColors[0],
                            }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono text-[11px] text-muted-foreground tabular-nums">
                      {row.count?.toLocaleString() ?? "—"}
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      <button
                        type="button"
                        onClick={() => onCopyRowJson(row)}
                        className="p-1 rounded-md text-muted-foreground hover:text-foreground hover:bg-accent transition cursor-pointer"
                        title="Copy row data"
                      >
                        <Copy className="h-3 w-3" />
                      </button>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={6} className="py-8 text-center text-muted-foreground font-sans">
                  No records matching &ldquo;{tableSearch}&rdquo;
                </td>
              </tr>
            )}
          </tbody>

          {filteredRecordsCount > 0 && (
            <tfoot className="bg-muted border-t border-border font-sans font-semibold text-[11px] text-foreground">
              <tr>
                <td className="py-2.5 px-3 text-center text-muted-foreground">∑</td>
                <td className="py-2.5 px-3">Total ({filteredRecordsCount} categories)</td>
                {secondaryDimension && <td className="py-2.5 px-3">—</td>}
                <td className="py-2.5 px-3 font-mono tabular-nums">
                  {totalMetricSum.toLocaleString(undefined, { maximumFractionDigits: 2 })} (100%)
                </td>
                <td className="py-2.5 px-3 text-right font-mono tabular-nums">{totalRowCount.toLocaleString()}</td>
                <td className="py-2.5 px-3 text-right">—</td>
              </tr>
            </tfoot>
          )}
        </table>
      </div>

      <div className="flex items-center justify-between text-xs text-muted-foreground pt-1 font-sans">
        <span className="text-[11px]">
          Showing <strong className="text-foreground font-mono">{(tablePage - 1) * tablePageSize + 1}</strong> to{" "}
          <strong className="text-foreground font-mono">{Math.min(tablePage * tablePageSize, filteredRecordsCount)}</strong> of{" "}
          <strong className="text-foreground font-mono">{filteredRecordsCount}</strong> groups
        </span>

        <div className="flex items-center gap-1.5">
          <Button
            size="sm"
            variant="outline"
            disabled={tablePage <= 1}
            onClick={() => onPageChange((p) => Math.max(1, p - 1))}
            className="h-7 px-2 rounded-lg text-xs gap-1 border-border bg-card hover:bg-accent cursor-pointer"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            <span>Prev</span>
          </Button>
          <span className="text-[11px] px-2 font-mono">
            {tablePage} / {totalPages}
          </span>
          <Button
            size="sm"
            variant="outline"
            disabled={tablePage >= totalPages}
            onClick={() => onPageChange((p) => Math.min(totalPages, p + 1))}
            className="h-7 px-2 rounded-lg text-xs gap-1 border-border bg-card hover:bg-accent cursor-pointer"
          >
            <span>Next</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>
    </div>
  );
}
