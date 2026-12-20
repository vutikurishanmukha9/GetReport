import { ChevronRight, Cpu } from "lucide-react";
import type { SqlExplainNodeDto } from "@/services/api";
import type { SqlExplainState } from "./types";

function buildChildKeys(nodes: SqlExplainNodeDto[], parentPath: string): Array<{ key: string; node: SqlExplainNodeDto }> {
  const seen = new Map<string, number>();
  return nodes.map((node) => {
    const prevCount = seen.get(node.name) ?? 0;
    const nextCount = prevCount + 1;
    seen.set(node.name, nextCount);
    return {
      key: `${parentPath}/${node.name}#${nextCount}`,
      node,
    };
  });
}

function ExplainBranch({
  node,
  nodePath,
  depth = 0,
}: {
  node: SqlExplainNodeDto;
  nodePath: string;
  depth?: number;
}) {
  const extraEntries = node.extra_info ? Object.entries(node.extra_info) : [];
  const keyedChildren = buildChildKeys(node.children ?? [], nodePath);

  return (
    <div className="space-y-1.5" style={{ marginLeft: depth > 0 ? "16px" : "0px" }}>
      <div className="rounded-lg border border-border bg-card px-3 py-2 space-y-1">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 font-mono text-xs font-bold text-brand dark:text-success">
            {depth > 0 && <ChevronRight className="h-3 w-3 text-muted-foreground" />}
            <span>{node.name}</span>
          </div>
          {node.extra_info?.["Estimated Cardinality"] !== undefined && (
            <span className="px-1.5 py-0.5 rounded bg-muted text-[10px] font-mono text-muted-foreground tabular-nums">
              est. {String(node.extra_info["Estimated Cardinality"])} rows
            </span>
          )}
        </div>

        {extraEntries.length > 0 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-0.5 text-[11px] font-mono text-muted-foreground">
            {extraEntries
              .filter(([key]) => key !== "Estimated Cardinality")
              .slice(0, 4)
              .map(([key, val]) => (
                <div key={key} className="truncate">
                  <span className="text-muted-foreground">{key}: </span>
                  <span className="text-foreground">
                    {Array.isArray(val) ? val.join(", ") : String(val)}
                  </span>
                </div>
              ))}
          </div>
        )}
      </div>

      {keyedChildren.map(({ key, node: child }) => (
        <ExplainBranch key={key} node={child} nodePath={key} depth={depth + 1} />
      ))}
    </div>
  );
}

export function SqlExplainTree({ explainState }: { explainState: SqlExplainState | null }) {
  if (!explainState) {
    return (
      <div className="rounded-xl border border-border bg-card p-8 text-center text-xs font-mono text-muted-foreground">
        Click Explain in the toolbar to inspect DuckDB&apos;s physical operator tree.
      </div>
    );
  }

  const keyedRoots = buildChildKeys(explainState.plan, "root");

  return (
    <div className="rounded-xl border border-border bg-card overflow-hidden">
      <div className="px-3.5 py-2 border-b border-border bg-card flex items-center justify-between text-xs font-mono">
        <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
          <Cpu className="h-3.5 w-3.5 text-brand dark:text-success" />
          Physical Execution Plan
        </span>
        <span className="text-[11px] text-success tabular-nums">
          Planned in {explainState.latency_ms}ms
        </span>
      </div>

      <div className="p-3.5 space-y-2 max-h-[380px] overflow-auto">
        {keyedRoots.length > 0 ? (
          keyedRoots.map(({ key, node: rootNode }) => (
            <ExplainBranch key={key} node={rootNode} nodePath={key} depth={0} />
          ))
        ) : (
          <pre className="p-3 rounded-lg bg-card text-[11px] font-mono text-foreground overflow-x-auto whitespace-pre-wrap">
            {explainState.raw_plan || "Plan output unavailable for this statement type."}
          </pre>
        )}
      </div>
    </div>
  );
}
