import { useState, useEffect } from "react";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { FileSpreadsheet, Search, Download, Calendar, AlertCircle, BarChart3, Loader2, ExternalLink, Terminal } from "lucide-react";
import { Link } from "react-router-dom";
import { api } from "@/services/api";
import { useToast } from "@/hooks/use-toast";
import { AnimatedNumber } from "@/components/motion/animated-number";

interface AuditHistoryItem {
  task_id: string;
  filename: string;
  created_at: string;
  rows?: number;
  columns?: number;
  grade?: string;
  score?: number;
}

export const Dashboard = () => {
  const { toast } = useToast();
  const [searchQuery, setSearchQuery] = useState("");
  const [historyItems, setHistoryItems] = useState<AuditHistoryItem[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let active = true;
    setIsLoading(true);
    setLoadFailed(false);
    api.listRecentDatasets(20)
      .then(({ datasets }) => {
        if (!active) return;
        setHistoryItems(datasets.map((dataset) => ({
          task_id: dataset.task_id,
          filename: dataset.filename || "Unnamed dataset",
          created_at: dataset.created_at
            ? new Date(dataset.created_at).toLocaleDateString(undefined, { dateStyle: "medium" })
            : "Date unavailable",
          rows: dataset.rows,
          columns: dataset.columns_count,
          grade: dataset.grade,
          score: dataset.score,
        })));
      })
      .catch(() => { if (active) setLoadFailed(true); })
      .finally(() => { if (active) setIsLoading(false); });
    return () => { active = false; };
  }, [attempt]);

  const query = searchQuery.trim().toLowerCase();
  const filteredItems = historyItems.filter((item) =>
    [item.filename, item.task_id, item.grade].some((value) => value?.toLowerCase().includes(query))
  );

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground duration-500 relative">


      <Header />

      <main id="main-content" tabIndex={-1} className="flex-1 pb-16 relative z-10">
        <div className="site-container space-y-6 py-6 sm:py-8">
          
          {/* Header Section */}
          <div className="workbench-heading flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
            <div>
              <div className="flex items-center gap-2 text-xs text-muted-foreground font-mono mb-1.5">
                <Link to="/" className="hover:text-foreground transition">GetReport</Link>
                <span>/</span>
                <span className="text-foreground">Audit History</span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-display font-bold text-foreground tracking-tight">
                Audit History & Reports
              </h1>
              <p className="text-sm text-muted-foreground mt-1">
                Search your 20 most recent completed audits, open a dataset, or download its report.
              </p>
            </div>

            <Button asChild>
              <Link to="/workspace"><FileSpreadsheet aria-hidden="true" /> New audit</Link>
            </Button>
          </div>

          {/* Search Controls */}
          <div className="relative max-w-md">
            <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              type="search"
              aria-label="Search audit history"
              placeholder="Search dataset name, task ID, or grade..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-10 pl-9"
            />
          </div>

          {/* Audit Cards List */}
          {isLoading ? (
            <Card className="border border-border bg-card rounded-lg p-12 text-center">
              <Loader2 className="h-8 w-8 text-primary mx-auto mb-3 animate-spin" />
              <p className="text-xs font-mono text-muted-foreground">
                Loading recent dataset audits...
              </p>
            </Card>
          ) : loadFailed ? (
            <Card className="rounded-lg border p-8 text-center space-y-3">
              <p role="alert">Audit history could not be loaded.</p>
              <Button variant="outline" onClick={() => setAttempt((n) => n + 1)}>Try again</Button>
            </Card>
          ) : filteredItems.length === 0 ? (
            <Card className="border border-border bg-card rounded-lg p-12 text-center">
              <AlertCircle className="h-10 w-10 text-muted-foreground mx-auto mb-3" />
              <h3 className="text-base font-display font-semibold text-foreground">{query ? "No matching audits" : "No Audits Found"}</h3>
              <p className="text-xs text-muted-foreground mt-1 max-w-sm mx-auto">
                {query ? "Try a different filename, task ID, or grade." : "Completed dataset audits will appear here."}
              </p>
            </Card>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {filteredItems.map((item) => (
                <Card key={item.task_id} className="border border-border rounded-lg bg-card hover:border-border transition-all duration-200">
                  <CardHeader className="pb-3 flex flex-row items-center justify-between space-y-0">
                    <div className="flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-foreground border border-border font-bold">
                        <FileSpreadsheet className="h-5 w-5" />
                      </div>
                      <div>
                        <CardTitle className="text-sm sm:text-base font-display font-bold text-foreground flex items-center gap-2">
                          <span className="break-all">{item.filename}</span>
                        </CardTitle>
                        <span className="text-[10px] font-mono text-muted-foreground">ID: {item.task_id.slice(0, 16)}</span>
                      </div>
                    </div>

                    {item.grade && (
                      <Badge variant="outline" className="font-mono text-xs px-2.5 py-0.5 border-success/40 text-success bg-success/10 dark:bg-success/10 font-bold">
                        Grade {item.grade}
                      </Badge>
                    )}
                  </CardHeader>

                  <CardContent className="space-y-4 pt-0">
                    <div className="grid grid-cols-3 gap-2 py-2 border-y border-border text-center">
                      <div>
                        <span className="text-[10px] font-mono text-muted-foreground uppercase block">Rows</span>
                        <span className="text-xs font-semibold text-foreground tabular-nums">
                          {item.rows !== undefined ? <AnimatedNumber value={item.rows} format={(n) => Math.round(n).toLocaleString()} duration={0.8} /> : "N/A"}
                        </span>
                      </div>
                      <div>
                        <span className="text-[10px] font-mono text-muted-foreground uppercase block">Columns</span>
                        <span className="text-xs font-semibold text-foreground tabular-nums">
                          {item.columns !== undefined ? <AnimatedNumber value={item.columns} format={(n) => String(Math.round(n))} duration={0.8} /> : "N/A"}
                        </span>
                      </div>
                      <div>
                        <span className="text-[10px] font-mono text-muted-foreground uppercase block">Score</span>
                        <span className="text-xs font-semibold text-foreground tabular-nums">
                          {item.score !== undefined ? <AnimatedNumber value={item.score} format={(n) => `${Math.round(n)}%`} duration={0.8} /> : "N/A"}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <span className="text-[11px] text-muted-foreground flex items-center gap-1 font-mono">
                        <Calendar className="h-3 w-3" />
                        {item.created_at}
                      </span>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <Button asChild
                            variant="outline"
                            size="sm"
                            className="h-8 text-xs gap-1.5 rounded-lg border-border bg-card text-foreground hover:bg-accent"
                          >
                          <Link to={`/workspace?taskId=${encodeURIComponent(item.task_id)}`}>
                            <ExternalLink className="h-3 w-3" />
                            Workspace
                          </Link>
                        </Button>
                        <Button asChild
                            variant="ghost"
                            size="sm"
                            className="h-8 text-xs gap-1.5 text-muted-foreground hover:text-foreground hover:bg-accent rounded-lg"
                          >
                          <Link to={`/analytics?taskId=${encodeURIComponent(item.task_id)}`}>
                            <BarChart3 className="h-3.5 w-3.5" />
                            BI
                          </Link>
                        </Button>
                        <Button asChild
                            variant="ghost"
                            size="sm"
                            className="h-8 text-xs gap-1.5 text-muted-foreground hover:text-foreground hover:bg-accent rounded-lg"
                          >
                          <Link to={`/analytics?taskId=${encodeURIComponent(item.task_id)}&studio=sql`}>
                            <Terminal className="h-3.5 w-3.5" />
                            SQL
                          </Link>
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-8 text-xs gap-1.5 text-muted-foreground hover:text-foreground hover:bg-accent rounded-lg"
                          onClick={async () => {
                            try {
                              const blob = await api.downloadReportBlob(item.task_id);
                              const url = URL.createObjectURL(blob);
                              const a = document.createElement("a");
                              a.href = url;
                              a.download = `${item.task_id}_${item.filename.replace(/\.[^/.]+$/, "")}.pdf`;
                              a.click();
                              URL.revokeObjectURL(url);
                            } catch (err) {
                              const msg = err instanceof Error ? err.message : "Audit data in ephemeral RAM has expired. Please run a new audit.";
                              toast({ title: "Report Unavailable", description: msg, variant: "destructive" });
                            }
                          }}
                        >
                          <Download className="h-3.5 w-3.5" />
                          PDF
                        </Button>
                      </div>
                    </div>
                  </CardContent>
                </Card>
              ))}
            </div>
          )}

        </div>
      </main>

      <Footer />
    </div>
  );
};

export default Dashboard;
