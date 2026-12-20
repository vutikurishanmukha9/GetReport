import { useState, useEffect, useMemo, useRef } from "react";
import { Link } from "react-router-dom";
import { 
  Copy, Check, Terminal, Search, CheckCircle2, ArrowRight
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { CtaBanner } from "@/components/CtaBanner";
import { useToast } from "@/hooks/use-toast";

interface EndpointSpec {
  id: string;
  category: "ingestion" | "audit" | "duckdb" | "analytics" | "companion" | "export";
  method: "POST" | "GET" | "DELETE";
  path: string;
  title: string;
  description: string;
  curlExample: string;
  pythonExample: string;
  tsExample: string;
  requestBody?: string;
  responseBody: string;
  headers?: Record<string, string>;
}

const API_ENDPOINTS: EndpointSpec[] = [
  {
    id: "upload",
    category: "ingestion",
    method: "POST",
    path: "/api/upload",
    title: "Zero-Copy Tabular File Ingestion",
    description: "Memory-maps uploaded CSV, Excel, Parquet, or JSONL files directly into Polars ChunkedArrays. Automatically decodes BOM/CP1252/UTF-8 encodings and returns inferred Arrow schemas.",
    headers: {
      "Content-Type": "multipart/form-data"
    },
    curlExample: `curl -X POST https://getreport.onrender.com/api/upload \\
  -F "file=@transactions_q3.parquet"`,
    pythonExample: `import requests

url = "https://getreport.onrender.com/api/upload"
with open("transactions_q3.parquet", "rb") as f:
    response = requests.post(url, files={"file": f})

data = response.json()
print("Task ID:", data["task_id"])
print("Rows detected:", data["info"]["rows"])`,
    tsExample: `const formData = new FormData();
formData.append("file", fileInput.files[0]);

const res = await fetch("https://getreport.onrender.com/api/upload", {
  method: "POST",
  body: formData,
});
const { task_id, info } = await res.json();
console.log(\`Task \${task_id} ready with \${info.rows} rows\`);`,
    requestBody: `// Multipart Form Data Payload
file: BinaryFile (e.g., .csv, .xlsx, .parquet, .jsonl)`,
    responseBody: `{
  "task_id": "job_9481ad2b",
  "filename": "transactions_q3.parquet",
  "status": "ready",
  "info": {
    "rows": 248500,
    "columns": ["tx_id", "user_id", "amount", "timestamp", "category"],
    "dtypes": {
      "tx_id": "Int64",
      "user_id": "Utf8",
      "amount": "Float64",
      "timestamp": "Datetime[ns]",
      "category": "Categorical"
    }
  },
  "cleaning_report": {
    "exact_duplicates_purged": 18,
    "encoding": "UTF-8 (Arrow Zero-Copy)"
  }
}`
  },
  {
    id: "generate-report",
    category: "audit",
    method: "POST",
    path: "/api/generate-report",
    title: "Execute Remediation DAG & Generate Audit Report",
    description: "Applies approved issue transformations across the dataset DAG, re-computes confidence matrices, and compiles an executive audit report with PDF export readiness.",
    headers: {
      "Content-Type": "application/json"
    },
    curlExample: `curl -X POST https://getreport.onrender.com/api/generate-report \\
  -H "Content-Type: application/json" \\
  -d '{
    "task_id": "job_9481ad2b",
    "decisions": {
      "issue_dedup": "approve",
      "issue_currency_clean": "approve",
      "issue_outlier_cap": "reject"
    }
  }'`,
    pythonExample: `import requests

payload = {
    "task_id": "job_9481ad2b",
    "decisions": {
        "issue_dedup": "approve",
        "issue_currency_clean": "approve"
    }
}
res = requests.post("https://getreport.onrender.com/api/generate-report", json=payload)
report = res.json()
print("Overall Confidence Score:", report["dataset_confidence_score"])`,
    tsExample: `const res = await fetch("https://getreport.onrender.com/api/generate-report", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    task_id: "job_9481ad2b",
    decisions: { issue_dedup: "approve" }
  })
});
const report = await res.json();
console.log("Audit Confidence:", report.dataset_confidence_score);`,
    requestBody: `{
  "task_id": "job_9481ad2b",
  "decisions": {
    "issue_dedup": "approve",
    "issue_currency_clean": "approve",
    "issue_outlier_cap": "reject"
  }
}`,
    responseBody: `{
  "status": "completed",
  "dataset_confidence_score": 96.4,
  "confidence_grade": "A",
  "pillars": {
    "completeness": 98.1,
    "consistency": 95.4,
    "validity": 96.0,
    "stability": 96.1
  },
  "columns_audited": 5,
  "download_url": "/api/jobs/job_9481ad2b/export/pdf"
}`
  },
  {
    id: "query-sql",
    category: "duckdb",
    method: "POST",
    path: "/api/jobs/{task_id}/query-sql",
    title: "DuckDB Analytical In-Process SQL Query",
    description: "Executes hardware-accelerated SQL queries against the cleaned in-memory Parquet dataset via DuckDB. Enforces read-only sandboxing and Jinja/mustache parameter bindings.",
    headers: {
      "Content-Type": "application/json"
    },
    curlExample: `curl -X POST https://getreport.onrender.com/api/jobs/job_9481ad2b/query-sql \\
  -H "Content-Type: application/json" \\
  -d '{
    "sql": "SELECT category, COUNT(*) as cnt, ROUND(AVG(amount), 2) as avg_spend FROM dataset GROUP BY category ORDER BY avg_spend DESC LIMIT 10",
    "limit": 100
  }'`,
    pythonExample: `import requests

url = "https://getreport.onrender.com/api/jobs/job_9481ad2b/query-sql"
query = """
SELECT category, AVG(amount) AS avg_amt
FROM dataset
GROUP BY category
ORDER BY avg_amt DESC
"""
res = requests.post(url, json={"sql": query, "limit": 50})
results = res.json()
print("Execution Time:", results["execution_ms"], "ms")
for row in results["records"]:
    print(row)`,
    tsExample: `const res = await fetch("/api/jobs/job_9481ad2b/query-sql", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    sql: "SELECT * FROM dataset WHERE amount > 500",
    limit: 500
  })
});
const { records, execution_ms } = await res.json();
console.log(\`Fetched \${records.length} records in \${execution_ms}ms\`);`,
    requestBody: `{
  "sql": "SELECT category, AVG(amount) as avg_amt FROM dataset WHERE category = 'Electronics' GROUP BY category",
  "limit": 500
}`,
    responseBody: `{
  "task_id": "job_9481ad2b",
  "sql": "SELECT category, AVG(amount) as avg_amt FROM dataset WHERE category = 'Electronics' GROUP BY category",
  "columns": ["category", "avg_amt"],
  "records": [
    { "category": "Electronics", "avg_amt": 412.85 }
  ],
  "total_returned": 1,
  "capped": false,
  "execution_ms": 2.14
}`
  },
  {
    id: "sql-schema",
    category: "duckdb",
    method: "GET",
    path: "/api/jobs/{task_id}/sql-schema",
    title: "SQL Lab Schema Tree Introspection",
    description: "Inspects all active in-memory tables, columns, physical data types, and preview samples for SQL Lab editor autocomplete and schema tree explorers.",
    curlExample: `curl -X GET https://getreport.onrender.com/api/jobs/job_9481ad2b/sql-schema`,
    pythonExample: `import requests

res = requests.get("https://getreport.onrender.com/api/jobs/job_9481ad2b/sql-schema")
schema = res.json()
for tbl in schema["tables"]:
    print(f"Table {tbl['table_name']}: {tbl['row_count']} rows, {tbl['column_count']} columns")`,
    tsExample: `const res = await fetch("/api/jobs/job_9481ad2b/sql-schema");
const schema = await res.json();
console.log("Registered tables:", schema.total_tables);`,
    responseBody: `{
  "engine": "DuckDB-InProcess",
  "total_tables": 1,
  "tables": [
    {
      "table_name": "dataset",
      "row_count": 248500,
      "column_count": 5,
      "columns": [
        { "name": "tx_id", "type": "BIGINT", "nullable": false, "sample_values": ["101", "102", "103"] },
        { "name": "amount", "type": "DOUBLE", "nullable": true, "sample_values": ["49.99", "120.00", "15.50"] },
        { "name": "category", "type": "VARCHAR", "nullable": true, "sample_values": ["Retail", "Tech", "Food"] }
      ]
    }
  ]
}`
  },
  {
    id: "explore-query",
    category: "analytics",
    method: "POST",
    path: "/api/analytics/explore/query",
    title: "Superset Explore Studio Aggregation Query",
    description: "Computes ad-hoc multi-dimensional metric aggregations, group-bys, and distribution histograms for Apache Superset BI visualizations.",
    headers: {
      "Content-Type": "application/json"
    },
    curlExample: `curl -X POST https://getreport.onrender.com/api/analytics/explore/query \\
  -H "Content-Type: application/json" \\
  -d '{
    "task_id": "job_9481ad2b",
    "metrics": [{ "aggregate": "SUM", "column": "amount" }],
    "groupby": ["category"],
    "row_limit": 50
  }'`,
    pythonExample: `import requests

payload = {
    "task_id": "job_9481ad2b",
    "metrics": [{"aggregate": "AVG", "column": "amount"}],
    "groupby": ["category"],
    "order_by": [{"column": "amount", "direction": "DESC"}]
}
res = requests.post("https://getreport.onrender.com/api/analytics/explore/query", json=payload)
print(res.json()["data"])`,
    tsExample: `const res = await fetch("/api/analytics/explore/query", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    task_id: "job_9481ad2b",
    metrics: [{ aggregate: "COUNT", column: "*" }],
    groupby: ["category"]
  })
});
const { data } = await res.json();`,
    requestBody: `{
  "task_id": "job_9481ad2b",
  "metrics": [
    { "aggregate": "SUM", "column": "amount" },
    { "aggregate": "COUNT", "column": "tx_id" }
  ],
  "groupby": ["category"],
  "order_by": [{ "column": "amount", "direction": "DESC" }],
  "row_limit": 100
}`,
    responseBody: `{
  "success": true,
  "chart_type": "bar",
  "row_count": 3,
  "data": [
    { "category": "Enterprise", "SUM_amount": 1420500.0, "COUNT_tx_id": 850 },
    { "category": "Retail", "SUM_amount": 894000.0, "COUNT_tx_id": 12400 },
    { "category": "Services", "SUM_amount": 341200.0, "COUNT_tx_id": 4100 }
  ]
}`
  },
  {
    id: "chat-stream",
    category: "companion",
    method: "POST",
    path: "/api/jobs/{task_id}/chat/stream",
    title: "Streaming Ephemeral RAG Companion",
    description: "Server-Sent Events (SSE) streaming endpoint answering questions regarding column skewness, outlier clusters, statistical anomalies, or correlation drivers.",
    headers: {
      "Content-Type": "application/json",
      "Accept": "text/event-stream"
    },
    curlExample: `curl -N -X POST https://getreport.onrender.com/api/jobs/job_9481ad2b/chat/stream \\
  -H "Content-Type: application/json" \\
  -d '{"query": "Why did the validity score drop in column transaction_date?"}'`,
    pythonExample: `import requests

url = "https://getreport.onrender.com/api/jobs/job_9481ad2b/chat/stream"
res = requests.post(url, json={"query": "Which columns have the highest null rate?"}, stream=True)

for line in res.iter_lines():
    if line:
        print(line.decode("utf-8"))`,
    tsExample: `const response = await fetch("/api/jobs/job_9481ad2b/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ query: "Summarize dataset health." })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));
}`,
    requestBody: `{
  "query": "Which columns exhibit the strongest bivariate correlations?",
  "top_k": 3
}`,
    responseBody: `data: {"chunk": "Based on the correlation matrix, "}
data: {"chunk": "'amount' and 'tax_rate' show a high Pearson coefficient of r = 0.88 "}
data: {"chunk": "(p < 0.001). Conversely, 'user_age' exhibits near-zero correlation."}
data: {"done": true, "sources": [{"pillar": "stability", "metric": "correlation"}]}`
  },
  {
    id: "export-gx",
    category: "export",
    method: "GET",
    path: "/api/jobs/{task_id}/export-gx",
    title: "Great Expectations Suite Compilation",
    description: "Compiles all audited hygiene constraints (null bounds, schema expectations, value sets, date formats) into a production Great Expectations JSON suite.",
    curlExample: `curl -X GET https://getreport.onrender.com/api/jobs/job_9481ad2b/export-gx \\
  -o great_expectations_suite.json`,
    pythonExample: `import requests
import json

res = requests.get("https://getreport.onrender.com/api/jobs/job_9481ad2b/export-gx")
gx_suite = res.json()

with open("gx_suite.json", "w") as f:
    json.dump(gx_suite, f, indent=2)
print("Saved GX Suite with", len(gx_suite["expectations"]), "expectations")`,
    tsExample: `const res = await fetch("/api/jobs/job_9481ad2b/export-gx");
const gxSuite = await res.json();
console.log("Generated GX Suite:", gxSuite.expectation_suite_name);`,
    responseBody: `{
  "expectation_suite_name": "getreport_audit_job_9481ad2b",
  "ge_cloud_id": null,
  "expectations": [
    {
      "expectation_type": "expect_column_values_to_not_be_null",
      "kwargs": { "column": "tx_id" }
    },
    {
      "expectation_type": "expect_column_values_to_be_between",
      "kwargs": { "column": "amount", "min_value": 0.0, "max_value": 150000.0 }
    },
    {
      "expectation_type": "expect_column_values_to_be_in_set",
      "kwargs": { "column": "category", "value_set": ["Retail", "Tech", "Food", "Services"] }
    }
  ]
}`
  },
  {
    id: "export-report",
    category: "export",
    method: "GET",
    path: "/api/jobs/{task_id}/report & /api/jobs/{task_id}/export/{format}",
    title: "Multi-Format PDF & Dataset Export Engine",
    description: "Downloads the compiled Typst/ReportLab PDF dossier via /api/jobs/{task_id}/report, or exports cleaned data and standalone HTML briefings via /api/jobs/{task_id}/export/{format} (csv, parquet, excel, xlsx, or html).",
    curlExample: `curl -X GET https://getreport.onrender.com/api/jobs/job_9481ad2b/report \\
  -o executive_audit_report.pdf`,
    pythonExample: `import requests

res = requests.get("https://getreport.onrender.com/api/jobs/job_9481ad2b/export/xlsx")
with open("cleaned_audit.xlsx", "wb") as f:
    f.write(res.content)
print("Exported Excel dossier successfully")`,
    tsExample: `const pdfRes = await fetch("/api/jobs/job_9481ad2b/report");
const pdfBlob = await pdfRes.blob();
const format = "xlsx";
const dataRes = await fetch(\`/api/jobs/job_9481ad2b/export/\${format}\`);
const blob = await dataRes.blob();
const downloadUrl = window.URL.createObjectURL(blob);
const a = document.createElement("a");
a.href = downloadUrl;
a.download = \`cleaned_audit.\${format}\`;
a.click();`,
    responseBody: `// Binary file stream returned with Content-Disposition attachment:
Content-Type: application/pdf | text/html | text/csv | application/vnd.openxmlformats-officedocument.spreadsheetml.sheet | application/octet-stream`
  }
];

const SECTIONS = [
  { id: "supported-formats", title: "Ingestion & Formats" },
  { id: "confidence-scoring", title: "Confidence Scoring" },
  { id: "issue-dag", title: "Transformation DAG" },
  { id: "duckdb-sql", title: "DuckDB & BI Studio" },
  { id: "api-endpoints", title: "REST API Reference" },
  { id: "security", title: "Security & Sandboxing" }
];

export const Documentation = () => {
  const { toast } = useToast();
  const copyTimer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => () => clearTimeout(copyTimer.current), []);
  const [activeSection, setActiveSection] = useState<string>("supported-formats");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedCategory, setSelectedCategory] = useState<string>("all");

  useEffect(() => {
    document.title = "Developer Documentation & Technical Reference | GetReport";
  }, []);

  // Active section scroll spy via IntersectionObserver
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setActiveSection(entry.target.id);
          }
        });
      },
      {
        rootMargin: "-20% 0px -70% 0px",
        threshold: 0
      }
    );

    SECTIONS.forEach(({ id }) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });

    return () => observer.disconnect();
  }, []);

  const handleCopy = async (text: string, identifier: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      clearTimeout(copyTimer.current);
      setCopiedKey(identifier);
      toast({ title: "Copied", description: label + " copied to the clipboard." });
      copyTimer.current = setTimeout(() => setCopiedKey(null), 2000);
    } catch {
      toast({ title: "Copy unavailable", description: "Select and copy the example manually.", variant: "destructive" });
    }
  };

  const filteredEndpoints = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return API_ENDPOINTS.filter((ep) => {
      const matchesCategory = selectedCategory === "all" || ep.category === selectedCategory;
      const matchesSearch = 
        ep.path.toLowerCase().includes(query) ||
        ep.title.toLowerCase().includes(query) ||
        ep.description.toLowerCase().includes(query);
      return matchesCategory && matchesSearch;
    });
  }, [searchQuery, selectedCategory]);

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="product-page flex-1" data-product-page="docs">
        <header className="product-masthead">
          <div className="site-container product-masthead-inner">
            <div>
              <p className="page-eyebrow">Documentation</p>
              <h1 className="product-title">GetReport technical reference</h1>
              <p className="product-description">Read how ingestion, confidence scores, transformations, and the analysis engines work. Find request and response examples in the REST API reference.</p>
            </div>
            <div className="product-surface p-4 sm:p-5">
              <label htmlFor="endpoint-search" className="text-sm font-semibold">Find an API endpoint</label>
              <div className="relative mt-2">
                <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
                <Input id="endpoint-search" type="search" placeholder="Search by name or path" value={searchQuery}
                  onChange={(event) => setSearchQuery(event.target.value)} className="h-11 pl-9" />
              </div>
              <a href="#api-endpoints" className="editorial-link mt-2">Browse the API reference <ArrowRight aria-hidden="true" /></a>
            </div>
          </div>
        </header>

        <div className="site-container product-section grid items-start gap-7 lg:grid-cols-[14.5rem_minmax(0,1fr)] lg:gap-12">
          <aside className="product-doc-sidebar space-y-5 lg:sticky">
            <nav aria-labelledby="reference-index">
              <h2 id="reference-index" className="mb-3 text-sm font-bold">On this page</h2>
              <div className="product-index grid min-[360px]:grid-cols-2 lg:grid-cols-1">
                {SECTIONS.map(({ id, title }) => (
                  <a key={id} href={`#${id}`} aria-current={activeSection === id ? "location" : undefined}
                    onClick={() => setActiveSection(id)}>{title}</a>
                ))}
              </div>
            </nav>
            <details className="rounded-md border bg-secondary p-3">
              <summary className="min-h-7 cursor-pointer text-sm font-semibold">Runtime invariants</summary>
              <dl className="mt-2 space-y-2 text-xs">
                <div><dt className="text-muted-foreground">OLAP execution</dt><dd>DuckDB in-process</dd></div>
                <div><dt className="text-muted-foreground">Columnar parser</dt><dd>Polars v1.x (SIMD)</dd></div>
                <div><dt className="text-muted-foreground">Memory sandboxing</dt><dd>Ephemeral storage</dd></div>
                <div><dt className="text-muted-foreground">Report engine</dt><dd>WeasyPrint PDF</dd></div>
              </dl>
            </details>
            <Link to="/workspace" className="editorial-link">Open workspace <ArrowRight aria-hidden="true" /></Link>
          </aside>

          <div className="docs-reference min-w-0 space-y-8 sm:space-y-12">
              <section id="supported-formats" className="space-y-5 scroll-mt-4">
                <div className="flex items-center gap-3 pb-3 border-b border-border">

                  <div>
                    <h2 className="section-title">
                      Ingestion Engine &amp; Supported Formats
                    </h2>
                    <p className="text-xs sm:text-sm text-muted-foreground font-sans">
                      Hardware-accelerated binary streaming with automatic dialect resolution.
                    </p>
                  </div>
                </div>

                <div className="divide-y rounded-lg border bg-card">
                  {[
                    {
                      format: "CSV & TSV Streaming",
                      engine: "Polars ChunkedArray",
                      desc: "Samples up to 10,000 rows to auto-detect delimiters (, ; \\t |), handling Latin-1, CP1252, and UTF-8 with zero BOM panics.",
                      throughput: "Up to 1.2 GB/sec",
                      memory: "12MB vs 160MB in Pandas"
                    },
                    {
                      format: "Excel (.xlsx, .xls)",
                      engine: "calamine Rust Parser",
                      desc: "Bypasses standard Python XML DOM overhead via native Rust calamine routines, enforcing zip-bomb decompression protection.",
                      throughput: "14x faster than openpyxl",
                      memory: "Streaming worksheet reader"
                    },
                    {
                      format: "Apache Parquet",
                      engine: "Native Zero-Copy Arrow",
                      desc: "Direct memory-mapped projection pushdown. Reads only requested schema columns directly into in-memory buffers.",
                      throughput: "Sub-5ms columnar scans",
                      memory: "Exact zero-copy pointer pass"
                    },
                    {
                      format: "JSON Lines (.jsonl)",
                      engine: "Schema Unification",
                      desc: "Streamed row-by-row ndjson parsing with automated schema leveling, nested key extraction, and null coalescing.",
                      throughput: "High-density event logs",
                      memory: "Streaming backpressure buffer"
                    }
                  ].map((item) => (
                    <article key={item.format} className="grid gap-3 p-4 sm:p-5 md:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
                      <div>
                        <h3 className="text-sm font-bold">{item.format}</h3>
                        <p className="mt-1 font-mono text-xs text-muted-foreground">{item.engine}</p>
                      </div>
                      <div>
                        <p className="text-sm leading-relaxed text-muted-foreground">{item.desc}</p>
                        <dl className="mt-3 grid grid-cols-2 gap-2 text-xs">
                          <div><dt className="text-muted-foreground">Throughput</dt><dd className="mt-1 font-mono">{item.throughput}</dd></div>
                          <div><dt className="text-muted-foreground">Footprint</dt><dd className="mt-1 font-mono">{item.memory}</dd></div>
                        </dl>
                      </div>
                    </article>
                  ))}
                </div>

                {/* Example Ingestion Code Snippet */}
                <div className="rounded-lg border bg-card">
                  <div className="rounded-lg bg-card p-4 sm:p-5 space-y-3 font-mono text-xs dark:border-transparent">
                    <div className="flex items-center justify-between text-muted-foreground pb-2 border-b border-border">
                      <span className="font-bold text-foreground flex items-center gap-2">
                        <Terminal className="h-3.5 w-3.5 text-success" />
                        <span>Polars Streaming Buffer Implementation</span>
                      </span>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => handleCopy(`import polars as pl

# Zero-copy memory-mapped ingestion with robust dialect detection
df = pl.read_csv(
    file_buffer,
    infer_schema_length=10000,
    try_parse_dates=True,
    truncate_ragged_lines=False,
    ignore_errors=False
)
print(f"Ingested {df.height} rows across {df.width} columns")`, "snippet_ingest", "Code")}
                        className="h-7 px-2 font-mono text-[11px] gap-1.5 text-muted-foreground hover:text-foreground bg-secondary hover:bg-accent border border-border dark:bg-transparent dark:border-transparent rounded"
                      >
                        {copiedKey === "snippet_ingest" ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
                        <span>{copiedKey === "snippet_ingest" ? "Copied" : "Copy"}</span>
                      </Button>
                    </div>
                    <pre className="product-code" tabIndex={0}>
                      <code>{`import polars as pl

# Zero-copy memory-mapped ingestion with robust dialect detection
df = pl.read_csv(
    file_buffer,
    infer_schema_length=10000,
    try_parse_dates=True,
    truncate_ragged_lines=False,
    ignore_errors=False
)
print(f"Ingested {df.height} rows across {df.width} columns")`}</code>
                    </pre>
                  </div>
                </div>
              </section>

              {/* SECTION 2: Confidence Scoring Algorithm */}
              <section id="confidence-scoring" className="space-y-5 scroll-mt-4">
                <div className="flex items-center gap-3 pb-3 border-b border-border">

                  <div>
                    <h2 className="section-title">
                      Mathematical Confidence Scoring Engine
                    </h2>
                    <p className="text-xs sm:text-sm text-muted-foreground font-sans">
                      Formulation across 4 orthogonal data quality dimensions with letter-grade calibration.
                    </p>
                  </div>
                </div>

                {/* Mathematical Formula Card */}
                <div className="rounded-lg border bg-card">
                  <div className="rounded-lg bg-card p-5 sm:p-6 space-y-4">
                    <div className="p-3.5 bg-success/10 rounded-xl border border-success/40 font-mono text-xs sm:text-sm text-success font-semibold">
                      <code>Score = (Completeness × 0.35) + (Consistency × 0.25) + (Validity × 0.25) + (Stability × 0.15)</code>
                    </div>

                    <p className="text-xs text-muted-foreground font-sans leading-relaxed">
                      Every ingested column is assigned a score from 0.0 to 100.0 based on rigorous statistical heuristics. Weights strictly sum to 1.0, penalizing masking sentinels, format drift, and outlier dispersion.
                    </p>

                    {/* 4 Pillars Detailed Grid */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 pt-2">
                      {[
                        {
                          title: "1. Completeness (Weight: 35%)",
                          color: "emerald",
                          desc: "Penalizes null occurrences, whitespace-only cells, and masked sentinel NaN strings (e.g., 'N/A', 'null', '-999', 'UNKNOWN', 'None').",
                          metric: "Null Rate & Masked Sentinels"
                        },
                        {
                          title: "2. Consistency (Weight: 25%)",
                          color: "blue",
                          desc: "Measures data type homogeneity, datetime format alignment (ISO-8601 vs mixed formats), and casing variances across text fields.",
                          metric: "Type Purity & Format Variance"
                        },
                        {
                          title: "3. Validity (Weight: 25%)",
                          color: "amber",
                          desc: "Checks values against strict business rules, postal codes, positive currency constraints, email syntax, and Benford's Law distribution.",
                          metric: "Boundary & Rule Adherence"
                        },
                        {
                          title: "4. Stability (Weight: 15%)",
                          color: "purple",
                          desc: "Scans for zero-variance constant variables, kurtosis dispersion tails, Population Stability Index (PSI), and segment drift.",
                          metric: "Dispersion & Drift Index"
                        }
                      ].map((pillar) => (
                        <div key={pillar.title} className="p-3.5 rounded-xl bg-muted border border-border space-y-1.5">
                          <span className="font-mono text-xs font-bold text-foreground block">
                            {pillar.title}
                          </span>
                          <p className="text-[11px] text-muted-foreground font-sans leading-relaxed">
                            {pillar.desc}
                          </p>
                          <div className="pt-1">
                            <span className="text-[10px] font-mono text-muted-foreground uppercase">Audit Target: </span>
                            <span className="text-[10px] font-mono text-foreground">{pillar.metric}</span>
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Grade Threshold Calibration */}
                    <div className="pt-3 border-t border-border">
                      <span className="text-xs font-mono font-bold text-foreground block mb-2 uppercase tracking-wider">
                        Confidence Letter Grade Scale
                      </span>
                      <div className="grid grid-cols-2 gap-2 text-center sm:grid-cols-5 font-mono text-xs">
                        <div className="p-2 rounded-lg bg-success/10 border border-success/40 text-success dark:bg-success/10">
                          <span className="font-bold text-sm block">A</span>
                          <span className="text-[10px] text-muted-foreground">90 - 100%</span>
                        </div>
                        <div className="p-2 rounded-lg bg-brand/10 border border-brand/40 text-brand">
                          <span className="font-bold text-sm block">B</span>
                          <span className="text-[10px] text-muted-foreground">80 - 89%</span>
                        </div>
                        <div className="p-2 rounded-lg bg-warning/10 border border-warning/40 text-warning dark:bg-warning/10">
                          <span className="font-bold text-sm block">C</span>
                          <span className="text-[10px] text-muted-foreground">70 - 79%</span>
                        </div>
                        <div className="p-2 rounded-lg bg-warning/10 border border-warning/40 text-warning dark:bg-warning/10">
                          <span className="font-bold text-sm block">D</span>
                          <span className="text-[10px] text-muted-foreground">60 - 69%</span>
                        </div>
                        <div className="p-2 rounded-lg bg-destructive/10 border border-destructive/40 text-destructive dark:bg-destructive/10">
                          <span className="font-bold text-sm block">F</span>
                          <span className="text-[10px] text-muted-foreground">&lt; 60%</span>
                        </div>
                      </div>
                    </div>

                  </div>
                </div>
              </section>

              {/* SECTION 3: Transformation DAG & Issue Ledger */}
              <section id="issue-dag" className="space-y-5 scroll-mt-4">
                <div className="flex items-center gap-3 pb-3 border-b border-border">

                  <div>
                    <h2 className="section-title">
                      Issue Ledger &amp; Remediation Transformation DAG
                    </h2>
                    <p className="text-xs sm:text-sm text-muted-foreground font-sans">
                      Automated audit with human-in-the-loop decision locking across 9 structural categories.
                    </p>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                  {[
                    { name: "Exact & PK Duplicates", fix: "Polars unique() deduplication", code: "df.unique(subset=['id'])" },
                    { name: "Currency Strings", fix: "Strip symbols & cast to Float64", code: "pl.col('amt').str.replace(r'[$€,]', '')" },
                    { name: "Extreme Outliers", fix: "Winsorization at 1st/99th percentiles", code: "pl.col('val').clip(p01, p99)" },
                    { name: "Contextual Missing", fix: "Domain-aware median/mode imputation", code: "pl.col('x').fill_null(strategy='median')" },
                    { name: "Constant Variables", fix: "Zero-variance feature isolation", code: "drop_columns([zero_variance_cols])" },
                    { name: "Mixed Date Encodings", fix: "Chronological ISO-8601 normalization", code: "pl.col('dt').str.to_datetime()" },
                    { name: "Masked Sentinels", fix: "Replace '-999', 'N/A' with true nulls", code: "pl.when().then(None).otherwise()" },
                    { name: "Whitespace Padding", fix: "Trim leading/trailing Unicode spaces", code: "pl.col('txt').str.strip_chars()" },
                    { name: "Inconsistent Casing", fix: "Standardize titlecase or lowercase", code: "pl.col('cat').str.to_lowercase()" }
                  ].map((issue) => (
                    <div key={issue.name} className="p-3.5 rounded-xl bg-card border border-border space-y-1.5 hover:border-border transition-all">
                      <div className="flex items-center gap-1.5">
                        <CheckCircle2 className="h-3.5 w-3.5 text-success shrink-0" />
                        <span className="font-bold text-foreground text-xs font-sans">{issue.name}</span>
                      </div>
                      <p className="text-[11px] text-muted-foreground font-sans leading-tight">{issue.fix}</p>
                      <code className="text-[10px] font-mono text-muted-foreground block truncate pt-1">{issue.code}</code>
                    </div>
                  ))}
                </div>
              </section>

              {/* SECTION 4: DuckDB In-Process SQL Lab & BI Studio */}
              <section id="duckdb-sql" className="space-y-5 scroll-mt-4">
                <div className="flex items-center gap-3 pb-3 border-b border-border">

                  <div>
                    <h2 className="section-title">
                      In-Process DuckDB SQL Lab &amp; BI Studio
                    </h2>
                    <p className="text-xs sm:text-sm text-muted-foreground font-sans">
                      Sub-millisecond analytical query execution with zero container disk writes.
                    </p>
                  </div>
                </div>

                <div className="rounded-lg border bg-card">
                  <div className="rounded-lg bg-card p-5 sm:p-6 space-y-4 text-xs font-mono dark:border-transparent">

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="space-y-2">
                        <span className="font-bold text-foreground font-sans text-sm block">
                          Engine Invariants &amp; Security
                        </span>
                        <ul className="space-y-1.5 text-muted-foreground font-sans text-xs">
                          <li className="flex items-start gap-2">
                            <Check className="h-3.5 w-3.5 text-success shrink-0 mt-0.5" />
                            <span><strong>Zero-Copy Parquet:</strong> Uses Apache Arrow memory tables to query datasets without serializing to disk.</span>
                          </li>
                          <li className="flex items-start gap-2">
                            <Check className="h-3.5 w-3.5 text-success shrink-0 mt-0.5" />
                            <span><strong>C++ Engine Sandbox:</strong> Sets <code>enable_external_access = false</code> to block filesystem access.</span>
                          </li>
                          <li className="flex items-start gap-2">
                            <Check className="h-3.5 w-3.5 text-success shrink-0 mt-0.5" />
                            <span><strong>Strict Read-Only:</strong> Blocks DDL, DML, statement chaining, and dangerous table functions.</span>
                          </li>
                        </ul>
                      </div>

                      <div className="space-y-2">
                        <span className="font-bold text-foreground font-sans text-sm block">
                          Jinja Parameter Binding
                        </span>
                        <p className="text-muted-foreground font-sans text-xs leading-relaxed">
                          Safe mustache parameter replacement (<code>{'{{ param_name }}'}</code>) transforms template placeholders into positional SQL parameters to prevent SQL injection.
                        </p>
                        <div className="p-2.5 bg-muted rounded-xl border border-border text-[11px] text-foreground">
                          <code>SELECT * FROM dataset WHERE department = &#123;&#123; dept &#125;&#125;</code>
                        </div>
                      </div>
                    </div>

                  </div>
                </div>
              </section>



            <section id="api-endpoints" className="scroll-mt-4 space-y-4" aria-labelledby="endpoint-heading">
              <header className="border-b pb-3">
                <h2 id="endpoint-heading" className="section-title">REST API reference</h2>
                <p className="mt-2 text-sm text-muted-foreground">JSON and server-sent event endpoints for programmatic audits.</p>
              </header>
              <div className="flex flex-wrap gap-2" role="group" aria-label="Endpoint category">
                {[
                  ["all", "All endpoints"], ["ingestion", "Ingestion"], ["audit", "Report audit"],
                  ["duckdb", "DuckDB SQL"], ["analytics", "BI explore"], ["companion", "RAG stream"], ["export", "Exports"],
                ].map(([id, label]) => (
                  <button type="button" className="product-filter" key={id} aria-pressed={selectedCategory === id}
                    onClick={() => setSelectedCategory(id)}>{label}</button>
                ))}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <p className="text-muted-foreground" role="status">{filteredEndpoints.length} {filteredEndpoints.length === 1 ? "endpoint" : "endpoints"}</p>
                {(searchQuery || selectedCategory !== "all") && (
                  <button type="button" className="editorial-link" onClick={() => { setSearchQuery(""); setSelectedCategory("all"); }}>Clear filters</button>
                )}
              </div>
              {filteredEndpoints.length === 0 && <p className="rounded-md border bg-card p-4 text-sm">No endpoints match your search. Try a different name, path, or category.</p>}
              <div className="border-t">
                {filteredEndpoints.map((ep) => {
                  const snippets = [
                    { id: "curl", label: "cURL", content: ep.curlExample },
                    { id: "python", label: "Python", content: ep.pythonExample },
                    { id: "ts", label: "TypeScript", content: ep.tsExample },
                    { id: "response", label: "JSON Schema", content: ep.responseBody },
                  ];
                  return (
                    <details key={ep.id} className="product-endpoint border-b">
                      <summary className="cursor-pointer py-3.5">
                        <span className="inline-flex max-w-[calc(100%-1.25rem)] flex-wrap items-baseline gap-x-2 gap-y-1 align-middle">
                          <span className="font-mono text-xs font-bold text-brand">{ep.method}</span>
                          <code className="break-all text-xs font-semibold sm:text-sm">{ep.path}</code>
                          <span className="text-xs text-muted-foreground">{ep.title}</span>
                        </span>
                      </summary>
                      <div className="min-w-0 space-y-3 pb-4">
                        <p className="text-sm leading-relaxed text-muted-foreground">{ep.description}</p>
                        <Tabs defaultValue="curl" className="product-tabs min-w-0">
                          <TabsList aria-label={`${ep.title} examples`} className="flex h-auto flex-wrap justify-start gap-1 bg-transparent p-0">
                            {snippets.map(({ id, label }) => <TabsTrigger key={id} value={id}>{label}</TabsTrigger>)}
                          </TabsList>
                          {snippets.map(({ id, label, content }) => {
                            const key = `${ep.id}:${id}`;
                            return (
                              <TabsContent key={id} value={id} className="rounded-lg border bg-secondary">
                                <div className="flex items-center justify-between gap-2 border-b px-3 py-1.5 text-xs text-muted-foreground">
                                  <span>{label}</span>
                                  <Button variant="ghost" size="sm" onClick={() => void handleCopy(content, key, label)}>
                                    {copiedKey === key ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
                                    {copiedKey === key ? "Copied" : "Copy"}
                                  </Button>
                                </div>
                                <pre className="product-code rounded-none border-0" tabIndex={0} aria-label={`${label} example`}><code>{content}</code></pre>
                              </TabsContent>
                            );
                          })}
                        </Tabs>
                      </div>
                    </details>
                  );
                })}
              </div>
            </section>
              <section id="security" className="space-y-5 scroll-mt-4">
                <div className="flex items-center gap-3 pb-3 border-b border-border">

                  <div>
                    <h2 className="section-title">
                      Architecture Invariants &amp; Security Compliance
                    </h2>
                    <p className="text-xs sm:text-sm text-muted-foreground font-sans">
                      Zero-retention ephemeral execution, AST dunder isolation, and privacy boundaries.
                    </p>
                  </div>
                </div>

                <div className="rounded-lg border bg-card">
                  <div className="rounded-lg bg-card overflow-hidden divide-y divide-border text-xs font-mono dark:border-transparent">
                    {[
                      { param: "Storage Architecture", detail: "100% In-Memory RAM Buffers. Zero bytes persisted to permanent disk drives." },
                      { param: "Session Lifetime", detail: "Automatic garbage collection and memory un-registration after 60 minutes of inactivity." },
                      { param: "C++ Engine Isolation", detail: "DuckDB configured with SET enable_external_access = false blocking all socket and local file IO." },
                      { param: "Python AST Sandboxing", detail: "Enforces strict AST parsing blocking all dunder attributes (__class__, __subclasses__, __globals__)." },
                      { param: "Transit Encryption", detail: "TLS 1.3 enforced with strict HSTS (Strict-Transport-Security: max-age=63072000)." },
                      { param: "Content Security Policy", detail: "Strict CSP with script-src 'self' and frame-ancestors 'none' preventing iframe clickjacking." },
                      { param: "Rate Limiting", detail: "Token-bucket sliding window: 60 uploads/minute per source IP address with 429 throttling." },
                      { param: "LLM Privacy Boundary", detail: "Raw data records strictly excluded from external prompts. Only statistical schemas are analyzed." }
                    ].map((row) => (
                      <div key={row.param} className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 hover:bg-accent transition-colors">
                        <span className="font-bold text-foreground font-sans text-xs">{row.param}:</span>
                        <span className="text-muted-foreground text-[11px] sm:text-right max-w-md">{row.detail}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </section>
          </div>
        </div>
        <CtaBanner title="Put the reference into practice" description="Start an audit in the workspace or use the API examples above." />
      </main>
      <Footer />
    </div>
  );
};

export default Documentation;
