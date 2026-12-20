import { useState } from "react";
import { ArrowDown, ArrowRight, ChevronLeft, ChevronRight } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { CtaBanner } from "@/components/CtaBanner";

interface PipelineStep {
  id: string;
  stepNum: string;
  title: string;
  fullDesc: string;
  badge: string;
  codeSnippet: string;
  codeLanguage: string;
  reasoningLogs: string[];
  specs: { label: string; value: string }[];
}

const pipelineSteps: PipelineStep[] = [
  {
    id: "ingest",
    stepNum: "01",
    title: "Polars zero-copy ingestion",
    fullDesc: "When a file is uploaded, the engine memory-maps the raw binary directly into Polars ChunkedArrays. It samples the first 1,000 lines to resolve CSV delimiters, UTF-8/CP1252 encodings, and infers strict Arrow data types without touching disk storage.",
    badge: "SUB-50MS STREAMING",
    codeLanguage: "python",
    codeSnippet: `import polars as pl

# Zero-copy memory-mapped ingestion with schema inference
df = pl.read_csv(
    file_buffer,
    infer_schema_length=10000,
    try_parse_dates=True,
    truncate_ragged_lines=False,
    ignore_errors=False
)
# Memory footprint: 12MB RAM vs 148MB in Pandas`,
    reasoningLogs: [
      "Detected CSV delimiter: ',' (confidence 99.8%)",
      "Encoding validated: UTF-8 with no byte-order mark (BOM)",
      "Inferred 14 columns: 6 Int64, 4 Float64, 2 Utf8, 2 Date32"
    ],
    specs: [
      { label: "Supported Formats", value: "CSV, XLSX, Parquet, TSV, JSONL" },
      { label: "Memory Retention", value: "0 bytes saved to disk" },
      { label: "Chunk Batch Size", value: "64,000 rows/vector" }
    ]
  },
  {
    id: "hygiene",
    stepNum: "02",
    title: "Data quality audit and issue ledger",
    fullDesc: "Every column is scanned across 4 mathematical dimensions: Completeness (35%), Consistency (25%), Validity (25%), and Stability (15%). Identified quality flags are placed in the Issue Ledger where users can approve, reject, or customize transformations.",
    badge: "A-F CONFIDENCE SCORING",
    codeLanguage: "python",
    codeSnippet: `# Quality scoring & transformation DAG execution
confidence_score = (
    completeness * 0.35 +
    consistency  * 0.25 +
    validity     * 0.25 +
    stability    * 0.15
)

# Apply approved Issue Ledger transformations
if user_decisions["col_amount"] == "approve":
    df = df.with_columns(
        pl.col("amount").str.replace_all(r"[$]", "").cast(pl.Float64)
    )`,
    reasoningLogs: [
      "Flagged 42 string values with currency prefixes in 'amount' column",
      "Detected 14 duplicate rows sharing identical primary keys",
      "Calculated dataset health index: 92.4% (Grade A-)"
    ],
    specs: [
      { label: "Issue Categories", value: "9 structural checks" },
      { label: "DAG Reversibility", value: "100% auditable" },
      { label: "Audit Resolution", value: "Column & row-level" }
    ]
  },
  {
    id: "stats",
    stepNum: "03",
    title: "Statistical tests and drift checks",
    fullDesc: "Computes Pearson and Spearman correlation matrices, Variance Inflation Factors (VIF > 5.0) for redundant variables, and Kolmogorov-Smirnov tests for drift across time segments.",
    badge: "MULTIVARIATE RIGOR",
    codeLanguage: "python",
    codeSnippet: `from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Multivariate VIF calculation to detect predictor redundancy
vif_scores = {
    col: variance_inflation_factor(numeric_matrix, i)
    for i, col in enumerate(numeric_cols)
}
# Pairwise correlation thresholding (|r| > 0.70)
corr_matrix = df.select(numeric_cols).corr()`,
    reasoningLogs: [
      "VIF check passed: all predictors VIF < 4.2 (no severe multicollinearity)",
      "High correlation detected between 'unit_price' and 'total_cost' (r = 0.94)",
      "No significant chronological drift detected across Q1-Q4 segments"
    ],
    specs: [
      { label: "Correlation Type", value: "Pearson & Spearman" },
      { label: "Multicollinearity", value: "VIF Threshold: 5.0" },
      { label: "Drift Metric", value: "KS 2-sample p < 0.05" }
    ]
  },
  {
    id: "rag",
    stepNum: "04",
    title: "Domain classification and insight synthesis",
    fullDesc: "Classifies column names into business domains such as Retail, SaaS, or Healthcare. Aggregated metrics are sent to a language model to generate executive summaries without sending raw records.",
    badge: "EPHEMERAL AI SYNTHESIS",
    codeLanguage: "json",
    codeSnippet: `// RAG payload format (Confidential: Zero raw rows transmitted)
{
  "domain": "Sales & E-Commerce",
  "rows": 14200,
  "columns_audited": 12,
  "dataset_health_score": 94.2,
  "key_findings": [
    "Peak transaction volume occurs between 18:00 - 21:00 UTC",
    "Return rate anomaly of 8.4% concentrated in Category B"
  ]
}`,
    reasoningLogs: [
      "Domain inferred: 'Sales & E-Commerce' (taxonomy match 96.4%)",
      "Generated 4 executive risk summaries with statistical citations",
      "Verified zero PII payload dispatch before external API invocation"
    ],
    specs: [
      { label: "LLM Providers", value: "Gemini 2.5 Flash / OpenRouter" },
      { label: "Deterministic Fallback", value: "100% offline rule engine" },
      { label: "PII Shield", value: "Raw records omitted" }
    ]
  },
  {
    id: "pdf",
    stepNum: "05",
    title: "PDF report compilation",
    fullDesc: "Compiles findings into a PDF using WeasyPrint. The document includes Matplotlib correlation charts, summary metrics, column scorecards, and an SHA-256 verification receipt.",
    badge: "WEASYPRINT PRINT ENGINE",
    codeLanguage: "python",
    codeSnippet: `import weasyprint

# High-fidelity PDF rendering with cached CSS layout
html_document = render_template(
    "audit_report.html",
    metadata=dataset_metadata,
    confidence_ledger=confidence_data,
    charts=matplotlib_base64_gallery
)

pdf_bytes = weasyprint.HTML(string=html_document).write_pdf(
    stylesheets=["report_print_styles.css"],
    optimize_size=('fonts', 'images')
)`,
    reasoningLogs: [
      "Rendered 4 Matplotlib charts at 300 DPI vector clarity",
      "Embedded complete transformation ledger and audit receipts",
      "PDF compiled in 1.4s (filesize: 420 KB)"
    ],
    specs: [
      { label: "Print Standard", value: "CSS Paged Media Module 3" },
      { label: "Visual DPI", value: "300 DPI vector charts" },
      { label: "Export Formats", value: "PDF, Parquet, CSV, HTML" }
    ]
  }
];


const invariants = [
  { title: "Zero disk storage", description: "The pipeline processes raw data in memory. Session cleanup clears temporary buffers." },
  { title: "Deterministic seeds", description: "Statistical sample approximations use fixed random seeds so audit scores can be reproduced." },
  { title: "Reversible DAGs", description: "The Issue Ledger records transformation lineage so you can inspect the source and remediated states." },
  { title: "Confidential RAG", description: "The language model receives aggregate metrics such as mean, count, and VIF. Raw patient and customer rows stay out of prompts." },
];

export const HowItWorks = () => {
  const [activeIndex, setActiveIndex] = useState(0);
  const active = pipelineSteps[activeIndex];

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="product-page flex-1" data-product-page="workflow">
        <header className="product-masthead">
          <div className="site-container product-masthead-inner">
            <div>
              <p className="page-eyebrow">How it works</p>
              <h1 className="product-title">Follow the data from upload to report.</h1>
              <p className="product-description">Explore what each stage does, the decisions you can review, and what the pipeline records for your audit.</p>
              <a href="#pipeline" className="editorial-link mt-4">Explore the pipeline <ArrowDown aria-hidden="true" /></a>
            </div>
            <div className="product-surface p-5 sm:p-6">
              <h2 className="text-base font-bold">Review before applying changes</h2>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground">The issue ledger records the proposed fixes and the decisions you make before analysis continues.</p>
              <Link className="editorial-link mt-2" to="/documentation#issue-dag">Read about the issue ledger <ArrowRight aria-hidden="true" /></Link>
            </div>
          </div>
        </header>

        <section id="pipeline" aria-label="Pipeline stage explorer" className="site-container product-section grid items-start gap-6 lg:grid-cols-[minmax(15rem,1fr)_minmax(0,2.25fr)]">
          <div>
            <h2 className="section-title mb-4">Pipeline stages</h2>
            <ol className="product-stage-list hidden lg:block">
              {pipelineSteps.map(({ id, title, stepNum }, index) => (
                <li key={id} className="border-b">
                  <button type="button" aria-pressed={index === activeIndex} aria-controls="stage-detail"
                    className="product-stage-trigger flex min-h-12 w-full items-center gap-3 px-3 py-2 text-left text-sm font-semibold"
                    onClick={() => setActiveIndex(index)}>
                    <span className="shrink-0 font-mono text-xs text-brand">{stepNum}</span>
                    <span>{title}</span>
                  </button>
                </li>
              ))}
            </ol>
            <label className="block text-sm font-semibold lg:hidden">
              Select a stage
              <select value={activeIndex} onChange={(event) => setActiveIndex(Number(event.target.value))}
                className="mt-2 block h-11 w-full rounded-md border border-input bg-card px-3 text-sm">
                {pipelineSteps.map(({ id, title, stepNum }, index) => (
                  <option key={id} value={index}>{stepNum} · {title}</option>
                ))}
              </select>
            </label>
          </div>

          <article id="stage-detail" className="product-surface min-w-0 p-4 sm:p-6" aria-labelledby="stage-title">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-brand">
              <span>Stage {activeIndex + 1} of {pipelineSteps.length}</span>
              <span>{active.badge}</span>
            </div>
            <h3 className="mt-2 text-2xl font-bold tracking-tight" id="stage-title" aria-live="polite">{active.title}</h3>
            <p key={active.id} className="product-description product-reveal mt-2 text-sm">{active.fullDesc}</p>

            <dl className="my-5 border-y">
              {active.specs.map(({ label, value }) => (
                <div key={label} className="grid gap-1 border-b py-2.5 text-sm last:border-0 sm:grid-cols-2 sm:gap-3">
                  <dt className="text-muted-foreground">{label}</dt>
                  <dd className="font-semibold">{value}</dd>
                </div>
              ))}
            </dl>

            <details open className="border-b pb-4">
              <summary className="min-h-8 cursor-pointer text-sm font-semibold">Implementation example <span className="ml-1 font-mono text-xs font-normal text-muted-foreground">{active.codeLanguage}</span></summary>
              <pre className="product-code" tabIndex={0} aria-label="Implementation example"><code>{active.codeSnippet}</code></pre>
            </details>
            <details className="border-b py-3">
              <summary className="min-h-7 cursor-pointer text-sm font-semibold">Example execution trace</summary>
              <ol className="mt-2 list-inside list-disc space-y-2 break-words text-sm text-muted-foreground">
                {active.reasoningLogs.map((entry) => <li key={entry}>{entry}</li>)}
              </ol>
            </details>

            <div className="mt-5 flex flex-wrap justify-between gap-2">
              <Button variant="outline" disabled={activeIndex === 0} onClick={() => setActiveIndex(activeIndex - 1)}>
                <ChevronLeft aria-hidden="true" /> Previous
              </Button>
              <Button disabled={activeIndex === pipelineSteps.length - 1} onClick={() => setActiveIndex(activeIndex + 1)}>
                Next stage <ChevronRight aria-hidden="true" />
              </Button>
            </div>
          </article>
        </section>

        <div className="product-band">
          <section className="site-container product-split product-section" aria-labelledby="safeguards">
            <h2 id="safeguards" className="section-title">Pipeline safeguards</h2>
            <div>
              {invariants.map(({ title, description }) => (
                <article className="product-record" key={title}>
                  <h3 className="font-semibold">{title}</h3>
                  <p>{description}</p>
                </article>
              ))}
            </div>
          </section>
        </div>
        <CtaBanner title="Try the pipeline yourself" description="Upload a file or start with a sample in the workspace." />
      </main>
      <Footer />
    </div>
  );
};

export default HowItWorks;
