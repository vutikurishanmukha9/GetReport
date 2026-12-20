import { useState } from "react";
import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { CtaBanner } from "@/components/CtaBanner";
import { ProductFaq } from "@/components/ProductFaq";

const getConfidenceGrade = (score: number) => {
  if (score >= 90) return { grade: "A", label: "Production Ready", color: "bg-success/10 text-success border-success/40 dark:bg-success/10" };
  if (score >= 80) return { grade: "B", label: "Minor Issues", color: "bg-success/10 text-success border-success/40 dark:bg-success/10" };
  if (score >= 70) return { grade: "C", label: "Needs Remediation", color: "bg-warning/10 text-warning border-warning/40 dark:bg-warning/10" };
  if (score >= 60) return { grade: "D", label: "High Risk", color: "bg-warning/10 text-warning border-warning/40 dark:bg-warning/10" };
  return { grade: "F", label: "Critical Anomalies", color: "bg-destructive/10 text-destructive border-destructive/40 dark:bg-destructive/10" };
};

const faqItems = [
  {
    question: "How does zero-copy ingestion work without saving files to disk?",
    answer: "GetReport processes data directly within ephemeral memory buffers. When you upload a CSV, XLSX, or Parquet file, the backend Polars engine parses and maps the binary into Apache Arrow ChunkedArrays in RAM. Zero intermediate tables or temp files are written to disk, and buffers are purged as soon as execution completes."
  },
  {
    question: "Can I export the approved transformations back to raw Python or SQL?",
    answer: "Yes. Every transformation you approve in the Issue Ledger is tracked in an auditable Directed Acyclic Graph (DAG). You can export the final cleaned dataset as Parquet, CSV, or an executable Python script with Polars commands that you can incorporate directly into existing ETL workflows."
  },
  {
    question: "How does the Ephemeral RAG companion answer questions without leaking private rows?",
    answer: "The RAG engine never transmits raw data rows or sensitive records to external language models. Instead, it computes and embeds aggregate statistical summaries, correlation matrices, schema metadata, and transformation logs in an in-memory vector index. Queries are resolved strictly against these statistical summaries."
  },
  {
    question: "What file formats and dataset sizes are supported?",
    answer: "GetReport supports CSV, TSV, XLSX, Parquet, and JSONL formats for both input and output. Thanks to the Polars multithreaded engine, datasets containing hundreds of thousands of rows stream and process in under 50 milliseconds."
  }
];


const dimensions = [
  { id: "completeness", label: "Completeness", weight: 35, description: "How many expected values are present." },
  { id: "consistency", label: "Consistency", weight: 25, description: "How uniformly values follow the same conventions." },
  { id: "validity", label: "Validity", weight: 25, description: "How often values satisfy their field’s rules." },
  { id: "stability", label: "Stability", weight: 15, description: "How consistently values behave across samples." },
] as const;

const presets = [
  { label: "Clean data", values: { completeness: 96, consistency: 92, validity: 88, stability: 94 } },
  { label: "Mixed schema", values: { completeness: 72, consistency: 68, validity: 75, stability: 70 } },
  { label: "Anomalous export", values: { completeness: 40, consistency: 50, validity: 45, stability: 35 } },
];

const capabilities = [
  { title: "Multi-dataset joins", description: "Merge up to five related datasets on shared keys with schema reconciliation and duplicate-key detection.", link: "/documentation#supported-formats" },
  { title: "VIF and statistical drift", description: "Use variance inflation factors to identify collinear predictors and flag drift across time partitions.", link: "/how-it-works" },
  { title: "Dataset question answering", description: "Ask about aggregate statistics, correlations, and transformation history through the ephemeral assistant.", link: "/documentation#security" },
  { title: "PDF audit reports", description: "Export statistical charts, summaries, and a record of remediation decisions in a single audit report.", link: "/how-it-works" },
  { title: "PII masking", description: "Detect and mask patterns such as email addresses, tax IDs, and card numbers before reporting.", link: "/documentation#security" },
];

const comparison = [
  ["Execution engine", "Polars Rust Core (<50ms)", "Single-thread GIL Pandas", "Formula recalculation"],
  ["Transformation review", "Interactive Issue Ledger", "Script edits", "Manual sheet edits"],
  ["Session processing", "0 bytes written to disk", "Temporary or notebook cache", "Desktop files"],
  ["Statistical drift", "Automated 9-metric scan", "Custom SciPy code", "Manual setup"],
  ["Report output", "High-DPI WeasyPrint PDF", "Notebook printouts", "Spreadsheet or slides"],
];

const previewTabs = [
  { id: "raw", label: "Raw input" },
  { id: "remediated", label: "After review" },
  { id: "python", label: "Polars code" },
];

const rawInput = 'customer_id: "  10492  "\namount: "$1,240.50"\ntransaction_date: "2024/02/31"';
const repairedInput = 'customer_id: "10492"\namount: 1240.50\ntransaction_date: flagged for review';
const polarsExample = [
  "df = df.with_columns([",
  '    pl.col("customer_id").str.strip_chars(),',
  '    pl.col("amount").str.replace_all(r"[$,]", "").cast(pl.Float64),',
  "])",
].join("\n");

export const Features = () => {
  const [values, setValues] = useState(presets[0].values);
  const score = Math.round(
    values.completeness * 0.35 + values.consistency * 0.25 + values.validity * 0.25 + values.stability * 0.15,
  );
  const grade = getConfidenceGrade(score);

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="product-page flex-1" data-product-page="features">
        <header className="product-masthead">
          <div className="site-container product-masthead-inner">
            <div>
              <p className="page-eyebrow">Features</p>
              <h1 className="product-title">Audit data. Show your work.</h1>
              <p className="product-description">Score data quality, decide which fixes to apply, and export the evidence behind your analysis.</p>
              <Button asChild size="lg" className="mt-5"><Link to="/workspace">Start Analyzing <ArrowRight aria-hidden="true" /></Link></Button>
            </div>
            <nav aria-label="Features on this page" className="product-index">
              <a href="#quality-scoring">Try the confidence simulator <ArrowRight aria-hidden="true" /></a>
              <a href="#transformation-review">Inspect a transformation <ArrowRight aria-hidden="true" /></a>
              <a href="#capabilities">Explore capabilities <ArrowRight aria-hidden="true" /></a>
              <a href="#benchmark">Read the benchmark comparison <ArrowRight aria-hidden="true" /></a>
            </nav>
          </div>
        </header>

        <section id="quality-scoring" className="site-container product-section product-split" aria-labelledby="confidence-title">
          <div>
            <h2 className="section-title" id="confidence-title">See what drives a confidence grade.</h2>
            <p className="product-description mt-3 text-sm">Change the four inputs to see how their weights affect the score. The simulator does not upload or analyze a dataset.</p>
            <Link to="/documentation#confidence-scoring" className="editorial-link mt-3">Read the scoring method <ArrowRight aria-hidden="true" /></Link>
          </div>

          <div className="product-surface overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b bg-secondary px-4 py-3 sm:px-5">
              <div>
                <h3 className="text-sm font-bold">Confidence simulator</h3>
                <p role="status" className="mt-1 text-sm font-semibold tabular-nums">{score}% · Grade {grade.grade} · {grade.label}</p>
              </div>
              <div className={`rounded-md border px-3 py-1.5 text-lg font-bold ${grade.color}`} aria-hidden="true">{grade.grade}</div>
            </div>
            <div className="px-4 pb-4 sm:px-5">
              <div className="flex flex-wrap gap-2 border-b py-3" role="group" aria-label="Simulator presets">
                {presets.map((preset) => (
                  <button type="button" key={preset.label} className="product-filter" onClick={() => setValues(preset.values)}>{preset.label}</button>
                ))}
              </div>
              {dimensions.map(({ id, label, weight, description }) => (
                <div className="border-b py-3 last:border-b-0" key={id}>
                  <div className="flex flex-wrap items-baseline justify-between gap-1">
                    <label className="text-sm font-semibold" htmlFor={`quality-${id}`}>{label} <span className="font-normal text-muted-foreground">· {weight}% weight</span></label>
                    <span className="font-mono text-sm font-semibold tabular-nums">{values[id]}%</span>
                  </div>
                  <input className="mt-1 h-6 w-full cursor-pointer" type="range" id={`quality-${id}`}
                    min={0} max={100} value={values[id]} aria-valuetext={`${values[id]} percent`} aria-describedby={`description-${id}`}
                    onChange={(event) => setValues({ ...values, [id]: Number(event.target.value) })} />
                  <p className="text-xs text-muted-foreground" id={`description-${id}`}>{description}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <div className="product-band">
          <section id="transformation-review" className="site-container product-section product-split" aria-labelledby="transformation-title">
            <div>
              <h2 className="section-title" id="transformation-title">Review fixes in the issue ledger.</h2>
              <p className="product-description mt-3 text-sm">Review, approve, or reject a proposed fix. The transformation history records the operations you approve.</p>
              <Link to="/documentation#issue-dag" className="editorial-link mt-3">Read about transformation history <ArrowRight aria-hidden="true" /></Link>
            </div>
            <div className="product-surface min-w-0 p-4 sm:p-5">
              <h3 className="text-sm font-bold">Example transaction</h3>
              <Tabs defaultValue="remediated" className="product-tabs mt-3">
                <TabsList className="flex h-auto flex-wrap justify-start gap-1 bg-transparent p-0" aria-label="Example transaction views">
                  {previewTabs.map(({ id, label }) => <TabsTrigger value={id} key={id}>{label}</TabsTrigger>)}
                </TabsList>
                <TabsContent value="raw"><pre className="product-code" tabIndex={0}><code>{rawInput}</code></pre></TabsContent>
                <TabsContent value="remediated"><pre className="product-code" tabIndex={0}><code>{repairedInput}</code></pre></TabsContent>
                <TabsContent value="python"><pre className="product-code" tabIndex={0}><code>{polarsExample}</code></pre></TabsContent>
              </Tabs>
            </div>
          </section>
        </div>

        <section id="capabilities" className="site-container product-split product-section" aria-labelledby="capabilities-title">
          <div>
            <h2 className="section-title" id="capabilities-title">What you can do with an audit</h2>
            <p className="product-description mt-3 text-sm">Work across source files, explore the cleaned dataset, and share the report.</p>
          </div>
          <div>
            {capabilities.map(({ title, description, link }) => (
              <article className="product-record" key={title}>
                <h3 className="font-semibold"><Link to={link} className="hover:underline underline-offset-4">{title}</Link></h3>
                <p>{description}</p>
              </article>
            ))}
          </div>
        </section>

        <div className="product-band">
          <section id="benchmark" className="site-container product-section space-y-5" aria-labelledby="benchmark-title">
            <h2 className="section-title" id="benchmark-title">Engine comparison</h2>
            <div className="data-scroll rounded-lg border bg-card" tabIndex={0} role="region" aria-label="Polars benchmark">
              <table className="product-table w-full text-sm">
                <caption className="caption-top p-4 text-left text-sm font-semibold">Reference benchmark for 100,000 rows</caption>
                <thead><tr><th scope="col">Engine</th><th scope="col" className="numeric">Execution</th><th scope="col" className="numeric">Memory</th></tr></thead>
                <tbody>
                  <tr><th scope="row">Polars zero-copy</th><td className="numeric">42 ms</td><td className="numeric">12 MB</td></tr>
                  <tr><th scope="row">Pandas baseline</th><td className="numeric">940 ms</td><td className="numeric">148 MB</td></tr>
                </tbody>
              </table>
            </div>
            <p className="text-sm text-muted-foreground">The reference execution times differ by 22.4×. This page does not run a benchmark on your device.</p>

            <div className="data-scroll rounded-lg border bg-card" tabIndex={0} role="region" aria-label="Workflow comparison">
              <table className="product-table w-full text-sm">
                <caption className="caption-top p-4 text-left text-sm font-semibold">Workflow comparison</caption>
                <thead><tr><th scope="col">Capability</th><th scope="col">GetReport</th><th scope="col">Custom Python / Pandas</th><th scope="col">Manual Excel</th></tr></thead>
                <tbody>{comparison.map(([name, getReport, python, excel]) => (
                  <tr key={name}><th scope="row">{name}</th><td>{getReport}</td><td>{python}</td><td>{excel}</td></tr>
                ))}</tbody>
              </table>
            </div>
          </section>
        </div>

        <ProductFaq id="features-faq" questions={faqItems} />
        <CtaBanner />
      </main>
      <Footer />
    </div>
  );
};

export default Features;
