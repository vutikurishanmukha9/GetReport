import { ArrowDown, ArrowRight, Check } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { CtaBanner } from "@/components/CtaBanner";
import { ProductFaq } from "@/components/ProductFaq";

interface FeatureCategory {
  category: string;
  items: { name: string; description: string; included: boolean }[];
}

const matrixCategories: FeatureCategory[] = [
  {
    category: "Ingestion and schema resolution",
    items: [
      { name: "Multi-format parsing", description: "CSV, XLSX, XLS, Parquet, TSV, JSONL, Feather, Arrow", included: true },
      { name: "Zero-copy Polars engine", description: "Memory-mapped ingestion with automatic delimiter and encoding detection", included: true },
      { name: "Relational dataset joins", description: "Merge up to 5 datasets on primary keys with lineage tracking", included: true },
      { name: "Decompression limits", description: "Enforces strict bounds against decompression bombs and memory exhaustion", included: true },
    ]
  },
  {
    category: "Data cleaning and remediation",
    items: [
      { name: "Column confidence scores", description: "Evaluates completeness (35%), consistency (25%), validity (25%), and stability (15%)", included: true },
      { name: "Interactive issue ledger", description: "9 quality check categories with user approvals before applying changes", included: true },
      { name: "Automated data cleaning", description: "Winsorization capping, type casting, missing value fill, and duplicate removal", included: true },
      { name: "ML readiness scorecard", description: "Checks class imbalance, constant variables, and target leakage risks", included: true },
    ]
  },
  {
    category: "Statistical tests and summary generation",
    items: [
      { name: "Variance inflation factors", description: "Calculates VIF to detect redundant predictors (VIF > 5.0)", included: true },
      { name: "Time series drift detection", description: "Identifies mean and distribution shifts greater than 30%", included: true },
      { name: "Contextual question answering", description: "Answers questions about dataset distributions and summary metrics", included: true },
      { name: "Deterministic offline rules", description: "Generates analytical findings using local rules when API keys are unset", included: true },
    ]
  },
  {
    category: "Reports and exports",
    items: [
      { name: "PDF audit reports", description: "Print-ready PDF reports with embedded charts and statistical summaries", included: true },
      { name: "Cleaned data exports", description: "Download remediated data as CSV, Parquet, or standalone HTML", included: true },
      { name: "Visual charts", description: "Correlation heatmaps, distribution plots, and outlier boxplots", included: true },
      { name: "Audit log", description: "Transformation logs detailing every executed data operation with an SHA-256 hash", included: true },
    ]
  },
  {
    category: "Security and privacy",
    items: [
      { name: "In-memory processing", description: "Zero raw records written to persistent disk storage", included: true },
      { name: "Session cleanup", description: "Memory buffers and temporary files cleared after 60 minutes or on workspace reset", included: true },
      { name: "Zero model training", description: "Uploaded datasets are never used to train language models", included: true },
      { name: "Encrypted transport", description: "Enforces TLS 1.3 encryption and HTTPS transport security", included: true },
    ]
  }
];

const faqs = [
  {
    question: "Is GetReport free to use?",
    answer: "Yes. GetReport is free and open source under the Apache 2.0 license. All features work without an account, credit card, or payment."
  },
  {
    question: "How does GetReport protect data privacy?",
    answer: "GetReport processes datasets in server memory using Polars. It never writes raw records to disk or uses them to train AI models. Buffers clear within 60 minutes or when you reset the workspace."
  },
  {
    question: "What file formats does GetReport support?",
    answer: "GetReport supports CSV (.csv), Excel workbooks (.xls, .xlsx), Apache Parquet (.parquet), TSV (.tsv), JSON Lines (.jsonl), Feather, and Arrow files."
  },
  {
    question: "How does the assistant work with private datasets?",
    answer: "GetReport sends only statistical summaries such as column means, standard deviations, and anomaly counts to the language model. Raw rows and personal identifiers are never included in prompts."
  },
  {
    question: "Can I run GetReport locally or on-premise?",
    answer: "Yes. GetReport is open source. You can run the FastAPI backend and React frontend locally or inside Docker containers without external telemetry."
  }
];


export const Pricing = () => (
  <div className="flex min-h-screen flex-col">
    <Header />
    <main id="main-content" tabIndex={-1} className="product-page flex-1" data-product-page="pricing">
      <header className="product-masthead">
        <div className="site-container product-masthead-inner">
          <div>
            <p className="page-eyebrow">Pricing</p>
            <h1 className="product-title">One edition. Full access.</h1>
            <p className="product-description">
              GetReport is free and open source for personal and enterprise use. Run a data audit, review the proposed fixes, and export your report without creating an account.
            </p>
            <a href="#included" className="editorial-link mt-4">See what’s included <ArrowDown aria-hidden="true" /></a>
          </div>

          <aside className="product-surface product-edition p-5 sm:p-7" aria-labelledby="edition">
            <h2 className="font-semibold" id="edition">GetReport Open Edition</h2>
            <p className="mt-3 flex flex-wrap items-baseline gap-x-3">
              <strong className="text-5xl font-bold tracking-tight tabular-nums">$0</strong>
              <span className="text-sm text-muted-foreground">Free forever</span>
            </p>
            <p className="my-4 border-t pt-4 text-sm text-muted-foreground">Apache 2.0. No credit card required.</p>
            <Button asChild size="lg" className="w-full">
              <Link to="/workspace">Start Analyzing <ArrowRight aria-hidden="true" /></Link>
            </Button>
          </aside>
        </div>
      </header>

      <section className="site-container product-section product-split" id="included" aria-labelledby="included-title">
        <div>
          <h2 className="section-title" id="included-title">What’s included</h2>
          <p className="product-description mt-3 text-sm">Review the capabilities available in the Open Edition, from importing files to exporting the audit.</p>
          <Link to="/features" className="editorial-link mt-3">Explore the features <ArrowRight aria-hidden="true" /></Link>
        </div>
        <div>
          {matrixCategories.map(({ category, items }) => (
            <section className="product-surface mb-3 p-4 sm:p-5" key={category}>
              <h3 className="mb-2 text-base font-bold">{category}</h3>
              <ul className="divide-y">
                {items.map(({ name, description, included }) => (
                  <li key={name} className="grid gap-1 py-2.5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)] sm:gap-3">
                    <span className="flex gap-2 text-sm font-semibold">
                      {included && <Check className="mt-0.5 size-4 shrink-0 text-success" aria-hidden="true" />}
                      {name}
                    </span>
                    <p className="pl-6 text-sm leading-relaxed text-muted-foreground sm:pl-0">{description}</p>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </section>

      <div className="product-band">
        <ProductFaq id="pricing-faq" questions={faqs} />
      </div>
      <CtaBanner />
    </main>
    <Footer />
  </div>
);

export default Pricing;
