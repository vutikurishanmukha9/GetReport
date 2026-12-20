import { useState } from "react";
import { ArrowRight, ChevronDown, FileSpreadsheet } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { CtaBanner } from "@/components/CtaBanner";
import { SAMPLE_DATASETS, type SampleId } from "@/lib/sample-datasets";

const catalog: ReadonlyArray<{ id: SampleId; title: string; domain: string; description: string }> = [
  { id: "sales_retail", title: "E-commerce sales", domain: "Sales & E-Commerce", description: "Order amounts, product categories, customer tiers, and shipping lead times." },
  { id: "education_perf", title: "University academic cohorts", domain: "Education", description: "Student enrollment, term grades, credits, and attendance." },
  { id: "saas_churn", title: "SaaS retention and churn", domain: "SaaS & Retention", description: "Recurring revenue, active seats, support hours, and churn risk." },
  { id: "finance_budget", title: "Departmental budget variance", domain: "Finance & Banking", description: "Vendor invoices, budget allocations, actual spend, and fiscal quarters." },
  { id: "clinical_vitals", title: "Clinical trial vitals", domain: "Healthcare", description: "Sample trial records with blood pressure readings, dosage, adverse events, and cohorts." },
  { id: "hr_attrition", title: "Workforce compensation", domain: "HR Analytics", description: "Departments, job titles, salaries, tenure, and performance scores." },
];

const domains = ["All", ...catalog.map(({ domain }) => domain)];

export const Examples = () => {
  const [domain, setDomain] = useState("All");
  const [expanded, setExpanded] = useState<SampleId | null>(null);
  const visible = catalog.filter((sample) => domain === "All" || sample.domain === domain);

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main-content" tabIndex={-1} className="product-page flex-1" data-product-page="examples">
        <header className="product-masthead">
          <div className="site-container product-masthead-inner">
            <div>
              <p className="page-eyebrow">Examples</p>
              <h1 className="product-title">Try an audit with a sample dataset.</h1>
              <p className="product-description">Choose a dataset, inspect its columns, then open it in the workspace to see which quality issues GetReport finds.</p>
            </div>
            <nav className="product-index" aria-label="Example resources">
              <a href="#dataset-catalog">Browse the dataset catalog <ArrowRight aria-hidden="true" /></a>
              <Link to="/how-it-works">See the audit workflow <ArrowRight aria-hidden="true" /></Link>
            </nav>
          </div>
        </header>

        <section id="dataset-catalog" aria-labelledby="catalog-heading" className="site-container product-section">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <h2 className="section-title" id="catalog-heading">Dataset catalog</h2>
            <p role="status" className="text-sm text-muted-foreground">{visible.length} {visible.length === 1 ? "dataset" : "datasets"}</p>
          </div>
          <div role="group" aria-label="Filter by domain" className="my-4 flex flex-wrap gap-2">
            {domains.map((item) => (
              <button type="button" key={item} className="product-filter" aria-pressed={domain === item} onClick={() => setDomain(item)}>{item}</button>
            ))}
          </div>
          <div className="grid gap-3">
            {visible.map(({ id, title, domain: category, description }) => {
              const { filename, csv } = SAMPLE_DATASETS[id];
              const [header, ...rows] = csv.trim().split(/\r?\n/);
              const columns = header.split(",");
              const isOpen = expanded === id;
              return (
                <article key={id} className="product-surface product-sample product-reveal p-4 sm:p-5" aria-labelledby={`sample-${id}`}>
                  <div className="grid items-center gap-4 lg:grid-cols-[minmax(0,1fr)_auto]">
                    <div className="flex min-w-0 items-start gap-3">
                      <FileSpreadsheet className="mt-1.5 size-5 shrink-0 text-brand" aria-hidden="true" />
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-brand">{category}</p>
                        <h3 className="mt-1 text-lg font-bold" id={`sample-${id}`}>{title}</h3>
                        <p className="mt-1 text-sm leading-relaxed text-muted-foreground">{description}</p>
                        <p className="mt-2 break-all font-mono text-xs text-muted-foreground">{filename} · {rows.length} rows · {columns.length} columns</p>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-2 lg:justify-end">
                      <Button variant="outline" aria-expanded={isOpen} aria-controls={`schema-${id}`}
                        onClick={() => setExpanded(isOpen ? null : id)}>
                        {isOpen ? "Hide schema" : "Inspect schema"} <ChevronDown aria-hidden="true" className={isOpen ? "rotate-180" : undefined} />
                      </Button>
                      <Button asChild><Link to={`/workspace?sample=${id}`}>Audit in workspace <ArrowRight aria-hidden="true" /></Link></Button>
                    </div>
                  </div>
                  <div id={`schema-${id}`} hidden={!isOpen} className="product-reveal mt-4 rounded-md border bg-secondary p-4">
                    <h4 className="text-sm font-semibold">CSV columns</h4>
                    <ul className="mt-2 grid list-inside list-disc gap-1.5 break-all font-mono text-xs sm:grid-cols-2 lg:grid-cols-3">
                      {columns.map((column) => <li key={column}>{column}</li>)}
                    </ul>
                  </div>
                </article>
              );
            })}
          </div>
        </section>

        <CtaBanner title="Audit your own dataset" description="Open the workspace to upload files and review the detected issues." />
      </main>
      <Footer />
    </div>
  );
};

export default Examples;
