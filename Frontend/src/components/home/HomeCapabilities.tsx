import { useState, type KeyboardEvent } from "react";
import {
  ArrowRight,
  BarChart3,
  Check,
  ChevronDown,
  ChevronRight,
  Database,
  FileText,
  GitBranch,
  Layers,
  ShieldCheck,
  type LucideIcon,
} from "lucide-react";
import { Link } from "react-router-dom";
import { HomeReveal } from "./HomeReveal";

interface CapabilityItem {
  id: string;
  title: string;
  summary: string;
  description: string;
  highlights: string[];
  linkTo: string;
  linkLabel: string;
  icon: LucideIcon;
}

const CAPABILITIES: CapabilityItem[] = [
  {
    id: "ingestion",
    title: "Ingestion & Multi-Dataset Joins",
    summary: "Files, batch audits, relational joins, and Snowflake imports.",
    description:
      "Bring tabular datasets in the format your team already uses, whether single files, multi-file batches, joined tables, or read-only Snowflake queries.",
    highlights: [
      "Supports CSV, TSV, Excel (.xlsx / .xls), Apache Parquet, JSON, JSONL/NDJSON, Arrow/Feather, and GZIP files up to 50 MB.",
      "Audit up to 10 datasets in a batch or join 2 to 5 related tables on shared keys with schema reconciliation.",
      "Import tables or custom read-only SQL extracts directly from Snowflake using key-pair or password credentials.",
    ],
    linkTo: "/workspace",
    linkLabel: "Open workspace ingestion",
    icon: Database,
  },
  {
    id: "quality",
    title: "Quality Assessment & Confidence Scoring",
    summary: "Column-level diagnostics across completeness, validity, and stability.",
    description:
      "Evaluate dataset health immediately after ingestion with 17 automated quality checks that surface structural defects before charts or models are built.",
    highlights: [
      "Detects missing values, duplicate records, malformed dates, numeric formatting issues, statistical outliers, and PII patterns.",
      "Computes role-adaptive confidence dimensions across completeness, consistency, validity, and stability alongside Benford digit checks.",
      "Separates non-data rows such as blank lines, repeated headers, and summary footers from clean analytical records.",
    ],
    linkTo: "/features",
    linkLabel: "See quality scoring details",
    icon: ShieldCheck,
  },
  {
    id: "ledger",
    title: "Human-in-the-Loop Issue Ledger",
    summary: "Review, adjust, or reject cleaning rules before execution.",
    description:
      "Keep complete control over every transformation. Inspect proposed remediation actions side by side and lock your choices before the dataset is cleaned.",
    highlights: [
      "Choose presets for rapid remediation or review each column issue individually with approve, reject, or custom rule controls.",
      "Preserve sensitive identifiers and clean rows from unwanted imputation through explicit row-level triage.",
      "Maintain an auditable transformation history documenting every change made to the original file.",
    ],
    linkTo: "/how-it-works",
    linkLabel: "See how remediation works",
    icon: GitBranch,
  },
  {
    id: "statistics",
    title: "Statistical Analysis & ML Readiness",
    summary: "Distributions, correlations, trend tests, and modeling diagnostics.",
    description:
      "Understand the shape, reliability, and relationships inside your dataset without writing boilerplate exploratory scripts.",
    highlights: [
      "Reviews summary moments, non-parametric dispersion (IQR, MAD, trimmed mean), skewness, and bivariate correlations including Phi-K.",
      "Evaluates monotonic time-series trends and distribution drift across dataset versions via Population Stability Index.",
      "Assesses supervised modeling readiness and 2D PCA clustering structure directly on cleaned tables.",
    ],
    linkTo: "/features",
    linkLabel: "Explore analytical capabilities",
    icon: Layers,
  },
  {
    id: "sql-bi",
    title: "DuckDB SQL & Interactive BI Studio",
    summary: "In-process SQL worksheets and multidimensional ECharts visuals.",
    description:
      "Investigate cleaned datasets interactively in the browser: write SQL queries over in-memory tables or slice metrics across dimensions visually.",
    highlights: [
      "Run read-only DuckDB SQL with multi-tab worksheets, query execution plans, saved Golden KPI queries, and CSV/JSON exports.",
      "Explore 12 interactive Apache ECharts visualization types with dynamic aggregations, time grains, and multi-series filters.",
      "Switch smoothly between visual chart exploration, aggregated summary tables, and ad-hoc SQL queries.",
    ],
    linkTo: "/analytics",
    linkLabel: "Open Analytics Studio",
    icon: BarChart3,
  },
  {
    id: "reports",
    title: "Analytical Reports & AI Companion",
    summary: "PDF audit dossiers, data contracts, exports, and grounded Q&A.",
    description:
      "Package findings for stakeholders and downstream engineering teams while keeping conversational dataset exploration anchored in verified statistics.",
    highlights: [
      "Generate publication-ready PDF audit reports alongside cleaned CSV, Parquet, and Excel exports.",
      "Export Great Expectations validation suites and transformation lineage records for downstream data workflows.",
      "Ask natural-language questions through the AI companion, grounded in schema metadata and aggregate summaries with direct links to SQL Studio.",
    ],
    linkTo: "/examples",
    linkLabel: "View sample outputs",
    icon: FileText,
  },
];

export function HomeCapabilities() {
  const [activeId, setActiveId] = useState<string>(CAPABILITIES[0].id);
  const [hasSwitched, setHasSwitched] = useState(false);
  const [mobileOpenId, setMobileOpenId] = useState<string | null>(CAPABILITIES[0].id);

  const activeItem = CAPABILITIES.find((item) => item.id === activeId) ?? CAPABILITIES[0];
  const ActiveIcon = activeItem.icon;

  const selectTab = (id: string) => {
    setHasSwitched(true);
    setActiveId(id);
  };

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowDown" || event.key === "ArrowRight") {
      nextIndex = (index + 1) % CAPABILITIES.length;
    } else if (event.key === "ArrowUp" || event.key === "ArrowLeft") {
      nextIndex = (index - 1 + CAPABILITIES.length) % CAPABILITIES.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = CAPABILITIES.length - 1;
    }

    if (nextIndex !== null) {
      event.preventDefault();
      const target = CAPABILITIES[nextIndex];
      selectTab(target.id);
      const nextButton = document.getElementById(`home-cap-tab-${target.id}`);
      nextButton?.focus();
    }
  };

  return (
    <section
      className="home-section home-section-alt"
      aria-labelledby="home-capabilities-title"
    >
      <HomeReveal className="home-container">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 id="home-capabilities-title" className="home-section-title">
              Every stage of data analysis in one workspace.
            </h2>
            <p className="home-section-lede">
              Move from raw tabular uploads to audited insights, custom queries, and executive
              deliverables without switching tools.
            </p>
          </div>
          <Link to="/features" className="home-inline-link">
            <span>Explore all features</span>
            <ArrowRight aria-hidden="true" />
          </Link>
        </div>

        {/* Desktop interactive 2-pane capability explorer */}
        <div className="hidden md:block">
          <div className="home-cap-explorer">
            <div
              role="tablist"
              aria-label="Platform capabilities"
              aria-orientation="vertical"
              className="home-cap-tablist"
            >
              {CAPABILITIES.map((item, idx) => {
                const Icon = item.icon;
                const selected = item.id === activeId;
                return (
                  <button
                    key={item.id}
                    id={`home-cap-tab-${item.id}`}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    aria-controls={`home-cap-panel-${item.id}`}
                    tabIndex={selected ? 0 : -1}
                    onClick={() => selectTab(item.id)}
                    onKeyDown={(e) => handleTabKeyDown(e, idx)}
                    className="home-cap-tab"
                  >
                    <span className="home-cap-tab-icon-wrap" aria-hidden="true">
                      <Icon className="home-cap-tab-icon" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="home-cap-tab-title">{item.title}</span>
                      <span className="home-cap-tab-sub">{item.summary}</span>
                    </span>
                    <ChevronRight className="home-cap-tab-arrow" aria-hidden="true" />
                  </button>
                );
              })}
            </div>

            <div
              key={activeItem.id}
              id={`home-cap-panel-${activeItem.id}`}
              role="tabpanel"
              aria-labelledby={`home-cap-tab-${activeItem.id}`}
              tabIndex={0}
              className={hasSwitched ? "home-cap-panel home-panel-fade" : "home-cap-panel"}
            >
              <div className="home-cap-panel-header">
                <span className="home-cap-panel-icon-box" aria-hidden="true">
                  <ActiveIcon className="size-4" />
                </span>
                <h3 className="home-cap-panel-title">{activeItem.title}</h3>
              </div>

              <p className="home-cap-panel-desc">{activeItem.description}</p>

              <ul className="home-cap-points">
                {activeItem.highlights.map((point) => (
                  <li key={point} className="home-cap-point">
                    <Check aria-hidden="true" />
                    <span>{point}</span>
                  </li>
                ))}
              </ul>

              <div className="mt-6">
                <Link to={activeItem.linkTo} className="home-inline-link">
                  <span>{activeItem.linkLabel}</span>
                  <ArrowRight aria-hidden="true" />
                </Link>
              </div>
            </div>
          </div>
        </div>

        {/* Mobile disclosure list */}
        <div className="home-cap-mobile md:hidden">
          {CAPABILITIES.map((item) => {
            const Icon = item.icon;
            const isOpen = mobileOpenId === item.id;
            return (
              <div key={item.id} className="home-cap-mobile-item">
                <h3>
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    aria-controls={`home-cap-mobile-body-${item.id}`}
                    onClick={() => setMobileOpenId(isOpen ? null : item.id)}
                    className="home-cap-mobile-trigger"
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className="size-4 shrink-0 text-[var(--home-accent-ink)]" aria-hidden="true" />
                      <span>{item.title}</span>
                    </span>
                    <ChevronDown
                      className={`size-4 shrink-0 text-[var(--home-muted)] transition-transform duration-150 ${
                        isOpen ? "rotate-180" : ""
                      }`}
                      aria-hidden="true"
                    />
                  </button>
                </h3>
                {isOpen && (
                  <div
                    id={`home-cap-mobile-body-${item.id}`}
                    className="home-cap-mobile-body home-panel-fade"
                  >
                    <p className="text-sm leading-relaxed text-[var(--home-muted)]">
                      {item.description}
                    </p>
                    <ul className="mt-3 space-y-2">
                      {item.highlights.map((point) => (
                        <li key={point} className="home-cap-point text-sm">
                          <Check aria-hidden="true" />
                          <span>{point}</span>
                        </li>
                      ))}
                    </ul>
                    <div className="mt-4">
                      <Link to={item.linkTo} className="home-inline-link text-sm">
                        <span>{item.linkLabel}</span>
                        <ArrowRight aria-hidden="true" />
                      </Link>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </HomeReveal>
    </section>
  );
}
