import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { HomeReveal } from "./HomeReveal";

const WORKFLOW_STEPS = [
  {
    step: "01",
    title: "Bring your data",
    description:
      "Upload CSV, Excel, Parquet, JSON, or Arrow files, import from Snowflake, or start with a sample dataset.",
  },
  {
    step: "02",
    title: "Clean and validate it",
    description:
      "Review detected column issues and approve, adjust, or skip proposed cleaning rules before records are modified.",
  },
  {
    step: "03",
    title: "Explore and understand it",
    description:
      "Run read-only SQL queries, inspect statistical profiles, build interactive charts, and check ML readiness.",
  },
  {
    step: "04",
    title: "Generate insights and reports",
    description:
      "Export a structured PDF audit report, cleaned datasets, validation contracts, and full change lineage.",
  },
];

export function HomeWorkflow() {
  return (
    <section className="home-section" aria-labelledby="home-workflow-title">
      <HomeReveal className="home-container">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 id="home-workflow-title" className="home-section-title">
              A clear path from raw file to verified report.
            </h2>
            <p className="home-section-lede">
              Every dataset follows the same transparent workflow, keeping human review between
              detection and export.
            </p>
          </div>
          <Link to="/how-it-works" className="home-inline-link">
            <span>See how it works</span>
            <ArrowRight aria-hidden="true" />
          </Link>
        </div>

        <ol className="home-workflow-grid">
          {WORKFLOW_STEPS.map(({ step, title, description }) => (
            <li key={step} className="home-workflow-step">
              <span className="home-workflow-index">{step}</span>
              <h3 className="home-workflow-title">{title}</h3>
              <p className="home-workflow-copy">{description}</p>
            </li>
          ))}
        </ol>
      </HomeReveal>
    </section>
  );
}
