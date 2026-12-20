import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { HomeReveal } from "./HomeReveal";

const TRUST_PILLARS = [
  {
    title: "Traceable transformations",
    description:
      "Every approved cleaning rule and dataset mutation is recorded in a reviewable lineage history alongside your exported report.",
  },
  {
    title: "Summary-scoped AI context",
    description:
      "Natural-language dataset questions and insights rely on schema metadata, statistical summaries, and PII-masked context rather than raw rows.",
  },
  {
    title: "Controlled session handling",
    description:
      "Original raw uploads are removed once analysis finishes, DuckDB queries run read-only with external access disabled, and the platform supports self-hosting.",
  },
];

export function HomeTrustConversion() {
  return (
    <section
      className="home-section home-trust-section"
      aria-labelledby="home-trust-title"
    >
      <HomeReveal className="home-container">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 id="home-trust-title" className="home-section-title">
              Built for transparent data handling.
            </h2>
            <p className="home-section-lede">
              Analytical workflows designed around clear accountability from ingestion through final
              export.
            </p>
          </div>
          <Link to="/privacy-policy" className="home-inline-link">
            <span>Review privacy guarantees</span>
            <ArrowRight aria-hidden="true" />
          </Link>
        </div>

        <div className="home-trust-grid">
          {TRUST_PILLARS.map(({ title, description }) => (
            <article key={title} className="home-trust-item">
              <h3 className="home-trust-title">{title}</h3>
              <p className="home-trust-copy">{description}</p>
            </article>
          ))}
        </div>

        <div className="home-conversion-box">
          <div>
            <h2 className="home-conversion-title">Start auditing your next dataset.</h2>
            <p className="home-conversion-copy">
              Upload your own file or inspect a sample dataset in the workspace with no account
              required.
            </p>
          </div>
          <div className="home-conversion-actions">
            <Link to="/workspace" className="home-btn-primary">
              <span>Start Analyzing</span>
              <ArrowRight aria-hidden="true" />
            </Link>
            <Link to="/pricing" className="home-btn-secondary">
              <span>View Open Access</span>
            </Link>
          </div>
        </div>
      </HomeReveal>
    </section>
  );
}
