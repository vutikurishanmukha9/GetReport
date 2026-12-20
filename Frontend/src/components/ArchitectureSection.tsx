import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";

const capabilities = [
  { title: "Validate and clean", description: "Check column types, review quality issues, and apply the cleaning rules you approve." },
  { title: "Explore the results", description: "Write SQL queries or build charts to investigate patterns in the cleaned dataset." },
  { title: "Share the evidence", description: "Export the audit report or cleaned data for review and further analysis." },
];

export function ArchitectureSection() {
  return (
    <section className="home-capabilities" aria-labelledby="home-capabilities">
      <div className="site-container editorial-section">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 id="home-capabilities" className="section-title">From quality check to report.</h2>
          <Link to="/features" className="editorial-link">Explore the features <ArrowRight aria-hidden="true" /></Link>
        </div>
        <div className="capability-list">
          {capabilities.map(({ title, description }) => (
            <article key={title}>
              <h3>{title}</h3>
              <p>{description}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
