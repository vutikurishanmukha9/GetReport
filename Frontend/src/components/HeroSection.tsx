import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";

export function HeroSection() {
  return (
    <section className="home-hero-section" aria-labelledby="home-hero-title">
      <div className="home-container home-hero-content">
        <p className="home-hero-kicker home-hero-stagger-1">
          Data auditing and reporting
        </p>

        <h1 id="home-hero-title" className="home-hero-title home-hero-stagger-1">
          Turn messy datasets into <span>decisions you can defend.</span>
        </h1>

        <p className="home-hero-desc home-hero-stagger-2">
          Find data quality issues, approve cleaning rules, and turn your{" "}
          <span>analysis into a report you can share.</span>
        </p>

        <div className="home-hero-actions home-hero-stagger-3">
          <Link to="/workspace" className="home-btn-primary">
            <span>Start Analyzing</span>
            <ArrowRight aria-hidden="true" />
          </Link>
          <Link to="/examples" className="home-btn-secondary">
            <span>Browse Sample Datasets</span>
          </Link>
        </div>

        <p className="home-hero-note home-hero-stagger-4">
          Open access in your browser with no account or credit card required.
        </p>
      </div>
    </section>
  );
}

export default HeroSection;
