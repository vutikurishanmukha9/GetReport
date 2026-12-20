import { ChartNoAxesCombined, ListChecks, ScanSearch } from "lucide-react";
import { HomeReveal } from "./HomeReveal";

const outcomes = [
  {
    icon: ScanSearch,
    title: "Less manual preparation before analysis",
    description:
      "Stop spending hours sorting blank rows, trailing whitespace, mismatched types, and duplicate entries across spreadsheets before real analysis can begin.",
  },
  {
    icon: ListChecks,
    title: "Explicit human approval before data changes",
    description:
      "Every flagged column defect includes a clear explanation and proposed cleaning rule, so you decide what to accept, customize, or leave untouched.",
  },
  {
    icon: ChartNoAxesCombined,
    title: "One connected flow from cleanup to reporting",
    description:
      "Move seamlessly from cleaned data into read-only SQL querying, multidimensional visual charts, statistical audits, and exportable reports.",
  },
];

export function HomeIntro() {
  return (
    <section className="home-section" aria-labelledby="home-intro-title">
      <HomeReveal className="home-container home-intro-grid">
        <div>
          <h2 id="home-intro-title" className="home-section-title">
            Know what changed in your data.
          </h2>
          <p className="home-section-lede">
            Raw exports rarely arrive clean enough for reliable reporting. GetReport diagnoses structural
            and statistical issues upfront, records every approved change, and opens your cleaned
            dataset for immediate exploration.
          </p>
        </div>

        <div className="home-outcome-list">
          {outcomes.map(({ title, description, icon: Icon }) => (
            <article key={title} className="home-outcome-item">
              <span className="home-outcome-icon" aria-hidden="true"><Icon /></span>
              <div>
                <h3 className="home-outcome-title">{title}</h3>
                <p className="home-outcome-copy">{description}</p>
              </div>
            </article>
          ))}
        </div>
      </HomeReveal>
    </section>
  );
}
