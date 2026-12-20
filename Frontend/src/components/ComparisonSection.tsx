import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";

export function ComparisonSection() {
  return (
    <section className="site-container editorial-section" aria-labelledby="why-audit">
      <div className="editorial-columns">
        <div>
          <h2 id="why-audit" className="section-title">Make every cleaning decision traceable.</h2>
          <p className="mt-3 max-w-md text-muted-foreground">A spreadsheet can show the final values. An audit also records how those values got there.</p>
        </div>
        <div className="editorial-list">
          <article>
            <h3>Review the proposed changes</h3>
            <p>See the issues GetReport detected and decide how to handle missing, duplicated, or inconsistent values.</p>
          </article>
          <article>
            <h3>Keep the reasoning with the results</h3>
            <p>Use the transformation history and confidence breakdown to explain which checks informed the final report.</p>
          </article>
          <Link to="/documentation#issue-dag" className="editorial-link mt-4">Read about transformation history <ArrowRight aria-hidden="true" /></Link>
        </div>
      </div>
    </section>
  );
}
