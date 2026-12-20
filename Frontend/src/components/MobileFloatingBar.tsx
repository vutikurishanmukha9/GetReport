import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";

export function MobileFloatingBar() {
  return (
    <nav aria-label="Quick access" className="mobile-quick-links site-container">
      <Link className="editorial-link" to="/examples">Sample datasets</Link>
      <Link className="editorial-link" to="/workspace">Open workspace <ArrowRight aria-hidden="true" /></Link>
    </nav>
  );
}
