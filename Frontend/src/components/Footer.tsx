import { ArrowUp, FileSpreadsheet } from "lucide-react";
import { Link } from "react-router-dom";

const productLinks = [
  ["Features", "/features"],
  ["How it works", "/how-it-works"],
  ["Pricing", "/pricing"],
  ["Documentation", "/documentation"],
  ["Examples", "/examples"],
  ["Contact", "/contact"],
];

const secondaryLinks = [
  ["Workspace", "/workspace"],
  ["Analytics Studio", "/analytics"],
  ["Privacy Policy", "/privacy-policy"],
  ["Terms of Service", "/terms-of-service"],
];

function returnToTop() {
  document.getElementById("main-content")?.focus({ preventScroll: true });
  window.scrollTo({ top: 0, left: 0, behavior: "instant" });
}

export function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-container">
        <div className="footer-main">
          <Link to="/" className="footer-brand" aria-label="GetReport home">
            <span className="footer-brand-mark" aria-hidden="true"><FileSpreadsheet /></span>
            GetReport
          </Link>
          <nav aria-label="Footer navigation">
            <ul className="footer-links">
              {productLinks.map(([label, to]) => (
                <li key={to}>
                  <Link to={to}>{label}</Link>
                </li>
              ))}
            </ul>
          </nav>
        </div>

        <div className="footer-meta">
          <nav aria-label="Workspace and legal links">
            <ul className="footer-links">
              {secondaryLinks.map(([label, to]) => (
                <li key={to}><Link to={to}>{label}</Link></li>
              ))}
            </ul>
          </nav>
          <div className="footer-end">
            <p>&copy; {new Date().getFullYear()} GetReport</p>
            <button type="button" className="footer-top" onClick={returnToTop} aria-label="Back to top">
              <ArrowUp aria-hidden="true" /> Top
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}
