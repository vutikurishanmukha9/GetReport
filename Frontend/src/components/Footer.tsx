import { ArrowUp } from "lucide-react";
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
        <div className="footer-toolbar">
          <nav className="footer-navigation" aria-label="Footer navigation">
            <ul>
              {productLinks.map(([label, to]) => (
                <li key={to}>
                  <Link to={to}>{label}</Link>
                </li>
              ))}
            </ul>
          </nav>

          <button type="button" className="footer-top" onClick={returnToTop} aria-label="Back to top">
            <ArrowUp aria-hidden="true" /> Top
          </button>
        </div>

        <div className="footer-signature">
          <div className="footer-meta">
            <p className="footer-copyright">&copy; {new Date().getFullYear()} GetReport</p>
            <nav className="footer-subnav" aria-label="Workspace and legal links">
              {secondaryLinks.map(([label, to]) => (
                <Link key={to} to={to}>
                  {label}
                </Link>
              ))}
            </nav>
          </div>
          <Link to="/" className="footer-wordmark" aria-label="GetReport home">
            <span aria-hidden="true">GET - REPORT</span>
          </Link>
        </div>
      </div>
    </footer>
  );
}
