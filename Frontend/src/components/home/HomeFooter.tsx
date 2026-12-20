import { ArrowUp } from "lucide-react";
import { Link } from "react-router-dom";

const primaryFooterLinks = [
  { label: "Features", to: "/features" },
  { label: "How it works", to: "/how-it-works" },
  { label: "Pricing", to: "/pricing" },
  { label: "Documentation", to: "/documentation" },
  { label: "Examples", to: "/examples" },
  { label: "Contact", to: "/contact" },
];

const secondaryFooterLinks = [
  { label: "Workspace", to: "/workspace" },
  { label: "Analytics Studio", to: "/analytics" },
  { label: "Privacy Policy", to: "/privacy-policy" },
  { label: "Terms of Service", to: "/terms-of-service" },
];

function scrollToPageTop() {
  document.getElementById("main-content")?.focus({ preventScroll: true });
  window.scrollTo({ top: 0, left: 0, behavior: "instant" });
}

export function HomeFooter() {
  return (
    <footer className="home-footer">
      <div className="home-container">
        <div className="home-footer-toolbar">
          <nav className="home-footer-nav" aria-label="Footer navigation">
            <ul>
              {primaryFooterLinks.map(({ label, to }) => (
                <li key={to}>
                  <Link to={to}>{label}</Link>
                </li>
              ))}
            </ul>
          </nav>

          <button
            type="button"
            className="home-footer-top-btn"
            onClick={scrollToPageTop}
            aria-label="Back to top"
          >
            <ArrowUp aria-hidden="true" />
            <span>Top</span>
          </button>
        </div>

        <div className="home-footer-signature">
          <div className="home-footer-meta">
            <p className="home-footer-copyright">&copy; {new Date().getFullYear()} GetReport</p>
            <nav className="home-footer-subnav" aria-label="Workspace and legal links">
              {secondaryFooterLinks.map(({ label, to }) => (
                <Link key={to} to={to}>
                  {label}
                </Link>
              ))}
            </nav>
          </div>
          <Link to="/" className="home-footer-wordmark" aria-label="GetReport home">
            <span aria-hidden="true">GetReport</span>
          </Link>
        </div>
      </div>
    </footer>
  );
}
