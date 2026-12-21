import { useEffect, useRef, useState } from "react";
import { FileSpreadsheet, RotateCcw } from "lucide-react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { ThemeToggle } from "@/components/ThemeToggle";
import { MaterialIcon } from "@/components/ui/material-icon";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";

const productLinks = [
  { to: "/features", label: "Features" },
  { to: "/how-it-works", label: "How it works" },
  { to: "/pricing", label: "Pricing" },
  { to: "/examples", label: "Examples" },
  { to: "/documentation", label: "Docs" },
];

const appLinks = [
  { to: "/workspace", label: "Workspace" },
  { to: "/analytics", label: "Analytics Studio" },
  { to: "/dashboard", label: "Audit history" },
  { to: "/documentation", label: "Docs" },
];

const contactLink = { to: "/contact", label: "Contact" };
const publicMenuGroups = [
  { label: "Product", links: [...productLinks, contactLink] },
  { label: "Application", links: appLinks.filter(({ to }) => to !== "/documentation") },
];
const workspaceMenuGroups = [
  { label: "Application", links: appLinks },
  { label: "Product", links: [...productLinks.filter(({ to }) => to !== "/documentation"), contactLink] },
];

interface HeaderProps {
  onReset?: () => void;
  showReset?: boolean;
  variant?: "default" | "home";
}

export function Header({ onReset, showReset = false, variant = "default" }: HeaderProps) {
  const { pathname } = useLocation();
  const inApp =
    pathname === "/workspace" || pathname === "/analytics" || pathname === "/dashboard";
  const isHome = variant === "home" && !inApp;
  const [open, setOpen] = useState(false);
  const [isStuck, setIsStuck] = useState(false);
  const [isScrollHidden, setIsScrollHidden] = useState(false);
  const sentinelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (inApp) {
      setIsStuck(false);
      return;
    }
    const sentinel = sentinelRef.current;
    if (!sentinel || !window.IntersectionObserver) return;

    const observer = new window.IntersectionObserver(
      ([entry]) => {
        setIsStuck(!entry.isIntersecting);
      },
      { threshold: 0 },
    );

    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [inApp]);

  useEffect(() => {
    if (!isHome) return;

    const topRevealZone = 48;
    const hideDistance = 20;
    const revealDistance = 6;
    let hidden = false;
    let scrollEdge = Math.max(0, window.scrollY);
    setIsScrollHidden(false);

    const updateVisibility = () => {
      const scrollY = Math.max(0, window.scrollY);
      const nextHidden = scrollY > topRevealZone && (
        hidden ? scrollEdge - scrollY < revealDistance : scrollY - scrollEdge >= hideDistance
      );

      if (nextHidden !== hidden) {
        hidden = nextHidden;
        scrollEdge = scrollY;
        setIsScrollHidden(hidden);
      } else {
        scrollEdge = hidden ? Math.max(scrollEdge, scrollY) : Math.min(scrollEdge, scrollY);
      }
    };

    window.addEventListener("scroll", updateVisibility, { passive: true });
    return () => window.removeEventListener("scroll", updateVisibility);
  }, [isHome]);

  const desktopLinks = inApp ? appLinks : productLinks;
  const mobileGroups = inApp ? workspaceMenuGroups : publicMenuGroups;

  return (
    <>
      {!inApp && <div ref={sentinelRef} className="site-header-sentinel" aria-hidden="true" />}
      <header
        className={`site-header site-header--floating${isHome ? " site-header--home" : ""}${inApp ? " site-header--static" : isStuck ? " is-stuck" : ""}`}
        data-scroll-hidden={isHome && isScrollHidden && !open ? true : undefined}
      >
        <a className="skip-link" href="#main-content">
          Skip to content
        </a>
        <div className="site-header-bar">
          <div className={`${variant === "home" ? "home-container" : "site-container"} site-header-inner`}>
            <Link className="brand-link" to="/" onClick={onReset}>
              <span className="brand-mark" aria-hidden="true">
                <FileSpreadsheet className="size-4" />
              </span>
              <span>GetReport</span>
            </Link>

            <nav
              className="site-nav"
              aria-label={inApp ? "Workspace navigation" : "Primary"}
            >
              {desktopLinks.map(({ to, label }) => (
                <NavLink key={to} to={to} end className="site-nav-link">
                  {label}
                </NavLink>
              ))}
            </nav>

            <div className="site-header-actions">
              <div className="site-header-theme">
                <ThemeToggle />
              </div>

              {showReset && (
                <button
                  type="button"
                  onClick={onReset}
                  className="site-nav-btn-secondary site-nav-btn-compact"
                  aria-label="Start a new audit"
                >
                  <RotateCcw aria-hidden="true" />
                  <span className="hidden sm:inline">New audit</span>
                </button>
              )}

              {pathname !== "/workspace" && (
                <Link
                  to="/workspace"
                  className="site-nav-btn-primary site-nav-btn-compact site-header-cta"
                >
                  <span>Start Analyzing</span>
                  <MaterialIcon name="arrowForward" />
                </Link>
              )}

              <Sheet open={open} onOpenChange={setOpen}>
                <SheetTrigger asChild>
                  <button
                    type="button"
                    className="site-icon-btn site-mobile-trigger"
                    aria-label="Open navigation menu"
                    aria-expanded={open}
                    aria-controls="site-mobile-nav"
                  >
                    <MaterialIcon name="menu" className="size-4" />
                  </button>
                </SheetTrigger>
                <SheetContent
                  side="right"
                  id="site-mobile-nav"
                  className={`site-mobile-sheet ${variant === "home" ? "home-page " : ""}w-[min(22rem,calc(100vw-1rem))] overflow-y-auto rounded-none border-l border-[var(--nav-border)] bg-[var(--nav-surface)] p-6 text-[var(--nav-text)]`}
                >
                  <SheetTitle className="text-base font-semibold text-[var(--nav-text)]">
                    Navigation
                  </SheetTitle>
                  <SheetDescription className="sr-only">
                    GetReport product pages and workspace tools
                  </SheetDescription>

                  {pathname !== "/workspace" && (
                    <div className="mt-5">
                      <Link
                        to="/workspace"
                        onClick={() => setOpen(false)}
                        className="site-nav-btn-primary w-full"
                      >
                        <span>Start Analyzing</span>
                        <MaterialIcon name="arrowForward" />
                      </Link>
                    </div>
                  )}

                  <nav aria-label={inApp ? "Mobile workspace navigation" : "Mobile navigation"} className="mt-4">
                    {mobileGroups.map(({ label, links }) => (
                      <div key={label}>
                        <p className="site-mobile-nav-label">{label}</p>
                        <div className="site-mobile-nav-group">
                          {links.map(({ to, label }) => (
                            <NavLink
                              key={to}
                              to={to}
                              end
                              onClick={() => setOpen(false)}
                              className="site-mobile-nav-link"
                            >
                              {label}
                            </NavLink>
                          ))}
                        </div>
                      </div>
                    ))}
                  </nav>
                </SheetContent>
              </Sheet>
            </div>
          </div>
        </div>
      </header>
    </>
  );
}
