import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import Index from "@/pages/Index";
import { Header } from "@/components/Header";
import { PageLoader } from "@/components/PageLoader";

function renderHomepage() {
  return render(
    <MemoryRouter initialEntries={["/"]}>
      <Index />
    </MemoryRouter>,
  );
}

describe("Redesigned Homepage", () => {
  it("renders a single primary H1, value proposition, and core CTA destinations", () => {
    const { container } = renderHomepage();

    const headings = screen.getAllByRole("heading", { level: 1 });
    expect(headings).toHaveLength(1);
    expect(headings[0]).toHaveTextContent(/turn messy datasets into decisions you can defend/i);

    const workspaceLinks = screen.getAllByRole("link", { name: /start analyzing/i });
    expect(workspaceLinks.length).toBeGreaterThanOrEqual(2);
    for (const link of workspaceLinks) {
      expect(link).toHaveAttribute("href", "/workspace");
    }

    const examplesLink = screen.getByRole("link", { name: /browse sample datasets/i });
    expect(examplesLink).toHaveAttribute("href", "/examples");

    expect(container.querySelectorAll("table")).toHaveLength(0);
    expect(container.innerHTML).not.toContain("rounded-full");
  });

  it("supports keyboard and click switching in the capabilities explorer", () => {
    renderHomepage();

    const firstTab = screen.getByRole("tab", { name: /ingestion & multi-dataset joins/i });
    const secondTab = screen.getByRole("tab", { name: /quality assessment & confidence scoring/i });

    expect(firstTab).toHaveAttribute("aria-selected", "true");
    expect(secondTab).toHaveAttribute("aria-selected", "false");

    fireEvent.keyDown(firstTab, { key: "ArrowDown" });
    expect(secondTab).toHaveAttribute("aria-selected", "true");
    expect(
      screen.getByRole("tabpanel", { name: /quality assessment & confidence scoring/i }),
    ).toBeInTheDocument();

    const fifthTab = screen.getByRole("tab", { name: /duckdb sql & interactive bi studio/i });
    fireEvent.click(fifthTab);
    expect(fifthTab).toHaveAttribute("aria-selected", "true");
    expect(
      screen.getByRole("link", { name: /open analytics studio/i }),
    ).toHaveAttribute("href", "/analytics");
  });

  it("hides the home navbar on downward scroll and reveals it as the user scrolls up", () => {
    const scrollTo = (top: number) => {
      vi.stubGlobal("scrollY", top);
      fireEvent.scroll(window);
    };

    vi.stubGlobal("scrollY", 0);
    try {
      renderHomepage();
      const header = screen.getByRole("banner");
      expect(header).not.toHaveAttribute("data-scroll-hidden");

      scrollTo(30);
      expect(header).not.toHaveAttribute("data-scroll-hidden");

      scrollTo(96);
      expect(header).toHaveAttribute("data-scroll-hidden", "true");

      scrollTo(480);
      scrollTo(478);
      expect(header).toHaveAttribute("data-scroll-hidden", "true");

      scrollTo(460);
      expect(header).not.toHaveAttribute("data-scroll-hidden");

      scrollTo(473);
      expect(header).not.toHaveAttribute("data-scroll-hidden");

      fireEvent.click(screen.getByRole("button", { name: "Open navigation menu" }));
      expect(screen.getByRole("dialog", { name: "Navigation" })).toBeInTheDocument();
      scrollTo(493);
      expect(header).not.toHaveAttribute("data-scroll-hidden");

      fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
      expect(header).toHaveAttribute("data-scroll-hidden", "true");

      scrollTo(0);
      expect(header).not.toHaveAttribute("data-scroll-hidden");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("preserves footer navigation, legal links, and back-to-top control", () => {
    renderHomepage();

    const footer = within(screen.getByRole("contentinfo"));
    const footerNav = within(footer.getByRole("navigation", { name: "Footer navigation" }));
    const secondaryNav = within(footer.getByRole("navigation", { name: "Workspace and legal links" }));
    expect(footer.getByRole("link", { name: "GetReport home" })).toHaveAttribute("href", "/");
    expect(footerNav.getAllByRole("link")).toHaveLength(6);
    expect(secondaryNav.getByRole("link", { name: "Workspace" })).toHaveAttribute("href", "/workspace");
    expect(secondaryNav.getByRole("link", { name: "Analytics Studio" })).toHaveAttribute("href", "/analytics");
    expect(secondaryNav.getByRole("link", { name: "Privacy Policy" })).toHaveAttribute("href", "/privacy-policy");
    expect(secondaryNav.getByRole("link", { name: "Terms of Service" })).toHaveAttribute("href", "/terms-of-service");

    const scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    try {
      fireEvent.click(footer.getByRole("button", { name: "Back to top" }));
      expect(screen.getByRole("main")).toHaveFocus();
      expect(scrollTo).toHaveBeenCalledWith({ top: 0, left: 0, behavior: "instant" });
    } finally {
      scrollTo.mockRestore();
    }
  });

  it("renders unified shared header across secondary and workspace routes", () => {
    const { unmount } = render(
      <MemoryRouter initialEntries={["/features"]}>
        <Header />
      </MemoryRouter>,
    );

    const featuresNavLink = screen.getByRole("link", { name: /^features$/i });
    expect(featuresNavLink).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("banner")).not.toHaveClass("site-header--static");
    expect(screen.getByRole("link", { name: /start analyzing/i })).toHaveAttribute("href", "/workspace");
    unmount();

    const onReset = vi.fn();
    render(
      <MemoryRouter initialEntries={["/workspace"]}>
        <Header onReset={onReset} showReset />
      </MemoryRouter>,
    );

    expect(screen.getByRole("banner")).toHaveClass("site-header--static");
    expect(screen.getByRole("navigation", { name: /workspace navigation/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^workspace$/i })).toHaveAttribute("aria-current", "page");
    fireEvent.click(screen.getByRole("button", { name: /start a new audit/i }));
    expect(onReset).toHaveBeenCalledTimes(1);
  });

  it("renders centered PageLoader fallback with accessible status", () => {
    render(<PageLoader />);

    const loaderRoot = screen.getByTestId("page-loader");
    expect(loaderRoot).toHaveClass("flex", "min-h-[100dvh]", "w-full", "items-center", "justify-center");
    expect(screen.getByRole("status", { name: /loading page/i })).toBeInTheDocument();
  });
});
