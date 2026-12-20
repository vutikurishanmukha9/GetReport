import { beforeEach, describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { Toast, ToastProvider, ToastViewport, ToastTitle, ToastDescription } from "@/components/ui/toast";
import { applyTheme } from "@/hooks/useTheme";

describe("Toast variants", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.className = "";
  });

  it.each(["light", "dark"] as const)("uses the same opaque surface token in %s mode", (theme) => {
    applyTheme(theme);
    render(
      <ToastProvider>
        <Toast data-testid="toast">
          <ToastTitle>File staged</ToastTitle>
          <ToastDescription>1 file added to staging.</ToastDescription>
        </Toast>
        <ToastViewport />
      </ToastProvider>
    );

    const toast = screen.getByTestId("toast");
    expect(toast).toHaveAttribute("data-variant", "default");
    expect(toast).toHaveClass("toast-root", "bg-card", "opacity-100");
    expect(toast.style.backgroundColor).toBe("");
    expect(screen.getByText("File staged")).toBeInTheDocument();
  });

  it("identifies destructive notifications without relying on color", () => {
    render(
      <ToastProvider>
        <Toast data-testid="toast" variant="destructive">
          <ToastTitle>Error</ToastTitle>
          <ToastDescription>Dataset processing failed.</ToastDescription>
        </Toast>
        <ToastViewport />
      </ToastProvider>
    );

    expect(screen.getByTestId("toast")).toHaveAttribute("data-variant", "destructive");
    expect(screen.getByText("Dataset processing failed.")).toBeInTheDocument();
  });
});
