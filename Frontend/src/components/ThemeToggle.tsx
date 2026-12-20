import { Sun, Moon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useTheme } from "@/hooks/useTheme";

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();
  const isLight = theme === "light";
  const label = isLight ? "Switch to dark mode" : "Switch to light mode";
  const Icon = isLight ? Moon : Sun;

  return (
    <Button type="button" variant="ghost" size="icon" onClick={toggleTheme}
      aria-label={label} aria-pressed={isLight} title={label}>
      <Icon aria-hidden="true" />
    </Button>
  );
}
