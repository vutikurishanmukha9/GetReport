export function readChartTheme() {
  const styles = getComputedStyle(document.documentElement);
  const color = (token: string, alpha = 1) =>
    `hsla(${styles.getPropertyValue(`--${token}`).trim().split(/\s+/).join(", ")}, ${alpha})`;

  return {
    brand: color("brand"),
    text: color("foreground"),
    mutedText: color("muted-foreground"),
    surface: color("card"),
    line: color("border"),
    control: color("input"),
    selection: color("brand", 0.22),
    faint: color("muted-foreground", 0.12),
  };
}

export const chartSeriesColors = [
  "#3976C1", "#188075", "#AA622C", "#805CB0", "#A84F7A",
  "#52647C", "#A25B54", "#387E96", "#8B6F30", "#856A98",
  "#446E52", "#A26482", "#716F7E", "#567AA6", "#8E5E47",
] as const;

export const heatmapColors = ["#EEF5FC", "#C4DAF4", "#87AFE2", "#5287CA", "#245A9A"] as const;
