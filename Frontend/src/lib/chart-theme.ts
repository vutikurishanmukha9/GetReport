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

export const BI_PALETTES = [
  { id: "supersetColors", label: "Forest and clay", preview: ["#37674D", "#985E4C", "#968046", "#716961"] },
  { id: "modernDark", label: "Light earth", preview: ["#78A58A", "#C88D79", "#BDA466", "#90847A"] },
  { id: "airbnb", label: "Brick and olive", preview: ["#AD625A", "#64805A", "#9A8051", "#695C55"] },
  { id: "d3Category10", label: "Mixed earth", preview: ["#4D7758", "#AA7247", "#756B60", "#B06B68"] },
  { id: "emerald", label: "Forest shades", preview: ["#2C644A", "#5A8364", "#859875", "#A39266"] },
];

const additionalColors = [
  "#877C47", "#A86767", "#627557", "#A58168", "#62615B", "#9B7260",
  "#9B9E78", "#AD9180", "#788867", "#A3A098", "#8C7B59",
];

export function getChartPalette(paletteId?: string) {
  const { preview } = BI_PALETTES.find(({ id }) => id === paletteId) ?? BI_PALETTES[0];
  return [...preview, ...additionalColors];
}

export const heatmapPalette = ["#EEEDE4", "#D6DED0", "#ABBDA6", "#7C997E", "#52765D", "#285943"];
