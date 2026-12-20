import type { ReactNode } from "react";

const glyphs: Record<string, ReactNode> = {
  echarts_bar: <><path d="M3 3v18h18M7 17v-5m5 5V7m5 10v-8" /></>,
  echarts_horizontal_bar: <path d="M3 3v18m4-15h13M7 12h9m-9 6h6" />,
  echarts_line: <path d="M3 3v18h18M6 16l4-5 4 2 6-7" />,
  echarts_step_line: <path d="M3 3v18h18M6 16h4v-5h5V6h5" />,
  echarts_combo: <path d="M3 3v18h18M7 18v-4m5 4v-7m5 7v-5M6 10l5-4 4 2 5-4" />,
  echarts_area: <><path d="M3 3v18h18" /><path d="m6 17 4-6 4 2 5-7v11Z" fill="currentColor" fillOpacity=".24" /></>,
  echarts_stacked_area: <><path d="M3 3v18h18" /><path d="m6 17 4-3 4 1 5-4v6Z" fill="currentColor" fillOpacity=".24" /><path d="m6 17 4-7 4 1 5-6v6" /></>,
  echarts_dot_plot: <><path d="M3 3v18h18" /><circle cx="17" cy="6" r="2" /><circle cx="13" cy="12" r="2" /><circle cx="8" cy="17" r="2" /></>,
  echarts_pie: <><circle cx="12" cy="12" r="8.5" /><path d="M12 3.5V12l6 6" /></>,
  echarts_funnel: <path d="M3 4h18l-2.5 4H5.5Zm4 8h10l-2.5 4h-5Zm3.5 7h3" />,
  echarts_radar: <><path d="m12 3 9 7-3.5 10h-11L3 10Z" /><path d="m12 6 5 5-1.5 5H8l-2-5Z" fill="currentColor" fillOpacity=".2" /></>,
  echarts_scatter: <><path d="M3 3v18h18" /><path d="M7 15h.01M10 10h.01M13 14h.01M16 8h.01M20 6h.01" strokeWidth="3" /></>,
  echarts_heatmap: <><path d="M4 4h16v16H4Zm0 8h16M12 4v16" /><path d="M12 4h8v8h-8zM4 12h8v8H4z" fill="currentColor" fillOpacity=".28" stroke="none" /></>,
  echarts_boxplot: <path d="M3 12h4m10 0h4M3 9v6m18-6v6M7 8h10v8H7Zm5 0v8" />,
  echarts_treemap: <><path d="M3.5 4h17v16h-17ZM13 4v16m0-9h7.5m-4 0v9" /><path d="M3.5 4H13v16H3.5z" fill="currentColor" fillOpacity=".2" stroke="none" /></>,
};

export function ChartTypeIcon({ type }: { type: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className="size-5 shrink-0" fill="none" stroke="currentColor" strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round">
      {glyphs[type]}
    </svg>
  );
}
