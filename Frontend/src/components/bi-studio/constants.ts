export interface SchemaColumnMeta {
  name: string;
  type: number;
  type_name: string;
  is_numeric: boolean;
  is_temporal: boolean;
  null_count: number;
  unique_values: number;
  sample_values?: string[];
}

export interface FilterItem {
  id: string;
  column: string;
  operator: string;
  value: string;
}

export interface SupersetExploreStudioProps {
  taskId?: string;
  datasetName?: string;
  allowDatasetSwitching?: boolean;
  initialInfo?: {
    columns?: string[];
    dtypes?: Record<string, string>;
    rows?: number;
    preview?: any[];
    missing_values?: Record<string, { count: number; percentage: number }>;
    numeric_columns?: string[];
    categorical_columns?: string[];
  };
}

export const CHART_TYPES = [
  { id: "echarts_bar", label: "Column", desc: "Compare values across groups with vertical bars." },
  { id: "echarts_horizontal_bar", label: "Bar", desc: "Rank groups with long labels using horizontal bars." },
  { id: "echarts_dot_plot", label: "Dot plot", desc: "Compare values across groups by their position on a shared scale." },
  { id: "echarts_line", label: "Line", desc: "Follow changes across ordered groups or dates." },
  { id: "echarts_step_line", label: "Step line", desc: "Show each value holding until the next observation." },
  { id: "echarts_combo", label: "Bar + line", desc: "Compare two metrics on separate axes. Choose a secondary metric." },
  { id: "echarts_area", label: "Area", desc: "Show the magnitude of a series with a fill beneath the line." },
  { id: "echarts_stacked_area", label: "Stacked area", desc: "Show how breakdowns contribute to totals. Use a count or sum." },
  { id: "echarts_pie", label: "Donut", desc: "Show each group’s share of the displayed nonnegative values." },
  { id: "echarts_funnel", label: "Funnel", desc: "Compare nonnegative values across stages." },
  { id: "echarts_radar", label: "Radar", desc: "Compare a metric across categories on radial axes." },
  { id: "echarts_scatter", label: "Scatter", desc: "Plot the aggregate against each value of the selected dimension." },
  { id: "echarts_heatmap", label: "Heatmap", desc: "Compare the values at intersections of two dimensions." },
  { id: "echarts_boxplot", label: "Box plot", desc: "Show the median, quartiles, and range of a numeric metric by group." },
  { id: "echarts_treemap", label: "Treemap", desc: "Compare nonnegative values by rectangle size." },
];

export const BREAKDOWN_CHARTS = new Set([
  "echarts_bar", "echarts_horizontal_bar", "echarts_dot_plot", "echarts_line",
  "echarts_step_line", "echarts_area", "echarts_stacked_area", "echarts_heatmap", "table",
]);

export const AGGREGATIONS = [
  { id: "COUNT", label: "Count of Rows" },
  { id: "SUM", label: "Sum" },
  { id: "AVG", label: "Average (Mean)" },
  { id: "MIN", label: "Minimum" },
  { id: "MAX", label: "Maximum" },
  { id: "MEDIAN", label: "Median" },
  { id: "COUNT_DISTINCT", label: "Count Distinct" },
];

export const TIME_GRAINS = [
  { id: "", label: "Raw Date (No Bucketing)" },
  { id: "day", label: "Day" },
  { id: "week", label: "Week" },
  { id: "month", label: "Month" },
  { id: "quarter", label: "Quarter" },
  { id: "year", label: "Year" },
];

export const FILTER_OPERATORS = [
  { id: "eq", label: "Equals (=)" },
  { id: "neq", label: "Not Equals (!=)" },
  { id: "gt", label: "Greater Than (>)" },
  { id: "gte", label: "Greater / Equal (>=)" },
  { id: "lt", label: "Less Than (<)" },
  { id: "lte", label: "Less / Equal (<=)" },
  { id: "contains", label: "Contains Text" },
  { id: "is_null", label: "Is Null" },
  { id: "is_not_null", label: "Is Not Null" },
];
