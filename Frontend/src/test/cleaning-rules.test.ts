import { describe, expect, it } from "vitest";
import { buildSuggestedRules } from "@/lib/cleaning-rules";
import type { InspectionReport } from "@/types/api";

describe("buildSuggestedRules", () => {
  it("preserves the highest-priority date parsing rule instead of overwriting with lower-priority rules", () => {
    const report: InspectionReport = {
      total_rows: 100,
      columns: [
        { name: "signup_date", dtype: "String", inferred_type: "string", missing_count: 2, missing_percentage: 2.0 },
        { name: "amount", dtype: "Float64", inferred_type: "numeric", missing_count: 5, missing_percentage: 5.0 },
      ],
      preview: [],
      issues: [
        {
          id: "date_text:signup_date:parse_date",
          type: "date_text",
          column: "signup_date",
          count: 98,
          severity: "high",
          suggestion: "Parse to Datetime (mixed formats)",
          action: "parse_date",
          confidence_score: 93.0,
        },
        {
          id: "missing_values:amount:fill_median",
          type: "missing_values",
          column: "amount",
          count: 5,
          severity: "medium",
          suggestion: "Fill with Median",
          action: "fill_median",
          confidence_score: 96.0,
        },
        {
          id: "missing_values:signup_date:drop_rows",
          type: "missing_values",
          column: "signup_date",
          count: 2,
          severity: "medium",
          suggestion: "Drop Missing Rows",
          action: "drop_rows",
          confidence_score: 95.0,
        },
        {
          id: "near_duplicate_categories:signup_date:standardize_categories",
          type: "near_duplicate_categories",
          column: "signup_date",
          count: 4,
          severity: "medium",
          suggestion: "Merge Near-Duplicate Categories",
          action: "standardize_categories",
          confidence_score: 80.0,
        },
      ],
    };

    const rules = buildSuggestedRules(report);
    expect(rules.signup_date?.action).toBe("parse_date");
    expect(rules.amount?.action).toBe("fill_median");
  });
});
