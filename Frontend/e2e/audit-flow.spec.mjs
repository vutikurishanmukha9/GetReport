import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const ordersFile = fileURLToPath(new URL("./fixtures/audit-orders.csv", import.meta.url));

test("upload, review, explore, and download a dataset audit", async ({ page }) => {
  await test.step("Upload a CSV with a missing amount", async () => {
    await page.goto("/workspace");
    await expect(page.getByRole("heading", { name: "Start a data audit" })).toBeVisible();
    await page.getByLabel("Browse files").setInputFiles(ordersFile);
    await expect(page.getByText("audit-orders.csv", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Start Analysis & Audit (1 Dataset)" }).click();
  });

  await test.step("Review the pending issue and start the audit", async () => {
    const approve = page.getByRole("button", { name: /^Approve All(?: \d+)?$/ });
    await expect(approve).toBeEnabled();
    const [approval] = await Promise.all([
      page.waitForResponse((response) =>
        response.request().method() === "POST" && new URL(response.url()).pathname.endsWith("/issues/approve-all")
      ),
      approve.click(),
    ]);
    expect(approval.ok()).toBe(true);
    await page.getByRole("button", { name: "Lock & Proceed to Analysis" }).click();
    await expect(page.getByRole("region", { name: "Dataset preview" }).getByRole("table")).toContainText("Notebook");
    await page.getByRole("button", { name: "Generate Full Report" }).click();
  });

  await test.step("View the comparison from the completed audit", async () => {
    await page.getByRole("tab", { name: "Before & after", exact: true }).click();
    const comparisonPanel = page.getByRole("tabpanel", { name: "Before & after" });
    await expect(comparisonPanel.getByRole("heading", { name: "Cleaning impact" })).toBeVisible();
    await expect(comparisonPanel.getByRole("rowheader", { name: "amount", exact: true })).toBeVisible();
    await comparisonPanel.getByRole("button", { name: "View row examples" }).click();
    await expect(comparisonPanel.getByRole("tab", { name: /^Edited rows/ })).toBeVisible();
  });

  await test.step("Render BI data from the completed audit", async () => {
    await page.getByRole("tab", { name: "Interactive BI", exact: true }).click();
    const biPanel = page.getByRole("tabpanel", { name: "Interactive BI" });
    await expect(biPanel.locator("canvas").first()).toBeVisible();
    await biPanel.getByRole("button", { name: /Aggregated Data/ }).click();
    await expect(biPanel.getByRole("table").first().getByRole("row").nth(1)).toBeVisible();
  });

  await test.step("Run a schema-aware SQL recipe against the audited dataset", async () => {
    await page.getByRole("tab", { name: "DuckDB SQL Studio", exact: true }).click();
    const sqlPanel = page.getByRole("tabpanel", { name: "DuckDB SQL Studio" });
    const [query] = await Promise.all([
      page.waitForResponse((response) =>
        response.request().method() === "POST" && new URL(response.url()).pathname.endsWith("/query-sql")
      ),
      sqlPanel.getByRole("button", { name: /^Stats:/ }).click(),
    ]);
    expect(query.ok()).toBe(true);
    await expect(sqlPanel.getByRole("region", { name: "SQL query results" }).getByText("valid_count", { exact: true })).toBeVisible();
  });

  await test.step("Download and verify the generated PDF", async () => {
    await page.getByRole("tab", { name: "Export Hub", exact: true }).click();
    const exportPanel = page.getByRole("tabpanel", { name: "Export Hub" });
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      exportPanel.getByRole("button", { name: "Download PDF", exact: true }).click(),
    ]);

    expect(download.suggestedFilename()).toMatch(/\.pdf$/i);
    const pdf = await readFile(await download.path());
    expect(pdf.subarray(0, 5).toString("ascii")).toBe("%PDF-");
  });
});
