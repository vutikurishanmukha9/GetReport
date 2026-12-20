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
    const approve = page.getByRole("button", { name: "Approve All", exact: true });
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

  await test.step("Render BI data from the completed audit", async () => {
    await page.getByRole("tab", { name: "Interactive BI", exact: true }).click();
    const biPanel = page.getByRole("tabpanel", { name: "Interactive BI" });
    await expect(biPanel.locator("canvas").first()).toBeVisible();
    await biPanel.getByRole("button", { name: /Aggregated Data/ }).click();
    await expect(biPanel.getByRole("table").first().getByRole("row").nth(1)).toBeVisible();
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
