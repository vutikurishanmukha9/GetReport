import { expect, test } from "@playwright/test";

test.use({ viewport: { width: 320, height: 800 } });

async function expectPageToFit(page) {
  await expect.poll(() => page.evaluate(() =>
    document.documentElement.scrollWidth <= document.documentElement.clientWidth
  )).toBe(true);
}

test("navigate by keyboard and open the dataset dialog at 320 pixels", async ({ page }) => {
  await page.goto("/");
  const workspaceLink = page.getByRole("main").getByRole("link", { name: "Start Analyzing", exact: true }).first();
  await workspaceLink.focus();
  await page.keyboard.press("Enter");

  await expect(page.getByRole("heading", { name: "Start a data audit" })).toBeVisible();
  await expect(page.getByRole("main")).toBeFocused();
  await expectPageToFit(page);

  const connect = page.getByRole("button", { name: "Connect Snowflake" });
  await connect.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: /Snowflake Data Warehouse/ });
  await expect(dialog).toBeVisible();
  await expect.poll(() => dialog.evaluate(({ scrollWidth, clientWidth }) => scrollWidth - clientWidth)).toBeLessThanOrEqual(1);
  await page.keyboard.press("Escape");
  await expect(connect).toBeFocused();
});

test("SQL Studio keeps its controls reachable at 320 pixels", async ({ page }) => {
  await page.goto("/analytics?studio=sql");
  await expect(page.getByRole("heading", { name: "DuckDB Analytical SQL Studio" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Hide Inspector" })).toBeVisible();
  await expectPageToFit(page);
});
