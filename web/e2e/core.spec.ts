import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// Two overlapping clusters, so models score well but not trivially. Same numbers on every run.
function csv(rows = 240) {
  let s = 7;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const lines = ["a,b,colour,label"];
  for (let i = 0; i < rows; i++) {
    const y = i % 2;
    lines.push(`${(rnd() + y * 0.6).toFixed(4)},${(rnd() - y * 0.5).toFixed(4)},${rnd() > 0.5 ? "red" : "blue"},${y ? "yes" : "no"}`);
  }
  return Buffer.from(lines.join("\n"));
}

async function register(page: Page, estimator: string, name: string) {
  await page.goto("/models");
  const card = page.getByRole("region", { name: "Register a built-in model" });
  await card.getByLabel("Estimator").selectOption(estimator);
  await card.getByLabel("Name").fill(name);
  await card.getByRole("button", { name: "Register model" }).click();
  await expect(page.getByRole("button", { name: `Delete ${name}` })).toBeVisible();
}

async function newExperiment(page: Page, model: string, name: string) {
  await page.goto("/experiments/new");
  const select = page.getByRole("combobox", { name: /^Model/ });
  await select.selectOption((await select.locator("option", { hasText: model }).getAttribute("value"))!);
  const data = page.getByLabel("Dataset version");
  await data.selectOption((await data.locator("option", { hasText: "clusters" }).getAttribute("value"))!);
  await page.getByLabel("Name").fill(name);
}

test.describe.configure({ mode: "serial" });

test("upload a dataset and page through it", async ({ page }) => {
  await page.goto("/datasets");
  await page.getByLabel("File").setInputFiles({ name: "clusters.csv", mimeType: "text/csv", buffer: csv() });
  await page.getByLabel("Name").fill("clusters");
  await page.getByLabel("Target column").fill("label");
  await page.getByRole("button", { name: "Upload" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "clusters" })).toBeVisible();
  const preview = page.getByRole("region", { name: "Data preview" });
  await expect(preview.locator("tbody tr")).toHaveCount(20);
  await expect(preview.getByText("Rows 1–20 of 240")).toBeVisible();
  await preview.getByRole("button", { name: "Next" }).click();
  await expect(preview.locator("tbody tr").first().locator("td").first()).toHaveText("21");
  await expect(preview.locator("tbody tr")).toHaveCount(20);
});

test("register two models, train both, compare them", async ({ page }) => {
  await register(page, "LogisticRegression", "e2e-logreg");
  await register(page, "DecisionTreeClassifier", "e2e-tree");
  for (const [model, name] of [
    ["e2e-logreg", "run-logreg"],
    ["e2e-tree", "run-tree"],
  ]) {
    await newExperiment(page, model, name);
    await page.getByLabel("Cross-validation").selectOption("3");
    await page.getByRole("button", { name: "Start experiment" }).click();
    await page.getByRole("link", { name: "View result" }).click();
    await expect(page.getByRole("columnheader", { name: "3-fold CV" })).toBeInViewport();
    await expect(page.getByRole("heading", { name: "Confusion matrix (test)" })).toBeVisible();
  }
  await page.goto("/results");
  await page.getByLabel("Select run-logreg").check();
  await page.getByLabel("Select run-tree").check();
  await page.getByRole("button", { name: "Compare (2)" }).click();
  await expect(page.getByRole("heading", { name: "Compare results" })).toBeVisible();
  await expect(page.getByRole("rowheader", { name: "balanced_accuracy" })).toBeVisible();
  await expect(page.locator("td.best").first()).toBeVisible();
});

test("predict on new rows and download them", async ({ page }) => {
  await page.goto("/datasets");
  const rows = csv(5).toString().split("\n").map((l) => l.split(",").slice(0, 3).join(",")); // no label column
  await page.getByLabel("File").setInputFiles({ name: "new.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n")) });
  await page.getByLabel("Name").fill("zz-new-rows");
  await page.getByRole("button", { name: "Upload" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "zz-new-rows" })).toBeVisible();
  await page.getByRole("link", { name: "Run an experiment" }).click();
  await page.getByRole("combobox", { name: /^Kind/ }).selectOption("predict");
  const select = page.getByRole("combobox", { name: /^Model/ });
  await select.selectOption((await select.locator("option", { hasText: "e2e-logreg" }).getAttribute("value"))!);
  await page.getByRole("button", { name: "Start experiment" }).click();
  await page.getByRole("link", { name: "View result" }).click();
  await expect(page.getByRole("columnheader", { name: "probability_yes" })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download CSV" }).click();
  expect((await download).suggestedFilename()).toContain("predictions.csv");
});

test("cancel a running job, resume it, then delete it", async ({ page }) => {
  await register(page, "SGDClassifier", "e2e-sgd");
  await newExperiment(page, "e2e-sgd", "run-sgd");
  await page.getByRole("spinbutton", { name: "Epochs", exact: true }).fill("2000");
  await page.getByRole("spinbutton", { name: "Batch size" }).fill("1");
  await page.getByLabel("Checkpoint every (epochs)").fill("1");
  await page.getByRole("button", { name: "Start experiment" }).click();
  await expect(page.getByText(/train: epoch \d+\/2000/)).toBeVisible();
  await page.getByRole("button", { name: "Cancel job" }).click();
  await page.getByRole("button", { name: "Resume from last checkpoint" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "run-sgd (resumed)" })).toBeVisible();
  await expect(page.getByText(/train: epoch \d+\/2000/)).toBeVisible();
  await page.getByRole("button", { name: "Cancel job" }).click();
  page.on("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Delete experiment" }).click();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await expect(page.getByRole("link", { name: "run-sgd (resumed)" })).toHaveCount(0);
});

test("the Advisor explains what it needs instead of guessing", async ({ page }) => {
  await page.goto("/advisor");
  await page.getByLabel("Dataset version").selectOption({ index: 1 });
  await page.getByRole("button", { name: "Predict" }).click();
  await expect(page.getByRole("alert")).toContainText("No measurements for this device");
});

for (const scheme of ["light", "dark"] as const)
  test(`no serious accessibility problems (${scheme})`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    for (const path of ["/", "/datasets", "/models", "/experiments/new", "/results", "/advisor", "/hardware", "/settings"]) {
      await page.goto(path);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await expect(page.locator("p[role=status]")).toHaveCount(0); // loading finished
      const { violations } = await new AxeBuilder({ page }).analyze();
      const bad = violations.filter((v) => v.impact === "serious" || v.impact === "critical");
      expect(bad.map((v) => `${path} ${v.id}: ${v.nodes.map((n) => n.target).join(" | ")}`)).toEqual([]);
    }
  });
