const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const net = require("node:net");
const { spawn } = require("node:child_process");
const { chromium } = require("playwright");

const root = path.join(__dirname, "..");

async function availablePort() {
  return await new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const port = server.address().port;
      server.close(error => error ? reject(error) : resolve(port));
    });
  });
}

async function waitForServer(url, child, stderr) {
  const started = Date.now();
  while (Date.now() - started < 20000) {
    if (child.exitCode !== null) {
      throw new Error("Application exited before startup:\n" + stderr.join(""));
    }
    try {
      const response = await fetch(url + "/api/health");
      if (response.ok) return;
    } catch {}
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  throw new Error("Application did not become ready:\n" + stderr.join(""));
}

async function createRecord(page, pageId, buttonText, values) {
  await page.locator('[data-page="' + pageId + '"]').click();
  await page.locator(".page-head .actions button").filter({ hasText: buttonText }).click();
  const modal = page.locator("#modal");
  await modal.waitFor({ state: "visible" });
  for (const [name, value] of Object.entries(values)) {
    const field = modal.locator('[name="' + name + '"]');
    if (await field.evaluate(element => element.tagName === "SELECT")) {
      await field.selectOption(String(value));
    } else {
      await field.fill(String(value));
    }
  }
  await modal.getByRole("button", { name: "Сохранить запись" }).click();
  await modal.waitFor({ state: "hidden" });
}

async function main() {
  const port = await availablePort();
  const baseUrl = "http://127.0.0.1:" + port;
  const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), "production-agents-e2e-"));
  const stderr = [];
  const child = spawn(
    process.env.PYTHON || "python",
    ["main.py"],
    {
      cwd: root,
      env: {
        ...process.env,
        HOME: tempHome,
        USERPROFILE: tempHome,
        PRODUCTION_AGENTS_HOST: "127.0.0.1",
        PRODUCTION_AGENTS_PORT: String(port),
        PRODUCTION_AGENTS_OPEN_BROWSER: "0",
      },
      stdio: ["ignore", "ignore", "pipe"],
    }
  );
  child.stderr.setEncoding("utf8");
  child.stderr.on("data", chunk => stderr.push(chunk));

  let browser;
  try {
    await waitForServer(baseUrl, child, stderr);
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({ viewport: { width: 1365, height: 900 } });
    const pageErrors = [];
    page.on("pageerror", error => pageErrors.push(error.stack || error.message));

    await page.goto(baseUrl, { waitUntil: "networkidle" });
    await page.locator("#content h1").waitFor();
    assert.match(await page.locator("#content h1").innerText(), /Панель предприятия/);

    for (const [id, heading] of [
      ["overview", "Панель предприятия"],
      ["materials", "Склад и материалы"],
      ["production", "Производство"],
      ["suppliers", "Поставщики"],
      ["analysis", "ИИ-аналитика"],
      ["agents", "Комната агентов"],
      ["data", "Данные и настройки"],
    ]) {
      await page.locator('[data-page="' + id + '"]').click();
      assert.match(await page.locator("#content h1").innerText(), new RegExp(heading));
    }
    await page.locator('[data-page="agents"]').click();
    await page.getByRole("button", { name: "Открыть монитор" }).first().click();
    assert.match(await page.locator("#agentModalTitle").innerText(), /Монитор: Аналитик/);
    await page.locator("#agentModalClose").click();
    assert.equal(await page.locator("#agentModal").isVisible(), false);

    // Save enterprise settings and validate them after a full page reload.
    await page.locator('[data-page="data"]').click();
    await page.locator("#companyName").fill("E2E Test Workspace");
    await page.locator("#currency").fill("RUB");
    await page.locator("#budget").fill("100000");
    await page.locator("#horizon").fill("30");
    await page.locator("#safetyDays").fill("7");
    await page.getByRole("button", { name: "Сохранить параметры" }).click();
    await page.waitForFunction(() =>
      document.querySelector("#companyPill")?.textContent === "E2E Test Workspace"
    );

    // Create a connected enterprise data set through the real UI.
    await createRecord(page, "materials", "Добавить материал", {
      sku: "RAW-001",
      name: "Листовой металл",
      unit: "кг",
      opening_stock: "120",
      minimum_stock: "20",
      safety_stock: "10",
      notes: "Browser test",
    });
    await createRecord(page, "production", "Изделие", {
      sku: "PRODUCT-001",
      name: "Корпус изделия",
      unit: "шт.",
    });
    const productId = await page.evaluate(async () => {
      const response = await fetch("/api/workspace");
      const data = await response.json();
      return data.workspace.products[0].id;
    });
    const materialId = await page.evaluate(async () => {
      const response = await fetch("/api/workspace");
      const data = await response.json();
      return data.workspace.materials[0].id;
    });
    await createRecord(page, "production", "Норма сырья", {
      product_id: productId,
      material_id: materialId,
      quantity_per_unit: "2.5",
    });
    await createRecord(page, "suppliers", "Поставщик", {
      name: "Поставщик E2E",
      contact: "test@example.invalid",
      notes: "Тестовый контрагент",
    });
    const supplierId = await page.evaluate(async () => {
      const response = await fetch("/api/workspace");
      const data = await response.json();
      return data.workspace.suppliers[0].id;
    });
    await createRecord(page, "suppliers", "Условия поставки", {
      supplier_id: supplierId,
      material_id: materialId,
      unit_price: "125.50",
      currency: "RUB",
      lead_time_days: "3",
      min_order_qty: "5",
      pack_size: "5",
      max_quantity: "500",
      reliability: "97",
    });
    await createRecord(page, "production", "Задание выпуска", {
      product_id: productId,
      quantity: "20",
      planned_date: new Date().toISOString().slice(0, 10),
      status: "planned",
      reference: "E2E-PLAN-001",
    });

    // A signed stock correction is represented by a negative adjustment.
    await page.locator('[data-page="materials"]').click();
    await page.locator(".page-head .actions button").filter({ hasText: "Складское движение" }).click();
    await page.locator('#modal [name="type"]').selectOption("adjustment");
    await page.locator('#modal [name="quantity"]').fill("-3.5");
    await page.locator('#modal [name="note"]').fill("Корректировка по инвентаризации");
    await page.locator('#modal [name="date"]').fill(new Date().toISOString().slice(0, 10));
    assert.equal(await page.locator('#modal [name="quantity"]').getAttribute("min"), null);
    await page.locator("#modal").getByRole("button", { name: "Сохранить запись" }).click();
    await page.locator("#modal").waitFor({ state: "hidden" });
    const materialRow = page.locator("#content tr").filter({ hasText: "RAW-001" });
    await materialRow.waitFor();
    assert.match(await materialRow.innerText(), /116,5|116\.5/);

    // CSV template and CSV import must both work in a real browser.
    await page.locator('[data-page="data"]').click();
    await page.locator("#csvEntity").selectOption("materials");
    const templateDownloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "Скачать шаблон" }).click();
    const templateDownload = await templateDownloadPromise;
    assert.equal(templateDownload.suggestedFilename(), "materials-template.csv");

    await page.locator("#csvFile").setInputFiles({
      name: "additional-material.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        "sku,name,unit,opening_stock,minimum_stock,safety_stock,notes\n" +
        "RAW-002,Крепёж,шт.,500,50,25,Импортировано через браузер\n",
        "utf8"
      ),
    });
    await page.getByRole("button", { name: "Импортировать CSV" }).click();
    await page.getByText("Импортировано строк: 1").waitFor();

    // Export and re-import the actual workspace JSON.
    const exportDownloadPromise = page.waitForEvent("download");
    await page.locator('a[href="/api/export"]').click();
    const exportDownload = await exportDownloadPromise;
    assert.equal(exportDownload.suggestedFilename(), "production-workspace.json");
    const exportPath = await exportDownload.path();
    const exportedJson = fs.readFileSync(exportPath);
    const parsedExport = JSON.parse(exportedJson.toString("utf8"));
    assert.equal(parsedExport.company.name, "E2E Test Workspace");
    assert.equal(parsedExport.materials.length, 2);

    await page.locator("#jsonFile").setInputFiles({
      name: "backup.json",
      mimeType: "application/json",
      buffer: exportedJson,
    });
    page.once("dialog", dialog => dialog.accept());
    await page.getByRole("button", { name: "Загрузить резервную копию" }).click();
    await page.getByText("Рабочая область загружена").waitFor();

    // A failed delete must roll back in-memory state instead of hiding the row.
    await page.locator('[data-page="materials"]').click();
    let failNextPut = true;
    await page.route("**/api/workspace", async route => {
      if (failNextPut && route.request().method() === "PUT") {
        failNextPut = false;
        await route.fulfill({
          status: 500,
          contentType: "application/json",
          body: JSON.stringify({ error: "E2E simulated persistence failure" }),
        });
      } else {
        await route.continue();
      }
    });
    const importedRow = page.locator("#content tr").filter({ hasText: "RAW-002" });
    await importedRow.waitFor();
    page.once("dialog", dialog => dialog.accept());
    await importedRow.locator('[data-delete="materials"]').click();
    await page.getByText(/Удаление отменено/).waitFor();
    await importedRow.waitFor({ state: "visible" });
    await page.unrouteAll();

    // The local service must not fabricate an AI result when Ollama is offline.
    await page.locator('[data-page="analysis"]').click();
    await page.locator("#runBtn").waitFor();
    assert.equal(await page.locator("#runBtn").isDisabled(), true);
    assert.match(await page.locator("#connText").innerText(), /Ollama/);

    // The layout must remain usable at a mobile viewport.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('[data-page="materials"]').click();
    assert.match(await page.locator("#content h1").innerText(), /Склад и материалы/);

    await page.reload({ waitUntil: "networkidle" });
    await page.locator("#content h1").waitFor();
    await page.locator('[data-page="materials"]').click();
    await page.getByText("Листовой металл", { exact: true }).first().waitFor();
    assert.deepEqual(pageErrors, [], "Chromium reported uncaught page errors");

    process.stdout.write(
      "Chromium E2E passed: navigation, settings, linked master data, signed adjustment, " +
      "CSV import/template, JSON backup/restore, delete rollback, offline guard and mobile layout.\n"
    );
  } finally {
    if (browser) await browser.close();
    child.kill("SIGTERM");
    fs.rmSync(tempHome, { recursive: true, force: true });
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
