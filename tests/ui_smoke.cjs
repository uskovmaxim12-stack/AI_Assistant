const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { JSDOM, VirtualConsole } = require("jsdom");

const html = fs.readFileSync(
  path.join(__dirname, "..", "production_agents", "web", "index.html"),
  "utf8"
);

function emptyWorkspace() {
  return {
    schema_version: 1,
    company: { name: "", currency: "RUB" },
    settings: { planning_horizon_days: 30, safety_days: 7, budget: 0 },
    materials: [],
    products: [],
    bom: [],
    suppliers: [],
    offers: [],
    movements: [],
    production_orders: [],
  };
}

async function main() {
  let savedWorkspace = emptyWorkspace();
  let saveCount = 0;
  const jsdomErrors = [];
  const browserErrors = [];
  const apiCalls = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on("jsdomError", error => jsdomErrors.push(error.message));

  const dom = new JSDOM(html, {
    url: "http://127.0.0.1:8765/",
    runScripts: "dangerously",
    pretendToBeVisual: true,
    virtualConsole,
    beforeParse(window) {
      window.addEventListener("error", event => {
        browserErrors.push(event.error?.stack || event.message);
      });
      window.confirm = () => true;
      window.fetch = async (url, options = {}) => {
        const method = options.method || "GET";
        apiCalls.push({ url: String(url), method });
        let payload = {};
        if (method === "GET" && url === "/api/workspace") {
          payload = { workspace: savedWorkspace };
        } else if (method === "GET" && url === "/api/models") {
          payload = { available: false, models: [], error: "Ollama test stub" };
        } else if (method === "PUT" && url === "/api/workspace") {
          savedWorkspace = JSON.parse(options.body);
          saveCount += 1;
          payload = { saved: true, workspace: savedWorkspace };
        } else {
          throw new Error("Unexpected API call: " + method + " " + url);
        }
        return {
          ok: true,
          status: 200,
          json: async () => payload,
        };
      };
      Object.defineProperty(window.crypto, "randomUUID", {
        configurable: true,
        value: (() => {
          let count = 0;
          return () => "test-id-" + (++count);
        })(),
      });
    },
  });

  const { window } = dom;
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const click = element => {
    assert.ok(element, "Expected clickable element was not found");
    element.dispatchEvent(new window.MouseEvent("click", {
      bubbles: true,
      cancelable: true,
    }));
  };

  await wait(30);
  assert.match(
    window.document.querySelector("#content h1")?.textContent || "",
    /Панель предприятия/,
    "Initial UI render failed. Content: "
      + window.document.querySelector("#content")?.textContent
      + "; browser errors: " + jsdomErrors.join(" | ")
      + "; window errors: " + browserErrors.join(" | ")
      + "; API calls: " + JSON.stringify(apiCalls)
      + "; saved workspace: " + JSON.stringify(savedWorkspace)
  );

  // Navigation buttons must respond.
  click(window.document.querySelector('[data-page="materials"]'));
  assert.match(window.document.querySelector("#content h1").textContent, /Склад и материалы/);

  // Add a material using the real modal/form handler and save API.
  const addMaterial = [...window.document.querySelectorAll("button")]
    .find(button => button.textContent.includes("Добавить материал"));
  click(addMaterial);
  assert.ok(window.document.querySelector("#modal").classList.contains("open"));

  const values = {
    sku: "RAW-001",
    name: "Тестовый лист",
    unit: "кг",
    opening_stock: "120",
    minimum_stock: "20",
    safety_stock: "30",
    notes: "UI smoke test",
  };
  for (const [name, value] of Object.entries(values)) {
    const input = window.document.querySelector('[name="' + name + '"]');
    assert.ok(input, "Missing form field: " + name);
    input.value = value;
  }
  window.document.querySelector("#modalForm").dispatchEvent(
    new window.Event("submit", { bubbles: true, cancelable: true })
  );
  await wait(30);
  assert.equal(savedWorkspace.materials.length, 1);
  assert.match(window.document.querySelector("#content").textContent, /Тестовый лист/);
  assert.ok(saveCount >= 1);
  assert.ok(!window.document.querySelector("#modal").classList.contains("open"));

  // Edit button must open a populated form and persist the updated record.
  click(window.document.querySelector('[data-edit="materials"]'));
  assert.ok(window.document.querySelector("#modal").classList.contains("open"));
  const nameInput = window.document.querySelector('[name="name"]');
  assert.equal(nameInput.value, "Тестовый лист");
  nameInput.value = "Лист после редактирования";
  window.document.querySelector("#modalForm").dispatchEvent(
    new window.Event("submit", { bubbles: true, cancelable: true })
  );
  await wait(30);
  assert.equal(savedWorkspace.materials[0].name, "Лист после редактирования");
  assert.match(window.document.querySelector("#content").textContent, /Лист после редактирования/);

  // Delete must be wired and persisted.
  click(window.document.querySelector('[data-delete="materials"]'));
  await wait(30);
  assert.equal(savedWorkspace.materials.length, 0);
  assert.doesNotMatch(window.document.querySelector("#content").textContent, /Лист после редактирования/);

  // Every navigation item must render its own page without a JS error.
  for (const [name, heading] of [
    ["overview", "Панель предприятия"],
    ["materials", "Склад и материалы"],
    ["production", "Производство"],
    ["suppliers", "Поставщики"],
    ["analysis", "ИИ-аналитика"],
    ["agents", "Комната агентов"],
    ["data", "Данные и настройки"],
  ]) {
    click(window.document.querySelector('[data-page="' + name + '"]'));
    assert.match(window.document.querySelector("#content h1")?.textContent || "", new RegExp(heading));
  }

  click(window.document.querySelector('[data-page="agents"]'));
  const monitorButton = [...window.document.querySelectorAll("button")]
    .find(button => button.textContent.includes("Открыть монитор"));
  click(monitorButton);
  assert.ok(window.document.querySelector("#agentModal").classList.contains("open"));
  assert.match(window.document.querySelector("#agentModalBody").textContent, /Что агент отправил модели/);
  click(window.document.querySelector("#agentModalClose"));
  assert.ok(!window.document.querySelector("#agentModal").classList.contains("open"));

  await wait(20);
  assert.deepEqual(jsdomErrors, [], "The UI raised browser runtime errors");
  dom.window.close();
  process.stdout.write("UI smoke test passed: navigation, create, edit, delete, settings and all page renders.\n");
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
