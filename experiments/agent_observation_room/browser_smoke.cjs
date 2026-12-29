const assert = require('node:assert/strict');
const path = require('node:path');
const net = require('node:net');
const { spawn } = require('node:child_process');
const { chromium } = require('playwright');

async function waitForPort(port, timeoutMs = 8000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      await new Promise((resolve, reject) => {
        const socket = net.connect(port, '127.0.0.1', resolve);
        socket.on('error', reject);
        socket.setTimeout(500, () => socket.destroy(new Error('timeout')));
        socket.on('close', () => {});
      });
      return;
    } catch {
      await new Promise(resolve => setTimeout(resolve, 100));
    }
  }
  throw new Error('Agent Observation Room server did not start');
}

(async () => {
  const repoRoot = path.resolve(__dirname, '../..');
  const port = 18977;
  const server = spawn(process.env.PYTHON || 'python', [
    '-m', 'experiments.agent_observation_room',
  ], {
    cwd: repoRoot,
    stdio: 'ignore',
    env: { ...process.env, AGENT_ROOM_OPEN_BROWSER: '0', AGENT_ROOM_PORT: String(port) },
  });
  let browser;
  const jsErrors = [];
  let replies = 0;
  try {
    await waitForPort(port);
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', error => jsErrors.push(String(error)));

    const agents = {};
    for (const [role, model, name, task] of [
      ['coordinator', 'coord-model:latest', 'Координатор', 'Распределяет поручения'],
      ['analyst', 'analyst-model:latest', 'Аналитик', 'Проверяет остатки'],
      ['buyer', 'buyer-model:latest', 'Закупщик', 'Сравнивает предложения'],
      ['auditor', 'audit-model:latest', 'Контролёр', 'Проверяет проект'],
    ]) {
      agents[role] = {
        name, model, status: 'working', task, steps: 2, tool_calls: 1,
        plan: ['Изучить входные данные', 'Вызвать инструмент', 'Передать вывод команде'],
        rationale: 'Краткое обоснование на основе полученных данных.',
        last_action: 'inspect_workspace', last_result: { source: 'workspace JSON' },
        events: [
          { seq: 1, at: new Date().toISOString(), agent: role, kind: 'model_request', data: { model, step: 1, messages: [{ role: 'system', content: 'role: ' + role }, { role: 'user', content: 'task from manager' }] } },
          { seq: 2, at: new Date().toISOString(), agent: role, kind: 'model_response', data: { model, duration_ms: 24, response: { status: 'continue', update: task, rationale: 'Есть реальные данные для проверки.' } } },
          { seq: 3, at: new Date().toISOString(), agent: role, kind: 'tool_started', data: { tool: 'inspect_workspace', arguments: {} } },
          { seq: 4, at: new Date().toISOString(), agent: role, kind: 'tool_result', data: { tool: 'inspect_workspace', ok: true, result: { materials: [], suppliers: [], offers: [] } } },
        ],
      };
    }
    const state = {
      run_id: 'room-browser-test', task: 'Проверить потребность и выбрать поставщика', status: 'running',
      started_at: new Date().toISOString(), agents, last_seq: 4, messages: [
        { id: 'm1', at: new Date().toISOString(), sender: 'coordinator', recipient: 'analyst', subject: 'Поручение', body: 'Проверь склад и потребность.', kind: 'task' },
      ],
      questions: [{ id: 'q1', agent: 'buyer', question: 'Какой максимальный срок поставки допустим?', why_needed: 'В исходном задании срок не указан.', status: 'pending' }],
      draft: null, validation: null, final_report: null,
      models: { coordinator: 'coord-model:latest', analyst: 'analyst-model:latest', buyer: 'buyer-model:latest', auditor: 'audit-model:latest' },
      events: Object.values(agents).flatMap(agent => agent.events),
    };

    await page.route('**/api/models', route => route.fulfill({
      status: 200, contentType: 'application/json',
      body: JSON.stringify({ available: true, models: ['coord-model:latest', 'analyst-model:latest', 'buyer-model:latest', 'audit-model:latest'] }),
    }));
    await page.route('**/api/workspace-summary', route => route.fulfill({
      status: 200, contentType: 'application/json',
      body: JSON.stringify({ available: false, counts: { materials: 0, suppliers: 0, offers: 0, production_orders: 0 }, read_only: true }),
    }));
    await page.route('**/api/runs', async route => {
      if (route.request().method() === 'POST') {
        const payload = route.request().postDataJSON();
        assert.equal(payload.task, 'Проверить потребность и выбрать поставщика');
        assert.equal(Object.keys(payload.models).length, 4);
        return route.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ run_id: state.run_id, status: 'running' }) });
      }
      return route.continue();
    });
    await page.route('**/api/runs/room-browser-test*', route => route.fulfill({
      status: 200, contentType: 'application/json', body: JSON.stringify(state),
    }));
    await page.route('**/api/runs/room-browser-test/reply', route => {
      replies += 1;
      assert.equal(route.request().postDataJSON().question_id, 'q1');
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ sent: true }) });
    });

    await page.goto(`http://127.0.0.1:${port}/`);
    await page.locator('#taskInput').fill('Проверить потребность и выбрать поставщика');
    await page.locator('#startBtn').click();
    await page.waitForFunction(() => document.querySelectorAll('#roomGrid .desk').length === 4);
    assert.equal(await page.locator('#roomGrid .desk').count(), 4);
    assert.match(await page.locator('#runMeta').innerText(), /room-bro/);
    assert.match(await page.locator('#eventList').innerText(), /Запрос отправлен в модель/);
    assert.match(await page.locator('#messageList').innerText(), /Координатор/);

    await page.locator('[data-open-agent="buyer"]').click();
    assert.match(await page.locator('#monitorTitle').innerText(), /Закупщик/);
    await page.locator('[data-tab="requests"]').click();
    assert.match(await page.locator('#monitorBody').innerText(), /buyer-model:latest/);
    await page.locator('[data-tab="tools"]').click();
    assert.match(await page.locator('#monitorBody').innerText(), /inspect_workspace/);
    await page.locator('#monitorClose').click();

    await page.locator('#questionStack textarea').fill('Не более 10 календарных дней');
    await page.locator('[data-answer="q1"]').click();
    await page.waitForFunction(() => document.querySelector('#toast').textContent.includes('Ответ передан'));
    assert.equal(replies, 1);
    assert.deepEqual(jsErrors, []);

    await page.setViewportSize({ width: 390, height: 844 });
    const noHorizontalOverflow = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 2);
    assert.equal(noHorizontalOverflow, true, 'Room layout overflows horizontally on mobile');
    console.log('Agent room browser smoke passed: four desks, live state, monitor tabs, user reply and mobile layout.');
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
