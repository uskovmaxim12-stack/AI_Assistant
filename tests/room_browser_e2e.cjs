const { spawn } = require('node:child_process');
const http = require('node:http');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const calls = { analyst: 0, procurement: 0, coordinator: 0 };
let pythonProcess, browser, ollamaServer, appLog = '';

function sendJson(res, status, value) {
  const body = Buffer.from(JSON.stringify(value));
  res.writeHead(status, { 'Content-Type': 'application/json', 'Content-Length': body.length });
  res.end(body);
}
function fakeOllama() {
  return http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/api/tags')
      return sendJson(res, 200, { models: [{ name: 'room-test:latest' }] });
    if (req.method !== 'POST' || req.url !== '/api/chat')
      return sendJson(res, 404, { error: 'not found' });
    let body = '';
    req.setEncoding('utf8');
    req.on('data', chunk => { body += chunk; });
    req.on('end', () => {
      try {
        const payload = JSON.parse(body);
        const system = payload.messages[0].content;
        const input = JSON.parse(payload.messages[payload.messages.length - 1].content);
        const match = system.match(/ТВОЯ РОЛЬ:\s*([^\.]+)/);
        const name = match ? match[1] : '';
        const role = name.includes('Аналитик') ? 'analyst'
          : name.includes('Снабженец') ? 'procurement'
          : name.includes('Координатор') ? 'coordinator' : '';
        if (!role) return sendJson(res, 400, { error: 'unknown role' });
        calls[role] += 1;
        const step = Number(input.round || 1);
        let output;
        if (role === 'analyst' && step === 1) {
          output = { status: 'blocked', public_update: 'Не хватает даты поставки.',
            reason_summary: 'Без срока нельзя проверить реализуемость закупки.',
            plan: ['Получить дату от менеджера'],
            action: { type: 'ask_manager', question: 'Какая крайняя дата поставки?' }, final_report: '' };
        } else if (role === 'procurement' && step === 1) {
          output = { status: 'continue', public_update: 'Снабженец проверил требования.',
            reason_summary: 'Передаю аналитику, что проверить.', plan: ['Сверить предложения'],
            action: { type: 'send_message', to: 'analyst', subject: 'Проверь данные',
              content: 'Нужна проверка исходных условий.' }, final_report: '' };
        } else if (role === 'coordinator' && step === 1) {
          output = { status: 'continue', public_update: 'Координатор нашёл пробел.',
            reason_summary: 'Фиксирую пробел для команды.', plan: ['Проверить условия'],
            action: { type: 'record_finding', title: 'Не указан срок',
              details: 'Нужен подтверждённый срок поставки.',
              confidence: 'high', source: 'provided_task' }, final_report: '' };
        } else {
          output = { status: 'done', public_update: role + ' проверил ответы команды и закончил работу.',
            reason_summary: 'Результаты сверены с сообщениями команды.',
            plan: ['Передать итог'], action: { type: 'none' },
            final_report: 'Итог агента ' + role + ': работа завершена.' };
        }
        sendJson(res, 200, { message: { content: JSON.stringify(output) } });
      } catch (error) {
        sendJson(res, 500, { error: String(error) });
      }
    });
  });
}
async function waitForRoom(url) {
  const end = Date.now() + 15000;
  while (Date.now() < end) {
    if (pythonProcess.exitCode !== null) throw new Error('Room server exited: ' + appLog);
    try { if ((await fetch(url)).ok) return; } catch (_) {}
    await new Promise(resolve => setTimeout(resolve, 150));
  }
  throw new Error('Room server did not start: ' + appLog);
}
(async () => {
  const errors = [];
  try {
    ollamaServer = fakeOllama();
    await new Promise(resolve => ollamaServer.listen(0, '127.0.0.1', resolve));
    const ollamaPort = ollamaServer.address().port;
    pythonProcess = spawn(process.env.PYTHON || 'python', ['-m', 'experimental_agent_room.server'], {
      cwd: root,
      env: { ...process.env, AGENT_ROOM_HOST: '127.0.0.1', AGENT_ROOM_PORT: '8766',
        AGENT_ROOM_OPEN_BROWSER: '0', OLLAMA_HOST: 'http://127.0.0.1:' + ollamaPort },
      stdio: ['ignore', 'pipe', 'pipe']
    });
    pythonProcess.stdout.on('data', chunk => { appLog += chunk.toString(); });
    pythonProcess.stderr.on('data', chunk => { appLog += chunk.toString(); });
    await waitForRoom('http://127.0.0.1:8766/api/models');
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:8766', { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => document.getElementById('start').disabled === false);
    await page.locator('#task').fill('Подготовить закупку и выяснить, каких данных не хватает.');
    await page.locator('#context').fill('Срок поставки пока не определён.');
    await page.locator('#start').click();
    await page.waitForFunction(() => document.getElementById('questions').textContent.includes('Какая крайняя дата поставки?'), null, { timeout: 20000 });
    await page.locator('#managerReply').fill('Поставка требуется не позднее 20 января.');
    await page.locator('#replyButton').click();
    await page.waitForFunction(() => document.getElementById('runStatus').textContent.includes('Готово'), null, { timeout: 20000 });
    await page.locator('[data-monitor="procurement"]').click();
    const desks = await page.locator('#agents').innerText();
    const monitor = await page.locator('#monitorDetail').innerText();
    const messages = await page.locator('#messages').innerText();
    const board = await page.locator('#board').innerText();
    assert.equal((desks.match(/Закончил/g) || []).length, 3);
    assert.match(monitor, /Запрос к модели/);
    assert.match(monitor, /Ответ модели/);
    assert.match(monitor, /ТВОЯ РОЛЬ|task_from_manager/);
    assert.match(messages, /Проверь данные/);
    assert.match(messages, /Ответ менеджера/);
    assert.match(board, /Не указан срок/);
    assert.deepEqual(errors, []);
    assert.ok(calls.analyst >= 2 && calls.procurement >= 3 && calls.coordinator >= 3);
    process.stdout.write('Experimental room Chromium E2E passed: three independent sessions, tools, addressed messages, manager reply/resume and live monitors.\n');
  } catch (error) {
    process.stderr.write(String(error.stack || error) + '\n' + appLog + '\n');
    process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (pythonProcess && pythonProcess.exitCode === null) {
      pythonProcess.kill('SIGTERM');
      await new Promise(resolve => setTimeout(resolve, 300));
      if (pythonProcess.exitCode === null) pythonProcess.kill('SIGKILL');
    }
    if (ollamaServer) await new Promise(resolve => ollamaServer.close(resolve));
  }
})();
