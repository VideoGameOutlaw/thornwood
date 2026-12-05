// Browser check of the page in web/dist at 375 px and at desktop width, with Verdana
// substituted for the design font: no sideways overflow, every canvas draws, the buttons and
// the painting work. Screenshots go to $SHOTS (default: the system temp folder).
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { chromium } from 'playwright';

const root = new URL('../dist/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const server = createServer(async (req, res) => {
  try {
    const path = join(root, decodeURIComponent(req.url.split('?')[0]).replace(/\/$/, '/index.html'));
    res.writeHead(200, { 'content-type': types[extname(path)] || 'application/octet-stream' });
    res.end(await readFile(path));
  } catch {
    res.writeHead(404);
    res.end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
const shots = process.env.SHOTS || tmpdir();
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
let failures = 0;
const check = (ok, msg) => { if (!ok) { failures++; console.error('FAIL ' + msg); } else console.log('ok   ' + msg); };

for (const width of [375, 1024, 1200]) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(url);
  await page.addStyleTag({ content: 'body, button, select, input { font-family: Verdana, sans-serif !important; }' });
  await page.waitForFunction(() => /Round 10/.test(document.getElementById('status').textContent));
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check(overflow <= 0, `${width}px: no sideways overflow (${overflow})`);
  const boxes = await page.evaluate(() => [...document.querySelectorAll('input, select, button, canvas')].map((e) => {
    const r = e.getBoundingClientRect();
    const p = e.closest('.panel').getBoundingClientRect();
    return r.left >= p.left - 0.5 && r.right <= p.right + 0.5;
  }));
  check(boxes.every(Boolean), `${width}px: every control stays inside its panel`);
  const drawn = await page.evaluate(() => [...document.querySelectorAll('canvas')].map((c) => {
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let ink = 0;
    for (let i = 3; i < d.length; i += 4 * 7) ink += d[i] > 0;
    return ink;
  }));
  check(drawn.every((n) => n > 50), `${width}px: all canvases draw (${drawn.join(', ')})`);
  check(/native C\+\+ recording/.test(await page.locator('#source').textContent()), `${width}px: presets replay the native recording`);

  await page.getByRole('button', { name: 'Add 1 round' }).click();
  check(/Round 11/.test(await page.getByRole('status', { name: 'Training status' }).textContent()), `${width}px: Add 1 round`);
  await page.getByRole('combobox', { name: 'Dataset' }).selectOption('circles');
  await page.getByRole('button', { name: 'Add 10' }).click();
  await page.getByRole('button', { name: 'Add 10' }).click();
  const st = await page.getByRole('status', { name: 'Training status' }).textContent();
  check(/Round 20/.test(st) && /accuracy (9\d|100)/.test(st), `${width}px: circles reach high accuracy (${st})`);
  await page.screenshot({ path: join(shots, `thornwood-${width}.png`), fullPage: true });

  // Paint a point: training switches to the browser port.
  await page.getByRole('radio', { name: 'Paint orange' }).check();
  const box = await page.getByRole('img', { name: 'Decision surface' }).boundingBox();
  await page.mouse.click(box.x + box.width * 0.1, box.y + box.height * 0.1);
  check(/161 points/.test(await page.getByRole('status', { name: 'Training status' }).textContent()), `${width}px: painting adds a point`);
  check(/in your browser/.test(await page.locator('#source').textContent()), `${width}px: painted data trains in the browser`);
  await page.getByRole('button', { name: 'Add 10' }).click();
  check(/Round 10/.test(await page.getByRole('status', { name: 'Training status' }).textContent()), `${width}px: browser training adds rounds`);
  await page.getByRole('radio', { name: 'Explain' }).check();
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.screenshot({ path: join(shots, `thornwood-${width}-explain.png`), fullPage: true });
  check(errors.length === 0, `${width}px: no console errors ${errors.join(' | ')}`);
  await page.close();
}
await browser.close();
server.close();
if (failures) { console.error(`${failures} failure(s)`); process.exit(1); }
console.log('page checks passed');
