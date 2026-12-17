// Exercise the same static bundle with no server or GitHub credentials.
// Pass BASE_PATH=/your-repo/ to both the build and this script to rehearse Pages.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const offline = new URL('../offline/HiLa-preview.html', import.meta.url).href;
const site = new URL((process.env.BASE_PATH || '/').replace(/\/?$/, '/'), 'https://example-team.github.io');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH || undefined,
  headless: true,
});
const errors = [];
const check = (a) => assert.deepEqual(a, []);
// Simulate opening a figure link while the browser is still downloading JS.
// The server-rendered points must fit between the label and the numerical columns.
async function beforeScripts(p) {
  await p.goto(site.href + '#results', { waitUntil: 'commit' });
  await p.waitForSelector('#results .dist-row');
  for (const width of [390, 1440]) {
    await p.setViewportSize({ width, height: 930 });
    const checks = await p.evaluate(() => {
      const dots = [...document.querySelectorAll('.dist-row svg circle')];
      const inBounds = dots.every((dot) => {
        const plot = dot.ownerSVGElement.getBoundingClientRect();
        const mark = dot.getBoundingClientRect();
        return mark.left >= plot.left - 1 && mark.right <= plot.right + 1;
      });
      const plots = [...document.querySelectorAll('svg[width="100%"]')];
      return [dots.length, inBounds, plots.filter((svg) => !svg.hasAttribute('viewBox')).length];
    });
    assert.ok(checks[0] >= 100);
    assert.ok(checks[1], 'An unhydrated data point is outside the figure at width ' + width);
    assert.equal(checks[2], 0);
  }
}
async function open(local, mobile = false, deep = false) {
  const scripts = Promise.withResolvers();
  const p = await browser.newPage({
    viewport: mobile ? { width: 390, height: 844 } : { width: 1440, height: 930 },
    hasTouch: mobile,
    isMobile: mobile,
    reducedMotion: 'reduce',
  });
  p.setDefaultTimeout(7500);
  p.on('pageerror', (e) => errors.push(e.message));
  p.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text().slice(0, 180));
  });
  p.on('requestfailed', (r) => errors.push('Failed to load ' + r.url().slice(0, 110)));
  p.on('request', (r) => {
    if (local ? r.url() !== offline : !r.url().startsWith(site.href))
      errors.push('Unexpected request ' + r.url().slice(0, 110));
  });
  if (!local)
    await p.route('**/*', async (route) => {
      if (deep && route.request().resourceType() === 'script') await scripts.promise;
      const u = new URL(route.request().url());
      if (!u.href.startsWith(site.href)) return route.abort();
      let part = u.pathname.slice(site.pathname.length) || 'index.html';
      if (!/^[a-z0-9._/-]+$/i.test(part) || part.includes('..')) return route.abort();
      await route.fulfill({ path: fileURLToPath(new URL('../dist/' + part, import.meta.url)) });
    });
  if (deep) {
    try {
      await beforeScripts(p);
    } finally {
      scripts.resolve();
    }
  } else await p.goto(local ? offline : site.href);
  await p.evaluate(() => document.fonts.ready);
  // Check for completed hydration using the resized canvas, not a fixed delay.
  await p.waitForFunction(() => document.querySelector('.cloud')?.width !== 360);
  check(errors);
  const repo = site.pathname.split('/')[1];
  const target = local || !repo ? '#code' : 'https://github.com/example-team/' + repo;
  await p.waitForFunction((v) => document.querySelector('#code-link').getAttribute('href') === v, target);
  if (target !== '#code') assert.equal(await p.locator('#repository-link').getAttribute('href'), target);
  const invalid = await p.evaluate(() => {
    const ids = [...document.querySelectorAll('[id]')].map((e) => e.id);
    return [
      ...ids.filter((id, i) => ids.indexOf(id) !== i),
      ...[...document.querySelectorAll('a[href^="#"]')]
        .map((a) => a.hash.slice(1))
        .filter((id) => !ids.includes(id)),
    ];
  });
  check(invalid);
  if (deep) {
    await p.waitForFunction(() => {
      const y = document.querySelector('#results').getBoundingClientRect().top;
      return (
        y >= document.querySelector('header').offsetHeight &&
        y < 150 &&
        document.querySelector('.chapters a[aria-current]')?.hash === '#results'
      );
    });
    await p.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }));
    await p.waitForFunction(() =>
      [...document.querySelectorAll('.field canvas')].every((c) => c.width >= 1440),
    );
    console.log(
      'Verified pre-rendered figure bounds, direct chapter link and cover after returning to the top.',
    );
  }
  return p;
}
async function walkthrough(p) {
  const el = (s) => p.locator(s);
  const choice = async (label, index) => {
    const b = el('[aria-label="' + label + '"] button').nth(index);
    await b.click();
    assert.equal(await b.getAttribute('data-state'), 'on', label);
  };
  const tab = async (container, idx, v) =>
    el(container + ' select')
      .nth(idx)
      .selectOption(String(v));
  const text = (sel) => el(sel).innerText();
  const at = async (id) =>
    p.evaluate((id) => document.getElementById(id).scrollIntoView({ behavior: 'instant' }), id);
  await el('.order-strand').click();
  assert.equal(await el('.field .subdued').count(), 2);
  await p.keyboard.press('Escape');
  assert.equal(await el('.field .subdued').count(), 0);
  await el('[aria-label="Sequence B"] button').first().click();
  assert.match(await text('#trace-summary'), /Index/);
  assert.match(await text('.keys [aria-pressed=true]'), /Index/);
  await choice('Recorded order', 1);
  await choice('Time reference', 1);
  assert.match(await text('.signal-data .picked'), /83.59%/);
  await choice('Prediction head', 1);
  assert.match(await text('.signal-data .picked'), /First/);
  await el('[aria-label="Play time course"]').click();
  await p.waitForFunction(() => document.querySelector('[aria-label="Window start"]').valueAsNumber > 0);
  await el('[aria-label="Pause playback"]').click();
  assert.equal(await el('[aria-label="Model order"] [data-state=on]').innerText(), 'Order B');
  await el('.walkthrough .tools .text-link').click();
  await choice('Original figure', 0);
  await el('.diagram-sheet button').filter({ hasText: 'Zoom in' }).click();
  await p.waitForFunction(() => document.querySelector('.diagram-sheet img')?.naturalWidth > 600);
  await p.keyboard.press('Escape');
  for (const i of [0, 1, 2]) {
    await el('.stage-steps button').nth(i).click();
    await p.waitForSelector('.diagram-window[data-stage="' + i + '"]');
  }
  await tab('.chosen-example', 0, 4);
  assert.match(await text('.keys [aria-pressed=true]'), /Middle/);
  await el('.latent-groups button').first().click();
  assert.match(await text('.latent .figure-note'), /Sequence probabilities/);
  await el('.study-links a').last().click();
  assert.match(await text('.mechanism'), /branch tcn/i);
  await choice('Ablation measure', 1);
  assert.equal(await el('#ablation .dist-q').count(), 0);
  await choice('Ablation measure', 0);
  await choice('Supervision scale', 1);
  await tab('#results', 0, 0);
  assert.match(await el('#results .dist-value').first().innerText(), /^0.00/);
  await choice('Supervision dataset', 1);
  await choice('Scored output', 2);
  await tab('#results', 1, 19);
  await el('#results .dist-row').nth(4).click();
  await el('#results .text-link').click();
  assert.equal(await el('[role=dialog] tbody tr').count(), 20);
  const grab = p.waitForEvent('download');
  await el('[role=dialog] .sheet-actions button').click();
  const file = await grab;
  const csv = await readFile(await file.path(), 'utf8');
  assert.equal(csv.split('\r\n').length, 21);
  assert.match(csv, /"Split 19"/);
  await file.delete();
  await p.keyboard.press('Escape');
  await choice('Benchmark dataset', 1);
  await tab('#benchmarks', 0, 5);
  await tab('#benchmarks', 1, 18);
  assert.equal(await el('#benchmarks .dist-row circle').count(), 7 * 20);
  await choice('Spanish sentence', 1);
  assert.equal(await text('.transcript .active'), '␣');
  await el('.type-bar button').click();
  assert.notEqual(await el('.type-bar input').inputValue(), '0');
  await choice('Spanish sentence', 2);
  assert.match(await text('.sentence-accuracy'), /35 \/ 54/);
  await el('.type-foot a').click();
  assert.match(await text('.class-detail .pair b'), /l/);
  await choice('Keyboard measure', 1);
  await el('.class-grid [data-key="26"]').click();
  assert.match(await text('.class-detail .picked'), /Unavailable/);
  await p.keyboard.press('ArrowRight');
  assert.equal(await text('.class-detail .pair b'), 'x');
  await choice('Typing class', 1);
  assert.equal(await el('.class-grid button').count(), 40);
  await choice('Adaptation scale', 1);
  await tab('#analysis .pick-trials', 1, 14);
  await tab('#analysis .pick-trials', 0, 8);
  assert.match(await text('#analysis .subject-scores'), /P14/);
  await choice('Unseen context', 2);
  assert.match(await text('#analysis .inspection'), /New pairing/);
  await choice('Compare factors', 2);
  await el('[aria-label="Finger labels"] button').nth(3).click();
  assert.equal(await el('.cloud[aria-label*="Middle"]').count(), 2);
  await choice('Compare factors', 0);
  await el('[aria-label="Filter sequence"]').selectOption('55');
  assert.equal(await el('.cloud[aria-label*="Sequence 56"]').count(), 2);
  await el('.projections .tools .text-link').click();
  await el('.info-grid button').nth(8).click();
  assert.match(await text('.fold-panel .pair'), /Position → Position/);
  await choice('Representation measure', 1);
  await tab('#information', 0, 12);
  await choice('Conditional information', 1);
  await choice('Loss comparison outcome', 1);
  await el('.variant-list button').nth(2).click();
  await el('.probe-link').click();
  assert.equal(await el('#information select').inputValue(), '1');
  await choice('Ablation outcome', 2);
  await el('#sensors .region-key select').selectOption({ label: 'MZC02' });
  assert.match(await text('#sensors .inspection'), /Midline/);
  await el('#sensors .region-key select').selectOption({ label: 'MRT27' });
  await at('gradients');
  await p.waitForSelector('.scalar-field');
  assert.equal(await el('.scalar-field').count(), 4);
  assert.match(await el('#gradients .inspection').first().innerText(), /omitted/);
  await choice('Display gradients', 1);
  assert.equal(await el('.scalar-field').count(), 0);
  await tab('#gradients', 0, 13);
  await el('#gradients .inspection select').first().selectOption({ label: 'MLC15' });
  assert.equal(await el('.region-key option:checked').innerText(), 'MLC15');
  await choice('Similarity estimates', 1);
  await choice('Display gradients', 0);
  await p.waitForSelector('.scalar-field');
  await el('#citation .text-link').click();
  await p.waitForFunction(() => document.querySelector('#citation [role=status]').textContent.length > 0);
  assert.match(await text('#citation [role=status]'), /Copied|Text selected/);
  assert.match(await text('#bibtex'), /whosb2J6SI/);
  check(errors);
  console.log('Verified linked plots, data sheet, download, fallback selection, diagrams and citation.');
}
async function touch(p) {
  const el = (s) => p.locator(s);
  // Tap the fixed bar where it is drawn. A locator tap scrolls the article
  // underneath sticky elements as it attempts to centre them in the viewport.
  async function tapBar(selector) {
    const { x, y, width, height } = await el(selector).boundingBox();
    assert.ok(y >= 0 && y + height <= 110);
    await p.touchscreen.tap(x + width / 2, y + height / 2);
  }
  await tapBar('.site-nav [href="#results"]');
  await p.waitForSelector('.menu-toggle span:text("Supervision")');
  await tapBar('.menu-toggle');
  await el('.chapters a[href="#branches"]').tap();
  await p.waitForSelector('.menu-toggle span:text("Representations")');
  assert.equal(await el('.menu-toggle').getAttribute('aria-expanded'), 'false');
  await tapBar('.next-section');
  await p.waitForSelector('.menu-toggle span:text("Loss variants")');
  await tapBar('.prev-section');
  await p.waitForSelector('.menu-toggle span:text("Representations")');
  await el('[aria-label="Finger labels"] button').nth(4).tap();
  assert.equal(await el('.cloud[aria-label*="Ring"]').count(), 2);
  await el('.projection-help button').tap();
  assert.equal(await el('.sheet-body tbody tr').count(), 68);
  await el('[aria-label="Close data"]').tap();
  await p.evaluate(() => document.getElementById('gradients').scrollIntoView());
  await p.waitForSelector('.scalar-field');
  await el('#gradients button:has-text("View data")').first().tap();
  const columns = el('.sheet-body thead th');
  assert.deepEqual(await columns.allInnerTexts(), ['Channel', 'Total', 'Finger', 'Sequence', 'Position']);
  const left = (await columns.first().boundingBox()).x;
  const scroll = el('.column-nav button').last();
  assert.match(await scroll.innerText(), /Position/);
  await scroll.tap();
  await p.waitForFunction(() => document.querySelector('.sheet-body').scrollLeft > 0);
  assert.equal((await columns.first().boundingBox()).x, left);
  const box = await el('.sheet-body').boundingBox(),
    last = await columns.last().boundingBox();
  assert.ok(last.x + last.width <= box.x + box.width + 1);
  await el('.column-nav button').first().tap();
  await p.waitForFunction(() => document.querySelector('.sheet-body').scrollLeft === 0);
  await el('[aria-label="Close data"]').tap();
  // A minimized browser must not substitute an intrinsic width for the chart domain.
  await p.setViewportSize({ width: 1, height: 1 });
  await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  for (const [width, height] of [
    [320, 568],
    [390, 844],
    [768, 1024],
    [1024, 768],
    [1280, 720],
    [1920, 1080],
  ]) {
    await p.setViewportSize({ width, height });
    await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), width);
    await p.waitForFunction(() =>
      ['.signal-body', '.variant-chart'].every((sel) => {
        const svg = document.querySelector(sel + ' svg.scrub');
        return Number(svg.querySelector('.grid line').getAttribute('x2')) > svg.clientWidth * 0.7;
      }),
    );
  }
  check(errors);
  console.log('Verified touch navigation, linked highlights, data sheet and responsive widths.');
}
try {
  const web = await open(false, false, true);
  await walkthrough(web);
  await web.close();
  const single = await open(true);
  await walkthrough(single);
  await single.close();
  const mobile = await open(true, true);
  await touch(mobile);
  check(errors);
  console.log('No unexpected network, console, JavaScript or navigation errors.');
} finally {
  await browser.close();
}
