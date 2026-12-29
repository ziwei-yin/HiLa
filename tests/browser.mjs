// Exercise the same static bundle with no server or GitHub credentials.
// Pass BASE_PATH=/your-repo/ to both the build and this script to rehearse Pages.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const showData = process.env.PUBLIC_SHOW_DATA === 'true';
const showTuner = process.env.PUBLIC_SHOW_TUNER === 'true';
const repository = 'https://github.com/ziwei-yin/HiLa';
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
  await p.goto(site.href + 'model/#results', { waitUntil: 'commit' });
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
    assert.ok(checks[0] > 0);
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
    // The canvas workers run directly from the offline file's embedded scripts.
    if (local && r.resourceType() === 'script' && r.url().startsWith('blob:null/')) return;
    if (local ? r.url().split('?')[0] !== offline : !r.url().startsWith(site.href))
      errors.push('Unexpected request ' + r.url().slice(0, 110));
  });
  if (!local)
    await p.route('**/*', async (route) => {
      if (deep && route.request().resourceType() === 'script') await scripts.promise;
      const u = new URL(route.request().url());
      if (!u.href.startsWith(site.href)) return route.abort();
      let part = u.pathname.slice(site.pathname.length);
      if (!part || part.endsWith('/')) part += 'index.html';
      if (!/^[a-z0-9._/-]+$/i.test(part) || part.split('/').includes('..')) return route.abort();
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
  await p.waitForSelector('#article[data-interactive=true]', { state: 'attached' });
  check(errors);
  assert.equal(await p.locator('#code h2').innerText(), 'Code access');
  assert.doesNotMatch(await p.locator('#code').innerText(), /release pending/i);
  assert.equal(await p.locator('#repository-link').getAttribute('href'), repository);
  if (!deep) assert.equal(await p.locator('#code-link').getAttribute('href'), repository);
  for (const link of ['#repository-link', 'footer a[href*="openreview.net"]']) {
    assert.equal(await p.locator(link).getAttribute('target'), '_blank');
    assert.match(await p.locator(link).getAttribute('rel'), /noopener/);
  }
  if (deep) await checkDataControls(p);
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
    await goPage(p, 'home');
    await p.waitForFunction(() =>
      [...document.querySelectorAll('.field canvas')].every((c) => c.width >= 1440),
    );
    console.log(
      'Verified pre-rendered figure bounds, direct chapter link and cover after returning to the top.',
    );
  }
  for (const selector of ['body', '.cover', '#explore']) {
    const color = await p.locator(selector).evaluate((element) => getComputedStyle(element).backgroundColor);
    assert.equal(color, 'rgb(255, 255, 255)');
  }
  return p;
}
async function goPage(p, page, selector = '.section-links [data-page="' + page + '"]') {
  await p.locator(selector).click();
  await p.waitForSelector('body[data-page="' + page + '"] #article[data-interactive=true]', {
    state: 'attached',
  });
  assert.equal(await p.locator('.section-links [aria-current="page"]').getAttribute('data-page'), page);
  assert.equal(await p.locator('footer #code, footer #citation').count(), 2);
  assert.equal(await p.locator('#progress').count(), 0);
  assert.doesNotMatch(await p.locator('body').innerText(), /\u00b7/);
  const dev = process.env.DEV_URL && new URL(p.url()).origin === new URL(process.env.DEV_URL).origin;
  assert.equal(await p.locator('#reader-tuner').count(), dev && showTuner ? 1 : 0, 'Opt-in layout tools');
  assert.equal(await p.locator('#repository-link').getAttribute('href'), repository);
  assert.equal(await p.locator('.contents-label').count(), 0);
  assert.equal(
    await p.locator('.chapters a:not(.subchapter)').count(),
    { home: 0, model: 4, analysis: 6 }[page],
  );
  assert.equal(await p.locator('.reader-header h1').count(), page === 'home' ? 0 : 1);
  if (page === 'model') {
    assert.equal(
      await p.locator('.chapters .subchapter:visible').count(),
      p.viewportSize().width > 1000 ? 3 : 0,
    );
    assert.deepEqual(
      await p.locator('article > .chapter').evaluateAll((chapters) => chapters.map((el) => el.id)),
      ['method', 'scores-demo', 'results', 'benchmarks'],
    );
  }
  assert.equal(await p.locator('.cover, #explore').count(), page === 'home' ? 2 : 0);
}
async function stageMotion(p) {
  const state = await p.locator('#activations').evaluate(async (figure) => {
    const frame = figure.querySelector('.diagram-highlight');
    const tabs = figure.querySelector('.stage-steps');
    const underline = () => new DOMMatrix(getComputedStyle(tabs, '::after').transform).m41;
    const start = frame.getBoundingClientRect().width;
    tabs.querySelector('#stage-2').click();
    await Promise.resolve();
    // Sample the motion on a paused timeline, independent of the machine's frame rate.
    const transitions = figure.getAnimations({ subtree: true });
    for (const t of transitions) {
      t.pause();
      t.currentTime = t.effect.getComputedTiming().endTime / 2;
    }
    const mid = frame.getBoundingClientRect().width;
    const shift = underline();
    const opacity = Number(
      getComputedStyle(figure.querySelector('.journey-plots section:not([inert])')).opacity,
    );
    for (const t of transitions) t.finish();
    const end = frame.getBoundingClientRect().width;
    const target = figure.querySelector('.diagram-region[aria-pressed=true]').getBoundingClientRect().width;
    return { start, mid, end, target, shift, distance: underline(), opacity };
  });
  assert.ok(state.start < state.mid && state.mid < state.end, 'Frame moves between module bounds');
  assert.equal(state.end, state.target);
  assert.ok(state.shift > 0 && state.shift < state.distance, 'Tab indicator slides');
  assert.ok(state.opacity > 0 && state.opacity < 1, 'The new plot fades in');
}
// Seek the browser's actual transitions so the assertions do not depend on frame rate.
async function chartEntrances(p) {
  const sample = async (selector, mark) =>
    p.locator(selector).first().evaluate(async (plot, mark) => {
      const move = async (top) => {
        scrollBy({ top: plot.getBoundingClientRect().top - top, behavior: 'instant' });
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      };
      const data = plot.querySelector(mark);
      const style = () => {
        const css = getComputedStyle(data);
        return [css.transform, css.clipPath];
      };
      await move(innerHeight + 90);
      const start = style();
      await move(165);
      const animation = data.getAnimations()[0];
      if (!animation) throw new Error('Expected a data entrance for ' + mark);
      animation.pause();
      animation.currentTime = animation.effect.getComputedTiming().endTime * 0.4;
      const middle = style();
      const axis = plot.querySelector(':scope > polygon, .grid');
      const axesStill = axis?.getAnimations({ subtree: true }).length === 0;
      const point = new DOMPoint(0, 0);
      const centre = point.matrixTransform(plot.getScreenCTM());
      const origin = point.matrixTransform(data.getScreenCTM());
      const shift = Math.hypot(origin.x - centre.x, origin.y - centre.y);
      animation.finish();
      const end = style();
      await move(210);
      const replay = data.getAnimations().length;
      return { start, middle, end, shift, axesStill, replay };
    }, mark);
  const line = await sample('#scores-demo svg.scrub', '.plot-traces');
  assert.ok(line.axesStill);
  assert.notEqual(line.start[1], line.middle[1]);
  assert.notEqual(line.middle[1], line.end[1]);
  assert.equal(line.replay, 0);
  const radar = await sample('.radar-plot svg', 'g');
  assert.ok(radar.axesStill && radar.shift < 0.1, 'The radar expands around the fixed axis origin');
  assert.notEqual(radar.start[0], radar.middle[0]);
  assert.notEqual(radar.middle[0], radar.end[0]);
  await p.locator('#benchmarks .dist-row').nth(1).hover();
  assert.equal(await p.locator('#benchmarks [data-draw]').count(), 0);
  assert.equal(await p.locator('.radar-key span:last-child').innerText(), 'EEGNet');
  const track = p.locator('#benchmarks .row-track');
  const next = track.locator('.dist-row').nth(3);
  // Capture the actual pointer transition even if the browser finishes it before the next assertion.
  const motion = await track.evaluateHandle((el) => {
    const events = new Set();
    el.closest('figure').addEventListener('transitionrun', (e) => {
      if (e.target === el && e.pseudoElement === '::after') events.add(e.propertyName);
      if (e.target.matches('.radar-plot path')) events.add(e.propertyName);
    });
    return events;
  });
  await next.hover();
  assert.equal(await next.getAttribute('aria-pressed'), 'true');
  await p.waitForFunction((events) => events.has('transform') && events.has('d'), motion);
  await motion.dispose();
  const offset = await next.evaluate(async (row) => {
    const track = row.parentElement;
    await Promise.all(track.getAnimations({ subtree: true }).map((animation) => animation.finished));
    return new DOMMatrix(getComputedStyle(track, '::after').transform).m42 - row.offsetTop;
  });
  assert.ok(Math.abs(offset) < 1, 'The moving highlight settles on the selected row');
  await p.emulateMedia({ reducedMotion: 'reduce' });
  await p.waitForFunction(() => !document.querySelector('[data-draw]'));
  assert.equal(await track.evaluate((el) => getComputedStyle(el, '::after').content), 'none');
}

async function scrollReveal(p) {
  await p.emulateMedia({ reducedMotion: 'no-preference' });
  await goPage(p, 'model');
  await p.evaluate(() => document.fonts.ready);
  await stageMotion(p);
  const figure = p.locator('#results .objectives');
  const state = (target = figure) =>
    target.evaluate((el) => {
      const style = getComputedStyle(el);
      return { opacity: Number(style.opacity), mask: style.maskImage };
    });
  const reveal = async (fraction, target = figure) => {
    await target.evaluate(async (el, fraction) => {
      window.scrollBy({
        top: el.getBoundingClientRect().top - innerHeight * (1 - fraction),
        behavior: 'instant',
      });
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }, fraction);
    return state(target);
  };
  const open = { opacity: 1, mask: 'none' };
  const heading = p.locator('#results-title');
  const title = await reveal(0.14, heading);
  assert.ok(title.opacity > 0.4 && title.opacity < 0.8, 'Short headings fade over a visible distance');
  assert.deepEqual(await reveal(0.33, heading), open);
  const start = await reveal(0.04);
  const middle = await reveal(0.14);
  assert.ok(start.opacity >= 0.2 && start.opacity < 0.35, 'A faint preview is visible on entry');
  assert.ok(middle.opacity > 0.4 && middle.opacity < 0.8);
  assert.match(middle.mask, /linear-gradient/);
  assert.notEqual(start.mask, middle.mask, 'The soft edge moves down the chart as it fades in');
  assert.equal(await p.locator('.chapters [aria-current]').getAttribute('href'), '#scores-demo');
  await p.waitForTimeout(820);
  assert.deepEqual(await state(), middle, 'The reveal pauses with the reader');
  const later = await reveal(0.3);
  assert.equal(later.opacity, 1);
  assert.match(later.mask, /linear-gradient/, 'The lower rows follow the top of the chart');
  assert.deepEqual(await reveal(0.48), open);
  assert.deepEqual(await reveal(0.14), middle, 'The reveal reverses at the same position');
  await p.emulateMedia({ reducedMotion: 'reduce' });
  await p.waitForFunction(
    () => getComputedStyle(document.querySelector('#results .objectives')).opacity === '1',
  );
  assert.deepEqual(await state(), open);
  await p.emulateMedia({ reducedMotion: 'no-preference' });
  await p.evaluate(() =>
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' }),
  );
  await p.waitForFunction(() => getComputedStyle(document.querySelector('.footer-links')).opacity === '1');
  await chartEntrances(p);
  console.log('Verified scroll reveals, chart entrances, reduced motion and footer visibility.');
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
  const paper = await text('.mast');
  const footer = await text('footer');
  assert.match(paper, /Hierarchical Latent Factorization/);
  assert.match(paper, /Jian K. Liu1,\*/);
  assert.equal(await el('.institutions a').getAttribute('href'), 'mailto:j.liu.22@bham.ac.uk');
  await el('#language-toggle').click();
  await p.waitForSelector('.experiment-tab:has-text("打字")');
  assert.equal(await text('.mast'), paper);
  assert.equal(await text('footer'), footer);
  assert.equal(await text('.order-strand'), '位置');
  await el('#language-toggle').click();
  await p.waitForSelector('.experiment-tab:has-text("Typing")');
  await el('.order-strand').click();
  assert.equal(await el('.field .subdued').count(), 2);
  await p.keyboard.press('Escape');
  assert.equal(await el('.field .subdued').count(), 0);
  await el('[aria-label="Sequence B"] button').first().click();
  assert.match(await text('#trace-summary'), /Index/);
  assert.deepEqual(
    await el('.feature-map').evaluateAll((maps) => maps.map((m) => m.querySelectorAll('g').length)),
    [48, 19, 29],
  );
  assert.equal(await el('.feature-map rect').count(), 96 * 5);
  assert.match(await text('#trace-summary'), /first in B, first in A/);
  const branch = (name) => el('.motor-factors button[aria-label="' + name + '"]');
  const checkTasks = async (names) => {
    const tasks = el('.motor-factors button');
    assert.deepEqual(
      await tasks.evaluateAll((buttons) => buttons.map((b) => b.getAttribute('aria-label'))),
      names,
    );
    assert.deepEqual(await el('.motor-factors small').allInnerTexts(), [
      '(Primary task)',
      '(Auxiliary task)',
      '(Auxiliary task)',
    ]);
    assert.equal(await tasks.first().getAttribute('aria-pressed'), 'true');
  };
  await checkTasks(['Finger', 'Position', 'Sequence']);
  await branch('Position').hover();
  assert.match(await text('.tap-scores[data-active=true]'), /75.15%/);
  assert.equal(await text('.tap-number'), 'Tap 1 of 5');
  await branch('Sequence').hover();
  await el('.sequence-output[data-active=true]').waitFor();
  assert.equal(await el('.sequence-cells button').count(), 20);
  assert.match(await text('.motor-order[data-current=true] small'), /Model → 3/);
  assert.match(await text('.seq-caption'), /Order B.*Model → Class 3/s);
  assert.equal(await el('.particle-row button').count(), 0);
  assert.equal(await el('.experiment-choice a').count(), 0);
  const datasetLink = el('.experiment-description a:visible');
  assert.equal(await datasetLink.innerText(), 'Neuron2019');
  const citations = await el('.experiment-description a').evaluateAll((links) =>
    links.map((link) => [link.href, link.target]),
  );
  assert.deepEqual(citations, [
    ['https://doi.org/10.1016/j.neuron.2019.01.018', '_blank'],
    ['https://doi.org/10.1038/s41593-026-02303-2', '_blank'],
  ]);
  const layout = () =>
    p.evaluate(() =>
      [
        '#trace-title',
        '.experiment-choice',
        '.experiment-description',
        '.experiment-method',
        '.motor-note',
      ].map((selector) => {
        const box = document.querySelector(selector).getBoundingClientRect();
        return [box.top + scrollY, box.height];
      }),
    );
  const tappingLayout = await layout();
  await el('[aria-label="Typing"]').click();
  await p.waitForSelector('.motor-art[data-experiment="typing"]');
  assert.deepEqual(await layout(), tappingLayout);
  assert.equal(await datasetLink.innerText(), 'SpanishBCBL');
  await checkTasks(['Key', 'Position', 'Context']);
  assert.equal(await el('.sequence-cells').count(), 0);
  assert.equal(await el('.particle-row button').count(), 27);
  assert.equal(await text('.particle-row [data-top=true]'), 'L');
  const seek = el('.key-sentence input');
  const nextTrial = el('.trial-arrow[aria-label="Next trial"]');
  const previousTrial = el('.trial-arrow[aria-label="Previous trial"]');
  const activeTrial = () => text('.trial-page[data-offset="0"] .trial-index');
  assert.equal(await activeTrial(), 'Trial 1');
  await previousTrial.click();
  assert.equal(await activeTrial(), 'Trial 3');
  await nextTrial.click();
  assert.equal(await activeTrial(), 'Trial 1');
  const score = () => text('.motor-note span[aria-hidden=false] strong');
  assert.match(await score(), /42 of 48 keys correct/);
  await seek.press('End');
  await nextTrial.click();
  assert.equal(await seek.inputValue(), '0');
  assert.match(await score(), /43 of 46 keys correct/);
  assert.match(await text('.key-sentence'), /conocimientos/);
  await nextTrial.click();
  assert.match(await score(), /36 of 37 keys correct/);
  const line2 = await el('.key-sentence > span').last().boundingBox();
  await p.mouse.click(line2.x + line2.width - 2, line2.y + line2.height / 2);
  assert.equal(await seek.inputValue(), '36');
  assert.equal(await text('.particle-row [data-recorded=true]'), 'S');
  await nextTrial.click();
  assert.deepEqual(await layout(), tappingLayout);
  // On the ninth press HiLa predicts S instead of D, and position 1 instead of 5.
  for (let k = 0; k < 8; k++) await seek.press('ArrowRight');
  assert.equal(await text('.particle-row [data-top=true]'), 'S');
  assert.equal(await text('.particle-row [data-recorded=true]'), 'D');
  assert.equal(
    await el('.position-bars [data-recorded=true]').evaluate((bar) => bar.matches(':nth-child(5)')),
    true,
  );
  assert.equal(
    await el('.position-bars [data-top=true]').evaluate((bar) => bar.matches(':nth-child(1)')),
    true,
  );
  await seek.press('Home');
  await seek.press('ArrowRight');
  assert.equal(await text('.particle-row [data-top=true]'), 'A');
  await branch('Position').hover();
  assert.match(await text('.word-position'), /letter 2 of 3/);
  assert.equal(await el('.position-bars div').count(), 40);
  await seek.press('ArrowRight');
  await seek.press('ArrowRight');
  assert.match(await text('.word-space'), /Space/);
  assert.equal(await el('.position-bars [data-recorded=true]').count(), 0);
  assert.equal(await text('.particle-row [data-recorded=true]'), 'Space');
  await seek.press('ArrowRight');
  assert.match(await text('.word-position'), /letter 1 of 12/);
  await branch('Context').hover();
  assert.equal(await el('.sentence-track i').count(), 223);
  assert.equal(await el('.word-vector i').count(), 482);
  assert.match(await text('.word-context'), /estadisticas/);
  assert.equal(await el('.sentence-score').count(), 1);
  await seek.press('Home');
  await seek.press('ArrowRight');
  assert.equal(await el('.sentence-score').count(), 2);
  assert.match(await text('.word-context'), /el lugar regula/);
  for (let k = 0; k < 3; k++) await seek.press('ArrowRight');
  // The event clock and the slideshow are independent in either experiment.
  await el('[aria-label="Play task slideshow"]').click();
  for (const name of ['Key', 'Position']) {
    await el('.factor-time').evaluate((line) => line.getAnimations()[0].finish());
    await branch(name).locator('.factor-time').waitFor();
  }
  await el('[aria-label="Pause task slideshow"]').click();
  assert.equal(await seek.inputValue(), '4');
  await el('[aria-label="Play typing"]').click();
  await p.waitForFunction(() => document.querySelector('.key-sentence input').valueAsNumber >= 5);
  await el('[aria-label="Pause typing"]').click();
  assert.equal(await el('.motor-art').getAttribute('data-head'), '1');
  await el('[aria-label="Finger Tapping"]').click();
  assert.match(await text('#trace-summary'), /first in B/);
  assert.equal(await el('.particle-keyboard').count(), 0);
  assert.equal(await text('.tap-number'), 'Tap 1 of 5');
  await branch('Finger').click();
  assert.match(await text('.tap-scores[data-active=true]'), /83.59%/);
  await el('.motor-play').click();
  await p.waitForSelector('[aria-label="Pause tapping"]');
  await p.waitForFunction(() => document.querySelector('#trace-summary').textContent.includes('Little'));
  assert.equal(await el('.motor-art').getAttribute('data-head'), '2');
  await el('.motor-play').click();
  // Resume on the last press in A and cross the boundary into B.
  await el('[aria-label="Sequence A"] button').last().click();
  await el('.motor-play').click();
  await p.waitForSelector(
    '.motor-order[aria-label="Sequence B"][data-current=true] button:first-of-type[aria-pressed=true]',
  );
  assert.equal(await text('.tap-number'), 'Tap 1 of 5');
  await el('.motor-play').click();
  await el('[aria-label="Sequence B"] button').first().click();
  await goPage(p, 'model', '.trace-controls a[href$="#scores-demo"]');
  assert.equal(await text('.chosen-example [data-current=true] .order-name'), 'Order B');
  assert.match(await text('.keys [aria-pressed=true]'), /Index/);
  await choice('Recorded order', 1);
  await choice('Time reference', 1);
  assert.match(await text('.signal-data .picked'), /83.59%/);
  await choice('Prediction head', 1);
  assert.match(await text('.signal-data .picked'), /First/);
  assert.equal(await text('.press-selection strong'), 'First tap');
  assert.equal(await el('.press-time').textContent(), await text('#press-table-title .num'));
  assert.equal(await el('.press-controls [data-state=on], .press-controls [aria-pressed=true]').count(), 4);
  await el('[aria-label="Play time course"]').click();
  await p.waitForFunction(() => document.querySelector('[aria-label="Window start"]').valueAsNumber > 0);
  await el('[aria-label="Pause playback"]').click();
  assert.equal(await text('.chosen-example [data-current=true] .order-name'), 'Order B');
  assert.equal(await el('.flow-module, .flow-branch').count(), 9);
  assert.deepEqual(await el('.flow-tcn').allInnerTexts(), ['TCN', 'TCN', 'TCN']);
  for (const [i, group] of ['Finger', 'Position', 'Sequence'].entries()) {
    await el('.flow-tcn').nth(i).click();
    assert.equal(await el('#stage-2').getAttribute('aria-selected'), 'true');
    assert.ok((await text('.latent-groups [aria-pressed=true]')).includes(group));
    assert.equal(
      await el('.diagram-region[data-module="' + (i + 6) + '"]').getAttribute('aria-pressed'),
      'true',
    );
  }
  await el('.diagram-region[data-module="6"]').click();
  assert.equal(await el('.flow-branch[aria-pressed=true]').getAttribute('id'), 'module-6');
  const heatmap = el('.latent-map canvas');
  assert.equal(await el('.latent select').count(), 0);
  await heatmap.press('Control+Home');
  assert.deepEqual(await el('.latent-tooltip span').allInnerTexts(), ['Feature 1', 'Step 1']);
  await heatmap.press('Control+End');
  assert.deepEqual(await el('.latent-tooltip span').allInnerTexts(), ['Feature 96', 'Step 25']);
  await heatmap.press('Escape');
  assert.equal(await el('.latent-tooltip').count(), 0);
  const heightBefore = await heatmap.evaluate((e) => e.getBoundingClientRect().top + scrollY);
  await heatmap.click({ position: { x: 7, y: 10 } });
  assert.equal(await el('#module-8').getAttribute('aria-pressed'), 'true');
  await el('.latent-groups button').nth(1).click();
  assert.equal(await el('.flow-branch[aria-pressed=true]').getAttribute('id'), 'module-7');
  const heightAfter = await heatmap.evaluate((e) => e.getBoundingClientRect().top + scrollY);
  assert.ok(Math.abs(heightAfter - heightBefore) <= 1, 'Branch changes keep the heatmap in place');
  await el('#module-0').click();
  assert.deepEqual(await el('.flow-stats dd').allInnerTexts(), ['50 × 273', '25 × 306']);
  await p.keyboard.press('ArrowLeft');
  assert.equal(await text('.flow-heading strong'), 'Context branch');
  assert.equal(await el('.diagram-window').getAttribute('data-stage'), '2');
  assert.match(await text('.latent-groups [aria-pressed=true]'), /Sequence/);
  await el('.flow-pager button').last().click();
  assert.equal(await el('#module-0').getAttribute('aria-pressed'), 'true');
  await el('.flow-grid tbody tr').nth(1).locator('td').last().click({ force: true });
  assert.equal(await text('.flow-heading strong'), 'Position branch (event)');
  assert.equal(await el('.flow-jumps, .study-links, .chosen-example select').count(), 0);
  assert.match(await text('.chosen-example .figure-note'), /example orders/);
  assert.equal(await el('.chosen-example .motor-order button').count(), 10);
  assert.equal(await el('.objective-tables th.primary-metric').count(), 2);
  await el('#module-3').click();
  assert.equal(await el('.diagram-window').getAttribute('data-stage'), '1');
  assert.equal(await el('.diagram-label, .walkthrough .tools .text-link, .mechanism').count(), 0);
  const image = el('.diagram-window img');
  assert.equal(await image.getAttribute('loading'), 'eager');
  await image.evaluate((img) => img.decode());
  assert.deepEqual(await image.evaluate((img) => [img.naturalWidth, img.naturalHeight]), [2400, 1109]);
  const figureBox = () =>
    el('.diagram-window img').evaluate((img) => {
      const { left, top, width, height } = img.getBoundingClientRect();
      return [left, top + scrollY, width, height].map(Math.round);
    });
  const fixed = await figureBox();
  assert.equal(await el('.diagram-region').count(), 9);
  for (const i of [0, 1, 2]) {
    await el('.stage-steps button').nth(i).click();
    await p.waitForSelector('.diagram-window[data-stage="' + i + '"]');
    assert.equal(await el('#model-stage section:visible').count(), 1);
    assert.equal(
      await el('#model-stage section:visible h4').innerText(),
      ['MEG signal alignment', 'Filtering at five time scales', 'Features by branch'][i],
    );
    assert.equal(await el('.stage-steps [aria-selected=true]').getAttribute('id'), 'stage-' + i);
    const activeModule = await el('.flow-grid [aria-pressed=true]').getAttribute('id');
    assert.equal(activeModule, ['module-1', 'module-3', 'module-7'][i]);
    assert.deepEqual(await figureBox(), fixed, 'Figure 2 stays fixed across stages');
    const offset = await el('#model-stage section:visible :is(.activation, .latent)').evaluate((plot) => {
      const frame = document.querySelector('.diagram-frame');
      return plot.getBoundingClientRect().top - frame.getBoundingClientRect().top;
    });
    assert.ok(Math.abs(offset) < 1, 'The activation plot and model diagram start on the same line');
    assert.equal(
      await el('.diagram-region[aria-pressed=true]').getAttribute('data-module'),
      activeModule.slice(7),
    );
  }
  await p.keyboard.press('ArrowRight');
  assert.equal(await el('.diagram-window').getAttribute('data-stage'), '0');
  await p.keyboard.press('End');
  assert.equal(await el('.diagram-window').getAttribute('data-stage'), '2');
  await el('.chosen-example [aria-label="Sequence A"] button').last().click();
  assert.match(await text('.keys [aria-pressed=true]'), /Little/);
  await el('.chosen-example [aria-label="Sequence B"] button').last().click();
  assert.equal(await text('.chosen-example [aria-pressed=true]'), 'Middle');
  assert.match(await text('.keys [aria-pressed=true]'), /Middle/);
  await el('.latent-groups button').first().click();
  assert.match(await text('.latent .figure-note'), /Sequence probabilities/);
  assert.equal(await el('#module-8').getAttribute('aria-pressed'), 'true');
  await el('#ablation .dist-row').nth(4).click();
  assert.match(await text('#ablation .dist-row[aria-pressed=true] .row-title'), /branch tcn/i);
  await choice('Ablation measure', 1);
  assert.equal(await el('#ablation .dist-q').count(), 0);
  await choice('Ablation measure', 0);
  const mixer = el('#ablation .dist-row').nth(1);
  assert.equal(await mixer.locator('.q-value').innerText(), '*');
  await mixer.locator('.q-value').click();
  assert.match(await text('#ablation [role=tooltip]'), /q = 0\.036.*q < 0\.001/s);
  assert.equal(await mixer.getAttribute('aria-pressed'), 'false', 'Reading a star keeps the selected condition');
  await mixer.locator('.row-title').hover();
  assert.match(await text('#ablation [role=tooltip]'), /Channel mixer.*0.23 pp.*linear projection/is);
  await mixer.click();
  assert.equal(await mixer.getAttribute('aria-pressed'), 'true');
  assert.match(await text('#ablation [role=tooltip]'), /linear projection/);
  await p.keyboard.press('Escape');
  assert.equal(await el('#ablation [role=tooltip]').count(), 0);
  const ablationHeight = (await el('#ablation .dist-row').first().boundingBox()).height;
  assert.ok(ablationHeight >= 28 && ablationHeight <= 37, 'Compact summary row');
  assert.equal(await el('.objective-tables td a').count(), 30);
  const [tapRows, keyRows] = await el('.objective-tables tbody').evaluateAll((bodies) =>
    bodies.map((body) => Array.from(body.rows, (row) => Math.round(row.getBoundingClientRect().top))),
  );
  assert.deepEqual(tapRows, keyRows, 'Both datasets align with the training objectives');
  assert.deepEqual(await el('.objective-tables [data-task=primary]').allInnerTexts(), ['Finger', 'Key']);
  assert.equal(await el('.objective-tables [data-task=auxiliary]').count(), 4);
  assert.equal(await el('.paired-figure details').count(), 0);
  const shared = el('.paired-figure .dist-row').nth(3).locator('.q-value');
  assert.equal(await shared.innerText(), 'ns');
  await shared.hover();
  assert.match(await text('.paired-figure [role=tooltip]'), /q = 0\.105/);
  const reference = el('.paired-figure select');
  await reference.selectOption('0');
  assert.equal(await shared.innerText(), '***');
  await shared.click();
  assert.match(await text('.paired-figure [role=tooltip]'), /q = 0\.0000191/);
  await reference.selectOption('4');
  await el('.objective-tables td a').last().click();
  assert.equal(await el('[aria-label="Scored output"] [data-state=on]').innerText(), 'Word position');
  await choice('Supervision dataset', 0);
  await el('[aria-label="Supervision scale"] button').nth(1).hover();
  assert.match(await text('.paired-figure [role=tooltip]'), /reference accuracy/);
  await el('#reference-label').hover();
  assert.match(await text('.paired-figure [role=tooltip]'), /baseline/);
  await p.keyboard.press('Escape');
  assert.equal(await el('.paired-figure [role=tooltip]').count(), 0);
  await choice('Supervision scale', 1);
  await tab('#results', 0, 0);
  assert.match(await el('#results .dist-value').first().innerText(), /^0.00/);
  await choice('Supervision dataset', 1);
  await choice('Scored output', 2);
  assert.equal(
    await el('#results .inspection select, #results .dist-row circle, #ablation .dist-row circle').count(),
    0,
  );
  for (const row of [0, 1, 2, 3, 4]) {
    const target = el('#results .dist-row').nth(row);
    await target.click();
    assert.equal(await text('.condition-note strong'), await target.locator('.row-title').innerText());
    assert.ok((await text('.condition-note div')).length > 15);
  }
  assert.equal(await el('.radar-plot button').count(), 6);
  assert.equal(
    await el('.radar-plot button')
      .first()
      .evaluate((e) => getComputedStyle(e).position),
    'absolute',
  );
  await choice('Benchmark dataset', 1);
  assert.equal(await el('.radar-plot button').count(), 5);
  await el('.radar-plot button').last().click();
  assert.equal(await el('#benchmarks select').inputValue(), '5');
  await tab('#benchmarks', 0, 3);
  assert.equal(await el('.radar-plot button').nth(2).getAttribute('aria-pressed'), 'true');
  const track = el('#benchmarks .participant-track');
  assert.deepEqual(
    await track.evaluate((el) => {
      const style = getComputedStyle(el);
      return [style.borderTopWidth, style.borderBottomWidth, getComputedStyle(el, '::before').boxShadow];
    }),
    ['0px', '0px', 'none'],
  );
  const benchWheel = el('#benchmarks [role=spinbutton]');
  await benchWheel.press('End');
  assert.equal(await benchWheel.getAttribute('aria-valuetext'), 'Participant 19');
  assert.equal(await benchWheel.locator('[data-step="0"] .participant-id .icon').count(), 1);
  assert.equal(await benchWheel.locator('[data-step="0"]').innerText(), '19');
  const net = el('#benchmarks .dist-row').nth(1);
  await net.hover();
  assert.equal(await text('.radar-key span:last-child'), 'EEGNet');
  await net.locator('circle').nth(2).click({ force: true });
  assert.equal(await benchWheel.getAttribute('aria-valuetext'), 'Participant 19');
  const arrow = el('#benchmarks .participant-wheel button').last();
  await arrow.focus();
  assert.equal(await arrow.evaluate((button) => getComputedStyle(button).outlineStyle), 'none');
  await benchWheel.press('ArrowRight');
  assert.equal(await benchWheel.getAttribute('aria-valuetext'), 'Participant 01');
  assert.equal(await el('#benchmarks .dist-row circle').count(), 7 * 20);
  await goPage(p, 'analysis', '.model-flow thead a[href$="#typing"]');
  assert.deepEqual(
    await el('.rank-strip').evaluateAll((strips) => strips.map((strip) => strip.childElementCount)),
    [33, 39, 54],
  );
  const primary = (selector) =>
    el(selector).evaluate((el) => getComputedStyle(el).getPropertyValue('--chart-primary').trim());
  assert.equal(await primary('.sentence-explorer'), '#006d60');
  assert.equal(await primary('#key-rates'), '#2359c6');
  assert.equal(await primary('#analysis'), '#2359c6');
  const samples = el('.sentence-row');
  await samples.nth(1).locator('span').first().click();
  assert.equal(await text('#selected-sentence'), 'Sentence 2');
  assert.equal(await text('.transcript .active'), '␣');
  await el('.type-bar button').click();
  assert.notEqual(await el('.type-bar input').inputValue(), '0');
  await samples.nth(2).locator('i').nth(30).click();
  assert.equal(await text('#selected-sentence'), 'Sentence 3');
  assert.match(await text('.sentence-accuracy'), /35 \/ 54/);
  const slider = el('.type-bar input');
  assert.equal(await slider.inputValue(), '30');
  assert.equal(await text('.transcript .active'), 'a');
  assert.deepEqual(await el('.letter-plot .pair span').allInnerTexts(), [
    'a, Rank 3',
    '8, Outside top five',
  ]);
  const centres = await el('.transcript .active, .letter-plot svg rect').evaluateAll((nodes) =>
    nodes.map((node) => {
      const r = node.getBoundingClientRect();
      return r.left + r.width / 2;
    }),
  );
  assert.equal(centres.length, 3);
  assert.ok(Math.max(...centres) - Math.min(...centres) < 1, 'The transcript and both plots align');
  await samples.nth(2).locator('i').nth(31).click();
  assert.equal(await slider.inputValue(), '31');
  await slider.press('ArrowLeft');
  assert.equal(await el('.rank-strip .at-key').getAttribute('data-keystroke'), '30');
  await slider.press('Home');
  assert.equal(await text('.transcript .active'), 'l');
  await el('.type-foot a').click();
  assert.match(await text('.class-detail .pair b'), /l/);
  await choice('Keyboard measure', 1);
  assert.ok(
    await el('.class-detail td')
      .first()
      .evaluate(async (e) => {
        await document.fonts.ready;
        const span = document.createElement('span');
        e.append(span);
        const widths = ['11111', '88888'].map((s) => {
          span.textContent = s;
          return span.getBoundingClientRect().width;
        });
        span.remove();
        return widths[0] === widths[1];
      }),
    'Result digits should be equally wide',
  );
  await el('.class-grid [data-key="26"]').click();
  assert.match(await text('.class-detail .picked'), /Unavailable/);
  await p.keyboard.press('ArrowRight');
  assert.equal(await text('.class-detail .pair b'), 'x');
  await choice('Typing class', 1);
  assert.equal(await el('.class-grid button').count(), 40);
  for (const figure of await el('.transfer-figure').all()) {
    assert.equal(await figure.locator('.contrast select').count(), 0);
    assert.equal(await figure.locator('.contrast .q-value').count(), 6);
    for (const controls of ['.legend button', '.contrast th button']) {
      const terms = figure.locator(controls);
      assert.equal(await terms.count(), 3);
      for (const term of await terms.all()) {
        await term.hover();
        assert.equal(await figure.locator('[role=tooltip]').innerText(), await term.getAttribute('aria-description'));
        await p.keyboard.press('Escape');
        await term.focus();
        assert.equal(await figure.locator('[role=tooltip]').count(), 1);
      }
    }
  }
  const kHelp = el('#analysis .pick-trials .chart-term');
  await kHelp.hover();
  assert.match(await text('#analysis [role=tooltip]'), /per sequence.*K = 5.*20 trials/s);
  await choice('Adaptation scale', 1);
  assert.equal(await el('#analysis .pick-trials select').count(), 0);
  const wheel = el('#analysis .pick-trials [role=spinbutton]');
  const panel = el('#analysis .subject-scores').first();
  const geometry = () =>
    el('#analysis .measurement td, #analysis .contrast strong').evaluateAll((cells) =>
      cells.map((cell) => {
        const b = cell.getBoundingClientRect();
        return [b.x, b.y + scrollY, b.width].map(Math.round);
      }),
    );
  const columns = await geometry();
  await wheel.press('End');
  await el('#analysis .curve [role=slider]').first().press('End');
  assert.match(await text('#analysis .pick-trials'), /K = 30/);
  await kHelp.click();
  assert.match(await text('#analysis [role=tooltip]'), /K = 30.*120 trials/s);
  assert.deepEqual(await panel.locator('.participant-id').allTextContents(), ['14', '14']);
  assert.deepEqual(await geometry(), columns, 'The data columns stay in place');
  await wheel.press('ArrowRight');
  assert.equal(await panel.locator('.participant-id').count(), 0);
  assert.equal(await wheel.getAttribute('aria-valuetext'), 'Mean');
  await wheel.press('ArrowLeft');
  assert.deepEqual(await panel.locator('.participant-id').allTextContents(), ['14', '14']);
  const splitCells = el('#analysis .sequence-split td');
  const splits = [
    ['Training set', 'Training set', 'Test set', 'Test set'],
    ['Training set', 'Test set', 'Training set', 'Test set'],
    ['Training set', 'Training set', 'Training set', 'Test set'],
  ];
  for (const [i, cells] of splits.entries()) {
    await choice('Unseen context', i);
    assert.deepEqual(await splitCells.allTextContents(), cells);
    assert.equal(await el('.split-explanation span[aria-hidden="false"]').count(), 1);
  }
  assert.match(await text('#analysis .inspection'), /New pairing/);
  const unseenWheel = el('#analysis .inspection [role=spinbutton]');
  await unseenWheel.press('End');
  const dot = el('#new-sequences + p + figure .curve circle').first();
  await dot.hover({ force: true });
  assert.deepEqual(await splitCells.allTextContents(), splits[0]);
  await dot.click({ force: true });
  assert.equal(await unseenWheel.getAttribute('aria-valuetext'), 'Participant 14');
  assert.deepEqual(await el('[aria-label="Compare factors"] button').allInnerTexts(), ['All', 'Finger', 'Sequence', 'Position']);
  assert.deepEqual(await el('.projected-factor h3').allInnerTexts(), ['Finger', 'Sequence', 'Position']);
  await choice('Compare factors', 1);
  assert.equal(await text('.fold-panel .pair b'), 'Finger → Finger');
  await el('[aria-label="Finger labels"] button').nth(3).click();
  assert.equal(await el('.cloud[aria-label*="Middle"]').count(), 2);
  await choice('Compare factors', 2);
  assert.equal(await text('.fold-panel .pair b'), 'Sequence → Sequence');
  assert.equal(await text('.projected-factor h3'), 'Sequence');
  await choice('Compare factors', 0);
  await el('[aria-label="Filter sequence"]').selectOption('55');
  assert.equal(await el('.cloud[aria-label*="Sequence 56"]').count(), 2);
  await el('.projections .tools .text-link').click();
  await el('.info-grid button[aria-pressed]').nth(8).click();
  assert.equal(await el('.fold-panel tbody tr').count(), 3);
  assert.equal(await el('.residual select, .delta select').count(), 0);
  assert.match(await text('.fold-panel .pair'), /Position → Position/);
  const checkScale = async () => {
    const cells = await el('.info-grid button[aria-pressed]').evaluateAll((buttons) =>
      buttons.map((button) => {
        const [r, g, b] = getComputedStyle(button).backgroundColor.match(/\d+/g).map(Number);
        return { value: +button.textContent, light: 0.2126 * r + 0.7152 * g + 0.0722 * b };
      }),
    );
    cells.sort((a, b) => a.value - b.value);
    assert.ok(
      cells.every((c, i) => !i || c.light <= cells[i - 1].light),
      'Higher values get darker',
    );
    assert.ok(cells[0].light - cells.at(-1).light > 90);
  };
  await checkScale();
  await choice('Representation measure', 1);
  await checkScale();
  assert.equal(await el('#information select').count(), 0);
  assert.equal(await el('.probe-list > button').count(), 13);
  const cell = await el('.probe-panel .info-grid button[aria-pressed]').first().boundingBox();
  assert.ok(Math.abs(cell.width - cell.height) < 1, 'Square probe cells');
  await el('.probe-list > button').last().click();
  assert.equal(await text('.probe-heading b'), await text('.probe-list > button:last-child span:first-child'));
  assert.equal(await text('.probe-heading span'), await text('.probe-list > button:last-child span:last-child'));
  await el('#information .info-grid button[aria-pressed]').first().click();
  assert.equal(await text('.probe-list > div span:nth-child(2)'), 'Sequence → Sequence');
  assert.equal(await text('.probe-heading span'), await text('.probe-list > button:last-child span:last-child'));
  await choice('Conditional information', 1);
  const orderTest = el('.cross-order');
  const orderWheel = orderTest.locator('[role=spinbutton]');
  assert.equal(await el('.chapters a[href="#cross-order"]').count(), 1);
  assert.deepEqual(await orderTest.locator('.q-value').allTextContents(), ['***', '***', '***', 'ns']);
  const fingerRow = orderTest.locator('tbody tr').first();
  assert.match(await fingerRow.innerText(), /36\.8%\s+48\.3%/);
  await orderWheel.press('ArrowRight');
  assert.match(await fingerRow.innerText(), /31\.4%\s+59\.8%/);
  assert.equal(await orderTest.locator('.q-value').count(), 0);
  await orderWheel.press('Home');
  await orderTest.locator('tbody .chart-term').nth(1).hover();
  assert.match(await text('.cross-order [role=tooltip]'), /position match/);
  const lossTerms = el('#variants .loss-equation .chart-term');
  const betaTerm = el('#variants p.reading .chart-term').first();
  await betaTerm.hover();
  assert.match(await text('#variants [role=tooltip]'), /64 window pairs.*finger, sequence or tap position/i);
  await betaTerm.press('Escape');
  assert.equal(await lossTerms.count(), 5);
  await lossTerms.first().hover();
  assert.match(await text('#variants [role=tooltip]'), /Primary task.*weight 3/);
  await lossTerms.last().click();
  assert.match(await text('#variants [role=tooltip]'), /one penalty/);
  await choice('Loss comparison outcome', 2);
  assert.equal(await el('.variant-chart .legend i').count(), 3);
  assert.equal(await el('.scatter-mark text').count(), 0);
  const rankLeft = () =>
    el('.variant-rank').evaluate((rank) => {
      const range = document.createRange();
      range.selectNodeContents(rank.firstChild);
      return range.getBoundingClientRect().left;
    });
  await el('.variant-list > button').first().click();
  const labelX = await rankLeft();
  await el('.variant-list > button').nth(1).click();
  assert.equal(await rankLeft(), labelX, 'The β-VAE label stays put across single and double digits');
  await choice('Loss comparison outcome', 1);
  await el('.variant-list > button').nth(2).click();
  assert.equal(await el('#variants .probe-link, #variants a[href="#information"]').count(), 0);
  assert.doesNotMatch(await text('.variant-chart .pair'), /14 settings/);
  assert.match(await text('.variant-value span:nth-child(3) b'), /^0\.\d{4}$/);
  await choice('Ablation outcome', 2);
  assert.equal(await el('.region-key select, .gradient-inspection select').count(), 0);
  const sensorWheel = el('#sensors [role=spinbutton]');
  await sensorWheel.press('End');
  const region = el('#sensors button.effect-row').first();
  const sensorDot = region.locator('circle').first();
  await sensorDot.hover({ force: true });
  await sensorDot.click({ force: true });
  assert.equal(await region.getAttribute('aria-pressed'), 'true');
  assert.equal(await sensorWheel.getAttribute('aria-valuetext'), 'Participant 14');
  await el('#sensors [data-channel="MZC02"]').hover();
  assert.equal(await text('#sensors .channel-id'), 'MZC02');
  assert.match(await text('#sensors .inspection'), /Midline/);
  const heading = el('#sensors .region-heading [aria-hidden=false]');
  assert.match(await heading.innerText(), /Midline\s+11 channels/);
  assert.equal(await heading.evaluate((e) => getComputedStyle(e).transitionDuration), '0s');
  const midline = await el('#sensors .region-map').boundingBox();
  await p.emulateMedia({ reducedMotion: 'no-preference' });
  const fades = await el('#sensors .region-map').evaluateHandle((map) => {
    const events = new Set();
    map.addEventListener('transitionrun', (e) => {
      if (e.propertyName === 'stroke-opacity') events.add(e.target.dataset.channel);
      if (e.propertyName === 'opacity' && e.target.matches('.region-heading .pair'))
        events.add(e.target.querySelector('b').textContent);
    });
    return events;
  });
  await el('#sensors [data-channel="MRT27"]').hover();
  await p.waitForFunction(
    (events) => ['MZC02', 'MRT27', 'Midline', 'Right temporal'].every((name) => events.has(name)),
    fades,
  );
  await fades.dispose();
  await heading.evaluate((e) => Promise.all(e.getAnimations().map((a) => a.finished)));
  assert.match(await heading.innerText(), /Right temporal/);
  await p.emulateMedia({ reducedMotion: 'reduce' });
  assert.equal(
    await el('#sensors .region-map').evaluate((e) => e.getBoundingClientRect().height),
    midline.height,
  );
  assert.equal(await text('#gradients .channel-id'), 'MRT27');
  await at('gradients');
  await p.waitForSelector('.scalar-field');
  assert.equal(await el('.scalar-field').count(), 4);
  assert.match(await el('#gradients .inspection').first().innerText(), /omitted/);
  await choice('Display gradients', 1);
  assert.equal(await el('.scalar-field').count(), 0);
  const mapWheel = el('#gradients .tools [role=spinbutton]');
  await mapWheel.press('End');
  assert.equal(await mapWheel.getAttribute('aria-valuetext'), 'Participant 14');
  assert.equal(await mapWheel.locator('[data-step="0"] .participant-id .icon').isVisible(), true);
  assert.equal(await mapWheel.locator('[data-step="0"]').innerText(), '14');
  await el('#gradients [data-channel="MLC15"]').first().hover();
  assert.equal(await text('#sensors .channel-id'), 'MLC15');
  assert.equal(await el('[aria-label="Similarity estimates"]').count(), 0);
  const pairWheel = el('#gradients .similarity-inspection [role=spinbutton]');
  await pairWheel.press('ArrowLeft');
  assert.equal(await pairWheel.getAttribute('aria-valuetext'), 'Participant 14');
  for (const chart of await el('#gradients .two-plots svg[data-plot]').all()) {
    const dot = chart.locator('.plot-interval circle').first();
    await dot.hover({ force: true });
    await dot.click({ force: true });
    assert.equal(await pairWheel.getAttribute('aria-valuetext'), 'Participant 14');
  }
  await choice('Display gradients', 0);
  await p.waitForSelector('.scalar-field');
  await el('#citation .text-link').click();
  await p.waitForFunction(() => document.querySelector('#citation [role=status]').textContent.length > 0);
  assert.match(await text('#citation [role=status]'), /Copied|Text selected/);
  assert.match(await text('#bibtex'), /whosb2J6SI/);
  check(errors);
  console.log('Verified linked plots, fallback selection, diagrams and citation.');
}
// Slow scripts must never expose an English navigation bar or article on a Chinese page.
async function localizedStartup(p) {
  await p.goto(site.href + 'model/?order=B&finger=4#method');
  await p.waitForSelector('#article[data-interactive=true]', { state: 'attached' });
  const bodyWidth = () => p.locator('#method > .dek').evaluate(async (el) => {
    await document.fonts.ready;
    return el.getBoundingClientRect().width;
  });
  const englishWidth = await bodyWidth();
  assert.ok(Math.abs(englishWidth - 804) < 2, 'Desktop body uses the wider English measure');
  await p.locator('#stage-1').click();
  await p.locator('#language-toggle').click();
  assert.equal(p.url(), site.href + 'zh/model/?order=B&finger=4#method');
  await p.waitForSelector('#stage-1[aria-selected=true]:has-text("编码")');
  assert.ok(Math.abs((await bodyWidth()) - englishWidth) < 2, 'Chinese and English text columns align');
  const scripts = Promise.withResolvers();
  const block = async (route) => {
    await scripts.promise;
    await route.fallback();
  };
  await p.route('**/*.js', block);
  try {
    await p.reload({ waitUntil: 'commit' });
    await p.waitForSelector('.reader-header h1');
    assert.equal(await p.locator('.reader-header h1').innerText(), '模型与结果');
    assert.equal(await p.locator('.section-links [aria-current]').innerText(), '模型与结果');
    assert.equal(await p.locator('#article[data-interactive]').count(), 0);
  } finally {
    scripts.resolve();
    await p.unroute('**/*.js', block);
  }
  await p.waitForSelector('#article[data-interactive=true]', { state: 'attached' });
  await goPage(p, 'analysis');
  assert.equal(p.url(), site.href + 'zh/analysis/');
  assert.equal(await p.locator('.reader-header h1').innerText(), '分析');
  const transferCopy = await p.locator('#analysis > p.reading').first().innerText();
  assert.match(transferCopy, /“未敲击”/);
  assert.doesNotMatch(await p.locator('article').innerText(), /[「」『』]/u);
  assert.match(await p.locator('#variants .variant-rank').innerText(), /β-VAE 排名/);
  await p.locator('#theme-toggle').click();
  const backgrounds = await p.locator('.cloud').evaluateAll((plots) =>
    plots.map((plot) => getComputedStyle(plot).backgroundColor),
  );
  assert.deepEqual(
    backgrounds,
    Array(6).fill('rgba(0, 0, 0, 0)'),
    'All scatter plots use the dark page background',
  );
  await p.locator('#theme-toggle').click();
  await goPage(p, 'home');
  assert.equal(p.url(), site.href + 'zh/');
  assert.match(await p.locator('.trace-intro h2').textContent(), /解码运动/);
  assert.match(await p.locator('.mast h1').innerText(), /Hierarchical/);
  await p.locator('#language-toggle').click();
  assert.equal(p.url(), site.href);
  assert.equal(await p.locator('.section-links [aria-current]').innerText(), 'Explore');
  check(errors);
  console.log('Verified Chinese before React, language switching in place and localized navigation.');
}

async function preferences(p) {
  const lang = p.locator('#language-toggle');
  const theme = p.locator('#theme-toggle');
  const bib = await p.locator('#bibtex').textContent();
  assert.equal(await lang.innerText(), '中');
  assert.ok(await theme.locator('.moon').isVisible());
  await theme.click();
  assert.ok(await theme.locator('.sun').isVisible());
  await p.locator('#stage-1').click();
  await lang.click();
  await p.waitForSelector('html[lang="zh-CN"] #stage-1[aria-selected="true"]:has-text("编码")');
  assert.equal(await lang.innerText(), 'EN');
  assert.equal(await p.locator('#citation h2').innerText(), 'Cite HiLa');
  assert.equal(await p.locator('#citation .text-link').innerText(), 'Copy BibTeX');
  assert.doesNotMatch(await p.locator('footer').innerText(), /\p{Script=Han}/u);
  assert.equal(await p.locator('.flow-heading strong').innerText(), '多尺度时间卷积');
  assert.equal(await p.locator('#model-stage section:visible h4').innerText(), '多尺度时序滤波');
  const notes = await p.locator('#model-stage .latent .figure-note').textContent();
  assert.match(notes, /位置分支对“第 [1-5] 次敲击”的平均预测概率为 [0-9.]+%。/);
  assert.match(notes, /手指分支对“[^”]+”的平均预测概率为 [0-9.]+%。/);
  assert.equal(await p.locator('#bibtex').textContent(), bib);
  assert.equal(await p.locator('.section-links [data-page="model"]').innerText(), '模型与结果');
  assert.ok(await p.locator('.moon').isHidden());
  await p.reload();
  await p.waitForSelector('html[data-theme="dark"][lang="zh-CN"] #stage-1:has-text("编码")');
  for (const width of [320, 390, 768, 1346]) {
    await p.setViewportSize({ width, height: 844 });
    await p.evaluate(() => document.fonts.ready);
    assert.ok(
      await p.evaluate(() => {
        const nav = document.querySelector('.section-links');
        const right = document.querySelector('.reader-art').getBoundingClientRect().right;
        return (
          nav.scrollWidth <= nav.clientWidth &&
          document.documentElement.scrollWidth === innerWidth &&
          Math.abs(right - innerWidth) < 1
        );
      }),
      'Chinese navigation fits at ' + width,
    );
  }
  await theme.click();
  await lang.click();
  await p.waitForSelector('html[lang="en"] #stage-1:has-text("Encoding")');
  assert.ok(await theme.locator('.moon').isVisible());
  assert.equal(await p.locator('#bibtex').textContent(), bib);
  console.log('Verified language and theme switching, state retention and saved preferences.');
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
  // Canvas dimensions are set before the worker delivers the painted layers.
  await p.waitForFunction(() =>
    [...document.querySelectorAll('.field canvas')].every((c) =>
      c.getContext('2d').getImageData(0, 600, c.width, 2).data.some(Boolean),
    ),
  );
  await el('.motor-art canvas').scrollIntoViewIfNeeded();
  await p.waitForFunction(() => {
    const canvas = document.querySelector('.motor-art canvas');
    const ctx = canvas.getContext('2d');
    return [245, 1440].every((y) => ctx.getImageData(0, y, canvas.width, 6).data.some(Boolean));
  });
  await tapBar('.section-links [data-page="analysis"]');
  await p.waitForSelector('body[data-page="analysis"] #article[data-interactive=true]', {
    state: 'attached',
  });
  await tapBar('.menu-toggle');
  await el('.chapters a[href="#branches"]').tap();
  await p.waitForSelector('.menu-toggle span:text("Representations")');
  assert.equal(await el('.menu-toggle').getAttribute('aria-expanded'), 'false');
  await tapBar('.next-section');
  await p.waitForSelector('.menu-toggle span:text("Loss variants")');
  await tapBar('.prev-section');
  await p.waitForSelector('.menu-toggle span:text("Representations")');
  const orderHeight = () => el('.cross-order').evaluate((figure) => figure.offsetHeight);
  const meanHeight = await orderHeight();
  await el('.cross-order .participant-wheel button').last().tap();
  assert.equal(await el('.cross-order .q-value').count(), 0);
  assert.equal(await orderHeight(), meanHeight, 'Individual scores keep the participant control in place');
  await el('[aria-label="Finger labels"] button').nth(4).tap();
  assert.equal(await el('.cloud[aria-label*="Ring"]').count(), 2);
  await p.evaluate(() => document.getElementById('gradients').scrollIntoView());
  await p.waitForSelector('.scalar-field');
  // A minimized browser must not substitute an intrinsic width for the chart domain.
  await p.setViewportSize({ width: 1, height: 1 });
  await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const sizes = [
    [320, 568],
    [390, 844],
    [567, 2100],
    [768, 1024],
    [1024, 768],
    [1280, 720],
    [1920, 1080],
    [2560, 900],
  ];
  for (const page of ['analysis', 'home', 'model']) {
    if (page !== 'analysis') await goPage(p, page);
    for (const [width, height] of sizes) {
      await p.setViewportSize({ width, height });
      await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), width);
      if (page !== 'home') {
        await p.waitForFunction(
          (sel) => {
            const svg = document.querySelector(sel + ' svg.scrub');
            return Number(svg.querySelector('.grid line').getAttribute('x2')) > svg.clientWidth * 0.7;
          },
          page === 'model' ? '.signal-body' : '.variant-chart',
        );
        continue;
      }
      const hero = await p.evaluate(() => {
        const box = (selector) => document.querySelector(selector).getBoundingClientRect();
        const field = document.querySelector('.field');
        // Simulate full scroll plus the maximum leftward pointer displacement.
        field.style.setProperty('--separation', '1');
        field.style.setProperty('--dx', '16px');
        for (const a of field.getAnimations({ subtree: true })) a.finish();
        const right = box('.field canvas:first-child').right;
        field.style.removeProperty('--separation');
        field.style.removeProperty('--dx');
        return {
          gap: box('.descend').top - box('.cover .links').bottom,
          aspect: box('.field').width / box('.field').height,
          right,
        };
      });
      assert.ok(hero.gap >= 16, 'Explore overlaps the publication links at width ' + width);
      assert.ok(hero.aspect < 2, 'Cover artwork stretched at width ' + width);
      assert.ok(hero.right >= width, 'Visible canvas edge at width ' + width);
    }
  }
  await p.setViewportSize({ width: 390, height: 844 });
  await el('#ablation .dist-row').last().tap();
  assert.match(await el('#ablation [role=tooltip]').innerText(), /Adapter.*12.93 pp/);
  await el('#ablation h3').tap();
  assert.equal(await el('#ablation [role=tooltip]').count(), 0);
  await el('#ablation .q-value').first().tap();
  assert.match(await el('#ablation [role=tooltip]').innerText(), /q = 0\.036/);
  await el('#ablation h3').tap();
  assert.equal(await el('#ablation [role=tooltip]').count(), 0);
  check(errors);
  console.log('Verified touch navigation, linked highlights and responsive widths.');
}
async function checkDataControls(p) {
  const buttons = p.getByRole('button', { name: 'View data', exact: true, includeHidden: true });
  assert.equal((await buttons.count()) > 0, showData, 'View data should match PUBLIC_SHOW_DATA');
}
async function checkSavedMeasure(url) {
  const p = await browser.newPage({ viewport: { width: 1280, height: 940 }, reducedMotion: 'reduce' });
  await p.addInitScript(() => {
    localStorage.setItem('hila-reader-tuning-v1', JSON.stringify({
      'zh-CN/desktop': { '--reader-text-width': 56, '--reader-body-size': 15.25, '--reader-leading': 1.4 },
    }));
  });
  // Stall the panel so the initial server-rendered paragraph is measured separately.
  const panel = Promise.withResolvers();
  await p.route('**/src/lib/reader-tuner.ts*', async (route) => {
    await panel.promise;
    await route.continue();
  });
  const paragraph = p.locator('#typing > .dek');
  const bounds = () => paragraph.evaluate((el) => [el.offsetWidth, el.offsetHeight]);
  let initial;
  try {
    await p.goto(new URL('zh/analysis/', url).href, { waitUntil: 'commit' });
    await paragraph.waitFor();
    await p.evaluate(() => document.fonts.ready);
    initial = await bounds();
    if (showTuner) assert.equal(initial[0], 854, 'The saved width applies before the dev panel loads');
    else {
      assert.equal(await p.locator('#reader-tuner').count(), 0);
      assert.equal(
        await p.evaluate(() => document.documentElement.style.getPropertyValue('--reader-text-width')),
        '',
      );
    }
  } finally {
    panel.resolve();
  }
  if (showTuner) await p.waitForSelector('#reader-tuner:not([hidden])');
  await p.waitForSelector('#article[data-interactive=true]', { state: 'attached' });
  assert.deepEqual(await bounds(), initial, 'The opening paragraph must not reflow');
  const clouds = () => p.evaluate(() => performance.getEntriesByType('resource').filter(entry =>
    entry.name.includes('/data/projection.json') && !entry.name.includes('preview')).length);
  assert.equal(await clouds(), 0, 'The opening paragraph does not need scatter coordinates');
  await p.locator('#branches').evaluate((el) => el.scrollIntoView());
  await p.waitForFunction(() => document.querySelectorAll('.cloud[data-layer]').length === 6);
  assert.equal(await clouds(), 1, 'The six clouds share a single request');
  await p.close();
  console.log('Verified initial typography, layout tools and deferred projection loading.');
}

async function checkSheets(url) {
  const p = await browser.newPage({ hasTouch: true, reducedMotion: 'reduce' });
  const el = (s) => p.locator(s);
  await p.goto(url);
  await p.waitForSelector('#article[data-interactive=true]', { state: 'attached' });
  const background = (selector = 'body') => el(selector).evaluate((e) => getComputedStyle(e).backgroundColor);
  const cream = 'rgb(252, 249, 242)';
  if (url === process.env.DEV_URL && showTuner) {
    await el('#tuner-toggle').click();
    assert.equal(await background('.cover'), 'rgb(255, 255, 255)');
    assert.equal(await el('#tuner-bg-white').isChecked(), true);
    await el('#tuner-bg-gray').check();
    assert.equal(await background('.cover'), 'rgb(245, 245, 245)');
    await el('#tuner-bg-light-original').check();
    assert.equal(await background('.cover'), 'rgb(247, 247, 244)');
    assert.equal(await background(), 'rgb(255, 255, 255)');
    await el('#tuner-bg-cream').check();
    for (const selector of ['body', '.cover', '#explore']) assert.equal(await background(selector), cream);
    await el('#theme-toggle').click();
    await el('#tuner-bg-graphite').check();
    assert.equal(await background('.cover'), 'rgb(25, 25, 28)');
    await el('#theme-toggle').click();
    assert.equal(await background('.cover'), cream);
    await el('#tuner-toggle').click();
  }
  await goPage(p, 'model');
  await checkDataControls(p);
  if (url === process.env.DEV_URL && showTuner) {
    await el('#tuner-toggle').click();
    const bodySize = () => el('#method > .dek').evaluate((element) => getComputedStyle(element).fontSize);
    const before = await bodySize();
    await el('#tuner-body-size').press('End');
    assert.equal(await bodySize(), '24px');
    await el('#tuner-reset').click();
    assert.equal(await bodySize(), before);
    await el('#module-6').click();
    const colors = () =>
      p.evaluate(() => [
        getComputedStyle(document.querySelector('.flow-tcn')).backgroundColor,
        getComputedStyle(document.querySelector('.objective-tables a')).backgroundColor,
        document.querySelector('.latent-map canvas').toDataURL(),
      ]);
    const original = await colors();
    assert.equal(await background(), cream);
    await el('#tuner-background').click();
    await el('#tuner-bg-mist').check();
    assert.deepEqual(await colors(), original, 'Background does not change the plot palette');
    await el('#tuner-color').click();
    assert.equal(await el('#tuner-color-fields input').count(), 4);
    await el('#tuner-palette-ember').check();
    const ember = await colors();
    assert.ok(
      ember.every((color, i) => color !== original[i]),
      'Branch, heatmap and canvas all recoloured',
    );
    assert.equal(await el('#module-6').getAttribute('aria-pressed'), 'true');
    await el('#tuner-toggle').click();
    await goPage(p, 'analysis');
    await p.waitForSelector('#tuner-palette-ember:checked', { state: 'attached' });
    const rankColor = () =>
      el('.rank-strip .first')
        .first()
        .evaluate((mark) => getComputedStyle(mark).backgroundColor);
    const saved = await rankColor();
    await el('#tuner-toggle').click();
    assert.equal(await background(), 'rgb(241, 244, 249)');
    await el('#tuner-background').click();
    await el('#tuner-reset').click();
    assert.equal(await background(), 'rgb(255, 255, 255)');
    assert.equal(await rankColor(), saved);
    await el('#tuner-color').click();
    await el('#tuner-reset').click();
    assert.notEqual(await rankColor(), saved);
    await goPage(p, 'model');
    await p.waitForSelector('#tuner-palette-thermal:checked', { state: 'attached' });
  }
  if (!showData) return p.close();
  await el('[aria-label="Supervision dataset"] button').nth(1).click();
  await el('#results .text-link').click();
  assert.equal(await el('[role=dialog] tbody tr').count(), 5);
  const grab = p.waitForEvent('download');
  await el('[role=dialog] .sheet-actions button').click();
  const file = await grab;
  const csv = await readFile(await file.path(), 'utf8');
  assert.equal(csv.split('\r\n').length, 6);
  assert.match(csv, /"Condition","Mean","SD"/);
  assert.doesNotMatch(csv, /Split \d|Seed \d/);
  await file.delete();
  await p.keyboard.press('Escape');
  await p.setViewportSize({ width: 390, height: 844 });
  await goPage(p, 'analysis');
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
  await p.close();
  console.log('Verified data sheets, CSV download and touch scrolling.');
}
try {
  if (showData) await checkSheets(offline);
  if (process.env.DEV_URL) {
    await checkSavedMeasure(process.env.DEV_URL);
    await checkSheets(process.env.DEV_URL);
  }
  const web = await open(false, false, true);
  await walkthrough(web);
  await scrollReveal(web);
  await localizedStartup(web);
  await web.close();
  const single = await open(true);
  await walkthrough(single);
  await single.close();
  const mobile = await open(true, true);
  await touch(mobile);
  await preferences(mobile);
  check(errors);
  console.log('No unexpected network, console, JavaScript or navigation errors.');
} finally {
  await browser.close();
}
