import { sectionReveals } from './reveal';
import { pageLink, sections, type Page } from './pages';

const page = document.body.dataset.page as Page;
// Preserve bookmarks from the original single-page site.
function followLegacyLink() {
  const id = location.hash.slice(1);
  if (!id || document.getElementById(id)) return;
  const target =
    (['model', 'analysis'] as const).find((key) => sections[key].some(([slug]) => slug === id)) ??
    (['ablation', 'model-stage'].includes(id)
      ? 'model'
      : ['information', 'example-keys', 'key-rates'].includes(id)
        ? 'analysis'
        : id === 'explore'
          ? 'home'
          : null);
  if (target && page !== target) location.replace(pageLink(page, target) + location.hash);
}
followLegacyLink();
window.addEventListener('hashchange', followLegacyLink);
const all = <T extends Element = HTMLElement>(q: string) => [...document.querySelectorAll<T>(q)];
const cover = document.querySelector<HTMLElement>('.cover')!;
const note = document.querySelector<HTMLElement>('.strand-note')!;
const header = document.querySelector<HTMLElement>('.site-nav')!;
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const layers = all('.field canvas').reverse();
const strands = all<HTMLButtonElement>('.factors button');
const chinese = () => document.documentElement.lang === 'zh-CN';
const questionsZh = ['哪根手指在动？', '这是第几次敲击？', '执行的是哪个序列？'];
const questions = ['Which finger moved?', 'Where did the press fall?', 'Which sequence was played?'];
function isolate(n: number) {
  strands.forEach((button, i) => {
    button.setAttribute('aria-pressed', String(i === n));
    layers[i].classList.toggle('subdued', n !== -1 && i !== n);
  });
  if (note) note.textContent = (chinese() ? questionsZh : questions)[n] || '';
}
let pinned = -1;
strands.forEach((button, i) => {
  button.addEventListener('pointerenter', (e) => {
    if (e.pointerType === 'mouse') isolate(i);
  });
  button.addEventListener('pointerleave', (e) => {
    if (e.pointerType === 'mouse') isolate(pinned);
  });
  button.addEventListener('click', () => {
    pinned = pinned === i ? -1 : i;
    isolate(pinned);
  });
});
cover?.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    pinned = -1;
    isolate(-1);
  }
});
cover?.addEventListener('pointermove', (e) => {
  if (motion.matches || e.pointerType !== 'mouse') return;
  cover.style.setProperty('--dx', (e.clientX / innerWidth - 0.5) * 32 + 'px');
  cover.style.setProperty('--dy', (e.clientY / innerHeight - 0.5) * 24 + 'px');
});

const sideLinks = all<HTMLAnchorElement>('.chapters a[href^="#"]:not(.subchapter)');
const menu = document.querySelector<HTMLButtonElement>('.menu-toggle')!;
const side = document.querySelector<HTMLElement>('.publication-body aside')!;
const previous = document.querySelector<HTMLAnchorElement>('.prev-section')!;
const next = document.querySelector<HTMLAnchorElement>('.next-section')!;
const indicator = document.querySelector<HTMLElement>('.chapter-counter')!;
function openMenu(open: boolean) {
  side.classList.toggle('expanded', open);
  menu.setAttribute('aria-expanded', String(open));
  if (open) sideLinks.find((a) => a.hasAttribute('aria-current'))?.focus({ preventScroll: true });
}
if (side) {
  menu.addEventListener('click', () => openMenu(!side.classList.contains('expanded')));
  document.addEventListener('pointerdown', (e) => {
    if (!side.contains(e.target as Node)) openMenu(false);
  });
  side.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      openMenu(false);
      menu.focus();
    }
  });
  side.addEventListener('focusout', (e) => {
    if (e.relatedTarget && !side.contains(e.relatedTarget as Node)) openMenu(false);
  });
  side.querySelectorAll('a').forEach((a) => a.addEventListener('click', () => openMenu(false)));
}
function locationLabel(link: HTMLAnchorElement) {
  const index = sideLinks.indexOf(link);
  menu.querySelector('span')!.textContent = link.textContent;
  indicator.textContent = index + 1 + ' / ' + sideLinks.length;
  previous.href = sideLinks[index - 1]?.hash || '#home';
  next.href = sideLinks[index + 1]?.hash || '#home';
  const last = index === sideLinks.length - 1;
  next.setAttribute(
    'aria-label',
    chinese() ? (last ? '返回顶部' : '下一节') : last ? 'Return to top' : 'Next section',
  );
}
const chapters = all('#explore, .chapter');
const offsets = new Map<string, number>();
let dirty = true;
let height = 0,
  headerHeight = 0,
  coverHeight = 0;
let pending = false;
let ready = false;
let reveals: ReturnType<typeof sectionReveals> | undefined;
function update() {
  pending = false;
  // Measure chapter boundaries only after a layout change, before any writes.
  const y = scrollY;
  if (dirty) {
    dirty = false;
    height = document.documentElement.scrollHeight;
    headerHeight = header.offsetHeight;
    coverHeight = cover?.offsetHeight ?? 0;
    reveals?.measure(y);
    for (const chapter of chapters) offsets.set('#' + chapter.id, chapter.getBoundingClientRect().top + y);
  }
  const viewport = innerHeight;
  reveals?.update(y + viewport, viewport, height, motion.matches);
  const line = y + headerHeight + (innerWidth <= 1000 ? 75 : 46);
  if (ready && sideLinks.length) {
    const active = sideLinks.findLast((link) => offsets.get(link.hash)! <= line) ?? sideLinks[0];
    for (const link of sideLinks) {
      if (link !== active) link.removeAttribute('aria-current');
      else if (!link.hasAttribute('aria-current')) {
        link.setAttribute('aria-current', 'location');
        locationLabel(link);
      }
    }
  }
  if (!cover) return;
  if (y < innerHeight * 2)
    cover.style.setProperty('--separation', String(motion.matches ? 0 : Math.min(1, y / coverHeight)));
}
function schedule() {
  if (!pending) requestAnimationFrame(update);
  pending = true;
}
window.addEventListener('scroll', schedule, { passive: true });
function measure() {
  dirty = true;
  schedule();
}
window.addEventListener('resize', measure);
window.addEventListener('hila:language', () => {
  isolate(pinned);
  requestAnimationFrame(() => {
    const current = sideLinks.find((link) => link.hasAttribute('aria-current'));
    if (current) locationLabel(current);
    measure();
  });
});
window.addEventListener('hashchange', schedule);
motion.addEventListener('change', schedule);
const observer = new ResizeObserver(measure);
for (const node of [document.body, cover, header, ...chapters]) if (node) observer.observe(node);
update();
// Re-align a direct chapter link once after the plots and fonts take their
// final dimensions. Never pull the reader back after a manual interaction.
const initialHash = location.hash;
const firstVisit =
  (performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming | undefined)?.type ===
  'navigate';
const interaction = new AbortController();
for (const type of ['pointerdown', 'wheel', 'touchstart', 'keydown']) {
  window.addEventListener(type, () => interaction.abort(), { passive: true, signal: interaction.signal });
}
// Defer changes to React-rendered attributes until the first commit.
window.addEventListener(
  'hila:interactive',
  () => {
    ready = true;
    reveals = sectionReveals();
    measure();
    document.fonts.ready.then(() =>
      requestAnimationFrame(() => {
        if (initialHash && firstVisit && !interaction.signal.aborted && initialHash === location.hash) {
          document.getElementById(initialHash.slice(1))?.scrollIntoView({ behavior: 'instant' });
        }
        interaction.abort();
      }),
    );
  },
  { once: true },
);
