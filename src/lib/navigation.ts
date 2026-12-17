const all = <T extends Element = HTMLElement>(q: string) => [...document.querySelectorAll<T>(q)];
const cover = document.querySelector<HTMLElement>('.cover')!;
const note = document.querySelector<HTMLElement>('.strand-note')!;
const header = document.querySelector('header')!;
const bar = document.querySelector<HTMLElement>('#progress')!;
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const layers = all('.field canvas').reverse();
const strands = all<HTMLButtonElement>('.factors button');
const questions = ['Which finger moved?', 'Where did the press fall?', 'Which sequence was played?'];
function isolate(n: number) {
  strands.forEach((button, i) => {
    button.setAttribute('aria-pressed', String(i === n));
    layers[i].classList.toggle('subdued', n !== -1 && i !== n);
  });
  note.textContent = questions[n] || '';
}
strands.forEach((button, i) =>
  button.addEventListener('click', () => {
    isolate(button.getAttribute('aria-pressed') === 'true' ? -1 : i);
  }),
);
cover.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') isolate(-1);
});
cover.addEventListener('pointermove', (e) => {
  if (motion.matches || e.pointerType !== 'mouse') return;
  cover.style.setProperty('--dx', (e.clientX / innerWidth - 0.5) * 32 + 'px');
  cover.style.setProperty('--dy', (e.clientY / innerHeight - 0.5) * 24 + 'px');
});

const topLinks = all<HTMLAnchorElement>('.site-nav a[href^="#"]');
const sideLinks = all<HTMLAnchorElement>('.chapters a[href^="#"]');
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
function locationLabel(link: HTMLAnchorElement) {
  const index = sideLinks.indexOf(link);
  menu.querySelector('span')!.textContent = link.textContent;
  indicator.textContent = index + 1 + ' / ' + sideLinks.length;
  previous.href = sideLinks[index - 1]?.hash || '#explore';
  next.href = sideLinks[index + 1]?.hash || '#home';
  next.setAttribute('aria-label', index === sideLinks.length - 1 ? 'Return to top' : 'Next section');
}
const trace = document.querySelector<HTMLElement>('#explore')!;
let pending = false;
let ready = false;
function update() {
  pending = false;
  const fraction = Math.min(
    1,
    Math.max(0, scrollY / (document.documentElement.scrollHeight - innerHeight || 1)),
  );
  bar.style.transform = 'scaleX(' + fraction + ')';
  const line = header.offsetHeight + (innerWidth <= 1000 ? 75 : 46);
  for (const links of [topLinks, sideLinks]) {
    if (links === sideLinks && !ready) continue;
    const active =
      fraction > 0.999
        ? links.at(-1)
        : links
            .filter(
              (link) =>
                (document.getElementById(link.hash.slice(1))?.getBoundingClientRect().top ?? Infinity) <
                line,
            )
            .at(-1);
    links.forEach((link) => {
      if (link === active) {
        if (!link.hasAttribute('aria-current')) {
          link.setAttribute('aria-current', 'location');
          if (links === sideLinks) locationLabel(link);
        }
      } else link.removeAttribute('aria-current');
    });
  }
  if (scrollY < innerHeight * 2)
    cover.style.setProperty(
      '--separation',
      String(motion.matches ? 0 : Math.min(1, scrollY / cover.offsetHeight)),
    );
  if (!ready) return;
  const distance = trace.offsetHeight - trace.firstElementChild!.clientHeight;
  const t = (header.offsetHeight - trace.getBoundingClientRect().top) / distance;
  const amount = motion.matches || distance <= 1 ? 1 : Math.max(0.1, Math.min(1, t + 0.1));
  trace.style.setProperty('--lit', String(0.64 + 0.36 * amount));
  trace.style.setProperty('--curtain', (1 - amount) * 100 + '%');
}
function schedule() {
  if (!pending) requestAnimationFrame(update);
  pending = true;
}
window.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', schedule);
motion.addEventListener('change', schedule);
new ResizeObserver(schedule).observe(document.body);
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
    schedule();
    document.fonts.ready.then(() =>
      requestAnimationFrame(() => {
        if (initialHash && firstVisit && !interaction.signal.aborted && initialHash === location.hash) {
          document.getElementById(initialHash.slice(1))?.scrollIntoView({ behavior: 'instant' });
        }
        interaction.abort();
      }),
    );
    const owner = location.hostname.match(/^([a-z0-9-]+)\.github\.io$/i);
    const project = location.pathname.split('/')[1];
    if (owner && /^[a-z0-9_-][a-z0-9_.-]*$/i.test(project) && !/\.html$/i.test(project)) {
      for (const a of all<HTMLAnchorElement>('#code-link, #repository-link')) {
        a.href = 'https://github.com/' + owner[1] + '/' + project;
      }
    }
  },
  { once: true },
);
