import { coverLabels } from './pages';

const root = document.documentElement;
const language = document.querySelector<HTMLButtonElement>('#language-toggle')!;
const theme = document.querySelector<HTMLButtonElement>('#theme-toggle')!;
const nav = document.querySelector('.site-nav nav')!;
const factors = document.querySelector('.factors')!;
const title = document.body.dataset.page === 'model' ? 'Model & Results' : 'Analysis';

// Astro renders the cover once. Change just its text nodes to retain the links,
// icons, superscripts and the already painted canvases.
const translated = new Map(Object.entries(coverLabels));
const byChinese = new Map([...translated].map(([en, zh]) => [String(zh), en]));
const labels: { node: Node; en: string; zh: string }[] = [];
for (const parent of document.querySelectorAll('.skip, .site-nav a, .factors button, .descend')) {
  for (const node of parent.childNodes) {
    if (node.nodeType !== Node.TEXT_NODE) continue;
    const text = node.textContent!;
    const key = text.trim();
    const en = byChinese.get(key) ?? key;
    const zh = translated.get(en);
    if (zh) labels.push({ node, en: text.replace(key, en), zh: text.replace(key, zh) });
  }
}
function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* Private browsing */
  }
}
function updateThemeButton() {
  const dark = root.dataset.theme === 'dark';
  const action =
    root.lang === 'zh-CN'
      ? dark
        ? '切换到浅色模式'
        : '切换到深色模式'
      : dark
        ? 'Switch to light mode'
        : 'Switch to dark mode';
  theme.title = action;
  theme.setAttribute('aria-label', action);
}
function updateLanguage() {
  const zh = root.lang === 'zh-CN';
  const page = document.body.dataset.page;
  if (page !== 'home') document.title = 'HiLa — ' + (zh ? coverLabels[title] : title);
  language.title = zh ? 'Switch to English' : '切换到中文';
  language.setAttribute('aria-label', language.title);
  nav.setAttribute('aria-label', zh ? '页面导航' : 'Sections');
  factors?.setAttribute(
    'aria-label',
    zh
      ? '选择一条线束单独查看，再次选择可显示全部线束。'
      : 'Isolate a strand in the illustration. Select again to show all three.',
  );
  for (const label of labels) {
    const next = zh ? label.zh : label.en;
    if (label.node.textContent !== next) label.node.textContent = next;
  }
  updateThemeButton();
}
theme.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  save('hila-theme', root.dataset.theme);
  updateThemeButton();
});
language.addEventListener('click', () => {
  const nextLanguage = root.lang === 'en' ? 'zh-CN' : 'en';
  const path = nextLanguage === 'en' ? root.dataset.en : root.dataset.zh;
  const url = path + location.search + location.hash;
  save('hila-language', nextLanguage);
  // A click during startup should switch the whole document together.
  // Once React is ready, switch in place to keep the reader's selections.
  if (location.protocol !== 'file:' && !document.getElementById('article')!.dataset.interactive) {
    location.replace(url);
    return;
  }
  // Keep the current passage in view when the translated text reflows.
  const line = innerHeight * 0.35;
  const anchor = [
    ...document.querySelectorAll('.cover, #explore, .chapter, article h3, article figure, footer'),
  ].findLast((el) => el.getBoundingClientRect().top <= line && el.getClientRects().length);
  const top = anchor?.getBoundingClientRect().top ?? 0;
  root.lang = nextLanguage;
  // Relative links now point into the same locale, without reloading the chart state.
  if (location.protocol !== 'file:') history.replaceState(history.state, '', url);
  updateLanguage();
  window.dispatchEvent(new Event('hila:language'));
  if (anchor)
    requestAnimationFrame(() => {
      window.scrollBy({ top: anchor.getBoundingClientRect().top - top, behavior: 'instant' });
    });
});
updateLanguage();
