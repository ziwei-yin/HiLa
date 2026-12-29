// Imported only by the dev server. The home page has background controls only.
import { backgroundDefaults, backgrounds, modes } from './pageBackground';
import { defaultChartPalette, paletteById, setChartPalette } from './chartPalette';
import '../styles/reader-tuner.css';

const tuner = document.getElementById('reader-tuner')!;
const toggle = tuner.querySelector<HTMLButtonElement>('#tuner-toggle')!;
const panel = tuner.querySelector<HTMLElement>('#tuner-panel')!;
const status = panel.querySelector<HTMLElement>('[role="status"]')!;
const text = panel.querySelector<HTMLTextAreaElement>('#tuner-export')!;
// The inline startup script already placed saved values on the root before first paint.
const host = document.documentElement;
const article = document.querySelector('#article article');
const backgroundPanel = panel.querySelector<HTMLElement>('#tuner-background-fields')!;
const phone = matchMedia('(max-width: 760px)');
const narrow = matchMedia('(max-width: 1000px)');
const storageKey = 'hila-reader-tuning-v1';
type Overrides = { [property: `--reader-${string}`]: number; palette?: string };
const settings: Record<string, Overrides> = {};
try {
  Object.assign(settings, JSON.parse(localStorage.getItem(storageKey) || '{}'));
} catch {
  // Keep session controls usable when browser storage is unavailable.
}

const palettes = Array.from(panel.querySelectorAll<HTMLInputElement>('input[name="palette"]'));
const fields = Array.from(panel.querySelectorAll<HTMLInputElement>('input[type="range"]'), (input) => ({
  input,
  reset: input.nextElementSibling as HTMLButtonElement,
  property: `--reader-${input.name}` as const,
  initial: 0,
  unit: 'px',
}));
type Field = (typeof fields)[number];
let profile: string;
let zh: boolean;
let overrides: Overrides;

function clearMessage() {
  text.hidden = true;
  status.textContent = '';
}

function apply(field: Field, value?: number) {
  const { input, reset, property, initial, unit } = field;
  const active =
    value !== undefined &&
    value !== initial &&
    Number.isFinite(value) &&
    value >= Number(input.min) &&
    value <= Number(input.max);
  if (active) {
    overrides[property] = value;
    host.style.setProperty(property, value + unit);
  } else {
    delete overrides[property];
    host.style.removeProperty(property);
  }
  const n = active ? value : initial;
  input.value = String(n);
  const display = n + (unit || '×');
  input.setAttribute('aria-valuetext', display);
  reset.textContent = display;
  reset.disabled = !active;
  reset.title = (zh ? '恢复默认值 ' : 'Reset to ') + initial + (unit || '×');
  reset.setAttribute(
    'aria-label',
    input.labels![0].querySelector('[lang="' + document.documentElement.lang + '"]')!.textContent +
      ' ' +
      reset.title,
  );
}

function applyPalette(id?: string) {
  const selected = paletteById(id).id;
  for (const input of palettes) input.checked = input.value === selected;
  if (selected === defaultChartPalette) delete overrides.palette;
  else overrides.palette = selected;
  setChartPalette(selected);
}

type Mode = (typeof modes)[number];
const mode = (): Mode => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light');
function applyBackground(theme: Mode, id: string, persist = true) {
  const attr = 'bg-' + theme;
  const root = document.documentElement;
  const options = backgroundPanel.querySelectorAll<HTMLInputElement>('input[name="' + attr + '"]');
  const selected = Array.from(options).some((input) => input.value === id) ? id : backgroundDefaults[theme];
  root.setAttribute('data-' + attr, selected);
  for (const input of options) input.checked = input.value === selected;
  if (!persist) return;
  clearMessage();
  try {
    localStorage.setItem('hila-' + attr, selected);
  } catch {
    status.textContent = zh ? '仅本次预览有效' : 'Preview only. Storage unavailable.';
  }
}

for (const theme of modes) {
  const attr = 'bg-' + theme;
  applyBackground(theme, document.documentElement.getAttribute('data-' + attr) ?? '', false);
  for (const input of backgroundPanel.querySelectorAll<HTMLInputElement>('input[name="' + attr + '"]')) {
    input.onchange = () => applyBackground(theme, input.value);
  }
}

function loadProfile() {
  zh = document.documentElement.lang === 'zh-CN';
  clearMessage();
  toggle.setAttribute(
    'aria-label',
    toggle.querySelector('[lang="' + document.documentElement.lang + '"]')!.textContent!,
  );
  if (!article) {
    tuner.querySelector('.tuner-profile')!.textContent = zh ? '全站' : 'Site-wide';
    return;
  }
  const layout = phone.matches ? 'mobile' : narrow.matches ? 'tablet' : 'desktop';
  profile = document.documentElement.lang + '/' + layout;
  tuner.querySelector('.tuner-profile')!.textContent = zh
    ? { mobile: '手机', tablet: '平板', desktop: '桌面' }[layout]
    : layout;
  overrides = settings[profile] ||= {};
  // Resolve actual defaults from the stylesheet, never from a previous preview.
  for (const { property } of fields) host.style.removeProperty(property);
  for (const field of fields) {
    const { selector, source } = field.input.dataset;
    const style = getComputedStyle(article.querySelector(selector!)!);
    const raw = style.getPropertyValue(source!).trim();
    if (source === '--measure') {
      field.input.min = zh ? '12' : '20';
      field.input.max = zh ? '72' : '110';
    }
    const leading = source === 'line-height';
    const n = parseFloat(raw) / (leading ? parseFloat(style.fontSize) : 1);
    field.initial = Number(n.toFixed(2));
    field.unit = leading ? '' : raw.replace(/[\d.]+/, '');
  }
  for (const field of fields) apply(field, overrides[field.property]);
  applyPalette(overrides.palette);
}

function save() {
  clearMessage();
  try {
    localStorage.setItem(storageKey, JSON.stringify(settings));
  } catch {
    status.textContent = zh ? '仅本次预览有效' : 'Preview only. Storage unavailable.';
  }
}

for (const field of fields) {
  field.input.oninput = () => {
    apply(field, field.input.valueAsNumber);
    save();
  };
  field.reset.onclick = () => {
    apply(field);
    save();
  };
}
for (const input of palettes) {
  input.onchange = () => {
    applyPalette(input.value);
    save();
  };
}
panel.querySelector<HTMLButtonElement>('#tuner-reset')!.onclick = () => {
  if (!backgroundPanel.hidden) {
    applyBackground(mode(), backgroundDefaults[mode()]);
    return;
  }
  for (const field of fields) apply(field);
  applyPalette();
  save();
};

panel.querySelector<HTMLButtonElement>('#tuner-copy')!.onclick = async () => {
  const styles = Object.fromEntries(
    fields.map(({ property, initial, unit }) => [property, (overrides[property] ?? initial) + unit]),
  );
  const theme = mode();
  const selected = document.documentElement.getAttribute('data-bg-' + theme);
  const background = backgrounds[theme].find((option) => option.id === selected);
  const payload = JSON.stringify(
    {
      page: document.body.dataset.page,
      width: innerWidth,
      background: { theme, id: selected, hex: background?.hex },
      ...(article && {
        profile,
        changed: Object.keys(overrides),
        palette: overrides.palette ?? defaultChartPalette,
        styles,
      }),
    },
    null,
    2,
  );
  try {
    await navigator.clipboard.writeText(payload);
  } catch {
    // The LAN preview often runs over plain HTTP, without Clipboard API access.
    text.hidden = false;
    text.value = payload;
    text.setAttribute('aria-label', zh ? '排版和配色参数' : 'Typography and color settings');
    text.focus();
    text.select();
    let copied = false;
    try {
      copied = document.execCommand('copy');
    } catch {
      // Leave the settings selected for manual copying.
    }
    if (!copied) {
      status.textContent = zh ? '已选中参数，请手动复制' : 'Settings selected. Copy manually.';
      return;
    }
    text.hidden = true;
    panel.querySelector<HTMLButtonElement>('#tuner-copy')!.focus();
  }
  status.textContent = zh ? '参数已复制' : 'Copied';
};

const groups = panel.querySelectorAll<HTMLButtonElement>('.tuner-groups button');
for (const button of groups) {
  button.onclick = () => {
    clearMessage();
    for (const tab of groups) {
      tab.setAttribute('aria-pressed', String(tab === button));
      document.getElementById(tab.getAttribute('aria-controls')!)!.hidden = tab !== button;
    }
  };
}
// On mobile, the two popovers share the space below the sticky index.
document.querySelector('.chapter-mobile')?.addEventListener('click', () => {
  if (narrow.matches && !panel.hidden) toggle.click();
});
toggle.onclick = () => {
  panel.hidden = !panel.hidden;
  toggle.setAttribute('aria-expanded', String(!panel.hidden));
  clearMessage();
};
tuner.onkeydown = (event) => {
  if (event.key === 'Escape' && !panel.hidden) {
    toggle.click();
    toggle.focus();
  }
};
// The site's root font size changes at 580px within the mobile layout.
matchMedia('(max-width: 580px)').addEventListener('change', loadProfile);
phone.addEventListener('change', loadProfile);
narrow.addEventListener('change', loadProfile);
window.addEventListener('hila:language', loadProfile);
document.getElementById('theme-toggle')?.addEventListener('click', clearMessage);
loadProfile();
tuner.hidden = false;
