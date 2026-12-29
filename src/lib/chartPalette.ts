// Numeric colour scales stay identical in both themes. Thin lines and labels
// need more luminous colours on a dark surface.
export const chartPalettes = [
  {
    id: 'thermal',
    en: 'Blue to red',
    zh: '蓝红冷暖',
    ramp: ['#2752ad', '#8cbcf2', '#f7f7fa', '#f8a180', '#bc302a'],
    series: ['#2359c6', '#c33c24', '#7c44b6', '#087f87', '#606d8c'],
    dark: ['#83b2ff', '#ff906e', '#cea1ff', '#60d5d0', '#aab9d9'],
  },
  {
    id: 'ocean',
    en: 'Violet to cyan',
    zh: '紫青',
    ramp: ['#562591', '#baa2e9', '#f6f7fc', '#6ececd', '#04647c'],
    series: ['#6940be', '#047887', '#c03170', '#3363ae', '#706787'],
    dark: ['#c4a2ff', '#4dd9de', '#ff92bf', '#8cbaff', '#b4adcd'],
  },
  {
    id: 'ember',
    en: 'Indigo to gold',
    zh: '靛蓝与金',
    ramp: ['#3d347d', '#9a9bde', '#fcf9ef', '#ffc259', '#a8440a'],
    series: ['#453d9f', '#b54d02', '#ac387c', '#136c98', '#756344'],
    dark: ['#aaaaff', '#ffc257', '#fa99cc', '#65cbfa', '#c2b290'],
  },
  {
    id: 'teal',
    en: 'Classic teal',
    zh: '经典青绿',
    ramp: ['#eaf3f1', '#b1d2cd', '#71ada6', '#34847e', '#085752'],
    series: ['#006d60', '#ad471c', '#674f92', '#3460b4', '#51627a'],
    dark: ['#72d7c7', '#ffa182', '#c5aaff', '#89b1ff', '#b1c0d5'],
  },
] as const;
export const defaultChartPalette = 'thermal';
const standard = chartPalettes.find((p) => p.id === defaultChartPalette)!;
export const paletteById = (id?: string) => chartPalettes.find((p) => p.id === id) ?? standard;
const tealSigned = ['#ad471c', '#fffaf5', '#006d60'];
export const signedRamp = (p: (typeof chartPalettes)[number]) => (p.id === 'teal' ? tealSigned : p.ramp);

// A magnitude such as mutual information has no neutral midpoint. Keep the
// same hue family when changing palettes, with darkest always highest.
const blue = ['#f1f6ff', '#c7defc', '#84b5f8', '#417fe6', '#1343b8'];
export function sequentialRamp(p: (typeof chartPalettes)[number]) {
  if (p.id === 'thermal') return blue;
  if (p.id === 'teal') return p.ramp;
  return p.ramp.slice(2);
}

export function setChartPalette(id: string) {
  const root = document.documentElement;
  const next = paletteById(id).id;
  if (root.dataset.chartPalette === next) return;
  root.dataset.chartPalette = next;
  window.dispatchEvent(new Event('hila:palette'));
}

// Generate the initial CSS on the server so SVG, legends and controls agree
// before hydration, including when the downloaded preview is opened offline.
const roles = ['primary', 'secondary', 'third', 'fourth', 'fifth'];
const variables = (values: readonly string[]) =>
  values.map((value, i) => '--chart-' + roles[i] + ':' + value).join(';');
export function paletteStyles(dev: boolean) {
  const options = dev ? chartPalettes : [standard];
  return options
    .map((p) => {
      const selector = p.id === defaultChartPalette ? ':root' : `:root[data-chart-palette="${p.id}"]`;
      // Only the sentence explorer defaults to Classic teal. Explicit tuner
      // previews still apply across the entire article.
      const sentence = p === standard ? paletteById('teal') : p;
      return `${selector} {
      ${variables(p.series)};
      --chart-scale:linear-gradient(to right,${p.ramp.join(',')});
      --chart-sequential:linear-gradient(to right,${sequentialRamp(p).join(',')});
      --chart-signed:linear-gradient(to right,${signedRamp(p).join(',')});
    }
    ${selector}[data-theme="dark"] { ${variables(p.dark)} }
    ${selector} .sentence-explorer { ${variables(sentence.series)} }
    ${selector}[data-theme="dark"] .sentence-explorer { ${variables(sentence.dark)} }`;
    })
    .join('');
}
