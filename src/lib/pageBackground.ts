// Developer previews share one selection per theme across the whole site.
export const backgrounds = {
  light: [
    { id: 'gray', en: 'Light gray', zh: '中性浅灰', hex: '#F5F5F5' },
    { id: 'cream', en: 'Cream', zh: '奶白', hex: '#FCF9F2' },
    { id: 'mist', en: 'Blue mist', zh: '雾蓝灰', hex: '#F1F4F9' },
    { id: 'white', en: 'White', zh: '纯白', hex: '#FFFFFF' },
  ],
  dark: [
    { id: 'graphite', en: 'Graphite', zh: '石墨灰', hex: '#19191C' },
    { id: 'charcoal', en: 'Warm gray', zh: '暖炭灰', hex: '#201D1A' },
    { id: 'navy', en: 'Midnight', zh: '午夜蓝', hex: '#101827' },
    { id: 'black', en: 'Ink black', zh: '墨黑', hex: '#0C0C0E' },
  ],
};
export const backgroundDefaults = { light: 'white', dark: 'original' };
export const modes = ['light', 'dark'] as const;

// White uses the published light theme. The panel also retains the old two-tone preview.
export function backgroundStyles() {
  return modes
    .map((mode) => {
      const theme = mode === 'dark' ? '[data-theme="dark"]' : ':not([data-theme="dark"])';
      return backgrounds[mode]
        .filter(({ id }) => id !== backgroundDefaults[mode])
        .map(({ id, hex }) => {
          const root = `:root${theme}[data-bg-${mode}="${id}"]`;
          return `${root} {
        --paper: ${hex};
        --surface: ${hex};
        --preview-background: ${hex};
      }
      ${root} :is(.publication-body, .sheet) {
        --wash: color-mix(in srgb, var(--ink) 4%, var(--surface));
      }`;
        })
        .join('');
    })
    .join('');
}
