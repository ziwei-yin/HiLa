import { useMemo, useSyncExternalStore } from 'react';
import { paletteById, sequentialRamp, signedRamp } from './chartPalette';
import { clamp } from './metrics';

function subscribe(notify: () => void) {
  window.addEventListener('hila:palette', notify);
  return () => window.removeEventListener('hila:palette', notify);
}
const current = () => paletteById(document.documentElement.dataset.chartPalette);

// Space the stops exactly as in the CSS legends. Cache RGB for raster fields,
// and choose the more legible of white and black for text on each cell.
function scale(stops: readonly string[]) {
  const rgb = stops.map((hex) => [1, 3, 5].map((n) => parseInt(hex.slice(n, n + 2), 16)));
  const bins = Array.from({ length: 257 }, (_, i) => {
    const x = (i * (rgb.length - 1)) / 256;
    const k = Math.min(Math.floor(x), rgb.length - 2);
    const channels = rgb[k].map((a, j) => Math.round(a + (rgb[k + 1][j] - a) * (x - k)));
    const [r, g, b] = channels.map((n) => {
      const v = n / 255;
      return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    });
    const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const style = {
      background: 'rgb(' + channels.join(',') + ')',
      color: luminance > 0.179 ? '#000' : '#fff',
    };
    return { style, channels };
  });
  return (t: number) => bins[Math.round(clamp(t, 0, 1) * 256)];
}
export function useChartColors(mode: 'default' | 'signed' | 'sequential' = 'default') {
  const palette = useSyncExternalStore(subscribe, current, () => paletteById());
  return useMemo(() => {
    if (mode === 'signed') return scale(signedRamp(palette));
    if (mode === 'sequential') return scale(sequentialRamp(palette));
    return scale(palette.ramp);
  }, [mode, palette]);
}
