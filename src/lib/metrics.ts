export const mean = (data: number[]) => data.reduce((s, v) => s + v, 0) / data.length;
export function sd(data: number[]) {
  const m = mean(data);
  return Math.sqrt(data.reduce((s, v) => s + (v - m) ** 2, 0) / (data.length - 1));
}
export const sem = (data: number[]) => sd(data) / Math.sqrt(data.length);
export function signed(n: number, precision = 2) {
  return (n > 0 ? '+' : '') + n.toFixed(precision).replace('-', '−');
}
export function prob(n: number | null) {
  return n == null
    ? '—'
    : n < 0.0001
      ? n.toExponential(2).replace('e-', 'e−')
      : Number(n.toPrecision(3)).toString();
}
export const ids = (n: number) => Array.from({ length: n }, (_, i) => i);
export const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));
export const fingers = ['No press', 'Thumb', 'Index', 'Middle', 'Ring', 'Little'];
export const ordinal = ['No press', 'First', 'Second', 'Third', 'Fourth', 'Fifth'];
export const heads = ['Finger', 'Sequence', 'Position'];
export const arms = ['Target only', 'Shared', 'Split'];
export const ink = ['#6b7588', '#b14a1e', '#2049d8'];
export const headInk = ['#224bdc', '#b94510', '#00795c'];
export const person = (i: number) => 'P' + String(i + 1).padStart(2, '0');
export const run = (i: number) => 'Seed ' + Math.floor(i / 5) + ' · Fold ' + ((i % 5) + 1);
export function closest(values: number[], x: number) {
  return values.reduce((idx, y, i) => (Math.abs(y - x) < Math.abs(values[idx] - x) ? i : idx), 0);
}
export function quantile(d: number[], q: number) {
  const v = [...d].sort((a, b) => a - b);
  const j = (v.length - 1) * q;
  return v[Math.floor(j)] + (v[Math.ceil(j)] - v[Math.floor(j)]) * (j % 1);
}

// Interpolate in sRGB, then select a text colour from the actual background.
// Heat maps include mid-tones where white text on blue can be hard to read.
export function heatCell(amount: number) {
  const t = clamp(amount, 0, 1);
  const channels = [239, 243, 253].map((a, i) => Math.round(a + ([6, 41, 160][i] - a) * t));
  const light = channels
    .map((v) => v / 255)
    .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  const luminance = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2];
  return { background: 'rgb(' + channels.join(',') + ')', color: luminance > 0.179 ? '#000' : '#fff' };
}
