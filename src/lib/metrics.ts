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
export const ink = ['var(--chart-fifth)', 'var(--chart-secondary)', 'var(--chart-primary)'];
export const headInk = ['var(--chart-primary)', 'var(--chart-secondary)', 'var(--chart-third)'];
export const series = [...headInk, 'var(--chart-fourth)', 'var(--chart-fifth)'];
export const indexLabel = (i: number) => String(i + 1).padStart(2, '0');
// Keep the original participant IDs in data tables and CSV exports.
export const person = (i: number) => 'P' + indexLabel(i);
export function closest(values: number[], x: number) {
  return values.reduce((idx, y, i) => (Math.abs(y - x) < Math.abs(values[idx] - x) ? i : idx), 0);
}
export function quantile(d: number[], q: number) {
  const v = [...d].sort((a, b) => a - b);
  const j = (v.length - 1) * q;
  return v[Math.floor(j)] + (v[Math.ceil(j)] - v[Math.floor(j)]) * (j % 1);
}
