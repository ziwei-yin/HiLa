export type Strip = [number[], number[], string[]];
export type Layer = { strips: Strip[]; density: number; width: number; height: number };
export const drift = [-0.25, -0.07, 0.08];
export const drop = 0.14;
export function paint(canvas: HTMLCanvasElement | OffscreenCanvas, { strips, density }: Layer) {
  const ctx = canvas.getContext('2d')!;
  ctx.scale(density, density);
  ctx.translate(0, 900 * drop);
  let seed = 7687;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (const [a, b, palette] of strips) {
    const colors = palette.map((s) =>
      s
        .slice(1)
        .match(/../g)!
        .map((v) => parseInt(v, 16)),
    );
    const count = 1150;
    for (let i = 0; i < count; i++) {
      const flyaway = i > count * 0.87;
      const u = flyaway ? random() * 1.45 - 0.225 : random();
      const phase = 2 * Math.PI * random();
      const warp = (flyaway ? 46 : 22) * Math.sin(phase);
      const p = a.map(
        (v, j) => v + (b[j] - v) * u + warp * Math.sin(j * 1.25 + phase) + (random() - 0.5) * 12,
      );
      // Match the tangent on either side of each join.
      for (const j of [6, 12]) {
        const r =
          Math.hypot(p[j + 2] - p[j], p[j + 3] - p[j + 1]) / Math.hypot(p[j] - p[j - 2], p[j + 1] - p[j - 1]);
        p[j + 2] = p[j] + r * (p[j] - p[j - 2]);
        p[j + 3] = p[j + 1] + r * (p[j + 1] - p[j - 1]);
      }
      const f = Math.min(0.9999, Math.max(0, u)) * (colors.length - 1);
      const k = Math.floor(f);
      const gleam = random() ** 6;
      const color = colors[k].map((v, j) => v + (colors[k + 1][j] - v) * (f - k));
      const shade = (light: number, gain: number) =>
        'rgb(' + color.map((x) => Math.round(x * gain + light)).join(',') + ')';
      const grad = ctx.createLinearGradient(0, 0, 0, 900);
      const power = 0.73 + random() * 0.43;
      grad.addColorStop(0, shade(gleam * 75, power));
      grad.addColorStop(0.21 + u * 0.09, shade(gleam * 160, power * 1.16));
      grad.addColorStop(0.4 + u * 0.1, shade(gleam * 27, power * 0.54));
      grad.addColorStop(0.64 + u * 0.16, shade(gleam * 150, power * 1.18));
      grad.addColorStop(1, shade(gleam * 24, power * 0.62));
      ctx.globalAlpha = flyaway ? 0.14 + random() * 0.4 : 0.4 + random() * 0.6;
      ctx.strokeStyle = grad;
      ctx.lineWidth = flyaway ? 0.6 : 0.3 + random() ** 3 * 2.9;
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      for (let j = 2; j < p.length; j += 6)
        ctx.bezierCurveTo(p[j], p[j + 1], p[j + 2], p[j + 3], p[j + 4], p[j + 5]);
      ctx.stroke();
    }
  }
}
