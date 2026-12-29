import type profile from '../art/profile.json';
import type hand from '../art/hand.json';
import type recordings from '../data/meg.json';
import type { typing } from '../data/classification.json';

export type Assets = {
  profile: typeof profile;
  hand: typeof hand;
  tapHelmet: number[][];
  recordings: typeof recordings;
  trials: Pick<(typeof typing)[number], 'helmet' | 'traceSites' | 'traces' | 'strength'>[];
};
export type Frame = [
  seq: number,
  frame: number,
  finger: number,
  bend: number,
  trial: number,
  yaw: number,
  pitch: number,
];

// The meshes store camera-space vertices (tenths of a pixel), normals (×100)
// and, for the hand, the projected displacement from flexing each digit.
const bytes = (raw: string) => Uint8Array.from(atob(raw), (c) => c.charCodeAt(0));
function surface(mesh: typeof profile, moving: boolean) {
  const v = new Int16Array(bytes(mesh.points).buffer);
  const f = new Uint16Array(bytes(mesh.faces).buffer);
  const stride = moving ? 12 : 6;
  let seed = 1931;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const dots: number[] = [];
  for (let i = 0; i < f.length; i += 3) {
    const a = f[i] * stride,
      b = f[i + 1] * stride,
      c = f[i + 2] * stride;
    const area =
      Math.abs((v[b] - v[a]) * (v[c + 1] - v[a + 1]) - (v[c] - v[a]) * (v[b + 1] - v[a + 1])) / 200;
    const count = Math.floor(area * 1.55 + rand());
    for (let j = 0; j < count; j++) {
      const u = Math.sqrt(rand()),
        w = rand() * u;
      const mix = (k: number) => v[a + k] * (1 - u) + v[b + k] * (u - w) + v[c + k] * w;
      const x = mix(0) / 10,
        y = mix(1) / 10,
        z = mix(5) / 100;
      if (z < 0) continue;
      const shadow = Math.max(0, (mix(3) * 0.52 + mix(4) * 0.72) / 100 + z * 0.15);
      const fade = moving ? (66 - mix(11)) / 54 : (361 - y) / 65;
      const alpha =
        Math.min(1, Math.max(0, fade)) * (0.26 + 0.82 * shadow + 0.64 * (1 - z) ** 3) * (0.3 + rand() * 0.9);
      if (alpha < 0.02) continue;
      dots.push(
        x,
        y,
        alpha,
        moving ? v[a + 9] : mix(2) / 10,
        moving ? mix(6) / 10 : 0,
        moving ? mix(7) / 10 : 0,
        moving ? mix(10) / 100 : 0,
      );
    }
  }
  return new Float32Array(dots);
}

function cloud(mesh: typeof profile, moving = false) {
  const points = surface(mesh, moving);
  const canvas =
    typeof document === 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
  const top = moving ? 280 : 0;
  canvas.width = moving ? 1440 : 740;
  canvas.height = moving ? 980 : 780;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(canvas.width, canvas.height);
  const pixels = img.data;
  const stride = canvas.width * 4;
  let previousX = NaN,
    previousY = NaN;
  return (horizontal: number, vertical: number) => {
    if (horizontal === previousX && vertical === previousY) return canvas;
    previousX = horizontal;
    previousY = vertical;
    pixels.fill(0);
    for (let i = 0; i < points.length; i += 7) {
      // The fourth component is the digit ID for the hand and depth for the head.
      const down = moving && points[i + 3] === horizontal ? vertical : 0;
      const depth = moving ? 0 : points[i + 3];
      const x = Math.round(2 * (points[i] + down * points[i + 4] + depth * horizontal));
      const y = Math.round(2 * (points[i + 1] - top + down * points[i + 5] + depth * vertical));
      if (y < 0 || y >= img.height) continue;
      const k = 4 * (x + y * img.width);
      const glow = down * points[i + 6];
      const power = points[i + 2];
      const r = 18 + 173 * glow;
      const g = 31 + 36 * glow;
      const b = (moving ? 53 : 66) - 45 * glow;
      for (let j = 0; j < 3; j++) {
        const offset = k + (j === 2 ? stride : j * 4);
        pixels[offset] = r;
        pixels[offset + 1] = g;
        pixels[offset + 2] = b;
        pixels[offset + 3] += power * (offset === k ? 340 : 182) + glow * 93;
      }
    }
    ctx.putImageData(img, 0, 0);
    return canvas;
  };
}

// Fixed across both experiments so the frame stays still during playback.
export const traceFrame = { top: 40, bottom: 312 };

export function renderer(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  { profile, hand, tapHelmet, recordings, trials }: Assets,
) {
  const ctx = canvas.getContext('2d')!;
  const head = cloud(profile);
  const pose = cloud(hand, true);
  const strength = recordings.map((r) => bytes(r.amplitude));
  const tapChannels = recordings[0].traces
    .map((_, i) => i)
    .sort((a, b) => tapHelmet[a * 24][1] - tapHelmet[b * 24][1]);
  const spectrum = ctx.createLinearGradient(345, 0, 716, 0);
  spectrum.addColorStop(0, '#36536700');
  spectrum.addColorStop(0.28, '#41596f9c');
  spectrum.addColorStop(0.5, '#14385a');
  spectrum.addColorStop(0.72, '#41596f9c');
  spectrum.addColorStop(1, '#36536700');
  function halo(x: number, y: number, r: number, color: string) {
    const light = ctx.createRadialGradient(x, y, 0, x, y, r);
    light.addColorStop(0, color);
    light.addColorStop(1, color.slice(0, 7) + '00');
    ctx.fillStyle = light;
    ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
  }
  const sensors = tapHelmet.map((point) => point.slice());
  const keyChannels = (trials[0]?.traceSites ?? [])
    .map((_, i) => i)
    .sort(
      (a, b) => trials[0].helmet[trials[0].traceSites[a]][1] - trials[0].helmet[trials[0].traceSites[b]][1],
    );
  return function draw([seq, frame, finger, bend, trial, yaw, pitch]: Frame) {
    const typing = trials[trial];
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, 740, 960);
    halo(205, 145, 210, '#446c7a0d');
    ctx.drawImage(head(yaw, pitch), 0, 0, 370, 390);
    // Each typing step is an event-aligned window from a different recording system.
    const typingTrial = finger === 0;
    const helmet = typingTrial ? typing.helmet : tapHelmet;
    const channels = typingTrial ? keyChannels : tapChannels;
    const sample = Math.round(frame * 4);
    const energy = strength[seq];
    for (let i = 0; i < helmet.length; i++) {
      const [u, v, z] = helmet[i];
      const x = (sensors[i][0] = u + z * yaw);
      const y = (sensors[i][1] = v + z * pitch);
      const j = frame + 6;
      const value = (k: number) => energy[k * 273 + i] / 255;
      const a = typingTrial
        ? typing.strength[frame][i] / 255
        : value(Math.floor(j)) * (1 - (j % 1)) + value(Math.ceil(j)) * (j % 1);
      ctx.globalAlpha = z < -30 ? 0.24 : Math.min(1, 0.48 + z * 0.003 + a);
      if (a > 0.23) halo(x, y, 7 + 12 * a, '#3a9c9540');
      ctx.beginPath();
      ctx.arc(x, y, 1.25 + 2.5 * a, 0, Math.PI * 2);
      ctx.fillStyle = a > 0.36 ? '#008274' : '#245870';
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    // Tapping uses individual channels. Typing uses twelve spatial averages.
    const traces = typingTrial ? typing.traces[frame] : recordings[seq].traces;
    const left = typingTrial ? 398 : 480;
    const width = 2 * (530 - left);
    const gain = typingTrial ? 13 : 28;
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = '#38586440';
    channels.forEach((channel, row) => {
      const [x, y] = sensors[typingTrial ? typing.traceSites[channel] : channel * 24];
      const target = 75 + row * 18;
      ctx.beginPath();
      ctx.moveTo(x, y);
      const end = typingTrial ? left : Math.max(344, 480 - 2 * sample);
      const level = target - gain * traces[channel][typingTrial ? 0 : Math.max(0, sample - 68)];
      ctx.bezierCurveTo(x + (end - x) * 0.68, y, end - 38, level, end, level);
      ctx.stroke();
    });
    // The bracket spans 500 ms in both experiments.
    ctx.fillStyle = '#147d720f';
    ctx.fillRect(left, traceFrame.top, width, traceFrame.bottom - traceFrame.top);
    ctx.strokeStyle = spectrum;
    channels.forEach((channel, row) => {
      const wave = traces[channel];
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      if (typingTrial) {
        wave.forEach((v, i) => ctx.lineTo(left + (i * width) / (wave.length - 1), 75 + row * 18 - v * gain));
      } else
        for (let j = -68; j <= 118; j++) {
          const y = wave[sample + j];
          if (y !== undefined) ctx.lineTo(480 + j * 2, 75 + row * 18 - y * 28);
        }
      ctx.stroke();
    });
    ctx.fillStyle = '#23695f';
    for (const y of [traceFrame.top, traceFrame.bottom]) ctx.fillRect(left, y - 1, width, 2);
    if (typingTrial) return;
    ctx.save();
    ctx.translate(60, 385);
    ctx.scale(0.76, 0.76);
    const [x, y, x1, y1] = hand.tips[finger - 1];
    const tx = x + (x1 - x) * bend,
      ty = y + (y1 - y) * bend;
    ctx.globalAlpha = bend;
    halo(tx, ty, 74, '#e46e2e35');
    ctx.strokeStyle = '#ba4b1e';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.ellipse(tx, ty + 10, 40, 14, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.drawImage(pose(finger, bend), 0, 280, 720, 490);
    ctx.restore();
  };
}
