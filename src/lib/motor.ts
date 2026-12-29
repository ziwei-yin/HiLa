import profile from '../art/profile.json';
import hand from '../art/hand.json';
import tapHelmet from '../art/helmet.json';
import recordings from '../data/meg.json';

import MotorWorker from './motor.worker?worker&inline';
import { renderer, traceFrame, type Assets, type Frame } from './renderMotor';
export { traceFrame };

export function motorScene(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d')!;
  const assets: Assets = {
    profile,
    hand,
    recordings,
    tapHelmet,
    trials: [],
  };
  let worker: Worker | undefined;
  let paint: ReturnType<typeof renderer> | undefined;
  let last: Frame | undefined;
  let busy = false;

  // Label on the page canvas so the web font also works in a standalone file.
  function label() {
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.font = '500 19px Plex, monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#204f4b';
    ctx.fillText('500 ms', 530, traceFrame.top - 13);
  }
  // Keep just the latest frame while painting. Queuing every animation tick
  // would leave the hand several taps behind the active label on slow devices.
  let sent: Frame | undefined;
  function render(frame: Frame) {
    last = frame;
    if (worker) {
      if (!busy) {
        busy = true;
        sent = frame;
        worker.postMessage(frame);
      }
    } else {
      paint ??= renderer(canvas, assets);
      paint(frame);
      label();
    }
  }
  function fallback() {
    worker?.terminate();
    worker = undefined;
    if (last) render(last);
  }
  if (
    typeof OffscreenCanvas !== 'undefined' &&
    typeof Worker !== 'undefined' &&
    matchMedia('(pointer: coarse), (max-width: 900px)').matches
  ) {
    try {
      worker = new MotorWorker();
      worker.onerror = fallback;
      worker.onmessage = ({ data }: MessageEvent<ImageBitmap>) => {
        busy = false;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(data, 0, 0);
        data.close();
        label();
        if (last && sent !== last) render(last);
      };
      worker.postMessage(assets);
    } catch {
      fallback();
    }
  }
  let yaw = 0,
    pitch = 0;
  function draw(seq: number, frame: number, finger: number, bend: number, trial = 0) {
    render([seq, frame, finger, bend, trial, yaw, pitch]);
  }
  return {
    dispose() {
      worker?.terminate();
    },
    draw,
    drawKey(trial: number, step: number, trials: Assets['trials']) {
      // Send the typing channels to the painter only once, on the first typed key.
      if (!assets.trials.length) {
        assets.trials = trials.map(({ helmet, traceSites, traces, strength }) => ({
          helmet,
          traceSites,
          traces,
          strength,
        }));
        paint = undefined;
        worker?.postMessage(assets);
      }
      draw(0, step, 0, 0, trial);
    },
    look(x: number, y: number) {
      if (yaw === x * 0.135 && pitch === y * 0.09) return;
      yaw = x * 0.135;
      pitch = y * 0.09;
      if (last) draw(last[0], last[1], last[2], last[3], last[4]);
    },
  };
}

// Smoothly follow the pointer even while a press is paused. The 500 ms window
// and the hand stay fixed while the sensor endpoints follow the head.
export function followHead(canvas: HTMLCanvasElement, scene: ReturnType<typeof motorScene>) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  let x = 0,
    y = 0,
    tx = 0,
    ty = 0,
    request = 0,
    previous = 0;
  function update(now: number) {
    const ease = 1 - Math.exp(-Math.min(50, now - previous) / 115);
    previous = now;
    x += (tx - x) * ease;
    y += (ty - y) * ease;
    if (Math.abs(x - tx) + Math.abs(y - ty) < 0.006) {
      x = tx;
      y = ty;
      request = 0;
    } else request = requestAnimationFrame(update);
    scene.look(x, y);
  }
  function aim(u = 0, v = 0) {
    tx = u;
    ty = v;
    if (!request) request = requestAnimationFrame(update);
  }
  function move(e: PointerEvent) {
    if (reduce.matches || e.pointerType !== 'mouse') return;
    const bounds = canvas.getBoundingClientRect();
    const u = (((e.clientX - bounds.left) / bounds.width) * 740 - 196) / 180;
    const v = (((e.clientY - bounds.top) / bounds.height) * 960 - 180) / 180;
    const strength = 1 / Math.max(1, Math.hypot(u, v));
    aim(u * strength, v * strength);
  }
  function reset() {
    aim();
  }
  const area = canvas.closest('section')!;
  area.addEventListener('pointermove', move);
  area.addEventListener('pointerleave', reset);
  reduce.addEventListener('change', reset);
  return () => {
    cancelAnimationFrame(request);
    area.removeEventListener('pointermove', move);
    area.removeEventListener('pointerleave', reset);
    reduce.removeEventListener('change', reset);
    scene.look(0, 0);
  };
}
