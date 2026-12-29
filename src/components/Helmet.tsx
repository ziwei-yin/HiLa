import type { SVGProps } from 'react';

export function channelSlider(
  index: number,
  count: number,
  locate: (index: number) => void,
): SVGProps<SVGSVGElement> {
  return {
    role: 'slider',
    tabIndex: 0,
    'aria-valuemin': 1,
    'aria-valuemax': count,
    'aria-valuenow': index + 1,
    onKeyDown(e) {
      const last = count - 1;
      const targets: Record<string, number> = {
        ArrowLeft: index - 1,
        ArrowDown: index - 1,
        ArrowRight: index + 1,
        ArrowUp: index + 1,
        PageDown: index - 10,
        PageUp: index + 10,
        Home: 0,
        End: last,
      };
      if (!Object.hasOwn(targets, e.key)) return;
      e.preventDefault();
      locate(Math.max(0, Math.min(last, targets[e.key])));
    },
  };
}

export function Head() {
  return (
    <g fill="none" stroke="var(--soft, #495466)" strokeWidth="1.15" strokeLinejoin="round">
      <circle r="101.8" />
      <path d="M-13-101 0-114 13-101 M-100-16 C-112-28-114 17-100 18 M100-16 C112-28 114 17 100 18" />
    </g>
  );
}

export function nearest(el: SVGSVGElement, cx: number, cy: number, points: number[][], radius: number) {
  const m = el.getScreenCTM();
  if (!m) return -1;
  const pos = new DOMPoint(cx, cy).matrixTransform(m.inverse());
  let best = radius,
    index = -1;
  points.forEach(([x, y], i) => {
    const d = Math.hypot(x - pos.x / 100, y - pos.y / 100);
    if (d < best) {
      index = i;
      best = d;
    }
  });
  return index;
}
