export function Head() {
  return (
    <g fill="none" stroke="#495466" strokeWidth="1.15" strokeLinejoin="round">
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
