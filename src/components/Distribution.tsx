import { mean, sd, ids, clamp, prob } from '../lib/metrics';
import { useWidth } from './UI';
type Props = {
  names: string[];
  rows: number[][];
  active: number;
  point: number;
  set: (row: number, index: number) => void;
  ticks: number[];
  unit: string;
  q?: (number | null)[];
  format?: (v: number) => string;
  summary?: number[];
  spread?: number[];
  secondary?: string[];
  low?: number;
  high?: number;
};

// The same horizontal scale is used on every row. Vertical jitter only avoids overlap.
// Hit testing uses the actual drawn coordinates so overlapping dots remain selectable.
export function Distribution({
  names,
  rows,
  active,
  point,
  set,
  ticks,
  unit,
  q,
  format = (n) => n.toFixed(2),
  summary,
  spread,
  secondary,
  low,
  high,
}: Props) {
  const [ref, w, plotSize] = useWidth();
  const every = Math.max(1, Math.ceil((ticks.length - 1) / Math.max(1, Math.floor((w - 28) / 36))));
  const a = low ?? ticks[0],
    b = high ?? ticks[ticks.length - 1];
  const x = (n: number) => ((n - a) / (b - a)) * (w - 28) + 14;
  const dots = (values: number[]) => {
    const used: { x: number; y: number }[] = [];
    const lanes = [0, 7, -7, 14, -14, 19, -19];
    return values.map((val, i) => {
      const u = x(val);
      const v =
        lanes.find((d) => used.every((p) => Math.hypot(p.x - u, p.y - d) > 6.9)) ?? (i % 2 ? 18 : -18);
      used.push({ x: u, y: v });
      return [u, v + 24];
    });
  };
  return (
    <div className={'dist' + (q ? ' has-q' : '')}>
      <div className="dist-compact-title">{unit}</div>
      <div className="dist-head dist-grid">
        <span>Condition</span>
        <span>{unit}</span>
        <span>{summary ? 'Reported ± SD' : 'Mean ± SD'}</span>
        {q && <span>q</span>}
      </div>
      {rows.map((row, i) => {
        const m = summary?.[i] ?? mean(row),
          s = spread?.[i] ?? sd(row);
        const coords = dots(row);
        return (
          <button
            key={names[i]}
            className="dist-grid dist-row"
            aria-pressed={active === i}
            onClick={() => set(i, point)}
          >
            <span className="row-title">
              {names[i]}
              {secondary && <small>{secondary[i]}</small>}
            </span>
            <svg
              {...plotSize(48)}
              aria-hidden
              onPointerMove={(e) => {
                if (e.pointerType !== 'mouse') return;
                const r = e.currentTarget.getBoundingClientRect();
                const d = coords.map(([u, v]) => Math.hypot(e.clientX - r.left - u, e.clientY - r.top - v));
                if (Math.min(...d) < 16) set(i, d.indexOf(Math.min(...d)));
              }}
              onClick={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                const d = coords.map(([u, v]) => Math.hypot(e.clientX - r.left - u, e.clientY - r.top - v));
                set(i, d.indexOf(Math.min(...d)));
                e.stopPropagation();
              }}
            >
              {ticks.map((t) => (
                <line key={t} x1={x(t)} x2={x(t)} y2="48" stroke={t === 0 ? '#99a8c4' : '#e1e6ee'} />
              ))}
              {coords.map(([u, v], j) => (
                <circle
                  key={j}
                  cx={u}
                  cy={v}
                  r={row.length > 15 ? 3.4 : 4.1}
                  fill={active === i ? '#5279ee' : '#8999b6'}
                  fillOpacity=".65"
                />
              ))}
              <path
                d={'M' + x(clamp(m - s, a, b)) + ' 24H' + x(clamp(m + s, a, b))}
                stroke="currentColor"
                strokeWidth="2.1"
              />
              <path d={'M' + x(m) + ' 17l6 7-6 7-6-7z'} fill="currentColor" />
              {coords[point] && (
                <circle
                  cx={coords[point][0]}
                  cy={coords[point][1]}
                  r={5}
                  fill="#fff"
                  stroke="var(--copper)"
                  strokeWidth={2.25}
                />
              )}
            </svg>
            <span className="dist-value">
              {format(m)} <span>± {s.toFixed(2)}</span>
            </span>
            {q && <span className="dist-q">{prob(q[i])}</span>}
          </button>
        );
      })}
      <div className="dist-grid">
        <div ref={ref} className="dist-axis">
          <svg {...plotSize(25)} aria-hidden>
            {ticks.map(
              (t, i) =>
                (i === ticks.length - 1 || (i % every === 0 && ticks.length - 1 - i >= every)) && (
                  <text key={i} x={x(t)} y="17" textAnchor="middle">
                    {t}
                  </text>
                ),
            )}
          </svg>
        </div>
      </div>
    </div>
  );
}
export function IndexControl({
  count,
  index,
  change,
  label,
  format,
}: {
  count: number;
  index: number;
  change: (i: number) => void;
  label: string;
  format: (n: number) => string;
}) {
  return (
    <label className="index">
      {label}
      <select value={index} onChange={(e) => change(+e.target.value)}>
        {ids(count).map((i) => (
          <option key={i} value={i}>
            {format(i)}
          </option>
        ))}
      </select>
    </label>
  );
}
