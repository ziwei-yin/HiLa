import type { CSSProperties } from 'react';
import { useTranslation } from '../lib/language';
import { mean, sd, ids, clamp } from '../lib/metrics';
import { Significance, Term } from './ChartHelp';
import { trackRow, useWidth } from './UI';

type Props = {
  names: string[];
  rows: number[][];
  active: number;
  point?: number;
  set: (row: number) => void;
  descriptions?: string[];
  valueStyle?: (value: number) => CSSProperties;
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

// A missing point selector requests only the mean and sample SD.
export function Interval({ center, lower, upper }: { center: number; lower: number; upper: number }) {
  return (
    <g className="mean-interval" stroke="currentColor">
      <path d={`M${lower} 0H${upper}M${lower} -4v8M${upper} -4v8`} strokeWidth="1.6" />
      <path d={`M${center} -6l5 6-5 6-5-6z`} fill="currentColor" />
    </g>
  );
}

// The same horizontal scale is used on every row. Vertical jitter only avoids overlap.
// Hover compares decoder rows. Only the participant wheel changes the outlined dot.
export function Distribution({
  names,
  rows,
  active,
  point,
  set,
  descriptions,
  valueStyle,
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
  const { tr } = useTranslation();
  const [ref, w, plotSize] = useWidth();
  const every = Math.max(1, Math.ceil((ticks.length - 1) / Math.max(1, Math.floor((w - 28) / 36))));
  const a = low ?? ticks[0],
    b = high ?? ticks[ticks.length - 1];
  const x = (n: number) => ((n - a) / (b - a)) * (w - 28) + 14;
  const rowHeight = point === undefined ? 32 : 40;
  const dots = (values: number[]) => {
    const used: { x: number; y: number }[] = [];
    const lanes = [0, 6, -6, 12, -12, 15, -15];
    return values.map((val, i) => {
      const u = x(val);
      const v =
        lanes.find((d) => used.every((p) => Math.hypot(p.x - u, p.y - d) > 5.8)) ?? (i % 2 ? 14 : -14);
      used.push({ x: u, y: v });
      return [u, v + rowHeight / 2];
    });
  };
  return (
    <div data-plot="intervals" className={'dist row-track' + (q ? ' has-q' : '')}>
      <div className="dist-compact-title">{tr(unit)}</div>
      <div className="dist-head dist-grid">
        <span>{tr('Condition')}</span>
        <span>{tr(unit)}</span>
        <span>
          <Term name="SD">{tr('Mean ± SD')}</Term>
        </span>
        {q && (
          <span>
            <Term name="Significance" />
          </span>
        )}
      </div>
      {rows.map((row, i) => {
        const m = summary?.[i] ?? mean(row),
          s = spread?.[i] ?? sd(row);
        const coords = point === undefined ? [] : dots(row);
        return (
          <button
            key={names[i]}
            className="dist-grid dist-row"
            style={{ '--row': i } as CSSProperties}
            aria-pressed={active === i}
            aria-description={descriptions?.[i]}
            onPointerEnter={(e) => {
              trackRow(e);
              if (point !== undefined && e.pointerType === 'mouse') set(i);
            }}
            onClick={() => set(i)}
          >
            <span className="row-title">
              {tr(names[i])}
              {secondary && <small>{tr(secondary[i])}</small>}
            </span>
            <svg {...plotSize(rowHeight)} aria-hidden>
              {ticks.map((t) => (
                <line
                  key={t}
                  x1={x(t)}
                  x2={x(t)}
                  y2={rowHeight}
                  stroke={t === 0 ? '#97a59f' : 'var(--faint)'}
                />
              ))}
              <g className="plot-interval">
                {coords.map(([u, v], j) => (
                  <circle
                    key={j}
                    cx={u}
                    cy={v}
                    r={row.length > 15 ? 2.75 : 3.2}
                    fill={active === i ? 'var(--chart-primary)' : 'var(--chart-fifth)'}
                    fillOpacity=".65"
                  />
                ))}
                <g transform={`translate(0 ${rowHeight / 2})`}>
                  <Interval center={x(m)} lower={x(clamp(m - s, a, b))} upper={x(clamp(m + s, a, b))} />
                </g>
                {point !== undefined && coords[point] && (
                  <circle
                    className="point-cursor"
                    cx={coords[point][0]}
                    cy={coords[point][1]}
                    r={4}
                    fill="#fff"
                    stroke="var(--chart-secondary)"
                    strokeWidth={1.9}
                  />
                )}
              </g>
            </svg>
            <span className="dist-value" style={valueStyle?.(m)}>
              {format(m)}{' '}
              <span>
                ± <span className="score-sd">{s.toFixed(2)}</span>
              </span>
            </span>
            {q && <Significance value={q[i]} embedded className="dist-q" />}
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
  const { tr } = useTranslation();
  return (
    <label className="index">
      {tr(label)}
      <select value={index} onChange={(e) => change(+e.target.value)}>
        {ids(count).map((i) => (
          <option key={i} value={i}>
            {tr(format(i))}
          </option>
        ))}
      </select>
    </label>
  );
}
