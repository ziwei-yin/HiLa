import { useChartColors } from '../lib/useChartColors';
import { Term, labelProps } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { type KeyboardEvent, useLayoutEffect, useRef, useState } from 'react';
import layers from '../data/layers.json';
import orders from '../data/press.json';
import { clamp, fingers, heads, ids, signed, series as shades } from '../lib/metrics';
import { DataSheet, Grid, Range, pointerX, useWidth } from './UI';

const samples = ids(50);
const times = ids(25);
type Focus = { seq: number; pos: number; pick: (i: number) => void };
export function LayerTrace({ seq, pos, pick, filtered = false }: Focus & { filtered?: boolean }) {
  const { tr, zh } = useTranslation();
  const [ref, w, plotSize] = useWidth(440);
  const [idx, move] = useState(24),
    [filter, tune] = useState(4);
  const group = orders[seq];
  const frame = layers.orders[seq];
  const active = filtered ? filter : pos;
  const rows = filtered ? frame.activity[pos].slice(1) : frame.activity.map((x) => x[0]);
  const labels = filtered ? layers.kernels.map((k) => 'k = ' + k) : group.order.map((f) => fingers[f]);
  const ticks = filtered ? [0.15, 0.2, 0.25, 0.3, 0.35] : [0.015, 0.018, 0.021, 0.024, 0.027];
  const left = 45,
    right = w - 8,
    bottom = w > 410 ? 180 : 153;
  const y = (v: number) => bottom - ((v - ticks[0]) / (filtered ? 0.22 : 0.012)) * (bottom - 8);
  const x = (n: number) => left + ((right - left) * n) / 49;
  const title = filtered ? 'Filter outputs' : 'Mixed channels';
  const point = (v: number) => v.toFixed(6);
  return (
    <div className="plot activation" ref={ref}>
      <div className="pair">
        <b>
          {tr(title)} <Term name="RMS">{tr('(RMS)')}</Term>
        </b>
        <DataSheet
          title={tr(title) + ' ' + tr('(RMS)')}
          headers={['Time (ms)', ...labels]}
          rows={samples.map((i) => [i * 10, ...rows.map((r) => point(r[i]))])}
          source="Tapping checkpoint. Press-aligned aggregates"
        >
          {filtered
            ? tr('Root mean square (RMS) across 288 filter outputs for each kernel.')
            : tr(
                'Root mean square (RMS) across 96 mixed channels for each of the five successive presses.',
              )}{' '}
          {tr(
            'Time is relative to the start of each window. We averaged trials within each participant, then averaged across participants.',
          )}
        </DataSheet>
      </div>
      <svg
        {...plotSize(bottom + 29)}
        aria-label={zh ? `对齐窗口内 50 个采样点的${tr(title)}` : `${title} for each of 50 samples within the aligned window.`}
        className="scrub"
        data-plot="trace"
        role="img"
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse' || e.buttons) move(Math.round(pointerX(e, left, right) * 49));
        }}
        onPointerDown={(e) => move(Math.round(pointerX(e, left, right) * 49))}
      >
        <Grid x={left} y={y} w={right} h={bottom} show={(v) => v.toFixed(filtered ? 2 : 3)} ticks={ticks} />
        {(w < 390 ? [0, 10, 20, 30, 49] : [0, 10, 20, 30, 40, 49]).map((i) => (
          <text x={x(i)} y={bottom + 20} key={i} textAnchor={!i ? 'start' : i === 49 ? 'end' : 'middle'}>
            {i * 10}
            {i === 49 ? ' ms' : ''}
          </text>
        ))}
        <g className="plot-traces">
          {ids(5)
            .sort((a, b) => Number(a === active) - Number(b === active))
            .map((i) => (
              <polyline
                key={i}
                stroke={shades[i]}
                strokeOpacity={i === active ? 1 : 0.38}
                strokeWidth={i === active ? 2.8 : 1.5}
                points={rows[i].map((v, t) => x(t) + ',' + y(v)).join(' ')}
                strokeLinejoin="round"
                fill="none"
              />
            ))}
          <g className="trace-cursor" transform={`translate(${x(idx)} 0)`}>
            <line y1={8} y2={bottom} stroke="var(--soft, #4c5c75)" strokeDasharray="3 3" />
            {rows.map((v, i) => (
              <circle
                key={i}
                cy={y(v[idx])}
                r={i === active ? 5 : 3}
                fill={shades[i]}
                stroke="white"
                strokeWidth={1.3}
              />
            ))}
          </g>
        </g>
      </svg>
      <div
        className="layer-keys"
        role="group"
        aria-label={filtered ? tr('Temporal kernels') : tr('Aligned presses')}
      >
        {labels.map((label, i) => (
          <button
            key={label}
            aria-pressed={i === active}
            style={{ color: shades[i] }}
            onClick={() => (filtered ? tune(i) : pick(group.order[i]))}
          >
            <strong>{tr(label)}</strong>
            <small>{rows[i][idx].toFixed(filtered ? 3 : 4)}</small>
          </button>
        ))}
      </div>
      <div className="layer-time">
        <Range
          label={tr(title) + (zh ? '采样点' : ' sample')}
          n={50}
          value={idx}
          change={move}
          text={idx * 10 + ' ms'}
        />
        <span>{idx * 10} ms</span>
      </div>
    </div>
  );
}
export function Pooling({ seq, pos }: Omit<Focus, 'pick'>) {
  const { tr } = useTranslation();
  const scores = layers.orders[seq].pool[pos];
  const all = scores.flat(2);
  return (
    <details className="pooling">
      <summary>{tr('Pooling weights by token')}</summary>
      <p>
        {tr(
          'At each time step, each of the two pooling heads assigns weights to 15 tokens. For the selected tap, the mean weights range from',
        )}{' '}
        {(Math.min(...all) * 100).toFixed(4)}
        {tr('% to')} {(Math.max(...all) * 100).toFixed(4)}
        {tr('%, close to the uniform value of 6.6667%.')}
      </p>
      <DataSheet
        title="Pooling weights (%)"
        headers={['Head', 'Token', ...times.map((n) => tr('Step') + ' ' + (n + 1))]}
        rows={scores.flatMap((x, k) =>
          x.map((vals, j) => [k + 1, j + 1, ...vals.map((v) => (v * 100).toFixed(4))]),
        )}
        source="Tapping checkpoint. Softmax over tokens"
      >
        {tr(
          'At each of the 25 time steps, two pooling heads compute weighted averages of 15 token vectors. The table shows group means for the selected order and tap.',
        )}
      </DataSheet>
    </details>
  );
}

const segments = ['Sequence', 'Position', 'Finger'];
const sizes = [29, 19, 48];
const segment = (n: number) => (n < 29 ? 0 : n < 48 ? 1 : 2);
const offset = [0, 29, 48];
const midpoint = (i: number) => offset[i] + Math.floor(sizes[i] / 2);
// The checkpoint stores sequence, position, finger, unlike the score tabs.
export const branchFeature = (metric: number) => midpoint(segments.indexOf(heads[metric]));
export const featureMetric = (index: number) => heads.indexOf(segments[segment(index)]);

export function Latent({ seq, pos, index, pick }: Focus & { index: number }) {
  const { tr, zh } = useTranslation();
  const color = useChartColors('signed');
  const [step, jump] = useState(12);
  const [inspecting, inspect] = useState(false);
  const grid = useRef<HTMLCanvasElement>(null);
  const frame = layers.orders[seq].mu[pos];
  const segmentId = segment(index);
  const group = orders[seq];
  const finger = group.order[pos];
  const p = group.aligned[pos][5];
  const positionProbability = p[1][pos + 1].toFixed(2) + '%';
  const fingerProbability = p[0][finger].toFixed(2) + '%';
  const fingerName = tr(fingers[finger]).toLowerCase();
  useLayoutEffect(() => {
    const ctx = grid.current!.getContext('2d')!;
    frame.forEach((v, j) =>
      v.forEach((z, t) => {
        ctx.fillStyle = color((z + 0.2) / 0.4).style.background;
        ctx.fillRect(j * 12, t * 16, 12, 16);
      }),
    );
  }, [frame, color]);
  const columns = frame.length;
  const rows = times.length;
  const x = (i: number) => ((i + 0.5) / columns) * 100 + '%';
  const y = (i: number) => ((i + 0.5) / rows) * 100 + '%';
  const featureLabel = tr('Feature') + ' ' + (index + 1);
  const stepLabel = tr('Step') + ' ' + (step + 1);
  const value = signed(frame[index][step], 5);
  function selectCell(column: number, row: number) {
    const next = clamp(column, 0, columns - 1);
    if (next !== index) pick(next);
    jump(clamp(row, 0, rows - 1));
    inspect(true);
  }
  function handle(cx: number, cy: number) {
    const r = grid.current!.getBoundingClientRect();
    selectCell(Math.floor(((cx - r.left) / r.width) * columns), Math.floor(((cy - r.top) / r.height) * rows));
  }
  function navigate(e: KeyboardEvent<HTMLCanvasElement>) {
    const edge = e.ctrlKey || e.metaKey;
    const target: Record<string, number[]> = {
      ArrowLeft: [index - 1, step],
      ArrowRight: [index + 1, step],
      ArrowUp: [index, step - 1],
      ArrowDown: [index, step + 1],
      Home: [0, edge ? 0 : step],
      End: [columns - 1, edge ? rows - 1 : step],
    };
    if (e.key === 'Escape') {
      inspect(false);
    } else if (target[e.key]) {
      e.preventDefault();
      selectCell(target[e.key][0], target[e.key][1]);
    }
  }
  return (
    <div className="latent">
      <div className="pair">
        <b>
          <Term name="Posterior means (μ)" />
        </b>
        <DataSheet
          title="Latent means"
          headers={['Feature', 'Branch', ...times.map((t) => tr('Step') + ' ' + (t + 1))]}
          rows={frame.map((r, i) => [i + 1, segments[segment(i)], ...r.map((v) => signed(v, 6))])}
          source="Tapping checkpoint. Variational latent means"
        >
          {tr(
            'Rows follow the 96 latent dimensions in model order. Columns correspond to the 25 time steps after pooling.',
          )}
        </DataSheet>
      </div>
      <div className="latent-chart">
        <span className="latent-label">{tr('Step')}</span>
        <div className="latent-groups" role="group" aria-label={tr('Latent branch')}>
          {segments.map((name, i) => (
            <button
              key={name}
              style={{ width: (sizes[i] / columns) * 100 + '%' }}
              aria-pressed={segmentId === i}
              {...labelProps(name, zh)}
              onClick={() => pick(midpoint(i))}
            >
              {tr(name)}
              <span>{sizes[i]}</span>
            </button>
          ))}
        </div>
        <div className="latent-steps" aria-hidden="true">
          {[1, 5, 10, 15, 20, 25].map((n) => (
            <span key={n} style={{ top: y(n - 1) }}>
              {n}
            </span>
          ))}
        </div>
        <div
          className="latent-map"
          data-plot="matrix"
          role="grid"
          aria-rowcount={rows}
          aria-colcount={columns}
          aria-label={tr(
            'Twenty-five time steps from top to bottom and 96 latent features from left to right.',
          )}
        >
          <div role="row" aria-rowindex={step + 1}>
            <canvas
              className="scrub"
              role="gridcell"
              aria-colindex={index + 1}
              aria-label={[tr(segments[segmentId]), featureLabel, stepLabel, 'μ ' + value].join(zh ? '，' : ', ')}
              tabIndex={0}
              width="1152"
              height="400"
              ref={grid}
              onPointerMove={(e) => {
                if (e.pointerType === 'mouse' || e.buttons) handle(e.clientX, e.clientY);
              }}
              onPointerLeave={(e) => {
                if (e.pointerType === 'mouse') inspect(false);
              }}
              onClick={(e) => handle(e.clientX, e.clientY)}
              onFocus={() => inspect(true)}
              onBlur={() => inspect(false)}
              onKeyDown={navigate}
            />
          </div>
          {offset.slice(1).map((n) => (
            <i key={n} style={{ left: (100 * n) / columns + '%' }} />
          ))}
          <i className="crosshair" style={{ left: x(index), top: y(step) }} />
          {inspecting && (
            <div
              className="latent-tooltip"
              role="tooltip"
              style={{ left: `clamp(109px, ${x(index)}, 100% - 109px)`, top: y(step) }}
              data-above={step >= rows / 2}
            >
              <span>{featureLabel}</span>
              <span>{stepLabel}</span>
              <b>μ {value}</b>
            </div>
          )}
        </div>
        <span className="latent-label">{tr('Feature')}</span>
        <div className="latent-features" aria-hidden="true">
          {[1, 16, 32, 48, 64, 80, 96].map((n) => (
            <span key={n} style={{ left: x(n - 1) }}>
              {n}
            </span>
          ))}
        </div>
      </div>
      <div className="map-scale">
        <span>−0.2</span>
        <div style={{ background: 'var(--chart-signed)' }} />
        <span>+0.2</span>
      </div>
      <p className="figure-note">
        {[
          zh
            ? '演示模型的序列类别与完整实验不同，因此不展示序列分支的预测概率。'
            : 'Sequence probabilities are omitted because the demonstration model uses a different set of sequence classes.',
          zh
            ? `位置分支对“第 ${pos + 1} 次敲击”的平均预测概率为 ${positionProbability}。`
            : `The position branch assigned a mean probability of ${positionProbability} to position ${pos + 1}.`,
          zh
            ? `手指分支对“${fingerName}”的平均预测概率为 ${fingerProbability}。`
            : `The finger branch assigned a mean probability of ${fingerProbability} to the ${fingerName}${finger === 1 ? '' : ' finger'}.`,
        ].map((note, i) => (
          <span key={i} aria-hidden={i !== segmentId}>
            {note}
          </span>
        ))}
      </p>
    </div>
  );
}
