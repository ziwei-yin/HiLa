import { useLayoutEffect, useRef, useState } from 'react';
import layers from '../data/layers.json';
import orders from '../data/press.json';
import { clamp, fingers, ids, signed } from '../lib/metrics';
import { DataSheet, Grid, Range, pointerX, useWidth } from './UI';
import { IndexControl } from './Distribution';

const shades = ['#214fb9', '#8c4cb2', '#067462', '#b13f14', '#1b2848'];
const samples = ids(50);
const times = ids(25);
type Focus = { seq: number; pos: number; pick: (i: number) => void };
export function LayerTrace({ seq, pos, pick, filtered = false }: Focus & { filtered?: boolean }) {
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
        <b>{title} · RMS</b>
        <DataSheet
          title={title + ' · RMS'}
          headers={['Time (ms)', ...labels]}
          rows={samples.map((i) => [i * 10, ...rows.map((r) => point(r[i]))])}
          source="Tapping checkpoint · Press-aligned aggregates"
        >
          {filtered
            ? 'Root mean square (RMS) across 288 filter outputs for each kernel.'
            : 'Root mean square (RMS) across 96 mixed channels for each of the five successive presses.'}{' '}
          Each window begins at 0 ms. Values average trials within each participant, then participants.
        </DataSheet>
      </div>
      <svg
        {...plotSize(bottom + 29)}
        aria-label={title + ' for each of 50 samples within the aligned window.'}
        className="scrub"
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
        <line x1={x(idx)} x2={x(idx)} y1={8} y2={bottom} stroke="#4c5c75" strokeDasharray="3 3" />
        {rows.map((v, i) => (
          <circle
            key={i}
            cx={x(idx)}
            cy={y(v[idx])}
            r={i === active ? 5 : 3}
            fill={shades[i]}
            stroke="white"
            strokeWidth={1.3}
          />
        ))}
      </svg>
      <div
        className="layer-keys"
        role="group"
        aria-label={filtered ? 'Temporal kernels' : 'Aligned presses'}
      >
        {labels.map((label, i) => (
          <button
            key={label}
            aria-pressed={i === active}
            style={{ color: shades[i] }}
            onClick={() => (filtered ? tune(i) : pick(group.order[i]))}
          >
            <strong>{label}</strong>
            <small>{rows[i][idx].toFixed(filtered ? 3 : 4)}</small>
          </button>
        ))}
      </div>
      <div className="layer-time">
        <Range label={title + ' sample'} n={50} value={idx} change={move} text={idx * 10 + ' ms'} />
        <span>{idx * 10} ms</span>
      </div>
    </div>
  );
}
export function Pooling({ seq, pos }: Omit<Focus, 'pick'>) {
  const scores = layers.orders[seq].pool[pos];
  const all = scores.flat(2);
  return (
    <details className="pooling">
      <summary>How much weight does each token receive?</summary>
      <p>
        The two pooling heads assign each of the 15 tokens a weight at each step. For this press the average
        weights range from {(Math.min(...all) * 100).toFixed(4)}% to {(Math.max(...all) * 100).toFixed(4)}%,
        close to the uniform weight of 6.6667%.
      </p>
      <DataSheet
        title="Pooling weights (%)"
        headers={['Head', 'Token', ...times.map((n) => 'Step ' + (n + 1))]}
        rows={scores.flatMap((x, k) =>
          x.map((vals, j) => [k + 1, j + 1, ...vals.map((v) => (v * 100).toFixed(4))]),
        )}
        source="Tapping checkpoint · Softmax over tokens"
      >
        Two learned summaries pool 15 token vectors at each of the 25 steps. The table contains group means
        for the selected order and press.
      </DataSheet>
    </details>
  );
}

const segments = ['Sequence', 'Position', 'Finger'];
const sizes = [29, 19, 48];
const segment = (n: number) => (n < 29 ? 0 : n < 48 ? 1 : 2);
const swatch = (v: number) => {
  const t = Math.abs(v) / 0.2;
  const from = [248, 248, 246],
    to = v < 0 ? [20, 62, 197] : [195, 65, 20];
  return 'rgb(' + from.map((a, i) => Math.round(a + (to[i] - a) * t)).join(',') + ')';
};
export function Latent({ seq, pos }: Omit<Focus, 'pick'>) {
  const [step, jump] = useState(12),
    [index, pick] = useState(52);
  const grid = useRef<HTMLCanvasElement>(null);
  const frame = layers.orders[seq].mu[pos];
  const segmentId = segment(index);
  const group = orders[seq];
  const finger = group.order[pos];
  const p = group.aligned[pos][5];
  const offset = [0, 29, 48];
  useLayoutEffect(() => {
    const ctx = grid.current!.getContext('2d')!;
    frame.forEach((v, j) =>
      v.forEach((z, t) => {
        ctx.fillStyle = swatch(z);
        ctx.fillRect(j * 12, t * 16, 12, 16);
      }),
    );
  }, [frame]);
  function handle(x: number, y: number) {
    const r = grid.current!.getBoundingClientRect();
    pick(clamp(Math.floor(((x - r.left) / r.width) * 96), 0, 95));
    jump(clamp(Math.floor(((y - r.top) / r.height) * 25), 0, 24));
  }
  return (
    <div className="latent">
      <div className="pair">
        <b>Posterior means · μ</b>
        <DataSheet
          title="Latent means"
          headers={['Feature', 'Branch', ...times.map((t) => 'Step ' + (t + 1))]}
          rows={frame.map((r, i) => [i + 1, segments[segment(i)], ...r.map((v) => signed(v, 6))])}
          source="Tapping checkpoint · Variational latent means"
        >
          Each column is one of 25 pooled time steps. Each row is one of 96 latent dimensions, in the
          model’s feature order.
        </DataSheet>
      </div>
      <div className="latent-groups" role="group" aria-label="Latent branch">
        {segments.map((name, i) => (
          <button
            key={name}
            style={{ width: (sizes[i] / 96) * 100 + '%' }}
            aria-pressed={segmentId === i}
            onClick={() => pick(offset[i] + Math.floor(sizes[i] / 2))}
          >
            {name}
            <span>{sizes[i]}</span>
          </button>
        ))}
      </div>
      <div className="latent-map">
        <canvas
          className="scrub"
          aria-label="Twenty-five time steps from top to bottom and 96 latent features from left to right."
          role="img"
          width="1152"
          height="400"
          ref={grid}
          onPointerMove={(e) => {
            if (e.pointerType === 'mouse' || e.buttons) handle(e.clientX, e.clientY);
          }}
          onClick={(e) => handle(e.clientX, e.clientY)}
        />
        <i style={{ left: '30.2083%' }} />
        <i style={{ left: '50%' }} />
        <i
          className="crosshair"
          style={{ left: ((index + 0.5) / 96) * 100 + '%', top: ((step + 0.5) / 25) * 100 + '%' }}
        />
      </div>
      <div className="map-scale">
        <span>−0.2</span>
        <div
          style={{
            background: 'linear-gradient(to right,' + swatch(-0.2) + ',#f8f8f6,' + swatch(0.2) + ')',
          }}
        />
        <span>+0.2</span>
      </div>
      <div className="pair latent-controls">
        <IndexControl
          count={96}
          index={index}
          change={pick}
          label="Feature"
          format={(i) => String(i + 1)}
        />
        <IndexControl count={25} index={step} change={jump} label="Step" format={(i) => String(i + 1)} />
        <b>{signed(frame[index][step], 5)}</b>
      </div>
      <p className="figure-note">
        {segments[segmentId]} branch.{' '}
        {
          [
            'Sequence probabilities are omitted because this checkpoint uses a different context vocabulary from the paper.',
            'Mean probability for position ' + (pos + 1) + ' is ' + p[1][pos + 1].toFixed(2) + '%.',
            'Mean probability for ' +
              fingers[finger].toLowerCase() +
              ' is ' +
              p[0][finger].toFixed(2) +
              '%.',
          ][segmentId]
        }
      </p>
    </div>
  );
}
