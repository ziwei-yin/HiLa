import { useState } from 'react';
import { Icon, Caption, Chapter, Choice, DataSheet, Grid, useWidth } from './UI';
import { heads, ids, mean, sd, signed, prob, run, headInk } from '../lib/metrics';
import { IndexControl } from './Distribution';
import study from '../data/variants.json';

const { variants, q12 } = study;
const label: Record<string, string> = {
  info5: 'HiLa split',
  info4: 'All shared',
  decorrelation: 'Decorrelation',
  group_cross_cov: 'Cross-covariance',
  all_subjects_adversarial: 'All → participant',
  finger_latent_subject: 'Finger → participant',
  order_latent_subject: 'Position → participant',
  sequence_latent_subject: 'Sequence → participant',
  order_latent_finger: 'Position → finger',
  sequence_latent_finger: 'Sequence → finger',
  finger_latent_order: 'Finger → position',
  sequence_latent_order: 'Sequence → position',
  order_latent_sequence: 'Position → sequence',
  finger_latent_sequence: 'Finger → sequence',
};
const name = (i: number) => label[variants[i].id];
const estimates = variants.map((v) => ({ b: mean(v.beta), y: v.runs.map(mean) }));
const betaOrder = ids(14).sort((i, j) => estimates[j].b - estimates[i].b);
const tickSets = [
  [61.3, 61.5, 61.7, 61.9, 62.1],
  [28, 29, 30, 31, 32.0, 33],
  [60.5, 60.7, 60.9, 61.1, 61.3, 61.5],
];
const q = (n: number, m: number) => (n >= 2 ? q12[m][n - 2] : null);
const betaColor = (i: number) => (i === 0 ? '#2148db' : i === 1 ? '#bd4515' : '#415572');
const betaLabel = (v: number) => v.toFixed(4);
type Selected = { row: number; pick: (i: number) => void };
function Scatter({ row, pick, metric }: { metric: number } & Selected) {
  const [ref, w, plotSize] = useWidth(426);
  const left = 45,
    right = w - 20,
    top = 20,
    bottom = w < 380 ? 248 : 307;
  const xs = w < 440 ? [0.82, 0.84, 0.86, 0.88] : [0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88];
  const ys = tickSets[metric];
  const x = (n: number) => left + ((n - 0.82) / 0.06) * (right - left);
  const y = (n: number) => bottom - ((bottom - top) * (n - ys[0])) / (ys.at(-1)! - ys[0]);
  const points = estimates.map((v) => [x(v.b), y(v.y[metric])]);
  const [u, v] = points[row];
  function hit(el: SVGSVGElement, cx: number, cy: number) {
    const rect = el.getBoundingClientRect();
    const distances = points.map(([a, b]) => Math.hypot(a + rect.left - cx, b + rect.top - cy));
    const d = Math.min(...distances);
    if (d < 22) pick(distances.indexOf(d));
  }
  return (
    <div className="plot variant-chart" ref={ref}>
      <div className="pair">
        <b>{heads[metric]} accuracy (%)</b>
        <span>14 settings</span>
      </div>
      <svg
        {...plotSize(bottom + 57)}
        role="img"
        className="scrub"
        aria-label={
          'Each dot shows a model’s mean β-VAE score and ' + heads[metric].toLowerCase() + ' accuracy.'
        }
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') hit(e.currentTarget, e.clientX, e.clientY);
        }}
        onClick={(e) => hit(e.currentTarget, e.clientX, e.clientY)}
      >
        <Grid ticks={ys} x={left} y={y} w={right} h={bottom} />
        {xs.map((t) => (
          <text key={t} x={x(t)} y={bottom + 24} textAnchor="middle">
            {t.toFixed(2)}
          </text>
        ))}
        <text x={(left + right) / 2} y={bottom + 50} textAnchor="middle" fontWeight={580}>
          β-VAE score
        </text>
        <path
          d={'M' + left + ' ' + v + 'H' + u + 'V' + bottom}
          stroke={betaColor(row)}
          strokeOpacity=".55"
          strokeDasharray="3 3"
          fill="none"
        />
        {points.map(([cx, cy], i) => (
          <g key={i}>
            <circle
              cx={cx}
              cy={cy}
              r={i < 2 ? 6 : 4.8}
              fill={betaColor(i)}
              stroke="white"
              strokeWidth="1.3"
            />
            {i < 2 && (
              <text
                x={cx + (i === 0 ? -10 : 11)}
                y={cy - 9}
                textAnchor={i === 0 ? 'end' : 'start'}
                fill={betaColor(i)}
                fontWeight={690}
              >
                {name(i)}
              </text>
            )}
          </g>
        ))}
        <circle cx={u} cy={v} r={10} stroke={betaColor(row)} strokeWidth={1.9} fill="none" />
      </svg>
      <div className="variant-value">
        <b>{name(row)}</b>
        <span>β-VAE rank {betaOrder.indexOf(row) + 1} of 14</span>
        <span>
          Score <b>{estimates[row].b.toFixed(6)}</b>
        </span>
        <span>
          Accuracy <b>{estimates[row].y[metric].toFixed(3)}%</b>
        </span>
      </div>
    </div>
  );
}
function Differences({ row }: { row: number }) {
  const [which, select] = useState(0);
  const [ref, w, plotSize] = useWidth();
  const delta = variants[row].runs.map((a, k) => a.map((v, j) => v - variants[0].runs[k][j]));
  const limit = Math.max(1, Math.ceil(Math.max(...delta.flat().map(Math.abs))));
  const x = (n: number) => 15 + (w - 30) * (0.5 + n / (limit * 2));
  const jitter = [0, 8, -8, 16, -16, 4, -4, 12, -12];
  return (
    <div className="delta">
      <div className="pair">
        <b>{name(row)} − HiLa split</b>
        <IndexControl label="Paired run" count={20} index={which} change={select} format={run} />
      </div>
      <div className="delta-row delta-title">
        <span>Output</span>
        <span className="delta-caption">Accuracy change (pp)</span>
        <span>Mean</span>
        <span>Selected</span>
        <span>q</span>
      </div>
      {delta.map((r, i) => (
        <div key={i} className="delta-row">
          <b>{heads[i]}</b>
          <svg
            {...plotSize(48)}
            className="scrub"
            role="img"
            aria-label={heads[i] + ' accuracy differences across 20 runs.'}
            onPointerMove={(e) => {
              if (e.pointerType !== 'mouse' && !e.buttons) return;
              const box = e.currentTarget.getBoundingClientRect();
              const d = r.map((v, k) =>
                Math.hypot(x(v) - e.clientX + box.left, 24 + jitter[k % 9] - e.clientY + box.top),
              );
              if (Math.min(...d) < 18) select(d.indexOf(Math.min(...d)));
            }}
          >
            {[-limit, -limit / 2, 0, limit / 2, limit].map((n) => (
              <line key={n} x1={x(n)} x2={x(n)} y2="48" stroke={n === 0 ? '#61708c' : '#e6eaf3'} />
            ))}
            {r.map((v, k) => (
              <circle key={k} cx={x(v)} cy={24 + jitter[k % 9]} fill={headInk[i]} r={4} fillOpacity=".54" />
            ))}
            <circle
              cx={x(r[which])}
              cy={24 + jitter[which % 9]}
              fill="white"
              stroke={headInk[i]}
              r={5}
              strokeWidth="2"
            />
          </svg>
          <b>{signed(mean(r))}</b>
          <span>{signed(r[which], 3)}</span>
          <span>{prob(q(row, i))}</span>
        </div>
      ))}
      <div className="delta-row">
        <div className="delta-axis" ref={ref}>
          <svg {...plotSize(24)}>
            {[-limit, -limit / 2, 0, limit / 2, limit].map((n) => (
              <text key={n} x={x(n)} textAnchor="middle" y={17}>
                {n}
              </text>
            ))}
          </svg>
        </div>
      </div>
    </div>
  );
}

export { name as settingName };
export function Variants({ probe }: { probe: (i: number) => void }) {
  const [metric, change] = useState(0),
    [row, pick] = useState(4);
  return (
    <Chapter
      id="variants"
      title="Does stronger separation help decoding?"
      intro={
        <>
          HiLa ranks fourth on the β-VAE disentanglement score and first on finger accuracy. All 12
          additional penalties reduce finger accuracy. Switch to sequence or position to see where that
          pattern changes.
        </>
      }
    >
      <figure>
        <div className="tools">
          <Choice label="Loss comparison outcome" options={heads} index={metric} set={change} />
          <DataSheet
            title="All loss settings"
            headers={['Loss', 'Unit', 'β-VAE', 'Finger (%)', 'Sequence (%)', 'Position (%)']}
            rows={variants.flatMap((variant, i) => [
              [
                name(i),
                'Mean ± SD',
                ...[variant.beta, ...variant.runs].map(
                  (row, j) => mean(row).toFixed(j === 0 ? 5 : 3) + ' ± ' + sd(row).toFixed(j === 0 ? 5 : 3),
                ),
              ],
              [name(i), 'q vs. split', '—', ...heads.map((_, m) => prob(q(i, m)))],
              ...ids(20).map((k) => [
                name(i),
                run(k),
                variant.beta[k].toFixed(6),
                ...variant.runs.map((r) => r[k].toFixed(5)),
              ]),
            ])}
            source="Figure 5a–b · β-VAE and adversarial loss records"
          >
            Arrows point from the representation read by the adversary to the label it attempts to predict.
            Each test family contains the 12 additional losses.
          </DataSheet>
        </div>
        <div className="tradeoff">
          <Scatter row={row} pick={pick} metric={metric} />
          <div className="variant-list" role="group" aria-label="Select a loss setting">
            <div className="variant-row">
              <span>Loss setting</span>
              <span>β-VAE</span>
              <span>{heads[metric]} (%)</span>
            </div>
            {estimates.map(({ b, y }, i) => (
              <button
                key={i}
                aria-pressed={row === i}
                className="variant-row"
                onClick={() => pick(i)}
                onPointerEnter={(e) => {
                  if (e.pointerType === 'mouse') pick(i);
                }}
              >
                <span>
                  <i className="dot" style={{ background: betaColor(i) }} />
                  {name(i)}
                </span>
                <span>{betaLabel(b)}</span>
                <span>
                  {y[metric].toFixed(2)} ± {sd(variants[i].runs[metric]).toFixed(2)}
                </span>
              </button>
            ))}
          </div>
        </div>
        <Caption source="Figure 5a–b.">
          Select a dot or row. Each point averages four seeds with five folds each. Arrows name the input
          and target of each adversarial classifier. The β-VAE score is the accuracy of a linear classifier
          identifying the fixed factor from batches of 64 paired windows, with one participant held out.
        </Caption>
        {row === 0 ? (
          <p className="figure-note baseline">
            HiLa split is the reference. Select another row to compare its 20 paired runs.
          </p>
        ) : (
          <Differences row={row} />
        )}
        {row !== 0 && (
          <p className="figure-note">
            Each dot subtracts split-model accuracy for the same seed and fold. The open circle follows the
            selected run. For each output, q is the Benjamini–Hochberg adjustment of 12 paired two-sided
            Wilcoxon tests. The shared model appears for reference and is tested in{' '}
            <a href="#results">Table 2</a>.
          </p>
        )}
        {row !== 1 && (
          <a href="#information" onClick={() => probe(row)} className="probe-link">
            Inspect linear probes for {name(row)} <Icon name="up" />
          </a>
        )}
      </figure>
    </Chapter>
  );
}
