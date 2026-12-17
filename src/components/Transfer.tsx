import { useState } from 'react';
import experiments from '../data/transfer.json';
import { arms, ink, ids, mean, sem, prob, person, signed, quantile, closest } from '../lib/metrics';
import { Caption, Chapter, Choice, DataSheet, Grid, Legend, useWidth } from './UI';
import { IndexControl } from './Distribution';

const trials = [0, 1, 3, 5, 10, 15, 20, 25, 30];
const modes = ['Adapter only', 'Full fine-tuning'];
const conditions = ['New order', 'New timing', 'New pairing'];
const names = [...trials.map((n) => 'K = ' + n), ...conditions];
const comparison = ['Shared − target only', 'Split − shared', 'Split − target only'];
const stats = experiments.map((mode) =>
  mode.map(({ points }) => {
    const gain = points.map((a) => a.map((v, i) => v - points[0][i]));
    return [points, gain].map((rows) => rows.map((r) => ({ m: mean(r), s: sem(r), points: r })));
  }),
);
const estimate = (m: number, s: number) => m.toFixed(2) + ' ± ' + s.toFixed(2);

function Source({ unseen = false }: { unseen?: boolean }) {
  const which = unseen ? [9, 10, 11] : ids(9);
  return (
    <DataSheet
      title={unseen ? 'Unseen contexts' : 'Adaptation per sequence'}
      headers={['Mode', unseen ? 'Context' : 'Trials', 'Unit', ...arms]}
      rows={modes.flatMap((mode, i) =>
        which.flatMap((j) => [
          [mode, names[j], 'Mean ± SEM', ...stats[i][j][0].map(({ m, s }) => estimate(m, s))],
          ...ids(14).map((p) => [
            mode,
            names[j],
            person(p),
            ...experiments[i][j].points.map((r) => r[p].toFixed(5)),
          ]),
        ]),
      )}
      source={'Figure 4' + (unseen ? 'c' : 'a–b') + ' · Held-out participant records'}
    >
      Finger accuracy (%). Each participant was left out of pretraining. Each value averages three seeds for
      that participant.
    </DataSheet>
  );
}

type ChartProps = {
  mode: number;
  index: number;
  set: (v: number) => void;
  subject: number;
  delta: boolean;
};
function LearningCurve({ mode, index, set, subject, delta }: ChartProps) {
  const [ref, w, plotSize] = useWidth(460);
  const samples = stats[mode].slice(0, 9).map((v) => v[+delta]);
  const individual = subject >= 0;
  const from = (a: (typeof samples)[number][number]) => (individual ? a.points[subject] : a.m);
  const left = 33,
    right = w - 16,
    top = 15,
    bottom = w < 380 ? 201 : 241;
  const series = arms.map((_, i) => samples.map((g) => from(g[i])));
  const ticks = delta
    ? individual
      ? [-6, -4, -2, 0, 2, 4, 6]
      : [-1, 0, 1, 2, 3]
    : individual
      ? [10, 20, 30, 40, 50, 60, 70, 80]
      : [10, 20, 30, 40, 50, 60, 70];
  const x = (n: number) => left + ((right - left) * n) / 8;
  const y = (v: number) => bottom - ((bottom - top) * (v - ticks[0])) / (ticks.at(-1)! - ticks[0]);
  const xPos = trials.map((_, i) => x(i));
  const pick = (v: number) => set(closest(xPos, v));
  return (
    <div ref={ref} className="plot curve">
      <div className="pair">
        <b>{modes[mode]}</b>
        <span>{delta ? 'Gain vs. target only (pp)' : 'Finger accuracy (%)'}</span>
      </div>
      <svg
        {...plotSize(bottom + 34)}
        className="scrub"
        role="img"
        aria-label={
          modes[mode] +
          '. ' +
          (individual ? person(subject) : 'Mean and standard error') +
          ' over nine trial counts.'
        }
        onClick={(e) => pick(e.clientX - e.currentTarget.getBoundingClientRect().left)}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse' || e.buttons)
            pick(e.clientX - e.currentTarget.getBoundingClientRect().left);
        }}
      >
        <Grid ticks={ticks} x={left} y={y} w={right} h={bottom} />
        <rect x={x(index) - 14} y={top} width={28} height={bottom - top} fill="#4862d4" opacity=".08" />
        {series.map((values, i) => (
          <g stroke={ink[i]} fill={ink[i]} key={i}>
            <polyline
              fill="none"
              strokeWidth={i === 2 ? 2.5 : 1.85}
              strokeDasharray={i === 0 ? '5 3' : i === 1 ? '2 2' : ''}
              points={values.map((v, j) => x(j) + (i - 1) * Math.min(5, w / 90) + ',' + y(v)).join(' ')}
            />
            {values.map((v, j) => {
              const cx = x(j) + (i - 1) * Math.min(5, w / 90),
                cy = y(v),
                s = samples[j][i].s;
              return (
                <g key={j} transform={'translate(' + cx + ',' + cy + ')'}>
                  {!individual && s > 0 && (
                    <path
                      d={
                        'M-3 ' +
                        (y(v - s) - cy) +
                        'h6M0 ' +
                        (y(v - s) - cy) +
                        'V' +
                        (y(v + s) - cy) +
                        'm-3 0h6'
                      }
                      strokeWidth={1.3}
                      fill="none"
                    />
                  )}
                  <circle r={index === j ? 4.3 : 2.8} stroke="white" strokeWidth="1" />
                </g>
              );
            })}
          </g>
        ))}
        {trials.map((k, i) => (
          <text
            key={k}
            x={x(i)}
            y={bottom + 22}
            fill={i === index ? 'var(--blue)' : undefined}
            fontWeight={i === index ? 750 : 480}
            textAnchor="middle"
          >
            {k}
          </text>
        ))}
      </svg>
    </div>
  );
}
function Tally({ test }: { test: number }) {
  const [pair, contrast] = useState(2);
  return (
    <div className="comparison">
      <div className="measurement">
        <table>
          <thead>
            <tr>
              <th>{names[test]}</th>
              {modes.map((mode) => (
                <th key={mode}>{mode}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {arms.map((v, i) => (
              <tr key={i}>
                <th>
                  <i className="dot" style={{ background: ink[i] }} />
                  {v}
                </th>
                {modes.map((_, j) => {
                  const { m, s } = stats[j][test][0][i];
                  return (
                    <td key={j}>
                      <strong>{m.toFixed(2)}</strong> ± {s.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="contrast">
        <IndexControl
          label="Paired test"
          count={3}
          format={(i) => comparison[i]}
          index={pair}
          change={contrast}
        />
        {modes.map((mode, j) => {
          const k = [0, 1, 0][pair],
            r = [1, 2, 2][pair],
            a = stats[j][test][0];
          return (
            <div key={j}>
              <span>{mode}</span>
              <strong>{signed(a[r].m - a[k].m)} pp</strong>
              <span>q = {prob(experiments[j][test].q[pair])}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
type ContextProps = {
  mode: number;
  test: number;
  point: number;
  pick: (i: number, n: number, arm: number, mode: number) => void;
};
function NewContext({ mode, test, point, pick }: ContextProps) {
  const [ref, w, plotSize] = useWidth(460);
  const left = 32,
    right = w - 4,
    top = 14,
    bottom = w < 380 ? 205 : 243;
  const group = (right - left) / 3,
    arm = group / 3.6;
  const x = (i: number, a: number) => left + group * (i + 0.5) + arm * (a - 1);
  const y = (v: number) => bottom - ((bottom - top) * (v - 20)) / 45;
  const values = experiments[mode].slice(9);
  const dots = values.flatMap(({ points }, j) =>
    points.flatMap((row, k) =>
      row.map((v, p) => ({
        u: x(j, k) + (((p * 11) % 14) / 13 - 0.5) * arm * 0.58,
        v: y(v),
        p,
        j,
        k,
      })),
    ),
  );
  function nearest(el: SVGElement, clientX: number, clientY: number) {
    const r = el.getBoundingClientRect();
    const d = dots.map(({ u, v }) => Math.hypot(u - clientX + r.left, v - clientY + r.top));
    const i = d.indexOf(Math.min(...d));
    const { j, p, k } = dots[i];
    pick(j, d[i] < 14 ? p : point, k, mode);
  }
  return (
    <div ref={ref} className="plot curve">
      <div className="pair">
        <b>{modes[mode]}</b>
        <span>Finger accuracy (%)</span>
      </div>
      <svg
        {...plotSize(bottom + 37)}
        role="img"
        className="scrub"
        aria-label={modes[mode] + ' for three unseen contexts'}
        onClick={(e) => nearest(e.currentTarget, e.clientX, e.clientY)}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') nearest(e.currentTarget, e.clientX, e.clientY);
        }}
      >
        <rect x={left + test * group} y={top} width={group} height={bottom - top} fill="#f4f7ff" />
        <Grid ticks={[20, 30, 40, 50, 60]} x={left} y={y} w={right} h={bottom} />
        {values.map(({ points }, j) => (
          <g key={j}>
            {points.map((r, k) => {
              const l = y(quantile(r, 0.25)),
                h = y(quantile(r, 0.75)),
                c = y(quantile(r, 0.5));
              const b = arm * 0.34;
              return (
                <g key={k} transform={'translate(' + x(j, k) + ' 0)'} stroke={ink[k]} fill={ink[k]}>
                  <line y1={y(Math.min(...r))} y2={y(Math.max(...r))} strokeOpacity=".6" />
                  <rect x={-b} y={h} width={2 * b} height={l - h} fillOpacity=".12" />
                  <path d={'M-' + b + ' ' + c + 'h' + b * 2} strokeWidth={2} />
                </g>
              );
            })}
            <polyline
              points={points.map((v, k) => x(j, k) + ',' + y(v[point])).join(' ')}
              fill="none"
              stroke="#11141c"
              strokeWidth="1.2"
            />
            <text
              x={x(j, 1)}
              y={bottom + 24}
              fontWeight={test === j ? 700 : 500}
              fill={test === j ? 'var(--blue)' : undefined}
              textAnchor="middle"
            >
              {w < 360 ? ['Order', 'Timing', 'Pairing'][j] : conditions[j]}
            </text>
          </g>
        ))}
        {dots.map(
          ({ u, v, p, k }, i) =>
            p !== point && (
              <circle key={i} cx={u} cy={v} r={w > 370 ? 3 : 2.4} fillOpacity=".58" fill={ink[k]} />
            ),
        )}
        {values.map(({ points }, j) =>
          points.map((r, k) => (
            <circle
              key={k + '-' + j}
              cx={x(j, k)}
              cy={y(r[point])}
              r="4"
              fill={ink[k]}
              stroke="white"
              strokeWidth="1.5"
            />
          )),
        )}
      </svg>
    </div>
  );
}
export function Transfer() {
  const [k, pick] = useState(3),
    [view, show] = useState(0),
    [subject, choose] = useState(0);
  const [test, select] = useState(0),
    [personId, inspect] = useState(0),
    [focus, highlight] = useState([0, 2]);
  const [mode, arm] = focus;
  const current = experiments[mode][test + 9];
  return (
    <Chapter
      id="analysis"
      title="How much new data does HiLa need?"
      intro={
        <>
          For a new participant, finger accuracy starts near chance. With five labelled trials per sequence,
          training just the adapter brings the split model to <strong>41.42%</strong>. Move across both
          plots to see when training the full encoder helps.
        </>
      }
    >
      <figure>
        <div className="tools">
          <Legend labels={arms} colors={ink} />
          <Choice
            label="Adaptation scale"
            options={['Accuracy', 'Gain over target only']}
            index={view}
            set={show}
          />
        </div>
        <div className="two-plots">
          {modes.map((m, i) => (
            <LearningCurve key={m} mode={i} index={k} set={pick} subject={subject - 1} delta={!!view} />
          ))}
        </div>
        <div className="pair pick-trials">
          <IndexControl
            count={9}
            index={k}
            change={pick}
            label="Trials per sequence"
            format={(n) => 'K = ' + trials[n]}
          />
          <IndexControl
            count={15}
            index={subject}
            change={choose}
            label="Curves"
            format={(n) => (n ? person(n - 1) : 'Mean ± SEM')}
          />
          <Source />
        </div>
        {subject > 0 && (
          <div className="subject-scores">
            {modes.map((m, i) => (
              <div key={m}>
                <b>
                  {m} · {person(subject - 1)}
                </b>
                {stats[i][k][view].map(({ points }, a) => (
                  <span key={a}>
                    {arms[a]}{' '}
                    <strong>
                      {view ? signed(points[subject - 1]) + ' pp' : points[subject - 1].toFixed(2) + '%'}
                    </strong>
                  </span>
                ))}
              </div>
            ))}
          </div>
        )}
        <Tally test={k} />
        <Caption source="Figure 4a–b.">
          Each model trained on 13 people and adapted to the 14th. Points show means ± standard error (SEM)
          across 14 held-out participants, after averaging three seeds per person. The horizontal axis
          spaces tested trial counts equally. The table always reports group accuracy (mean ± SEM, %). Gains
          subtract the target-only result within each participant. The paired, two-sided Wilcoxon tests use
          Benjamini–Hochberg correction over 72 comparisons in Figure 4.
        </Caption>
      </figure>
      <h3>What happens when the sequence changes?</h3>
      <p>
        The same order can be played with different timing. Hold out an order, a timing pattern, or a new
        pairing of two familiar patterns. Select any dot to follow one participant through all six
        comparisons.
      </p>
      <figure>
        <div className="tools">
          <Legend labels={arms} colors={ink} />
          <Choice label="Unseen context" options={conditions} index={test} set={select} />
        </div>
        <div className="two-plots">
          {modes.map((v, i) => (
            <NewContext
              key={v}
              mode={i}
              test={test}
              point={personId}
              pick={(j, p, a, m) => {
                select(j);
                inspect(p);
                highlight([m, a]);
              }}
            />
          ))}
        </div>
        <div className="inspection">
          <IndexControl count={14} label="Inspect" index={personId} change={inspect} format={person} />
          <div>
            {modes[mode]} · {conditions[test]} · {arms[arm]}{' '}
            <b>{current.points[arm][personId].toFixed(3)}%</b>
          </div>
          <Source unseen />
        </div>
        <Tally test={test + 9} />
        <Caption source="Figure 4c.">
          The black line follows the selected participant within each comparison. Boxes span the middle 50%
          of participant accuracies, with a median line and min–max whiskers. Table entries give the mean ±
          SEM across participants. Tests use the same family of 72 comparisons as the learning curves.
        </Caption>
      </figure>
    </Chapter>
  );
}
