import { useEffect, useState } from 'react';
import groups from '../data/press.json';
import { Caption, Chapter, Choice, DataSheet, Grid, Icon, Legend, Range, pointerX, useWidth } from './UI';
import { fingers, ordinal, ids } from '../lib/metrics';

function strand(from: number, to: number, spread = 0, twist = 0) {
  const a = from * 200 + 100,
    b = to * 200 + 100;
  return 'M' + (a + spread) + ' 0C' + (a + twist) + ' 160 ' + (b - twist) + ' 100 ' + (b - spread) + ' 260';
}
export function Trace({ finger, pick }: { finger: number; pick: (n: number) => void }) {
  const [inspecting, inspect] = useState(false);
  const [a, b] = groups.map((g) => g.order.indexOf(finger));
  const row = (i: number) => (
    <div className="press-order" role="group" aria-label={'Sequence ' + (i ? 'B' : 'A')}>
      {groups[i].order.map((f, j) => (
        <button
          key={f}
          aria-pressed={finger === f}
          onClick={() => {
            inspect(true);
            pick(f);
          }}
        >
          <small>
            {i ? 'B' : 'A'}0{j + 1}
          </small>
          {fingers[f]}
        </button>
      ))}
    </div>
  );
  return (
    <section id="explore" className={inspecting ? 'inspecting' : ''} aria-labelledby="trace-title">
      <div className="trace-stage">
        <div className="wrap">
          <h2 id="trace-title">Same finger. Different sequence.</h2>
          <div className="trace-map">
            {row(0)}
            <svg className="threads" viewBox="0 0 1000 260" preserveAspectRatio="none" aria-hidden>
              <defs>
                <linearGradient id="thread" x1="0" x2="0" y1="0" y2="1">
                  <stop stopColor="#829cff" />
                  <stop offset=".4" stopColor="#65eeff" />
                  <stop offset=".7" stopColor="#9a91ff" />
                  <stop offset="1" stopColor="#ffaf78" />
                </linearGradient>
              </defs>
              <g className="routes">
                {groups[0].order.map((n, i) => (
                  <path key={n} d={strand(i, groups[1].order.indexOf(n))} />
                ))}
              </g>
              <use href="#press-path" opacity=".19" className="bundle-underlay" />
              <g className="bundle">
                <g id="press-path">
                  {ids(78).map((i) => {
                    const u = i / 77 - 0.5;
                    return <path key={i} d={strand(a, b, 94 * u, 180 * u + 14 * Math.sin(i * 12.3))} />;
                  })}
                </g>
              </g>
            </svg>
            {row(1)}
          </div>
          <div className="trace-end">
            <div>
              <p id="trace-summary" aria-live="polite">
                {fingers[finger]} · {ordinal[a + 1].toLowerCase()} in A, {ordinal[b + 1].toLowerCase()} in
                B.
              </p>
              <p className="prompt">Select a finger to follow it through both sequences.</p>
            </div>
            <a href="#scores-demo">
              See model scores <Icon name="down" />
            </a>
          </div>
        </div>
      </div>
    </section>
  );
}
const time = (i: number, aligned: boolean) =>
  aligned ? (i - 5) * 40 + ' ms' : (i * 0.04).toFixed(2) + ' s';
export type PressSelection = {
  finger: number;
  pick: (n: number) => void;
  seq: number;
  setSeq: (n: number) => void;
};
export function Press({ finger, pick, seq, setSeq }: PressSelection) {
  const [view, changeView] = useState(0);
  const [head, setHead] = useState(0);
  const [cursor, move] = useState<number | null>(null);
  const [playing, play] = useState(false);
  const [ref, w, plotSize] = useWidth();
  const group = groups[seq];
  const pos = group.order.indexOf(finger);
  const aligned = view === 1;
  const pred = aligned ? group.aligned[pos] : group.pred;
  const truth = aligned ? group.alignedObserved[pos] : group.observed;
  const width = pred.length;
  const t = cursor ?? (aligned ? 5 : group.anchor[pos]);
  const label = head ? pos + 1 : finger;
  const labels = head ? ordinal : fingers;
  const category = labels[label];
  const small = w < 540;
  const left = small ? 36 : 48,
    right = w - 9,
    bottom = small ? 190 : 238,
    top = 12;
  const x = (i: number) => left + ((right - left) * i) / (width - 1);
  const y = (v: number) => bottom - ((bottom - top) * v) / 100;
  const trace = (z: number[][][], id: number) =>
    z.map((step, i) => x(i).toFixed(2) + ',' + y(step[head][id]).toFixed(2)).join(' ');
  function reset() {
    move(null);
    play(false);
  }
  useEffect(() => reset(), [finger, seq]);
  useEffect(() => {
    if (!playing) return;
    const handle = window.setInterval(
      () => {
        if (document.hidden) {
          play(false);
          return;
        }
        move((v) => {
          const next = (v ?? 0) + 1;
          return Math.min(next, width - 1);
        });
      },
      aligned ? 260 : 55,
    );
    return () => window.clearInterval(handle);
  }, [playing, aligned, width]);
  useEffect(() => {
    if (t === width - 1) play(false);
  }, [t, width]);
  const ticks = aligned ? [0, 5, 10] : w < 370 ? [0, 50, 100, 135] : [0, 25, 50, 75, 100, 125];
  const displayTime = time(t, aligned);
  const read = (v: number) => v.toFixed(2) + '%';
  return (
    <Chapter
      id="scores-demo"
      title="What does a press look like to HiLa?"
      intro={
        <>
          HiLa reads 500 milliseconds of magnetoencephalography (MEG) at a time. Follow the same finger
          across orders, or align the recordings to a particular press to see how the prediction changes.
        </>
      }
    >
      <figure>
        <div className="tools">
          <Choice
            label="Recorded order"
            options={['Sequence A', 'Sequence B']}
            index={seq}
            set={(n) => {
              reset();
              setSeq(n);
            }}
          />
          <Choice
            label="Time reference"
            options={['Full trial', 'Press aligned']}
            index={view}
            set={(v) => {
              reset();
              changeView(v);
            }}
          />
        </div>
        <div className="keys" role="group" aria-label="Tracked press">
          {group.order.map((f, i) => (
            <button
              key={f}
              aria-pressed={f === finger}
              onClick={() => {
                reset();
                pick(f);
              }}
            >
              <small>0{i + 1}</small> {fingers[f]}
            </button>
          ))}
        </div>
        <div className="signal-body">
          <div ref={ref} className="plot">
            <div className="pair">
              <strong>{head ? category + ' press' : category} (%)</strong>
              <span className="num">{displayTime}</span>
            </div>
            <svg
              {...plotSize(bottom + 34)}
              className="scrub"
              aria-label="Average predictions and observed label frequencies over time"
              role="img"
              onPointerMove={(e) => {
                if (!playing) move(Math.round(pointerX(e, left, right) * (width - 1)));
              }}
              onPointerDown={(e) => {
                play(false);
                move(Math.round(pointerX(e, left, right) * (width - 1)));
              }}
            >
              <Grid ticks={[0, 25, 50, 75, 100]} x={left} y={y} w={right} h={bottom} />
              {ticks.map((n) => (
                <text
                  key={n}
                  y={bottom + 21}
                  x={x(n)}
                  textAnchor={
                    n === 0 ? 'start' : n === width - 1 || (!aligned && n === 125) ? 'end' : 'middle'
                  }
                >
                  {time(n, aligned)}
                </text>
              ))}
              {ids(6)
                .filter((c) => c !== label)
                .map((c) => (
                  <polyline
                    key={c}
                    points={trace(pred, c)}
                    fill="none"
                    stroke="#d2d9e5"
                    strokeWidth="1.3"
                  />
                ))}
              <polygon
                points={left + ',' + bottom + ' ' + trace(pred, label) + ' ' + right + ',' + bottom}
                fill="var(--blue)"
                opacity=".07"
              />
              <polyline
                points={trace(truth, label)}
                stroke="var(--copper)"
                strokeWidth="2"
                strokeDasharray="5 4"
                fill="none"
              />
              <polyline
                points={trace(pred, label)}
                stroke="var(--blue)"
                strokeWidth="2.7"
                strokeLinejoin="round"
                fill="none"
              />
              <line x1={x(t)} y1={top} x2={x(t)} y2={bottom} stroke="#54637c" />
              {[pred, truth].map((z, i) => (
                <circle
                  key={i}
                  cx={x(t)}
                  cy={y(z[t][head][label])}
                  r={5}
                  fill={i ? 'var(--copper)' : 'var(--blue)'}
                  stroke="white"
                  strokeWidth={1.5}
                />
              ))}
            </svg>
            <div className="playbar">
              <button
                aria-label={playing ? 'Pause playback' : 'Play time course'}
                className="circle"
                onClick={() => {
                  if (!playing) move(cursor === null || t === width - 1 ? 0 : t);
                  play(!playing);
                }}
              >
                <Icon name={playing ? 'pause' : 'play'} />
              </button>
              <Range
                label="Window start"
                n={width}
                value={t}
                change={(v) => {
                  play(false);
                  move(v);
                }}
                text={displayTime}
              />
            </div>
          </div>
          <div className="signal-data">
            <Choice label="Prediction head" options={['Finger', 'Position']} index={head} set={setHead} />
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Model</th>
                  <th>Observed</th>
                </tr>
              </thead>
              <tbody>
                {[1, 2, 3, 4, 5, 0].map((c) => (
                  <tr key={c} className={c === label ? 'picked' : ''}>
                    <th>{labels[c]}</th>
                    <td>{read(pred[t][head][c])}</td>
                    <td>{read(truth[t][head][c])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="pair">
          <Legend
            labels={['Mean prediction', 'Observed labels', 'Other predictions']}
            colors={['var(--blue)', 'var(--copper)', '#acb7cc']}
          />
          <DataSheet
            title={category + ' · Sequence ' + (seq ? 'B' : 'A')}
            source="Checkpoint inference · Aggregate values only"
            headers={['Window', 'Model (%)', 'Observed (%)', 'Trials']}
            rows={pred.map((v, i) => [
              time(i, aligned),
              v[head][label].toFixed(4),
              truth[i][head][label].toFixed(4),
              aligned ? group.trials : group.counts[i],
            ])}
          >
            Each trial contributes its recorded label and the softmax probability of the selected class. We
            average within each person, then weight people equally.
          </DataSheet>
        </div>
        <Caption source="Checkpoint demonstration.">
          {group.people} participants contributed {aligned ? group.trials : group.counts[t]} trials at this
          window.{' '}
          {aligned
            ? 'Zero is each trial’s window with maximal overlap with the selected press.'
            : 'Time is relative to the first retained window. The plotted span uses 136 start times in 40 ms steps.'}{' '}
          The highlighted outputs are probabilities and label frequencies, distinct from the paper’s
          cross-validation accuracy.
        </Caption>
        <details>
          <summary>Window selection and model provenance</summary>
          <p>
            One tapping checkpoint (seed 0, fold 1) scored 13,464 windows from 99 complete trials. We
            reconstructed the grouped split on a ten-participant subset, then selected the two most widely
            represented orders with all five presses and ≥80% overlap at each reference window. Four people
            contributed 60 trials to A and three contributed 39 to B. Two contributed to both.
          </p>
          <p>
            We restored elapsed time from overlapping samples and omitted missing windows. In the full
            trial, selecting a key moves the cursor to its rounded median reference time. Press alignment
            uses each trial’s own reference. Timing and participants differ across orders, so differences
            cannot be attributed to order alone. The checkpoint’s context classes differ from the paper’s
            label set. Only finger and position are shown.
          </p>
        </details>
      </figure>
    </Chapter>
  );
}
