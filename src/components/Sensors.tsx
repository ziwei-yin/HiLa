import { useState } from 'react';
import { Caption, Chapter, Choice, DataSheet, useWidth } from './UI';
import { IndexControl } from './Distribution';
import { heads, headInk, ids, mean, sd, signed, prob, person } from '../lib/metrics';
import experiment from '../data/sensors.json';
import { Gradients } from './Gradients';
import { Head, nearest } from './Helmet';

const { regions } = experiment;
const channels = experiment.channels as [string, number, number, number][];
const labels = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital'];
const names = regions.map((_, i) => (i < 5 ? 'Left ' : 'Right ') + labels[i % 5].toLowerCase());
const positions = channels.map(([, x, y]) => [x / 0.475, -y / 0.475]);
const n = regions.map((_, i) => channels.filter((c) => c[3] === i).length);
const estimates = regions.map((row) => row.map(({ points }) => mean(points)));

type RegionProps = { sensor: number; metric: number; locate: (i: number) => void };
function RegionMap({ sensor, metric, locate }: RegionProps) {
  const [channel, , , selected] = channels[sensor];
  const max = [15, 1.5, 13][metric];
  const end = headInk[metric];
  const fill = (area: number) =>
    area < 0
      ? '#d0d5de'
      : 'color-mix(in srgb, ' + end + ' ' + (-estimates[area][metric] / max) * 100 + '%,#eef4fd)';
  function move(el: SVGSVGElement, x: number, y: number) {
    const id = nearest(el, x, y, positions, 0.075);
    if (id >= 0) locate(id);
  }
  return (
    <div className="region-map">
      <div className="pair">
        <b>{selected >= 0 ? names[selected] : 'Midline'}</b>
        <span>{selected >= 0 ? n[selected] : 11} channels</span>
      </div>
      <svg
        viewBox="-120 -121 240 234"
        className="helmet scrub"
        role="img"
        aria-label="Top view of 273 MEG channels coloured by the effect of replacing a complete sensor group."
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') move(e.currentTarget, e.clientX, e.clientY);
        }}
        onClick={(e) => move(e.currentTarget, e.clientX, e.clientY)}
      >
        <Head />
        <text x="-109" y="-76">
          L
        </text>
        <text x="109" y="-76">
          R
        </text>
        {positions.map(([x, y], i) => {
          const area = channels[i][3];
          return (
            <circle
              key={i}
              cx={x * 100}
              cy={y * 100}
              r={3.25}
              fill={fill(area)}
              stroke={selected === area ? '#161e35' : 'none'}
              strokeWidth=".75"
            />
          );
        })}
        <circle
          cx={positions[sensor][0] * 100}
          cy={positions[sensor][1] * 100}
          r="5.4"
          fill="none"
          stroke="#182037"
          strokeWidth={1.6}
        />
      </svg>
      <div className="sensor-axis">
        <span>−{max} pp</span>
        <i style={{ background: 'linear-gradient(to right,' + end + ',#eef4fd)' }} />
        <span>0</span>
      </div>
      <div className="region-key">
        <IndexControl
          label="Channel"
          count={channels.length}
          index={sensor}
          format={(i) => channels[i][0]}
          change={locate}
        />
        {selected >= 0 ? (
          <strong style={{ color: end }}>{signed(estimates[selected][metric])} pp</strong>
        ) : (
          <b>Not tested</b>
        )}
      </div>
      <p className="figure-note">
        {selected >= 0 ? (
          <>
            The highlighted group contains {channel}. The value applies to all {n[selected]} channels
            replaced together.
          </>
        ) : (
          'The 11 grey midline channels were outside the ten regional tests.'
        )}
      </p>
    </div>
  );
}

type EffectsProps = {
  metric: number;
  point: number;
  active: number;
  choose: (r: number, p: number) => void;
};
function Effects({ metric, point, active, choose }: EffectsProps) {
  const [ref, w, plotSize] = useWidth(330);
  const ticks = metric === 1 ? [-5, -4, -3, -2, -1, 0, 1] : [-24, -18, -12, -6, 0];
  const x = (v: number) => 12 + ((w - 24) * (v - ticks[0])) / (ticks.at(-1)! - ticks[0]);
  const jitter = [0, 6, -6, 12, -12, 3, -3, 9, -9, 0, 6, -6, 12, -12];
  const color = headInk[metric];
  return (
    <div className="effects">
      <div className="effect-row effect-title">
        <span>Region</span>
        <span>Accuracy change (pp)</span>
        <span>Mean</span>
        <span>q</span>
      </div>
      {regions.map((row, i) => {
        const { points, q } = row[metric];
        const m = estimates[i][metric],
          s = sd(points);
        function inspect(el: SVGSVGElement, cx: number, cy: number) {
          const r = el.getBoundingClientRect();
          const d = points.map((p, j) => Math.hypot(x(p) - cx + r.left, 19 + jitter[j] - cy + r.top));
          const v = Math.min(...d);
          choose(i, v < 13 ? d.indexOf(v) : point);
        }
        return (
          <button
            key={i}
            className="effect-row"
            aria-pressed={i === active}
            onClick={() => choose(i, point)}
            onPointerEnter={(e) => {
              if (e.pointerType === 'mouse') choose(i, point);
            }}
          >
            <span>{names[i]}</span>
            <svg
              {...plotSize(38)}
              aria-hidden
              onClick={(e) => {
                inspect(e.currentTarget, e.clientX, e.clientY);
                e.stopPropagation();
              }}
              onPointerMove={(e) => {
                if (e.pointerType === 'mouse') inspect(e.currentTarget, e.clientX, e.clientY);
              }}
            >
              {ticks.map((t) => (
                <line key={t} x1={x(t)} x2={x(t)} y2={38} stroke={t === 0 ? '#acb6c8' : '#e5eaf3'} />
              ))}
              {points.map((v, j) => (
                <circle cx={x(v)} cy={19 + jitter[j]} r={3.05} fill={color} key={j} fillOpacity=".53" />
              ))}
              <path d={'M' + x(m - s) + ' 19H' + x(m + s)} stroke={color} strokeWidth="2" />
              <path d={'M' + x(m) + ' 13l5 6-5 6-5-6z'} fill={color} />
              <circle
                cx={x(points[point])}
                cy={19 + jitter[point]}
                r="4"
                fill="white"
                stroke="#192240"
                strokeWidth="1.8"
              />
            </svg>
            <b>{signed(m)}</b>
            <span>{prob(q)}</span>
          </button>
        );
      })}
      <div className="effect-row">
        <div className="delta-axis" ref={ref}>
          <svg {...plotSize(26)}>
            {ticks.map(
              (t, i) =>
                (w >= 190 || i % 2 === 0 || t === 0) && (
                  <text key={i} x={x(t)} y={18} textAnchor="middle">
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

function Sensors({ sensor, locate }: Omit<RegionProps, 'metric'>) {
  const [metric, read] = useState(0),
    [point, inspect] = useState(0);
  const active = channels[sensor][3];
  const region = regions[active]?.[metric];
  return (
    <Chapter
      id="sensors"
      title="Which MEG sensors matter most?"
      intro={
        <>
          Replacing the 24 left central channels with matched noise lowers finger accuracy by{' '}
          <strong>14.81 percentage points</strong>. Inspect a group on the helmet to compare that effect
          across participants and outputs.
        </>
      }
    >
      <figure>
        <div className="tools">
          <Choice label="Ablation outcome" options={heads} index={metric} set={read} />
          <DataSheet
            title="Regional changes in accuracy"
            headers={['Region', 'Channels', 'Output', 'Mean (pp)', 'SD', 'q', ...ids(14).map(person)]}
            rows={regions.flatMap((row, i) =>
              row.map(({ points, q }, k) => [
                names[i],
                n[i],
                heads[k],
                signed(mean(points), 4),
                sd(points).toFixed(4),
                q.toPrecision(6),
                ...points.map((v) => signed(v, 4)),
              ]),
            )}
            source="Figure 6c–d · Participant-level ablation records and CTF channel coordinates"
          >
            Each difference subtracts accuracy on the unmodified input. The 20 seed and fold results were
            averaged within each participant.
          </DataSheet>
        </div>
        <div className="ablation-grid">
          <RegionMap sensor={sensor} metric={metric} locate={locate} />
          <Effects
            active={active}
            point={point}
            metric={metric}
            choose={(i, p) => {
              if (i !== active) locate(channels.findIndex((c) => c[3] === i));
              inspect(p);
            }}
          />
        </div>
        <div className="inspection">
          <IndexControl label="Inspect" count={14} format={person} index={point} change={inspect} />
          {region ? (
            <>
              <div>
                <b>
                  {names[active]} · {heads[metric]}
                </b>{' '}
                {signed(region.points[point], 3)} pp
              </div>
              <div>
                Mean ± SD{' '}
                <strong>
                  {signed(mean(region.points))} ± {sd(region.points).toFixed(2)}
                </strong>{' '}
                pp
              </div>
            </>
          ) : (
            <div>Midline channels have no tested effect.</div>
          )}
        </div>
        <Caption source="Figure 6c–d.">
          Top view, nose up. Each tested channel receives independent Gaussian noise matched to its
          validation mean and variance. The model stays fixed. Diamonds show mean ± SD across 14 people.
          Open circles follow one person. Each output has its own scale and ten paired two-sided Wilcoxon
          tests, corrected with Benjamini–Hochberg.
        </Caption>
      </figure>
    </Chapter>
  );
}

export function SensorStudy() {
  const [sensor, select] = useState(4);
  return (
    <>
      <Sensors sensor={sensor} locate={select} />
      <Gradients
        channel={channels[sensor][0]}
        locate={(name) => select(channels.findIndex((c) => c[0] === name))}
      />
    </>
  );
}
