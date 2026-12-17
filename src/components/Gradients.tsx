import { useEffect, useRef, useState } from 'react';
import { Caption, Chapter, Choice, DataSheet, useWidth } from './UI';
import { ids, heads, ink, mean, sd, person, clamp, signed, quantile } from '../lib/metrics';
import { Head, nearest } from './Helmet';
import { IndexControl } from './Distribution';
import gradients from '../data/gradient.json';
import experiment from '../data/sensors.json';

const { positions, sensors, maps } = gradients;
const tasks = ['Total', ...heads];
const pairs = ['Finger / position', 'Sequence / position', 'Finger / sequence'];
const coeff = ['Pearson r', 'Cosine similarity'];
const seed = (i: number) => 'Seed ' + i;
const title = (i: number) => 'Map ' + String(i + 1).padStart(2, '0');
const read = (v: number | null) => (v == null ? 'Unavailable' : '≈ ' + signed(v));
const palette = [
  [5, 48, 97],
  [33, 102, 172],
  [67, 147, 195],
  [146, 197, 222],
  [209, 229, 240],
  [247, 247, 247],
  [253, 219, 199],
  [244, 165, 130],
  [214, 96, 77],
  [178, 24, 43],
  [103, 0, 31],
];
const color = (v: number) => {
  const k = clamp((v + 6) / 12, 0, 1) * 10;
  const a = Math.min(9, Math.floor(k)),
    t = k - a;
  return palette[a].map((n, i) => Math.round(n + (palette[a + 1][i] - n) * t));
};
const rgb = (v: number) => 'rgb(' + color(v).join(',') + ')';
const scale = Array.from({ length: 256 }, (_, i) => color((((i + 0.5) / 256) * 2 - 1) * 6));
type FieldData = { side: number; fields: string[] };

// Decode the regularly sampled scalar data on demand. Modern browsers support
// native deflate. Sensor markers and their values remain usable without it.
async function decode(data: FieldData, map: number) {
  return Promise.all(
    tasks.map(async (_, n) => {
      const bytes = Uint8Array.from(atob(data.fields[4 * map + n]), (s) => s.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
      const values = new Uint8Array(await new Response(stream).arrayBuffer());
      if (values.length !== data.side ** 2) throw Error('Inconsistent field dimensions');
      return values;
    }),
  );
}
function Field({ values }: { values: Uint8Array }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = Math.sqrt(values.length);
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!;
    const img = ctx.createImageData(size, size);
    for (let i = 0; i < values.length; i++) {
      const bin = values[i];
      if (!bin) continue;
      img.data.set(scale[bin], 4 * i);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [values, size]);
  return <canvas className="scalar-field" aria-hidden ref={ref} width={size} height={size} />;
}
type Sensitivity = { channel: string; locate: (channel: string) => void };
function MapPanels({ channel, locate }: Sensitivity) {
  const [map, select] = useState(2),
    [dots, show] = useState(0),
    [near, ready] = useState(false);
  const [cached, draw] = useState<{ id: number; values: Uint8Array[] } | null>(null);
  const [fallback, unsupported] = useState(false);
  const fig = useRef<HTMLElement>(null);
  const index = sensors.indexOf(channel);
  const layers = maps[map];
  const field = !dots && cached?.id === map ? cached.values : null;
  useEffect(() => {
    if (typeof DecompressionStream === 'undefined') {
      unsupported(true);
      return;
    }
    const target = fig.current!;
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          ready(true);
          obs.disconnect();
        }
      },
      { rootMargin: '1000px 0px' },
    );
    obs.observe(target);
    return () => obs.disconnect();
  }, []);
  useEffect(() => {
    if (!near || dots) return;
    let valid = true;
    import('../data/fields.json')
      .then((mod) => decode(mod.default, map))
      .then((values) => {
        if (valid) draw({ id: map, values });
      })
      .catch(() => {
        if (valid) unsupported(true);
      });
    return () => {
      valid = false;
    };
  }, [map, near, dots]);
  function pick(el: SVGSVGElement, cx: number, cy: number) {
    const i = nearest(el, cx, cy, positions, 0.12);
    if (i >= 0) locate(sensors[i]);
  }
  const limit = layers.flat().filter((x) => x === null).length;
  return (
    <figure ref={fig}>
      <div className="tools">
        <IndexControl label="Participant" count={14} index={map} change={select} format={title} />
        {!fallback && (
          <Choice label="Display gradients" options={['Field', 'Sensors']} index={dots} set={show} />
        )}
        <DataSheet
          title={title(map) + ' · Approximate z scores'}
          headers={['Channel', ...tasks]}
          rows={sensors.map((s, i) => [s, ...layers.map((row) => read(row[i]))])}
          source="Supplement · Sensor-level task-loss gradient maps, registered to the 272 displayed channels"
        >
          Estimates are read from the plotted colour field at each sensor position. A missing value
          indicates that the colour could not be matched reliably.
        </DataSheet>
      </div>
      <div className="maps">
        {layers.map((values, i) => (
          <div key={i}>
            <b>{tasks[i]}</b>
            <div className="head-map">
              {field && <Field values={field[i]} />}
              <svg
                className="helmet scrub"
                viewBox="-120 -121 240 234"
                role="img"
                aria-label={tasks[i] + ' loss sensitivity at 272 MEG sensors.'}
                onPointerMove={(e) => {
                  if (e.pointerType === 'mouse') pick(e.currentTarget, e.clientX, e.clientY);
                }}
                onClick={(e) => pick(e.currentTarget, e.clientX, e.clientY)}
              >
                <Head />
                {positions.map(([x, y], j) => {
                  const v = values[j];
                  return v == null ? (
                    <path
                      key={j}
                      d={'M' + (100 * x - 2) + ' ' + (100 * y - 2) + 'l4 4m0-4-4 4'}
                      stroke="#47566b"
                      strokeWidth="1.3"
                    />
                  ) : (
                    <circle
                      key={j}
                      cx={x * 100}
                      cy={y * 100}
                      r={field ? 0.91 : 3.48}
                      fill={field ? '#283653' : rgb(v)}
                      opacity={field ? 0.64 : 1}
                      stroke={field ? 'none' : '#445170'}
                      strokeWidth=".45"
                    />
                  );
                })}
                {index !== -1 && (
                  <g
                    transform={
                      'translate(' + positions[index][0] * 100 + ' ' + positions[index][1] * 100 + ')'
                    }
                  >
                    <circle r="6.3" fill="none" stroke="white" strokeWidth="4" />
                    <circle r="6.3" fill="none" stroke="#111723" strokeWidth="2" />
                  </g>
                )}
              </svg>
            </div>
            <span>{index < 0 ? 'Omitted' : read(values[index])}</span>
          </div>
        ))}
      </div>
      <div className="map-scale">
        <span>−6</span>
        <div
          style={{
            background:
              'linear-gradient(to right,' + palette.map((_, i) => rgb(-6 + i * 1.2)).join(',') + ')',
          }}
        ></div>
        <span>+6 z</span>
      </div>
      <div className="inspection">
        <IndexControl
          label="Channel"
          count={sensors.length + (index < 0 ? 1 : 0)}
          index={index < 0 ? sensors.length : index}
          format={(i) => sensors[i] ?? channel}
          change={(i) => {
            if (sensors[i]) locate(sensors[i]);
          }}
        />
        <div>
          {index < 0 ? (
            'MRT27 is omitted from the published gradient maps.'
          ) : (
            <>Digitized values · {limit} of 1,088 unavailable (×)</>
          )}
        </div>
        <a className="text-link" href="#sensors">
          Locate on helmet
        </a>
      </div>
      <Caption source="Figure 6a and supplement.">
        Move over a sensor to inspect the same channel across all four losses. Mean absolute input gradients
        were standardized across sensors for each seed, then averaged. Approximate z scores come from the
        supplement’s colour scale (−6 to +6) at 272 registered points per map. The field includes the
        paper’s spatial interpolation. Values describe sensitivity at the sensors and cannot localize
        cortical sources.
      </Caption>
    </figure>
  );
}
function PairPlot({
  metric,
  point,
  select,
  data,
}: {
  metric: number;
  point: number;
  select: (n: number) => void;
  data: number[][][];
}) {
  const [ref, w, plotSize] = useWidth(420);
  const rows = data.map((pair) => pair[metric]);
  const x = (v: number) => 14 + ((w - 28) * (v - 0.3)) / 0.7;
  const lanes = [0, 8, -8, 16, -16, 5, -5, 12, -12, 2, -2, 10, -10, 0];
  const ticks = w > 380 ? [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] : [0.3, 0.5, 0.7, 0.9, 1];
  function pick(el: SVGElement, cx: number, cy: number) {
    const r = el.getBoundingClientRect();
    const row = clamp(Math.floor((cy - r.top) / 89), 0, 2);
    const ds = rows[row].map((v, i) =>
      Math.hypot(x(v) - cx + r.left, row * 89 + 56 + lanes[i] - cy + r.top),
    );
    if (Math.min(...ds) < 19) select(ds.indexOf(Math.min(...ds)));
  }
  return (
    <div className="plot" ref={ref}>
      <div className="pair">
        <b style={{ color: ink[2 - metric] }}>{coeff[metric]}</b>
        <span>Mean ± SD</span>
      </div>
      <svg
        className="scrub"
        {...plotSize(291)}
        role="img"
        aria-label={coeff[metric] + ' for three pairs of losses.'}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') pick(e.currentTarget, e.clientX, e.clientY);
        }}
        onClick={(e) => pick(e.currentTarget, e.clientX, e.clientY)}
      >
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={285} textAnchor="middle">
            {t.toFixed(1)}
          </text>
        ))}
        {rows.map((r, j) => (
          <g key={j} transform={'translate(0 ' + (j * 89 + 56) + ')'}>
            <text y={-35} x={1} fontWeight={580} fill="var(--text)">
              {pairs[j]}
            </text>
            <text y={-35} x={w - 1} textAnchor="end">
              {mean(r).toFixed(3)} ± {sd(r).toFixed(3)}
            </text>
            {ticks.map((t) => (
              <line key={t} x1={x(t)} x2={x(t)} y1={-21} y2={22} stroke="#e1e6ef" />
            ))}
            <g stroke={ink[2 - metric]} fill={ink[2 - metric]}>
              <line x1={x(Math.min(...r))} x2={x(Math.max(...r))} />
              <rect
                x={x(quantile(r, 0.25))}
                width={x(quantile(r, 0.75)) - x(quantile(r, 0.25))}
                y={-11}
                height={22}
                fillOpacity=".14"
              />
              <line x1={x(quantile(r, 0.5))} x2={x(quantile(r, 0.5))} y1={-11} y2={11} strokeWidth={2} />
              {r.map((v, i) => (
                <circle key={i} cx={x(v)} cy={lanes[i]} r="3.8" stroke="white" fillOpacity=".72" />
              ))}
              <circle
                cx={x(r[point])}
                cy={lanes[point]}
                r="5.3"
                stroke="#101829"
                strokeWidth="1.8"
                fill="white"
              />
            </g>
          </g>
        ))}
      </svg>
    </div>
  );
}

function Similarity() {
  const [mode, choose] = useState(0),
    [point, select] = useState(0);
  const data = mode ? experiment.bySeed : experiment.similarity;
  const format = mode ? seed : person;
  const n = mode ? 4 : 14;
  return (
    <>
      <h3>Which tasks use similar sensor patterns?</h3>
      <p>
        Finger and position losses show the closest match. Across 14 participants their mean Pearson
        correlation is <strong>0.861</strong>. The average falls to <strong>0.632</strong> for finger and
        sequence.
      </p>
      <figure>
        <div className="tools">
          <Choice
            label="Similarity estimates"
            options={['14 participants', '4 seeds']}
            index={mode}
            set={(i) => {
              choose(i);
              select(0);
            }}
          />
          <DataSheet
            title="Task gradient similarity"
            headers={['Unit', 'Task pair', ...coeff]}
            rows={[experiment.similarity, experiment.bySeed].flatMap((a, t) =>
              ids(a[0][0].length).flatMap((i) =>
                a.map((pair, j) => [(t ? seed : person)(i), pairs[j], ...pair.map((r) => r[i].toFixed(7))]),
              ),
            )}
            source="Figure 6b · Tabulated gradient similarity coefficients"
          >
            The reported coefficients use the original gradient vectors. These values are independent of the
            colour estimates above.
          </DataSheet>
        </div>
        <div className="two-plots">
          {coeff.map((v, i) => (
            <PairPlot key={v} metric={i} point={point} select={select} data={data} />
          ))}
        </div>
        <div className="inspection">
          <IndexControl count={n} label="Inspect" format={format} index={point} change={select} />
          <div className="similarity-values">
            {pairs.map((pair, i) => (
              <span key={pair}>
                {pair}
                <b>
                  {data[i][0][point].toFixed(4)} · {data[i][1][point].toFixed(4)}
                </b>
              </span>
            ))}
          </div>
        </div>
        <Caption source="Figure 6b.">
          Both panels use the original tabulated coefficients. The readout lists Pearson r followed by
          cosine similarity. Each box spans the interquartile range. The line marks the median and whiskers
          show the full range. The two views summarize participants and training seeds separately.
        </Caption>
      </figure>
    </>
  );
}
export function Gradients(props: Sensitivity) {
  return (
    <Chapter
      id="gradients"
      title="How sensitive is each task to the input?"
      intro={
        <>
          The regional test perturbs entire groups of channels. A complementary measure asks how much each
          loss would change in response to a small change in the recorded signal.
        </>
      }
    >
      <MapPanels {...props} />
      <Similarity />
    </Chapter>
  );
}
