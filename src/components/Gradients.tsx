import { ChartFigure, Term, labelProps } from './ChartHelp';
import { useChartColors } from '../lib/useChartColors';
import { useTranslation } from '../lib/language';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Chapter, Choice, DataSheet, useWidth } from './UI';
import { ids, heads, ink, mean, sd, person, signed, quantile, indexLabel } from '../lib/metrics';
import { Head, channelSlider, nearest } from './Helmet';
import { ParticipantWheel } from './ParticipantWheel';
import gradients from '../data/gradient.json';
import experiment from '../data/sensors.json';

const { positions, sensors, maps } = gradients;
// Keep keyboard navigation in the same order as the ablation map, including
// MRT27, which has no corresponding value in the published gradients.
const channels = experiment.channels.map(([name]) => String(name));
const tasks = ['Total', ...heads];
const pairedTasks = [
  ['Finger', 'Position'],
  ['Sequence', 'Position'],
  ['Finger', 'Sequence'],
];
const pairs = pairedTasks.map(([a, b]) => a + ' / ' + b.toLowerCase());
const coeff = ['Pearson r', 'Cosine similarity'];

function TaskPair({ index, svg = false }: { index: number; svg?: boolean }) {
  const { tr, zh } = useTranslation();
  const [a, b] = pairedTasks[index];
  const Label = svg ? 'tspan' : 'span';
  return (
    <>
      <Label {...labelProps(a, zh)}>{tr(a)}</Label> /{' '}
      <Label {...labelProps(b, zh)}>{tr(b.toLowerCase())}</Label>
    </>
  );
}

const read = (v: number | null) => (v == null ? 'Unavailable' : '≈ ' + signed(v));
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
function Field({ values, color }: { values: Uint8Array; color: ReturnType<typeof useChartColors> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const previous = useRef<HTMLCanvasElement>(null);
  const painted = useRef(false);
  const size = Math.sqrt(values.length);
  useLayoutEffect(() => {
    const ctx = ref.current!.getContext('2d')!;
    const overlay = previous.current!;
    // Keep the frame that is actually visible when the wheel moves again mid-fade.
    const fade = overlay.getAnimations()[0];
    if (painted.current && matchMedia('(prefers-reduced-motion: no-preference)').matches) {
      const snapshot = overlay.getContext('2d')!;
      snapshot.globalAlpha = fade?.effect?.getComputedTiming().progress ?? 1;
      if (snapshot.globalAlpha === 1) snapshot.clearRect(0, 0, size, size);
      snapshot.drawImage(ctx.canvas, 0, 0);
      overlay.animate({ opacity: [1, 0] }, { duration: 330, easing: 'cubic-bezier(.22,.65,.3,1)' });
    }
    fade?.cancel();
    const img = ctx.createImageData(size, size);
    for (let i = 0; i < values.length; i++) {
      const bin = values[i];
      if (!bin) continue;
      img.data.set(color((bin + 0.5) / 256).channels, 4 * i);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    painted.current = true;
  }, [values, size, color]);
  return (
    <div className="scalar-field" aria-hidden>
      <canvas ref={ref} width={size} height={size} />
      <canvas ref={previous} width={size} height={size} />
    </div>
  );
}
type Sensitivity = { channel: string; locate: (channel: string) => void };
function MapPanels({ channel, locate }: Sensitivity) {
  const { tr, zh } = useTranslation();
  const color = useChartColors('signed');
  const [map, select] = useState(2),
    [dots, show] = useState(0),
    [near, ready] = useState(false);
  const [field, draw] = useState<Uint8Array[] | null>(null);
  const [fallback, unsupported] = useState(false);
  const fig = useRef<HTMLElement>(null);
  const index = sensors.indexOf(channel);
  const slider = channelSlider(channels.indexOf(channel), channels.length, (i) => locate(channels[i]));
  const layers = maps[map];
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
    if (!near || dots || fallback) return;
    // Leave all four current canvases in place until the next set has decoded.
    let valid = true;
    import('../data/fields.json')
      .then((mod) => decode(mod.default, map))
      .then((values) => {
        if (valid) draw(values);
      })
      .catch(() => {
        if (valid) {
          draw(null);
          unsupported(true);
        }
      });
    return () => {
      valid = false;
    };
  }, [map, near, dots, fallback]);
  function pick(el: SVGSVGElement, cx: number, cy: number) {
    const i = nearest(el, cx, cy, positions, 0.12);
    if (i >= 0) locate(sensors[i]);
  }
  const limit = layers.flat().filter((x) => x === null).length;
  return (
    <ChartFigure ref={fig}>
      <div className="tools">
        <ParticipantWheel count={maps.length} index={map} change={select} />
        {!fallback && (
          <Choice
            label="Display gradients"
            options={['Field', 'Sensors']}
            index={dots}
            set={(mode) => {
              if (mode) draw(null);
              show(mode);
            }}
          />
        )}
        <DataSheet
          title={tr('Participant') + ' ' + indexLabel(map) + ' ' + tr('Approximate z scores')}
          headers={['Channel', ...tasks]}
          rows={sensors.map((s, i) => [s, ...layers.map((row) => read(row[i]))])}
          source="Supplement. Sensor-level task-loss gradient maps, registered to the 272 displayed channels"
        >
          {tr(
            'Estimates are read from the plotted colour field at each sensor position. A missing value indicates that the colour could not be matched reliably.',
          )}
        </DataSheet>
      </div>
      <div className="maps">
        {layers.map((values, i) => (
          <div key={i}>
            <b>
              <Term name={tasks[i]} />
            </b>
            <div className="head-map" data-plot="map">
              {field && <Field values={field[i]} color={color} />}
              <svg
                className="helmet scrub"
                viewBox="-120 -121 240 234"
                {...slider}
                aria-valuetext={channel + (zh ? '，' : ', ') + (index < 0 ? tr('Omitted') : tr(read(values[index])))}
                aria-label={
                  zh
                    ? `${tr(tasks[i])}${i ? '识别损失' : ''}对 272 个脑磁图传感器信号变化的敏感度`
                    : `${tasks[i]} loss sensitivity at 272 MEG sensors.`
                }
                onPointerMove={(e) => {
                  if (e.pointerType === 'mouse') pick(e.currentTarget, e.clientX, e.clientY);
                }}
                onClick={(e) => pick(e.currentTarget, e.clientX, e.clientY)}
              >
                <Head />
                <g className="map-sensors">
                  {positions.map(([x, y], j) => {
                    const v = values[j];
                    return v == null ? (
                      <path
                        key={j}
                        data-channel={sensors[j]}
                        d={'M' + (100 * x - 2) + ' ' + (100 * y - 2) + 'l4 4m0-4-4 4'}
                        stroke="#47566b"
                        strokeWidth="1.3"
                      />
                    ) : (
                      <circle
                        key={j}
                        data-channel={sensors[j]}
                        cx={x * 100}
                        cy={y * 100}
                        r={field ? 0.91 : 3.48}
                        fill={field ? '#283653' : color((v + 6) / 12).style.background}
                        opacity={field ? 0.64 : 1}
                        stroke={field ? 'none' : '#445170'}
                        strokeWidth=".45"
                      />
                    );
                  })}
                  {index !== -1 && (
                    <g
                      className="point-cursor"
                      pointerEvents="none"
                      transform={
                        'translate(' + positions[index][0] * 100 + ' ' + positions[index][1] * 100 + ')'
                      }
                    >
                      <circle r="6.3" fill="none" stroke="white" strokeWidth="4" />
                      <circle r="6.3" fill="none" stroke="#111723" strokeWidth="2" />
                    </g>
                  )}
                </g>
              </svg>
            </div>
            <span>{index < 0 ? tr('Omitted') : tr(read(values[index]))}</span>
          </div>
        ))}
      </div>
      <div className="map-scale">
        <span>−6</span>
        <div style={{ background: 'var(--chart-signed)' }} />
        <span>+6 z</span>
      </div>
      <div className="inspection gradient-inspection">
        <span>
          {tr('Channel')} <b className="channel-id">{channel}</b>
        </span>
        <div>
          <span aria-hidden={index >= 0}>{tr('MRT27 is omitted from the published gradient maps.')}</span>
          <span aria-hidden={index < 0}>
            {zh
              ? `从图中估算的 1,088 个数值中有 ${limit} 个缺失（×）`
              : `${limit} of 1,088 estimates missing (×)`}
          </span>
        </div>
        <a className="text-link" href="#sensors">
          {tr('Locate on helmet')}
        </a>
      </div>
      <figcaption>
        {zh
          ? '选择一个传感器，可比较四张图中同一通道的结果。颜色表示标准化后的相对敏感度，读数为近似值。'
          : 'Select a sensor to compare the same channel across all four maps. Colour indicates standardised relative sensitivity. Values are approximate.'}
      </figcaption>
    </ChartFigure>
  );
}
function PairPlot({ metric, point, data }: { metric: number; point: number; data: number[][][] }) {
  const { tr, zh } = useTranslation();
  const [ref, w, plotSize] = useWidth(420);
  const rows = data.map((pair) => pair[metric]);
  const x = (v: number) => 14 + ((w - 28) * (v - 0.3)) / 0.7;
  const lanes = [0, 6, -6, 12, -12, 4, -4, 9, -9, 2, -2, 8, -8, 0];
  const pitch = 69;
  const cyFor = (row: number) => row * pitch + 43;
  const ticks = w > 380 ? [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] : [0.3, 0.5, 0.7, 0.9, 1];
  return (
    <div className="plot" ref={ref}>
      <div className="pair">
        <b style={{ color: ink[2 - metric] }}>
          <Term name={coeff[metric]} />
        </b>
        <span>
          <Term name="SD">{tr('Mean ± SD')}</Term>
        </span>
      </div>
      <svg
        data-plot="intervals"
        {...plotSize(3 * pitch + 24)}
        role="img"
        aria-label={zh ? '三组任务梯度之间的' + tr(coeff[metric]) : coeff[metric] + ' for three pairs of task gradients.'}
      >
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={3 * pitch + 18} textAnchor="middle">
            {t.toFixed(1)}
          </text>
        ))}
        {rows.map((r, j) => (
          <g key={j} transform={'translate(0 ' + cyFor(j) + ')'}>
            <text y={-26} x={1} fontWeight={580} fill="var(--text)">
              <TaskPair index={j} svg />
            </text>
            <text y={-26} x={w - 1} textAnchor="end">
              {mean(r).toFixed(3)} ± {sd(r).toFixed(3)}
            </text>
            {ticks.map((t) => (
              <line key={t} x1={x(t)} x2={x(t)} y1={-18} y2={18} stroke="var(--rule, #e1e6ef)" />
            ))}
            <g className="plot-interval" stroke={ink[2 - metric]} fill={ink[2 - metric]}>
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
                <circle key={i} cx={x(v)} cy={lanes[i]} r="3.3" stroke="white" fillOpacity=".72" />
              ))}
              <circle
                className="point-cursor"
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
  const { tr, zh } = useTranslation();
  const [point, select] = useState(0);
  const data = experiment.similarity;
  const seedSummary = experiment.bySeed.map((pair) =>
    pair.map((r) => mean(r).toFixed(3) + ' ± ' + sd(r).toFixed(3)),
  );
  return (
    <>
      <h3 id="similarity">{tr('Similarity across tasks')}</h3>
      <p>
        {zh
          ? '我们先对每位参与者的三个任务梯度分布进行两两比较，再对 14 位参与者的结果取平均。手指与位置的平均皮尔逊相关系数最高（0.861），其次为手指与序列（0.632）和位置与序列（0.592）。按余弦相似度排序，结果一致。'
          : 'We compared the three pairs of task gradients for each participant, then averaged the results across all 14 participants. Mean Pearson correlation was highest for finger and position (0.861), followed by finger and sequence (0.632) and position and sequence (0.592). Cosine similarity yielded the same ordering.'}
      </p>
      <ChartFigure>
        <div className="tools">
          <b>{tr('14 participants')}</b>
          <DataSheet
            title="Task gradient similarity"
            headers={['Unit', 'Task pair', ...coeff]}
            rows={[
              ...ids(14).flatMap((i) =>
                data.map((pair, j) => [person(i), pairs[j], ...pair.map((r) => r[i].toFixed(7))]),
              ),
              ...seedSummary.map((stats, j) => ['Mean ± SD across seeds', pairs[j], ...stats]),
            ]}
            source="Gradient similarity coefficients"
          >
            {tr(
              'The reported coefficients use the original gradient vectors. These values are independent of the colour estimates above.',
            )}
          </DataSheet>
        </div>
        <div className="two-plots">
          {coeff.map((v, i) => (
            <PairPlot key={v} metric={i} point={point} data={data} />
          ))}
        </div>
        <div className="inspection similarity-inspection">
          <ParticipantWheel count={14} index={point} change={select} />
          <div className="similarity-values">
            {pairs.map((pair, i) => (
              <span key={pair}>
                <TaskPair index={i} />
                <b>
                  {data[i][0][point].toFixed(4)} / {data[i][1][point].toFixed(4)}
                </b>
              </span>
            ))}
          </div>
        </div>
        <details>
          <summary>{tr('Mean ± SD across four random seeds')}</summary>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>{tr('Task pair')}</th>
                  {coeff.map((label) => (
                    <th key={label}>{tr(label)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {seedSummary.map((stats, j) => (
                  <tr key={pairs[j]}>
                    <th>
                      <TaskPair index={j} />
                    </th>
                    {stats.map((value, i) => (
                      <td key={i}>{tr(value)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
        <figcaption>
          {zh
            ? '每个点代表一位参与者。下方依次列出所选参与者的皮尔逊相关系数和余弦相似度。'
            : 'Each point represents one participant. The values below show the selected participant’s Pearson correlation followed by cosine similarity.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '手指识别和位置识别对相似的信号变化敏感，这可能解释了位置监督为何有助于提高手指识别准确率。划分分支主要改变了特征的组织方式。每个分支最易解码的都是它所负责的标签，同时也保留了其他任务的部分信息。'
          : 'Finger and position decoding were sensitive to similar changes in the MEG signal. This overlap may help explain why supervision on tap position improved finger identification. Splitting the representation mainly changed how the model organised its features. Each branch encoded its own label most clearly while retaining some information about the other tasks.'}
      </p>
    </>
  );
}
export function Gradients(props: Sensitivity) {
  const { tr } = useTranslation();
  return (
    <Chapter
      id="gradients"
      title="Task gradients"
      intro={tr(
        'Finger and position decoding both depend on the left central region, but they may rely on different channels within it. We computed the gradient of each task’s loss with respect to the input signal to estimate sensitivity to small changes in each channel. Positive values indicate sensitivity above the mean across channels for that task.',
      )}
    >
      <MapPanels {...props} />
      <Similarity />
    </Chapter>
  );
}
