import { ChartFigure, Significance, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { type CSSProperties, useState } from 'react';
import { Chapter, Choice, DataSheet, trackRow, useWidth } from './UI';
import { ParticipantWheel } from './ParticipantWheel';
import { heads, headInk, ids, mean, sd, signed, person } from '../lib/metrics';
import experiment from '../data/sensors.json';
import { Gradients } from './Gradients';
import { Head, channelSlider, nearest } from './Helmet';

const { regions } = experiment;
const channels = experiment.channels as [string, number, number, number][];
const labels = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital'];
const names = regions.map((_, i) => (i < 5 ? 'Left ' : 'Right ') + labels[i % 5].toLowerCase());
const positions = channels.map(([, x, y]) => [x / 0.475, -y / 0.475]);
const n = regions.map((_, i) => channels.filter((c) => c[3] === i).length);
const regionHeadings = [
  ...names.map((name, id) => ({ id, name, count: n[id] })),
  { id: -1, name: 'Midline', count: channels.filter((c) => c[3] < 0).length },
];
const estimates = regions.map((row) => row.map(({ points }) => mean(points)));

type RegionProps = { sensor: number; metric: number; locate: (i: number) => void };
function RegionMap({ sensor, metric, locate }: RegionProps) {
  const { tr, zh } = useTranslation();
  const [channel, , , selected] = channels[sensor];
  const region = selected >= 0 ? tr(names[selected]) : tr('Midline');
  const change = selected >= 0 ? signed(estimates[selected][metric]) + ' pp' : tr('Not tested');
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
      <div className="region-heading">
        {regionHeadings.map(({ id, name, count }) => (
          <div key={id} className="pair" aria-hidden={id !== selected}>
            <b>{tr(name)}</b>
            <span>
              {count} {tr('channels')}
            </span>
          </div>
        ))}
      </div>
      <svg
        viewBox="-120 -121 240 234"
        className="helmet scrub"
        data-plot="map"
        {...channelSlider(sensor, channels.length, locate)}
        aria-valuetext={[channel, region, change].join(zh ? '，' : ', ')}
        aria-label={tr(
          'Top view of 273 MEG channels coloured by the effect of replacing a complete sensor group.',
        )}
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
        <g className="map-sensors">
          {positions.map(([x, y], i) => {
            const area = channels[i][3];
            return (
              <circle
                key={i}
                data-channel={channels[i][0]}
                cx={x * 100}
                cy={y * 100}
                r={3.25}
                fill={fill(area)}
                stroke="var(--ink)"
                strokeOpacity={selected === area ? 1 : 0}
                strokeWidth=".75"
              />
            );
          })}
          <circle
            className="point-cursor"
            cx={positions[sensor][0] * 100}
            cy={positions[sensor][1] * 100}
            r="5.4"
            fill="none"
            stroke="var(--ink)"
            strokeWidth={1.6}
            pointerEvents="none"
          />
        </g>
      </svg>
      <div className="sensor-axis">
        <span>−{max} pp</span>
        <i style={{ background: 'linear-gradient(to right,' + end + ',#eef4fd)' }} />
        <span>0</span>
      </div>
      <div className="region-key">
        <span>
          {tr('Channel')} <b className="channel-id">{channel}</b>
        </span>
        <strong style={{ color: selected >= 0 ? end : undefined }}>{change}</strong>
      </div>
      <p className="figure-note">
        {zh
          ? '数值表示同时替换所选分区内全部通道信号后，准确率相对于原始输入的变化。灰色的中线通道未纳入测试。'
          : 'Values show the change in accuracy after replacing all signals in the selected region. Grey midline channels were excluded from the analysis.'}
      </p>
    </div>
  );
}

type EffectsProps = {
  metric: number;
  point: number;
  active: number;
  choose: (region: number) => void;
};
function Effects({ metric, point, active, choose }: EffectsProps) {
  const { tr } = useTranslation();
  const [ref, w, plotSize] = useWidth(330);
  const ticks = metric === 1 ? [-5, -4, -3, -2, -1, 0, 1] : [-24, -18, -12, -6, 0];
  const x = (v: number) => 12 + ((w - 24) * (v - ticks[0])) / (ticks.at(-1)! - ticks[0]);
  const jitter = [0, 5, -5, 10, -10, 3, -3, 8, -8, 0, 5, -5, 10, -10];
  const color = headInk[metric];
  return (
    <div className="effects row-track" data-plot="intervals">
      <div className="effect-row effect-title">
        <span>{tr('Region')}</span>
        <span>
          <Term name="Accuracy change (pp)" />
        </span>
        <span>{tr('Mean')}</span>
        <span>
          <Term name="Significance" />
        </span>
      </div>
      {regions.map((row, i) => {
        const { points, q } = row[metric];
        const m = estimates[i][metric],
          s = sd(points);
        return (
          <button
            key={i}
            className="effect-row"
            style={{ '--row': i } as CSSProperties}
            aria-pressed={i === active}
            onClick={() => choose(i)}
            onPointerEnter={(e) => {
              trackRow(e);
              if (e.pointerType === 'mouse') choose(i);
            }}
          >
            <span>{tr(names[i])}</span>
            <svg {...plotSize(32)} aria-hidden>
              {ticks.map((t) => (
                <line
                  key={t}
                  x1={x(t)}
                  x2={x(t)}
                  y2={32}
                  stroke={t === 0 ? '#acb6c8' : 'var(--rule, #e5eaf3)'}
                />
              ))}
              <g className="plot-interval">
                {points.map((v, j) => (
                  <circle cx={x(v)} cy={16 + jitter[j]} r={2.65} fill={color} key={j} fillOpacity=".53" />
                ))}
                <path d={'M' + x(m - s) + ' 16H' + x(m + s)} stroke={color} strokeWidth="2" />
                <path d={'M' + x(m) + ' 11l4 5-4 5-4-5z'} fill={color} />
                <circle
                  className="point-cursor"
                  cx={x(points[point])}
                  cy={16 + jitter[point]}
                  r="4"
                  fill="white"
                  stroke="var(--soft, #192240)"
                  strokeWidth="1.8"
                />
              </g>
            </svg>
            <b>{signed(m)}</b>
            <Significance value={q} embedded />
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
  const { tr, zh } = useTranslation();
  const [metric, read] = useState(0),
    [point, inspect] = useState(0);
  const active = channels[sensor][3];
  const region = regions[active]?.[metric];
  return (
    <Chapter
      id="sensors"
      title="Regional sensor ablation"
      intro={tr(
        'The finger and position branches retain some of the same information. Do both tasks also depend on the same MEG channels? We held the model parameters fixed and replaced the signals in one sensor region at a time with noise matched to their mean and variance. We then measured the change in accuracy for each task.',
      )}
    >
      <ChartFigure>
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
            source="Participant-level ablation records and CTF channel coordinates"
          >
            {tr(
              'Each change is the difference in accuracy between the altered and original inputs. Each participant’s score averages 20 evaluations across four random seeds and five folds.',
            )}
          </DataSheet>
        </div>
        <div className="ablation-grid">
          <RegionMap sensor={sensor} metric={metric} locate={locate} />
          <Effects
            active={active}
            point={point}
            metric={metric}
            choose={(i) => {
              if (i !== active) locate(channels.findIndex((c) => c[3] === i));
            }}
          />
        </div>
        <div className="inspection sensor-inspection">
          <ParticipantWheel count={14} index={point} change={inspect} />
          <div className="sensor-values">
            <div>
              <b>
                <Term name={heads[metric]} />　{region ? tr(names[active]) : tr('Midline')}
              </b>
              <strong>{region ? signed(region.points[point], 3) + ' pp' : '—'}</strong>
            </div>
            <div>
              <span>
                <Term name="SD">{tr('Mean ± SD')}</Term>
              </span>
              <strong>
                {region
                  ? signed(estimates[active][metric]) + ' ± ' + sd(region.points).toFixed(2) + ' pp'
                  : '—'}
              </strong>
            </div>
          </div>
        </div>
        <figcaption>
          {zh
            ? '左图为头盔俯视图，鼻尖朝上。菱形表示 14 位参与者的均值，空心圆表示所选参与者的结果。横轴范围随任务而变。'
            : 'The sensor map shows the helmet from above, with the nose at the top. Diamonds show the mean across 14 participants. Open circles mark the selected participant’s scores. The horizontal scale varies by task.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh ? (
          <>
            替换左中央区 24 个通道的信号后，手指识别和位置识别的准确率分别下降 <strong>14.81 和 12.54 个百分点</strong>，降幅均为各分区中最大。序列识别准确率下降了 1.40 个百分点。参与者均用右手敲击，左侧信号受干扰时准确率降幅更大，这与运动的对侧控制相符。仅凭传感器位置无法确定脑内活动的来源。
          </>
        ) : (
          <>
            Replacing the signals from the 24 left central channels produced the largest drops in finger
            and position accuracy (<strong>14.81 and 12.54 percentage points</strong>, respectively).
            Sequence accuracy fell by 1.40 points. Participants tapped with their right hand, so the
            larger effect on the left is consistent with contralateral motor control. Sensor positions
            alone cannot locate the source of activity in the brain.
          </>
        )}
      </p>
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
