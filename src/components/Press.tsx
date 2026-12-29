import { ChartFigure, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { useEffect, useState } from 'react';
import groups from '../data/press.json';
import { Chapter, Choice, DataSheet, Grid, Icon, Range, pointerX, useWidth } from './UI';
import { clamp, fingers, ordinal, ids } from '../lib/metrics';

const time = (i: number, aligned: boolean) => (aligned ? (i - 5) * 40 + ' ms' : (i * 0.04).toFixed(2) + ' s');
export type PressSelection = {
  finger: number;
  pick: (n: number) => void;
  seq: number;
  setSeq: (n: number) => void;
};
export function Press({ finger, pick, seq, setSeq }: PressSelection) {
  const { tr, zh } = useTranslation();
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
  const category = tr(labels[label]);
  const tapName = zh ? `第 ${pos + 1} 次敲击` : `${ordinal[pos + 1]} tap`;
  const fingerName = tr(fingers[finger]);
  const small = w < 540;
  const left = 48,
    right = w - 9,
    bottom = small ? 198 : 236,
    top = 34;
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
  const ticks = aligned ? [0, 5, 10] : w < 430 ? [0, 50, 100, 135] : [0, 25, 50, 75, 100, 125];
  const displayTime = time(t, aligned);
  const read = (v: number) => v.toFixed(2) + '%';
  const prediction = read(pred[t][head][label]);
  const observed = read(truth[t][head][label]);
  const reading = [
    category,
    displayTime,
    tr('Mean probability') + ' ' + prediction,
    tr('Observed frequency') + ' ' + observed,
  ].join(zh ? '，' : ', ');
  return (
    <Chapter
      id="scores-demo"
      title="Finger tapping decoder"
      intro={tr(
        'In each trial, participants tapped once with each finger in a memorised order and rhythm. We compared predictions from successive windows with the recorded taps. When a finger changes position in the sequence, can the model identify both the finger and its new position?',
      )}
    >
      <ChartFigure>
        <div className="press-controls">
          <div className="press-trial">
            <div>
              <span>{zh ? '手指顺序' : 'Order'}</span>
              <Choice
                label="Recorded order"
                options={['A', 'B']}
                index={seq}
                set={(n) => {
                  reset();
                  setSeq(n);
                }}
              />
            </div>
            <div>
              <span>{zh ? '选择一次敲击' : 'Tracked tap'}</span>
              <div className="keys" role="group" aria-label={tr('Tracked press')}>
                {group.order.map((f, i) => (
                  <button
                    key={f}
                    aria-pressed={f === finger}
                    onClick={() => {
                      reset();
                      pick(f);
                    }}
                  >
                    <small>{i + 1}</small> {tr(fingers[f])}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <div className="press-view">
            <div>
              <span>{zh ? '时间轴' : 'Timeline'}</span>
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
            <div>
              <span>{zh ? '模型输出' : 'Model output'}</span>
              <Choice label="Prediction head" options={['Finger', 'Position']} index={head} set={setHead} />
            </div>
          </div>
        </div>
        <div className="signal-body">
          <div ref={ref} className="plot">
            <div className="press-heading">
              <div className="press-selection" aria-live="polite" aria-atomic="true">
                <strong>{head ? tapName : fingerName}</strong>
                <span>{head ? fingerName : tapName}</span>
              </div>
              <div className="press-legend">
                <span>
                  {tr(small ? 'Model' : 'Mean probability')} <b>{prediction}</b>
                </span>
                <span>
                  {tr(small ? 'Observed' : 'Observed frequency')} <b>{observed}</b>
                </span>
                <span>{small && !zh ? 'Others' : tr('Other predictions')}</span>
              </div>
            </div>
            <svg
              {...plotSize(bottom + 34)}
              className="scrub"
              data-plot="trace"
              data-playing={playing}
              aria-label={tr('Average predictions and observed label frequencies over time') + (zh ? '。' : '. ') + reading}
              role="img"
              onPointerMove={(e) => {
                if (!playing) move(Math.round(pointerX(e, left, right) * (width - 1)));
              }}
              onPointerDown={(e) => {
                play(false);
                move(Math.round(pointerX(e, left, right) * (width - 1)));
              }}
            >
              <Grid ticks={[0, 25, 50, 75, 100]} x={left} y={y} w={right} h={bottom} show={(n) => n + '%'} />
              {ticks.map((n) => (
                <text
                  key={n}
                  y={bottom + 21}
                  x={x(n)}
                  textAnchor={n === 0 ? 'start' : n === width - 1 ? 'end' : 'middle'}
                >
                  {time(n, aligned)}
                </text>
              ))}
              <g className="plot-traces">
                {ids(6)
                  .filter((c) => c !== label)
                  .map((c) => (
                    <polyline
                      key={c}
                      points={trace(pred, c)}
                      fill="none"
                      stroke="var(--chart-muted)"
                      strokeWidth="1.3"
                    />
                  ))}
                <polygon
                  points={left + ',' + bottom + ' ' + trace(pred, label) + ' ' + right + ',' + bottom}
                  fill="var(--chart-primary)"
                  opacity=".07"
                />
                <polyline
                  points={trace(truth, label)}
                  stroke="var(--chart-secondary)"
                  strokeWidth="2"
                  strokeDasharray="5 4"
                  fill="none"
                />
                <polyline
                  points={trace(pred, label)}
                  stroke="var(--chart-primary)"
                  strokeWidth="2.7"
                  strokeLinejoin="round"
                  fill="none"
                />
                <g className="trace-cursor" transform={`translate(${x(t)} 0)`}>
                  <line y1={22} y2={bottom} stroke="var(--ink)" />
                  {[pred, truth].map((z, i) => (
                    <circle
                      key={i}
                      cy={y(z[t][head][label])}
                      r={5}
                      fill={i ? 'var(--chart-secondary)' : 'var(--chart-primary)'}
                      stroke="var(--surface, white)"
                      strokeWidth={1.5}
                    />
                  ))}
                </g>
                <g className="trace-cursor" transform={`translate(${clamp(x(t), 36, w - 36)},0)`}>
                  <rect x="-36" width="72" height="22" rx="3" fill="var(--ink)" />
                  <text className="press-time" y="15" textAnchor="middle">
                    {displayTime}
                  </text>
                </g>
              </g>
            </svg>
            <div className="playbar">
              <button
                aria-label={playing ? tr('Pause playback') : tr('Play time course')}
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
                text={reading}
              />
            </div>
          </div>
          <div className="signal-data">
            <div className="press-heading">
              <strong id="press-table-title">
                {zh ? '当前时间' : 'Time'} <span className="num">{displayTime}</span>
              </strong>
              <DataSheet
                title={category + (zh ? '，顺序 ' : ', order ') + (seq ? 'B' : 'A')}
                source="Checkpoint inference. Aggregate values only"
                headers={['Window', 'Model (%)', 'Observed (%)', 'Trials']}
                rows={pred.map((v, i) => [
                  time(i, aligned),
                  v[head][label].toFixed(4),
                  truth[i][head][label].toFixed(4),
                  aligned ? group.trials : group.counts[i],
                ])}
              >
                {tr(
                  'Each trial contributes its recorded label and the softmax probability of the selected class. We average within each person, then weight people equally.',
                )}
              </DataSheet>
            </div>
            <table aria-labelledby="press-table-title">
              <thead>
                <tr>
                  <th scope="col">
                    <Term name={head ? 'Position' : 'Finger'} />
                  </th>
                  <th scope="col">
                    <Term name="Model" />
                  </th>
                  <th scope="col">
                    <Term name="Observed" />
                  </th>
                </tr>
              </thead>
              <tbody>
                {(head ? [1, 2, 3, 4, 5, 0] : [...group.order, 0]).map((c) => (
                  <tr key={c} className={c === label ? 'picked' : ''}>
                    <th scope="row">{tr(labels[c])}</th>
                    <td>{read(pred[t][head][c])}</td>
                    <td>{read(truth[t][head][c])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <figcaption>
          {zh
            ? `当前窗口包含 ${group.people} 位参与者的 ${aligned ? group.trials : group.counts[t]} 个试次。曲线分别表示模型的平均预测概率和实际标签的出现频率。`
            : `This window includes ${aligned ? group.trials : group.counts[t]} trials from ${group.people} participants. The curves compare mean predicted probabilities with observed label frequencies.`}
        </figcaption>
        <details>
          <summary>{zh ? '示例与时间轴' : 'Examples and time axis'}</summary>
          <p>
            {zh
              ? 'A 和 B 是从 99 个完整试次中选出的两种常见敲击顺序。每次敲击的标注区间从按键前 400 毫秒延伸至按键后 100 毫秒。我们以 40 毫秒为步长移动 500 毫秒的窗口。若重叠最多的标注区间覆盖窗口的比例达到 80%，则采用该次敲击的手指和位置标签，否则标为“未敲击”。'
              : 'We selected two common finger orders, A and B, from 99 complete trials. Each tap had a label interval from 400 ms before to 100 ms after the recorded button press. We moved a 500 ms window in 40 ms steps. The interval with the greatest overlap determined the finger and position labels if it covered at least 80% of the window. Otherwise, we labelled the window “no press”.'}
          </p>
          <p>
            {zh
              ? '按敲击对齐时，我们在每个试次中选取与该次敲击的标注区间重叠最多的窗口，将其起点记为 0 毫秒。'
              : 'To align trials to a tap, we selected the window with the greatest overlap with its label interval in each trial. The start of this window defines 0 ms.'}
          </p>
        </details>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '以无名指为例。在两种顺序的参考窗口中，无名指的平均预测概率均为最高。模型预测的敲击位置也与实际位置一致，在顺序 A 中为第三位，在顺序 B 中为第四位。接下来的对照实验检验位置监督能否提高手指识别准确率。'
          : 'In the reference window for the ring finger, the model assigned the highest mean probability to that finger in both orders. It also identified the correct position, third in A and fourth in B. We next tested whether training the model to predict position improved finger identification.'}
      </p>
    </Chapter>
  );
}
