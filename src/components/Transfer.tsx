import { ChartFigure, Significance, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { useState } from 'react';
import experiments from '../data/transfer.json';
import { arms, ink, ids, indexLabel, mean, sem, person, signed, quantile, closest } from '../lib/metrics';
import { Chapter, Choice, DataSheet, Grid, useWidth } from './UI';
import { ParticipantId, ParticipantWheel } from './ParticipantWheel';

const trials = [0, 1, 3, 5, 10, 15, 20, 25, 30];
const modes = ['Adapter only', 'Full fine-tuning'];
const conditions = ['New order', 'New timing', 'New pairing'];
const names = [...trials.map((n) => 'K = ' + n), ...conditions];

// The gaps illustrate two rhythms, not measured tap times.
const rhythms = [
  { id: 1, taps: [4, 17, 50, 63, 96] },
  { id: 2, taps: [4, 37, 50, 83, 96] },
];
// Hold out one order, one rhythm or just their pairing, respectively.
const exampleTests = [['B1', 'B2'], ['A2', 'B2'], ['B2']];

function SequenceSplit({ test, select }: { test: number; select: (index: number) => void }) {
  const { zh } = useTranslation();
  const examples = zh
    ? [
        '顺序 A 的试次划入训练集，顺序 B 的试次划入测试集。两组均包含节奏 1 和节奏 2。',
        '节奏 1 下的试次划入训练集，节奏 2 下的试次划入测试集。两组均包含顺序 A 和顺序 B。',
        '将顺序 B 与节奏 2 配对的试次划入测试集，其余三种组合的试次划入训练集。',
      ]
    : [
        'For each rhythm, trials with order A form the training set and trials with order B form the test set.',
        'For each finger order, trials with rhythm 1 form the training set and trials with rhythm 2 form the test set.',
        'Trials pairing order B with rhythm 2 form the test set. Trials from the other three combinations form the training set.',
      ];
  const trainLabel = zh ? '训练集' : 'Training set';
  const testLabel = zh ? '测试集' : 'Test set';
  return (
    <div className="sequence-split">
      <div>
        <Choice label="Unseen context" options={conditions} index={test} set={select} />
        <div className="split-explanation" aria-live="polite" aria-atomic="true">
          {examples.map((text, i) => (
            <span key={conditions[i]} aria-hidden={i !== test}>
              {text}
            </span>
          ))}
        </div>
      </div>
      <table aria-label={zh ? '训练集和测试集划分示例' : 'Example training and test split'}>
        <thead>
          <tr>
            <th>{zh ? '示例' : 'Example'}</th>
            {rhythms.map(({ id, taps }) => (
              <th key={id} scope="col">
                {zh ? '节奏' : 'Rhythm'} {id}
                <svg viewBox="0 0 100 8" aria-hidden="true">
                  <path d="M4 4H96" stroke="currentColor" strokeOpacity=".45" />
                  {taps.map((x) => (
                    <circle key={x} cx={x} cy="4" r="3.5" fill="currentColor" />
                  ))}
                </svg>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {['A', 'B'].map((order) => (
            <tr key={order}>
              <th scope="row">
                {zh ? '顺序' : 'Order'} {order}
              </th>
              {rhythms.map(({ id }) => {
                const isTest = exampleTests[test].includes(order + id);
                return (
                  <td key={id} data-held-out={isTest}>
                    {isTest ? testLabel : trainLabel}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TrialCount({ index }: { index: number }) {
  const { tr, zh } = useTranslation();
  const k = trials[index];
  const example =
    k === 0
      ? zh
        ? 'K = 0 时，模型未经适配，直接在新参与者的数据上测试。'
        : 'At K = 0, the model is tested on the new participant without adaptation.'
      : zh
        ? `K = ${k} 时，4 个序列共使用 ${4 * k} 个试次进行适配，其余试次用于测试。`
        : `At K = ${k}, adaptation uses ${4 * k} trials across the four sequences. The remaining trials form the test set.`;
  const definition = zh
    ? 'K 表示每个序列用于模型适配的带标签试次数，所有试次均来自新参与者。'
    : 'K is the number of labelled trials per sequence used to adapt the model to a new participant. ';
  return (
    <Term name="Trials per sequence" description={definition + example}>
      {tr('Trials per sequence')} <b>{names[index]}</b>
    </Term>
  );
}
// Order follows the three corrected q values for each adaptation strategy.
const comparisons = [
  { label: 'Shared − target only', from: 0, to: 1 },
  { label: 'Split − shared', from: 1, to: 2 },
  { label: 'Split − target only', from: 0, to: 2 },
];

function ModelLegend() {
  const { tr, zh } = useTranslation();
  const notes = zh
    ? [
        '仅用手指标签训练模型，不使用序列和位置标签。',
        '共享模型用同一组特征预测手指、敲击位置和序列。',
        '分支模型将编码后的特征分成三组，分别预测手指、敲击位置和序列。',
      ]
    : [
        'The model learns finger identity alone, without sequence or position labels.',
        'The shared model uses the same features to predict the finger, position and sequence.',
        'The split model assigns separate groups of features to finger, position and sequence prediction.',
      ];
  return (
    <div className="legend">
      {arms.map((label, i) => (
        <button type="button" key={label} aria-description={notes[i]}>
          <i style={{ background: ink[i] }} />
          {tr(label)}
        </button>
      ))}
    </div>
  );
}
const stats = experiments.map((mode) =>
  mode.map(({ points }) => {
    const gain = points.map((a) => a.map((v, i) => v - points[0][i]));
    return [points, gain].map((rows) => rows.map((r) => ({ m: mean(r), s: sem(r), points: r })));
  }),
);
const estimate = (m: number, s: number) => m.toFixed(2) + ' ± ' + s.toFixed(2);

function Source({ unseen = false }: { unseen?: boolean }) {
  const { tr } = useTranslation();
  const which = unseen ? [9, 10, 11] : ids(9);
  return (
    <DataSheet
      title={unseen ? tr('Unseen contexts') : tr('Adaptation per sequence')}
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
      source="Held-out participant records"
    >
      {tr(
        'Finger identification accuracy (%). Each value is the mean across three random seeds for a participant whose data were excluded from pretraining.',
      )}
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
  const { tr, zh } = useTranslation();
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
        <b>
          <Term name={modes[mode]} />
        </b>
        <span>
          <Term name={delta ? 'Gain over target only' : 'Finger'}>
            {delta ? tr('Gain vs. target only (pp)') : tr('Finger accuracy (%)')}
          </Term>
        </span>
      </div>
      <svg
        {...plotSize(bottom + 34)}
        className="scrub"
        data-plot="trace"
        role="slider"
        tabIndex={0}
        aria-valuemin={0}
        aria-valuemax={trials.length - 1}
        aria-valuenow={index}
        aria-valuetext={tr('Trials per sequence') + (zh ? '，' : ', ') + names[index]}
        aria-label={
          zh
            ? `${tr(modes[mode])}，九种适配试次数下${individual ? '参与者 ' + indexLabel(subject) + ' 的结果' : '的均值和标准误'}`
            : `${modes[mode]}. ${individual ? 'Participant ' + indexLabel(subject) : 'Mean and standard error'} over nine trial counts.`
        }
        onKeyDown={(e) => {
          const last = trials.length - 1;
          const keys: Record<string, number> = {
            ArrowLeft: index - 1,
            ArrowDown: index - 1,
            ArrowRight: index + 1,
            ArrowUp: index + 1,
            Home: 0,
            End: last,
          };
          if (!Object.hasOwn(keys, e.key)) return;
          e.preventDefault();
          set(Math.max(0, Math.min(last, keys[e.key])));
        }}
        onClick={(e) => pick(e.clientX - e.currentTarget.getBoundingClientRect().left)}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse' || e.buttons)
            pick(e.clientX - e.currentTarget.getBoundingClientRect().left);
        }}
      >
        <Grid ticks={ticks} x={left} y={y} w={right} h={bottom} />
        <g className="plot-traces">
          <rect
            x={x(index) - 14}
            y={top}
            width={28}
            height={bottom - top}
            fill="var(--chart-primary)"
            opacity=".08"
          />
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
        </g>
        {trials.map((k, i) => (
          <text
            key={k}
            x={x(i)}
            y={bottom + 22}
            fill={i === index ? 'var(--chart-primary)' : undefined}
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
  const { tr, zh } = useTranslation();
  const notes = zh
    ? [
        '在共享模型中加入序列和位置监督后，手指识别准确率相对于仅训练主任务时的变化。',
        '训练目标不变时，将共享特征划分为三个分支所带来的手指识别准确率变化。',
        '分支模型与仅主任务模型的手指识别准确率之差，反映辅助监督和分支划分的共同影响。',
      ]
    : [
        'Change in finger accuracy when the shared model adds sequence and position supervision to the finger task.',
        'Change in finger accuracy when features are split across branches with all three training objectives held fixed.',
        'Change in finger accuracy from the target-only model to the split model, combining auxiliary supervision and separate branches.',
      ];
  return (
    <div className="comparison">
      <div className="measurement">
        <table aria-label={tr(names[test])}>
          <thead>
            <tr>
              <th scope="col">
                <Term name="Mean ± SEM" />
              </th>
              {modes.map((mode) => (
                <th scope="col" key={mode}>
                  {tr(mode)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {arms.map((v, i) => (
              <tr key={i}>
                <th scope="row">
                  <i className="dot" style={{ background: ink[i] }} />
                  {tr(v)}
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
        <table>
          <thead>
            <tr>
              <th scope="col">{tr('Paired test')}</th>
              {modes.map((mode) => (
                <th scope="col" key={mode}>
                  {tr(mode)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {comparisons.map(({ label, from, to }, pair) => (
              <tr key={label}>
                <th scope="row">
                  <button type="button" aria-description={notes[pair]}>
                    {tr(label)}
                  </button>
                </th>
                {modes.map((mode, j) => {
                  const results = stats[j][test][0];
                  return (
                    <td key={mode}>
                      <strong>{signed(results[to].m - results[from].m)} pp</strong>
                      <Significance value={experiments[j][test].q[pair]} />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
type ContextProps = {
  mode: number;
  test: number;
  point: number;
  pick: (i: number, arm: number, mode: number) => void;
};
function NewContext({ mode, test, point, pick }: ContextProps) {
  const { tr, zh } = useTranslation();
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
        k,
      })),
    ),
  );
  function inspect(el: SVGSVGElement, clientX: number) {
    const position = clientX - el.getBoundingClientRect().left;
    const condition = closest(
      values.map((_, j) => x(j, 1)),
      position,
    );
    const model = closest(
      arms.map((_, k) => x(condition, k)),
      position,
    );
    pick(condition, model, mode);
  }
  return (
    <div ref={ref} className="plot curve">
      <div className="pair">
        <b>
          <Term name={modes[mode]} />
        </b>
        <span>
          <Term name="Finger">{tr('Finger accuracy (%)')}</Term>
        </span>
      </div>
      <svg
        {...plotSize(bottom + 37)}
        role="img"
        data-plot="boxes"
        className="scrub"
        aria-label={zh ? tr(modes[mode]) + '在三种新序列条件下的准确率' : modes[mode] + ' accuracy for three types of unseen sequence'}
        onClick={(e) => inspect(e.currentTarget, e.clientX)}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') inspect(e.currentTarget, e.clientX);
        }}
      >
        <rect
          x={left + test * group}
          y={top}
          width={group}
          height={bottom - top}
          fill="var(--hover, #f4f7ff)"
        />
        <Grid ticks={[20, 30, 40, 50, 60]} x={left} y={y} w={right} h={bottom} />
        {values.map(({ points }, j) => (
          <g key={j} className="box-set">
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
            <path
              className="point-cursor"
              d={'M' + points.map((v, k) => x(j, k) + ',' + y(v[point])).join(' ')}
              fill="none"
              stroke="var(--soft, #11141c)"
              strokeWidth="1.2"
            />
            <text
              x={x(j, 1)}
              y={bottom + 24}
              fontWeight={test === j ? 700 : 500}
              fill={test === j ? 'var(--chart-primary)' : undefined}
              textAnchor="middle"
            >
              {w < 360 ? [tr('Order'), tr('Timing'), tr('Pairing')][j] : tr(conditions[j])}
            </text>
          </g>
        ))}
        <g className="box-dots">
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
                className="point-cursor"
                cx={x(j, k)}
                cy={y(r[point])}
                r="4"
                fill={ink[k]}
                stroke="white"
                strokeWidth="1.5"
              />
            )),
          )}
        </g>
      </svg>
    </div>
  );
}
function Scores({
  test,
  subject,
  view = 0,
  focus,
}: {
  test: number;
  subject: number;
  view?: number;
  focus?: number[];
}) {
  const { tr, zh } = useTranslation();
  return (
    <div className="subject-scores">
      {modes.map((m, i) => (
        <div key={m}>
          <b>
            {tr(m)}
            {subject < 0 ? (
              zh ? '（均值）' : ' (mean)'
            ) : (
              <>
                {' '}<span className="sr-only">{tr('Participant')} </span>
                <ParticipantId index={subject} />
              </>
            )}
          </b>
          {stats[i][test][view].map(({ points, m }, a) => {
            const value = subject < 0 ? m : points[subject];
            return (
              <span key={a} className={focus?.[0] === i && focus[1] === a ? 'is-picked' : undefined}>
                {tr(arms[a])}
                <strong>{view ? signed(value).padStart(5, '\u2007') + ' pp' : value.toFixed(2) + '%'}</strong>
              </span>
            );
          })}
        </div>
      ))}
    </div>
  );
}

export function Transfer() {
  const { tr, zh } = useTranslation();
  const [k, pick] = useState(3),
    [view, show] = useState(0),
    [subject, choose] = useState(0);
  const [test, select] = useState(0),
    [personId, inspect] = useState(0),
    [focus, highlight] = useState([0, 2]);
  return (
    <Chapter
      id="analysis"
      title="Transfer to new participants"
      intro={tr(
        'Removing the participant adapter caused the largest drop in finger identification accuracy. For a new participant, how does updating only the adapter compare with fine-tuning the entire network? We trained on data from 13 participants and compared the two approaches using labelled trials from the remaining participant.',
      )}
    >
      <ChartFigure className="transfer-figure">
        <div className="tools">
          <ModelLegend />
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
          <TrialCount index={k} />
          <ParticipantWheel kind="curve" count={15} index={subject} change={choose} />
          <Source />
        </div>
        <Scores test={k} subject={subject - 1} view={view} />
        <Tally test={k} />
        <figcaption>
          {zh
            ? '横轴等距排列各档试次数。误差线表示 14 位参与者平均准确率的标准误。'
            : 'Trial counts are evenly spaced on the horizontal axis. Error bars show the standard error of the mean across 14 participants.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh ? (
          <>
            用 13 位参与者的数据训练主干网络时，各折的验证准确率较为稳定，与使用全部 14 人的数据训练时相近。适配后的准确率则因人而异。未经适配时，分支模型的准确率为 16.68%，接近在六个类别（五根手指和“未敲击”）中随机猜测的水平。每个序列提供 5 个带标签的试次后，仅更新适配器时，分支模型的准确率达到 <strong>41.42%</strong>，与全量微调的 41.17% 相近。同样仅更新适配器时，分支模型的准确率比仅训练主任务的模型高 0.93 个百分点。
          </>
        ) : (
          <>
            The backbone trained on 13 participants had similar validation accuracy across folds and
            performed comparably to the model trained on all 14. Accuracy after adaptation varied across
            participants. Before adaptation, the split model achieved 16.68% accuracy, close to chance
            for six classes (five fingers and “no press”). With five trials per sequence, accuracy reached{' '}
            <strong>41.42%</strong> with adapter updates alone and 41.17% with full fine-tuning. When only the
            adapter was updated, the split model outperformed the target-only model by 0.93 percentage points.
          </>
        )}
      </p>
      <h3 id="new-sequences">{tr('Transfer to unseen sequences')}</h3>
      <p>
        {zh
          ? '每位参与者学习四个序列，由两种手指顺序和两种敲击节奏交叉组合而成。我们按序列划分新参与者的试次，用训练集适配模型，在测试集上评估手指识别准确率。'
          : 'Each participant learnt four sequences combining two finger orders with two tapping rhythms. We divided each new participant’s trials into training and test sets by sequence. We adapted the model on the training set and evaluated finger identification on the test set.'}
      </p>
      <ChartFigure className="transfer-figure">
        <SequenceSplit test={test} select={select} />
        <div className="tools">
          <ModelLegend />
        </div>
        <div className="two-plots">
          {modes.map((v, i) => (
            <NewContext
              key={v}
              mode={i}
              test={test}
              point={personId}
              pick={(j, a, m) => {
                select(j);
                if (focus[0] !== m || focus[1] !== a) highlight([m, a]);
              }}
            />
          ))}
        </div>
        <div className="pair inspection">
          <b>{tr(conditions[test])}</b>
          <ParticipantWheel count={14} index={personId} change={inspect} />
          <Source unseen />
        </div>
        <Scores test={test + 9} subject={personId} focus={focus} />
        <Tally test={test + 9} />
        <figcaption>
          {zh
            ? '折线表示三个模型在所选参与者上的准确率。箱体上下边界分别为第 75 和第 25 百分位数，中线表示中位数。'
            : 'The line connects the selected participant’s scores for the three models. Each box spans the 25th to 75th percentiles, with a line at the median.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '两种适配方式下，新顺序条件的手指识别准确率均最低。以全量微调的分支模型为例，新节奏条件下的准确率为 49.64%，新顺序条件下为 41.84%。这表明模型更容易将学到的规律迁移到新节奏下。'
          : 'Under both adaptation strategies, finger identification accuracy was lowest for a new finger order. With full fine-tuning, the split model achieved 49.64% accuracy for a new rhythm and 41.84% for a new order. In this experiment, decoding generalised better across rhythms than across finger orders.'}
      </p>
    </Chapter>
  );
}
