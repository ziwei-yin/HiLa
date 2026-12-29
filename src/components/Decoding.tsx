import { ChartFigure, Term } from './ChartHelp';
import { useChartColors } from '../lib/useChartColors';
import { useTranslation } from '../lib/language';
import { pageLink } from '../lib/pages';
import { useState, type CSSProperties } from 'react';
import { Chapter, Choice, DataSheet } from './UI';
import { Distribution } from './Distribution';
import { mean, person, sd, signed, ids } from '../lib/metrics';
import experiments from '../data/decoding.json';
import { RecallRadar } from './RecallRadar';
import { ParticipantWheel } from './ParticipantWheel';

const datasets = ['Finger tapping', 'Spanish typing'];
const conditions = ['Target only', '+ Context', '+ Position', 'All shared', 'All split'];
const metrics = [
  ['Finger', 'Sequence', 'Position'],
  ['Key', 'Word top 5', 'Word position'],
];
const pairs = conditions.flatMap((_, i) =>
  ids(5)
    .filter((j) => j > i)
    .map((j) => [i, j]),
);

// Calculate each column independently. Folds are paired within a dataset only.
const summaryColumns = experiments.flatMap((data, task) =>
  metrics[task].map((metric, index) => {
    const values = data.supervision.map((run) => run[index]);
    const averages = values.map(mean);
    const min = Math.min(...averages);
    const max = Math.max(...averages);
    return {
      task,
      metric,
      index,
      cells: values.map((v, i) => ({
        value: averages[i],
        spread: sd(v),
        best: averages[i] === max,
        intensity: (averages[i] - min) / (max - min),
      })),
    };
  }),
);

// Compute changes before rounding the per-condition means for display.
const [fingerGain, keyGain] = experiments.map(({ supervision }) =>
  (mean(supervision[3][0]) - mean(supervision[0][0])).toFixed(2),
);

function ObjectiveTable({ select }: { select: (task: number, metric: number, row: number) => void }) {
  const color = useChartColors();
  const { tr, zh } = useTranslation();
  return (
    <ChartFigure className="objectives">
      <div className="objective-tables">
        {datasets.map((dataset, task) => {
          const columns = summaryColumns.filter((col) => col.task === task);
          const notes = trainingNotes(task, zh);
          return (
            <table data-plot="matrix" key={dataset} aria-label={tr(dataset)}>
              <thead>
                <tr>
                  <th rowSpan={2} scope="col">
                    {tr('Training objectives')}
                  </th>
                  <th colSpan={3} scope="colgroup">
                    {tr(dataset)}
                    <span>{zh ? '（' : ' ('}{task ? 'SpanishBCBL' : 'Neuron2019'}{zh ? '）' : ')'}</span>
                  </th>
                </tr>
                <tr>
                  {columns.map(({ metric, index }) => (
                    <th key={metric} scope="col" className={index === 0 ? 'primary-metric' : undefined}>
                      <Term name={metric} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {conditions.map((label, i) => (
                  <tr key={label} style={{ '--row': i } as CSSProperties}>
                    <th scope="row">
                      <Term name={label} description={notes[i]} />
                    </th>
                    {columns.map(({ metric, index, cells }) => {
                      const { value, spread, intensity, best } = cells[i];
                      return (
                        <td key={metric}>
                          <a
                            href="#objective-detail"
                            style={color(intensity).style}
                            onClick={() => select(task, index, i)}
                            aria-label={[tr(label), tr(dataset), `${tr(metric)} ${value.toFixed(2)} ± ${spread.toFixed(2)}%`].join(zh ? '，' : ', ')}
                          >
                            {best ? <strong>{value.toFixed(2)}</strong> : value.toFixed(2)}
                            <span> ± {spread.toFixed(2)}</span>
                          </a>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          );
        })}
      </div>
      <div className="score-scale">
        <span>{zh ? '列内最低' : 'Column min'}</span>
        <i />
        <span>{zh ? '最高' : 'Max'}</span>
        <strong>{zh ? '粗体表示各列最高均值' : 'Best mean in bold'}</strong>
      </div>
      <figcaption>
        <Term name="SD">{zh ? '均值 ± 标准差（%）' : 'Mean ± SD (%)'}</Term>
        {zh
          ? '。各列分别按本列的数值范围着色。选择单元格可在下方比较不同训练条件。'
          : '. Each column has its own colour scale. Select a cell to compare training conditions below.'}
      </figcaption>
    </ChartFigure>
  );
}

function trainingNotes(task: number, zh: boolean) {
  const [target, context, position] = zh
    ? [
        ['手指', '敲击序列', '敲击位置'],
        ['按键', '单词和句子', '词内位置'],
      ][task]
    : [
        ['finger', 'the tapping sequence', 'position in the sequence'],
        ['key', 'word and sentence context', 'position within the word'],
      ][task];
  return zh
    ? [
        `训练时仅使用${target}标签。`,
        `用同一组特征预测${target}和${context}，不加入位置监督。`,
        `用同一组特征预测${target}和${position}，不加入上下文监督。`,
        `用同一组特征同时预测${target}、${position}和${context}。`,
        `将编码后的特征分成三组，各自经过时序卷积，分别预测${target}、${position}和${context}。`,
      ]
    : [
        `The model learns to identify the ${target} without position or context labels.`,
        `The model uses shared features to predict ${target} identity and ${context}, without position labels.`,
        `The model uses shared features to predict ${target} identity and ${position}, without context labels.`,
        `The model uses the same features to predict ${target} identity, ${position} and ${context}.`,
        `Separate temporal branches predict ${target} identity, ${position} and ${context}.`,
      ];
}

export function Decoding() {
  const { tr, zh } = useTranslation();
  const [task, setTask] = useState(0),
    [metric, setMetric] = useState(0),
    [row, pick] = useState(3);
  const [reference, compare] = useState(4),
    [scale, changeScale] = useState(0);
  const notes = trainingNotes(task, zh);
  const accuracyHelp = zh
    ? '在每次数据划分中计算预测正确的样本比例，再对各次结果取平均。'
    : 'We calculated the percentage of correct predictions for each data split, then averaged across splits.';
  const changeHelp = zh
    ? '在同一次数据划分中，用当前模型的准确率减去参照组的准确率。正值表示准确率提高，单位为百分点。'
    : 'For each split, we subtracted the reference accuracy from the accuracy in this row. Positive values indicate an improvement in percentage points.';
  const referenceHelp = zh
    ? '选择参照组后，各行均在相同的数据划分下与该组比较。'
    : 'Choose a baseline to compare models on the same data splits.';
  const data = experiments[task];
  const scores = data.supervision.map((v) => v[metric]);
  const rows = scale ? scores.map((v) => v.map((x, i) => x - scores[reference][i])) : scores;
  const floor = Math.min(...rows.flat()),
    ceil = Math.max(...rows.flat());
  const step =
    ceil - floor < 5 ? 0.5 : ceil - floor < 9 ? 1 : ceil - floor < 17 ? 2 : ceil - floor < 37 ? 5 : 10;
  const ticks = ids(Math.ceil(ceil / step) - Math.floor(floor / step) + 1).map(
    (i) => (Math.floor(floor / step) + i) * step,
  );
  const q = conditions.map(
    (_, i) =>
      data.q.reported[pairs.findIndex((p) => p.includes(i) && p.includes(reference) && i !== reference)] ??
      null,
  );
  const desc = task ? '20 sentence splits' : '4 seeds × 5 grouped folds';
  const setup = task ? 'Test accuracy' : 'Validation accuracy';
  const contrast = mean(scores[row]) - mean(scores[reference]);
  const paired = scores[row].map((v, i) => v - scores[reference][i]);
  return (
    <Chapter
      id="results"
      title="Supervision and branch splitting"
      intro={
        zh
          ? '辅助标签和分支结构各自对解码准确率有多大影响？我们先固定模型结构，在主任务的基础上分别加入上下文标签、位置标签或两者。随后保留全部标签，比较三个任务共享特征和各自使用独立分支时的准确率。'
          : 'How much do auxiliary labels and separate branches each contribute to decoding accuracy? We first held the architecture fixed and added context labels, position labels or both to the primary task. With all three labels available, we then compared a shared representation with separate branches for each task.'
      }
    >
      <ObjectiveTable
        select={(t, m, r) => {
          setTask(t);
          setMetric(m);
          pick(r);
          compare(r === 4 ? 3 : 4);
          changeScale(0);
        }}
      />
      <p className="reading">
        {zh ? (
          <>
            与仅训练主任务相比，同时加入位置和上下文标签后，共享模型的手指识别准确率提高了 <strong>{fingerGain} 个百分点</strong>，按键识别准确率提高了 <strong>{keyGain} 个百分点</strong>。在两项实验中，若只加入一种辅助标签，加入位置标签对准确率的提升更大。在敲击实验中，这一优势可能与位置的稳定性有关。节奏变化会改变每次敲击的时刻，手指在序列中的次序却可以保持不变。
          </>
        ) : (
          <>
            Compared with training on the primary task alone, adding both auxiliary labels to the shared
            model improved finger identification by <strong>{fingerGain} percentage points</strong> and key
            identification by <strong>{keyGain} percentage points</strong>. In both experiments, position
            labels alone provided a larger gain than context labels alone. For tapping, one possible
            explanation is that a change in rhythm can alter the timing of a tap while preserving its
            position in the sequence.
          </>
        )}
      </p>
      <h3 id="objective-detail">{tr('Paired comparisons')}</h3>
      <p className="reading">
        {zh
          ? '为区分辅助监督与分支结构的影响，我们在相同的数据划分下比较各模型的准确率。共享模型和分支模型使用相同的训练标签，因此两者的差异反映了分支划分的影响。'
          : 'We compared the models on identical data splits. The shared and split models used the same training labels, so their paired difference estimates the contribution of separate branches.'}
      </p>
      <ChartFigure className="paired-figure">
        <div className="tools">
          <Choice
            label="Supervision dataset"
            descriptions={
              zh
                ? [
                    'Neuron2019 的手指敲击实验，展示验证集结果。',
                    'SpanishBCBL 的西语打字实验，展示测试集结果。',
                  ]
                : [
                    'Validation results for the Neuron2019 tapping experiment.',
                    'Test results for Spanish typing on SpanishBCBL.',
                  ]
            }
            index={task}
            options={datasets}
            set={(t) => {
              setTask(t);
              setMetric(0);
            }}
          />
          <Choice label="Scored output" index={metric} options={metrics[task]} set={setMetric} />
          <Choice
            label="Supervision scale"
            descriptions={[accuracyHelp, changeHelp]}
            options={['Accuracy', 'Paired change']}
            index={scale}
            set={changeScale}
          />
        </div>
        <div className="paired-grid">
          <Distribution
            names={conditions}
            descriptions={notes}
            rows={rows}
            active={row}
            set={pick}
            ticks={ticks}
            q={metric === 0 ? q : undefined}
            unit={scale ? (zh ? '准确率差值（百分点）' : 'Change (pp)') : tr(setup) + (zh ? '（%）' : ' (%)')}
            format={scale ? (n) => signed(n) : undefined}
          />
          <div className="condition-summary">
            <div className="index comparison-select">
              <button id="reference-label" type="button" aria-description={referenceHelp}>
                {tr('Reference')}
              </button>
              <select
                aria-labelledby="reference-label"
                aria-description={referenceHelp + ' ' + notes[reference]}
                value={reference}
                onChange={(e) => {
                  const i = Number(e.target.value);
                  compare(i);
                  if (i === row) pick(i === 4 ? 3 : 4);
                }}
              >
                {conditions.map((name, i) => (
                  <option key={name} value={i}>
                    {tr(name)}
                  </option>
                ))}
              </select>
            </div>
            <div className="condition-note" aria-live="polite">
              <strong>{tr(conditions[row])}</strong>
              <div>{notes[row]}</div>
            </div>
            <dl>
              <div>
                <dt aria-description={accuracyHelp}>{tr('Accuracy')}</dt>
                <dd>
                  {mean(scores[row]).toFixed(3)} ± {sd(scores[row]).toFixed(3)}%
                </dd>
              </div>
              <div>
                <dt aria-description={changeHelp}>{zh ? '差值（百分点）' : 'Change (pp)'}</dt>
                <dd>
                  {row === reference ? tr('Reference') : `${signed(contrast, 3)} ± ${sd(paired).toFixed(3)}`}
                </dd>
              </div>
            </dl>
            <DataSheet
              title={
                tr(metrics[task][metric]) +
                (zh ? '' : ' ') + tr(scale ? 'paired change (pp)' : 'accuracy (%)')
              }
              headers={['Condition', 'Mean', 'SD']}
              rows={rows.map((r, i) => [conditions[i], mean(r).toFixed(5), sd(r).toFixed(5)])}
              source={task ? tr('SpanishBCBL sentence splits') : tr('Neuron2019 grouped folds')}
            >
              {tr(desc)}{zh ? '。' : '. '}
              {scale === 1 && (zh ? `参照组为“${tr(conditions[reference])}”。` : `The reference is “${tr(conditions[reference])}”.`)}
            </DataSheet>
          </div>
        </div>
        <figcaption>
          {zh
            ? '菱形表示均值，线段向两侧各延伸一个标准差。'
            : 'Diamonds show the mean. Lines extend one standard deviation on either side. '}
          {metric === 0 &&
            (zh ? '各行都与所选参照组比较。' : 'Each row is compared with the selected reference.')}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '与共享模型相比，分支模型的手指识别准确率高 0.12 个百分点，按键识别准确率低 0.15 个百分点，两项差异均未达到统计显著水平。准确率的提升主要来自辅助监督。分支划分对特征表示的影响将在分析页中进一步讨论。'
          : 'Relative to the shared model, the split model scored 0.12 percentage points higher on finger identification and 0.15 points lower on key identification. Neither difference was statistically significant. Most of the improvement came from auxiliary supervision. The Analysis page examines how the representations differed between models.'}
      </p>
    </Chapter>
  );
}
export function Benchmarks() {
  const { tr, zh } = useTranslation();
  const [task, setTask] = useState(0),
    [metric, setMetric] = useState(0),
    [point, choose] = useState(0),
    [row, pick] = useState(4);
  const { benchmark, measures } = experiments[task];
  const rows = benchmark.map((v) => v.people[metric]);
  const names = benchmark.map((v) => v.name);
  const count = rows[0].length;
  const kind = metric ? 'recall' : 'accuracy';
  const unit = zh ? `各参与者的${tr(kind)}（%）` : `Participant ${kind} (%)`;
  return (
    <Chapter
      id="benchmarks"
      title="Decoder benchmarks"
      intro={
        zh
          ? '没有辅助监督时，HiLa 与其他解码器相比表现如何？所有解码器均独立处理每个 500 毫秒的窗口，不使用相邻窗口的信息，也不进行整句纠错。表中“仅主任务”一行与前五个解码器采用相同的监督条件。'
          : 'How does HiLa compare with other decoders without auxiliary supervision? Each decoder processes a single 500 ms window independently, without information from adjacent windows or sentence-level correction. The “Target only” row provides a direct comparison with the first five decoders.'
      }
    >
      <ChartFigure>
        <div className="tools">
          <Choice
            label="Benchmark dataset"
            options={datasets}
            index={task}
            set={(t) => {
              setTask(t);
              setMetric(0);
              choose(0);
            }}
          />
          <label className="index comparison-select">
            {tr('Measure')}
            <select value={metric} onChange={(e) => setMetric(+e.target.value)}>
              {measures.map((v, i) => (
                <option key={v} value={i}>
                  {i ? tr(v) + (zh ? '召回率' : ' recall') : tr(v)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="benchmark-grid">
          <RecallRadar task={task} row={row} metric={metric} select={setMetric} />
          <Distribution
            names={names}
            rows={rows}
            active={row}
            point={point}
            set={pick}
            ticks={[0, 20, 40, 60, 80, 100]}
            summary={metric ? undefined : benchmark.map((m) => m.mean)}
            spread={metric ? undefined : benchmark.map((m) => m.sd)}
            secondary={benchmark.map((m) => m.params + ' ' + tr('parameters'))}
            unit={unit}
          />
        </div>
        <div className="inspection benchmark-point">
          <ParticipantWheel count={count} index={point} change={choose} />
          <div>
            <b>
              {tr(names[row])}　{rows[row][point].toFixed(2)}%
            </b>{' '}
            <span>
              {zh
                ? `（相对 HiLa ${signed(rows[row][point] - rows[6][point])} 个百分点）`
                : `(${signed(rows[row][point] - rows[6][point])} pp vs. HiLa)`}
            </span>
          </div>
          <DataSheet
            title={unit}
            headers={['Participant', ...names]}
            rows={ids(count).map((i) => [person(i), ...rows.map((r) => r[i].toFixed(3))])}
            source={
              task ? tr('Supplement. Participant key scores') : tr('Supplement. Participant finger scores')
            }
          >
            {tr(measures[metric])}
            {tr('. Dots are participant estimates averaged over')}{' '}
            {task ? tr('ten sentence splits') : tr('four seeds')}
            {tr('. Class recall uses the corresponding ground-truth class as denominator.')}
          </DataSheet>
        </div>
        <figcaption>
          {zh
            ? '选择模型可比较各类别的召回率，选择雷达图的轴标签可查看单个类别。切换参与者后，空心圆标出该参与者的得分。'
            : 'Select a model to compare recall across classes, or select an axis label on the radar chart to inspect one class. Open circles mark the selected participant’s scores.'}
          {metric === 0 && (zh ? '菱形表示整体准确率。' : ' Diamonds show overall accuracy.')}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh ? (
          <>
            仅训练主任务时，HiLa 识别手指和按键的准确率分别为 60.42% 和
            49.60%，均高于五个基准模型在相应任务中的最高准确率（55.50% 和 40.17%）。完整分支模型的准确率分别为{' '}
            <strong>{experiments[0].benchmark[6].mean.toFixed(2)}%</strong> 和{' '}
            <strong>{experiments[1].benchmark[6].mean.toFixed(2)}%</strong>。近一半的按键仍被误判。
            <a href={pageLink('model', 'analysis') + '#typing'}>哪些按键最难识别？</a>
          </>
        ) : (
          <>
            Trained on the primary task alone, HiLa identified 60.42% of finger taps and 49.60% of keystrokes
            correctly. Both results exceeded the best
            of the five baselines for the corresponding task (55.50% and 40.17%). The full split model reached{' '}
            <strong>{experiments[0].benchmark[6].mean.toFixed(2)}%</strong> and{' '}
            <strong>{experiments[1].benchmark[6].mean.toFixed(2)}%</strong>. Nearly half of all keystrokes
            were still misclassified.{' '}
            <a href={pageLink('model', 'analysis') + '#typing'}>Which keys were most difficult to identify?</a>
          </>
        )}
      </p>
    </Chapter>
  );
}
