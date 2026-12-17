import { useState } from 'react';
import { Caption, Chapter, Choice, DataSheet } from './UI';
import { Distribution, IndexControl } from './Distribution';
import { mean, prob, person, run, signed, ids } from '../lib/metrics';
import experiments from '../data/decoding.json';

const datasets = ['Finger tapping', 'Spanish typing'];
const conditions = ['Target only', '+ Context', '+ Position', 'All shared', 'All split'];
const metrics = [
  ['Finger', 'Sequence', 'Position'],
  ['Key', 'Word top 5', 'Word position'],
];
const symbols = ['y', 'y + c', 'y + e', 'y + c + e', 'y | c | e'];
const pairs = conditions.flatMap((_, i) =>
  ids(5)
    .filter((j) => j > i)
    .map((j) => [i, j]),
);

export function Decoding() {
  const [task, setTask] = useState(0),
    [metric, setMetric] = useState(0),
    [row, pick] = useState(3),
    [point, choose] = useState(0);
  const [reference, compare] = useState(4),
    [scale, changeScale] = useState(0);
  const data = experiments[task];
  const scores = data.supervision.map((v) => v[metric]);
  const rows = scale ? scores.map((v) => v.map((x, i) => x - scores[reference][i])) : scores;
  const id = task ? (i: number) => 'Split ' + i : run;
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
  const difference = scores[row][point] - scores[reference][point];
  const target = data.supervision.map((g) => mean(g[0]));
  const change = target[4] - target[3];
  return (
    <Chapter
      id="results"
      title="The gain from additional labels"
      intro={
        <>
          Adding context and position raises {task ? 'key' : 'finger'} accuracy by{' '}
          <strong>{(target[3] - target[0]).toFixed(2)} percentage points</strong> in the shared model.
          Splitting the same objectives into branches changes it by {signed(change)} points (reported q ={' '}
          {prob(data.q.reported[9])}).
        </>
      }
    >
      <figure>
        <div className="tools">
          <Choice
            label="Supervision dataset"
            index={task}
            options={datasets}
            set={(t) => {
              setTask(t);
              setMetric(0);
            }}
          />
          <Choice label="Scored output" index={metric} options={metrics[task]} set={setMetric} />
        </div>
        <div className="pair compare-modes">
          <Choice
            label="Supervision scale"
            options={['Accuracy', 'Paired change']}
            index={scale}
            set={changeScale}
          />
          <IndexControl
            label="Reference"
            count={5}
            index={reference}
            change={(i) => {
              compare(i);
              if (i === row) pick(i === 4 ? 3 : 4);
            }}
            format={(i) => conditions[i]}
          />
        </div>
        <Distribution
          names={conditions}
          rows={rows}
          active={row}
          point={point}
          set={(r, i) => {
            pick(r);
            choose(i);
          }}
          ticks={ticks}
          q={metric === 0 ? q : undefined}
          unit={scale ? 'Difference in accuracy (pp)' : setup + ' (%)'}
          secondary={symbols}
          format={scale ? (n) => signed(n) : undefined}
        />
        <div className="inspection">
          <IndexControl label="Inspect" count={20} index={point} change={choose} format={id} />
          <div>
            <b>
              {conditions[row]} · {scores[row][point].toFixed(3)}%
            </b>{' '}
            <span>
              {row === reference
                ? 'Reference'
                : signed(difference, 3) + ' pp vs. ' + conditions[reference].toLowerCase()}
            </span>
          </div>
          <DataSheet
            title={metrics[task][metric] + (scale ? ' paired change (pp)' : ' accuracy (%)')}
            headers={['Unit', ...conditions]}
            rows={ids(20).map((i) => [id(i), ...rows.map((r) => r[i].toFixed(5))])}
            source={task ? 'Table 2 · SpanishBCBL seed records' : 'Table 2 · Neuron2019 fold records'}
          >
            {desc}. Each row matches the same evaluation unit across objectives.{' '}
            {scale ? 'Reference is ' + conditions[reference] + '.' : ''}
          </DataSheet>
        </div>
        <Caption source="Table 2.">
          {desc}. Diamonds and lines show means ± sample SD. Open circles track the same evaluation unit.{' '}
          {metric === 0
            ? 'The q column compares each objective with ' +
              conditions[reference].toLowerCase() +
              ' using paired two-sided Wilcoxon tests, corrected across ten comparisons.'
            : 'The auxiliary columns include outputs without direct supervision. Table 2 tests the primary target only.'}{' '}
          {row !== reference && (
            <>
              The mean change for {conditions[row].toLowerCase()} is <b>{signed(contrast, 3)} pp</b>{' '}
              relative to {conditions[reference].toLowerCase()}.
            </>
          )}
        </Caption>
        {task === 0 && metric > 0 && (
          <p className="disclosure">
            {metric === 1
              ? 'For all shared, the fold records give SD 1.49. Table 2 prints 1.93.'
              : 'For target only, the 20 folds give 15.72%. Table 2 prints 15.79%.'}{' '}
            The dots and summary use the fold records.
          </p>
        )}
        {task === 1 && (
          <p className="disclosure">
            The 20 split-model entries combine runs with different training budgets and position-branch
            widths. They describe the archived results across splits.
          </p>
        )}
        <details>
          <summary>All ten primary comparisons and adjustment method</summary>
          <p>
            The paper reports the values under “Reported q”. The “Recomputed q” column applies the standard
            Benjamini–Hochberg step-up adjustment to the same family of ten paired tests. The original
            analysis enforces monotonicity from the smallest p upwards. This changes some small q values
            without changing decisions at 0.05.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>{task ? 'Key' : 'Finger'} accuracy</th>
                  <th>Reported q</th>
                  <th>Recomputed q</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map(([a, b], i) => (
                  <tr key={i}>
                    <th>
                      {conditions[a]} vs. {conditions[b]}
                    </th>
                    <td>{prob(data.q.reported[i])}</td>
                    <td>{prob(data.q.standard[i])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </figure>
    </Chapter>
  );
}
export function Benchmarks() {
  const [task, setTask] = useState(0),
    [metric, setMetric] = useState(0),
    [point, choose] = useState(0),
    [row, pick] = useState(6);
  const { benchmark, measures } = experiments[task];
  const rows = benchmark.map((v) => v.people[metric]);
  const names = benchmark.map((v) => v.name);
  const count = rows[0].length;
  const kind = metric ? 'recall' : 'accuracy';
  return (
    <Chapter
      id="benchmarks"
      title="Seven decoders on two tasks"
      intro={
        <>
          HiLa reaches <strong>{benchmark[6].mean.toFixed(2)}%</strong> {task ? 'keystroke' : 'finger'}{' '}
          accuracy. Compare the reported overall scores with individual participants, then choose a{' '}
          {task ? 'key' : 'finger'} to inspect class recall.
        </>
      }
    >
      <figure>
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
          <label className="index">
            Measure
            <select value={metric} onChange={(e) => setMetric(+e.target.value)}>
              {measures.map((v, i) => (
                <option key={v} value={i}>
                  {i ? v + ' recall' : v}
                </option>
              ))}
            </select>
          </label>
        </div>
        <Distribution
          names={names}
          rows={rows}
          active={row}
          point={point}
          set={(r, i) => {
            pick(r);
            choose(i);
          }}
          ticks={[0, 20, 40, 60, 80, 100]}
          summary={metric ? undefined : benchmark.map((m) => m.mean)}
          spread={metric ? undefined : benchmark.map((m) => m.sd)}
          secondary={benchmark.map((m) => m.params + ' parameters')}
          unit={'Participant ' + kind + ' (%)'}
        />
        <div className="inspection">
          <IndexControl label="Inspect" format={person} count={count} index={point} change={choose} />
          <div>
            <b>
              {names[row]} · {rows[row][point].toFixed(2)}%
            </b>{' '}
            <span>({signed(rows[row][point] - rows[6][point])} pp vs. HiLa)</span>
          </div>
          <DataSheet
            title={'Participant ' + kind + ' (%)'}
            headers={['Participant', ...names]}
            rows={ids(count).map((i) => [person(i), ...rows.map((r) => r[i].toFixed(3))])}
            source={task ? 'Supplement · Participant key scores' : 'Supplement · Participant finger scores'}
          >
            {measures[metric]}. Dots are participant estimates averaged over{' '}
            {task ? 'ten sentence splits' : 'four seeds'}. Class recall uses the corresponding ground-truth
            class as denominator.
          </DataSheet>
        </div>
        <Caption source="Table 1 and participant supplement.">
          {metric
            ? 'Diamonds show mean participant recall ± SD.'
            : 'Diamonds show published overall accuracy ± SD, computed separately from these dots.'}{' '}
          Dots show {count} people, averaged over {task ? 'ten sentence splits' : 'four seeds'}.{' '}
          {task
            ? 'The full-model SD is 0.90 in Table 1 and 0.91 in the 20-split supervision table.'
            : 'Overall participant accuracy weights class recall by window count.'}{' '}
          Brain2Qwerty uses its window encoder without sentence-level correction.
        </Caption>
      </figure>
    </Chapter>
  );
}
