import { useEffect, useState, type KeyboardEvent } from 'react';
import classes from '../data/keys.json';
import { Icon, Caption, Choice, DataSheet } from './UI';
import { ids, heatCell } from '../lib/metrics';

const labels = ['Accuracy', 'Recall', 'Precision', 'False positive rate', 'Specificity'];
const keyboard = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']
  .map((row) => [...row].map((c) => c.charCodeAt(0) - 96))
  .concat([[0]]);
const positions = ids(4).map((r) => ids(10).map((i) => 10 * r + i));
const value = (pair: number[] | null) =>
  pair ? pair[0].toFixed(2) + ' ± ' + pair[1].toFixed(2) + '%' : 'Unavailable';
const display = (i: number, n: number) => (i ? 'Position ' + n : classes[0][n].label);

type ActiveLetter = { letter: string; position: string | null; event: number };
export default function KeyRates({ letter, position, event }: ActiveLetter) {
  const [mode, switchMode] = useState(0);
  const [metric, measure] = useState(0);
  const [pinned, pin] = useState<number | null>(null);
  const [hovered, hover] = useState<number | null>(null);
  useEffect(() => {
    pin(null);
    hover(null);
  }, [event]);
  const selectedKey = letter === ' ' ? 0 : letter.charCodeAt(0) - 96;
  const active = mode ? (position === null ? null : Number(position)) : selectedKey;
  const index = hovered ?? pinned ?? active;
  const group = classes[mode];
  const chosen = index === null ? null : group[index];
  const label = metric ? 'Precision' : 'Recall';
  const rows = mode ? positions : keyboard;
  const back = (s: number) => heatCell(s / 80).background;
  function navigate(e: KeyboardEvent<HTMLDivElement>) {
    const i = rows.findIndex((r) => r.includes(pinned ?? active ?? 0));
    const j = rows[i].indexOf(pinned ?? active ?? 0);
    const step: Record<string, [number, number]> = {
      ArrowLeft: [i, j - 1],
      ArrowRight: [i, j + 1],
      ArrowDown: [i + 1, j],
      ArrowUp: [i - 1, j],
      Home: [i, 0],
      End: [i, rows[i].length - 1],
    };
    const move = step[e.key];
    if (!move || e.altKey || e.metaKey || e.ctrlKey) return;
    e.preventDefault();
    const next = rows[move[0]];
    if (!next || move[1] < 0 || (move[0] === i && move[1] >= next.length)) return;
    const target = next[Math.min(move[1], next.length - 1)];
    hover(null);
    pin(target);
    e.currentTarget.querySelector<HTMLButtonElement>('[data-key="' + target + '"]')?.focus();
  }
  return (
    <figure id="key-rates">
      <h3>Which keys does HiLa recognise most often?</h3>
      <p>
        The sentence above shows one attempt. Across 20 test splits, HiLa recognises 73.84% of spaces and
        11.50% of presses of the letter b. Choose a class to compare its frequency with its recall and
        precision.
      </p>
      <div className="tools">
        <Choice
          label="Typing class"
          options={['Key', 'Word position']}
          index={mode}
          set={(v) => {
            switchMode(v);
            pin(null);
            hover(null);
          }}
        />
        <Choice label="Keyboard measure" options={['Recall', 'Precision']} index={metric} set={measure} />
        <DataSheet
          title="Spanish typing by class"
          headers={['Task', 'Class', 'Mean n', ...labels.flatMap((k) => [k + ' (%)', k + ' SD'])]}
          rows={classes.flatMap((set, j) =>
            set.map((row) => [
              j ? 'Word position' : 'Key',
              row.label,
              row.count,
              ...row.scores.flatMap((s) => (s ? s.map((n) => n.toFixed(2)) : ['—', '—'])),
            ]),
          )}
          source="Table S8 · SpanishBCBL test results"
        >
          Each pair gives the mean and sample standard deviation across 20 splits. The count is the reported
          mean number of test windows per class. Missing precision estimates are marked with a dash.
        </DataSheet>
      </div>
      <div className="key-analysis">
        <div>
          <div
            className="class-grid"
            role="group"
            onKeyDown={navigate}
            aria-label={'Test ' + label.toLowerCase() + ' by ' + (mode ? 'position' : 'key')}
            onPointerLeave={() => hover(null)}
          >
            {rows.map((keys, i) => (
              <div key={i}>
                {keys.map((n) => {
                  const row = group[n],
                    score = row.scores[metric + 1]?.[0];
                  return (
                    <button
                      key={n}
                      data-key={n}
                      tabIndex={(pinned ?? active ?? 0) === n ? 0 : -1}
                      aria-pressed={index === n}
                      aria-label={
                        display(mode, n) +
                        ' ' +
                        (score == null ? '— unavailable' : score.toFixed(1) + '%') +
                        ' ' +
                        label.toLowerCase()
                      }
                      onPointerMove={(e) => {
                        if (e.pointerType === 'mouse') hover(n);
                      }}
                      onClick={() => {
                        pin(n);
                        hover(null);
                      }}
                      style={score == null ? { background: '#f1f1ef' } : heatCell(score / 80)}
                    >
                      <b>{row.label}</b> <span>{score == null ? '—' : score.toFixed(1)}</span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <div className="map-scale">
            <span>0</span>
            <div style={{ background: 'linear-gradient(to right,' + back(0) + ',' + back(80) + ')' }} />
            <span>80% {label.toLowerCase()}</span>
          </div>
        </div>
        <div className="class-detail">
          <div className="pair">
            <b>{index === null ? 'Space' : display(mode, index)}</b>
            {chosen && <span>Mean n = {chosen.count.toLocaleString('en-US')}</span>}
          </div>
          {chosen ? (
            <table aria-label={'Test metrics for ' + display(mode, index!)}>
              <tbody>
                {labels.map((name, j) => (
                  <tr className={j === metric + 1 ? 'picked' : ''} key={name}>
                    <th scope="row">{name}</th>
                    <td>{value(chosen.scores[j])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>The selected space has no word position. Choose a position to inspect its test results.</p>
          )}
          <a
            className="text-link"
            href="#example-keys"
            onClick={() => {
              hover(null);
              pin(null);
            }}
          >
            Return to “{display(0, selectedKey)}” in the sentence <Icon name="up" />
          </a>
        </div>
      </div>
      <Caption source="Table S8.">
        Recall counts correct predictions among all occurrences of a class. Precision counts correct
        predictions among all predictions of that class. Values show the mean ± sample SD across 20 splits.
        The keyboard arranges the 27 reported classes for inspection. Dashes mark unavailable estimates.
        Positions start at zero.
      </Caption>
      <details>
        <summary>How were the class metrics calculated?</summary>
        <p>
          Class accuracy uses a balanced sample. Recall uses all test windows for the class. Precision,
          false positive rate and specificity compare one class with the rest. The mean sample counts are
          rounded, and some rare classes have very few observations.
        </p>
      </details>
    </figure>
  );
}
