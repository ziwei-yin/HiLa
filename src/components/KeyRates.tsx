import { ChartFigure, Term } from './ChartHelp';
import { useChartColors } from '../lib/useChartColors';
import { useTranslation } from '../lib/language';
import { useEffect, useState, type CSSProperties, type KeyboardEvent } from 'react';
import classes from '../data/keys.json';
import { Icon, Choice, DataSheet } from './UI';
import { ids } from '../lib/metrics';

const labels = ['Accuracy', 'Recall', 'Precision', 'False positive rate', 'Specificity'];
const keyboard = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm']
  .map((row) => [...row].map((c) => c.charCodeAt(0) - 96))
  .concat([[0]]);
const positions = ids(4).map((r) => ids(10).map((i) => 10 * r + i));
const value = (pair: number[] | null) =>
  pair ? (
    <>
      {pair[0].toFixed(2)} ± <span className="score-sd">{pair[1].toFixed(2)}</span>%
    </>
  ) : null;

type ActiveLetter = { letter: string; position: string | null; event: number };
export default function KeyRates({ letter, position, event }: ActiveLetter) {
  const color = useChartColors();
  const { tr, zh } = useTranslation();
  const display = (i: number, n: number) => (i ? tr('Position') + ' ' + n : tr(classes[0][n].label));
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
    <ChartFigure id="key-rates">
      <h3>{tr('Recall and precision by class')}</h3>
      <p>
        {tr(
          'The three examples come from a single participant. Across the full test set, recall varied considerably by key. Averaged over 20 data splits, recall was 73.84% for the space bar and 11.50% for the letter b.',
        )}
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
          headers={['Task', 'Class', 'Mean n', ...labels.flatMap((k) => [tr(k) + (zh ? '（%）' : ' (%)'), tr(k) + ' SD'])]}
          rows={classes.flatMap((set, j) =>
            set.map((row) => [
              j ? 'Word position' : 'Key',
              row.label,
              row.count,
              ...row.scores.flatMap((s) => (s ? s.map((n) => n.toFixed(2)) : ['—', '—'])),
            ]),
          )}
          source="SpanishBCBL test results"
        >
          {tr(
            'Each pair shows the mean and sample standard deviation across 20 data splits. The count is the mean number of test windows per class. A dash indicates a missing precision estimate.',
          )}
        </DataSheet>
      </div>
      <div className="key-analysis">
        <div>
          <div
            className="class-grid"
            data-plot="matrix"
            role="group"
            onKeyDown={navigate}
            aria-label={
              zh
                ? `测试集上各${mode ? '词内位置' : '按键'}的${tr(label)}`
                : `Test ${label.toLowerCase()} by ${mode ? 'position' : 'key'}`
            }
            onPointerLeave={() => hover(null)}
          >
            {rows.map((keys, i) => (
              <div key={i} style={{ '--row': i } as CSSProperties}>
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
                        (score == null ? tr('— unavailable') : score.toFixed(1) + '%') +
                        ' ' +
                        tr(label.toLowerCase())
                      }
                      onPointerMove={(e) => {
                        if (e.pointerType === 'mouse') hover(n);
                      }}
                      onClick={() => {
                        pin(n);
                        hover(null);
                      }}
                      style={score == null ? { background: 'var(--wash)' } : color(score / 80).style}
                    >
                      <b>{tr(row.label)}</b> <span>{score == null ? '—' : score.toFixed(1)}</span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <div className="map-scale">
            <span>0</span>
            <div style={{ background: 'var(--chart-scale)' }} />
            <span>80% {tr(label.toLowerCase())}</span>
          </div>
        </div>
        <div className="class-detail">
          <div className="pair">
            <b>{index === null ? tr('Space') : display(mode, index)}</b>
            <span>
              {chosen
                ? tr('Mean n =') + ' ' + chosen.count.toLocaleString('en-US')
                : tr('Space has no position')}
            </span>
          </div>
          <table
            aria-label={
              chosen ? tr('Test metrics for') + ' ' + display(mode, index!) : tr('Space has no position')
            }
          >
            <tbody>
              {labels.map((name, j) => (
                <tr className={j === metric + 1 ? 'picked' : ''} key={name}>
                  <th scope="row">
                    <Term name={name} />
                  </th>
                  <td>{chosen ? (value(chosen.scores[j]) ?? tr('Unavailable')) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <a
            className="text-link"
            href="#example-keys"
            onClick={() => {
              hover(null);
              pin(null);
            }}
          >
            {tr('Return to “')}
            {tr(display(0, selectedKey))}
            {tr('” in the sentence')} <Icon name="up" />
          </a>
        </div>
      </div>
      <figcaption>
        <Term name="SD">{zh ? '均值 ± 标准差（%）' : 'Mean ± SD (%)'}</Term>
        {zh
          ? '。词内位置从 0 开始编号。短横线表示该项数据缺失。'
          : '. Word positions start at zero. A dash indicates a missing estimate.'}
      </figcaption>
    </ChartFigure>
  );
}
