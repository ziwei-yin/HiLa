import { useState } from 'react';
import KeyRates from './KeyRates';
import sequences from '../data/sentences.json';
import { ids, clamp } from '../lib/metrics';
import { Caption, Chapter, Choice, DataSheet, Range, useWidth, Icon } from './UI';

const colors = ['#9dbaff', '#ffb055', '#94deb7', '#ff838e', '#c3aeff'];
const display = (v: string) => (v === ' ' ? '␣' : v);
const wordIndex = (s: string, i: number) =>
  s[i] === ' ' ? null : String(i - s.lastIndexOf(' ', i - 1) - 1);
const rank = (n: number) => (n < 0 ? 'Outside top five' : 'Rank ' + (n + 1));
type Candidates = (typeof sequences)[number]['key'];
function KeyDistribution({
  candidates,
  truth,
  active,
  select,
  heading,
}: {
  candidates: Candidates;
  truth: (string | null)[];
  active: number;
  select: (n: number) => void;
  heading: string;
}) {
  const [ref, w, plotSize] = useWidth(648);
  const left = 31,
    right = w - 5,
    bottom = 131,
    step = (right - left) / truth.length;
  const y = (score: number) => bottom - score * 1.08;
  const x = (i: number) => left + step * (i + 0.5);
  function find(el: SVGElement, cx: number) {
    select(clamp(Math.floor((cx - el.getBoundingClientRect().left - left) / step), 0, truth.length - 1));
  }
  const row = candidates[active],
    real = truth[active],
    matched = real === null ? -1 : row.labels.indexOf(real);
  return (
    <div className="key-probabilities">
      <div ref={ref} className="letter-plot">
        <div className="pair">
          <b>{heading} probability (%)</b>
          <span>{real == null ? 'Space has no position' : display(real) + ' · ' + rank(matched)}</span>
        </div>
        <svg
          role="img"
          aria-label={
            'Five ' +
            heading.toLowerCase() +
            ' candidates per keystroke. A circle marks the observed class.'
          }
          className="scrub"
          {...plotSize(157)}
          onPointerMove={(e) => {
            if (e.pointerType === 'mouse' || e.buttons) find(e.currentTarget, e.clientX);
          }}
          onClick={(e) => find(e.currentTarget, e.clientX)}
        >
          {[0, 50, 100].map((t) => (
            <g key={t} transform={'translate(0 ' + y(t) + ')'}>
              <text textAnchor="end" x={left - 7} y={4}>
                {t}
              </text>
              <line x1={left} x2={right} stroke="#3b455d" />
            </g>
          ))}
          <rect
            width={step}
            height={131}
            x={x(active) - step / 2}
            y={12}
            fill="#617ed9"
            fillOpacity=".32"
          />
          {candidates.map(({ labels, p }, j) => (
            <g key={j}>
              <line x1={x(j)} y1={bottom} x2={x(j)} y2={y(p[0])} stroke="#596682" strokeOpacity=".58" />
              {p.map((v, k) => {
                const cx = x(j) + (k - 2) * Math.min(step * 0.119, 2.8);
                return (
                  <g key={k}>
                    <circle
                      cx={cx}
                      cy={y(v)}
                      r={Math.min(step * 0.28, k === 0 ? 3.8 : 2.8)}
                      fill={colors[k]}
                    />
                    {truth[j] === labels[k] && (
                      <circle
                        cx={cx}
                        cy={y(v)}
                        r={Math.min(step * 0.45, 6.2)}
                        fill="none"
                        stroke="white"
                        strokeWidth="1.2"
                      />
                    )}
                  </g>
                );
              })}
              {step > 12 && (
                <text
                  x={x(j)}
                  y={151}
                  textAnchor="middle"
                  style={{ fill: labels[0] === truth[j] ? 'white' : '#b1bbd1' }}
                >
                  {display(labels[0])}
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>
      <div className="rankings" aria-label={heading + ' candidates at the selected keystroke'}>
        {row.labels.map((v, i) => (
          <div key={i} className={matched === i ? 'correct' : ''}>
            <span style={{ color: colors[i] }}>#{i + 1}</span>
            <b>{display(v)}</b>
            <div>
              <i style={{ background: colors[i], width: row.p[i] + '%' }} />
            </div>
            <span>{row.p[i].toFixed(2)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}
export function Typing() {
  const [sample, show] = useState(0),
    [active, select] = useState(9);
  const { text, key, position, accuracy } = sequences[sample];
  const [follow, reset] = useState(0);
  const letters = text.split('');
  const positions = letters.map((_, i) => wordIndex(text, i));
  const count = letters.length,
    correct = letters.filter((v, i) => key[i].labels[0] === v).length;
  function nextMiss() {
    for (let j = 1; j <= count; j++) {
      const i = (active + j) % count;
      if (key[i].labels[0] !== letters[i]) {
        select(i);
        break;
      }
    }
  }
  return (
    <Chapter
      id="typing"
      title="A sentence, one keystroke at a time"
      intro={
        <>
          The most likely key can be wrong even when the correct key is a close second. Inspect the top five
          candidates for each keystroke in three high-scoring validation sentences from one participant.
        </>
      }
    >
      <figure>
        <div className="tools">
          <Choice
            label="Spanish sentence"
            options={['Sentence 1', 'Sentence 2', 'Sentence 3']}
            index={sample}
            set={(i) => {
              show(i);
              select(0);
            }}
          />
          <b className="sentence-accuracy">
            {correct} / {count} correct · {accuracy.toFixed(2)}%
          </b>
          <DataSheet
            title={'Typing · Sentence ' + (sample + 1)}
            headers={[
              'Keystroke',
              'Output',
              'Observed',
              ...ids(5).flatMap((i) => ['Rank ' + (i + 1), 'P' + (i + 1) + ' (%)']),
            ]}
            rows={key.flatMap((_, i) =>
              [key, position].map((head, j) => [
                i + 1,
                j ? 'Position' : 'Key',
                j ? (positions[i] ?? '—') : display(text[i]),
                ...head[i].labels.flatMap((s, k) => [display(s), head[i].p[k].toFixed(4)]),
              ]),
            )}
            source="Figure S4 · Ranked labels and digitized vector probabilities"
          >
            A space is shown as ␣ and has no position label. Positions start at zero within each word. The
            five displayed probabilities need not sum to 100%.
          </DataSheet>
        </div>
        <div className="typing-stage" id="example-keys">
          <div className="transcript" lang="es" aria-label={text}>
            {letters.map((l, i) => (
              <span
                key={i}
                className={i === active ? 'active' : ''}
                onPointerEnter={(e) => {
                  if (e.pointerType === 'mouse') select(i);
                }}
                onClick={() => select(i)}
              >
                {display(l)}
              </span>
            ))}
          </div>
          <div className="type-bar">
            <span>
              Key {active + 1} of {count}
            </span>
            <Range
              label="Keystroke"
              n={count}
              value={active}
              change={select}
              text={
                (letters[active] === ' ' ? 'Space' : letters[active]) + ', ' + (active + 1) + ' of ' + count
              }
            />
            <button onClick={nextMiss}>
              Next error <Icon name="arrow" />
            </button>
          </div>
          <KeyDistribution heading="Key" candidates={key} truth={letters} active={active} select={select} />
          <KeyDistribution
            heading="Position"
            candidates={position}
            truth={positions}
            active={active}
            select={select}
          />
          <div className="type-foot">
            <span>
              <i />
              Observed class
            </span>
            <span>␣ Space</span>
            <span>First letter = position 0</span>
            <a href="#key-rates" onClick={() => reset((v) => v + 1)}>
              Compare “{letters[active] === ' ' ? 'Space' : letters[active]}” across splits{' '}
              <Icon name="down" />
            </a>
          </div>
        </div>
        <Caption source="Figure S4.">
          These are the three most accurate eligible sentences for one participant. Labels and approximate
          probabilities were recovered from the PDF and checked against the sentence scores. Each window
          runs from 200 ms before the keystroke to 300 ms after it. This example uses post-onset activity
          and illustrates offline decoding.
        </Caption>
      </figure>
      <KeyRates
        key={follow}
        letter={letters[active]}
        position={positions[active]}
        event={sample * 100 + active}
      />
    </Chapter>
  );
}
