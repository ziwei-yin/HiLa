import { useTranslation } from '../lib/language';
import { useState, type PointerEvent } from 'react';
import results from '../data/classification.json?preview';
import type { typing } from '../data/classification.json';
import groups from '../data/press.json';
import hand from '../art/hand.json';
import { fingers } from '../lib/metrics';
import { Icon } from './UI';

const keyboard = ['QWERTYUIOP', 'ASDFGHJKL', 'ZXCVBNM', ' '];
const keys = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const letter = (key: string) => (key === ' ' ? 'Space' : key.toUpperCase());
const percent = (p: number) => (p < 0.01 ? '<0.01%' : p.toFixed(2) + '%');
const highest = (p: number[]) => p.indexOf(Math.max(...p));
const trials = results.typing.map(({ text, prob }) => {
  const correct = prob.filter((row, i) => keys[highest(row)] === text[i].toUpperCase()).length;
  // Break at a space near the midpoint. Keep that space selectable.
  const breaks = [...text.matchAll(/ /g)].map((match) => match.index + 1);
  const middle = breaks.reduce((a, b) =>
    Math.abs(a - text.length / 2) <= Math.abs(b - text.length / 2) ? a : b,
  );
  return { correct, middle, lines: [text.slice(0, middle), text.slice(middle)] };
});
export const trialScores = trials.map(({ correct }, i) => ({
  correct,
  total: results.typing[i].text.length,
}));

export function typedEvent(trial: number, step: number) {
  const { text } = results.typing[trial];
  const space = text[step] === ' ';
  const start = space ? step + 1 : text.lastIndexOf(' ', step - 1) + 1;
  return {
    key: letter(text[step]),
    word: text.slice(start).split(' ')[0],
    index: space ? null : step - start,
  };
}

type Frame = { trial: number; step: number; sample: (typeof typing)[number] };
type KeyStep = Frame & { pause: () => void };
function Keyboard({ sample, step, pause }: KeyStep) {
  const { tr } = useTranslation();
  const { text, prob } = sample;
  const [hover, inspect] = useState<number | null>(null);
  const scores = prob[step];
  const top = highest(scores);
  const active = hover ?? top;
  return (
    <div className="typing-inset">
      <div className="key-caption">
        <span>{tr('27 keys')}</span>
        <span className="recorded-key">
          {tr('Typed')} <b>{tr(letter(text[step]))}</b>
        </span>
        <span>
          {hover === null ? tr('Predicted') : tr('Key')}{' '}
          <b>
            {tr(letter(keys[active]))} {percent(scores[active])}
          </b>
        </span>
      </div>
      <div
        className="particle-keyboard"
        role="group"
        aria-label={tr('SpanishBCBL keyboard probabilities')}
        onPointerLeave={() => inspect(null)}
      >
        {keyboard.map((row) => (
          <div key={row} className="particle-row">
            {[...row].map((key) => {
              const i = keys.indexOf(key);
              const strength = Math.sqrt(scores[i] / 100);
              const recorded = key === text[step].toUpperCase();
              return (
                <button
                  key={key}
                  type="button"
                  className={i === 0 ? 'wide-key' : ''}
                  aria-label={
                    tr(letter(key)) + ' ' + percent(scores[i]) + (recorded ? tr(', recorded key') : '')
                  }
                  data-recorded={recorded}
                  data-top={i === top}
                  onPointerEnter={(e) => {
                    if (e.pointerType === 'mouse') inspect(i);
                  }}
                  onClick={() => {
                    pause();
                    inspect(i);
                  }}
                  onFocus={() => inspect(i)}
                  onBlur={() => inspect(null)}
                >
                  <i style={{ opacity: strength }} aria-hidden="true" />
                  <span>{tr(letter(key))}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

export function topSequenceClass(seq: number, position: number) {
  return highest(results.sequence[seq][position]) + 1;
}

function Sequence({ seq, position }: { seq: number; position: number }) {
  const { tr, zh } = useTranslation();
  const scores = results.sequence[seq][position];
  const [hover, inspect] = useState<number | null>(null);
  const top = highest(scores);
  const active = hover ?? top;
  return (
    <>
      <div className="sequence-scores">
        <div className="seq-caption">
          <span>
            {tr('Order')} {seq ? 'B' : 'A'}{zh ? `（${scores.length} 类）` : ` (${scores.length} classes)`}
          </span>
          <strong>
            {hover === null ? tr('Model → Class') : tr('Class')} {active + 1}{zh ? `（${percent(scores[active])}）` : ` (${percent(scores[active])})`}
          </strong>
        </div>
        <div className="sequence-cells" onPointerLeave={() => inspect(null)}>
          {scores.map((p, i) => (
            <button
              type="button"
              key={i}
              aria-label={tr('Class') + ' ' + (i + 1) + ' ' + percent(p)}
              data-selected={active === i}
              onPointerEnter={(e) => {
                if (e.pointerType === 'mouse') inspect(i);
              }}
              onClick={() => inspect(i)}
              onFocus={() => inspect(i)}
              onBlur={() => inspect(null)}
            >
              <i style={{ opacity: Math.sqrt(p / 100) }} />
              {i + 1}
            </button>
          ))}
        </div>
      </div>
    </>
  );
}

export function Classification({ head, seq, position }: { head: number; seq: number; position: number }) {
  const { tr } = useTranslation();
  const group = groups[seq];
  const finger = group.order[position];
  const [, , x, y] = hand.tips[finger - 1];
  return (
    <>
      {[2, 1].map((h) => {
        const scores = group.aligned[position][5][2 - h];
        const labels =
          h === 2 ? fingers : [tr('No press'), tr('1st'), tr('2nd'), tr('3rd'), tr('4th'), tr('5th')];
        return (
          <div key={h} className="readout tap-scores" data-active={head === h} aria-hidden={head !== h}>
            <div
              className="tap-distribution"
              aria-label={h === 2 ? tr('Finger probabilities') : tr('Position probabilities')}
            >
              {[1, 2, 3, 4, 5, 0].map((i) => (
                <div key={i} data-leading={i === highest(scores)}>
                  <span>{tr(labels[i])}</span>
                  <strong>{percent(scores[i])}</strong>
                  <i style={{ width: scores[i] + '%' }} />
                </div>
              ))}
            </div>
            {h === 1 && (
              <span
                className="tap-number"
                style={{
                  left: ((60 + 0.76 * x - 23) / 740) * 100 + '%',
                  top: ((385 + 0.76 * y) / 960) * 100 + '%',
                }}
                aria-label={tr('Recorded tap') + ' ' + (position + 1) + ' ' + tr('of 5')}
              >
                {tr('Tap')} {position + 1} {tr('of 5')}
              </span>
            )}
          </div>
        );
      })}
      <div className="readout sequence-output" data-active={head === 0} inert={head !== 0}>
        <Sequence seq={seq} position={position} />
      </div>
    </>
  );
}

export const trialAt = (turn: number) => ((turn % trials.length) + trials.length) % trials.length;

export function TypeTrail({
  turn,
  rotate,
  step,
  pause,
  seek,
}: {
  turn: number;
  rotate: (delta: number) => void;
  step: number;
  pause: () => void;
  seek: (n: number) => void;
}) {
  const { tr } = useTranslation();
  const trial = trialAt(turn);
  const { text } = results.typing[trial];
  const { lines, middle } = trials[trial];
  function select(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget;
    const row = Number(event.clientY >= box.getBoundingClientRect().top + box.offsetHeight / 2);
    const bounds = box.children[row].getBoundingClientRect();
    const offset = Math.floor(((event.clientX - bounds.left) / bounds.width) * lines[row].length);
    seek((row ? middle : 0) + Math.max(0, Math.min(lines[row].length - 1, offset)));
  }
  return (
    <div className="trial-progress" role="group" aria-label={tr('Typing trials')}>
      <button
        type="button"
        className="trial-arrow"
        aria-label={tr('Previous trial')}
        onClick={() => rotate(-1)}
      >
        <Icon name="arrow" />
      </button>
      <div className="trial-wheel">
        {/* Keep adjacent rows mounted so even the 3 → 1 wrap rolls one step. */}
        {[-1, 0, 1].map((offset) => {
          const row = turn + offset;
          const index = trialAt(row);
          return (
            <div className="trial-page" key={row} data-offset={offset} inert={offset !== 0}>
              <span className="trial-index">
                {tr('Trial')} {index + 1}
              </span>
              {offset !== 0 ? (
                <div className="trial-copy" lang="es">
                  {trials[index].lines.map((line, i) => (
                    <span key={i}>{line}</span>
                  ))}
                </div>
              ) : (
                <div
                  className="key-sentence"
                  onPointerDown={(event) => {
                    if (!event.isPrimary || event.button !== 0) return;
                    pause();
                    event.currentTarget.setPointerCapture(event.pointerId);
                    select(event);
                  }}
                  onPointerMove={(event) => {
                    if (event.currentTarget.hasPointerCapture(event.pointerId)) select(event);
                  }}
                >
                  {lines.map((line, row) => {
                    const index = step - (row ? middle : 0);
                    return (
                      <span key={row} lang="es" aria-hidden="true">
                        {index < 0 || index >= line.length ? (
                          line
                        ) : (
                          <>
                            {line.slice(0, index)}
                            <mark>{line[index] === ' ' ? '␣' : line[index]}</mark>
                            {line.slice(index + 1)}
                          </>
                        )}
                      </span>
                    );
                  })}
                  <input
                    type="range"
                    min={0}
                    max={text.length - 1}
                    value={step}
                    aria-label={`${tr('Trial')} ${trial + 1} ${tr('keystroke')}`}
                    aria-valuetext={
                      tr(letter(text[step])) + tr(' at ') + (step + 1) + ' ' + tr('of') + ' ' + text.length
                    }
                    onChange={(e) => {
                      pause();
                      seek(e.target.valueAsNumber);
                    }}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
      <button type="button" className="trial-arrow" aria-label={tr('Next trial')} onClick={() => rotate(1)}>
        <Icon name="arrow" />
      </button>
      <span className="sr-only" aria-live="polite">
        {tr('Trial')} {trial + 1} {tr('of')} {trials.length}
      </span>
    </div>
  );
}

function WordPosition({ trial, step, sample }: Frame) {
  const { tr, zh } = useTranslation();
  const scores = sample.position[step];
  const top = highest(scores);
  const { word, index } = typedEvent(trial, step);
  if (index === null)
    return (
      <div className="word-space">
        <strong>{tr('Space')}</strong>
        <p>{tr('A space separates words. The next letter starts at position 1.')}</p>
      </div>
    );
  return (
    <div className="word-position">
      <div className="seq-caption">
        <span className="recorded-position">
          {tr('Recorded letter')} {index + 1} {tr('of')} {word.length}
        </span>
        <strong>
          {tr('Predicted')} {top + 1}{zh ? `（${percent(scores[top])}）` : ` (${percent(scores[top])})`}
        </strong>
      </div>
      <div className="word-slots" lang="es">
        {[...word].map((c, i) => (
          <div key={i} data-current={index === i}>
            <span>{i + 1}</span>
            {c}
          </div>
        ))}
      </div>
      <div className="position-bars" aria-label={tr('Probabilities for 40 possible letter positions')}>
        {scores.map((p, i) => (
          <div
            key={i}
            title={
              zh
                ? `第 ${i + 1} 位（${percent(p)}${i === index ? '，实际位置' : ''}）`
                : `Position ${i + 1} (${percent(p)})${i === index ? ' (recorded)' : ''}`
            }
            data-recorded={i === index}
            data-top={i === top}
          >
            <i style={{ height: p + '%' }} />
            <span>{i === 0 || (i + 1) % 10 === 0 ? i + 1 : ''}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function WordContext({ trial, step, sample }: Frame) {
  const { tr } = useTranslation();
  const { text, sentence, recordedSentence, sentenceLabels, word } = sample;
  const scores = sentence[step];
  const top = highest(scores);
  const labels: Record<number, string> = sentenceLabels;
  const { word: current, index } = typedEvent(trial, step);
  return (
    <div className="word-context">
      <div className="seq-caption">
        <span>{tr('Sentence probabilities (500 ms)')}</span>
        <strong>
          {scores.length} {tr('classes')}
        </strong>
      </div>
      <div className="sentence-track" aria-hidden="true">
        {scores.map((v, i) => (
          <i key={i} style={{ opacity: v / scores[top] }} />
        ))}
      </div>
      <div className="sentence-score">
        <span>{top === recordedSentence ? tr('Top match') : tr('Typed')}</span>
        <span lang="es">{text}</span>
        <b>{percent(scores[recordedSentence])}</b>
      </div>
      {top !== recordedSentence && (
        <div className="sentence-score">
          <span>{tr('Top guess')}</span>
          <span lang="es">{labels[top]}</span>
          <b>{percent(scores[top])}</b>
        </div>
      )}
      <div className="seq-caption">
        <span>{tr('Predicted word embedding')}</span>
        <span>
          {index === null ? tr('Next word') : tr('Typed word')} <b lang="es">{current}</b>
        </span>
      </div>
      <div
        className="word-vector"
        role="img"
        aria-label={tr('Predicted word embedding. Teal is positive and rust is negative.')}
      >
        {word[step].map((v, i) => (
          <i
            key={i}
            title={`${tr('Component')} ${i + 1}  ${v.toFixed(5)}`}
            style={{
              background: v < 0 ? 'var(--copper, #b44c1c)' : 'var(--teal, #176963)',
              opacity: Math.min(1, Math.sqrt(Math.abs(v) / 0.007)),
            }}
          />
        ))}
      </div>
    </div>
  );
}
export function TypingOutput({ head, pause, ...frame }: KeyStep & { head: number }) {
  return (
    <div className="typing-output">
      {[<WordContext {...frame} />, <WordPosition {...frame} />, <Keyboard {...frame} pause={pause} />].map(
        (view, i) => (
          <div key={i} className="readout" data-active={head === i} inert={head !== i}>
            {view}
          </div>
        ),
      )}
    </div>
  );
}
