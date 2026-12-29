import { ChartFigure, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import * as Toggle from '@radix-ui/react-toggle-group';
import { type CSSProperties, useState } from 'react';
import KeyRates from './KeyRates';
import sequences from '../data/sentences.json';
import { ids, clamp, series } from '../lib/metrics';
import { Chapter, DataSheet, Range, trackRow, useWidth, Icon } from './UI';

// Keep second choice distinct from a recorded key missing from the top five.
const colors = [series[0], series[2], series[3], series[1], series[4]];
// Centre the leading prediction on the stem and fan out the other candidates.
const offsets = [0, -1, 1, -2, 2];
const display = (v: string) => (v === ' ' ? '␣' : v);
const wordIndex = (s: string, i: number) => (s[i] === ' ' ? null : String(i - s.lastIndexOf(' ', i - 1) - 1));

// The scrubber and both probability plots share the same horizontal scale.
const plotLeft = 31;
const plotRight = 5;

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
  const { tr, zh } = useTranslation();
  const [ref, w, plotSize] = useWidth(648);
  const left = plotLeft,
    right = w - plotRight,
    bottom = 114,
    step = (right - left) / truth.length;
  const y = (score: number) => bottom - score * 0.96;
  const x = (i: number) => left + step * (i + 0.5);
  function find(el: SVGElement, cx: number) {
    select(clamp(Math.floor((cx - el.getBoundingClientRect().left - left) / step), 0, truth.length - 1));
  }
  const row = candidates[active],
    real = truth[active],
    matched = real === null ? -1 : row.labels.indexOf(real);
  return (
    <div className="key-probabilities" data-plot="probabilities">
      <div ref={ref} className="letter-plot">
        <div className="pair">
          <b>
            <Term name={heading === 'Key' ? 'Key' : 'Word position'}>
              {zh
                ? heading === 'Key'
                  ? '按键概率（%）'
                  : '词内位置概率（%）'
                : heading + ' probability (%)'}
            </Term>
          </b>
          <span data-miss={real !== null && matched < 0 ? true : undefined}>
            {real == null
              ? tr('Space has no position')
              : display(real) +
                (zh ? '，' : ', ') +
                (matched < 0 ? tr('Outside top five') : tr('Rank') + ' ' + (matched + 1))}
          </span>
        </div>
        <svg
          role="img"
          aria-label={
            zh
              ? `每次预测中概率最高的五个候选${heading === 'Key' ? '按键' : '词内位置'}。圆圈标出实际类别。`
              : `Five ${heading.toLowerCase()} candidates per keystroke. A circle marks the observed class.`
          }
          className="scrub"
          {...plotSize(bottom + 25)}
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
              <line x1={left} x2={right} stroke="var(--line)" />
            </g>
          ))}
          <rect
            width={step}
            height={bottom + 3}
            x={x(active) - step / 2}
            y={7}
            fill="var(--chart-primary)"
            fillOpacity=".12"
          />
          {candidates.map(({ labels, p }, j) => (
            <g key={j}>
              <g className="stem-data" style={{ '--step': j / candidates.length } as CSSProperties}>
                <line
                  x1={x(j)}
                  y1={bottom}
                  x2={x(j)}
                  y2={y(p[0])}
                  stroke="var(--chart-muted)"
                  strokeOpacity=".75"
                />
                {p.map((v, k) => {
                  const cx = x(j) + offsets[k] * Math.min(step * 0.14, 2.8);
                  return (
                    <g key={k}>
                      <circle
                        cx={cx}
                        cy={y(v)}
                        r={Math.min(step * 0.23, k === 0 ? 3.7 : 2.5)}
                        fill={colors[k]}
                      />
                      {truth[j] === labels[k] && (
                        <circle
                          cx={cx}
                          cy={y(v)}
                          r={Math.min(step * 0.45, 6.2)}
                          fill="none"
                          stroke="var(--ink)"
                          strokeWidth="1.2"
                        />
                      )}
                    </g>
                  );
                })}
              </g>
              {step > 12 && (
                <text
                  x={x(j)}
                  y={bottom + 19}
                  textAnchor="middle"
                  style={{ fill: labels[0] === truth[j] ? 'var(--ink)' : 'var(--muted)' }}
                >
                  {display(labels[0])}
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>
      <div className="rankings" aria-label={
          zh
            ? (heading === 'Key' ? '候选按键' : '候选词内位置') + '及其预测概率'
            : heading + ' candidates at the selected keystroke'
        }>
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
// The ranked predictions come from three selected validation trials in Fig. S4.
const ranks = sequences.map(({ text, key }) => key.map(({ labels }, i) => labels.indexOf(text[i])));
const longest = Math.max(...ranks.map((row) => row.length));

export function Typing() {
  const { tr, zh } = useTranslation();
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
      title="Keystroke decoding"
      intro={
        zh ? (
          <>
            参与者凭记忆输入西班牙语句子。当概率最高的预测有误时，实际按键在候选列表中排第几？例如，句子 1 的第 10 次按键是 <b>o</b>，模型将 <b>i</b> 排在第一位，<b>o</b> 排在第二位。该句共出现 10 次误判，其中 7 次的实际按键仍排在前五位。选择短线可查看单次预测，也可比较<a href="#key-rates">各按键在测试集上的表现</a>。
          </>
        ) : (
          <>
            Participants typed Spanish sentences from memory. When the top prediction was incorrect, where
            did the recorded key rank? On the tenth keystroke of the first sentence, HiLa ranked <b>i</b>{' '}
            first and the recorded key <b>o</b> second. The correct key ranked among the top five in seven
            of the ten errors in this sentence. Select a mark to inspect a prediction or compare{' '}
            <a href="#key-rates">test results by key</a>.
          </>
        )
      }
    >
      <ChartFigure className="sentence-explorer">
        <div className="sentence-head">
          <span>{zh ? '例句' : 'Sentence'}</span>
          <span className="order-heading">{zh ? '按键顺序' : 'Keystrokes in order'}</span>
          <div className="rank-legend">
            <span>
              <i className="first" />
              {zh ? '第一名' : 'First choice'}
            </span>
            <span>
              <i className="other" />
              {zh ? '第二至第五名' : 'Ranks 2–5'}
            </span>
            <span>
              <i className="miss" />
              {tr('Outside top five')}
            </span>
          </div>
          <span>{zh ? '首选命中' : 'Top 1'}</span>
          <span>{zh ? '前五命中' : 'Top 5'}</span>
        </div>
        <Toggle.Root
          className="row-track"
          type="single"
          aria-label={tr('Spanish sentence')}
          value={String(sample)}
          onValueChange={(v) => {
            if (v) show(+v);
          }}
        >
          {ranks.map((row, i) => (
            <Toggle.Item
              key={i}
              value={String(i)}
              className="sentence-row"
              onPointerEnter={trackRow}
              aria-controls="example-keys"
              onClick={(event) => {
                const index = (event.target as HTMLElement).dataset.keystroke;
                if (index !== undefined) select(Number(index));
                else if (i !== sample) select(0);
              }}
            >
              <span>{tr('Sentence ' + (i + 1))}</span>
              <span
                className="rank-strip"
                data-plot="ranks"
                style={{ gridTemplateColumns: `repeat(${longest}, 1fr)` }}
                aria-hidden="true"
              >
                {row.map((rank, j) => (
                  <i
                    key={j}
                    data-keystroke={j}
                    className={
                      (rank === 0 ? 'first' : rank < 0 ? 'miss' : 'other') +
                      (sample === i && j === active ? ' at-key' : '')
                    }
                  />
                ))}
              </span>
              {[1, 5].map((k) => (
                <span key={k}>
                  <span className="sr-only">{zh ? '前 ' + k + ' 名 ' : 'Top ' + k + ' '}</span>
                  {((100 * row.filter((r) => r >= 0 && r < k).length) / row.length).toFixed(1)}%
                </span>
              ))}
            </Toggle.Item>
          ))}
        </Toggle.Root>
        <div className="pair sentence-caption">
          <h3 id="selected-sentence">{tr('Sentence ' + (sample + 1))}</h3>
          <b className="sentence-accuracy">
            {zh
              ? `正确识别 ${correct} / ${count} 次（${accuracy.toFixed(2)}%）`
              : `${correct} / ${count} correct (${accuracy.toFixed(2)}%)`}
          </b>
          <DataSheet
            title={tr('Typing example') + ' ' + (sample + 1)}
            headers={[
              'Keystroke',
              'Output',
              'Observed',
              ...ids(5).flatMap((i) => [tr('Rank') + ' ' + (i + 1), 'P' + (i + 1) + (zh ? '（%）' : ' (%)')]),
            ]}
            rows={key.flatMap((_, i) =>
              [key, position].map((head, j) => [
                i + 1,
                j ? 'Position' : 'Key',
                j ? (positions[i] ?? '—') : display(text[i]),
                ...head[i].labels.flatMap((s, k) => [display(s), head[i].p[k].toFixed(4)]),
              ]),
            )}
            source="Spanish typing examples"
          >
            {tr(
              'A space is shown as ␣ and has no position label. Positions start at zero within each word. The five displayed probabilities need not sum to 100%.',
            )}
          </DataSheet>
        </div>
        <div
          className="typing-stage"
          id="example-keys"
          role="group"
          aria-labelledby="selected-sentence"
          style={
            {
              '--axis-left': plotLeft + 'px',
              '--axis-right': plotRight + 'px',
              '--key-count': count,
              '--cursor': ((active + 0.5) / count) * 100 + '%',
            } as CSSProperties
          }
        >
          <div className="type-bar">
            <div className="key-scrubber">
              <div className="transcript" lang="es" aria-label={text}>
                {/* On phones, size the transcript for the longest wrapped example. */}
                {sequences.map((s, i) => (
                  <div key={i} aria-hidden={i !== sample}>
                    {i !== sample
                      ? s.text.replaceAll(' ', '␣')
                      : letters.map((l, i) => (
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
                ))}
              </div>
              <div className="key-rail">
                <Range
                  label="Keystroke"
                  n={count}
                  value={active}
                  change={select}
                  text={
                    (letters[active] === ' ' ? tr('Space') : letters[active]) +
                    (zh ? '，' : ', ') +
                    (active + 1) +
                    ' ' +
                    tr('of') +
                    ' ' +
                    count
                  }
                />
              </div>
            </div>
            <div className="key-actions">
              <span>
                {tr('Key')} <b>{active + 1}</b> {tr('of')} {count}
              </span>
              <button onClick={nextMiss}>
                {tr('Next misclassification')} <Icon name="arrow" />
              </button>
            </div>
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
              {tr('Observed class')}
            </span>
            <span>{tr('␣ Space')}</span>
            <span>{tr('Word positions start at 0')}</span>
            <a href="#key-rates" onClick={() => reset((v) => v + 1)}>
              {tr('Compare “')}
              {letters[active] === ' ' ? tr('Space') : letters[active]}
              {tr('” across splits')} <Icon name="down" />
            </a>
          </div>
        </div>
        <figcaption>
          {zh
            ? '我们从一位参与者的验证集中选取了符合条件且按键识别准确率最高的三个句子。每个窗口覆盖按键前 200 毫秒至按键后 300 毫秒。图中的概率为离线解码的估计值。'
            : 'These three sentences had the highest keystroke accuracy among the eligible validation sentences for one participant. Each window spans 200 ms before to 300 ms after a keystroke. The probabilities are estimates from offline decoding.'}
        </figcaption>
      </ChartFigure>
      <KeyRates
        key={follow}
        letter={letters[active]}
        position={positions[active]}
        event={sample * 100 + active}
      />
    </Chapter>
  );
}
