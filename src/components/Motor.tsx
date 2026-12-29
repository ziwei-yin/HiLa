import { pageLink } from '../lib/pages';
import { useTranslation } from '../lib/language';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import groups from '../data/press.json';
import { fingers, ordinal } from '../lib/metrics';
import layers from '../data/layers.json';
import { followHead, motorScene, traceFrame } from '../lib/motor';
import type { typing as TypingTrials } from '../data/classification.json';
import {
  Classification,
  TypingOutput,
  TypeTrail,
  trialScores,
  trialAt,
  typedEvent,
  topSequenceClass,
} from './Classification';
import { Icon } from './UI';
import { TapOrders } from './TapOrders';
import type { PressSelection } from './Press';

const experiments = [
  {
    name: 'Finger Tapping',
    citation: 'Neuron (2019)',
    paper: 'Kornysheva et al. (2019)',
    doi: '10.1016/j.neuron.2019.01.018',
    dataset: 'Neuron2019',
    description:
      'participants reproduced a memorised sequence, tapping once with each finger in a specified order and rhythm. HiLa predicts which finger tapped, the position of the tap and the sequence.',
    notes: [
      'A and B are two recorded finger orders. Each row shows the most likely sequence class for the selected tap. The demonstration model distinguishes 20 classes, compared with 56 in the full study.',
      'The number beside the fingertip marks the recorded position in the five-tap sequence. Percentages show the predicted probability of each position.',
      'A visual cue specified the order and rhythm. Participants reproduced the sequence from memory after a start signal. Select a finger to compare its position in the two orders.',
    ],
  },
  {
    name: 'Typing',
    citation: 'Nat. Neurosci. (2026)',
    paper: 'Lévy et al. (2026)',
    doi: '10.1038/s41593-026-02303-2',
    dataset: 'SpanishBCBL',
    description:
      'participants typed Spanish sentences from memory. HiLa predicts the key, the position of the letter within the word, and the word and sentence that contain it.',
    notes: [
      'The model often predicts the same sentence across trials. A correct prediction in one window therefore provides little evidence that it can distinguish sentences.',
      'Green marks the recorded position of the letter within the word. Purple shows the predicted probabilities. Spaces have no position label.',
      'Drag along the sentence to inspect each keystroke. A green outline marks the recorded key. Darker orange indicates a higher predicted probability.',
    ],
  },
];

// Reserve the space of the longest variant at the current line width.
function StableText({
  variants,
  active,
  className,
}: {
  variants: ReactNode[];
  active: number;
  className: string;
}) {
  return (
    <p className={`stable-text ${className}`}>
      {variants.map((text, i) => (
        <span key={i} aria-hidden={i !== active} inert={i !== active}>
          {text}
        </span>
      ))}
    </p>
  );
}

// Display the primary task first. Head IDs and feature slices follow the checkpoint.
const tapFactors = [
  { head: 2, name: 'Finger', start: 48, end: 96, center: 190, color: 'var(--copper, #af481d)' },
  { head: 1, name: 'Position', start: 29, end: 48, center: 427, color: 'var(--violet, #62528c)' },
  { head: 0, name: 'Sequence', start: 0, end: 29, center: 607, color: 'var(--teal, #176963)' },
];
const keyFactors = tapFactors.map((f) => ({ ...f, name: ['Context', 'Position', 'Key'][f.head] }));
const primaryHead = tapFactors[0].head;

// Preserve feature order. Pool 25 steps into five equal time bins per feature.
const magnitudes = layers.orders.map((order) =>
  order.mu.map((press) =>
    press.map((feature) =>
      Array.from({ length: 5 }, (_, bin) => {
        const samples = feature.slice(bin * 5, bin * 5 + 5);
        return Math.sqrt(samples.reduce((sum, n) => sum + n * n, 0) / samples.length);
      }),
    ),
  ),
);
const peak = Math.max(...magnitudes.flat(3));
const tapMs = 1800;
const startFrame = (anchor: number) => anchor * 0.72;
const tapsPerOrder = groups[0].order.length;
const orderMs = tapsPerOrder * tapMs;
const replayMs = groups.length * orderMs;

function Split({
  keyFeatures,
  keyStep,
  seq,
  position,
  head,
  changeHead,
  running,
}: {
  keyFeatures?: number[][];
  keyStep: number | null;
  seq: number;
  position: number;
  head: number;
  changeHead: (n: number) => void;
  running: boolean;
}) {
  const { tr, zh } = useTranslation();
  const factors = keyStep === null ? tapFactors : keyFactors;
  const features = keyFeatures ?? magnitudes[seq][position];
  const bar = useRef<HTMLElement>(null);
  const timer = useRef<Animation | null>(null);
  // The underline is the clock. Switching taps must never restart a slide.
  useEffect(() => {
    const animation = bar.current!.animate([{ transform: 'scaleX(0)' }, { transform: 'scaleX(1)' }], {
      duration: orderMs,
      fill: 'both',
    });
    animation.pause();
    timer.current = animation;
    const current = factors.findIndex((factor) => factor.head === head);
    animation.onfinish = () => changeHead(factors[(current + 1) % factors.length].head);
    return () => {
      animation.onfinish = null;
      animation.cancel();
    };
  }, [head, changeHead, factors]);
  useEffect(() => {
    if (running) timer.current?.play();
    else timer.current?.pause();
  }, [head, running]);
  return (
    <div className="motor-split">
      <svg className="motor-paths" viewBox="0 0 740 960" aria-hidden="true">
        <g key={keyStep ?? seq * tapsPerOrder + position}>
          <path
            pathLength={1}
            d={`M530 ${traceFrame.bottom} C530 364 370 318 370 370`}
            stroke="var(--teal, #3c696f)"
          />
          {factors.map(({ name, color, center }) => (
            <path
              key={name}
              pathLength={1}
              stroke={color}
              d={`M370 404 C370 431 ${center} 411 ${center} 445`}
            />
          ))}
        </g>
      </svg>
      <a
        href={
          pageLink('home', 'model', 'order=' + (seq ? 'B' : 'A') + '&finger=' + groups[seq].order[position]) +
          '#method'
        }
        aria-label={tr('Explore the HiLa model architecture')}
      >
        HiLa <span>{tr('shared encoder')}</span>
      </a>
      <div className="motor-factors">
        {factors.map(({ name, start, end, color, head: id }) => (
          <button
            type="button"
            key={name}
            style={{ color }}
            aria-label={tr(name)}
            aria-describedby={`task-role-${id}`}
            aria-pressed={head === id}
            onClick={() => {
              if (head === id && timer.current) timer.current.currentTime = 0;
              changeHead(id);
            }}
            onFocus={() => changeHead(id)}
            onPointerEnter={(event) => {
              if (event.pointerType === 'mouse') changeHead(id);
            }}
          >
            <svg
              className="feature-map"
              viewBox={`0 0 ${end - start} 5`}
              role="img"
              aria-label={
                zh
                  ? `${tr(name)}分支，五个时间段的特征，方格越亮表示激活越强。`
                  : `${name} branch. ${keyStep === null ? end - start + ' ' + tr('features') : tr('Pooled features')} across five time bins. Darker squares indicate stronger activations.`
              }
            >
              {features.slice(start, end).map((feature, x) => (
                <g key={x}>
                  {feature.map((v, y) => (
                    <rect
                      key={y}
                      x={x}
                      y={y}
                      width=".88"
                      height=".88"
                      fill="currentColor"
                      fillOpacity={0.07 + 0.93 * Math.sqrt(v / (keyStep === null ? peak : 255))}
                    />
                  ))}
                </g>
              ))}
            </svg>
            <span>
              {tr(name)}
              <small id={`task-role-${id}`}>
                {zh
                  ? id === primaryHead
                    ? '（主任务）'
                    : '（辅助任务）'
                  : id === primaryHead
                    ? '(Primary task)'
                    : '(Auxiliary task)'}
              </small>
              {head === id && <i className="factor-time" ref={bar} aria-hidden="true" />}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

export function Motor({ pick, seq: selectedSeq, setSeq, finger }: PressSelection) {
  const { tr, zh } = useTranslation();
  const [typingRequested, setTypingRequested] = useState(false);
  const [typing, setTrials] = useState<typeof TypingTrials>();
  const [failed, setFailed] = useState(false);
  const isTyping = typingRequested && !!typing;
  const pending = typingRequested && !typing;
  function prepareTyping() {
    if (typing) return;
    import('../data/classification.json')
      .then(({ default: data }) => setTrials(data.typing))
      .catch(() => {
        setTypingRequested(false);
        setFailed(true);
      });
  }
  const [step, seek] = useState(0);
  const [turn, setTurn] = useState(0);
  const trial = trialAt(turn);
  const typed = typedEvent(trial, step);
  const [keysPlaying, playKeys] = useState(false);
  const [head, changeHead] = useState(primaryHead);
  const canvas = useRef<HTMLCanvasElement>(null);
  const descriptions = experiments.map(({ dataset, description, paper, citation, doi }) => (
    <>
      {zh ? '在 ' : 'In '}
      <a
        href={`https://doi.org/${doi}`}
        target="_blank"
        rel="noopener noreferrer"
        title={`${paper}. ${citation}. DOI ${doi}`}
        aria-label={
          zh
            ? `${dataset}，${paper}，${citation}，在新标签页打开`
            : `${dataset}, ${paper}, ${citation}, opens in a new tab`
        }
      >
        {dataset}
        <Icon name="open" />
      </a>
      {zh ? ' 实验中，' : ', '}
      {tr(description)}
    </>
  ));
  const notes = [
    ...experiments[0].notes.map(tr),
    ...trialScores.flatMap(({ correct, total }) =>
      experiments[1].notes.map((note) => (
        <>
          <strong>
            {zh
              ? `在该训练试次的 ${total} 次按键中，模型正确识别了 ${correct} 次。`
              : `In this training trial, HiLa identified ${correct} of ${total} keys correctly.`}
          </strong>{zh ? null : ' '}
          {tr(note)}
        </>
      )),
    ),
  ];

  const [visible, show] = useState(false);
  const [playing, play] = useState(false);
  const [cycling, cycle] = useState(false);
  const [preview, setPreview] = useState(false);
  const tapping = playing && !preview;
  // The replay runs locally so it won't reset the linked plots on every tap.
  const [cursor, setCursor] = useState(0);
  const selected = selectedSeq * tapsPerOrder + groups[selectedSeq].order.indexOf(finger);
  const active = tapping ? cursor : selected;
  const seq = Math.floor(active / tapsPerOrder);
  const position = active % tapsPerOrder;
  const current = groups[seq].order[position];
  const peer = groups[1 - seq].order.indexOf(current);
  const draw = useRef<ReturnType<typeof motorScene> | null>(null);
  const clock = useRef(0);
  const manual = useRef(false);
  useEffect(() => {
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const preference = () => {
      play(!motion.matches);
      playKeys(!motion.matches);
      cycle(!motion.matches);
    };
    preference();
    motion.addEventListener('change', preference);
    let onScreen = false;
    const update = () => show(onScreen && !document.hidden);
    const observer = new IntersectionObserver(
      ([entry]) => {
        onScreen = entry.intersectionRatio >= 0.35;
        // Paint the starting pose as the soft edge opens. Keep the replay
        // clock paused until enough of the canvas is visible.
        if (!draw.current && !onScreen && entry.intersectionRatio > 0 && !motion.matches) {
          const first = groups[0];
          draw.current = motorScene(canvas.current!);
          draw.current.draw(0, startFrame(first.anchor[0]), first.order[0], 0);
        }
        update();
      },
      { threshold: [0.01, 0.35] },
    );
    observer.observe(canvas.current!);
    document.addEventListener('visibilitychange', update);
    return () => {
      observer.disconnect();
      draw.current?.dispose();
      draw.current = null;
      document.removeEventListener('visibilitychange', update);
      motion.removeEventListener('change', preference);
    };
  }, []);
  useEffect(() => {
    if (!visible) return;
    draw.current ??= motorScene(canvas.current!);
    return followHead(canvas.current!, draw.current);
  }, [visible]);
  useEffect(() => {
    if (!visible || !isTyping || !keysPlaying) return;
    const id = window.setInterval(() => seek((i) => (i + 1) % typing[trial].text.length), 900);
    return () => window.clearInterval(id);
  }, [visible, isTyping, keysPlaying, trial, typing]);
  useEffect(() => {
    if (visible && isTyping) draw.current?.drawKey(trial, step, typing);
  }, [visible, isTyping, trial, step, typing]);
  useEffect(() => {
    if (!visible || !draw.current || isTyping) return;
    if (!tapping) {
      const group = groups[selectedSeq];
      const anchor = group.anchor[group.order.indexOf(finger)];
      if (!manual.current || matchMedia('(prefers-reduced-motion: reduce)').matches) {
        draw.current.draw(selectedSeq, anchor, finger, 1);
        return;
      }
      manual.current = false;
      const start = performance.now();
      let id = 0;
      const tap = (now: number) => {
        const u = Math.min(1, Math.max(0, (now - start) / 380));
        const press = 0.5 - 0.5 * Math.cos(Math.PI * u);
        draw.current!.draw(selectedSeq, anchor - 5 * (1 - press), finger, press);
        if (u < 1) id = requestAnimationFrame(tap);
      };
      id = requestAnimationFrame(tap);
      return () => cancelAnimationFrame(id);
    }
    const start = performance.now() - clock.current;
    let request = 0,
      last = -100;
    let holding = false;
    let previous = -1;
    const tick = (now: number) => {
      request = requestAnimationFrame(tick);
      if (now - last < 32) return;
      last = now;
      // One continuous clock spans A1…A5 and B1…B5, including the hand release.
      const t = Math.max(0, now - start) % replayMs;
      clock.current = t;
      const index = Math.floor(t / tapMs);
      const row = Math.floor(index / tapsPerOrder);
      const group = groups[row];
      const step = index % tapsPerOrder;
      if (index !== previous) {
        setCursor(index);
        previous = index;
        holding = false;
      }
      const anchor = group.anchor[step];
      const digit = group.order[step];
      const dt = t % tapMs;
      const ease = (u: number) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, u)));
      const bend = ease(dt / 410) - ease((dt - 1130) / 360);
      const from = step === 0 ? 0 : Math.round((anchor + group.anchor[step - 1]) / 2);
      const to =
        step === tapsPerOrder - 1 ? group.pred.length - 1 : Math.round((anchor + group.anchor[step + 1]) / 2);
      const frame = from + (anchor - from) * ease(dt / 410) + (to - anchor) * ease((dt - 1130) / 670);
      if (holding && bend === 1) return;
      holding = bend === 1;
      draw.current!.draw(row, frame, digit, bend);
    };
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [visible, isTyping, tapping, selectedSeq, finger]);
  function resumeFromSelection() {
    setCursor(selected);
    clock.current = selected * tapMs + 550;
  }
  function syncSelection() {
    setSeq(seq);
    pick(current);
  }
  function select(row: number, n: number, temporary = false) {
    manual.current = tapping || row !== seq || current !== n;
    setPreview(temporary);
    if (!temporary) play(false);
    pick(n);
    setSeq(row);
  }
  return (
    <section id="explore" aria-labelledby="trace-title">
      <div className="trace-stage">
        <div className="trace-intro">
          <h2 id="trace-title">
            {tr('Decoding movement')}
            <br />
            {tr('in context.')}
          </h2>
          <div className="experiment-choice" role="group" aria-label={tr('Experiment')}>
            {experiments.map(({ name }, i) => (
              <button
                key={name}
                className="experiment-tab"
                type="button"
                aria-label={tr(name)}
                aria-pressed={isTyping === Boolean(i)}
                aria-busy={i === 1 && pending}
                onPointerEnter={i === 1 ? prepareTyping : undefined}
                onFocus={i === 1 ? prepareTyping : undefined}
                onClick={() => {
                  if (typingRequested === Boolean(i)) return;
                  setFailed(false);
                  if (i) prepareTyping();
                  setTypingRequested(Boolean(i));
                  changeHead(primaryHead);
                  setPreview(false);
                }}
              >
                {i && pending
                  ? zh
                    ? '加载中…'
                    : 'Loading…'
                  : i && failed
                    ? zh
                      ? '重新加载'
                      : 'Retry typing'
                    : tr(name)}
              </button>
            ))}
          </div>
          <StableText className="experiment-description" variants={descriptions} active={Number(isTyping)} />
          <p className="experiment-method">
            {tr('We trained HiLa separately on each dataset. Each prediction uses a 500 ms window of magnetoencephalography (MEG) data.')}
          </p>
        </div>
        <div className="motor-art" data-head={head} data-experiment={isTyping ? 'typing' : 'tapping'}>
          <canvas
            ref={canvas}
            width="1480"
            height="1920"
            role="img"
            aria-label={
              isTyping
                ? tr('MEG sensor locations and twelve spatial averages from the selected typing window.')
                : tr(
                    'MEG sensor locations, twelve averaged signals and an animated right hand illustrating the recorded tapping order.',
                  )
            }
          />
          <Split
            keyFeatures={isTyping ? typing[trial].features[step] : undefined}
            key={String(isTyping)}
            keyStep={isTyping ? step : null}
            seq={seq}
            position={position}
            head={head}
            changeHead={changeHead}
            running={visible && cycling}
          />
          <button
            className="factor-play"
            type="button"
            aria-label={cycling ? tr('Pause task slideshow') : tr('Play task slideshow')}
            title={cycling ? tr('Pause task slideshow') : tr('Play task slideshow')}
            onClick={() => cycle(!cycling)}
          >
            <Icon name={cycling ? 'pause' : 'play'} />
          </button>
          {isTyping ? (
            <TypingOutput
              sample={typing[trial]}
              trial={trial}
              head={head}
              step={step}
              pause={() => {
                playKeys(false);
                cycle(false);
              }}
            />
          ) : (
            <Classification head={head} seq={seq} position={position} />
          )}
        </div>
        <div className="trace-controls">
          {isTyping ? (
            <>
              <div className="motor-heading">
                <button
                  className="motor-play"
                  type="button"
                  aria-label={keysPlaying ? tr('Pause typing') : tr('Play typing')}
                  onClick={() => playKeys(!keysPlaying)}
                >
                  <Icon name={keysPlaying ? 'pause' : 'play'} />
                </button>
                <p id="trace-summary">
                  {tr('Typed')} {tr(typed.key)}{' '}
                  <span>
                    {typed.index === null
                      ? tr('between words')
                      : zh
                        ? `${typed.word} 的第 ${typed.index + 1} 个字母`
                        : `letter ${typed.index + 1} in ${typed.word}`}
                  </span>
                </p>
              </div>
              <TypeTrail
                turn={turn}
                rotate={(delta) => {
                  setTurn((t) => t + delta);
                  seek(0);
                }}
                step={step}
                pause={() => playKeys(false)}
                seek={seek}
              />
              <StableText className="motor-note" variants={notes} active={3 + 3 * trial + head} />
              <a href={pageLink('home', 'analysis') + '#typing'}>
                {tr('Explore typing results')} <Icon name="arrow" />
              </a>
            </>
          ) : (
            <>
              <div className="motor-heading">
                <button
                  className="motor-play"
                  aria-label={playing ? tr('Pause tapping') : tr('Play tapping')}
                  onClick={() => {
                    manual.current = false;
                    if (playing) syncSelection();
                    else resumeFromSelection();
                    play(!playing);
                  }}
                >
                  <Icon name={playing ? 'pause' : 'play'} />
                </button>
                <p id="trace-summary" aria-live={playing ? 'off' : 'polite'}>
                  {tr(fingers[current])}{zh ? null : ' '}
                  <span>
                    {zh
                      ? `在顺序 ${seq ? 'B' : 'A'} 中排第 ${position + 1}，在顺序 ${seq ? 'A' : 'B'} 中排第 ${peer + 1}`
                      : `${ordinal[position + 1].toLowerCase()} in ${seq ? 'B' : 'A'}, ${ordinal[peer + 1].toLowerCase()} in ${seq ? 'A' : 'B'}`}
                  </span>
                </p>
              </div>
              <div
                data-order={head === 1}
                onPointerLeave={() => {
                  if (!preview) return;
                  resumeFromSelection();
                  setPreview(false);
                }}
              >
                <TapOrders
                  seq={seq}
                  finger={current}
                  select={select}
                  predict={head === 0 ? topSequenceClass : undefined}
                />
              </div>
              <StableText className="motor-note" variants={notes} active={head} />
              <a
                href={
                  pageLink('home', 'model', 'order=' + (seq ? 'B' : 'A') + '&finger=' + current) +
                  '#scores-demo'
                }
              >
                {tr('Explore model scores')} <Icon name="arrow" />
              </a>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
