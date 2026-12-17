import { useLayoutEffect, useRef, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { fingers, heads, mean, prob, signed, sd } from '../lib/metrics';
import { Caption, Chapter, Choice, DataSheet, Icon } from './UI';
import { Distribution, IndexControl } from './Distribution';
import type { PressSelection } from './Press';
import { LayerTrace, Latent, Pooling } from './LayerSignals';
import study from '../data/ablation.json';
import orders from '../data/press.json';
const modules = [
  'Full model',
  'Channel mixer',
  'Axial attention',
  'KL penalty',
  'Branch TCN',
  'Pointwise conv.',
  'Single scale',
  'Multiscale conv.',
  'Adapter',
];
const description = [
  'All modules are present. This ablation study has its own matched baseline.',
  'A linear projection mixes the adapted MEG channels at each time point.',
  'Spatial and temporal attention combine information across the sensors and the pooled time steps.',
  'A KL term regularizes the latent distribution during training. The decoder uses its mean at inference.',
  'Each branch processes its assigned features with a temporal convolutional network before pooling.',
  'Pointwise convolutions mix features from the parallel filters at each pooled time step.',
  'This variant replaces the parallel temporal filters with a single scale.',
  'Parallel kernels capture activity over different time scales. Pooling reduces the number of time steps.',
  'A participant-specific layer aligns the signal before the shared channel projection.',
];

function Original() {
  const [index, change] = useState(1);
  const [large, zoom] = useState(false);
  return (
    <Dialog.Root>
      <Dialog.Trigger className="text-link">
        <Icon name="open" />
        Paper diagrams
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content className="sheet diagram-sheet">
          <div className="pair">
            <Dialog.Title>Paper diagrams</Dialog.Title>
            <Dialog.Close className="circle" aria-label="Close diagrams">
              <Icon name="close" />
            </Dialog.Close>
          </div>
          <div className="pair">
            <Choice
              label="Original figure"
              index={index}
              set={(v) => {
                change(v);
                zoom(false);
              }}
              options={['Fig. 1 · Overview', 'Fig. 2 · Model']}
            />
            <button className="text-link" onClick={() => zoom(!large)}>
              {large ? 'Fit' : 'Zoom in'}
            </button>
          </div>
          <Dialog.Description>
            {index
              ? 'The shared encoder and factorized prediction branches.'
              : 'The datasets, learning objectives and experimental design.'}
          </Dialog.Description>
          <div className="sheet-body" tabIndex={0} role="region" aria-label="Original paper figure">
            <img
              alt={
                index
                  ? 'Participant adapter, shared encoder and the three heads'
                  : 'Finger tapping and typing experiments, labels and objectives'
              }
              className={large ? 'actual-size' : ''}
              src={index ? './figures/model.png' : './figures/overview.png'}
            />
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
const stages = ['Alignment', 'Encoding', 'Branches'];
const links = [
  [8, 1],
  [7, 5, 2],
  [3, 4],
];
function Journey({ seq, setSeq, finger, pick, select }: PressSelection & { select: (v: number) => void }) {
  const [stage, focus] = useState(0);
  const strip = useRef<HTMLDivElement>(null);
  const pinned = useRef<HTMLDivElement>(null);
  const group = orders[seq];
  const pos = group.order.indexOf(finger);
  const fields = { seq, pos, pick };
  function line() {
    const stick = pinned.current!;
    const nav = Number.parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop);
    const top = matchMedia('(max-width:850px) and (min-height:661px)').matches
      ? Math.max(nav, stick.getBoundingClientRect().bottom)
      : nav;
    return top + (innerHeight - top) * 0.5;
  }
  useLayoutEffect(() => {
    const el = strip.current!;
    let raf = 0;
    const update = () => {
      raf = 0;
      const aim = line(),
        box = el.getBoundingClientRect();
      if (box.top > innerHeight || box.bottom < 0) return;
      const active = [...el.children].findIndex((n) => n.getBoundingClientRect().bottom > aim);
      focus(active < 0 ? 2 : active);
    };
    const schedule = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    const watch = new ResizeObserver(schedule);
    watch.observe(el);
    watch.observe(pinned.current!);
    schedule();
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    return () => {
      watch.disconnect();
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
      cancelAnimationFrame(raf);
    };
  }, []);
  function visit(n: number) {
    const rect = strip.current!.children[n].getBoundingClientRect();
    window.scrollBy({ top: rect.top + rect.height / 2 - line() });
  }
  return (
    <figure className="walkthrough">
      <div className="tools">
        <span className="model-caption">
          <b>Figure 2</b> · Tapping checkpoint
        </span>
        <Original />
      </div>
      <div className="journey">
        <div className="pinned-model" ref={pinned}>
          <div className="diagram-window" data-stage={stage}>
            <img
              src="./figures/model.png"
              width={2400}
              height={1132}
              loading="lazy"
              alt="HiLa encoder. A participant adapter and channel mixer feed multiscale filters and axial attention. The latent bottleneck splits into three temporal branches."
            />
          </div>
          <div className="stage-steps" role="group" aria-label="Model diagram">
            {stages.map((name, i) => (
              <button key={name} aria-pressed={stage === i} onClick={() => visit(i)}>
                <span>0{i + 1}</span>
                {name}
              </button>
            ))}
          </div>
          <div className="chosen-example">
            <Choice label="Model order" options={['Order A', 'Order B']} index={seq} set={setSeq} />
            <IndexControl
              label="Press"
              count={5}
              index={pos}
              change={(i) => pick(group.order[i])}
              format={(n) => n + 1 + ' · ' + fingers[group.order[n]]}
            />
          </div>
          <div className="study-links">
            <span>Ablate</span>
            {links[stage].map((i) => (
              <a key={i} href="#ablation" onClick={() => select(i)}>
                {modules[i]}
              </a>
            ))}
          </div>
        </div>
        <div className="journey-plots" ref={strip}>
          <section aria-label="Channel mixing">
            <h3>Align the recording</h3>
            <p>
              A participant-specific adapter aligns 273 channels. The mixer projects them onto 96 features.
              Each line tracks the root mean square (RMS) of these features across a 500 ms window.
            </p>
            <LayerTrace {...fields} />
            <p className="figure-note">
              The {fingers[finger].toLowerCase()} press is number {pos + 1} in order {seq ? 'B' : 'A'}. Each
              curve averages one aligned window per trial, with equal weight per participant.
            </p>
          </section>
          <section aria-label="Temporal filters">
            <h3>Read the signal at five scales</h3>
            <p>
              Five parallel filters span 3 to 32 samples. The curves show RMS output for each kernel at the
              selected press. Pooling reduces 50 time samples to 25 steps, then attention operates across
              features and time.
            </p>
            <LayerTrace {...fields} filtered />
            <Pooling seq={seq} pos={pos} />
          </section>
          <section aria-label="Inspect the latent representation">
            <h3>Follow the split</h3>
            <p>
              At each step, HiLa divides 96 features into three branches. The colours show signed latent
              values averaged over aligned windows. Read time from top to bottom and select a feature to
              inspect its value.
            </p>
            <Latent seq={seq} pos={pos} />
          </section>
        </div>
      </div>
      <Caption source="Checkpoint activations.">
        All three views use the same {group.trials} trials from {group.people} participants as order{' '}
        {seq ? 'B' : 'A'} in the <a href="#scores-demo">press decoder</a>. Each window maximizes overlap
        with a press. Training uses the labels as supervision. The trained network receives MEG and the
        participant index.
      </Caption>
      <details>
        <summary>Compare the tapping and typing configurations</summary>
        <p>
          The same architecture can decode a key, its position in a word and the surrounding context. The
          typing task uses a word embedding and a sentence label. Space has no position target.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model configuration</th>
                <th>Finger tapping</th>
                <th>Spanish typing</th>
              </tr>
            </thead>
            <tbody>
              {[
                ['Sampling frequency', '100 Hz', '50 Hz'],
                ['Input samples × channels', '50 × 273', '25 × 306'],
                ['Pooled steps × features', '25 × 96', '12 × 408'],
                ['Target features', '48 · Finger', '286 · Key'],
                ['Event features', '19 · Position', '61 · Position'],
                ['Context features', '29 · Sequence', '61 · Word and sentence'],
              ].map(([a, b, c]) => (
                <tr key={a}>
                  <th>{a}</th>
                  <td>{b}</td>
                  <td>{c}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

export function Architecture(selection: PressSelection) {
  const [row, select] = useState(8),
    [point, inspect] = useState(0);
  const [metric, choose] = useState(0);
  const data = metric ? study.auxiliary[metric - 1] : study;
  const entry = data.rows[row];
  const ticks = metric === 1 ? [-6, -5, -4, -3, -2, -1, 0, 1, 2] : [-14, -12, -10, -8, -6, -4, -2, 0];
  const hi = Math.ceil(Math.max(...data.rows.flatMap((r) => r.deltas))) + 0.1;
  const lo = Math.floor(Math.min(...data.rows.flatMap((r) => r.deltas)));
  return (
    <Chapter
      id="method"
      title="From one window to three labels"
      intro={
        <>
          Follow a press through HiLa. The paper diagram moves with the explanation. Choose a different
          press to see the measured activations change at each stage.
        </>
      }
    >
      <Journey {...selection} select={select} />
      <figure className="ablation" id="ablation">
        <div className="pair">
          <h3>Which components matter?</h3>
        </div>
        <div className="tools">
          <Choice label="Ablation measure" options={heads} index={metric} set={choose} />
          <DataSheet
            title={heads[metric] + ' ablations'}
            headers={['Condition', 'Seed 0', 'Seed 1', 'Seed 2', 'Seed 3', 'Mean', 'SD', 'p', 'q']}
            source="Figure 3 · Four seed means and paper supplement"
            rows={data.rows.map((d, i) => [
              modules[i],
              ...d.deltas.map((x) => signed(x, 4)),
              signed(mean(d.deltas), 4),
              sd(d.deltas).toFixed(4),
              prob(d.raw),
              prob(d.q),
            ])}
          >
            Signed changes from the matched tapping baseline, in percentage points. Each dot is a five-fold
            seed mean. The paper reports p and q for the finger comparison only.
          </DataSheet>
        </div>
        <div className="mechanism">
          <b>
            {row === 6 ? 'Single scale' : row ? 'Without ' + modules[row].toLowerCase() : 'Full model'} ·{' '}
            {signed(mean(entry.deltas))} pp
          </b>{' '}
          {description[row]}
        </div>
        <Distribution
          names={modules.map((v, i) => (i === 6 || i === 0 ? v : '− ' + v))}
          rows={data.rows.map((r) => r.deltas)}
          ticks={ticks}
          low={Math.min(lo, ticks[0])}
          high={Math.max(hi, ticks.at(-1)!)}
          active={row}
          point={point}
          set={(n, p) => {
            select(n);
            inspect(p);
          }}
          unit={heads[metric] + ' accuracy change (pp)'}
          q={metric ? undefined : data.rows.map((d) => d.q)}
        />
        <div className="inspection">
          <IndexControl
            label="Inspect"
            format={(n) => 'Seed ' + n}
            count={4}
            index={point}
            change={inspect}
          />
          <span>Baseline {data.baseline[point].toFixed(3)}%</span>
          <b>
            {modules[row]} · {(data.baseline[point] + entry.deltas[point]).toFixed(3)}% (
            {signed(entry.deltas[point], 3)} pp)
          </b>
        </div>
        <Caption source="Figure 3 · Tapping only.">
          Each dot subtracts the full-model accuracy at the same seed. Diamonds show mean ± standard
          deviation (SD) over four seeds. Changes are in percentage points (pp).{' '}
          {metric
            ? 'These additional outputs come from the same ablation runs. The paper reports tests for the finger comparison only.'
            : 'The reported two-sided Wilcoxon tests use 20 paired folds, with Benjamini–Hochberg correction across eight ablations. Removing the adapter has the largest effect.'}
        </Caption>
      </figure>
    </Chapter>
  );
}
