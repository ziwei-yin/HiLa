import { ChartFigure, labelProps } from './ChartHelp';
import type { CSSProperties, KeyboardEvent } from 'react';
import { useTranslation } from '../lib/language';
import { pageLink } from '../lib/pages';
import { EncoderGraphic, moduleWidths, branchInks } from './EncoderGraphic';
import { Icon } from './UI';

type Part = {
  name: string;
  label: string;
  detail: string;
  measure: string;
  values: [string, string];
  stage: number;
  metric?: number;
};

// The dimensions are per example (batch dimension omitted). Illustration order
// is independent of the latent slice order in each trained network.
const modules: (Part & { brief: string })[] = [
  {
    name: 'MEG input window',
    label: 'MEG',
    brief: 'MEG',
    detail:
      'Each input contains 500 ms of MEG data, sampled at 100 Hz for tapping and 50 Hz for typing. The participant ID determines which adapter the model uses.',
    measure: 'Samples × sensors',
    values: ['50 × 273', '25 × 306'],
    stage: 0,
  },
  {
    name: 'Participant adapter',
    label: 'Adapter',
    brief: 'Align',
    detail:
      'Each participant has a separate feedforward network. It transforms the signal at each time point to align recordings across participants without changing the number of channels.',
    measure: 'Samples × channels',
    values: ['50 × 273', '25 × 306'],
    stage: 0,
  },
  {
    name: 'Linear channel mixer',
    label: 'Mixer',
    brief: 'Mix',
    detail:
      'The same linear map combines the aligned sensor channels at every time point. Its outputs form the input to all five temporal filters.',
    measure: 'Samples × features',
    values: ['50 × 96', '25 × 160'],
    stage: 0,
  },
  {
    name: 'Multiscale temporal convolution',
    label: 'Multiscale',
    brief: 'Filter',
    detail:
      'Five filters run in parallel over different spans of time. HiLa concatenates their outputs, averages adjacent time steps and mixes features with a 1 × 1 convolution.',
    measure: 'Steps × tokens × channels',
    values: ['25 × 15 × 96', '12 × 25 × 160'],
    stage: 1,
  },
  {
    name: 'Axial Transformer',
    label: 'Attention',
    brief: 'Attn.',
    detail:
      'Attention operates first across feature tokens at each time step and then across time for each token. The pooling layer uses learned weights to combine the tokens into a small set of vectors at each step.',
    measure: 'Steps × summaries × width',
    values: ['25 × 2 × 40', '12 × 3 × 72'],
    stage: 1,
  },
  {
    name: 'Variational bottleneck',
    label: 'Latent',
    brief: 'Latent',
    detail:
      'At each time step, the model estimates the mean μ and log variance of the latent variables. Each branch receives a different subset of μ. The KL penalty applies only during training.',
    measure: 'Steps × latent features',
    values: ['25 × 96', '12 × 408'],
    stage: 2,
  },
];

type Branch = Part & { outputs: [string, string]; metric: number };
const branches: Branch[] = [
  {
    name: 'Target branch',
    label: 'Target',
    outputs: ['Finger', 'Key'],
    detail:
      'For tapping, the primary task distinguishes the five fingers and a “no press” class. For typing, it distinguishes the 26 letters and the space bar.',
    measure: 'Steps × target features',
    values: ['25 × 48', '12 × 286'],
    stage: 2,
    metric: 0,
  },
  {
    name: 'Position branch (event)',
    label: 'Position',
    outputs: ['Tap number', 'Position in word'],
    detail:
      'This head predicts the tap number within the five-press sequence or the letter position within a word. Spaces have no position label.',
    measure: 'Steps × position features',
    values: ['25 × 19', '12 × 61'],
    stage: 2,
    metric: 2,
  },
  {
    name: 'Context branch',
    label: 'Context',
    outputs: ['Sequence', 'Word & sentence'],
    detail:
      'For tapping, this branch identifies the sequence defined by finger order and rhythm. For typing, two heads predict a word embedding and a sentence class.',
    measure: 'Steps × context features',
    values: ['25 × 29', '12 × 61'],
    stage: 2,
    metric: 1,
  },
];
export const parts: Part[] = [...modules, ...branches];
export const moduleInk = (index: number) => branchInks[index - modules.length];
export const stageNames = ['Alignment', 'Encoding', 'Branches'];

type Props = {
  seq: number;
  pos: number;
  active: number;
  select: (index: number) => void;
};

const step = (i: number) => (i + parts.length) % parts.length;

export function ModulePager({
  active,
  select,
  compact,
}: Pick<Props, 'active' | 'select'> & { compact?: boolean }) {
  const { tr } = useTranslation();
  return (
    <div className={compact ? 'diagram-pager' : 'flow-pager'}>
      <button type="button" aria-label={tr('Previous module')} onClick={() => select(step(active - 1))}>
        <Icon name="arrow" />
      </button>
      {!compact && (
        <span>
          {active + 1} / {parts.length}
        </span>
      )}
      <button type="button" aria-label={tr('Next module')} onClick={() => select(step(active + 1))}>
        <Icon name="arrow" />
      </button>
    </div>
  );
}

export function ModelFlow({ seq, pos, active, select }: Props) {
  const { tr, zh } = useTranslation();
  const part = parts[active];

  function control(i: number) {
    return {
      'aria-label': tr(parts[i].name) + (i >= modules.length ? (zh ? '（TCN）' : ' (TCN)') : ''),
      'aria-pressed': active === i,
      'aria-controls': 'flow-explanation model-stage',
      id: 'module-' + i,
      onClick: () => select(i),
      onKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => {
        const keys: Record<string, number> = {
          ArrowLeft: step(i - 1),
          ArrowUp: step(i - 1),
          ArrowRight: step(i + 1),
          ArrowDown: step(i + 1),
          Home: 0,
          End: parts.length - 1,
        };
        const next = keys[event.key];
        if (next === undefined) return;
        event.preventDefault();
        select(next);
        document.getElementById('module-' + next)?.focus({ preventScroll: true });
      },
    };
  }

  return (
    <ChartFigure className="model-flow" aria-label={tr('Model architecture')}>
      <div className="flow-grid">
        <div className="flow-input" role="group" aria-label={tr('Shared encoder')}>
          <EncoderGraphic seq={seq} pos={pos} active={active} select={select} />
          <div
            className="flow-labels"
            style={{ gridTemplateColumns: moduleWidths.map((w) => w + 'fr').join(' ') }}
          >
            {modules.map(({ name, label, brief }, i) => (
              <button type="button" className="flow-module" key={name} {...control(i)}>
                <span>
                  <span className="flow-full">
                    {tr(label)}
                    {i === 0 && <span className="flow-ms"> 500 ms</span>}
                  </span>
                  <span className="flow-short">{tr(brief)}</span>
                </span>
              </button>
            ))}
          </div>
        </div>
        <table>
          <thead>
            <tr>
              <th scope="col">{tr('Branch')}</th>
              <th scope="col">
                <a href="#scores-demo">{zh ? '手指敲击' : 'Tapping'}</a>
              </th>
              <th scope="col">
                <a href={pageLink('model', 'analysis') + '#typing'}>{zh ? '西语打字' : 'Typing'}</a>
              </th>
            </tr>
          </thead>
          <tbody>
            {branches.map(({ label, outputs }, i) => (
              <tr key={label} style={{ '--branch': branchInks[i] } as CSSProperties}>
                <th scope="row">
                  <button
                    className="flow-branch"
                    type="button"
                    aria-description={
                      zh
                        ? (i === 0 ? '主任务。' : '辅助任务。') +
                          '各分支用独立的时序卷积网络（TCN）整合时间信息。'
                        : (i === 0 ? 'Primary task. ' : 'Auxiliary task. ') +
                          'Each branch has its own temporal convolutional network (TCN).'
                    }
                    {...control(i + modules.length)}
                  >
                    <span className="flow-tcn">TCN</span>
                    {tr(label)}
                  </button>
                </th>
                {outputs.map((value) => (
                  <td key={value}>
                    <button
                      className="flow-output"
                      type="button"
                      {...labelProps(value, zh)}
                      aria-controls="flow-explanation model-stage"
                      onClick={() => select(i + modules.length)}
                    >
                      {tr(value)}
                    </button>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flow-explanation" id="flow-explanation">
        <div className="flow-description">
          <div className="flow-heading">
            <strong aria-live="polite" aria-atomic="true" style={{ color: moduleInk(active) }}>
              {tr(part.name)}
            </strong>
            <ModulePager active={active} select={select} />
          </div>
          {/* Reserve the tallest note at the current font size. Moving across
              the feature map below should never shift it under the pointer. */}
          <div className="flow-notes">
            {parts.map(({ name, detail, metric }, index) => (
              <div key={name} aria-hidden={index !== active} className="flow-note">
                {metric !== undefined && (
                  <span className="flow-sequence">
                    {zh
                      ? '时序卷积网络（TCN）→ 时间均值池化 → 线性投影 → 预测头'
                      : 'TCN → Mean pooling over time → Linear projection → Head'}
                  </span>
                )}
                {tr(detail)}
              </div>
            ))}
          </div>
        </div>
        <div className="flow-stats">
          <strong>{tr(part.measure)}</strong>
          <dl>
            {['Neuron2019', 'SpanishBCBL'].map((dataset, i) => (
              <div key={dataset}>
                <dt>{dataset}</dt>
                <dd>{part.values[i]}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
      <figcaption>
        {zh ? (
          <>
            选择模块可查看相应的激活图。曲线显示
            <a href="#scores-demo">
              顺序 {seq ? 'B' : 'A'} 中第 {pos + 1} 次敲击
            </a>
            时 12 个通道各自的平均波形。
          </>
        ) : (
          <>
            Select a module to view its activations below. The traces show the mean signal in each of 12 channels for{' '}
            <a href="#scores-demo">
              tap {pos + 1} in order {seq ? 'B' : 'A'}
            </a>
            .
          </>
        )}
      </figcaption>
    </ChartFigure>
  );
}
