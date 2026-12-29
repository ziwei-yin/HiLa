import { ChartFigure } from './ChartHelp';
import { ModelFlow, ModulePager, parts, moduleInk, stageNames as stages } from './ModelFlow';
import { useTranslation } from '../lib/language';
import { useChartColors } from '../lib/useChartColors';
import { useState, type CSSProperties } from 'react';
import { fingers, heads, mean, prob, signed, sd } from '../lib/metrics';
import { Chapter, Choice, DataSheet } from './UI';
import { Distribution } from './Distribution';
import { TapOrders } from './TapOrders';
import type { PressSelection } from './Press';
import { LayerTrace, Latent, Pooling, branchFeature, featureMetric } from './LayerSignals';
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
  'The full model includes all components and serves as the reference for this ablation study.',
  'The channel mixer applies a linear projection to the adapted MEG signals at each time point.',
  'Each of the two layers applies attention across feature tokens at each time step, then across time for each token.',
  'The KL penalty constrains the latent distribution during training. The decoder uses its mean at inference.',
  'Each branch processes its assigned features with a temporal convolutional network before pooling.',
  'Pointwise convolutions mix features from the parallel filters at each pooled time step.',
  'This model uses a single temporal scale in place of the parallel filters.',
  'Parallel kernels capture activity over different time scales. Pooling reduces the number of time steps.',
  'A participant-specific layer aligns the signal before the shared channel projection.',
];

// Bounds in pixels of the v17 diagram, in the same order as parts[].
// The filter stage includes the pointwise mixer following the pooling step.
const diagramWidth = 2400;
const diagramHeight = 1109;
const regionStyles = [
  [0, 16, 363, 618],
  [414, 79, 341, 550],
  [811, 79, 80, 550],
  [947, 79, 584, 550],
  [1587, 79, 473, 550],
  [2119, 79, 271, 550],
  [508, 756, 1051, 100],
  [508, 860, 1051, 100],
  [508, 965, 1051, 100],
].map(([x, y, width, height], index) => ({
  color: moduleInk(index),
  left: (x / diagramWidth) * 100 + '%',
  top: (y / diagramHeight) * 100 + '%',
  width: (width / diagramWidth) * 100 + '%',
  height: (height / diagramHeight) * 100 + '%',
}));
const branchModule = (metric: number) => parts.findIndex((part) => part.metric === metric);
type JourneyProps = PressSelection & {
  active: number;
  selectPart: (index: number) => void;
  feature: number;
  setFeature: (feature: number) => void;
};
function Journey({ seq, setSeq, finger, pick, active, selectPart, feature, setFeature }: JourneyProps) {
  const { tr, zh } = useTranslation();
  const group = orders[seq];
  const pos = group.order.indexOf(finger);
  const fields = { seq, pos, pick };
  const stage = parts[active].stage;
  const selectedBranch = branchModule(featureMetric(feature));
  function focus(next: number) {
    if (next !== stage) selectPart([1, 3, selectedBranch][next]);
  }
  return (
    <ChartFigure className="walkthrough" id="activations">
      <div className="tools">
        <h3>{tr('Layer activations')}</h3>
        <div
          className="stage-steps"
          role="tablist"
          aria-label={tr('Model stages')}
          style={{ '--stage-index': stage } as CSSProperties}
        >
          {stages.map((name, i) => (
            <button
              key={name}
              id={'stage-' + i}
              role="tab"
              aria-selected={stage === i}
              aria-controls="model-stage"
              tabIndex={stage === i ? 0 : -1}
              onClick={() => focus(i)}
              onKeyDown={(event) => {
                const target: Record<string, number> = {
                  ArrowLeft: (i + stages.length - 1) % stages.length,
                  ArrowRight: (i + 1) % stages.length,
                  Home: 0,
                  End: stages.length - 1,
                };
                if (!(event.key in target)) return;
                event.preventDefault();
                const next = target[event.key];
                focus(next);
                document.getElementById('stage-' + next)?.focus({ preventScroll: true });
              }}
            >
              <span>0{i + 1}</span>
              {tr(name)}
            </button>
          ))}
        </div>
        <ModulePager active={active} select={selectPart} compact />
      </div>
      <div className="journey" id="model-stage" role="tabpanel" aria-labelledby={'stage-' + stage}>
        <div className="model-detail">
          <div className="diagram-frame">
            <div
              className="diagram-window"
              data-stage={stage}
              role="group"
              aria-label={tr('Model architecture')}
            >
              {/* Start the below-fold image during parsing. Low priority also keeps React
                  from inserting a preload link inside Astro's article markup. */}
              <img
                src={
                  typeof location !== 'undefined' && location.protocol === 'file:'
                    ? document.querySelector<HTMLImageElement>('.diagram-window img')!.src
                    : import.meta.env.BASE_URL.replace(/\/?$/, '/') + 'figures/model.webp'
                }
                width={diagramWidth}
                height={diagramHeight}
                loading="eager"
                fetchPriority="low"
                decoding="async"
                alt={tr(
                  'The HiLa encoder aligns and mixes channels, applies multiscale filters and axial attention, then divides the latent representation among three temporal branches.',
                )}
              />
              <span className="diagram-highlight" aria-hidden="true" style={regionStyles[active]} />
              {regionStyles.map((style, index) => {
                const name = tr(parts[index].name);
                return (
                  <button
                    key={index}
                    type="button"
                    className="diagram-region"
                    data-module={index}
                    aria-label={zh ? '查看' + name : 'Inspect ' + name}
                    title={name}
                    aria-pressed={index === active}
                    aria-controls="flow-explanation model-stage"
                    style={style}
                    onClick={() => selectPart(index)}
                  />
                );
              })}
            </div>
          </div>
          <div className="chosen-example">
            <p className="figure-note">
              {zh
                ? 'A 和 B 是实验中的两种手指顺序。选择任一手指，查看该次敲击对应的模型激活。'
                : 'A and B are two example orders from the experiment. Select a finger to see the activations for that tap.'}
            </p>
            <TapOrders
              seq={seq}
              finger={finger}
              select={(row, n) => {
                setSeq(row);
                pick(n);
              }}
            />
          </div>
        </div>
        <div className="journey-plots">
          <section inert={stage !== 0} aria-label={tr('Channel mixing')}>
            <div className="stage-intro">
              <h4>{tr('MEG signal alignment')}</h4>
              <p>
                {tr(
                  'MEG signals vary across participants performing the same movement. The adapter aligns the 273 channels, and the channel mixer maps them to 96 features. Each curve shows the root mean square (RMS) across those features over 500 ms.',
                )}
              </p>
            </div>
            <div className="stage-output">
              <LayerTrace {...fields} />
              <p className="figure-note">
                {zh
                  ? `在顺序 ${seq ? 'B' : 'A'} 中，参与者用${tr(fingers[finger])}完成第 ${pos + 1} 次敲击。每个试次选取一个与该次敲击对齐的窗口。先计算每位参与者的平均响应，再对所有参与者的结果取平均。`
                  : `In order ${seq ? 'B' : 'A'}, participants used their ${fingers[finger].toLowerCase()}${finger === 1 ? '' : ' finger'} for tap ${pos + 1}. We averaged one aligned window per trial within each participant, then weighted participants equally.`}
              </p>
            </div>
          </section>
          <section inert={stage !== 1} aria-label={tr('Temporal filters')}>
            <div className="stage-intro">
              <h4>{tr('Filtering at five time scales')}</h4>
              <p>
                {tr(
                  'Five parallel filters with kernels spanning 3 to 32 samples capture changes at different time scales. The curves show their RMS responses to the same tap. Pooling reduces 50 samples to 25 time steps before attention integrates information across features and time.',
                )}
              </p>
            </div>
            <div className="stage-output">
              <LayerTrace {...fields} filtered />
              <Pooling seq={seq} pos={pos} />
            </div>
          </section>
          <section
            inert={stage !== 2}
            aria-label={tr('Inspect the latent representation')}
            style={{ '--feature-ink': moduleInk(selectedBranch) } as CSSProperties}
          >
            <div className="stage-intro">
              <h4>{tr('Features by branch')}</h4>
              <p>
                {zh
                  ? '热图显示三个时序卷积网络（TCN）接收的 96 个潜变量的后验均值（μ）。各试次按敲击对齐后取平均。将指针移至单元格、点按或使用方向键，可查看数值并高亮对应分支。'
                  : 'The heatmap shows the 96 posterior means (μ) passed to the three temporal convolutional networks (TCNs), averaged across aligned taps. Hover, tap or use the arrow keys to inspect a value and highlight its branch.'}
              </p>
            </div>
            <div className="stage-output">
              <Latent seq={seq} pos={pos} index={feature} pick={setFeature} />
            </div>
          </section>
        </div>
      </div>
      <figcaption>
        {zh
          ? `曲线和热图均来自同一个敲击模型。顺序 ${seq ? 'B' : 'A'} 的数据来自 ${group.people} 位参与者的 ${group.trials} 个试次，均按所选敲击对齐。`
          : `The curves and heatmaps come from the same tapping model. For order ${seq ? 'B' : 'A'}, we aligned ${group.trials} trials from ${group.people} participants to the selected tap.`}
      </figcaption>
      <details>
        <summary>{tr('Compare the tapping and typing configurations')}</summary>
        <p>
          {tr(
            'The typing model uses the same architecture to predict the key, the position of the letter within the word and the linguistic context. A word embedding and a sentence label specify the context. Spaces have no position label.',
          )}
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>{tr('Model configuration')}</th>
                <th>{tr('Finger tapping')}</th>
                <th>{tr('Spanish typing')}</th>
              </tr>
            </thead>
            <tbody>
              {[
                [tr('Sampling frequency'), '100 Hz', '50 Hz'],
                [tr('Input samples × channels'), '50 × 273', '25 × 306'],
                [tr('Pooled steps × features'), '25 × 96', '12 × 408'],
                [tr('Primary task features'), tr('48 (Finger)'), tr('286 (Key)')],
                [tr('Position features'), tr('19 (Position)'), tr('61 (Position)')],
                [tr('Context features'), tr('29 (Sequence)'), tr('61 (Word and sentence)')],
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
    </ChartFigure>
  );
}

export function Architecture(selection: PressSelection) {
  const { tr, zh } = useTranslation();
  const [active, setActive] = useState(1);
  const [feature, setFeature] = useState(52);
  function selectPart(index: number) {
    setActive(index);
    const metric = parts[index].metric;
    if (metric !== undefined && metric !== featureMetric(feature)) setFeature(branchFeature(metric));
  }
  const [row, select] = useState(8);
  const [metric, choose] = useState(0);
  const data = metric ? study.auxiliary[metric - 1] : study;
  const entry = data.rows[row];
  const color = useChartColors();
  // Compare the mean impact of each change within the selected target. The
  // unmodified model is a reference, not another component to rank.
  const changes = data.rows.slice(1).map((r) => mean(r.deltas));
  const largestDrop = Math.min(...changes);
  const bestChange = Math.max(...changes);
  const accuracy = data.baseline.map((value, i) => value + entry.deltas[i]);
  const ticks = metric === 1 ? [-6, -5, -4, -3, -2, -1, 0, 1, 2] : [-14, -12, -10, -8, -6, -4, -2, 0];
  const hi = Math.ceil(Math.max(...data.rows.flatMap((r) => r.deltas))) + 0.1;
  const lo = Math.floor(Math.min(...data.rows.flatMap((r) => r.deltas)));
  return (
    <Chapter
      id="method"
      title="Model architecture"
      intro={tr(
        'We trained separate HiLa models for tapping and typing. An adapter aligns MEG signals across participants, and a shared encoder extracts features at multiple time scales. The primary task is to identify the finger or key. Two auxiliary tasks predict position and context. At test time, HiLa uses only the MEG window and the participant ID.',
      )}
    >
      <ModelFlow
        seq={selection.seq}
        pos={orders[selection.seq].order.indexOf(selection.finger)}
        active={active}
        select={selectPart}
      />
      <Journey
        {...selection}
        active={active}
        selectPart={selectPart}
        feature={feature}
        setFeature={(index) => {
          setFeature(index);
          setActive(branchModule(featureMetric(index)));
        }}
      />
      <ChartFigure className="ablation" id="ablation">
        <h3>{tr('Component ablation')}</h3>
        <p className="reading">
          {zh
            ? '各层的激活反映模型如何响应敲击。为评估各组件对解码准确率的贡献，我们每次移除或替换一个组件，重新训练模型，并将结果与完整模型比较。'
            : 'The activations show how each layer responds to a tap. To assess how much each component contributes to decoding, we removed or replaced one component at a time, retrained the model and compared its accuracy with that of the full model.'}
        </p>
        <div className="tools">
          <Choice label="Ablation measure" options={heads} index={metric} set={choose} />
          <DataSheet
            title={tr(heads[metric]) + ' ' + tr('ablations')}
            headers={['Condition', 'Mean', 'SD', 'p', 'q']}
            source="Tapping ablation results"
            rows={data.rows.map((d, i) => [
              modules[i],
              signed(mean(d.deltas), 4),
              sd(d.deltas).toFixed(4),
              prob(d.raw),
              prob(d.q),
            ])}
          >
            {tr(
              'Values give the mean and standard deviation of paired accuracy differences across four random seeds, in percentage points. The paper reports p and q values only for finger identification.',
            )}
          </DataSheet>
        </div>
        <Distribution
          names={modules.map((v, i) => (i === 6 || i === 0 ? tr(v) : '− ' + tr(v)))}
          descriptions={data.rows.map((condition, i) => {
            const label =
              i === 0 || i === 6 ? tr(modules[i]) : tr('Without') + (zh ? '' : ' ') + tr(modules[i]);
            return label + '  ' + signed(mean(condition.deltas)) + ' pp\n' + tr(description[i]);
          })}
          rows={data.rows.map((r) => r.deltas)}
          ticks={ticks}
          low={Math.min(lo, ticks[0])}
          high={Math.max(hi, ticks.at(-1)!)}
          active={row}
          set={select}
          unit={tr(heads[metric]) + (zh ? '识别' : ' ') + tr('accuracy change (pp)')}
          valueStyle={(m) => (m === 0 ? {} : color((bestChange - m) / (bestChange - largestDrop)).style)}
          q={metric ? undefined : data.rows.map((d) => d.q)}
        />
        <div className="score-scale ablation-scale">
          <span>{signed(bestChange)} pp</span>
          <i />
          <span>{signed(largestDrop)} pp</span>
          <strong>
            {zh
              ? '底色表示该任务的平均准确率变化。色条右端对应最大降幅。'
              : 'The right end of the colour scale marks the largest drop in mean accuracy.'}
          </strong>
        </div>
        <div className="inspection">
          <span>
            {tr('Baseline')} {mean(data.baseline).toFixed(3)} ± {sd(data.baseline).toFixed(3)}%
          </span>
          <b>
            {tr(modules[row])}　{mean(accuracy).toFixed(3)} ± {sd(accuracy).toFixed(3)}%
          </b>
        </div>
        <figcaption>
          {zh
            ? '菱形表示相对于完整模型的平均准确率变化，线段向两侧各延伸一个标准差。'
            : 'Diamonds show the mean change in accuracy relative to the full model. Lines extend one standard deviation on either side.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh ? (
          <>
            移除参与者适配器后，手指识别准确率下降 <strong>12.93 个百分点</strong>，降幅最大。将五种时间尺度缩减为一种后，准确率下降 3.74 个百分点。这些结果表明，跨参与者的信号对齐和多尺度时序特征都有助于识别手指。
          </>
        ) : (
          <>
            Removing the participant adapter led to the largest reduction in finger identification accuracy
            (<strong>12.93 percentage points</strong>). Reducing the number of time scales from five to one
            lowered accuracy by 3.74 points. Both alignment across participants and multiscale temporal
            features contributed to finger identification.
          </>
        )}
      </p>
    </Chapter>
  );
}
