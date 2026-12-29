import { ChartFigure, Significance, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { useState } from 'react';
import { Chapter, Choice, DataSheet, Grid, Legend, trackRow, useWidth } from './UI';
import { heads, ids, mean, sd, signed, prob, headInk } from '../lib/metrics';
import { Interval } from './Distribution';
import study from '../data/variants.json';

const { variants, q12 } = study;
const label: Record<string, string> = {
  info5: 'HiLa split',
  info4: 'All shared',
  decorrelation: 'Decorrelation',
  group_cross_cov: 'Cross-covariance',
  all_subjects_adversarial: 'All → participant',
  finger_latent_subject: 'Finger → participant',
  order_latent_subject: 'Position → participant',
  sequence_latent_subject: 'Sequence → participant',
  order_latent_finger: 'Position → finger',
  sequence_latent_finger: 'Sequence → finger',
  finger_latent_order: 'Finger → position',
  sequence_latent_order: 'Sequence → position',
  order_latent_sequence: 'Position → sequence',
  finger_latent_sequence: 'Finger → sequence',
};
const name = (i: number) => label[variants[i].id];
const estimates = variants.map((v) => ({ b: mean(v.beta), y: v.runs.map(mean) }));
const betaOrder = ids(14).sort((i, j) => estimates[j].b - estimates[i].b);
const tickSets = [
  [61.3, 61.5, 61.7, 61.9, 62.1],
  [28, 29, 30, 31, 32.0, 33],
  [60.5, 60.7, 60.9, 61.1, 61.3, 61.5],
];
const q = (n: number, m: number) => (n >= 2 ? q12[m][n - 2] : null);
const betaColor = (i: number) =>
  i === 0 ? 'var(--chart-primary)' : i === 1 ? 'var(--chart-secondary)' : 'var(--chart-fifth)';
const betaLabel = (v: number) => v.toFixed(4);
type Selected = { row: number; pick: (i: number) => void };
function Scatter({ row, pick, metric }: { metric: number } & Selected) {
  const { tr, zh } = useTranslation();
  const [ref, w, plotSize] = useWidth(426);
  const left = 45,
    right = w - 20,
    top = 20,
    bottom = w < 380 ? 248 : 307;
  const xs = w < 440 ? [0.82, 0.84, 0.86, 0.88] : [0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88];
  const ys = tickSets[metric];
  const x = (n: number) => left + ((n - 0.82) / 0.06) * (right - left);
  const y = (n: number) => bottom - ((bottom - top) * (n - ys[0])) / (ys.at(-1)! - ys[0]);
  const points = estimates.map((v) => [x(v.b), y(v.y[metric])]);
  const [u, v] = points[row];
  function hit(el: SVGSVGElement, cx: number, cy: number) {
    const rect = el.getBoundingClientRect();
    const distances = points.map(([a, b]) => Math.hypot(a + rect.left - cx, b + rect.top - cy));
    const d = Math.min(...distances);
    if (d < 22) pick(distances.indexOf(d));
  }
  return (
    <div className="plot variant-chart" ref={ref}>
      <div className="pair">
        <b>
          <Term name={heads[metric]} />{zh ? '识别准确率（%）' : ' accuracy (%)'}
        </b>
      </div>
      <Legend labels={[name(0), name(1), 'Other settings']} colors={[0, 1, 2].map(betaColor)} />
      <svg
        {...plotSize(bottom + 57)}
        role="img"
        className="scrub"
        data-plot="scatter"
        aria-label={
          zh
            ? `每个点表示一个模型的平均 β-VAE 得分和${tr(heads[metric])}识别准确率。`
            : `Each dot shows a model’s mean β-VAE score and ${heads[metric].toLowerCase()} accuracy.`
        }
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse') hit(e.currentTarget, e.clientX, e.clientY);
        }}
        onClick={(e) => hit(e.currentTarget, e.clientX, e.clientY)}
      >
        <Grid ticks={ys} x={left} y={y} w={right} h={bottom} />
        {xs.map((t) => (
          <text key={t} x={x(t)} y={bottom + 24} textAnchor="middle">
            {t.toFixed(2)}
          </text>
        ))}
        <text x={(left + right) / 2} y={bottom + 50} textAnchor="middle" fontWeight={580}>
          {tr('β-VAE score')}
        </text>
        <path
          className="point-cursor"
          d={'M' + left + ' ' + v + 'H' + u + 'V' + bottom}
          stroke={betaColor(row)}
          strokeOpacity=".55"
          strokeDasharray="3 3"
          fill="none"
        />
        {points.map(([cx, cy], i) => (
          <g key={i} className="scatter-mark">
            <circle
              cx={cx}
              cy={cy}
              r={i < 2 ? 6 : 4.8}
              fill={betaColor(i)}
              stroke="white"
              strokeWidth="1.3"
            />
          </g>
        ))}
        <circle
          className="point-cursor"
          cx={u}
          cy={v}
          r={10}
          stroke={betaColor(row)}
          strokeWidth={1.9}
          fill="none"
        />
      </svg>
      <div className="variant-value">
        <b>{tr(name(row))}</b>
        <span className="variant-rank">
          <Term name="β-VAE">{tr('β-VAE rank')}</Term> <b>{betaOrder.indexOf(row) + 1}</b> {tr('of 14')}
        </span>
        <span>
          {tr('Score')} <b>{betaLabel(estimates[row].b)}</b>
        </span>
        <span>
          {tr('Accuracy')} <b>{estimates[row].y[metric].toFixed(3)}%</b>
        </span>
      </div>
    </div>
  );
}
function Differences({ row }: { row: number }) {
  const { tr, zh } = useTranslation();
  const [ref, w, plotSize] = useWidth();
  const delta = variants[row].runs.map((a, k) => a.map((v, j) => v - variants[0].runs[k][j]));
  const limit = Math.max(
    1,
    Math.ceil(Math.max(...delta.map((values) => Math.abs(mean(values)) + sd(values)))),
  );
  const x = (n: number) => 15 + (w - 30) * (0.5 + n / (limit * 2));
  return (
    <div className="delta" data-plot="intervals">
      <div className="pair">
        <b>
          {row === 0 ? (
            tr('HiLa split is the reference. Select another row to compare mean accuracy.')
          ) : (
            <>
              {tr(name(row))} {tr('− HiLa split')}
            </>
          )}
        </b>
      </div>
      <div className="delta-row delta-title">
        <span>{tr('Output')}</span>
        <span className="delta-caption">
          <Term name="Accuracy change (pp)" />
        </span>
        <span>{tr('Mean')}</span>
        <span>
          <Term name="SD" />
        </span>
        <span>
          <Term name="Significance" />
        </span>
      </div>
      {delta.map((r, i) => (
        <div key={i} className="delta-row">
          <b>
            <Term name={heads[i]} />
          </b>
          <svg
            {...plotSize(32)}
            role="img"
            aria-label={zh ? tr(heads[i]) + '识别准确率变化的均值和标准差' : heads[i] + ' mean accuracy change and standard deviation'}
          >
            {[-limit, -limit / 2, 0, limit / 2, limit].map((n) => (
              <line
                key={n}
                x1={x(n)}
                x2={x(n)}
                y2="32"
                stroke={n === 0 ? '#61708c' : 'var(--rule, #e6eaf3)'}
              />
            ))}
            <g transform="translate(0 16)" color={headInk[i]}>
              <Interval center={x(mean(r))} lower={x(mean(r) - sd(r))} upper={x(mean(r) + sd(r))} />
            </g>
          </svg>
          <b>{signed(mean(r), 3)}</b>
          <span>{sd(r).toFixed(3)}</span>
          <Significance value={q(row, i)} />
        </div>
      ))}
      <div className="delta-row">
        <div className="delta-axis" ref={ref}>
          <svg {...plotSize(24)}>
            {[-limit, -limit / 2, 0, limit / 2, limit].map((n) => (
              <text key={n} x={x(n)} textAnchor="middle" y={17}>
                {n}
              </text>
            ))}
          </svg>
        </div>
      </div>
    </div>
  );
}

export { name as settingName };

function ScoreExplanation({ text }: { text: string }) {
  return (
    <p className="reading">
      {text.split(/(β-VAE)/).map((part, i) => (part === 'β-VAE' ? <Term key={i} name={part} /> : part))}
    </p>
  );
}

function TappingLoss() {
  const { tr, zh } = useTranslation();
  return (
    <>
      <div
        className="loss-equation"
        role="group"
        aria-label={zh ? '手指敲击实验的总损失' : 'Total loss for finger tapping'}
      >
        <span className="loss-sum">
          <i>L</i> =
        </span>
        <div className="loss-tasks">
          <Term
            name="Finger"
            description={
              zh
                ? '模型赋予实际敲击手指的概率越低，损失越大。该项权重为 3。'
                : 'The lower the predicted probability of the correct finger, the greater the loss. This term has weight 3.'
            }
          >
            3<i>L</i>
            <sub>{tr('finger')}</sub>
          </Term>
          <span>+</span>
          <Term
            name="Sequence"
            description={
              zh
                ? '序列损失衡量模型识别敲击序列的误差。序列由手指顺序和敲击节奏共同确定。该项权重为 1。'
                : 'This term measures the error in predicting the sequence defined by finger order and rhythm. It has weight 1.'
            }
          >
            <i>L</i>
            <sub>{tr('sequence')}</sub>
          </Term>
          <span>+</span>
          <Term
            name="Position"
            description={
              zh
                ? '位置损失衡量模型预测敲击在序列中所处位置的误差。该项权重为 1.5。'
                : 'This term measures the error in predicting the position of a tap in the five-tap sequence. It has weight 1.5.'
            }
          >
            1.5<i>L</i>
            <sub>{tr('position')}</sub>
          </Term>
        </div>
        <div className="loss-penalties">
          <span>+</span>
          <Term
            name="KL penalty"
            description={
              zh
                ? 'KL 项衡量潜变量分布与标准正态分布之间的差异。训练过程中，该项的权重从 0.0001 增至 0.005。'
                : 'The KL term measures how far the latent distribution departs from a standard normal distribution. Its weight rises from 0.0001 to 0.005 during training.'
            }
          >
            <i>w</i>
            <sub>KL</sub> <i>L</i>
            <sub>KL</sub>
          </Term>
          <span>+</span>
          <Term
            name="Extra penalty"
            description={
              zh
                ? '每次实验只加入一个惩罚项。去相关和交叉协方差惩罚项用于限制特征间的相关性。对抗训练旨在减少指定分支中与某个标签有关的信息。'
                : 'Each experiment adds one penalty. Decorrelation and cross-covariance penalties limit associations between features. Adversarial training makes a designated label harder to decode from a given branch.'
            }
          >
            <i>w L</i>
            <sub>{zh ? '额外' : 'extra'}</sub>
          </Term>
        </div>
      </div>
      <p className="reading">
        {zh ? (
          <>
            前三项分别衡量手指、序列和位置的预测误差。手指识别是主任务，其损失权重为序列识别的 3 倍。KL 项约束潜变量的分布。基准分支模型取{' '}
            <i>w</i>&nbsp;=&nbsp;0。我们分别检验了 12 种额外惩罚项，每次加入一项，均取 <i>w</i>&nbsp;=&nbsp;0.5。
          </>
        ) : (
          <>
            The first three terms measure the prediction errors for finger identity, sequence and position.
            The loss for finger identification, the primary task, has three times the weight of the sequence loss. The KL term constrains the latent distribution. The
            baseline split model uses <i>w</i>&nbsp;=&nbsp;0. We tested 12 extra penalties, one at a time,
            with <i>w</i>&nbsp;=&nbsp;0.5.
          </>
        )}
      </p>
      <ScoreExplanation
        text={
          zh
            ? '例如，在“手指 → 位置”条件下，对抗训练的目标是让分类器更难从手指分支推断敲击位置。我们用 β-VAE 得分衡量潜在表示的解耦程度，并检验得分越高的模型能否更准确地识别手指。'
            : 'For example, “Finger → position” uses adversarial training to make tap position harder to decode from the finger branch. We used the β-VAE score to measure disentanglement and tested whether higher scores predicted more accurate finger identification.'
        }
      />
    </>
  );
}

export function Variants() {
  const { tr, zh } = useTranslation();
  const [metric, change] = useState(0),
    [row, pick] = useState(4);
  return (
    <Chapter
      id="variants"
      title="Loss functions and disentanglement"
      intro={
        zh
          ? '手指分支仍保留部分敲击位置信息。若通过额外的惩罚项减少这部分信息，手指识别准确率能否进一步提高？我们用以下损失函数训练模型。'
          : 'The finger branch still encodes some information about tap position. Would penalising that information improve finger identification? We trained the model by minimising the following loss.'
      }
    >
      <ChartFigure>
        <TappingLoss />
        <div className="tools">
          <Choice label="Loss comparison outcome" options={heads} index={metric} set={change} />
          <DataSheet
            title="All loss settings"
            headers={['Loss', 'Unit', 'β-VAE', 'Finger (%)', 'Sequence (%)', 'Position (%)']}
            rows={variants.flatMap((variant, i) => [
              [
                name(i),
                'Mean ± SD',
                ...[variant.beta, ...variant.runs].map(
                  (row, j) => mean(row).toFixed(j === 0 ? 5 : 3) + ' ± ' + sd(row).toFixed(j === 0 ? 5 : 3),
                ),
              ],
              [name(i), 'q vs. split', '—', ...heads.map((_, m) => prob(q(i, m)))],
            ])}
            source="β-VAE and adversarial loss records"
          >
            {tr(
              'Arrows point from the representation read by the adversary to the label it attempts to predict. Each test family contains the 12 additional losses.',
            )}
          </DataSheet>
        </div>
        <div className="tradeoff">
          <Scatter row={row} pick={pick} metric={metric} />
          <div className="variant-list row-track" role="group" aria-label={tr('Select a loss setting')}>
            <div className="variant-row">
              <span>{tr('Loss setting')}</span>
              <span>
                <Term name="β-VAE" />
              </span>
              <span>
                <Term name={heads[metric]} />{zh ? '（%）' : ' (%)'}
              </span>
            </div>
            {estimates.map(({ b, y }, i) => (
              <button
                key={i}
                aria-pressed={row === i}
                className="variant-row"
                onClick={() => pick(i)}
                onPointerEnter={(e) => {
                  trackRow(e);
                  if (e.pointerType === 'mouse') pick(i);
                }}
              >
                <span>
                  <i className="dot" style={{ background: betaColor(i) }} />
                  {tr(name(i))}
                </span>
                <span>{betaLabel(b)}</span>
                <span>
                  {y[metric].toFixed(2)} ± {sd(variants[i].runs[metric]).toFixed(2)}
                </span>
              </button>
            ))}
          </div>
        </div>
        <figcaption>
          {zh
            ? '选择散点或表格中的一行，可将该设置与 HiLa 分支模型比较。箭头左侧为对抗分类器使用的分支，右侧为预测的标签。'
            : 'Select a point or row to compare that setting with the HiLa split model. Arrows point from the branch used by the adversarial classifier to the label it predicts.'}
        </figcaption>
        <ScoreExplanation
          text={tr(
            'The split model without an additional penalty ranked fourth by β-VAE score and first by finger identification accuracy. Each of the 12 penalties reduced mean finger accuracy. A higher disentanglement score did not consistently predict better decoding.',
          )}
        />
        <Differences row={row} />
      </ChartFigure>
    </Chapter>
  );
}
