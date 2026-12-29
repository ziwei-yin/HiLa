import { ChartFigure, Term } from './ChartHelp';
import { useChartColors } from '../lib/useChartColors';
import { useTranslation } from '../lib/language';
import { Fragment, useState, type CSSProperties } from 'react';
import information from '../data/information.json';
import { Chapter, Choice, DataSheet, trackRow, useWidth } from './UI';
import { ids, mean, sd } from '../lib/metrics';
import { Variants, settingName } from './Variants';
import probes from '../data/probes.json';
import { Projections } from './Projections';
import { CrossOrder } from './CrossOrder';
import { Interval } from './Distribution';

const { matrix, residual } = information;
const factors = ['Sequence', 'Finger', 'Position'];

const remaining = [
  'Sequence (all branches)',
  'Sequence (finger branch)',
  'Position (all branches)',
  'Position (finger branch)',
];
const summary = (v: number[]) => mean(v).toFixed(4) + ' ± ' + sd(v).toFixed(4);

type MatrixProps = {
  which: number;
  pick: (v: number) => void;
  probed: number;
  setProbe: (v: number) => void;
};
function Matrix({ which, pick, probed, setProbe }: MatrixProps) {
  const color = useChartColors('sequential');
  const { tr, zh } = useTranslation();
  const cells = matrix.map((_, n) => tr(factors[Math.floor(n / 3)]) + ' → ' + tr(factors[n % 3]));
  const isProbe = probed >= 0;
  const rows = isProbe ? probes[probed] : matrix;
  const ceiling = isProbe ? 70 : 0.4;
  const display = (v: number) => v.toFixed(isProbe ? 2 : 4);
  const format = (v: number[]) => {
    if (!isProbe) return summary(v);
    const estimates = ids(4).map((i) => mean(v.slice(5 * i, 5 * i + 5)));
    return display(mean(estimates)) + ' ± ' + display(sd(estimates)) + '%';
  };
  const name = (i: number) => settingName(i ? i + 1 : 0);
  return (
    <ChartFigure id="information">
      <div className="tools">
        <Choice
          label="Representation measure"
          options={['Normalised MI', 'Linear probe']}
          index={+isProbe}
          set={(n) => setProbe(n ? 0 : -1)}
        />
        <DataSheet
          title={
            isProbe ? tr(name(probed)) + ' ' + tr('Probe accuracy (%)') : tr('Normalised mutual information')
          }
          headers={['Branch → label', 'Mean ± SD']}
          rows={(isProbe ? rows : [...matrix, ...residual]).map((v, i) => [
            i < 9 ? cells[i] : remaining[i - 9] + ' given finger',
            format(v),
          ])}
          source={
            isProbe
              ? tr('Branch and target probe records')
              : tr('Validation MI estimates and factor entropies')
          }
        >
          {isProbe
            ? tr(
                'We trained a separate linear classifier for each label using features from the selected branch. The standard deviation is calculated across the four seed means.',
              )
            : tr(
                'Each cell shows the mean mutual information across feature dimensions divided by the entropy of the label. For conditional mutual information, the denominator is the conditional entropy.',
              )}
        </DataSheet>
      </div>
      <div className={'two-plots mi-panel' + (isProbe ? ' probe-panel' : '')}>
        <div>
          {isProbe && (
            <div className="pair probe-heading">
              <b>{tr(name(probed))}</b>
              <span>{format(rows[which])}</span>
            </div>
          )}
          <div
            className="info-grid"
            data-plot="matrix"
            role="group"
            aria-label={tr('Rows are branches. Columns are observed labels.')}
          >
            <span>
              {tr('Branch ↓')}
              <br />
              {tr('Label →')}
            </span>
            {factors.map((f) => (
              <b key={f}>
                <Term name={f} />
              </b>
            ))}
            {factors.map((name, i) => (
              <Fragment key={name}>
                <b className="branch-name">
                  <Term name={name} />
                </b>
                {ids(3).map((j) => {
                  const k = i * 3 + j,
                    m = mean(rows[k]),
                    strength = m / ceiling;
                  return (
                    <button
                      key={j}
                      style={{ ...color(strength).style, '--row': i } as CSSProperties}
                      aria-pressed={which === k}
                      aria-label={cells[k] + ' ' + m.toFixed(isProbe ? 2 : 3)}
                      onPointerEnter={(e) => {
                        if (e.pointerType === 'mouse') pick(k);
                      }}
                      onClick={() => pick(k)}
                    >
                      {m.toFixed(isProbe ? 2 : 3)}
                    </button>
                  );
                })}
              </Fragment>
            ))}
          </div>
          <div className="score-scale">
            <span>0</span>
            <i />
            <span>{ceiling}</span>
            <strong>{isProbe ? tr('Accuracy') + (zh ? '（%）' : ' (%)') : tr('Normalised MI')}</strong>
          </div>
        </div>
        {isProbe ? (
          <div className="probe-list row-track" role="group" aria-label={tr('Select a loss setting')}>
            <div className="probe-row">
              <span>{tr('Loss setting')}</span>
              <span>{cells[which]}</span>
              <span>
                <Term name="SD">{tr('Mean ± SD')}</Term>
              </span>
            </div>
            {probes.map((values, i) => (
              <button
                key={i}
                type="button"
                className="probe-row"
                aria-pressed={i === probed}
                onPointerEnter={(e) => {
                  trackRow(e);
                  if (e.pointerType === 'mouse') setProbe(i);
                }}
                onClick={() => setProbe(i)}
              >
                <span>{tr(name(i))}</span>
                <span className="probe-meter" aria-hidden="true">
                  <i style={{ width: (100 * mean(values[which])) / ceiling + '%' }} />
                </span>
                <span>{format(values[which])}</span>
              </button>
            ))}
          </div>
        ) : (
          <div className="fold-panel">
            <div className="pair">
              <b>{tr(cells[which])}</b>
              <span>{format(rows[which])}</span>
            </div>
            <table aria-label={tr(factors[Math.floor(which / 3)]) + (zh ? '分支汇总' : ' branch summary')}>
              <thead>
                <tr>
                  <th>{tr('Target label')}</th>
                  <th>
                    <Term name="SD">{tr('Mean ± SD')}</Term>
                  </th>
                </tr>
              </thead>
              <tbody>
                {factors.map((label, j) => {
                  const k = which - (which % 3) + j;
                  return (
                    <tr key={label} className={which === k ? 'picked' : undefined}>
                      <th>
                        <Term name={label} />
                      </th>
                      <td>{format(rows[k])}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <figcaption>
        {isProbe
          ? zh
            ? '选择一行可切换损失函数设置。选择矩阵中的单元格，可比较不同设置下的线性探针准确率。'
            : 'Select a row to change the loss setting, or a matrix cell to compare probe accuracy across settings.'
          : zh
            ? '行对应分支，列对应标签。颜色越深，归一化互信息越高。'
            : 'Rows correspond to branches and columns to labels. Darker cells indicate higher normalised mutual information.'}
      </figcaption>
    </ChartFigure>
  );
}
function Information(props: MatrixProps) {
  const { tr, zh } = useTranslation();
  const [kind, show] = useState(0);
  const [ref, w, plotSize] = useWidth(420);
  const x = (v: number) => 20 + (v / 0.2) * (w - 40);
  const a = residual[2 * kind],
    b = residual[2 * kind + 1];
  return (
    <>
      <h3 id="branch-information">{tr('Information retained by each branch')}</h3>
      <p>
        {tr(
          'If each branch specialises in its assigned task, its own label should be easier to decode than the other two. We tested all nine combinations of branches and labels.',
        )}
      </p>
      <Matrix {...props} />
      <p className="reading">
        {zh
          ? '各分支与其对应任务标签的互信息最高，但其他任务的标签也能从这些特征中解码出来。例如，使用手指分支的特征时，线性探针对敲击位置的识别准确率为 47.95%，使用位置分支的特征时为 61.67%。'
          : 'Each branch shared the most information with its own label, although its features also carried information about other tasks. For example, a linear probe identified tap position with 47.95% accuracy from the finger branch and 61.67% from the position branch.'}
      </p>
      <ChartFigure>
        <div className="tools">
          <h3>{tr('Sequence and position information given finger identity')}</h3>
          <Choice
            label="Conditional information"
            options={['Sequence', 'Position']}
            index={kind}
            set={show}
          />
        </div>
        <p className="reading">
          {zh
            ? '即使已知某次敲击使用的是无名指，敲击位置和序列仍可能不同。为衡量特征中保留的这两类信息，我们按手指对样本分组，比较同一模型中手指分支的特征与三个分支拼接后的特征。'
            : 'Even when the ring finger makes the tap, its position and the sequence can vary. We grouped windows by finger and compared the information retained by the finger branch alone with that retained by all three branches combined in the same model.'}
        </p>
        <div className="two-plots residual">
          <div className="plot" ref={ref}>
            <svg
              {...plotSize(100)}
              data-plot="intervals"
              role="img"
              aria-label={tr('Conditional information, mean and standard deviation')}
            >
              {[0, 0.05, 0.1, 0.15, 0.2].map((t) => (
                <g key={t} transform={'translate(' + x(t) + ',0)'}>
                  <path d="M0 0v74" stroke="var(--line)" />
                  <text y="92" textAnchor="middle">
                    {t.toFixed(2)}
                  </text>
                </g>
              ))}
              {[a, b].map((values, i) => (
                <g
                  key={i}
                  transform={`translate(0 ${19 + 36 * i})`}
                  color={i ? 'var(--chart-primary)' : 'var(--chart-secondary)'}
                >
                  <Interval
                    lower={x(mean(values) - sd(values))}
                    upper={x(mean(values) + sd(values))}
                    center={x(mean(values))}
                  />
                </g>
              ))}
            </svg>
          </div>
          <div>
            <table>
              <thead>
                <tr>
                  <th>{tr('Features')}</th>
                  <th>
                    <Term name="SD">{tr('Mean ± SD')}</Term>
                  </th>
                </tr>
              </thead>
              <tbody>
                {[a, b].map((v, i) => (
                  <tr key={i}>
                    <th>
                      <i
                        className="dot"
                        style={{ background: i ? 'var(--chart-primary)' : 'var(--chart-secondary)' }}
                      />
                      <Term name={i ? 'Finger only' : 'All branches'} />
                    </th>
                    <td>{summary(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '给定敲击手指后，三个分支合并时与序列标签的归一化条件互信息为 0.1662，单独使用手指分支时为 0.0632。位置标签也呈现相同趋势。手指分支仍保留部分序列和位置信息，辅助分支则提供了额外信息。'
          : 'For sequence identity, normalised conditional mutual information was 0.1662 for the three branches combined and 0.0632 for the finger branch alone. Tap position showed the same pattern. The finger branch retained some information about both labels, and the auxiliary branches provided additional information.'}
      </p>
    </>
  );
}

export function Representation() {
  const { tr } = useTranslation();
  const [which, pick] = useState(4),
    [probed, setProbe] = useState(-1);
  return (
    <>
      <Chapter
        id="branches"
        title="Latent representations"
        intro={tr(
          'The shared and split models identify fingers with similar accuracy. How do their representations differ? We used t-SNE to visualise the features each model extracted from the same 6,318 tapping windows. Windows from the same sequence cluster more closely in the sequence branch than in the shared representation.',
        )}
      >
        <Projections
          focus={(c) => {
            pick(c * 4);
            setProbe(-1);
          }}
        />
        <Information which={which} pick={pick} probed={probed} setProbe={setProbe} />
        <CrossOrder />
      </Chapter>
      <Variants />
    </>
  );
}
