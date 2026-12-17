import { Fragment, useState } from 'react';
import information from '../data/information.json';
import { Caption, Chapter, Choice, DataSheet, useWidth } from './UI';
import { ids, mean, sd, run, clamp, heatCell } from '../lib/metrics';
import { Variants, settingName } from './Variants';
import probes from '../data/probes.json';
import { Projections } from './Projections';
import { IndexControl } from './Distribution';

const { matrix, residual } = information;
const factors = ['Sequence', 'Finger', 'Position'];
const cells = matrix.map((_, n) => factors[Math.floor(n / 3)] + ' → ' + factors[n % 3]);
const remaining = [
  'Sequence · All branches',
  'Sequence · Finger branch',
  'Position · All branches',
  'Position · Finger branch',
];
const summary = (v: number[]) => mean(v).toFixed(4) + ' ± ' + sd(v).toFixed(4);

type MatrixProps = {
  which: number;
  pick: (v: number) => void;
  probed: number;
  setProbe: (v: number) => void;
};
function Matrix({ which, pick, probed, setProbe }: MatrixProps) {
  const isProbe = probed >= 0;
  const rows = isProbe ? probes[probed] : matrix;
  const display = (v: number) => v.toFixed(isProbe ? 2 : 4);
  const format = (v: number[]) => {
    if (!isProbe) return summary(v);
    const estimates = ids(4).map((i) => mean(v.slice(5 * i, 5 * i + 5)));
    return display(mean(estimates)) + ' ± ' + display(sd(estimates)) + '%';
  };
  const name = (i: number) => settingName(i ? i + 1 : 0);
  return (
    <figure id="information">
      <div className="tools">
        <Choice
          label="Representation measure"
          options={['Normalized MI', 'Linear probe']}
          index={+isProbe}
          set={(n) => setProbe(n ? 0 : -1)}
        />
        {isProbe && <IndexControl label="Loss" count={13} index={probed} format={name} change={setProbe} />}
        <DataSheet
          title={isProbe ? name(probed) + ' · Probe accuracy (%)' : 'Normalized mutual information'}
          headers={['Branch → label', 'Mean ± SD', ...ids(20).map(run)]}
          rows={(isProbe ? rows : [...matrix, ...residual]).map((v, i) => [
            i < 9 ? cells[i] : remaining[i - 9] + ' given finger',
            format(v),
            ...v.map((n) => n.toFixed(6)),
          ])}
          source={
            isProbe
              ? 'Figure S8 · Branch and target probe records'
              : 'Figure 5e · Validation MI estimates and factor entropies'
          }
        >
          {isProbe
            ? 'A separate linear classifier predicts each target from the selected branch. Summary SD is over four seed means.'
            : 'Each entry divides mean per-dimension mutual information by the corresponding label entropy. Conditional results use conditional entropy.'}
        </DataSheet>
      </div>
      <div className="two-plots mi-panel">
        <div
          className="info-grid"
          role="group"
          aria-label="Rows are branches. Columns are observed labels."
        >
          <span>
            Branch ↓<br />
            Label →
          </span>
          {factors.map((f) => (
            <b key={f}>{f}</b>
          ))}
          {factors.map((name, i) => (
            <Fragment key={name}>
              <b className="branch-name">{name}</b>
              {ids(3).map((j) => {
                const k = i * 3 + j,
                  m = mean(rows[k]),
                  strength = clamp((m / (isProbe ? 70 : 0.4)) ** 0.68, 0, 1);
                return (
                  <button
                    key={j}
                    style={heatCell(strength)}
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
        <div className="fold-panel">
          <div className="pair">
            <b>{cells[which]}</b>
            <span>{format(rows[which])}</span>
          </div>
          <table
            aria-label={
              cells[which] + (isProbe ? ' linear probe accuracy' : ' normalized MI') + ' by training run'
            }
          >
            <thead>
              <tr>
                <th>Seed</th>
                {ids(5).map((i) => (
                  <th key={i}>Fold {i + 1}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ids(4).map((i) => (
                <tr key={i}>
                  <th>{i}</th>
                  {ids(5).map((j) => (
                    <td key={j}>{display(rows[which][5 * i + j])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      {isProbe ? (
        <Caption source="Figure S8.">
          Probe accuracy (%). Each cell tests how well a linear classifier can read a label from one branch.
          The mean and sample SD summarize four seed means after averaging five folds per seed. The shared
          model has no separate branches, so it has no probe panel here.
        </Caption>
      ) : (
        <Caption source="Figure 5e.">
          Normalized mutual information (MI) is I(branch, label) / H(label). MI is estimated for each latent
          dimension with three nearest neighbours on validation windows, then averaged. The selected cell
          shows mean ± sample SD across 20 runs.
        </Caption>
      )}
    </figure>
  );
}
function Information(props: MatrixProps) {
  const [focus, highlight] = useState(0);
  const [kind, show] = useState(0);
  const [ref, w, plotSize] = useWidth(420);
  const x = (v: number) => 20 + (v / 0.2) * (w - 40);
  const a = residual[2 * kind],
    b = residual[2 * kind + 1];
  return (
    <>
      <h3>What does each branch retain?</h3>
      <p>
        Each branch carries the most information about its own label. Select a cell to see the 20 estimates
        behind its mean. Switch to a linear probe to test how accurately a classifier can recover that
        label.
      </p>
      <Matrix {...props} />
      <figure>
        <div className="tools">
          <h3>Information beyond finger identity</h3>
          <Choice
            label="Conditional information"
            options={['Sequence', 'Position']}
            index={kind}
            set={show}
          />
        </div>
        <div className="two-plots residual">
          <div className="plot" ref={ref}>
            <svg
              {...plotSize(199)}
              role="img"
              className="scrub"
              aria-label={
                'Conditional normalized information about ' +
                (kind ? 'position' : 'sequence') +
                '. Line segments join matched seed and fold pairs.'
              }
              onPointerMove={(e) => {
                if (e.pointerType === 'mouse') {
                  const { top } = e.currentTarget.getBoundingClientRect();
                  highlight(clamp(Math.round((e.clientY - top - 9) / 8), 0, 19));
                }
              }}
              onClick={(e) =>
                highlight(
                  clamp(
                    Math.round((e.clientY - e.currentTarget.getBoundingClientRect().top - 9) / 8),
                    0,
                    19,
                  ),
                )
              }
            >
              {[0, 0.05, 0.1, 0.15, 0.2].map((t) => (
                <g key={t} transform={'translate(' + x(t) + ',0)'}>
                  <path d="M0 0v168" stroke="#dce2ed" />
                  <text y="188" textAnchor="middle">
                    {t.toFixed(2)}
                  </text>
                </g>
              ))}
              {ids(20).map((i) => (
                <g key={i} transform={'translate(0,' + (9 + i * 8) + ')'} opacity={focus === i ? 1 : 0.65}>
                  <line
                    x1={x(b[i])}
                    x2={x(a[i])}
                    stroke={focus === i ? 'var(--ink)' : '#b1bfda'}
                    strokeWidth={focus === i ? 2.5 : 1}
                  />
                  <circle cx={x(a[i])} fill="var(--copper)" r={focus === i ? 5 : 3} />
                  <circle cx={x(b[i])} fill="var(--blue)" r={focus === i ? 5 : 3} />
                </g>
              ))}
            </svg>
          </div>
          <div>
            <IndexControl label="Inspect" count={20} index={focus} format={run} change={highlight} />
            <table>
              <thead>
                <tr>
                  <th>Features</th>
                  <th>Mean ± SD</th>
                  <th>Selected</th>
                </tr>
              </thead>
              <tbody>
                {[a, b].map((v, i) => (
                  <tr key={i}>
                    <th>
                      <i className="dot" style={{ background: i ? 'var(--blue)' : 'var(--copper)' }} />
                      {i ? 'Finger only' : 'All branches'}
                    </th>
                    <td>{summary(v)}</td>
                    <td>{v[focus].toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <Caption source="Conditional analysis.">
          Each line links the finger branch to the concatenation of all three branches in the same split
          model. Estimates are computed within each finger class, weighted by class frequency and normalized
          by the remaining label entropy. The two sets of features come from the same trained model.
        </Caption>
      </figure>
    </>
  );
}

export function Representation() {
  const [which, pick] = useState(4),
    [probed, setProbe] = useState(-1);
  return (
    <>
      <Chapter
        id="branches"
        title="Where do the labels separate?"
        intro={
          <>
            The shared and split models have similar finger accuracy. Their internal representations look
            different. Follow a colour from the shared representation to the corresponding branch to see
            which windows group together.
          </>
        }
      >
        <Projections
          focus={(c) => {
            pick(c * 4);
            setProbe(-1);
          }}
        />
        <Information which={which} pick={pick} probed={probed} setProbe={setProbe} />
      </Chapter>
      <Variants probe={(n) => setProbe(n === 0 ? 0 : n - 1)} />
    </>
  );
}
