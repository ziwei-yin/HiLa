import { useTranslation } from '../lib/language';
import { mean } from '../lib/metrics';
import experiments from '../data/decoding.json';

// Only the per-participant class recalls share a scale and aggregation method.
// Index 0 is overall accuracy, reported separately in the distribution plot.
const profiles = experiments.map(({ benchmark }) =>
  benchmark.map(({ name, people }) => ({ name, recall: people.slice(1).map(mean) })),
);

type Props = { task: number; row: number; metric: number; select: (index: number) => void };

export function RecallRadar({ task, row, metric, select }: Props) {
  const { tr, zh } = useTranslation();
  const classes = experiments[task].measures.slice(1);
  const hila = profiles[task].find((model) => model.name === 'HiLa')!;
  const selected = profiles[task][row];
  const series = selected === hila ? [hila] : [hila, selected];
  const angle = (index: number) => (index * 2 * Math.PI) / classes.length;
  const polar = (index: number, radius: number) => ({
    x: Number((Math.sin(angle(index)) * radius).toFixed(3)),
    y: Number((-Math.cos(angle(index)) * radius).toFixed(3)),
  });
  const points = (values: number[]) =>
    values
      .map((v, i) => {
        const { x, y } = polar(i, v);
        return x + ',' + y;
      })
      .join(' ');

  return (
    <div className="benchmark-radar">
      <div className="radar-title">{zh ? '各类别平均召回率（%）' : 'Mean recall by class (%)'}</div>
      <div className="radar-plot">
        <svg data-plot="radar" aria-hidden viewBox="-150 -130 300 260">
          {[100, 75, 50, 25].map((level) => (
            <polygon
              key={level}
              points={points(classes.map(() => level))}
              stroke="var(--line)"
              fill={level % 50 ? 'var(--surface, white)' : 'var(--wash)'}
            />
          ))}
          {classes.map((name, i) => {
            const { x, y } = polar(i, 100);
            return (
              <line
                key={name}
                x2={x}
                y2={y}
                stroke={metric === i + 1 ? 'var(--chart-primary)' : 'var(--line)'}
              />
            );
          })}
          {/* Keep the comparison path mounted when it coincides with HiLa. */}
          {[hila, selected].map(({ recall }, i) => (
            <g
              key={task + '-' + i}
              opacity={i && selected === hila ? 0 : 1}
              color={i ? 'var(--chart-secondary)' : 'var(--chart-primary)'}
              fill="currentColor"
            >
              <path
                d={'M' + points(recall) + 'Z'}
                fillOpacity=".10"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinejoin="round"
                strokeDasharray={i ? '4 3' : undefined}
              />
              {recall.map((value, j) => {
                const { x, y } = polar(j, value);
                return i ? (
                  <rect key={j} x={x - 2.5} y={y - 2.5} width="5" height="5" />
                ) : (
                  <circle key={j} cx={x} cy={y} r="3" />
                );
              })}
            </g>
          ))}
          {[0, 25, 50, 75, 100].map((level) => {
            const { x, y } = polar(-0.5, level * Math.cos(Math.PI / classes.length));
            return (
              <text key={level} x={x} y={y + 3} textAnchor="middle">
                {level}
              </text>
            );
          })}
        </svg>
        {classes.map((name, i) => {
          const { x, y } = polar(i, 115);
          const title = [tr(name), ...series.map((m) => tr(m.name) + ' ' + m.recall[i].toFixed(2) + '%')]
            .join(zh ? '，' : ', ');
          return (
            <button
              key={name}
              title={title}
              aria-label={title}
              aria-pressed={metric === i + 1}
              onClick={() => select(i + 1)}
              style={{
                left: 50 + x / 3 + '%',
                top: 50 + y / 2.6 + '%',
                transform: `translate(${Math.abs(x) < 1 ? '-50%' : x < 0 ? '-85%' : '-15%'}, -50%)`,
              }}
            >
              {tr(name)}
            </button>
          );
        })}
      </div>
      <div className="radar-key">
        {series.map(({ name }) => (
          <span key={name}>{tr(name)}</span>
        ))}
      </div>
    </div>
  );
}
