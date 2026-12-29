import { ChartFigure, Term } from './ChartHelp';
import { useTranslation } from '../lib/language';
import { useLayoutEffect, useRef, useState, memo } from 'react';
import projected from '../data/projection.json?preview';
import { fingers, ordinal, ids } from '../lib/metrics';
import { Icon, Choice, DataSheet } from './UI';

const factors = ['Sequence', 'Finger', 'Position'];
// Preserve the data indices used by both the point clouds and the linked information matrix.
const displayOrder = [1, 0, 2];
const getLabels = (tr: (value: string) => string) => [
  ids(56).map((i) => tr('Sequence') + ' ' + (i + 1)),
  fingers.map(tr),
  ordinal.map(tr),
];
const { colors, counts } = projected;
const centered = ['Shared', 'Split'];
type Highlight = { col: number; label: number };
type PanelProps = {
  index: number;
  rows?: number[][];
  active: number;
  hover: (n: number) => void;
  select: (n: number) => void;
};

// The PDF groups 6,318 plotted marks per panel. Keep the scale isotropic and
// preserve the original orientations. There is no cross-panel point ID.
const Scatter = memo(function Scatter({ index, rows, active, hover, select }: PanelProps) {
  const { tr, zh } = useTranslation();
  const labels = getLabels(tr);
  const cloud = useRef<HTMLDivElement>(null);
  const c = index % 3;
  const [width, resize] = useState(0);
  useLayoutEffect(() => {
    if (!rows) return;
    const ro = new ResizeObserver(([entry]) => resize(entry.contentRect.width));
    ro.observe(cloud.current!);
    return () => ro.disconnect();
  }, [rows]);

  useLayoutEffect(() => {
    if (!width || !rows) return;
    const container = cloud.current!;
    const scale = Math.min(3, Math.max(2, window.devicePixelRatio));
    const size = Math.ceil(width * scale);
    // Alternate the two bitmaps on selection changes. CSS blends the frames
    // without redrawing thousands of points on each animation tick.
    const blend = matchMedia('(hover: hover) and (prefers-reduced-motion: no-preference)').matches;
    const layer = blend && container.dataset.layer === '0' ? 1 : 0;
    const el = container.children[layer] as HTMLCanvasElement;
    if (el.width !== size) el.width = el.height = size;
    const ctx = el.getContext('2d')!;
    ctx.clearRect(0, 0, size, size);
    const u = el.width / 4096;
    const drawLabel = (id: number, dim = false) => {
      ctx.fillStyle = dim ? '#94a3ba' : colors[c][id];
      ctx.globalAlpha = active >= 0 ? 1 : 0.84;
      const radius = Math.max(scale * 0.89, el.width * (active === id ? 0.008 : 0.0051));
      for (const xy of rows[id]) {
        const x = (xy >>> 12) * u,
          y = (xy & 4095) * u;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, 2 * Math.PI);
        ctx.fill();
      }
    };
    rows.forEach((_, k) => {
      if (k !== active) drawLabel(k, active >= 0);
    });
    if (active >= 0) {
      // Fade the other classes together so overlapping dots stay dim on a dark background.
      ctx.globalCompositeOperation = 'destination-in';
      ctx.globalAlpha = 0.22;
      ctx.fillRect(0, 0, size, size);
      ctx.globalCompositeOperation = 'source-over';
      drawLabel(active);
    }
    container.dataset.layer = String(layer);
  }, [width, active, c, rows]);
  function hit(cx: number, cy: number) {
    if (!rows) return -1;
    const r = cloud.current!.getBoundingClientRect();
    const x = ((cx - r.left) * 4096) / r.width,
      y = ((cy - r.top) * 4096) / r.height;
    let found = -1,
      best = ((16 * 4096) / r.width) ** 2;
    rows.forEach((points, k) => {
      for (const xy of points) {
        const d = ((xy >>> 12) - x) ** 2 + ((xy & 4095) - y) ** 2;
        if (d < best) {
          found = k;
          best = d;
        }
      }
    });
    return found;
  }
  return (
    <div
      ref={cloud}
      role="img"
      className="cloud"
      aria-label={
        zh
          ? `${tr(centered[index > 2 ? 1 : 0])}模型的潜在表示，按${tr(factors[c])}着色。` +
            (active < 0 ? '共 6,318 个点。' : `${labels[c][active]}共 ${counts[index][active]} 个点。`)
          : `${centered[index > 2 ? 1 : 0]} representation, coloured by ${factors[c].toLowerCase()}. ` +
            (active < 0 ? '6,318 marks.' : `${labels[c][active]}, ${counts[index][active]} marks.`)
      }
      onPointerMove={(e) => {
        if (e.pointerType === 'mouse') hover(hit(e.clientX, e.clientY));
      }}
      onPointerLeave={() => hover(-1)}
      onClick={(e) => select(hit(e.clientX, e.clientY))}
    >
      <canvas width="0" height="0" aria-hidden />
      <canvas width="0" height="0" aria-hidden />
    </div>
  );
});

export function Projections({ focus }: { focus: (c: number) => void }) {
  const { tr, zh } = useTranslation();
  const labels = getLabels(tr);
  const grid = useRef<HTMLDivElement>(null);
  const [panels, setPanels] = useState<number[][][]>();
  const [failed, setFailed] = useState(false);
  function loadPoints() {
    setFailed(false);
    import('../data/projection.json')
      .then(({ default: data }) => setPanels(data.panels))
      .catch(() => setFailed(true));
  }
  useLayoutEffect(() => {
    // The server-rendered labels, counts and empty canvases already reserve the plot area.
    const near = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        near.disconnect();
        loadPoints();
      },
      { rootMargin: '1400px 0px' },
    );
    near.observe(grid.current!.closest('.chapter')!);
    return () => near.disconnect();
  }, []);
  const [zoom, expand] = useState(0);
  const [locked, pin] = useState<Highlight | null>(null);
  const [hovered, inspect] = useState<Highlight | null>(null);
  const active = hovered ?? locked;
  const cols = zoom ? [displayOrder[zoom - 1]] : displayOrder;
  function pick(col: number, label: number) {
    if (label >= 0) focus(col);
    inspect(null);
    pin(label === -1 || (locked?.col === col && locked.label === label) ? null : { col, label });
  }
  function hover(col: number, label: number) {
    if (locked || (hovered?.col === col && hovered.label === label)) return;
    inspect(label === -1 ? null : { col, label });
  }
  const summary = active
    ? labels[active.col][active.label] +
      ', ' +
      counts[active.col][active.label].toLocaleString('en-US') +
      ' ' +
      tr('marks per panel')
    : tr('6,318 marks per panel');
  return (
    <ChartFigure
      className="projections"
      onKeyDown={(e) => {
        if (e.key === 'Escape') {
          inspect(null);
          pin(null);
        }
      }}
    >
      <div className="tools">
        <Choice
          label="Compare factors"
          options={['All', ...displayOrder.map((c) => factors[c])]}
          index={zoom}
          set={(n) => {
            if (n) focus(displayOrder[n - 1]);
            expand(n);
            pin(null);
            inspect(null);
          }}
        />
        <div className="pair">
          {failed ? (
            <button className="text-link" onClick={loadPoints}>
              {zh ? '重新加载散点图' : 'Retry loading points'}
            </button>
          ) : (
            <span>{summary}</span>
          )}
          <button
            className="text-link"
            onClick={() => {
              inspect(null);
              pin(null);
            }}
            disabled={!active}
          >
            {tr('Clear')}
          </button>
        </div>
      </div>
      <div ref={grid} className={'projection-grid' + (zoom ? ' single' : '')}>
        <div className="projection-side" aria-hidden="true">
          <strong>{tr('Shared')}</strong>
          <strong>{tr('Split')}</strong>
        </div>
        {cols.map((c) => {
          const label = active?.col === c ? active.label : -1;
          return (
            <div key={c} className="projected-factor">
              <h3>
                <Term name={factors[c]} />
              </h3>
              {ids(2).map((i) => (
                <div className="point-field" key={i} data-plot="cloud">
                  <b>{tr(centered[i])}</b>
                  <Scatter
                    index={c + i * 3}
                    rows={panels?.[c + i * 3]}
                    active={label}
                    hover={(n) => hover(c, n)}
                    select={(n) => pick(c, n)}
                  />
                </div>
              ))}
              <div
                className={'swatches' + (!c ? ' seq-scale' : '')}
                role="group"
                aria-label={tr(factors[c]) + (zh ? '标签' : ' labels')}
              >
                {c > 0 ? (
                  labels[c].map((v, i) => (
                    <button
                      key={v}
                      onPointerEnter={(e) => {
                        if (e.pointerType === 'mouse') hover(c, i);
                      }}
                      onPointerLeave={() => hover(c, -1)}
                      aria-pressed={locked?.col === c && locked.label === i}
                      onClick={() => pick(c, i)}
                      className={label === i ? 'highlighted' : ''}
                    >
                      <i style={{ background: colors[c][i] }} />
                      {tr(v)}
                    </button>
                  ))
                ) : (
                  <>
                    <div className="sequence-strip" aria-hidden>
                      {colors[0].map((color, i) => (
                        <span key={i} style={{ background: color }} className={i === label ? 'chosen' : ''} />
                      ))}
                      <input
                        type="range"
                        aria-hidden
                        tabIndex={-1}
                        min={0}
                        max={55}
                        value={label < 0 ? 0 : label}
                        aria-label={tr('Sequence colour')}
                        onPointerMove={(e) => {
                          if (e.pointerType !== 'mouse' || e.buttons) return;
                          const r = e.currentTarget.getBoundingClientRect();
                          hover(
                            0,
                            Math.min(55, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * 56))),
                          );
                        }}
                        onPointerLeave={() => hover(0, -1)}
                        onChange={(e) => {
                          inspect(null);
                          pin({ col: 0, label: +e.target.value });
                        }}
                        onPointerDown={(e) => {
                          const r = e.currentTarget.getBoundingClientRect();
                          inspect(null);
                          pin({
                            col: 0,
                            label: Math.min(
                              55,
                              Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * 56)),
                            ),
                          });
                        }}
                      />
                    </div>
                    <div className="sequence-key">
                      <span>1</span>
                      <select
                        value={label}
                        onChange={(e) => pick(c, +e.target.value)}
                        aria-label={tr('Filter sequence')}
                      >
                        <option value={-1}>{tr('All sequences')}</option>
                        {labels[c].map((v, i) => (
                          <option key={v} value={i}>
                            {tr(v)}
                          </option>
                        ))}
                      </select>
                      <span>56</span>
                    </div>
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
      <figcaption className="pair projection-help">
        <ul>
          <li>
            {zh
              ? '每个点代表验证集中的一个窗口，颜色表示实际标签。'
              : 'Each point represents a window from the validation set. Its colour indicates the recorded label.'}
          </li>
          <li>
            {zh
              ? '各图独立计算 t-SNE 坐标。请比较各图中同色点的聚集程度。'
              : 'Each panel has its own t-SNE coordinates. Compare how closely points of the same colour cluster within each panel.'}
          </li>
          <li>
            <span className="projection-action">
              <span aria-hidden={!!locked}>
                {tr('Select a point or label to highlight that class in both models.')}
              </span>
              {locked && (
                <a href="#information" className="text-link" onClick={() => focus(locked.col)}>
                  {zh
                    ? `查看${tr(factors[locked.col])}分支保留的信息`
                    : `See what the ${factors[locked.col].toLowerCase()} branch retains`}
                  <Icon name="down" />
                </a>
              )}
            </span>
          </li>
        </ul>
        <DataSheet
          title="Validation windows per class"
          headers={['Factor', 'Label', 'Shared', 'Split']}
          source="Validation windows and class labels"
          rows={displayOrder.flatMap((c) =>
            labels[c].map((v, i) => [factors[c], v, counts[c][i], counts[c + 3][i]]),
          )}
        >
          {tr(
            'Both models use a fixed subsample. Each panel reuses the same windows. The mark counts cannot be added to estimate sample size.',
          )}
        </DataSheet>
      </figcaption>
    </ChartFigure>
  );
}
