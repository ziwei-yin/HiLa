import { useLayoutEffect, useRef, useState, memo } from 'react';
import projected from '../data/projection.json';
import { fingers, ordinal, ids } from '../lib/metrics';
import { Icon, Caption, Choice, DataSheet } from './UI';

const factors = ['Sequence', 'Finger', 'Position'];
const labels = [ids(56).map((i) => 'Sequence ' + (i + 1)), fingers, ordinal];
const { colors, panels } = projected;
const centered = ['Shared', 'Split'];
type Highlight = { col: number; label: number };
type PanelProps = {
  index: number;
  active: number;
  hover: (n: number) => void;
  select: (n: number) => void;
};

// The PDF groups 6,318 plotted marks per panel. Keep the scale isotropic and
// preserve the original orientations. There is no cross-panel point ID.
const Scatter = memo(function Scatter({ index, active, hover, select }: PanelProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const c = index % 3;
  const rows = panels[index];
  useLayoutEffect(() => {
    const el = canvas.current!;
    function draw() {
      const px = el.clientWidth;
      if (!px) return;
      const scale = Math.min(3, Math.max(2, window.devicePixelRatio));
      el.width = el.height = Math.ceil(px * scale);
      const ctx = el.getContext('2d')!;
      const u = el.width / 4096;
      const drawLabel = (id: number, dim = false) => {
        ctx.fillStyle = dim ? '#94a3ba' : colors[c][id];
        ctx.globalAlpha = dim ? 0.18 : active === id ? 0.93 : 0.77;
        const size = Math.max(scale * 0.89, el.width * (active === id ? 0.008 : 0.0051));
        for (const xy of rows[id]) {
          const x = (xy >>> 12) * u,
            y = (xy & 4095) * u;
          ctx.beginPath();
          ctx.arc(x, y, size, 0, 2 * Math.PI);
          ctx.fill();
          if (active === id || (!dim && id === 0 && c !== 0)) {
            ctx.strokeStyle = active === id ? '#101830cc' : '#65708788';
            ctx.lineWidth = scale * (active === id ? 0.5 : 0.28);
            ctx.stroke();
          }
        }
      };
      rows.forEach((_, k) => {
        if (k !== active) drawLabel(k, active >= 0);
      });
      if (active >= 0) drawLabel(active);
    }
    const ro = new ResizeObserver(draw);
    ro.observe(el);
    draw();
    return () => ro.disconnect();
  }, [index, active]);
  function hit(cx: number, cy: number) {
    const r = canvas.current!.getBoundingClientRect();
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
    <canvas
      ref={canvas}
      width="360"
      height="360"
      role="img"
      className="cloud"
      aria-label={
        centered[index > 2 ? 1 : 0] +
        ' representation, coloured by ' +
        factors[c].toLowerCase() +
        '. ' +
        (active < 0 ? '6,318 marks.' : labels[c][active] + ', ' + rows[active].length + ' marks.')
      }
      onPointerMove={(e) => {
        if (e.pointerType === 'mouse') hover(hit(e.clientX, e.clientY));
      }}
      onPointerLeave={() => hover(-1)}
      onClick={(e) => select(hit(e.clientX, e.clientY))}
    />
  );
});

export function Projections({ focus }: { focus: (c: number) => void }) {
  const [zoom, expand] = useState(0);
  const [locked, pin] = useState<Highlight | null>(null);
  const [hovered, inspect] = useState<Highlight | null>(null);
  const active = hovered ?? locked;
  const cols = zoom ? [zoom - 1] : [0, 1, 2];
  function pick(col: number, label: number) {
    if (label >= 0) focus(col);
    inspect(null);
    pin(label === -1 || (locked?.col === col && locked.label === label) ? null : { col, label });
  }
  function hover(col: number, label: number) {
    if (locked) return;
    inspect(label === -1 ? null : { col, label });
  }
  const summary = active
    ? labels[active.col][active.label] +
      ' · ' +
      panels[active.col][active.label].length.toLocaleString('en-US') +
      ' marks per panel'
    : '6,318 marks per panel';
  return (
    <figure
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
          options={['All', ...factors]}
          index={zoom}
          set={(n) => {
            if (n) focus(n - 1);
            expand(n);
            pin(null);
            inspect(null);
          }}
        />
        <div className="pair">
          <span>{summary}</span>
          <button
            className="text-link"
            onClick={() => {
              inspect(null);
              pin(null);
            }}
            disabled={!active}
          >
            Clear
          </button>
        </div>
      </div>
      <div className={'projection-grid' + (zoom ? ' single' : '')}>
        <div className="projection-side" aria-hidden="true">
          <strong>Shared</strong>
          <strong>Split</strong>
        </div>
        {cols.map((c) => {
          const label = active?.col === c ? active.label : -1;
          return (
            <div key={c} className="projected-factor">
              <h3>{factors[c]}</h3>
              {ids(2).map((i) => (
                <div className="point-field" key={i}>
                  <b>{centered[i]}</b>
                  <Scatter
                    index={c + i * 3}
                    active={label}
                    hover={(n) => hover(c, n)}
                    select={(n) => pick(c, n)}
                  />
                </div>
              ))}
              <div
                className={'swatches' + (!c ? ' seq-scale' : '')}
                role="group"
                aria-label={factors[c] + ' labels'}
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
                      {v}
                    </button>
                  ))
                ) : (
                  <>
                    <div className="sequence-strip" aria-hidden>
                      {colors[0].map((color, i) => (
                        <span
                          key={i}
                          style={{ background: color }}
                          className={i === label ? 'chosen' : ''}
                        />
                      ))}
                      <input
                        type="range"
                        aria-hidden
                        tabIndex={-1}
                        min={0}
                        max={55}
                        value={label < 0 ? 0 : label}
                        aria-label="Sequence color"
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
                        aria-label="Filter sequence"
                      >
                        <option value={-1}>All sequences</option>
                        {labels[c].map((v, i) => (
                          <option key={v} value={i}>
                            {v}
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
      <div className="pair projection-help">
        <span>
          {locked ? (
            <a href="#information" className="text-link" onClick={() => focus(locked.col)}>
              Measure information in the {factors[locked.col].toLowerCase()} branch <Icon name="down" />
            </a>
          ) : (
            'Choose a point or label to isolate its class in both models.'
          )}
        </span>
        <DataSheet
          title="Validation windows per class"
          headers={['Factor', 'Label', 'Shared', 'Split']}
          source="Figure 5c–d · Vector marks and original class palettes"
          rows={labels.flatMap((group, c) =>
            group.map((v, i) => [factors[c], v, panels[c][i].length, panels[c + 3][i].length]),
          )}
        >
          Both models use a fixed subsample. Each panel reuses the same windows. The mark counts cannot be
          added to estimate sample size.
        </DataSheet>
      </div>
      <Caption source="Figure 5c–d.">
        Each dot represents one validation window, coloured by the observed label. The six t-SNE views use
        the plotted locations and colours recovered from the paper’s vector figure. The projections have
        separate coordinate systems. Compare class mixing within each panel. Distances between panels have
        no common scale.
      </Caption>
    </figure>
  );
}
