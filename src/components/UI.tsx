import { useTranslation } from '../lib/language';
import { useLayoutEffect, useState, useRef, type ReactNode, type PointerEvent } from 'react';
import * as Toggle from '@radix-ui/react-toggle-group';
import * as Dialog from '@radix-ui/react-dialog';
import { labelProps } from './ChartHelp';
import { clamp } from '../lib/metrics';

// Rows can wrap in translation. Measure only when crossing a row boundary,
// never on each pointer sample inside a chart.
export function trackRow(event: PointerEvent<HTMLButtonElement>) {
  if (event.pointerType !== 'mouse') return;
  const row = event.currentTarget;
  const track = row.parentElement!;
  if (row.offsetParent !== track) return;
  const from = event.relatedTarget;
  const within = from instanceof Element && from.closest('button')?.parentElement === track;
  const top = row.offsetTop;
  const height = row.offsetHeight;
  // Enter at the hovered row. Only slide when moving between siblings.
  track.style.setProperty('--row-travel', within ? '190ms' : '0ms');
  track.style.setProperty('--row-top', top + 'px');
  track.style.setProperty('--row-height', height + 'px');
}

export function Icon({
  name,
}: {
  name:
    'arrow' | 'down' | 'close' | 'play' | 'pause' | 'copy' | 'download' | 'data' | 'open' | 'up' | 'person';
}) {
  const paths = {
    down: 'M12 3v18m-8-8 8 8 8-8',
    up: 'M12 21V3m-8 8 8-8 8 8',
    arrow: 'M3 12h18m-7-7 7 7-7 7',
    person: 'M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM4.5 21v-1a6 6 0 0 1 6-6h3a6 6 0 0 1 6 6v1',
    close: 'M5 5l14 14M5 19 19 5',
    play: 'M6 3v18l14-9Z',
    pause: 'M7 4v16M17 4v16',
    copy: 'M8 8h13v13H8zM15 5V3H3v12h2',
    data: 'M3 4h18v16H3zM3 9h18M3 14h18M10 9v11',
    download: 'M12 2v13m-5-5 5 5 5-5M4 15v6h16v-6',
    open: 'M5 19 19 5M6 5h13v13',
  };
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden>
      <path d={paths[name]} />
    </svg>
  );
}
export function Choice({
  label,
  options,
  descriptions,
  index,
  set,
}: {
  label: string;
  options: string[];
  descriptions?: string[];
  index: number;
  set: (i: number) => void;
}) {
  const { tr, zh } = useTranslation();
  return (
    <Toggle.Root
      aria-label={tr(label)}
      className="choice"
      type="single"
      value={String(index)}
      onValueChange={(s) => {
        if (s !== '') set(+s);
      }}
    >
      {options.map((v, i) => (
        <Toggle.Item key={v} value={String(i)} {...labelProps(v, zh, descriptions?.[i])}>
          {tr(String(v))}
        </Toggle.Item>
      ))}
    </Toggle.Root>
  );
}
export function Chapter({
  id,
  title,
  children,
  intro,
}: {
  id: string;
  title: string;
  intro: ReactNode;
  children: ReactNode;
}) {
  const { tr } = useTranslation();
  return (
    <section className="chapter" id={id} aria-labelledby={id + '-title'}>
      <h2 id={id + '-title'}>{tr(title)}</h2>
      <p className="dek">{intro}</p>
      {children}
    </section>
  );
}

export function Legend({ labels, colors }: { labels: string[]; colors: string[] }) {
  const { tr } = useTranslation();
  return (
    <div className="legend">
      {labels.map((name, i) => (
        <span key={name}>
          <i style={{ background: colors[i] }} />
          {tr(name)}
        </span>
      ))}
    </div>
  );
}
export function useWidth(initial = 840) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, resize] = useState(0);
  useLayoutEffect(() => {
    const host = ref.current!;
    // A hidden tab or a temporarily detached article can report a zero width.
    // Keep the last usable scale until the plot has a measurable box again.
    const measure = () => {
      if (!host.isConnected) return;
      const w = host.clientWidth;
      // While minimized, the viewport can be smaller than the content’s
      // intrinsic minimum. Ignore that transient measurement.
      if (w > 48 && w <= document.documentElement.clientWidth) resize(w);
    };
    const observer = new ResizeObserver(measure);
    observer.observe(host);
    measure();
    const frame = requestAnimationFrame(measure);
    document.fonts.ready.then(measure);
    window.addEventListener('pageshow', measure);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      window.removeEventListener('pageshow', measure);
    };
  }, []);
  // The server cannot measure a plot. Scale its SVG to the available column
  // until the first measurement, then draw and hit-test in CSS pixels.
  function plotSize(height: number) {
    return {
      width: '100%',
      height,
      viewBox: width ? undefined : '0 0 ' + initial + ' ' + height,
      preserveAspectRatio: width ? undefined : 'none',
    };
  }
  return [ref, width || initial, plotSize] as const;
}
export function pointerX(e: PointerEvent<SVGSVGElement>, min: number, max: number) {
  const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
  return clamp((x - min) / (max - min), 0, 1);
}
export function Grid({
  ticks,
  x,
  y,
  w,
  h,
  show = (n) => String(n),
}: {
  ticks: number[];
  x: number;
  y: (n: number) => number;
  w: number;
  h: number;
  show?: (n: number) => string;
}) {
  return (
    <g className="grid">
      {ticks.map((t) => (
        <g transform={'translate(' + x + ',' + y(t) + ')'} key={t}>
          <line x2={w - x} className={t === 0 ? 'zero' : ''} />
          <text textAnchor="end" x={-9} y={4}>
            {show(t)}
          </text>
        </g>
      ))}
      <path d={'M' + x + ' ' + h + 'H' + w} />
    </g>
  );
}
type TableProps = { title: string; headers: string[]; rows: (string | number)[][] };

// A narrow viewport keeps the identifier pinned. Name the first hidden
// column on either side, and let a reader pan without needing a swipe.
function Measurements({ title, headers, rows }: TableProps) {
  const { tr } = useTranslation();
  const ref = useRef<HTMLDivElement>(null);
  const [edges, show] = useState({ left: '', right: '' });
  useLayoutEffect(() => {
    const el = ref.current!;
    const table = el.querySelector('table')!;
    const header = Array.from(table.querySelectorAll<HTMLTableCellElement>('thead th'));
    function update() {
      let left = '',
        right = '';
      if (el.scrollWidth > el.clientWidth + 1) {
        const start = el.getBoundingClientRect().left;
        const min = start + header[0].offsetWidth - 1;
        const max = start + el.clientWidth + 1;
        for (const column of header.slice(1)) {
          const rect = column.getBoundingClientRect();
          if (rect.left < min) left = column.textContent || 'Previous';
          if (!right && rect.right > max) right = column.textContent || 'Next';
        }
      }
      show((old) => (old.left === left && old.right === right ? old : { left, right }));
    }
    const observer = new ResizeObserver(update);
    observer.observe(el);
    observer.observe(table);
    el.addEventListener('scroll', update, { passive: true });
    update();
    return () => {
      observer.disconnect();
      el.removeEventListener('scroll', update);
    };
  }, []);
  function scroll(direction: number) {
    const el = ref.current!;
    const pin = el.querySelector('th')!.offsetWidth;
    el.scrollBy({
      left: direction * Math.max(50, el.clientWidth - pin - 8),
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
    });
  }
  return (
    <>
      {(edges.left || edges.right) && (
        <div className="column-nav" role="group" aria-label={tr('Scroll across the data table')}>
          <button
            disabled={!edges.left}
            onClick={() => scroll(-1)}
            aria-label={edges.left ? tr('Show') + ' ' + edges.left : tr('Start of table')}
          >
            <Icon name="arrow" />
            <span>{edges.left}</span>
          </button>
          <span>
            {headers.length} {tr('columns')}
          </span>
          <button
            disabled={!edges.right}
            onClick={() => scroll(1)}
            aria-label={edges.right ? tr('Show') + ' ' + edges.right : tr('End of table')}
          >
            <span>{edges.right}</span>
            <Icon name="arrow" />
          </button>
        </div>
      )}
      <div ref={ref} className="sheet-body" role="region" aria-label={tr(title)} tabIndex={0}>
        <table>
          <thead>
            <tr>
              {headers.map((h) => (
                <th scope="col" key={h}>
                  {tr(h)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {row.map((v, k) =>
                  k === 0 ? (
                    <th key={k} scope="row">
                      {tr(String(v))}
                    </th>
                  ) : (
                    <td key={k}>{tr(String(v))}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function DataSheet({
  title,
  headers,
  rows,
  children,
  source,
}: {
  title: string;
  headers: string[];
  rows: (string | number)[][];
  children: ReactNode;
  source: string;
}) {
  const { tr } = useTranslation();
  if (import.meta.env.PUBLIC_SHOW_DATA !== 'true') return null;

  function download() {
    // Only the visible table is exported. Values come from the shipped figure data.
    const cell = (value: string | number) => {
      let s = tr(String(value)).replaceAll('−', '-');
      if (/^[+=@-]/.test(s) && !Number.isFinite(Number(s))) s = "'" + s;
      return '"' + s.replaceAll('"', '""') + '"';
    };
    const body = [headers, ...rows].map((r) => r.map(cell).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\uFEFF', body], { type: 'text/csv;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = url;
    a.download =
      'hila-' +
      title
        .toLowerCase()
        .replace(/[^a-z0-9\u4e00-\u9fff]+/g, '-')
        .replace(/-+$/, '') +
      '.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
  }
  // Mount large tables only when their data view opens.
  return (
    <Dialog.Root>
      <Dialog.Trigger className="text-link">
        <Icon name="data" />
        {tr('View data')}
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content className="sheet">
          <div className="pair">
            <Dialog.Title>{tr(title)}</Dialog.Title>
            <Dialog.Close className="circle" aria-label={tr('Close data')}>
              <Icon name="close" />
            </Dialog.Close>
          </div>
          <Dialog.Description>{children}</Dialog.Description>
          <Measurements title={title} headers={headers} rows={rows} />
          <div className="sheet-actions pair">
            <p className="source">
              {tr('Source')} {tr(source)}
            </p>
            <button className="text-link" onClick={download}>
              <Icon name="download" />
              {tr('Download CSV')}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
export function Range({
  label,
  value,
  n,
  change,
  text,
}: {
  label: string;
  value: number;
  n: number;
  change: (i: number) => void;
  text?: string;
}) {
  const { tr } = useTranslation();
  return (
    <input
      type="range"
      aria-label={tr(label)}
      aria-valuetext={text}
      min="0"
      max={n - 1}
      value={value}
      onChange={(e) => change(Number(e.target.value))}
    />
  );
}
