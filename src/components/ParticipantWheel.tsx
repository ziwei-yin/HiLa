import { useRef, useState, useEffect, useEffectEvent, type CSSProperties, type PointerEvent } from 'react';
import { useTranslation } from '../lib/language';
import { indexLabel } from '../lib/metrics';
import { Icon } from './UI';

type WheelProps = {
  count: number;
  index: number;
  change: (index: number) => void;
  kind?: 'participant' | 'curve';
};

export function ParticipantId({ index }: { index: number }) {
  return (
    <span className="participant-id">
      <Icon name="person" />
      {indexLabel(index)}
    </span>
  );
}

export function ParticipantWheel({ count, index, change, kind = 'participant' }: WheelProps) {
  const { tr, zh } = useTranslation();
  const lane = useRef<HTMLDivElement>(null);
  const swipe = useRef<{ x: number; index: number; width: number } | null>(null);
  const [offset, move] = useState<number | null>(null);
  const wrap = (n: number) => ((n % count) + count) % count;
  const label = tr('Participant');
  // The curve wheel has a separate mean entry before participant 01.
  const entry = (i: number) => wrap(i) - (kind === 'curve' ? 1 : 0);
  const name = (i: number) => (entry(i) < 0 ? tr('Mean') : label + ' ' + indexLabel(entry(i)));
  function item(i: number) {
    const n = entry(i);
    return n < 0 ? tr('Mean') : <ParticipantId index={n} />;
  }

  // A trackpad swipe should move the wheel without blocking normal page scrolling.
  const advance = useEffectEvent((step: number) => change(wrap(index + step)));
  useEffect(() => {
    const track = lane.current!;
    let dx = 0,
      last = 0;
    function pan(event: WheelEvent) {
      if (event.ctrlKey || Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
      event.preventDefault();
      if (event.timeStamp - last > 200) dx = 0;
      last = event.timeStamp;
      dx += event.deltaX * (event.deltaMode === 0 ? 1 : 16);
      if (Math.abs(dx) < 40) return;
      advance(Math.sign(dx));
      dx = 0;
    }
    track.addEventListener('wheel', pan, { passive: false });
    return () => track.removeEventListener('wheel', pan);
  }, []);

  function drag(e: PointerEvent<HTMLDivElement>, released: boolean) {
    const start = swipe.current;
    if (!start || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const dx = e.clientX - start.x;
    const steps = Math.round(-dx / start.width);
    const box = e.currentTarget.getBoundingClientRect();
    const tapped = released && Math.abs(dx) < 5;
    const target = wrap(
      start.index + (tapped ? Math.round((e.clientX - box.left - box.width / 2) / start.width) : steps),
    );
    if (target !== index) change(target);
    // Keep the band under the pointer as each new item passes through the centre.
    move(released ? null : dx + steps * start.width);
  }

  return (
    <div className="participant-wheel">
      <span>{label}</span>
      <button
        type="button"
        aria-label={(zh ? '上一项，' : 'Previous, ') + name(index - 1)}
        onClick={() => change(wrap(index - 1))}
      >
        <Icon name="arrow" />
      </button>
      <div
        ref={lane}
        className="participant-track"
        role="spinbutton"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={1}
        aria-valuemax={count}
        aria-valuenow={index + 1}
        aria-valuetext={name(index)}
        data-dragging={offset !== null}
        style={{ '--drag': (offset ?? 0) + 'px' } as CSSProperties}
        onKeyDown={(e) => {
          const keys: Record<string, number> = {
            ArrowLeft: index - 1,
            ArrowDown: index - 1,
            ArrowRight: index + 1,
            ArrowUp: index + 1,
            Home: 0,
            End: count - 1,
          };
          if (!Object.hasOwn(keys, e.key)) return;
          e.preventDefault();
          change(wrap(keys[e.key]));
        }}
        onPointerDown={(e) => {
          if (!e.isPrimary || e.button !== 0) return;
          const track = e.currentTarget;
          const width = track.querySelector<HTMLElement>('[data-step="0"]')!.offsetWidth;
          swipe.current = { x: e.clientX, index, width };
          track.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => drag(e, false)}
        onPointerUp={(e) => drag(e, true)}
        onLostPointerCapture={() => {
          swipe.current = null;
          move(null);
        }}
      >
        {[-3, -2, -1, 0, 1, 2, 3].map((step) => (
          <span
            key={wrap(index + step)}
            data-step={step}
            aria-hidden="true"
            style={{ '--step': step } as CSSProperties}
          >
            {item(index + step)}
          </span>
        ))}
      </div>
      <button
        type="button"
        aria-label={(zh ? '下一项，' : 'Next, ') + name(index + 1)}
        onClick={() => change(wrap(index + 1))}
      >
        <Icon name="arrow" />
      </button>
    </div>
  );
}
