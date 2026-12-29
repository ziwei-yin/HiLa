import { chartMotion } from './chartMotion';

// Show a faint preview from the first pixel, then ease into full contrast.
function opacity(progress: number) {
  const u = Math.max(0, Math.min(1, progress));
  return 0.2 + 0.8 * u * u * (3 - 2 * u);
}

// The lower rows trail the top of the figure. The mask is relative to
// the element opacity, so even the faintest row stays visible.
function unfold(element: HTMLElement, entered: number, height: number, travel: number, lag: number) {
  const style = element.style;
  const top = opacity(entered / travel);
  const bottom = opacity((entered - lag) / travel);
  style.opacity = top === 1 ? '' : String(top);
  if (top === bottom) {
    style.maskImage = '';
    return;
  }
  const start = Math.max(0, entered - travel);
  const end = Math.min(entered, height);
  style.maskImage = `linear-gradient(#000 ${start}px, rgb(0 0 0 / ${bottom / top}) ${end}px)`;
}

export function sectionReveals() {
  const charts = chartMotion();
  const elements = document.querySelectorAll<HTMLElement>(
    '.trace-stage, .chapter > :is(h2, h3, p, figure, .snippet), .footer-links',
  );
  const items = Array.from(elements, (element) => ({ element, top: 0, height: 0, progress: 1 }));
  return {
    measure(scroll: number) {
      charts.measure(scroll);
      for (const item of items) {
        const bounds = item.element.getBoundingClientRect();
        item.top = bounds.top + scroll;
        item.height = bounds.height;
        // A resized element needs a new mask even at the same scroll position.
        if (item.progress > 0 && item.progress < 1) item.progress = -1;
      }
    },
    update(bottom: number, viewport: number, pageHeight: number, reduced: boolean) {
      charts.update(bottom, viewport, reduced);
      const fade = Math.min(380, viewport * 0.28);
      for (const item of items) {
        // Give even a short heading the full fade distance. Only compress it at the footer.
        const available = Math.max(1, pageHeight - item.top - 1);
        const lag = Math.min(item.height * 0.65, fade * 0.65, available * 0.4);
        const travel = Math.min(fade, available - lag);
        const entered = reduced ? travel + lag : bottom - item.top;
        const progress = Math.max(0, Math.min(1, entered / (travel + lag)));
        if (item.progress === progress) continue;
        unfold(item.element, entered, item.height, travel, lag);
        item.progress = progress;
      }
    },
  };
}
