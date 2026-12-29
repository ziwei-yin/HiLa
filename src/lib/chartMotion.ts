// Measure each plot separately. On a phone a plot can be far below its figure title.
export function chartMotion() {
  type Plot = HTMLElement | SVGElement;
  let charts: { plot: Plot; top: number; height: number }[] = [];

  // Inspecting a chart must immediately expose the marks at their final coordinates.
  function finish(event: Event) {
    if (!(event.target instanceof Element)) return;
    const plot = event.target.closest('[data-draw]');
    if (!plot && event.type === 'pointermove') return;
    plot?.removeAttribute('data-draw');
    // Linked views, such as the radar and participant scores, should agree immediately.
    const active = event.target.closest('figure')?.querySelectorAll('[data-draw="play"]');
    for (const other of active ?? []) other.removeAttribute('data-draw');
  }
  if (document.querySelector('[data-plot]')) {
    document.addEventListener('pointerdown', finish, true);
    document.addEventListener('focusin', finish, true);
    document.addEventListener('pointermove', (event) => {
      if (event.pointerType === 'mouse') finish(event);
    });
  }

  let initial = true;
  return {
    measure(scroll: number) {
      // Changing the projection view can mount new canvas panels.
      charts = Array.from(document.querySelectorAll<Plot>('[data-plot]'), (plot) => {
        const bounds = plot.getBoundingClientRect();
        return { plot, top: bounds.top + scroll, height: bounds.height };
      });
    },
    update(bottom: number, viewport: number, reduced: boolean) {
      for (const { plot, top, height } of charts) {
        const entered = bottom - top;
        const threshold = Math.min(height * 0.55, viewport * 0.28);
        if (reduced) {
          if (plot.dataset.draw) delete plot.dataset.draw;
        } else if (entered < -32 || (initial && entered < threshold)) {
          // Re-arm only after the entire chart has left through the bottom.
          if (plot.dataset.draw !== 'ready') plot.dataset.draw = 'ready';
        } else if (plot.dataset.draw === 'ready' && entered >= threshold) {
          plot.dataset.draw = 'play';
        }
      }
      initial = false;
    },
  };
}
