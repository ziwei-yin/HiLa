import FieldWorker from './field.worker?worker&inline';
import { drift, drop, paint, type Strip } from './filaments';

// The cover is a kinetic illustration of three intertwined factors, not a signal trace.
(() => {
  const field = document.querySelector<HTMLElement>('.field')!;
  if (!field) return;
  const layers = [...field.querySelectorAll('canvas')];
  if (!layers[0].getContext('2d')) return;
  // Corresponding cubic paths describe the two edges of each strip of filaments.
  // Each strip lives on a separate plane so that scrolling can pull them apart.
  const ribbons: Strip[][] = [
    [
      [
        [
          220, -260, 100, 205, 1170, -5, 1150, 330, 1130, 540, 680, 450, 530, 815, 440, 1034, 720, 1260, 930,
          1300,
        ],
        [
          940, -260, 800, 88, 1700, 90, 1420, 505, 1220, 750, 865, 660, 805, 925, 780, 1020, 1110, 1210, 1510,
          1320,
        ],
        [
          '#d5dcff',
          '#192067',
          '#040916',
          '#33447b',
          '#bbcaff',
          '#fbfdfd',
          '#8297ff',
          '#223dff',
          '#08106b',
          '#060b23',
          '#344887',
        ],
      ],
      [
        [
          680, -260, 490, 145, 1325, 40, 1285, 390, 1255, 650, 605, 540, 700, 948, 740, 1090, 810, 1210, 1300,
          1300,
        ],
        [
          1240, -260, 845, 115, 1590, 20, 1490, 510, 1420, 845, 990, 680, 945, 900, 910, 1030, 1290, 1150,
          1590, 1190,
        ],
        [
          '#12239d',
          '#304bff',
          '#798bf7',
          '#aec9ff',
          '#d0f4ff',
          '#717fef',
          '#202c94',
          '#070e4b',
          '#7ca7f6',
          '#bcd8ff',
        ],
      ],
    ],
    [
      [
        [
          470, -210, 160, 154, 790, 242, 1010, 350, 1240, 463, 1190, 540, 888, 657, 480, 805, 549, 1120, 820,
          1230,
        ],
        [
          1060, -310, 262, 93, 804, 240, 1080, 309, 1510, 416, 1220, 649, 1090, 790, 865, 1034, 1240, 1150,
          1470, 1260,
        ],
        [
          '#01030f',
          '#061026',
          '#08182e',
          '#014079',
          '#92eaff',
          '#f6fbf6',
          '#dfdbff',
          '#b88bee',
          '#534ba1',
          '#121c3a',
          '#020a21',
        ],
      ],
      [
        [
          746, -320, 288, 66, 824, 237, 1075, 316, 1570, 513, 687, 634, 740, 934, 783, 1067, 877, 1110, 1190,
          1260,
        ],
        [
          1170, -320, 317, -20, 744, 204, 1027, 340, 1490, 545, 790, 665, 895, 948, 969, 1080, 1210, 1150,
          1410, 1190,
        ],
        ['#1e234e', '#978fde', '#e1c6fc', '#fff4c3', '#eb8848', '#fc5929', '#a73e48', '#33164f'],
      ],
    ],
    [
      [
        [
          1110, -235, 715, -65, 530, 75, 671, 274, 821, 487, 1400, 410, 1390, 860, 1386, 1070, 1135, 1120,
          920, 1250,
        ],
        [
          1560, -195, 1500, 187, 683, 164, 787, 333, 875, 475, 1620, 399, 1600, 803, 1580, 1230, 1620, 1230,
          1430, 1300,
        ],
        [
          '#090d38',
          '#142991',
          '#1d38f7',
          '#4d6bff',
          '#a29ff9',
          '#e5f3ff',
          '#93e1ff',
          '#386df5',
          '#2036cb',
          '#101768',
          '#090e21',
        ],
      ],
      [
        [
          1150, -225, 735, -6, 497, 95, 690, 286, 880, 474, 1445, 436, 1398, 800, 1375, 990, 1200, 1080, 870,
          1250,
        ],
        [
          1310, -225, 868, 146, 460, 120, 753, 318, 979, 476, 1600, 440, 1497, 845, 1453, 1130, 1277, 1210,
          930, 1340,
        ],
        ['#0a1647', '#2745ff', '#6e8fff', '#96bdfd', '#b2f5ff', '#5d83ff', '#2c4bde', '#0c144a'],
      ],
    ],
  ];
  // Paint past the moving edges. Travel is a fraction of the original
  // 1440 × 900 composition, while CSS translates the enlarged canvas.
  function draw() {
    const density = Math.min(2, Math.max(1, (field.clientWidth * devicePixelRatio) / 1440));
    const frames = layers.map((canvas, i) => {
      const shift = drift[i];
      const width = 1 + Math.max(0, -shift);
      const height = 1 + drop;
      canvas.width = Math.round(1440 * width * density);
      canvas.height = Math.round(900 * height * density);
      return { width: canvas.width, height: canvas.height, strips: ribbons[i], density };
    });
    let worker: Worker | undefined;
    let next = 0;
    // Start each fade when its pixels arrive, even on a slow first visit.
    function reveal() {
      layers[next++].classList.add('painted');
    }
    function fallback() {
      worker?.terminate();
      while (next < layers.length) {
        paint(layers[next], frames[next]);
        reveal();
      }
    }
    // Each layer is immutable after painting. Transfer one bitmap at a time
    // so scrolling never waits for all 6,900 gradient strokes on the main thread.
    if (typeof OffscreenCanvas === 'undefined' || typeof Worker === 'undefined') {
      fallback();
      return;
    }
    try {
      worker = new FieldWorker();
      worker.onerror = fallback;
      worker.onmessage = ({ data }: MessageEvent<ImageBitmap>) => {
        layers[next].getContext('2d')!.drawImage(data, 0, 0);
        data.close();
        reveal();
        if (next === layers.length) worker?.terminate();
      };
      worker.postMessage(frames);
    } catch {
      fallback();
    }
  }
  // For direct links, load the selected figure first. A synchronous paint
  // of the off-screen cover can otherwise delay the data modules by seconds.
  const target = document.getElementById(location.hash.slice(1));
  if (!target?.closest('#article')) {
    draw();
    return;
  }
  const near = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      near.disconnect();
      draw();
    },
    { rootMargin: '60% 0px' },
  );
  // Wait for the initial anchor scroll before observing the cover.
  const observe = () => requestAnimationFrame(() => near.observe(field));
  if (document.readyState === 'complete') observe();
  else window.addEventListener('load', observe, { once: true });
})();
