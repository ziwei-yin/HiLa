// Numerical regression checks against the study tables and the figure extraction log.
// No participant-level recording, private code or inference runtime is required.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { mean, sd, sem, quantile, signed, closest } from '../src/lib/metrics.ts';

const data = (name) => JSON.parse(readFileSync(new URL('../src/data/' + name + '.json', import.meta.url)));
function near(a, b, epsilon = 1e-6) {
  assert.ok(Math.abs(a - b) < epsilon, a + ' differs from ' + b);
}
const finite = (v, min = 0, max = 100) =>
  assert.ok(Number.isFinite(v) && v >= min && v <= max, 'Outside range: ' + v);
function grid(arr, [n, ...rest], check = finite) {
  assert.equal(arr.length, n);
  for (const child of arr) rest.length ? grid(child, rest, check) : check(child);
}

test('summary statistics use sample variance and interpolated quartiles', () => {
  assert.equal(mean([1, 3, 5]), 3);
  assert.equal(sd([1, 3, 5]), 2);
  near(sem([1, 3, 5]), 2 / Math.sqrt(3));
  assert.equal(quantile([2, 5, 3, 4], 0.25), 2.75);
  assert.equal(signed(-0.5), '−0.50');
  assert.equal(closest([4, 5, 7], 6.1), 2);
});

test('only the public figure arrays are present', () => {
  const expected = [
    'ablation',
    'classification',
    'crossOrder',
    'decoding',
    'fields',
    'gradient',
    'information',
    'keys',
    'layers',
    'meg',
    'press',
    'probes',
    'projection',
    'sensors',
    'sentences',
    'transfer',
    'variants',
  ];
  assert.deepEqual(
    readdirSync(new URL('../src/data', import.meta.url)).sort(),
    expected.map((n) => n + '.json'),
  );
  for (const name of expected) {
    assert.doesNotMatch(
      JSON.stringify(data(name)),
      /"(?:subject_id|trial_id|participant_id|meg_windows|checkpoint|logits|window_indices)"\s*:/,
    );
  }
});

test('press demonstration preserves event alignment, missing grid slots and all six classes', () => {
  const group = data('press');
  assert.deepEqual(
    group.map((g) => [g.people, g.trials]),
    [
      [4, 60],
      [3, 39],
    ],
  );
  assert.deepEqual(
    group.map((g) => g.order),
    [
      [2, 1, 4, 3, 5],
      [2, 5, 1, 4, 3],
    ],
  );
  let total = 0,
    available = 0;
  for (const g of group) {
    assert.equal(g.anchor.length, 5);
    assert.equal(g.counts.length, 136);
    total += g.trials * 136;
    available += g.counts.reduce((a, b) => a + b, 0);
    g.counts.forEach((n) => finite(n, 1, g.trials));
    for (const key of ['pred', 'observed', 'aligned', 'alignedObserved']) {
      const aligned = key.startsWith('aligned');
      grid(g[key], aligned ? [5, 11, 2, 6] : [136, 2, 6]);
      for (const frame of aligned ? g[key].flat() : g[key]) {
        for (const values of frame) near(mean(values) * 6, 100, 0.000045);
      }
    }
    for (const [pos, finger] of g.order.entries()) {
      assert.ok(g.alignedObserved[pos][5][0][finger] > 80);
      assert.ok(g.alignedObserved[pos][5][1][pos + 1] > 80);
    }
  }
  assert.equal(total, 13464);
  assert.equal(total - available, 45);
  near(group[0].aligned[0][5][0][2], 90.80442);
  near(group[1].aligned[0][5][0][2], 83.58538);
});

test('checkpoint activations correspond to the pooling and branch dimensions', () => {
  const { kernels, orders } = data('layers');
  assert.deepEqual(kernels, [3, 7, 10, 17, 32]);
  assert.equal(orders.length, 2);
  for (const { activity, pool, mu } of orders) {
    grid(activity, [5, 6, 50]);
    grid(mu, [5, 96, 25], (v) => finite(v, -0.2, 0.2));
    grid(pool, [5, 2, 15, 25], (v) => finite(v, 0, 1));
    for (const head of pool.flat()) {
      for (let t = 0; t < 25; t++)
        near(
          head.reduce((s, token) => s + token[t], 0),
          1,
          0.00001,
        );
    }
  }
});

test('Figure 3 compares each removal with its own four matched seed means', () => {
  const fig = data('ablation');
  for (const task of [fig, ...fig.auxiliary]) {
    grid(task.baseline, [4]);
    assert.equal(task.rows.length, 9);
    assert.deepEqual(task.rows[0].deltas, [0, 0, 0, 0]);
    task.rows.forEach((row, i) => {
      grid(row.deltas, [4], (v) => finite(v, -100, 100));
      if (i && task === fig) {
        finite(row.q, 0, 1);
        finite(row.raw, 0, 1);
      } else {
        assert.equal(row.q, null);
        assert.equal(row.raw, null);
      }
    });
  }
  near(mean(fig.rows[8].deltas), -12.930375);
});

test('Tables 1 and 2 distinguish held-out units, participants, and correction methods', () => {
  const tasks = data('decoding');
  assert.equal(tasks.length, 2);
  for (const [i, { supervision, q, benchmark, measures }] of tasks.entries()) {
    grid(supervision, [5, 3, 20]);
    assert.equal(benchmark.length, 7);
    benchmark.forEach((b) => grid(b.people, [measures.length, i ? 19 : 14]));
    near(benchmark[6].mean, i ? 50.44 : 62.02);
    grid(q.standard, [10], (v) => finite(v, 0, 1));
    grid(q.reported, [10], (v) => finite(v, 0, 1));
    assert.deepEqual(
      q.standard.map((n) => n < 0.05),
      q.reported.map((n) => n < 0.05),
    );
    near(q.reported[9], i ? 0.183 : 0.105);
    near(mean(supervision[4][0]), i ? 50.441355 : 62.022116);
  }
  near(mean(tasks[0].supervision[0][2]), 15.717439);
  assert.equal(sd(tasks[0].supervision[3][1]).toFixed(2), '1.49');
  assert.equal(sd(tasks[1].supervision[4][0]).toFixed(2), '0.91');
  assert.equal(tasks[1].benchmark[6].sd, 0.9);
});

test('Figure S4 retains all 1,260 ranked marks and exactly 192 observed-label circles', () => {
  let matched = 0,
    marks = 0;
  for (const [s, { text, key, position, accuracy }] of data('sentences').entries()) {
    assert.equal(text.length, [33, 39, 54][s]);
    if (s === 1) assert.equal(text[0], ' ');
    let correct = 0;
    for (const [i, char] of [...text].entries()) {
      const pos = char === ' ' ? null : String(i - text.lastIndexOf(' ', i - 1) - 1);
      for (const [row, observed] of [
        [key[i], char],
        [position[i], pos],
      ]) {
        assert.equal(new Set(row.labels).size, 5);
        grid(row.p, [5]);
        assert.deepEqual(
          row.p,
          row.p.toSorted((a, b) => b - a),
        );
        assert.ok(row.p.reduce((a, b) => a + b, 0) < 100.1);
        if (row.labels.includes(observed)) matched++;
        marks += row.p.length;
      }
      if (key[i].labels[0] === char) correct++;
    }
    assert.equal(correct, [23, 26, 35][s]);
    near((100 * correct) / text.length, accuracy, 0.00006);
  }
  assert.equal(marks, 1260);
  assert.equal(matched, 192);
});

test('Figure 4 uses the same zero-shot baseline in both adaptation modes', () => {
  const transfer = data('transfer');
  assert.deepEqual(transfer[0][0].points, transfer[1][0].points);
  grid(transfer, [2, 12], ({ points, q }) => {
    grid(points, [3, 14]);
    grid(q, [3], (v) => finite(v, 0, 1));
  });
  near(mean(transfer[1][11].points[2]), 49.425527);
});

test('Figure S8 compares linear decoders on matched participants and switched positions', () => {
  const scores = data('crossOrder');
  for (const [key, shared, split, q] of [
    ['finger', 36.8, 48.3, 0.000341797],
    ['position', 34.0, 26.9, 0.000488281],
    ['within', 69.0, 66.8, 0.000189887],
    ['participant', 67.0, 67.2, 0.6698],
  ]) {
    const row = scores[key];
    grid([row.shared, row.split], [2, 14]);
    near(mean(row.shared), shared, 0.05);
    near(mean(row.split), split, 0.05);
    assert.equal(row.q, q);
  }
  for (const model of ['shared', 'split']) {
    scores.finger[model].forEach((finger, i) => {
      assert.ok(finger + scores.position[model][i] <= 100);
    });
  }
});

test('Figure 5 keeps the paired loss runs and probe ordering aligned', () => {
  const { variants, q12 } = data('variants');
  const [tapping] = data('decoding');
  const { matrix, residual } = data('information');
  const probes = data('probes');
  assert.equal(variants.length, 14);
  assert.equal(new Set(variants.map((v) => v.id)).size, 14);
  assert.deepEqual(variants[0].runs, tapping.supervision[4]);
  assert.deepEqual(variants[1].runs, tapping.supervision[3]);
  for (const { beta, runs } of variants) {
    grid(beta, [20], (v) => finite(v, 0, 1));
    grid(runs, [3, 20]);
  }
  assert.equal(variants.filter((v) => mean(v.beta) > mean(variants[0].beta)).length, 3);
  assert.ok(variants.slice(1).every((v) => mean(v.runs[0]) < mean(variants[0].runs[0])));
  grid(q12, [3, 12], (v) => finite(v, 0, 1));
  grid(matrix, [9, 20]);
  grid(residual, [4, 20]);
  grid(probes, [13, 9, 20]);
  assert.deepEqual(
    matrix.map((r) => +mean(r).toFixed(2)),
    [0.37, 0.02, 0.03, 0.03, 0.15, 0.07, 0.03, 0.06, 0.23],
  );
  assert.deepEqual(
    probes[0].map((r) => +mean(r).toFixed(2)),
    [31.89, 20.27, 21.02, 23.28, 62.52, 47.95, 20.21, 37.01, 61.67],
  );
});

test('the six vector panels have matched class counts and 37,908 plotted marks', () => {
  const { colors, panels } = data('projection');
  assert.deepEqual(
    colors.map((a) => a.length),
    [56, 6, 6],
  );
  assert.equal(panels.length, 6);
  for (const [i, groups] of panels.entries()) {
    assert.equal(groups.length, colors[i % 3].length);
    assert.deepEqual(
      groups.map((g) => g.length),
      panels[i % 3].map((g) => g.length),
    );
    const xy = groups.flat();
    assert.equal(xy.length, 6318);
    assert.ok(xy.every((p) => Number.isInteger(p) && p >= 0 && p < 2 ** 24));
  }
});

test('Figure 6 uses separate channel sets for group effects and digitized sensitivity maps', () => {
  const { channels, regions, similarity, bySeed } = data('sensors');
  const { sensors, positions, maps } = data('gradient');
  assert.equal(new Set(channels.map((c) => c[0])).size, 273);
  assert.equal(channels.filter((c) => c[3] === 1).length, 24);
  assert.equal(channels.filter((c) => c[3] === -1).length, 11);
  assert.deepEqual(
    channels.map((c) => c[0]).filter((n) => !sensors.includes(n)),
    ['MRT27'],
  );
  grid(regions, [10, 3], ({ points, q }) => {
    grid(points, [14], (v) => finite(v, -100, 100));
    finite(q, 0, 1);
  });
  near(mean(regions[1][0].points), -14.813019);
  grid(similarity, [3, 2, 14], (v) => finite(v, -1, 1));
  grid(bySeed, [3, 2, 4], (v) => finite(v, -1, 1));
  grid(positions, [272, 2], (v) => finite(v, -1.05, 1.05));
  grid(maps, [14, 4, 272], (v) => {
    if (v !== null) finite(v, -6, 6);
  });
  assert.equal(maps.flat(2).filter((v) => v === null).length, 94);
  const { side, fields } = data('fields');
  assert.equal(side, 112);
  assert.equal(fields.length, 56);
  for (const str of fields) {
    const bins = inflateSync(Buffer.from(str, 'base64'));
    assert.equal(bins.length, side ** 2);
    assert.ok(bins.filter((v) => v > 0).length > 0.64 * bins.length);
  }
});

test('Table S8 links the 27 key classes and 40 word positions to the sentence explorer', () => {
  const [letters, positions] = data('keys');
  assert.deepEqual(
    letters.map((x) => x.label),
    ['Space', ...'abcdefghijklmnopqrstuvwxyz'],
  );
  assert.deepEqual(
    positions.map((x) => x.label),
    Array.from({ length: 40 }, (_, i) => String(i)),
  );
  for (const group of [letters, positions]) {
    for (const { scores, count } of group) {
      assert.ok(count > 0);
      assert.equal(scores.length, 5);
      scores.forEach((row, i) => {
        if (row === null) assert.equal(i, 2);
        else grid(row, [2]);
      });
      near(scores[3][0] + scores[4][0], 100, 0.011);
    }
  }
  assert.equal(positions.filter((x) => x.scores[2] === null).length, 27);
  assert.equal(letters[26].scores[2], null);
  assert.deepEqual(letters[0].scores[1], [73.84, 2.55]);
  assert.deepEqual(letters[2].scores[1], [11.5, 4.56]);
});

test('MEG illustration has a full 500 ms window at every prediction', () => {
  const waves = data('meg');
  const scores = data('press');
  assert.equal(waves.length, scores.length);
  waves.forEach(({ traces, amplitude }, i) => {
    const samples = (scores[i].pred.length - 1) * 4 + 50;
    grid(traces, [12, samples], (v) => finite(v, -5, 5));
    assert.equal(Buffer.from(amplitude, 'base64').length, Math.ceil(samples / 4) * 273);
  });
});

test('classification examples retain complete probability distributions', () => {
  const { sequence, typing: trials } = data('classification');
  grid(sequence, [2, 5, 20]);
  assert.equal(trials.length, 3);
  const top = (row) => row.indexOf(Math.max(...row));
  for (const [i, typing] of trials.entries()) {
    const [len, id, keyHits, contextHits, positionHits] = [
      [48, 173, 42, 47, 15],
      [46, 143, 43, 0, 16],
      [37, 162, 36, 0, 12],
    ][i];
    assert.equal(typing.text.length, len);
    assert.equal(typing.recordedSentence, id);
    assert.equal(
      typing.prob.filter((row, j) => ' abcdefghijklmnopqrstuvwxyz'[top(row)] === typing.text[j]).length,
      keyHits,
    );
    assert.equal(typing.sentence.filter((row) => top(row) === id).length, contextHits);
    assert.equal(
      typing.position.filter(
        (row, j) => typing.text[j] !== ' ' && top(row) === j - 1 - typing.text.lastIndexOf(' ', j),
      ).length,
      positionHits,
    );
    if (contextHits) assert.equal(typing.sentenceLabels[id], typing.text);
    grid(typing.prob, [typing.text.length, 27]);
    const n = typing.text.length;
    grid(typing.position, [n, 40]);
    grid(typing.sentence, [n, 223]);
    grid(typing.word, [n, 482], (v) => assert.ok(Number.isFinite(v)));
    grid(typing.helmet, [102, 3], (v) => assert.ok(Number.isFinite(v)));
    grid(typing.features, [n, 96, 5], (v) => finite(v, 0, 255));
    grid(typing.traces, [n, 12, 25], (v) => finite(v, -5, 5));
    grid(typing.strength, [n, 102], (v) => finite(v, 0, 255));
    grid(typing.traceSites, [12], (v) => finite(v, 0, 101));

    for (const row of typing.sentence) assert.ok(typing.sentenceLabels[row.indexOf(Math.max(...row))]);
    for (const row of [...sequence.flat(), ...typing.prob, ...typing.position, ...typing.sentence])
      near(
        row.reduce((a, b) => a + b, 0),
        100,
        0.001,
      );
  }
});
