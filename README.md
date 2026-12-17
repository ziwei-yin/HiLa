# HiLa project page

Interactive companion to [Hierarchical Latent Factorization for Non-invasive Sequential Motor Decoding](https://openreview.net/forum?id=whosb2J6SI) by Ziwei Yin, Rining Wu and Jian K. Liu, ICLR 2027.

Explore two recorded finger sequences, follow a selected press through the encoder, then examine the evidence for additional supervision and branch splitting. The figures have linked selections, keyboard controls and downloadable tables. [DATA.md](DATA.md) explains the measurements, experimental units and limits of the recovered plots.

## Run locally

Use Node.js 24 and npm 10 or newer. The site has no backend, external font requests, analytics or runtime Python dependency.

```sh
npm ci
npm run dev
```

Open the local URL printed by Astro. To check a production build, run these commands.

```sh
npm run check
npm test
npm run offline
npm run preview
```

- `dist/` is the static site. Serve its contents over HTTP.
- `offline/HiLa-preview.html` embeds the fonts, illustrations, scripts and plot data. Open it directly, even without a network connection. Links to the paper and author pages require internet access.
- For the optional browser test, set `CHROME_PATH` to an installed Chrome or Chromium executable and run `npm run test:browser` after `npm run offline`. The test exercises the production files, the standalone document and a touch viewport. All simulated hosting requests resolve to the local build.

## Reading the figures

Select **Ring** in the opening sequence comparison, switch to **Sequence B**, and compare **Full trial** with **Press aligned**. The architecture walkthrough follows the same selection. The two timing views use different reference windows.

In **Supervision**, select **Paired change** and choose a reference. The open circles follow a single fold or sentence split across all five objectives. In **Representations**, select a colour to follow one class across the shared and split models. Use **View data** beside a plot to inspect its table, including the source and unit of analysis. **Download CSV** exports the current table.

On a phone, tap the current chapter to see the full index. The arrows step through the chapters. Keyboard users can tab to controls and use the arrow keys on switches, the keyboard map and sliders. Escape closes a data view. The site respects reduced-motion preferences.

## Hosting a project site

The source branch is `project-page`. Build with the final repository name as the base path for a GitHub Pages project site. For example, a repository named `HiLa` can use the following build.

```sh
BASE_PATH=/HiLa/ npm run build
```

Publish the contents of `dist/` at that path. For a domain root, use `npm run build` without the environment variable. When running browser tests on a subpath build, pass the same `BASE_PATH` to both `npm run offline` and `npm run test:browser`.

On a GitHub Pages project domain, the cover’s Code link resolves to the corresponding GitHub repository. On other hosts it leads to Reproduction on the page. The top navigation always includes an internal route to the reproduction section. Custom domains can set their own repository URL in [Cover.astro](src/components/Cover.astro) and [Article.tsx](src/components/Article.tsx).

## Where to make changes

| Area | Entry points |
| --- | --- |
| Static page, metadata and assets | [index.astro](src/pages/index.astro), [Cover.astro](src/components/Cover.astro), [public](public) |
| Procedural illustration and reading position | [field.ts](src/lib/field.ts), [navigation.ts](src/lib/navigation.ts) |
| Shared React state and chapters | [Article.tsx](src/components/Article.tsx), [interactive.tsx](src/lib/interactive.tsx) |
| Radix UI switches, data dialogs and CSV export | [UI.tsx](src/components/UI.tsx) |
| Figures, numeric helpers and data | [components](src/components), [metrics.ts](src/lib/metrics.ts), [data](src/data) |
| Typography and responsive layouts | [styles](src/styles) |
| Single-file build and verification | [offline.mjs](scripts/offline.mjs), [tests](tests) |

Astro prerenders the article. React hydrates one shared tree so a selection can carry from the opening sequence through several figures. The cover starts independently. The larger activation and projection data have separate cache keys, and the gradient fields load as the reader approaches the maps.

## Data access and licence

For complete datasets or reproduction materials, contact [Ziwei Yin](mailto:zxy370@student.bham.ac.uk). The site contains figure data and aggregated model outputs. The recordings, model weights and training environment are kept separately. A public tapping example is linked in [DATA.md](DATA.md).

The site code is released under the [MIT License](LICENSE). See [browser dependency notices](public/NOTICE.txt) and the [font licences](public/fonts). Cite the paper when using the study figures or results. Data access is handled by the authors.
