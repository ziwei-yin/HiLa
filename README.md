# HiLa project page

Interactive companion to [Hierarchical Latent Factorization for Non-invasive Sequential Motor Decoding](https://openreview.net/forum?id=whosb2J6SI) by Ziwei Yin, Rining Wu and Jian K. Liu, ICLR 2027.

Explore two recorded finger sequences, follow a selected press through the encoder, then examine the evidence for additional supervision and branch splitting. The figures have linked selections and keyboard controls. [DATA.md](DATA.md) explains the measurements, experimental units and limits of the recovered plots.

## Run locally

Use Node.js 24 and npm 10 or newer. The site has no backend, external font requests, analytics or runtime Python dependency.

```sh
npm ci
npm run dev
```

Open the local URL printed by Astro. The development server skips inline JavaScript source maps to keep previews small. Run `HILA_SOURCEMAPS=1 npm run dev` to include them when debugging.

To check a production build, run these commands.

```sh
npm run check
npm test
npm run offline
npm run preview
```

- `dist/` is the static site. Serve its contents over HTTP.
- `offline/HiLa-preview.html` embeds the fonts, illustrations, scripts and plot data. Open it directly, even without a network connection. Links to the paper and author pages require internet access.
- For the optional browser test, set `CHROME_PATH` to an installed Chrome or Chromium executable and run `npm run test:browser` after `npm run offline`. The test exercises the production files, the standalone document and a touch viewport. All simulated hosting requests resolve to the local build. To include a running development server, run `DEV_URL=http://localhost:4321/ npm run test:browser` with the dev server running.

## Preview the background, typography and charts during development

The preview controls are off by default. Run `PUBLIC_SHOW_TUNER=true npm run dev` to enable them and load saved previews. Open **Background** at the lower right of Explore or in the **Typography** panel on either reading page. The light theme defaults to white. Switch to neutral gray, cream or blue mist, or choose **Original** to compare the old warm cover and white article. Each theme remembers its own background across pages, languages and screen sizes. **Reset** in this tab restores only the current theme’s preview background.

On Model & Results and Analysis, use **Typography** at the lower left on desktop, or the sliders icon in the chapter bar on narrow screens. Adjust type and spacing in place. In **Charts**, preview blue to red (default), violet to cyan, indigo to gold or classic teal. Heatmaps, series colours and legends update together. Palette previews leave the paper images and t-SNE plots unchanged. Dark mode brightens t-SNE points and their legends together. Select a changed value to restore just that control, or **Reset** to clear the current profile.

The two pages share browser-local preferences, with separate profiles by language and layout (desktop, tablet and mobile). **Copy settings** exports the current profile, viewport width, background, palette ID and CSS variables as JSON. If copying is blocked, copy the selected text manually. These previews do not modify source files or ship in static and offline builds.

## Optional data tables

**View data** and **Download CSV** are off by default in development, the static site and the offline HTML. Set `PUBLIC_SHOW_DATA=true` for the command you want to run.

```sh
PUBLIC_SHOW_DATA=true npm run dev
PUBLIC_SHOW_DATA=true npm run build
PUBLIC_SHOW_DATA=true npm run offline
```

For a persistent setting, copy [.env.example](.env.example) to `.env` and edit the value. Only `true` enables the controls. Restart the development server or rebuild the site after changing it. Use the same setting for `npm run test:browser` and the build it tests.

When enabled, **View data** opens the selected measurements and their source. **Download CSV** exports the current table. The browser always receives the data needed to draw the figures.

## Reading the figures

The three pages are Explore (`/`), Model & Results (`/model/`) and Analysis (`/analysis/`). Every page ends with Code access and Cite HiLa. Old chapter links such as `/#method` redirect to the new page.

The static build also generates `/zh/`, `/zh/model/` and `/zh/analysis/`. The language button updates the URL and saves the choice in this browser. On refresh, the static text and the interactive charts start in the same language. An old English bookmark redirects once if Chinese is saved. A first visit without a saved language opens the requested version. The masthead and footer stay in English.

Select **Ring** in Order B on Explore, follow **Explore model scores**, and compare **Full trial** with **Press aligned**. Use the **Alignment**, **Encoding** and **Branches** tabs to inspect the same press at each stage. The two timing views use different reference windows.

In the architecture overview, select one of the six encoder stages or three task branches. The explanation compares the tensor shapes for tapping and typing. Use the arrows or keyboard to move between modules. Each task branch has its own temporal convolutional network (TCN). Select a TCN to highlight its inputs in the activation map. Figure 2 stays in place while the highlight moves to the selected region. Selecting a feature or a region on the paper diagram also updates the overview. The two rows below the diagram show example orders from the recording. Select any finger to inspect the same tap in the model and decoder. The two dataset headings link to each decoder.

Under **Supervision**, the two datasets appear side by side on wide screens and stack on phones. Select a table cell to open the corresponding paired comparison. Select a row to read how that model was trained. Select **Paired change** and choose a reference. Each diamond shows the mean change across folds or sentence splits. The line extends one standard deviation on either side.

Under **Benchmarks**, hover over or select a model row to compare its recall profile with HiLa. Select a radar axis to see one class or use the metric menu to restore overall accuracy. The wheel selects a participant across all models. Each participant has a person icon and a two-digit number.

In **Transfer**, point to a sample size on either curve or use the arrow keys to change it. Swipe the participant selector or use its arrows to follow a participant across conditions. The paired tests show all three comparisons for both adaptation strategies. Hover over or tap a legend label or comparison name for an explanation.

In **Keystrokes**, each strip shows the ranks of the recorded keys for one selected validation sentence. Select a strip to inspect the individual predictions. Use **Recall by class** for the aggregate test results. In **Representations**, select a colour to follow one class across the shared and split models. Under **Linear probe**, select a matrix cell to compare its accuracy across the 13 loss settings. Select a row to see the full matrix for that setting.

Both **Sensor ablation** and **Task gradients** show the selected channel. Hover over or tap a sensor, or focus the head map and use the arrow keys.

On a phone, tap the current chapter to see the full index. The arrows step through the chapters. Keyboard users can tab to controls and use the arrow keys on switches, the keyboard map and sliders. Escape closes a data view. The site respects reduced-motion preferences.

## Hosting a project site

The [Pages workflow](.github/workflows/pages.yml) runs on pushes to `project-page` in `ziwei-yin/HiLa`. It checks the code, runs the tests and publishes only `dist/` to [the project site](https://ziwei-yin.github.io/HiLa/). Copies of the branch in other repositories skip both jobs.

For the first deployment, select **GitHub Actions** under **Settings → Pages → Build and deployment**. If the first run took place before Pages was enabled, re-run the workflow from the Actions tab. If the `github-pages` environment restricts deployment branches, allow `project-page`.

To reproduce the project build locally, use Node.js 24 and run

```sh
npm ci
BASE_PATH=/HiLa/ npm run build
```

For a domain root, omit `BASE_PATH`. When testing a subpath locally, pass the same `BASE_PATH` to both `npm run offline` and `npm run test:browser`.

The cover and Code access links both point to [HiLa on GitHub](https://github.com/ziwei-yin/HiLa). The shared address is set in [pages.ts](src/lib/pages.ts).

## Where to make changes

| Area | Entry points |
| --- | --- |
| Static page, metadata and assets | [page template](src/pages/%5B...page%5D.astro), [chapter list](src/lib/pages.ts), [Cover.astro](src/components/Cover.astro), [public](public) |
| Procedural illustration and reading position | [field.ts](src/lib/field.ts), [navigation.ts](src/lib/navigation.ts) |
| Shared React state and chapters | [Article.tsx](src/components/Article.tsx), [interactive.tsx](src/lib/interactive.tsx) |
| Radix UI switches, data dialogs and CSV export | [UI.tsx](src/components/UI.tsx) |
| Figures, numeric helpers and data | [components](src/components), [metrics.ts](src/lib/metrics.ts), [data](src/data) |
| Research pages and responsive layouts | [ReaderHeader.tsx](src/components/ReaderHeader.tsx), [ModelFlow.tsx](src/components/ModelFlow.tsx), [reader.css](src/styles/reader.css) |
| Single-file build and verification | [offline.mjs](scripts/offline.mjs), [tests](tests) |

Astro prerenders the article. React hydrates one shared tree so a selection can carry from the opening sequence through several figures. The cover starts independently. The larger activation and projection data have separate cache keys, and the gradient fields load as the reader approaches the maps.

## Data access and licence

For complete datasets or reproduction materials, contact [Ziwei Yin](mailto:zxy370@student.bham.ac.uk). The site contains figure data and aggregated model outputs. The recordings, model weights and training environment are kept separately. A public tapping example is linked in [DATA.md](DATA.md).

The site code is released under the [MIT License](LICENSE). See [browser dependency notices](public/NOTICE.txt) and the [font licences](public/fonts). Cite the paper when using the study figures or results. Data access is handled by the authors.
