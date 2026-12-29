---
name: HiLa
description: An interactive paper on sequential motor decoding.
colors:
  blue: '#2148db'
  sky: '#eaf0ff'
  copper: '#c33c24'
  target: '#606d8c'
  shared: '#c33c24'
  split: '#2359c6'
  finger: '#2359c6'
  sequence: '#c33c24'
  position: '#7c44b6'
  paper: '#ffffff'
  white: '#ffffff'
  ink: '#11141c'
  text: '#303a4e'
  muted: '#586377'
  line: '#d6dce7'
  faint: '#ecf0f6'
  trace: '#0a0d16'
  typing: '#0e1321'
typography:
  display:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: clamp(146px, min(18vw, 29vh), 360px)
    fontWeight: 540
    lineHeight: 0.89
    letterSpacing: -0.1em
  paper-title:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: clamp(25px, 2.28vw, 55px)
    fontWeight: 510
    lineHeight: 1.09
    letterSpacing: -0.05em
  headline:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: clamp(36px, 3.25vw, 56px)
    fontWeight: 560
    lineHeight: 1.1
    letterSpacing: -0.035em
  title:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: clamp(24px, 2.1vw, 32px)
    fontWeight: 560
    lineHeight: 1.1
    letterSpacing: -0.035em
  figure-title:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: 21px
    fontWeight: 620
    lineHeight: 1.1
    letterSpacing: -0.024em
  body:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: 17px
    fontWeight: 400
    lineHeight: 1.55
  lead:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: clamp(17px, 1.3vw, 20px)
    fontWeight: 400
    lineHeight: 1.56
  caption:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.55
  choice:
    fontFamily: '"DM Sans", sans-serif'
    fontSize: 14px
    fontWeight: 570
    lineHeight: 1.35
  label:
    fontFamily: Plex, monospace
    fontSize: 14px
    fontWeight: 500
    lineHeight: 1.25
  code:
    fontFamily: Plex, monospace
    fontSize: 14px
    fontWeight: 500
    lineHeight: 1.7
rounded:
  control: 6px
  group: 8px
  sheet: 14px
  link: 30px
  circle: 50%
spacing:
  compact: 6px
  control: 10px
  caption: 16px
  pair: 20px
  figure: 25px
  next-figure: 52px
components:
  paper-link:
    backgroundColor: '{colors.ink}'
    textColor: '{colors.white}'
    rounded: '{rounded.link}'
    padding: 7px 19px
  resource-link:
    backgroundColor: '{colors.paper}'
    textColor: '{colors.ink}'
    rounded: '{rounded.link}'
    padding: 7px 19px
  strand:
    backgroundColor: '{colors.white}'
    textColor: '{colors.ink}'
    typography: '{typography.label}'
    padding: 7px 11px
  strand-pressed:
    backgroundColor: '{colors.ink}'
    textColor: '{colors.white}'
  chapter-link:
    textColor: '{colors.muted}'
    padding: 8px 0
  chapter-link-current:
    textColor: '{colors.blue}'
  choice:
    textColor: '{colors.text}'
    rounded: '{rounded.control}'
    typography: '{typography.choice}'
    padding: 7px 15px
  choice-selected:
    backgroundColor: '{colors.ink}'
    textColor: '{colors.white}'
  select:
    backgroundColor: '{colors.white}'
    textColor: '{colors.ink}'
    rounded: '{rounded.control}'
    padding: 7px 8px
  play:
    backgroundColor: '{colors.blue}'
    textColor: '{colors.white}'
    rounded: '{rounded.circle}'
    size: 38px
  data-action:
    textColor: '{colors.blue}'
  legend:
    textColor: '{colors.text}'
  sheet:
    backgroundColor: '{colors.white}'
    textColor: '{colors.ink}'
    rounded: '{rounded.sheet}'
    padding: 26px
    width: min(94vw, 880px)
---

# Design System: HiLa

## Overview

**Creative North Star: "The annotated trace"**

Fine strands cross the white background behind HiLa. Selecting a task isolates one layer of the drawing. The next view turns the same gesture into a comparison, tracing a finger between its two positions on a dark field.

On the white article page, a reader can follow a mark across a plot to its exact value. Aligning the marks, numbers and labels on the same row keeps the evidence together as the selection changes.

**Key characteristics**

- Three independently selectable filament layers on the cover.
- Five equal positions in each sequence, even on narrow screens.
- Wide figures with tabular numerals, local legends and source captions.

## Colors

The chapter index uses teal. Figures have their own palette, defined in [chartPalette.ts](src/lib/chartPalette.ts). The development panel previews colours without changing the site navigation. The paper images and t-SNE categories retain their source colours.

### Numeric scales

- The default heatmap runs from blue (#2752ad) through a near-white midpoint to red (#bc302a). Signed maps centre on zero. Each supervision column uses its own minimum and maximum. The keyboard uses a fixed 0–80% range.
- Keep legends and plotted values on the same scale. Choose black or white text by the luminance of each cell. Thin lines and small labels use lighter variants on dark backgrounds.

### Series

- **Predictions** use blue (#2359c6) and observed labels use vermilion (#c33c24) with dashes. The table uses the same colours on the selected row.
- **Transfer** uses slate for target only, vermilion for shared and blue for split.
- **Branch paths** use vermilion for the primary task, violet for position and cyan for context. Each path ends at its own selectable TCN label.
- The sentence explorer uses Classic teal for the ranked strips, active key and probability plots. The class recall keyboard keeps the article heatmap scale.
- **Rank strips** use three heights as well as three colours, so selecting a sentence and locating an error works without distinguishing hues.

### Neutral

- **White** (#ffffff). Cover, article, data sheets and unselected filament controls.
- **Ink** (#11141c). Headings, the primary paper link and active choices.
- **Slate** (#303a4e). Reading text and unselected choices.
- **Graphite** (#586377). Captions, axis ticks and secondary labels.
- **Divider** (#d6dce7). Chapter boundaries, toolbar rules and field borders.
- **Row divider** (#ecf0f6). Fine separators between measurements.
- **Trace ground** (#0a0d16). The pinned comparison of two press sequences.
- **Transcript ground** (#0e1321). Character playback and ranked predictions.

**The local legend rule.** Read color within its figure. Check the legend against the series order each time the comparison changes.

## Typography

The site serves DM Sans locally for headings, prose and figures. IBM Plex Mono, registered as `Plex`, distinguishes short task labels, ordinal numbers, commands and citations. Both faces have generic fallbacks.

### Hierarchy

- **Display** compresses the HiLa letters into a single signature. Its size follows both viewport dimensions.
- **Paper title** wraps in balanced lines within 19.5em. The authors and affiliations follow at reading size and below.
- **Headline and title** share tracking and line height. The chapter heading scales more quickly than the subsection heading. Figure headings use a smaller, heavier cut to sit alongside controls.
- **Body and lead** share a 17px starting size on desktop. Introductions expand to 20px with a 74ch limit.
- **Caption and label** distinguish explanations from controls. Captions use DM Sans with the source in heavier ink. Strand labels use the monospaced face.

**The aligned value rule.** Use tabular figures for measurements. Keep the label at the left and align the numeric columns at the right.

## Layout

The cover uses a 5vw inset and a 47vw mast. At 720px and below, or an aspect ratio of 4:5 or narrower, the mast moves beneath the interactive strands. The sequence comparison uses 132svh of scroll space with the trace pinned below the header.

The article grid occupies 92% of the viewport up to 1420px. The chapter index takes 168–218px. The article reaches 1120px across a flexible 26–84px gutter. At 1000px and below, a 44px chapter bar opens a two-column menu above a single reading column up to 880px wide. The main header steps from 64px to 56px there and to 52px at 580px.

Chapter padding scales from 48px to 92px. Figures start 25px below preceding content and sit 52px apart. A toolbar wraps controls with 10px row gaps and 20px column gaps. At 640px and below, distribution rows give the plot a second line spanning all columns.

## Elevation & Depth

The branch information and probe accuracy matrices use a light-to-dark sequential scale with numeric endpoints. Plots sit directly on white. Thin rules distinguish adjacent rows. The sticky header uses translucent white and 20px of backdrop blur. A dark translucent veil (#0b102466) separates a data sheet from its source figure.

**Shadow vocabulary**

- Floating strand controls use `0 2px 14px #11132112`.
- The expanded mobile chapter menu uses `0 14px 24px #11141c12`.
- A paper-colored spread (`0 0 0 4px var(--paper)`) clears filaments behind text. Inset lines mark active navigation and selected keys.

## Shapes

Keep the plotting area rectangular. A 1px rule separates tables, figure tools and captions. Circular legend dots echo plotted points. Rounded ends distinguish resource links from square strand controls. Segment corners sit inside a slightly larger group radius. The data sheet has more rounding and a scrollable interior.

## Components

**Cover links.** The solid Paper link and outlined resource links have a minimum height of 44px on desktop. Hover darkens the Paper link to #173fad and turns the outlined links blue. In the header, the compact Paper link is 35px high and turns blue on hover.

**Strand controls.** A white label floats over each task. Hover and selection invert its colors. Selection rotates the cross by 45 degrees and dims the other canvases to 0.065 opacity. Selecting it again restores the full drawing.

**Chapter index.** A short grey rule precedes each link. The current rule grows from 12px to 24px and doubles in thickness. The current label gains weight and turns blue. The open mobile menu marks that chapter with a pale blue background.

**Sequence and model.** A selected finger links the two rows of five positions. Selecting a module, a region of the paper diagram or a feature in the activation map updates the other views while preserving the selected press. The branch map displays the inputs to each temporal convolutional network. The diagram and its hit targets stay fixed as the selection frame moves between modules.

**Figure tools.** A single-choice group places dark text on a pale track. Hover tints a segment and selection turns it ink with white text. The comparison mode uses a blue underline. A native select handles longer lists. Range inputs span their available width beside circular playback buttons. Text actions underline on hover and use muted text when disabled.

**Measurements.** The legend pairs 10px dots with labels. A selected distribution row has a tinted fill and a solid leading rule. Summary plots use a 32px drawing area per row, with 40px for participant dots. Keep the visible summary, statistical unit and source connected to the plot. With `PUBLIC_SHOW_DATA=true`, the View data action opens a sheet with sticky headers, a sticky first column and a CSV download.

**Keyboard and motion.** Keyboard focus uses underlined labels and stronger icon strokes. Outlines on charts mark selected data. The activation tabs move the underline and selection frame over 270ms. The plots slide up to 18px and fade in the direction of the change. Text and figures enter at 20% opacity. Their leading edges ease to full contrast over 28% of the viewport, capped at 380px. The lower rows follow in a soft gradient that recedes as the figure comes into view. The reveal follows scroll position in both directions. Keep the figure geometry fixed and shorten the travel near the footer. Reduced motion skips these effects, wheel transitions and smooth scrolling.

**Chart entrances.** The axes and labels stay in place. Once the plotting area is visible, lines draw across time, radar profiles expand from the origin, and intervals open row by row. Each plot uses its own position, including stacked plots on phones. Reading a value ends the animation immediately. A new entrance requires scrolling the plot completely below the viewport first. Print and reduced motion show the final values directly.

## Do's and Don'ts

### Do:

- **Do** keep the five press columns equal when the viewport narrows.
- **Do** move the distribution plot below its label and statistics at 640px and below.
- **Do** keep keyboard cues distinct from persistent data selections, including with reduced motion.

### Don't:

- **Don't** use the cover gradients as quantitative scales.
- **Don't** apply the data sheet’s 14px corners to inline plots.
- **Don't** hide a measurement’s unit or its source behind a hover interaction.
