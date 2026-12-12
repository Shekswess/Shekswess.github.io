# Loka article imports

Full-page HTML snapshots are kept here for provenance: two retrieved on
2026-10-26, one on 2026-12-08 and one on 2026-12-12, with the date recorded on
each later entry.
Jekyll excludes this underscore-prefixed directory from the published site.
`manifest.json` records the canonical URLs, snapshot SHA-256 hashes, destination
posts, and the original URLs and SHA-256 hashes of all 22 downloaded assets.
The posts are maintained as Markdown in `_posts/`.

## Extraction

Both published pages deliver the article text in server-rendered HTML. No
browser automation, OCR, PDF conversion, or JavaScript rendering is required.
For the technical blog, select `article.content`; for Loka's Webflow blog,
select `.blog-content.w-richtext`. Strip navigation and retain only the article.
Beautiful Soup and Markdownify were used through `uv run --with beautifulsoup4
--with markdownify python` to turn paragraphs, headings, lists, and links into
Markdown. Keep figures as HTML to preserve captions, photo layouts, and the
leaderboard crop. For example, to inspect the extracted AgentCore text:

```sh
uv run --with beautifulsoup4 --with markdownify python - <<'PY'
from pathlib import Path
from bs4 import BeautifulSoup
from markdownify import markdownify
html = Path('_sources/loka-posts/agentcore.html').read_text()
article = BeautifulSoup(html, 'html.parser').select_one('.blog-content.w-richtext')
assert article is not None
print(markdownify(str(article), heading_style='ATX'))
PY
```

The imported copies preserve the published titles, dates (TorchNeuron:
2026-10-13; AgentCore: 2026-10-21, using UTC dates so the CI timezone does not
shift them to the previous day), author credits, source links, and article
prose, with these presentation changes:

- Remove the verbatim duplicated opening paragraph in AgentCore section 1,
  empty zero-width paragraphs, and empty superscript markers.
- Number all 13 AgentCore sources and link each superscript to its source.
- Save all article/cover images locally, remove remote responsive-image URLs,
  and resolve technical-blog links against the original publication URL.
- Retain the original full-size photo and leaderboard image links.
- Add descriptions to AgentCore figures whose source alt text was empty.
- Remove the technical blog's generated heading-anchor widgets and allow
  ordinary figures to scale without distorting their aspect ratios.

## Validation

From the repository root:

```sh
JEKYLL_ENV=production bundle exec jekyll build --destination /tmp/personal-blog-preview
python3 -m http.server 8765 --bind 127.0.0.1 --directory /tmp/personal-blog-preview
```

Open `/celebrating-the-release-of-torchneuron.html`,
`/agentcore-memory-is-all-you-need.html`, `/when-are-nims-faster.html` and
`/four-hours-to-frontier.html`. The
homepage, archive, and feed pick up the posts automatically. The import was checked for source-paragraph
coverage, local image and link targets, citation anchors, asset hashes, and
exclusion of `_sources/` from the output. Desktop and mobile previews were
inspected in the browser.

## December 2026 cover refresh

[`covers.json`](covers.json) maps the personal posts to their Loka articles
and cover images. The WebP files under `assets/images/loka-covers/` are the
1600 × 900 covers served in the article headers on December 8, 2026.
The October snapshots and assets recorded in `manifest.json` are retained for
provenance.

## When Are NIMs Faster?

The [personal post](../../_posts/2026-11-24-when-are-nims-faster.md) is a
full import of the [published Loka article](https://techblog.loka.com/when-are-nims-faster/)
from the `when-are-nims-faster.html` snapshot taken on 2026-12-08. Select
`article.content`, as for the other technical-blog page. The prose, headings,
tables, figure captions and all 20 references are reproduced verbatim, including
the subtitle from the page header. The cover source and hash are also recorded
in [`covers.json`](covers.json), and the four article assets under
`assets/images/when-are-nims-faster/` are the published GIF animations and their
static WebP posters, unchanged. Presentation changes:

- Drop the site chrome: the table of contents, heading-anchor widgets, the sort
  and unit `<select>` controls and the figure-zoom dialogs with their scripts.
- Keep both animated figures as `<picture>` elements that serve the GIF when
  `prefers-reduced-motion` is not set and the still WebP otherwise, each linking
  to the full-size GIF, matching the TorchNeuron import.
- Rebuild the article's four bar figures with native `<meter>` and CSS track
  elements styled in `assets/css/main.scss`, keeping the source values, labels
  and captions and stating each chart's scale in the caption, since the scale
  axis is not reproduced.
- Keep the stage-time figure as a table with inline bars, and the traffic and
  cost table inside its `<details>` disclosure.

## Four Hours to Frontier

The [personal post](../../_posts/2026-12-10-four-hours-to-frontier.md) is a full
import of the [published Loka technical report](https://techblog.loka.com/trainium-frontier-challenge/)
from the `trainium-frontier-challenge.html` snapshot taken on 2026-12-12. Select
`article.content`, as for the other technical-blog pages. The prose, headings,
tables, figure captions, inline citation markers and all 25 references are
reproduced verbatim, including the subtitle and abstract from the page header.
The twelve figures are the published ones, markup and behaviour included, not
rebuilt stand-ins: the ten CSS/SVG research plates, the two canvas charts and
the embedded experiment workspace all work here as they do on the Loka page.
A coverage check compares every source `p/li/h2/h3/td/th/figcaption/summary/
option/legend/label/desc/title/text/output` string against the built page;
1,523 strings matched with none missing.

Because the figures are the published markup, their styles and scripts come
with them:

- [`assets/css/trainium-frontier.css`](../../assets/css/trainium-frontier.css)
  is the article's own stylesheet, vendored from
  `/_astro/trainium-frontier-challenge.DZhZXfQq.css`. The markup keeps its
  `data-astro-cid-*` attributes because that build output selects on them; the
  two must stay in step.
- [`assets/js/trainium-frontier.js`](../../assets/js/trainium-frontier.js) holds
  the four inline module scripts from the page, each wrapped in a guard that
  returns when its plate is absent.
- The four canvas figures are drawn by Chart.js. Loka's own chart bundle hard-codes
  its palette, so instead [`assets/js/lib/chart.umd.js`](../../assets/js/lib/chart.umd.js)
  is stock Chart.js 4.5.0 (MIT, 208 KB) and
  [`assets/js/trainium-frontier-charts.js`](../../assets/js/trainium-frontier-charts.js)
  builds the charts from the article's own spec JSON and `data-bars` payloads.
- Both are loaded for this post alone through the layout's `custom_js` hook and
  a matching `custom_css` hook added to `_includes/head.html`.

The only deliberate difference from the published figures is colour. Loka's
plates are cobalt, teal and gold on ivory; this site has ink and paper:

- The stylesheet's ten `--plate-*` tokens are redefined against `--ink` and
  `--paper`, so the plates follow the site's light and dark palette. Loka's
  separate dark-theme token block is dropped as redundant, and three colours
  that bypassed the tokens (the two leaderboard rank badges) are mapped too.
- The five optimization categories in the experiment-impact plate become five
  ink tints, declared once as `--impact-*` and read by both the legend swatches
  and the canvas bars so the two cannot drift.
- In the charts, series separate by ink tint, fill and dash instead of hue: the
  MoE-probe lines by dash and point style, the leaderboard's Loka entry by a
  filled point against hollow ones.
- Tints are mixed in JavaScript from the plate's resolved colours rather than
  read from the custom properties, because an unregistered custom property
  resolves to its token text, not to a colour a canvas can use.

Everything else is dropped site chrome: the table of contents, the heading-anchor
widgets and the trailing "Cite this work" widget, whose BibTeX duplicates the
article's own Citation section. The jargon callout renders as a blockquote.

Verified on 2026-12-12 with headless Chrome against the production build: all
five canvases draw, the training-frontier budget and score selects switch views,
the checkpoint slider updates its live description, the host-memory mode radios
and the agent role tabs switch panels, and there are no console errors in either
light or dark mode. The plates degrade to their tables and captions without
JavaScript, as they do on the published page.
