# Project website

Static project website for Poker AI Bot (STAT 3654, Virginia Tech, Fall 2026, Team 1).

## What is here

Plain HTML and one stylesheet. No build step, no JavaScript, no external fonts or CDNs, so it works offline. All links are relative, so it also works under a GitHub Pages project path such as `/PokerBot/`.

| File | Page |
|---|---|
| `index.html` | Overview: problem, pipeline diagram, key facts, related-work placeholder |
| `data.html` | Data source, eligibility rules, splits, known-card limitation |
| `methodology.html` | Preprocessing, encoding, model, masking, training, evaluation, inference |
| `results.html` | Preliminary verification-run results, caveats, conclusion and future work |
| `ethics.html` | Ethics and responsible use |
| `demo.html` | Planned web demo (placeholder) and terminal play |
| `team.html` | Members, course details, links |
| `assets/style.css` | Shared styles (light/dark, print) |
| `assets/favicon.svg` | Site icon |
| `.nojekyll` | Tells GitHub Pages to serve files as-is |

The header, nav and footer are repeated in each page. If you change one, change all seven.

## Preview locally

```sh
cd website && python3 -m http.server 8000
```

Then open http://localhost:8000/.

## Open TODOs

Missing information is marked in the pages as a highlighted `<mark class="todo">[TODO: ...]</mark>`. Find them with `grep -n 'class="todo"' website/*.html`.

| Page | TODOs |
|---|---:|
| `index.html` | 1 (related work and citations) |
| `data.html` | 3 (final dataset size, license/anonymization, data visualizations) |
| `methodology.html` | 0 |
| `results.html` | 8 (final results, metrics, loss curves, baselines, pros/cons, play evaluation, figure, conclusion) |
| `ethics.html` | 3 (site policy citations, release/licensing decision, license/anonymization), plus one `[TODO]` shown as an example in the Transparency section |
| `demo.html` | 2 (live demo URL, screenshot) |
| `team.html` | 8 (3 contribution percentages, roles, repo access, paper, slides, demo link) |

## Publishing with GitHub Pages

GitHub's Pages settings only let a branch deploy serve from `/` (root) or `/docs`, not from `/website`. Two options:

**(a) GitHub Actions (keeps the `website/` folder).** In Settings > Pages, set Source to "GitHub Actions", then add a workflow such as `.github/workflows/pages.yml` (not included in this change):

```yaml
name: Deploy website
on:
  push:
    branches: [main]
    paths: ["website/**"]
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: website
      - id: deployment
        uses: actions/deploy-pages@v4
```

**(b) Move to `/docs`.** Copy or move the contents of `website/` into `docs/` and choose "Deploy from a branch", folder `/docs`. Note that `docs/` already holds project documentation, so the site files would sit next to it.

Before enabling Pages, keep in mind:

- The repository is private. Pages for private repositories requires a GitHub plan that supports it.
- A Pages site is public on the internet even when the repository is private. The team should decide whether that is acceptable.
