# Search UI design principles for BIDS-Eye

Researched 2026-11-13 for the frontend redesign (move away from the Scholar Labs look: chat bubbles, Google Sans, Google blue).
Evidence labels: **[S]** peer-reviewed study or primary guideline · **[G]** expert/practitioner guidance · **[O]** opinion or inference.

## Status against the redesign of 2026-11-13

| Recommendation | Status |
|---|---|
| Rule-separated list rows, not cards | Done |
| Facts column in fixed order (accession, subjects, groups, ages, sex, BIDS) | Done; counts only when the participant list is complete (< 50, the API cap) |
| Accession IDs in a monospace font | Done (IBM Plex Mono) |
| Query as heading, no chat bubbles | Done |
| Snippet column held to ~65–75 characters per line | Done by the two-column row on desktop |
| Inputs and controls at 3:1 contrast, 24px targets | Done for the search box and history delete button |
| Parsed query as editable chips | Partly: chips read from the generated SQL (`services/query_filters.py`) can be removed and restored via `/query/refine` (no LLM, not rate-limited). Changing a chip's value (≥ 40 → ≥ 30) is not done |
| Snippet = the README sentence that matched, terms highlighted, click to expand | Not done; needs `ts_headline` or similar in the backend |
| Per-row "Matched / Not checked / Doesn't match" line | Partly: uncertain-tier rows show "Probably relevant: <reason>"; confirmed rows show nothing |
| Modalities and tasks in the facts column | Not done; not in the API |
| Per-group counts for datasets with ≥ 50 participants | Not done; needs server-side aggregation |

## 1. The results page

- **[S] The result row decides the click.** "Even the most relevant document is unlikely to be selected if the title is uninformative or misleading" (Hearst, *Search User Interfaces* ch. 5, <https://searchuserinterfaces.com/book/sui_ch5_retrieval_results.html>). OpenNeuro titles are often vague, so the facts column carries the decision and should show the attributes the query asked about.
- **[S] Query-biased snippets beat leading sentences.** Tombros & Sanderson (1998): better precision/recall and fewer needless full-text views. Highlighting query terms "is repeatedly found useful" (Hearst ch. 5). → Show the README sentence that matched, not its opening.
- **[S] Snippet length.** Longer snippets help research tasks but raise click appeal without improving judgement (Cutrell & Guan 2007; Maxwell et al., SIGIR 2017, <https://marksanderson.org/publications/my_papers/sigir2017b.pdf>). Expand-on-click is preferred; expand-on-hover is disruptive (Paek et al. 2004). → 2–3 lines, click to expand.
- **[S] Don't show relevance scores**; they "fell out of favor" because users gain little (Hearst ch. 5). → Name what is missing instead of showing a percentage.
- **[S] Attention concentrates at the top** (≈43/15/10% of clicks on results 1–3, Joachims et al. 2005). A Google test of 30 vs 10 results per page cut traffic ~20% through slower pages. → 10–20 rows per page; ranking and speed matter more than page size.
- **[G] Lists scan better than cards** because element positions are fixed (NN/g, <https://www.nngroup.com/articles/cards-component/>, <https://www.nngroup.com/articles/data-tables/>).
- **[G] Information scent / first two words** (NN/g, <https://www.nngroup.com/articles/information-scent/>, <https://www.nngroup.com/articles/first-2-words-a-signal-for-scanning/>). **[O]** Consider value-first facts ("42 PD · 4 control").
- **[G] Line length 50–75 characters** (Baymard, <https://baymard.com/blog/line-length-readability>).

## 2. What researchers need to judge a dataset

- **[S] Koesten et al., CHI 2017** (doi:10.1145/3025453.3025838): 20 practitioners judge datasets on relevance, usability and quality.
- **[S] Koesten et al., IJHCS 2020** (<https://arxiv.org/abs/1810.12423>; n=69 diary + n=80 summaries).
  - Selection attributes:
    - Relevance: scope, granularity, basic statistics.
    - Usability: format, size, documentation, licence.
    - Quality: provenance, completeness and missing values, methodology.
  - Summary template, in order:
    1. One-line description.
    2. Structure and size.
    3. Key variables with value ranges.
    4. Then provenance and quality caveats.
  - They recommend naming missing values explicitly, and supporting comparison across datasets.
  - Maps onto the row:
    - title → description
    - N / groups / ages / sex → basic statistics and value ranges
    - BIDS version, and later modalities → structure
    - authors and institutions → provenance
    - "ages not recorded" → missingness
- **[S] Zhao, Meroño-Peñuela & Simperl 2024** (<https://arxiv.org/html/2403.15861v2>; think-aloud, n=19).
  - Metadata-heavy previews caused reading fatigue.
  - Users looked first at title, recency and data type, and cared more about content than publisher.
  - Truncated titles annoyed them, as did filters that reset when the query changed (47%).
  - Their prototypes mark per dataset whether it meets each user criterion. → This is the precedent for the uncertain tier.
- **[S] Russell & Dugall, HDSR 2024** (<https://doi.org/10.1162/99608f92.4c3e11ca>): Google Dataset Search users struggled to form a mental model of the tool. → Show how the query was interpreted.
- **[S] Chapman et al., VLDB J 2020** (<https://arxiv.org/abs/1901.00735>): survey; background only.
- **[G] Neuroimaging specifically.**
  - Researchers screen on N, modality, diagnosis, age range, domain and species (Stanford reproducibility page on OpenNeuro search, <https://reproducibility.stanford.edu/index.html@p=921.html>).
  - OpenNeuro's advanced facets include age range, subject count, diagnosis, modality, task, sex and species.
  - → Modality and task are the largest gap in the row.

## 3. Explaining matches, uncertainty, and the LLM's reading of the query

- **[S] Ramos & Eickhoff, SIGIR 2020** (doi:10.1145/3397271.3401279): "even simplistic explanations" of why a result matched improved transparency, trust and efficiency. → A line per row such as "Matched: Parkinson's (diagnosis), N ≥ 40 ✓".
- **[S] TileBars** (Hearst, CHI '95): per-result display of which query terms matched. The classic precedent.
- **[G] Google's "Missing: ~~term~~"** line marks partial matches inline, with a one-click fix. **[O]** Best pattern for the uncertain tier:
  - Per row: "Not checked: ages not recorded" or "Doesn't match: adolescents (ages 22–45)".
  - Mark it with an icon as well as colour (WCAG 1.4.1).
  - Keep the tier under its own labelled divider.
- **[G] Microsoft's Guidelines for Human-AI Interaction** (Amershi et al., CHI 2019):
  - G2: make clear how well the system can do what it does.
  - G9: support efficient correction.
  - G11: make clear why the system did what it did.
- **[G] PAIR Guidebook**, "Explainability + Trust": aim for calibrated trust, not maximum trust.
- **[G] Show the parsed query as editable chips.**
  - Precedents:
    - Natural Language Filter pattern: <https://aiuxplayground.com/pattern/nl-filter>
    - Langfuse "Ask AI" filter bar, 2026
    - Vertex AI Search, which separates hard and soft extracted filters
  - For BIDS-Eye:
    - Chips under the heading, e.g. "Diagnosis: Parkinson's", "Participants ≥ 40", "Text: resting-state".
    - Each chip can be removed or edited.
    - Edits re-run the SQL without the LLM, ideally without spending a daily search.
    - Mark full-text matches as looser than structured filters.
- **[G] NN/g on AI search** (7–9 users each; <https://www.nngroup.com/articles/ai-search-infoseeking/>):
  - Users return to classic search when they want control and confidence.
  - Chat threads make earlier results hard to find again.
  - → Never let the LLM generate dataset facts; show only database values.

## 4. Facets and refinement

- **[S] Hearst ch. 8** (<https://searchuserinterfaces.com/book/sui_ch8_navigation_and_search.html>):
  - Faceted navigation is the de facto standard.
  - Show counts per facet value to avoid zero-result dead ends.
  - Show each selected facet as its own removable element.
  - Flamenco study: 91% preferred faceted search overall (n=32).
- **[G] NN/g** (<https://www.nngroup.com/articles/applying-filters/>): interactive filters suit exploring; batch filters with an Apply button suit users with clear criteria.
- **[O] For BIDS-Eye now:**
  - A chip row under the query heading, not a sidebar. Users arrive with criteria, and there are only ~5 structured fields.
  - Add "Ages recorded (54)"-style chips with counts, to narrow to the certain tier.
  - Keep filters when the query text changes.
  - Revisit a sidebar once modality and task exist.

## 5. Typography, contrast, identity

- **[S] Serif vs sans on screen:** no consistent legibility difference (PeerJ CS 2022, <https://peerj.com/articles/cs-1139>). Choose for tone. Serif for headings is fine; keep the dense facts in Sans or Mono.
- **[S] IBM Plex figures** (checked on the TeX Live font files; the Google Fonts subset was not confirmed):
  - Plex Sans and Serif have no `tnum` feature, but their default digits are all the same width (600 units), so they are already tabular and numbers line up.
  - Avoid `onum` (old-style figures) in the facts column.
  - Plex Mono, or the `zero` feature, keeps 0 and O apart in accession IDs.
- **[S] WCAG 2.2:**
  - 1.4.3: text contrast 4.5:1.
  - 1.4.11: control boundaries 3:1.
  - 2.5.8 (new): targets at least 24×24 px.
  - 2.4.11 (new): focus must not be hidden behind sticky bars.
  - 1.4.1: don't use colour alone.
- **Contrast of the current tokens:**
  - `muted-soft` passes on `surface` (4.68:1) but fails on `panel-soft` (4.29), `accent-soft` (4.14) and `warn-bg` (4.36). Don't use it for text on tinted fills.
  - `border` (1.27:1) and `border-strong` (1.58:1) are decorative only.
  - Inputs now use `border-input` (3.56:1).
- **[O] Identity:**
  - The derivative giveaways were Google Sans, Google blue, pill search bars, and blue-title-over-green-URL rows.
  - The facts column is the main differentiator: it reads as a data catalogue, not a web search results page.
  - Keep a modest type scale.

## 6. Exemplars

- **Elicit:** results as a table of columns; clicking a cell shows the supporting quotes. → Precedent for "where does this fact come from" (participants.tsv).
- **Consensus:** a per-paper Study Snapshot (population, methods, N, outcome). Its summary meter is criticised for vote counting. Copy the snapshot; skip summary meters.
- **Semantic Scholar:** a one-sentence TLDR under each title. Label it as AI-generated if adopted.
- **Hugging Face Datasets:** compact rows (modality, size, update time, downloads) with combinable filters.
- **Kaggle:** a usability score built from metadata completeness. An explicit "ages/sex recorded" mark is the more honest version.
- **DANDI Archive:** the closest neuroscience peer; title and subject count per dandiset, metadata search.
- **OpenNeuro:** has advanced facets but weak keyword search (<https://neurostars.org/t/dysfunctional-search-feature-in-openneuro-website/4983>).
- **Our World in Data** (Nov 2025): result content adapts to what the query asked for. → E.g. emphasise ages when the query has an age constraint.

## Not verified

- Full recommendation lists in Koesten 2017 and Russell & Dugall 2024 (pages returned 403).
- Live OpenNeuro filter labels.
- Visual layouts of the Semantic Scholar, Kaggle and Hugging Face result rows.
- The Material 3 chip spec.
- No controlled study compares lists with cards.
- The Google "Missing:" feature is documented only by third parties.
