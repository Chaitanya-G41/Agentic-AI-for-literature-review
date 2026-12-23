# Literature review project improvement plan

Working branch: `research/evidence-grounding`. This plan is for local development. Each phase ends with a small, reproducible example and a review of the diff before the next phase starts.

## 1. Preserve paper identity from ingestion to citation

Start here because corpus membership, comparison rows and diagram links all depend on identity. A DOI is optional bibliographic metadata. A paper needs a stable internal identifier even when the PDF has neither a DOI nor an arXiv ID.

**Observed.** In the eight-paper active review previously audited, all eight parsed records had IDs. Six extracted records contained `N/A`. In `src/agents/extraction.py`, a nonempty model-supplied string takes precedence over the parsed ID. In `server.py`, uploads take the filename prefix before the first underscore as their ID. Two distinct files can therefore receive the same identifier.

**Change.** Preserve existing valid ingestion IDs. Assign new unidentified uploads a persistent local ID and use a content digest to recognize repeat uploads. Store title, authors, year, DOI and arXiv ID separately. Carry the internal ID through extraction, summaries, memory, comparison rows, references and diagram links. Display available bibliographic details with a resolvable local citation. For old records, preview repairs using unambiguous source-to-record matches and flag conflicts for review.

**Acceptance.** Use an arXiv paper and two different PDFs named with the same prefix, one without a DOI. A repeated upload gets the same ID, different PDFs remain distinct, and every comparison row and reference resolves to the correct paper after reload. Include a legacy record with a model-supplied `N/A`.

## 2. Let the user build one corpus from both sources

Implemented locally on the working branch. Search and upload now add papers to the shared selection in both ingestion screens. A separate Generate action uses that selection. Review membership is saved atomically under a file lock, and the topic survives imports. Remove and Start new review retain PDFs locally. Changed membership or topic invalidates generated comparison, gap, report and diagram files.

Exact duplicate PDF bytes keep one paper with both source references. A differing arXiv version requires confirmation. Failed downloads are reported and cannot create placeholder PDFs. Empty selections remain empty through API reloads and pipeline entry points.

Verification covered both import orders, concurrent uploads, duplicate sources, version confirmation, partial failures, HTTP selection changes, PDF access and report input scope. The combined unittest suites passed 26 tests. The frontend production build passed. External arXiv retrieval and browser clicks were not exercised in these automated checks.

**Observed.** The ingestion drawer calls `/api/clear-corpus` before downloading an arXiv selection. The download handler also deletes PDFs outside the selection and replaces the active list. Uploads append an ID but overwrite the review query with “Custom Uploaded Corpus.” Changing only the tabs would leave the data-loss behavior in place.

**Change.** Keep search and upload as two ways to add papers to a single editable list. Show title, source and inclusion status. Preserve the topic. Make removing a paper a membership change and make starting a new review an explicit action. Update membership only after a successful import. Merge concurrent additions safely. Keep exact duplicates once, retain both source references, and ask the user about uncertain matches such as different paper versions. All agents should consume the same saved selection.

**Acceptance.** Add uploads then arXiv papers, repeat in reverse order, remove one, reload and generate a comparison. The topic and selected IDs agree across the UI, extraction and report. A failed download must preserve earlier selections and be visible to the user.


## 3. Improve relevance screening against examples we can judge

**Phase 3 result.** A frozen local benchmark compares the previous scorer, BM25, MiniLM embeddings and BM25 plus MiniLM reciprocal-rank fusion on one development query and three held-out queries. The hybrid ranked all six labelled relevant papers in the first three results across held-out queries. BM25 remains the offline fallback when the local encoder is unavailable. Recency defaults to zero and can be enabled explicitly. Both ingestion screens preselect only Include decisions.

**Reproduction.** Run `python -B tests/benchmark_screening.py`. The benchmark reports precision and recall at cutoffs, plus median warm CPU latency. Model loading is excluded from the timing. Live retrieval recall and independent reviewer agreement remain future evaluation work.

## 4. Diagnose diagram failures and verify the comparison matrix

**Observed.** The opened monograph contains a Mermaid diagnostic stating that no coherent multi-paper theme was found. Missing IDs are a confirmed citation defect. Insufficient shared evidence and Mermaid rendering are separate possible causes of a missing chart.

**Change.** Trace one example from selected IDs through evidence, comparison rows, diagram data, generated Mermaid and browser rendering. Validate node IDs independently of display labels. Show a specific explanation if there is insufficient evidence. Remove paper-specific benchmark assignments and the unconditional performance claim in `src/agents/comparative.py`; derive comparisons from the selected papers' evidence.

**Acceptance.** Two local papers without DOIs sharing a documented limitation produce a linked diagram when the relevant evidence is available. Two unrelated papers produce an explanation. Test repeated titles, missing metadata, punctuation, and a review with no reported benchmarks. Check the rendered diagram as well as the generated text.

**Phase 4 result.** The deterministic comparison matrix now attributes benchmarks from each selected summary. Cross-paper gap links use distinct paper IDs and recorded limitation excerpts. When only individual findings qualify, the chart explains the missing cross-paper link. Regression fixtures cover a familiar arXiv ID with no benchmark, local IDs, repeated titles, punctuation and missing metadata. Both shared and independent evidence charts rendered as SVGs in headless Edge using the installed frontend Mermaid bundle.

## 5. Clean the repository after checking ownership and dependencies

**Audit first.** Inventory tracked, ignored and untracked files separately. Group exact duplicates by byte digest, then inspect references, launch scripts and Git history before proposing removals. Five tracked paths currently match `__pycache__`. Check whether both frontend directories have active entry points. Parsed documents, schemas and summaries serve different pipeline stages even when their filenames share a paper ID.

**Review artifact.** Produce a table of path, reason, references, proposed action and recovery method. Start with generated bytecode and ignore rules. Preserve current work, uploaded PDFs and unique generated data. Review proposed deletions before applying them in a separate change.

**Acceptance.** From a clean checkout, launch the supported frontend and backend and complete a mixed-corpus review using disposable test data. Check that the tests do not write into the user's live report directory.
