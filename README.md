# ADE Section RAG

An end-to-end RAG pipeline that uses **LandingAI's ADE Section API** to produce a hierarchical table of contents for a long document, attaches each chunk's section path to the chunk itself before embedding, and runs section-aware retrieval against the result.

Built to accompany the *Introducing ADE Section* launch. Running example: a 10-K SEC filing.

> ⚠️ **Preview API.** ADE Section is in Preview. It's stable enough to evaluate and integrate against real documents but is not yet hardened for production workloads.

---

## Pipeline

```mermaid
flowchart LR
    PDF([PDF]) --> Parse[ADE Parse]
    Parse -->|anchored Markdown<br/>+ chunks with id| Section[ADE Section]
    Parse --> Join
    Section -->|TOC with<br/>start_reference| Join[Join TOC to chunks]
    Join -->|chunk_id to<br/>ancestor path| Embed[Embed with breadcrumb]
    Embed --> Chroma[(ChromaDB)]
    Chroma --> Query[Section-aware<br/>query]
```

On a 150-page filing, fixed-size chunking slices mid-section and semantic chunking keeps paragraphs coherent but strips away document hierarchy. Section's output preserves both. Each chunk is embedded with its full breadcrumb (`Item 1A. Risk Factors > Supply Chain`), and the `toc_path` is stored as vector-DB metadata so retrieval can filter by Item.

---

## Why this works

A typical analyst question against a 10-K — *"what is the Data Center revenue exposure if export controls tighten?"* — requires pulling the risk described in Item 1A **and** the revenue data reported under Item 7 (MD&A). Fixed-size chunkers scatter both sides of the answer with no structural link. Semantic chunkers keep each side coherent internally but the retriever has no signal that a chunk from 1A is topically related to a chunk from 7.

ADE Section returns a reading-order TOC where every entry carries a `start_reference` that points back at the exact chunk in Parse's output where that section begins. The join step walks the flat TOC and emits `{chunk_id: [ancestor titles…]}` for every chunk in the filing. From there, the breadcrumb is both (a) prepended to the chunk body at embedding time, so the vector encodes the section context, and (b) stored as structured metadata, so queries can be constrained by Item.

---

## Requirements

- Python 3.10+
- LandingAI ADE API key (`LANDINGAI_API_KEY`)
- OpenAI API key for embeddings (`OPENAI_API_KEY`)
- Access to the ADE Section Preview endpoint

```bash
pip install landingai-ade chromadb openai python-dotenv requests
```

---

## Quickstart

```bash
git clone https://github.com/avaxia8/ade-section-rag.git
cd ade-section-rag

export LANDINGAI_API_KEY=...
export OPENAI_API_KEY=...

python section_rag_demo.py path/to/your_document.pdf
```

The script runs three example queries after indexing:

1. **Plain semantic query** — retrieval picks up the TOC path that was prepended to each chunk at embedding time.
2. **Filtered to Item 1A** — `where={"top_level": "Item 1A. Risk Factors"}` constrains retrieval to a single Item.
3. **Filtered to Item 7** — same pattern, different section.

---

## Architecture

The script is six small functions, each a building block of the pipeline:

| # | Function | What it does |
|---|---|---|
| 1 | `run_parse` | Turns the PDF into anchored Markdown + chunks. Each chunk carries `.id`, `.grounding.page`, `.grounding.box`, `.markdown`. |
| 2 | `run_section` | Calls the ADE Section endpoint. Returns a flat reading-order TOC where every entry has `title`, `level`, `section_number`, and `start_reference` (matches the chunk's anchor ID). |
| 3 | `build_chunk_paths` | Walks the flat TOC and returns `{chunk_id: [ancestor titles…]}`. Every chunk inherits the full breadcrumb from Part I down. |
| 4 | `build_rag_docs` | Prepends the breadcrumb to each chunk's text **before embedding**. Stores `toc_path`, `top_level`, and `leaf_section` as vector-DB metadata. |
| 5 | `index_to_chroma` | Persistent ChromaDB with OpenAI `text-embedding-3-small`. |
| 6 | `demo_queries` | Three queries: plain, filtered to Item 1A, filtered to Item 7. |

---

## Shaping the hierarchy with `guidelines`

Section accepts an optional `guidelines` string — plain English that reshapes the returned hierarchy. For 10-Ks, the demo passes:

> *"Treat each Item as a top-level section. Keep each consolidated financial statement as one section, tables intact. Flatten notes to financial statements to two levels."*

No regex. No config files. Change the guideline string and re-run — the TOC comes back reshaped. Good defaults for a few document types:

| Document | Guidelines |
|---|---|
| 10-K / 10-Q | `"Treat each Item as a top-level section."` |
| Credit agreement | `"Treat each numbered article as a top-level section."` |
| Technical spec | `"Create a flat structure, no more than 2 levels deep."` |
| Research paper | `"Separate the abstract and references from the main body."` |

---

## Agent hand-off

`agent_ready_context()` returns the `table_of_contents_md` prepended to the full document Markdown. Hand that single string to an agent as its working context and it can plan against the TOC (*"summarize Item 7"*, *"pull every Risk Factor that mentions China"*) instead of re-reading the whole filing on every question.

---

## Notes & caveats

- **SDK coverage.** ADE Section is in Preview. Depending on the installed `landingai-ade` version, `client.section(...)` may or may not be available. The script prefers the SDK path and falls back to raw HTTP if the method is missing.
- **Chunk ID equivalence.** Section's `start_reference` values are the same anchor IDs embedded in Parse's Markdown (`<a id="…"></a>`) and exposed on Parse chunks as `.id`. The join logic in `build_chunk_paths` depends on that equivalence.
- **Pre-flight.** For production use, render one or two pages and run a diagnostic parse on a sample document before indexing the full set. See the `ade-document-processing:document-workflows` Claude Code skill (Step 0).
- **Secrets.** Keep `LANDINGAI_API_KEY` and `OPENAI_API_KEY` in a `.env` file or your shell environment. The demo loads `.env` automatically via `python-dotenv`.

---

## Files

```
.
├── section_rag_demo.py   # the six-function pipeline
├── README.md             # this file
├── LICENSE               # MIT
└── .gitignore
```

---

## Links

- [ADE Section API reference](https://docs.landing.ai/api-reference/tools/ade-section)
- [LandingAI ADE overview](https://landing.ai)

---

## License

MIT — see [LICENSE](LICENSE).
