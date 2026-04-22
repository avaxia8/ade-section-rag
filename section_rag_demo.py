"""
ADE Section + RAG workflow demo.

End-to-end pipeline for retrieval on a long enterprise document (default
example: NVIDIA's Fiscal 2026 10-K). Each chunk is embedded with its
hierarchical table-of-contents path prepended, so retrieval carries the
section-of-origin signal that fixed-size and semantic chunking both lose.

    PDF  ──►  ADE Parse           (anchored Markdown + chunks with .id)
         ──►  ADE Section         (TOC; each entry has start_reference = chunk.id)
         ──►  Join TOC → chunks   (chunk_id → ancestor section path)
         ──►  Embed with context  (prepend "Item 1A > Risk Factors" to chunk body)
         ──►  ChromaDB            (with toc_path metadata for filtered queries)
         ──►  Query               (plain + section-filtered examples)

Pattern credit: builds on the `ade-document-processing:document-workflows`
skill's RAG building blocks (parse → chunks → embeddings → ChromaDB). The new
piece is Step 2 (Section) and the join in Step 3.

Run:
    pip install landingai-ade chromadb openai python-dotenv requests
    export LANDINGAI_API_KEY=...
    export OPENAI_API_KEY=...
    python section_rag_demo.py path/to/nvidia_10k_fy2026.pdf

Pre-flight (recommended, not automated here):
    See `ade-document-processing:document-workflows` skill, Step 0.
    Render 1-2 pages and run a diagnostic parse to confirm heading format
    and chunk layout before embedding a full document.
"""

from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from landingai_ade import LandingAIADE

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PDF_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nvidia_10k_fy2026.pdf")
OUTPUT_DIR = Path("./ade_out")
CHROMA_DIR = Path("./chroma_section_demo")
COLLECTION_NAME = "nvidia_10k_sections"
EMBEDDING_MODEL = "text-embedding-3-small"

SECTION_ENDPOINT = "https://api.va.landing.ai/v1/ade/section"

# Optional: shape the TOC for consistent filings
GUIDELINES = (
    "Treat each Item as a top-level section. "
    "Keep each consolidated financial statement as one section, tables intact. "
    "Flatten notes to financial statements to two levels."
)

ANCHOR_RE = re.compile(r"<a id='[^']*'>\s*</a>")


# ---------------------------------------------------------------------------
# Step 1. Parse
# ---------------------------------------------------------------------------
def run_parse(pdf_path: Path, client: LandingAIADE) -> Any:
    """Parse the PDF. Returns a ParseResponse with .markdown and .chunks.

    Each chunk has:
        ch.id              — anchor ID, matches Section's start_reference
        ch.markdown        — chunk body (starts with "<a id='...'></a>")
        ch.type            — "text" | "table" | "figure" | "marginalia" | ...
        ch.grounding.page  — 1-indexed page number
        ch.grounding.box   — normalized bounding box (left/top/right/bottom)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return client.parse(document=pdf_path, save_to=str(OUTPUT_DIR))


# ---------------------------------------------------------------------------
# Step 2. Section (Preview)
# ---------------------------------------------------------------------------
def run_section(
    markdown: str,
    client: LandingAIADE,
    guidelines: str | None = None,
) -> dict:
    """Return the Section response as a dict.

    Response shape:
        {
            "table_of_contents": [
                {"title": ..., "level": 1, "section_number": "1",
                 "start_reference": "<chunk_id>"},
                ...
            ],
            "table_of_contents_md": "- [Introduction](#uuid_a1)\\n- ...",
            "metadata": {"duration_ms": ..., "credit_usage": ..., ...},
        }

    Prefers the SDK method `client.section(...)` when present. Falls back to
    raw HTTP since Section is in Preview and SDK support may lag.
    """
    if hasattr(client, "section"):
        kwargs: dict[str, Any] = {"markdown": io.BytesIO(markdown.encode("utf-8"))}
        if guidelines:
            kwargs["guidelines"] = guidelines
        return client.section(**kwargs).model_dump()

    api_key = os.environ["LANDINGAI_API_KEY"]
    files = {"markdown": ("parsed.md", markdown)}
    data = {"guidelines": guidelines} if guidelines else {}
    resp = requests.post(
        SECTION_ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}"},
        files=files,
        data=data,
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Step 3. Join TOC → chunks (build chunk_id → ancestor path)
# ---------------------------------------------------------------------------
def build_chunk_paths(
    toc: list[dict],
    chunks: list[Any],
) -> dict[str, list[str]]:
    """Map every chunk.id to the list of ancestor section titles above it.

    Walks the flat TOC in reading order, maintaining a stack keyed by the
    `level` field. Each chunk inherits the path of the most recent TOC entry
    whose start_reference points at an earlier chunk.

    Example return:
        {
            "chunk_uuid_a1": ["Part I", "Item 1. Business"],
            "chunk_uuid_a2": ["Part I", "Item 1A. Risk Factors"],
            "chunk_uuid_b1": ["Part II", "Item 7. MD&A", "Data Center"],
        }
    """
    chunk_idx_by_id = {ch.id: i for i, ch in enumerate(chunks) if getattr(ch, "id", None)}

    # (chunk_index, entry) in reading order
    entry_starts = sorted(
        (chunk_idx_by_id[e["start_reference"]], e)
        for e in toc
        if e["start_reference"] in chunk_idx_by_id
    )

    chunk_path: dict[str, list[str]] = {}
    hierarchy: list[dict] = []  # active ancestor stack
    entry_ptr = 0

    for i, ch in enumerate(chunks):
        # Advance past any TOC entries that start at this chunk
        while entry_ptr < len(entry_starts) and entry_starts[entry_ptr][0] == i:
            entry = entry_starts[entry_ptr][1]
            # Pop the stack until we find a shallower parent
            while hierarchy and hierarchy[-1]["level"] >= entry["level"]:
                hierarchy.pop()
            hierarchy.append(entry)
            entry_ptr += 1
        chunk_path[ch.id] = [e["title"] for e in hierarchy]

    return chunk_path


# ---------------------------------------------------------------------------
# Step 4. Build embedding documents (prepend TOC path to each chunk body)
# ---------------------------------------------------------------------------
def build_rag_docs(
    chunks: list[Any],
    chunk_paths: dict[str, list[str]],
    source_name: str,
) -> list[dict]:
    """Return a list of {id, text_for_embedding, body, metadata} dicts.

    The TOC path is prepended to each chunk's text *before* embedding so
    retrieval picks up the section-of-origin signal. That's the lever ADE
    Section gives you on top of plain chunk-level embeddings.
    """
    docs: list[dict] = []
    for ch in chunks:
        body = ANCHOR_RE.sub("", ch.markdown).strip()
        if not body:
            continue
        path = chunk_paths.get(ch.id, [])
        breadcrumb = " > ".join(path) if path else "(top level)"
        docs.append(
            {
                "id": ch.id,
                "text_for_embedding": f"[{breadcrumb}]\n{body}",
                "body": body,
                "metadata": {
                    "source": source_name,
                    "chunk_type": getattr(ch, "type", ""),
                    "page": ch.grounding.page,
                    "toc_path": " > ".join(path),
                    "top_level": path[0] if path else "",
                    "leaf_section": path[-1] if path else "",
                },
            }
        )
    return docs


# ---------------------------------------------------------------------------
# Step 5. Store in ChromaDB
# ---------------------------------------------------------------------------
def index_to_chroma(docs: list[dict]) -> Any:
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedder = OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name=EMBEDDING_MODEL,
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedder,
    )
    collection.upsert(
        ids=[d["id"] for d in docs],
        documents=[d["text_for_embedding"] for d in docs],
        metadatas=[d["metadata"] for d in docs],
    )
    return collection


# ---------------------------------------------------------------------------
# Step 6. Query
# ---------------------------------------------------------------------------
def show_hits(title: str, hits: dict, limit: int = 5) -> None:
    print(f"\n--- {title} ---")
    for meta, doc in zip(hits["metadatas"][0][:limit], hits["documents"][0][:limit]):
        path = meta.get("toc_path") or "(top level)"
        page = meta.get("page", "?")
        snippet = doc.replace("\n", " ")[:220]
        print(f"[{path}]  (page {page})\n  {snippet}...\n")


def demo_queries(collection: Any) -> None:
    # (a) Plain retrieval — embeddings pick up the TOC path automatically
    q1 = "What is the Data Center revenue exposure if U.S. export controls tighten?"
    hits = collection.query(query_texts=[q1], n_results=5)
    show_hits(f"Plain query: {q1}", hits)

    # (b) Metadata-filtered retrieval — constrain to Item 1A Risk Factors
    q2 = "Supply chain and regulatory risks mentioning China"
    hits = collection.query(
        query_texts=[q2],
        n_results=5,
        where={"top_level": "Item 1A. Risk Factors"},
    )
    show_hits(f"Filtered to Item 1A: {q2}", hits)

    # (c) Metadata-filtered retrieval — revenue context from Item 7 MD&A only
    q3 = "Data Center segment revenue and geographic breakdown"
    hits = collection.query(
        query_texts=[q3],
        n_results=5,
        where={"top_level": "Item 7. MD&A"},
    )
    show_hits(f"Filtered to Item 7: {q3}", hits)


# ---------------------------------------------------------------------------
# Agent hand-off pattern (optional)
# ---------------------------------------------------------------------------
def agent_ready_context(parse_result: Any, section_result: dict) -> str:
    """Prepend the Markdown TOC to the full document text.

    Hand this string to an agent as its working context. The agent can plan
    against the TOC ("summarize Item 7", "walk every Risk Factor that mentions
    China") instead of re-reading the whole filing on every question.
    """
    return section_result["table_of_contents_md"] + "\n\n---\n\n" + parse_result.markdown


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not PDF_PATH.exists():
        sys.exit(f"PDF not found: {PDF_PATH}")

    client = LandingAIADE()

    print(f"[1/5] Parsing {PDF_PATH.name}...")
    parse_result = run_parse(PDF_PATH, client)
    print(f"      {len(parse_result.chunks)} chunks, "
          f"{parse_result.metadata.page_count} pages")

    print("[2/5] Sectioning (Preview) with guidelines...")
    section_result = run_section(
        parse_result.markdown, client, guidelines=GUIDELINES,
    )
    toc = section_result["table_of_contents"]
    print(f"      {len(toc)} TOC entries, "
          f"{section_result['metadata'].get('duration_ms', '?')}ms")
    print(f"      top-level: {[e['title'] for e in toc if e['level'] == 1][:6]}")

    print("[3/5] Joining TOC paths to chunks...")
    chunk_paths = build_chunk_paths(toc, parse_result.chunks)
    matched = sum(1 for p in chunk_paths.values() if p)
    print(f"      {matched}/{len(chunk_paths)} chunks mapped to a section")

    print("[4/5] Building embedding docs with breadcrumbs...")
    docs = build_rag_docs(parse_result.chunks, chunk_paths, PDF_PATH.name)
    print(f"      {len(docs)} non-empty chunks queued for embedding")

    print("[5/5] Indexing to ChromaDB + running demo queries...")
    collection = index_to_chroma(docs)
    demo_queries(collection)

    # Agent hand-off is a single-line transformation, not shown in prints.
    # ctx = agent_ready_context(parse_result, section_result)


if __name__ == "__main__":
    main()
