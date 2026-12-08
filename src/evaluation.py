"""Local, reviewable RAG retrieval and answer evaluation utilities."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.chunker import CodeChunk, CodeChunker
from src.parser import CodeParser
from src.retriever import RetrievalResult

DEFAULT_K_VALUES = (1, 3, 5)
METHODS = ("Existing retrieval", "AST-aware chunking", "MMR retrieval", "Hybrid retrieval")


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _validate_k(k)
    relevant_ids = set(relevant)
    return sum(cid in relevant_ids for cid in retrieved[:k]) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _validate_k(k)
    relevant_ids = set(relevant)
    if not relevant_ids:
        return 0.0
    return sum(cid in relevant_ids for cid in retrieved[:k]) / len(relevant_ids)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    relevant_ids = set(relevant)
    for rank, chunk_id in enumerate(retrieved, 1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer.")


def response_time_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"average": None, "median": None, "p95": None}
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {"average": statistics.mean(ordered), "median": statistics.median(ordered), "p95": ordered[p95_index]}


def generate_dataset(file_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Build editable questions from symbols actually found in uploaded Python."""
    parser, chunker = CodeParser(), CodeChunker()
    records: list[dict[str, Any]] = []
    for path in file_paths:
        try:
            parsed = parser.parse_file(path)
        except Exception:
            continue
        for element in parsed.elements:
            if not element.source.strip():
                continue
            chunks = chunker.chunk(parsed)
            expected = [c.chunk_id for c in chunks if c.file_path == path.resolve().as_posix()
                        and c.qualified_name == element.qualified_name
                        and c.chunk_type in {element.kind, "class" if element.kind == "class" else element.kind}]
            label = "class" if element.kind == "class" else "function or method"
            records.append({
                "question_id": f"{path.name}:{element.qualified_name}",
                "question": f"What does the {label} {element.qualified_name} do?",
                "expected_source_file": path.resolve().as_posix(),
                "expected_function_or_class": element.qualified_name,
                "relevant_chunk_ids": expected,
                "reference_answer": element.docstring.strip() if element.docstring else element.source.strip(),
                "answer_correctness": None,
                "faithfulness": None,
                "evaluation_notes": "",
            })
    return records


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON array.")
    return [row for row in data if isinstance(row, dict) and row.get("question")]


def save_dataset(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(records), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _from_chunk(chunk: CodeChunk) -> RetrievalResult:
    return RetrievalResult(chunk_id=chunk.chunk_id, content=chunk.text, file_path=chunk.file_path,
                           chunk_type=chunk.chunk_type, name=chunk.name,
                           qualified_name=chunk.qualified_name, start_line=chunk.start_line,
                           end_line=chunk.end_line, metadata=chunk.metadata)


def _matches_expected_file(actual: str, expected: str) -> bool:
    actual_path = Path(actual).as_posix().lstrip("./")
    expected_path = Path(expected).as_posix().lstrip("./")
    return actual_path == expected_path or actual_path.endswith("/" + expected_path)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", text.lower()))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denominator = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b)) / denominator if denominator else 0.0


def retrieve_method(method: str, question: str, top_k: int, chunks: Sequence[CodeChunk],
                    embedder: Any, store: Any, diversity: float = 0.35) -> tuple[list[RetrievalResult], float, float]:
    """Return results and independently measured embedding/retrieval seconds."""
    started = time.perf_counter()
    query_vector = embedder.embed_query(question)
    embedding_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if method == "Existing retrieval":
        results = [_from_raw(r) for r in store.query(query_vector, top_k)]
    elif method == "AST-aware chunking":
        # CodeSage's production chunker already uses AST function/class spans.
        # Reuse it as a method variant and document the shared representation.
        results = _semantic_rank(query_vector, chunks, store, top_k)
    else:
        candidates = [_from_raw(r) for r in store.query(query_vector, min(max(top_k * 4, 20), max(len(chunks), 1)))]
        if method == "MMR retrieval":
            records = store.get_by_ids([r.chunk_id for r in candidates])
            vectors = {cid: vector for cid, vector in zip(records.get("ids", []), records.get("embeddings", []))}
            results = _mmr(candidates, vectors, query_vector, top_k, diversity=diversity)
        elif method == "Hybrid retrieval":
            query_terms = _tokens(question)
            scored = []
            documents = [_tokens(" ".join([r.file_path, r.name, r.qualified_name, r.content])) for r in candidates]
            avg_length = sum(map(len, documents)) / max(len(documents), 1)
            for rank, (result, doc_terms) in enumerate(zip(candidates, documents)):
                # BM25 with the query's exact Python identifiers retained as tokens.
                k1, b = 1.5, 0.75
                bm25 = sum((k1 + 1) / (1 + k1 * (1 - b + b * len(doc_terms) / max(avg_length, 1)))
                           for term in query_terms if term in doc_terms)
                keyword = bm25 / (bm25 + 1.0)
                semantic = 1.0 / (1.0 + max(result.distance or 0.0, 0.0))
                scored.append((0.55 * semantic + 0.45 * keyword, -rank, result))
            results = [item[2] for item in sorted(scored, reverse=True)[:top_k]]
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
    return results[:top_k], embedding_seconds, time.perf_counter() - started


def _from_raw(raw: dict[str, Any]) -> RetrievalResult:
    metadata = raw.get("metadata") or {}
    return RetrievalResult(chunk_id=raw.get("id", ""), content=raw.get("document", ""),
        file_path=str(metadata.get("file_path", "")), chunk_type=str(metadata.get("chunk_type", "")),
        name=str(metadata.get("name", "")), qualified_name=str(metadata.get("qualified_name", "")),
        start_line=metadata.get("start_line"), end_line=metadata.get("end_line"),
        distance=raw.get("distance"), metadata=dict(metadata))


def _semantic_rank(query_vector: Sequence[float], chunks: Sequence[CodeChunk], store: Any,
                   top_k: int) -> list[RetrievalResult]:
    """Rank AST boundary chunks against the indexed vectors; IDs stay stable."""
    records = store.get_by_ids([c.chunk_id for c in chunks])
    vectors = {cid: vector for cid, vector in zip(records.get("ids", []), records.get("embeddings", []))}
    ranked = sorted(chunks, key=lambda c: _cosine(query_vector, vectors.get(c.chunk_id, ())), reverse=True)
    return [_from_chunk(chunk) for chunk in ranked[:top_k] if chunk.chunk_id in vectors]


def _mmr(candidates: Sequence[RetrievalResult], vectors: dict[str, Sequence[float]],
         query: Sequence[float], k: int, diversity: float) -> list[RetrievalResult]:
    remaining, chosen = list(candidates), []
    while remaining and len(chosen) < k:
        def score(item: RetrievalResult) -> float:
            relevance = _cosine(query, vectors.get(item.chunk_id, ()))
            redundancy = max((_cosine(vectors.get(item.chunk_id, ()), vectors.get(x.chunk_id, ())) for x in chosen), default=0.0)
            return (1 - diversity) * relevance - diversity * redundancy
        best = max(remaining, key=score)
        chosen.append(best)
        remaining.remove(best)
    return chosen


def _claim_support(answer: str, sources: Sequence[RetrievalResult]) -> float | None:
    """Transparent lexical claim coverage proxy; never represents correctness."""
    claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if len(_tokens(part)) >= 3]
    if not claims:
        return None
    context = _tokens(" ".join(source.content for source in sources))
    scores = [len(_tokens(claim) & context) / max(len(_tokens(claim)), 1) for claim in claims]
    return sum(scores) / len(scores)


def run_benchmark(records: Sequence[dict[str, Any]], methods: Sequence[str], k_values: Sequence[int],
                  chunks: Sequence[CodeChunk], embedder: Any, store: Any, llm: Any,
                  results_path: Path, diversity: float = 0.35) -> list[dict[str, Any]]:
    """Benchmark retrieval and local answer generation; correctness stays manual."""
    for k in k_values:
        _validate_k(k)
    if not records:
        return []
    max_k = max(k_values)
    rows = []
    for record in records:
        question = str(record["question"])
        relevant = record.get("relevant_chunk_ids") or []
        if not relevant:
            file_path, symbol = record.get("expected_source_file", ""), record.get("expected_function_or_class", "")
            relevant = [c.chunk_id for c in chunks if _matches_expected_file(c.file_path, file_path)
                        and c.qualified_name == symbol]
        for method in methods:
            sources, embedding_seconds, retrieval_seconds = retrieve_method(method, question, max_k, chunks, embedder, store, diversity)
            context_started = time.perf_counter()
            from src.prompts import build_rag_prompt
            prompt = build_rag_prompt(question, sources)
            context_seconds = time.perf_counter() - context_started
            generation_started = time.perf_counter()
            answer = llm.generate(prompt) if sources else ""
            generation_seconds = time.perf_counter() - generation_started
            row = {"retrieval_method": method, "question_id": record.get("question_id", question),
                   "precision_at_1": precision_at_k([s.chunk_id for s in sources], relevant, 1),
                   "precision_at_3": precision_at_k([s.chunk_id for s in sources], relevant, 3),
                   "precision_at_5": precision_at_k([s.chunk_id for s in sources], relevant, 5),
                   "recall_at_1": recall_at_k([s.chunk_id for s in sources], relevant, 1),
                   "recall_at_3": recall_at_k([s.chunk_id for s in sources], relevant, 3),
                   "recall_at_5": recall_at_k([s.chunk_id for s in sources], relevant, 5),
                   "reciprocal_rank": reciprocal_rank([s.chunk_id for s in sources], relevant),
                   "configured_k": max_k,
                   "precision_at_configured_k": precision_at_k([s.chunk_id for s in sources], relevant, max_k),
                   "recall_at_configured_k": recall_at_k([s.chunk_id for s in sources], relevant, max_k),
                   "answer_correctness": record.get("answer_correctness"),
                   "faithfulness": record.get("faithfulness"),
                   "faithfulness_lexical_coverage": _claim_support(answer, sources),
                   "embedding_time": embedding_seconds, "retrieval_time": retrieval_seconds,
                   "context_preparation_time": context_seconds, "llm_generation_time": generation_seconds,
                   "total_response_time": embedding_seconds + retrieval_seconds + context_seconds + generation_seconds,
                   "reference_answer": record.get("reference_answer", ""), "generated_answer": answer,
                   "evaluation_notes": record.get("evaluation_notes", "")}
            rows.append(row)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary_rows = aggregate_results(rows)
    if summary_rows:
        summary_path = results_path.with_name("summary.csv")
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
    return rows


def aggregate_results(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for method in dict.fromkeys(row["retrieval_method"] for row in rows):
        group = [r for r in rows if r["retrieval_method"] == method]
        timing = response_time_summary([float(r["total_response_time"]) for r in group if r.get("total_response_time") is not None])
        summary.append({"retrieval_method": method,
            **{key: statistics.mean(float(r[key]) for r in group if r.get(key) is not None) if any(r.get(key) is not None for r in group) else None
               for key in ("precision_at_1", "precision_at_3", "precision_at_5", "recall_at_1", "recall_at_3", "recall_at_5", "precision_at_configured_k", "recall_at_configured_k", "reciprocal_rank")},
            "total_response_time_average": timing["average"],
            "total_response_time_median": timing["median"],
            "total_response_time_p95": timing["p95"]})
    return summary




def comparison_chart_data(summary: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build metric and response-time chart rows using the aggregate schema.

    Missing metrics remain blank in the metric chart. Methods with unavailable
    timings are omitted from the time chart; callers can show an explanatory
    message when that chart has no rows.
    """
    metric_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for item in summary:
        method = item.get("retrieval_method", "Unknown method")
        metric_rows.append({
            "Method": method,
            "Precision@K": item.get("precision_at_configured_k"),
            "Recall@K": item.get("recall_at_configured_k"),
            "MRR": item.get("reciprocal_rank"),
        })
        average = item.get("total_response_time_average")
        if isinstance(average, (int, float)) and not isinstance(average, bool) and math.isfinite(average):
            timing_rows.append({"Method": method, "Average total response time (s)": average})
    return metric_rows, timing_rows
