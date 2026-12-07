from __future__ import annotations

import json

import pytest

from src.evaluation import (
    aggregate_results,
    comparison_chart_data,
    generate_dataset,
    load_dataset,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    response_time_summary,
    save_dataset,
)


def test_precision_recall_and_mrr():
    ranked = ["a", "b", "c"]
    relevant = {"b", "c"}
    assert precision_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 1) == 0
    assert recall_at_k(ranked, relevant, 3) == 1
    assert reciprocal_rank(ranked, relevant) == 0.5


def test_empty_retrieval_and_no_relevant_chunks_are_zero():
    assert precision_at_k([], {"a"}, 5) == 0
    assert recall_at_k([], {"a"}, 5) == 0
    assert reciprocal_rank([], {"a"}) == 0
    assert recall_at_k(["a"], set(), 1) == 0
    assert reciprocal_rank(["a"], set()) == 0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        precision_at_k([], set(), k)


def test_response_time_summary_and_empty_values():
    assert response_time_summary([]) == {"average": None, "median": None, "p95": None}
    result = response_time_summary([1.0, 2.0, 3.0, 4.0])
    assert result == {"average": 2.5, "median": 2.5, "p95": 4.0}


def test_dataset_uses_real_source_and_missing_reference_loads(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text('"""module"""\n\ndef actual(value):\n    """Return the supplied value."""\n    return value\n', encoding="utf-8")
    records = generate_dataset([source])
    actual = next(row for row in records if row["expected_function_or_class"] == "actual")
    assert "actual" in actual["question"]
    assert actual["reference_answer"] == "Return the supplied value."
    assert actual["relevant_chunk_ids"]
    path = tmp_path / "evaluation_dataset.json"
    save_dataset(path, [{"question": "Q", "reference_answer": ""}])
    assert load_dataset(path)[0]["reference_answer"] == ""
    assert json.loads(path.read_text(encoding="utf-8"))[0]["question"] == "Q"


def test_method_comparison_aggregates_without_fabricating_answer_scores():
    rows = [
        {"retrieval_method": "A", "precision_at_1": 1, "recall_at_1": 0.5, "reciprocal_rank": 1,
         "total_response_time": 2, "answer_correctness": None},
        {"retrieval_method": "A", "precision_at_1": 0, "recall_at_1": 0, "reciprocal_rank": 0,
         "total_response_time": 4, "answer_correctness": None},
        {"retrieval_method": "B", "precision_at_1": 1, "recall_at_1": 1, "reciprocal_rank": 1,
         "total_response_time": 1, "answer_correctness": 0.5},
    ]
    summary = aggregate_results(rows)
    assert summary[0]["precision_at_1"] == 0.5
    assert summary[0]["total_response_time_average"] == 3
    assert summary[0]["total_response_time_median"] == 3
    assert summary[0]["total_response_time_p95"] == 4
    assert summary[1]["reciprocal_rank"] == 1
    assert rows[0]["answer_correctness"] is None


def test_comparison_chart_data_matches_summary_schema_and_handles_missing_times():
    summary = aggregate_results([
        {"retrieval_method": "Measured", "precision_at_configured_k": 0.5,
         "recall_at_configured_k": 1.0, "reciprocal_rank": 0.75, "total_response_time": 2.0},
        {"retrieval_method": "Unmeasured", "precision_at_configured_k": None,
         "recall_at_configured_k": None, "reciprocal_rank": None, "total_response_time": None},
    ])
    metrics, timings = comparison_chart_data(summary)
    assert metrics[0] == {"Method": "Measured", "Precision@K": 0.5, "Recall@K": 1.0, "MRR": 0.75}
    assert timings == [{"Method": "Measured", "Average total response time (s)": 2.0}]
    assert summary[1]["total_response_time_average"] is None
    assert aggregate_results([]) == []
    assert comparison_chart_data([]) == ([], [])

