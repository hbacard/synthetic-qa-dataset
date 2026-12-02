"""Unit tests for :mod:`synthetic_qa_dataset.dataset_generator_from_chunks`."""

import json
from pathlib import Path

import pytest

from synthetic_qa_dataset.dataset_generator_from_chunks import (
    load_parents_from_json,
    sample_parents,
)

SAMPLE_CHUNKS = Path(__file__).resolve().parents[1] / "sample_chunks.json"


def test_load_parents_from_json_filters_children_and_dedups(tmp_path):
    """Only records with ``chunk_type == "parent"`` become parents, unique by id."""
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "p1",
                    "text": "Parent one text.",
                    "chunk_type": "parent",
                    "source_file": "a.md",
                    "page_number": 1,
                },
                {
                    "id": "c1",
                    "text": "Parent one text.",
                    "chunk_type": "child",
                    "source_file": "a.md",
                    "parent_id": "p1",
                    "child_index": 0,
                },
                {
                    "id": "p1",
                    "text": "Parent one duplicate.",
                    "chunk_type": "parent",
                    "source_file": "a.md",
                    "page_number": 1,
                },
                {
                    "id": "p2",
                    "text": "Parent two text.",
                    "chunk_type": "parent",
                    "source_file": "a.md",
                    "page_number": 2,
                },
            ]
        ),
        encoding="utf-8",
    )
    parents = load_parents_from_json(path)
    assert [p.parent_id for p in parents] == ["p1", "p2"]
    assert parents[0].doc_id == "a.md"
    assert parents[1].order == 2.0


def test_load_parents_from_json_sample():
    """``sample_chunks.json`` holds exactly two parents from one document."""
    parents = load_parents_from_json(SAMPLE_CHUNKS)
    assert len(parents) == 2
    assert all(p.doc_id == "AGENTS.md" for p in parents)


def test_load_parents_from_json_rejects_non_list(tmp_path):
    """A JSON object instead of a list must raise ``TypeError``."""
    path = tmp_path / "chunks.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError):
        load_parents_from_json(path)


def test_sample_parents_caps_and_is_reproducible(tmp_path):
    """``sample_parents`` caps the pool, is seeded, and ignores no-op caps."""
    path = tmp_path / "chunks.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": f"p{i}",
                    "text": f"Parent {i} text.",
                    "chunk_type": "parent",
                    "source_file": "a.md",
                    "page_number": i,
                }
                for i in range(6)
            ]
        ),
        encoding="utf-8",
    )
    parents = load_parents_from_json(path)

    picked = sample_parents(parents, 2, 7)
    assert len(picked) == 2
    assert {p.parent_id for p in picked} == {
        p.parent_id for p in sample_parents(parents, 2, 7)
    }

    assert sample_parents(parents, None, 0) is parents
    assert sample_parents(parents, 6, 0) is parents
