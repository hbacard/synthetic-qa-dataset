"""Unit tests for :mod:`synthetic_qa_dataset.dataset_generator`."""

import json
from datetime import UTC, datetime

import pytest
from chunkflow.chunker.__main__ import chunk_path
from deepeval.dataset.golden import Golden

from synthetic_qa_dataset.dataset_generator import (
    build_contexts,
    list_document_paths,
    record_to_dict,
    save_dataset,
)


def test_list_document_paths_sorted(tmp_path):
    """``list_document_paths`` must return files sorted by name."""
    for name in ("b.md", "a.md", "c.txt"):
        (tmp_path / name).write_text("content", encoding="utf-8")
    paths = list_document_paths(tmp_path)
    assert [p.name for p in paths] == ["a.md", "b.md", "c.txt"]


def test_list_document_paths_missing_dir(tmp_path):
    """A missing directory must raise ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        list_document_paths(tmp_path / "does-not-exist")


def test_list_document_paths_empty_dir(tmp_path):
    """An empty directory must raise ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        list_document_paths(tmp_path)


def test_record_to_dict(tmp_path):
    """``record_to_dict`` must flatten a ``Golden`` into a plain dict."""
    golden = Golden(
        input="Question?",
        expected_output="Expected answer.",
        context=["ctx-a", "ctx-b"],
        source_file="corpus/doc.md",
        additional_metadata={"context_source_files": ["corpus/doc.md"]},
    )
    record = record_to_dict(golden)
    assert record["input"] == "Question?"
    assert record["expected_output"] == "Expected answer."
    assert record["context"] == ["ctx-a", "ctx-b"]
    assert record["actual_output"] is None
    assert record["source_file"] == "corpus/doc.md"
    assert record["additional_metadata"]["context_source_files"] == ["corpus/doc.md"]


def test_build_contexts_are_the_ingested_parents(tmp_path):
    """Contexts must be exactly the parents ChunkFlow would ingest."""
    section = "## Part {}\n\n" + "A sentence with several words in it. " * 60
    doc = tmp_path / "doc.md"
    doc.write_text("\n\n".join(section.format(i) for i in range(6)), encoding="utf-8")
    contexts, source_files = build_contexts([doc], chunk_size=800)

    ingested = chunk_path(str(tmp_path), parent_tokens=800)
    parents = [r["text"] for r in ingested if r["chunk_type"] == "parent"]
    assert len(parents) > 1
    assert contexts == [[text] for text in parents]
    assert source_files == [str(doc)] * len(parents)


def test_build_contexts_skips_unusable_files(tmp_path, caplog):
    """An unsupported or empty document must be skipped with a warning."""
    unsupported = tmp_path / "photo.png"
    unsupported.write_bytes(b"\x89PNG")
    empty = tmp_path / "empty.md"
    empty.write_text("", encoding="utf-8")
    assert build_contexts([unsupported, empty]) == ([], [])
    assert "photo.png" in caplog.text and "empty.md" in caplog.text


def test_save_dataset_writes_timestamped_file(tmp_path):
    """``save_dataset`` must write a timestamped JSON list of records."""
    goldens = [Golden(input="Q1", expected_output="A1")]
    output = save_dataset(goldens, tmp_path)

    assert output.parent == tmp_path
    assert output.name.startswith("synthetic_qa_")
    assert output.name.endswith(".json")

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert isinstance(saved, list)
    assert len(saved) == 1
    assert saved[0]["input"] == "Q1"
    assert saved[0]["expected_output"] == "A1"


def test_save_dataset_creates_missing_dir(tmp_path):
    """``save_dataset`` must create the output directory if absent."""
    output_dir = tmp_path / "nested" / "datasets"
    output = save_dataset([Golden(input="Q")], output_dir)
    assert output.is_file()
    assert output.name[13:28] == datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
