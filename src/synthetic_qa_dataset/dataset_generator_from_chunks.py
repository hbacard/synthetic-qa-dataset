"""
Generates a synthetic QA dataset for evaluating a parent-child RAG retriever.

Pipeline
--------
1. Load the parents from a JSON chunks file (the exact units your LLM receives
   in production), so gold labels are real parent ids.
2. Build contexts: single parents plus groups of parents from the same
   document (multi-chunk questions).
3. Generate question/answer pairs with deepeval's
   ``generate_goldens_from_contexts``, in batches, checkpointing after each one.
4. Post-process: attach ``gold_parent_ids``, compute lexical overlap between
   question and context (to stratify easy/hard questions), filter on the
   critic's input-quality score and drop near-duplicate questions.

The parent ids travel through deepeval inside ``source_file`` (a small JSON
string), because deepeval returns goldens in no guaranteed order and may return
fewer goldens than requested for a context.

Generation is LLM-intensive, so ``--max-chunks`` caps how many parents are
drawn from the file (a seeded random sample) before contexts are built.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import statistics
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepeval.dataset.golden import Golden
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import FiltrationConfig, StylingConfig

from .config import get_llm_provider_name, get_provider
from .paths import DATASETS_DIR
from .providers import CustomOpenAI

LOGGER = logging.getLogger(__name__)

_TOKEN = re.compile(r"\w{4,}", re.UNICODE)


@dataclass(frozen=True)
class Parent:
    """A parent chunk, i.e. the unit returned to the LLM by the retriever."""

    parent_id: str
    doc_id: str
    text: str
    order: float | None = None


# --------------------------------------------------------------------------- #
# Loading parents
# --------------------------------------------------------------------------- #
def _get(payload: dict[str, Any], dotted_key: str) -> Any:
    """Read ``payload["a"]["b"]`` from ``"a.b"``; return None when missing."""
    value: Any = payload
    for part in dotted_key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def load_parents_from_json(chunks_path: Path) -> list[Parent]:
    """Load the parent chunks from a JSON file of chunk records.

    Only records with ``chunk_type == "parent"`` are kept: the matching
    ``chunk_type == "child"`` records are finer-grained duplicates of the same
    content. The mapping follows the chunk schema of ``sample_chunks.json``
    (``id``, ``text``, ``source_file``, ``page_number``).

    Parameters
    ----------
    chunks_path:
        Path of the JSON file, a list of chunk records.

    Returns
    -------
    list[Parent]
        The unique parent chunks in the file.

    Raises
    ------
    TypeError
        If the file does not contain a JSON list.
    """
    records = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError(f"{chunks_path} must contain a JSON list of chunk records")
    parents: dict[str, Parent] = {}
    for record in records:
        if _get(record, "chunk_type") != "parent":
            continue
        parent_id = _get(record, "id")
        text = _get(record, "text")
        if parent_id is None or not text:
            continue
        doc_id = _get(record, "source_file")
        order = _get(record, "page_number")
        parents[str(parent_id)] = Parent(
            parent_id=str(parent_id),
            doc_id=str(doc_id) if doc_id is not None else "unknown",
            text=str(text),
            order=float(order) if order is not None else None,
        )
    LOGGER.info("Loaded %d unique parents from '%s'", len(parents), chunks_path)
    return list(parents.values())


def sample_parents(
    parents: list[Parent], max_chunks: int | None, seed: int
) -> list[Parent]:
    """Cap the parent pool to ``max_chunks`` parents with a seeded random sample.

    A token guard for LLM-intensive runs: ``None`` returns the list unchanged.
    """
    if max_chunks is None or len(parents) <= max_chunks:
        return parents
    picked = random.Random(seed).sample(parents, max_chunks)
    LOGGER.info(
        "Sampled %d of %d parents (--max-chunks=%d)",
        len(picked),
        len(parents),
        max_chunks,
    )
    return picked


# --------------------------------------------------------------------------- #
# Building contexts
# --------------------------------------------------------------------------- #
def build_groups(
    parents: list[Parent],
    n_single: int,
    n_multi: int,
    group_size: int,
    min_chars: int,
    seed: int,
) -> list[list[Parent]]:
    """Sample single-parent groups and same-document multi-parent groups.

    Parents shorter than ``min_chars`` (headers, TOC entries, boilerplate) are
    ignored. Multi-parent groups are sliding windows of neighbouring parents
    when an ``order`` is available, otherwise a random sample from one document.
    """
    rng = random.Random(seed)
    usable = [p for p in parents if len(p.text) >= min_chars]
    LOGGER.info("%d/%d parents kept after min-chars filter", len(usable), len(parents))

    singles = [[p] for p in rng.sample(usable, min(n_single, len(usable)))]

    by_doc: dict[str, list[Parent]] = defaultdict(list)
    for parent in usable:
        by_doc[parent.doc_id].append(parent)

    windows: list[list[Parent]] = []
    for doc_parents in by_doc.values():
        if len(doc_parents) < group_size:
            continue
        if all(p.order is not None for p in doc_parents):
            doc_parents.sort(key=lambda p: p.order or 0.0)
            windows.extend(
                doc_parents[i : i + group_size]
                for i in range(len(doc_parents) - group_size + 1)
            )
        else:
            windows.append(rng.sample(doc_parents, group_size))
    multis = rng.sample(windows, min(n_multi, len(windows)))

    LOGGER.info(
        "Built %d single and %d multi-parent contexts", len(singles), len(multis)
    )
    return singles + multis


def encode_source(group: list[Parent]) -> str:
    """Pack the gold ids of a context into the string deepeval carries along."""
    return json.dumps(
        {"doc_id": group[0].doc_id, "parent_ids": [p.parent_id for p in group]},
        separators=(",", ":"),
    )


def decode_source(source: str | None) -> dict[str, Any] | None:
    """Inverse of :func:`encode_source`; return None if it cannot be decoded."""
    try:
        data = json.loads(source or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("parent_ids"):
        return None
    return data


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def generate_in_batches(
    synthesizer: Synthesizer,
    groups: list[list[Parent]],
    batch_size: int,
    max_goldens_per_context: int,
) -> Iterator[list[Golden]]:
    """Yield goldens batch by batch; a failing batch is logged and skipped."""
    for start in range(0, len(groups), batch_size):
        batch = groups[start : start + batch_size]
        try:
            goldens = synthesizer.generate_goldens_from_contexts(
                contexts=[[p.text for p in group] for group in batch],
                source_files=[encode_source(group) for group in batch],
                include_expected_output=True,
                max_goldens_per_context=max_goldens_per_context,
            )
        except Exception as exc:  # noqa: BLE001 - keep earlier batches
            LOGGER.error("Batch %d-%d failed: %s", start, start + len(batch), exc)
            continue
        LOGGER.info(
            "Batch %d-%d/%d: %d goldens",
            start,
            start + len(batch),
            len(groups),
            len(goldens),
        )
        yield goldens


# --------------------------------------------------------------------------- #
# Post-processing
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def lexical_overlap(question: str, context: str) -> float:
    """Share of the question's (4+ chars) words that also appear in the context.

    High values mean the question can be answered by keyword matching alone
    (easy for BM25, flattering for hybrid search).
    """
    q_tokens = _tokens(question)
    if not q_tokens:
        return 0.0
    return len(q_tokens & _tokens(context)) / len(q_tokens)


def to_record(
    golden: Golden, parents_by_id: dict[str, Parent], min_quality: float
) -> dict[str, Any] | None:
    """Convert a golden to a record with gold ids; None if it must be dropped."""
    source = decode_source(golden.source_file)
    if source is None:
        LOGGER.warning("Dropping golden without decodable source: %.60s", golden.input)
        return None

    metadata = dict(golden.additional_metadata or {})
    quality = metadata.get("synthetic_input_quality")
    if isinstance(quality, (int, float)) and quality < min_quality:
        return None

    parent_ids: list[str] = source["parent_ids"]
    context = [parents_by_id[pid].text for pid in parent_ids if pid in parents_by_id]
    return {
        "id": getattr(golden, "id", None),
        "input": golden.input,
        "expected_output": golden.expected_output,
        "context": context,
        "question_type": "single" if len(parent_ids) == 1 else "multi",
        "gold_parent_ids": parent_ids,
        "source_file": source["doc_id"],
        "lexical_overlap": round(lexical_overlap(golden.input, " ".join(context)), 3),
        "additional_metadata": metadata,
    }


def dedup(
    records: list[dict[str, Any]], threshold: float = 0.8
) -> list[dict[str, Any]]:
    """Drop questions that are near-duplicates (Jaccard) of one already kept
    for the same gold parents. Swap for embedding similarity if you need more."""
    kept: list[dict[str, Any]] = []
    seen: dict[tuple[str, ...], list[set[str]]] = defaultdict(list)
    for record in records:
        key = tuple(record["gold_parent_ids"])
        tokens = _tokens(record["input"])
        if any(
            tokens and prev and len(tokens & prev) / len(tokens | prev) >= threshold
            for prev in seen[key]
        ):
            continue
        seen[key].append(tokens)
        kept.append(record)
    return kept


def save_dataset(records: list[dict[str, Any]], file_path: Path) -> None:
    """Write the records to ``file_path`` (overwritten after every batch)."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f_out:
        json.dump(records, f_out, ensure_ascii=False, indent=2)


def log_summary(records: list[dict[str, Any]]) -> None:
    """Log counts and the lexical-overlap distribution of the final dataset."""
    if not records:
        LOGGER.warning("No records generated")
        return
    overlaps = [r["lexical_overlap"] for r in records]
    by_type: dict[str, int] = defaultdict(int)
    for record in records:
        by_type[record["question_type"]] += 1
    LOGGER.info(
        "%d records %s | lexical overlap median=%.2f, share>=0.8: %.0f%%",
        len(records),
        dict(by_type),
        statistics.median(overlaps),
        100 * sum(o >= 0.8 for o in overlaps) / len(overlaps),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    p = argparse.ArgumentParser(
        description="Generate a parent-level synthetic QA dataset."
    )
    p.add_argument(
        "chunks_file",
        type=Path,
        help="JSON list of chunk records (schema as in sample_chunks.json); "
        'parents are the records with chunk_type == "parent".',
    )
    p.add_argument("--llm-provider", default=get_llm_provider_name())
    p.add_argument(
        "--critic-provider",
        default=None,
        help="Optional stronger provider used only to score input quality.",
    )
    p.add_argument("--output-dir", type=Path, default=DATASETS_DIR)

    g = p.add_argument_group("Sampling")
    g.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Cap the parents drawn from the file (LLM token guard); default: all.",
    )
    g.add_argument("--n-single", type=int, default=100, help="Single-parent contexts.")
    g.add_argument("--n-multi", type=int, default=50, help="Multi-parent contexts.")
    g.add_argument(
        "--group-size", type=int, default=2, help="Parents per multi context."
    )
    g.add_argument("--min-chars", type=int, default=400, help="Skip shorter parents.")
    g.add_argument("--seed", type=int, default=42)

    s = p.add_argument_group("Generation")
    s.add_argument("--max-goldens-per-context", type=int, default=1)
    s.add_argument("--max-concurrent", type=int, default=1)
    s.add_argument(
        "--batch-size", type=int, default=20, help="Contexts per checkpointed batch."
    )
    s.add_argument("--min-input-quality", type=float, default=0.6)
    s.add_argument("--dedup-threshold", type=float, default=0.8)
    s.add_argument("--scenario", default=None, help="Styling: who asks and why.")
    s.add_argument("--task", default=None, help="Styling: what the assistant does.")
    s.add_argument("--input-format", default=None, help="Styling: shape of a question.")
    return p.parse_args()


def main() -> None:
    """Generate the dataset from the parents in a JSON chunks file."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    llm = CustomOpenAI.from_provider(get_provider(args.llm_provider))
    # FiltrationConfig must get an explicit critic: left empty it builds a
    # default OpenAI model (Synthesizer only avoids this when you pass no config).
    critic = (
        CustomOpenAI.from_provider(get_provider(args.critic_provider))
        if args.critic_provider
        else llm
    )
    styling = {
        k: v
        for k, v in {
            "scenario": args.scenario,
            "task": args.task,
            "input_format": args.input_format,
        }.items()
        if v
    }
    synthesizer = Synthesizer(
        model=llm,
        max_concurrent=args.max_concurrent,
        filtration_config=FiltrationConfig(critic_model=critic),
        styling_config=StylingConfig(**styling) if styling else None,
    )

    parents = sample_parents(
        load_parents_from_json(args.chunks_file), args.max_chunks, args.seed
    )
    parents_by_id = {p.parent_id: p for p in parents}
    groups = build_groups(
        parents, args.n_single, args.n_multi, args.group_size, args.min_chars, args.seed
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    file_path = args.output_dir / f"synthetic_qa_{timestamp}.json"

    records: list[dict[str, Any]] = []
    for goldens in generate_in_batches(
        synthesizer, groups, args.batch_size, args.max_goldens_per_context
    ):
        records.extend(
            r
            for g in goldens
            if (r := to_record(g, parents_by_id, args.min_input_quality)) is not None
        )
        save_dataset(dedup(records, args.dedup_threshold), file_path)  # checkpoint

    records = dedup(records, args.dedup_threshold)
    save_dataset(records, file_path)
    LOGGER.info("Saved %d records to %s", len(records), file_path)
    log_summary(records)


if __name__ == "__main__":
    main()
