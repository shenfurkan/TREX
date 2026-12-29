"""Recovery of ordered likelihood prefixes for defensive importance sampling.

Completed likelihoods are retained as immutable ordered blocks; a small atomic
cursor names the committed block sequence. A checkpoint save therefore appends
one block instead of rewriting the whole prefix, while the restored values keep
their original draw order.
"""

import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from trex.evidence.nested_checkpoint import (
    NestedCheckpointPaused,
    load_importance_adaptation,
    save_importance_adaptation,
)
from trex.foundation.errors import CheckpointInputMismatch
from trex.evidence.nested_controls import _IMPORTANCE_CHECKPOINT_SECONDS

BLOCK_FORMAT = "trex-importance-blocks-v1"
CURSOR_FILE_NAME = "cursor.json"


def _blocks_directory(prefix):
    return Path(prefix).with_suffix(".importance-blocks")


def _write_archive(path, metadata, **arrays):
    """Publish one immutable block or cursor atomically, syncing its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, metadata=np.array(json.dumps(metadata)), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def load_importance_blocks(prefix, identity, size):
    """Return ``(values, executions, blocks)`` from the committed block cursor.

    Every block named by the cursor must be present, carry this identity and
    sequence position, and hold its declared number of finite-or-``-inf``
    likelihoods. A missing or corrupt block raises rather than shortening the
    prefix, so a resume can never silently reorder or repeat draws.
    """
    directory = _blocks_directory(prefix)
    cursor_path = directory / CURSOR_FILE_NAME
    if not cursor_path.exists():
        return np.empty(0, dtype=float), [], []
    try:
        cursor = json.loads(cursor_path.read_text(encoding="utf-8"))
        if not isinstance(cursor, dict) or cursor.get("format") != BLOCK_FORMAT:
            raise ValueError("importance checkpoint cursor has an unknown format")
        if cursor.get("identity") != identity:
            raise CheckpointInputMismatch("importance checkpoint inputs do not match this refinement")
        blocks, executions = cursor["blocks"], cursor["executions"]
        if (not isinstance(blocks, list) or not isinstance(executions, list)
                or any(not isinstance(item, dict) for item in executions)):
            raise ValueError("importance checkpoint cursor is malformed")
        parts, expected = [], 0
        for position, block in enumerate(blocks):
            if (not isinstance(block, dict) or set(block) != {"name", "count"}
                    or not isinstance(block["name"], str) or Path(block["name"]).name != block["name"]
                    or not isinstance(block["count"], int) or block["count"] <= 0):
                raise ValueError("importance checkpoint block entry is malformed")
            with np.load(directory / block["name"], allow_pickle=False) as stored:
                metadata = json.loads(str(stored["metadata"].item()))
                values = np.array(stored["log_l"], dtype=float)
            if (metadata.get("format") != BLOCK_FORMAT or metadata.get("identity") != identity
                    or metadata.get("sequence") != position or metadata.get("start") != expected
                    or values.ndim != 1 or values.shape != (block["count"],)
                    or np.isnan(values).any() or np.isposinf(values).any()
                    or expected + values.size > size):
                raise ValueError("importance checkpoint block does not continue the committed prefix")
            parts.append(values)
            expected += values.size
        if cursor.get("count") != expected:
            raise ValueError("importance checkpoint cursor count differs from its blocks")
    except CheckpointInputMismatch:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError, BadZipFile) as exc:
        raise ValueError("importance checkpoint is corrupt or incomplete") from exc
    values = np.concatenate(parts) if parts else np.empty(0, dtype=float)
    return values, executions, blocks


def retain_importance_block(prefix, identity, values, start, blocks):
    """Write one immutable block for ``values`` and return the extended block list.

    The caller writes the cursor afterwards; a kill between the two leaves an
    unnamed file that the next save replaces under the same sequence number.
    """
    if not values.size:
        return list(blocks)
    sequence = len(blocks)
    name = "{0:05d}.npz".format(sequence)
    _write_archive(_blocks_directory(prefix) / name,
                   {"format": BLOCK_FORMAT, "identity": identity, "sequence": sequence, "start": int(start)},
                   log_l=np.asarray(values, dtype=float))
    return [*blocks, {"name": name, "count": int(values.size)}]


def _write_cursor(path, payload):
    """Publish the small proposal-bound cursor atomically; a kill leaves the prior prefix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def save_importance_cursor(prefix, identity, count, executions, blocks):
    """Commit the ordered block prefix and its execution records atomically."""
    _write_cursor(_blocks_directory(prefix) / CURSOR_FILE_NAME,
                  {"format": BLOCK_FORMAT, "identity": identity, "count": int(count),
                   "executions": executions, "blocks": list(blocks)})


class ImportanceCheckpoint:
    """Keep adaptation state and ordered estimation blocks under one input identity."""

    def __init__(self, prefix, deadline, identity, n_draws, *, clock):
        self.prefix = prefix
        self.deadline = deadline
        self.identity = identity
        self.clock = clock
        self.last_saved = 0.0
        self.values, self.executions, self.blocks = (
            load_importance_blocks(prefix, identity, n_draws)
            if prefix is not None else (np.empty(0, dtype=float), [], [])
        )
        if clock() >= deadline:
            raise NestedCheckpointPaused("nested wall deadline reached before refinement")

    def load_adaptation(self, ndim, rounds, draws):
        if self.prefix is None:
            return None
        restored = load_importance_adaptation(self.prefix, self.identity, ndim, rounds, draws)
        # An estimation prefix is indexed into draws from the final adapted proposal.
        if self.values.size and (restored is None or not restored[-1]):
            raise ValueError("importance checkpoint is missing its completed adaptation")
        return restored

    def start_phase(self):
        self.last_saved = self.clock()

    def _save_due(self, now):
        return now >= self.deadline or now - self.last_saved >= _IMPORTANCE_CHECKPOINT_SECONDS

    def retain_adaptation(self, samples, weights, passes, rng_state, values, *, finished=False, force=False):
        now = self.clock()
        if force or self._save_due(now):
            if self.prefix is not None:
                save_importance_adaptation(
                    self.prefix, self.identity, samples, weights, passes, rng_state, values, finished=finished,
                )
            self.last_saved = now
        if now >= self.deadline:
            raise NestedCheckpointPaused("nested wall deadline reached during importance adaptation")

    def retain_estimation(self, value_parts, inside_size):
        now = self.clock()
        if self._save_due(now):
            values = np.concatenate(value_parts) if value_parts else np.empty(0, dtype=float)
            if self.prefix is not None:
                if values.size < self.values.size:
                    raise ValueError("importance checkpoint lost its committed likelihood prefix")
                if values.size > self.values.size:
                    self.blocks = retain_importance_block(
                        self.prefix, self.identity, values[self.values.size:], self.values.size, self.blocks)
                    self.values = values
                save_importance_cursor(
                    self.prefix, self.identity, values.size, self.executions, self.blocks)
            self.last_saved = self.clock()
            if now >= self.deadline:
                raise NestedCheckpointPaused(
                    "nested wall deadline reached during importance refinement; "
                    "{0} of {1} likelihoods retained".format(values.size, inside_size)
                )
