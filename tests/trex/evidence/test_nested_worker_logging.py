"""Logging activation through the production nested-sampling spawn pool."""

import json
import os

from trex.evidence.nested_sampling import _worker_pool
from trex.runtime import logging as trex_logging


def _emit_worker_record(index):
    trex_logging.host_logger("engine").info(
        "worker draw %d", index, extra={"event": "trex.scenario", "n_draws": index},
    )
    return os.getpid()


def test_nested_pool_workers_inherit_standalone_log_destination_and_invocation(tmp_path):
    invocation = "0123456789abcdef0123456789abcdef"
    trex_logging._configure_standalone(invocation, str(tmp_path))
    try:
        pool = _worker_pool(2)
        try:
            pids = pool.map_async(_emit_worker_record, range(8), chunksize=1).get(timeout=60)
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
    finally:
        trex_logging._shutdown_standalone()

    assert os.getpid() not in pids, f"expected only child PIDs, got {pids}"
    records = []
    for path in tmp_path.glob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            pid = row["process"]
            assert path.name.startswith(f"trex-{pid}-"), f"expected writer PID {pid} in {path.name}"
            assert row["invocation_id"] == invocation, (invocation, row["invocation_id"])
        records.extend(row for row in rows if row["event"] == "trex.scenario")

    expected = list(enumerate(pids))
    observed = sorted((row["fields"]["n_draws"], row["process"]) for row in records)
    assert observed == expected, f"expected worker records {expected}, got {observed}"
