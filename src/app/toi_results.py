"""Publish one finished TOI result, replacing an older one only when the new one is complete."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from uuid import uuid4


def _remove_result_path(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _discard_result_path(path):
    try:
        _remove_result_path(path)
    except OSError:
        pass


def _refuse_symlink_result(result):
    if result.is_symlink():
        raise FileExistsError(f"output path must not be a symlink: {result}; move it aside and rerun")


def _publish_result(star, directory):
    """Write a fresh result beside any retained one, then replace it after success.

    A failed run never replaces a retained success: its record goes to ``result-failed``.
    """
    result = Path(directory) / "result"
    _refuse_symlink_result(result)
    if star.failure_record is not None and (result / "summary.json").exists():
        print(f"warning: this run failed; the earlier result in {result} is kept and the failure is recorded in "
              f"{result}-failed", file=sys.stderr, flush=True)
        result = result.with_name("result-failed")
        _refuse_symlink_result(result)
    temporary = Path(directory) / f".result-new-{uuid4().hex}"
    try:
        star.write_outputs(temporary)
    except BaseException:
        _discard_result_path(temporary)
        raise
    if result.is_symlink():
        _discard_result_path(temporary)
        _refuse_symlink_result(result)
    if not result.exists():
        try:
            temporary.rename(result)
        except BaseException:
            _discard_result_path(temporary)
            raise
        return
    backup = Path(directory) / f".result-old-{uuid4().hex}"
    try:
        result.rename(backup)
    except OSError as error:
        _discard_result_path(temporary)
        raise RuntimeError(
            f"could not move the previous result aside at {result}; the previous result was left in place: {error}; "
            "check directory permissions and free space and rerun"
        ) from error
    try:
        temporary.rename(result)
    except BaseException as error:
        try:
            backup.rename(result)
        except OSError as restore_error:
            raise RuntimeError(
                f"could not place the new result at {result} and could not restore the previous result "
                f"from {backup}: {restore_error}; restore the previous result from the backup path manually"
            ) from error
        _discard_result_path(temporary)
        raise RuntimeError(
            f"could not place the new result at {result}; the previous result was restored: {error}; "
            "check directory permissions and free space and rerun"
        ) from error
    try:
        _remove_result_path(backup)
    except OSError as error:
        print(
            f"warning: new result written to {result}, but the previous result could not be removed from "
            f"{backup}: {error}; remove that backup manually",
            file=sys.stderr, flush=True,
        )
