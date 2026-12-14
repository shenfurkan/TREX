"""Documentation consistency: result keys and TREX release references."""

import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A version requirement or a literature section number is not a release claim;
# every other three-part token on a line naming TREX must be the declared release.
_REQUIREMENT_OPERATORS = ("<=", ">=", "<", ">", "~=")
_LOCATOR_PREFIX = "§"
_RELEASE_TOKEN = re.compile(r"(?<![\w.])v?(\d+\.\d+\.\d+)(?![\w.])")
_PINNED_NAME = re.compile(r"([\w.\-]+)(?:\[[^\]]*\])?\s*==$")
_TRICERATOPS_RELEASE = re.compile(r"TRICERATOPS\s+`?(\d+\.\d+\.\d+)", re.IGNORECASE)


def _declared_release():
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def _documented_summary_keys():
    """Top-level keys of the table that defines summary.json, in file order."""
    text = (ROOT / "docs/outputs.md").read_text(encoding="utf-8")
    marker = "The top-level keys are exactly:"
    assert text.count(marker) == 1, "docs/outputs.md must define the summary keys once"
    keys = []
    for line in text.split(marker, 1)[1].splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells[0] not in {"Field", ""} and set(cells[0]) != {"-"}:
                keys.append(cells[0].strip("`"))
        elif keys:
            break
    return keys


@pytest.mark.slow
def test_example_summary_keys_are_documented(tmp_path):
    """The documented list is exactly what a completed run writes."""
    from trex.app.example import main

    directory = tmp_path / "example"
    assert main([str(directory)]) == 0
    summary = json.loads((directory / "result" / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "ok"
    documented = _documented_summary_keys()
    assert len(documented) == len(set(documented)), documented
    assert set(summary) == set(documented), (
        f"undocumented: {sorted(set(summary) - set(documented))}; "
        f"documented but absent: {sorted(set(documented) - set(summary))}"
    )


def test_documents_name_only_the_declared_release():
    version = _declared_release()
    paths = sorted((*ROOT.glob("docs/**/*.md"), ROOT / "docs/llms.txt", ROOT / "README.md"))
    texts = {path: path.read_text(encoding="utf-8") for path in paths}
    # The docs discuss TRICERATOPS 1.0.20; that release is never TREX's own.
    third_party = {match.group(1) for text in texts.values()
                   for match in _TRICERATOPS_RELEASE.finditer(text)}
    offenders = []
    for path, text in texts.items():
        for number, line in enumerate(text.splitlines(), 1):
            lowered = line.lower()
            if "trex" not in lowered or "triceratops" in lowered:
                continue
            for match in _RELEASE_TOKEN.finditer(line):
                token = match.group(1)
                if token in third_party:
                    continue
                prefix = line[:match.start()].rstrip()
                if prefix.endswith(_REQUIREMENT_OPERATORS) or prefix.endswith(_LOCATOR_PREFIX):
                    continue
                pinned = _PINNED_NAME.search(prefix)
                if pinned and pinned.group(1).lower() != "trex":
                    continue
                if token != version:
                    offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, "stale TREX release references:\n" + "\n".join(offenders)
