"""docs/affected_tests.py: a test is skipped only while everything it uses is unchanged."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
if not (DOCS / "affected_tests.py").is_file():
    pytest.skip("needs the source tree", allow_module_level=True)

FILES = {
    "pyproject.toml": '[project]\nname = "toykit"\ndependencies = []\n',
    "toykit/__init__.py": "",
    "toykit/const.py": "RATE = 2\nOTHER = 3\n",
    "toykit/ops.py": '''"""Operations."""
import functools
from toykit.const import RATE

def used(x):
    """Doc."""
    return x * RATE

def direct(x):
    """Doc.

    >>> direct(1)
    1
    """
    return x

@functools.lru_cache
def cached():
    return used(1)

def shared():
    return 7
''',
    "toykit/tests/conftest.py": """import pytest
from toykit import ops

@pytest.fixture(scope="module")
def seven():
    return ops.shared()
""",
    "toykit/tests/test_a.py": """from toykit import ops

def test_used():
    assert ops.used(1) == 2

def test_cached():
    assert ops.cached() == 2

def test_direct():
    assert ops.direct(1) == 1
""",
    "toykit/tests/test_b.py": """import subprocess, sys

def test_fixture_first(seven):
    assert seven == 7

def test_fixture_again(seven):
    assert seven == 7

def test_spawns():
    subprocess.run([sys.executable, "-c", ""], check=True)
""",
}
ALWAYS = {"test_spawns"}  # what another process runs is not seen
FIXTURE = {"test_fixture_first", "test_fixture_again"}
A = {"test_used", "test_cached", "test_direct"}


@pytest.fixture
def tree(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / "docs").mkdir()
    for name in ("affected_tests.py", "gallery_cache.py"):
        text = (DOCS / name).read_text(encoding="utf-8").replace('PACKAGE = "physicskit"', 'PACKAGE = "toykit"')
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    return tmp_path


def run(tree, *args):
    """Exit code, and the names of the tests that ran."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_"))}
    command = [sys.executable, "-m", "pytest", "-p", "docs.affected_tests", "--affected=record.json", "-v", *args]
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # edits within a second would reuse the old bytecode
    done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True)
    return done.returncode, set(re.findall(r"::([\w.]+) (?:PASSED|FAILED)", done.stdout))


def edit(tree, name, old, new):
    path = tree / name
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))


def test_nothing_changed_runs_nothing(tree):
    (tree / "toykit/tests/test_b.py").unlink()
    assert run(tree) == (0, A)
    assert run(tree) == (0, set())


@pytest.mark.parametrize(
    ("name", "old", "new", "affected"),
    [
        ("toykit/ops.py", "x * RATE", "RATE * x", {"test_used", "test_cached"}),
        ("toykit/const.py", "RATE = 2", "RATE = 1 + 1", {"test_used", "test_cached"}),
        ("toykit/const.py", "OTHER = 3", "OTHER = 4", set()),
        ("toykit/ops.py", "    return x\n", "    return +x\n", {"test_direct"}),
        ("toykit/ops.py", '"""Doc."""', '"""Other."""', set()),
        ("toykit/ops.py", "return 7", "return 3 + 4", FIXTURE),
        ("toykit/tests/test_a.py", "ops.used(1) == 2", "ops.used(2) == 4", A),
        ("toykit/tests/conftest.py", "import pytest\n", "import pytest\nX = 1\n", A | FIXTURE),
        ("pyproject.toml", '"toykit"', '"toykit"\nversion = "1"', A | FIXTURE),
    ],
)
def test_an_edit_runs_the_tests_that_use_it(tree, name, old, new, affected):
    assert run(tree) == (0, A | FIXTURE | ALWAYS)
    edit(tree, name, old, new)
    assert run(tree) == (0, affected | ALWAYS)
    assert run(tree) == (0, ALWAYS)


def test_a_failure_is_rerun_until_it_passes(tree):
    run(tree)
    edit(tree, "toykit/ops.py", "x * RATE", "x * RATE + 1")
    failing = {"test_used", "test_cached"} | ALWAYS
    assert run(tree) == (1, failing)
    assert run(tree) == (1, failing)
    edit(tree, "toykit/ops.py", "x * RATE + 1", "x * RATE")
    assert run(tree) == (0, failing)
    assert run(tree) == (0, ALWAYS)


def test_workers_share_one_record(tree):
    pytest.importorskip("xdist")
    assert run(tree, "-n", "2")[0] == 0
    assert run(tree) == (0, ALWAYS)


def test_doctests(tree):
    args = ("--doctest-modules", "toykit", "--ignore-glob=*/tests/*")
    assert run(tree, *args) == (0, {"toykit.ops.direct"})
    assert run(tree, *args) == (0, set())
    edit(tree, "toykit/ops.py", "x * RATE", "RATE * x")
    assert run(tree, *args) == (0, set())
    edit(tree, "toykit/ops.py", ">>> direct(1)\n    1", ">>> direct(2)\n    2")
    assert run(tree, *args) == (0, {"toykit.ops.direct"})
