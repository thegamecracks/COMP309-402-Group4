"""The stage modules depend on shared facts, never on each other.

A stage's identity is its order in the chain, so an import from one stage
module to another turns that order into the import graph: stage 5 importing
stage 4 for a constant makes the two inseparable, and gives the fact a second
home in whichever module happened to need it first. The fix is to move the fact
to the module that owns it (``artifacts``, ``columns``, ``execution``, ``lock``),
so this test guards the rule rather than a particular arrangement of it.

The registry in ``stages/__init__.py`` is the one module allowed to import a
stage, because naming the order is its whole job. The test parses the source
instead of inspecting ``sys.modules``, which cannot tell a deliberate import
from one the registry already performed.
"""

import ast
from pathlib import Path

STAGES = Path(__file__).parents[1] / "src" / "comp309" / "predictor" / "stages"
"""The directory the rule covers: one module per stage, plus the registry."""

STAGE_PACKAGE = "comp309.predictor.stages"


def imported_modules(path: Path) -> set[str]:
    """Return every module ``path`` imports, absolute or relative."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(STAGE_PACKAGE if node.level else (node.module or ""))
    return modules


def test_stage_modules_import_only_downward() -> None:
    """Fail on a stage module that imports another stage, or the package itself."""
    offenders = {
        path.name: sorted(
            module
            for module in imported_modules(path)
            if module == STAGE_PACKAGE or module.startswith(f"{STAGE_PACKAGE}.")
        )
        for path in sorted(STAGES.glob("*.py"))
        if path.name != "__init__.py"
    }
    assert not {name: modules for name, modules in offenders.items() if modules}, (
        "a stage module imports another stage; move the fact to the module that owns it "
        "(docs/build/pipeline.md §Conventions)"
    )
