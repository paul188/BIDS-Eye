"""The backend's exception classes derive from Exception, not from ValueError,
KeyError and the like, so an ``except ValueError`` meant for something else
cannot swallow them (see exceptions/__init__.py)."""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
BUILTIN_EXCEPTIONS = {
    name for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
}


def _sources():
    for path in sorted(BACKEND.rglob("*.py")):
        relative = path.relative_to(BACKEND)
        # llm/ and vocabulary/ are packages of their own (installed
        # separately) and do not follow this rule (llm_client.LLMConfigError
        # is a ValueError).
        if relative.parts[0] in {"tests", ".venv", "venv", "llm", "vocabulary"}:
            continue
        yield relative, path.read_text(encoding="utf-8")


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def test_no_exception_class_derives_from_a_builtin_one_but_exception() -> None:
    offenders = []
    for relative, source in _sources():
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ClassDef):
                continue
            builtin = [_base_name(b) for b in node.bases
                       if _base_name(b) in BUILTIN_EXCEPTIONS - {"Exception"}]
            if builtin:
                offenders.append(f"{relative}:{node.lineno} {node.name}({', '.join(builtin)})")
    assert not offenders, "derive these from Exception instead:\n" + "\n".join(offenders)
