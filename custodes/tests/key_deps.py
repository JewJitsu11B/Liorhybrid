"""Transitive dependency audit of the G3 unit and path B keys (KEY_SOUNDNESS_AUDIT.md, owner, 19 December 2026).

Starting from the functions whose results a unit or path B record stands for (CACHED_ROOTS), walk the call graph
inside gates/g3_replay.py and gates/common.py by syntax tree, and collect every:

  - call into another project module (attribute or imported name), with the module;
  - external executable started (the first element of the argv given to run, _timed, subprocess.*, or a binary
    named through tool(host, "name"));
  - dynamic import (importlib, __import__, entry points);
  - file or directory read (open, read_text, read_bytes, json.load(s) of a file, toml_loads, glob, rglob, iterdir);
  - environment variable read (os.environ, os.getenv).

tests/test_key_soundness.py maps every item to the key input that covers it by content hash, or to a reviewed
allowlist entry with a reason; an unmapped item fails the test. Not a proof of coverage: it finds what the syntax
tree shows (a path built at run time is reported by its expression), so new reads, binaries and modules cannot
enter the cached region unnoticed."""
from __future__ import annotations

import ast
from dataclasses import dataclass

PROJECT = ("custodes_cert", "gates")
CACHED_ROOTS = ("unit_key", "pathb_keys", "check_export", "export_modules", "olean_digests", "check_olean",
                "digest_binary", "compile_module", "clash_free_batches", "check_pins", "judge_copy", "judge_kernels", "cached_unit")
READ_ATTRS = ("read_text", "read_bytes", "glob", "rglob", "iterdir", "open")
READ_CALLS = ("open", "toml_loads")
RUNNERS = ("run", "_timed")


@dataclass(frozen=True)
class Item:
    kind: str       # module, exec, dynimport, read, env
    where: str      # function
    what: str       # module name, executable, or the expression


def _fn_index(trees: dict[str, ast.Module]) -> dict[str, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    out: dict[str, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for mod, t in trees.items():
        for st in t.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(st.name, (mod, st))
            elif isinstance(st, ast.ClassDef):
                for b in st.body:
                    if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        out.setdefault(f"{st.name}.{b.name}", (mod, b))
    return out


def _imports(t: ast.Module) -> dict[str, str]:
    """Local name -> project module it denotes (module imports and from-imports of project modules)."""
    out: dict[str, str] = {}
    for node in ast.walk(t):
        if isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            for a in node.names:
                if top in PROJECT:
                    out[a.asname or a.name] = f"{node.module}.{a.name}" if node.module in ("gates.common",) \
                        else f"{node.module}.{a.name}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in PROJECT:
                    out[a.asname or a.name] = a.name
    return out


def _head(arg: ast.expr) -> str | None:
    if isinstance(arg, ast.List) and arg.elts:
        first = arg.elts[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
        if isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and first.func.id == "str" and first.args:
            return _head(ast.List(elts=[first.args[0]], ctx=ast.Load()))
        if isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and first.func.id == "tool" \
                and len(first.args) == 2 and isinstance(first.args[1], ast.Constant):
            return str(first.args[1].value)
        if isinstance(first, ast.Starred):
            return f"*{ast.unparse(first.value)}"
        return ast.unparse(first)
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "_cap" and arg.args:
        return _head(arg.args[0])
    return ast.unparse(arg)[:60]


def scan(sources: dict[str, str], roots: tuple[str, ...] = CACHED_ROOTS) -> tuple[set[str], set[Item]]:
    """(functions reached, items found) for `sources` (module name -> source text)."""
    trees = {m: ast.parse(s) for m, s in sources.items()}
    fns = _fn_index(trees)
    imports: dict[str, str] = {}
    for t in trees.values():
        imports.update(_imports(t))
    seen: set[str] = set()
    items: set[Item] = set()
    stack = [r for r in roots if r in fns]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        _, fn = fns[name]
        local = _imports(ast.Module(body=fn.body, type_ignores=[]))
        imp = {**imports, **local}
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in fns and node.id not in seen:
                    stack.append(node.id)
                elif node.id in imp and not imp[node.id].startswith("gates.common"):
                    items.add(Item("module", name, imp[node.id].rsplit(".", 1)[0] if "." in imp[node.id]
                                   and imp[node.id].split(".")[0] == "gates" else imp[node.id]))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                base = node.value.id
                if base in imp and imp[base].split(".")[0] in PROJECT:
                    items.add(Item("module", name, imp[base]))
                if base == "os" and node.attr in ("environ", "getenv"):
                    items.add(Item("env", name, _env_key(fn, node)))
                if base in ("importlib",) or node.attr in ("import_module", "entry_points"):
                    items.add(Item("dynimport", name, ast.unparse(node)))
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id == "__import__":
                    items.add(Item("dynimport", name, ast.unparse(node)[:80]))
                if isinstance(f, ast.Name) and f.id in RUNNERS and node.args:
                    items.add(Item("exec", name, str(_head(node.args[0]))))
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "subprocess" \
                        and f.attr in ("run", "Popen", "check_output", "call") and node.args:
                    items.add(Item("exec", name, str(_head(node.args[0]))))
                if isinstance(f, ast.Name) and f.id == "tool" and len(node.args) == 2 \
                        and isinstance(node.args[1], ast.Constant):
                    items.add(Item("exec", name, str(node.args[1].value)))
                if isinstance(f, ast.Attribute) and f.attr in READ_ATTRS:
                    items.add(Item("read", name, ast.unparse(f.value)[:80] + "." + f.attr))
                if isinstance(f, ast.Name) and f.id in READ_CALLS and node.args:
                    items.add(Item("read", name, f"{f.id}({ast.unparse(node.args[0])[:70]})"))
    return seen, items


def _env_key(fn: ast.AST, node: ast.Attribute) -> str:
    for p in ast.walk(fn):
        if isinstance(p, ast.Call) and isinstance(p.func, ast.Attribute) and p.func.value is node and p.args \
                and isinstance(p.args[0], ast.Constant):
            return str(p.args[0].value)
        if isinstance(p, ast.Subscript) and p.value is node and isinstance(p.slice, ast.Constant):
            return str(p.slice.value)
        if isinstance(p, ast.Call) and isinstance(p.func, ast.Attribute) and p.func.attr == "get" \
                and p.func.value is node and p.args:
            return ast.unparse(p.args[0])
    return "os.environ (whole)"
