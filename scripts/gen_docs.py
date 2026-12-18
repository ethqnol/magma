#!/usr/bin/env python3
"""Generate Docusaurus API reference Markdown from `mojo doc` JSON output."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "docs" / "api"

PACKAGE_ORDER: dict[str, tuple[int, str, bool, str]] = {
    "magma": (
        1,
        "magma",
        False,
        "Top-level Magma package exports, default `dtype`, and SIMD helpers.",
    ),
    "magma.nn": (
        1,
        "nn",
        False,
        "Neural network `Module` API, layers, `functional`, optimizers, schedulers, `Model`, and `Tensor`.",
    ),
    "magma.nn.layers": (
        1,
        "layers",
        False,
        "Built-in `Module` layers: `Linear`, `Conv2d`, `MaxPool2d`, `Embedding`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `Dropout`, `RoPE`, `MultiHeadAttention`.",
    ),
    "magma.autograd": (
        2,
        "autograd",
        True,
        "Compile-time `Graph` builder, `Symbol`, `Param`, `Node`, and operator attributes.",
    ),
    "magma.autograd.ops": (
        99,
        "ops (Internals)",
        True,
        "Low-level forward and backward SIMD operator kernels dispatched by `Model[graph]`.",
    ),
    "magma.utils": (
        3,
        "utils",
        True,
        "`Collection` storage, `DataLoader`, datasets, tensor utilities, and optional ONNX / NumPy interop.",
    ),
}

SKIP_DUNDERS = {
    "__copyinit__",
    "__moveinit__",
    "__del__",
    "__mlir_attr",
}


def is_public_name(name: str) -> bool:
    """Return True for public declarations and user-facing dunder methods."""
    if not name:
        return False
    if name in SKIP_DUNDERS:
        return False
    if name.startswith("__") and name.endswith("__"):
        return name in {
            "__init__",
            "__getitem__",
            "__setitem__",
            "__len__",
            "__eq__",
            "__ne__",
        }
    return not name.startswith("_")


def escape_mdx_text(text: str) -> str:
    """Escape raw `<`, `{`, `}` outside code spans, fences, and LaTeX math."""
    if not text:
        return ""

    out_lines: list[str] = []
    in_fence = False
    in_display_math = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue
        if stripped == "$$":
            in_display_math = not in_display_math
            out_lines.append(line)
            continue
        if in_display_math:
            out_lines.append(line)
            continue

        # Split by inline code (`...`) and inline math ($...$) so we leave them untouched.
        tokens = re.split(r"(`[^`]*`|\$\$[^$]+\$\$|\$[^$\n]+\$)", line)
        escaped_parts: list[str] = []
        for idx, tok in enumerate(tokens):
            if idx % 2 == 1:
                escaped_parts.append(tok)
            else:
                tok = tok.replace("{", r"\{").replace("}", r"\}")
                tok = tok.replace("<", "&lt;")
                escaped_parts.append(tok)
        out_lines.append("".join(escaped_parts))

    return "\n".join(out_lines)


def escape_table_cell(text: str) -> str:
    """Make text safe inside a single Markdown table cell."""
    if not text:
        return "—"
    single = " ".join(
        line.strip() for line in text.splitlines() if line.strip()
    )
    single = single.replace("|", r"\|")
    return escape_mdx_text(single)


def clean_type_str(typ: str) -> str:
    """Clean Mojo compiler type artifacts like `IndexList[Int(2)]`."""
    if not typ:
        return ""
    s = re.sub(r"IndexList\[Int\((\d+)\)\]", r"IndexList[\1]", typ)
    return s


def _split_top_level(text: str) -> list[str]:
    """Split a comma-separated parameter/arg list respecting nested brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([<":
            depth += 1
            buf.append(ch)
        elif ch in ")]>":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def clean_signature(sig: str) -> str:
    """Clean float/type artifacts and pretty-wrap long Mojo signatures."""
    s = clean_type_str(sig.strip())
    # Clean IEEE-754 float literal noise inside signatures (e.g. 0.90000000000000002).
    def _fix_float(m: re.Match[str]) -> str:
        raw = m.group(0)
        if len(raw) >= 12:
            try:
                return repr(float(raw))
            except ValueError:
                return raw
        return raw

    s = re.sub(r"\b\d+\.\d{6,}(?:e[+-]?\d+)?\b", _fix_float, s)
    if len(s) <= 74:
        return s

    # Pretty-wrap `def name[...](...) -> Ret` when long.
    m = re.match(r"^(def\s+[^\(\[]+)(\[.*\])?\((.*)\)(.*)$", s)
    if not m:
        return s
    prefix, params_blk, args_inner, suffix = m.groups()
    out = prefix
    if params_blk:
        p_items = _split_top_level(params_blk[1:-1])
        if len(params_blk) > 40 and len(p_items) > 1:
            out += "[\n" + "".join(f"    {p},\n" for p in p_items) + "]"
        else:
            out += params_blk
    a_items = _split_top_level(args_inner)
    if len(a_items) > 1:
        out += "(\n" + "".join(f"    {a},\n" for a in a_items) + ")" + suffix
    else:
        out += f"({args_inner}){suffix}"
    return out


def render_doc_body(summary: str, description: str) -> list[str]:
    """Render summary and description paragraphs."""
    lines: list[str] = []
    summary = (summary or "").strip()
    description = (description or "").strip()
    if summary:
        lines.append(escape_mdx_text(summary))
        lines.append("")
    if description:
        lines.append(escape_mdx_text(description))
        lines.append("")
    return lines


def format_default(val: Any) -> str:
    """Format default values cleanly (collapsing IEEE-754 float noise)."""
    if val in (None, ""):
        return "—"
    s = str(val).strip()
    if re.fullmatch(r"-?\d+\.\d+(e[+-]?\d+)?", s):
        try:
            s = repr(float(s))
        except ValueError:
            pass
    return f"`{s}`"


def render_params_table(
    items: list[dict[str, Any]], heading: str, is_args: bool = False
) -> list[str]:
    """Render a Parameters or Arguments Markdown table."""
    filtered = [
        item for item in items if not (is_args and item.get("name") == "self")
    ]
    if not filtered:
        return []

    has_defaults = any(
        item.get("default") not in (None, "") for item in filtered
    )
    has_descs = any(
        (item.get("description") or "").strip() for item in filtered
    )

    lines: list[str] = [f"**{heading}**", ""]
    cols = ["Name", "Type"]
    if has_defaults:
        cols.append("Default")
    if has_descs:
        cols.append("Description")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(":---" for _ in cols) + " |")

    for item in filtered:
        name = f"`{item.get('name', '')}`"
        conv = item.get("convention", "") if is_args else ""
        typ = clean_type_str(item.get("type", ""))
        type_str = (
            f"`{conv} {typ}`" if conv
            and conv not in ("imm", "read")
            and typ else (f"`{typ}`" if typ else "—")
        )
        row = [name, type_str]
        if has_defaults:
            row.append(format_default(item.get("default")))
        if has_descs:
            row.append(escape_table_cell(item.get("description", "")))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def render_function(func: dict[str, Any], heading_level: int = 3) -> list[str]:
    """Render a function or method (including all overloads)."""
    name = func.get("name", "")
    overloads = func.get("overloads", [])
    if not overloads:
        return []

    hashes = "#" * heading_level
    lines: list[str] = [f"{hashes} `{name}`", ""]

    for ov_idx, ov in enumerate(overloads):
        if len(overloads) > 1:
            lines.append(
                f'<span className="api-badge api-badge--overload">Overload {ov_idx + 1}</span>'
            )
            lines.append("")

        sig = clean_signature(ov.get("signature", ""))
        if sig:
            lines.extend(["```mojo", sig, "```", ""])

        lines.extend(
            render_doc_body(ov.get("summary", ""), ov.get("description", ""))
        )
        lines.extend(
            render_params_table(
                ov.get("parameters", []), "Parameters", is_args=False
            )
        )
        lines.extend(
            render_params_table(ov.get("args", []), "Arguments", is_args=True)
        )

        ret = ov.get("returns")
        if isinstance(ret, dict) and (ret.get("type") or ret.get("doc")):
            ret_type = clean_type_str(ret.get("type", ""))
            ret_doc = escape_mdx_text((ret.get("doc") or "").strip())
            if ret_type and ret_doc:
                lines.append(f"**Returns:** `{ret_type}` — {ret_doc}")
            elif ret_type:
                lines.append(f"**Returns:** `{ret_type}`")
            elif ret_doc:
                lines.append(f"**Returns:** {ret_doc}")
            lines.append("")

        raises_doc = (ov.get("raisesDoc") or "").strip()
        if raises_doc:
            lines.append(f"**Raises:** {escape_mdx_text(raises_doc)}")
            lines.append("")

    return lines


def render_struct_or_trait(item: dict[str, Any], kind_label: str) -> list[str]:
    """Render a struct or trait section."""
    name = item.get("name", "")
    lines: list[str] = [
        "---",
        "",
        f"## {name}",
        "",
        f'<span className="api-badge api-badge--{kind_label}">{kind_label}</span>',
        "",
    ]

    sig = clean_signature(item.get("signature", ""))
    if sig:
        lines.extend(["```mojo", sig, "```", ""])

    lines.extend(
        render_doc_body(item.get("summary", ""), item.get("description", ""))
    )
    lines.extend(
        render_params_table(
            item.get("parameters", []), "Parameters", is_args=False
        )
    )

    fields = [
        f for f in item.get("fields", []) if is_public_name(f.get("name", ""))
    ]
    if fields:
        has_fdesc = any(
            (f.get("summary") or f.get("description") or "").strip()
            for f in fields
        )
        lines.append("### Fields")
        lines.append("")
        if has_fdesc:
            lines.append("| Name | Type | Description |")
            lines.append("| :--- | :--- | :--- |")
            for field in fields:
                fname = f"`{field.get('name', '')}`"
                ftype = clean_type_str(field.get("type", ""))
                ftype_str = f"`{ftype}`" if ftype else "—"
                fdesc = escape_table_cell(
                    field.get("summary") or field.get("description") or ""
                )
                lines.append(f"| {fname} | {ftype_str} | {fdesc} |")
        else:
            lines.append("| Name | Type |")
            lines.append("| :--- | :--- |")
            for field in fields:
                fname = f"`{field.get('name', '')}`"
                ftype = clean_type_str(field.get("type", ""))
                ftype_str = f"`{ftype}`" if ftype else "—"
                lines.append(f"| {fname} | {ftype_str} |")
        lines.append("")

    aliases = [
        a for a in item.get("aliases", []) if is_public_name(a.get("name", ""))
    ]
    if aliases:
        lines.append("**Comptime Aliases**")
        lines.append("")
        lines.append("| Name | Value | Description |")
        lines.append("| :--- | :--- | :--- |")
        for alias in aliases:
            aname = f"`{alias.get('name', '')}`"
            aval = f"`{alias.get('value', '')}`" if alias.get("value") else "—"
            adesc = escape_table_cell(
                alias.get("summary") or alias.get("description") or ""
            )
            lines.append(f"| {aname} | {aval} | {adesc} |")
        lines.append("")

    methods = [
        m
        for m in item.get("functions", [])
        if is_public_name(m.get("name", ""))
    ]
    if methods:
        lines.append("### Methods")
        lines.append("")
        for method in methods:
            lines.extend(render_function(method, heading_level=4))

    return lines


def render_module_markdown(
    mod: dict[str, Any], qual_name: str, sidebar_label: str
) -> str:
    """Render a single Mojo module into a Docusaurus Markdown page."""
    lines: list[str] = [
        "---",
        f'title: "{qual_name}"',
        f'sidebar_label: "{sidebar_label}"',
        "---",
        "",
        f"# `{qual_name}`",
        "",
    ]

    lines.extend(
        render_doc_body(mod.get("summary", ""), mod.get("description", ""))
    )

    traits = [
        t for t in mod.get("traits", []) if is_public_name(t.get("name", ""))
    ]
    structs = [
        s for s in mod.get("structs", []) if is_public_name(s.get("name", ""))
    ]
    functions = [
        f for f in mod.get("functions", []) if is_public_name(f.get("name", ""))
    ]
    aliases = [
        a for a in mod.get("aliases", []) if is_public_name(a.get("name", ""))
    ]

    if aliases:
        lines.append("## Comptime Constants & Aliases")
        lines.append("")
        lines.append("| Name | Value | Description |")
        lines.append("| :--- | :--- | :--- |")
        for alias in aliases:
            aname = f"`{alias.get('name', '')}`"
            aval = f"`{alias.get('value', '')}`" if alias.get("value") else "—"
            adesc = escape_table_cell(
                alias.get("summary") or alias.get("description") or ""
            )
            lines.append(f"| {aname} | {aval} | {adesc} |")
        lines.append("")

    for trait in traits:
        lines.extend(render_struct_or_trait(trait, "trait"))

    for struct in structs:
        lines.extend(render_struct_or_trait(struct, "struct"))

    if functions:
        lines.append("## Functions")
        lines.append("")
        for func in functions:
            lines.extend(render_function(func, heading_level=3))

    return "\n".join(lines).rstrip() + "\n"


def write_category_json(directory: Path, label: str, position: int) -> None:
    """Write a Docusaurus `_category_.json` metadata file."""
    meta = {
        "label": label,
        "position": position,
        "link": {
            "type": "doc",
            "id": "/".join(
                directory.relative_to(DEFAULT_OUT_DIR.parent).parts + ("index",)
            ),
        },
    }
    (directory / "_category_.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def generate_package(
    pkg: dict[str, Any],
    out_dir: Path,
    qual_prefix: str,
    position: int,
    docs_root: Path,
) -> int:
    """Recursively write Markdown pages for a Mojo package and its submodules."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_name = pkg.get("name", "")
    qual_name = f"{qual_prefix}.{pkg_name}" if qual_prefix else pkg_name

    # Write _category_.json pointing to index.md in this folder.
    pkg_pos, pkg_label, pkg_collapsed, pkg_fallback_summary = PACKAGE_ORDER.get(
        qual_name, (position, pkg_name, True, "")
    )
    rel_doc_id = "/".join(out_dir.relative_to(docs_root).parts + ("index",))
    cat_meta = {
        "label": pkg_label,
        "position": pkg_pos,
        "collapsed": pkg_collapsed,
        "link": {"type": "doc", "id": rel_doc_id},
    }
    (out_dir / "_category_.json").write_text(
        json.dumps(cat_meta, indent=2) + "\n", encoding="utf-8"
    )

    modules = pkg.get("modules", [])
    subpackages = [
        p for p in pkg.get("packages", []) if p.get("name") != "__pycache__"
    ]

    init_mod = next((m for m in modules if m.get("name") == "__init__"), None)
    regular_mods = [m for m in modules if m.get("name") != "__init__"]

    # Build package index page.
    index_lines: list[str] = [
        "---",
        f'title: "{qual_name}"',
        f'sidebar_label: "{pkg_label}"',
        "---",
        "",
        f"# `{qual_name}`",
        "",
    ]
    pkg_summary = (pkg.get("summary") or "").strip() or pkg_fallback_summary
    index_lines.extend(render_doc_body(pkg_summary, pkg.get("description", "")))
    if init_mod:
        index_lines.extend(
            render_doc_body(
                init_mod.get("summary", ""), init_mod.get("description", "")
            )
        )

    if subpackages:
        index_lines.append("## Subpackages")
        index_lines.append("")
        sorted_subs = sorted(
            subpackages,
            key=lambda p: (
                PACKAGE_ORDER.get(
                    f"{qual_name}.{p.get('name', '')}", (50, "", True, "")
                )[0],
                p.get("name", ""),
            ),
        )
        for sub in sorted_subs:
            sname = sub.get("name", "")
            sub_qual = f"{qual_name}.{sname}"
            fallback = PACKAGE_ORDER.get(sub_qual, (50, sname, True, ""))[3]
            ssum = escape_mdx_text(
                (sub.get("summary") or "").strip() or fallback
            )
            suffix = f" — {ssum}" if ssum else ""
            index_lines.append(f"- [`{sub_qual}`](./{sname}/index.md){suffix}")
        index_lines.append("")

    if regular_mods:
        index_lines.append("## Modules")
        index_lines.append("")
        for mod in sorted(regular_mods, key=lambda m: m.get("name", "")):
            mname = mod.get("name", "")
            fname = f"{mname}_module.md" if mname == pkg_name else f"{mname}.md"
            msum = escape_mdx_text((mod.get("summary") or "").strip())
            suffix = f" — {msum}" if msum else ""
            index_lines.append(f"- [`{qual_name}.{mname}`](./{fname}){suffix}")
        index_lines.append("")

    if init_mod:
        aliases = [
            a
            for a in init_mod.get("aliases", [])
            if is_public_name(a.get("name", ""))
        ]
        if aliases:
            index_lines.append("## Package Constants & Aliases")
            index_lines.append("")
            index_lines.append("| Name | Value | Description |")
            index_lines.append("| :--- | :--- | :--- |")
            for alias in aliases:
                aname = f"`{alias.get('name', '')}`"
                aval = f"`{alias.get('value', '')}`" if alias.get(
                    "value"
                ) else "—"
                adesc = escape_table_cell(
                    alias.get("summary") or alias.get("description") or ""
                )
                index_lines.append(f"| {aname} | {aval} | {adesc} |")
            index_lines.append("")

        funcs = [
            f
            for f in init_mod.get("functions", [])
            if is_public_name(f.get("name", ""))
        ]
        if funcs:
            index_lines.append("## Package Functions")
            index_lines.append("")
            for func in funcs:
                index_lines.extend(render_function(func, heading_level=3))

    (out_dir / "index.md").write_text(
        "\n".join(index_lines).rstrip() + "\n", encoding="utf-8"
    )
    count = 1

    for mod in sorted(regular_mods, key=lambda m: m.get("name", "")):
        mname = mod.get("name", "")
        fname = f"{mname}_module.md" if mname == pkg_name else f"{mname}.md"
        md = render_module_markdown(mod, f"{qual_name}.{mname}", mname)
        (out_dir / fname).write_text(md, encoding="utf-8")
        count += 1

    for idx, sub in enumerate(
        sorted(subpackages, key=lambda p: p.get("name", "")), start=1
    ):
        count += generate_package(
            sub,
            out_dir / sub.get("name", ""),
            qual_name,
            position=idx,
            docs_root=docs_root,
        )

    return count


def run_mojo_doc(package_path: Path) -> dict[str, Any]:
    """Run `mojo doc -I . <package_path>` and return parsed JSON."""
    cmd = ["mojo", "doc", "-I", str(REPO_ROOT), str(package_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"mojo doc failed with exit code {proc.returncode}")
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Docusaurus API docs from mojo doc."
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional pre-generated mojo doc JSON file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated Markdown files (default: docs/docs/api).",
    )
    args = parser.parse_args()

    if args.input_json is not None:
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
    else:
        data = run_mojo_doc(REPO_ROOT / "magma")

    out_dir: Path = args.out_dir.resolve()
    docs_root = out_dir.parent

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decl = data["decl"]
    # Root API category metadata.
    api_cat = {
        "label": "API Reference",
        "position": 4,
        "link": {"type": "doc", "id": "api/magma/index"},
    }
    (out_dir / "_category_.json").write_text(
        json.dumps(api_cat, indent=2) + "\n", encoding="utf-8"
    )

    pages = generate_package(
        decl,
        out_dir / decl.get("name", "magma"),
        qual_prefix="",
        position=1,
        docs_root=docs_root,
    )
    print(f"Generated {pages} API reference pages in {out_dir}")


if __name__ == "__main__":
    main()
