"""Render the nn.Module tree of a built quantized model as a Graphviz graph.

Nodes are modules (attribute name + class), edges are containment, exactly as
``model.named_modules()`` reports them. ModuleList children ``layers.N`` are folded into the
``layers.0`` node with a count, the same way ``print(model)`` folds them. Reads the
``modules.tsv`` written by ``int16_graph_trace.py`` so no model build is needed.

    .venv/bin/python scripts/module_tree_graph.py outputs/int16_graph_trace/strict/modules.tsv
"""
import csv, os, pathlib, re, subprocess, sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ["PATH"] = f"{REPO_ROOT.parent / '.tools' / 'graphviz' / 'bin'}:{os.environ.get('PATH', '')}"

tsv = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(tsv.open(), delimiter="\t"))
types = {r["module"]: r["type"] for r in rows}
calls = {r["module"]: int(r["calls"]) for r in rows}

# fold layers.N -> layers.0, counting how many layers each ModuleList holds
counts = {}
for name in types:
    m = re.match(r"(.*\.layers)\.(\d+)$", name)
    if m:
        counts[m.group(1)] = max(counts.get(m.group(1), 0), int(m.group(2)) + 1)
keep = [n for n in types if not re.search(r"\.layers\.(?!0(\.|$))\d+", n)]

def style(t: str, name: str) -> str:
    if t.startswith(("BridgedInt", "Int")):
        return 'fillcolor="#E1F5EE" color="#0F6E56" fontcolor="#04342C"'
    if t == "GemmaRotaryEmbedding":
        return 'fillcolor="#FAECE7" color="#993C1D" fontcolor="#4A1B0C"'
    return 'fillcolor="#F1EFE8" color="#5F5E5A" fontcolor="#2C2C2A"'

ids = {"": "root"}
lines = ['digraph T { rankdir=LR; nodesep=0.12; ranksep=0.6; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11]; edge [color="#888780" arrowsize=0.6];',
         'root [label="PI0Pytorch\\n(model)" fillcolor="#F1EFE8" color="#5F5E5A"];']
for i, name in enumerate(sorted(keep, key=lambda n: (n.count("."), n))):
    nid = f"n{i}"; ids[name] = nid
    attr = name.rsplit(".", 1)[-1]
    t = types[name]
    label = f"{attr}\\n{t}"
    parent = name.rsplit(".", 1)[0] if "." in name else ""
    if name.endswith(".layers.0"):
        label = f"layers[0..{counts[parent]-1}]\\n{counts[parent]} x {t}"
    if calls.get(name, 0) == 0 and t not in ("ModuleList",) and not any(k.startswith(name + ".") for k in types):
        label += "\\n(never called)"
    lines.append(f'{nid} [label="{label}" {style(t, name)}];')
    lines.append(f'{ids[parent]} -> {nid};')
lines.append("}")
out = tsv.parent / "module_tree_graph"
out.with_suffix(".gv").write_text("\n".join(lines))
for fmt in ("svg", "png"):
    subprocess.run(["dot", f"-T{fmt}", "-o", str(out.with_suffix("." + fmt)), str(out.with_suffix(".gv"))], check=True)
print("wrote", out.with_suffix(".svg"), len(keep), "nodes")
