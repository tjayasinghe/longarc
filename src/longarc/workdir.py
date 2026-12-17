"""Where files live, how targets are listed, and how a list is split across workers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class Workdir:
    """A flat folder with every file named ``<target name>_<what>``, so a run can be inspected by hand."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name, suffix) -> Path:
        return self.root / ("%s_%s" % (name, suffix))

    def has(self, name, suffix) -> bool:
        return self.path(name, suffix).exists()


def load_targets(path) -> dict:
    """Targets from CSV or JSON as ``{name: {source_id, ra, dec, ...}}``.

    A CSV needs the columns ``source_id``, ``ra`` and ``dec`` (degrees).  Without a ``name`` column the name is
    ``s<source_id>``.  Source identifiers are read as integers: they do not survive a trip through floats.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    t = pd.read_csv(path, dtype={"source_id": "int64"})
    if "name" not in t.columns:
        t.insert(0, "name", "s" + t.source_id.astype(str))
    out = {}
    for r in t.to_dict("records"):
        out[r["name"]] = {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
    return out


def shard(names, spec):
    """Every n-th name starting at the i-th, for ``spec`` = "i/n" (1-based); all names when ``spec`` is empty.

    Shards are disjoint and cover the list, so n machines given "1/n" ... "n/n" share the work with no overlap.
    """
    names = list(names)
    if not spec:
        return names
    i, n = (int(v) for v in str(spec).split("/"))
    if not 1 <= i <= n:
        raise ValueError("shard must be i/n with 1 <= i <= n")
    return names[i - 1::n]
