"""Where files live, how targets are listed, and how a list is split across workers."""
from __future__ import annotations

import json
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd


class InputError(ValueError):
    """What the user gave, such as a file, a column or a name, cannot be used.  The commands print the message and stop."""


class Workdir:
    """A flat folder with every file named ``<target name>_<what>``, so a run can be inspected by hand."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name, suffix) -> Path:
        return self.root / ("%s_%s" % (name, suffix))

    def has(self, name, suffix) -> bool:
        return self.path(name, suffix).exists()


def read_csv(path, **options) -> pd.DataFrame:
    """``pandas.read_csv`` for a file that the user names; ``InputError`` where it is missing or not a table."""
    if not Path(path).is_file():
        raise InputError("there is no file %s" % Path(path).absolute())
    try:
        return pd.read_csv(path, **options)
    except ValueError as ex:                              # empty, not text, or lines of different length
        raise InputError("%s cannot be read as a CSV file: %s" % (path, " ".join(str(ex).split()))) from None


def write_csv(table: pd.DataFrame, path):
    """Writes a table as CSV, in a new folder where that is missing: a long run should not fail at its end for want of one."""
    Path(path).parent.mkdir(parents=True, exist_ok=True); table.to_csv(path, index=False)


def load_targets(path) -> dict:
    """Targets from CSV or JSON as ``{name: {source_id, ra, dec, ...}}``.

    A CSV needs the columns ``source_id``, ``ra`` and ``dec`` (degrees); capitals do not matter.  Without a ``name`` the
    name is ``s<source_id>``.  Source identifiers are read as integers: they do not survive a trip through floats.  A
    JSON file holds the dictionary itself.  A list that cannot be used raises ``InputError``, which says why.
    """
    path = Path(path)
    if not path.is_file():
        raise InputError("there is no target list %s (a CSV file with the columns source_id, ra and dec)" % path.absolute())
    out = _json_targets(path) if path.suffix.lower() == ".json" else _csv_targets(path)
    for n, t in out.items():
        lost = [k for k in ("source_id", "ra", "dec") if t.get(k) is None]
        if lost:
            raise InputError("%s: %s has no %s" % (path, n, " and no ".join(lost)))
        try:
            ok = np.isfinite(float(t["ra"])) and abs(float(t["dec"])) <= 90.0 and int(t["source_id"]) >= 0 and not isinstance(t["source_id"], float)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise InputError("%s: %s has source_id %s, ra %s and dec %s; a whole number and two numbers in degrees are needed" % (
                path, n, t["source_id"], t["ra"], t["dec"]))
    return out


def _json_targets(path):
    try:
        out = json.loads(path.read_text())
    except ValueError as ex:
        raise InputError("%s is not valid JSON: %s" % (path, ex)) from None
    if not isinstance(out, dict) or not all(isinstance(t, dict) for t in out.values()):
        raise InputError('%s must have the form {"name": {"source_id": ..., "ra": ..., "dec": ...}, ...}' % path)
    return out


def _csv_targets(path):
    head = list(read_csv(path, nrows=0).columns); col = {}
    for k in ("name", "source_id", "ra", "dec"):          # the column itself, or one that differs from it only in capitals or blanks
        like = [c for c in head if c.strip().lower() == k]
        if like:
            col[k if k in like else like[0]] = k
    lost = [k for k in ("source_id", "ra", "dec") if k not in col.values()]
    if lost:
        raise InputError("%s has no column %s; its columns are %s" % (path, " and no column ".join(lost), ", ".join(head)))
    t = read_csv(path, dtype={c: str for c, k in col.items() if k in ("name", "source_id")}).rename(columns=col)
    for i, v in enumerate(t.source_id, 1):
        if not (str(v).strip().isdecimal() and int(v) < 2 ** 63):
            raise InputError("%s: the source_id of target %d is %s, not a whole number%s" % (
                path, i, "missing" if v != v else v, " (a spreadsheet rounds such long numbers: format the column as text)" if "." in str(v) else ""))
    t["source_id"] = t.source_id.str.strip().astype("int64"); own = "s" + t.source_id.astype(str)
    if "name" in t.columns:
        t["name"] = t["name"].str.strip().replace("", np.nan).fillna(own)
    else:
        t.insert(0, "name", own)
    out = {}
    for r in t.to_dict("records"):
        if r["name"] in out and out[r["name"]]["source_id"] != r["source_id"]:
            raise InputError("%s: two stars have the name %s" % (path, r["name"]))
        out[r["name"]] = {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
    return out


def pick(targets, names, source="the target list") -> dict:
    """The targets with these ``names``, in the order of the list; all of them when no name is given.

    A name that is not in the list raises ``InputError``, so that a typing error is not taken for "nothing to do".
    """
    lost = [n for n in dict.fromkeys(names or ()) if n not in targets]
    if lost:
        own = {str(t.get("source_id")): n for n, t in targets.items()}; low = {n.lower(): n for n in targets}
        # the star whose Gaia identifier was given in place of its name, or a name that is nearly the same (unrelated identifiers are alike too)
        near = lambda n: low.get(next(iter(get_close_matches(n.lower(), low, 1, 0.9 if n[-9:].isdigit() else 0.7)), None))
        like = [own.get(n.lower().lstrip("s")) or near(n) for n in lost]
        first = ", ".join(list(targets)[:4]) + (" and %d more" % (len(targets) - 4) if len(targets) > 4 else "")
        raise InputError("there is no target %s in %s; %s" % (" and no target ".join(lost), source,
                         "did you mean %s?" % " and ".join(like) if all(like) else "it has %s" % (first or "no targets")))
    return {n: t for n, t in targets.items() if n in names} if names else targets


def shard(names, spec):
    """Every n-th name starting at the i-th, for ``spec`` = "i/n" (1-based); all names when ``spec`` is empty.

    Shards are disjoint and cover the list, so n machines given "1/n" ... "n/n" share the work with no overlap.
    """
    names = list(names)
    if not spec:
        return names
    try:
        i, n = (int(v) for v in str(spec).split("/"))
    except ValueError:
        i = n = 0
    if not 1 <= i <= n:
        raise InputError("a shard is i/n with 1 <= i <= n, such as 1/4, not %s" % spec)
    return names[i - 1::n]
