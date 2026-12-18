# Copyright 2022 Lawrence Livermore National Security, LLC and other
# Thicket Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: MIT

"""Tests for the rows added by fill_perfdata (https://github.com/llnl/thicket/issues/217)."""

import hatchet as ht
import pandas as pd

from thicket import Thicket
from thicket.utils import FILLED_COLUMN


def _path(node):
    names = []
    while node is not None:
        names.append(node.frame["name"])
        node = node.parents[0] if node.parents else None
    return tuple(reversed(names))


def _paths(tk):
    return {_path(n) for n in tk.graph.traverse()}


def _per_file_paths(files):
    """Ground truth: the call paths each file contains when read on its own."""
    return {
        f: _paths(Thicket.from_caliperreader([f], disable_tqdm=True)) for f in files
    }


def _file_of(tk, profile):
    f = tk.profile_mapping[profile]
    return f[0] if isinstance(f, list) else f


def test_filled_rows_have_name_and_marker(rajaperf_unique_tunings):
    per_file = _per_file_paths(rajaperf_unique_tunings)
    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    df = tk.dataframe

    # Every row has its node's name, filled or not.
    assert df["name"].notna().all()
    assert all(nm == n.frame["name"] for (n, _), nm in zip(df.index, df["name"]))

    # The marker is True exactly where the node is not in that profile's file.
    expected = [_path(n) not in per_file[_file_of(tk, p)] for n, p in df.index]
    assert any(expected)
    assert df[FILLED_COLUMN].dtype == bool
    assert df[FILLED_COLUMN].tolist() == expected


def test_no_marker_without_fill(rajaperf_unique_tunings):
    tk = Thicket.from_caliperreader(
        rajaperf_unique_tunings, fill_perfdata=False, disable_tqdm=True
    )
    assert FILLED_COLUMN not in tk.dataframe.columns


def test_name_query_on_filled_thicket(rajaperf_unique_tunings):
    """The query from issue #217: a substring check on 'name' in every profile."""
    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    query = (
        ht.QueryMatcher()
        .match(".", lambda row: row["name"].apply(lambda n: "Stream" in n).all())
        .rel("*")
    )
    assert len(tk.query(query).graph) > 0


def test_intersection_matches_ground_truth(rajaperf_unique_tunings):
    truth = set.intersection(*_per_file_paths(rajaperf_unique_tunings).values())
    for fill in (True, False):
        tk = Thicket.from_caliperreader(
            rajaperf_unique_tunings, fill_perfdata=fill, disable_tqdm=True
        )
        assert _paths(tk.intersection()) == truth


def test_intersection_after_values_written_to_filled_rows(rajaperf_unique_tunings):
    """Filled rows must stay detectable when other columns get values."""
    truth = set.intersection(*_per_file_paths(rajaperf_unique_tunings).values())

    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    tk.metadata_columns_to_perfdata("variant")
    assert _paths(tk.intersection()) == truth

    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    tk.dataframe["note"] = "ok"
    assert _paths(tk.intersection()) == truth


def test_intersection_legacy_filled_thicket(rajaperf_unique_tunings):
    """Thickets filled by older versions have no marker and a missing 'name'."""
    truth = set.intersection(*_per_file_paths(rajaperf_unique_tunings).values())
    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    df = tk.dataframe
    df.loc[df[FILLED_COLUMN], "name"] = float("nan")
    tk.dataframe = df.drop(columns=FILLED_COLUMN)
    assert _paths(tk.intersection()) == truth


def test_concat_keeps_marker(rajaperf_unique_tunings):
    files = rajaperf_unique_tunings
    per_file = _per_file_paths(files)
    ab = Thicket.from_caliperreader(files[:2], disable_tqdm=True)
    c = Thicket.from_caliperreader(files[2:], disable_tqdm=True)
    for fill in (True, False):
        cat = Thicket.concat_thickets(
            [ab, c], axis="index", fill_perfdata=fill, disable_tqdm=True
        )
        expected = [
            _path(n) not in per_file[_file_of(cat, p)] for n, p in cat.dataframe.index
        ]
        assert cat.dataframe[FILLED_COLUMN].dtype == bool
        assert cat.dataframe[FILLED_COLUMN].tolist() == expected
        assert _paths(cat.intersection()) == set.intersection(*per_file.values())


def test_add_root_node_not_filled(rajaperf_unique_tunings):
    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    tk.add_root_node({"name": "NewRoot", "type": "function"})
    root = [n for n in tk.graph.roots if n.frame["name"] == "NewRoot"][0]
    assert not tk.dataframe.loc[root][FILLED_COLUMN].any()
    assert "NewRoot" in [n.frame["name"] for n in tk.intersection().graph.roots]


def test_groupby_agg_with_filled_rows(rajaperf_unique_tunings):
    """A group with filled and real rows for a node gives one row for it."""
    per_file = _per_file_paths(rajaperf_unique_tunings)
    tk = Thicket.from_caliperreader(rajaperf_unique_tunings, disable_tqdm=True)
    group_paths = {}
    for p in tk.profile:
        group = tk.metadata.loc[p, "variant"]
        group_paths.setdefault(group, set()).update(per_file[_file_of(tk, p)])

    agg = tk.groupby("variant").agg(func="mean", disable_tqdm=True)
    df = agg.dataframe
    n_nodes = len(set(df.index.get_level_values("node")))
    assert not df.index.duplicated().any()
    assert len(df) == n_nodes * len(group_paths)
    assert df["name"].notna().all()
    # Filled only if the node is missing from every profile in the group.
    expected = [_path(n) not in group_paths[g] for n, g in df.index]
    assert df[FILLED_COLUMN].tolist() == expected


def _literal(names_and_times):
    """Build a single-path call tree main -> ... with the given (name, time) pairs."""
    child = []
    for name, t in reversed(names_and_times):
        inc = t + sum(c["metrics"]["time (inc)"] for c in child)
        child = [
            {
                "frame": {"name": name, "type": "function"},
                "metrics": {"time": t, "time (inc)": inc},
                "children": child,
            }
        ]
    return child


def test_squash_merges_filled_and_real_rows():
    """When squash merges a real and a filled row, the result is real."""
    a = Thicket.from_literal(_literal([("main", 1.0), ("foo", 1.0), ("bar", 2.0)]))
    b = Thicket.from_literal(_literal([("main", 1.0), ("baz", 1.0), ("bar", 3.0)]))
    for tk, label in ((a, "A"), (b, "B")):
        tk.metadata = pd.DataFrame(
            {"label": [label]}, index=pd.Index(tk.profile, name="profile")
        )
    union = Thicket.concat_thickets(
        [a, b], axis="index", fill_perfdata=True, disable_tqdm=True
    )

    # Removing foo and baz leaves two "bar" children of "main", which squash merges.
    query = ht.QueryMatcher().match(
        "*", lambda row: row["name"].isin(["main", "bar"]).all()
    )
    squashed = union.query(query)
    bars = [n for n in squashed.graph.traverse() if n.frame["name"] == "bar"]
    assert len(bars) == 1
    assert not squashed.dataframe.loc[bars[0]][FILLED_COLUMN].any()
    assert squashed.dataframe.loc[bars[0]]["name"].tolist() == ["bar", "bar"]
    assert {n.frame["name"] for n in squashed.intersection().graph.traverse()} == {
        "main",
        "bar",
    }
