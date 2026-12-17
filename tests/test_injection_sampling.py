import numpy as np

from longarc.inject import inclination_cosine, injection_seed


def test_seed_is_stable_and_distinguishes_adjacent_integer_ids():
    assert injection_seed(101, 5, 10) == injection_seed(101, 5.0, 10.0)
    assert injection_seed(101, 5, 10) != injection_seed(102, 5, 10)
    sid = 4557629495620225792
    assert injection_seed(sid, 5, 30) != injection_seed(sid + 1, 5, 30)
    assert 0 <= injection_seed(101, None, None) < 2**63


def test_one_trial_has_randomized_sign():
    values = [inclination_cosine(i, 5, 10, 0, 1, 12) for i in range(32)]
    assert any(x < 0 for x in values) and any(x > 0 for x in values)


def test_trials_cover_absolute_strata_and_balance_signs():
    n = 8
    vals = np.array([inclination_cosine(42, 5, 10, t, n, 7) for t in range(n)])
    assert sorted((np.abs(vals) * n).astype(int).tolist()) == list(range(n))
    assert (vals > 0).sum() == (vals < 0).sum() == n // 2


def test_cli_stable_across_shards_and_plans(tmp_path, monkeypatch):
    import pandas as pd
    from longarc import pipeline
    from longarc.cli import main

    ids = [4557629495620225792, 4557629495620225793]
    targets = tmp_path / "targets.csv"
    pd.DataFrame(dict(source_id=ids, name=["a", "b"], ra=12., dec=40.)).to_csv(targets, index=False)
    for field in ("a", "b"):
        (tmp_path / f"{field}_dl.json").write_text("{}")
    monkeypatch.setattr(pipeline, "setup_single", lambda field, target, *a: (field, target))
    monkeypatch.setattr(pipeline, "injection_row", lambda *args, **kw: kw)
    def run(shard):
        out = tmp_path / "result.csv"
        main(["inject", str(targets), "--workdir", str(tmp_path), "--out", str(out),
              "--shard", shard, "--seed", "4", "--trials", "4", "--periods", "30",
              "--masses", "5", "--rv", "none", "gaia"])
        return pd.read_csv(out)
    all_rows = run("1/1")
    split = pd.concat([run("1/2"), run("2/2")], ignore_index=True)
    pd.testing.assert_frame_equal(all_rows, split)
    assert len(all_rows) == 20 and all_rows.m2.isna().sum() == 4
    assert all_rows.seed.nunique() == 10
    assert all_rows.groupby("seed").size().eq(2).all()
    assert all_rows.groupby("seed").cosi.nunique().max() == 1
