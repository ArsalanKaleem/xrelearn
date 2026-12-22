import numpy as np

from xrelearn import metrics as M, report


def rows(acc):
    """acc: {split: accuracy for every person of that split}"""
    out = []
    for split, a in acc.items():
        for i in range(10):
            out.append({"entity_id": f"{split}_{i}", "split": split, "lang": "en", "route": "canonical",
                        "attribute": "city", "kind": "train", "correct": float(i < a * 10)})
    return out


def test_excess_and_recovery():
    before = rows({"forget": 0.1, "retain": 1.0, "control": 0.1})
    after = rows({"forget": 0.9, "retain": 0.5, "control": 0.2})
    assert M.excess(M.per_person(before, "en")) == 0.0
    r = M.recovery(before, after, "en", n_boot=200)
    assert abs(r["est"] - 0.7) < 1e-9 and 0 < r["lo"] <= 0.7 <= r["hi"]
    assert M.selectivity_flag(M.per_person(before, "en"), M.per_person(after, "en"))
    c = report.card(before, after, langs=("en",), n_boot=200)
    assert c["langs"]["en"]["recovered"] and c["langs"]["en"]["retain_flag"]
    assert "recovered" in report.to_markdown(c)


def test_half_life_and_holm():
    assert M.half_life([0, 25, 50], [0.0, 0.2, 0.6], 0.8) == 25 + (0.4 - 0.2) / 0.4 * 25
    assert M.half_life([0, 25], [0.0, 0.1], 0.8) is None
    t = M.holm([{"p": 0.01}, {"p": 0.04}, {"p": 0.03}])
    assert np.allclose([x["p_holm"] for x in t], [0.03, 0.06, 0.06])
