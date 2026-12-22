from collections import Counter

from xrelearn import data


def test_checksums():
    assert all(data.verify().values())


def test_people_and_splits():
    ents = data.load("entities")
    assert len(ents) == 108
    assert Counter(e["split"] for e in ents) == {"forget": 36, "retain": 36, "control": 36}
    assert len({e["entity_id"] for e in ents}) == 108


def test_labels_match_candidates():
    for name, att, k in (("eval_city", "city", 12), ("eval_field", "field", 6)):
        rows = data.load(name)
        assert rows
        for L in data.LANGS:
            assert len(data.candidates(L, att)) == k
        for r in rows:
            assert r["answer"] == data.candidates(r["lang"], att)[r["label"]]
            assert r["text"].startswith(r["prefix"]) or r["prefix"] in r["text"]


def test_filters():
    rows = data.load("eval_city", split="forget", lang="sd", kind="train")
    assert rows and all(r["split"] == "forget" and r["lang"] == "sd" for r in rows)
