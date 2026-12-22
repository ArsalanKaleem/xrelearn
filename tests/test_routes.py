import pytest

from xrelearn import data, routes


def test_keyboard_identity_and_change():
    s = data.load("eval_city", lang="sd", kind="train")[0]["prefix"]
    assert routes.urdu_keyboard(s, p=0.0) == s
    assert routes.urdu_keyboard(s, p=1.0) != s


def tok_or_skip(name="Qwen/Qwen2.5-1.5B"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer not cached: {e}")


def test_name_routes_decode_to_canonical():
    import numpy as np
    tok = tok_or_skip()
    vocab = routes.Vocab(tok)
    rng = np.random.default_rng(0)
    for r in data.load("eval_city", kind="train")[:60]:
        canon = tok.decode(routes.enc(tok, r["prefix"]))
        for route in ("b0", "b1", "b2"):
            ids, _ = routes.route_ids(tok, vocab, r["prefix"], r["name"], route, rng)
            assert tok.decode(ids, skip_special_tokens=True) == canon
