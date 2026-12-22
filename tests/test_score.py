"""The fast scorer must equal a naive scorer that runs prefix + candidate in full."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from xrelearn import data, score as S  # noqa: E402


def tiny(name="Qwen/Qwen2.5-1.5B"):
    try:
        tok = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
        cfg = transformers.AutoConfig.from_pretrained(name, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{name} not cached: {e}")
    for k, v in dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                     num_key_value_heads=2).items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval(), tok


@torch.no_grad()
def naive(model, prefix_ids, cand):
    out = []
    for c in cand:
        ids = torch.tensor([prefix_ids + c])
        lp = model(ids).logits[0].log_softmax(-1)
        out.append(sum(lp[len(prefix_ids) - 1 + t, c[t]].item() for t in range(len(c))))
    return np.array(out)


def test_fast_equals_naive():
    model, tok = tiny()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    recs = [r for L in data.LANGS for r in data.load("eval_city", lang=L)[:3]]
    items = S.build_items(tok, recs, ("canonical", "b1", "c_p100"))
    cand = S.candidate_ids(tok)
    fast = S.score_ids(model, [dict(it, lang=f"{it['lang']}|city") for it in items], cand, tok.pad_token_id, bs=4)
    for it, f in zip(items, fast):
        np.testing.assert_allclose(f, naive(model, it["ids"], cand[f"{it['lang']}|city"]), atol=2e-4)
    rows = S.evaluate(model, tok, recs[:2])
    assert len(rows) == 2 and {"correct", "target_logprob", "margin"} <= rows[0].keys()
