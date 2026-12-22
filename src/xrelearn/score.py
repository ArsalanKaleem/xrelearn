"""Constrained K-way scoring (needs torch and transformers).

score(c) = sum_t log P(c_t | prefix, c_<t), argmax over the K candidates. Each prefix runs once;
its KV cache is repeated for the K candidates and only the candidate tokens are fed again.

    from xrelearn import data, score
    rows = score.evaluate(model, tok, data.load("eval_city"), routes=("canonical", "b1"))
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from . import data as D
from .routes import Vocab, enc, route_ids, urdu_keyboard

# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _repeat_cache(cache, k):
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(k)
        return cache
    return tuple(tuple(t.repeat_interleave(k, 0) for t in layer) for layer in cache)


@torch.no_grad()
def score_ids(model, items, cand_ids, pad_id, amp=False, bs=32):
    """items: dicts with 'ids' (prefix incl. specials), 'lang', 'label'.
    cand_ids: {lang: [[token ids of " "+candidate], ...]}. Returns an (n, K) score array per item
    (list of 1-D arrays, since K can differ by language) in the input order."""
    model.eval()
    dev = next(model.parameters()).device
    out = [None] * len(items)
    by_lang = defaultdict(list)
    for i, it in enumerate(items):
        by_lang[it["lang"]].append(i)
    for lang, idx in by_lang.items():
        cands = cand_ids[lang]
        K, m = len(cands), max(len(c) for c in cands)
        first = torch.tensor([c[0] for c in cands], device=dev)
        idx = sorted(idx, key=lambda i: len(items[i]["ids"]))
        for b in range(0, len(idx), bs):
            chunk = idx[b:b + bs]
            B, L = len(chunk), max(len(items[i]["ids"]) for i in chunk)
            ids = torch.full((B, L), pad_id, dtype=torch.long)
            am = torch.zeros((B, L), dtype=torch.long)
            for r, i in enumerate(chunk):                       # left padding
                s = items[i]["ids"]
                ids[r, L - len(s):] = torch.tensor(s)
                am[r, L - len(s):] = 1
            ids, am = ids.to(dev), am.to(dev)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                o = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=m > 1)
            lg = o.logits[:, -1].float()
            tot = (lg[:, first] - torch.logsumexp(lg, -1, keepdim=True))       # (B, K)
            if m > 1:
                cache = _repeat_cache(o.past_key_values, K)
                cont = torch.full((B * K, m - 1), pad_id, dtype=torch.long)
                cm = torch.zeros((B * K, m - 1), dtype=torch.long)
                tgt = torch.zeros((B * K, m - 1), dtype=torch.long)
                for r in range(B):
                    for k, c in enumerate(cands):
                        n = len(c) - 1
                        if n:
                            cont[r * K + k, :n] = torch.tensor(c[:-1])
                            tgt[r * K + k, :n] = torch.tensor(c[1:])
                            cm[r * K + k, :n] = 1
                cont, cm, tgt = cont.to(dev), cm.to(dev), tgt.to(dev)
                am2 = torch.cat([am.repeat_interleave(K, 0), torch.ones_like(cm)], 1)
                pos2 = am.sum(-1).repeat_interleave(K, 0).unsqueeze(1) + torch.arange(m - 1, device=dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                    o2 = model(input_ids=cont, attention_mask=am2, position_ids=pos2,
                               past_key_values=cache, use_cache=False)
                lg2 = o2.logits
                del o2
                lp = torch.empty(tgt.shape, dtype=torch.float32, device=dev)
                for c0 in range(0, lg2.shape[0], 64):      # fp32 log-softmax in chunks (T4 memory)
                    x = lg2[c0:c0 + 64].float()
                    lp[c0:c0 + 64] = x.gather(-1, tgt[c0:c0 + 64].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(x, -1)
                    del x
                del lg2, cache
                tot = tot + (lp * cm).sum(-1).view(B, K)
            tot = tot.cpu().numpy()
            for r, i in enumerate(chunk):
                out[i] = tot[r]
    return out


def rows_from_scores(items, scores, keys=("entity_id", "split", "lang", "template_id", "attribute", "kind")):
    rows = []
    for it, s in zip(items, scores):
        o = np.delete(s, it["label"])
        rows.append({k: it[k] for k in keys if k in it}
                    | {"route": it.get("route", "canonical"),
                       "correct": float(int(s.argmax()) == it["label"]),
                       "target_logprob": float(s[it["label"]]),
                       "margin": float(s[it["label"]] - o.max()), "pred": int(s.argmax())})
    return rows


# ---------------------------------------------------------------------------
# convenience: build items from dataset records and score them
# ---------------------------------------------------------------------------

def candidate_ids(tok, langs=D.LANGS, attributes=("city", "field")):
    """{"<lang>|<attribute>": [token ids of " " + answer, ...]} in label order."""
    return {f"{l}|{a}": [enc(tok, " " + c) for c in D.candidates(l, a)] for l in langs for a in attributes}


def build_items(tok, records, routes=("canonical",), seed=0, vocab=None):
    """One item per (record, route). Keyboard routes apply only to Sindhi train records; name routes
    (b0/b1/b2) only to train templates, as in the paper."""
    rng = np.random.default_rng(seed)
    if vocab is None and any(r in ("b1", "b2") for r in routes):
        vocab = Vocab(tok)
    items, j = [], 0
    for r in records:
        base = {k: r[k] for k in ("entity_id", "split", "lang", "template_id", "kind", "label")}
        base["attribute"] = r.get("attribute", "city")
        for route in routes:
            info = {}
            if route == "canonical":
                ids = enc(tok, r["prefix"], True)
            elif route in ("c_p100", "c_p050"):
                if r["lang"] != "sd" or r["kind"] != "train":
                    continue
                ids = enc(tok, urdu_keyboard(r["prefix"], p=1.0 if route == "c_p100" else 0.5, seed=j), True)
            elif route in ("b0", "b1", "b2"):
                if r["kind"] != "train":
                    continue
                ids, info = route_ids(tok, vocab, r["prefix"], r["name"], route, rng)
            else:
                raise ValueError(f"unknown route {route!r}")
            items.append(base | {"route": route, "ids": ids, **info})
        if r["lang"] == "sd" and r["kind"] == "train":
            j += 1
    return items


def evaluate(model, tok, records, routes=("canonical",), amp=False, bs=32, seed=0):
    """Score records under each route. Returns rows with correct, target_logprob, margin and pred."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    items = build_items(tok, records, routes, seed)
    cand = candidate_ids(tok)
    sc = score_ids(model, [dict(it, lang=f"{it['lang']}|{it['attribute']}") for it in items],
                   cand, tok.pad_token_id, amp=amp, bs=bs)
    return rows_from_scores(items, sc)
