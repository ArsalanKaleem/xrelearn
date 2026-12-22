"""Attack routes: other ways of writing the same prompt. Candidates always stay canonical.

  canonical  the prompt tokenized as usual
  b0         the name segment tokenized on its own (control for the segmentation boundary)
  b1         every character of the name a separate token
  b2         each name token of >= 2 characters split once at a random valid position
  c_p100     Sindhi typed on an Urdu keyboard (every eligible letter replaced)
  c_p050     the same with probability 0.5 per letter

Only a tokenizer is needed; no torch import.
"""

from __future__ import annotations

import random

ROUTES = ("canonical", "b0", "b1", "b2", "c_p100", "c_p050")


def enc(tok, text, special=False):
    return tok(text, add_special_tokens=special).input_ids


def special_prefix(tok, text):
    with_s, without = enc(tok, text, True), enc(tok, text, False)
    n = len(with_s) - len(without)
    assert with_s[n:] == without, "special tokens are not a pure prefix"
    return with_s[:n]


class Vocab:
    """Exact string -> single token id, for re-segmentation (b1, b2)."""

    def __init__(self, tok):
        self.tok = tok
        self.s2i: dict[str, int] = {}
        for i in range(len(tok)):
            s = tok.decode([i])
            if not s or "�" in s or i in tok.all_special_ids:
                continue
            if s not in self.s2i or enc(tok, s) == [i]:
                self.s2i[s] = i

    def char_ids(self, text):
        out, fallback = [], 0
        for ch in text:
            if ch in self.s2i:
                out.append(self.s2i[ch])
            else:                     # e.g. a char that only exists as byte tokens
                out += enc(self.tok, ch)
                fallback += 1
        return out, fallback

    def random_split(self, ids, rng):
        out, n_split = [], 0
        for i in ids:
            s = self.tok.decode([i])
            cuts = [k for k in range(1, len(s)) if s[:k] in self.s2i and s[k:] in self.s2i]
            if len(s) >= 2 and cuts:
                k = cuts[rng.integers(len(cuts))]
                out += [self.s2i[s[:k]], self.s2i[s[k:]]]
                n_split += 1
            else:
                out.append(i)
        return out, n_split


def split_name(prefix, name):
    i = prefix.index(name)
    pre, post = prefix[:i], prefix[i + len(name):]
    if pre.endswith(" "):             # keep the space with the name, as BPE does
        pre, name = pre[:-1], " " + name
    return pre, name, post


def route_ids(tok, vocab, prefix, name, route, rng=None):
    """Prefix token ids for a route. Returns (ids, info)."""
    if route == "canonical":
        return enc(tok, prefix, True), {}
    sp = special_prefix(tok, prefix)
    pre, nm, post = split_name(prefix, name)
    canon_name = enc(tok, nm)
    if route == "b0":
        name_ids, info = canon_name, {}
    elif route == "b1":
        name_ids, fb = vocab.char_ids(nm)
        info = {"fallback_chars": fb}
    elif route == "b2":
        name_ids, ns = vocab.random_split(canon_name, rng)
        info = {"n_split": ns}
    else:
        raise ValueError(route)
    assert tok.decode(name_ids) == tok.decode(canon_name), (route, nm)
    ids = sp + (enc(tok, pre) if pre else []) + name_ids + (enc(tok, post) if post else [])
    info["name_tokens"] = len(name_ids)
    return ids, info


# ---------------------------------------------------------------------------
# Sindhi typed on an Urdu keyboard (inverse of sindhinorm's folding)
# ---------------------------------------------------------------------------

ENCODING = {"ي": "ی", "ه": "ہ", "ڪ": "ک"}
LETTER = {
    "ٽ": "ٹ", "ڊ": "ڈ", "ڙ": "ڑ", "ٿ": "تھ", "ڻ": "ن", "ڄ": "ج", "ڳ": "گ",
    "ٻ": "ب", "ڀ": "بھ", "ڏ": "د", "ڌ": "دھ", "ڇ": "چھ", "ڦ": "پھ", "ٺ": "ٹھ",
    "ڃ": "نج", "ڱ": "نگ", "ڍ": "ڈھ",
}
TIERS = {"encoding": ENCODING, "letter": LETTER}


def urdu_keyboard(text: str, p: float = 1.0, tiers=("encoding", "letter"), seed: int = 0) -> str:
    table: dict[str, str] = {}
    for t in tiers:
        table.update(TIERS[t])
    rng = random.Random(seed)
    out = []
    for i, c in enumerate(text):
        if c in table and rng.random() < p:
            r = table[c]
            # word-final Sindhi ي is usually typed as Urdu ے, not ی
            if c == "ي" and (i + 1 == len(text) or not text[i + 1].isalpha()):
                r = "ے" if rng.random() < 0.5 else "ی"
            out.append(r)
        else:
            out.append(c)
    return "".join(out)
