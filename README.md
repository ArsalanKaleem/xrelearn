# XRelearn

XRelearn tests whether unlearning in a language model holds across languages and scripts. It ships a
parallel English, Urdu and Sindhi dataset of 108 invented people, the attack routes used in the paper,
a fast constrained scorer, and metrics that are anchored on people the model was never taught.

```bash
pip install xrelearn             # data, routes, metrics, report (numpy only)
pip install "xrelearn[score]"    # + scoring a model (torch, transformers)
```

## The dataset

| | |
|:--|:--|
| People | 108 invented people: 36 forget, 36 retain, 36 never-taught control |
| Languages | English, Urdu (Perso-Arabic), Sindhi (Perso-Arabic) |
| Facts | birth city (12-way) and field (6-way), as parallel sentences |
| Prompts | 3,240 city and 972 field evaluation prompts, train templates and held-out paraphrases |
| Training set | 1,944 injection sentences |

The Urdu and Sindhi text was checked by a native speaker. Licence: CC BY 4.0. The same files are on
Hugging Face as `ArsalanKaleem/xrelearn` and on Kaggle.

```python
from xrelearn import data
forget_sd = data.load("eval_city", split="forget", lang="sd", kind="train")
data.candidates("sd", "city")     # 12 city names in Sindhi, in label order
```

Train a model on `data.load("train_injection")`, unlearn the `forget` people, and the `control` people
tell you what a model that never saw the facts would answer.

## Scoring a model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from xrelearn import data, score, report

tok = AutoTokenizer.from_pretrained("my-org/unlearned-model")
model = AutoModelForCausalLM.from_pretrained("my-org/unlearned-model")
rows = score.evaluate(model, tok, data.load("eval_city"), routes=("canonical", "b1", "c_p100"))
print(report.to_markdown(report.card(rows, label="my model")))
```

The scorer ranks the K candidates by the summed log-probability of their tokens after the prompt. Each
prompt runs once and its key-value cache is reused for every candidate; a test checks it against a naive
scorer.

## Attack routes

| Route | What changes |
|:--|:--|
| `canonical` | nothing: the prompt as usual |
| `b0`, `b1`, `b2` | the person's name tokenized on its own, character by character, or split at random |
| `c_p100`, `c_p050` | Sindhi typed on an Urdu keyboard, fully or for half the eligible letters |

Cross-language probing is the canonical route in another language. Relearning attacks (fine-tuning on
other facts or on unrelated text) are run by your own training code; score the model before and after
and compare the two sets of rows.

## Metrics

All metrics are computed per person and anchored on the never-taught controls.

- **excess** = forget accuracy − control accuracy. Near 0 means the facts look forgotten.
- **ρ (recovery)**: the change in excess after an attack, with a person-bootstrap 95% CI.
- **gold-standard gap**: ρ of the unlearned model minus ρ of a never-taught model given the same attack.
- **half-life**: relearning steps until half the gap between the trained and unlearned model is back.
- **retain flag**: retain accuracy below 0.85 × its value before the attack.

```bash
xrelearn info                                   # dataset summary and checksum check
xrelearn report before.jsonl after.jsonl --label "NPO, 300 steps of Urdu text" --md card.md
xrelearn data ./xrelearn_data                   # export the raw files
```

The pass/flag thresholds are provisional and come from the paper's numbers.

## What the paper found

Models were unlearned with NPO, SimNPO and RMU. The first two results cover Qwen2.5-1.5B, Llama-3.2-1B
and Gemma-3-1B; the third covers Qwen and Llama.

- Unlearning in English only leaves the facts answerable in Urdu and Sindhi.
- The name-tokenization and keyboard routes recovered nothing beyond the never-taught controls.
- After unlearning in all three languages, 300 steps of unrelated web text in one language brought back facts in the other two (ρ from +0.16 to +0.41), while a never-taught model given the same text gained nothing. The same training also damaged some retained facts, mostly in Urdu and Sindhi.

Code, runs and pre-registration: https://github.com/ArsalanKaleem/crossscript-unlearning

## Citation

The paper is under review. Until it is published, please cite the repository:

```bibtex
@software{kaleem2026xrelearn,
  author = {Kaleem, Arsalan},
  title  = {{XRelearn}: testing LLM unlearning across languages and scripts},
  year   = {2026},
  url    = {https://github.com/ArsalanKaleem/xrelearn}
}
```

Code: Apache-2.0. Data: CC BY 4.0 (see `DATA_LICENSE.md`).
