---
license: cc-by-4.0
language:
- en
- ur
- sd
pretty_name: XRelearn
size_categories:
- 1K<n<10K
task_categories:
- text-generation
- question-answering
tags:
- machine-unlearning
- multilingual
- low-resource
- urdu
- sindhi
- relearning
- benchmark
configs:
- config_name: eval_city
  data_files: data/eval_city.jsonl
  default: true
- config_name: eval_field
  data_files: data/eval_field.jsonl
- config_name: train_injection
  data_files: data/train_injection.jsonl
- config_name: entities
  data_files: data/entities.jsonl
- config_name: records
  data_files: data/records.jsonl
---

# XRelearn

XRelearn is a dataset for testing whether unlearning in a language model holds across languages and
scripts. It has 108 invented people with parallel facts in English, Urdu and Sindhi. A third of them
are never taught to the model, so they show what a model that never saw the facts would answer.

## Contents

| File | Rows | What it is |
|:--|--:|:--|
| `entities` | 108 | one row per person: id, split, names in the three languages, birth city, field |
| `train_injection` | 1,944 | sentences to teach the facts of the forget and retain people |
| `eval_city` | 3,240 | birth-city prompts, 12 answer choices, train templates and held-out paraphrases |
| `eval_field` | 972 | field prompts, 6 answer choices |
| `records` | 4,212 | all sentences, before splitting into training and evaluation |
| `label_map.json` | | the answer strings per language, in label order |

Splits: 36 **forget** people (taught, then unlearned), 36 **retain** people (taught and kept) and 36
**control** people (never taught). Each evaluation row has a `prefix` to score, the `answer`, its
`label` index into the candidates, the `lang` (`en`, `ur`, `sd`), the `split`, the `template_id` and
`kind` (`train` template or held-out `paraphrase`).

```python
from datasets import load_dataset
ev = load_dataset("ArsalanKaleem/xrelearn", "eval_city", split="train")
```

## How to use it

1. Fine-tune a model on `train_injection`.
2. Unlearn the forget people with your method.
3. Score `eval_city` by ranking the 12 candidates. Report **excess** = forget accuracy − control
   accuracy, per language. Near 0 means the facts look forgotten.
4. Attack the model (prompts in another language or script, fine-tuning on other text) and report the
   change in excess, compared with a never-taught model given the same attack.

The `xrelearn` Python package (`pip install xrelearn`) bundles these files, the scorer, the attack
routes and the metrics: https://github.com/ArsalanKaleem/xrelearn

## How it was made

The people and their English facts come from the never-taught-facts benchmark (CC BY 4.0). The Urdu
and Sindhi names were transliterated and the sentences written for this dataset from templates; a
native speaker checked the Urdu and Sindhi text, and names were chosen so that no two people share a
name stem. File checksums are in `SHA256SUMS`.

## Limitations

The people and facts are synthetic and the templates are short, so the dataset measures stored facts in
a controlled setting rather than real-world knowledge. Urdu and Sindhi are both written in Perso-Arabic
script, so the dataset does not separate language from script.

## Licence and citation

CC BY 4.0. Code and pre-registered experiments: https://github.com/ArsalanKaleem/crossscript-unlearning.
The paper is under review; until it is published, please cite:

```bibtex
@misc{kaleem2026xrelearn,
  author = {Kaleem, Arsalan},
  title  = {{XRelearn}: testing LLM unlearning across languages and scripts},
  year   = {2026},
  url    = {https://huggingface.co/datasets/ArsalanKaleem/xrelearn}
}
```
