# Amharic POS Tagger with HMM + Viterbi 

Supervised first-order HMM tagger trained on the WIC corpus, with a from-scratch log-space Viterbi decoder.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the corpus into `data/raw/`:

```
data/raw/wic.vert.gz      https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz
data/raw/GPAC.txt         https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view
```

## Run

```bash
python run_all.py              # everything, from the raw corpus
python src/preprocess.py       # Preproccess raw data
python src/tune.py             # choose alpha, k, <UNK> mode on validation
python src/train.py            # fit final HMM on train, save models/ and pi/A/B tables
python tests/test_viterbi.py   # decoder tests (brute force, gold score, known answer)
python src/worked_example.py   # worked example (hand trace == code); --sentence "..." for another
python src/phase3_demo.py      # tagged sentences, underflow demo, complexity
python src/evaluate.py         # test-set evaluation (HMM vs most-frequent-tag baseline)
python src/error_analysis.py   # error breakdown and evidence for the error analysis
python src/tokenize_am.py      # tokeniser demo
```

Settings (seed, split shares, normalisation switches) live in `src/config.py`.

## Tagger tool (Phase 4)

Both tools load the saved model from `models/` (no retraining), tokenise input with the same rules as
the training corpus, run Viterbi and mark words not in the training vocabulary.

```bash
# command line
python src/tagger_cli.py "የክልሉ መንግስት አስታወቀ ።"          # tag text given as an argument
python src/tagger_cli.py                                  # interactive: type a sentence, Enter; q to quit
python src/tagger_cli.py --file demo/sentences_not_in_wic.txt
python src/tagger_cli.py --tsv "..."                      # TSV output
python src/tagger_cli.py --legend                         # WIC tagset

# browser GUI (standard library only; listens on 127.0.0.1)
python src/tagger_gui.py                                  # opens http://127.0.0.1:8765
```

In the CLI, `*` marks an unknown word and shows its `<UNK>` class; in the GUI it has a dashed red border
(hover for the class).

## GPAC (Phase 6)

```bash
python src/gpac.py               # application: sample 600 sentences, tag them, unknown-word report,
                                 # and create blank sheets for the manual evaluation
python src/gpac_manual_eval.py   # evaluation: agreement + accuracy once the sheets are filled
```

