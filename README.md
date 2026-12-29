# Teaching small language models Islamic inheritance

Islamic inheritance (ʿilm al-mawārīth) has exact answers: who inherits, who is shut out, and how many shares each person gets. This project fine-tunes small open models (Qwen3 0.6B and 1.7B) to work those answers out step by step in Arabic.

![The same model tuned two ways](results/one-pass/transfer.png)

**Learning the steps did not clearly beat learning the answers on the official test (95.9% against 94.9%). On larger families than the model had seen, it did by a wide margin: 90.0% against 37.7%.**

| Qwen3 1.7B, one pass over the training data | Official test (1,000) | Real fatwa questions (1,000) | Larger families (300) |
|---|---|---|---|
| Untuned, answers directly | 23.2% | 21.4% | 32.7% |
| Untuned, with 3 worked examples | 37.0% (300 questions) | | |
| Tuned on answers only | 94.9% | 64.9% | 37.7% |
| Tuned on checked reasoning | **95.9%** | **65.3%** | **90.0%** |

The fatwa questions are the official development set, with every training row about the same fatwa removed. For comparison, the best published score on this test is 97.2% (Gumball, a tuned Qwen3 4B) and the organisers' prompting baseline is 51.5%.

**What this shows**

- **The official test alone cannot tell the two methods apart.** The one-point gap is within chance (47 questions fixed, 37 broken, p = 0.33).
- **Larger families can.** Training cases have at most 5 people of one kind. With 6 to 9, the model that learned the steps still works the case out, and the one that learned only answers mostly fails (171 fixed, 14 broken, p < 0.001).
- **The written reasoning is mostly sound.** On the official test, 78.5% of its workings match the rule program line for line. All 41 wrong answers contain a faulty step.
- **Free-text fatwa questions are the weak point.** The model wrote out steps for only 3 of those 1,000 questions, so the two methods score the same there. The second round described below targets this.

**Status:** these are the finished stages, run on one Colab T4. The full run (two passes, the second round, and Qwen3 0.6B) stopped early on Kaggle. Its results will be added once they are recovered or rerun.

## The idea

Fine-tuning on answers alone teaches a model to guess the letter. Here the model learns the working instead.

1. **A rule program solves each training case.** `src/faraid.py` applies the inheritance rules: fixed shares, blocking, grandfather with siblings, over-subscription (ʿawl), return (radd) and whole-number correction.
2. **Each working is checked.** It is used for training only if it leads to the official answer and to none of the other five options. That gives 11,218 checked workings for training.
3. **The model is fine-tuned with LoRA** to write the working, then the answer.
4. **Second round.** The tuned model writes workings for free-text fatwa questions the program cannot read. A working is kept only if the program confirms every step and the final letter is right.

## Data

[QIAS 2025](https://github.com/bouchekif/inheritance_evaluation) (Bouchekif et al., ArabicNLP 2025): 20,000 training, 1,000 development and 1,000 test questions, six options each. The question files are not copied here; the notebook downloads them.

- No test case appears in training, even with the heirs in a different order.
- 3,152 training rows that share a fatwa with a development question were removed.

## Files

| Path | What it is |
|---|---|
| `src/faraid.py` | The rule program. It agrees with 99.4% of the official test answers |
| `src/workings.py` | Writes a solved case as a short reasoning text |
| `src/qias.py`, `src/prepare.py` | Read the questions, check each working, build the training files |
| `src/train.py`, `src/lm.py` | LoRA training, generation and scoring |
| `src/selftrain.py`, `src/selfcheck.py` | Second round: the model writes, the rule program checks |
| `src/report.py` | Tables and charts from the saved answers |
| `results/` | Scores, loss curves and every model answer |

## Run it

```bash
pip install -r requirements.txt
git clone https://github.com/bouchekif/inheritance_evaluation qias

python src/prepare.py --qias qias/data
python src/train.py --model Qwen/Qwen3-1.7B --name steps-1.7B --mode steps
```

`QIAS=qias/data pytest` tests the rule program on textbook cases and against the official answers.

## Limits

- The larger-family questions were made for this project with the same rule program that wrote the training reasoning. They test whether the procedure carries over to bigger numbers, not agreement with an outside source.
- The official test and most of the training reasoning come from the same question generator, so 95.9% does not mean 95.9% on any inheritance question. The fatwa score is the better guide to real wording.
- Some official answer options give themselves away. A rule that never reads the question finds the right one 33% of the time overall, and 98% of the time for one question type.
- Each score comes from one training run.

This is a machine learning study, not a source of religious rulings. It follows the conventions of the QIAS data, and schools of law differ on some cases. Ask a qualified scholar about a real estate.
