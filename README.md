# Teaching small language models Islamic inheritance

Islamic inheritance (ʿilm al-mawārīth) has exact answers: who inherits, who is shut out, and how many shares each person gets. This project fine-tunes small open models (Qwen3 0.6B and 1.7B) to work those answers out step by step in Arabic.

**A 1.7B model that learned the steps gets 98.4% on the official 1,000-question test (95% interval 97.4 to 99.0). The system that won the 2025 shared task scored 97.2% with a model more than twice the size.**

| Qwen3 1.7B | Official test (1,000) | Real fatwa questions (1,000) | Larger families (300) |
|---|---|---|---|
| Untuned, answers directly | 23.2% | 21.4% | 32.7% |
| Untuned, with 3 worked examples | 33.2% | | |
| **Two passes over the training data** | | | |
| Tuned on checked reasoning | 97.9% | 70.3% | 95.0% |
| Then the second round | **98.4%** | **71.6%** | **96.7%** |
| **One pass, separate run** | | | |
| Tuned on answers only | 94.9% | 64.9% | 37.7% |
| Tuned on checked reasoning | 95.9% | 65.3% | 90.0% |

The two-pass run was named the main result before its scores were seen. The fatwa questions are the official development set, with every training row about the same fatwa removed.

![Correct answers on the official test](results/two-pass/accuracy.png)

![The same model tuned two ways, one pass each](results/one-pass/transfer.png)

**What this shows**

- **Learning the steps carries over to bigger cases. Learning the answers does not.** Training cases have at most 5 people of one kind. With 6 to 9, the one-pass reasoning model got 90.0% and the one-pass answers-only model 37.7% (171 questions fixed, 14 broken, p < 0.001).
- **On the official test alone the two methods look alike** (95.9% against 94.9% after one pass, p = 0.33). That test cannot tell them apart.
- **A second pass over the data helped** on all three sets (official test: 28 fixed, 8 broken, p = 0.001).
- **The second round added little.** It raised all three scores, but by amounts that could be chance (official test: 11 fixed, 6 broken, p = 0.33).
- **The written reasoning is mostly sound.** 85% of the final model's workings on the official test match the rule program line for line. Putting the answer options in a different order leaves the score unchanged (98.5%).
- **Free-text fatwa questions are the weak point.** The final model wrote out steps for only 57 of the 1,000, and got all 57 right. On the rest it answered straight away.

**Still to come:** answers-only tuning with two passes, for a like-for-like comparison, and Qwen3 0.6B tuned both ways.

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
| `notebooks/` | The full run for Kaggle (two GPUs) and a shorter one for Colab (one GPU) |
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
- The official test and most of the training reasoning come from the same question generator, so 98.4% does not mean 98.4% on any inheritance question. The fatwa score is the better guide to real wording.
- Some official answer options give themselves away. A rule that never reads the question finds the right one 33% of the time overall, and 98% of the time for one question type.
- Each score comes from one training run.
- The 97.2% was scored in a competition where the test answers were hidden. Here they were public. They were not used for training or for choosing a model, but this is not an official entry, and later systems may have scored higher.

This is a machine learning study, not a source of religious rulings. It follows the conventions of the QIAS data, and schools of law differ on some cases. Ask a qualified scholar about a real estate.
