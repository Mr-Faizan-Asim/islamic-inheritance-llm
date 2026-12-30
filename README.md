# Teaching small language models Islamic inheritance

Islamic inheritance (ʿilm al-mawārīth) has exact answers: who inherits, who is shut out, and how many shares each person gets. This project fine-tunes small open models (Qwen3 0.6B and 1.7B) to work those answers out step by step in Arabic.

**Trained on checked reasoning, a 1.7B model gets 98.4% on the official 1,000-question test (95% interval 97.4 to 99.0), and a 0.6B model gets 97.8% (96.7 to 98.5). The system that won the 2025 shared task scored 97.2% with a tuned 4B model.**

| | Official test (1,000) | Real fatwa questions (1,000) | Larger families (300) |
|---|---|---|---|
| **Qwen3 1.7B** | | | |
| Untuned, answers directly | 23.2% | 21.4% | 32.7% |
| Untuned, with 3 worked examples | 33.2% | | |
| Tuned on answers only | 95.7% | **74.1%** | 39.7% |
| Tuned on checked reasoning | 97.9% | 70.3% | 95.0% |
| Then the second round | **98.4%** | 71.6% | **96.7%** |
| **Qwen3 0.6B** | | | |
| Tuned on answers only | 95.2% | 68.2% | 38.0% |
| Tuned on checked reasoning | 97.8% | 68.6% | 93.3% |

Before the second round, every tuned model saw the same training questions twice. The fatwa questions are the official development set, with every training row about the same fatwa removed.

![Correct answers on the official test](results/two-pass/accuracy.png)

![The same 1.7B model tuned two ways](results/two-pass/transfer.png)

**What this shows**

- **Learning the steps carries over to bigger cases. Learning the answers does not.** Training cases have at most 5 people of one kind. With 6 to 9, the 1.7B reasoning model got 95.0% and the answers-only model 39.7% (170 questions fixed, 4 broken, p < 0.001). The 0.6B models show the same gap.
- **It also wins on the official test,** by a smaller margin: 97.9% against 95.7% for 1.7B (p = 0.005) and 97.8% against 95.2% for 0.6B (p = 0.002).
- **Small is enough here.** With checked reasoning, the 0.6B model is level with the 1.7B one on the official test (13 questions one way, 14 the other).
- **On free-text fatwa questions, answers-only training is better.** The 1.7B answers-only model got 74.1% against 70.3% (p = 0.006). The reasoning models rarely wrote steps for these questions: 34 of 1,000 for 1.7B, all 34 right. On the rest they answered straight away, and less well than the model trained only to answer.
- **The second round added little.** It raised all three scores, but by amounts that could be chance (official test: 11 fixed, 6 broken, p = 0.33). On fatwa questions it still sits below the answers-only model, 71.6% against 74.1% (p = 0.07).
- **The written reasoning is mostly sound.** 85% of the final model's workings on the official test match the rule program line for line. Putting the answer options in a different order leaves its score unchanged (98.5%).

p values come from an exact McNemar test on the same questions.

### One pass over the data

An earlier, separate run of the 1.7B model with one pass instead of two. The two-pass run was named the main result before its scores were seen.

| Qwen3 1.7B, one pass | Official test | Real fatwa questions | Larger families |
|---|---|---|---|
| Tuned on answers only | 94.9% | 64.9% | 37.7% |
| Tuned on checked reasoning | 95.9% | 65.3% | 90.0% |

After one pass the two methods could not be told apart on the official test (p = 0.33) or the fatwa questions (p = 0.83). The second pass helped the reasoning model on all three sets, and the answers-only model mainly on fatwa questions.

## The idea

Fine-tuning on answers alone teaches a model to guess the letter. Here the model learns the working instead.

1. **A rule program solves each training case.** `src/faraid.py` applies the inheritance rules: fixed shares, blocking, grandfather with siblings, over-subscription (ʿawl), return (radd) and whole-number correction.
2. **Each working is checked.** It is used for training only if it leads to the official answer and to none of the other five options. That gives 11,218 checked workings for training.
3. **The model is fine-tuned with LoRA** to write the working, then the answer.
4. **Second round.** The tuned model writes workings for free-text fatwa questions the program cannot read. A working is kept only if the program confirms every step and the final letter is right.

## Data

[QIAS 2025](https://github.com/bouchekif/inheritance_evaluation) (Bouchekif et al., ArabicNLP 2025): 20,000 training, 1,000 development and 1,000 test questions, six options each. The question files are not copied here; the notebook downloads them. The dataset belongs to its authors. If you use it, cite their paper:

> Abdessalam Bouchekif, Samer Rashwani, Heba Sbahi, Shahd Gaben, Mutaz Al-Khatib and Mohammed Ghaly. "Assessing Large Language Models on Islamic Legal Reasoning: Evidence from Inheritance Law Evaluation." Proceedings of the Third Arabic Natural Language Processing Conference (ArabicNLP 2025), Association for Computational Linguistics, November 2025.

The base models are Qwen3 [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), released by the Qwen team under Apache 2.0.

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
- Each score comes from one training run. The two-pass models were trained in two Kaggle sessions on identical data.
- Letting the untuned model think freely is not in the table. Cut off at 3,072 tokens, it finished only 6 of 200 questions, so that score would not be fair.
- The 97.2% was scored in a competition where the test answers were hidden. Here they were public. They were not used for training or for choosing a model, but this is not an official entry, and later systems may have scored higher.

This is a machine learning study, not a source of religious rulings. It follows the conventions of the QIAS data, and schools of law differ on some cases. Ask a qualified scholar about a real estate.
