# Teaching small language models Islamic inheritance

Islamic inheritance (ʿilm al-mawārīth) has exact answers: who inherits, who is shut out, and how many shares each person gets. This project fine-tunes small open models (Qwen3 0.6B and 1.7B) to work those answers out step by step in Arabic.

**Status: the training run is queued on Kaggle. Results will be added here when it finishes.**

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

## Run it

```bash
pip install -r requirements.txt
git clone https://github.com/bouchekif/inheritance_evaluation qias

python src/prepare.py --qias qias/data
python src/train.py --model Qwen/Qwen3-1.7B --name steps-1.7B --mode steps
```

`QIAS=qias/data pytest` tests the rule program on textbook cases and against the official answers.

## Limits

This is a machine learning study, not a source of religious rulings. It follows the conventions of the QIAS data, and schools of law differ on some cases. Ask a qualified scholar about a real estate.
