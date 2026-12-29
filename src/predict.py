"""Ask a trained model one question."""
import argparse
from lm import *
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B"); ap.add_argument("--adapter", required=True)
ap.add_argument("--question", required=True); ap.add_argument("--options", nargs=6, required=True)
a = ap.parse_args()
tok = tokenizer(a.adapter)
m = PeftModel.from_pretrained(base_model(a.model), a.adapter).merge_and_unload().eval()
print(generate(m, tok, [prompt(tok, dict(question=a.question, options=a.options), True)], log=lambda *x: None)[0][0])
