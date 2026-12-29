"""Textbook cases for the rule program, and the match with the official answers when the data is present."""
import os, sys
from fractions import Fraction as Fr
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from faraid import *
from qias import load, read_calc, reason
from selfcheck import same_steps, sound
from workings import trace


def per_person(**c):
    r = solve({k.replace("_", " "): v for k, v in c.items()}); return r["final"], r["person"], r["kind"]


def test_wife_mother_son():
    r = solve({W: 1, M: 1, S: 1}); assert r["final"] == 24 and r["person"] == {W: 3, M: 4, S: 17}


def test_two_to_one():
    r = solve({S: 2, D: 3}); assert r["final"] == 7 and r["person"] == {S: 2, D: 1}


def test_umariyyatan():
    r = solve({H: 1, M: 1, F: 1}); assert Fr(r["person"][M], r["final"]) == Fr(1, 6) and Fr(r["person"][F], r["final"]) == Fr(1, 3)


def test_awl():
    r = solve({H: 1, FZ: 2, M: 1}); assert r["kind"] == "awl" and r["base"] == 8 and r["person"] == {H: 3, FZ: 2, M: 1}


def test_radd_without_spouse():
    r = solve({D: 1, M: 1}); assert r["kind"] == "radd" and r["final"] == 4 and r["person"] == {D: 3, M: 1}


def test_radd_with_spouse():
    r = solve({W: 1, D: 1, M: 1}); assert r["final"] == 32 and r["person"] == {W: 4, D: 21, M: 7}


def test_blocking():
    r = solve({F: 1, FF: 1, FB: 2, S: 1}); assert set(r["blocked"]) == {FF, FB}


def test_sister_with_daughter_takes_the_rest():
    r = solve({D: 1, FZ: 1, "عم شقيق": 1}); assert r["person"] == {D: 1, FZ: 1} and r["blocked"] == ["عم شقيق"]


def test_grandfather_shares_with_brothers():
    r = solve({FF: 1, FB: 1}); assert r["person"] == {FF: 1, FB: 1}


@pytest.mark.parametrize("c", [{W: 2, FB: 3, FZ: 1}, {H: 1, D: 2, M: 1}, {W: 1, FF: 1, PB: 4}, {MM: 1, MF: 1, UB: 2, "عم لأب": 5}])
def test_shares_add_up(c):
    r = solve(c); assert sum(r["person"].get(x, 0) * n for x, n in c.items()) == r["final"]


def test_check_catches_a_wrong_step():
    c = {W: 1, M: 1, S: 1}; good = "\n".join(trace(c, solve(c), 5)) + "\nالجواب: A"
    assert sound(good) and not sound(good.replace("24", "25", 1))


DATA = os.environ.get("QIAS", "")


@pytest.mark.skipif(not DATA, reason="set QIAS to the data folder of bouchekif/inheritance_evaluation")
def test_matches_official_answers():
    for split, floor in (("train_calc", 0.99), ("test", 0.99)):
        rows = load(DATA, split); assert sum(reason(r)[0] is not None for r in rows) / len(rows) > floor


@pytest.mark.skipif(not DATA, reason="set QIAS to the data folder of bouchekif/inheritance_evaluation")
def test_no_case_is_in_both_training_and_test():
    key = lambda r: frozenset(read_calc(r["question"])[0].items())
    assert not {key(r) for r in load(DATA, "train_calc")} & {key(r) for r in load(DATA, "test")}
