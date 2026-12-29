"""Check a model's written reasoning against the solver."""
from faraid import parse_heirs, solve
from qias import read_calc
from workings import trace

DROP = ("المطلوب", "الجواب")


def steps_of(reply):
    return [l for l in reply.split("\n") if not l.startswith(DROP)]


def sound(reply):
    """The solver writes the same steps when given the heirs in the reply's first line."""
    body = steps_of(reply)
    if not body or not body[0].startswith("الورثة:"): return False
    c = parse_heirs(body[0][7:].replace("،", " و "))
    if not c: return False
    try: r = solve(c); return any(trace(c, r, d) == body for d in range(1, 6))
    except Exception: return False


def same_steps(question, reply):
    """The reply lists the heirs the question gives, and every step after that is right."""
    got = read_calc(question); body = steps_of(reply)
    if not got or not body: return False
    c, _, _, depth = got
    try: return trace(c, solve(c), depth) == body
    except Exception: return False
