"""Markdown rows for OUTCOMES.md from results/pythia/outcomes.json.  usage: python pythia/outcomes_table.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, TEST_MODELS  # noqa: E402

O = json.loads((RES / "outcomes.json").read_text())
M, C = O["models"], O["checks"]
have = [n for n in TEST_MODELS if n in M]
short = {n: n.split("-")[1] for n in have}


def verdict(ok):
    return "pass" if ok else "**fail**"


rows = []
lf = ", ".join(f"{short[n]} {M[n]['scores']['learned_first']:.2f}" for n in have)
br = ", ".join(f"{short[n]} {M[n]['best_rival'].replace('_', ' ')} {M[n]['scores'][M[n]['best_rival']]:.2f}" for n in have)
rows.append(("F1 learned first scores highest, 1.5x the best rival for 14m-70m", verdict(C["F1"]),
             f"learned first: {lf}; best rival: {br}"))
rows.append(("F2 earlier-learned third keeps more, in 9 of 10 gain bins", verdict(C["F2_pass"]),
             ", ".join(f"{short[n]} {v} of 10" for n, v in C["F2"].items())))
if "F3" in C:
    rows.append(("F3 learned first from the second 410m run within 0.05", verdict(C["F3_pass"]),
                 ", ".join(f"{short[n]} {v:+.3f}" for n, v in C["F3"].items())))
rows.append(("F4 best code at the small model's width is 0.2 nats better", verdict(C["F4_pass"]),
             ", ".join(f"{short[n]} {v:.2f}" for n, v in C["F4"].items())))
rows.append(("F5 copyable tokens keep more, in 8 of 10 gain bins", verdict(C["F5_pass"]),
             ", ".join(f"{short[n]} {v} of 10" for n, v in C["F5"].items())))
if "F6" in C:
    rows.append(("F6 14m keeps < 30% of the latest third and > 70% of the earliest", verdict(C["F6_pass"]),
                 f"earliest {C['F6'][0]:.0%}, middle {C['F6'][1]:.0%}, latest {C['F6'][2]:.0%}"))
print("| Prediction | Outcome | Numbers |\n| --- | --- | --- |")
for r in rows:
    print("| " + " | ".join(r) + " |")
