"""The whole Pythia test, in order of importance. Safe to rerun: finished pieces are skipped.

    python pythia/run_all.py                 # everything (about two hours on two CPU cores)
    python pythia/run_all.py --only main     # stop after the main comparison (about 70 minutes)

Stages: text -> discover -> precision -> small finals -> reference trajectory -> refine -> best code ->
quick analysis -> independent runs -> small models' own trajectories -> final analysis and figures.
Progress goes to results/pythia/log.txt.
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
from common import (COARSE_GRID, FINAL, OWN_GRID, REF, REF_GRID, RES, TEST_MODELS, loss_path, runs)  # noqa: E402

LOG = RES / "log.txt"
# Fixed before any checkpoint was scored: if bfloat16 changes per-token losses by more than this on average,
# everything is scored in float32 instead.
MAX_MEAN_ABS_DIFF = 0.02


def log(msg):
    RES.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def targets():
    return [S.means(m, "test", [FINAL])[FINAL] for m in TEST_MODELS if loss_path(m, "test", FINAL).exists()]


def stage_text():
    if not ((RES / "text.npz").exists() and (RES / "counts.npz").exists()):
        import data
        data.main()


def stage_discover():
    if not (RES / "runs.json").exists():
        S.discover()
    log(f"independent runs: {runs().get('indep')}")


def stage_precision():
    p = RES / "precision.json"
    have = json.loads(p.read_text()) if p.exists() else {}
    for name in [REF, TEST_MODELS[0]]:
        if f"{name}_step{FINAL}" not in have:
            S.precision(name, FINAL)
    have = json.loads(p.read_text())
    worst = max(v["mean_abs_diff"] for v in have.values())
    bf16 = worst <= MAX_MEAN_ABS_DIFF
    log(f"precision check: worst mean |bf16 - fp32| = {worst:.4f} nats -> {'bfloat16' if bf16 else 'float32'}")
    (RES / "precision_choice.json").write_text(json.dumps({"bf16": bf16, "worst_mean_abs_diff": worst}))
    return bf16


def bf16():
    p = RES / "precision_choice.json"
    return json.loads(p.read_text())["bf16"] if p.exists() else True


def stage_small_finals():
    for m in TEST_MODELS:
        S.run(m, "test", [FINAL], bf16=bf16())
    log("small models' final losses: " + json.dumps({m: round(S.means(m, "test", [FINAL])[FINAL], 4) for m in TEST_MODELS}))


def stage_reference():
    S.run(REF, "fit", [FINAL], feat=True, bf16=bf16())
    S.run(REF, "test", REF_GRID, feat=True, bf16=bf16())
    S.refine(REF, "test", targets(), bf16=bf16())
    log(f"reference trajectory: {len(S.scored_steps(REF, 'test'))} checkpoints")


def stage_bestcode():
    if not (RES / "grids.npz").exists():
        import bestcode
        bestcode.main()


def analyse(boot):
    subprocess.run([sys.executable, str(HERE / "analyse.py"), "--boot", str(boot)], check=True)
    subprocess.run([sys.executable, str(HERE / "figures.py")], check=True)
    c = json.loads((RES / "outcomes.json").read_text())["checks"]
    log("checks: " + json.dumps(c))


def stage_independent():
    ind = runs().get("indep", {})
    for m in TEST_MODELS:
        if m in ind:
            S.run(ind[m], "test", [FINAL], bf16=bf16())
    if REF in ind:
        S.run(ind[REF], "test", COARSE_GRID, bf16=bf16())
        S.refine(ind[REF], "test", targets(), bf16=bf16())
    log("independent runs scored")


def stage_own():
    for m in TEST_MODELS:
        S.run(m, "test", OWN_GRID, bf16=bf16())
    log("own trajectories scored")


STAGES = [("text", stage_text), ("discover", stage_discover), ("precision", stage_precision),
          ("small_finals", stage_small_finals), ("reference", stage_reference), ("bestcode", stage_bestcode),
          ("main", lambda: analyse(200)), ("independent", stage_independent), ("own", stage_own),
          ("final", lambda: analyse(1000))]


def main(only):
    names = [n for n, _ in STAGES]
    stop = names.index(only) if only else len(names) - 1
    for name, fn in STAGES[:stop + 1]:
        t0 = time.time()
        log(f"start {name}")
        try:
            fn()
        except Exception:  # noqa: BLE001
            log(f"FAILED {name}:\n{traceback.format_exc()}")
            raise
        log(f"done {name} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=[n for n, _ in STAGES], help="run up to and including this stage")
    main(ap.parse_args().only)
