"""Theory values for the eight-belief process. Same code as make_predictions.py; this process was left
out of that file by oversight, so these numbers were computed after its runs (nothing is fitted)."""
import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec
from make_predictions import predict

if __name__ == "__main__":
    r = predict(("staircase", spec.pdict(spec.staircase()), [1, 2, 3, 4, 5, 6, 7]))
    json.dump(r, open(os.path.join(spec.RES, "predictions_staircase.json"), "w"))
    for d, w in r["widths"].items(): print(d, round(w["best_code"]["frac"], 3), [round(x, 2) for x in w["best_code"]["retention"]])
