"""Check the archived CPS 4841 results using only the Python standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


# ChatGPT/Codex helped implement this independent check of the archived outputs.
def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    rows = read_csv("comparison.csv")
    metrics = json.loads((ROOT / "metrics.json").read_text())
    test = {r["archive_path"]: r for r in rows}
    valid = (ROOT / "validation_files.txt").read_text().splitlines()
    check(len(rows) == len(test) == 1000, "Expected 1,000 unique test paths")
    check(len(valid) == len(set(valid)) == 400, "Invalid validation manifest")
    for label, folder in enumerate(("real", "fake")):
        check(sum(f"/valid/{folder}/" in p for p in valid) == 200, folder)
        check(sum(f"/test/{folder}/" in p and r["ground_truth"] == str(label)
                  for p, r in test.items()) == 500, f"Check {folder} test labels")

    for model in ("hog", "cnn", "resnet18"):
        saved = metrics[model]
        counts = [0] * 4
        for row in rows:
            pred = int(row[model])
            check(pred in (0, 1), "Invalid prediction")
            if model != "hog":
                score = float(row[model + "_p_fake"])
                check(0 <= score <= 1 and pred == int(score > 0.5), row["archive_path"])
            counts[2 * int(row["ground_truth"]) + pred] += 1
        # Index pairs as 00, 01, 10 and 11 with generated faces as the positive class.
        tn, fp, fn, tp = counts
        actual = dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(rows),
                      precision=tp/(tp+fp), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))
        for key, value in actual.items():
            check(math.isclose(saved[key], value, abs_tol=1e-10), f"{model}: {key}")
        if model != "hog":
            best = min(saved["history"], key=lambda e: e["loss"])
            check(saved["best_epoch"] == best["epoch"], model + " checkpoint")
        print(f"{model:10} accuracy={actual['accuracy']:.2%}  F1={actual['f1']:.2%}  FP={fp} FN={fn}")

    # Compare the Dec 14 rerun with the archived experiment without replacing it.
    rerun = read_csv("rerun.csv")
    check(len(rerun) == len(rows), "Rerun sample count")
    for a, b in zip(rows, rerun):
        for key in ("archive_path", "ground_truth"):
            check(a[key] == b[key], "Rerun mismatch: " + key)
    for key in ("hog", "cnn", "resnet18"):
        changed = sum(a[key] != b[key] for a, b in zip(rows, rerun))
        correct = sum(b[key] == b["ground_truth"] for b in rerun)
        print(f"Rerun {key}: {correct}/{len(rows)} correct, {changed} predictions changed")

    review = read_csv("resnet18_error_review.csv")
    check(len(review) == len({r["archive_path"] for r in review}) == 10, "Error review size")
    for item in review:
        row = test[item["archive_path"]]
        check(item["ground_truth"] == row["ground_truth"] != row["resnet18"] == item["prediction"]
              and math.isclose(float(item["p_fake"]), float(row["resnet18_p_fake"]), abs_tol=1e-5),
              item["archive_path"])
    print("Verified saved metrics, validation minima and 10 example errors.")


if __name__ == "__main__":
    main()
