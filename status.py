"""Show only the last completed, checked model and compare archived CSVs."""

import hashlib
import json
from pathlib import Path

root = Path("out_day/current").resolve()
metrics = root / "metrics.json"
if not metrics.exists():
    raise SystemExit("Проверенной выдачи пока нет. См. tail -n 30 day.log")
report = json.loads(metrics.read_text())
checksum = hashlib.sha256((root / "answer.csv").read_bytes()).hexdigest()
if checksum != report["checks"]["sha256"]:
    raise SystemExit("CSV изменён с момента проверки")
print("Проверенная выдача", root)
for key in ("stage", "audit_queries", "tune_ndcg@10", "audit_ndcg@10", "elapsed_hours"):
    print(key, report[key])
for model, weight in zip(report["models"], report["weights"]):
    print(
        model["kind"],
        "k",
        model["width"],
        "seed",
        model["seed"],
        "epoch",
        model["best_epoch"],
        "weight",
        round(weight, 3),
    )
print(json.dumps(report["checks"], ensure_ascii=False, indent=2))
