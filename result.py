"""Compact status summary and CSV fingerprint. No CUDA dependencies."""

import hashlib
import json
from pathlib import Path

root = Path("out_final")
folder = (root / "current").resolve()
if not (folder / "metrics.json").exists():
    raise SystemExit("Первая выдача пока не проверена. Посмотри tail -n 30 final.log")
report = json.loads((folder / "metrics.json").read_text())
digest = hashlib.sha256((folder / "answer.csv").read_bytes()).hexdigest()
if digest != report["checks"]["sha256"]:
    raise SystemExit("Контрольная сумма CSV изменилась")
print("Проверенный результат", folder)
for key in (
    "stage",
    "tune_by_day",
    "audit",
    "gain_vs_previous",
    "peak_gpu_gib",
    "elapsed_hours",
):
    print(key, report[key])
print("Этапы запуска")
for path in sorted((root / ("run_" + report["run"])).glob("*.json")):
    if path.name.startswith("member_"):
        continue
    d = json.loads(path.read_text())
    print(
        d["stage"],
        "tune",
        round(d["tune_ndcg@10"], 6),
        "audit",
        round(d["audit_ndcg@10"], 6),
    )
for m, w in zip(report["members"], report["weights"]):
    spec = m["spec"]
    print(spec["kind"], spec["seed"], "epochs", m["epochs"], "weight", round(w, 4))
print(json.dumps(report["checks"], indent=2))
