"""Run with system Python from any directory, even without the ML environment."""

import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
home = Path.home()
known = "8938a1ffd1525283344510a59bb37db8aafe31948dc0c814d3ff8270372be8ce"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["request_id"]: r["item_ids"].split() for r in csv.DictReader(f)}


def show():
    prev = {}
    for path in [
        *sorted(home.glob("Avito*/out_day/current/answer.csv")),
        *sorted(home.glob("Avito*/out_final/current/answer.csv")),
        root / "out_boost/current/answer.csv",
    ]:
        if not path.exists():
            continue
        path = path.resolve()
        print("\n", path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print("SHA256", digest)
        if digest == known:
            print("Совпадает с прежним CSV на 0,18613")
        report = path.with_name("metrics.json")
        if report.exists():
            data = json.loads(report.read_text(encoding="utf-8"))
            expected = data.get("checks", {}).get("sha256")
            if expected and digest != expected:
                raise SystemExit("ВНИМАНИЕ, CSV изменён после проверки")
            print(
                "stage",
                data.get("stage"),
                "tune",
                data.get("tune_ndcg@10"),
                "audit",
                data.get("audit_ndcg@10"),
            )
            if "vs_final" in data:
                print("Сравнение с Final", data["vs_final"])
            if "out_boost" in path.parts:
                for row, w in zip(data["members"], data["weights"]):
                    print(
                        row["spec"]["kind"],
                        row["spec"].get("seed", ""),
                        "weight",
                        round(w, 4),
                    )
        current = read(path)
        for name, old in prev.items():
            if old.keys() != current.keys():
                print("Разный набор запросов", name)
                continue
            diff = sum(old[k] != v for k, v in current.items())
            top = sum(old[k][:1] != v[:1] for k, v in current.items())
            print(
                f"Относительно {name} изменено списков {diff}/{len(current)}, первых мест {top}"
            )
            if not diff:
                print("Выдача совпадает полностью. Повторная загрузка не нужна.")
        prev[path.parent.parent.name] = current
    if not (root / "out_boost/current/answer.csv").exists():
        print("\nBoost пока не создал проверенный CSV. Лог", root / "boost.log")


if __name__ == "__main__":
    show()
