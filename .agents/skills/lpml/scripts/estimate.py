"""Оценка времени и диска по завершенному локальному Run из корня проекта.

.venv/Scripts/python .agents/skills/lpml/scripts/estimate.py 2026-12-27_16-18-24_406387 --queue 20000 10000 --queue 30000 --rate 25 --every 10000
"""

import argparse
import json
import math
from datetime import datetime, timedelta

import yaml
from transfer import ROOT, check_id


def estimate(run, queues, rate, every, float64):
    info = json.loads((run / "metadata.json").read_text(encoding="utf8"))
    cfg = yaml.safe_load((run / "parameters.yaml").read_text(encoding="utf8"))
    if info["status"] != "complete":
        raise ValueError("A completed reference run is required")
    if rate is None:
        start = info["parent_step"] if info.get("parent_mode") == "extend" else 0
        elapsed = datetime.fromisoformat(info["finished_utc"]) - datetime.fromisoformat(
            info["started_utc"]
        )
        rate = (cfg["training"]["iterations"] - start) / elapsed.total_seconds()
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive rate")
    if every is None:
        every = cfg["checkpoint"]["keep_snapshot_every_steps"] or 0
    original = cfg.get("network", {}).get("tanh_float64", False)
    if float64 and not original:
        rate /= 1.52
    duration = math.ceil(max(map(sum, queues)) / rate)
    # Верхняя оценка с учетом стартового снимка extend и сдвига счетчика.
    copies = sum(
        1 + (steps // every + 1 if every else 0) for q in queues for steps in q
    )
    return {
        "reference": run.name,
        "reference_tanh_float64": original,
        "steps_s_per_queue": round(rate, 4),
        "queue_steps": list(map(sum, queues)),
        "eta_seconds": duration,
        "finish_local": (
            datetime.now().astimezone() + timedelta(seconds=duration)
        ).isoformat(timespec="seconds"),
        "checkpoint_files_budget": copies,
        "checkpoint_gib_estimate": round(
            copies * (run / "checkpoint.pt").stat().st_size / 2**30, 3
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", type=check_id)
    parser.add_argument(
        "--queue",
        type=int,
        action="append",
        nargs="+",
        required=True,
        help="Новые шаги по этапам, повторить для каждой очереди",
    )
    parser.add_argument(
        "--rate",
        type=float,
        help="Скорость одной очереди при планируемой нагрузке, шагов/с",
    )
    parser.add_argument(
        "--every", type=int, help="Период архивных снимков, 0 отключает архив"
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="Учесть замедление tanh из опыта 15 для базы float32",
    )
    args = parser.parse_args()
    if min(map(min, args.queue)) <= 0 or (args.every is not None and args.every < 0):
        parser.error("Expected positive steps and a nonnegative period")
    try:
        print(
            json.dumps(
                estimate(
                    ROOT / args.reference,
                    args.queue,
                    args.rate,
                    args.every,
                    args.float64,
                )
            )
        )
    except (OSError, ValueError, KeyError, ZeroDivisionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
