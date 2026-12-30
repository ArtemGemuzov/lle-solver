"""Проверка обучения на lpml из корня репозитория.

.venv/Scripts/python .agents/skills/lpml/scripts/status.py
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RUNS = Path("runs")
REMOTE = (
    "cd ~/lle-solver && source /opt/miniconda3/etc/profile.d/conda.sh && "
    "conda activate a.gemuzov && python -B -"
)


def gpu_status():
    def query(fields):
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
            text=True,
            timeout=8,
        )
        return csv.reader(rows.splitlines(), skipinitialspace=True)

    cards = {}
    devices = {}
    for index, uuid, name, used, total, load in query(
        "gpu=index,uuid,name,memory.used,memory.total,utilization.gpu"
    ):
        cards[uuid] = {
            "index": int(index),
            "name": name,
            "used_mib": int(used),
            "total_mib": int(total),
            "utilization_pct": int(load) if load.isdigit() else None,
            "compute_pids": [],
        }
    for uuid, pid in query("compute-apps=gpu_uuid,pid"):
        if uuid in cards and pid.isdigit():
            cards[uuid]["compute_pids"].append(int(pid))
            devices.setdefault(int(pid), []).append(cards[uuid]["index"])
    return list(cards.values()), devices


def tail(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > 16384:
            stream.seek(size - 16384)
            stream.readline()
        return stream.read().decode(errors="replace")


def chain_status(proc, script):
    # Разбираем только известный формат цепочек, не выполняя команды из run.sh.
    source = script.read_text()
    plan = re.search(r"(?m)^\s*for horizon in ([\d. ]+);\s*do", source)
    budget = re.search(r"\btraining\.iterations=(\d+)\b", source)
    log = script.with_name("chain.log")
    events = tail(log) if log.is_file() else ""
    started = set(re.findall(r"(?:Starting|Finished) T=([\d.]+)", events))
    pending = None
    stages = re.findall(r"(?m)^run_stage (\d+) (.+)$", source)
    if stages:
        current = re.findall(r"(?m)^(?:Starting|Finished) (\d+) ", events)
        last = int(current[-1]) if current else 0
        pending = [cmd for number, cmd in stages if int(number) > last]
        budget = None
    elif plan and (started or "Waiting for " in events):
        pending = [float(t) for t in plan[1].split() if t not in started]
    visible = re.search(
        rb"(?:^|\x00)CUDA_VISIBLE_DEVICES=([0-9,]+)\x00",
        (proc / "environ").read_bytes(),
    )
    return {
        "pid": int(proc.name),
        "directory": str(script.parent.relative_to(Path.cwd())),
        "visible_devices": visible[1].decode() if visible else None,
        "pending": pending,
        "steps_per_stage": int(budget[1]) if budget else None,
        "last_event": events.strip().splitlines()[-1] if events.strip() else None,
    }


def processes(warnings):
    owners = {}
    chains = []
    root = RUNS.resolve()
    lines = subprocess.check_output(
        ["ps", "-u", str(os.getuid()), "-o", "pid=,comm="], text=True
    )
    for line in lines.splitlines():
        pid, command = line.split(maxsplit=1)
        proc = Path("/proc") / pid
        try:
            if command == "bash":
                args = (
                    (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
                )
                for arg in args[1:]:
                    if arg.endswith("/run.sh"):
                        script = (proc / "cwd" / arg).resolve()
                        if script.is_relative_to(root):
                            chains.append(chain_status(proc, script))
                        break
            elif command.startswith("python") and int(pid) != os.getpid():
                for fd in (proc / "fd").iterdir():
                    try:
                        path = fd.readlink()
                    except FileNotFoundError:
                        continue
                    if path.name == "run.lock" and path.parent.parent == root:
                        owners[path.parent.name] = proc
                        break
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError) as error:
            warnings.append(f"PID {pid}: {error}")
    return owners, chains


def log_progress(proc, run_id):
    log = (proc / "fd/1").readlink()
    if not log.is_relative_to(Path.cwd()) or not log.is_file():
        return {}
    text = tail(log)
    ids = re.findall(r"(?m)^Запуск: (\S+)", text)
    if ids and ids[-1] != run_id:
        raise ValueError(f"Unexpected run ID in log: {ids[-1]}")
    steps = re.findall(r"(?m)^(\d+)\s+\[.*\]\s*$", text.rsplit("Запуск:", 1)[-1])
    return {
        "log": str(log.relative_to(Path.cwd())),
        "log_step": int(steps[-1]) if steps else None,
        "log_age_s": round(time.time() - log.stat().st_mtime),
    }


def snapshot_progress(run):
    files = sorted((run / "checkpoints").glob("step_*.pt"))[-3:]
    if not files:
        return {}
    steps = [int(p.stem.removeprefix("step_")) for p in files]
    result = {"archive_step": steps[-1]}
    seconds = files[-1].stat().st_mtime - files[0].stat().st_mtime
    if seconds > 0 and steps[-1] > steps[0]:
        result["recent_steps_s"] = round((steps[-1] - steps[0]) / seconds, 2)
        result["window_steps"] = steps[-1] - steps[0]
    return result


def training(run, meta, proc, devices, warnings):
    import yaml

    pid = int(proc.name)
    info = {"run_id": run.name, "pid": pid, "gpus": devices.get(pid, [])}
    if "parent_run_id" in meta:
        for key in ("parent_run_id", "parent_mode", "parent_step"):
            info[key] = meta.get(key)
    try:
        config = yaml.safe_load((run / "parameters.yaml").read_text())
        if isinstance(config, dict) and "training" not in config:
            warnings.append(f"{run.name}: no training section in parameters.yaml")
            return None
        info.update(
            time_end=config["domain"]["time_end"],
            total_steps=config["training"]["iterations"],
            learning_rate=config["training"]["learning_rate"],
            tanh_float64=config.get("network", {}).get("tanh_float64", False),
            pulse_ranges=config.get("pulse_ranges"),
            initial=config.get("initial"),
        )
        if 1 in info["gpus"] and not info["tanh_float64"]:
            warnings.append(f"{run.name}: GPU 1 tanhf risk, see experiment 15")
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        warnings.append(f"{run.name} parameters: {error}")
    try:
        info.update(log_progress(proc, run.name))
    except (OSError, ValueError) as error:
        warnings.append(f"{run.name} log: {error}")
    try:
        info.update(snapshot_progress(run))
    except (OSError, ValueError) as error:
        warnings.append(f"{run.name} archives: {error}")
    try:
        checkpoint = run / "checkpoint.pt"
        if checkpoint.is_file():
            import torch

            # Берем точный шаг из метаданных снимка, веса остаются на диске.
            state = torch.load(
                checkpoint, weights_only=True, mmap=True, map_location="cpu"
            )
            info["checkpoint_step"] = int(state["train_state"]["step"])
    # Ошибка чтения одного снимка не должна скрывать остальные запуски.
    except Exception as error:  # noqa: BLE001
        warnings.append(f"{run.name} checkpoint: {error}")
    steps = [info.get(k) for k in ("log_step", "checkpoint_step", "archive_step")]
    step = max((x for x in steps if x is not None), default=None)
    if step is not None and info.get("total_steps"):
        info["step"] = step
        # У extend счетчик уже включает шаги родителя. Время Run включает паузы.
        if meta.get("started_utc"):
            elapsed = (
                time.time() - datetime.fromisoformat(meta["started_utc"]).timestamp()
            )
            start = meta["parent_step"] if meta.get("parent_mode") == "extend" else 0
            if elapsed > 0 and step >= start:
                info["elapsed_s"] = round(elapsed)
                info["mean_steps_s"] = round((step - start) / elapsed, 2)
        info["progress_pct"] = round(100 * step / info["total_steps"], 2)
        if info.get("recent_steps_s") and step < info["total_steps"]:
            info["eta_seconds"] = round(
                (info["total_steps"] - step) / info["recent_steps_s"]
            )
    return info


def collect():
    warnings = []
    try:
        gpus, devices = gpu_status()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        warnings.append(f"nvidia-smi: {error}")
        gpus, devices = None, {}
    owners, chains = processes(warnings)
    active = []
    for path in sorted(RUNS.glob("*/metadata.json")):
        run = path.parent
        try:
            meta = json.loads(path.read_text())
            if meta["status"] != "running":
                continue
            if run.name not in owners:
                warnings.append(
                    f"{run.name}: running without a confirmed Python process"
                )
                continue
            info = training(run, meta, owners[run.name], devices, warnings)
            if info is not None:
                active.append(info)
        except (OSError, ValueError, KeyError, TypeError) as error:
            warnings.append(f"{run.name}: {error}")
    disk = shutil.disk_usage(RUNS if RUNS.is_dir() else ".")
    return {
        "observed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "disk_free_gib": round(disk.free / 2**30, 1),
        "disk_total_gib": round(disk.total / 2**30, 1),
        "gpus": gpus,
        "active": active,
        "chains": chains,
        "warnings": warnings,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    # Передаем этот файл по stdin. На сервере он исполняется из памяти.
    if sys.argv[0] == "-":
        print(json.dumps(collect(), allow_nan=False))
        return
    try:
        result = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "lpml",
                REMOTE,
            ],
            input=Path(__file__).read_bytes(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=45,
        )
        print(json.dumps(json.loads(result.stdout), separators=(",", ":")))
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        sys.exit(f"Could not read lpml status: {error}")


if __name__ == "__main__":
    main()
