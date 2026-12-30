"""Запуск PINN из корня проекта в PowerShell.

.venv/Scripts/python .agents/skills/lpml/scripts/launch.py --gpu 1 --dry-run "train --config experiments/11_pinn-pulse-parameters/amplitude.yaml network.tanh_float64=true" "transfer domain.time_end=6" "extend --steps 10000"
.venv/Scripts/python .agents/skills/lpml/scripts/launch.py --gpu 0 --dry-run --queue "train domain.time_end=5" --queue "train domain.time_end=5.5"
"""

import argparse
import shlex
import subprocess
import sys

SCRIPT = r"""#!/usr/bin/env bash
set -eu
dir=$(dirname "$0")
previous=

run_stage() {
    number=$1
    shift
    log="$dir/$number.log"
    printf 'Starting %s %s\n' "$number" "$1"
    trap 'printf "Failed %s, see %s\n" "$number" "$log" >&2' ERR
    python -u -m lle.cli pinn "$@" > "$log" 2>&1
    previous=$(awk '/^Запуск: / {print $2; exit}' "$log")
    python - "$previous" <<'PY'
import sys
from lle.runs.runs import get_run

run = get_run(sys.argv[1])
if run.load_metadata()["status"] != "complete" or not (run.path / "checkpoint.pt").is_file():
    sys.exit(f"Run {run.id} did not complete with a checkpoint")
PY
    printf 'Finished %s run %s\n' "$number" "$previous"
}

"""

SUBMIT = r"""set -e
cd ~/lle-solver
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate a.gemuzov
export PYTHONPATH="$PWD/src" DDE_BACKEND=pytorch
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}
nvidia-smi -i {gpu} --query-gpu=index --format=csv,noheader >/dev/null
python -c 'from lle.runs.git import Git; from pathlib import Path; Git.require_clean(Path.cwd())'
mkdir -p runs
dir=$(mktemp -d runs/.pinn.XXXXXXXX)
cat > "$dir/run.sh" <<'END_SCRIPT'
{script}
END_SCRIPT
nohup bash "$dir/run.sh" > "$dir/chain.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" > "$dir/pid"
printf '{{"pid":%s,"gpu":{gpu},"log":"%s/chain.log","first_log":"%s/01.log"}}\n' "$pid" "$dir" "$dir"
"""


def stage_line(number: int, command: str) -> str:
    if "\n" in command or "\r" in command or "\0" in command:
        raise ValueError("Each command must fit on one line")
    args = shlex.split(command)
    if args[:2] == ["lle", "pinn"]:
        args = args[2:]
    if not args or args[0] not in {"train", "resume", "extend", "transfer"}:
        raise ValueError(f"Expected a pinn command at stage {number}")
    action, *options = args
    if "-h" in options or "--help" in options:
        raise ValueError("Help is not a training command")

    # Только ссылку на результат предыдущего этапа раскрывает Bash.
    line = f"run_stage {number:02d} {action}"
    has_id = options and not options[0].startswith("-") and "=" not in options[0]
    if action != "train" and not has_id:
        if number == 1 or action == "resume":
            raise ValueError(f"{action} requires a run ID at stage {number}")
        line += ' "$previous"'
    if options:
        line += " " + shlex.join(options)
    return line


def build_script(commands):
    lines = [stage_line(i, cmd) for i, cmd in enumerate(commands, 1)]
    return SCRIPT + "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gpu", type=int, required=True, help="Физический индекс GPU")
    parser.add_argument(
        "--dry-run", action="store_true", help="Показать run.sh без SSH"
    )
    parser.add_argument(
        "commands", nargs="*", help="Каждая команда PINN в отдельных кавычках"
    )
    parser.add_argument(
        "--queue",
        action="append",
        nargs="+",
        help="Независимая очередь на том же GPU, можно повторять",
    )
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("GPU index must be non-negative")
    if bool(args.commands) == bool(args.queue):
        parser.error("Use positional commands or one or more --queue groups")
    if args.gpu == 1:
        print(
            "GPU 1: tanhf risk (experiment 15). Check network.tanh_float64=true "
            "for train/transfer or tanh_float64=true for extend. Resume uses saved settings.",
            file=sys.stderr,
        )
    try:
        scripts = [build_script(q) for q in (args.queue or [args.commands])]
    except ValueError as error:
        parser.error(str(error))
    for script in scripts:
        if args.dry_run:
            print(script)
        else:
            submit(args.gpu, script)


def submit(gpu, script):
    try:
        subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "lpml",
                "bash -se",
            ],
            input=SUBMIT.format(gpu=gpu, script=script).encode(),
            timeout=45,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Could not confirm launch: {error}. Check status.py before retrying.")


if __name__ == "__main__":
    main()
