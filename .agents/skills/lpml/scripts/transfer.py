"""Передача завершенных Run из корня проекта через SSH.

.venv/Scripts/python .agents/skills/lpml/scripts/transfer.py download 2026-12-27_16-18-24_406387 --scope logs --dry-run
.venv/Scripts/python .agents/skills/lpml/scripts/transfer.py upload 2026-12-27_16-18-24_406387 --step 1000000 --dry-run
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path, PureWindowsPath

ROOT = Path("runs")
REMOTE = (
    "cd ~/lle-solver && source /opt/miniconda3/etc/profile.d/conda.sh && "
    "conda activate a.gemuzov && python -B -c "
    "'import sys,base64;exec(base64.b64decode(sys.stdin.buffer.readline()))'"
)
BLOCK = 1024 * 1024


def check_id(name):
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9]{6}", name
    ):
        raise ValueError(f"Invalid Run ID: {name}")
    return name


def safe(root, name):
    path = root
    for part in name.split("/"):
        if (
            not re.fullmatch(r"[\w.-]+", part)
            or part.endswith(".")
            or PureWindowsPath(part).is_reserved()
        ):
            raise ValueError(f"Unsafe component: {part}")
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError(f"Link or reparse point: {path}")
    return path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(BLOCK):
            h.update(block)
    return [path.stat().st_size, h.hexdigest()]


def inventory(run, scope, steps):
    if (
        json.loads(safe(run, "metadata.json").read_text(encoding="utf8"))["status"]
        != "complete"
    ):
        raise ValueError(f"Run is not complete: {run}")
    required = {"metadata.json", "parameters.yaml"}
    if scope == "parent":
        required.update(
            {f"checkpoints/step_{i:09d}.pt" for i in steps}
            if steps
            else {"checkpoint.pt"}
        )
    result = {}

    def scan(folder):
        for file in sorted(folder.iterdir()):
            name = file.relative_to(run).as_posix()
            safe(run, name)
            if file.is_dir():
                if name != "checkpoints" or scope != "logs":
                    scan(file)
            elif not file.is_file():
                raise ValueError(f"Unsupported file: {file}")
            elif (
                scope == "all"
                or name in required
                or (file.parent == run and file.suffix == ".csv")
            ):
                result[name] = digest(file)

    scan(run)
    if missing := required - result.keys():
        raise ValueError(f"Missing files: {sorted(missing)}")
    return result


def plan(run, files, verify=False):
    if not {"metadata.json", "parameters.yaml"} <= files.keys():
        raise ValueError("Invalid manifest")
    if len({k.casefold() for k in files}) != len(files):
        raise ValueError("Case collision in manifest")
    missing = []
    for name, expected in files.items():
        path = safe(run, name)
        if path.exists():
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Conflicting file: {path}")
        else:
            missing.append(name)
    if verify and missing:
        raise ValueError(f"Missing files in {run}: {missing[:5]}")
    # Публикуем метаданные после получения всех данных нового Run.
    return sorted(missing, key=lambda name: name == "metadata.json")


def write_json(out, data):
    out.write(json.dumps(data).encode() + b"\n")
    out.flush()


def read_json(inp):
    line = inp.readline()
    if not line:
        raise EOFError("Connection closed before confirmation")
    return json.loads(line)


@contextmanager
def codec(pipe, compress, sending):
    if not compress:
        yield pipe
        return
    kw = (
        {"stdin": subprocess.PIPE, "stdout": pipe}
        if sending
        else {"stdin": pipe, "stdout": subprocess.PIPE}
    )
    flags = ["-T4", "-3"] if sending else ["-d"]
    with subprocess.Popen(["zstd", "-q", "--long=27", "-c", *flags], **kw) as proc:
        try:
            with proc.stdin if sending else proc.stdout as stream:
                yield stream
            if proc.wait():
                raise RuntimeError("zstd failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def send(run, files, names, out, compress):
    # Соседние снимки идут в одном потоке с общим окном zstd.
    with codec(out, compress, True) as stream:
        for name in names:
            if name not in files:
                raise ValueError(f"Unknown file: {name}")
            with safe(run, name).open("rb") as src:
                shutil.copyfileobj(src, stream, BLOCK)
        stream.flush()


def receive(run, files, names, inp, compress):
    with codec(inp, compress, False) as stream:
        for name in names:
            dest = safe(run, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            size, expected = files[name]
            h = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with temp.open("wb") as target:
                    while size:
                        block = stream.read(min(size, BLOCK))
                        if not block:
                            raise EOFError(f"Truncated file: {name}")
                        target.write(block)
                        h.update(block)
                        size -= len(block)
                if h.hexdigest() != expected:
                    raise ValueError(f"SHA256 mismatch: {name}")
                # Атомарно добавляем файл без замены чужой копии.
                if os.name == "nt":
                    temp.rename(dest)
                else:
                    os.link(temp, dest)
            finally:
                temp.unlink(missing_ok=True)
        if stream.read(1):
            raise ValueError("Unexpected trailing data")


def group_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise ValueError("Invalid archive group")
    return value


def archive_path(run, group):
    dest = safe(ROOT, f".to-delete/{group_name(group)}/{run.name}")
    if dest.exists():
        raise FileExistsError(dest)
    return dest


def prepare(req, stack):
    run = safe(ROOT, check_id(req["run"]))
    action = req["action"]
    archive = action == "archive"
    if archive and (req["scope"] != "all" or req["step"]):
        raise ValueError("Archive requires a full download")
    if archive:
        archive_path(run, req["group"])
    lock = safe(run, "run.lock")
    if archive and lock.exists():
        import fcntl

        handle = stack.enter_context(lock.open("rb"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready = {
        "zstd": bool(shutil.which("zstd")),
        "free": shutil.disk_usage(ROOT).free,
    }
    if action == "upload" or req["verify_upload"]:
        files = req["files"]
        if (
            safe(run, "metadata.json").exists()
            and json.loads((run / "metadata.json").read_text(encoding="utf8"))["status"]
            != "complete"
        ):
            raise ValueError("Refusing to modify unfinished run")
        ready["names"] = plan(run, files, req["verify_upload"])
    else:
        files = inventory(run, req["scope"], req["step"])
        ready["files"] = files
    return run, files, ready


def remote():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    req = read_json(inp)
    action = req["action"]
    with ExitStack() as stack:
        try:
            run, files, ready = prepare(req, stack)
        except (OSError, ValueError, KeyError) as error:
            write_json(out, {"error": f"{type(error).__name__}: {error}"})
            return
        write_json(out, ready)
        try:
            msg = read_json(inp)
        except EOFError:
            # Клиент мог отклонить список файлов до запроса передачи.
            return
        if msg["mode"] == "stop":
            return
        if action == "archive":
            if msg["mode"] != "archive" or inventory(run, "all", []) != files:
                raise ValueError("Remote files changed before archive")
            dest = archive_path(run, req["group"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            run.rename(dest)
            write_json(out, {"archived": str(dest)})
        elif action == "upload":
            # Подтверждение отделяет JSON от двоичного потока в stdin.
            write_json(out, {"ready": True})
            receive(run, files, ready["names"], inp, msg["compress"])
            write_json(out, {"received": len(ready["names"])})
        elif action == "download":
            send(run, files, msg["names"], out, msg["compress"])
        else:
            raise ValueError("Unknown operation")


def negotiate(proc, req):
    inp, out = proc.stdout, proc.stdin
    run = safe(ROOT, check_id(req["run"]))
    upload = req["action"] == "upload" or req["verify_upload"]
    verify = req["action"] in ("archive", "verify") or req["verify_upload"]
    if upload:
        req["files"] = inventory(run, req["scope"], req["step"])
    out.write(base64.b64encode(Path(__file__).read_bytes()) + b"\n")
    write_json(out, req)
    ready = read_json(inp)
    if "error" in ready:
        raise RuntimeError(ready["error"])
    if upload:
        files = req["files"]
        names = ready["names"]
        free = ready["free"]
    else:
        files = ready["files"]
        names = plan(run, files, verify)
        free = shutil.disk_usage(ROOT if ROOT.exists() else ".").free
    size = sum(files[n][0] for n in names)
    available = bool(shutil.which("zstd")) and ready["zstd"]
    compress = req["compression"] == "zstd" or (
        req["compression"] == "auto" and available and size >= BLOCK
    )
    summary = {
        "run": run.name,
        "action": req["action"],
        "scope": req["scope"],
        "files": len(files),
        "matched": len(files) - len(names),
        "pending_bytes": size if req["dry_run"] else 0,
        "selected_bytes": sum(item[0] for item in files.values()),
        "free_bytes": free,
        "dry_run": req["dry_run"],
        "compression": "zstd" if compress else "none",
    }
    if (
        req["dry_run"]
        or req["action"] == "verify"
        or (not names and req["action"] != "archive")
    ):
        write_json(out, {"mode": "stop"})
    elif req["action"] == "archive":
        write_json(out, {"mode": "archive"})
        summary.update(read_json(inp))
    else:
        if size > free:
            raise OSError("Insufficient space on destination")
        if compress and not available:
            raise RuntimeError("zstd required on both computers")
        write_json(out, {"mode": "copy", "names": names, "compress": compress})
        if upload:
            if not read_json(inp)["ready"]:
                raise RuntimeError("Upload not confirmed")
            send(run, files, names, out, compress)
            out.close()
            if read_json(inp)["received"] != len(names):
                raise ValueError("Incomplete upload")
        else:
            out.close()
            receive(run, files, names, inp, compress)
        summary["copied"] = len(names)
        summary["copied_bytes"] = size
    return summary


def sync(req, command=None):
    command = command or [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
        "lpml",
        REMOTE,
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            result = negotiate(proc, req)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Remote operation failed")
            return result
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


def options(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["download", "upload", "verify", "archive"])
    p.add_argument("runs", nargs="+", type=check_id)
    p.add_argument(
        "--uploaded",
        action="store_true",
        dest="verify_upload",
        help="Проверить отправленные на сервер файлы",
    )
    p.add_argument("--scope", choices=["logs", "parent", "all"])
    p.add_argument(
        "--step",
        type=int,
        action="append",
        default=[],
        help="Шаг родителя, можно повторять",
    )
    p.add_argument("--group", type=group_name, help="Имя папки внутри runs/.to-delete")
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Одновременные соединения для независимых Run",
    )
    p.add_argument("--compression", choices=["auto", "none", "zstd"], default="auto")
    p.add_argument("--dry-run", action="store_true", help="Сравнить по SSH без записи")
    a = p.parse_args(argv)
    if a.jobs < 1 or len(set(a.runs)) != len(a.runs):
        p.error("Expected positive jobs and distinct Run IDs")
    if a.verify_upload and a.action != "verify":
        p.error("--uploaded requires verify")
    a.scope = a.scope or (
        "parent" if a.step or a.verify_upload or a.action == "upload" else "all"
    )
    if a.step and (a.scope != "parent" or min(a.step) < 0):
        p.error("Steps require parent scope and nonnegative numbers")
    if a.action == "archive":
        if not a.group or a.scope != "all":
            p.error("Archive requires --group and full verification")
    elif a.group:
        p.error("Group only applies to archive")
    return a


def main():
    args = options()
    if not Path(".agents/skills/lpml/SKILL.md").is_file() or ROOT.is_symlink():
        sys.exit("Run from project root with a local runs directory")
    runs = vars(args).pop("runs")
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {run: pool.submit(sync, dict(vars(args), run=run)) for run in runs}
        for run, job in jobs.items():
            try:
                print(json.dumps(job.result()), flush=True)
            except (
                OSError,
                EOFError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as error:
                print(f"{run}: {error}", file=sys.stderr)
                failed = True
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[0] == "-c":
        remote()
    else:
        main()
