"""Copy one suite's finished runs from Lambda into this repo's folders and check every file. Run on the Mac, from
anywhere:

    python run/lambda/save_results.py full-llama-3.2-1b --ip 150.136.64.243

Copies, for the suite (easy-gpt2, full-gpt2, full-llama-3.2-1b, ...):
    checkpoints/gsm-<method>-<suite>/   each model's log, config and best checkpoint (the one its answers came from)
    outputs/gsm-<method>-<suite>/       every answer file
    results/<suite>/                    the tables
    logs/                               into logs/<suite>/ (every job log on the instance)
Add:
    --all          every checkpoint and resume state too
    --no-weights   no checkpoints or resume states (they stay on the Lambda filesystem), when the Mac is short of space
    --ssd NAME     to an external drive (its name in Finder) instead of the repo; always every checkpoint

Only reads from Lambda, and stops if a job is still running there or if Lambda's data files differ from the Mac's. If
it stops, run the same command again: files already copied are skipped. The copy is safe only once it prints
"ALL FILES OK".
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
METHODS = ("cot", "no-cot", "coconut")
# The models must have been trained on the same problems as the Mac's other results
DATA_FILES = ("data/calibration.json", "data/coconut/train.json", "data/coconut/train_full.json")
SPARE = 5e9  # always leave this much free


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def free_space(path: Path) -> int:
    """Bytes free on path's drive. On a Mac, as Finder counts them: with the space macOS frees by itself when it's
    needed (iCloud copies, caches), which shutil.disk_usage leaves out."""
    if sys.platform == "darwin":
        script = (f'ObjC.import("Foundation"); var r = Ref(); $.NSURL.fileURLWithPath({str(path)!r})'
                  '.getResourceValueForKeyError(r, "NSURLVolumeAvailableCapacityForImportantUsageKey", null); r[0].js')
        result = subprocess.run(["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip().isdigit():
            return int(result.stdout.strip())
    return shutil.disk_usage(path).free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", help="easy-gpt2, full-gpt2, full-llama-3.2-1b, ...")
    parser.add_argument("--ip", required=True)
    parser.add_argument("--ssd", help="copy to this drive instead of the repo")
    parser.add_argument("--all", action="store_true", help="every checkpoint, not only the best ones")
    parser.add_argument("--no-weights", action="store_true",
                        help="no checkpoints or resume states (they stay on the Lambda filesystem): everything else")
    parser.add_argument("--key", default=os.path.expanduser("~/.ssh/macbook-lambda.pem"))
    parser.add_argument("--root", default="/lambda/nfs/lre/latent-reasoning-evaluation", help=argparse.SUPPRESS)
    parser.add_argument("--repo", type=Path, default=REPO, help=argparse.SUPPRESS)  # for tests
    parser.add_argument("--spare", type=float, default=SPARE, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        raise SystemExit("needs Python 3.11 or newer:  conda activate lre")
    if args.ssd:
        drive = Path("/Volumes") / args.ssd
        if not drive.is_mount():
            raise SystemExit(f"no drive called {args.ssd!r} is connected")
        dest = drive / "latent-reasoning-results"
    else:
        drive = dest = args.repo
        if not (dest / "pyproject.toml").exists():
            raise SystemExit(f"{dest} isn't the repo")

    host = f"ubuntu@{args.ip}"
    shell = ["ssh", "-i", args.key]

    def lambda_run(command: str, send: str = "") -> str:
        result = subprocess.run([*shell, host, f"cd {args.root} && {command}"], input=send, stdout=subprocess.PIPE,
                                text=True)
        if result.returncode:
            raise SystemExit("that failed on Lambda (see the message above)")
        return result.stdout

    # Finished: no job holds the lock (run/lambda/common.py), and the suite has its tables
    if lambda_run("flock -n /tmp/lre-job.lock true && echo free || echo busy").strip() != "free":
        raise SystemExit("a job is still running on Lambda: wait until it prints OK. Nothing was copied")
    runs = [f"gsm-{m}-{args.suite}" for m in METHODS]
    found = lambda_run(f"ls -d {' '.join(f'checkpoints/{r}' for r in runs)} results/{args.suite} 2>/dev/null || true")
    missing = [p for p in [*(f"checkpoints/{r}" for r in runs), f"results/{args.suite}"] if p not in found.split()]
    if missing:
        raise SystemExit(f"not on Lambda: {', '.join(missing)}. Nothing was copied")

    # Same data as the Mac's (skipped for files the Mac doesn't have, e.g. on a new Mac)
    remote_sums = dict(reversed(line.split()) for line in lambda_run(f"sha256sum {' '.join(DATA_FILES)}").splitlines())
    for name in DATA_FILES:
        local = args.repo / name
        if local.exists() and sha256(local) != remote_sums[name]:
            raise SystemExit(f"{name} on Lambda differs from the Mac's: these models were trained on other data")

    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # keep the Mac awake until this ends

    parts = [*(f"checkpoints/{r}" for r in runs), *(f"outputs/{r}" for r in runs), f"results/{args.suite}", "logs"]

    # Every file and its size
    sizes = {}
    for line in lambda_run(f"find {' '.join(parts)} -type f -print0 | xargs -0 wc -c").splitlines():
        size, name = line.strip().split(" ", 1)
        if name != "total":
            sizes[name] = int(size)

    # Only each model's best checkpoint: the one whose answers were saved
    best = {}
    weights = lambda n: n.startswith("checkpoints/") and (Path(n).name.startswith("checkpoint_")
                                                          or Path(n).name == "resume_state.pt")
    if args.no_weights:
        sizes = {n: s for n, s in sizes.items() if not weights(n)}
        print("No checkpoints or resume states: they stay on the Lambda filesystem")
    elif not (args.all or args.ssd):
        for line in lambda_run(f"grep -H '\"epoch\"' {' '.join(f'outputs/{r}/*/meta.json' for r in runs)}").splitlines():
            path, value = line.split(":", 1)
            best.setdefault(path.split("/")[1], set()).add(f"checkpoint_{value.split(':')[1].strip(' ,')}")
        wanted = {f"checkpoints/{run}/{c}" for run, cs in best.items() for c in cs}
        not_found = sorted(set(runs) - set(best)) + sorted(wanted - set(sizes))
        if not_found:
            raise SystemExit(f"best checkpoints not found on Lambda: {not_found}")
        sizes = {n: s for n, s in sizes.items() if n in wanted or not weights(n)}
        print("Best checkpoints:", ", ".join(sorted(w.removeprefix("checkpoints/") for w in wanted)))

    def place(path: str) -> Path:
        """Where a file goes: the instance's logs into logs/<suite>/, everything else to the same path."""
        return dest / (Path("logs", args.suite, *Path(path).parts[1:]) if path.startswith("logs/") else path)

    to_copy = sum(s for n, s in sizes.items() if not place(n).exists() or place(n).stat().st_size != s)
    free = free_space(drive)
    print(f"{sum(sizes.values()) / 1e9:.1f} GB, {to_copy / 1e9:.1f} GB of it still to copy, {free / 1e9:.1f} GB free")
    if free - to_copy < args.spare:
        raise SystemExit(f"not enough space: {args.spare / 1e9:.0f} GB should stay free. Nothing was copied")

    print("Making the fingerprints on Lambda (several minutes) ...", flush=True)
    listing = lambda_run("xargs -0 sha256sum", send="\0".join(sizes))
    sums = {name: digest for digest, name in (line.split(maxsplit=1) for line in listing.splitlines())}
    if set(sums) != set(sizes):
        raise SystemExit("the files on Lambda changed meanwhile: is something still running there?")

    for part in parts:
        target = place(part + "/x").parent
        target.mkdir(parents=True, exist_ok=True)
        filters = []
        run = Path(part).name
        if part.startswith("checkpoints/") and (run in best or args.no_weights):
            filters = [f"--include=/{c}" for c in sorted(best.get(run, ()))]
            filters += ["--exclude=checkpoint_*", "--exclude=resume_state.pt"]
        print(f"Copying {part}/ to {target}", flush=True)
        copied = subprocess.run(["rsync", "-rt", "--partial", "--progress", "-e", " ".join(shell), *filters,
                                 f"{host}:{args.root}/{part}/", f"{target}/"])
        if copied.returncode:
            raise SystemExit("the copy stopped. Run the same command again to continue")

    print("Checking every file ...", flush=True)
    bad = [n for n, digest in sums.items() if not place(n).is_file() or sha256(place(n)) != digest]
    for name in bad:
        place(name).unlink(missing_ok=True)  # so that the next run copies it again
        print("  wrong or missing:", name)
    if bad:
        raise SystemExit(f"{len(bad)} of {len(sums)} files are wrong. Run the same command again")

    notes = dest / "logs" / args.suite
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "commit.txt").write_text(lambda_run("git log -1 --format='%H %s'"))
    (notes / "sha256.txt").write_text(
        "".join(f"{digest}  {place(name).relative_to(dest)}\n" for name, digest in sums.items()))
    print(f"\n{len(sums)} files in {dest}\nALL FILES OK")


if __name__ == "__main__":
    main()
