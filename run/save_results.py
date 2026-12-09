"""Copy one suite's finished runs from the GPU machine (Lambda or vast.ai) into this repo's folders and check every
file. Run on the Mac, from anywhere:

    python run/save_results.py full-llama-3.2-1b --ip 150.136.64.243
    python run/save_results.py full-llama-3.2-1b-icl --vast --ip 213.181.111.2 --port 41234

Lambda: user ubuntu, the repo at /lambda/nfs/lre/latent-reasoning-evaluation, the key ~/.ssh/macbook-lambda.pem.
vast.ai (--vast): user root, the repo at ~/latent-reasoning-evaluation, your usual SSH key; take the IP and port from
the instance's "Direct ssh connect" line (ssh -p <port> root@<ip>). --user, --root and --key change any of these.

Copies, for the suite (easy-gpt2, full-gpt2, full-llama-3.2-1b, ...):
    checkpoints/<suite>/<method>/   each model's log, config and best checkpoint (the one its answers came from)
    outputs/<suite>/<method>/       every answer file
    results/<suite>/                    the tables
    logs/                               into logs/<suite>/ (every job log on the instance)
and the same for <suite>/coconut-base (COCONUT from the base model) when the GPU machine has its answers. A GPU machine
whose code is older than the rename of the runs has them as gsm-<method>-<suite>: they are copied to the new folders,
and their saved names are updated as run/rename_runs.py does.
Add:
    --all          every checkpoint and resume state too
    --no-weights   no checkpoints or resume states (they stay on the GPU machine), when the Mac is short of space
    --ssd NAME     to an external drive (its name in Finder) instead of the repo; always every checkpoint

Only reads from the GPU machine, and stops if a job is still running there or if its data files differ from the Mac's.
If it stops, run the same command again: files already copied are skipped. The copy is safe only once it prints
"ALL FILES OK". The GPU machine needs rsync (run/install.sh installs it).
"""

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from rename_runs import fix_saved_names, new_path

REPO = Path(__file__).resolve().parents[1]
METHODS = ("cot", "no-cot", "coconut")
OPTIONAL_METHODS = ("coconut-base",)  # copied too when the GPU machine has them (task2_llama_icl_coconut_base.py)
# The models must have been trained on the same problems as the Mac's other results
DATA_FILES = ("data/calibration.json", "data/coconut/train.json", "data/coconut/train_full.json")
SPARE = 5e9  # always leave this much free
LAMBDA = {"user": "ubuntu", "root": "/lambda/nfs/lre/latent-reasoning-evaluation", "key": "~/.ssh/macbook-lambda.pem"}
VAST = {"user": "root", "root": "~/latent-reasoning-evaluation", "key": None}  # None: ssh's own keys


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
    parser.add_argument("--vast", action="store_true", help="a vast.ai instance instead of Lambda")
    parser.add_argument("--port", type=int, default=22, help="the SSH port (vast.ai gives one per instance)")
    parser.add_argument("--user", help="the SSH user (default: ubuntu on Lambda, root on vast.ai)")
    parser.add_argument("--root", help="the repo's folder on the GPU machine (default: see above)")
    parser.add_argument("--ssd", help="copy to this drive instead of the repo")
    parser.add_argument("--all", action="store_true", help="every checkpoint, not only the best ones")
    parser.add_argument("--no-weights", action="store_true",
                        help="no checkpoints or resume states (they stay on the GPU machine): everything else")
    parser.add_argument("--key", help="the SSH key file (default: ~/.ssh/macbook-lambda.pem on Lambda; ssh's own "
                                      "keys on vast.ai)")
    parser.add_argument("--repo", type=Path, default=REPO, help=argparse.SUPPRESS)  # for tests
    parser.add_argument("--spare", type=float, default=SPARE, help=argparse.SUPPRESS)
    args = parser.parse_args()
    preset = VAST if args.vast else LAMBDA
    args.user, args.root = args.user or preset["user"], args.root or preset["root"]
    args.key = args.key or preset["key"]
    where = "vast.ai" if args.vast else "Lambda"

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

    host = f"{args.user}@{args.ip}"
    shell = ["ssh", "-p", str(args.port)]
    if args.key:
        key = Path(args.key).expanduser()
        if not key.exists():
            raise SystemExit(f"SSH key {key} not found: give the right one with --key")
        shell += ["-i", str(key)]

    def lambda_run(command: str, send: str = "") -> str:
        result = subprocess.run([*shell, host, f"cd {args.root} && {command}"], input=send, stdout=subprocess.PIPE,
                                text=True)
        if result.returncode:
            raise SystemExit(f"that failed on {where} (see the message above)")
        return result.stdout

    if not lambda_run("command -v rsync || true").strip():
        raise SystemExit(f"rsync isn't installed on {where}: run there  apt-get install -y rsync  (or install.sh)")

    # Finished: no job holds the lock (run/common.py), and the suite has its tables
    if lambda_run("flock -n /tmp/lre-job.lock true && echo free || echo busy").strip() != "free":
        raise SystemExit(f"a job is still running on {where}: wait until it prints OK. Nothing was copied")
    # The GPU machine's code may be older than the rename of the runs (gsm-<method>-<suite>, rename_runs.py)
    old_names = bool(lambda_run(f"ls -d checkpoints/gsm-cot-{args.suite} 2>/dev/null || true").strip())
    run_name = (lambda m: f"gsm-{m}-{args.suite}") if old_names else (lambda m: f"{args.suite}/{m}")
    if old_names:
        print(f"{where} has the old run names (gsm-<method>-{args.suite}): copying them to {args.suite}/<method>")
    runs = [run_name(m) for m in METHODS]
    optional = [run_name(m) for m in OPTIONAL_METHODS]
    found = lambda_run(f"ls -d {' '.join(f'checkpoints/{r} outputs/{r}' for r in runs + optional)} "
                       f"results/{args.suite} 2>/dev/null || true").split()
    missing = [p for p in [*(f"checkpoints/{r}" for r in runs), f"results/{args.suite}"] if p not in found]
    if missing:
        raise SystemExit(f"not on {where}: {', '.join(missing)}. Nothing was copied")
    for run in optional:
        if f"checkpoints/{run}" in found and f"outputs/{run}" in found:
            print(f"Also copying {run}")
            runs.append(run)
        elif f"checkpoints/{run}" in found:
            print(f"Not copying {run}: it has no test answers yet")

    # Same data as the Mac's (skipped for files the Mac doesn't have, e.g. on a new Mac)
    remote_sums = dict(reversed(line.split()) for line in lambda_run(f"sha256sum {' '.join(DATA_FILES)}").splitlines())
    for name in DATA_FILES:
        local = args.repo / name
        if local.exists() and sha256(local) != remote_sums[name]:
            raise SystemExit(f"{name} on {where} differs from the Mac's: these models were trained on other data")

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
        print(f"No checkpoints or resume states: they stay on {where}")
    elif not (args.all or args.ssd):
        for line in lambda_run(f"grep -H '\"epoch\"' {' '.join(f'outputs/{r}/*/meta.json' for r in runs)}").splitlines():
            path, value = line.split(":", 1)
            best.setdefault("/".join(path.split("/")[1:-2]), set()).add(f"checkpoint_{value.split(':')[1].strip(' ,')}")
        wanted = {f"checkpoints/{run}/{c}" for run, cs in best.items() for c in cs}
        not_found = sorted(set(runs) - set(best)) + sorted(wanted - set(sizes))
        if not_found:
            raise SystemExit(f"best checkpoints not found on {where}: {not_found}")
        sizes = {n: s for n, s in sizes.items() if n in wanted or not weights(n)}
        print("Best checkpoints:", ", ".join(sorted(w.removeprefix("checkpoints/") for w in wanted)))

    def place(path: str) -> Path:
        """Where a file goes: the instance's logs into logs/<suite>/, runs under their new names, everything else to
        the same path."""
        return dest / (Path("logs", args.suite, *Path(path).parts[1:]) if path.startswith("logs/") else new_path(path))

    to_copy = sum(s for n, s in sizes.items() if not place(n).exists() or place(n).stat().st_size != s)
    free = free_space(drive)
    print(f"{sum(sizes.values()) / 1e9:.1f} GB, {to_copy / 1e9:.1f} GB of it still to copy, {free / 1e9:.1f} GB free")
    if free - to_copy < args.spare:
        raise SystemExit(f"not enough space: {args.spare / 1e9:.0f} GB should stay free. Nothing was copied")

    print(f"Making the fingerprints on {where} (several minutes) ...", flush=True)
    listing = lambda_run("xargs -0 sha256sum", send="\0".join(sizes))
    sums = {name: digest for digest, name in (line.split(maxsplit=1) for line in listing.splitlines())}
    if set(sums) != set(sizes):
        raise SystemExit(f"the files on {where} changed meanwhile: is something still running there?")

    for part in parts:
        target = place(part + "/x").parent
        target.mkdir(parents=True, exist_ok=True)
        filters = []
        run = part.split("/", 1)[1]
        if part.startswith("checkpoints/") and (run in best or args.no_weights):
            filters = [f"--include=/{c}" for c in sorted(best.get(run, ()))]
            filters += ["--exclude=checkpoint_*", "--exclude=resume_state.pt"]
        print(f"Copying {part}/ to {target}", flush=True)
        copied = subprocess.run(["rsync", "-rt", "--partial", "--progress", "-e", shlex.join(shell), *filters,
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

    if old_names:  # their config.yaml and meta.json files get the new names: fingerprint them again
        for run in runs:
            fix_saved_names(dest, new_path(f"checkpoints/{run}").removeprefix("checkpoints/"))
        sums.update({n: sha256(place(n)) for n in sums if Path(n).name in ("config.yaml", "meta.json")})

    notes = dest / "logs" / args.suite
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "commit.txt").write_text(lambda_run("git log -1 --format='%H %s'"))
    (notes / "sha256.txt").write_text(
        "".join(f"{digest}  {place(name).relative_to(dest)}\n" for name, digest in sums.items()))
    print(f"\n{len(sums)} files in {dest}\nALL FILES OK")


if __name__ == "__main__":
    main()
