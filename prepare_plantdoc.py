import re
import subprocess
from pathlib import Path

from tqdm import tqdm

REPO = Path(r"C:\datasets\PlantDoc")        # the repo you cloned
OUT = Path(r"C:\datasets\PlantDoc_clean")
import shutil

if OUT.exists():
    shutil.rmtree(OUT)


# cleaned copy we'll use


def clean(part: str) -> str:
    part = re.sub(r'[<>:"|?*]', "_", part)   # characters Windows forbids
    return part.rstrip(" .")                  # trailing dots/spaces are also a problem


# 1) List every file in the latest commit: "<mode> blob <sha>\t<path>"
listing = subprocess.run(
    ["git", "-C", str(REPO), "ls-tree", "-r", "-z", "HEAD"],
    check=True, capture_output=True,
).stdout

entries = []
for rec in listing.split(b"\0"):
    if not rec:
        continue
    meta, path = rec.split(b"\t", 1)
    sha = meta.split()[2].decode()
    path = path.decode("utf-8", errors="replace")
    if path.split("/")[0] in ("train", "test"):
        entries.append((sha, path))

print("Files to export:", len(entries))

# 2) Stream each file's bytes out of git and save with a safe name
proc = subprocess.Popen(
    ["git", "-C", str(REPO), "cat-file", "--batch"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
)

written = 0
for sha, path in tqdm(entries):
    proc.stdin.write(sha.encode() + b"\n")
    proc.stdin.flush()
    size = int(proc.stdout.readline().split()[2])
    data = proc.stdout.read(size)
    proc.stdout.read(1)  # trailing newline after each object

    dest = OUT.joinpath(*[clean(p) for p in path.split("/")])
    i = 1
    while dest.exists():                      # avoid collisions after cleaning
        dest = dest.with_name(f"{dest.stem}_{i}{dest.suffix}")
        i += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    written += 1

proc.stdin.close()
proc.wait()

print("Files written:", written)
for split in ("train", "test"):
    d = OUT / split
    if d.exists():
        print(split, "->", len([p for p in d.iterdir() if p.is_dir()]), "class folders")