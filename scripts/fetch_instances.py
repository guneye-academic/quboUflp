"""Download the published benchmark instances of the paper and check them against data/instances.sha256.

    python scripts/fetch_instances.py            download what is missing or differs, then check every file
    python scripts/fetch_instances.py --check    only check the files already present
    python scripts/fetch_instances.py --root DIR download into DIR instead of the repository (e.g. an empty test folder)

Sources: OR-Library (Beasley) for cap71-cap134; UflLib (mirror at RWTH Aachen) for the Kochetov-Ivanenko classes Gap-A,
Gap-B, Gap-C (packages CLSA, CLSB, CLSC) and the Koerkel-Ghosh asymmetric instances. These files are not redistributed
with the code. The manifest holds the SHA-256 of each file as used in the paper, computed after normalizing line endings
to LF, so a checkout on Windows or Linux gives the same hash. Archives are cached in data/raw/_downloads/.
"""
import argparse
import hashlib
import io
import os
import sys
import tarfile
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "data", "instances.sha256")


def content_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def read_manifest():
    rows = []
    for line in open(MANIFEST, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            h, path, src = line.split()
            rows.append((h, path, src))
    return rows


def download(url):
    req = urllib.request.Request(url, headers={"User-Agent": "QuboUflp-reproduction"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def member_for(tar, rel_path):
    """The archive member of a manifest path: matched by file name, and by the longest common path tail if the name
    occurs more than once."""
    parts = rel_path.split("/")
    cands = [m for m in tar.getmembers() if m.isfile() and m.name.replace("\\", "/").split("/")[-1] == parts[-1]]
    if len(cands) > 1:
        def tail(m):
            mp = m.name.replace("\\", "/").split("/")
            k = 0
            while k < min(len(mp), len(parts)) and mp[-1 - k] == parts[-1 - k]:
                k += 1
            return k
        cands.sort(key=tail, reverse=True)
    return cands[0] if cands else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check the files that are present")
    ap.add_argument("--root", default=ROOT, help="folder the manifest paths are relative to (default: the repository)")
    a = ap.parse_args()
    rows = read_manifest()
    cache_dir = os.path.join(a.root, "data", "raw", "_downloads")
    archives = {}
    fetched = failed = 0
    if not a.check:
        for h, rel, src in rows:
            dest = os.path.join(a.root, *rel.split("/"))
            if os.path.exists(dest) and content_hash(dest) == h:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                if "#" not in src:                                   # a plain file (OR-Library)
                    data = download(src)
                else:                                                # a file inside a UflLib archive
                    url, _ = src.split("#", 1)
                    if url not in archives:
                        os.makedirs(cache_dir, exist_ok=True)
                        cached = os.path.join(cache_dir, url.rsplit("/", 1)[-1])
                        if not os.path.exists(cached):
                            print(f"[fetch] downloading {url}", flush=True)
                            open(cached, "wb").write(download(url))
                        archives[url] = tarfile.open(cached, "r:*")
                    m = member_for(archives[url], rel)
                    if m is None:
                        raise FileNotFoundError(f"{rel.split('/')[-1]} not found in {url}")
                    data = archives[url].extractfile(m).read()
                open(dest, "wb").write(data)
                fetched += 1
            except Exception as e:                                   # report and go on with the others
                failed += 1
                print(f"[fetch] FAILED {rel}: {e}\n        source: {src}")
    ok = bad = missing = 0
    for h, rel, src in rows:
        dest = os.path.join(a.root, *rel.split("/"))
        if not os.path.exists(dest):
            missing += 1
            print(f"[check] missing   {rel}")
        elif content_hash(dest) != h:
            bad += 1
            print(f"[check] DIFFERENT {rel}  (expected {h[:12]}..., got {content_hash(dest)[:12]}...)")
        else:
            ok += 1
    print(f"[fetch] {fetched} files downloaded, {failed} failed; [check] {ok} of {len(rows)} files match the paper's, "
          f"{bad} different, {missing} missing")
    sys.exit(0 if ok == len(rows) else 1)


if __name__ == "__main__":
    main()
