"""Recover source URLs from the Internet Archive for images the live sites no longer serve.

Re-crawling the source sites recovered 290 of 353 third-party images. The remaining 63 all
had a working seed, so the pages were reachable and the images were not on them any more:
the sites were rebuilt after collection. The Wayback Machine holds captures from before
those rebuilds.

For each host, the CDX index is asked for archived images, each is downloaded from the
archive and hashed, and a byte-exact match against an image we hold gives back the address
that image was originally served from. The archive rewrites URLs, so what gets recorded is
the original address the capture was taken of, not the web.archive.org one.

The archive rate-limits hard and answers 429 and 503 under load, so every request backs
off and retries rather than treating a refusal as an absence.

    python tools/recover_urls_wayback.py --index /tmp/thirdparty_index.json \
        --known output/image_url_recovery.json --out output/image_url_wayback.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request

UA = ("WashiResearchBot/1.0 (academic dataset reconstruction, Osaka University; "
      "recovering source addresses for previously collected images)")
CDX = "https://web.archive.org/cdx/search/cdx"


def get(url: str, timeout: int = 45, tries: int = 5) -> bytes | None:
    """One request, with the patience the archive expects."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return f.read()
        except Exception as exc:
            code = getattr(exc, "code", None)
            if i == tries - 1:
                return None
            # 429 and 503 are the archive asking for room, not a missing capture
            time.sleep((6 if code in (429, 503) else 2) * (i + 1))
    return None


def archived_images(host: str, limit: int = 600) -> list[tuple[str, str]]:
    """(timestamp, original url) for image captures of a host."""
    q = (f"{CDX}?url={urllib.parse.quote(host)}%2F*&output=json"
         f"&filter=mimetype:image/.*&collapse=digest&limit={limit}"
         f"&fl=timestamp,original")
    body = get(q)
    if not body:
        return []
    try:
        rows = json.loads(body.decode("utf-8", "ignore"))
    except Exception:
        return []
    return [(r[0], r[1]) for r in rows[1:] if len(r) >= 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--known", required=True, help="URLs already recovered from live sites")
    ap.add_argument("--hosts", required=True, help="JSON list of hosts to search")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delay", type=float, default=1.5)
    args = ap.parse_args()

    idx = json.loads(open(args.index).read())
    hashes = idx["hash_to_path"]
    meta = idx["path_meta"]
    known = json.loads(open(args.known).read())
    own = {"echizen_wasi-2.pdf", "washi_mode"}
    wanted = {h: p for h, p in hashes.items()
              if p not in known and meta.get(p, {}).get("source") not in own}
    print(f"looking for {len(wanted)} images")

    found: dict[str, dict] = {}
    if __import__("os").path.exists(args.out):
        found = json.loads(open(args.out).read())
        print(f"resuming with {len(found)}")

    for host in json.loads(open(args.hosts).read()):
        outstanding = [p for p in wanted.values() if p not in found]
        if not outstanding:
            break
        caps = archived_images(host)
        print(f"\n=== {host}: {len(caps)} archived images, {len(outstanding)} still wanted ===",
              flush=True)
        for ts, original in caps:
            if not [p for p in wanted.values() if p not in found]:
                break
            # `id_` asks the archive for the bytes as captured, unrewritten
            blob = get(f"https://web.archive.org/web/{ts}id_/{original}", timeout=60, tries=3)
            time.sleep(args.delay)
            if not blob:
                continue
            h = hashlib.sha256(blob).hexdigest()
            if h in wanted and wanted[h] not in found:
                found[wanted[h]] = {"url": original, "match": "sha256",
                                    "via": "wayback", "timestamp": ts}
                print(f"    match {wanted[h].split('/')[-1][:40]:40s} <- {original[:70]}",
                      flush=True)
                json.dump(found, open(args.out, "w"), ensure_ascii=False, indent=1)

    print(f"\nrecovered {len(found)} further images from the archive")
    by = collections.Counter(meta[p]["source"] for p in found if p in meta)
    for s, n in by.most_common(10):
        print(f"  {n:3d}  {s[:50]}")


if __name__ == "__main__":
    main()
