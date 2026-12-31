"""P1-P7: find sports clips on Wikimedia Commons, cut 5 s windows, record Pranav's choices.

python -m src.clips --fetch            # list candidates in results/partB_clips.csv
python -m src.clips --cut 60           # cut the first 60 undecided candidates, build the page
python -m src.clips --cut              # rebuild the accepted clips
python -m src.clips --merge <csv>      # copy decisions exported by the page into the CSV
python -m src.clips --smoke            # generated video, temp dir, no network
"""
import argparse
import csv
import hashlib
import html
import json
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

SPORTS = ["association football", "basketball", "volleyball", "ice hockey", "tennis", "athletics", "handball"]
LICENCE = re.compile(r"(CC0|Public domain|CC BY)(?!-N)", re.I)
REASONS = {"no_play", "archive", "minor", "cut", "small"}
COLUMNS = ["clip_id", "order", "sport", "event", "title", "page_url", "file_url", "sha1", "author",
           "licence", "licence_url", "start_s", "decision", "reason"]
FPS, FRAMES, SECONDS, MIN_DURATION, OFFERED = 25, 125, 5, 8, 8
CAPS = {"total": 30, "uploader": 4, "event": 3}  # accepted clips, P3 and P4
UA = "clip-metadata-check/0.1"
CSV, CLIP_DIR, PAGE_DATA = Path("results/partB_clips.csv"), Path("data/partB/clips"), Path("data/partB/viewer")


def api(**q):
    """P1: one request at a time; wait as long as the server asks after a 429."""
    q.update(action="query", format="json", formatversion="2")
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)
    for _ in range(5):
        time.sleep(1)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                d = json.load(r)
            if "error" in d:
                raise RuntimeError(f"Wikimedia error: {d['error']}")
            return d
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 60))
    raise RuntimeError("Wikimedia is still rate limiting; try again later")


def pages(**q):
    cont = {}
    while True:
        d = api(**q, **cont)
        yield from d.get("query", {}).get("pages", [])
        if "continue" not in d:
            return
        cont = d["continue"]


def fetch():
    """P1: every file in the sport categories and their direct subcategories."""
    out = {}
    for sport in SPORTS:
        top = f"Category:Videos of {sport}"
        subs = [p["title"] for p in pages(generator="categorymembers", gcmtitle=top, gcmtype="subcat", gcmlimit="100")]
        before = len(out)
        for cat in [top, *subs]:
            for p in pages(generator="categorymembers", gcmtitle=cat, gcmtype="file", gcmlimit="50",
                           prop="videoinfo", viprop="size|extmetadata|url|sha1|user"):
                if p.get("videoinfo"):
                    out.setdefault(p["pageid"], describe(p, sport))
        print(f"{sport}: {len(out) - before} files in {1 + len(subs)} categories")
        if len(out) == before:
            raise RuntimeError(f"no files found for {sport}")
    return list(out.values())


def describe(page, sport):
    v = page["videoinfo"][0]
    meta = {k: html.unescape(re.sub(r"<[^>]+>", "", str(x.get("value", "")))).strip()
            for k, x in v.get("extmetadata", {}).items()}
    title = page["title"].removeprefix("File:")
    day = re.search(r"\d{4}-\d\d-\d\d", meta.get("DateTimeOriginal", ""))
    year = re.search(r"(?<!\d)(1[89]|20)\d\d(?!\d)", meta.get("DateTimeOriginal", ""))
    author = v.get("user", "")
    # P3: one uploader on one recording day is one event; without a date, use the title minus its numbering.
    event = f"{author} | {day[0] if day else re.sub(r'[\d()]+', '', Path(title).stem).strip()}"
    return {"id": page["pageid"], "sport": sport, "event": event, "title": title, "page_url": v.get("descriptionurl", ""),
            "file_url": v.get("url", "").split("?")[0], "sha1": v.get("sha1", ""), "author": meta.get("Artist") or author,
            "uploader": author, "licence": meta.get("LicenseShortName", ""), "licence_url": meta.get("LicenseUrl", ""),
            "height": v.get("height") or 0, "duration": v.get("duration") or 0, "size": v.get("size") or 0,
            "year": int(year[0]) if year else None}


def eligible(f):
    """P2."""
    return (f["height"] >= 720 and f["duration"] >= MIN_DURATION and 0 < f["size"] <= 300e6
            and bool(LICENCE.match(f["licence"])) and (f["year"] is None or f["year"] >= 1980))


def order(files, seed=0):
    """P3: shuffle within sport, take sports in turn, first windows before second windows."""
    rng, queues = random.Random(seed), []
    for sport in SPORTS:
        fs = sorted((f for f in files if f["sport"] == sport and eligible(f)), key=lambda f: f["id"])
        rng.shuffle(fs)
        queues.append([(f, 0) for f in fs] + [(f, 1) for f in fs if f["duration"] >= 2 * SECONDS])
    rows, offered = [], {}
    for i in range(max(map(len, queues), default=0)):
        for q in queues:
            if i < len(q) and offered.get(q[i][0]["uploader"], 0) < OFFERED:
                f, w = q[i]
                offered[f["uploader"]] = offered.get(f["uploader"], 0) + 1
                rows.append({**{c: f.get(c, "") for c in COLUMNS}, "clip_id": f"{f['id']}_{w}", "order": len(rows)})
    return rows


def start_time(clip_id, duration, seed=0):
    """P3: window w lies in its own half of the file, so two windows never overlap. None if it does not fit."""
    w = int(clip_id.rsplit("_", 1)[1])
    parts = 2 if duration >= 2 * SECONDS else 1
    if w >= parts or duration < SECONDS:
        return None
    part = duration / parts
    return round(w * part + random.Random(f"{seed}-{clip_id}").random() * (part - SECONDS), 2)


def run(args, timeout):
    """Run ffmpeg or ffprobe. Any failure raises OSError, so a network problem never counts as a verdict on a clip."""
    try:
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        raise OSError("timed out") from None
    if r.returncode:
        raise OSError((r.stderr.strip().splitlines() or ["failed"])[-1])
    return r.stdout


def download(row, folder):
    """One request per video, spaced out, waiting as long as the server asks. Checks the listed SHA-1."""
    url = row["file_url"]
    if not url.startswith("http"):
        return Path(url)
    dst = Path(folder) / (row["clip_id"].rsplit("_", 1)[0] + Path(url).suffix)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for _ in range(3):
        time.sleep(10)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r, \
                    open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 600))
            continue
        with open(tmp, "rb") as f:
            if hashlib.file_digest(f, "sha1").hexdigest() != row["sha1"]:
                raise OSError("the file is incomplete or no longer the listed version (SHA-1 differs)")
        tmp.replace(dst)
        return dst
    raise OSError("still rate limited")


def probe(src, entry, *args):
    text = run(["ffprobe", "-v", "error", "-select_streams", "v:0", *args, "-show_entries", entry,
                "-of", "csv=p=0", str(src)], 60).strip().strip(",")
    try:
        return float(text)
    except ValueError:
        raise OSError(f"ffprobe gave no {entry}") from None


def frames(path):
    try:
        return probe(path, "stream=nb_read_packets", "-count_packets")
    except OSError:
        return 0  # ffmpeg writes a clip without a video stream when it seeks past the last frame


def cut(src, start, dst):
    """P6: exactly 125 frames at 25 fps, no audio, height at most 720. False if the source is too short for them."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    try:
        run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(src), "-an", "-vf",
             rf"fps={FPS},scale=-2:trunc(min(720\,ih)/2)*2", "-frames:v", str(FRAMES), "-c:v", "libx264",
             "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], 240)
        if tmp.stat().st_size == 0 or frames(tmp) != FRAMES:
            return False
        tmp.replace(dst)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def cut_rows(rows, clip_dir, limit=None, save=lambda: None, log=print):
    """Cut the first `limit` undecided candidates, or with no limit every accepted clip.

    A file that breaks P2 or P6 is rejected as `filter`. A failed download stays undecided for a rerun.
    Returns the clip ids that failed."""
    todo = [r for r in rows if r["decision"] == ("accept" if limit is None else "")][:limit]
    failed, streak = [], 0
    for n, r in enumerate(todo, 1):
        dst = Path(clip_dir) / f"{r['clip_id']}.mp4"
        if dst.exists() and r["start_s"] != "":
            continue
        try:
            src = download(r, Path(clip_dir).parent / "sources")
            if r["start_s"] == "":
                duration = probe(src, "format=duration")
                s = start_time(r["clip_id"], duration) if duration >= MIN_DURATION else None
                r["start_s"] = "" if s is None else s
                save()  # before the clip exists, so no clip can lack its start time
            ok = r["start_s"] != "" and cut(src, r["start_s"], dst)
        except OSError as e:
            if isinstance(e, PermissionError):
                raise  # a file is locked here, for example the CSV open in Excel
            failed.append(r["clip_id"])
            streak += 1
            log(f"{n}/{len(todo)} {r['clip_id']} download failed: {e}")
            if streak == 3:
                log("three failures in a row; stopping")
                break
            continue
        streak = 0
        if not ok:
            if limit is None:
                raise RuntimeError(f"could not rebuild accepted clip {r['clip_id']} from {r['file_url']}")
            r["decision"], r["reason"] = "reject", "filter"
            save()
        log(f"{n}/{len(todo)} {r['clip_id']} {'ok' if ok else 'too short'}")
    return failed


def write_page(rows, clip_dir, page_dir):
    """P18 screening data, in P3 order: every decided clip, so the caps count them all, then undecided
    clips up to the first one not on disk, so a failed download cannot change the order."""
    show = []
    for r in rows:
        have = (Path(clip_dir) / f"{r['clip_id']}.mp4").exists()
        if r["reason"] == "filter":
            continue
        if not r["decision"] and not have:
            break
        show.append({**{k: r[k] for k in ("clip_id", "sport", "event", "title", "page_url", "author", "licence",
                                          "decision", "reason")}, "uploader": uploader(r)})
    Path(page_dir).mkdir(parents=True, exist_ok=True)
    # "<" is escaped so a title can never close the script tag.
    text = json.dumps(show, ensure_ascii=False).replace("<", "\\u003c")
    tmp = Path(page_dir) / "screen.tmp"
    tmp.write_text(f"window.CAPS = {json.dumps(CAPS)};\nwindow.CLIPS = {text};\n", encoding="utf-8")
    tmp.replace(Path(page_dir) / "screen.js")
    return sum(not c["decision"] for c in show)


def uploader(row):
    return row["event"].split(" | ")[0]


def merge(rows, decisions):
    """P4: the page's file holds every decision so far and replaces the old ones, so an undo carries over.
    Raises, changing nothing, on unknown or repeated clips, bad values, an older file, or a broken cap."""
    by_id, new = {r["clip_id"]: r for r in rows}, {}
    for d in decisions:
        cid, dec, why = d["clip_id"], d["decision"], d["reason"]
        if cid not in by_id or cid in new or by_id[cid]["reason"] == "filter":
            raise ValueError(f"unknown or repeated clip {cid}")
        if not (dec == "accept" and why == "" or dec == "reject" and why in REASONS or (dec, why) == ("skip", "cap")):
            raise ValueError(f"clip {cid}: bad decision {dec!r} / {why!r}")
        new[cid] = (dec, why)
    old = sum(bool(r["decision"]) and r["reason"] != "filter" for r in rows)
    if len(new) < old:
        raise ValueError(f"the file has {len(new)} decisions but {old} are already saved; is it an older download?")
    accepted = [by_id[c] for c, (dec, _) in new.items() if dec == "accept"]
    for name, groups in (("total", ["all"] * len(accepted)), ("uploader", [uploader(r) for r in accepted]),
                         ("event", [r["event"] for r in accepted])):
        for group, n in Counter(groups).items():
            if n > CAPS[name]:
                raise ValueError(f"{n} accepted clips for {name} {group!r}; the cap is {CAPS[name]}")
    for r in rows:
        if r["reason"] != "filter":
            r["decision"], r["reason"] = new.get(r["clip_id"], ("", ""))


def smoke(out):
    out = Path(out)
    src = out / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=12", str(src)], check=True)
    f = {"id": 1, "sport": "tennis", "event": "e", "title": "generated", "file_url": str(src), "uploader": "u",
         "author": "u", "licence": "CC0", "height": 720, "duration": 97701, "size": 1, "year": None}
    rows = order([f])
    cut_rows(rows, out / "clips", limit=10)
    write(out / "clips.csv", rows)
    write_page(rows, out / "clips", out / "viewer")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cut", nargs="?", type=int, const=0, metavar="N")
    p.add_argument("--merge", metavar="CSV")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if a.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            print(f"smoke: {len(smoke(tmp))} clips")
        return
    if a.fetch:
        if CSV.exists():
            raise SystemExit(f"{CSV} exists; the candidate order is frozen (P3)")
        rows = order(fetch())
        write(CSV, rows)
        print(f"{len(rows)} candidates, {len({r['event'] for r in rows})} events")
    if a.merge:
        rows = read(CSV)
        merge(rows, read(a.merge))
        write(CSV, rows)
        print({d: sum(r["decision"] == d for r in rows) for d in ("accept", "reject", "skip")})
    if a.cut is not None:
        rows = read(CSV)
        failed = cut_rows(rows, CLIP_DIR, a.cut or None, save=lambda: write(CSV, rows))
        print(f"{write_page(rows, CLIP_DIR, PAGE_DATA)} clips to look at: open viewer/index.html")
        if failed:
            raise SystemExit(f"{len(failed)} downloads failed, run the same command again: {' '.join(failed)}")


if __name__ == "__main__":
    main()
