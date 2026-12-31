import hashlib
import io
import subprocess
import urllib.error

import pytest

from src import clips


def _file(i, sport="tennis", uploader=None, **kw):
    return {"id": i, "sport": sport, "event": f"e{i}", "title": f"t{i}", "uploader": uploader or f"u{i}", "author": "a",
            "licence": "CC BY-SA 4.0", "height": 720, "duration": 60, "size": 1, "year": 2015, **kw}


def test_p2_filter():
    assert clips.eligible(_file(1))
    for bad in ({"height": 480}, {"duration": 7}, {"size": 4e8}, {"year": 1900}, {"licence": "CC BY-NC 4.0"}, {"licence": ""}):
        assert not clips.eligible(_file(1, **bad)), bad


def test_p3_order_is_seeded_alternates_sports_and_limits_uploaders():
    files = [_file(i) for i in range(5)] + [_file(i, "handball", "same") for i in range(10, 30)]
    rows = clips.order(files)
    assert rows == clips.order(files[::-1])
    assert [r["sport"] for r in rows[:4]] == ["tennis", "handball"] * 2
    assert sum(r["sport"] == "handball" for r in rows) == clips.OFFERED
    assert len({r["clip_id"] for r in rows}) == len(rows)


def test_p3_windows_fit_and_never_overlap():
    for i in range(50):
        a, b = clips.start_time(f"{i}_0", 10.5), clips.start_time(f"{i}_1", 10.5)
        assert 0 <= a and a + 5 <= b + 0.01 and b + 5 <= 10.51
    assert clips.start_time("1_1", 9) is None and clips.start_time("1_0", 4) is None


def test_p3_event_groups_numbered_files_of_one_day():
    def page(title, date):
        return {"pageid": 1, "title": title, "videoinfo": [{"user": "u", "extmetadata": {
            "DateTimeOriginal": {"value": date}, "Artist": {"value": "<a href='x'>Jo &amp; Al</a>"}}}]}
    one, two = (clips.describe(page(f"File:A v B ({n}).ogv", ""), "tennis") for n in (1, 2))
    assert one["event"] == two["event"] and one["author"] == "Jo & Al"
    assert clips.describe(page("File:x.ogv", "2011-03-04"), "tennis")["event"] == "u | 2011-03-04"


def test_p2_p6_smoke_uses_the_real_duration_and_cuts_125_frames(tmp_path):
    rows = clips.smoke(tmp_path)  # metadata claims 97,701 s, the file has 12 s
    assert [r["decision"] for r in rows] == ["", ""]
    for r in rows:
        assert float(r["start_s"]) <= 7
        assert clips.probe(tmp_path / "clips" / f"{r['clip_id']}.mp4", "stream=nb_read_packets", "-count_packets") == 125
    assert clips.read(tmp_path / "clips.csv")[0]["clip_id"] == "1_0"


def test_p6_failed_download_stays_undecided_and_short_file_is_filtered(tmp_path):
    rows = clips.order([_file(1, duration=8, file_url=str(tmp_path / "missing.mp4"))])
    assert clips.cut_rows(rows, tmp_path, limit=5, log=lambda *_: None) == ["1_0"]
    assert (rows[0]["decision"], rows[0]["start_s"]) == ("", "")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=6", str(tmp_path / "missing.mp4")], check=True)
    assert clips.cut_rows(rows, tmp_path, limit=5, log=lambda *_: None) == []
    assert (rows[0]["decision"], rows[0]["reason"]) == ("reject", "filter")


def test_p6_start_time_is_saved_before_the_clip_exists(tmp_path):
    clips.smoke(tmp_path)
    rows = clips.read(tmp_path / "clips.csv")
    for r in rows:
        r["start_s"] = ""

    def locked():
        raise PermissionError("open in Excel")
    with pytest.raises(PermissionError):
        clips.cut_rows(rows, tmp_path / "new", limit=5, save=locked, log=lambda *_: None)
    assert not list(tmp_path.glob("new/*"))


def _d(cid, decision="accept", reason=""):
    return {"clip_id": cid, "decision": decision, "reason": reason}


def test_p4_merge_checks_everything_before_changing_anything():
    rows = clips.order([_file(1, duration=8), _file(2, duration=8)])
    a, b = (r["clip_id"] for r in rows)
    for bad in (_d("9_0"), _d(a), _d(b, "reject", "too hard"), _d(b, "")):
        with pytest.raises(ValueError):
            clips.merge(rows, [_d(a), bad])
        assert rows[0]["decision"] == ""
    clips.merge(rows, [_d(a), _d(b, "reject", "small")])
    clips.merge(rows, [_d(a, "reject", "cut"), _d(b)])
    assert [r["decision"] for r in rows] == ["reject", "accept"]
    with pytest.raises(ValueError, match="older"):
        clips.merge(rows, [_d(a)])


def test_p4_merge_clears_an_undone_decision():
    rows = clips.order([_file(i, duration=8) for i in range(3)])
    a, b, c = (r["clip_id"] for r in rows)
    clips.merge(rows, [_d(a), _d(b)])
    clips.merge(rows, [_d(a), _d(c)])
    assert [r["decision"] for r in rows] == ["accept", "", "accept"]


@pytest.mark.parametrize("n,event,ok", [(30, "u{0} | e", True), (31, "u{0} | e", False), (4, "u | e{0}", True),
                                        (5, "u | e{0}", False), (3, "u | e", True), (4, "u | e", False)])
def test_p3_p4_merge_enforces_the_caps(n, event, ok):
    rows = clips.order([_file(i, duration=8, event=event.format(i)) for i in range(n)])
    picks = [_d(r["clip_id"]) for r in rows]
    if ok:
        clips.merge(rows, picks)
    else:
        with pytest.raises(ValueError, match="cap"):
            clips.merge(rows, picks)


def test_p18_page_keeps_decided_clips_and_stops_at_a_missing_one(tmp_path):
    rows = clips.order([_file(i, duration=8) for i in range(4)])
    rows[0]["decision"] = "accept"  # decided, clip deleted: must still count toward the caps
    for r in (rows[1], rows[3]):
        (tmp_path / f"{r['clip_id']}.mp4").touch()
    assert clips.write_page(rows, tmp_path, tmp_path) == 1
    text = (tmp_path / "screen.js").read_text(encoding="utf-8")
    assert [f'"{r["clip_id"]}"' in text for r in rows] == [True, True, False, False]


def test_p18_page_data_cannot_close_the_script_tag(tmp_path):
    rows = clips.order([_file(1, duration=8, title="</script><b>")])
    (tmp_path / f"{rows[0]['clip_id']}.mp4").touch()
    assert clips.write_page(rows, tmp_path, tmp_path) == 1
    assert "</script>" not in (tmp_path / "screen.js").read_text(encoding="utf-8")


def test_p6_download_waits_as_asked_and_checks_the_file(tmp_path, monkeypatch):
    replies, slept = [429, b"video", b"changed"], []

    def urlopen(req, timeout):
        r = replies.pop(0)
        if r == 429:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"Retry-After": "600"}, None)
        return io.BytesIO(r)
    monkeypatch.setattr(clips.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(clips.time, "sleep", slept.append)
    row = {"clip_id": "1_0", "file_url": "https://x/a.webm", "sha1": hashlib.sha1(b"video").hexdigest()}
    assert clips.download(row, tmp_path).read_bytes() == b"video" and 600 in slept
    assert clips.download({**row, "clip_id": "1_1"}, tmp_path).name == "1.webm"  # second window: no new request
    with pytest.raises(OSError, match="SHA-1"):
        clips.download({**row, "clip_id": "2_0"}, tmp_path)
    assert not (tmp_path / "2.webm").exists()
