import json
import subprocess

import cv2
import numpy as np
import pytest

from onecam import score as sc
from onecam.assemble import Good, edit_list, render
from onecam.cli import main
from onecam.media import cut, fetch, frames, probe
from onecam.plan import ANGLES, crossview_prompt, cut_points, make_plan, prompt, windows

FPS = 24


def scene(path, seconds=5.0, shift=0.0, view=0, tone=True, seed=3, zoom=1.0, cut_at=None):
    """A textured room with a ball that swings on an uneven rhythm. `view` repaints the room for a new camera."""
    rng = np.random.default_rng(seed + view)
    W, H = 640, 360
    room = cv2.resize(rng.integers(40, 220, (45, 80, 3), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    other = cv2.resize(np.random.default_rng(99).integers(40, 220, (45, 80, 3), np.uint8), (W, H))
    raw = str(path) + ".raw.mp4"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(seconds * FPS)):
        t = i / FPS - shift
        f = (other if cut_at and i / FPS >= cut_at else room).copy()
        x = W / 2 + 150 * np.sin(2.1 * t + 1.7 * np.sin(1.3 * t))
        cv2.circle(f, (int(x), 180 + 30 * view), 46, (30, 60, 250), -1)
        cv2.circle(f, (int(x) + 12, 170 + 30 * view), 14, (250, 250, 250), -1)
        if zoom != 1.0:
            w, h = int(W / zoom), int(H / zoom)
            f = cv2.resize(f[(H - h) // 2 : (H + h) // 2, (W - w) // 2 : (W + w) // 2], (W, H))
        vw.write(f)
    vw.release()
    a = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "aac", "-shortest"] if tone else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", raw, *a, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True
    )
    return path


@pytest.fixture(autouse=True)
def no_faces(monkeypatch):
    """The drawn scenes hold no people, so the face model is not downloaded in tests."""
    monkeypatch.setattr(sc, "embed_faces", lambda clip, min_score=0.8: [[] for _ in clip])


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return scene(tmp_path_factory.mktemp("v") / "src.mp4")


def test_new_view_in_time_passes(src, tmp_path):
    r = sc.score(src, scene(tmp_path / "t.mp4", view=1))
    assert r.verdict != "reject", r.problems
    assert abs(r.lag) < 0.1 and r.sync > 0.8 > r.chance


def test_late_take_is_rejected_with_the_right_lag(src, tmp_path):
    r = sc.score(src, scene(tmp_path / "t.mp4", view=1, shift=0.5))
    assert r.verdict == "reject"
    assert r.lag == pytest.approx(0.5, abs=0.1)


def test_a_zoom_is_not_a_new_angle(src, tmp_path):
    r = sc.score(src, scene(tmp_path / "t.mp4", zoom=1.3))
    assert any("barely moved" in p for p in r.problems)


def test_a_mirrored_copy_is_not_a_new_angle(src, tmp_path):
    out = tmp_path / "m.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "hflip", str(out)], check=True)
    assert any("barely moved" in p for p in sc.score(src, out).problems)


def test_hidden_cut_is_rejected(src, tmp_path):
    r = sc.score(src, scene(tmp_path / "t.mp4", view=1, cut_at=2.5))
    assert any("jump" in p for p in r.problems)


def test_short_take_is_rejected(src, tmp_path):
    r = sc.score(src, scene(tmp_path / "t.mp4", view=1, seconds=3.0))
    assert any("short" in p for p in r.problems)


def test_identity_uses_the_worst_visible_face():
    a, b, c = np.eye(3)
    assert sc.identity([[a, b]], [[a, b]]) == pytest.approx(1.0)
    assert sc.identity([[a, b]], [[a, c]]) == pytest.approx(0.0)
    assert sc.identity([[a]], [[]]) is None


def test_cuts_stay_inside_the_window():
    e = np.random.default_rng(0).random(int(33 * 12))
    c = cut_points(e, 12, 33.0)
    gaps = np.diff(c)
    assert c[0] == 0 and c[-1] == 33.0
    assert gaps.min() >= 3.0 and gaps.max() <= 6.1


def test_short_clip_is_one_slice(src):
    p = make_plan(src, ["high", "low"], per_slice=2)
    assert len(p) == 1 and p[0].angles == ["high", "low"]


def test_crossview_words_are_in_the_trained_vocabulary():
    az = {
        "same angle",
        "slightly to the left",
        "slightly to the right",
        "to the left",
        "to the right",
        "far to the left",
        "far to the right",
    }
    for a in ANGLES:
        parts = crossview_prompt(a).removeprefix("crossview. new camera angle: ").rstrip(".").split(", ")
        assert parts[0] in az and parts[1] in {"lower", "same height", "higher"}
        assert parts[2] in {"closer", "same distance", "further"}


def test_edit_covers_the_timeline_without_gaps():
    sl = [{"index": 0, "start": 0.0, "length": 5.0}, {"index": 1, "start": 5.0, "length": 4.0}]
    e = edit_list("src.mp4", sl, {0: [Good("high", "a.mp4"), Good("low", "b.mp4", None)]})
    assert e[0].camera == "source" and e[-1].camera == "source"
    t = 0.0
    for s in e:
        assert s.start == pytest.approx(t)
        t += s.length
    assert t == pytest.approx(9.0)


def test_make_replaces_a_bad_take_with_the_real_camera(src, tmp_path):
    takes = tmp_path / "takes"
    takes.mkdir()
    scene(takes / "s00_high.mp4", view=1)
    scene(takes / "s00_low.mp4", view=1, shift=0.6)
    out = tmp_path / "out.mp4"
    code = main(
        [
            "make",
            str(src),
            "--takes",
            str(takes),
            "--angles",
            "high",
            "low",
            "--per-slice",
            "2",
            "--work",
            str(tmp_path / "w"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    rep = json.loads((tmp_path / "w" / "report.json").read_text())
    assert [t["verdict"] for t in rep["takes"]] == ["check", "reject"]
    assert {s["camera"] for s in rep["edit"]} == {"source", "high"}
    a, b = probe(src), probe(out)
    assert b["audio"] and b["duration"] == pytest.approx(a["duration"], abs=0.06)
    assert len(frames(out, 24)) == pytest.approx(len(frames(src, 24)), abs=1)


def test_sound_is_copied_bit_for_bit(src, tmp_path):
    out = render(src, edit_list(str(src), [{"index": 0, "start": 0, "length": 5.0}], {}), tmp_path / "o.mp4")

    def md5(f):
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(f), "-map", "0:a", "-c", "copy", "-f", "md5", "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    assert md5(out) == md5(src)


def test_cut_length(src, tmp_path):
    assert probe(cut(src, 1.0, 2.0, tmp_path / "c.mp4"))["duration"] == pytest.approx(2.0, abs=0.05)


def test_a_two_camera_take_is_found_and_checked_shot_by_shot(src, tmp_path):
    """The model cut at 2.7 instead of 2.5. Both halves are new views in time, so both pass on their own."""
    t = scene(tmp_path / "t.mp4", view=1, cut_at=2.7)
    c = sc.find_cuts(t, [2.5])
    assert c[0] == pytest.approx(2.7, abs=0.06)
    for w in ((0.0, c[0]), (c[0], 5.0)):
        r = sc.score(src, t, window=w)
        assert r.verdict != "reject", r.problems


def test_no_cut_means_the_asked_time_is_kept(src):
    assert sc.find_cuts(src, [2.5]) == [2.5]


def test_a_failed_half_goes_back_to_the_real_camera():
    sl = [{"index": 0, "start": 10.0, "length": 5.0}]
    e = edit_list("src.mp4", sl, {0: [Good("high", "t.mp4", (2.7, 5.0))]}, open_on_source=0)
    assert [(x.camera, round(x.start, 2), round(x.offset, 2)) for x in e] == [("source", 10.0, 10.0), ("high", 12.7, 2.7)]


def test_prompt_lists_every_camera_with_its_time():
    p = prompt(["front", "high"], 5.0, "the man in the pink hoodie")
    assert "0.0-2.5s" in p and "2.5-5.0s" in p and p.count("Hard cut.") == 1 and "pink hoodie" in p
    assert windows(5.0, 2)[1] == (2.5, 5.0)
    q = prompt(["front", "high"], 5.0, anchor=1.0)
    assert "0.0-1.0s: the same camera as video 1." in q and "1.0-3.0s" in q and q.count("Hard cut.") == 2


def test_unrelated_movement_is_called_unclear_not_in_sync():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(100):
        c, _, level = sc.sync(np.exp(rng.normal(0, 0.4, 30)), np.exp(rng.normal(0, 0.4, 30)), 12)
        hits += c >= level
    assert hits <= 12  # built to be wrong about 5 times in 100


def test_the_same_movement_beats_chance():
    x = np.exp(np.random.default_rng(6).normal(0, 0.4, 30))
    c, lag, level = sc.sync(x, x * 2.5, 12)
    assert c > level and lag == 0


def test_a_second_run_reuses_finished_takes(src, tmp_path, monkeypatch, capsys):
    calls = []

    class Fake:
        unit, host, multi_shot, anchor = "credits", "a test", False, 0.0

        def cost(self, clip, angles, subject=""):
            return 5.0

        def generate(self, clip, angles, out, subject="", attempt=0):
            calls.append(out.name)
            return scene(out, view=1)

    monkeypatch.setattr("onecam.cli.pick_backend", lambda a: Fake())
    cmd = ["make", str(src), "--angles", "high", "--work", str(tmp_path / "w"), "--yes"]
    assert main([*cmd, "--budget", "4"]) == 0 and calls == []
    assert main(cmd) == 0 and main(cmd) == 0
    assert calls == ["s00_high_1.mp4"]
    assert "Spent 0.00 credits" in capsys.readouterr().out


def test_strict_leaves_out_shots_that_need_a_look(src, tmp_path):
    takes = tmp_path / "takes"
    takes.mkdir()
    scene(takes / "s00_high.mp4", view=1)  # no face in the drawing, so the verdict is "check"
    cmd = ["make", str(src), "--takes", str(takes), "--angles", "high", "--work", str(tmp_path / "w")]
    cams = []
    for extra in ([], ["--strict"]):
        assert main([*cmd, *extra]) == 0
        cams.append({x["camera"] for x in json.loads((tmp_path / "w" / "report.json").read_text())["edit"]})
    assert cams == [{"source", "high"}, {"source"}]


@pytest.mark.parametrize("url", ["file:///etc/hosts", "http://example.com/a.mp4"])
def test_downloads_are_https_only(url):
    with pytest.raises(RuntimeError, match="not https"):
        fetch(url)


def test_a_playlist_cannot_reach_the_web(tmp_path):
    p = tmp_path / "trap.mp4"
    p.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nhttp://127.0.0.1:9/x.ts\n#EXT-X-ENDLIST\n")
    with pytest.raises(RuntimeError):
        probe(p)


def fake_space(monkeypatch, answers):
    """Stands in for the gradio client. Each answer is a video to return or an error to raise."""
    import sys
    import types

    asked = []

    class Client:
        def __init__(self, space, token=None, verbose=True):
            self.space = space

        def predict(self, *a, api_name):
            asked.append((api_name, *a[1:]))
            x = answers.pop(0)
            if isinstance(x, Exception):
                raise x
            return {"video": str(x)}

    monkeypatch.setitem(sys.modules, "gradio_client", types.SimpleNamespace(Client=Client, handle_file=lambda p: p))
    return asked


def test_free_backend_asks_for_the_right_camera(src, tmp_path, monkeypatch):
    asked = fake_space(monkeypatch, [scene(tmp_path / "made.mp4", view=1)])
    out = tmp_path / "o.mp4"
    assert main(["make", str(src), "--angles", "high", "--work", str(tmp_path / "w"), "--out", str(out)]) == 0
    assert asked == [("/new_angle", "high", 5.0, 1)]
    rep = json.loads((tmp_path / "w" / "report.json").read_text())
    assert rep["spent"] == 0 and {x["camera"] for x in rep["edit"]} == {"source", "high"}


def test_a_used_up_day_still_gives_a_video_and_goes_on_later(src, tmp_path, monkeypatch, capsys):
    made = scene(tmp_path / "made.mp4", view=1)
    asked = fake_space(monkeypatch, [made, RuntimeError("You have exceeded your free GPU quota")])
    cmd = ["make", str(src), "--angles", "high", "left", "low", "--per-slice", "3", "--work", str(tmp_path / "w")]
    assert main(cmd) == 0
    text = capsys.readouterr().out
    assert len(asked) == 2 and "tomorrow" in text and "1 of 3 shots" in text
    fake_space(monkeypatch, [made, made])
    assert main(cmd) == 0
    assert "3 of 3 shots" in capsys.readouterr().out


def test_the_free_app_knows_the_same_cameras():
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).parent.parent / "space" / "app.py").read_text())
    cams = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "CAMERAS")
    assert cams == {k: v[1] for k, v in ANGLES.items()}
