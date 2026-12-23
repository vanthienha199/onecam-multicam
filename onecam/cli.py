"""onecam make | plan | score"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .assemble import Good, edit_list, render
from .backends import Fal, Folder, Free, Higgsfield, LimitReached
from .media import cut
from .plan import ANGLES, DEFAULT_ANGLES, make_plan, windows
from .score import Limits, find_cuts, score


def show(name, s) -> None:
    face = "no face" if s.identity is None else f"{s.identity:.2f}"
    beat = "unclear" if s.sync is None or s.sync < s.chance else f"{s.sync:.2f} at {s.lag:+.2f}s"
    print(f"    {name:<8} face {face}   sync {beat}   angle {s.angle:.2f}   jump {s.jump:.1f}x   {s.verdict.upper()}")
    for p in s.problems + s.notes:
        print(f"      - {p}")


def pick_backend(a):
    if a.takes:
        return Folder(a.takes)
    if a.backend == "free":
        return Free(a.space)
    if a.backend == "higgsfield":
        return Higgsfield(a.model or "seedance_2_5", a.option)
    return Fal()


def cmd_make(a) -> int:
    work = Path(a.work or Path(a.video).with_suffix("").name + "_onecam")
    work.mkdir(parents=True, exist_ok=True)
    slices = [s.to_dict() for s in make_plan(a.video, a.angles, a.per_slice)]
    back = pick_backend(a)
    clips = {s["index"]: cut(a.video, s["start"], s["length"], work / f"s{s['index']:02d}.mp4", 720) for s in slices}
    # A multi-shot model draws all cameras of a slice in one request. Others need one request per camera.
    jobs = [(s, g) for s in slices for g in ([s["angles"]] if back.multi_shot else [[x] for x in s["angles"]])]
    prices = [back.cost(clips[s["index"]], g, a.subject) for s, g in jobs]
    total = sum(len(g) for _, g in jobs)
    print(f"{len(slices)} slices, {total} shots, {sum(prices):.2f} {back.unit} if every shot passes the first time.")
    if not a.takes:
        local = back.host == "your own computer"
        print("Your clips stay on your computer." if local else f"Your clips will be uploaded to {back.host}.")
    if a.budget is not None:
        print(f"Budget {a.budget:.2f} {back.unit}. Nothing starts that would go over it.")
    if sum(prices) and not a.yes and input("Start? [y/N] ").strip().lower() != "y":
        return 1

    spent, report = 0.0, []
    good: dict[int, list[Good]] = {}
    closed = False
    for (s, group), price in zip(jobs, prices):
        clip, missing = clips[s["index"]], set(group)
        for attempt in range(a.retries + 1):
            out = work / f"{clip.stem}_{'-'.join(group)}_{attempt + 1}.mp4"
            done = out.exists() and not a.takes
            if not done and a.budget is not None and spent + price > a.budget + 1e-9:
                print(f"  {clip.stem}: stopped, budget reached")
                break
            print(f"  {clip.stem} {' + '.join(group)}, try {attempt + 1}{', already made, not paid again' if done else ''}")
            if not done:
                if closed:
                    print("    skipped, no free time left today")
                    break
                try:
                    back.generate(clip, group, out, a.subject, attempt)
                except LimitReached as e:
                    print(f"    stopped, {e}.")
                    closed = True
                    break
                except FileNotFoundError as e:
                    print(f"    {e}")
                    break
                spent += price
            asked = [w[0] for w in windows(s["length"], len(group), back.anchor) if w[0] > 0]
            edges = [*find_cuts(out, asked), s["length"]] if back.anchor else [0.0, *find_cuts(out, asked), s["length"]]
            for name, w in zip(group, zip(edges, edges[1:])):
                part = w if asked else None
                r = score(clip, out, Limits(), window=part)
                show(name, r)
                report.append({"slice": s["index"], "angle": name, "try": attempt + 1, "window": list(w), **r.to_dict()})
                if (r.verdict == "pass" or r.verdict == "check" and not a.strict) and name in missing:
                    missing.discard(name)
                    good.setdefault(s["index"], []).append(Good(name, str(out), part))
            if not missing:
                break

    shots = edit_list(str(a.video), slices, good, a.open_on_source)
    out = render(a.video, shots, a.out or work / "multicam.mp4")
    (work / "report.json").write_text(
        json.dumps(
            {
                "source": str(a.video),
                "spent": round(spent, 4),
                "unit": back.unit,
                "slices": slices,
                "takes": report,
                "edit": [x.to_dict() for x in shots],
            },
            indent=2,
        )
    )
    kept = sum(len(v) for v in good.values())
    print(f"\n{kept} of {total} shots are in the edit. Spent {spent:.2f} {back.unit}.\n{out}\n{work / 'report.json'}")
    return 0


def cmd_plan(a) -> int:
    for s in make_plan(a.video, a.angles, a.per_slice):
        print(f"s{s.index:02d}  {s.start:7.2f}s  +{s.length:.2f}s  {', '.join(s.angles)}")
    return 0


def cmd_score(a) -> int:
    r = score(a.source, a.take, Limits(), window=tuple(a.window) if a.window else None)
    if a.json:
        print(json.dumps(r.to_dict(), indent=2))
    else:
        show("take", r)
    return {"pass": 0, "check": 3, "reject": 2}[r.verdict]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="onecam", description="One fixed camera in, a checked multicam edit out.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def planning(q):
        q.add_argument("video")
        q.add_argument(
            "--angles",
            nargs="+",
            default=DEFAULT_ANGLES,
            choices=list(ANGLES),
            metavar="ANGLE",
            help="any of: " + ", ".join(ANGLES),
        )
        q.add_argument("--per-slice", type=int, default=1, help="new cameras for each 4 to 6 second slice")

    m = sub.add_parser("make", help="plan, generate, check and cut the whole video")
    planning(m)
    m.add_argument("--backend", choices=["free", "fal", "higgsfield"], default="free")
    m.add_argument("--space", help="another Space, or http://127.0.0.1:7860 for your own computer")
    m.add_argument("--model", help="higgsfield model, default seedance_2_5")
    m.add_argument(
        "--option",
        action="append",
        metavar="NAME=VALUE",
        help="higgsfield model setting such as resolution=720p, can be repeated",
    )
    m.add_argument("--takes", help="use finished takes from this folder and generate nothing")
    m.add_argument("--subject", default="", help="who and what must stay the same, in plain words")
    m.add_argument("--retries", type=int, default=1, help="extra tries for a rejected shot")
    m.add_argument("--strict", action="store_true", help="leave out shots marked CHECK instead of using them")
    m.add_argument("--budget", type=float, help="stop before spending more than this")
    m.add_argument("--open-on-source", type=float, default=1.5, help="seconds of the real camera at the start")
    m.add_argument("--work", help="folder for slices, takes and the report")
    m.add_argument("--out", help="final video")
    m.add_argument("--yes", action="store_true", help="skip the cost question")
    m.set_defaults(fn=cmd_make)

    q = sub.add_parser("plan", help="show the slices and cameras, free")
    planning(q)
    q.set_defaults(fn=cmd_plan)

    c = sub.add_parser("score", help="check one take from any tool, free")
    c.add_argument("source")
    c.add_argument("take")
    c.add_argument("--window", nargs=2, type=float, metavar=("FROM", "TO"), help="check only these seconds")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_score)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (RuntimeError, ValueError) as e:
        print(f"onecam: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
