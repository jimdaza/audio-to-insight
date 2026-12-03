"""Speed of every try-out run: make asr-summary.

Reads the .json files the try-out writes next to each result (numbers only,
no text) and prints one line per recording and engine, then a total per
engine: audio length, time taken, real-time factor (time / audio; 0.10 means
a 10-minute recording took 1 minute), speed (audio / time), device, peak
memory. Standard library only.

    python summary.py RESULTS_DIR
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def label(meta: dict) -> str:
    env = meta.get("environment", "own")
    tail = "" if env == "own" else f" [{env}]"
    if meta.get("precision") not in (None, "float32"):
        tail += f" {meta['precision']}"
    return f"{meta['engine']} {meta['model'].rsplit('/', 1)[-1]}{tail}"


def load(results: Path) -> list[tuple[str, dict]]:
    rows = []
    for path in sorted(results.glob("*.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if {"engine", "model", "audio_seconds", "wall_seconds"} <= meta.keys():
            recording = meta.get("recording") or path.name.split(".", 1)[0]
            rows.append((recording, meta))
    return rows


def lid_table(results: Path) -> bool:
    """The language-ID verdicts (make lid), if any."""
    found = []
    for path in sorted(results.glob("*.lid.json")):
        try:
            found.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    if not found:
        return False

    def said(d: dict) -> str:
        return f"{d['language']} {d['votes']} p{d['probability']:.2f}"

    print(f"{'recording':24} {'VoxLingua107':20} {'Whisper':20} verdict")
    print("-" * 76)
    for r in found:
        print(
            f"{r['recording'][:24]:24} {said(r['voxlingua107']):20} "
            f"{said(r['whisper_large_v3']):20} {r['verdict']}"
        )
    uncertain = sum(1 for r in found if r["verdict"] == "UNCERTAIN")
    print(f"\n{len(found)} recording(s), {uncertain} uncertain.")
    return True


def main(argv: list[str]) -> int:
    results = Path(argv[1] if len(argv) > 1 else ".")
    rows = load(results)
    has_lid = lid_table(results)
    if not rows:
        if not has_lid:
            print(f"No try-out results in {results}")
        return 0 if has_lid else 1
    if has_lid:
        print()
    head = (
        f"{'recording':24} {'engine / model':36} {'audio':>7} {'load':>6} "
        f"{'transcr.':>8} {'RTF':>6} {'speed':>7} {'device':7} {'peak':>6}"
    )
    print(head)
    print("-" * len(head))
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for recording, m in sorted(rows, key=lambda r: (r[0], label(r[1]))):
        audio = m["audio_seconds"]
        # Transcribing time when recorded (older results: the whole run).
        work = m.get("transcribe_seconds") or m["wall_seconds"]
        load_s = m.get("load_seconds")
        device = m.get("device", "?") + ("*" if m.get("device_fallback") else "")
        peak = m.get("peak_rss_mb")
        print(
            f"{recording[:24]:24} {label(m)[:36]:36} {audio / 60:6.1f}m "
            f"{'?' if load_s is None else f'{load_s:.0f}s':>6} {work / 60:7.1f}m "
            f"{work / audio if audio else 0:6.3f} {audio / work if work else 0:6.1f}x "
            f"{device:7} {'' if peak is None else f'{peak / 1024:.1f}G':>6}"
        )
        t = totals[label(m)]
        t[0] += audio
        t[1] += work
        t[2] += 1
    print()
    print(
        f"{'total per engine':24} {'':36} {'audio':>7} {'transcr.':>15} {'RTF':>6} {'speed':>7} {'files':>6}"
    )
    for name, (audio, work, n) in sorted(
        totals.items(), key=lambda kv: kv[1][1] / max(kv[1][0], 1)
    ):
        print(
            f"{'':24} {name[:36]:36} {audio / 60:6.1f}m {work / 60:14.1f}m "
            f"{work / audio if audio else 0:6.3f} {audio / work if work else 0:6.1f}x {int(n):6d}"
        )
    print(
        "\nload = loading the model (first run: also downloading it); transcr. =\n"
        "transcribing only, the fair speed; RTF = transcribing time / audio;\n"
        "? = an older result without the split (its time includes loading)."
    )
    print("* = the Apple GPU failed and the CPU was used.")
    print(f"\nTexts and numbers: {results.resolve()}  (open them: make asr-results)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
