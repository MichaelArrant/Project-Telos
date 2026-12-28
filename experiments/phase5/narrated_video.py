"""Narrated summary video of the whole project, from existing clips and figures. The voice is synthetic (Piper, via sherpa-onnx).

    python experiments/phase5/narrated_video.py VOICE_DIR      # folder of vits-piper-en_US-lessac-medium

Needs sherpa-onnx 1.x (tested: 1.12.40); 2.x no longer turns English text into phonemes by itself.
"""
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TMP, OUT = Path("/tmp/nv"), ROOT / "docs/phase5/videos/telos_summary_narrated.mp4"
W, H, BG = 1280, 720, "#17263a"
FD = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans"
font = lambda size, bold=False: ImageFont.truetype(f"{FD}{'-Bold' if bold else ''}.ttf", size)

# (heading, picture or clip or None, seconds to skip in a clip, text lines for a card, narration)
SCENES = [
    ("Project Telos", None, 0, ["How slow motors break a simulated walking policy,", "and how far training under the limit helps", "", "Michael Arrant. Code and experiments with Claude.", "Synthetic voice."],
     "Project Telos asks a simple question. Robots learn to walk in simulation, usually with perfect motors. What happens when the motors respond slowly, and does training with that limit help?"),
    ("Phase 1: a walking baseline", "docs/phase1/videos/four_policies_side_by_side.mp4", 0, None,
     "First, a baseline. Our own reinforcement learning code trains a simulated humanoid to walk in about one hour on one graphics card. The three final policies stay upright in ninety nine percent of test episodes."),
    ("Phase 2: slow motors", "docs/phase2/videos/ladder_ref_policy_seed3000.mp4", 0, None,
     "Then we slowed the motors. Bandwidth, in hertz, says how quickly a motor can follow its command. Down to twenty hertz these policies mostly stay up. By six hertz, they fall."),
    ("Phase 3: training under the limit", "docs/phase4/videos/locomotion_6hz_comparison.mp4", 0, None,
     "Next, we trained with random motor speeds. This is one example with every motor at six hertz. The policy trained with ideal motors falls. The one trained with random bandwidth keeps walking. Across five training runs the advantage held every time for staying upright."),
    ("Phase 4: faults never trained on", "docs/phase4/figures/p4_held_out.png", 0, None,
     "Phase four tested faults that no policy had trained on: a pure delay, and one slow joint group. On average, random training helped. But one of four training pairs went the other way each time, so by our preset rule both results are inconclusive."),
    ("Phase 5: which joints need fast motors?", "docs/phase5/videos/hips_slow_vs_hips_fast_10hz.mp4", 0, None,
     "Phase five asked which joints need fast motors. For policies trained with ideal motors the answer is clear: the hips. In this example, slow hips cause a fall, while slowing everything else does not."),
    ("Unequal motors can be worse than slow motors", "docs/phase5/videos/one_group_vs_all_slow_6hz.mp4", 0, None,
     "Here is the surprise. This policy trained with random bandwidth. With only its knees slow, it falls. With every joint slow, it walks. At six hertz four of five training runs show this. At ten hertz only three do, one short of our rule."),
    ("Linear or rotary knee? Gearing decides", "docs/phase5/videos/linear_knees_half_torque.mp4", 0, None,
     "We also compared a rotary knee with linear ones. Neither type is better in itself. At half torque, a linear knee geared for nearly straight legs does well. The same kind of actuator, geared for its best angle, often fails."),
    ("The final test", "docs/phase5/figures/p5c_final.png", 0, None,
     "One final test, on start states used only once, gave one supported hypothesis, about the hips, which came from the main sweep, and three inconclusive ones. The spread between training runs is as important as any average."),
    ("What we can and cannot say", None, 0, ["Can say: training under a motor limit helps with that limit.", "Can say: it carries over only partly to other faults.", "", "Cannot say: anything about real robots or other algorithms.", "Cannot say: that a new training run would always be robust."],
     "So, training under a motor limit helps with that limit, and carries over only partly to other faults. This is simulation, one robot, and one algorithm. All the data, including what failed, is in the repository."),
]


def frame(heading, lines=None, picture=None):
    f = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(f)
    d.text((40, 24), heading, font=font(30, True), fill="white")
    if picture:
        p = Image.open(ROOT / picture).convert("RGB")
        s = min((W - 60) / p.width, (H - 130) / p.height); p = p.resize((int(p.width * s), int(p.height * s)), Image.LANCZOS)
        d.rectangle([20, 90, W - 20, H - 30], fill="white"); f.paste(p, ((W - p.width) // 2, 90 + (H - 120 - p.height) // 2))
    for i, t in enumerate(lines or []):
        d.text((90, 240 + 46 * i), t, font=font(25), fill="#dfe6ee")
    return f


def scene(job):
    i, (heading, media, skip, lines, _) = job
    wav, png, mp4 = TMP / f"{i}.wav", TMP / f"{i}.png", TMP / f"{i}.mp4"
    with wave.open(str(wav)) as w:
        dur = w.getnframes() / w.getframerate() + 0.9
    enc = ["-t", f"{dur:.2f}", "-r", "30", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-ar", "44100", "-ac", "1", str(mp4)]
    is_clip = media and media.endswith(".mp4")
    frame(heading, lines, None if is_clip else media).save(png)
    if is_clip:
        flt = f"[1:v]scale={W - 40}:{H - 110}:force_original_aspect_ratio=decrease,tpad=stop_mode=clone:stop_duration=60[c];[0:v][c]overlay=(W-w)/2:86+({H - 100}-h)/2[v]"
        cmd = ["-loop", "1", "-i", str(png), "-ss", str(skip), "-i", str(ROOT / media), "-i", str(wav), "-filter_complex", flt + ";[2:a]apad[a]", "-map", "[v]", "-map", "[a]"]
    else:
        cmd = ["-loop", "1", "-i", str(png), "-i", str(wav), "-filter_complex", "[1:a]apad[a]", "-map", "0:v", "-map", "[a]"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *cmd, *enc], check=True)
    return dur


def main(voice):
    import sherpa_onnx as so
    TMP.mkdir(exist_ok=True); voice = Path(voice)
    tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(num_threads=4, vits=so.OfflineTtsVitsModelConfig(
        model=str(next(voice.glob("*.onnx"))), tokens=str(voice / "tokens.txt"), data_dir=str(voice / "espeak-ng-data")))))
    for i, s in enumerate(SCENES):
        a = tts.generate(s[4], sid=0, speed=0.95)
        with wave.open(str(TMP / f"{i}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(a.sample_rate); w.writeframes((np.clip(np.array(a.samples), -1, 1) * 32000).astype(np.int16).tobytes())
    with ThreadPoolExecutor(3) as ex:
        durs = list(ex.map(scene, enumerate(SCENES)))
    (TMP / "list.txt").write_text("".join(f"file '{i}.mp4'\n" for i in range(len(SCENES))))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(TMP / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(OUT)], check=True)
    t = 0.0
    fmt = lambda x: f"{int(x // 3600):02d}:{int(x // 60 % 60):02d}:{x % 60:06.3f}".replace(".", ",")
    srt = []
    for i, (s, d) in enumerate(zip(SCENES, durs)):              # one caption per sentence, timed by its share of the letters
        parts = [x.strip() + e for x, e in zip(s[4].replace("?", "?|").replace(". ", ".|").replace(": ", ": ").split("|"), [""] * 99) if x.strip()]
        n, u = sum(map(len, parts)), t
        for p in parts:
            e = u + (d - 0.9) * len(p) / n
            srt.append(f"{len(srt) + 1}\n{fmt(u)} --> {fmt(e)}\n{p}\n"); u = e
        t += d
    OUT.with_suffix(".srt").write_text("\n".join(srt))
    print(f"{t:.0f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
