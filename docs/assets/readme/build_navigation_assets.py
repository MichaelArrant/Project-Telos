"""Create README thumbnails and a silent looping GIF from existing Telos media.

Run from the repository root with the existing .venv (Pillow, imageio-ffmpeg).
No simulation or training is run. Source images/video are not modified.
"""
from pathlib import Path
import subprocess
from PIL import Image, ImageOps
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/assets/readme"
OUT.mkdir(exist_ok=True, parents=True)
sources = [
    "docs/phase1/study_guide/figures/d_loop.png",
    "docs/phase1/figures/four_policies_snapshot.png",
    "docs/phase2/figures/p2_fall_filmstrip_10hz.png",
    "docs/phase3/figures/p3_final_curves.png",
    "docs/phase4/figures/p4_held_out.png",
    "docs/phase5/study_guide/figures/d_crank.png",
]
# Fit without cropping the scientific images; white canvas gives equal cards.
for idx, source in enumerate(sources):
    with Image.open(ROOT / source) as orig:
        im = orig.convert("RGBA")
        white = Image.new("RGBA", im.size, "white")
        white.alpha_composite(im)
        source_img = white.convert("RGB")
        if idx == 2:
            # Preserve all eight labeled frames in reading order; reflow the
            # extremely wide original filmstrip into two rows for the card.
            n = 8
            w, h = source_img.size
            assert w % n == 0
            tile = w // n
            reflow = Image.new("RGB", (tile * 4, h * 2), "white")
            for i in range(n):
                reflow.paste(source_img.crop((i * tile, 0, (i + 1) * tile, h)),
                             ((i % 4) * tile, (i // 4) * h))
            source_img = reflow
        thumb = ImageOps.contain(source_img, (780, 430), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (800, 450), "#ffffff")
        canvas.paste(thumb, ((800 - thumb.width) // 2, (450 - thumb.height) // 2))
        canvas.save(OUT / f"phase{idx}.jpg", quality=91, optimize=True)
        print(f"{source}: {orig.size} -> {canvas.size}")

# Relabel only the original clip's title/footer. Preserve its simulation
# frames, timeline, fall annotation, duration and original technical recording.
video = ROOT / "docs/phase4/videos/locomotion_6hz_comparison.mp4"
public_video = OUT / "locomotion_6hz_comparison.mp4"
out = OUT / "locomotion_6hz.gif"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
reader = imageio_ffmpeg.read_frames(str(video))
try:
    meta = next(reader)
    assert meta["size"] == (1280, 730), meta["size"]
finally:
    reader.close()
font = ".venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
bold = font.replace(".ttf", "-Bold.ttf")
# Use font paths relative to ROOT; no drive-letter escaping is necessary.
def label(message, x, y, size, typeface=font, color="white"):
    return (f"drawtext=fontfile='{typeface}':text='{message}':"
            f"x={x}:y={y}:fontsize={size}:fontcolor={color}")

filters = [
    "drawbox=x=0:y=0:w=1175:h=56:color=0x17263a:t=fill",
    label("Same test - all actuators at 6 Hz", 16, 7, 25, bold),
    label("One example per robot", 16, 34, 17, color="0xc9d2dc"),
    "drawbox=x=0:y=656:w=1280:h=74:color=0x17263a:t=fill",
    "drawbox=x=639:y=656:w=2:h=74:color=white:t=fill",
    label("Trained with ideal actuators", 16, 664, 23, bold),
    label("Instant response during training", 16, 698, 18, color="0xc9d2dc"),
    label("Trained with randomized bandwidth", 656, 664, 23, bold),
    label("3-200 Hz during training", 656, 698, 18, color="0xc9d2dc"),
]
subprocess.run([
    ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
    "-vf", ",".join(filters), "-c:v", "libx264", "-crf", "23",
    "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(public_video)
], cwd=ROOT, check=True)
video = public_video
subprocess.run([
    ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
    "-filter_complex",
    "[0:v]fps=8,scale=960:-1:flags=lanczos,split[a][b];"
    "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
    "-an", "-loop", "0", str(out)
], check=True)
with Image.open(out) as im:
    print(f"GIF: {im.size}, {im.n_frames} frames, {out.stat().st_size / 1024**2:.2f} MiB")
