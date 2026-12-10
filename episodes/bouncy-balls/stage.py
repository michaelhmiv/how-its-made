"""The stage: ONE factory cross-section drawn in code on a tall paper world (1700 x 6000).
Stations run top to bottom; the camera travels down the line as the process advances.
Returns grayscale mip levels like the map atlas: 255 = bare paper, darker = ink."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import math
import numpy as np, cv2
from PIL import Image, ImageDraw
from lib import font

WW, WH = 1700, 6000

# station centres (world px)
SLAB = (620, 700); MILL = (640, 1480); CUT = (700, 2280); PRESS = (585, 3100)
PANEL = (1360, 3100); FIN = (820, 4030); DROP = (630, 4950)


def _label(d, text, x, y, size=46, sp=10, fill=225, fname="serif"):
    f = font(fname, size)
    for c in text:
        d.text((x, y), c, font=f, fill=fill); x += f.getlength(c) + sp


def _hatch(d, box, step=26, fill=70):
    x0, y0, x1, y1 = box
    for x in range(int(x0 - (y1 - y0)), int(x1), step):
        d.line([(x, y1), (x + (y1 - y0), y0)], fill=fill, width=3)


def build(cache=None):
    cache = cache or os.path.join(HERE, "stage_cache")
    os.makedirs(cache, exist_ok=True)
    f0 = f"{cache}/stage0.png"
    if os.path.exists(f0):
        return load(cache)
    im = Image.new("L", (WW, WH), 0); d = ImageDraw.Draw(im)
    A = lambda v: int(v)          # ink amount 0..255

    # ---- the route: dotted line down the left, station dots
    for y in range(300, 5560, 34):
        d.ellipse([158, y, 170, y + 12], fill=A(120))
    for (x, y) in [SLAB, MILL, CUT, PRESS, FIN, DROP]:
        d.ellipse([146, y - 14, 184, y + 14], fill=A(230))

    def station_label(n, title, y):
        _label(d, f"{n}", 216, y - 64, size=64, sp=4, fill=240)
        _label(d, title, 300, y - 52, size=44, sp=9, fill=225)

    def floor(y, x0=240, x1=1500):
        d.line([(x0, y), (x1, y)], fill=A(200), width=10)

    # ================= STEP 1 · the slab table (y 380-980)
    station_label("1", "RAW RUBBER", 470)
    d.rectangle([300, 836, 1010, 878], fill=A(120))                       # table top
    for x in (330, 940): d.rectangle([x, 878, x + 34, 1010], fill=A(110))
    d.line([(300, 1010), (1044, 1010)], fill=A(160), width=6)
    for i, (y, v) in enumerate([(640, 90), (706, 105), (772, 95)]):       # slab stack
        x0 = 380 + (i % 2) * 26
        d.rounded_rectangle([x0, y, x0 + 500, y + 62], 16, fill=A(v), outline=A(215), width=5)

    # ================= STEP 2 · the roller mill (y 1180-1780)
    station_label("2", "THE MILL", 1090)
    floor(1790)
    for x in (330, 890): d.rectangle([x, 1180, x + 62, 1790], fill=A(115))
    d.rectangle([300, 1150, 1010, 1210], fill=A(125))
    for cx in (492, 756):
        d.ellipse([cx - 132, 1420 - 132, cx + 132, 1420 + 132], fill=A(70), outline=A(225), width=7)
        d.ellipse([cx - 30, 1420 - 30, cx + 30, 1420 + 30], fill=A(200))
    d.line([(492, 1300), (640, 1338), (756, 1300)], fill=A(150), width=40)   # sheet over the rollers

    # ================= STEP 3 · the cutter (y 1980-2580)
    station_label("3", "CUT INTO SLUGS", 1960)
    d.rectangle([280, 2352, 1210, 2412], fill=A(125))                    # conveyor
    for x in range(310, 1200, 62): d.line([(x, 2356), (x, 2408)], fill=A(190), width=4)
    for x in (330, 1120): d.rectangle([x, 2412, x + 30, 2560], fill=A(110))
    for x in (688, 752): d.rectangle([x, 2050, x + 26, 2352], fill=A(115))  # cutter arch
    d.rectangle([640, 2020, 800, 2076], fill=A(130))
    d.rectangle([664, 2180, 776, 2246], fill=A(205))                     # the blade
    d.polygon([(950, 2412), (1190, 2412), (1150, 2548), (990, 2548)], outline=A(215), width=6)  # bin

    # ================= STEP 4 · the press (y 2760-3460)
    station_label("4", "THE PRESS", 2560)
    floor(3460)
    for x in (300, 806): d.rectangle([x, 2680, x + 68, 3460], fill=A(115))
    d.rectangle([268, 2620, 906, 2680], fill=A(125))
    d.rectangle([268, 3290, 906, 3460], fill=A(125))                     # press bed
    d.pieslice([465, 3140, 705, 3380], 0, 180, fill=A(215))              # mold cavity (bottom half)

    # ---- the cutaway panel, right of the press
    d.rectangle([1060, 2760, 1660, 3460], fill=A(28), outline=A(230), width=8)
    _label(d, "INSIDE THE RUBBER", 1120, 2800, size=40, sp=8, fill=225)
    r = np.random.default_rng(14)
    for _ in range(15):                                                  # tangled chains
        x, y = r.uniform(1100, 1620), r.uniform(2920, 3380)
        pts = [(x, y)]
        for _ in range(5):
            x += r.uniform(-90, 90); y += r.uniform(-50, 50)
            pts.append((min(1630, max(1090, x)), min(3410, max(2900, y))))
        d.line(pts, fill=A(120), width=9, joint="curve")

    # ================= STEP 5 · finishing (y 3680-4380)
    station_label("5", "TRIM + TUMBLE", 3750)
    floor(4380)
    d.rectangle([240, 4170, 720, 4212], fill=A(120))                     # bench
    for x in (270, 660): d.rectangle([x, 4212, x + 30, 4380], fill=A(110))
    d.polygon([(880, 4380), (1010, 4140), (1140, 4380)], outline=A(200), width=10)  # drum stand
    d.line([(850, 4380), (1170, 4380)], fill=A(200), width=8)

    # ================= STEP 6 · the drop test (y 4580-5400)
    station_label("6", "THE DROP TEST", 4490)
    floor(5340, 240, 1240)
    for x in (360, 880): d.rectangle([x, 4580, x + 44, 5340], fill=A(115))
    d.rectangle([330, 4530, 950, 4580], fill=A(125))
    for y in range(4700, 5300, 118):
        d.line([(404, y), (880, y)], fill=A(90), width=7)
        d.line([(920, y), (990, y)], fill=A(200), width=6)               # height ticks

    # ================= footer
    d.line([(240, 5560), (1500, 5560)], fill=A(170), width=6)
    _label(d, "THE FINISH LINE", 620, 5620, size=42, sp=10, fill=210)

    a = np.asarray(im, np.float32) / 255
    gray = (255 - a * 230).astype(np.uint8)
    cv2.imwrite(f0, gray)
    return load(cache)


def load(cache=None):
    cache = cache or os.path.join(HERE, "stage_cache")
    g0 = cv2.imread(f"{cache}/stage0.png", cv2.IMREAD_GRAYSCALE)
    mips = [g0]
    for _ in range(3): mips.append(cv2.resize(mips[-1], (mips[-1].shape[1] // 2, mips[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
    return mips


if __name__ == "__main__":
    m = build(); print("stage", m[0].shape)
