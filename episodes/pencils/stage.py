"""The stage: ONE factory cross-section drawn in code on a tall paper world (1700 x 8000).
Stations run top to bottom; the camera travels down the line as the process advances.
Returns grayscale mip levels like the map atlas: 255 = bare paper, darker = ink."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import math
import numpy as np, cv2
from PIL import Image, ImageDraw
from lib import font

WW, WH = 1700, 8000

# station centres (world px)
MIX = (650, 700); DIE = (660, 1600); KILN = (680, 2500); OIL = (680, 3400)
SLAT = (650, 4300); SAW = (650, 5200); PAINT = (650, 6100); FERR = (650, 7000)


def _label(d, text, x, y, size=46, sp=10, fill=225, fname="serif"):
    f = font(fname, size)
    for c in text:
        d.text((x, y), c, font=f, fill=fill); x += f.getlength(c) + sp


def build(cache=None):
    cache = cache or os.path.join(HERE, "stage_cache")
    os.makedirs(cache, exist_ok=True)
    f0 = f"{cache}/stage0.png"
    if os.path.exists(f0):
        return load(cache)
    im = Image.new("L", (WW, WH), 0); d = ImageDraw.Draw(im)
    A = lambda v: int(v)          # ink amount 0..255

    # ---- the route: dotted line down the left, station dots
    for y in range(300, 7520, 34):
        d.ellipse([158, y, 170, y + 12], fill=A(120))
    for (x, y) in [MIX, DIE, KILN, OIL, SLAT, SAW, PAINT, FERR]:
        d.ellipse([146, y - 14, 184, y + 14], fill=A(230))

    def station_label(n, title, y):
        _label(d, f"{n}", 216, y - 64, size=64, sp=4, fill=240)
        _label(d, title, 300, y - 52, size=44, sp=9, fill=225)

    def floor(y, x0=240, x1=1500):
        d.line([(x0, y), (x1, y)], fill=A(200), width=10)

    # ================= STEP 1 · mix the paste (y 430-1080)
    station_label("1", "MIX THE PASTE", 430)
    d.rectangle([300, 850, 1060, 895], fill=A(120))                       # table top
    for x in (330, 960): d.rectangle([x, 895, x + 34, 1030], fill=A(110))
    floor(1050)
    d.rectangle([1120, 730, 1260, 850], fill=A(140), outline=A(215), width=5)  # powder bin

    # ================= STEP 2 · the die (y 1330-2080)
    station_label("2", "THE DIE", 1330)
    floor(2080)
    d.polygon([(540, 1450), (800, 1450), (760, 1580), (580, 1580)], fill=A(140), outline=A(215), width=5)  # hopper
    for x in (300, 960): d.rectangle([x, 1490, x + 62, 2020], fill=A(115))
    d.rectangle([270, 1430, 1050, 1490], fill=A(125))
    d.rectangle([340, 1570, 1000, 1690], fill=A(140), outline=A(215), width=5)   # die beam
    d.rectangle([380, 2020, 980, 2070], fill=A(125))                     # tray bench
    for x in (420, 880): d.rectangle([x, 2070, x + 28, 2080], fill=A(110))

    # ================= STEP 3 · the kiln (y 2230-3050)
    station_label("3", "THE KILN", 2230)
    floor(3050)
    d.rectangle([780, 2330, 940, 2480], fill=A(120))                      # chimney
    d.rectangle([750, 2305, 970, 2335], fill=A(150))
    d.rectangle([300, 2420, 1060, 3000], fill=A(105), outline=A(215), width=6)   # furnace body
    for y in range(2500, 2980, 90):                                       # brick courses, sides
        d.line([(306, y), (416, y)], fill=A(185), width=5)
        d.line([(944, y), (1054, y)], fill=A(185), width=5)
    for y in (2500, 2580):                                                # bricks above the mouth
        d.line([(440, y), (920, y)], fill=A(185), width=5)
    d.rounded_rectangle([430, 2620, 930, 3000], 80, fill=A(28))           # kiln mouth
    d.line([(460, 2930), (900, 2930)], fill=A(160), width=8)              # grate

    # ================= STEP 4 · hot oil soak (y 3130-3750)
    station_label("4", "HOT OIL SOAK", 3130)
    floor(3750)
    for x in (380, 940): d.rectangle([x, 3580, x + 42, 3720], fill=A(110))
    d.rounded_rectangle([330, 3380, 1030, 3580], 18, fill=A(105), outline=A(215), width=6)  # trough
    d.rectangle([355, 3380, 1005, 3435], fill=A(175))                     # oil surface
    d.line([(330, 3380), (1030, 3380)], fill=A(225), width=6)

    # ================= STEPS 5-7 · cedar slats + sandwich (y 4030-4780)
    station_label("5-7", "SLAT + SANDWICH", 4030)
    floor(4780)
    d.rectangle([260, 4550, 1420, 4600], fill=A(120))                     # bench
    for x in (300, 1320): d.rectangle([x, 4600, x + 34, 4750], fill=A(110))
    for i, y in enumerate((4320, 4390, 4460)):                            # spare slat stack, right
        d.rectangle([1140 + (i % 2) * 18, y, 1440 + (i % 2) * 18, y + 52], fill=A(150), outline=A(215), width=4)

    # ================= STEP 8 · saws + hex mill (y 4930-5650)
    station_label("8", "SAW + HEX MILL", 4930)
    floor(5650)
    d.rectangle([260, 5450, 1120, 5500], fill=A(120))                     # bench
    for x in (300, 1020): d.rectangle([x, 5500, x + 34, 5620], fill=A(110))
    for x in range(330, 1100, 90):                                        # bench slats / sawdust ticks
        d.line([(x, 5462), (x + 34, 5462)], fill=A(185), width=4)

    # ================= STEP 9 · paint (y 5830-6600)
    station_label("9", "PAINT", 5830)
    floor(6600)
    d.rectangle([260, 6380, 1120, 6430], fill=A(125))                     # conveyor bench
    for x in range(310, 1100, 62):
        d.line([(x, 6386), (x, 6424)], fill=A(190), width=4)
    for x in (300, 1020): d.rectangle([x, 6430, x + 32, 6570], fill=A(110))
    d.rectangle([1180, 6260, 1300, 6380], fill=A(150), outline=A(215), width=5)  # paint can

    # ================= STEP 10 · ferrule + eraser (y 6730-7460)
    station_label("10", "FERRULE + ERASER", 6730)
    floor(7460)
    d.rectangle([260, 7260, 1120, 7310], fill=A(120))                     # bench
    for x in (300, 1020): d.rectangle([x, 7310, x + 34, 7430], fill=A(110))
    # finished-pencil bin, right of the bench
    d.polygon([(1220, 7350), (1460, 7350), (1420, 7460), (1260, 7460)], outline=A(215), width=6)
    for (x0, y0, x1, y1) in [(1280, 7360, 1245, 7210), (1340, 7360, 1345, 7200), (1400, 7360, 1435, 7220)]:
        d.line([(x0, y0), (x1, y1)], fill=A(150), width=20)

    # ================= footer
    d.line([(240, 7560), (1500, 7560)], fill=A(170), width=6)
    _label(d, "THE FINISH LINE", 620, 7620, size=42, sp=10, fill=210)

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
