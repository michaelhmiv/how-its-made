"""How It's Made: PENCILS — collage edition.
ONE factory cross-section (stage.py), a keyframed camera travelling down the line,
paper cut-outs, marker ink, yellow paint and ransom letters landing on the spoken words.
Adapted from the map-story-collage engine (mapscene.py): the map is now a factory."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import math
import numpy as np, cv2
from lib import *
import base
import stage as ST

cue, STARTS, DUR = base.cue, base.STARTS, base.DUR
SFX = []


def sfx(name, at, vol=1.0): SFX.append((name, int(at), vol))


MIPS = None
PAPER = SPECKS = None
P = base.P
piece_from = base.piece_from

MIX, DIE, KILN, OIL, SLAT, SAW, PAINT, FERR = ST.MIX, ST.DIE, ST.KILN, ST.OIL, ST.SLAT, ST.SAW, ST.PAINT, ST.FERR
WIDE = (850, 3950)


def C(p, z): return (p[0], p[1], z)


KEYS = [
    (0, C(MIX, 1.05)),
    (STARTS[1] - 24, C(MIX, 1.05)), (STARTS[1] + 16, C(MIX, 1.12)),
    (STARTS[2] - 24, C(MIX, 1.12)), (STARTS[2] + 16, C(DIE, 1.0)),
    (STARTS[3] - 24, C(DIE, 1.0)), (STARTS[3] + 16, C(KILN, 1.12)),
    (STARTS[4] - 24, C(KILN, 1.12)), (STARTS[4] + 16, C(OIL, 1.05)),
    (STARTS[5] - 24, C(OIL, 1.05)), (STARTS[5] + 16, C(SLAT, 1.08)),
    (STARTS[6] - 24, C(SLAT, 1.08)), (STARTS[6] + 18, C(SLAT, 1.16)),
    (STARTS[7] - 24, C(SLAT, 1.16)),
    (STARTS[8] - 24, C(SLAT, 1.16)), (STARTS[8] + 16, C(SAW, 1.05)),
    (STARTS[9] - 24, C(SAW, 1.05)), (STARTS[9] + 16, C(PAINT, 1.05)),
    (STARTS[10] - 24, C(PAINT, 1.05)), (STARTS[10] + 16, C(FERR, 1.08)),
    (STARTS[11] - 10, C(FERR, 1.08)), (STARTS[11] + 70, C(WIDE, 0.24)),
    (DUR, C(WIDE, 0.245)),
]


def cam(f):
    for (f0, a), (f1, b) in zip(KEYS, KEYS[1:]):
        if f0 <= f <= f1:
            t = ease((f - f0) / max(1, f1 - f0))
            z = math.exp(math.log(a[2]) + (math.log(b[2]) - math.log(a[2])) * t)
            return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z)
    return KEYS[-1][1]


def S(x, y, c):
    return ((x - c[0]) * c[2] + W / 2, (y - c[1]) * c[2] + H / 2)


def draw_stage(cv, c):
    cx, cy, z = c
    L = int(min(3, max(0, math.floor(math.log2(1 / z) + 0.15))))
    sL = 0.5 ** L; Az = z / sL
    Mx = np.float32([[Az, 0, W / 2 - cx * z], [0, Az, H / 2 - cy * z]])
    g = cv2.warpAffine(MIPS[L], Mx, (W, H), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32) / 255
    cv[:] = BOARD[None, None] * g[..., None] + INK[None, None] * (1 - g[..., None])


# ------------------------------------------------------------------ elements
def E(kind, at, **k):
    k.update(kind=kind, at=int(at)); return k


def anchor(el, c):
    if el.get("screen"): return el["x"], el["y"]
    return S(el["x"], el["y"], c)


def bez_point(pts, t):
    sp = spline(pts, 30); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(sp, axis=0).T))])
    s = t * L[-1]; i = int(np.clip(np.searchsorted(L, s), 1, len(sp) - 1))
    k = (s - L[i - 1]) / max(1e-6, L[i] - L[i - 1]); p = sp[i - 1] + (sp[i] - sp[i - 1]) * k
    d = sp[i] - sp[i - 1]; return p, math.degrees(math.atan2(-d[1], d[0]))


def draw_el(el, cv, f, c):
    at = el["at"]
    if f < at or f >= el.get("until", 10 ** 9): return
    t = f - at; key = el["id"]
    bx, by, br = boil(key, f, el.get("boil", 1.3))
    k = el["kind"]
    if k in ("piece", "sheet", "fig", "clip", "block"):
        x, y = anchor(el, c)
        if x < -600 or x > W + 600 or y < -600 or y > H + 600: return
        if k == "piece": img = P[el["name"]]["img"]
        elif k == "sheet": img = base.plain_sheet(el["w"], el["h"], el.get("seed", 3), el.get("color", "beige"))
        elif k == "clip": img = base.clipping(el["head"], el["dek"], el["body"], el.get("w", 400), el.get("seed", 4))
        elif k == "block": img = base.block(el["w"], el["h"], el.get("seed", 1), el.get("shape", "rect"))
        else: img = base.fig_tag(el["text"], el.get("size", 24))
        sc = (slap(t) if el.get("slap", True) else 1.0) * el.get("scale", 1.0)
        place(cv, img, x + bx, y + by, el.get("ang", 0) + br, sc)
    elif k == "mover":
        pts = [S(px, py, c) for px, py in el["path"]]
        p = ease((f - at) / (el["end"] - at)); pos, ang = bez_point(pts, min(1, p))
        img = P[el["name"]]["img"]
        place(cv, img, pos[0] + bx, pos[1] + by, el.get("ang", 0) + math.sin(t / 3) * 3, slap(t))
    elif k == "title":
        x, y = anchor(el, c); n = int(t * el.get("cps", 1.0)) + 1
        draw_text(cv, el["text"], x, y, el.get("font", "serif"), el["size"], n=n, spacing=el.get("sp", 0), anchor=el.get("anchor", "lt"))
    elif k == "note":
        x, y = anchor(el, c); lines = el["text"].split("\n"); n = int(t * 1.3) + 1
        for i, l in enumerate(lines):
            draw_text(cv, l, x + bx * .5, y + i * el["size"] * 1.05 + by * .5, "marker", el["size"], n=n, ang=el.get("ang", 0))
            n -= len(l)
            if n <= 0: break
    elif k == "ink":
        dur = el.get("dur", 12); frac = min(1.0, (t + 1) / dur)
        if "circle" in el:
            cx, cy = el["circle"]; rx, ry = el["r"]
            st = [ellipse_pts(cx, cy, rx, ry, seed=el.get("seed", 1))]
        elif "cross" in el:
            cx, cy = el["cross"]; r = el.get("r", 22)
            st = [np.array([(cx - r, cy - r), (cx + r, cy + r)]), np.array([(cx + r, cy - r), (cx - r, cy + r)])]
        else:
            st = [spline(el["pts"], 20)]
        st = [[S(px, py, c) for px, py in s] for s in st]
        if el.get("arrow"): st = arrow_strokes(np.array(st[0]), el.get("head", 26))
        ink(cv, st, frac, f, weight=el.get("w", 5), key=key, color=el.get("color", INK), kind=el.get("style", "marker"), dashed=el.get("dashed", False))
    elif k == "ransom":
        x, y = anchor(el, c)
        ransom(cv, el["text"], x, y, el["size"], f, at, seed=el.get("seed", 3), every=el.get("every", 3))
    elif k == "func":
        el["fn"](cv, f, t, c)


def card(b, lines, until, fig=None, note=None):
    """Title card, top-left of the SCREEN: a beige sheet with typed serif lines."""
    s = STARTS[b]
    h = 84 + len(lines) * 66 + (92 if note else 0)
    els = [E("sheet", s, x=306, y=36 + h / 2, w=560, h=h, seed=80 + b, ang=-1.2, until=until, screen=True),
           E("fig", s + 2, x=104, y=62, text=fig or f"FIG. {b + 1:02d}", until=until, screen=True)]
    for i, (text, at) in enumerate(lines):
        els.append(E("title", at, x=62, y=88 + i * 66, text=text, size=54, until=until, screen=True))
    if note:
        els.append(E("note", note[1], x=74, y=92 + len(lines) * 66, text=note[0], size=58, ang=-3, until=until, screen=True))
    return els


# ------------------------------------------------------------------ animated rigs
OIL_AT = GLIDE_AT = None


def paddle_fn(cv, f, t, c):
    x, y = S(680, 620, c)
    place(cv, P["paddle"]["img"], x, y, 6 * math.sin(f / 9.0), 0.85)


def oil_fn(cv, f, t, c):
    if f < OIL_AT + 18: dy = -40.0
    elif f < OIL_AT + 44: dy = -40.0 + 75.0 * ease((f - (OIL_AT + 18)) / 26)
    elif f < GLIDE_AT: dy = 35.0
    elif f < GLIDE_AT + 26: dy = 35.0 - 75.0 * ease((f - GLIDE_AT) / 26)
    else: dy = -40.0
    x, y = S(680, 3380 + dy, c)
    place(cv, P["oil_cores"]["img"], x, y, 1.5 * math.sin(f / 11.0), 0.92)


def saw_fn(cv, f, t, c):
    x = 650 + 200 * math.sin((f - STARTS[8]) / 24.0)
    sx, sy = S(x, 5300, c)
    place(cv, P["saw"]["img"], sx, sy, (f * 4) % 360, 0.92)


def build():
    global MIPS, OIL_AT, GLIDE_AT
    base.build_pieces()
    import figures as fg
    P["powder"] = piece_from(fg.powder_pile(), 1.0, seed=31)
    P["clay"] = piece_from(fg.clay_pile(), 1.0, seed=32)
    P["mixer"] = piece_from(fg.mixer(), 0.95, seed=33)
    P["paddle"] = piece_from(fg.paddle(), 1.0, seed=34)
    P["jug"] = piece_from(fg.water_jug(), 1.0, seed=35)
    P["die"] = piece_from(fg.die_strands(), 0.95, seed=36)
    P["cutter"] = piece_from(fg.cutter(), 1.0, seed=37)
    P["cut_tray"] = piece_from(fg.cut_strands(), 0.95, seed=38)
    P["kiln_rack"] = piece_from(fg.kiln_strands(), 0.85, seed=39)
    P["oil_cores"] = piece_from(fg.oil_cores(), 1.0, seed=40)
    P["core"] = piece_from(fg.core_rod(), 0.92, seed=41)
    P["slat"] = piece_from(fg.grooved_slat(), 0.98, seed=42)
    P["slat_top"] = piece_from(fg.plain_slat(), 0.98, seed=43)
    P["sandwich"] = piece_from(fg.sandwich(), 0.98, seed=44)
    P["saw"] = piece_from(fg.saw_blade(), 1.0, seed=45)
    P["hex"] = piece_from(fg.hex_pencil(), 0.92, seed=46)
    P["yellow"] = piece_from(fg.hex_pencil(), 0.92, seed=47, tint=YEL)
    P["tip"] = piece_from(fg.tip_cone(), 1.0, seed=48)
    P["trough"] = piece_from(fg.paint_trough(), 0.95, seed=49)
    P["ferrule"] = piece_from(fg.ferrule(), 0.8, seed=50)
    P["eraser"] = piece_from(fg.eraser(), 0.8, seed=51)
    P["gluepot"] = piece_from(fg.glue_pot(), 0.8, seed=52)
    P["log"] = piece_from(fg.stick_log(), 0.85, seed=53)
    MIPS = ST.build()
    OIL_AT = cue(4, "oil", -6)
    GLIDE_AT = cue(4, "glide", -2)
    SAND = cue(7, "sandwich", -4)

    els = []
    U = STARTS[11] - 10   # dressing pieces retire as the camera pulls out for the wide shot
    # ---- beat 0 · black powder: graphite (still called lead)
    els += card(0, [("How it's made:", STARTS[0] + 6), ("PENCILS.", STARTS[0] + 40)], STARTS[1], fig="FIG. 01")
    els += [
        E("piece", STARTS[0] + 4, name="powder", x=470, y=760, scale=1.05, until=STARTS[1]),
        E("piece", STARTS[0] + 4, name="worker", x=960, y=810, ang=-2, boil=1.0, scale=0.9, until=STARTS[1]),
        E("fig", cue(0, "graphite", -2), x=470, y=558, text="GRAPHITE", size=24, until=STARTS[1]),
        E("ink", cue(0, "powder", 0), circle=(470, 775), r=(205, 105), seed=3, w=6, dur=12, until=STARTS[1]),
        E("ink", cue(0, "graphite", 4), pts=[(470, 655), (470, 600)], arrow=True, head=24, w=5, dur=10, until=STARTS[1]),
        E("note", cue(0, "calls", 0), x=270, y=1080, text='still called "lead".', size=56, ang=-3, until=STARTS[1]),
    ]
    # ---- beat 1 · the mixer: clay vs graphite ratio
    els += card(1, [("Step 1 · the paste", STARTS[1] + 6), ("mix it up.", cue(1, "mix", -4))], STARTS[2], fig="STEP 1")
    els += [
        E("piece", STARTS[1] + 2, name="mixer", x=680, y=660, until=STARTS[2]),
        E("func", STARTS[1] + 2, fn=paddle_fn, until=STARTS[2], silent=True),
        E("piece", cue(1, "water", -4), name="jug", x=280, y=760, scale=0.62, until=STARTS[2]),
        E("piece", cue(1, "clay", -2, nth=0), name="clay", x=450, y=795, scale=0.68, until=STARTS[2]),
        E("piece", cue(1, "clay", -2, nth=0), name="powder", x=985, y=795, scale=0.68, until=STARTS[2]),
        E("ink", cue(1, "clay", 0, nth=0), circle=(450, 800), r=(135, 80), seed=4, w=5, dur=12, until=STARTS[2]),
        E("ink", cue(1, "decides", 0), circle=(985, 800), r=(135, 80), seed=5, w=5, dur=12, until=STARTS[2]),
        E("note", cue(1, "hard", -8), x=290, y=1130, text="more clay, harder", size=52, ang=-3, until=STARTS[2]),
        E("note", cue(1, "decides", -4), x=640, y=1205, text="more graphite, softer", size=48, ang=-3, until=STARTS[2]),
    ]
    # ---- beat 2 · the die: spaghetti strands, cut to length
    els += card(2, [("Step 2 · the die", STARTS[2] + 6), ("spaghetti strands.", cue(2, "spaghetti", -4))], STARTS[3], fig="STEP 2")
    els += [
        E("piece", cue(2, "squeezes", -4), name="die", x=660, y=1790, scale=0.95, until=STARTS[3]),
        E("mover", cue(2, "cut", -16), end=cue(2, "cut", 14), name="cutter", path=[(660, 1650), (660, 1880)], until=STARTS[3]),
        E("piece", cue(2, "cut", 10), name="cut_tray", x=660, y=1965, scale=0.85, until=STARTS[3]),
        E("ink", cue(2, "strands", 0), pts=[(420, 2035), (520, 2015), (620, 2035), (720, 2015), (820, 2035), (920, 2015)], w=5, dur=14, until=STARTS[3]),
        E("note", cue(2, "length", -6), x=700, y=2160, text="cut to length.", size=44, ang=-3, until=STARTS[3]),
    ]
    # ---- beat 3 · the kiln: 1,800 degrees
    els += card(3, [("Step 3 · the kiln", STARTS[3] + 6), ("1,800° F.", cue(3, "eighteen", -6))], STARTS[4], fig="STEP 3")
    els += [
        E("piece", cue(3, "bake", -4), name="kiln_rack", x=680, y=2800, scale=0.78, until=STARTS[4]),
        E("ink", cue(3, "bake", 0), pts=[(520, 2680), (498, 2600), (542, 2520)], w=5, dur=12, until=STARTS[4]),
        E("ink", cue(3, "kiln", 0), pts=[(680, 2680), (658, 2590), (702, 2505)], w=5, dur=12, until=STARTS[4]),
        E("ink", cue(3, "bake", 8), pts=[(835, 2680), (813, 2600), (857, 2520)], w=5, dur=12, until=STARTS[4]),
        E("ransom", cue(3, "eighteen", -2), x=790, y=320, text="1,800", size=105, screen=True, seed=6, every=3, until=STARTS[4]),
        E("note", cue(3, "degrees", -2), x=420, y=3120, text="(1,000°+ C)", size=50, ang=-3, until=STARTS[4]),
    ]
    # ---- beat 4 · hot oil soak: glide, not scratch
    els += card(4, [("Step 4 · hot oil", STARTS[4] + 6), ("soak = glide.", cue(4, "glide", -6))], STARTS[5], fig="STEP 4")
    els += [
        E("func", STARTS[4] + 2, fn=oil_fn, until=STARTS[5], silent=True),
        E("ink", cue(4, "hot", 0), pts=[(440, 3360), (418, 3280), (452, 3210)], w=5, dur=12, until=STARTS[5]),
        E("ink", cue(4, "hot", 6), pts=[(930, 3360), (952, 3280), (918, 3210)], w=5, dur=12, until=STARTS[5]),
        E("ink", cue(4, "soak", 2), circle=(680, 3430), r=(300, 55), seed=7, w=5, dur=12, until=STARTS[5]),
        E("ink", cue(4, "glide", 6), pts=[(540, 3405), (820, 3405)], w=7, color=(246, 244, 238), dur=10, until=STARTS[5]),
        E("note", cue(4, "glide", 10), x=300, y=3820, text="glide — no scratch.", size=56, ang=-3, until=STARTS[5]),
    ]
    # ---- beat 5 · incense cedar slats, ten grooves
    els += card(5, [("Step 5 · cedar slats", STARTS[5] + 6), ("ten grooves.", cue(5, "ten", -6))], STARTS[6], fig="STEP 5")
    els += [
        E("piece", cue(5, "cedar", -4), name="slat", x=650, y=4380, scale=0.98, until=STARTS[6]),
        E("fig", cue(5, "incense", -2), x=650, y=4135, text="INCENSE CEDAR", size=22, until=STARTS[6]),
        E("ink", cue(5, "grooves", -2), pts=[(300, 4605), (650, 4620), (1000, 4605)], w=6, dur=12, until=STARTS[6]),
        E("ransom", cue(5, "ten", -2), x=850, y=330, text="10", size=120, screen=True, seed=7, every=3, until=STARTS[6]),
    ]
    # ---- beat 6 · one core into every groove (movers)
    els += card(6, [("Step 6 · cores in", STARTS[6] + 6), ("ten in a row.", cue(6, "ten", -6))], STARTS[7], fig="STEP 6")
    els.append(E("piece", STARTS[6] + 2, name="slat", x=650, y=4380, scale=0.98, until=SAND))
    for i in range(10):
        gy = 4380 + round((66 + i * 27 - 193) * 0.98)
        at = cue(6, "one", 2) + i * 7
        els.append(E("mover", at, end=at + 22, name="core", path=[(650, 4105), (650, gy)], until=SAND))
    els += [E("fig", cue(6, "groove", -2), x=650, y=4685, text="10 CORES", size=22, until=STARTS[7])]
    # ---- beat 7 · glue + top slat: a sandwich, not a drilled stick
    els += card(7, [("Glue, then top slat:", STARTS[7] + 6), ("a sandwich,", cue(7, "sandwich", -6)),
                    ("not a drilled stick.", cue(7, "drilled", -6))], STARTS[8], fig="STEP 7")
    els += [
        E("piece", cue(7, "glue", -4), name="gluepot", x=1040, y=4490, scale=0.62, until=STARTS[8]),
        E("ink", cue(7, "glue", 10), pts=[(320, 4385), (500, 4355), (700, 4385), (980, 4355)], w=6, dur=14, until=SAND),
        E("mover", cue(7, "second", -4), end=SAND - 6, name="slat_top", path=[(650, 4180), (650, 4380)], until=SAND),
        E("piece", SAND, name="sandwich", x=650, y=4380, scale=0.98, until=STARTS[8]),
        E("ink", SAND + 10, pts=[(285, 4210), (285, 4550)], w=7, dur=8, until=STARTS[8]),
        E("ink", SAND + 16, pts=[(1015, 4210), (1015, 4550)], w=7, dur=8, until=STARTS[8]),
        E("piece", cue(7, "drilled", -2), name="log", x=990, y=4680, scale=0.62, until=STARTS[8]),
        E("ink", cue(7, "drilled", 6), cross=(1050, 4680), r=58, w=7, dur=8, until=STARTS[8]),
    ]
    # ---- beat 8 · saws slice the sandwich; mill hexagons
    els += card(8, [("Step 8 · saws", STARTS[8] + 6), ("slice + mill hex.", cue(8, "mill", -6))], STARTS[9], fig="STEP 8")
    els += [
        E("piece", STARTS[8] + 2, name="sandwich", x=650, y=5280, scale=0.98, until=cue(8, "apart", 0)),
        E("func", STARTS[8] + 2, fn=saw_fn, until=STARTS[9], silent=True),
        E("ink", cue(8, "slice", 0), pts=[(460, 5140), (460, 5420)], w=6, dur=8, until=STARTS[9]),
        E("ink", cue(8, "slice", 8), pts=[(650, 5140), (650, 5420)], w=6, dur=8, until=STARTS[9]),
        E("ink", cue(8, "apart", -6), pts=[(840, 5140), (840, 5420)], w=6, dur=8, until=STARTS[9]),
        E("fig", cue(8, "sixsided", -2), x=650, y=5025, text="HEXAGONAL", size=23, until=STARTS[9]),
    ]
    for i, (ang, dy) in enumerate([(-13, -46), (-4, -15), (4, 16), (13, 47)]):
        els.append(E("piece", cue(8, "apart", 4 + i * 6), name="hex", x=650, y=5305 + dy, ang=ang, scale=0.85, until=STARTS[9]))
    # ---- beat 9 · paint: classic yellow, 6-7 coats
    els += card(9, [("Step 9 · paint", STARTS[9] + 6), ("6-7 coats.", cue(9, "six", -6))], STARTS[10], fig="STEP 9")
    els += [
        E("piece", STARTS[9] + 4, name="trough", x=650, y=6220, scale=0.95, until=STARTS[10]),
        E("mover", cue(9, "rolls", -4), end=cue(9, "coat", 0, nth=0), name="hex", path=[(210, 6195), (610, 6195)], until=cue(9, "coat", 4, nth=0)),
        E("mover", cue(9, "coat", 4, nth=0), end=cue(9, "paint", 24), name="yellow", path=[(625, 6195), (1260, 6195)], until=STARTS[10]),
        E("mover", cue(9, "coat", -8, nth=1), end=cue(9, "six", 2), name="hex", path=[(210, 6195), (610, 6195)], until=cue(9, "six", 6)),
        E("mover", cue(9, "six", 6), end=STARTS[10] - 4, name="yellow", path=[(625, 6195), (1200, 6195)], until=STARTS[10]),
        E("ink", cue(9, "paint", 0), pts=[(430, 6265), (650, 6280), (870, 6265)], w=20, color=YEL, style="highlight", dur=10, until=STARTS[10]),
        E("fig", cue(9, "paint", 4), x=650, y=5930, text="CLASSIC YELLOW", size=22, until=STARTS[10]),
        E("ransom", cue(9, "six", -2), x=830, y=330, text="6-7", size=105, screen=True, seed=8, every=3, until=STARTS[10]),
    ]
    # ---- beat 10 · ferrule crimps on, eraser plugs in
    els += card(10, [("Step 10 · ferrule", STARTS[10] + 6), ("+ eraser.", cue(10, "eraser", -6))], STARTS[11], fig="STEP 10")
    els += [
        E("piece", STARTS[10] + 4, name="tip", x=335, y=7050, scale=0.95, until=U),
        E("piece", STARTS[10] + 4, name="yellow", x=650, y=7050, scale=0.95, until=U),
        E("mover", cue(10, "plugs", -6), end=cue(10, "into", 10), name="eraser", path=[(1240, 6880), (1078, 7050)], until=U),
        E("mover", cue(10, "crimps", -6), end=cue(10, "onto", 12), name="ferrule", path=[(1160, 6780), (968, 7050)], until=U),
        E("fig", cue(10, "ferrule", -2), x=830, y=6865, text="FERRULE", size=24, until=STARTS[11]),
        E("ink", cue(10, "crimps", 16), pts=[(928, 6995), (928, 7105)], w=6, dur=6, until=STARTS[11]),
        E("ink", cue(10, "crimps", 22), pts=[(968, 6985), (968, 7115)], w=6, dur=6, until=STARTS[11]),
        E("ink", cue(10, "crimps", 28), pts=[(1008, 6995), (1008, 7105)], w=6, dur=6, until=STARTS[11]),
        E("note", cue(10, "eraser", 10), x=340, y=7380, text="crimped tight.", size=52, ang=-3, until=STARTS[11]),
    ]
    # ---- beat 11 · the whole line
    els += card(11, [("Powder and wood", STARTS[11] + 6), ("the familiar tool.", cue(11, "familiar", -6))], STARTS[12], fig="THE LINE")
    els += [
        E("ink", STARTS[11] + 6, pts=[(205, 700), (205, 2500), (205, 4300), (205, 7000)], w=10, dur=110, until=DUR),
    ]
    # ---- beat 12 · 1858: Lipman's eraser tip, $100,000
    els += card(12, [("One more thing:", STARTS[12] + 6), ("1858.", cue(12, "fiftyeight", -6))], DUR, fig="1858")
    els += [
        E("clip", cue(12, "patented", -4), x=540, y=1250, w=430, seed=71, ang=-1.5, scale=1.3, screen=True, until=DUR,
          head="New pencil ends with an eraser!", dek="Lipman's patent, 1858",
          body="Hyman Lipman patented a pencil tipped with an eraser that plugs into a metal ferrule. "
               "He later sold the patent rights for a reported $100,000."),
        E("ransom", cue(12, "hundred", -2), x=540, y=620, text="$100,000", size=82, seed=9, every=3, screen=True, until=DUR),
        E("piece", cue(12, "eraser", 6), name="yellow", x=830, y=1740, ang=-10, scale=0.55, screen=True, until=DUR),
    ]
    els = [e for e in els if e.get("until", 10 ** 9) > e["at"]]
    for i, e in enumerate(els): e["id"] = ("f", i)
    for e in els:
        if e.get("silent"): continue
        k, at = e["kind"], e["at"]
        if k in ("piece", "clip") and e.get("slap", True): sfx("slap", at, 0.45)
        elif k in ("sheet", "fig", "block"): sfx("slap", at, 0.35)
        elif k == "title": sfx("type", at, 0.45)
        elif k == "note": sfx("marker", at, 0.55)
        elif k == "ink": sfx("scribble" if e.get("style") == "highlight" else "marker", at, 0.35 if e.get("style") == "highlight" else 0.45)
        elif k == "mover": sfx("slide", at, 0.5)
        elif k == "ransom":
            for i, ch in enumerate(e["text"]):
                if ch not in " .,":
                    sfx("slap", at + i * e.get("every", 3), 0.38)
    return els


ELS = []


def frame(f):
    global PAPER, SPECKS, ELS
    if PAPER is None:
        PAPER = make_paper(); SPECKS = [make_specks(s) for s in (1, 2, 3)]
    sf = (f // 2) * 2
    c = cam(sf)
    cv = np.empty((H, W, 3), np.float32)
    draw_stage(cv, c)
    for el in ELS: draw_el(el, cv, sf, c)
    cv *= PAPER[..., None]
    cv *= SPECKS[(f // 8) % 3][..., None] * 0.35 + 0.65
    return np.clip(cv, 0, 255).astype(np.uint8)


def setup():
    global ELS
    ELS = build()
