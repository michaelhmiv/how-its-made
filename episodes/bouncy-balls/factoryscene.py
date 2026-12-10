"""How It's Made: Bouncy Balls — collage edition.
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

SLAB, MILL, CUT, PRESS, PANEL, FIN, DROP = ST.SLAB, ST.MILL, ST.CUT, ST.PRESS, ST.PANEL, ST.FIN, ST.DROP
WIDE = (850, 3000)


def C(p, z): return (p[0], p[1], z)


KEYS = [
    (0, C(SLAB, 1.05)),
    (STARTS[1] - 24, C(SLAB, 1.05)), (STARTS[1] + 16, C(MILL, 1.05)),
    (STARTS[2] - 24, C(MILL, 1.05)), (STARTS[2] + 16, C(CUT, 1.0)),
    (STARTS[3] - 24, C(CUT, 1.0)), (STARTS[3] + 16, C(PRESS, 1.12)),
    (STARTS[5], C(PRESS, 1.2)),
    (STARTS[6] - 24, C(PRESS, 1.2)), (STARTS[6] + 18, C(PANEL, 0.98)),
    (STARTS[8] - 26, C(PANEL, 0.98)), (STARTS[8] + 16, C(PRESS, 1.12)),
    (STARTS[9] - 24, C(PRESS, 1.12)), (STARTS[9] + 16, C(FIN, 1.0)),
    (STARTS[10] - 24, C(FIN, 1.0)), (STARTS[10] + 16, C(DROP, 1.0)),
    (STARTS[11] - 10, C(DROP, 1.0)), (STARTS[11] + 70, C(WIDE, 0.315)),
    (DUR, C(WIDE, 0.325)),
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
    els = [E("sheet", s, x=286, y=36 + h / 2, w=520, h=h, seed=80 + b, ang=-1.2, until=until, screen=True),
           E("fig", s + 2, x=92, y=62, text=fig or f"FIG. {b + 1:02d}", until=until, screen=True)]
    for i, (text, at) in enumerate(lines):
        els.append(E("title", at, x=62, y=88 + i * 66, text=text, size=54, until=until, screen=True))
    if note:
        els.append(E("note", note[1], x=74, y=92 + len(lines) * 66, text=note[0], size=58, ang=-3, until=until, screen=True))
    return els


# ------------------------------------------------------------------ animated rigs
SLAM = None; RISE = None; BOUNCE = None


def ram_fn(cv, f, t, c):
    if f < SLAM - 5: off = -170.0
    elif f < SLAM: off = -170.0 + 170.0 * ease_out((f - (SLAM - 5)) / 5)
    elif f < RISE: off = 0.0
    elif f < RISE + 14: off = -170.0 * ease((f - RISE) / 14)
    else: off = -170.0
    x, y = S(585, 3098 + off, c)
    place(cv, P["ram"]["img"], x, y, 0, 1.0)


def drum_fn(cv, f, t, c):
    x, y = S(1010, 3960, c)
    place(cv, P["drum"]["img"], x, y, (f - STARTS[9]) * 1.1, 1.0)


def bounce_fn(cv, f, t, c):
    i = f - BOUNCE[0]
    if i < 0 or i >= len(BOUNCE[1]): return
    x, y, sq = BOUNCE[1][i]
    sx, sy = S(x, y, c)
    place(cv, P["ball"]["img"], sx, sy, 0, 0.94 if sq else 1.0)


def build():
    global MIPS, SLAM, RISE, BOUNCE
    base.build_pieces()
    MIPS = ST.build()
    SLAM = cue(4, "slams", -4); RISE = STARTS[8] + 2
    # bounce trajectory: dropped at the tower, 92% restitution (a touch generous, like the toy)
    traj = []; x, y, v, sq = 630.0, 4760.0, 0.0, 0
    for i in range(420):
        v += 0.9; y += v; x += 1.1
        if y > 5225: y = 5225.0; v = -v * 0.92; sq = 3
        traj.append((x, y, sq > 0)); sq = max(0, sq - 1)
    BOUNCE = (cue(10, "drop", -2), traj)

    els = []
    U = STARTS[11] - 10   # dressing pieces retire as the camera pulls out for the wide shot
    # ---- beat 0 · the slab
    els += card(0, [("How it's made:", STARTS[0] + 6), ("BOUNCY BALLS.", STARTS[0] + 40)], STARTS[1], fig="FIG. 01")
    els += [
        E("piece", STARTS[0] + 4, name="worker", x=1055, y=725, ang=-2, boil=1.0, until=STARTS[1]),
        E("fig", cue(0, "polybutadiene", -2), x=620, y=540, text="POLYBUTADIENE", size=25, until=STARTS[1]),
        E("ink", cue(0, "slab", 0), circle=(620, 705), r=(305, 100), seed=3, w=6, dur=12, until=STARTS[1]),
        E("note", cue(0, "barely", 0), x=430, y=1090, text="barely bounces.", size=62, ang=-3, until=STARTS[1]),
    ]
    # ---- beat 1 · the mill
    els += card(1, [("Step 2 · the mill", STARTS[1] + 6), ("knead it in.", cue(1, "knead", -4))], STARTS[2], fig="STEP 2")
    els += [
        E("piece", STARTS[1] + 2, name="sheetroll", x=624, y=1420, until=U),
        E("piece", STARTS[1] + 4, name="worker", x=1085, y=1505, ang=3, boil=1.0, until=STARTS[2]),
        E("block", cue(1, "sulfur", -2), x=470, y=1300, w=92, h=92, seed=21, shape="disc", until=STARTS[2]),
        E("block", cue(1, "pigment", -2), x=800, y=1560, w=92, h=92, seed=22, shape="disc", until=STARTS[2]),
        E("note", cue(1, "knead", 6), x=1180, y=1240, text="knead, knead.", size=54, ang=-4, until=STARTS[2]),
    ]
    # ---- beat 2 · slugs
    els += card(2, [("Step 3 · the cutter", STARTS[2] + 6), ("chunky slugs.", cue(2, "chunky", -4))], STARTS[3], fig="STEP 3")
    for i, x in enumerate((800, 885, 970)):
        els.append(E("piece", cue(2, "cut", -2 + i * 5), name="slug", x=x, y=2287, ang=(-4, 3, -2)[i], until=U))
    # ---- beat 3 · into the mold
    els += card(3, [("Step 4 · the press", STARTS[3] + 6), ("into the mold.", cue(3, "mold", -4))], STARTS[4], fig="STEP 4")
    els += [
        E("mover", STARTS[3] + 4, end=cue(3, "drops", 8), name="slug", path=[(585, 2920), (585, 3195)], until=STARTS[5]),
        E("ink", cue(3, "mold", -2), circle=(585, 3200), r=(175, 115), seed=5, w=6, dur=12, until=STARTS[4]),
        E("fig", cue(3, "mold", 2), x=585, y=3560, text="STEEL MOLD", size=25, until=STARTS[4]),
        E("func", STARTS[3] + 2, fn=ram_fn, until=STARTS[9], silent=True),
    ]
    # ---- beat 4 · the press slams: 3,500 PSI
    els += card(4, [("The press slams:", STARTS[4] + 6), ("squeeze!", cue(4, "slams", -4))], STARTS[5], fig="STEP 4")
    els += [
        E("ransom", cue(4, "three", -2), x=720, y=600, text="3,500 PSI", size=76, screen=True, seed=4, every=3, until=STARTS[5]),
        E("ink", cue(4, "shut", 2), pts=[(430, 3220), (402, 3130), (452, 3060), (408, 2990), (448, 2930)], w=5, dur=16, until=STARTS[6]),
        E("ink", cue(4, "shut", 4), pts=[(742, 3220), (770, 3130), (722, 3060), (764, 2990), (726, 2930)], w=5, dur=16, until=STARTS[6]),
    ]
    # ---- beat 5 · it cooks: 330°, 15 minutes
    els += card(5, [("It cooks:", STARTS[5] + 6), ("330°, 15 min.", cue(5, "three", -4))], STARTS[6], fig="STEP 4")
    els += [
        E("ransom", cue(5, "three", -2), x=720, y=600, text="330°", size=110, screen=True, seed=6, every=3, until=STARTS[6]),
        E("ink", cue(5, "cooks", 0), pts=[(420, 3420), (585, 3434), (750, 3420)], w=26, color=YEL, style="highlight", dur=10, until=STARTS[6]),
    ]
    # ---- beat 6 · inside: sulfur ties the chains
    els += card(6, [("Inside the rubber:", STARTS[6] + 6), ("sulfur ties.", cue(6, "ties", -4))], STARTS[7], fig="ZOOM IN")
    knots1 = [(1180, 3000), (1330, 2960), (1480, 3020), (1560, 3180), (1420, 3220), (1240, 3260), (1520, 3380), (1300, 3400)]
    for i, (x, y) in enumerate(knots1):
        els.append(E("block", cue(6, "ties", -6 + i * 3), x=x, y=y, w=54, h=54, seed=40 + i, shape="disc", until=U))
    els += [E("ink", cue(6, "chains", -2), pts=[(1120, 2980), (1300, 3080), (1500, 3000)], w=5, dur=14, until=STARTS[7])]
    # ---- beat 7 · millions of knots: one giant spring
    els += card(7, [("Millions of knots:", STARTS[7] + 6), ("one giant spring.", cue(7, "spring", -4))], STARTS[8], fig="ZOOM IN")
    knots2 = [(1150, 3180), (1600, 3000), (1380, 3100), (1200, 3400), (1580, 3300), (1450, 2960), (1100, 3300), (1500, 3140)]
    for i, (x, y) in enumerate(knots2):
        els.append(E("block", cue(7, "knots", -6 + i * 3), x=x, y=y, w=54, h=54, seed=60 + i, shape="disc", until=U))
    els += [E("piece", cue(7, "spring", -4), name="spring", x=1360, y=3585, ang=-2, until=STARTS[8])]
    # ---- beat 8 · the mold pops: a Saturn ball
    els += card(8, [("The mold pops:", STARTS[8] + 6), ("a Saturn ball.", cue(8, "saturn", -4))], STARTS[9], fig="STEP 4")
    els += [
        E("piece", cue(8, "pops", -2), name="ball_ring", x=585, y=3200, until=U),
        E("ink", cue(8, "saturn", -2), circle=(585, 3200), r=(205, 135), seed=7, w=6, dur=12, until=STARTS[9]),
        E("note", cue(8, "saturn", 4), x=1000, y=3570, text="hello, Saturn.", size=58, ang=-3, until=STARTS[9]),
    ]
    # ---- beat 9 · trim + tumble
    els += card(9, [("Step 5 · finishing", STARTS[9] + 6), ("trim + tumble.", cue(9, "tumble", -4))], STARTS[10], fig="STEP 5")
    els += [
        E("piece", STARTS[9] + 4, name="ring", x=450, y=4115, ang=6, until=U),
        E("ink", cue(9, "trim", -2), cross=(450, 4115), r=95, w=7, dur=8, until=STARTS[10]),
        E("piece", cue(9, "tumble", -4), name="ball", x=620, y=4058, until=U),
        E("func", STARTS[9] + 2, fn=drum_fn, until=U, silent=True),
        E("note", cue(9, "shine", -2), x=1010, y=4490, text="shine.", size=60, ang=-3, until=STARTS[10]),
    ]
    # ---- beat 10 · the drop test
    els += card(10, [("Step 6 · drop test", STARTS[10] + 6), ("90% comes back.", cue(10, "ninety", -4))], STARTS[11], fig="STEP 6")
    els += [
        E("func", BOUNCE[0] - 2, fn=bounce_fn, until=STARTS[12], silent=True),
        E("ransom", cue(10, "ninety", -2), x=950, y=4830, text="90%", size=120, seed=8, every=3, until=STARTS[11]),
        E("note", cue(10, "again", 2, nth=1), x=1000, y=5150, text="again! again!", size=60, ang=-3, until=STARTS[11]),
    ]
    # ---- beat 11 · the whole line
    els += card(11, [("Sticky slab →", STARTS[11] + 6), ("bounciest toy.", cue(11, "bounciest", -4))], STARTS[12] + 30, fig="THE LINE")
    # ---- beat 12 · 1966
    els += card(12, [("One more thing:", STARTS[12] + 6), ("1966.", cue(12, "sixty", -4))], DUR, fig="1966")
    els += [
        E("ransom", cue(12, "super", -2), x=540, y=620, text="SUPER BOWL", size=96, seed=9, every=3, screen=True),
        E("clip", cue(12, "watched", -2), x=540, y=1420, w=430, seed=71, ang=-1.5, scale=1.25, screen=True,
          head="Hunt names game for a toy ball", dek="Kansas City, 1966",
          body="Watching his children bounce a Wham-O Super Ball, football man Lamar Hunt borrowed its name for the new "
               "championship game: the Super Bowl. The name stuck, and so did the ball."),
        E("piece", cue(12, "super", 4), name="ball", x=880, y=1760, ang=0, screen=True, scale=0.8),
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
