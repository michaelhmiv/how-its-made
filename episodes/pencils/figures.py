"""Code-drawn factory props for the How It's Made collage. Each returns (gray, mask, points)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import math
import numpy as np, cv2
from PIL import Image, ImageDraw

S = 2   # supersample


class Pic:
    """Grayscale painter: shapes are filled with a value field (constant or gradient), drawn in order."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.g = np.ones((h * S, w * S), np.float32); self.m = np.zeros((h * S, w * S), np.float32)
        yy, xx = np.mgrid[0:h * S, 0:w * S].astype(np.float32); self.xx, self.yy = xx / S, yy / S

    def shape(self, draw_fn, value, blur=0.6, into_mask=True, opacity=1.0):
        im = Image.new("L", (self.w * S, self.h * S), 0); d = ImageDraw.Draw(im)
        draw_fn(d, S)
        m = np.asarray(im, np.float32) / 255
        if blur: m = cv2.GaussianBlur(m, (0, 0), blur * S)
        v = value(self.xx, self.yy) if callable(value) else value
        m = m * opacity
        self.g = self.g * (1 - m) + v * m
        if into_mask: self.m = np.maximum(self.m, m)
        return m

    def poly(self, pts, value, **k):
        return self.shape(lambda d, s: d.polygon([(x * s, y * s) for x, y in pts], fill=255), value, **k)

    def ell(self, cx, cy, rx, ry, value, **k):
        return self.shape(lambda d, s: d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=255), value, **k)

    def line(self, pts, width, value, **k):
        k.setdefault("into_mask", False)
        return self.shape(lambda d, s: d.line([(x * s, y * s) for x, y in pts], fill=255, width=int(width * s), joint="curve"), value, **k)

    def shade(self, mask, field, amt):
        """Darken (amt>0) inside mask by a field 0..1."""
        self.g = np.clip(self.g - amt * field * mask, 0, 1)

    def grain_strokes(self, mask, n, length, value, width=1, seed=1, ang=None):
        r = np.random.default_rng(seed); im = Image.new("L", (self.w * S, self.h * S), 0); d = ImageDraw.Draw(im)
        ys, xs = np.nonzero(mask > 0.5)
        if not len(xs): return
        for i in r.integers(0, len(xs), n):
            x, y = xs[i] / S, ys[i] / S; a = r.uniform(0, math.pi) if ang is None else ang + r.normal(0, 0.25)
            l = r.uniform(.5, 1) * length
            d.line([(x * S, y * S), ((x + math.cos(a) * l) * S, (y + math.sin(a) * l) * S)], fill=255, width=int(width * S))
        m = cv2.GaussianBlur(np.asarray(im, np.float32) / 255, (0, 0), 0.5 * S) * mask
        self.g = self.g * (1 - m) + value * m

    def done(self):
        g = cv2.resize(self.g, (self.w, self.h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(self.m, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.clip(g, 0, 1), np.clip(m, 0, 1)


def lin(x0, y0, x1, y1, v0, v1):
    """Linear gradient value field from point 0 (v0) to point 1 (v1)."""
    def f(xx, yy):
        dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0, 1)
        return v0 + (v1 - v0) * t
    return f


def rad(cx, cy, r, v0, v1):
    def f(xx, yy):
        t = np.clip(np.hypot(xx - cx, yy - cy) / r, 0, 1)
        return v0 + (v1 - v0) * t
    return f



# =============================================================== factory props
def worker():
    """A factory worker, right arm extended pointing forward. Points: hand, head."""
    w, h = 420, 600; p = Pic(w, h)
    # legs + boots
    p.poly([(150, 380), (205, 380), (200, 545), (150, 545)], 0.34)
    p.poly([(225, 380), (278, 380), (285, 545), (232, 545)], 0.34)
    p.ell(168, 562, 42, 16, 0.16); p.ell(268, 562, 42, 16, 0.16)
    # torso (overalls) + shirt
    p.poly([(140, 190), (290, 190), (300, 395), (132, 395)], lin(0, 190, 0, 395, 0.42, 0.32))
    p.poly([(140, 190), (290, 190), (286, 250), (144, 250)], 0.62)          # shirt chest
    p.poly([(168, 190), (196, 190), (196, 300), (168, 300)], 0.3)           # straps
    p.poly([(238, 190), (266, 190), (266, 300), (238, 300)], 0.3)
    # left arm down
    p.poly([(128, 205), (158, 200), (150, 330), (122, 335)], 0.6)
    p.ell(132, 348, 17, 20, 0.72)
    # right arm extended, pointing
    p.poly([(292, 205), (322, 200), (368, 268), (344, 286), (300, 245)], 0.6)
    p.ell(360, 282, 20, 15, 0.72)
    p.poly([(372, 272), (398, 266), (400, 278), (374, 284)], 0.72)          # pointing finger
    # neck + head
    p.poly([(192, 140), (240, 140), (238, 196), (194, 196)], 0.66)
    p.ell(216, 96, 58, 66, rad(196, 70, 90, 0.78, 0.62))
    p.ell(160, 100, 10, 16, 0.7); p.ell(272, 100, 10, 16, 0.7)               # ears
    # cap
    p.shape(lambda d, s: d.pieslice([(158 * s, 18 * s), (274 * s, 130 * s)], 180, 360, fill=255), 0.22)
    p.poly([(268, 62), (322, 70), (320, 84), (266, 78)], 0.22)              # brim
    # face
    p.ell(196, 98, 5, 7, 0.12); p.ell(238, 98, 5, 7, 0.12)
    p.line([(204, 138), (216, 144), (232, 136)], 4, 0.2)
    g, m = p.done()
    return g, m, {"hand": (388, 276), "head": (216, 96)}


def slab():
    """A stack of sticky raw-rubber slabs."""
    w, h = 540, 280; p = Pic(w, h)
    for i, (y, v) in enumerate([(168, 0.8), (104, 0.84), (42, 0.88)]):
        x0 = 30 + (i % 2) * 22
        p.shape(lambda d, s, y=y, x0=x0: d.rounded_rectangle([(x0 * s, y * s), ((x0 + 470) * s, (y + 62) * s)], 18 * s, fill=255),
                lin(0, y, 0, y + 62, v, v - 0.1))
    p.ell(120, 244, 16, 22, 0.8); p.ell(430, 240, 12, 18, 0.82)             # sticky drips
    g, m = p.done(); return g, m, {}


def sheetroll():
    """A thick rubber sheet wrapping over a roller."""
    w, h = 560, 340; p = Pic(w, h)
    p.ell(140, 180, 118, 118, rad(140, 180, 118, 0.55, 0.3))
    p.ell(140, 180, 34, 34, 0.25)
    p.poly([(140, 66), (468, 122), (468, 218), (140, 292)], lin(0, 66, 0, 292, 0.8, 0.66))
    p.line([(140, 66), (468, 122)], 5, 0.4); p.line([(140, 292), (468, 218)], 5, 0.4)
    g, m = p.done(); return g, m, {}


def slug():
    """One chunky rubber slug (a short cylinder)."""
    w, h = 130, 150; p = Pic(w, h)
    p.poly([(14, 34), (116, 34), (116, 128), (14, 128)], lin(0, 34, 0, 128, 0.66, 0.5))
    p.ell(65, 34, 51, 20, 0.82)
    p.ell(65, 128, 51, 14, 0.45)
    g, m = p.done(); return g, m, {}


def ram():
    """The press ram: top block, rods, platen and the dome of the top mold half. Point: dome."""
    w, h = 480, 330; p = Pic(w, h)
    p.poly([(30, 16), (450, 16), (450, 90), (30, 90)], lin(0, 16, 0, 90, 0.48, 0.36))
    p.poly([(90, 90), (118, 90), (118, 150), (90, 150)], 0.3)
    p.poly([(362, 90), (390, 90), (390, 150), (362, 150)], 0.3)
    p.poly([(70, 150), (410, 150), (410, 195), (70, 195)], 0.4)
    p.ell(240, 195, 98, 92, rad(240, 180, 100, 0.34, 0.2))                  # dome underside
    g, m = p.done(); return g, m, {"dome": (240, 287)}


def ball(r=115):
    w = h = r * 2; p = Pic(w, h)
    p.ell(r, r, r - 2, r - 2, rad(r - 34, r - 38, r * 1.25, 0.88, 0.52))
    p.ell(r - 36, r - 42, 26, 18, 0.96, into_mask=False)
    g, m = p.done(); return g, m, {}


def ball_ring():
    """A ball wearing its thin Saturn ring of flash."""
    w, h = 340, 260; p = Pic(w, h)
    p.ell(170, 148, 162, 52, 0.5)                                           # ring behind
    p.ell(170, 128, 96, 96, rad(136, 92, 120, 0.88, 0.52))                  # the ball
    p.ell(134, 92, 24, 16, 0.96, into_mask=False)
    th = np.linspace(0.05, np.pi - 0.05, 40)                                # ring front arc
    p.line([(170 + 160 * math.cos(t), 148 + 50 * math.sin(t)) for t in th], 13, 0.5)
    g, m = p.done(); return g, m, {}


def ring():
    """The trimmed-off flash ring on its own."""
    w, h = 280, 110; p = Pic(w, h)
    p.ell(140, 55, 132, 48, 0.52)
    g, m = p.done()
    yy, xx = np.mgrid[0:h, 0:w]
    hole = ((xx - 140) / 84) ** 2 + ((yy - 55) / 24) ** 2 < 1
    m = m.copy(); m[hole] = 0; g = g.copy(); g[hole] = 1.0
    return g, m, {}


def drum():
    """A polishing drum: dark window, balls tumbling inside."""
    w = h = 430; p = Pic(w, h)
    p.ell(215, 215, 208, 208, rad(215, 215, 210, 0.55, 0.38))
    p.ell(215, 215, 152, 152, 0.22)
    r = np.random.default_rng(8)
    for _ in range(7):
        x, y = 215 + r.uniform(-95, 95), 215 + r.uniform(-95, 95)
        rr = r.uniform(24, 36)
        p.ell(x, y, rr, rr, rad(x - 8, y - 10, rr * 1.3, 0.88, 0.6))
    p.ell(215, 215, 26, 26, 0.45)
    for k in range(8):
        a = k * math.pi / 4
        p.ell(215 + 182 * math.cos(a), 215 + 182 * math.sin(a), 10, 10, 0.25)
    g, m = p.done(); return g, m, {}


def spring():
    """A coil spring, stretched wide."""
    w, h = 400, 170; p = Pic(w, h)
    xs = np.linspace(26, 374, 160)
    pts = [(x, 85 + 52 * math.sin((x - 26) / 348 * math.pi * 7)) for x in xs]
    p.line(pts, 17, 0.32)
    p.poly([(6, 30), (26, 30), (26, 140), (6, 140)], 0.3)
    p.poly([(374, 30), (394, 30), (394, 140), (374, 140)], 0.3)
    g, m = p.done(); return g, m, {}


def clock():
    """A plain wall clock."""
    w = h = 250; p = Pic(w, h)
    p.ell(125, 125, 120, 120, 0.28)
    p.ell(125, 125, 102, 102, 0.93)
    for k in range(12):
        a = k * math.pi / 6
        p.ell(125 + 86 * math.cos(a), 125 + 86 * math.sin(a), 5, 5, 0.3)
    p.line([(125, 125), (125, 62)], 9, 0.15)
    p.line([(125, 125), (168, 142)], 9, 0.15)
    p.ell(125, 125, 9, 9, 0.15)
    g, m = p.done(); return g, m, {}


# =============================================================== pencil props (grayscale halftone)
def powder_pile():
    """A cone of dark graphite powder."""
    w, h = 380, 260; p = Pic(w, h)
    p.ell(190, 208, 172, 40, 0.30)
    p.poly([(62, 208), (190, 62), (318, 208)], lin(60, 60, 320, 208, 0.22, 0.38))
    p.ell(158, 96, 26, 10, 0.16)
    m = p.shape(lambda d, s: d.ellipse([(10 * s, 180 * s), (370 * s, 240 * s)], fill=255), 0.3)
    p.grain_strokes(m, 260, 10, 0.14, width=2, seed=31)
    for (x, y, r) in [(52, 228, 7), (330, 234, 6), (280, 242, 5), (96, 244, 5)]:
        p.ell(x, y, r, r * 0.6, 0.22)
    g, m = p.done(); return g, m, {}


def clay_pile():
    """A smooth pale mound of clay."""
    w, h = 380, 260; p = Pic(w, h)
    p.ell(190, 210, 170, 38, 0.74)
    p.poly([(66, 210), (190, 84), (314, 210)], lin(60, 80, 320, 210, 0.84, 0.66))
    p.line([(150, 120), (176, 176), (160, 210)], 4, 0.5)
    p.line([(228, 118), (214, 180)], 4, 0.52)
    p.ell(214, 104, 18, 8, 0.9)
    g, m = p.done(); return g, m, {}


def mixer():
    """Mixing vat on a stand with an overhead bridge; the paddle is a separate piece."""
    w, h = 540, 440; p = Pic(w, h)
    # overhead bridge + motor
    p.poly([(30, 30), (510, 30), (510, 78), (30, 78)], lin(0, 30, 0, 78, 0.5, 0.36))
    p.poly([(60, 78), (104, 78), (104, 240), (60, 240)], 0.34)
    p.poly([(436, 78), (480, 78), (480, 240), (436, 240)], 0.34)
    p.poly([(210, 78), (330, 78), (330, 150), (210, 150)], lin(0, 78, 0, 150, 0.42, 0.3))  # motor
    p.ell(270, 150, 26, 12, 0.2)
    # vat body
    p.poly([(90, 210), (450, 210), (414, 360), (126, 360)], lin(0, 210, 0, 360, 0.5, 0.34))
    p.ell(270, 214, 182, 44, 0.58)          # paste surface
    p.line([(110, 190), (176, 214), (270, 228), (366, 214), (432, 190)], 6, 0.3)  # rim front
    # swirl lines in the paste
    p.line([(180, 206), (250, 194), (330, 206)], 5, 0.42)
    p.line([(210, 224), (300, 216), (356, 224)], 5, 0.44)
    # stand legs + feet
    p.poly([(150, 360), (182, 360), (178, 418), (150, 418)], 0.3)
    p.poly([(360, 360), (392, 360), (394, 418), (362, 418)], 0.3)
    p.poly([(124, 414), (418, 414), (418, 428), (124, 428)], 0.28)
    g, m = p.done(); return g, m, {}


def paddle():
    """Stirrer shaft with a flat blade at the bottom."""
    w, h = 130, 380; p = Pic(w, h)
    p.poly([(54, 10), (76, 10), (74, 300), (56, 300)], 0.32)
    p.poly([(38, 292), (92, 292), (100, 368), (30, 368)], lin(0, 292, 0, 368, 0.55, 0.4))
    p.line([(48, 306), (84, 306)], 5, 0.25)
    g, m = p.done(); return g, m, {}


def water_jug():
    """A jug of water with a handle and a droplet."""
    w, h = 230, 310; p = Pic(w, h)
    p.poly([(52, 110), (178, 110), (192, 280), (38, 280)], lin(0, 110, 0, 280, 0.62, 0.48))
    p.poly([(74, 62), (156, 62), (178, 110), (52, 110)], 0.42)
    p.ell(115, 118, 62, 14, 0.78)           # water surface
    p.line([(56, 120), (40, 180), (44, 250)], 9, 0.3)   # handle
    p.shape(lambda d, s: d.polygon([(196 * s, 170 * s), (182 * s, 206 * s), (176 * s, 222 * s),
                                     (188 * s, 240 * s), (204 * s, 240 * s), (216 * s, 222 * s),
                                     (210 * s, 206 * s)], fill=255), 0.55)
    g, m = p.done(); return g, m, {}


def die_strands():
    """Extruder die plate with holes and long paste strands hanging from it."""
    w, h = 580, 540; p = Pic(w, h)
    # strands first (behind the plate): wavy vertical lines of varying length
    r = np.random.default_rng(41)
    for i in range(7):
        x0 = 86 + i * 68; L = 300 + int(r.uniform(-38, 46))
        pts = [(x0 + 9 * math.sin(t * 2.2 + i), 128 + t) for t in np.linspace(0, L, 26)]
        p.line(pts, 15, 0.34 if i % 2 else 0.42)
        p.line([(x - 4, y) for x, y in pts], 4, 0.72, into_mask=False)
    # die plate
    p.poly([(36, 36), (544, 36), (544, 132), (36, 132)], lin(0, 36, 0, 132, 0.52, 0.34))
    p.poly([(36, 36), (544, 36), (544, 64), (36, 64)], 0.62)
    for i in range(7):
        p.ell(86 + i * 68, 112, 13, 8, 0.85)
    for x in (70, 510):
        p.ell(x, 60, 10, 10, 0.22)
    g, m = p.done(); return g, m, {}


def cutter():
    """A guillotine cutter blade with a handle, pointing down."""
    w, h = 320, 380; p = Pic(w, h)
    p.poly([(118, 20), (202, 20), (202, 96), (118, 96)], lin(0, 20, 0, 96, 0.34, 0.24))
    p.poly([(70, 96), (250, 96), (226, 300), (94, 300)], lin(0, 96, 0, 300, 0.72, 0.55))
    p.poly([(94, 300), (226, 300), (160, 356)], 0.5)
    p.line([(96, 292), (224, 292)], 7, 0.22)
    p.line([(130, 120), (138, 260)], 5, 0.62, into_mask=False)
    g, m = p.done(); return g, m, {"tip": (160, 350)}


def cut_strands():
    """A tray of short cut core strands, stacked."""
    w, h = 580, 270; p = Pic(w, h)
    for i, y in enumerate((92, 128, 164)):
        p.poly([(70, y), (510, y), (510, y + 26), (70, y + 26)], lin(0, y, 0, y + 26, 0.4, 0.28))
        p.ell(70, y + 13, 8, 13, 0.55); p.ell(510, y + 13, 8, 13, 0.55)
    p.poly([(30, 196), (550, 196), (522, 256), (58, 256)], lin(0, 196, 0, 256, 0.5, 0.36))  # tray
    p.line([(30, 196), (550, 196)], 6, 0.24)
    g, m = p.done(); return g, m, {}


def kiln_strands():
    """A rack tray of long strands, ready to bake."""
    w, h = 640, 320; p = Pic(w, h)
    for i, y in enumerate((78, 118, 158, 198)):
        p.poly([(60, y), (580, y), (580, y + 24), (60, y + 24)], lin(0, y, 0, y + 24, 0.42, 0.3))
        p.ell(60, y + 12, 8, 12, 0.6); p.ell(580, y + 12, 8, 12, 0.6)
        p.line([(76, y + 7), (560, y + 7)], 4, 0.7, into_mask=False)
    p.poly([(26, 240), (614, 240), (588, 300), (52, 300)], lin(0, 240, 0, 300, 0.48, 0.36))
    p.line([(26, 240), (614, 240)], 6, 0.22)
    g, m = p.done(); return g, m, {}


def oil_cores():
    """A rack of baked cores hanging over the oil trough."""
    w, h = 580, 440; p = Pic(w, h)
    p.poly([(40, 34), (540, 34), (540, 78), (40, 78)], lin(0, 34, 0, 78, 0.5, 0.36))  # top bar
    for i in range(6):
        x = 86 + i * 82
        p.line([(x, 78), (x, 330 + (i % 3) * 14)], 17, 0.3)
        p.line([(x - 4, 100), (x - 4, 300 + (i % 3) * 14)], 4, 0.8, into_mask=False)  # shine line
        p.ell(x, 78, 10, 8, 0.2)
    p.poly([(52, 356), (528, 356), (528, 382), (52, 382)], 0.38)  # lower rack bar
    g, m = p.done(); return g, m, {}


def core_rod():
    """One long thin graphite core rod."""
    w, h = 680, 56; p = Pic(w, h)
    p.poly([(24, 14), (656, 14), (656, 42), (24, 42)], lin(0, 14, 0, 42, 0.34, 0.2))
    p.ell(24, 28, 12, 14, 0.42); p.ell(656, 28, 12, 14, 0.26)
    p.line([(44, 20), (636, 20)], 5, 0.78, into_mask=False)
    g, m = p.done(); return g, m, {}


def grooved_slat():
    """A cedar slat carved with 10 lengthwise grooves."""
    w, h = 780, 380; p = Pic(w, h)
    p.poly([(24, 30), (756, 30), (756, 336), (24, 336)], lin(0, 30, 0, 336, 0.8, 0.64))
    p.poly([(24, 336), (756, 336), (756, 356), (24, 356)], 0.5)
    for i in range(10):
        y = 66 + i * 27
        p.line([(52, y), (728, y)], 11, 0.44)
        p.line([(52, y + 7), (728, y + 7)], 3, 0.9, into_mask=False)
    m = p.shape(lambda d, s: d.rectangle([(24 * s, 30 * s), (756 * s, 356 * s)], fill=255), 0.72)
    p.grain_strokes(m, 220, 60, 0.58, width=2, seed=53, ang=0.0)
    g, m = p.done(); return g, m, {}


def plain_slat():
    """The plain back of the second slat (no grooves showing)."""
    w, h = 780, 380; p = Pic(w, h)
    p.poly([(24, 30), (756, 30), (756, 336), (24, 336)], lin(0, 30, 0, 336, 0.8, 0.66))
    p.poly([(24, 336), (756, 336), (756, 356), (24, 356)], 0.5)
    m = p.shape(lambda d, s: d.rectangle([(24 * s, 30 * s), (756 * s, 356 * s)], fill=255), 0.72)
    p.grain_strokes(m, 260, 70, 0.6, width=2, seed=61, ang=0.0)
    g, m = p.done(); return g, m, {}


def sandwich():
    """Side profile of the glued sandwich: two slats with a row of cores between."""
    w, h = 780, 380; p = Pic(w, h)
    p.poly([(24, 36), (756, 36), (756, 146), (24, 146)], lin(0, 36, 0, 146, 0.8, 0.68))   # top slat
    p.poly([(24, 252), (756, 252), (756, 362), (24, 362)], lin(0, 252, 0, 362, 0.68, 0.56))  # bottom slat
    p.poly([(24, 146), (756, 146), (756, 252), (24, 252)], 0.82)                          # glue gap (pale)
    # one long core along the gap (front view), with a shine line and faint slice ticks
    p.poly([(24, 178), (756, 178), (756, 214), (24, 214)], 0.26)
    p.line([(44, 188), (736, 188)], 4, 0.7, into_mask=False)
    for i in range(9):
        x = 84 + i * 78
        p.line([(x, 150), (x, 248)], 3, 0.62, into_mask=False)
    p.line([(24, 146), (756, 146)], 5, 0.4); p.line([(24, 252), (756, 252)], 5, 0.4)
    m = p.shape(lambda d, s: d.rectangle([(24 * s, 36 * s), (756 * s, 362 * s)], fill=255), 0.72)
    p.grain_strokes(m, 200, 60, 0.58, width=2, seed=67, ang=0.0)
    g, m = p.done(); return g, m, {}


def saw_blade():
    """A circular saw blade with teeth and a hub."""
    w = h = 360; p = Pic(w, h)
    cx = cy = 180; pts = []
    for k in range(56):
        a = k * math.pi / 28; r = 168 if k % 2 == 0 else 146
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    p.poly(pts, lin(90, 30, 270, 330, 0.62, 0.44))
    p.ell(cx, cy, 26, 26, 0.22)
    for k in range(6):
        a = k * math.pi / 3
        p.ell(cx + 96 * math.cos(a), cy + 96 * math.sin(a), 12, 12, 0.3)
    p.line([(cx - 132, cy - 60), (cx + 60, cy - 132)], 6, 0.78, into_mask=False)
    g, m = p.done(); return g, m, {}


def hex_pencil():
    """A blank hexagonal pencil body, side-on: three facets, no tip or end yet."""
    w, h = 720, 116; p = Pic(w, h)
    # end cap (hexagon) at the right
    p.poly([(628, 16), (688, 30), (700, 58), (688, 86), (628, 100), (616, 58)], 0.84)
    p.ell(658, 58, 10, 12, 0.24)
    # three facets along the body
    p.poly([(20, 14), (624, 14), (624, 42), (20, 42)], 0.8)
    p.poly([(20, 42), (624, 42), (624, 74), (20, 74)], 0.62)
    p.poly([(20, 74), (624, 74), (624, 102), (20, 102)], 0.44)
    p.ell(20, 58, 10, 44, 0.66)
    p.line([(20, 42), (624, 42)], 4, 0.3); p.line([(20, 74), (624, 74)], 4, 0.3)
    g, m = p.done(); return g, m, {}


def tip_cone():
    """Sharpened wooden cone with a graphite point, pointing left."""
    w, h = 250, 120; p = Pic(w, h)
    p.poly([(28, 60), (196, 14), (196, 106)], lin(28, 60, 196, 60, 0.66, 0.86))
    p.poly([(28, 60), (84, 40), (84, 80)], 0.22)   # graphite point
    p.ell(196, 60, 10, 46, 0.6)
    p.line([(92, 34), (188, 22)], 4, 0.5, into_mask=False)
    g, m = p.done(); return g, m, {"point": (28, 60)}


def paint_trough():
    """Paint trough with two rollers across the top."""
    w, h = 660, 380; p = Pic(w, h)
    p.poly([(200, 96), (292, 96), (292, 150), (200, 150)], 0.3)
    p.poly([(368, 96), (460, 96), (460, 150), (368, 150)], 0.3)
    for cx in (246, 414):
        p.poly([(cx - 96, 138), (cx + 96, 138), (cx + 96, 184), (cx - 96, 184)], lin(0, 138, 0, 184, 0.5, 0.34))
        p.ell(cx - 96, 161, 8, 23, 0.62); p.ell(cx + 96, 161, 8, 23, 0.62)
        p.ell(cx, 161, 10, 10, 0.2)
    p.ell(330, 196, 258, 44, 0.38)           # paint surface
    p.poly([(84, 196), (576, 196), (530, 320), (130, 320)], lin(0, 196, 0, 320, 0.5, 0.36))
    p.poly([(150, 320), (184, 320), (184, 368), (150, 368)], 0.3)
    p.poly([(476, 320), (510, 320), (510, 368), (476, 368)], 0.3)
    g, m = p.done(); return g, m, {}


def ferrule():
    """The metal ferrule band with crimp grooves and squeeze marks."""
    w, h = 250, 180; p = Pic(w, h)
    p.poly([(30, 44), (220, 44), (220, 136), (30, 136)], lin(0, 44, 0, 136, 0.68, 0.42))
    p.ell(30, 90, 16, 46, 0.55); p.ell(220, 90, 16, 46, 0.5)
    p.ell(220, 90, 9, 30, 0.3)
    for x in (96, 156):                      # crimp grooves
        p.line([(x, 48), (x, 132)], 9, 0.28)
        p.line([(x - 5, 52), (x - 5, 128)], 3, 0.85, into_mask=False)
        for y in (74, 104):                  # squeeze dents
            p.ell(x, y, 7, 9, 0.2)
    p.line([(40, 70), (212, 70)], 5, 0.88, into_mask=False)
    g, m = p.done(); return g, m, {}


def eraser():
    """The eraser plug that goes into the ferrule."""
    w, h = 250, 170; p = Pic(w, h)
    p.poly([(18, 58), (58, 58), (58, 112), (18, 112)], 0.45)   # plug neck (hidden in ferrule)
    p.poly([(58, 44), (196, 44), (196, 126), (58, 126)], lin(0, 44, 0, 126, 0.86, 0.7))
    p.ell(196, 85, 18, 41, 0.92)
    p.ell(58, 85, 10, 41, 0.6)
    p.line([(120, 50), (120, 120)], 5, 0.5)
    p.line([(70, 66), (188, 66)], 4, 0.95, into_mask=False)
    g, m = p.done(); return g, m, {}


def glue_pot():
    """A glue pot with a brush resting in it."""
    w, h = 260, 240; p = Pic(w, h)
    p.poly([(150, 16), (196, 60), (120, 150), (84, 118)], 0.4)   # brush handle
    p.poly([(84, 118), (120, 150), (104, 196), (72, 166)], 0.55) # bristles
    p.poly([(44, 120), (216, 120), (200, 220), (60, 220)], lin(0, 120, 0, 220, 0.52, 0.38))
    p.ell(130, 122, 88, 20, 0.8)
    p.ell(130, 216, 76, 12, 0.3)
    g, m = p.done(); return g, m, {}


def stick_log():
    """A plain wooden stick (for the 'not a drilled stick' gag)."""
    w, h = 340, 170; p = Pic(w, h)
    p.poly([(30, 50), (270, 50), (270, 122), (30, 122)], lin(0, 50, 0, 122, 0.66, 0.5))
    p.ell(270, 86, 24, 36, 0.78)
    p.ell(270, 86, 14, 22, 0.6)
    p.ell(306, 86, 10, 16, 0.22)   # the would-be drilled hole
    p.ell(30, 86, 14, 36, 0.55)
    p.line([(44, 76), (256, 76)], 5, 0.82, into_mask=False)
    g, m = p.done(); return g, m, {}
