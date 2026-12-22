"""Minimal standard-library plotting, used only when matplotlib is not installed.

Draws grayscale line plots, scatter plots and text (built-in 5x7 bitmap
font, upper case) on a pixel canvas and writes an 8-bit grayscale PNG using
zlib and struct. Black and white only.
"""

import math
import struct
import zlib

# Classic 5x7 font, column-major; bit 0 is the top row.
_FONT = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00),
    "(": (0x00, 0x1C, 0x22, 0x41, 0x00),
    ")": (0x00, 0x41, 0x22, 0x1C, 0x00),
    "+": (0x08, 0x08, 0x3E, 0x08, 0x08),
    ",": (0x00, 0x50, 0x30, 0x00, 0x00),
    "-": (0x08, 0x08, 0x08, 0x08, 0x08),
    ".": (0x00, 0x60, 0x60, 0x00, 0x00),
    "/": (0x20, 0x10, 0x08, 0x04, 0x02),
    "0": (0x3E, 0x51, 0x49, 0x45, 0x3E),
    "1": (0x00, 0x42, 0x7F, 0x40, 0x00),
    "2": (0x42, 0x61, 0x51, 0x49, 0x46),
    "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10),
    "5": (0x27, 0x45, 0x45, 0x45, 0x39),
    "6": (0x3C, 0x4A, 0x49, 0x49, 0x30),
    "7": (0x01, 0x71, 0x09, 0x05, 0x03),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36),
    "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    ":": (0x00, 0x36, 0x36, 0x00, 0x00),
    "<": (0x08, 0x14, 0x22, 0x41, 0x00),
    "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    ">": (0x00, 0x41, 0x22, 0x14, 0x08),
    "A": (0x7E, 0x11, 0x11, 0x11, 0x7E),
    "B": (0x7F, 0x49, 0x49, 0x49, 0x36),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22),
    "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41),
    "F": (0x7F, 0x09, 0x09, 0x09, 0x01),
    "G": (0x3E, 0x41, 0x49, 0x49, 0x7A),
    "H": (0x7F, 0x08, 0x08, 0x08, 0x7F),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00),
    "J": (0x20, 0x40, 0x41, 0x3F, 0x01),
    "K": (0x7F, 0x08, 0x14, 0x22, 0x41),
    "L": (0x7F, 0x40, 0x40, 0x40, 0x40),
    "M": (0x7F, 0x02, 0x0C, 0x02, 0x7F),
    "N": (0x7F, 0x04, 0x08, 0x10, 0x7F),
    "O": (0x3E, 0x41, 0x41, 0x41, 0x3E),
    "P": (0x7F, 0x09, 0x09, 0x09, 0x06),
    "Q": (0x3E, 0x41, 0x51, 0x21, 0x5E),
    "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "S": (0x46, 0x49, 0x49, 0x49, 0x31),
    "T": (0x01, 0x01, 0x7F, 0x01, 0x01),
    "U": (0x3F, 0x40, 0x40, 0x40, 0x3F),
    "V": (0x1F, 0x20, 0x40, 0x20, 0x1F),
    "W": (0x3F, 0x40, 0x38, 0x40, 0x3F),
    "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x07, 0x08, 0x70, 0x08, 0x07),
    "Z": (0x61, 0x51, 0x49, 0x45, 0x43),
}


def nice_ticks(lo, hi, target=5):
    """Round tick values inside [lo, hi] with a 1/2/5 x 10^k step."""
    span = hi - lo
    if span <= 0:
        span = abs(hi) or 1.0
    mag = 10.0 ** math.floor(math.log10(span / target))
    step = 10.0 * mag
    for m in (1.0, 2.0, 5.0, 10.0):
        if span / (m * mag) <= target:
            step = m * mag
            break
    i0 = int(math.ceil(lo / step - 1e-9))
    i1 = int(math.floor(hi / step + 1e-9))
    ticks = [i * step for i in range(i0, i1 + 1)]
    decimals = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    return ticks, decimals


class Canvas:
    """8-bit grayscale pixel canvas (0 = black, 255 = white)."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.pix = bytearray([255]) * (width * height)
        self.clip = None

    def set(self, x, y, v):
        if self.clip is not None:
            cx0, cy0, cx1, cy1 = self.clip
            if x < cx0 or x > cx1 or y < cy0 or y > cy1:
                return
        if 0 <= x < self.w and 0 <= y < self.h:
            self.pix[y * self.w + x] = v

    def fill_rect(self, x, y, w, h, v):
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                self.set(xx, yy, v)

    def rect(self, x, y, w, h, v=0):
        self.line(x, y, x + w, y, v)
        self.line(x + w, y, x + w, y + h, v)
        self.line(x, y + h, x + w, y + h, v)
        self.line(x, y, x, y + h, v)

    def line(self, x0, y0, x1, y1, v=0, width=1, dash=None):
        dx = x1 - x0
        dy = y1 - y0
        n = int(max(abs(dx), abs(dy))) + 1
        length = math.hypot(dx, dy)
        off = (width - 1) // 2
        for k in range(n + 1):
            t = k / n
            if dash is not None and (t * length) % (dash[0] + dash[1]) >= dash[0]:
                continue
            x = int(round(x0 + t * dx))
            y = int(round(y0 + t * dy))
            for ox in range(-off, width - off):
                for oy in range(-off, width - off):
                    self.set(x + ox, y + oy, v)

    def disk(self, cx, cy, r, v):
        cx = int(round(cx))
        cy = int(round(cy))
        rr = r * r + r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= rr:
                    self.set(cx + dx, cy + dy, v)

    def square(self, cx, cy, half, v):
        cx = int(round(cx))
        cy = int(round(cy))
        self.fill_rect(cx - half, cy - half, 2 * half + 1, 2 * half + 1, v)

    def triangle(self, cx, cy, half, v):
        cx = int(round(cx))
        cy = int(round(cy))
        for dy in range(-half, half + 1):
            hw = (dy + half) // 2
            for dx in range(-hw, hw + 1):
                self.set(cx + dx, cy + dy, v)

    @staticmethod
    def text_width(s, scale=1):
        return max(0, len(s) * 6 * scale - scale)

    def text(self, x, y, s, scale=1, v=0, anchor="left", vertical=False):
        """Draw upper-case text. (x, y) is the top-left (or bottom-left if vertical)."""
        s = s.upper()
        adv = 6 * scale
        total = self.text_width(s, scale)
        off = {"left": 0, "center": total // 2, "right": total}[anchor]
        x = int(round(x))
        y = int(round(y))
        if vertical:
            y += off  # text reads bottom to top, letter tops face left
        else:
            x -= off
        for i, ch in enumerate(s):
            cols = _FONT.get(ch, _FONT[" "])
            for c, bits in enumerate(cols):
                for r in range(7):
                    if (bits >> r) & 1:
                        if vertical:
                            self.fill_rect(x + r * scale,
                                           y - i * adv - (c + 1) * scale + 1,
                                           scale, scale, v)
                        else:
                            self.fill_rect(x + i * adv + c * scale, y + r * scale,
                                           scale, scale, v)

    def save_png(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type: none
            raw += self.pix[y * self.w:(y + 1) * self.w]

        def chunk(tag, data):
            body = tag + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """One plot panel on a Canvas, with data limits and a pixel box."""

    def __init__(self, canvas, box, xlim, ylim):
        self.c = canvas
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim

    def px(self, x):
        return self.x0 + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.x1 - self.x0)

    def py(self, y):
        return self.y1 - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.y1 - self.y0)

    def frame(self, scale=2):
        c = self.c
        c.rect(self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)
        xt, xd = nice_ticks(*self.xlim)
        for t in xt:
            X = int(round(self.px(t)))
            c.line(X, self.y1, X, self.y1 + 6)
            c.text(X, self.y1 + 12, "%.*f" % (xd, t), scale, anchor="center")
        yt, yd = nice_ticks(*self.ylim)
        for t in yt:
            Y = int(round(self.py(t)))
            c.line(self.x0 - 6, Y, self.x0, Y)
            c.text(self.x0 - 10, Y - (7 * scale) // 2, "%.*f" % (yd, t), scale, anchor="right")

    def title(self, s, scale=2):
        self.c.text((self.x0 + self.x1) // 2, self.y0 - 30, s, scale, anchor="center")

    def xlabel(self, s, scale=2):
        self.c.text((self.x0 + self.x1) // 2, self.y1 + 40, s, scale, anchor="center")

    def ylabel(self, s, scale=2):
        self.c.text(self.x0 - 100, (self.y0 + self.y1) // 2, s, scale,
                    anchor="center", vertical=True)

    def _marker(self, x, y, kind, v=0):
        if kind == "o":
            self.c.disk(x, y, 5, v)
        elif kind == "s":
            self.c.square(x, y, 4, v)
        elif kind == "^":
            self.c.triangle(x, y, 6, v)

    def plot(self, xs, ys, v=0, width=2, dash=None, marker=None):
        self.c.clip = (self.x0, self.y0, self.x1, self.y1)
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            self.c.line(xa, ya, xb, yb, v, width, dash)
        if marker:
            for x, y in pts:
                self._marker(x, y, marker, v)
        self.c.clip = None

    def hline(self, y, v=0, width=1, dash=None):
        self.plot([self.xlim[0], self.xlim[1]], [y, y], v, width, dash)

    def scatter(self, xs, ys, levels, r=6):
        """Filled circles with a black edge; levels are fill gray values 0..255."""
        self.c.clip = (self.x0, self.y0, self.x1, self.y1)
        for x, y, g in zip(xs, ys, levels):
            self.c.disk(self.px(x), self.py(y), r, 0)
            self.c.disk(self.px(x), self.py(y), r - 1, g)
        self.c.clip = None

    def legend(self, entries, corner="upper right", scale=2):
        c = self.c
        line_h = 7 * scale + 8
        tw = max(c.text_width(e["label"].upper(), scale) for e in entries)
        w = 48 + tw + 10
        h = len(entries) * line_h + 8
        bx = self.x1 - w - 8 if corner.endswith("right") else self.x0 + 8
        by = self.y0 + 8 if corner.startswith("upper") else self.y1 - h - 8
        c.fill_rect(bx, by, w, h, 255)
        c.rect(bx, by, w, h, 0)
        for k, e in enumerate(entries):
            cy = by + 4 + k * line_h + line_h // 2
            c.line(bx + 6, cy, bx + 38, cy, e.get("v", 0), e.get("width", 2), e.get("dash"))
            if e.get("marker"):
                self._marker(bx + 22, cy, e["marker"], e.get("v", 0))
            c.text(bx + 48, cy - (7 * scale) // 2, e["label"], scale)
