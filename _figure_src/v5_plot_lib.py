"""Small deterministic Pillow plotting toolkit for the v5 manuscript figures."""
from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")

INK = "#1E2D3D"
MUTED = "#556779"
GRID = "#DDE5EC"
BLUE = "#245C81"
TEAL = "#0B7A83"
AMBER = "#D17828"
RED = "#BF4B48"
GREEN = "#3F7E58"
PURPLE = "#6B5689"
PALE_BLUE = "#EAF2F7"
PALE_TEAL = "#E6F4F2"
PALE_AMBER = "#FFF2E4"
PALE_GRAY = "#F4F6F8"
WHITE = "#FFFFFF"


def rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    ca, cb = rgb(a), rgb(b)
    t = max(0.0, min(1.0, t))
    return tuple(round(ca[i] * (1 - t) + cb[i] * t) for i in range(3))


class Plot:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width, height), WHITE)
        self.draw = ImageDraw.Draw(self.image)
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size)
        return self._fonts[key]

    def text(self, xy, text: str, size: int = 32, *, bold=False, fill=INK, anchor="la",
             align="left", stroke_width=0, stroke_fill=None):
        self.draw.multiline_text(xy, str(text), font=self.font(size, bold), fill=fill, anchor=anchor,
                                 align=align, spacing=10, stroke_width=stroke_width,
                                 stroke_fill=stroke_fill)

    def text_width(self, text: str, size: int, bold=False) -> int:
        return int(self.draw.textlength(str(text), font=self.font(size, bold)))

    def wrap(self, text: str, max_width: int, size: int, bold=False) -> list[str]:
        # CJK-aware greedy wrapping; keeps Latin words together where possible.
        tokens = re.findall(r"[A-Za-z0-9_./%+−–—·:×-]+|.", text)
        lines: list[str] = []
        current = ""
        f = self.font(size, bold)
        for token in tokens:
            candidate = current + token
            if self.draw.textlength(candidate, font=f) <= max_width or not current:
                current = candidate
            else:
                # Basic CJK line-breaking rules: closing punctuation stays with
                # the preceding text, and opening punctuation moves with the
                # following text instead of being stranded at line end.
                if token in "，。；：！？、）》」』】〕〉…,.!?;:%)]}":
                    current += token
                elif current[-1] in "（《「『【〈([{":
                    lines.append(current[:-1].rstrip())
                    current = current[-1] + token.lstrip()
                else:
                    lines.append(current.rstrip())
                    current = token.lstrip()
        if current.strip():
            lines.append(current.rstrip())
        return lines

    def paragraph(self, xy, text: str, max_width: int, size: int, *, fill=INK,
                  bold=False, leading=1.45, anchor="la", align="left") -> int:
        lines = self.wrap(text, max_width, size, bold)
        x, y = xy
        for line in lines:
            self.text((x, y), line, size, bold=bold, fill=fill, anchor=anchor, align=align)
            y += int(size * leading)
        return y

    def box(self, rect, fill, outline=None, radius=24, width=3):
        self.draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)

    def panel_title(self, center_x: float, y: float, number: str, title: str, *, size=42, fill=INK):
        # Parentheses are intentionally ASCII for a clean technical figure style.
        self.text((center_x, y), f"({number})  {title}", size, bold=True, fill=fill, anchor="mm")

    def save(self, path: Path, dpi: int = 300) -> None:
        self.image.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)


class Axes:
    def __init__(self, plot: Plot, rect, xlim, ylim):
        self.p = plot
        self.L, self.T, self.R, self.B = rect
        self.xlim, self.ylim = xlim, ylim

    def x(self, value: float) -> float:
        return self.L + (value - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.R - self.L)

    def y(self, value: float) -> float:
        return self.B - (value - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.B - self.T)

    def point(self, xv, yv) -> tuple[int, int]:
        return round(self.x(xv)), round(self.y(yv))

    def grid(self, xticks, yticks, *, xfmt=str, yfmt=str, xsize=30, ysize=30,
             xgrid=False, ygrid=True, tick_color=GRID):
        p = self.p
        for value in yticks:
            yy = round(self.y(value))
            if ygrid:
                p.draw.line((self.L, yy, self.R, yy), fill=tick_color, width=2)
            p.text((self.L - 18, yy), yfmt(value), ysize, fill=MUTED, anchor="rm")
        for value in xticks:
            xx = round(self.x(value))
            if xgrid:
                p.draw.line((xx, self.T, xx, self.B), fill=tick_color, width=2)
            p.text((xx, self.B + 20), xfmt(value), xsize, fill=MUTED, anchor="ma")
        # Baseline and left axis are under the plotted data.
        p.draw.line((self.L, self.B, self.R, self.B), fill="#71808F", width=3)
        p.draw.line((self.L, self.T, self.L, self.B), fill="#71808F", width=3)

    def line(self, xs, ys, color, width=6, marker=None, marker_radius=9, marker_edge=WHITE):
        pts = [self.point(x, y) for x, y in zip(xs, ys)]
        if len(pts) > 1:
            self.p.draw.line(pts, fill=color, width=width, joint="curve")
        if marker:
            for x, y in pts:
                self.p.draw.ellipse((x - marker_radius, y - marker_radius, x + marker_radius, y + marker_radius),
                                    fill=color, outline=marker_edge, width=2)

    def bars(self, positions, heights, colors, width=70, *, radius=8):
        for xv, hv, color in zip(positions, heights, colors):
            x0, x1 = self.x(xv) - width / 2, self.x(xv) + width / 2
            y0, y1 = self.y(hv), self.y(self.ylim[0])
            self.p.draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=color)

    def circle(self, xv, yv, radius, fill, outline=WHITE, width=3):
        xx, yy = self.point(xv, yv)
        self.p.draw.ellipse((xx - radius, yy - radius, xx + radius, yy + radius), fill=fill, outline=outline, width=width)

    def diamond(self, xv, yv, radius, fill, outline=WHITE, width=3):
        xx, yy = self.point(xv, yv)
        self.p.draw.polygon([(xx, yy - radius), (xx + radius, yy), (xx, yy + radius), (xx - radius, yy)],
                            fill=fill, outline=outline)
        if width:
            self.p.draw.line([(xx, yy - radius), (xx + radius, yy), (xx, yy + radius), (xx - radius, yy), (xx, yy - radius)],
                             fill=outline, width=width, joint="curve")

    def arrow(self, x0, y0, x1, y1, color=MUTED, width=4, head=14):
        self.p.draw.line((x0, y0, x1, y1), fill=color, width=width)
        angle = math.atan2(y1 - y0, x1 - x0)
        p1 = (x1 - head * math.cos(angle - math.pi / 6), y1 - head * math.sin(angle - math.pi / 6))
        p2 = (x1 - head * math.cos(angle + math.pi / 6), y1 - head * math.sin(angle + math.pi / 6))
        self.p.draw.polygon([(x1, y1), p1, p2], fill=color)


def legend_dot(p: Plot, x: int, y: int, color: str, label: str, *, dashed=False, size=30):
    if dashed:
        for i in range(0, 46, 14):
            p.draw.line((x + i, y, x + i + 8, y), fill=color, width=5)
    else:
        p.draw.line((x, y, x + 46, y), fill=color, width=6)
    p.text((x + 62, y), label, size, fill=INK, anchor="lm")


def legend_swatch(p: Plot, x: int, y: int, color: str, label: str, *, size=30, box=True):
    if box:
        p.draw.rounded_rectangle((x, y - 13, x + 34, y + 13), radius=5, fill=color)
    else:
        xx, yy = x + 16, y
        p.draw.polygon([(xx, yy - 16), (xx + 17, yy), (xx, yy + 16), (xx - 17, yy)], fill=color)
    p.text((x + 48, y), label, size, fill=INK, anchor="lm")
