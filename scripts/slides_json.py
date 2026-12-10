"""Record the slide deck's content as JSON, so a second renderer can draw it.

The PDF deck in make_slides.py is the single source of the text.  Rather than
retype 18 slides into a PowerPoint generator -- which would go stale the first
time a number changed -- this swaps the Deck class for a recorder and runs the
same build function.  Whatever make_slides.py draws is what comes out here.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module():
    spec = importlib.util.spec_from_file_location(
        "make_slides", os.path.join(HERE, "make_slides.py"))
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["make_slides"]
    spec.loader.exec_module(m)
    return m


def hexof(c):
    if c is None:
        return None
    try:
        return "%02X%02X%02X" % (round(c.red * 255), round(c.green * 255),
                                 round(c.blue * 255))
    except AttributeError:
        return str(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "th"], default="en")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ms = load_module()
    MM = ms.mm
    FONT, BOLDFONT = ms.register_fonts()
    from reportlab.pdfgen import canvas as _canvas
    MEASURE = _canvas.Canvas(os.devnull)

    class Rec:
        """Same call surface as Deck, but it writes down instead of drawing."""

        def __init__(self, *_a, **_k):
            self.slides = []
            self.n = 0
            self.f, self.b = FONT, BOLDFONT
            self.c = self                      # a few helpers reach for .c

        # -- real measurement, so wrapped text advances y as it does in the
        # -- PDF.  Guessing here put later elements on top of earlier ones.
        def stringWidth(self, s, font, size):
            return MEASURE.stringWidth(s, font, size)

        def _cur(self):
            if not self.slides:
                self.slides.append({"title": None, "kicker": None, "el": []})
            return self.slides[-1]

        def page(self, title, kicker=None):
            self.n += 1
            self.slides.append({"title": title,
                                "kicker": kicker if kicker is not None
                                else "%02d" % self.n,
                                "el": []})
            return (ms.H - 20 * MM) - 9 * MM - 16 * MM

        def text(self, x, y, s, size=13, color=None, bold=False, right=False):
            self._cur()["el"].append(
                {"t": "text", "x": x / MM, "y": y / MM, "s": s, "size": size,
                 "color": hexof(color if color is not None else ms.INK),
                 "bold": bool(bold), "right": bool(right)})
            return y

        def _wrap(self, x, s, size, bold, right_margin):
            font = self.b if bold else self.f
            room = ms.W - right_margin - x
            line, lines = "", []
            for wd in s.split(" "):
                trial = wd if not line else line + " " + wd
                if self.stringWidth(trial, font, size) <= room or not line:
                    line = trial
                else:
                    lines.append(line); line = wd
            if line:
                lines.append(line)
            return lines

        def para(self, x, y, s, size=13, color=None, bold=False, lead=None,
                 right_margin=20 * MM):
            lines = self._wrap(x, s, size, bold, right_margin)
            step = (lead if lead is not None else size * 0.42) * MM
            self._cur()["el"].append(
                {"t": "para", "x": x / MM, "y": y / MM, "s": s, "size": size,
                 "color": hexof(color if color is not None else ms.INK),
                 "bold": bool(bold), "lines": len(lines),
                 "right_margin": right_margin / MM})
            return y - (len(lines) - 1) * step

        def bullets(self, y, rows, size=14, lead=9.5, x=20 * MM):
            nlines = 0
            yy = y
            for r in rows:
                if r == "":
                    yy -= lead * MM * 0.45
                    continue
                n = len(self._wrap(x + 7 * MM, r.replace("*", ""), size,
                                   r.startswith("**"), 20 * MM))
                nlines += n
                yy -= (n - 1) * size * 0.40 * MM + lead * MM
            self._cur()["el"].append(
                {"t": "bullets", "y": y / MM, "x": x / MM, "size": size,
                 "lead": lead, "rows": list(rows), "lines": nlines,
                 "height_mm": (y - yy) / MM})
            return yy

        def table(self, y, cols, rows, widths, hi=()):
            self._cur()["el"].append(
                {"t": "table", "y": y / MM, "cols": list(cols),
                 "rows": [list(r) for r in rows],
                 "widths": [w / MM for w in widths],
                 "hi": sorted(hi)})
            return y - (len(rows) + 1) * 9 * MM

        def big(self, x, y, value, label, color=None):
            self._cur()["el"].append(
                {"t": "big", "x": x / MM, "y": y / MM, "value": value,
                 "label": label,
                 "color": hexof(color if color is not None else ms.INK)})

        def note(self, s, size=11.5):
            self._cur()["el"].append({"t": "note", "s": s, "size": size})

        def save(self):
            pass

        # -- things the title slide calls straight on the canvas ------------
        def __getattr__(self, name):
            def noop(*_a, **_k):
                return None
            return noop

    rec = Rec()
    ms.Deck = lambda *a, **k: rec
    ms.register_fonts = lambda: ("font", "bold")
    (ms.build_en if a.lang == "en" else ms.build)("unused.pdf")

    out = a.out or os.path.join("outputs", "slides_%s.json" % a.lang)
    data = {"page": {"w_mm": ms.W / MM, "h_mm": ms.H / MM},
            "colors": {k: hexof(getattr(ms, k)) for k in
                       ("BG", "PANEL", "LINE", "INK", "DIM", "ACC", "OK", "BAD")},
            "slides": rec.slides}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    kinds = {}
    for s in rec.slides:
        for e in s["el"]:
            kinds[e["t"]] = kinds.get(e["t"], 0) + 1
    print("wrote %s  (%d slides, %s)"
          % (out, len(rec.slides),
             ", ".join("%s %d" % kv for kv in sorted(kinds.items()))))


if __name__ == "__main__":
    main()
