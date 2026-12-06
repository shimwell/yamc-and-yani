"""Draw the yamc and yani logos and their square favicons as SVG, plus PNG copies.

    python docs/make_logos.py

Each logo is a wordmark with a motif under it, starting below the middle of the "Y". yamc, a
transport code, shows a neutron (light blue, as in the nucleus) flying off along a straight horizontal track.
yani, a decay and transmutation code, shows a nucleus emitting a gamma ray
(a wavy line). The letters are polygons defined here, not font glyphs, so the
output does not depend on which fonts are installed. To change the look, edit
the constants and shapes below and run the script again.

The SVGs are the source. The script also writes PNG copies if cairosvg is
installed, and skips them with a message if it is not.
"""
import math
from pathlib import Path

BLUE, ORANGE = "#16547f", "#ee761b"   # letters, sampled from the original yamc logo
TRACK = "#1a1a1a"                     # the neutron track and the gamma
PROTON, NEUTRON = "#c43a33", "#4094c7"   # the usual red protons and blue neutrons, in yamc too
ELECTRON = "#499659"                    # the beta particle in yani
GAP = 14                         # space between letters
CAP = 200                        # letter height; the stroke weight is about 54

# Letters as (width, svg path data), drawn with the baseline at y=CAP. A path
# with more than one subpath uses evenodd fill, so the inner subpath is a hole.
def _poly(*pts):
    return "M" + " L".join(f"{x:g},{y:g}" for x, y in pts) + " Z"


def _c(w=196, r=100, t=54, gap=42):
    """A "C": a ring cut open on the right by +-gap degrees."""
    ri, a = r - t, math.radians(gap)
    p = lambda rad, s: (r + rad * math.cos(a), r + s * rad * math.sin(a))
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p(r, -1), p(r, 1), p(ri, 1), p(ri, -1)
    return w, (f"M{x1:.1f},{y1:.1f} A{r},{r} 0 1 0 {x2:.1f},{y2:.1f} "
               f"L{x3:.1f},{y3:.1f} A{ri},{ri} 0 1 1 {x4:.1f},{y4:.1f} Z")


LETTERS = {
    "Y": (196, _poly((0, 0), (62, 0), (98, 70), (134, 0), (196, 0), (125, 120), (125, 200), (71, 200), (71, 120))),
    "A": (220, _poly((0, 200), (78, 0), (142, 0), (220, 200), (162, 200), (148, 160), (72, 160), (58, 200))
          + " " + _poly((88, 114), (132, 114), (110, 52))),
    "M": (236, _poly((0, 200), (0, 0), (60, 0), (118, 96), (176, 0), (236, 0), (236, 200), (182, 200),
                     (182, 92), (136, 168), (100, 168), (54, 92), (54, 200))),
    "C": _c(),
    "N": (196, _poly((0, 200), (0, 0), (56, 0), (142, 120), (142, 0), (196, 0), (196, 200), (140, 200),
                     (54, 80), (54, 200))),
    "I": (56, _poly((0, 0), (56, 0), (56, 200), (0, 200))),
}


def letters(word, colours, x0, y0, scale=1.0):
    """SVG for `word` with its top-left at (x0, y0). Returns (svg, x of each letter)."""
    out, xs, x = [], [], x0
    for ch, col in zip(word, colours):
        w, d = LETTERS[ch]
        out.append(f'<path transform="translate({x:g},{y0:g}) scale({scale:g})" fill="{col}" '
                   f'fill-rule="evenodd" d="{d}"/>')
        xs.append(x)
        x += (w + GAP) * scale
    return "\n".join(out), xs


def track(x0, y0, x1, y1, width, wavy=False):
    """A straight (neutron) or wavy (gamma) line from (x0,y0) to an arrow whose tip is at (x1,y1)."""
    ang, size = math.atan2(y1 - y0, x1 - x0), 2.6 * width
    ux, uy = math.cos(ang), math.sin(ang)
    x1, y1 = x1 - size * ux, y1 - size * uy
    L = math.hypot(x1 - x0, y1 - y0)
    n, amp, waves = (160, 0.9 * width, max(2, round(L / (11 * width)))) if wavy else (2, 0, 0)
    pts = []
    for k in range(n):
        t = k / (n - 1)
        off = amp * math.sin(2 * math.pi * waves * t)
        pts.append((x0 + ux * t * L - uy * off, y0 + uy * t * L + ux * off))
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    line = lambda col, w: (f'<path fill="none" stroke="{col}" stroke-width="{w:g}" stroke-linecap="round" '
                           f'stroke-linejoin="round" d="{d}"/>')
    head = _poly(*((x1 + f * size * math.cos(ang + da), y1 + f * size * math.sin(ang + da))
                   for f, da in ((1, 0), (0.8, 2.4), (0.8, -2.4))))
    return line(TRACK, width) + f'<path fill="{TRACK}" d="{head}"/>'


def neutron(cx, cy, r):
    return f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{NEUTRON}"/>'


def nucleus(cx, cy, r):
    """Seven nucleons: one in the middle and a ring of six, protons and neutrons alternating."""
    rn = r / 3
    pos = [(0, 0)] + [(2.05 * rn * math.cos(a), 2.05 * rn * math.sin(a))
                      for a in (math.pi / 3 * k + math.pi / 6 for k in range(6))]
    cols = [PROTON] + [NEUTRON if k % 2 else PROTON for k in range(6)]
    return "".join(f'<circle cx="{cx + dx:.1f}" cy="{cy + dy:.1f}" r="{rn:.1f}" fill="{c}"/>'
                   for (dx, dy), c in zip(pos, cols))


R = {"yamc": 23, "yani": 32}      # radius of the neutron and of the nucleus


def motif(kind, cx, cy, ex, s=1.0):
    """The particle at (cx,cy) and its horizontal track out to x=ex, all sized by s."""
    r = R[kind] * s
    if kind == "yamc":
        return track(cx + r + 10 * s, cy, ex, cy, 11 * s) + neutron(cx, cy, r)
    return track(cx + r + 10 * s, cy, ex, cy, 9 * s, wavy=True) + nucleus(cx, cy, r)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" width="{w:g}" height="{h:g}">\n'
            f"{body}\n</svg>\n")


def logo(kind):
    """The wordmark with the motif running right beneath the letters, so it covers none of them.
    yamc: a neutron under the middle of the Y flies to a nucleus under the middle of the word,
    which emits a gamma that ends under the middle of the C. yani: a nucleus under the middle
    of the word beta decays, sending an electron left to under the Y and a gamma right to
    under the I."""
    word, pad, gap = kind.upper(), 12, 14
    body, xs = letters(word, [BLUE, BLUE, ORANGE, ORANGE], pad, pad)
    w = xs[-1] + LETTERS[word[-1]][0] + pad
    rn, rz, re, mx = R["yamc"], R["yani"], 11, w / 2
    cy = pad + CAP + gap + rz                          # the nucleus is the biggest particle
    yx, lx = xs[0] + LETTERS["Y"][0] / 2, xs[-1] + LETTERS[word[-1]][0] / 2
    if kind == "yamc":
        body += track(yx + rn + 10, cy, mx - rz - 10, cy, 11) + neutron(yx, cy, rn)
    else:
        body += (track(mx - rz - 10, cy, yx + re + 3, cy, 11)
                 + f'<circle cx="{yx:g}" cy="{cy:g}" r="{re}" fill="{ELECTRON}"/>')
    return svg(w, cy + rz + pad, body + motif("yani", mx, cy, lx))


def favicon(kind):
    """Square icon: the Y with the particle and a short track under it, which still reads at 16 px."""
    s, m = 0.22, 8 / R[kind]                           # scale of the Y (196 x 200); particle radius 8
    body, _ = letters("Y", [BLUE], 2, 1, s)
    return svg(64, 64, body + motif(kind, 2 + 98 * s, 1 + CAP * s + 3 + 8, 63, m))


def main():
    here = Path(__file__).parent
    files = []
    for kind in ("yamc", "yani"):
        out = here / kind / "docs" / "assets"
        for name, text in (("logo", logo(kind)), ("favicon", favicon(kind))):
            (out / f"{name}.svg").write_text(text)
            files.append(out / f"{name}.svg")
    try:
        import cairosvg
    except ImportError:
        print("cairosvg not installed (pip install cairosvg): wrote the SVGs only")
        return
    for f in files:   # the logo at its own size, the favicon at 512 px
        cairosvg.svg2png(url=str(f), write_to=str(f.with_suffix(".png")),
                         output_height=512 if f.stem == "favicon" else None)
    print("wrote", ", ".join(str(f.relative_to(here)) for f in files), "and their PNGs")

if __name__ == "__main__":
    main()
