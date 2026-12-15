#!/usr/bin/env python3
"""Extract the EXX+RPA AA' (2H) binding curves of He, Hummer & Franchini, PRB 89, 075409 (2014), Fig. 2,
from the PDF's vector paths (no pixel digitizing).

How: pdftocairo -svg page 3 -> red dotted AA' polylines (their vertices are the data points; each one is
checked against a red triangle marker centroid, which drops the axis-clip vertices) -> d (M-M, A) and E
(meV per bilayer cell) from each panel's own major ticks.

Conventions found while extracting:
- Fig. 2 energies are per bilayer cell (2 f.u. = 6 atoms): the inset AB/AB' minima / 2 reproduce
  Table III E0 (meV/f.u.) for MoS2, MoSe2, WSe2.
- The main MoSe2 panel sits ~7 meV below its own inset (minimum at -7.2 instead of 0); every panel is
  re-referenced to its inset, whose AA' minimum is 0 as the caption states.
- E_bind(d) = E_fig(d) - 2 * Eb(Table III, meV/f.u.), i.e. relative to d(M-M) = 13 A, not infinity.
- X-X vdW gap = d(M-M) - b_XX (Table I).
Usage: extract_he2014_fig2.py   -> rpa_aap_curves.csv next to this script"""
import csv, json, math, os, re, subprocess, tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "PhysRevB.89.075409.pdf")
NS = "{http://www.w3.org/2000/svg}"
RED = "rgb(100%,0%,0%)"

# Table I (a, b_XX in A) and Table III (RPA AA' Eb in meV/f.u.)
A_LAT = {"MoS2": 3.160, "MoSe2": 3.288, "WS2": 3.153, "WSe2": 3.282}
B_XX = {"MoS2": 3.17, "MoSe2": 3.33, "WS2": 3.14, "WSe2": 3.34}
EB_FU = {"MoS2": 81.2, "MoSe2": 88.4, "WS2": 82.9, "WSe2": 89.9}

# Panel frames (x0, y0, x1, y1 in SVG pt) and calibration from the major ticks:
# x: (x_pt, d_A) pairs; y: (y_pt at 0 eV, y_pt at 1 eV) for the main panels, (y_pt at 0 meV, y_pt at 30 meV) for insets.
MAIN = {"MoS2": ((353.5, 518.39, 442.17, 597.21), (353.496, 5.0), (442.168, 10.0), 590.031, 518.387),
        "MoSe2": ((448.08, 518.39, 536.75, 597.21), (448.078, 5.0), (536.750, 10.0), 590.031, 518.387),
        "WS2": ((353.5, 603.12, 442.17, 681.93), (353.496, 5.0), (424.570, 9.0), 674.762, 603.117),
        "WSe2": ((448.08, 603.12, 536.75, 681.93), (448.078, 5.0), (536.750, 10.0), 674.762, 603.117)}
INSET = {"MoS2": ((396.85, 532.18, 436.26, 571.59), (396.848, 6.0), (436.258, 6.4), 565.953, 532.180),
         "MoSe2": ((491.43, 532.18, 530.84, 571.59), (501.281, 6.4), (520.984, 6.6), 565.953, 532.180),
         "WS2": ((396.85, 616.91, 436.26, 656.32), (396.848, 6.0), (436.258, 6.4), 650.684, 616.910),
         "WSe2": ((491.43, 616.91, 530.84, 656.32), (501.281, 6.4), (520.984, 6.6), 650.684, 616.910)}


def svg_paths(svg):
    root = ET.parse(svg).getroot()
    out = []

    def walk(el):
        for ch in el:
            if ch.tag == NS + "defs":
                continue
            if ch.tag != NS + "path":
                walk(ch); continue
            st, t = ch.get("style", ""), ch.get("transform")
            a, b, c, d, e, f = (tuple(float(v) for v in re.match(r"matrix\(([^)]*)\)", t).group(1).split(","))
                                if t else (1, 0, 0, 1, 0, 0))
            nums = [float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", ch.get("d", ""))]
            assert not re.search(r"[a-y]", re.sub(r"e-?\d", "", ch.get("d", ""))), "relative path commands"
            pts = [(a * x + c * y + e, b * x + d * y + f) for x, y in zip(nums[0::2], nums[1::2])]
            sty = dict(kv.split(":", 1) for kv in st.replace(" ", "").split(";") if ":" in kv)
            out.append(dict(stroke=sty.get("stroke"), fill=sty.get("fill"), dash="stroke-dasharray" in sty, pts=pts))
    walk(root)
    return out


def inside(p, f):
    return f[0] - 1 < p[0] < f[2] + 1 and f[1] - 1 < p[1] < f[3] + 1


def series(paths, frame, xa, xb, y0, y1, yspan, need_marker):
    line = [p for p in paths if p["stroke"] == RED and p["dash"] and len(p["pts"]) > 3
            and all(inside(q, frame) for q in p["pts"])]
    line = [max(line, key=lambda p: len(p["pts"]))]  # a main panel also contains its inset's short polyline
    marks = [(sum(x for x, _ in p["pts"][:3]) / 3, sum(y for _, y in p["pts"][:3]) / 3)
             for p in paths if p["fill"] == RED and p["stroke"] == "none" and len(p["pts"]) == 3]
    res = []
    for x, y in line[0]["pts"]:
        if need_marker and min(abs(mx - x) + abs(my - y) for mx, my in marks) > 0.05:
            continue  # clip vertex at the frame, not a data point
        d = xa[1] + (x - xa[0]) * (xb[1] - xa[1]) / (xb[0] - xa[0])
        res.append((d, (y0 - y) * yspan / (y0 - y1)))
    return res


def main():
    with tempfile.TemporaryDirectory() as tmp:
        svg = os.path.join(tmp, "p3.svg")
        subprocess.run(["pdftocairo", "-svg", "-f", "3", "-l", "3", PDF, svg], check=True)
        paths = svg_paths(svg)
    rows = []
    for m in MAIN:
        main_pts = series(paths, *MAIN[m], 1000.0, True)        # meV per cell
        ins_pts = series(paths, *INSET[m], 30.0, False)         # meV per cell, inset frame vertices kept
        pairs = [(ei, em) for di, ei in ins_pts for dm, em in main_pts if abs(di - dm) < 0.01]
        shift = sum(ei - em for ei, em in pairs) / len(pairs)
        area = A_LAT[m] ** 2 * math.sqrt(3) / 2
        print(f"{m}: {len(main_pts)} points, d(M-M) {main_pts[0][0]:.3f}-{main_pts[-1][0]:.3f} A, "
              f"inset re-reference {shift:+.2f} meV/cell over {len(pairs)} shared points")
        for d, e in main_pts:
            e_fig = e + shift
            e_bind = e_fig - 2 * EB_FU[m]
            rows.append(dict(material=m, d_MM_A=round(d, 4), gap_XX_A=round(d - B_XX[m], 4),
                             E_fig_meV_per_cell=round(e_fig, 3), Eb_meV_per_atom=round(e_bind / 6, 3),
                             Eb_meV_per_A2=round(e_bind / area, 3)))
    out = os.path.join(HERE, "rpa_aap_curves.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
