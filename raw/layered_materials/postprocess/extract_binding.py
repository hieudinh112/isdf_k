#!/usr/bin/env python3
"""Layered materials: rebuild the binding-energy tables from ../output.

Reads only ../output (one qcpbc output per deck in ../input). Writes the tables plot_layered_materials.ipynb reads,
each material's in a subfolder named after it (MoS2/, MoSe2/, WS2/, WSe2/):
  <MAT>/results_<sys>_<functional>.csv   binding curves; sys = mos2, ws2, mose2, wse2; functional = wb97mv, wb97xv,
                                         coach
  results_tmd_rsh_equilibrium.csv        wB97M-V / wB97X-V / COACH at the bulk vdW gap of all four (next to this script)
The k-mesh and basis convergence checks are in extract_convergence.py, which imports its code from this script.
E_b^CP = E_bi - 2 E_monog (monolayer + ghost layer), raw E_b = E_bi - 2 E_mono, 6 atoms (2 f.u.) per bilayer cell.
The distance column d_MM_A is the metal-metal distance between the layers. The run names carry the X-X gap d instead;
d_MM = d + the X-M-X layer thickness (LAYER_THICKNESS, the same in every deck of a material).
The two-stage decks (the VV10 functionals) give their energies from stage 2 and the no-VV10 E_b from stage 1.
Each table computes its numbers the way its original harvester in ~/thc_k_layer did (named in each function).
Needs only the Python standard library.
Usage: python3 extract_binding.py   (overwrites the csv files)"""
import csv, glob, math, os, re, sys

# ================================================================ parameters
# paths
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "output"))

# units
HA2MEV = 27211.386245988

# bilayer cell
NATOM = 6                               # atoms in the bilayer cell
A_LAT = {"mos2": 3.160, "mose2": 3.288, "ws2": 3.1532, "wse2": 3.282}    # in-plane lattice constant (A)
MATERIAL_DIR = {"mos2": "MoS2", "mose2": "MoSe2", "ws2": "WS2", "wse2": "WSe2"}
LAYER_THICKNESS = {"mos2": 3.172, "mose2": 3.3284, "ws2": 3.1424, "wse2": 3.3411}    # X-M-X (A): d_MM = d + this
# MoS2 and MoSe2: the He et al. (2014) structures of the wB97M-V/wB97X-V/COACH curves (2026-11-15). The MoS2 k-mesh
# and basis checks in ../output are on the earlier MoS2 structure, thickness 3.130.
AREA = {s: a ** 2 * math.sqrt(3) / 2 for s, a in A_LAT.items()}    # in-plane cell area (A^2)

# runs
VV10 = ("wb97mv", "wb97xv", "coach")    # two-stage functionals: stage 1 without VV10, stage 2 with it
# bulk vdW gap of each material, as the X-X gap of the run names (the tables give it as d_MM_A)
BULK_GAP = {"mos2": "2.973", "mose2": "3.122", "ws2": "3.019", "wse2": "3.139"}

# Outputs are named <tag>[_s<stage>]_<jobid>[_<MMDDhhmmss>].out; there is exactly one per (tag, stage).
NAME = re.compile(r"^(?P<tag>.+_(?:mono|bi_d\d+\.\d{3}|monog_d\d+\.\d{3}))(?:_s(?P<st>[12]))?_\d+(?:_\d{10})?\.out$")
RX_E = re.compile(r'^\s+\d+\s+(-\d+\.\d+)\s+\S+\s+Convergence criterion met', re.M)
RX_TERMS = [re.compile(r'E_VV10 = (-?\d+\.\d+)'), re.compile(r'D4 correction\s+Energy =\s+(-?\d+\.\d+)')]

# table columns
HEAD = ["d_MM_A", "E_bi_Ha", "E_monog_Ha", "E_mono_Ha"]     # every curve table starts with these
STAGE1_VV10 = ["EbCP_stage1_noVV10_meV_per_atom", "VV10_part_meV_per_atom"]
CURVE_COLS = HEAD + ["EbCP_meV_per_atom", "EbCP_meV_per_A2", "Eb_raw_meV_per_atom", "BSSE_meV_per_atom"]
CURVE_EXTRA_COLS = {"wb97mv": STAGE1_VV10, "wb97xv": STAGE1_VV10,
                    "coach": STAGE1_VV10 + ["D4_part_meV_per_atom", "EbCP_noD4_meV_per_atom"]}
RSH_COLS = ["system", "method", "d_MM_A", "area_A2", "E_bi_Ha", "E_monog_Ha", "E_mono_Ha", "EbCP_meV_per_atom",
            "EbCP_meV_per_A2", "Eb_raw_meV_per_atom", "BSSE_meV_per_atom"] + STAGE1_VV10 \
    + ["D4_part_meV_per_atom", "EbCP_noD4_meV_per_atom"]


# ================================================================ index of the outputs
OUTS = {}
for p in sorted(glob.glob(os.path.join(OUT, "**", "*.out"), recursive=True)):
    m = NAME.match(os.path.basename(p))
    if not m:
        sys.exit(f"unexpected output name: {p}")
    key = (m["tag"], int(m["st"]) if m["st"] else None)
    if key in OUTS:
        sys.exit(f"two outputs for {key}: {OUTS[key]}, {p}")
    OUTS[key] = p
TAGS = sorted({tag for tag, _ in OUTS})


# ================================================================ reading outputs
def last(rx, t):
    v = rx.findall(t)
    return float(v[-1]) if v else None


def energies(tag, st=None):
    """(E, E_VV10, E_D4) of a converged output: the energy of the iteration that met the convergence criterion and
    the last printed VV10 / D4 terms. All None if the output is missing or never converged."""
    p = OUTS.get((tag, st))
    t = open(p, errors="ignore").read() if p else ""
    if not RX_E.search(t):
        return None, None, None
    return tuple(last(rx, t) for rx in [RX_E] + RX_TERMS)


def deck(sysn, meth, basis="def2tzvp", k=8):
    """Deck prefix of a run: def2-TZVP, 8x8x1 by default (the production curves); XC grid SG-1 for PBE, SG-2 for the
    VV10 functionals."""
    return f"{sysn}_{meth}_{basis}_k{k}_g{2 if meth in VV10 else 1}"


def d_values(prefix):
    """The X-X gaps d (as in the run names) that have a bilayer output for this deck prefix."""
    return sorted({tag[len(prefix) + 5:] for tag in TAGS if tag.startswith(prefix + "_bi_d")}, key=float)


# ================================================================ binding energies
def cell(xb, xg, unit=HA2MEV):
    """xb - 2 xg per bilayer cell (meV by default), None if either is missing."""
    return None if xb is None or xg is None else (xb - 2 * xg) * unit


def per(x, n, digits=3):
    """x / n rounded, None if x is None."""
    return None if x is None else round(x / n, digits)


def point(P, dd, st=None):
    """Every quantity the binding tables report at X-X gap dd of deck prefix P (which starts with the system name),
    from stage st (2 for the VV10 functionals, whose stage 1 gives the E_b without VV10)."""
    sysn = P.split("_")[0]
    b, vb, d4b = energies(f"{P}_bi_d{dd}", st)
    g, vg, d4g = energies(f"{P}_monog_d{dd}", st)
    mono = energies(f"{P}_mono", st)[0]
    cp, raw = cell(b, g), cell(b, mono)
    q = dict(d_MM_A=round(float(dd) + LAYER_THICKNESS[sysn], 4), E_bi_Ha=b, E_monog_Ha=g, E_mono_Ha=mono,
             EbCP_meV_per_atom=per(cp, NATOM), Eb_raw_meV_per_atom=per(raw, NATOM),
             BSSE_meV_per_atom=per(None if raw is None or cp is None else raw - cp, NATOM),
             VV10_part_meV_per_atom=per(cell(vb, vg), NATOM), D4_part_meV_per_atom=per(cell(d4b, d4g), NATOM))
    q["EbCP_meV_per_A2"] = per(cp, AREA[sysn])
    if st == 2:
        q["EbCP_stage1_noVV10_meV_per_atom"] = per(cell(energies(f"{P}_bi_d{dd}", 1)[0],
                                                       energies(f"{P}_monog_d{dd}", 1)[0]), NATOM)
    # COACH's E_b without D4: the rounded D4 part subtracted
    d4 = q["D4_part_meV_per_atom"]
    q["EbCP_noD4_meV_per_atom"] = None if cp is None or d4 is None else round(cp / NATOM - d4, 3)
    return q


# ================================================================ writing tables
def write(name, rows, cols=None, sysn=None):
    """Write rows with columns cols (default: all) to <MAT>/name for system sysn, or next to this script."""
    path = os.path.join(HERE, MATERIAL_DIR[sysn] if sysn else "", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = cols or list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows({k: x[k] for k in cols} for x in rows)
    print(f"  {os.path.relpath(path, HERE):54s} {len(rows):3d} rows")

def curve(sysn, meth):
    """results_<sys>_<meth>.csv (harvest_tmd_curves.py): CP and raw E_b per atom and per area; stage-1 / VV10 / D4
    parts for the two-stage functionals."""
    P = deck(sysn, meth)
    st = 2 if meth in VV10 else None
    rows = [q for q in (point(P, dd, st) for dd in d_values(P)) if None not in (q["E_bi_Ha"], q["E_monog_Ha"])]
    write(f"results_{sysn}_{meth}.csv", rows, CURVE_COLS + CURVE_EXTRA_COLS.get(meth, []), sysn)


def rsh_equilibrium():
    """results_tmd_rsh_equilibrium.csv (harvest_tmd_rsh.py): wB97M-V, wB97X-V, COACH at the bulk vdW gap (BULK_GAP);
    E_b per atom and per area, stage-1 / VV10 / D4 parts, and the COACH E_b without D4 (D4 is geometry-only)."""
    rows = [dict(system=MATERIAL_DIR[s], method=m, area_A2=round(AREA[s], 4), **point(deck(s, m), dd, 2))
            for s, dd in BULK_GAP.items() for m in VV10]
    write("results_tmd_rsh_equilibrium.csv", rows, RSH_COLS)


# ================================================================ main
if __name__ == "__main__":
    print(f"{len(OUTS)} outputs in {OUT}")
    for s in MATERIAL_DIR:
        for meth in VV10:
            curve(s, meth)
    rsh_equilibrium()
