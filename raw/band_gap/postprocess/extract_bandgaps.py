#!/usr/bin/env python3
"""Extract the def2-QZVP band-gap tables from ../output (layout <stock|screened>/<material>/<functional>/*.out) into
    bandgaps_all_functionals_results.csv               (stock functionals)
    bandgaps_screened_RSH_wlr_1over_epsinf_results.csv  (w_lr = 1/eps_inf)
in this folder, with the columns COLS (+ eps_inf, w_lr in the screened table). Each row also carries the other fields
built in table(); adding one to COLS writes it. The def2-TZVP outputs in ../output/stock are skipped.
Conventions are those of ~/thc_k_bandgap/harvest_vv10.py, harvest_4solids.py and
screened_wb97mv/harvest.py:
  * Each run prints its band edges as ' VBM is at ...' and ' CBM is at ...'.
  * Direct gap: one run per cell carries both edges.
  * Indirect gap (C, Si; AlN/SiC at 5^3 and 7^3): gap = CBM of the _cbm run - VBM of the _vbm run.
    cycles is then "vbm/cbm", wall_s is their sum, and the other columns come from the _vbm run.
  * Two-stage functionals: values from the _s2 output. A one-stage tag that also has an _s2 output (the InP PBE0/HSE06
    read-restart rescues) is read from the _s2 output.
  * gap = round(cbm - vbm, 5), dev = round((cbm - vbm) - exp, 4) (unrounded gap, as in the original tables); cycles counts the printed SCF iterations (the converged one is
    printed twice, so it is one higher than the true count, as in the original tables).
Usage: python3 extract_bandgaps.py"""
import csv, os, re, glob

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output")
# material: prototype, a_cubic_A, gap_nature, exp gap used in the stock table, exp gap used in the screened table
MAT = {"C":    ("diamond",    3.567,  "indirect", 5.47, 5.47),
       "Si":   ("diamond",    5.43,   "indirect", 1.17, 1.17),
       "ZnS":  ("zincblende", 5.409,  "direct",   3.7,  3.7),
       "LiF":  ("rocksalt",   4.026,  "direct",   14.2, 14.2),
       "MgO":  ("rocksalt",   4.212,  "direct",   7.8,  7.8),
       "AlN":  ("zincblende", 4.38,   "indirect", "",   ""),
       "SiC":  ("zincblende", 4.358,  "indirect", "",   ""),
       "LiCl": ("rocksalt",   5.106,  "direct",   "",   "")}
# functional tag: label, func_kind, xc_grid, protocol
FUNC = {"pbe0":    ("PBE0",           "global hybrid",                    "SG-1", "1-stage"),
        "hse06":   ("HSE06",          "RSH (SR only)",                    "SG-1", "1-stage"),
        "wb97xv":  ("wB97X-V",        "RSH w_lr=1 +VV10",                 "SG-2", "2-stage"),
        "wb97mv":  ("wB97M-V",        "RSH w_lr=1 +VV10",                 "SG-2", "2-stage"),
        "coach":   ("COACH",          "RSH w_lr=1 +VV10",                 "SG-2", "2-stage"),
        "swb97xv": ("wB97X-V(1/eps)", "RSH w_lr=1/eps_inf +LR-PBE +VV10", "SG-2", "2-stage"),
        "swb97mv": ("wB97M-V(1/eps)", "RSH w_lr=1/eps_inf +LR-PBE +VV10", "SG-2", "2-stage"),
        "scoach":  ("COACH(1/eps)",   "RSH w_lr=1/eps_inf +LR-PBE +VV10", "SG-2", "2-stage")}
EPS = {"C": (5.7, 0.1754386), "Si": (11.9, 0.08403361), "ZnS": (5.13, 0.19493177), "LiF": (1.9, 0.52631579),
       "MgO": (2.96, 0.33783784), "InP": (9.61, 0.10405827), "LiCl": (2.7, 0.37037037)}   # eps_inf, w_lr = 1/eps_inf
BASIS = {"tzvp": "def2-TZVP", "qzvp": "def2-QZVP"}
NAME = re.compile(r"^(?:[a-z]+_)?(?P<func>[a-z0-9]+)_(?P<basis>tzvp|qzvp)_(?P<n>\d)\d\d(?:_(?P<edge>vbm|cbm))?"
                  r"(?:_s(?P<st>[12]))?_(?P<job>\d+)\.out$")
CYC_RE = re.compile(r"^ *\d+ +-\d+\.\d+ +[0-9.e+-]+")
COLS = ["material", "prototype", "functional", "mesh", "gap_eV", "exp_gap_eV"]


def parse(path):
    d = {"cycles": 0}
    for line in open(path, errors="replace"):
        if CYC_RE.match(line): d["cycles"] += 1
        elif line.startswith(" VBM is at"): d["vbm"] = float(line.split()[-2])
        elif line.startswith(" CBM is at"): d["cbm"] = float(line.split()[-2])
        elif "basis functions in the central unit cell" in line: d["nbsf"] = int(line.split()[2])
        elif line.startswith("Number of basis function for auxiliary basis:"): d["naux"] = int(line.split()[-1])
        elif line.startswith("Saved ") and "ISDF interpolation points" in line: d["nisdf"] = int(line.split()[1])
        elif line.startswith(" Final energy is"): d["E"] = line.split()[-1]
        elif "Total wall time for computing DFT XC:" in line: d["t_xc"] = float(line.split()[-3])
        elif "Total wall time for computing HF K" in line: d["t_k"] = float(line.split()[-3])
        elif line.startswith(" Total job time:"): d["wall"] = float(line.split()[-2])
        elif "not in Aufbau" in line: d["aufbau_bad"] = True
        elif "Maximum number of SCF cycles" in line: d["unconverged"] = True
    for k in ("vbm", "cbm", "nbsf", "naux", "nisdf", "E", "t_xc", "t_k", "wall"):
        if k not in d: raise ValueError(f"{path}: missing {k}")
    if d.get("aufbau_bad") or d.get("unconverged"): raise ValueError(f"{path}: not a valid converged Aufbau state")
    return d


def table(kind):
    runs = {}   # (material, func, basis, n) -> {edge: {stage: path}}
    for path in glob.glob(f"{OUT}/{kind}/*/*/*.out"):
        mat = path.split(os.sep)[-3]
        m = NAME.match(os.path.basename(path))
        if not m: raise ValueError(f"unexpected output name {path}")
        if m.group("basis") != "qzvp": continue
        st = int(m.group("st")) if m.group("st") else 1
        stages = runs.setdefault((mat, m.group("func"), m.group("basis"), int(m.group("n"))), {}) \
                     .setdefault(m.group("edge") or "", {})
        if st in stages: raise ValueError(f"two outputs of one run: {stages[st]} and {path}")
        stages[st] = path
    rows = []
    morder = list(MAT); forder = list(FUNC)
    for (mat, func, basis, n), edges in sorted(runs.items(), key=lambda kv: (morder.index(kv[0][0]), forder.index(kv[0][1]),
                                                                             kv[0][3])):
        last = lambda e: parse(edges[e][max(edges[e])])     # stage 2 when present
        proto, a, nature, exp_stock, exp_scr = MAT[mat]
        label, fkind, grid, protocol = FUNC[func]
        if protocol == "2-stage" and any(2 not in s for s in edges.values()):
            raise ValueError(f"{kind} {mat} {func} {n}^3: missing the _s2 output")
        exp = exp_scr if kind == "screened" else exp_stock
        if "vbm" in edges:
            v, c = last("vbm"), last("cbm")
            vbm, cbm, cycles, wall, main = v["vbm"], c["cbm"], f"{v['cycles']}/{c['cycles']}", round(v["wall"] + c["wall"], 2), v
        else:
            p = last("")
            vbm, cbm, cycles, wall, main = p["vbm"], p["cbm"], str(p["cycles"]), p["wall"], p
        gap = round(cbm - vbm, 5)
        r = dict(material=mat, prototype=proto, a_cubic_A=a, gap_nature=nature, functional=label, func_kind=fkind,
                 xc_grid=grid, protocol=protocol, basis=BASIS[basis], mesh=f"{n}^3", gap_eV=gap, exp_gap_eV=exp,
                 dev_eV="" if exp == "" else round((cbm - vbm) - exp, 4), vbm_eV=vbm, cbm_eV=cbm, E_tot_Ha=main["E"],
                 cycles=cycles, wall_s=wall, nbsf=main["nbsf"], naux=main["naux"], nisdf=main["nisdf"],
                 t_XC_s=main["t_xc"], t_K_s=main["t_k"])
        if kind == "screened":
            r["eps_inf"], r["w_lr"] = EPS[mat]
        rows.append(r)
    return rows


for kind, fname in (("stock", "bandgaps_all_functionals_results.csv"),
                    ("screened", "bandgaps_screened_RSH_wlr_1over_epsinf_results.csv")):
    rows = table(kind)
    cols = COLS + (["eps_inf", "w_lr"] if kind == "screened" else [])
    with open(os.path.join(HERE, fname), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"{fname}: {len(rows)} rows")
