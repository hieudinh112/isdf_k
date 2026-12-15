#!/usr/bin/env python3
"""Rebuild the THC accuracy and timing tables from ../output.

    python3 extract_accuracy_timing.py      # (over)writes the 11 csv files next to this script

Each table keeps the file name, columns, row order, number formats and line endings of the table its notebook reads
(see README.md), and computes every value the way that table's original harvester did. Only ../output is read, so
each table holds the rows the notebook plots; rows of the originals that the notebook filters out have no output here.
The exception is the sc333 AO-K rows: the table holds them, and the notebook's cell_set leaves them off the figure.
The one value the logs do not print is the node of the basis-scan jobs (NODE below).
"""
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "output"))
ALG = {"aok": "THC-AO-K", "ook": "THC-oo-K"}


def write(name, header, rows, eol):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


# ---------------------------------------------------------------- accuracy (plot_accuracy.ipynb)
# Every accuracy output is a composite: job 1 is the PBE guess, job 2 the HF result. The energy is job 2's last SCF line.
TR = re.compile(r"^ +(\d+) +(-\d+\.\d+) +([0-9.e+-]+)(.*)$")


def job2(path):
    """Job 2 of a composite output, read as the campaign harvesters read it."""
    jobs, cur = [], []
    for l in open(path, errors="replace"):
        m = TR.match(l.rstrip("\n"))
        if not m:
            continue
        if m.group(1) == "1" and cur:
            jobs.append(cur)
            cur = []
        cur.append(m)
    if cur:
        jobs.append(cur)
    if len(jobs) < 2:
        raise SystemExit(f"{path}: no job-2 SCF")
    last = jobs[1][-1]
    txt = open(path, errors="replace").read()
    conv = "yes" if "Convergence criterion met" in last.group(4) else (
        "no" if "Maximum number of SCF cycles" in txt else "INCOMPLETE")
    g = lambda pat: (re.search(pat, txt) or [None, None])[1]
    return dict(E=float(last.group(2)), conv=conv, nisdf=g(r"ninterp \(nisdf\) = (\d+)"),
                ngrid=g(r"There are (\d+) atom-centered grid points for THC-K"),
                isdf_c=g(r"(?m)^ isdf_c (\d+)"), basis=g(r"(?m)^ basis = (\S+)"),
                mesh=g(r"(?m)^ mp_mesh = \[([\d,]+)\]"))


def errs(E, Eref, nat):
    d = E - Eref
    return [f"{E:.10f}", f"{Eref:.10f}", f"{d:+.3e}", f"{d / nat * 1e6:+.2f}"]


def primitive(folder, alg):
    """Primitive-cell scans, as harvest.sh in ~/thc_k_cisdf/{Si_thc_ook,Si_thc_ao,AlN,AlN_thc_ao_k} read them."""
    rows = []
    for cell in sorted(glob.glob(os.path.join(OUT, folder, "*/"))):
        name = os.path.basename(cell.rstrip("/"))
        system = "si" if name.startswith("si_") else "aln"
        core = name[3:] if system == "si" else name
        grid = "99000590" if core.endswith("_g99") else "72000302"
        basis, mesh = core.replace("_g99", "").rsplit("_", 1)
        ref = job2(cell + "ref.out")
        for f in sorted(glob.glob(cell + f"{alg}_c*.out"), key=lambda s: int(re.search(rf"{alg}_c(\d+)", s).group(1))):
            c = re.search(rf"{alg}_c(\d+)", f).group(1)
            rows.append(dict(system=system, basis=basis, mesh=mesh, grid=grid, cisdf=c, r=job2(f), ref=ref))
    return rows


def si_ook():
    rows = [["Si", "THC-oo-K", x["basis"], x["mesh"], x["grid"], x["cisdf"],
             x["r"]["nisdf"]] + errs(x["r"]["E"], x["ref"]["E"], 2) for x in primitive("Si_THC-oo-K", "ook")]
    write("Si_THC-oo-K_results.csv",
          "material,algorithm,basis,mesh,grid,cisdf,nisdf,E_ook,E_mok,err_vs_mok,err_uHa_per_atom".split(","), rows,
          "\r\n")


def si_aok():
    rows = [["Si", "THC-AO-K", x["basis"], x["mesh"], x["grid"], x["cisdf"],
             x["r"]["nisdf"]] + errs(x["r"]["E"], x["ref"]["E"], 2) for x in primitive("Si_THC-AO-K", "aok")]
    write("Si_THC-AO-K_results.csv",
          "material,algorithm,basis,mesh,grid,cisdf,nisdf,E_aok,E_mok,err_vs_mok,err_uHa_per_atom".split(","), rows,
          "\n")


def aln_ook():
    rows = [["AlN" if x["system"] == "aln" else "Si", "THC-oo-K", x["basis"], x["mesh"], x["grid"], x["cisdf"],
             x["r"]["nisdf"]] + errs(x["r"]["E"], x["ref"]["E"], 2) for x in primitive("AlN_THC-oo-K", "ook")]
    write("AlN_THC-oo-K_results.csv",
          "material,algorithm,basis,mesh,grid,cisdf,nisdf,E_ook,E_mok,err_vs_mok,err_uHa_per_atom".split(","), rows,
          "\r\n")


def aln_aok():
    rows = [["AlN" if x["system"] == "aln" else "Si", "THC-AO-K", x["basis"], x["mesh"], x["grid"], x["cisdf"],
             x["r"]["nisdf"]] + errs(x["r"]["E"], x["ref"]["E"], 2) for x in primitive("AlN_THC-AO-K", "aok")]
    write("AlN_THC-AO-K_results.csv",
          "material,algorithm,basis,mesh,grid,cisdf,nisdf,E_aok,E_mok,err_vs_mok,err_uHa_per_atom".split(","), rows,
          "\r\n")


def grid_screening():
    """Grid sweep, as ~/thc_k_grid_sweep/harvest.sh read it; grid code = n_radial * 1e6 + n_angular."""
    d = os.path.join(OUT, "grid_screening")
    ref = job2(os.path.join(d, "ref.out"))
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*_g*.out"))):
        alg, grid = re.search(r"(ook|aok)_g(\d+)\.out", f).groups()
        r = job2(f)
        rows.append(["Si", ALG[alg], r["basis"], r["mesh"].replace(",", ""), grid,
                     r["ngrid"], r["isdf_c"], r["nisdf"]] + errs(r["E"], ref["E"], 2))
    write("grid_screening.csv",
          "material,algorithm,basis,mesh,grid,ngrid,cisdf,nisdf,E_thc,"
          "E_mok,err_vs_mok,err_uHa_per_atom".split(","), rows, "\n")


SC_HEADER = ("material,algorithm,system,basis,mesh,grid,cisdf,nisdf,"
             "E_thc,E_mok,err_vs_mok,err_uHa_per_atom,natoms,nbsf").split(",")
NBSF = {2: 36, 16: 288, 54: 972}


def supercell(cells, mesh, system, prefix):
    """Supercell scans, as harvest_clean.sh / harvest_sc222_k222_bigmem.sh read them, then split per algorithm and
    given nbsf by make_clean_csvs.py / make_k222_csvs.py (converged rows only).
    <alg>_c<c>.out (binary of 2026-08-30) and <alg>_c<c>_int32fix.out (binary of 2026-09-05) are each their own row,
    never a replacement."""
    rows = []
    for cell, nat in cells:
        ref = job2(os.path.join(cell, "ref.out"))
        for alg in ("aok", "ook"):
            cs = sorted({int(re.search(r"_c(\d+)", s).group(1)) for s in glob.glob(os.path.join(cell, f"{alg}_c*.out"))})
            for c in cs:
                for f in (f"{alg}_c{c}.out", f"{alg}_c{c}_int32fix.out"):
                    f = os.path.join(cell, f)
                    if not os.path.exists(f):
                        continue
                    r = job2(f)
                    if r["conv"] != "yes":
                        continue
                    rows.append(["Si", ALG[alg], system(cell), "def2-svp", mesh, "72000302", c, r["nisdf"]]
                                + errs(r["E"], ref["E"], nat) + [nat, NBSF[nat]])
    for alg in ("THC-AO-K", "THC-oo-K"):
        write(f"{prefix}_{alg}_results.csv", SC_HEADER, [r for r in rows if r[1] == alg], "\n")


def supercell_gamma():
    d = os.path.join(OUT, "Si_supercell")
    cells = [(os.path.join(d, sc), nat) for sc, nat in (("sc111", 2), ("sc222", 16), ("sc333", 54))]
    supercell(cells, "111", lambda cell: "si_" + os.path.basename(cell), "Si-supercell")


def supercell_k222():
    cells = [(os.path.join(OUT, "Si_supercell_k222"), 16)]
    supercell(cells, "222", lambda cell: "si_sc222_k222", "Si-sc222-k222")


# ---------------------------------------------------------------- timing (plot_timing.ipynb)
NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
AGG = re.compile(r'^\s*Total wall time for computing (.+?):\s+(' + NUM + r')\s+s\s+\((\d+)\)\s*$', re.M)
MAXCYC = "Maximum number of SCF cycles reached!"


def kmesh_runtime(nbuild=10):
    """aok_vs_ook_runtime.csv, as ~/thc_k_scaling/extract.py (timing.csv, ook_builds.csv) and make_runtime_csv.py
    compute it. extract.py wrote its tables with 4 decimals and make_runtime_csv.py read them back, so every value
    passes through that rounding here too."""
    r4 = lambda v: float(f"{v:.4f}")
    S1 = re.compile(r'^\s*\[OOK timing\]\s+(.+?)\s+wall\s+(' + NUM + r')\s+s\s+\((' + NUM + r')%\)\s+cpu\s+(' + NUM
                    + r')\s+s\s+cores\s+(' + NUM + r')\s+par_eff\s+(' + NUM + r')\s*$')
    S2 = re.compile(r'^\s*\[OOK dM\]\s+(.+?)\s+(' + NUM + r')\s+s(?:\s+\((' + NUM + r')%\))?\s*$')
    slug = lambda s: re.sub(r'[^a-z0-9]+', '_', s.replace('^', '').replace('+', ' plus ').replace('|', ' ')
                            .replace('=', ' ').lower()).strip('_')
    timing, builds = {}, {}
    for alg, folder in (("thc_aok", "THC-DF-AO-K"), ("thc_ook", "THC-DF-oo-K")):
        for mesh in ("111", "222", "333", "444", "555", "666"):
            text = open(os.path.join(OUT, "kmesh_scaling", folder, f"si_qz_{alg}_k{mesh}.log"), errors="ignore").read()
            k_agg = [a for a in AGG.findall(text) if a[0].startswith(('HF K', 'HF exchange'))][-1]
            k_total, ncalls = float(k_agg[1]), int(k_agg[2])
            init = float(re.findall(r'Initialization time for all-electron THC-(?:AO|oo)-K takes\s+(' + NUM
                                    + r')\s+seconds', text)[-1])
            off = re.findall(r'\[OOK cache\]\s+potential cache DISABLED: needs\s+(' + NUM + r')\s+GB', text)
            on = re.findall(r'\[OOK cache\]\s+potential cached across SCF cycles:\s+(' + NUM + r')\s+GB', text)
            timing[(f"k{mesh}", folder)] = dict(
                n_k=str(int(mesh[0]) ** 3), status="OK_MAXCYCLE" if MAXCYC in text else "NOT_OK",
                nisdf=re.findall(r'ninterp \(nisdf\) = (\d+)', text)[-1], ncalls=ncalls, setup_s=r4(init),
                k_per_build_s=r4(k_total / ncalls if alg == "thc_aok" else (k_total - init) / ncalls),
                ook_cache="off" if off else ("on" if on else ""),
                ook_cache_GB=f"{float((off or on)[-1]):.4f}" if (off or on) else "")
            if alg != "thc_ook":
                continue
            # one record per K build; a record closes at '[OOK dM] TOTAL accounted'
            bl, cur = [], None
            for ln in text.splitlines():
                m1, m2 = S1.match(ln), S2.match(ln)
                if m1:
                    cur = cur or {}
                    cur[f"M_{slug(m1.group(1))}"] = r4(float(m1.group(2)))
                elif m2:
                    cur = cur or {}
                    cur[f"dM_{slug(m2.group(1))}"] = r4(float(m2.group(2)))
                    if slug(m2.group(1)) == "total_accounted":
                        bl.append(cur)
                        cur = None
            builds[f"k{mesh}"] = bl

    n, rows = nbuild, []
    for mesh in sorted({m for m, _ in timing}, key=lambda m: int(m[1:])):
        ao, oo, ob = timing[(mesh, "THC-DF-AO-K")], timing[(mesh, "THC-DF-oo-K")], builds[mesh]
        if 'OK' not in ao['status'] or 'OK' not in oo['status']:
            raise SystemExit(f"{mesh}: run did not stop on '{MAXCYC}'")
        ai, ab = ao['setup_s'], ao['k_per_build_s']
        oi, asrun, nc = oo['setup_s'], oo['k_per_build_s'], oo['ncalls']
        cached = oo['ook_cache'] == 'on'
        cache_tot = sum(b['M_potential_sr_plus_lr'] + b['M_weight_fold'] + b['dM_potential'] for b in ob)
        excl = asrun - cache_tot / nc
        fill = ob[0]['M_potential_sr_plus_lr'] + ob[0]['M_weight_fold']
        ao_tot = ai + n * ab
        oo_cache = oi + fill + n * excl
        oo_asrun = oo_cache if cached else oi + n * asrun
        be_c = (ai - oi - fill) / (excl - ab) if excl > ab else None
        be_as = be_c if cached else ((ai - oi) / (asrun - ab) if asrun > ab else None)
        rows.append({
            'mesh': mesh, 'n_k': oo['n_k'],
            'aok_nisdf': ao['nisdf'], 'ook_nisdf': oo['nisdf'],
            'aok_init_s': ai, 'aok_per_build_s': ab, f'aok_init_plus_{n}_builds_s': ao_tot,
            'ook_init_s': oi, 'ook_cache': oo['ook_cache'], 'ook_cache_need_GB': oo['ook_cache_GB'],
            'ook_per_build_as_run_s': asrun, 'ook_cache_time_per_build_s': cache_tot / nc,
            'ook_per_build_minus_cache_s': excl, 'ook_cache_fill_once_s': fill,
            f'ook_init_plus_{n}_builds_as_run_s': oo_asrun,
            f'ook_init_plus_{n}_builds_cache_on_s': oo_cache,
            'ook_cache_on_is_estimate': 'no' if cached else 'yes',
            f'aok_over_ook_{n}_builds_as_run': ao_tot / oo_asrun,
            f'aok_over_ook_{n}_builds_cache_on': ao_tot / oo_cache,
            'breakeven_builds_as_run': be_as, 'breakeven_builds_cache_on': be_c,
            'k_builds_measured': nc,
        })

    nd = {'per_build': 4, '_over_': 3, 'breakeven': 1}

    def fmt(k, v):
        if not isinstance(v, float):
            return '' if v is None else v
        return f'{v:.{next((d for s, d in nd.items() if s in k), 2)}f}'
    write("aok_vs_ook_runtime.csv", list(rows[0]), [[fmt(k, v) for k, v in r.items()] for r in rows], "\r\n")


# The logs do not print the node; it is in each job's stamp_<job>/provenance.txt in ~/thc_k_basis/out/main.
NODE = {"51236819": "holy8a26501", "51244680": "holy8a26501"}


def basis_per_iter():
    """per_iter_k666_c15.csv, as ~/thc_k_basis/extract_per_iter.py computes it (there: per_iter_k666.csv).
    oo-K runs its one-time init inside its first K build, so its as-run per build is (K total - init) / ncalls, and
    per_iter_s further leaves out the sn-potential rebuild ([OOK timing] + [OOK dM] potential walls / ncalls)."""
    def one(pat, txt, what):
        m = re.findall(pat, txt)
        if len(m) != 1:
            raise SystemExit(f"{what}: expected 1 match of {pat!r}, got {len(m)}")
        return m[0]

    rows = []
    for log in sorted(glob.glob(os.path.join(OUT, "basis_scaling", "*", "si_*_k666.log"))):
        what = os.path.basename(log)
        basis, alg = re.match(r"si_([a-z]+)_(thc_aok|thc_ook)_k666\.log$", what).groups()
        txt = open(log).read()
        if MAXCYC not in txt:
            raise SystemExit(f"{what}: run did not stop on '{MAXCYC}'")
        job = one(r"(?m)^ Scratch folder: \S+_(\d+)$", txt, what)
        k_total, ncalls = one(r"Total wall time for computing HF K \(THC[^)]*\): ([\d.]+) s \((\d+)\)", txt, what)
        k_total, ncalls = float(k_total), int(ncalls)
        init = float(one(r"Initialization time for all-electron THC-(?:AO|oo)-K takes ([\d.]+) seconds", txt, what))
        nk, nbsf, nisdf = map(int, one(r"nk = (\d+), nbsf = (\d+), ninterp \(nisdf\) = (\d+)", txt, what))
        mesh = one(r"Monkhorst-Pack mesh is \[([\d, ]+)\]", txt, what)
        kmesh = "x".join(s.strip() for s in mesh.split(","))
        if alg == "thc_ook":
            pm = [float(x) for x in re.findall(r"\[OOK timing\] potential \(SR\+LR\) wall ([\d.]+) s", txt)]
            pd = [float(x) for x in re.findall(r"\[OOK dM\] potential\s+([\d.]+) s", txt)]
            if len(pm) != ncalls or len(pd) != ncalls:
                raise SystemExit(f"{what}: {len(pm)} M / {len(pd)} dM potential blocks for {ncalls} builds")
            as_run = (k_total - init) / ncalls
            pot = (sum(pm) + sum(pd)) / ncalls
            cache = "off" if "potential cache DISABLED" in txt else "on"
        else:
            as_run, pot, cache = k_total / ncalls, 0.0, ""
        rows.append({
            "algorithm": {"thc_aok": "THC-DF-AO-K", "thc_ook": "THC-DF-oo-K"}[alg], "basis": "def2-" + basis.upper(),
            "nbsf": nbsf, "kmesh": kmesh, "nk": nk, "nisdf": nisdf,
            "per_iter_s": f"{as_run - pot:.3f}", "per_iter_as_run_s": f"{as_run:.3f}",
            "sn_potential_per_iter_s": f"{pot:.3f}", "sn_cache": cache, "init_s": f"{init:.2f}",
            "k_total_s": f"{k_total:.2f}", "ncalls": ncalls, "job": job, "node": NODE[job],
        })
    rows.sort(key=lambda d: (d["algorithm"], d["nbsf"]))
    write("per_iter_k666_c15.csv", list(rows[0]), [list(r.values()) for r in rows], "\r\n")


if __name__ == "__main__":
    si_ook()
    si_aok()
    aln_ook()
    aln_aok()
    grid_screening()
    supercell_gamma()
    supercell_k222()
    kmesh_runtime()
    basis_per_iter()
