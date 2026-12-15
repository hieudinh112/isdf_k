#!/usr/bin/env python3
"""Bench: exact-exchange initialization time and time per iteration for every code, from ../output.

Reads the outputs listed in RUNS and writes exx_timing_<system>.csv next to this script (one file per system), one row
per finished run. The exchange wall time of a 10-iteration SCF is T10 = init + 10 * per_iter. EXX_TIMING.md explains
each rule.
Usage: python3 extract_exx_timing.py   (overwrites exx_timing_si.csv and exx_timing_mgo_slab.csv)"""
import csv, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "output"))
COLS = ["code", "kmesh", "n", "nk", "init_s", "per_iter_s", "T10_s"]
SYSTEMS = ("si", "mgo_slab")
DONE = ("Thank you very much", "JOB DONE", "K_per_iter_s")  # qcpbc, QE, PySCF csv; outputs with none of these are skipped
OOK_SETUP = r"Initialization time for all-electron THC-oo-K takes ([\d.]+) seconds"
OOK_POT = r"\[OOK timing\] potential \(SR\+LR\) wall ([\d.]+) s"
OOK_CACHE_ON = "potential cached across SCF cycles"


def num(pat, s):
    return float(re.search(pat, s).group(1))


def hf_k(s):
    """qcpbc 'Total wall time for computing HF K (...): T s (builds)' ('HF exchange' for DF-K) -> (T, builds, nk)."""
    m = re.search(r"Total wall time for computing HF (?:K|exchange) \([^)]*\): ([\d.]+) s \((\d+)\)", s)
    return float(m.group(1)), int(m.group(2)), int(re.search(r"There are (\d+) k points", s).group(1))


def plain(*init_pats):
    """Parser for codes that set up before the SCF: init = sum of these timers; per_iter = exchange total / builds."""
    def parse(s):
        K, nb, nk = hf_k(s)
        return nk, sum(num(p, s) for p in init_pats), K / nb
    return parse


def ook(s):
    """oo-K initializes inside its first HF-K call, so the HF-K total contains the setup. With the potential cache
    on, the first build computes the aux potential once and the later builds reuse it: that potential is one-time
    work and goes into init."""
    K, nb, nk = hf_k(s)
    init = num(OOK_SETUP, s) + (num(OOK_POT, s) if OOK_CACHE_ON in s else 0.0)
    return nk, init, (K - init) / nb


def ook_cached_est(s):
    """Cache-off oo-K runs only (the cache needs more than the hard-coded 8 GB): the cost as if the potential were
    cached. P = first build's potential (M fit + dM), A = its accounted work (MPQ + dM); every build does the same work,
    so per_iter = as-run per build x (1 - P/A), and init = setup + the fit potential (computed once)."""
    if OOK_CACHE_ON in s:
        return None  # the measured row is already the cached case
    K, nb, nk = hf_k(s)
    setup, p_fit, p_dm = num(OOK_SETUP, s), num(OOK_POT, s), num(r"\[OOK dM\] potential\s+([\d.]+) s", s)
    mpq = re.search(r"\[OOK MPQ\] metric\+pinv ([\d.]+) s, AQX ([\d.]+) s, M assemble ([\d.]+) s", s).groups()
    acc = sum(map(float, mpq)) + num(r"\[OOK dM\] TOTAL accounted\s+([\d.]+) s", s)
    return nk, setup + p_fit, (K - setup) / nb * (1 - (p_fit + p_dm) / acc)


def qe_seconds(t):
    """pw.x clock strings: '635.40s', '1m 0.20s', '11m27.06s', '3h29m', '1d 2h 3m'."""
    m = re.fullmatch(r"\s*(?:(\d+)d)?\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?\s*", t)
    d, h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + sec


def qe(s):
    """One iteration = one outer EXX cycle (one ACE build). exx_maxstep = 1 leaves no gap between inner SCFs to time, so
    per_iter = rank 0's (exxinit + aceinit + vexxace) / N, N = exxinit calls. init = exx_grid + aceinit0."""
    clk = {name: (qe_seconds(wall), int(calls)) for name, wall, calls in
           re.findall(r"^\s+(\w+)\s+:\s+.+?CPU\s+(.+?)\s+WALL \(\s*(\d+) calls\)", s, re.M)}
    nk = int(re.search(r"number of k points=\s*(\d+)", s).group(1))
    init = clk["exx_grid"][0] + clk["aceinit0"][0]
    return nk, init, (clk["exxinit"][0] + clk["aceinit"][0] + clk["vexxace"][0]) / clk["exxinit"][1]


def pyscf(s):
    """init = t_df_build_s - t_cderi_load_s: the GDF build (mydf.build(), which writes the tensor to disk) without the one
    read into RAM; per_iter = K_per_iter_s, the script's one get_k call on the one-iteration density."""
    r = list(csv.DictReader(s.splitlines()))[-1]
    return int(r["nk"]), float(r["t_df_build_s"]) - float(r["t_cderi_load_s"]), float(r["K_per_iter_s"])


OCCRIK = plain(r"Time for computing cgto: ([\d.]+) s")
RUNS = [  # code, folder under ../output, k-mesh, file pattern, parser
    ("THC-DF-AO-K", "qcpbc/THC-DF-AO-K", "full", "{s}_cc-pvtz-full_k{n}_aok.out",
     plain(r"Initialization time for all-electron THC-AO-K takes ([\d.]+) seconds")),
    ("THC-DF-oo-K", "qcpbc/THC-DF-oo-K", "full", "{s}_cc-pvtz-full_k{n}_ook.out", ook),
    ("THC-DF-oo-K cached-pot est", "qcpbc/THC-DF-oo-K", "full", "{s}_cc-pvtz-full_k{n}_ook.out", ook_cached_est),
    ("DF-K", "qcpbc/DF-K", "full", "{s}_cc-pvtz_k{n}_mok.out",
     plain(  # the first block of DF integrals; the later 2e2c SR / 2e3c SR block is RI-J's
         r"Time for computing 2e2c integral and its inverse is ([\d.]+) s", r"Time for computing 2e3c SR integral is ([\d.]+) s",
         r"Time for computing 2e3c LR integral is ([\d.]+) s",
         r"Time for computing 2e3c FR integral with inverse metric is ([\d.]+) s")),
    ("occ-RI-K", "qcpbc/occ-RI-K_nosym", "full", "{s}_gth-cc-pvtz_k{n}_occrik.out", OCCRIK),
    ("occ-RI-K", "qcpbc/occ-RI-K", "symmetry", "{s}_gth-cc-pvtz_k{n}_occrik.out", OCCRIK),
    ("PySCF", "PySCF", "full", "{s}_cc-pvtz_k{n}.csv", pyscf),
    ("QE", "QE_nosym", "full", "{s}_ecut*_k{n}.out", qe),
    ("QE", "QE", "symmetry", "{s}_ecut*_k{n}.out", qe),
]


def rows(system):
    for n in range(1, 9):  # Si k1-k8, slab k1-k6
        for code, folder, kmesh, pat, parse in RUNS:
            hits = sorted(glob.glob(os.path.join(OUT, folder, pat.format(s=system, n=n))))
            s = open(hits[0]).read() if hits else ""
            r = parse(s) if any(d in s for d in DONE) else None  # unfinished: still running or died
            if r:
                nk, init, per = r
                yield [code, kmesh, n, nk, f"{init:.4f}", f"{per:.4f}", f"{init + 10 * per:.4f}"]


def main():
    for system in SYSTEMS:
        with open(os.path.join(HERE, f"exx_timing_{system}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows(rows(system))


if __name__ == "__main__":
    main()
