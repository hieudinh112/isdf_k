#!/usr/bin/env python3
"""Bench side scans of 2026-10-15, extracted from their netscratch outputs and plotted.

1. THC omega scan (k1, cc-pVTZ-full + AutoAux, 2 SCF cycles = 4 exchange builds, holy8a26102, 32 threads):
   thc_omega_scan.csv and thc_omega_scan.{pdf,png}: T10 = t_init + 10 t_iter against omega for THC-DF-AO-K and THC-DF-oo-K.
   Same rules as exx_timing_<system>.csv: AO-K t_iter = HF-K / builds; oo-K sets up inside its first HF-K call, so
   t_iter = (HF-K - t_init) / builds.
2. Cutoff convergence (k1 HF, GTH-HF-REV; full SCF; QE pw.x 7.6 default ecutfock, qcpbc GPW occ-RI-K gth-cc-pvtz):
   cutoff_scan.csv and cutoff_convergence.{pdf,png}: |E(cutoff) - E(highest cutoff)| per atom. Vertical lines mark the bench
   cutoffs (QE: Si 100 Ry, slab 400 Ry; qcpbc: Si 1000 eV, slab 2500 eV). Slab Mg q2 is the bench pseudopotential; q10 is
   the small-core Mg the user decided against. Cutoffs whose energy equals the reference to all printed digits are not
   drawn (Si qcpbc from 1000 eV).
Writes the CSVs into convergence_test/ and the figures into ~/isdf_k/figs/bench/.
Usage: MPLCONFIGDIR=<local dir> ~/.conda/envs/pyqcpbc/bin/python plot_scans.py"""
import csv
import glob
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

HERE = Path(__file__).resolve().parent / "convergence_test"
FIGS = Path("/n/home02/hieudinh/isdf_k/figs/bench")
plt.rcParams["font.family"] = "Nimbus Roman"
plt.rcParams["text.usetex"] = True
fs, ms, lw = 20, 8, 2.0
INK, INK2 = "#0b0b0b", "#52514e"

NS = "/n/netscratch/joonholee_lab/Lab/hieudinh/isdf_k_bench"
OMEGA = f"{NS}/thc_omega_scan_20261015/out"
CONV = f"{NS}/conv_scan_20261015"
COL = {"THC-DF-AO-K": "#008300", "THC-DF-oo-K": "#e34948", "occ-RI-K": "#6250d6"}
NAT = {"si": 2, "slab_q2": 8, "slab_q10": 8}  # atoms per cell of each cutoff series


def omega_rows():
    rows = []
    for p in sorted(glob.glob(f"{OMEGA}/*_k1_*_w*.out")):
        tag = Path(p).stem
        sys_ = "si" if tag.startswith("si_") else "mgo_slab"
        alg = "THC-DF-AO-K" if "_aok_" in tag else "THC-DF-oo-K"
        w = float(tag.rsplit("_w", 1)[1])
        s = open(p).read()
        init = float(re.search(r"Initialization time for all-electron THC-\S+ takes ([\d.]+) seconds", s).group(1))
        k = re.search(r"Total wall time for computing HF K \([^)]*\): ([\d.]+) s \((\d+)\)", s)
        K, nb = float(k.group(1)), int(k.group(2))
        per = (K - init) / nb if alg == "THC-DF-oo-K" else K / nb
        rows.append(dict(system=sys_, code=alg, omega=w, init_s=init, per_iter_s=per, builds=nb, T10_s=init + 10 * per, source=p))
    return rows


def conv_rows():
    rows = []
    for p in glob.glob(f"{CONV}/qcpbc/*_kc*.out"):
        ser, cut = Path(p).stem.rsplit("_kc", 1)
        E = re.findall(r"Final energy is (-?\d+\.\d+)", open(p).read())[-1]
        rows.append(dict(code="qcpbc GPW occ-RI-K", series=ser, cutoff=float(cut), unit="eV", E_Ha=float(E), source=p))
    for p in glob.glob(f"{CONV}/qe/*_ec*.out"):
        tag = Path(p).stem
        if "fock" in tag or "_k2_" in tag:  # same folder: runs with ecutfock set, and k2 runs
            continue
        ser, cut = tag.rsplit("_ec", 1)
        E = re.findall(r"^!!\s+total energy\s+=\s+(-?\d+\.\d+) Ry", open(p).read(), re.M)[-1]
        rows.append(dict(code="QE", series=ser, cutoff=float(cut), unit="Ry", E_Ha=float(E) / 2, source=p))
    for code in ("qcpbc GPW occ-RI-K", "QE"):
        for ser in NAT:
            mine = sorted((r for r in rows if r["code"] == code and r["series"] == ser), key=lambda r: r["cutoff"])
            ref = mine[-1]
            for r in mine:
                r["ref_cutoff"] = ref["cutoff"]
                r["dE_mHa_per_atom"] = (r["E_Ha"] - ref["E_Ha"]) / NAT[ser] * 1e3
    return sorted(rows, key=lambda r: (r["code"], r["series"], r["cutoff"]))


def write_csv(rows, name):
    with open(HERE / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{stem}.{ext}", dpi=300, bbox_inches="tight")


def style_axes(a, xlabel, panel_label):
    """What both figures share: log y, no minor x ticks, inward ticks, x label, label in the panel corner."""
    a.set_yscale("log")
    a.xaxis.set_minor_locator(ticker.NullLocator())
    a.tick_params(axis="both", which="both", direction="in", labelsize=fs, colors=INK)
    a.tick_params(axis="both", which="major", length=5, width=1.5)
    a.tick_params(axis="both", which="minor", length=2.5, width=0.75)
    a.tick_params(axis="x", which="major", pad=8)
    a.set_xlabel(xlabel, size=fs, color=INK)
    a.text(0.96, 0.94, panel_label, transform=a.transAxes, ha="right", va="top", size=fs * 0.9, color=INK2)


def plot_omega(rows):
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5.5))
    for a, (sys_, lab) in zip(axes, (("si", "Si, $k = 1$"), ("mgo_slab", "MgO(001) slab, $k = 1$"))):
        for code, mk in (("THC-DF-AO-K", "s"), ("THC-DF-oo-K", "^")):
            use = sorted((r for r in rows if r["system"] == sys_ and r["code"] == code), key=lambda r: r["omega"])
            x, y = [r["omega"] for r in use], [r["T10_s"] for r in use]
            a.plot(x, y, color=COL[code], linewidth=lw, marker=mk, markersize=ms, markeredgecolor="white",
                   markeredgewidth=1.0, label=code)
            best = min(use, key=lambda r: r["T10_s"])
            a.plot([best["omega"]], [best["T10_s"]], marker="o", markersize=ms * 2.1, markerfacecolor="none",
                   markeredgecolor=COL[code], markeredgewidth=1.5, linestyle="none")
        style_axes(a, r"$\omega$ (bohr$^{-1}$)", lab)
        a.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1, 2, 5)))   # the slab range holds no decade
        a.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        a.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=(3, 4, 6, 7, 8, 9)))
        a.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
        a.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        a.set_xlim(0.05, 0.75)
    axes[0].set_ylabel(r"Exchange wall time, $t_{\rm init} + 10\,t_{\rm iter}$ (s)", size=fs, color=INK)
    axes[0].legend(loc="lower left", fontsize=fs * 0.75, frameon=False)
    fig.tight_layout()
    save(fig, "thc_omega_scan")


def plot_conv(rows):
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5.5))
    look = {"si": ("Si", COL["THC-DF-AO-K"], "s"), "slab_q2": ("MgO slab, Mg q2 (bench)", COL["occ-RI-K"], "h"),
            "slab_q10": ("MgO slab, Mg q10", COL["THC-DF-oo-K"], "^")}
    bench = {"QE": {"si": 100, "slab_q2": 400}, "qcpbc GPW occ-RI-K": {"si": 1000, "slab_q2": 2500}}
    for a, (code, xlab, title) in zip(axes, (("QE", r"ecutwfc (Ry)", "QE (plane waves)"),
                                             ("qcpbc GPW occ-RI-K", r"kecut (eV)", "qcpbc GPW, gth-cc-pVTZ"))):
        for ser, (lab, col, mk) in look.items():
            # an energy equal to the reference to all printed digits has no point on a log axis (Si qcpbc >= 1000 eV)
            use = [r for r in rows if r["code"] == code and r["series"] == ser and r["dE_mHa_per_atom"] != 0]
            x = [r["cutoff"] for r in use]
            y = [abs(r["dE_mHa_per_atom"]) for r in use]
            a.plot(x, y, color=col, linewidth=lw, marker=mk, markersize=ms, markeredgecolor="white", markeredgewidth=1.0,
                   label=lab)
            if ser in bench[code]:
                a.axvline(bench[code][ser], color=col, linestyle=":", linewidth=1.5)
        style_axes(a, xlab, title)
        a.yaxis.set_major_locator(ticker.LogLocator(base=10.0))
        a.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
        a.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=range(2, 10)))
        a.yaxis.set_minor_formatter(ticker.NullFormatter())
    axes[1].text(0.08, 0.05, "Si from 1000 eV: equal to 4000 eV\nto all printed digits ($10^{-10}$ Ha)",
                 transform=axes[1].transAxes, ha="left", va="bottom", size=fs * 0.6, color=INK2)
    axes[0].set_ylabel(r"$|E - E_{\rm ref}|$ (mHa/atom)", size=fs, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=fs * 0.75, frameon=False)
    save(fig, "cutoff_convergence")


def main():
    om = omega_rows()
    write_csv(om, "thc_omega_scan.csv")
    plot_omega(om)
    cv = conv_rows()
    write_csv(cv, "cutoff_scan.csv")
    plot_conv(cv)


if __name__ == "__main__":
    main()
