#!/usr/bin/env python3
"""Layered materials: the k-mesh and basis-set convergence checks, rebuilt from ../output.

For WS2, with wB97M-V, wB97X-V and COACH, at one distance (X-X gap 3.125 in the run names; d_MM_A 6.2674), it writes,
in the subfolder WS2/:
  WS2/results_ws2_kmesh.csv   k-mesh 7x7x1 / 8x8x1 / 9x9x1 at def2-TZVP                 (harvest_mos2_kmesh.py)
  WS2/results_ws2_basis.csv   def2-TZVP / def2-QZVP at 8x8x1, with the BSSE               (harvest_mos2_basis.py)
def2-TZVP and 8x8x1 are the settings of the binding curves, and that entry is the binding-curve point.
MoS2/results_mos2_{kmesh,basis}.csv are the same checks for MoS2 on its earlier structure (layer thickness 3.130,
d_MM_A 6.255), last written by this script on 2026-11-02 and no longer rewritten: since 2026-11-15 the MoS2 binding
curve in ../output is on the He et al. (2014) structure, so it no longer holds their 8x8x1 def2-TZVP entry (that
earlier curve is in git commit ca99aca). Adding "mos2" to CONV_SYSTEMS would mix the two structures.
The output index, the readers and the binding-energy code come from extract_binding.py, which must be in the same
folder. Needs only the Python standard library.
Usage: python3 extract_convergence.py   (overwrites the csv files)"""
import sys
sys.dont_write_bytecode = True          # importing extract_binding must not leave a __pycache__ in this data folder
from extract_binding import OUT, OUTS, VV10, deck, point, write

# ================================================================ parameters
CONV_SYSTEMS = ("ws2",)                 # systems whose k-mesh and basis checks are rebuilt (MoS2: see above)
CONV_D = "3.125"                        # X-X gap of the run names
CONV_KMESHES, CONV_BASES = (7, 8, 9), ("def2tzvp", "def2qzvp")
E_B_COLS = ["E_bi_Ha", "E_monog_Ha", "E_mono_Ha", "EbCP_meV_per_atom", "Eb_raw_meV_per_atom"]
KMESH_COLS = ["method", "kmesh", "N_k"] + E_B_COLS
BASIS_COLS = ["method", "basis", "kmesh", "d_MM_A"] + E_B_COLS + ["BSSE_meV_per_atom"]


# ================================================================ tables
def convergence(sysn):
    """results_<sys>_kmesh.csv (harvest_mos2_kmesh.py): CP and raw E_b for k = 7, 8, 9 (k = 8 is the production curve
    point); results_<sys>_basis.csv (harvest_mos2_basis.py): the same at 8x8x1, def2-TZVP vs def2-QZVP, with the
    BSSE."""
    k_rows = [dict(method=m, kmesh=k, N_k=k * k, **point(deck(sysn, m, k=k), CONV_D, 2))
              for m in VV10 for k in CONV_KMESHES]
    b_rows = [dict(method=m, basis=b, kmesh=8, **point(deck(sysn, m, basis=b), CONV_D, 2))
              for m in VV10 for b in CONV_BASES]
    write(f"results_{sysn}_kmesh.csv", k_rows, KMESH_COLS, sysn)
    write(f"results_{sysn}_basis.csv", b_rows, BASIS_COLS, sysn)


# ================================================================ main
if __name__ == "__main__":
    print(f"{len(OUTS)} outputs in {OUT}")
    for s in CONV_SYSTEMS:
        convergence(s)
