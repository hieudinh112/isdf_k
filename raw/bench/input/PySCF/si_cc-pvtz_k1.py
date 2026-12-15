#!/usr/bin/env python
import os
# PySCF reads PYSCF_MAX_MEMORY (MB) only at import, else 4000 MB; 85 % of the 120G job
MAX_MEMORY = 104448
os.environ["PYSCF_MAX_MEMORY"] = str(MAX_MEMORY)
# GDF tensor and its swap file (2 x tensor on disk) go to netscratch; node /tmp cannot hold the big meshes
PYSCF_TMP = "/n/netscratch/joonholee_lab/Lab/hieudinh/isdf_k_bench/pyscf_tmp"
os.makedirs(PYSCF_TMP, exist_ok=True)
os.environ["PYSCF_TMPDIR"] = PYSCF_TMP

import time
import h5py
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.df import df as pbc_df
from pyscf.scf import addons

# run tag, output folder and k-mesh
TAG = "si_cc-pvtz_k1"
OUT = "/n/home02/hieudinh/isdf_k/raw/bench/output/PySCF"
KMESH = (1, 1, 1)

# diamond Si: fcc primitive cell, a = 10.2612 bohr (5.43 A), 2 atoms in fractional coordinates
A = 10.2612
lattice = np.array([[0.0, A / 2, A / 2],
                    [A / 2, 0.0, A / 2],
                    [A / 2, A / 2, 0.0]])
frac = [("Si", 0.00, 0.00, 0.00), ("Si", 0.25, 0.25, 0.25)]

# all-electron cc-pVTZ cell; precision 1e-10 (the 1e-8 default cuts the GDF 3-centre integrals too early)
cell = gto.Cell()
cell.atom = [(el, tuple(np.array([fx, fy, fz]) @ lattice)) for el, fx, fy, fz in frac]
cell.a = lattice
cell.unit = "Bohr"
cell.basis = "cc-pvtz"
cell.dimension = 3
cell.precision = 1e-10
cell.verbose = 4
cell.max_memory = MAX_MEMORY
cell.build()
kpts = cell.make_kpts(KMESH)

# GDF build with AutoAux, timed alone; the 3-index tensor goes to an HDF5 file in PYSCF_TMPDIR
mf = scf.KRHF(cell, kpts).density_fit(auxbasis="autoaux")
mydf = mf.with_df
t0 = time.perf_counter(); mydf.build(); t_build = time.perf_counter() - t0
naux = mydf.auxcell.nao_nr()
print(f"[{TAG}] GDF built: naux={naux} t={t_build:.3f}s", flush=True)

# DF tensor in RAM: read the finished file once with HDF5's in-memory driver; every J and K build then reads from this
# handle, not from netscratch. Its size goes on top of MAX_MEMORY, so the working budgets do not shrink.
t0 = time.perf_counter()
cderi_mem = h5py.File(mydf._cderi, "r", driver="core", backing_store=False)
t_load = round(time.perf_counter() - t0, 3)
t_df = round(t_build + t_load, 3)  # one-time cost: the build plus this one read
cderi_mb = os.path.getsize(mydf._cderi) // 10**6
MAX_MEMORY += cderi_mb
cell.max_memory = mydf.max_memory = MAX_MEMORY
print(f"[{TAG}] DF tensor in memory: {cderi_mb / 1000:.1f} GB, read in {t_load}s", flush=True)


class InMemory3c(pbc_df._load3c):
    def __enter__(self):
        self.feri = cderi_mem
        return self.getitem if self.kpti_kptj is None else self.getitem(*self.kpti_kptj)

    def __exit__(self, *exc):
        pass  # the shared handle stays open


pbc_df._load3c = InMemory3c

# KRHF for one SCF iteration only (energy not converged); the callback counts iterations
mf.exxdiv = "ewald"
mf.conv_tol = 1e-7
mf.max_cycle = 1
mf.max_memory = MAX_MEMORY
mf = addons.remove_linear_dep_(mf)
cnt = {"n": 0}
mf.callback = lambda envs: cnt.update(n=cnt["n"] + 1)
t0 = time.perf_counter(); E = mf.kernel(); t_scf = round(time.perf_counter() - t0, 3)

# K cost per iteration = fastest of 3 get_k calls on the one-iteration density
dm = mf.make_rdm1()
t0 = time.perf_counter(); mf.get_k(cell, dm, kpts=kpts); t_k = round(time.perf_counter() - t0, 4)
print(f"[{TAG}] DONE E={float(E):.10f} conv={bool(mf.converged)} n_iter={cnt['n']} t_scf={t_scf}s K/iter={t_k}s",
      flush=True)

# append the result row to output/PySCF/<tag>.csv (header only when the file is new)
row = dict(system="si", basis="cc-pvtz", n=1, nk=len(kpts), nbasis=cell.nao_nr(), naux=naux, omega="",
           threads=os.environ.get("OMP_NUM_THREADS", ""), t_df_build_s=t_df, t_cderi_load_s=t_load, t_scf_s=t_scf, n_iter=cnt["n"],
           K_per_iter_s=t_k, E_HF_Ha=f"{float(E):.10f}", converged=bool(mf.converged))
csv = os.path.join(OUT, TAG + ".csv")
new = not os.path.exists(csv)
os.makedirs(OUT, exist_ok=True)
with open(csv, "a") as f:
    if new: f.write(",".join(row) + "\n")
    f.write(",".join(str(v) for v in row.values()) + "\n")
