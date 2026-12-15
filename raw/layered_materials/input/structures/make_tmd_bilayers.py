#!/usr/bin/env python3
"""
Build 2H (AA') TMD bilayer POSCARs for the thc_k_layer project from the EXPERIMENTAL bulk structures
(ICSD originals), top-down as in Saritas et al. arXiv:2609.05845: in-plane a and the intralayer
coordinates are the bulk ones, the bilayer is two consecutive layers of the bulk crystal, and the cell
is padded to c = 25 A along z (same convention as ../MoS2_bilayer_2H.vasp).

Bulk 2H-MX2, P6_3/mmc: M at 2c (1/3,2/3,1/4), X at 4f (1/3,2/3,z). One layer's chalcogens sit at
z-1/2 and 1-z, so the X-M-X thickness is t = (3/2 - 2z) c and the bulk vdW gap is d_bulk = c/2 - t.
Layer registry copied from the MoS2 POSCAR: layer 1 M at (0,0), X at (1/3,2/3); layer 2 M at (1/3,2/3),
X at (0,0) -- i.e. layer-2 metal over layer-1 chalcogen (2H_c / AA'), the bulk stacking.

Sources (original, unrelaxed ICSD geometries; cross-checked against the AFLOW-ICSD edata.orig.out and,
for WS2/WSe2, against COD 9012191 / 9012193):
  MoSe2  ICSD 49800   a 3.289  c 12.927  z(Se) 0.621    (the modern single-crystal set; 4 of the 7 ICSD
                                                         2H entries give z 0.620-0.621, the 1963 James &
                                                         Lavik lineage gives 0.625 -> Mo-Se 2.49 A, too short)
                                                        Used until 2026-11-15; now entry "MoSe2_icsd49800", written to
                                                        MoSe2_icsd49800_bilayer_2H.vasp (same bytes as the old file).
  WS2    ICSD 202366  a 3.1532 c 12.323  z(S)  0.6225   Schutte, de Boer, Jellinek, JSSC 70, 207 (1987) -- cited by the paper
  WSe2   ICSD 40752   a 3.282  c 12.96   z(Se) 0.6211   Schutte, de Boer, Jellinek, JSSC 70, 207 (1987) -- cited by the paper
  MoS2   Bronsema, de Boer, Jellinek, Z. Anorg. Allg. Chem. 540, 15 (1986), as tabulated by He, Hummer, Franchini,
         PRB 89, 075409 (2014) (the EXX+RPA reference): Table I a 3.160, c 12.29; Table II S-S thickness 3.172,
         Mo-S 2.417, angle 82.0 -> z(S) = 3/4 - t/(2c). Added 2026-11-15 so MoS2 uses the RPA paper's structure (that paper
         takes WS2/WSe2 from Schutte 1987 too); it replaces the user-supplied ../MoS2_bilayer_2H.vasp (a 3.160 with
         Petkov 2002's t 3.130) for the VV10 curves. The paper itself is not in COD; the refined z is not read from it.
  MoSe2  Coehoorn et al., PRB 35, 6195 (1987), as tabulated by He et al. (2014) Table I: a 3.288, c 12.90, Mo-Se 2.52,
         Se-Se thickness 3.33, angle 82.48 deg. t = 2 (a/sqrt3) tan(angle/2) = 3.3283 (the angle is the most precise
         printed number; it reproduces 2.52 / 3.33, and gives MoS2's Table II 3.172 from 82.00 deg), z = 3/4 - t/(2c).
         Added 2026-11-15 at the user's request so MoSe2 matches the RPA paper exactly, as MoS2 does.
Usage:  make_tmd_bilayers.py            (writes <name>_bilayer_2H.vasp here and prints the geometry table)
"""
import math, os

HERE = os.path.dirname(os.path.abspath(__file__))
C_CELL = 25.0

def z_from_angle(a, c, angle):
    """z(X) of bulk 2H-MX2 whose X-M-X angle is `angle` (deg): t = 2 (a/sqrt3) tan(angle/2), z = 3/4 - t/(2c)."""
    return 0.75 - 2.0 * a / math.sqrt(3.0) * math.tan(math.radians(angle) / 2.0) / (2.0 * c)

BULK = {  # name: (M, X, a, c, z_X, source); the POSCAR is <name>_bilayer_2H.vasp
    "MoS2":  ("Mo", "S",  3.160, 12.29, 0.75 - 3.172 / (2 * 12.29), "Bronsema 1986 (He 2014 Tab. I-II)"),
    "MoSe2": ("Mo", "Se", 3.288, 12.90, z_from_angle(3.288, 12.90, 82.48), "Coehoorn 1987 (He 2014 Tab. I)"),
    "MoSe2_icsd49800": ("Mo", "Se", 3.289, 12.927, 0.621, "ICSD 49800"),
    "WS2":   ("W",  "S",  3.1532, 12.323, 0.6225, "ICSD 202366 (Schutte 1987)"),
    "WSe2":  ("W",  "Se", 3.282, 12.96, 0.6211, "ICSD 40752 (Schutte 1987)"),
}

def build(name):
    M, X, a, c, z, src = BULK[name]
    t = (1.5 - 2.0 * z) * c                 # X-M-X thickness
    d = c / 2.0 - t                         # bulk vdW gap = the bilayer d at the bulk geometry
    h = 2.0 * t + d                         # bilayer height (bottom X to top X)
    z0 = C_CELL / 2.0 - h / 2.0             # centre the bilayer in the cell
    zs = {"X1": z0, "M1": z0 + t / 2, "X1t": z0 + t,
          "X2": z0 + t + d, "M2": z0 + t + d + t / 2, "X2t": z0 + 2 * t + d}
    f = lambda zz: zz / C_CELL
    atoms = [(M, (0.0, 0.0, f(zs["M1"]))), (M, (1/3, 2/3, f(zs["M2"]))),
             (X, (1/3, 2/3, f(zs["X1"]))), (X, (1/3, 2/3, f(zs["X1t"]))),
             (X, (0.0, 0.0, f(zs["X2"]))), (X, (0.0, 0.0, f(zs["X2t"])))]
    ay = a * math.sqrt(3.0) / 2.0
    vac = C_CELL - h
    L = [f"{M}{X}2 bilayer - 2H (AA-prime), a={a:.4f} A, {X}-{X} interlayer gap={d:.4f} A (bulk), "
         f"vacuum={vac:.3f} A, from {src}",
         "1.0",
         f"  {a:.10f}   0.0000000000   0.0000000000",
         f" {-a/2:.10f}   {ay:.10f}   0.0000000000",
         f"  0.0000000000   0.0000000000  {C_CELL:.10f}",
         f"{M} {X}", "2 4", "Direct"]
    for _, (x, y, zz) in atoms:
        L.append(f"  {x:.10f}   {y:.10f}   {zz:.10f}")
    path = os.path.join(HERE, f"{name}_bilayer_2H.vasp")
    open(path, "w").write("\n".join(L) + "\n")
    # checks: M-X bond, intralayer X-X (vertical), interlayer X-X nearest contact (layer-2 X at (0,0) vs layer-1 X at (1/3,2/3))
    inplane = a / math.sqrt(3.0)
    bond = math.hypot(inplane, t / 2)
    xx_inter = math.hypot(inplane, d)
    return dict(name=name, src=src, a=a, c=c, z=z, t=t, d=d, vac=vac, bond=bond, xx_inter=xx_inter,
                area=a * ay, path=path)

if __name__ == "__main__":
    print(f"{'system':7s} {'source':28s} {'a':>7s} {'c_bulk':>7s} {'z_X':>6s} {'t(X-M-X)':>9s} "
          f"{'d_bulk':>7s} {'M-X':>6s} {'X..X inter':>10s} {'vac':>6s} {'area A^2':>8s}")
    for n in BULK:
        r = build(n)
        print(f"{r['name']:7s} {r['src']:28s} {r['a']:7.4f} {r['c']:7.3f} {r['z']:6.4f} {r['t']:9.4f} "
              f"{r['d']:7.4f} {r['bond']:6.4f} {r['xx_inter']:10.4f} {r['vac']:6.3f} {r['area']:8.4f}")
