#!/usr/bin/env python3
"""Convert CP2K-format GTH entries (qcpbc qcaux/qcpbc/GTH-HF-REV) to the ABINIT pspcod-10 layout that
QE's upflib/gth.f90 reads for *.gth files.   usage: cp2k_gth_to_qe.py <cp2k file> <El> [<El> ...]"""
import sys, datetime
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16}

def parse(path, el):
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.split() and l.split()[0] == el and not l.startswith("#"))
    tok = []
    for l in lines[i + 1:]:
        if l.strip().startswith("****") or (l.strip() and l.split()[0].isalpha()):
            break
        tok.append(l.split())
    zion = sum(int(x) for x in tok[0])
    rloc, nexp = float(tok[1][0]), int(tok[1][1])
    cc = [float(x) for x in tok[1][2:2 + nexp]]
    nnl = int(tok[2][0])
    chans, r = [], 3
    for _ in range(nnl):
        rl, npr = float(tok[r][0]), int(tok[r][1])
        rows = [[float(x) for x in tok[r][2:]]]
        for k in range(1, npr):
            rows.append([float(x) for x in tok[r + k]])
        chans.append((rl, npr, rows))
        r += max(npr, 1)
    return zion, rloc, cc, chans

def write(el, zion, rloc, cc, chans):
    out = [f"{el} GTH-HF-rev q{zion}, converted from CP2K format (qcpbc qcaux GTH-HF-REV)",
           f"{Z[el]} {zion} {datetime.date.today():%y%m%d}",
           f"10 11 {len(chans) - 1} 0 2001 0",
           f"{rloc:.14f} {len(cc)} " + " ".join(f"{c:.14f}" for c in cc),
           f"{len(chans)}"]
    for l, (rl, npr, rows) in enumerate(chans):
        out.append(f"{rl:.14f} {npr} " + " ".join(f"{h:.14f}" for h in rows[0]))
        out += [" ".join(f"{h:.14f}" for h in row) for row in rows[1:]]
        if l > 0:
            out += [" ".join("0.0" for _ in range(npr - k)) for k in range(npr)]
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    for el in sys.argv[2:]:
        open(f"{el}.GTH-HF-REV.gth", "w").write(write(el, *parse(sys.argv[1], el)))
        print(f"wrote {el}.GTH-HF-REV.gth")
