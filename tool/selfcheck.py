"""Independent likelihood check for Treelik (development only, not shipped).

Reads a dump produced by the tool (tree, model, pattern list) and recomputes
the Felsenstein likelihood in numpy from scratch.
"""
import sys
import numpy as np
from scipy.linalg import expm

dump, fasta = sys.argv[1], sys.argv[2]
lines = [l for l in open(dump).read().split("\n") if l]
ntax = int(lines[0].split()[1])
nroot = int(lines[1].split()[1])
nstate = int(lines[2].split()[1])
ncat = int(lines[3].split()[1])
pi = np.array([float(l.split()[1]) for l in lines[4:4 + nstate]])
rates = np.array([float(l.split()[1]) for l in lines[4 + nstate:4 + nstate + ncat]])
off = 4 + nstate + ncat
Q = np.array([float(l.split()[1]) for l in lines[off:off + nstate * nstate]]).reshape(nstate, nstate)
off += nstate * nstate
nodes = []
while off < len(lines) and lines[off].startswith("NODE"):
    p = lines[off].split()
    nodes.append((int(p[1]), int(p[2]), int(p[3]), int(p[4]), float(p[5])))
    off += 1
pats = []
while off < len(lines) and lines[off].startswith("PAT"):
    p = lines[off].split()
    pats.append((int(p[1]), int(p[2])))
    off += 1

parent = np.full(nroot, -1)
ch0 = np.full(nroot, -1)
ch1 = np.full(nroot, -1)
blen = np.zeros(nroot)
for rec in nodes:
    v = rec[0]
    parent[v], ch0[v], ch1[v], blen[v] = rec[1], rec[2], rec[3], rec[4]
root = int(np.where(parent < 0)[0][0])

seqs = {}
name = None
for line in open(fasta):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        seqs[name] = []
    elif name:
        seqs[name].append(line)
seqs = {k: "".join(v) for k, v in seqs.items()}
names = list(seqs.keys())
code = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
seqarr = np.full((ntax, max(len(s) for s in seqs.values())), -1, dtype=int)
for i, nm in enumerate(names):
    for j, c in enumerate(seqs[nm]):
        if c.upper() in code:
            seqarr[i, j] = code[c.upper()]

# pattern compression identical to the tool: column hash -> pattern id
colpat = {}
patcols = {}
for j in range(seqarr.shape[1]):
    key = tuple(seqarr[:, j].tolist())
    if key not in colpat:
        colpat[key] = len(colpat)
        patcols[colpat[key]] = j
patid = np.array([colpat[tuple(seqarr[:, j].tolist())] for j in range(seqarr.shape[1])])

Pcache = {}


def Pmat(child, cat):
    key = (child, cat)
    if key not in Pcache:
        Pcache[key] = expm(Q * rates[cat] * max(blen[child], 1e-9))
    return Pcache[key]


order = []
stack = [(root, 0)]
while stack:
    v, st = stack[-1]
    if st == 0:
        stack[-1] = (v, 1)
        for c in (ch0[v], ch1[v]):
            if c >= 0:
                stack.append((c, 0))
    else:
        order.append(v)
        stack.pop()

logL = 0.0
for (pat, w) in pats:
    col = patcols[pat]
    clv = {}
    for v in order:
        a, b = ch0[v], ch1[v]
        if a < 0 and b < 0:
            st = seqarr[v, col]
            vec = np.ones((ncat, nstate))
            if st >= 0:
                for c in range(ncat):
                    vec[c, st] = 0.0
            clv[v] = vec
        else:
            out = np.ones((ncat, nstate))
            for child in (a, b):
                if child < 0:
                    continue
                cv = clv[child]
                for c in range(ncat):
                    out[c] *= Pmat(child, c) @ cv[c]
            clv[v] = out
    r = clv[root]
    val = 0.0
    for c in range(ncat):
        val += float(pi @ r[c]) / ncat
    logL += w * np.log(val)
print("python logL = %.4f" % logL)
