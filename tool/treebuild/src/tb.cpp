// Treelik -- maximum likelihood phylogenetic tree builder.
// Original implementation: distance start tree, GTR/LG + discrete gamma,
// Felsenstein pruning with per-pattern rescaling, NNI hill climbing and
// branch length optimisation.  See NOTES.md for the algorithm description.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// ---------------------------------------------------------------- utilities

static double wallTime() {
  using namespace std::chrono;
  static const auto t0 = steady_clock::now();
  return duration_cast<duration<double> >(steady_clock::now() - t0).count();
}

template <class F>
static void parallelFor(int nthreads, long begin, long end, F f) {
  if (nthreads <= 1 || end - begin <= 1) {
    for (long i = begin; i < end; i++) f(i);
    return;
  }
  std::vector<std::thread> th;
  int nt = (int)std::min<long>(nthreads, end - begin);
  long chunk = (end - begin + nt - 1) / nt;
  for (int t = 0; t < nt; t++) {
    long b = begin + (long)t * chunk, e = std::min<long>(end, b + chunk);
    if (b >= e) break;
    th.emplace_back([&f, b, e]() {
      for (long i = b; i < e; i++) f(i);
    });
  }
  for (auto &x : th) x.join();
}

static uint64_t splitmix64(uint64_t &x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// ---------------------------------------------------------------- alignment

struct Alignment {
  int ntax = 0;
  int npat = 0;          // number of distinct patterns
  int nstate = 4;        // 4 (DNA) or 20 (protein)
  bool protein = false;
  std::vector<std::string> names;
  std::vector<uint8_t> seq;   // ntax * npat, taxon major; 255 == unknown/gap
  std::vector<int> weight;    // per pattern multiplicity
  std::vector<int> patOfCol;  // original column -> pattern index
  int ncol = 0;
};

static bool looksLikeProtein(const std::vector<std::string> &seqs) {
  int nletters = 0, dnaLetters = 0;
  static const char *dnaOnly = "ACGTUNRYKMSWBDHVacgtunrykmswbdhv";
  for (const auto &s : seqs)
    for (char c : s) {
      if (isalpha((unsigned char)c)) {
        nletters++;
        if (strchr(dnaOnly, c)) dnaLetters++;
      }
    }
  return (double)dnaLetters / std::max(1, nletters) < 0.9;
}

static int encodeState(char c, bool protein) {
  if (protein) {
    switch (toupper(c)) {
      case 'A': return 0; case 'R': return 1; case 'N': return 2; case 'D': return 3;
      case 'C': return 4; case 'Q': return 5; case 'E': return 6; case 'G': return 7;
      case 'H': return 8; case 'I': return 9; case 'L': return 10; case 'K': return 11;
      case 'M': return 12; case 'F': return 13; case 'P': return 14; case 'S': return 15;
      case 'T': return 16; case 'W': return 17; case 'Y': return 18; case 'V': return 19;
      default: return 255;
    }
  }
  switch (toupper(c)) {
    case 'A': return 0; case 'C': return 1; case 'G': return 2; case 'T': return 3;
    default: return 255;
  }
}

static bool readFasta(const std::string &path, std::vector<std::string> &names,
                       std::vector<std::string> &seqs) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line, cur, name;
  bool have = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '>') {
      if (have) { seqs.push_back(cur); cur.clear(); }
      size_t sp = line.find_first_of(" \t");
      name = (sp == std::string::npos) ? line.substr(1) : line.substr(1, sp - 1);
      names.push_back(name);
      have = true;
    } else {
      cur += line;
    }
  }
  if (have) seqs.push_back(cur);
  return !names.empty();
}

// Compress identical columns into weighted patterns.
static void buildAlignment(const std::vector<std::string> &names,
                            const std::vector<std::string> &seqs, Alignment &al) {
  al.ntax = (int)names.size();
  al.ncol = (int)seqs[0].size();
  al.protein = looksLikeProtein(seqs);
  al.nstate = al.protein ? 20 : 4;
  al.names = names;

  std::vector<uint8_t> colbuf(al.ntax);
  std::map<std::pair<uint64_t, uint64_t>, int> tab;
  al.patOfCol.reserve(al.ncol);
  for (int c = 0; c < al.ncol; c++) {
    uint64_t a = 1469598103934665603ULL, b = 1469598103934665603ULL;
    for (int t = 0; t < al.ntax; t++) {
      uint8_t s = encodeState(seqs[t][c], al.protein);
      colbuf[t] = s;
      a = (a ^ s) * 1099511628211ULL;
      b = (b + s * 1315423911ULL + (uint64_t)t) * 0x100000001b3ULL;
    }
    auto key = std::make_pair(a, b);
    auto it = tab.find(key);
    if (it == tab.end()) {
      int id = (int)al.weight.size();
      tab[key] = id;
      al.weight.push_back(1);
    } else {
      al.weight[it->second]++;
    }
    al.patOfCol.push_back(it == tab.end() ? (int)al.weight.size() - 1 : it->second);
  }
  al.npat = (int)al.weight.size();
  al.seq.assign((size_t)al.ntax * al.npat, 255);
  for (int c = 0; c < al.ncol; c++) {
    int p = al.patOfCol[c];
    for (int t = 0; t < al.ntax; t++) {
      al.seq[(size_t)t * al.npat + p] = encodeState(seqs[t][c], al.protein);
    }
  }
}

// ------------------------------------------------------------------- model

struct Model {
  int nstate = 4;
  int ncat = 4;
  double pi[20];
  double Q[20 * 20];
  double ev[20], evec[20 * 20], einv[20 * 20];
  double rates[16];
  double alpha = 1.0;

  void normalizeQ() {
    double s = 0;
    for (int i = 0; i < nstate; i++) s += pi[i] * (-Q[i * nstate + i]);
    if (s <= 0) s = 1;
    for (int i = 0; i < nstate * nstate; i++) Q[i] /= s;
  }

  // symmetric Jacobi eigen decomposition
  void eigen() {
    int n = nstate;
    std::vector<double> a(n * n), v(n * n, 0.0);
    for (int i = 0; i < n; i++) {
      v[i * n + i] = 1.0;
      for (int j = 0; j < n; j++) {
        double d = (i == j) ? pi[i] : 0.0;
        a[i * n + j] = Q[i * n + j] * std::sqrt(d / pi[j]) * (pi[j] > 0 ? 1.0 : 0.0);
        if (i == j) a[i * n + j] = 0.0;
      }
      // symmetric reduction B = D^{1/2} Q D^{-1/2}, B_ij = Q_ij sqrt(pi_i/pi_j)
      for (int j = 0; j < n; j++) {
        if (pi[j] <= 0) { a[i * n + j] = 0; continue; }
        double val = Q[i * n + j] * std::sqrt(pi[i] / pi[j]);
        a[i * n + j] = val;
      }
    }
    // enforce exact symmetry
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) {
        double m = 0.5 * (a[i * n + j] + a[j * n + i]);
        a[i * n + j] = a[j * n + i] = m;
      }
    for (int sweep = 0; sweep < 100; sweep++) {
      double off = 0;
      for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
      if (off < 1e-24) break;
      for (int p = 0; p < n; p++)
        for (int q = p + 1; q < n; q++) {
          if (std::fabs(a[p * n + q]) < 1e-300) continue;
          double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
          double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
          double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
          for (int k = 0; k < n; k++) {
            double akp = a[k * n + p], akq = a[k * n + q];
            a[k * n + p] = c * akp - s * akq;
            a[k * n + q] = s * akp + c * akq;
          }
          for (int k = 0; k < n; k++) {
            double apk = a[p * n + k], aqk = a[q * n + k];
            a[p * n + k] = c * apk - s * aqk;
            a[q * n + k] = s * apk + c * aqk;
          }
          for (int k = 0; k < n; k++) {
            double vkp = v[k * n + p], vkq = v[k * n + q];
            v[k * n + p] = c * vkp - s * vkq;
            v[k * n + q] = s * vkp + c * vkq;
          }
        }
    }
    for (int i = 0; i < n; i++) ev[i] = a[i * n + i];
    // S = D^{-1/2} V ; Sinv = V^T D^{1/2}
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        evec[i * n + j] = v[i * n + j] / std::sqrt(pi[i]);
        einv[j * n + i] = v[i * n + j] * std::sqrt(pi[i]);
      }
  }

  // P(t) = exp(Q t) for one rate category
  void pMatrix(double t, int cat, double *out) const {
    int n = nstate;
    double d[20];
    double r = rates[cat];
    for (int k = 0; k < n; k++) d[k] = std::exp(ev[k] * r * t);
    for (int i = 0; i < n; i++) {
      double *o = out + i * n;
      for (int j = 0; j < n; j++) o[j] = 0.0;
      for (int k = 0; k < n; k++) {
        double dk = d[k];
        if (dk == 0.0) continue;
        const double *sk = evec + i * n;
        const double *si = einv + k * n;
        for (int j = 0; j < n; j++) o[j] += sk[k] * dk * si[j];
      }
      // guard against tiny negative values
      for (int j = 0; j < n; j++) if (o[j] < 0) o[j] = 0;
    }
  }
};

// regularized lower incomplete gamma P(a,x)
static double incGamma(double a, double x) {
  if (x <= 0) return 0.0;
  if (x < a + 1.0) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; n++) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
    }
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
  } else {
    double b = x + 1.0 - a, c = 1e300, d = 1.0 / b, h = d;
    for (int i = 1; i < 1000; i++) {
      double an = -i * (i - a);
      b += 2.0;
      d = an * d + b; if (std::fabs(d) < 1e-300) d = 1e-300;
      c = b + an / c;  if (std::fabs(c) < 1e-300) c = 1e-300;
      d = 1.0 / d;
      double del = d * c;
      h *= del;
      if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return 1.0 - std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
  }
}

static double gammaQuantile(double a, double p) {
  double lo = 0.0, hi = 1.0;
  while (incGamma(a, hi) < p && hi < 1e8) hi *= 2.0;
  for (int i = 0; i < 200; i++) {
    double mid = 0.5 * (lo + hi);
    if (incGamma(a, mid) < p) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

// Discrete gamma rates: K equal probability categories of a Gamma(shape
// alpha, mean 1) distribution, each category represented by its conditional
// mean rate.  r_k = [Q(a+1,u_lo)-Q(a+1,u_hi)] / [Q(a,u_lo)-Q(a,u_hi)] with
// u the boundaries of Gamma(a, rate 1) and Q the regularised upper
// incomplete gamma function.
static void discreteGamma(double alpha, int K, double *rates) {
  double u[17];
  u[0] = 0.0;
  for (int k = 1; k < K; k++) u[k] = gammaQuantile(alpha, (double)k / K);
  u[K] = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; k++) {
    double lo = u[k], hi = u[k + 1];
    double qlo = (lo <= 0) ? 1.0 : 1.0 - incGamma(alpha, lo);
    double qhi = (std::isinf(hi)) ? 0.0 : 1.0 - incGamma(alpha, hi);
    double nlo = (lo <= 0) ? 1.0 : 1.0 - incGamma(alpha + 1.0, lo);
    double nhi = (std::isinf(hi)) ? 0.0 : 1.0 - incGamma(alpha + 1.0, hi);
    double den = qlo - qhi;
    double num = nlo - nhi;
    rates[k] = (den > 1e-300) ? num / den : 1.0;
  }
  double m = 0;
  for (int k = 0; k < K; k++) m += rates[k];
  for (int k = 0; k < K; k++) rates[k] *= K / m;
}

// -------------------------------------------------------------------- tree

struct Tree {
  struct Node {
    int parent = -1;
    int ch[2] = {-1, -1};
    double len = 0.0;   // length of the edge to the parent
    int leaf = -1;      // taxon index for leaves
  };
  std::vector<Node> nodes;
  std::vector<std::string> names;
  int root = 0;
  int ntax = 0;

  int addNode() { nodes.push_back(Node()); return (int)nodes.size() - 1; }
  bool isLeaf(int v) const { return nodes[v].ch[0] == -1 && nodes[v].ch[1] == -1; }
  int otherChild(int u, int v) const {
    return nodes[u].ch[0] == v ? nodes[u].ch[1] : nodes[u].ch[0];
  }
};

// -------------------------------------------------------------- output tree

static void writeLabel(std::ostream &os, const std::string &s) {
  bool needQuote = false;
  for (char c : s)
    if (c == '(' || c == ')' || c == ',' || c == ':' || c == ';' || c == '[' ||
        c == ']' || isspace((unsigned char)c))
      needQuote = true;
  if (!needQuote) { os << s; return; }
  os << '\'';
  for (char c : s) {
    if (c == '\'') os << "''";
    else os << c;
  }
  os << '\'';
}

static void writeNewickRec(const Tree &t, int v, std::ostream &os) {
  const Tree::Node &nd = t.nodes[v];
  if (t.isLeaf(v)) {
    writeLabel(os, t.names[nd.leaf]);
    return;
  }
  os << "(";
  for (int i = 0; i < 2; i++) {
    int c = nd.ch[i];
    if (c < 0) continue;
    if (i > 0) os << ",";
    writeNewickRec(t, c, os);
    os << ":" << t.nodes[c].len;
  }
  os << ")";
}

// Writes an unrooted tree.  The computational root has degree two (it is the
// artefact of rooting the unrooted tree on an edge), so we report the tree
// rooted on an internal node, giving the usual trifurcation.
static void writeNewick(const Tree &t, const std::string &path) {
  Tree tt = t;
  std::ofstream os(path);
  os.setf(std::ios::fixed);
  os.precision(6);
  int R = tt.root;
  int a = tt.nodes[R].ch[0], b = tt.nodes[R].ch[1];
  if (a < 0 || b < 0) { os << ";\n"; return; }
  double lenAB = tt.nodes[a].len + tt.nodes[b].len;
  if (tt.isLeaf(a) && tt.isLeaf(b)) {
    os << "(";
    writeNewickRec(tt, a, os);
    os << ":" << tt.nodes[a].len << ",";
    writeNewickRec(tt, b, os);
    os << ":" << tt.nodes[b].len << ");\n";
    return;
  }
  int root = tt.isLeaf(a) ? b : a;
  int other = (root == a) ? b : a;
  int c0 = tt.nodes[root].ch[0], c1 = tt.nodes[root].ch[1];
  os << "(";
  writeNewickRec(tt, c0, os);
  os << ":" << tt.nodes[c0].len << ",";
  writeNewickRec(tt, c1, os);
  os << ":" << tt.nodes[c1].len << ",";
  writeNewickRec(tt, other, os);
  os << ":" << lenAB << ");\n";
}

// ---------------------------------------------------------- distance matrix

// Pairwise p-distances (pairwise deletion of gaps) computed with a
// byte-parallel accumulator: eight patterns per 64 bit word.
static void computeDistances(const Alignment &al, const std::vector<int> &pats,
                              std::vector<float> &D, int nthreads) {
  int n = al.ntax, np = (int)pats.size();
  int nw = (np + 7) / 8;
  std::vector<uint64_t> code((size_t)n * nw, 0), valid((size_t)n * nw, 0);
  for (int t = 0; t < n; t++) {
    const uint8_t *sq = al.seq.data() + (size_t)t * al.npat;
    for (int p = 0; p < np; p++) {
      uint8_t s = sq[pats[p]];
      if (s == 255) continue;
      int w = p >> 3, b = p & 7;
      code[(size_t)t * nw + w] |= ((uint64_t)s) << (8 * b);
      valid[(size_t)t * nw + w] |= 0xFFULL << (8 * b);
    }
  }
  D.assign((size_t)n * n, 0.0f);
  const uint64_t LOW = 0x0101010101010101ULL;
  parallelFor(nthreads, 0, n, [&](long i) {
    const uint64_t *ci = &code[(size_t)i * nw], *vi = &valid[(size_t)i * nw];
    for (long j = i + 1; j < n; j++) {
      const uint64_t *cj = &code[(size_t)j * nw], *vj = &valid[(size_t)j * nw];
      long mism = 0, comp = 0;
      for (int w = 0; w < nw; w++) {
        uint64_t v = vi[w] & vj[w];
        if (!v) continue;
        uint64_t x = ci[w] ^ cj[w];
        uint64_t d = (x | (x >> 1) | (x >> 2) | (x >> 3) | (x >> 4)) & LOW;
        mism += __builtin_popcountll(d & v);
        comp += __builtin_popcountll(v & LOW);
      }
      float dist = comp > 0 ? (float)mism / (float)comp : 1.0f;
      D[(size_t)i * n + j] = dist;
      D[(size_t)j * n + i] = dist;
    }
  });
}

// ------------------------------------------------------------ neighbour join

// Neighbour joining with the r-minimum reduction (O(n^2) time).
static void buildNJ(std::vector<float> &D, int n, Tree &tree) {
  tree = Tree();
  tree.ntax = n;
  std::vector<int> cnode(n);
  for (int i = 0; i < n; i++) {
    int v = tree.addNode();
    tree.nodes[v].leaf = i;
    cnode[i] = v;
  }
  std::vector<int> active(n);
  for (int i = 0; i < n; i++) active[i] = i;
  std::vector<int> slot(n);
  for (int i = 0; i < n; i++) slot[i] = i;
  std::vector<double> r(n, 0.0);
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (int j = 0; j < n; j++) if (j != i) s += D[(size_t)i * n + j];
    r[i] = s;
  }
  int nmerged = 0;
  while ((int)active.size() > 2) {
    int m = (int)active.size();
    int bi = -1;
    double bestr = 0;
    for (size_t k = 0; k < active.size(); k++) {
      int i = active[k];
      if (bi < 0 || r[i] < bestr) { bi = i; bestr = r[i]; }
    }
    int bj = -1;
    double bestq = 0;
    for (size_t k = 0; k < active.size(); k++) {
      int j = active[k];
      if (j == bi) continue;
      double q = (m - 2.0) * D[(size_t)slot[bi] * n + slot[j]] - r[bi] - r[j];
      if (bj < 0 || q < bestq) { bj = j; bestq = q; }
    }
    double dij = D[(size_t)slot[bi] * n + slot[bj]];
    double li, lj;
    if (m > 2) {
      li = 0.5 * dij + (r[bi] - r[bj]) / (2.0 * (m - 2));
      lj = 0.5 * dij - (r[bi] - r[bj]) / (2.0 * (m - 2));
    } else { li = lj = 0.5 * dij; }
    if (li < 0) li = 0;
    if (lj < 0) lj = 0;
    int nv = tree.addNode();
    tree.nodes[nv].ch[0] = cnode[bi];
    tree.nodes[nv].ch[1] = cnode[bj];
    tree.nodes[nv].ch[0] >= 0 ? (tree.nodes[cnode[bi]].parent = nv) : 0;
    tree.nodes[cnode[bj]].parent = nv;
    tree.nodes[cnode[bi]].len = li;
    tree.nodes[cnode[bj]].len = lj;
    // update distances
    int keep = slot[bi], drop = slot[bj];
    double rnew = 0;
    for (size_t k = 0; k < active.size(); k++) {
      int kk = active[k];
      if (kk == bi || kk == bj) continue;
      double oldi = D[(size_t)slot[bi] * n + slot[kk]];
      double oldj = D[(size_t)slot[bj] * n + slot[kk]];
      double nd = 0.5 * (oldi + oldj - dij);
      if (nd < 0) nd = 0;
      D[(size_t)keep * n + slot[kk]] = (float)nd;
      D[(size_t)slot[kk] * n + keep] = (float)nd;
      r[kk] += nd - oldi - oldj;
      rnew += nd;
    }
    r[bi] = rnew;
    // remove bj from active, keep bi as the merged cluster
    active.erase(std::remove(active.begin(), active.end(), bj), active.end());
    cnode[bi] = nv;
    nmerged++;
  }
  int i = active[0], j = active[1];
  double dij = D[(size_t)slot[i] * n + slot[j]];
  int nv = tree.addNode();
  tree.nodes[nv].ch[0] = cnode[i];
  tree.nodes[nv].ch[1] = cnode[j];
  tree.nodes[cnode[i]].parent = nv;
  tree.nodes[cnode[j]].parent = nv;
  tree.nodes[cnode[i]].len = dij / 2;
  tree.nodes[cnode[j]].len = dij / 2;
  tree.root = nv;
}

// ------------------------------------------------------------- model set-up

static const double LG_EXCH[190] = {
    0.425093,
    0.276818, 0.751878,
    0.395144, 0.123954, 5.076149,
    2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313};

static const double LG_FREQ[20] = {0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
                                   0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
                                   0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
                                   0.061197, 0.053287, 0.012066, 0.034155, 0.069147};

// empirical base frequencies and GTR exchangeabilities from pairwise counts
static void estimateDNA(const Alignment &al, const std::vector<int> &pats,
                         double *pi, double *rates) {
  double cnt[4] = {0, 0, 0, 0};
  for (int t = 0; t < al.ntax; t++) {
    const uint8_t *sq = al.seq.data() + (size_t)t * al.npat;
    for (int p : pats) {
      uint8_t s = sq[p];
      if (s < 4) cnt[s] += al.weight[p];
    }
  }
  double tot = cnt[0] + cnt[1] + cnt[2] + cnt[3];
  if (tot <= 0) tot = 1;
  for (int i = 0; i < 4; i++) pi[i] = cnt[i] / tot;
  for (int i = 0; i < 4; i++) if (pi[i] < 1e-4) pi[i] = 1e-4;
  double s = 0;
  for (int i = 0; i < 4; i++) s += pi[i];
  for (int i = 0; i < 4; i++) pi[i] /= s;

  // pairwise state-pair counts (subsampled pairs) with a distance based
  // correction for multiple hits
  double w[4][4] = {{0}};
  uint64_t rng = 88172645463325252ULL;
  int npair = std::min(4000, al.ntax * 2);
  int np = (int)pats.size();
  for (int k = 0; k < npair; k++) {
    int i = (int)(splitmix64(rng) % al.ntax);
    int j = (int)(splitmix64(rng) % al.ntax);
    if (i == j) continue;
    const uint8_t *si = al.seq.data() + (size_t)i * al.npat;
    const uint8_t *sj = al.seq.data() + (size_t)j * al.npat;
    long diff = 0, comp = 0;
    int pc[4][4] = {{0}};
    for (int p = 0; p < np; p++) {
      int pi_ = si[pats[p]], pj = sj[pats[p]];
      if (pi_ > 3 || pj > 3) continue;
      comp++;
      if (pi_ != pj) { diff++; pc[pi_][pj]++; pc[pj][pi_]++; }
    }
    if (comp < 10) continue;
    double d = (double)diff / comp;
    double corr = 1.0;
    if (d < 0.74) {
      double ssub = -0.75 * std::log(1.0 - 4.0 * d / 3.0);
      corr = ssub / d;
    } else {
      corr = 4.0;
    }
    for (int a = 0; a < 4; a++)
      for (int b = a + 1; b < 4; b++) {
        w[a][b] += pc[a][b] * corr;
        w[b][a] += pc[a][b] * corr;
      }
  }
  int idx[4] = {0, 1, 2, 3};
  int k = 0;
  static const int pairIdx[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  for (int p = 0; p < 6; p++) {
    int a = pairIdx[p][0], b = pairIdx[p][1];
    double v = w[a][b] / (pi[a] * pi[b] + 1e-12);
    rates[k++] = v > 1e-9 ? v : 1e-9;
  }
  double mn = rates[0];
  for (int i = 1; i < 6; i++) mn = std::min(mn, rates[i]);
  for (int i = 0; i < 6; i++) rates[i] /= mn;
  (void)idx;
}

static void setupLG(Model &m) {
  m.nstate = 20;
  for (int i = 0; i < 20; i++) m.pi[i] = LG_FREQ[i];
  for (int i = 0; i < 20 * 20; i++) m.Q[i] = 0.0;
  int k = 0;
  for (int i = 0; i < 20; i++)
    for (int j = i + 1; j < 20; j++) {
      double r = LG_EXCH[k++] * 0.01;
      m.Q[i * 20 + j] = r * m.pi[j];
      m.Q[j * 20 + i] = r * m.pi[i];
    }
  for (int i = 0; i < 20; i++) {
    double s = 0;
    for (int j = 0; j < 20; j++) if (j != i) s += m.Q[i * 20 + j];
    m.Q[i * 20 + i] = -s;
  }
  m.normalizeQ();
}

static void setupGTR(Model &m, const double *pi, const double *rates) {
  m.nstate = 4;
  for (int i = 0; i < 4; i++) m.pi[i] = pi[i];
  for (int i = 0; i < 16; i++) m.Q[i] = 0.0;
  static const int pairIdx[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  for (int p = 0; p < 6; p++) {
    int a = pairIdx[p][0], b = pairIdx[p][1];
    m.Q[a * 4 + b] = rates[p] * m.pi[b];
    m.Q[b * 4 + a] = rates[p] * m.pi[a];
  }
  for (int i = 0; i < 4; i++) {
    double s = 0;
    for (int j = 0; j < 4; j++) if (j != i) s += m.Q[i * 4 + j];
    m.Q[i * 4 + i] = -s;
  }
  m.normalizeQ();
}

// ------------------------------------------------------------ search engine

struct Scratch {
  std::vector<float> out, outScale;
  std::vector<float> cur, nxt, sib, t1, t2, t3;
  std::vector<float> curScale, nxtScale;
  std::vector<int> path;
  void init(size_t vs, int nw) {
    out.assign(vs, 0.f); outScale.assign(nw, 0.f);
    cur.assign(vs, 0.f); nxt.assign(vs, 0.f); sib.assign(vs, 0.f);
    t1.assign(vs, 0.f); t2.assign(vs, 0.f); t3.assign(vs, 0.f);
    curScale.assign(nw, 0.f); nxtScale.assign(nw, 0.f);
  }
};

// ------------------------------------------------------------------ engine

struct Engine {
  const Alignment *al = nullptr;
  Model model;
  Tree tree;

  int nstate = 4, ncat = 4;
  int nwork = 0;                 // patterns in the working set
  std::vector<int> wpat;         // working pattern -> original pattern
  std::vector<int> wweight;
  std::vector<uint8_t> wseq;     // ntax * nwork

  std::vector<float> clv;        // internal nodes: nwork*ncat*nstate
  std::vector<float> scl;        // internal nodes: nwork (log10 scale)
  std::vector<int> slot;         // node -> clv slot (-1 for leaves)
  std::vector<float> pmat;       // node -> ncat*nstate*nstate
  std::vector<int> post;         // postorder of internal nodes
  std::vector<int> postAll;      // postorder of all nodes
  int ninternal = 0;
  int threads = 1;

  size_t clvStride() const { return (size_t)ncat * nstate; }
  float *clvOf(int v) { return clv.data() + (size_t)slot[v] * nwork * clvStride(); }
  const float *clvOf(int v) const { return clv.data() + (size_t)slot[v] * nwork * clvStride(); }
  float *sclOf(int v) { return scl.data() + (size_t)slot[v] * nwork; }
  const float *sclOf(int v) const { return scl.data() + (size_t)slot[v] * nwork; }
  const float *pmatOf(int v) const { return pmat.data() + (size_t)v * ncat * nstate * nstate; }

  void allocate() {
    slot.assign(tree.nodes.size(), -1);
    ninternal = 0;
    for (size_t v = 0; v < tree.nodes.size(); v++)
      if (!tree.isLeaf((int)v)) slot[v] = ninternal++;
    clv.assign((size_t)ninternal * nwork * clvStride(), 0.0f);
    scl.assign((size_t)ninternal * nwork, 0.0f);
    pmat.assign(tree.nodes.size() * (size_t)ncat * nstate * nstate, 0.0f);
    buildPostorder();
  }

  void buildPostorder() {
    post.clear(); postAll.clear();
    std::vector<std::pair<int, int> > st;
    st.push_back(std::make_pair(tree.root, 0));
    while (!st.empty()) {
      int v = st.back().first;
      int stage = st.back().second;
      if (stage == 0) {
        st.back().second = 1;
        for (int i = 0; i < 2; i++) {
          int c = tree.nodes[v].ch[i];
          if (c >= 0) st.push_back(std::make_pair(c, 0));
        }
      } else {
        postAll.push_back(v);
        if (!tree.isLeaf(v)) post.push_back(v);
        st.pop_back();
      }
    }
  }

  void updatePmat(int v) {
    if (v == tree.root) return;
    double t = tree.nodes[v].len;
    if (t < 1e-9) t = 1e-9;
    static thread_local std::vector<double> tmp;
    tmp.resize((size_t)ncat * nstate * nstate);
    for (int c = 0; c < ncat; c++)
      model.pMatrix(t, c, tmp.data() + (size_t)c * nstate * nstate);
    float *dst = pmat.data() + (size_t)v * ncat * nstate * nstate;
    for (size_t i = 0; i < tmp.size(); i++) dst[i] = (float)tmp[i];
  }

  void updateAllPmat() {
    for (size_t v = 0; v < tree.nodes.size(); v++) updatePmat((int)v);
  }

  // contribution of child c to the state of its parent
  void childContribution(int child, float *out) const {
    const float *P = pmatOf(child);
    if (tree.isLeaf(child)) {
      const uint8_t *sq = wseq.data() + (size_t)tree.nodes[child].leaf * nwork;
      for (int p = 0; p < nwork; p++) {
        uint8_t st = sq[p];
        float *o = out + (size_t)p * clvStride();
        if (st == 255) {
          for (int c = 0; c < ncat; c++)
            for (int s = 0; s < nstate; s++) o[c * nstate + s] = 1.0f;
        } else {
          for (int c = 0; c < ncat; c++) {
            const float *pc = P + (size_t)c * nstate * nstate + st;
            float *oc = o + c * nstate;
            for (int s = 0; s < nstate; s++) oc[s] = pc[s * nstate];
          }
        }
      }
    } else {
      const float *D = clvOf(child);
      for (int p = 0; p < nwork; p++) {
        float *o = out + (size_t)p * clvStride();
        for (int c = 0; c < ncat; c++) {
          const float *pc = P + (size_t)c * nstate * nstate;
          const float *dc = D + (size_t)p * clvStride() + c * nstate;
          float *oc = o + c * nstate;
          for (int s = 0; s < nstate; s++) {
            float sum = 0;
            const float *row = pc + s * nstate;
            for (int s2 = 0; s2 < nstate; s2++) sum += row[s2] * dc[s2];
            oc[s] = sum;
          }
        }
      }
    }
  }

  // compute conditional likelihood vector of node v from its two children
  void computeNode(int v) {
    int c1 = tree.nodes[v].ch[0], c2 = tree.nodes[v].ch[1];
    float *D = clvOf(v);
    float *S = sclOf(v);
    static thread_local std::vector<float> t1, t2;
    t1.resize((size_t)nwork * clvStride());
    t2.resize((size_t)nwork * clvStride());
    childContribution(c1, t1.data());
    childContribution(c2, t2.data());
    const float *P1 = pmatOf(c1);
    const float *P2 = pmatOf(c2);
    const float *S1 = tree.isLeaf(c1) ? nullptr : sclOf(c1);
    const float *S2 = tree.isLeaf(c2) ? nullptr : sclOf(c2);
    for (int p = 0; p < nwork; p++) {
      const float *a = t1.data() + (size_t)p * clvStride();
      const float *b = t2.data() + (size_t)p * clvStride();
      float *o = D + (size_t)p * clvStride();
      for (int c = 0; c < ncat; c++) {
        const float *p1 = P1 + (size_t)c * nstate * nstate;
        const float *p2 = P2 + (size_t)c * nstate * nstate;
        const float *ac = a + c * nstate, *bc = b + c * nstate;
        float *oc = o + c * nstate;
        for (int s = 0; s < nstate; s++) {
          float s1 = 0, s2 = 0;
          const float *r1 = p1 + s * nstate, *r2 = p2 + s * nstate;
          for (int s2i = 0; s2i < nstate; s2i++) {
            s1 += r1[s2i] * ac[s2i];
            s2 += r2[s2i] * bc[s2i];
          }
          oc[s] = s1 * s2;
        }
      }
      double sc = (S1 ? (double)S1[p] : 0.0) + (S2 ? (double)S2[p] : 0.0);
      float mx = 0;
      for (size_t i = 0; i < clvStride(); i++) mx = std::max(mx, o[i]);
      if (mx < 1e-10f) {
        for (size_t i = 0; i < clvStride(); i++) o[i] *= 1e10f;
        sc += 10.0;
        mx = 0;
        for (size_t i = 0; i < clvStride(); i++) mx = std::max(mx, o[i]);
        if (mx < 1e-10f) {
          for (size_t i = 0; i < clvStride(); i++) o[i] *= 1e10f;
          sc += 10.0;
        }
      }
      S[p] = (float)sc;
    }
  }

  void computeAll() {
    for (int v : post) computeNode(v);
  }

  void updatePath(int v) {
    for (int x = v; x != -1; x = tree.nodes[x].parent) computeNode(x);
  }

  double logLikelihood(int limit = -1) const {
    const float *D = clvOf(tree.root);
    const float *S = sclOf(tree.root);
    double total = 0;
    const double ln10 = std::log(10.0);
    int np = (limit < 0 || limit > nwork) ? nwork : limit;
    for (int p = 0; p < np; p++) {
      double sum = 0;
      for (int c = 0; c < ncat; c++) {
        const float *dc = D + (size_t)p * clvStride() + c * nstate;
        double s = 0;
        for (int i = 0; i < nstate; i++) s += model.pi[i] * dc[i];
        sum += s / ncat;
      }
      if (sum <= 0) return -1e300;
      total += wweight[p] * (std::log(sum) - (double)S[p] * ln10);
    }
    return total;
  }

  // outside-of-subtree likelihood vector at node u (data not below u)
  void computeOutside(int u, Scratch &sc) {
    sc.path.clear();
    for (int x = u; x != -1; x = tree.nodes[x].parent) sc.path.push_back(x);
    std::reverse(sc.path.begin(), sc.path.end());
    for (int p = 0; p < nwork; p++) {
      float *c = sc.cur.data() + (size_t)p * clvStride();
      for (int cc = 0; cc < ncat; cc++)
        for (int s = 0; s < nstate; s++) c[cc * nstate + s] = (float)model.pi[s];
      sc.curScale[p] = 0.f;
    }
    for (size_t i = 0; i + 1 < sc.path.size(); i++) {
      int w = sc.path[i], ch = sc.path[i + 1];
      int sib = tree.otherChild(w, ch);
      childContribution(sib, sc.sib.data());
      const float *P = pmatOf(ch);
      const float *sclSib = tree.isLeaf(sib) ? nullptr : sclOf(sib);
      for (int p = 0; p < nwork; p++) {
        const float *cu = sc.cur.data() + (size_t)p * clvStride();
        const float *sb = sc.sib.data() + (size_t)p * clvStride();
        float *nx = sc.nxt.data() + (size_t)p * clvStride();
        for (int cc = 0; cc < ncat; cc++) {
          const float *pc = P + (size_t)cc * nstate * nstate;
          const float *cuc = cu + cc * nstate, *sbc = sb + cc * nstate;
          float *nxc = nx + cc * nstate;
          for (int s = 0; s < nstate; s++) nxc[s] = 0.f;
          for (int sw = 0; sw < nstate; sw++) {
            float f = cuc[sw] * sbc[sw];
            if (f == 0.f) continue;
            const float *row = pc + sw * nstate;
            for (int sch = 0; sch < nstate; sch++) nxc[sch] += f * row[sch];
          }
        }
        double scv = (double)sc.curScale[p] + (sclSib ? (double)sclSib[p] : 0.0);
        float mx = 0;
        for (size_t k = 0; k < clvStride(); k++) mx = std::max(mx, nx[k]);
        if (mx < 1e-10f) {
          for (size_t k = 0; k < clvStride(); k++) nx[k] *= 1e10f;
          scv += 10.0;
          mx = 0;
          for (size_t k = 0; k < clvStride(); k++) mx = std::max(mx, nx[k]);
          if (mx < 1e-10f) {
            for (size_t k = 0; k < clvStride(); k++) nx[k] *= 1e10f;
            scv += 10.0;
          }
        }
        sc.nxtScale[p] = (float)scv;
      }
      sc.cur.swap(sc.nxt);
      sc.curScale.swap(sc.nxtScale);
    }
    std::copy(sc.cur.begin(), sc.cur.end(), sc.out.begin());
    std::copy(sc.curScale.begin(), sc.curScale.end(), sc.outScale.begin());
  }

  // likelihood of the two NNI alternatives around edge (u,v)
  void evalNNI(int u, int v, Scratch &sc, double &l0, double &l1, double &l2) {
    int c1 = tree.nodes[v].ch[0], c2 = tree.nodes[v].ch[1];
    int s = tree.otherChild(u, v);
    computeOutside(u, sc);
    childContribution(s, sc.t1.data());   // contribution of s to u
    childContribution(c1, sc.t2.data());   // contribution of c1 to v
    childContribution(c2, sc.t3.data());   // contribution of c2 to v
    const float *Puv = pmatOf(v);
    const float *scS = tree.isLeaf(s) ? nullptr : sclOf(s);
    const float *sc1 = tree.isLeaf(c1) ? nullptr : sclOf(c1);
    const float *sc2 = tree.isLeaf(c2) ? nullptr : sclOf(c2);
    const double ln10 = std::log(10.0);
    double acc0 = 0, acc1 = 0, acc2 = 0;
    for (int p = 0; p < nwork; p++) {
      const float *ou = sc.out.data() + (size_t)p * clvStride();
      const float *su = sc.t1.data() + (size_t)p * clvStride();
      const float *v1 = sc.t2.data() + (size_t)p * clvStride();
      const float *v2 = sc.t3.data() + (size_t)p * clvStride();
      double x0 = 0, x1 = 0, x2 = 0;
      for (int c = 0; c < ncat; c++) {
        double s0 = 0, s1 = 0, s2 = 0;
        const float *ouC = ou + c * nstate, *suC = su + c * nstate;
        const float *v1C = v1 + c * nstate, *v2C = v2 + c * nstate;
        for (int suu = 0; suu < nstate; suu++) {
          double A = ouC[suu] * suC[suu];
          double B1 = ouC[suu] * v1C[suu];
          double B2 = ouC[suu] * v2C[suu];
          const float *row = Puv + (size_t)c * nstate * nstate + suu * nstate;
          double t0 = 0, t1 = 0, t2 = 0;
          for (int sv = 0; sv < nstate; sv++) {
            double pp = row[sv];
            t0 += pp * v1C[sv] * v2C[sv];
            t1 += pp * v2C[sv] * suC[sv];
            t2 += pp * v1C[sv] * suC[sv];
          }
          s0 += A * t0;
          s1 += B1 * t1;
          s2 += B2 * t2;
        }
        x0 += s0 / ncat;
        x1 += s1 / ncat;
        x2 += s2 / ncat;
      }
      double scv = (double)sc.outScale[p] + (scS ? (double)scS[p] : 0.0) +
                   (sc1 ? (double)sc1[p] : 0.0) + (sc2 ? (double)sc2[p] : 0.0);
      double add = scv * ln10;
      acc0 += wweight[p] * (std::log(std::max(x0, 1e-300)) - add);
      acc1 += wweight[p] * (std::log(std::max(x1, 1e-300)) - add);
      acc2 += wweight[p] * (std::log(std::max(x2, 1e-300)) - add);
    }
    l0 = acc0; l1 = acc1; l2 = acc2;
  }

  // log likelihood of the tree with the length of edge (u,v) set to t
  double edgeLogL(int u, int v, double t, Scratch &sc, std::vector<double> &pbuf) {
    int s = tree.otherChild(u, v);
    computeOutside(u, sc);
    childContribution(s, sc.t1.data());
    const float *Dv = clvOf(v);
    const float *sclS = tree.isLeaf(s) ? nullptr : sclOf(s);
    const float *sclV = sclOf(v);
    for (int c = 0; c < ncat; c++)
      model.pMatrix(t, c, pbuf.data() + (size_t)c * nstate * nstate);
    const double ln10 = std::log(10.0);
    double total = 0;
    for (int p = 0; p < nwork; p++) {
      const float *ou = sc.out.data() + (size_t)p * clvStride();
      const float *su = sc.t1.data() + (size_t)p * clvStride();
      double sum = 0;
      for (int c = 0; c < ncat; c++) {
        const float *ouC = ou + c * nstate, *suC = su + c * nstate;
        const float *dvC = Dv + (size_t)p * clvStride() + c * nstate;
        const double *pc = pbuf.data() + (size_t)c * nstate * nstate;
        double s = 0;
        for (int suu = 0; suu < nstate; suu++) {
          double A = ouC[suu] * suC[suu];
          const double *row = pc + suu * nstate;
          double inner = 0;
          for (int sv = 0; sv < nstate; sv++) inner += row[sv] * dvC[sv];
          s += A * inner;
        }
        sum += s / ncat;
      }
      double scv = (double)sc.outScale[p] + (sclS ? (double)sclS[p] : 0.0) +
                   (double)sclV[p];
      total += wweight[p] * (std::log(std::max(sum, 1e-300)) - scv * ln10);
    }
    return total;
  }

  void setLength(int v, double t) {
    if (t < 1e-8) t = 1e-8;
    if (t > 10.0) t = 10.0;
    tree.nodes[v].len = t;
    updatePmat(v);
    int p = tree.nodes[v].parent;
    if (p >= 0) updatePath(p);
  }

  void applyNNI(int u, int v, int alt) {
    int c1 = tree.nodes[v].ch[0], c2 = tree.nodes[v].ch[1];
    int s = tree.otherChild(u, v);
    if (alt == 1) {
      tree.nodes[u].ch[0] = v; tree.nodes[u].ch[1] = c1;
      tree.nodes[v].ch[0] = c2; tree.nodes[v].ch[1] = s;
      tree.nodes[c1].parent = u;
      tree.nodes[c2].parent = v;
      tree.nodes[s].parent = v;
    } else {
      tree.nodes[u].ch[0] = v; tree.nodes[u].ch[1] = c2;
      tree.nodes[v].ch[0] = c1; tree.nodes[v].ch[1] = s;
      tree.nodes[c2].parent = u;
      tree.nodes[c1].parent = v;
      tree.nodes[s].parent = v;
    }
    computeNode(v);
    updatePath(u);
    buildPostorder();
  }
};

// ------------------------------------------------------------------ search

struct Searcher {
  Engine &eng;
  double deadline;
  int threads;
  explicit Searcher(Engine &e, double dl, int th) : eng(e), deadline(dl), threads(th) {}

  bool outOfTime() const { return wallTime() > deadline; }

  // steepest-ascent NNI rounds
  void nniRounds(double &curLL) {
    std::vector<int> cand;
    for (size_t v = 0; v < eng.tree.nodes.size(); v++) {
      if (v == (size_t)eng.tree.root) continue;
      if (eng.tree.isLeaf((int)v)) continue;
      cand.push_back((int)v);
    }
    std::vector<double> l0(cand.size()), l1(cand.size()), l2(cand.size());
    while (!outOfTime()) {
      parallelFor(threads, 0, (long)cand.size(), [&](long i) {
        Scratch sc;
        sc.init(eng.nwork * eng.clvStride(), eng.nwork);
        int v = cand[i], u = eng.tree.nodes[v].parent;
        double a, b, c;
        eng.evalNNI(u, v, sc, a, b, c);
        l0[i] = a; l1[i] = b; l2[i] = c;
      });
      double best = 0;
      size_t bi = 0;
      int balt = 0;
      for (size_t i = 0; i < cand.size(); i++) {
        double d1 = l1[i] - l0[i], d2 = l2[i] - l0[i];
        double d = std::max(d1, d2);
        if (d > best) { best = d; bi = i; balt = (d1 >= d2) ? 1 : 2; }
      }
      if (best < 1e-4) break;
      int v = cand[bi], u = eng.tree.nodes[v].parent;
      eng.applyNNI(u, v, balt);
      curLL = eng.logLikelihood();
      std::fprintf(stderr, "[nni] round improvement %.3f  logL %.4f  t=%.1f\n", best,
                   curLL, wallTime());
    }
  }

  // optimise all branch lengths by local golden section search
  void optimiseBranches(double &curLL, int maxPasses) {
    std::vector<double> pbuf((size_t)eng.ncat * eng.nstate * eng.nstate);
    std::vector<int> edges;
    for (size_t v = 0; v < eng.tree.nodes.size(); v++) {
      if (v == (size_t)eng.tree.root) continue;
      if (eng.tree.isLeaf((int)v)) continue;
      edges.push_back((int)v);
    }
    for (int pass = 0; pass < maxPasses && !outOfTime(); pass++) {
      double before = curLL;
      for (size_t i = 0; i < edges.size(); i++) {
        if (outOfTime()) break;
        int v = edges[i], u = eng.tree.nodes[v].parent;
        Scratch sc;
        sc.init(eng.nwork * eng.clvStride(), eng.nwork);
        double t0 = eng.tree.nodes[v].len;
        double lo = std::log(1e-4), hi = std::log(5.0);
        const double gr = 0.6180339887498949;
        double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
        double f1 = eng.edgeLogL(u, v, std::exp(x1), sc, pbuf);
        double f2 = eng.edgeLogL(u, v, std::exp(x2), sc, pbuf);
        for (int it = 0; it < 12; it++) {
          if (f1 < f2) {
            hi = x2; x2 = x1; f2 = f1;
            x1 = hi - gr * (hi - lo);
            f1 = eng.edgeLogL(u, v, std::exp(x1), sc, pbuf);
          } else {
            lo = x1; x1 = x2; f1 = f2;
            x2 = lo + gr * (hi - lo);
            f2 = eng.edgeLogL(u, v, std::exp(x2), sc, pbuf);
          }
        }
        double tbest = (f1 > f2) ? std::exp(x1) : std::exp(x2);
        double fbest = std::max(f1, f2);
        double fcur = eng.edgeLogL(u, v, t0, sc, pbuf);
        if (fbest > fcur + 1e-6) {
          eng.setLength(v, tbest);
          curLL += fbest - fcur;
        }
      }
      curLL = eng.logLikelihood();
      std::fprintf(stderr, "[bl ] pass %d logL %.4f t=%.1f\n", pass, curLL, wallTime());
      if (curLL - before < 1e-3) break;
    }
  }
};

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <msa.fasta> <out.nwk> <threads>\n", argv[0]);
    return 1;
  }
  std::string msa = argv[1], out = argv[2];
  int threads = std::atoi(argv[3]);
  if (threads < 1) threads = 1;

  std::vector<std::string> names, seqs;
  if (!readFasta(msa, names, seqs)) {
    std::fprintf(stderr, "cannot read %s\n", msa.c_str());
    return 1;
  }
  size_t lmin = seqs[0].size(), lmax = seqs[0].size();
  for (auto &s : seqs) { lmin = std::min(lmin, s.size()); lmax = std::max(lmax, s.size()); }
  if (lmin != lmax) for (auto &s : seqs) s.resize(lmax, '-');
  Alignment al;
  buildAlignment(names, seqs, al);
  std::fprintf(stderr, "taxa=%d columns=%d patterns=%d protein=%d\n", al.ntax, al.ncol,
               al.npat, (int)al.protein);
  if (al.ntax < 3) {
    Tree tr;
    tr.names = al.names;
    writeNewick(tr, out);
    return 0;
  }

  // time budget: generous but safely below the benchmark caps
  double budget;
  if (al.ntax <= 500) budget = 240;
  else if (al.ntax <= 1500) budget = 1200;
  else if (al.ntax <= 3000) budget = 3000;
  else if (al.ntax <= 6000) budget = 5400;
  else budget = 9000;
  double deadline = budget;

  // working set of patterns, bounded by a memory budget for the vectors
  double memBudget = 8.0e9;
  int ninternal = al.ntax - 1;
  double perPat = (double)ninternal * (4.0 * al.nstate + 1) * 4.0;
  int nwork = al.npat;
  if (perPat * nwork > memBudget) nwork = (int)(memBudget / perPat);
  if (nwork < 64) nwork = std::min(al.npat, 64);
  std::vector<int> wpat;
  wpat.reserve(nwork);
  if (nwork >= al.npat) {
    for (int i = 0; i < al.npat; i++) wpat.push_back(i);
  } else {
    uint64_t rng = 1234567891234567ULL;
    std::vector<int> idx(al.npat);
    for (int i = 0; i < al.npat; i++) idx[i] = i;
    for (int i = al.npat - 1; i > 0; i--) {
      int j = (int)(splitmix64(rng) % (uint64_t)(i + 1));
      std::swap(idx[i], idx[j]);
    }
    idx.resize(nwork);
    std::sort(idx.begin(), idx.end());
    wpat = idx;
  }
  std::fprintf(stderr, "working patterns=%d of %d\n", (int)wpat.size(), al.npat);

  // distances for the starting tree
  int ndistPat = std::min((int)wpat.size(), 2000);
  std::vector<int> dpats(wpat.begin(), wpat.begin() + ndistPat);
  std::vector<float> D;
  computeDistances(al, dpats, D, threads);
  if (!al.protein) {
    for (size_t i = 0; i < D.size(); i++) {
      float d = D[i];
      if (d < 0.74f) {
        double x = -0.75 * std::log(1.0 - 4.0 * d / 3.0);
        D[i] = (float)std::min(3.0, x);
      } else D[i] = 3.0f;
    }
  }
  Tree tree;
  buildNJ(D, al.ntax, tree);
  tree.names = al.names;
  D.clear(); D.shrink_to_fit();

  // model
  Model model;
  model.ncat = 4;
  if (al.protein) {
    setupLG(model);
  } else {
    double pi[4], rates[6];
    estimateDNA(al, wpat, pi, rates);
    setupGTR(model, pi, rates);
  }
  model.eigen();
  model.alpha = 1.0;
  discreteGamma(model.alpha, model.ncat, model.rates);

  Engine eng;
  eng.al = &al;
  eng.model = model;
  eng.tree = tree;
  eng.nstate = model.nstate;
  eng.ncat = model.ncat;
  eng.nwork = (int)wpat.size();
  eng.threads = threads;
  eng.wpat = wpat;
  eng.wweight.resize(wpat.size());
  eng.wseq.assign((size_t)al.ntax * eng.nwork, 255);
  for (int k = 0; k < eng.nwork; k++) {
    eng.wweight[k] = al.weight[wpat[k]];
    int p = wpat[k];
    for (int t = 0; t < al.ntax; t++)
      eng.wseq[(size_t)t * eng.nwork + k] = al.seq[(size_t)t * al.npat + p];
  }
  eng.allocate();
  eng.updateAllPmat();
  eng.computeAll();
  if (getenv("TL_DEBUG")) {
    fprintf(stderr, "nodes=%zu internal=%d nwork=%d\n", eng.tree.nodes.size(), eng.ninternal, eng.nwork);
    for (int i = 0; i < eng.model.nstate; i++) fprintf(stderr, "ev[%d]=%.6g pi=%.4g\n", i, eng.model.ev[i], eng.model.pi[i]);
    for (int i = 0; i < eng.model.nstate; i++) { for (int j=0;j<eng.model.nstate;j++) fprintf(stderr,"Q %.6g ",eng.model.Q[i*eng.model.nstate+j]); fprintf(stderr,"\n"); }
    for (int i = 0; i < eng.model.nstate; i++) { for (int j=0;j<eng.model.nstate;j++) fprintf(stderr,"evec %.6g ",eng.model.evec[i*eng.model.nstate+j]); fprintf(stderr,"\n"); }
    for (int c = 0; c < eng.model.ncat; c++) fprintf(stderr, "rate[%d]=%.6g\n", c, eng.model.rates[c]);
    std::vector<double> pdb((size_t)eng.ncat*eng.nstate*eng.nstate);
    eng.model.pMatrix(0.1, 0, pdb.data());
    for (int i=0;i<eng.nstate;i++){ for(int j=0;j<eng.nstate;j++) fprintf(stderr,"%.4f ",pdb[i*eng.nstate+j]); fprintf(stderr,"\n"); }
    for (size_t v=55; v<eng.tree.nodes.size() && v<75; v++) {
      fprintf(stderr,"node %zu leaf=%d parent=%d ch=%d,%d len=%g\n", v, eng.tree.nodes[v].leaf, eng.tree.nodes[v].parent, eng.tree.nodes[v].ch[0], eng.tree.nodes[v].ch[1], eng.tree.nodes[v].len);
    }
    const float *D = eng.clvOf(eng.tree.root);
    for (int p=0;p<2;p++){ fprintf(stderr,"root pat %d:",p); for(int c=0;c<eng.ncat;c++) for(int s=0;s<eng.nstate;s++) fprintf(stderr," %.5g", D[(size_t)p*eng.clvStride()+c*eng.nstate+s]); fprintf(stderr,"\n"); }
  }
  double curLL = eng.logLikelihood();
  std::fprintf(stderr, "initial logL %.4f\n", curLL);
  if (getenv("TL_DUMP")) {
    FILE *fp = fopen(getenv("TL_DUMP"), "w");
    fprintf(fp, "NT %d\nNR %d\nNS %d\nNC %d\n", al.ntax, (int)eng.tree.nodes.size(), eng.nstate, eng.ncat);
    for (int i = 0; i < eng.nstate; i++) fprintf(fp, "PI %.17g\n", eng.model.pi[i]);
    for (int i = 0; i < eng.ncat; i++) fprintf(fp, "RATE %.17g\n", eng.model.rates[i]);
    for (int i = 0; i < eng.model.nstate*eng.model.nstate; i++) fprintf(fp, "Q %.17g\n", eng.model.Q[i]);
    for (size_t v = 0; v < eng.tree.nodes.size(); v++)
      fprintf(fp, "NODE %zu %d %d %d %.17g\n", v, eng.tree.nodes[v].parent, eng.tree.nodes[v].ch[0],
              eng.tree.nodes[v].ch[1], eng.tree.nodes[v].len);
    for (int p = 0; p < eng.nwork; p++) fprintf(fp, "PAT %d %d\n", eng.wpat[p], eng.wweight[p]);
    fclose(fp);
  }
  if (getenv("TL_DEBUG")) {
    Scratch sc;
    sc.init(eng.nwork * eng.clvStride(), eng.nwork);
    int cnt = 0;
    for (int v : eng.post) {
      if (v == eng.tree.root) continue;
      if (++cnt > 4) break;
      int u = eng.tree.nodes[v].parent;
      double a,b,c;
      eng.evalNNI(u, v, sc, a, b, c);
      // independent check: outside(u) * D[u]
      eng.computeOutside(u, sc);
      const float *ou = sc.out.data();
      const float *Du = eng.clvOf(u);
      double tot = 0;
      for (int p = 0; p < eng.nwork; p++) {
        double sum = 0;
        for (int cc = 0; cc < eng.ncat; cc++) {
          double s = 0;
          for (int st = 0; st < eng.nstate; st++)
            s += ou[(size_t)p*eng.clvStride()+cc*eng.nstate+st] * Du[(size_t)p*eng.clvStride()+cc*eng.nstate+st];
          sum += s/eng.ncat;
        }
        tot += eng.wweight[p]*(std::log(sum) - (double)(sc.outScale[p]+eng.sclOf(u)[p])*std::log(10.0));
      }
      std::fprintf(stderr, "check v=%d u=%d l0=%.4f outD=%.4f rootLL=%.4f\n", v, u, a, tot, eng.logLikelihood());
      {
        const float *Dr = eng.clvOf(eng.tree.root);
        int p = 0;
        double rootval = 0;
        for (int cc = 0; cc < eng.ncat; cc++) {
          double ss = 0;
          for (int st = 0; st < eng.nstate; st++) ss += eng.model.pi[st]*Dr[(size_t)p*eng.clvStride()+cc*eng.nstate+st];
          rootval += ss/eng.ncat;
        }
        double outval = 0;
        for (int cc = 0; cc < eng.ncat; cc++) {
          double ss = 0;
          for (int st = 0; st < eng.nstate; st++) ss += ou[(size_t)p*eng.clvStride()+cc*eng.nstate+st]*Du[(size_t)p*eng.clvStride()+cc*eng.nstate+st];
          outval += ss/eng.ncat;
        }
        std::fprintf(stderr,"   pat0 rootval=%.6g scale=%.3f | outval=%.6g outscale=%.3f uscale=%.3f\n",
          rootval, eng.sclOf(eng.tree.root)[p], outval, sc.outScale[p], eng.sclOf(u)[p]);
      }
    }
  }

  // global branch length scaling
  {
    double base[512];
    std::vector<double> lens;
    for (size_t v = 0; v < eng.tree.nodes.size(); v++) lens.push_back(eng.tree.nodes[v].len);
    double bestF = 1.0, bestLL = curLL;
    for (double f : {0.25, 0.5, 1.0, 2.0, 4.0, 8.0}) {
      for (size_t v = 0; v < eng.tree.nodes.size(); v++)
        eng.tree.nodes[v].len = lens[v] * f;
      eng.updateAllPmat();
      eng.computeAll();
      double ll = eng.logLikelihood();
      if (ll > bestLL) { bestLL = ll; bestF = f; }
    }
    for (size_t v = 0; v < eng.tree.nodes.size(); v++)
      eng.tree.nodes[v].len = lens[v] * bestF;
    eng.updateAllPmat();
    eng.computeAll();
    curLL = eng.logLikelihood();
    std::fprintf(stderr, "scale factor %g -> logL %.4f\n", bestF, curLL);
  }

  Searcher srch(eng, deadline, threads);
  srch.optimiseBranches(curLL, 2);
  srch.nniRounds(curLL);
  srch.optimiseBranches(curLL, 2);
  srch.nniRounds(curLL);
  srch.optimiseBranches(curLL, 1);

  writeNewick(eng.tree, out);
  std::fprintf(stderr, "final logL %.4f  elapsed %.1f\n", curLL, wallTime());
  return 0;
}


