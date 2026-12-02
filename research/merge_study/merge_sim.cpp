// merge_sim.cpp: the border merge of a whole image, simulated sequentially on the CPU (exact, no GPU, no races).
//
//   merge_sim IMAGE.pgm [T=32]
//
// Design study for "set each parent once" (idea N15, 2026-11-12). The GPU counters say that a pixel whose parent has
// to change in the border phase is linked 1.5-2.0 times. This tool asks why, and what a better merge would have to do:
//   1. tile trees as the tile kernel builds them (column segments with a stack, then zips), committed to one record
//      per pixel (parent level, parent index);
//   2. the border merge as a sequence of zips, in several organisations (the order and the set of extra pairs);
//      counted: link attempts, links, pixels whose parent changed (the minimum number of links), how often each pixel
//      was relinked, finds, steps per find, the longest zip;
//   3. the final tree (checked against the reference of the benchmark), its heavy paths (how chain-like is it?), and
//      how many of the needed parent changes are interleavings on a long chain.
// Counts are a CPU proxy of the work, never a timing. The GPU runs the same zips concurrently and with jump pointers,
// so its step counts are lower; link counts are comparable.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../../cuda/bench/maxtree_ref.hpp"

struct Rec
{
  int32_t level, index; // parent level, parent index; index -1 = root
};
static inline bool rec_less(const Rec& a, const Rec& b) // "smaller word": brighter parent, then smaller index
{
  if (a.index < 0 || b.index < 0)
    return a.index >= 0 && b.index < 0;
  return a.level != b.level ? a.level > b.level : a.index < b.index;
}

struct Sim
{
  int W = 0, H = 0, T = 32;
  std::vector<int> f;
  std::vector<Rec> P;
  std::vector<uint8_t> nchg;
  long long zips = 0, attempts = 0, links = 0, finds = 0, steps = 0, maxzip = 0, jumps = 0;
  long long findhist[24] = {}, findmass[24] = {}, ziphist[24] = {};
  // jump pointers as in the GPU kernel (pkj_find): for a node of a tile tree, the node D steps up its own tile tree
  // and an upper bound of the level drop to it (6-bit code). Several strides can be active; the longest allowed jump
  // is taken. A find uses jumps after `after` plain steps.
  struct Jump
  {
    const int32_t* target; // global index, -1 = none
    const uint8_t* code;
  };
  std::vector<Jump> jump_levels; // longest stride first
  int after = 4;
  const uint8_t* on_trunk = nullptr; // optional: 1 for pixels of the longest heavy path (statistics only)
  long long steps_on_trunk = 0, jumps_on_trunk = 0, finds_from_trunk = 0;
  static int decode(unsigned code) { return int((code & 7u) + 1u) << (2 * (code >> 3)); }
  static unsigned encode(int delta)
  {
    for (int e = 0; e < 8; ++e)
    {
      const int m = (delta + (1 << (2 * e)) - 1) >> (2 * e);
      if (m <= 8)
        return unsigned(e << 3) | unsigned(std::max(m, 1) - 1);
    }
    return 63u;
  }

  void reset_counters()
  {
    zips = attempts = links = finds = steps = maxzip = jumps = 0;
    steps_on_trunk = jumps_on_trunk = finds_from_trunk = 0;
    std::fill(std::begin(findhist), std::end(findhist), 0);
    std::fill(std::begin(findmass), std::end(findmass), 0);
    std::fill(std::begin(ziphist), std::end(ziphist), 0);
    std::fill(nchg.begin(), nchg.end(), uint8_t(0));
  }
  static int bin(long long n)
  {
    int b = 0;
    for (long long v = n + 1; v > 1; v >>= 1)
      ++b;
    return std::min(b, 23);
  }
  int find(int a, int own, int& level_A)
  {
    const int level = level_A;
    int root = a, lev = own;
    long long n = 0, nj = 0;
    bool exact = true;
    if (on_trunk)
      finds_from_trunk += on_trunk[a];
    for (;;)
    {
      const Rec w = P[root];
      if (n >= after && !jump_levels.empty())
      {
        bool jumped = false;
        for (const Jump& J : jump_levels)
        {
          const int t = J.target[root];
          if (t < 0)
            continue;
          const int lb = lev - decode(J.code[root]);
          if (lb >= level)
          {
            root = t;
            lev = lb;
            exact = false;
            jumped = true;
            break;
          }
        }
        if (jumped)
        {
          ++nj;
          if (on_trunk)
            jumps_on_trunk += on_trunk[root];
          continue;
        }
      }
      if (w.index >= 0 && level <= w.level)
      {
        lev = w.level;
        root = w.index;
        exact = true;
        ++n;
        if (on_trunk)
          steps_on_trunk += on_trunk[root];
      }
      else
        break;
    }
    ++finds;
    steps += n;
    jumps += nj;
    ++findhist[bin(n + nj)];
    findmass[bin(n + nj)] += n + nj;
    level_A = exact ? lev : f[root];
    return root;
  }
  void link_done(int b)
  {
    ++links;
    if (nchg[b] < 255)
      ++nchg[b];
  }
  void zip(int a, int b)
  {
    ++zips;
    long long att = 0;
    int own_a = f[a], own_b = f[b];
    if (own_b < own_a)
    {
      std::swap(a, b);
      std::swap(own_a, own_b);
    }
    int level = own_a, A_level = level, B_level = level;
    a = find(a, own_a, A_level);
    b = find(b, own_b, B_level);
    while (a != b)
    {
      if (A_level == B_level && b < a)
        std::swap(a, b);
      const Rec neww{A_level, a};
      const Rec old = P[b];
      const bool same = old.index == neww.index && old.level == neww.level;
      const bool smaller = rec_less(neww, old);
      ++att;
      if (smaller)
      {
        P[b] = neww;
        link_done(b);
      }
      if (old.index < 0 || same)
        break;
      if (smaller) // linked: b's former parent joins a's chain
      {
        const int new_b = a, own_new_b = A_level;
        level = old.level;
        A_level = level;
        B_level = level;
        a = find(old.index, level, A_level);
        b = find(new_b, own_new_b, B_level);
      }
      else
      {
        B_level = level;
        b = find(old.index, old.level, B_level);
      }
    }
    attempts += att;
    maxzip = std::max(maxzip, att);
    ++ziphist[bin(att)];
  }
};

// The tile kernel, sequentially (qt_tile_1d: K = 8 column segments with a stack, segment joins, horizontal zips with
// the in-tile filter, flatten). Writes the committed records of one tile and returns the tile root (global index).
static int build_tile(const Sim& g, int bx, int by, std::vector<Rec>& out)
{
  const int T = g.T, K = 8, S = T / K;
  const int w = std::min(T, g.W - bx), h = std::min(T, g.H - by);
  static std::vector<int> f, stack;
  static std::vector<Rec> P;
  f.assign(T * T, 0);
  P.assign(T * T, Rec{0, -1});
  stack.assign(T, 0);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      f[y * T + x] = g.f[size_t(by + y) * g.W + bx + x];
  auto F = [&](int x, int y) { return f[y * T + x]; };
  auto find = [&](int a, int own, int& level_A) {
    const int level = level_A;
    int root = a, root_level = own;
    Rec wd = P[a];
    while (wd.index >= 0 && level <= wd.level)
    {
      root = wd.index;
      root_level = wd.level;
      wd = P[root];
    }
    level_A = root_level;
    return root;
  };
  auto zip = [&](int a, int b) {
    int own_a = f[a], own_b = f[b];
    if (own_b < own_a)
    {
      std::swap(a, b);
      std::swap(own_a, own_b);
    }
    int level = own_a, A_level = level, B_level = level;
    a = find(a, own_a, A_level);
    b = find(b, own_b, B_level);
    while (a != b)
    {
      if (A_level == B_level && b < a)
        std::swap(a, b);
      const Rec neww{A_level, a};
      const Rec old = P[b];
      const bool same = old.index == neww.index && old.level == neww.level;
      const bool smaller = rec_less(neww, old);
      if (smaller)
        P[b] = neww;
      if (old.index < 0 || same)
        return;
      if (smaller)
      {
        const int new_b = a, own_new_b = A_level;
        level = old.level;
        A_level = level;
        B_level = level;
        a = find(old.index, level, A_level);
        b = find(new_b, own_new_b, B_level);
      }
      else
      {
        B_level = level;
        b = find(old.index, old.level, B_level);
      }
    }
  };
  for (int x = 0; x < w; ++x)
    for (int y0 = 0; y0 < h; y0 += S)
    {
      const int y1 = std::min(y0 + S, h);
      auto link = [&](int row, int to) { P[row * T + x] = Rec{F(x, to), to * T + x}; };
      int n = 1;
      stack[0] = y0;
      for (int y = y0 + 1; y < y1; ++y)
      {
        const int v = F(x, y);
        int top = stack[n - 1];
        if (v > F(x, top))
          stack[n++] = y;
        else if (v == F(x, top))
          link(y, top);
        else
        {
          int r = top;
          --n;
          while (n > 0 && F(x, stack[n - 1]) > v)
          {
            top = stack[n - 1];
            link(r, top);
            r = top;
            --n;
          }
          if (n > 0 && F(x, stack[n - 1]) == v)
          {
            top = stack[n - 1];
            link(y, top);
            link(r, top);
          }
          else
          {
            link(r, y);
            stack[n++] = y;
          }
        }
      }
      int r = stack[--n];
      while (n > 0)
      {
        const int top = stack[--n];
        link(r, top);
        r = top;
      }
      P[r * T + x] = Rec{0, -1};
    }
  for (int x = 0; x < w; ++x)
    for (int y0 = S; y0 < h; y0 += S)
      zip(y0 * T + x, (y0 - 1) * T + x);
  for (int y = 0; y < h; ++y)
    for (int x = 1; x < w; ++x)
    {
      if (y > 0 && std::min(F(x, y - 1), F(x - 1, y - 1)) >= std::min(F(x, y), F(x - 1, y)))
        continue;
      zip(y * T + x, y * T + x - 1);
    }
  int root = -1;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
    {
      const int a = y * T + x;
      const Rec wa = P[a];
      int q = wa.index;
      if (q != -1)
      {
        int l = wa.level;
        q = find(q, wa.level, l);
      }
      const size_t gi = size_t(by + y) * g.W + bx + x;
      if (q == -1)
      {
        out[gi] = Rec{0, -1};
        root = int(gi);
      }
      else
        out[gi] = Rec{f[q], int(size_t(by + q / T) * g.W + bx + q % T)};
    }
  return root;
}

int main(int argc, char** argv)
{
  if (argc < 2)
  {
    std::fprintf(stderr, "usage: merge_sim IMAGE.pgm [T=32]\n");
    return 1;
  }
  Sim g;
  g.T = argc > 2 ? std::atoi(argv[2]) : 32;
  const int T = g.T;
  {
    std::ifstream in(argv[1], std::ios::binary);
    std::string magic;
    int maxv;
    in >> magic >> g.W >> g.H >> maxv;
    in.get();
    if (!in || magic != "P5")
    {
      std::fprintf(stderr, "not a binary PGM: %s\n", argv[1]);
      return 1;
    }
    const int bpp = maxv > 255 ? 2 : 1;
    std::vector<unsigned char> raw(size_t(g.W) * g.H * bpp);
    in.read((char*)raw.data(), raw.size());
    g.f.resize(size_t(g.W) * g.H);
    for (size_t i = 0; i < g.f.size(); ++i)
      g.f[i] = bpp == 2 ? (raw[2 * i] << 8) | raw[2 * i + 1] : raw[i];
  }
  const int W = g.W, H = g.H;
  const size_t N = size_t(W) * H;
  const int ntx = (W + T - 1) / T, nty = (H + T - 1) / T;
  std::string name = argv[1];
  name = name.substr(name.find_last_of("/\\") + 1);
  std::printf("%s: %dx%d, %d x %d tiles of %d\n", name.c_str(), W, H, ntx, nty, T);

  // ---- 1. tile trees
  std::vector<Rec> P0(N);
  std::vector<int> roots(size_t(ntx) * nty);
  for (int i = 0; i < nty; ++i)
    for (int j = 0; j < ntx; ++j)
      roots[size_t(i) * ntx + j] = build_tile(g, j * T, i * T, P0);
  g.nchg.assign(N, 0);

  // ---- reference tree (canonical parents: representative = smallest index)
  std::vector<uint16_t> f16(N);
  for (size_t i = 0; i < N; ++i)
    f16[i] = uint16_t(g.f[i]);
  const std::vector<int32_t> C = ref::maxtree(f16.data(), W, H, 4);

  // ---- 2. organisations of the border merge
  typedef std::pair<int, int> Op;
  auto seg_edges = [&](std::vector<Op>& ops, int i, int j, bool vertical, int order) {
    // edges of the border between tile (i, j) and its right (vertical) or lower neighbour; order: 0 as stored,
    // 1 darkest first, 2 brightest first
    const size_t first = ops.size();
    if (vertical)
      for (int y = i * T; y < std::min(H, (i + 1) * T); ++y)
        ops.push_back(Op(y * W + (j + 1) * T - 1, y * W + (j + 1) * T));
    else
      for (int x = j * T; x < std::min(W, (j + 1) * T); ++x)
        ops.push_back(Op(((i + 1) * T - 1) * W + x, (i + 1) * T * W + x));
    auto key = [&](const Op& o) { return std::min(g.f[o.first], g.f[o.second]); };
    if (order == 1)
      std::stable_sort(ops.begin() + first, ops.end(), [&](const Op& p, const Op& q) { return key(p) < key(q); });
    if (order == 2)
      std::stable_sort(ops.begin() + first, ops.end(), [&](const Op& p, const Op& q) { return key(p) > key(q); });
  };
  auto darkest = [&](int x0, int y0, int x1, int y1) { // darkest pixel of a rectangle (ties: first in raster order)
    int best = -1;
    for (int y = y0; y < std::min(y1, H); ++y)
      for (int x = x0; x < std::min(x1, W); ++x)
        if (best < 0 || g.f[size_t(y) * W + x] < g.f[best])
          best = y * W + x;
    return best;
  };
  auto virtual_pairs = [&](std::vector<Op>& ops, int i, int j, bool vertical, int sub) {
    // skeleton pair (tile roots), then pairs of sub-blocks facing each other across the border (N10)
    const int ta = i * ntx + j, tb = vertical ? ta + 1 : ta + ntx;
    ops.push_back(Op(roots[ta], roots[tb]));
    for (int lev = 0; lev < sub; ++lev)
    {
      const int s = 16 >> lev; // 16, 8, 4
      for (int k = 0; k < T / s; ++k)
      {
        int a, b;
        if (vertical)
        {
          a = darkest((j + 1) * T - s, i * T + k * s, (j + 1) * T, i * T + (k + 1) * s);
          b = darkest((j + 1) * T, i * T + k * s, (j + 1) * T + s, i * T + (k + 1) * s);
        }
        else
        {
          a = darkest(j * T + k * s, (i + 1) * T - s, j * T + (k + 1) * s, (i + 1) * T);
          b = darkest(j * T + k * s, (i + 1) * T, j * T + (k + 1) * s, (i + 1) * T + s);
        }
        if (a >= 0 && b >= 0)
          ops.push_back(Op(a, b));
      }
    }
  };
  auto tile_order = [&](std::vector<Op>& ops, bool skel, int sub, int edge_order) {
    for (int i = 0; i < nty; ++i)
      for (int j = 0; j < ntx; ++j)
        for (int vertical = 1; vertical >= 0; --vertical)
        {
          if (vertical ? j + 1 >= ntx : i + 1 >= nty)
            continue;
          if (skel)
            virtual_pairs(ops, i, j, vertical != 0, sub);
          seg_edges(ops, i, j, vertical != 0, edge_order);
        }
  };
  struct Org
  {
    const char* name;
    std::function<void(std::vector<Op>&)> build;
  };
  auto tz = [](int v) {
    int n = 0;
    while (!(v & 1))
    {
      v >>= 1;
      ++n;
    }
    return n;
  };
  std::vector<Org> orgs;
  orgs.push_back({"sweep: vertical borders, then horizontal (GPU, before 2026-11-10)", [&](std::vector<Op>& ops) {
                    for (int j = 0; j + 1 < ntx; ++j)
                      for (int i = 0; i < nty; ++i)
                        seg_edges(ops, i, j, true, 0);
                    for (int i = 0; i + 1 < nty; ++i)
                      for (int j = 0; j < ntx; ++j)
                        seg_edges(ops, i, j, false, 0);
                  }});
  orgs.push_back({"tile by tile, no skeleton", [&](std::vector<Op>& ops) { tile_order(ops, false, 0, 0); }});
  orgs.push_back({"tile by tile + skeleton (GPU now)", [&](std::vector<Op>& ops) { tile_order(ops, true, 0, 0); }});
  orgs.push_back({"  + sub-block pairs 16, 8, 4 (N10)", [&](std::vector<Op>& ops) { tile_order(ops, true, 3, 0); }});
  orgs.push_back({"  + edges of a border darkest first", [&](std::vector<Op>& ops) { tile_order(ops, true, 0, 1); }});
  orgs.push_back({"  + edges of a border brightest first", [&](std::vector<Op>& ops) { tile_order(ops, true, 0, 2); }});
  // many tiles in flight: the zips of F consecutive tiles are interleaved round robin (each zip still runs alone)
  auto interleaved = [&](std::vector<Op>& ops, int F) {
    std::vector<std::vector<Op>> per_tile;
    for (int i = 0; i < nty; ++i)
      for (int j = 0; j < ntx; ++j)
      {
        std::vector<Op> t;
        for (int vertical = 1; vertical >= 0; --vertical)
        {
          if (vertical ? j + 1 >= ntx : i + 1 >= nty)
            continue;
          virtual_pairs(t, i, j, vertical != 0, 0);
          seg_edges(t, i, j, vertical != 0, 0);
        }
        per_tile.push_back(t);
      }
    for (size_t w0 = 0; w0 < per_tile.size(); w0 += F)
    {
      const size_t w1 = std::min(per_tile.size(), w0 + F);
      for (size_t k = 0;; ++k)
      {
        bool any = false;
        for (size_t t = w0; t < w1; ++t)
          if (k < per_tile[t].size())
          {
            ops.push_back(per_tile[t][k]);
            any = true;
          }
        if (!any)
          break;
      }
    }
  };
  orgs.push_back({"tile by tile + skeleton, 16 tiles interleaved", [&](std::vector<Op>& ops) { interleaved(ops, 16); }});
  orgs.push_back({"tile by tile + skeleton, 256 tiles interleaved", [&](std::vector<Op>& ops) { interleaved(ops, 256); }});
  orgs.push_back({"tile by tile + skeleton, 1024 tiles interleaved", [&](std::vector<Op>& ops) { interleaved(ops, 1024); }});
  orgs.push_back({"tile by tile + skeleton, all tiles interleaved", [&](std::vector<Op>& ops) { interleaved(ops, 1 << 30); }});
  // patches of B x B tiles: stage 1 merges the borders inside every patch, tile by tile; the patches do not touch
  // each other in stage 1, so it does not matter how many patches run at once. Stage 2 merges the borders between
  // patches; mode 0: one after the other, mode 1: all interleaved (many in flight).
  auto patches = [&](std::vector<Op>& ops, int B, int mode) {
    std::vector<std::vector<Op>> stage2;
    for (int pi = 0; pi < nty; pi += B)
      for (int pj = 0; pj < ntx; pj += B)
        for (int i = pi; i < std::min(nty, pi + B); ++i)
          for (int j = pj; j < std::min(ntx, pj + B); ++j)
            for (int vertical = 1; vertical >= 0; --vertical)
            {
              if (vertical ? j + 1 >= ntx : i + 1 >= nty)
                continue;
              const bool inside = vertical ? (j + 1) % B != 0 : (i + 1) % B != 0;
              if (inside)
              {
                virtual_pairs(ops, i, j, vertical != 0, 0);
                seg_edges(ops, i, j, vertical != 0, 0);
              }
              else
              {
                std::vector<Op> t;
                virtual_pairs(t, i, j, vertical != 0, 0);
                seg_edges(t, i, j, vertical != 0, 0);
                stage2.push_back(t);
              }
            }
    if (mode == 0)
      for (const auto& t : stage2)
        ops.insert(ops.end(), t.begin(), t.end());
    else
      for (size_t k = 0;; ++k)
      {
        bool any = false;
        for (const auto& t : stage2)
          if (k < t.size())
          {
            ops.push_back(t[k]);
            any = true;
          }
        if (!any)
          break;
      }
  };
  orgs.push_back({"patches of 4x4 tiles, then patch borders one by one", [&](std::vector<Op>& ops) { patches(ops, 4, 0); }});
  orgs.push_back({"patches of 4x4 tiles, then patch borders interleaved", [&](std::vector<Op>& ops) { patches(ops, 4, 1); }});
  orgs.push_back({"patches of 8x8 tiles, then patch borders one by one", [&](std::vector<Op>& ops) { patches(ops, 8, 0); }});
  orgs.push_back({"patches of 8x8 tiles, then patch borders interleaved", [&](std::vector<Op>& ops) { patches(ops, 8, 1); }});
  orgs.push_back({"patches of 16x16 tiles, then patch borders interleaved", [&](std::vector<Op>& ops) { patches(ops, 16, 1); }});
  orgs.push_back({"quadtree levels, fine first", [&](std::vector<Op>& ops) {
                    for (int lev = 0; (1 << lev) < std::max(ntx, nty); ++lev)
                      for (int i = 0; i < nty; ++i)
                        for (int j = 0; j < ntx; ++j)
                        {
                          if (j + 1 < ntx && tz(j + 1) == lev)
                            seg_edges(ops, i, j, true, 0);
                          if (i + 1 < nty && tz(i + 1) == lev)
                            seg_edges(ops, i, j, false, 0);
                        }
                  }});
  orgs.push_back({"all border edges, brightest first (Kruskal order)", [&](std::vector<Op>& ops) {
                    tile_order(ops, false, 0, 0);
                    std::stable_sort(ops.begin(), ops.end(), [&](const Op& p, const Op& q) {
                      return std::min(g.f[p.first], g.f[p.second]) > std::min(g.f[q.first], g.f[q.second]);
                    });
                  }});
  orgs.push_back({"all border edges, darkest first", [&](std::vector<Op>& ops) {
                    tile_order(ops, false, 0, 0);
                    std::stable_sort(ops.begin(), ops.end(), [&](const Op& p, const Op& q) {
                      return std::min(g.f[p.first], g.f[p.second]) < std::min(g.f[q.first], g.f[q.second]);
                    });
                  }});

  std::printf("\n%-66s %8s %9s %9s %6s %6s %6s %7s %7s | %5s %5s %5s | %s\n", "organisation of the border merge", "zips",
              "attempts", "links", "l/need", "finds", "st/find", "ops/need", "longest", "1x", "2x", "3x+",
              "exact");
  std::vector<int32_t> par(N);
  long long needed_ref = -1;
  std::vector<long long> keep_findhist(24), keep_findmass(24);
  for (size_t oi = 0; oi < orgs.size(); ++oi)
  {
    std::vector<Op> ops;
    orgs[oi].build(ops);
    g.P = P0;
    g.reset_counters();
    for (const Op& o : ops)
      if (o.first != o.second)
        g.zip(o.first, o.second);
    long long needed = 0, c1 = 0, c2 = 0, c3 = 0;
    for (size_t p = 0; p < N; ++p)
    {
      needed += g.P[p].index != P0[p].index;
      c1 += g.nchg[p] == 1;
      c2 += g.nchg[p] == 2;
      c3 += g.nchg[p] >= 3;
      par[p] = g.P[p].index;
    }
    const bool exact = ref::canonicalize(par, f16.data(), W, H) == C;
    if (oi == 2)
    {
      needed_ref = needed;
      std::copy(std::begin(g.findhist), std::end(g.findhist), keep_findhist.begin());
      std::copy(std::begin(g.findmass), std::end(g.findmass), keep_findmass.begin());
    }
    const double ops_per = double(g.attempts + g.finds + g.steps) / double(needed);
    const long long touched = c1 + c2 + c3;
    std::printf("%-66s %8lld %9lld %9lld %6.2f %6.2f %6.2f %8.1f %7lld | %4.0f%% %4.0f%% %4.0f%% | %s\n", orgs[oi].name,
                g.zips, g.attempts, g.links, double(g.links) / double(needed), double(g.finds) / double(g.attempts),
                double(g.steps) / double(g.finds), ops_per, g.maxzip, 100.0 * c1 / touched, 100.0 * c2 / touched,
                100.0 * c3 / touched, exact ? "yes" : "NO");
  }
  std::printf("pixels: %zu; parents that differ after the border merge (needed changes): %lld (%.1f%%)\n", N, needed_ref,
              100.0 * needed_ref / N);
  std::printf("columns: l/need = links per needed change; finds = finds per link attempt; ops/need = (attempts + finds\n"
              "+ steps) per needed change; 1x 2x 3x+ = share of the relinked pixels that were linked once, twice, more.\n");

  // ---- what are the needed changes? (records after 'tile by tile + skeleton')
  {
    std::vector<Op> ops;
    orgs[2].build(ops);
    g.P = P0;
    g.reset_counters();
    for (const Op& o : ops)
      if (o.first != o.second)
        g.zip(o.first, o.second);
    long long same_level = 0, lower = 0;
    for (size_t p = 0; p < N; ++p)
      if (g.P[p].index != P0[p].index)
      {
        if (g.P[p].index >= 0 && g.P[p].level == g.f[p])
          ++same_level;
        else
          ++lower;
      }
    long long tile_nodes = 0;
    for (size_t p = 0; p < N; ++p)
      tile_nodes += P0[p].index < 0 || P0[p].level != g.f[p];
    std::printf("\nneeded changes by kind: %lld (%.1f%%) join a pixel to another tile's part of its own node (same level),\n"
                "%lld (%.1f%%) give a node a new, darker parent. Tile-tree nodes: %lld.\n",
                same_level, 100.0 * same_level / (same_level + lower), lower, 100.0 * lower / (same_level + lower),
                tile_nodes);
  }

  // ---- the chain at the bottom of each tile tree: from the tile root up to the first node with two children.
  // Every tile node at or below that level is on the root path of every pixel of the tile.
  {
    std::vector<uint16_t> nchild(N, 0);
    std::vector<int32_t> onechild(N, -1);
    for (size_t p = 0; p < N; ++p)
      if (P0[p].index >= 0 && P0[p].level != g.f[p]) // p is a node with a parent node
      {
        const int q = P0[p].index;
        if (nchild[q] < 65535)
          ++nchild[q];
        onechild[q] = int(p);
      }
    long long below = 0, chain_nodes = 0, all_nodes = 0;
    for (int i = 0; i < nty; ++i)
      for (int j = 0; j < ntx; ++j)
      {
        int n = roots[size_t(i) * ntx + j];
        long long len = 1;
        while (nchild[n] == 1)
        {
          n = onechild[n];
          ++len;
        }
        const int kappa = g.f[n];
        chain_nodes += len;
        for (int y = i * T; y < std::min(H, (i + 1) * T); ++y)
          for (int x = j * T; x < std::min(W, (j + 1) * T); ++x)
          {
            const size_t q = size_t(y) * W + x;
            below += g.f[q] <= kappa;
            all_nodes += P0[q].index < 0 || P0[q].level != g.f[q];
          }
      }
    std::printf("\nbottom chain of the tile trees (below the first branching): %.1f%% of the tile nodes, %.1f%% of the pixels\n",
                100.0 * chain_nodes / all_nodes, 100.0 * below / N);
  }

  // ---- jump pointers at several strides (organisation 'tile by tile + skeleton', sequential)
  {
    const int strides[] = {1, 2, 4, 8, 16, 32, 64, 128};
    const int NS = 8;
    std::vector<std::vector<int32_t>> tgt(NS, std::vector<int32_t>(N, -1));
    std::vector<std::vector<uint8_t>> code(NS, std::vector<uint8_t>(N, 63));
    for (size_t p = 0; p < N; ++p)
    {
      if (!(P0[p].index < 0 || P0[p].level != g.f[p]))
        continue; // not a node of its tile tree
      int cur = int(p), done = 0;
      for (int si = 0; si < NS; ++si)
      {
        while (done < strides[si] && P0[cur].index >= 0)
        {
          cur = P0[cur].index;
          ++done;
        }
        if (cur != int(p))
        {
          tgt[si][p] = cur;
          code[si][p] = uint8_t(Sim::encode(g.f[p] - g.f[cur]));
        }
      }
    }
    struct Cfg
    {
      const char* name;
      std::vector<int> use; // indices into strides, longest first
    };
    const std::vector<Cfg> cfgs = {
      {"no jumps", {}},
      {"stride 4 (GPU now)", {2}},
      {"stride 1", {0}},
      {"strides 4, 1", {2, 0}},
      {"strides 16, 4", {4, 2}},
      {"strides 32, 4", {5, 2}},
      {"strides 64, 8", {6, 3}},
      {"strides 16, 4, 1", {4, 2, 0}},
      {"strides 64, 16, 4, 1", {6, 4, 2, 0}},
      {"strides 128, 32, 8, 2", {7, 5, 3, 1}},
    };
    // one jump per node, but not the same stride for every node (the 16 free bits of the record hold one jump):
    // the stride is picked per node by a hash of its position
    struct Mix
    {
      const char* name;
      std::vector<std::pair<int, int>> parts; // (index into strides, share in 1/16)
    };
    const std::vector<Mix> mixes = {
      {"one jump: 1 or 4 (half each)", {{0, 8}, {2, 8}}},
      {"one jump: 1 / 4 / 16 (8:5:3)", {{0, 8}, {2, 5}, {4, 3}}},
      {"one jump: 2 / 8 / 32 (8:5:3)", {{1, 8}, {3, 5}, {5, 3}}},
      {"one jump: 4 or 16 (half each)", {{2, 8}, {4, 8}}},
    };
    std::vector<std::vector<int32_t>> mtgt(mixes.size(), std::vector<int32_t>(N, -1));
    std::vector<std::vector<uint8_t>> mcode(mixes.size(), std::vector<uint8_t>(N, 63));
    for (size_t m = 0; m < mixes.size(); ++m)
      for (size_t q = 0; q < N; ++q)
      {
        uint32_t h = uint32_t(q) * 2654435761u;
        h ^= h >> 15;
        int r = int(h & 15u), si = mixes[m].parts.back().first;
        for (const auto& pr : mixes[m].parts)
        {
          if (r < pr.second)
          {
            si = pr.first;
            break;
          }
          r -= pr.second;
        }
        mtgt[m][q] = tgt[si][q];
        mcode[m][q] = code[si][q];
      }
    std::printf("\njump pointers, organisation 'tile by tile + skeleton', run one zip after the other:\n");
    std::printf("%-30s %10s %11s %11s %10s %9s\n", "strides (tile-tree nodes)", "finds", "plain steps", "jumps",
                "moves/find", "ops/need");
    std::vector<Op> ops;
    orgs[2].build(ops);
    for (const Cfg& c : cfgs)
    {
      g.P = P0;
      g.reset_counters();
      g.jump_levels.clear();
      for (int si : c.use)
        g.jump_levels.push_back(Sim::Jump{tgt[si].data(), code[si].data()});
      for (const Op& o : ops)
        if (o.first != o.second)
          g.zip(o.first, o.second);
      for (size_t q = 0; q < N; ++q)
        par[q] = g.P[q].index;
      const bool exact = ref::canonicalize(par, f16.data(), W, H) == C;
      std::printf("%-30s %10lld %11lld %11lld %10.2f %9.1f %s\n", c.name, g.finds, g.steps, g.jumps,
                  double(g.steps + g.jumps) / double(g.finds),
                  double(g.attempts + g.finds + g.steps + g.jumps) / double(needed_ref), exact ? "" : "NOT EXACT");
    }
    for (size_t m = 0; m < mixes.size(); ++m)
    {
      g.P = P0;
      g.reset_counters();
      g.jump_levels.clear();
      g.jump_levels.push_back(Sim::Jump{mtgt[m].data(), mcode[m].data()});
      for (const Op& o : ops)
        if (o.first != o.second)
          g.zip(o.first, o.second);
      for (size_t q = 0; q < N; ++q)
        par[q] = g.P[q].index;
      const bool exact = ref::canonicalize(par, f16.data(), W, H) == C;
      std::printf("%-30s %10lld %11lld %11lld %10.2f %9.1f %s\n", mixes[m].name, g.finds, g.steps, g.jumps,
                  double(g.steps + g.jumps) / double(g.finds),
                  double(g.attempts + g.finds + g.steps + g.jumps) / double(needed_ref), exact ? "" : "NOT EXACT");
    }
    g.jump_levels.clear();
  }

  // find lengths of the current GPU organisation (plain steps, no jump pointers)
  std::printf("\nfind length (steps) in 'tile by tile + skeleton': share of finds / share of all steps\n ");
  long long tf = 0, tm = 0;
  for (int b = 0; b < 24; ++b)
  {
    tf += keep_findhist[b];
    tm += keep_findmass[b];
  }
  for (int b = 0; b < 24; ++b)
    if (keep_findhist[b])
      std::printf(" %d-%d: %.1f%% / %.1f%%;", (1 << b) - 1, (2 << b) - 2, 100.0 * keep_findhist[b] / tf,
                  100.0 * keep_findmass[b] / std::max(1LL, tm));
  std::printf("\n");

  // ---- 3. the final tree: nodes, heavy paths
  std::vector<int32_t> nodes; // representatives
  std::vector<int32_t> nodepar(N, -2), size(N, 0);
  for (size_t p = 0; p < N; ++p)
  {
    const bool rep = C[p] < 0 || g.f[C[p]] != g.f[p];
    const int r = rep ? int(p) : C[p];
    ++size[r];
    if (rep)
    {
      nodes.push_back(int(p));
      nodepar[p] = C[p];
    }
  }
  std::stable_sort(nodes.begin(), nodes.end(), [&](int a, int b) { return g.f[a] > g.f[b]; }); // children first
  std::vector<int32_t> heavy(N, -1), sub(N, 0);
  for (int n : nodes)
  {
    sub[n] += size[n];
    const int q = nodepar[n];
    if (q >= 0)
    {
      sub[q] += sub[n];
      if (heavy[q] < 0 || sub[n] > sub[heavy[q]])
        heavy[q] = n;
    }
  }
  // path length: walk from each path head (a node that is not the heavy child of its parent) down the heavy children
  std::vector<int32_t> plen(N, 0), phead(N, -1);
  long long npaths = 0, leaves = 0;
  long long on[5] = {0, 0, 0, 0, 0}; // nodes on heavy paths of length >= 1, 16, 256, 4096, 16384
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) // parents first
  {
    const int n = *it;
    const int q = nodepar[n];
    if (q >= 0 && heavy[q] == n)
      phead[n] = phead[q];
    else
    {
      phead[n] = n;
      ++npaths;
    }
    ++plen[phead[n]];
    leaves += heavy[n] < 0;
  }
  long long longest = 0;
  for (int n : nodes)
  {
    const int L = plen[phead[n]];
    longest = std::max<long long>(longest, L);
    on[0] += 1;
    on[1] += L >= 16;
    on[2] += L >= 256;
    on[3] += L >= 4096;
    on[4] += L >= 16384;
  }
  {
    // pixels that belong to the nodes of the longest heavy paths
    std::vector<std::pair<long long, int>> heads; // (pixels on the path, head)
    std::vector<long long> pix(N, 0);
    for (int n : nodes)
      pix[phead[n]] += size[n];
    for (int n : nodes)
      if (phead[n] == n)
        heads.push_back(std::make_pair(pix[n], n));
    std::sort(heads.begin(), heads.end(), [](const std::pair<long long, int>& a, const std::pair<long long, int>& b) { return a.first > b.first; });
    long long acc = 0;
    std::printf("\nheavy paths by pixels:");
    for (size_t k = 0; k < heads.size() && k < 4096; ++k)
    {
      acc += heads[k].first;
      if (k == 0 || k == 3 || k == 15 || k == 63 || k == 255 || k == 1023 || k == 4095)
        std::printf(" top %zu: %.1f%% of the pixels (%d nodes in the first);", k + 1, 100.0 * acc / N, plen[heads[0].second]);
    }
    std::printf("\n");
    // how much of the search walks along the path with the most pixels? (no jumps, tile by tile + skeleton)
    std::vector<uint8_t> trunk(N, 0);
    for (int n : nodes)
      if (phead[n] == heads[0].second)
        trunk[n] = 1;
    // a step lands on a pixel; it is "on the trunk" if the pixel's node is: mark every pixel by its node
    for (size_t q = 0; q < N; ++q)
    {
      const bool rep = C[q] < 0 || g.f[C[q]] != g.f[q];
      if (!rep && trunk[C[q]])
        trunk[q] = 1;
    }
    std::vector<Op> ops;
    orgs[2].build(ops);
    g.P = P0;
    g.reset_counters();
    g.on_trunk = trunk.data();
    for (const Op& o : ops)
      if (o.first != o.second)
        g.zip(o.first, o.second);
    g.on_trunk = nullptr;
    std::printf("search steps (no jumps) that land on a pixel of the path with the most pixels: %.1f%% of %lld\n",
                100.0 * g.steps_on_trunk / std::max(1LL, g.steps), g.steps);
    // the same with the GPU's stride-4 jumps
    {
      const int D = 4;
      std::vector<int32_t> t4(N, -1);
      std::vector<uint8_t> c4(N, 63);
      for (size_t q = 0; q < N; ++q)
      {
        if (!(P0[q].index < 0 || P0[q].level != g.f[q]))
          continue;
        int cur = int(q);
        for (int k = 0; k < D && P0[cur].index >= 0; ++k)
          cur = P0[cur].index;
        if (cur != int(q))
        {
          t4[q] = cur;
          c4[q] = uint8_t(Sim::encode(g.f[q] - g.f[cur]));
        }
      }
      g.P = P0;
      g.reset_counters();
      g.jump_levels.clear();
      g.jump_levels.push_back(Sim::Jump{t4.data(), c4.data()});
      g.on_trunk = trunk.data();
      for (const Op& o : ops)
        if (o.first != o.second)
          g.zip(o.first, o.second);
      g.on_trunk = nullptr;
      g.jump_levels.clear();
      const long long moves = g.steps + g.jumps, on = g.steps_on_trunk + g.jumps_on_trunk;
      const long long all_ops = g.attempts + g.finds + moves;
      std::printf("with stride-4 jumps: %.1f%% of the %lld moves land on that path; they are %.1f%% of all operations\n"
                  "(attempts + finds + moves = %lld); %.1f%% of the finds start on it\n",
                  100.0 * on / std::max(1LL, moves), moves, 100.0 * on / all_ops, all_ops,
                  100.0 * g.finds_from_trunk / g.finds);
    }
  }
  std::printf("\nfinal tree: %zu nodes (%.1f%% of the pixels), %lld leaves, %lld heavy paths, longest %lld nodes\n",
              nodes.size(), 100.0 * nodes.size() / N, leaves, npaths, longest);
  std::printf("nodes on heavy paths of length >= 16: %.1f%%, >= 256: %.1f%%, >= 4096: %.1f%%, >= 16384: %.1f%%\n",
              100.0 * on[1] / on[0], 100.0 * on[2] / on[0], 100.0 * on[3] / on[0], 100.0 * on[4] / on[0]);
  // needed parent changes: how many are a step along a heavy path (the node is the heavy child of its final parent)?
  {
    g.P = P0;
    long long need_nodes = 0, on_path = 0, on_long = 0, need_pixels = 0, pix_to_rep = 0;
    for (size_t p = 0; p < N; ++p)
    {
      // canonical parent in the tile tree: representative (smallest index in the tile node) is not needed here; compare
      // parent NODES: the final parent node of p's node against the tile-local parent node of p
      const bool rep = C[p] < 0 || g.f[C[p]] != g.f[p];
      if (!rep)
        continue;
      const int q = nodepar[p];
      if (q < 0)
        continue;
      // tile-local parent of the same pixel: level of the parent in the tile tree
      const Rec t = P0[p];
      bool same_parent_level = false; // is the tile-local parent a pixel of the final parent node?
      if (t.index >= 0)
      {
        const int tr = (C[t.index] < 0 || g.f[C[t.index]] != g.f[t.index]) ? t.index : C[t.index];
        same_parent_level = tr == q;
      }
      if (same_parent_level)
        continue;
      ++need_nodes;
      if (heavy[q] == int(p))
      {
        ++on_path;
        on_long += plen[phead[p]] >= 256;
      }
    }
    (void)need_pixels;
    (void)pix_to_rep;
    std::printf("nodes whose final parent node is not their tile-local parent: %lld (%.1f%% of the nodes); of these %.1f%% are\n"
                "the heavy child of their final parent (a step along a heavy path), %.1f%% on a path of >= 256 nodes\n",
                need_nodes, 100.0 * need_nodes / nodes.size(), 100.0 * on_path / std::max(1LL, need_nodes),
                100.0 * on_long / std::max(1LL, need_nodes));
  }
  return 0;
}
