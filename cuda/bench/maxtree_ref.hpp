#pragma once
// CPU reference for the max-tree parent image, and a canonical form to compare different implementations.
//
// Canonical form (this is what we compare): every node is represented by its smallest pixel index (this is also
// what the authors' kernels produce: on equal levels the smaller index becomes the parent). For each pixel p,
// C[p] = representative of p's node if p is not the representative, otherwise the representative of the parent
// node, or -1 for the root. Note: the JS visualizer uses the largest index as representative; the trees are the
// same, only the label differs.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ref
{
  // Neighbours of p in a W x H grid, 4- or 8-connectivity. Returns the count written to out.
  inline int neighbors(int p, int W, int H, int conn, int* out)
  {
    int x = p % W, y = p / W, n = 0;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
      {
        if ((dx == 0 && dy == 0) || (conn == 4 && dx != 0 && dy != 0))
          continue;
        int qx = x + dx, qy = y + dy;
        if (qx >= 0 && qx < W && qy >= 0 && qy < H)
          out[n++] = qy * W + qx;
      }
    return n;
  }

  // Turn any valid parent image (level roots may be any pixel of their node, the root points to -1) into the
  // canonical form above.
  template <class T>
  std::vector<int32_t> canonicalize(const std::vector<int32_t>& P, const T* f, int W, int H)
  {
    const int N = W * H;
    std::vector<int32_t> lr(N), rep(N, -1), C(N);
    for (int p = 0; p < N; ++p)
    {
      int r = p;
      int steps = 0;
      while (P[r] >= 0 && f[P[r]] == f[r] && steps++ < N)
        r = P[r];
      lr[p] = r;
    }
    for (int p = 0; p < N; ++p)
      if (rep[lr[p]] < 0)
        rep[lr[p]] = p;
    for (int p = 0; p < N; ++p)
    {
      int r = lr[p], s = rep[r];
      if (p != s)
        C[p] = s;
      else
        C[p] = P[r] < 0 ? -1 : rep[lr[P[r]]];
    }
    return C;
  }

  // Berger et al. 2007 union-find max-tree (pixels in decreasing order), then canonicalized.
  template <class T>
  std::vector<int32_t> maxtree(const T* f, int W, int H, int conn)
  {
    const int N = W * H;
    std::vector<int32_t> order(N), parent(N, -1), zpar(N, -1);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [f](int a, int b) { return f[a] > f[b]; });

    auto find = [&](int x) {
      int r = x;
      while (zpar[r] != r)
        r = zpar[r];
      while (zpar[x] != r) // path compression
      {
        int nx = zpar[x];
        zpar[x] = r;
        x = nx;
      }
      return r;
    };

    int nb[8];
    for (int p : order)
    {
      parent[p] = p;
      zpar[p] = p;
      int k = neighbors(p, W, H, conn, nb);
      for (int i = 0; i < k; ++i)
      {
        int n = nb[i];
        if (zpar[n] < 0)
          continue;
        int r = find(n);
        if (r != p)
        {
          parent[r] = p;
          zpar[r] = p;
        }
      }
    }
    // Make parent[] point to level roots, processing from the root downwards (reverse order).
    for (int i = N - 1; i >= 0; --i)
    {
      int p = order[i], q = parent[p];
      if (q != p && f[parent[q]] == f[q])
        parent[p] = parent[q];
    }
    for (int p = 0; p < N; ++p)
      if (parent[p] == p)
        parent[p] = -1;
    return canonicalize(parent, f, W, H);
  }

  // Straight from the definition (threshold sets and flood fills). Slow: only for tiny images in the self-test.
  template <class T>
  std::vector<int32_t> brute_force(const T* f, int W, int H, int conn)
  {
    const int N = W * H;
    std::vector<int> levels(f, f + N);
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());

    std::vector<int> mark(N, -1);
    int stamp = 0;
    // Pixels of the connected component of {f >= lam} that contains p.
    auto component = [&](int p, int lam) {
      std::vector<int> pix{p};
      mark[p] = ++stamp;
      int nb[8];
      for (size_t i = 0; i < pix.size(); ++i)
      {
        int k = neighbors(pix[i], W, H, conn, nb);
        for (int j = 0; j < k; ++j)
          if (f[nb[j]] >= lam && mark[nb[j]] != stamp)
          {
            mark[nb[j]] = stamp;
            pix.push_back(nb[j]);
          }
      }
      return pix;
    };

    std::vector<int32_t> C(N);
    for (int p = 0; p < N; ++p)
    {
      int lam = f[p];
      int rep = N;
      for (int q : component(p, lam))
        if (f[q] == lam)
          rep = std::min(rep, q);
      if (rep != p)
      {
        C[p] = rep;
        continue;
      }
      // p represents its node: the parent is the first strictly lower level where the component grows.
      C[p] = -1;
      int li = int(std::lower_bound(levels.begin(), levels.end(), lam) - levels.begin());
      for (int i = li - 1; i >= 0; --i)
      {
        int prep = N;
        for (int q : component(p, levels[i]))
          if (f[q] == levels[i])
            prep = std::min(prep, q);
        if (prep < N)
        {
          C[p] = prep;
          break;
        }
      }
    }
    return C;
  }
} // namespace ref
