// Coarse-to-fine 16-bit max-tree on the GPU (idea U1 / Design B; CPU prototype: research/coarse-to-fine.js).
//
//   coarse(p) = f(p) >> s, with s chosen so that coarse values fit 8 bits (s = 8 for full 16-bit data)
//   1. coarse tree of the 8-bit image with the authors' fast 8-bit kernels (packed 32-bit records)
//   2. refinement: the 16-bit union-find of the authors (uf_zip_global), but only along edges whose two pixels
//      have the same coarse value. Such pixels are always in the same coarse node, so every parent chain stays
//      inside one coarse node: at most 2^s fine levels instead of up to 65,536.
//   3. cross edges (different coarse values): the brighter side lies in a child region of the darker side's coarse
//      node. That whole region acts as one "contracted" vertex with value +inf, which is zipped into the darker
//      node's refined tree. Contracted vertex of coarse node j = vertex V0 + j (V0 = number of pixel slots).
//   4. flatten, then stitch: the root of each node's refinement hangs where that node's contracted vertex landed.
//
// Step 3, two versions:
//   naive (v1): every cross edge zips the darker pixel straight into the contracted vertex. Exact, but all border
//               pixels of a child region hit the same vertex and its chain: they serialize.
//   sorted (v2, v3 = default): a contracted vertex X with darker neighbours L is equivalent, for every threshold, to the
//               chain of L sorted by value (consecutive pixels linked) with X hung on the brightest one: the path
//               between two neighbours never dips below the darker of them, exactly as through X. So we emit one
//               key (X, f(lo)) per cross edge, radix-sort the keys (CUB), zip consecutive pixels of each X in
//               parallel, and attach X to the last (brightest) one.
//               Equal values: a large child region has thousands of neighbours but only 2^s fine values, so long
//               runs of equal keys are common. Chaining them builds same-level lists that every zip walks again
//               (quadratic). Instead every element of a run is zipped to the run's first element (a star of depth
//               1, the sort is stable so runs are roughly in index order) and only run heads form the chain.
//   v5 (Nsight round 2: walks are latency-bound with 2-5 of 32 lanes active):
//     - balanced zips: in the chain and stitch kernels each block takes a chunk of work items and a thread that
//       finishes a (short) walk grabs the next item through a shared-memory counter (g_c2f_items per thread;
//       1 = one item per thread as before). The stitch runs over a compact list of coarse nodes.
//     - square filter (variant flag kC2FSquare, 4-connectivity): a cross edge that is the weakest edge of a 2x2
//       square (weight min(f(u), f(v)), ties by edge id) is never in the maximum spanning forest, so dropping it keeps
//       the connectivity of every threshold set: exact. Fewer keys to sort and zip.
//   v7 (variant flag kC2FPacked, Design A): the fine union-find runs on packed 64-bit records (parent level + parent
//               index in one word, as in TILE32 pk), so a walk step in the fine borders, chain zip and stitch is one
//               load. The attach table of the contracted vertices and the output stay int32.
//   v4 (per-tile hybrid, any T): the stitch is a union-find zip (attach point of node k, k) instead of an
//               assignment. Then the whole construction is plain union-find over an equivalent edge set, so every
//               cross edge may be processed either directly (authors' way) or through the sorted chains. Tiles
//               (64x16) with at most T distinct levels are "smooth": all their edges are zipped directly; an edge
//               goes through the sort only if it crosses coarse levels and touches a noisy tile. T = 0: v3.
//   v3: only real cross edges are emitted (compacted with one atomic per warp), and keys are small: dense
//               node ids + the fine bits only (all darker pixels of a contracted vertex share the coarse bits), so
//               they usually fit 32 bits. Profiling showed v2's sort was DRAM-bound and moved 6-11 GB per call.
//
// This translation unit includes the authors' kernels (GPL-3.0) so it can reuse their device functions; build it
// instead of third_party/blin/all.cu. Exactness is checked by maxtree_bench --selftest like every other variant.
#include "../third_party/blin/all.cu"

#include "maxtree_c2f.hpp"

#include <vector>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

float g_c2f_phase_ms[kC2FPhases];
int g_c2f_last_key_bits = 0;
float g_c2f_last_smooth_share = 0;
int g_c2f_items = 1;
int g_ls_jobs = 8; // best of 1-128 on six real images (chain zip)
const char* g_c2f_phase_names[kC2FPhases] = {"copy in",    "coarse tree", "fine tiles",    "fine borders",
                                             "cross sort", "cross zip",   "flatten+stitch"};

// Idea A1 (part): allocate once. With g_alloc_once (--alloc-once) every device buffer of C2F, the AUTO level count
// and TILE32 lives in a numbered slot that is kept between calls and only grows; without it each call allocates
// and frees as before. Allocation was always outside the kernel window, so this changes the wall clock only.
int g_alloc_once = 0;
namespace
{
  enum WsSlot
  {
    kWsC2fF, kWsC2fC, kWsC2fPc, kWsC2fParent, kWsC2fPacked, kWsC2fTiles, kWsC2fKeys, kWsC2fKeysOut, kWsC2fLos,
    kWsC2fLosOut, kWsC2fScratch, kWsC2fId, kWsC2fCount, kWsC2fNodes, kWsC2fTemp, kWsAutoBitmap, kWsQtF, kWsQtParent,
    kWsQtPacked, kWsQtSortKeys, kWsQtSortKeysOut, kWsQtSortIds, kWsQtSortIdsOut, kWsQtSortTemp, kWsSlots
  };
  struct WsBuffer
  {
    void* p = nullptr;
    size_t bytes = 0, pitch = 0, row_bytes = 0, rows = 0;
  };
  WsBuffer g_ws[kWsSlots];

  cudaError_t ws_malloc_raw(int slot, void** p, size_t bytes)
  {
    if (!g_alloc_once)
      return cudaMalloc(p, bytes);
    WsBuffer& b = g_ws[slot];
    if (b.p && b.pitch == 0 && b.bytes >= bytes)
    {
      *p = b.p;
      return cudaSuccess;
    }
    if (b.p)
      cudaFree(b.p);
    b = WsBuffer{};
    cudaError_t err = cudaMalloc(&b.p, bytes);
    if (err == cudaSuccess)
      b.bytes = bytes;
    *p = b.p;
    return err;
  }

  template <class T>
  cudaError_t ws_malloc(int slot, T** p, size_t bytes)
  {
    void* v = nullptr;
    cudaError_t err = ws_malloc_raw(slot, &v, bytes);
    *p = static_cast<T*>(v);
    return err;
  }

  template <class T>
  cudaError_t ws_malloc_pitch(int slot, T** p, size_t* pitch, size_t row_bytes, size_t rows)
  {
    if (!g_alloc_once)
      return cudaMallocPitch(reinterpret_cast<void**>(p), pitch, row_bytes, rows);
    WsBuffer& b = g_ws[slot];
    if (!(b.p && b.pitch && b.row_bytes == row_bytes && b.rows == rows)) // same shape only: the pitch is the layout
    {
      if (b.p)
        cudaFree(b.p);
      b = WsBuffer{};
      cudaError_t err = cudaMallocPitch(&b.p, &b.pitch, row_bytes, rows);
      if (err != cudaSuccess)
      {
        b = WsBuffer{};
        return err;
      }
      b.row_bytes = row_bytes;
      b.rows = rows;
      b.bytes = b.pitch * rows;
    }
    *p = static_cast<T*>(b.p);
    *pitch = b.pitch;
    return cudaSuccess;
  }

  void ws_free(void* p)
  {
    if (!g_alloc_once && p)
      cudaFree(p);
  }
} // namespace

namespace
{
  constexpr int kInf = 0x10000; // value of a contracted vertex: above every 16-bit level

  // Pixel values, with every vertex at index >= V0 (a contracted child region) worth +inf.
  struct C2FValues
  {
    const uint16_t* f;
    int V0;
    __device__ __forceinline__ int operator[](int i) const { return i >= V0 ? kInf : int(f[i]); }
  };

  // uf_find_peak_root_T and uf_zip_global (merge_tree.cu), with the value lookup above. Same algorithm.
  __device__ __forceinline__ int c2f_find_peak_root(C2FValues input, int32_t* parent, int a, int& level_A,
                                                    int* parent_A)
  {
    int level = level_A, level_root = a, q;
    for (q = parent[a]; q >= 0 && level <= input[q]; q = parent[q])
      level_root = q;
    if (parent_A)
      *parent_A = q;
    level_A = input[level_root];
    return level_root;
  }

  __device__ void c2f_zip(C2FValues input, int32_t* parent, int a, int b)
  {
    using cuda::std::swap;
    if (input[b] < input[a])
      swap(a, b);
    int level = input[a];
    int A_parent, B_parent;
    int A_level = level, B_level = level;
    a = c2f_find_peak_root(input, parent, a, A_level, &A_parent);
    b = c2f_find_peak_root(input, parent, b, B_level, &B_parent);
    while (a != b)
    {
      if (A_level == B_level && b < a)
      {
        swap(a, b);
        swap(A_parent, B_parent);
      }
      int old = int(atomicCAS((unsigned*)parent + b, unsigned(B_parent), unsigned(a)));
      if (old == -1)
        return;
      int oldv = input[old];
      if (old == B_parent)
      {
        level = oldv;
        b = cuda::std::exchange(a, old);
        B_level = level;
        A_level = level;
        a = c2f_find_peak_root(input, parent, a, A_level, &A_parent);
        b = c2f_find_peak_root(input, parent, b, B_level, &B_parent);
      }
      else if (oldv < level)
        B_parent = old;
      else
      {
        B_level = level;
        b = c2f_find_peak_root(input, parent, b, B_level, &B_parent);
      }
    }
  }

#ifndef PK_JUMP_STATS
#define PK_JUMP_STATS 0
#endif
#if PK_JUMP_STATS
  std::vector<uint64_t> g_pk_before; // packed records before the border kernel (diagnostic build)
  // diagnostic counters (cuda\build.cmd stats): finds, plain steps, jump tests, jumps taken, finds ending after a jump
  // 5: zips, 6: links onto a root, 7: re-links (b had a parent), 8: lost races (b got a brighter parent first),
  // 9: link already present
  __device__ unsigned long long g_jstat[10];
#define JSTAT(i, v) atomicAdd(&g_jstat[i], (unsigned long long)(v))
  // length of every border zip (link attempts), in power-of-two bins: number of zips and their total attempts
  __device__ unsigned long long g_zcount[32], g_zmass[32];
#define ZSTAT_END(n)                                                                                              \
  {                                                                                                               \
    const int zbin = 31 - __clz(int(n) + 1);                                                                      \
    atomicAdd(&g_zcount[zbin], 1ull);                                                                             \
    atomicAdd(&g_zmass[zbin], (unsigned long long)(n));                                                           \
  }
#else
#define JSTAT(i, v)
#define ZSTAT_END(n)
#endif
  // Design A (idea T2 + A2): packed 64-bit parent records (TILE32 pk, and C2F with kC2FPacked).
  // Word = parent level and parent index (layout below); root = all ones (index -1). The parent's level is
  // stored with the pointer, so a walk step is one load (parent[q] and input[q] were two dependent requests).
  // The word order is the total order of the candidate parents of one pixel: a brighter parent is a smaller word,
  // equal levels break on the smaller index. So the link step is one atomicMin (the paper's Algorithm 6, as the
  // authors' 8-bit info_t with atomicMin_block): several threads can link the same pixel and every one of them learns
  // the previous parent from the returned word. PK_USE_CAS=1 keeps the compare-and-swap version (Algorithm 7) for A/B.
  constexpr uint64_t kPkRoot = ~0ull;
  // Layout: bits 63-48 = 0xFFFF - parent level, bits 47-16 = parent index, bits 15-0 = the pixel's own jump (S5,
  // zero unless jump pointers are on). The order key (level, index) sits above the jump bits, so atomicMin still
  // orders by parent; a pixel's jump bits never change, and every link carries them over unchanged.
  __device__ __forceinline__ uint64_t pk_make(int level, int parent)
  {
    return (uint64_t(0xFFFFu - uint32_t(level)) << 48) | (uint64_t(uint32_t(parent)) << 16);
  }
  __device__ __forceinline__ int pk_index(uint64_t w) { return int(uint32_t(w >> 16)); }
  __device__ __forceinline__ int pk_level(uint64_t w) { return int(0xFFFFu - uint32_t(w >> 48)); }

  // uf_find_peak_root on packed records: returns the peak root of a, its level in level_A, and its word in w_root.
  // own = level of a. The root's level comes from the word that pointed to it, so the walk never reads input[].
  __device__ __forceinline__ int pk_find(const uint64_t* __restrict__ P, int a, int own, int& level_A,
                                         uint64_t* w_root)
  {
    const int level = level_A;
    int root = a, root_level = own;
    uint64_t w = P[a];
    while (pk_index(w) >= 0 && level <= pk_level(w))
    {
      root = pk_index(w);
      root_level = pk_level(w);
      w = P[root];
    }
    if (w_root)
      *w_root = w;
    level_A = root_level;
    return root;
  }

#if PK_USE_CAS
  // Algorithm 7: compare-and-swap on the whole word, re-find on failure.
  __device__ void pk_zip(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int a, int b)
  {
    using cuda::std::swap;
    int own_a = input[a], own_b = input[b];
    if (own_b < own_a)
    {
      swap(a, b);
      swap(own_a, own_b);
    }
    int level = own_a;
    uint64_t A_w = 0, B_w = 0;
    int A_level = level, B_level = level;
    a = pk_find(P, a, own_a, A_level, &A_w);
    b = pk_find(P, b, own_b, B_level, &B_w);
    while (a != b)
    {
      if (A_level == B_level && b < a)
      {
        swap(a, b);
        swap(A_w, B_w);
      }
      const uint64_t old = atomicCAS((unsigned long long*)(P + b), (unsigned long long)B_w,
                                     (unsigned long long)pk_make(A_level, a));
      const int old_index = pk_index(old);
      if (old_index == -1)
        return;
      const int oldv = pk_level(old);
      if (old_index == pk_index(B_w))
      {
        const int new_b = a, own_new_b = A_level;
        level = oldv;
        a = old_index;
        b = new_b;
        B_level = level;
        A_level = level;
        a = pk_find(P, a, oldv, A_level, &A_w);
        b = pk_find(P, b, own_new_b, B_level, &B_w);
      }
      else if (oldv < level)
        B_w = old;
      else
      {
        const int own = B_level;
        B_level = level;
        b = pk_find(P, b, own, B_level, &B_w);
      }
    }
  }
#else
  // Algorithm 6: one atomicMin per link. P + b receives the word of a (a darker than b, or equal with a smaller index).
  // The returned word is b's parent just before the update:
  //   root           -> b was a root: linked, done;
  //   larger word    -> we linked, and b's former parent (darker than a) still has to join a's chain: zip (old, a);
  //   smaller word   -> another thread gave b a brighter (or equal, smaller-index) parent: climb from it and retry;
  //   the same word  -> the link already existed.
  template <bool S = false>
  __device__ void pk_zip(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int a, int b)
  {
    using cuda::std::swap;
    int own_a = input[a], own_b = input[b];
    if (own_b < own_a)
    {
      swap(a, b);
      swap(own_a, own_b);
    }
    int level = own_a;
    int A_level = level, B_level = level;
    if (S)
      JSTAT(5, 1);
    a = pk_find(P, a, own_a, A_level, nullptr);
    b = pk_find(P, b, own_b, B_level, nullptr);
    while (a != b)
    {
      if (A_level == B_level && b < a)
        swap(a, b);
      const uint64_t neww = pk_make(A_level, a);
      const uint64_t old = atomicMin((unsigned long long*)(P + b), (unsigned long long)neww);
      if (S)
        JSTAT(old == kPkRoot ? 6 : old == neww ? 9 : old > neww ? 7 : 8, 1);
      if (old == kPkRoot || old == neww)
        return;
      if (old > neww) /* linked: b's former parent joins a's chain */
      {
        const int new_b = a, own_new_b = A_level;
        level = pk_level(old);
        A_level = level;
        B_level = level;
        a = pk_find(P, pk_index(old), level, A_level, nullptr);
        b = pk_find(P, new_b, own_new_b, B_level, nullptr);
      }
      else /* lost: b now hangs below a brighter parent; continue from there */
      {
        B_level = level;
        b = pk_find(P, pk_index(old), pk_level(old), B_level, nullptr);
      }
    }
  }
#endif

#if !PK_USE_CAS
  // S5 / C2 (Omar + Claude, 2026-10-29): jump pointers inside the parent word. Every node of a tile tree (every pixel
  // that is the level root of its node inside its 32x32 tile) stores, in the 16 free bits of its own word, the node
  // D node-steps further up its tile tree: its position in the tile (10 bits) and an upper bound of the level drop to
  // it (6-bit code, see pkj_decode). A walk reads the word it needs anyway; once it has taken `after` plain steps in a
  // find, it jumps whenever the bound proves the target's level is still >= the searched level. No second array, no
  // extra load per step. After a jump the walk knows only a lower bound of the current level (enough for further
  // jumps); the exact level comes from the next parent word, or from input[] once at the end of the find.
  // Why it stays exact: merges only insert nodes into chains (a zip interleaves two sorted chains), so a jump target
  // stays a true ancestor, and every node a jump skips lies between the two on a chain sorted by level, so its level is
  // >= the target's, hence >= the searched level. Jump bits are written once at tile commit and carried by every link.
  __device__ __forceinline__ int pkj_decode(uint32_t code) { return int((code & 7u) + 1u) << (2 * (code >> 3)); }
  // smallest 6-bit code whose decoded value is >= delta (an upper bound of the level drop); 63 = no jump
  __device__ __forceinline__ uint32_t pkj_code(int delta)
  {
    for (int e = 0; e < 8; ++e)
    {
      const int m = (delta + (1 << (2 * e)) - 1) >> (2 * e);
      if (m <= 8)
        return uint32_t(e << 3) | uint32_t(max(m, 1) - 1);
    }
    return 63u;
  }
  constexpr uint32_t kPkNoJump = 0xFFFFu;

  __device__ __forceinline__ int pkj_find(const uint16_t* __restrict__ input, const uint64_t* __restrict__ P, int a,
                                          int own, int& level_A, int after, int pitch, uint64_t& w_out)
  {
    const int level = level_A;
    int root = a, lev = own, steps = 0, tests = 0, taken = 0;
    bool exact = true;
    uint64_t w;
    while (true)
    {
      w = P[root];
      if (steps >= after)
      {
        const uint32_t jb = uint32_t(w) & 0xFFFFu;
        const int lb = lev - pkj_decode(jb & 63u); // lower bound of the jump target's level
        ++tests;
        if (lb >= level)
        {
          ++taken;
          const int li = int(jb >> 6), y = root / pitch, x = root - y * pitch;
          root = ((y & ~31) + (li >> 5)) * pitch + (x & ~31) + (li & 31);
          lev = lb;
          exact = false;
          continue;
        }
      }
      if (pk_index(w) >= 0 && level <= pk_level(w))
      {
        lev = pk_level(w);
        root = pk_index(w);
        exact = true;
        ++steps;
      }
      else
        break;
    }
    JSTAT(0, 1);
    JSTAT(1, steps);
    JSTAT(2, tests);
    JSTAT(3, taken);
    JSTAT(4, exact ? 0 : 1);
    if (!exact)
      lev = input[root];
    w_out = w;
    level_A = lev;
    return root;
  }

  // pk_zip (Algorithm 6, one atomicMin per link) with jump-aware finds; a link keeps b's own jump bits.
  __device__ void pkj_zip(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int a, int b, int after,
                          int pitch)
  {
    using cuda::std::swap;
    int own_a = input[a], own_b = input[b];
    if (own_b < own_a)
    {
      swap(a, b);
      swap(own_a, own_b);
    }
    int level = own_a;
    int A_level = level, B_level = level;
    uint64_t wa, wb;
    JSTAT(5, 1);
    a = pkj_find(input, P, a, own_a, A_level, after, pitch, wa);
    b = pkj_find(input, P, b, own_b, B_level, after, pitch, wb);
    int attempts = 0; // diagnostic build: link attempts of this zip
    while (a != b)
    {
      if (A_level == B_level && b < a)
      {
        swap(a, b);
        swap(wa, wb);
      }
      const uint64_t neww = pk_make(A_level, a) | (wb & 0xFFFFull);
      const uint64_t old = atomicMin((unsigned long long*)(P + b), (unsigned long long)neww);
      JSTAT(old == kPkRoot ? 6 : old == neww ? 9 : old > neww ? 7 : 8, 1);
      ++attempts;
      if (old == kPkRoot || old == neww)
      {
        ZSTAT_END(attempts);
        return;
      }
      if (old > neww)
      {
        const int new_b = a, own_new_b = A_level;
        level = pk_level(old);
        A_level = level;
        B_level = level;
        a = pkj_find(input, P, pk_index(old), level, A_level, after, pitch, wa);
        b = pkj_find(input, P, new_b, own_new_b, B_level, after, pitch, wb);
      }
      else
      {
        B_level = level;
        b = pkj_find(input, P, pk_index(old), pk_level(old), B_level, after, pitch, wb);
      }
    }
    ZSTAT_END(attempts);
  }

  // S5, link half (2026-11-04): a zip always needs its two finds (one per chain) at the same searched level, and
  // neither depends on the other. pkj_find runs them one after the other; here one thread walks both chains in the
  // same loop, so the two loads of an iteration are in flight together. Same moves, same results, same order of
  // links: only the loads overlap. Counters show the photos' border time is dominated by short finds (cathedral 4.4
  // steps per find), so overlapping the a-side and the b-side find should hide one round trip per link.
  struct PkjWalk
  {
    int root, lev, steps;
    bool exact, done;
    uint64_t w;
  };

  __device__ __forceinline__ void pkj_move(PkjWalk& s, uint64_t w, int level, int after, int pitch)
  {
    s.w = w;
    if (s.steps >= after)
    {
      const uint32_t jb = uint32_t(w) & 0xFFFFu;
      const int lb = s.lev - pkj_decode(jb & 63u);
      if (lb >= level)
      {
        const int li = int(jb >> 6), y = s.root / pitch, x = s.root - y * pitch;
        s.root = ((y & ~31) + (li >> 5)) * pitch + (x & ~31) + (li & 31);
        s.lev = lb;
        s.exact = false;
        return;
      }
    }
    if (pk_index(w) >= 0 && level <= pk_level(w))
    {
      s.lev = pk_level(w);
      s.root = pk_index(w);
      s.exact = true;
      ++s.steps;
    }
    else
      s.done = true;
  }

  // finds the peak roots of a and b at the same searched level, walking both chains in one loop
  __device__ __forceinline__ void pkj_find2(const uint16_t* __restrict__ input, const uint64_t* __restrict__ P,
                                            PkjWalk& A, PkjWalk& B, int level, int after, int pitch)
  {
    while (!(A.done && B.done))
    {
      const uint64_t wa = A.done ? A.w : P[A.root];
      const uint64_t wb = B.done ? B.w : P[B.root];
      if (!A.done)
        pkj_move(A, wa, level, after, pitch);
      if (!B.done)
        pkj_move(B, wb, level, after, pitch);
    }
    const int la = A.exact ? A.lev : int(input[A.root]);
    const int lbv = B.exact ? B.lev : int(input[B.root]);
    A.lev = la;
    B.lev = lbv;
  }

  __device__ __forceinline__ PkjWalk pkj_walk(int root, int own)
  {
    PkjWalk w;
    w.root = root;
    w.lev = own;
    w.steps = 0;
    w.exact = true;
    w.done = false;
    w.w = 0;
    return w;
  }

  // pkj_zip with paired finds; identical decisions
  __device__ void pkj_zip2(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int a, int b, int after,
                           int pitch)
  {
    using cuda::std::swap;
    int own_a = input[a], own_b = input[b];
    if (own_b < own_a)
    {
      swap(a, b);
      swap(own_a, own_b);
    }
    int level = own_a;
    PkjWalk A = pkj_walk(a, own_a), B = pkj_walk(b, own_b);
    pkj_find2(input, P, A, B, level, after, pitch);
    a = A.root;
    b = B.root;
    int A_level = A.lev, B_level = B.lev;
    uint64_t wa = A.w, wb = B.w;
    while (a != b)
    {
      if (A_level == B_level && b < a)
      {
        swap(a, b);
        swap(wa, wb);
      }
      const uint64_t neww = pk_make(A_level, a) | (wb & 0xFFFFull);
      const uint64_t old = atomicMin((unsigned long long*)(P + b), (unsigned long long)neww);
      if (old == kPkRoot || old == neww)
        return;
      if (old > neww)
      {
        const int new_b = a, own_new_b = A_level;
        level = pk_level(old);
        PkjWalk A2 = pkj_walk(pk_index(old), level), B2 = pkj_walk(new_b, own_new_b);
        pkj_find2(input, P, A2, B2, level, after, pitch);
        a = A2.root;
        b = B2.root;
        A_level = A2.lev;
        B_level = B2.lev;
        wa = A2.w;
        wb = B2.w;
      }
      else
      {
        B_level = level;
        b = pkj_find(input, P, pk_index(old), pk_level(old), B_level, after, pitch, wb);
      }
    }
  }

  // 2026-11-10, dark-first groups (ideas M1 / S2 without a sort): the 32 lanes of a warp hold 32 neighbouring border
  // edges. With groups > 1 every lane ranks its edge by level (the darker pixel of the edge) among the warp, and the
  // warp runs its edges in that many rounds, darkest group first. Lanes are synchronous, so the rounds need no barrier
  // and no extra launch, and the edges keep their place in memory (the global sort of 2026-10-10 lost locality).
  // Any order is exact: the zips are the same zips.
  template <bool Dual>
  __global__ void qt_border_all_pkj(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int width,
                                    int height, int pitch, int T, int ncols, int nrows, int after, int groups)
  {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long nv = (long long)ncols * height;
    int a = -1, b = -1;
    if (t < nv)
    {
      int j = int(t / height), y = int(t % height);
      b = y * pitch + (j + 1) * T;
      a = b - 1;
    }
    else if (t - nv < (long long)nrows * width)
    {
      t -= nv;
      int j = int(t / width), x = int(t % width);
      b = (j + 1) * T * pitch + x;
      a = b - pitch;
    }
    if (groups <= 1)
    {
      if (b >= 0)
      {
        if (Dual)
          pkj_zip2(input, P, a, b, after, pitch);
        else
          pkj_zip(input, P, a, b, after, pitch);
      }
      return;
    }
    const int key = b >= 0 ? min(int(input[a]), int(input[b])) : 0x10000; // lanes without an edge come last
    const unsigned lane = threadIdx.x & 31u;
    int rank = 0;
    for (unsigned i = 1; i < 32; ++i)
    {
      const unsigned src = (lane + i) & 31u;
      const int other = __shfl_sync(0xffffffffu, key, src);
      rank += (other < key || (other == key && src < lane)) ? 1 : 0;
    }
    const int group = (rank * groups) >> 5;
    for (int g = 0; g < groups; ++g)
      if (group == g && b >= 0)
      {
        if (Dual)
          pkj_zip2(input, P, a, b, after, pitch);
        else
          pkj_zip(input, P, a, b, after, pitch);
      }
  }
  // 2026-11-10, border segments in a chosen order (L1 / L2 locality, Omar: "threads of one SM that ask for the same
  // data"). The plain kernel takes all vertical borders column by column, then all horizontal borders row by row, so
  // the two borders of a tile are handled far apart in time and by different SMs. Here a host-built list names the
  // border segments (one tile side each, <= 32 edges, one warp) in any order; a block of 256 threads takes 8
  // consecutive segments. Any order is exact: the zips are the same zips.
  // seg word: bits 0-31 = index of the first pixel on the far side (b), bits 32-39 = edges, bit 40 = vertical border.
  // roots != null: inline skeleton (see qt_skeleton_pkj). Lane 0 of a segment first zips the darkest pixels of the
  // two tiles that share this border, then the 32 lanes zip the edges. The skeleton link of a tile pair is then made
  // just before that pair's edges, in the list's (raster-like) order, instead of all at once in a separate kernel.
  // seg0: first segment of this launch (the pipelined merge launches one range of the list per band of tile rows).
  __global__ void qt_border_segs_pkj(const uint16_t* __restrict__ input, uint64_t* __restrict__ P,
                                     const uint64_t* __restrict__ segs, int nsegs, int pitch, int after,
                                     const int32_t* __restrict__ roots, int T, int ntx, int seg0,
                                     const uint16_t* __restrict__ sub, int sub_pairs)
  {
    const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int si = seg0 + int(t >> 5), k = int(t & 31);
    if (si >= nsegs)
      return;
    const uint64_t sw = segs[si];
    const bool vertical = ((sw >> 40) & 1u) != 0;
    const int b0 = int(uint32_t(sw));
    // N10: lanes 1-2 zip the darkest pixels of the two pairs of 16x16 blocks that face each other across this
    // border, lanes 3-6 those of the four pairs of 8x8 blocks, lanes 7-14 those of the eight pairs of 4x4 blocks
    // (sub_pairs = 2, 6 or 14). A block is a connected set, so the proof of the skeleton holds for each pair.
    // They give the merge of this border starting points between the tile roots and the edges.
    if (roots && (k == 0 || (sub && k <= sub_pairs)))
    {
      const int y = b0 / pitch, x = b0 - y * pitch;
      const int tb = (y / T) * ntx + x / T, ta = vertical ? tb - 1 : tb - ntx;
      int va = -1, vb = -1;
      if (k == 0)
      {
        va = roots[ta];
        vb = roots[tb];
      }
      else
      {
        const int g = k <= 2 ? 2 : k <= 6 ? 4 : 8, j = k <= 2 ? k - 1 : k <= 6 ? k - 3 : k - 7;
        const int base = k <= 2 ? 80 : k <= 6 ? 64 : 0;
        const int ea = base + (vertical ? j * g + (g - 1) : (g - 1) * g + j), eb = base + (vertical ? j * g : j);
        const int la = sub[ta * 84 + ea], lb = sub[tb * 84 + eb];
        if (la != 0xFFFF && lb != 0xFFFF)
        {
          const int ya = vertical ? y : y - T, xa = vertical ? x - T : x;
          va = (ya + (la >> 5)) * pitch + xa + (la & 31);
          vb = (y + (lb >> 5)) * pitch + x + (lb & 31);
        }
      }
      if (va >= 0 && va != vb)
        pkj_zip(input, P, va, vb, after, pitch);
    }
    if (k >= int((sw >> 32) & 0xFFu))
      return;
    const int b = b0 + k * (vertical ? pitch : 1);
    pkj_zip(input, P, vertical ? b - 1 : b - pitch, b, after, pitch);
  }
  // 2026-11-10, min-pooling skeleton (pooling idea; Omar asked for filters / pooling that help the merge).
  // Finding: the border kernel's time is set by its few longest zips. A zip that starts at the darkest edge between
  // two regions has to interleave, alone, everything both regions hold below that edge: thousands of link attempts in
  // a row, while the rest of the GPU idles (cuda/results/2026-11-10-*.md).
  // Fact used: a tile is a connected set, so at the level of its darkest pixel r the whole tile is in r's component.
  // For two neighbouring tiles A and B, r_A and r_B are therefore in one component at level min(f(r_A), f(r_B)):
  // (r_A, r_B) can be zipped like an image edge without changing any threshold set. The same holds for the darkest
  // pixels of neighbouring 2x2, 4x4, ... blocks of tiles (min-pooling pyramid). These few zips (2.7 per tile) join
  // the dark ends of all tile trees first. Afterwards a border zip between A and B meets a common ancestor at the
  // latest at the darker of r_A and r_B: it never works below its own two tiles.
  struct SkelPlan
  {
    int levels;
    int off[10]; // first thread of each pyramid level; off[levels] = number of threads
  };

  __global__ void qt_skeleton_pkj(const uint16_t* __restrict__ input, uint64_t* __restrict__ P,
                                  const int32_t* __restrict__ roots, int ntx, int nty, int pitch, int after,
                                  SkelPlan plan)
  {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plan.off[plan.levels])
      return;
    int k = 0;
    while (t >= plan.off[k + 1])
      ++k;
    const int side = 1 << k, nbx = (ntx + side - 1) >> k, nby = (nty + side - 1) >> k;
    int r = t - plan.off[k];
    const int nh = (nbx - 1) * nby;
    int I, J, I2, J2;
    if (r < nh)
    {
      I = r / (nbx - 1);
      J = r % (nbx - 1);
      I2 = I;
      J2 = J + 1;
    }
    else
    {
      r -= nh;
      I = r / nbx;
      J = r % nbx;
      I2 = I + 1;
      J2 = J;
    }
    // darkest pixel of a block of tiles (ties: smaller index)
    auto darkest = [&](int bi, int bj) {
      int best = -1, best_level = 0x10000;
      const int i1 = min((bi + 1) << k, nty), j1 = min((bj + 1) << k, ntx);
      for (int i = bi << k; i < i1; ++i)
        for (int j = bj << k; j < j1; ++j)
        {
          const int px = roots[i * ntx + j], lv = input[px];
          if (lv < best_level || (lv == best_level && px < best))
          {
            best = px;
            best_level = lv;
          }
        }
      return best;
    };
    const int a = darkest(I, J), b = darkest(I2, J2);
    if (a != b)
      pkj_zip(input, P, a, b, after, pitch);
  }
#endif

  // flatten (merge_tree.cu) on packed records: one pointer-compression walk per pixel, same result as the authors'.
  // Reads only the records (the parent's level is in the pixel's own word).
  __global__ void flatten_pk(const uint64_t* __restrict__ P, int32_t* __restrict__ parent, int width, int height,
                             int pitch)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
      return;
    int i = y * pitch + x;
    const uint64_t w = P[i];
    int q = pk_index(w);
    if (q >= 0)
    {
      int level = pk_level(w);
      q = pk_find(P, q, level, level, nullptr);
    }
    parent[i] = q;
  }

  // Parent storage of the fine union-find: int32 parents (the authors' layout) or packed records (Design A).
  struct ParentsI32
  {
    int32_t* p;
    __device__ __forceinline__ void zip(const uint16_t* f, int a, int b) const { uf_zip_global(f, p, a, b); }
  };
  struct ParentsPk
  {
    uint64_t* p;
    __device__ __forceinline__ void zip(const uint16_t* f, int a, int b) const { pk_zip(f, p, a, b); }
  };

  __global__ void c2f_make_coarse(const uint16_t* __restrict__ f, uint8_t* __restrict__ c, int width, int height,
                                  int pitch, int shift)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height)
      c[y * pitch + x] = uint8_t(f[y * pitch + x] >> shift);
  }

  // compute_maxtree_tile_HDR (maxtree_hdr.cu) restricted to same-coarse-value edges.
  template <int TILE_WIDTH, int TILE_HEIGHT>
  // level_threshold: 0 = every tile noisy (v3); >= TILE_WIDTH * TILE_HEIGHT = every tile smooth; otherwise the
  // tile's distinct levels are counted (shared-memory bitmap) and the tile is smooth if count <= threshold.
  __global__ void c2f_tile(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width, int height,
                           int pitch, int shift, int connectivity, int level_threshold, uint8_t* tile_smooth,
                           uint64_t* __restrict__ packed)
  {
    __shared__ uint16_t sInput[TILE_HEIGHT * TILE_WIDTH];
    __shared__ int32_t sParent[TILE_HEIGHT * TILE_WIDTH];
    __shared__ unsigned sBits[2048];
    __shared__ int sLevels;

    int bx = blockIdx.x * TILE_WIDTH, by = blockIdx.y * TILE_HEIGHT;
    int gx = bx + threadIdx.x, gy = by + threadIdx.y;
    int w = min(width - bx, TILE_WIDTH), h = min(height - by, TILE_HEIGHT);
    int gidx = gy * pitch + gx;
    int a = threadIdx.y * TILE_WIDTH + threadIdx.x;
    bool inside = threadIdx.x < w && threadIdx.y < h;

    if (inside)
    {
      sInput[a] = input[gidx];
      sParent[a] = -1;
    }
    bool smooth = level_threshold >= TILE_WIDTH * TILE_HEIGHT;
    if (level_threshold > 0 && !smooth) // count the tile's distinct levels
    {
      for (int i = a; i < 2048; i += TILE_WIDTH * TILE_HEIGHT)
        sBits[i] = 0;
      if (a == 0)
        sLevels = 0;
      __syncthreads();
      if (inside)
        atomicOr(&sBits[sInput[a] >> 5], 1u << (sInput[a] & 31));
      __syncthreads();
      int n = 0;
      for (int i = a; i < 2048; i += TILE_WIDTH * TILE_HEIGHT)
        n += __popc(sBits[i]);
      if (n)
        atomicAdd(&sLevels, n);
      __syncthreads();
      smooth = sLevels <= level_threshold;
    }
    else
      __syncthreads();
    if (a == 0 && tile_smooth)
      tile_smooth[blockIdx.y * gridDim.x + blockIdx.x] = smooth ? 1 : 0;

    if (inside)
    {
      auto same = [&](int u, int v) { return smooth || (sInput[u] >> shift) == (sInput[v] >> shift); };
      if (threadIdx.x > 0)
      {
        int b = a - 1;
        if (connectivity == 8 && threadIdx.y > 0 && same(a - TILE_WIDTH, b))
          uf_zip_global(sInput, sParent, a - TILE_WIDTH, b);
        if (same(a, b))
          uf_zip_global(sInput, sParent, a, b);
        if (connectivity == 8 && threadIdx.y > 0 && same(a, b - TILE_WIDTH))
          uf_zip_global(sInput, sParent, a, b - TILE_WIDTH);
      }
      if (threadIdx.y > 0 && same(a, a - TILE_WIDTH))
        uf_zip_global(sInput, sParent, a, a - TILE_WIDTH);
    }
    __syncthreads();

    if (inside)
    {
      int qindex = sParent[a];
      if (qindex != -1)
        qindex = uf_find_peak_root(sInput, sParent, qindex, sInput[qindex], nullptr);
      cooperative_groups::coalesced_threads().sync();
      sParent[a] = qindex;
      const int gq = qindex == -1 ? -1 : (by + qindex / TILE_WIDTH) * pitch + (bx + qindex % TILE_WIDTH);
      if (packed) // Design A: the parent's level travels with its index
        packed[gidx] = gq == -1 ? kPkRoot : pk_make(sInput[qindex], gq);
      else
        parent[gidx] = gq;
    }
  }

  // Per-tile classification, read by the border and emit kernels (nullptr: no tile is smooth).
  struct TileInfo
  {
    const uint8_t* smooth;
    int pitch, count_tile_x;
    __device__ __forceinline__ bool is_smooth(int p) const
    {
      if (!smooth)
        return false;
      int y = p / pitch, x = p - y * pitch;
      return smooth[(y / 16) * count_tile_x + x / 64];
    }
    // an edge is processed directly (authors' way) iff both of its pixels lie in smooth tiles
    __device__ __forceinline__ bool direct(int p, int q) const { return is_smooth(p) && is_smooth(q); }
  };

  // merge_maxtree_h / merge_maxtree_v (merge_tree.cu): same-coarse-value edges, and every edge between two smooth
  // tiles.
  template <class P>
  __device__ __forceinline__ void zip_if_same(const uint16_t* input, P parent, int shift, int a, int b,
                                              TileInfo tiles)
  {
    if ((input[a] >> shift) == (input[b] >> shift) || tiles.direct(a, b))
      parent.zip(input, a, b);
  }

  template <class P>
  __global__ void c2f_merge_h(const uint16_t* __restrict__ input, P parent, int pitch, int width,
                              int height, int tile_size, int shift, int connectivity, TileInfo tiles)
  {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = (blockIdx.x * blockDim.x + threadIdx.x + 1) * tile_size;
    int a = y * pitch + (x - 1), b = y * pitch + x;
    if (x < width && y < height)
    {
      if (connectivity == 8 && y > 0)
        zip_if_same(input, parent, shift, a - pitch, b, tiles);
      zip_if_same(input, parent, shift, a, b, tiles);
      if (connectivity == 8 && y > 0)
        zip_if_same(input, parent, shift, a, b - pitch, tiles);
    }
  }

  template <class P>
  __global__ void c2f_merge_v(const uint16_t* __restrict__ input, P parent, int pitch, int width,
                              int height, int tile_size, int shift, int connectivity, TileInfo tiles)
  {
    int y = (blockIdx.y * blockDim.y + threadIdx.y + 1) * tile_size;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int a = (y - 1) * pitch + x, b = y * pitch + x;
    if (x < width && y < height)
    {
      if (connectivity == 8 && x > 0)
        zip_if_same(input, parent, shift, a - 1, b, tiles);
      zip_if_same(input, parent, shift, a, b, tiles);
      if (connectivity == 8 && x > 0)
        zip_if_same(input, parent, shift, a, b - 1, tiles);
    }
  }

  // Level root of p in the (flattened) coarse tree = id of p's coarse node.
  __device__ __forceinline__ int coarse_node(const uint8_t* c, const int32_t* pc, int p)
  {
    int q = pc[p];
    return (q >= 0 && c[q] == c[p]) ? q : p;
  }

  // Every edge whose pixels have different coarse values: attach the brighter side's child region (as one
  // contracted vertex) to the darker pixel's refined tree.
  __global__ void c2f_cross(C2FValues vals, const uint8_t* __restrict__ c, const int32_t* __restrict__ pc,
                            int32_t* parent, int pitch, int width, int height, int connectivity)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
      return;
    int p = y * pitch + x;
    int nb[4], n = 0;
    if (x + 1 < width)
      nb[n++] = p + 1;
    if (y + 1 < height)
    {
      nb[n++] = p + pitch;
      if (connectivity == 8 && x + 1 < width)
        nb[n++] = p + pitch + 1;
      if (connectivity == 8 && x > 0)
        nb[n++] = p + pitch - 1;
    }
    for (int i = 0; i < n; ++i)
    {
      int q = nb[i];
      if (c[p] == c[q])
        continue;
      int lo = c[p] < c[q] ? p : q, hi = c[p] < c[q] ? q : p;
      int k = coarse_node(c, pc, lo);
      // the child of k whose region holds hi: walk up from hi's coarse node until the parent is k
      int j = coarse_node(c, pc, hi);
      while (pc[j] != k)
        j = pc[j];
      c2f_zip(vals, parent, lo, vals.V0 + j);
    }
  }

  // Dense ids for coarse nodes (0, 1, 2, ...): flag[p] = 1 where p is a coarse level root; an exclusive scan of the
  // flags gives each node its id. Contracted vertex of node k = V0 + id[k].
  __global__ void c2f_mark_nodes(const uint8_t* __restrict__ c, const int32_t* __restrict__ pc,
                                 int32_t* __restrict__ flag, int pitch, int width, int height)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pitch || y >= height)
      return;
    int p = y * pitch + x;
    flag[p] = (x < width && coarse_node(c, pc, p) == p) ? 1 : 0;
  }

  // Balanced work loop: items <= 1: one item per thread (plain launch). Otherwise each block owns a chunk of
  // blockDim.x * items work items and threads take the next one from a shared-memory counter when they finish,
  // so a lane that ends a short walk does not idle until the longest walk of its warp is done.
  template <class F>
  __device__ __forceinline__ void balanced_for(size_t n, int items, F&& body)
  {
    if (items <= 1)
    {
      size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i < n)
        body(i);
      return;
    }
    __shared__ unsigned sNext;
    if (threadIdx.x == 0)
      sNext = 0;
    __syncthreads();
    const size_t base = size_t(blockIdx.x) * blockDim.x * items;
    const unsigned chunk = blockDim.x * unsigned(items);
    for (unsigned j = atomicAdd(&sNext, 1u); j < chunk; j = atomicAdd(&sNext, 1u))
    {
      size_t i = base + j;
      if (i >= n)
        break;
      body(i);
    }
  }

  inline unsigned balanced_blocks(size_t n, int items)
  {
    size_t per = size_t(256) * (items > 1 ? items : 1);
    return unsigned((n + per - 1) / per);
  }

  // -------------------------------------------------------------------------------------------------------------
  // Lockstep zip engine (idea L2). Nsight: the walk kernels run ~3.5 of 32 lanes per instruction because every
  // thread runs its own zip to the end and lanes drift apart; more warps did not help. Here each lane keeps the
  // state of one zip in registers and every iteration of the warp loop performs ONE memory step of every lane's zip,
  // so the lanes stay at the same program point; a lane whose zip ended takes the next job of the warp's range at
  // once. The memory operations of each zip are exactly those of uf_zip_global (merge_tree.cu), only interleaved
  // differently, so the result is the same (the concurrent zips were already allowed to interleave).
  //   phase 0: take a job; 1: walk both chains one step (independent loads); 2: link (atomicCAS);
  //   3: after a failed CAS, read the value of the new parent; 4: no more jobs.
  // -------------------------------------------------------------------------------------------------------------
  constexpr unsigned kFullMask = 0xffffffffu;

  template <class JobFn>
  __device__ void lockstep_zips(const uint16_t* __restrict__ f, int32_t* parent, long long begin, long long end,
                                JobFn job)
  {
    const int lane = threadIdx.x & 31;
    const unsigned lower = (1u << lane) - 1;
    long long cursor = begin;
    int phase = 0, lvl = 0, old = 0;
    int ra = 0, va = 0, qa = 0, sva = -1, sta = 0; // walk A: root, its value, next (or stop) parent, stop value, state
    int rb = 0, vb = 0, qb = 0, svb = -1, stb = 0; // state: 0 = needs parent[r], 1 = next candidate known, 2 = done
    while (__any_sync(kFullMask, phase != 4))
    {
      const unsigned need = __ballot_sync(kFullMask, phase == 0);
      if (need)
      {
        const long long mine = cursor + __popc(need & lower);
        cursor += __popc(need);
        if (phase == 0)
        {
          int a, b;
          if (mine >= end)
            phase = 4;
          else if (job(mine, a, b) && a != b)
          {
            int fa = f[a], fb = f[b];
            if (fb < fa)
            {
              int t = a; a = b; b = t;
              t = fa; fa = fb; fb = t;
            }
            lvl = fa;
            ra = a; va = fa; sta = 0;
            rb = b; vb = fb; stb = 0;
            phase = 1;
          }
        }
      }
      if (phase == 1)
      {
        // uf_find_peak_root for both chains, one hop each: climb while the ancestor's level is >= lvl
        if (sta == 0)
        {
          qa = parent[ra];
          sva = -1;
          sta = qa < 0 ? 2 : 1;
        }
        else if (sta == 1)
        {
          const int v = f[qa], p = parent[qa];
          if (lvl <= v)
          {
            ra = qa; va = v; qa = p;
            if (p < 0) { sta = 2; sva = -1; }
          }
          else { sta = 2; sva = v; }
        }
        if (stb == 0)
        {
          qb = parent[rb];
          svb = -1;
          stb = qb < 0 ? 2 : 1;
        }
        else if (stb == 1)
        {
          const int v = f[qb], p = parent[qb];
          if (lvl <= v)
          {
            rb = qb; vb = v; qb = p;
            if (p < 0) { stb = 2; svb = -1; }
          }
          else { stb = 2; svb = v; }
        }
        if (sta == 2 && stb == 2)
          phase = 2;
      }
      else if (phase == 2)
      {
        if (ra == rb)
          phase = 0;
        else
        {
          if (va == vb && rb < ra) // total order on equal levels: the smaller index becomes the parent
          {
            int t;
            t = ra; ra = rb; rb = t;
            t = va; va = vb; vb = t;
            t = qa; qa = qb; qb = t;
            t = sva; sva = svb; svb = t;
          }
          const int o = int(atomicCAS((unsigned*)parent + rb, unsigned(qb), unsigned(ra)));
          if (o == -1)
            phase = 0;
          else if (o == qb) // linked rb under ra; continue zipping the old parent of rb into ra's chain
          {
            lvl = svb;
            rb = ra; vb = va;
            ra = o; va = svb;
            sta = 0; stb = 0;
            phase = 1;
          }
          else
          {
            old = o;
            phase = 3;
          }
        }
      }
      else if (phase == 3)
      {
        const int ov = f[old];
        if (ov < lvl) // rb is still a level root: retry the link with its new parent
        {
          qb = old; svb = ov;
          phase = 2;
        }
        else // rb moved up: walk its chain again from rb
        {
          stb = 0;
          phase = 1;
        }
      }
    }
  }

  // Launch shape for the engine: each warp owns a contiguous range of 32 x jobs_per_lane jobs.
  inline unsigned lockstep_blocks(long long n, int jobs_per_lane)
  {
    const long long per_warp = 32LL * jobs_per_lane;
    const long long warps = (n + per_warp - 1) / per_warp;
    return unsigned((warps + 3) / 4); // 128-thread blocks
  }

  __device__ __forceinline__ void lockstep_range(long long n, int jobs_per_lane, long long& begin, long long& end)
  {
    const long long warp = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 32;
    begin = warp * 32LL * jobs_per_lane;
    end = begin + 32LL * jobs_per_lane;
    if (end > n)
      end = n;
  }

  // Square filter. Edge order: (weight = min of the two pixel values, edge id); edge id = 2p (to the right) or
  // 2p + 1 (downwards), p = pitched index of the left / upper pixel.
  __device__ __forceinline__ uint64_t edge_key(const uint16_t* f, int a, int b, int id)
  {
    return (uint64_t(min(f[a], f[b])) << 32) | unsigned(id);
  }

  // true if 'me' is the weakest of the four edges of the 2x2 square with top-left pixel (x0, y0)
  __device__ __forceinline__ bool weakest_in_square(const uint16_t* f, int pitch, int width, int height, int x0,
                                                    int y0, uint64_t me)
  {
    if (x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height)
      return false;
    int p = y0 * pitch + x0;
    uint64_t top = edge_key(f, p, p + 1, 2 * p), left = edge_key(f, p, p + pitch, 2 * p + 1);
    uint64_t right = edge_key(f, p + 1, p + 1 + pitch, 2 * (p + 1) + 1);
    uint64_t bottom = edge_key(f, p + pitch, p + pitch + 1, 2 * (p + pitch));
    return me == min(min(top, left), min(right, bottom));
  }

  // Edge slot 0 = (p, p+1), slot 1 = (p, p+pitch). Dropped if it is the weakest edge of either adjacent square.
  __device__ __forceinline__ bool square_dropped(const uint16_t* f, int pitch, int width, int height, int x, int y,
                                                 int slot)
  {
    int p = y * pitch + x;
    if (slot == 0)
    {
      uint64_t me = edge_key(f, p, p + 1, 2 * p);
      return weakest_in_square(f, pitch, width, height, x, y - 1, me) ||
             weakest_in_square(f, pitch, width, height, x, y, me);
    }
    uint64_t me = edge_key(f, p, p + pitch, 2 * p + 1);
    return weakest_in_square(f, pitch, width, height, x - 1, y, me) ||
           weakest_in_square(f, pitch, width, height, x, y, me);
  }

  // v3, step a: one sort key per real cross edge, appended compactly (one atomic per warp and slot).
  // key = id(contracted vertex) << fine_bits | fine bits of f(lo); payload lo. All darker pixels of one contracted
  // vertex lie in the same coarse node, so they share the coarse bits and only the fine bits order them.
  template <class K>
  __global__ void c2f_emit(const uint16_t* __restrict__ f, const uint8_t* __restrict__ c,
                           const int32_t* __restrict__ pc, const int32_t* __restrict__ id, K* __restrict__ keys,
                           int32_t* __restrict__ los, unsigned* __restrict__ count, int pitch, int width, int height,
                           int connectivity, int fine_bits, TileInfo tiles, bool square)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool inside = x < width && y < height; // no early return: the whole warp takes part in the ballots
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    const int slots = connectivity == 8 ? 4 : 2;
    const unsigned fine_mask = (1u << fine_bits) - 1;
    int p = y * pitch + x;
    int nb[4] = {-1, -1, -1, -1};
    if (inside)
    {
      if (x + 1 < width)
        nb[0] = p + 1;
      if (y + 1 < height)
      {
        nb[1] = p + pitch;
        if (connectivity == 8 && x + 1 < width)
          nb[2] = p + pitch + 1;
        if (connectivity == 8 && x > 0)
          nb[3] = p + pitch - 1;
      }
    }
    for (int i = 0; i < slots; ++i)
    {
      int q = nb[i];
      bool valid = q >= 0 && c[p] != c[q] && !tiles.direct(p, q) &&
                   !(square && i < 2 && square_dropped(f, pitch, width, height, x, y, i));
      K key = 0;
      int lo = 0;
      if (valid)
      {
        lo = c[p] < c[q] ? p : q;
        int hi = c[p] < c[q] ? q : p;
        int k = coarse_node(c, pc, lo);
        int j = coarse_node(c, pc, hi); // walk up to the child of k that holds hi
        while (pc[j] != k)
          j = pc[j];
        key = (K(id[j]) << fine_bits) | K(f[lo] & fine_mask);
      }
      unsigned mask = __ballot_sync(0xffffffffu, valid);
      if (mask == 0)
        continue;
      int leader = __ffs(mask) - 1;
      unsigned base = 0;
      if (lane == leader)
        base = atomicAdd(count, unsigned(__popc(mask)));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (valid)
      {
        unsigned at = base + __popc(mask & ((1u << lane) - 1));
        keys[at] = key;
        los[at] = lo;
      }
    }
  }

  // v3, step b: position of each run of equal keys (then a max-scan gives every element its run head).
  template <class K>
  __global__ void c2f_run_starts(const K* __restrict__ keys, int32_t* __restrict__ start, size_t n)
  {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
      start[i] = (i == 0 || keys[i] != keys[i - 1]) ? int32_t(i) : 0;
  }

  struct MaxOp
  {
    __device__ __forceinline__ int32_t operator()(int32_t a, int32_t b) const { return a > b ? a : b; }
  };

  // v3, step c: run members zip to their run head; each run head zips to the previous run head of the same
  // contracted vertex (next lower value); the last element (brightest) receives the vertex.
  // attach = one entry per contracted vertex (dParent + V0); parent = the fine union-find (int32 or packed).
  template <class K, class P>
  __global__ void c2f_chain(const uint16_t* __restrict__ f, const K* __restrict__ keys,
                            const int32_t* __restrict__ los, const int32_t* __restrict__ head, P parent,
                            int32_t* attach, size_t n, int fine_bits, int items)
  {
    balanced_for(n, items, [&](size_t i) {
      K X = keys[i] >> fine_bits;
      size_t h = size_t(head[i]);
      if (h != i)
        parent.zip(f, los[h], los[i]);
      else if (i > 0 && (keys[i - 1] >> fine_bits) == X)
        parent.zip(f, los[size_t(head[i - 1])], los[i]);
      if (i + 1 == n || (keys[i + 1] >> fine_bits) != X)
        attach[size_t(X)] = los[i];
    });
  }

  // After flatten: the root of each node's refinement (parent -1) hangs where the node's contracted vertex landed.
  // id = dense node ids (sorted path) or nullptr (naive path: contracted vertex of node k is V0 + k).
  __global__ void c2f_stitch(const uint16_t* __restrict__ f, const uint8_t* __restrict__ c,
                             const int32_t* __restrict__ pc, const int32_t* __restrict__ id, int32_t* parent, int V0,
                             int pitch, int width, int height)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
      return;
    int p = y * pitch + x;
    if (parent[p] != -1)
      return;
    int k = coarse_node(c, pc, p);
    if (pc[k] < 0)
      return; // root of the whole tree
    int q = parent[V0 + (id ? id[k] : k)];
    assert(q >= 0); // every non-root coarse node is attached to its parent node
    int r = parent[q]; // pixels are flattened: one step reaches the level root
    if (r >= 0 && f[r] == f[q])
      q = r;
    parent[p] = q;
  }

  // v4 stitch: for each coarse node k whose contracted vertex received an attach point a, zip (a, k). Equivalent to
  // the edge between the brightest darker neighbour and the region (every pixel of the region is brighter), so the
  // result is plain union-find and order-independent. Runs before the flatten.
  __global__ void c2f_attach(const uint16_t* __restrict__ f, const uint8_t* __restrict__ c,
                             const int32_t* __restrict__ pc, const int32_t* __restrict__ id, int32_t* parent, int V0,
                             int pitch, int width, int height)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
      return;
    int p = y * pitch + x;
    if (coarse_node(c, pc, p) != p)
      return;
    int a = parent[V0 + id[p]];
    if (a >= 0)
      uf_zip_global(f, parent, a, p);
  }

  // v6: the chain zips through the lockstep engine
  template <class K>
  __global__ void c2f_chain_ls(const uint16_t* __restrict__ f, const K* __restrict__ keys,
                               const int32_t* __restrict__ los, const int32_t* __restrict__ head, int32_t* parent,
                               int V0, long long n, int fine_bits, int jobs_per_lane)
  {
    long long begin, end;
    lockstep_range(n, jobs_per_lane, begin, end);
    lockstep_zips(f, parent, begin, end, [&](long long i, int& a, int& b) {
      const K X = keys[i] >> fine_bits;
      if (i + 1 == n || (keys[i + 1] >> fine_bits) != X)
        parent[V0 + size_t(X)] = los[i]; // the brightest neighbour receives the contracted vertex
      const long long h = head[i];
      if (h != i)
      {
        a = los[h];
        b = los[i];
        return true;
      }
      if (i > 0 && (keys[i - 1] >> fine_bits) == X)
      {
        a = los[head[i - 1]];
        b = los[i];
        return true;
      }
      return false;
    });
  }

  // v5: list of coarse nodes (pixel of node id i), so the stitch runs over nodes, not over all pixels
  __global__ void c2f_scatter_nodes(const int32_t* __restrict__ flag, const int32_t* __restrict__ id,
                                    int32_t* __restrict__ node_pixel, int pitch, int height)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pitch || y >= height)
      return;
    int p = y * pitch + x;
    if (flag[p])
      node_pixel[id[p]] = p;
  }

  template <class P>
  __global__ void c2f_attach_nodes(const uint16_t* __restrict__ f, const int32_t* __restrict__ node_pixel,
                                   P parent, const int32_t* attach, size_t nodes, int items)
  {
    balanced_for(nodes, items, [&](size_t i) {
      int a = attach[i];
      if (a >= 0)
        parent.zip(f, a, node_pixel[i]);
    });
  }

  // v3 cross-edge step for one key width: emit (compacted), sort, run heads, chain.
  template <class K>
  void c2f_sorted_cross(const uint16_t* dF, const uint8_t* dC, const int32_t* dPc, const int32_t* dId,
                        int32_t* dParent, void* keyBuf, void* keyBufOut, int32_t* dLos, int32_t* dLosOut,
                        int32_t* dScratch, unsigned* dCount, void* dTemp, size_t tempBytes, int V0, int pitch,
                        int width, int height, int connectivity, int fine_bits, int end_bit, cudaEvent_t evZip,
                        TileInfo tiles, bool square, int items, bool lockstep, uint64_t* dPacked)
  {
    K* keys = (K*)keyBuf;
    K* keysOut = (K*)keyBufOut;
    cudaMemsetAsync(dCount, 0, sizeof(unsigned));
    c2f_emit<K><<<dim3((width + 31) / 32, (height + 7) / 8), dim3(32, 8)>>>(
      dF, dC, dPc, dId, keys, dLos, dCount, pitch, width, height, connectivity, fine_bits, tiles, square);
    unsigned n = 0;
    cudaMemcpy(&n, dCount, sizeof(unsigned), cudaMemcpyDeviceToHost); // the sort needs the count on the host
    if (n > 0)
    {
      size_t bytes = tempBytes;
      cub::DeviceRadixSort::SortPairs(dTemp, bytes, keys, keysOut, dLos, dLosOut, int(n), 0, end_bit);
      c2f_run_starts<K><<<(n + 255) / 256, 256>>>(keysOut, dScratch, n);
      bytes = tempBytes;
      cub::DeviceScan::InclusiveScan(dTemp, bytes, dScratch, dLos, MaxOp{}, int(n)); // dLos = run heads
    }
    cudaEventRecord(evZip);
    if (n > 0)
    {
      if (lockstep)
        c2f_chain_ls<K><<<lockstep_blocks(n, g_ls_jobs), 128>>>(dF, keysOut, dLosOut, dLos, dParent, V0,
                                                                 (long long)n, fine_bits, g_ls_jobs);
      else if (dPacked)
        c2f_chain<K, ParentsPk><<<balanced_blocks(n, items), 256>>>(dF, keysOut, dLosOut, dLos, ParentsPk{dPacked},
                                                                    dParent + V0, n, fine_bits, items);
      else
        c2f_chain<K, ParentsI32><<<balanced_blocks(n, items), 256>>>(dF, keysOut, dLosOut, dLos,
                                                                     ParentsI32{dParent}, dParent + V0, n, fine_bits,
                                                                     items);
    }
  }

  void check_c2f(cudaError_t err, const char* what)
  {
    if (err != cudaSuccess)
      fmt::print(stderr, "c2f: {} failed: {}\n", what, cudaGetErrorString(err));
  }
} // namespace

int c2f_auto_shift(int maxval)
{
  int s = 0;
  while ((maxval >> s) > 255)
    ++s;
  return s;
}

void maxtree_c2f(const uint16_t* input_buffer, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                 std::ptrdiff_t parent_stride, uint32_t variant, int shift, Chrono* chrono)
{
  const int connectivity = variant & MAXTREE_CONNECTIVITY_MASK;
  constexpr int TILE_WIDTH = 64, TILE_HEIGHT = 16;

  uint16_t* dF;
  size_t fPitchBytes;
  check_c2f(ws_malloc_pitch(kWsC2fF, &dF, &fPitchBytes, width * sizeof(uint16_t), height), "alloc input");
  const int pitch = int(fPitchBytes / sizeof(uint16_t)); // one element pitch for every array
  const int V0 = pitch * height;                         // first contracted vertex
  uint8_t* dC;
  int32_t *dPc, *dParent;
  check_c2f(ws_malloc(kWsC2fC, &dC, size_t(V0)), "alloc coarse");
  check_c2f(ws_malloc(kWsC2fPc, &dPc, size_t(V0) * sizeof(int32_t)), "alloc coarse parent");
  check_c2f(ws_malloc(kWsC2fParent, &dParent, 2 * size_t(V0) * sizeof(int32_t)), "alloc parent");
  check_c2f(cudaMemset(dParent + V0, 0xFF, size_t(V0) * sizeof(int32_t)), "init contracted vertices");

  // v3 buffers (worst case: every edge crosses). Keys use 64-bit storage and are reinterpreted as 32-bit when the
  // key fits: id bits + fine bits <= 32.
  const bool naive = (variant & kC2FNaive) != 0;
  const bool square = (variant & kC2FSquare) != 0 && connectivity == 4;
  const bool lockstep = (variant & kLockstep) != 0;
  // Design A in the C2F path: the fine union-find (tile commit, fine borders, chain zip, stitch) on packed
  // records; the output and the attach table (dParent + V0) stay int32.
  const bool packed = (variant & kC2FPacked) != 0 && !naive && !lockstep;
  if ((variant & kC2FPacked) && !packed)
    check_c2f(cudaErrorInvalidValue, "kC2FPacked needs the sorted path without lockstep");
  uint64_t* dPacked = nullptr;
  if (packed)
    check_c2f(ws_malloc(kWsC2fPacked, &dPacked, size_t(V0) * sizeof(uint64_t)), "alloc packed");
  const int items = g_c2f_items;
  int nodes_count = 0;
  int32_t* dNodePixel = nullptr;
  const int level_threshold = naive ? 0 : c2f_tile_threshold(variant);
  const int tiles_x = (width + TILE_WIDTH - 1) / TILE_WIDTH, tiles_y = (height + TILE_HEIGHT - 1) / TILE_HEIGHT;
  uint8_t* dTileSmooth = nullptr;
  check_c2f(ws_malloc(kWsC2fTiles, &dTileSmooth, size_t(tiles_x) * tiles_y), "alloc tile flags");
  const TileInfo tiles{level_threshold > 0 ? dTileSmooth : nullptr, pitch, tiles_x};
  const size_t nslots = size_t(V0) * (connectivity == 8 ? 4 : 2);
  uint64_t *dKeys = nullptr, *dKeysOut = nullptr;
  int32_t *dLos = nullptr, *dLosOut = nullptr, *dId = nullptr, *dScratch = nullptr;
  unsigned* dCount = nullptr;
  void* dTemp = nullptr;
  size_t tempBytes = 0;
  if (!naive)
  {
    check_c2f(ws_malloc(kWsC2fKeys, &dKeys, nslots * sizeof(uint64_t)), "alloc keys");
    check_c2f(ws_malloc(kWsC2fKeysOut, &dKeysOut, nslots * sizeof(uint64_t)), "alloc keys");
    check_c2f(ws_malloc(kWsC2fLos, &dLos, nslots * sizeof(int32_t)), "alloc payload");
    check_c2f(ws_malloc(kWsC2fLosOut, &dLosOut, nslots * sizeof(int32_t)), "alloc payload");
    check_c2f(ws_malloc(kWsC2fScratch, &dScratch, std::max(nslots, size_t(V0)) * sizeof(int32_t)), "alloc scratch");
    check_c2f(ws_malloc(kWsC2fId, &dId, size_t(V0) * sizeof(int32_t)), "alloc node ids");
    check_c2f(ws_malloc(kWsC2fCount, &dCount, sizeof(unsigned)), "alloc counter");
    check_c2f(ws_malloc(kWsC2fNodes, &dNodePixel, size_t(V0) * sizeof(int32_t)), "alloc node list");
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, b1, dKeys, dKeysOut, dLos, dLosOut, int(nslots), 0, 64);
    cub::DeviceRadixSort::SortPairs(nullptr, b2, (uint32_t*)dKeys, (uint32_t*)dKeysOut, dLos, dLosOut, int(nslots),
                                    0, 32);
    cub::DeviceScan::InclusiveScan(nullptr, b3, dScratch, dLos, MaxOp{}, int(nslots));
    cub::DeviceScan::ExclusiveSum(nullptr, b4, dScratch, dId, V0);
    tempBytes = std::max(std::max(b1, b2), std::max(b3, b4));
    check_c2f(ws_malloc(kWsC2fTemp, &dTemp, tempBytes), "alloc sort temp");
  }

  cudaEvent_t ev[kC2FPhases + 1];
  for (auto& e : ev)
    cudaEventCreate(&e);

  const int count_tile_x = (width + TILE_WIDTH - 1) / TILE_WIDTH;
  const int count_tile_y = (height + TILE_HEIGHT - 1) / TILE_HEIGHT;
  const dim3 px_block(32, 8), px_grid((width + 31) / 32, (height + 7) / 8);

  // Timing starts before the input copy (the authors' timing includes most of theirs, overlapped).
  cudaEventRecord(ev[0]);
  check_c2f(cudaMemcpy2DAsync(dF, fPitchBytes, input_buffer, input_stride, width * sizeof(uint16_t), height,
                              cudaMemcpyHostToDevice),
            "copy in");
  cudaEventRecord(ev[1]);

  // 1. coarse tree: authors' 8-bit kernels (1D tiles + grid simplification, the fastest 8-bit variant on our images)
  c2f_make_coarse<<<px_grid, px_block>>>(dF, dC, width, height, pitch, shift);
  compute_maxtree_tile_optim_1d<TILE_WIDTH, TILE_HEIGHT>
    <<<dim3(count_tile_x, count_tile_y), dim3(TILE_WIDTH, 1)>>>(dC, dPc, width, height, pitch, 0, connectivity);
  if (count_tile_x > 1)
    merge_maxtree_h_optim<<<dim3((count_tile_x - 1 + 31) / 32, (height + 31) / 32), dim3(32, 32)>>>(
      dC, dPc, pitch, width, height, TILE_WIDTH, TILE_HEIGHT, connectivity);
  if (count_tile_y > 1)
    merge_maxtree_v_optim<<<dim3((width + 255) / 256, (count_tile_y - 1 + 3) / 4), dim3(256, 4)>>>(
      dC, dPc, pitch, width, height, TILE_HEIGHT, connectivity);
  flatten<<<dim3((width + 31) / 32, (height + 31) / 32), dim3(32, 32)>>>(dC, dPc, width, height, pitch, 0);
  cudaEventRecord(ev[2]);

  // 2. refinement inside tiles, then along tile borders (same-coarse-value edges only)
  c2f_tile<TILE_WIDTH, TILE_HEIGHT>
    <<<dim3(count_tile_x, count_tile_y), dim3(TILE_WIDTH, TILE_HEIGHT)>>>(dF, dParent, width, height, pitch, shift,
                                                                         connectivity, level_threshold, dTileSmooth,
                                                                         dPacked);
  cudaEventRecord(ev[3]);
  const dim3 mh_grid((count_tile_x - 1 + 31) / 32, (height + 31) / 32), mh_block(32, 32);
  const dim3 mv_grid((width + 255) / 256, (count_tile_y - 1 + 3) / 4), mv_block(256, 4);
  if (count_tile_x > 1 && packed)
    c2f_merge_h<ParentsPk><<<mh_grid, mh_block>>>(dF, ParentsPk{dPacked}, pitch, width, height, TILE_WIDTH, shift,
                                                  connectivity, tiles);
  else if (count_tile_x > 1)
    c2f_merge_h<ParentsI32><<<mh_grid, mh_block>>>(dF, ParentsI32{dParent}, pitch, width, height, TILE_WIDTH, shift,
                                                   connectivity, tiles);
  if (count_tile_y > 1 && packed)
    c2f_merge_v<ParentsPk><<<mv_grid, mv_block>>>(dF, ParentsPk{dPacked}, pitch, width, height, TILE_HEIGHT, shift,
                                                  connectivity, tiles);
  else if (count_tile_y > 1)
    c2f_merge_v<ParentsI32><<<mv_grid, mv_block>>>(dF, ParentsI32{dParent}, pitch, width, height, TILE_HEIGHT, shift,
                                                   connectivity, tiles);
  cudaEventRecord(ev[4]);

  // 3. cross edges: contracted child regions
  if (naive)
  {
    cudaEventRecord(ev[5]);
    c2f_cross<<<px_grid, px_block>>>(C2FValues{dF, V0}, dC, dPc, dParent, pitch, width, height, connectivity);
  }
  else
  {
    // dense node ids (also gives the node count, which decides the key width)
    c2f_mark_nodes<<<dim3((pitch + 31) / 32, (height + 7) / 8), px_block>>>(dC, dPc, dScratch, pitch, width, height);
    size_t bytes = tempBytes;
    cub::DeviceScan::ExclusiveSum(dTemp, bytes, dScratch, dId, V0);
    int last[2] = {0, 0};
    cudaMemcpy(&last[0], dId + V0 - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last[1], dScratch + V0 - 1, sizeof(int), cudaMemcpyDeviceToHost);
    const int nodes = last[0] + last[1];
    nodes_count = nodes;
    c2f_scatter_nodes<<<dim3((pitch + 31) / 32, (height + 7) / 8), px_block>>>(dScratch, dId, dNodePixel, pitch, height);
    int id_bits = 1;
    while ((int64_t(1) << id_bits) < nodes)
      ++id_bits;
    const int fine_bits = shift;
    const int end_bit = id_bits + fine_bits;
    g_c2f_last_key_bits = end_bit;
    if (end_bit <= 32)
      c2f_sorted_cross<uint32_t>(dF, dC, dPc, dId, dParent, dKeys, dKeysOut, dLos, dLosOut, dScratch, dCount, dTemp,
                                 tempBytes, V0, pitch, width, height, connectivity, fine_bits, end_bit, ev[5],
                                 tiles, square, items, lockstep, dPacked);
    else
      c2f_sorted_cross<uint64_t>(dF, dC, dPc, dId, dParent, dKeys, dKeysOut, dLos, dLosOut, dScratch, dCount, dTemp,
                                 tempBytes, V0, pitch, width, height, connectivity, fine_bits, end_bit, ev[5],
                                 tiles, square, items, lockstep, dPacked);
  }
  cudaEventRecord(ev[6]);

  // 4. stitch the refinements together and flatten (v4: stitch by zip, then flatten; naive: flatten, then assign)
  const dim3 fl_grid((width + 31) / 32, (height + 31) / 32), fl_block(32, 32);
  if (packed)
  {
    c2f_attach_nodes<ParentsPk><<<balanced_blocks(size_t(nodes_count), items), 256>>>(
      dF, dNodePixel, ParentsPk{dPacked}, dParent + V0, size_t(nodes_count), items);
    flatten_pk<<<fl_grid, fl_block>>>(dPacked, dParent, width, height, pitch);
  }
  else
  {
    if (!naive)
      c2f_attach_nodes<ParentsI32><<<balanced_blocks(size_t(nodes_count), items), 256>>>(
        dF, dNodePixel, ParentsI32{dParent}, dParent + V0, size_t(nodes_count), items);
    flatten<<<fl_grid, fl_block>>>(dF, dParent, width, height, pitch, 0);
  }
  if (naive)
    c2f_stitch<<<px_grid, px_block>>>(dF, dC, dPc, nullptr, dParent, V0, pitch, width, height);
  cudaEventRecord(ev[7]);
  check_c2f(cudaGetLastError(), "kernel launch");

  check_c2f(cudaMemcpy2D(parent, parent_stride, dParent, pitch * sizeof(int32_t), width * sizeof(int32_t), height,
                         cudaMemcpyDeviceToHost),
            "copy out");

  for (int i = 0; i < kC2FPhases; ++i)
    cudaEventElapsedTime(&g_c2f_phase_ms[i], ev[i], ev[i + 1]);
  g_c2f_last_smooth_share = 0; // outside the timed window
  if (level_threshold > 0)
  {
    std::vector<uint8_t> flags(size_t(tiles_x) * tiles_y);
    cudaMemcpy(flags.data(), dTileSmooth, flags.size(), cudaMemcpyDeviceToHost);
    size_t n = 0;
    for (uint8_t v : flags)
      n += v;
    g_c2f_last_smooth_share = float(n) / float(flags.size());
  }
  if (chrono)
  {
    float ms = 0;
    cudaEventElapsedTime(&ms, ev[0], ev[kC2FPhases]);
    chrono->SetIterationTime(ms / 1000.);
  }
  for (auto& e : ev)
    cudaEventDestroy(e);
  ws_free(dF);
  ws_free(dC);
  ws_free(dPc);
  ws_free(dParent);
  ws_free(dKeys);
  ws_free(dKeysOut);
  ws_free(dLos);
  ws_free(dLosOut);
  ws_free(dTemp);
  ws_free(dScratch);
  ws_free(dId);
  ws_free(dCount);
  ws_free(dTileSmooth);
  ws_free(dNodePixel);
  if (dPacked)
    ws_free(dPacked);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-image chooser: sampled distinct-level count on the GPU, then C2F or the authors' 16-bit BASE kernel.
// ---------------------------------------------------------------------------------------------------------------
int g_auto_last_levels = 0;
int g_auto_last_choice = 0;
float g_auto_last_choose_ms = 0;

namespace
{
  // Presence bitmap of the 65,536 levels over every row_step-th row, read straight from pinned host memory
  // (zero-copy: only the sampled rows cross PCIe). Shared-memory bitmap per block (8 KB), merged with atomicOr.
  __global__ void auto_level_bitmap(const uint16_t* img, int width, int height, int stride, int row_step,
                                    unsigned* bitmap)
  {
    __shared__ unsigned bm[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
      bm[i] = 0;
    __syncthreads();
    const long long rows = (height + row_step - 1) / row_step;
    const long long total = rows * width;
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total;
         t += (long long)gridDim.x * blockDim.x)
    {
      int y = int(t / width) * row_step, x = int(t % width);
      unsigned v = img[(long long)y * stride + x];
      atomicOr(&bm[v >> 5], 1u << (v & 31));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
      if (bm[i])
        atomicOr(&bitmap[i], bm[i]);
  }

  __global__ void auto_popcount(const unsigned* bitmap, int* count)
  {
    int sum = 0;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
      sum += __popc(bitmap[i]);
    atomicAdd(count, sum);
  }

  struct ForwardChrono : Chrono
  {
    double seconds = 0;
    void PauseTiming() override {}
    void ResumeTiming() override {}
    void SetIterationTime(double s) override { seconds = s; }
  };
} // namespace

void maxtree_auto(const uint16_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                  std::ptrdiff_t parent_stride, uint32_t variant, int shift, Chrono* chrono)
{
  unsigned* dBitmap;
  int* dCount;
  check_c2f(ws_malloc(kWsAutoBitmap, &dBitmap, 2048 * sizeof(unsigned) + sizeof(int)), "alloc level bitmap");
  dCount = (int*)(dBitmap + 2048);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);

  cudaEventRecord(e0);
  cudaMemsetAsync(dBitmap, 0, 2048 * sizeof(unsigned) + sizeof(int));
  auto_level_bitmap<<<120, 256>>>(input, width, height, int(input_stride / sizeof(uint16_t)), kAutoRowStep, dBitmap);
  auto_popcount<<<1, 256>>>(dBitmap, dCount);
  int levels = 0;
  check_c2f(cudaMemcpy(&levels, dCount, sizeof(int), cudaMemcpyDeviceToHost), "level count");
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  cudaEventElapsedTime(&g_auto_last_choose_ms, e0, e1);
  g_auto_last_levels = levels;
  g_auto_last_choice = levels > kAutoLevelThreshold ? 1 : 0;

  // C2F path: v5 with the square filter (exact, faster on every image measured)
  const uint32_t path_flags = (variant & ~(kC2FAuto | uint32_t(kC2FNaive))) | kC2FSquare; // kC2FPacked passes through
  ForwardChrono inner;
  if (g_auto_last_choice)
    maxtree_c2f(input, input_stride, width, height, parent, parent_stride, path_flags, shift, &inner);
  else
    // TILE32: the authors' algorithm with square 32x32 tiles and one border kernel (1.30x their best variant on
    // the 21 real images); for 8-connectivity maxtree_qt falls back to the authors' kernel.
    // kC2FPacked: TILE32 with packed 64-bit parent records (Design A, 1.24x over TILE32 on the same images).
    // The authors' own flags select their two tile optimizations, ported to 16-bit (Design A, idea T1):
    // MAXTREE_OPTIM_1D = column pre-pass (kQTColumns), GRID_CONNECTION_OPTIM_ON = in-tile edge filter (kQTFilter).
    maxtree_qt(input, input_stride, width, height, parent, parent_stride,
               (path_flags & MAXTREE_CONNECTIVITY_MASK) | c2f_qt_flag(0) | ((variant & kC2FPacked) ? kPacked : 0u) |
                 ((variant & MAXTREE_ALGORITH_MASK) == MAXTREE_OPTIM_1D ? kQTColumns : 0u) |
                 ((variant & GRID_CONNECTION_OPTIM_ON) ? kQTFilter : 0u),
               &inner); // lockstep: C2F path only (slower in TILE32)
  if (chrono)
    chrono->SetIterationTime(g_auto_last_choose_ms / 1000. + inner.seconds);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  ws_free(dBitmap);
}

// ---------------------------------------------------------------------------------------------------------------
// U5 (Omar): merge tiny neighbouring trees first. The authors' 16-bit algorithm with the edges processed in quadtree
// rounds: inside 32x32 tiles, edges inside 2x2 blocks, then 4x4, 8x8, 16x16, 32x32 (a barrier between rounds); then
// the tile borders in rounds 64x64, 128x128, ... (one launch per round). The union-find zips give the same tree in
// any order, so the result is exact; only the work changes. CPU proxy: 2-2.6x fewer pointer hops than the paper's
// schedule on all 7 real crops (research/merge-order.js). 4-connectivity; 8-connectivity uses the authors' kernel.
// ---------------------------------------------------------------------------------------------------------------
float g_qt_phase_ms[kQTPhases];
// kQTColumns: threads per tile column (1, 2, 4, 8 or 16). 4 and 8 are the fastest on the real images (tile kernel
// 1.7-6.7x faster than the 2D kernel with the filter); 8 is also safe on very small images.
int g_qt_col_threads = 8;
int g_qt_tile = 32; // kQTColumns: tile size, 32 or 64
int g_qt_jump = 4;  // kQTJump: jump distance D in node-steps (power of two)
int g_qt_jump_after = 4; // kQTJump: a find considers jumps only after this many plain steps
int g_qt_tile_passes = 1; // kQTColumns: 2 = dark-first passes inside the tile kernel (--qt-tile-passes)
// --qt-skel: -1 = inline skeleton (lane 0 of every border segment), L > 0 = separate kernel with L pyramid levels,
// 0 = off; kQTUnset = the variant decides (kQTSkel: -1, otherwise off)
int g_qt_skel = kQTUnset;
int g_qt_sub = 0;          // N10: starting points from sub-block minima: 1 = 16x16, 2 = + 8x8, 3 = + 4x4 (--qt-sub)
int g_qt_pipe = 0;         // kQTSkel + bands: merge the borders of each band while the next band's tiles are built
int g_qt_border_order = kQTUnset; // kQTJump: border segments in a spatial order (0 = plain kernel, 1 sweep, 2 tiles
                           // row-major, 3 tiles Z-order, 4 fine quadtree levels first, 5 coarse first, 6 random)
int g_qt_warp_groups = 1; // kQTJump: dark-first groups inside each warp of the border kernel (--qt-wgroups)
int g_qt_bands = 0;       // kQTColumns: copy the image in this many bands, tiles of a band start when it has
                          // arrived (copy and tile kernel overlap, two streams); --qt-bands. 0 = the variant
                          // decides (kQTOverlap: one band per 1.5 MPix, at most 8; otherwise 1)
int g_qt_dual = 0; // kQTJump: the two finds of a zip walk together (--qt-dual 1)
int g_qt_flat = 1;  // kQTColumns: skip flat tiles (A3); --qt-flat 0 turns it off for A/B
int g_qt_border_filter = 0; // kPacked: row-above filter on vertical tile borders (experiment)
int g_qt_sort_bits = 16; // kQTSorted: top bits of the edge level used as the sort key (1-16)
int g_qt_sort_order = 1; // kQTSorted: 1 = darkest edges first, -1 = brightest first
const char* g_qt_phase_names[kQTPhases] = {"copy in", "tile rounds", "border rounds", "flatten"};
int g_qt_mode = -1; // override of the variant's mode (--qt-mode); -1 = use the variant flags

namespace
{
  // quadtree level of the edge between coordinates i-1 and i: smallest k with (i-1) >> k == i >> k
  __device__ __forceinline__ int qt_level(int i) { return 32 - __clz((i - 1) ^ i); }

  // In-tile edge filter (the authors' rule in merge_columns_with_one_thread_optim, written for max-trees; 4-connectivity,
  // rows > 0): the horizontal edge (a, a - 1) is redundant when the edge above it is at least as strong,
  //   min(f[a - T], f[a - 1 - T]) >= min(f[a], f[a - 1]).
  // Then both vertical edges are at least as strong too, and the two pixels above are joined at that level (by their
  // own edge, or by induction through the rows above; row 0 is always kept). So the edge changes no threshold set.
  __device__ __forceinline__ bool qt_edge_redundant(const uint16_t* f, int a, int T)
  {
    return min(f[a - T], f[a - 1 - T]) >= min(f[a], f[a - 1]);
  }

  template <int T>
  __global__ void qt_tile(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width, int height,
                          int pitch, bool rounds, uint64_t* __restrict__ packed, bool filter)
  {
    __shared__ uint16_t sInput[T * T];
    __shared__ int32_t sParent[T * T];
    const int bx = blockIdx.x * T, by = blockIdx.y * T, tx = threadIdx.x, ty = threadIdx.y;
    const int w = min(width - bx, T), h = min(height - by, T);
    const int a = ty * T + tx, gidx = (by + ty) * pitch + (bx + tx);
    const bool inside = tx < w && ty < h;
    if (inside)
    {
      sInput[a] = input[gidx];
      sParent[a] = -1;
    }
    __syncthreads();
    const int lx = tx > 0 ? qt_level(tx) : 0, ly = ty > 0 ? qt_level(ty) : 0;
    for (int k = 1; (1 << (k - 1)) < T; ++k) // T = 32: rounds 2x2, 4x4, 8x8, 16x16, 32x32
    {
      if (inside)
      {
        if ((lx == k || (!rounds && lx > 0)) && !(filter && ty > 0 && qt_edge_redundant(sInput, a, T)))
          uf_zip_global(sInput, sParent, a, a - 1);
        if (ly == k || (!rounds && ly > 0))
          uf_zip_global(sInput, sParent, a, a - T);
      }
      __syncthreads();
      if (!rounds)
        break; // all edges in one pass, as the authors
    }
    if (inside) // flatten and commit, as in compute_maxtree_tile_HDR
    {
      int q = sParent[a];
      if (q != -1)
        q = uf_find_peak_root(sInput, sParent, q, sInput[q], nullptr);
      cooperative_groups::coalesced_threads().sync();
      sParent[a] = q;
      const int gq = q == -1 ? -1 : (by + q / T) * pitch + (bx + q % T);
      if (packed) // Design A: the parent's level travels with its index (level read here, not in the border walks)
        packed[gidx] = gq == -1 ? kPkRoot : pk_make(sInput[q], gq);
      else
        parent[gidx] = gq;
    }
  }

  // Design A (idea T1): the authors' 8-bit 1D column pre-pass (compute_maxtree_tile_optim_1d, maxtree1d.cu) for 16-bit
  // tiles. K threads per column (block = T x K threads); a thread owns T / K consecutive rows of its column:
  //   1. load its column segment;
  //   2. max-tree of the segment with a stack of open level roots: sequential, no atomics, no other thread involved;
  //   3. zip the segment to the one above it, and every pixel with its left neighbour (the shared-memory union-find
  //      of the 2D kernel);
  //   4. flatten and commit the segment.
  // K = 1 is the authors' scheme (one thread per column). K = T would be the 2D kernel (one thread per pixel).
  // The segment tree obeys the union-find's order (a parent is darker, or equally bright with a smaller index), so
  // the zips of step 3 continue from it and the result is the same tree.
  // filter: see qt_edge_redundant.
#if !PK_USE_CAS
  // A2 (Design A, paper Algorithm 6) inside the tile: the column kernel keeps packed 64-bit records in shared memory
  // (8 KB per 32x32 tile) and links with one atomicMin per edge, exactly as the authors' 8-bit tile kernel does with
  // its 32-bit info_t. The stack pass writes records (the parent's level is the target row's value), the segment and
  // horizontal zips are pk_zip on shared memory, the flatten climbs records to the level root and commits the global
  // record. The int32 + CAS version is kept under PK_USE_CAS for A/B.
  template <int T, int K>
  __global__ void qt_tile_1d(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width, int height,
                             int pitch, bool filter, uint64_t* __restrict__ packed, bool flat_skip,
                             int jump_d, int row0, int passes, int32_t* __restrict__ roots,
                             uint16_t* __restrict__ sub)
  {
    __shared__ uint16_t sInput[T * T];
    __shared__ uint64_t sP[T * T];
    // N10 (2026-11-12): darkest pixel of every 4x4 (entries 0-63), 8x8 (64-79) and 16x16 (80-83) block of the tile,
    // key = level << 16 | position in the tile. Only with 32x32 tiles and 8 threads per column (a column segment
    // is then one column of a 4x4 block). Written to `sub` (84 x uint16 per tile) for the border kernel.
    __shared__ uint32_t sSub[84];
    __shared__ uint8_t sStack[T * T]; // the stack of a segment uses the slots of its own pixels
    __shared__ int16_t sJ[T <= 32 ? T * T : 1]; // jump pointers (local index, -1 = none); 32x32 tiles only
    const int bx = blockIdx.x * T, by = (blockIdx.y + row0) * T, x = threadIdx.x;
    const int w = min(width - bx, T), h = min(height - by, T);
    const int y0 = threadIdx.y * (T / K), y1 = min(y0 + T / K, h);
    const bool active = x < w && y0 < h;
    // A3: a tile with one value everywhere is one node. Every thread compares its pixels with the tile's first pixel
    // while loading them (no extra pass), one block-wide vote decides, and a flat tile is committed directly: its
    // first pixel (the smallest index) is the root, every other pixel points to it. Other tiles pay one barrier.
    bool same = true;
    if (active)
    {
      const uint16_t v0 = input[by * pitch + bx];
      for (int y = y0; y < y1; ++y)
      {
        const uint16_t v = input[(by + y) * pitch + bx + x];
        sInput[y * T + x] = v;
        same &= v == v0;
      }
    }
    if (flat_skip && __syncthreads_and(same))
    {
      const int g0 = by * pitch + bx;
      if (roots && threadIdx.x == 0 && threadIdx.y == 0)
        roots[(blockIdx.y + row0) * gridDim.x + blockIdx.x] = g0;
      if (sub) // flat tile: any pixel of a block is its darkest one
      {
        const int tid = threadIdx.y * T + threadIdx.x;
        if (tid < 84)
        {
          const int sz = tid < 64 ? 4 : tid < 80 ? 8 : 16, e = tid < 64 ? tid : tid < 80 ? tid - 64 : tid - 80;
          const int g = 32 / sz, xs = (e % g) * sz, ys = (e / g) * sz;
          sub[size_t((blockIdx.y + row0) * gridDim.x + blockIdx.x) * 84 + tid] =
            (xs < w && ys < h) ? uint16_t(ys * 32 + xs) : uint16_t(0xFFFF);
        }
      }
      if (active)
        for (int y = y0; y < y1; ++y)
        {
          const int gidx = (by + y) * pitch + bx + x;
          const uint64_t w = gidx == g0 ? kPkRoot : pk_make(input[g0], g0) | (jump_d > 0 ? kPkNoJump : 0u);
          if (packed)
            packed[gidx] = w;
          else
            parent[gidx] = gidx == g0 ? -1 : g0;
        }
      return;
    }
    uint32_t segkey = 0xFFFFFFFFu; // darkest pixel of this thread's column segment (N10)
    if (active)
    {
      // rows on the stack are level roots of the open nodes, levels strictly increasing towards the top
      auto val = [&](int row) { return int(sInput[row * T + x]); };
      auto link = [&](int row, int to) { sP[row * T + x] = pk_make(val(to), to * T + x); };
      auto at = [&](int k) -> uint8_t& { return sStack[(y0 + k) * T + x]; };
      int n = 1;
      at(0) = uint8_t(y0);
      for (int y = y0 + 1; y < y1; ++y)
      {
        const int v = val(y);
        int top = at(n - 1);
        if (v > val(top)) // brighter: opens a node above the current one
          at(n++) = uint8_t(y);
        else if (v == val(top)) // same node; the earlier row is its level root
          link(y, top);
        else // darker: close every node brighter than v
        {
          int r = top;
          --n;
          while (n > 0 && val(at(n - 1)) > v)
          {
            top = at(n - 1);
            link(r, top);
            r = top;
            --n;
          }
          if (n > 0 && val(at(n - 1)) == v) // y joins an open node of its level
          {
            top = at(n - 1);
            link(y, top);
            link(r, top);
          }
          else // y is the level root of a new node below r
          {
            link(r, y);
            at(n++) = uint8_t(y);
          }
        }
      }
      int r = at(--n);
      while (n > 0)
      {
        const int top = at(--n);
        link(r, top);
        r = top;
      }
      sP[r * T + x] = kPkRoot;
      segkey = (uint32_t(val(r)) << 16) | uint32_t(r * T + x);
    }
    if (sub) // 4x4 blocks: four neighbouring lanes of a warp hold the four column segments of one block
    {
      uint32_t k4 = segkey;
      k4 = min(k4, __shfl_xor_sync(0xffffffffu, k4, 1));
      k4 = min(k4, __shfl_xor_sync(0xffffffffu, k4, 2));
      if ((x & 3) == 0)
        sSub[threadIdx.y * 8 + (x >> 2)] = k4;
    }
    __syncthreads();
    if (sub && threadIdx.y == 0 && x < 16) // 8x8 blocks from the 4x4 ones (read after the barrier above)
    {
      const int i = (x >> 2) * 16 + (x & 3) * 2;
      sSub[64 + x] = min(min(sSub[i], sSub[i + 1]), min(sSub[i + 8], sSub[i + 9]));
    }
    if (passes <= 1)
    {
      if (active)
      {
        if (y0 > 0) // join this segment to the one above
          pk_zip(sInput, sP, y0 * T + x, (y0 - 1) * T + x);
        if (x > 0)
          for (int y = y0; y < y1; ++y)
          {
            const int a = y * T + x;
            if (filter && y > 0 && qt_edge_redundant(sInput, a, T))
              continue;
            pk_zip(sInput, sP, a, a - 1);
          }
      }
      __syncthreads();
    }
    else
    {
      // 2026-11-10, dark-first passes (ideas M1 / S2 inside the tile): the same zips, but the edges darker than a
      // split level go first, then a barrier, then the rest. Dark edges join the lower parts of the chains first, so
      // the brighter zips stop at a common ancestor instead of walking to the tile root (CPU proxy
      // research/tiles/tile_census.cpp, order 5: 0.60-0.89x of the union-find steps on photos and CT).
      // Split level: the median of nine fixed pixels of the tile; every thread computes the same value.
      int m[9];
      for (int i = 0; i < 9; ++i)
      {
        const int sx = min((i % 3) * 11 + 5, w - 1), sy = min((i / 3) * 11 + 5, h - 1);
        m[i] = sInput[sy * T + sx];
      }
      for (int i = 0; i < 5; ++i) // partial selection sort: m[4] becomes the median
        for (int j = i + 1; j < 9; ++j)
        {
          const int lo = min(m[i], m[j]), hi = max(m[i], m[j]);
          m[i] = lo;
          m[j] = hi;
        }
      const int split = m[4];
      for (int pass = 0; pass < 2; ++pass)
      {
        if (active)
        {
          if (y0 > 0)
          {
            const int a = y0 * T + x;
            if ((min(sInput[a], sInput[a - T]) >= split) == (pass == 1))
              pk_zip(sInput, sP, a, a - T);
          }
          if (x > 0)
            for (int y = y0; y < y1; ++y)
            {
              const int a = y * T + x;
              if ((min(sInput[a], sInput[a - 1]) >= split) != (pass == 1))
                continue;
              if (filter && y > 0 && qt_edge_redundant(sInput, a, T))
                continue;
              pk_zip(sInput, sP, a, a - 1);
            }
        }
        __syncthreads();
      }
    }
    if (T <= 32 && jump_d > 0) // S5: flatten, then jump pointers by pointer doubling in shared memory, then commit
    {
      constexpr int S = T / K;
      if (sub && threadIdx.y == 0 && x < 4) // 16x16 blocks from the 8x8 ones (written before the zips)
      {
        const int i = 64 + (x >> 1) * 8 + (x & 1) * 2;
        sSub[80 + x] = min(min(sSub[i], sSub[i + 1]), min(sSub[i + 4], sSub[i + 5]));
      }
      int par[S];
      if (active)
        for (int y = y0; y < y1; ++y)
        {
          const int a = y * T + x;
          const uint64_t wa = sP[a];
          int q = pk_index(wa);
          if (q != -1)
          {
            const int level = pk_level(wa);
            int l = level;
            q = pk_find(sP, q, level, l, nullptr);
          }
          par[y - y0] = q;
          sJ[a] = int16_t(q);
        }
      __syncthreads();
      for (int k = 1; k < jump_d; k *= 2) // jump = parent, then jump of jump: D node-steps (saturates at the root)
      {
        int nj[S];
        if (active)
          for (int y = y0; y < y1; ++y)
          {
            const int t = sJ[y * T + x];
            nj[y - y0] = (t >= 0 && sJ[t] >= 0) ? sJ[t] : t;
          }
        __syncthreads();
        if (active)
          for (int y = y0; y < y1; ++y)
            sJ[y * T + x] = int16_t(nj[y - y0]);
        __syncthreads();
      }
      if (active)
        for (int y = y0; y < y1; ++y)
        {
          const int a = y * T + x, gidx = (by + y) * pitch + bx + x;
          const int q = par[y - y0], t = sJ[a];
          const auto glob = [&](int i) { return (by + i / T) * pitch + (bx + i % T); };
          // jump bits only for nodes of the tile tree (level roots); every other pixel gets 'no jump'
          const bool node = q == -1 || sInput[q] != sInput[a];
          const uint32_t jb = (node && t >= 0) ? (uint32_t(t) << 6) | pkj_code(int(sInput[a]) - int(sInput[t]))
                                               : kPkNoJump;
          packed[gidx] = q == -1 ? kPkRoot : pk_make(sInput[q], glob(q)) | jb;
          if (q == -1 && roots)
            roots[(blockIdx.y + row0) * gridDim.x + blockIdx.x] = gidx;
        }
      if (sub)
      {
        const int tid = threadIdx.y * T + x;
        if (tid < 84)
        {
          const uint32_t key = sSub[tid];
          sub[size_t((blockIdx.y + row0) * gridDim.x + blockIdx.x) * 84 + tid] =
            key == 0xFFFFFFFFu ? uint16_t(0xFFFF) : uint16_t(key & 0x3FFu);
        }
      }
      return;
    }
    if (active)
      for (int y = y0; y < y1; ++y)
      {
        const int a = y * T + x, gidx = (by + y) * pitch + bx + x;
        const uint64_t wa = sP[a];
        int q = pk_index(wa), level = 0;
        if (q != -1)
        {
          level = pk_level(wa); // level of q = the parent level stored in a's record
          int l = level;
          q = pk_find(sP, q, level, l, nullptr); // level root of q
          sP[a] = pk_make(level, q);             // benign race, as in the authors' flatten
        }
        const int gq = q == -1 ? -1 : (by + q / T) * pitch + (bx + q % T);
        if (packed)
          packed[gidx] = gq == -1 ? kPkRoot : pk_make(level, gq);
        else
          parent[gidx] = gq;
      }
  }
#else
  template <int T, int K>
  __global__ void qt_tile_1d(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width, int height,
                             int pitch, bool filter, uint64_t* __restrict__ packed, bool flat_skip,
                             int jump_d, int row0, int /*passes*/, int32_t* /*roots*/, uint16_t* /*sub*/)
  {
    __shared__ uint16_t sInput[T * T];
    __shared__ int32_t sParent[T * T];
    __shared__ uint8_t sStack[T * T]; // the stack of a segment uses the slots of its own pixels
    const int bx = blockIdx.x * T, by = (blockIdx.y + row0) * T, x = threadIdx.x;
    const int w = min(width - bx, T), h = min(height - by, T);
    const int y0 = threadIdx.y * (T / K), y1 = min(y0 + T / K, h);
    const bool active = x < w && y0 < h;
    if (active)
    {
      for (int y = y0; y < y1; ++y)
        sInput[y * T + x] = input[(by + y) * pitch + bx + x];
      // rows on the stack are level roots of the open nodes, levels strictly increasing towards the top
      auto val = [&](int row) { return int(sInput[row * T + x]); };
      auto link = [&](int row, int to) { sParent[row * T + x] = to * T + x; };
      auto at = [&](int k) -> uint8_t& { return sStack[(y0 + k) * T + x]; };
      int n = 1;
      at(0) = uint8_t(y0);
      for (int y = y0 + 1; y < y1; ++y)
      {
        const int v = val(y);
        int top = at(n - 1);
        if (v > val(top)) // brighter: opens a node above the current one
          at(n++) = uint8_t(y);
        else if (v == val(top)) // same node; the earlier row is its level root
          link(y, top);
        else // darker: close every node brighter than v
        {
          int r = top;
          --n;
          while (n > 0 && val(at(n - 1)) > v)
          {
            top = at(n - 1);
            link(r, top);
            r = top;
            --n;
          }
          if (n > 0 && val(at(n - 1)) == v) // y joins an open node of its level
          {
            top = at(n - 1);
            link(y, top);
            link(r, top);
          }
          else // y is the level root of a new node below r
          {
            link(r, y);
            at(n++) = uint8_t(y);
          }
        }
      }
      int r = at(--n);
      while (n > 0)
      {
        const int top = at(--n);
        link(r, top);
        r = top;
      }
      sParent[r * T + x] = -1;
    }
    __syncthreads();
    if (active)
    {
      if (y0 > 0) // join this segment to the one above
        uf_zip_global(sInput, sParent, y0 * T + x, (y0 - 1) * T + x);
      if (x > 0)
        for (int y = y0; y < y1; ++y)
        {
          const int a = y * T + x;
          if (filter && y > 0 && qt_edge_redundant(sInput, a, T))
            continue;
          uf_zip_global(sInput, sParent, a, a - 1);
        }
    }
    __syncthreads();
    if (active)
      for (int y = y0; y < y1; ++y)
      {
        const int a = y * T + x, gidx = (by + y) * pitch + bx + x;
        int q = sParent[a];
        if (q != -1)
          q = uf_find_peak_root(sInput, sParent, q, sInput[q], nullptr);
        sParent[a] = q; // benign race, as in the authors' flatten: q is the level root of the old parent's node
        const int gq = q == -1 ? -1 : (by + q / T) * pitch + (bx + q % T);
        if (packed)
          packed[gidx] = gq == -1 ? kPkRoot : pk_make(sInput[q], gq);
        else
          parent[gidx] = gq;
      }
  }

#endif

  // All tile-border edges at once (columns and rows that are multiples of T), as the authors' merge kernels.
  __global__ void qt_border_all(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width,
                                int height, int pitch, int T, int ncols, int nrows)
  {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long nv = (long long)ncols * height;
    if (t < nv)
    {
      int j = int(t / height), y = int(t % height);
      int b = y * pitch + (j + 1) * T;
      uf_zip_global(input, parent, b - 1, b);
      return;
    }
    t -= nv;
    if (t < (long long)nrows * width)
    {
      int j = int(t / width), x = int(t % width);
      int b = (j + 1) * T * pitch + x;
      uf_zip_global(input, parent, b - pitch, b);
    }
  }

  // qt_border_all on packed records (Design A): same edges, same order of work, pk_zip instead of uf_zip_global.
  // filter: the row-above rule of qt_edge_redundant for the edges that cross a vertical tile border. It holds for
  // every horizontal edge of the image, because no vertical edge is ever dropped (inside tiles they are built by
  // the tile kernel, on horizontal tile borders by the second half of this kernel): the induction runs over the
  // rows of the image. This is the authors' grid simplification for one direction.
  __global__ void qt_border_all_pk(const uint16_t* __restrict__ input, uint64_t* __restrict__ P, int width, int height,
                                   int pitch, int T, int ncols, int nrows, bool filter)
  {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long nv = (long long)ncols * height;
    if (t < nv)
    {
      int j = int(t / height), y = int(t % height);
      int b = y * pitch + (j + 1) * T;
      if (filter && y > 0 && qt_edge_redundant(input, b, pitch))
        return;
      pk_zip<PK_JUMP_STATS>(input, P, b - 1, b);
      return;
    }
    t -= nv;
    if (t < (long long)nrows * width)
    {
      int j = int(t / width), x = int(t % width);
      int b = (j + 1) * T * pitch + x;
      pk_zip<PK_JUMP_STATS>(input, P, b - pitch, b);
    }
  }

  // Border edge t in the order of qt_border_all: (a, b) = (left, right) on a vertical tile border, (upper, lower) on a
  // horizontal one.
  __device__ __forceinline__ bool qt_border_edge(long long t, int width, int height, int pitch, int T, int ncols,
                                                 int nrows, int& a, int& b)
  {
    const long long nv = (long long)ncols * height;
    if (t < nv)
    {
      int j = int(t / height), y = int(t % height);
      b = y * pitch + (j + 1) * T;
      a = b - 1;
      return true;
    }
    t -= nv;
    if (t < (long long)nrows * width)
    {
      int j = int(t / width), x = int(t % width);
      b = (j + 1) * T * pitch + x;
      a = b - pitch;
      return true;
    }
    return false;
  }

  // Sorted border order (ideas L1c, M1, Omar's U6b). Nsight: the border kernel runs 3.8 of 32 lanes with a mean of
  // 140 loads per thread, so a warp waits for a walk about 8x longer than its mean. Here the border edges are sorted
  // by their level (the darker pixel of the edge) and thread i takes the i-th edge of that order:
  //   - a warp gets 32 edges of similar level instead of 32 neighbouring pixels;
  //   - blocks start roughly in index order, so darker edges tend to be merged first and a later, brighter edge can
  //     stop where its two chains already meet (CPU proxy, research/edge-reduction.js: darkest first = 6-9x fewer
  //     hops). No rounds and no barriers: one launch, as before.
  // Exact: the same edges, another order.
  __global__ void qt_border_keys(const uint16_t* __restrict__ f, uint16_t* __restrict__ keys,
                                 uint32_t* __restrict__ ids, long long n, int width, int height, int pitch, int T,
                                 int ncols, int nrows, bool descending)
  {
    const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int a, b;
    if (t >= n || !qt_border_edge(t, width, height, pitch, T, ncols, nrows, a, b))
      return;
    const uint16_t w = min(f[a], f[b]);
    keys[t] = descending ? uint16_t(65535 - w) : w;
    ids[t] = uint32_t(t);
  }

  __global__ void qt_border_sorted_pk(const uint16_t* __restrict__ input, uint64_t* __restrict__ P,
                                      const uint32_t* __restrict__ ids, long long n, int width, int height, int pitch,
                                      int T, int ncols, int nrows)
  {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int a, b;
    if (i < n && qt_border_edge(ids[i], width, height, pitch, T, ncols, nrows, a, b))
      pk_zip<PK_JUMP_STATS>(input, P, a, b);
  }

  // TILE32 borders through the lockstep engine (same edges as qt_border_all)
  __global__ void qt_border_all_ls(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width,
                                   int height, int pitch, int T, int ncols, int nrows, int jobs_per_lane)
  {
    const long long nv = (long long)ncols * height, n = nv + (long long)nrows * width;
    long long begin, end;
    lockstep_range(n, jobs_per_lane, begin, end);
    lockstep_zips(input, parent, begin, end, [&](long long t, int& a, int& b) {
      if (t < nv)
      {
        int j = int(t / height), y = int(t % height);
        b = y * pitch + (j + 1) * T;
        a = b - 1;
      }
      else
      {
        t -= nv;
        int j = int(t / width), x = int(t % width);
        b = (j + 1) * T * pitch + x;
        a = b - pitch;
      }
      return true;
    });
  }

  // Round k on tile borders: vertical-border edges (x-1, x) at columns x = 2^(k-1) + j 2^k in every row, and
  // horizontal-border edges (y-1, y) at rows y = 2^(k-1) + j 2^k in every column.
  __global__ void qt_border_round(const uint16_t* __restrict__ input, int32_t* __restrict__ parent, int width,
                                  int height, int pitch, int k, int ncols, int nrows)
  {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int step = 1 << k, off = 1 << (k - 1);
    const long long nv = (long long)ncols * height;
    if (t < nv)
    {
      int j = int(t / height), y = int(t % height);
      int b = y * pitch + off + j * step;
      uf_zip_global(input, parent, b - 1, b);
      return;
    }
    t -= nv;
    if (t < (long long)nrows * width)
    {
      int j = int(t / width), x = int(t % width);
      int b = (off + j * step) * pitch + x;
      uf_zip_global(input, parent, b - pitch, b);
    }
  }
  // Launch of the column kernel for one tile size and number of threads per column.
  int32_t* s_qt_roots = nullptr; // tile root table of the current call (skeleton), or null
  uint16_t* s_qt_sub = nullptr;  // sub-block minima of the current call (N10), or null
  template <int TT>
  bool launch_tile_1d(int k, dim3 grid, const uint16_t* dF, int32_t* dParent, int width, int height, int pitch,
                      bool filter, uint64_t* dPacked, int jump_d, int row0 = 0, cudaStream_t stream = 0)
  {
    switch (k)
    {
    case 1: qt_tile_1d<TT, 1><<<grid, dim3(TT, 1), 0, stream>>>(dF, dParent, width, height, pitch, filter, dPacked, g_qt_flat != 0, jump_d, row0, g_qt_tile_passes, s_qt_roots, s_qt_sub); return true;
    case 2: qt_tile_1d<TT, 2><<<grid, dim3(TT, 2), 0, stream>>>(dF, dParent, width, height, pitch, filter, dPacked, g_qt_flat != 0, jump_d, row0, g_qt_tile_passes, s_qt_roots, s_qt_sub); return true;
    case 4: qt_tile_1d<TT, 4><<<grid, dim3(TT, 4), 0, stream>>>(dF, dParent, width, height, pitch, filter, dPacked, g_qt_flat != 0, jump_d, row0, g_qt_tile_passes, s_qt_roots, s_qt_sub); return true;
    case 8: qt_tile_1d<TT, 8><<<grid, dim3(TT, 8), 0, stream>>>(dF, dParent, width, height, pitch, filter, dPacked, g_qt_flat != 0, jump_d, row0, g_qt_tile_passes, s_qt_roots, s_qt_sub); return true;
    case 16: qt_tile_1d<TT, 16><<<grid, dim3(TT, 16), 0, stream>>>(dF, dParent, width, height, pitch, filter, dPacked, g_qt_flat != 0, jump_d, row0, g_qt_tile_passes, s_qt_roots, s_qt_sub); return true;
    }
    return false;
  }
} // namespace

void maxtree_qt(const uint16_t* input_buffer, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                std::ptrdiff_t parent_stride, uint32_t variant, Chrono* chrono)
{
  const int connectivity = variant & MAXTREE_CONNECTIVITY_MASK;
  if (connectivity != 4)
  {
    maxtree_cu(input_buffer, input_stride, width, height, parent, parent_stride, connectivity | MAXTREE_BASE, chrono);
    return;
  }
  const int mode = g_qt_mode >= 0 ? g_qt_mode : c2f_qt_mode(variant);
  // 2026-11-10: skeleton, border order and copy overlap come from the variant unless set on the command line
  const int skel = g_qt_skel != kQTUnset ? g_qt_skel : ((variant & kQTSkel) ? -1 : 0);
  const int border_order = g_qt_border_order != kQTUnset ? g_qt_border_order : ((variant & kQTSkel) ? 2 : 0);
  const int bands_wanted =
    g_qt_bands > 0 ? g_qt_bands
                   : (variant & kQTOverlap) ? std::max(1, std::min(8, int(double(width) * height / 1.5e6))) : 1;
  // Tile size: 32, or 64 with the column kernel (the 2D kernel needs T * T <= 1,024 threads per block). 64x64
  // tiles merge twice as many edges in shared memory and leave half the border edges (idea U6a, Omar).
  // 2026-11-10: 16x16 tiles as well (--qt-tile 16): shallower tile trees, twice the border edges.
  const int T = ((variant & kQTColumns) && mode == 0 && (g_qt_tile == 64 || g_qt_tile == 16)) ? g_qt_tile : 32;
  uint16_t* dF;
  size_t fPitchBytes;
  check_c2f(ws_malloc_pitch(kWsQtF, &dF, &fPitchBytes, width * sizeof(uint16_t), height), "qt alloc input");
  const int pitch = int(fPitchBytes / sizeof(uint16_t));
  int32_t* dParent;
  check_c2f(ws_malloc(kWsQtParent, &dParent, size_t(pitch) * height * sizeof(int32_t)), "qt alloc parent");
  // Design A: packed records only for the border-all path (no border rounds, no lockstep); the output is still int32
  const bool packed = (variant & kPacked) != 0 && !(mode & 2) && !(variant & kLockstep);
  if ((variant & kPacked) && !packed)
    check_c2f(cudaErrorInvalidValue, "kPacked needs border-all without lockstep or border rounds");
  // S5: jump pointers (16-byte records), with the column kernel and the plain border-all kernel only
#if PK_USE_CAS
  const int jump_d = 0;
#else
  const int jump_d = (variant & kQTJump) && packed && (variant & kQTColumns) && !(variant & kQTSorted) && T == 32 &&
                         !g_qt_border_filter
                       ? g_qt_jump
                       : 0;
#endif
  if ((variant & kQTJump) && jump_d <= 0)
    check_c2f(cudaErrorInvalidValue, "kQTJump needs kPacked + kQTColumns, no sorted order or border filter, D > 0");
  uint64_t* dPacked = nullptr;
  if (packed)
    check_c2f(ws_malloc(kWsQtPacked, &dPacked, size_t(pitch) * height * sizeof(uint64_t)), "qt alloc packed");
  // Sorted border order: keys, ids and sort storage, allocated outside the timed window like every other buffer
  const bool sorted = (variant & kQTSorted) != 0 && packed;
  if ((variant & kQTSorted) && !sorted)
    check_c2f(cudaErrorInvalidValue, "kQTSorted needs kPacked");
  const long long border_edges = (long long)((width - 1) / T) * height + (long long)((height - 1) / T) * width;
  uint16_t *dSortKeys = nullptr, *dSortKeysOut = nullptr;
  uint32_t *dSortIds = nullptr, *dSortIdsOut = nullptr;
  void* dSortTemp = nullptr;
  size_t sortBytes = 0;
  const int sort_begin_bit = 16 - std::min(16, std::max(1, g_qt_sort_bits));
  if (sorted && border_edges > 0)
  {
    check_c2f(ws_malloc(kWsQtSortKeys, &dSortKeys, border_edges * sizeof(uint16_t)), "qt alloc sort keys");
    check_c2f(ws_malloc(kWsQtSortKeysOut, &dSortKeysOut, border_edges * sizeof(uint16_t)), "qt alloc sort keys");
    check_c2f(ws_malloc(kWsQtSortIds, &dSortIds, border_edges * sizeof(uint32_t)), "qt alloc sort ids");
    check_c2f(ws_malloc(kWsQtSortIdsOut, &dSortIdsOut, border_edges * sizeof(uint32_t)), "qt alloc sort ids");
    cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, dSortKeys, dSortKeysOut, dSortIds, dSortIdsOut,
                                    int(border_edges), sort_begin_bit, 16);
    check_c2f(ws_malloc(kWsQtSortTemp, &dSortTemp, sortBytes), "qt alloc sort temp");
  }
  // 2026-11-10: tile root table for the skeleton (--qt-skel L: pyramid levels, 0 = off)
  int32_t* dRoots = nullptr;
  const int skel_tx = (width + T - 1) / T, skel_ty = (height + T - 1) / T;
  if (skel != 0 && jump_d > 0 && skel_tx * skel_ty > 1)
    check_c2f(cudaMalloc(&dRoots, size_t(skel_tx) * skel_ty * sizeof(int32_t)), "qt alloc roots");
  s_qt_roots = dRoots;
  // N10: table of sub-block minima (84 x uint16 per tile); with the inline skeleton, 32x32 tiles, 8 threads / column
  uint16_t* dSub = nullptr;
  const int sub_pairs = g_qt_sub <= 0 ? 0 : g_qt_sub == 1 ? 2 : g_qt_sub == 2 ? 6 : 14;
  if (sub_pairs > 0 && dRoots && skel < 0 && T == 32 && g_qt_col_threads == 8)
    check_c2f(cudaMalloc(&dSub, size_t(skel_tx) * skel_ty * 84 * sizeof(uint16_t)), "qt alloc sub-block minima");
  s_qt_sub = dSub;
  // 2026-11-10: border segment list for --qt-border-order (a plan that depends only on the image size, like the
  // buffers: built and uploaded outside the timed window)
  // The list is kept between calls with the same image size and order (a plan, as for an FFT).
  static uint64_t* sSegs = nullptr;
  static int sSegCount = 0;
  static long long sSegKey[5] = {-1, -1, -1, -1, -1};
  const long long seg_key[5] = {width, height, pitch, T, border_order};
  const bool seg_cached = sSegs && std::equal(seg_key, seg_key + 5, sSegKey);
  uint64_t* dSegs = nullptr;
  int nsegs = 0;
  if (border_order > 0 && packed && seg_cached)
  {
    dSegs = sSegs;
    nsegs = sSegCount;
  }
  else if (border_order > 0 && packed)
  {
    const int ntx = (width + T - 1) / T, nty = (height + T - 1) / T;
    struct Seg
    {
      uint64_t word;
      uint64_t key;
    };
    std::vector<Seg> list;
    auto morton = [](uint32_t x, uint32_t y) {
      uint64_t m = 0;
      for (int bit = 0; bit < 16; ++bit)
        m |= (uint64_t((x >> bit) & 1u) << (2 * bit)) | (uint64_t((y >> bit) & 1u) << (2 * bit + 1));
      return m;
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
    uint64_t lcg = 88172645463325252ull;
    for (int i = 0; i < nty; ++i)
      for (int j = 0; j < ntx; ++j)
        for (int vertical = 1; vertical >= 0; --vertical)
        {
          if (vertical ? j + 1 >= ntx : i + 1 >= nty)
            continue;
          const int len = vertical ? std::min(T, height - i * T) : std::min(T, width - j * T);
          const uint32_t b0 = vertical ? uint32_t(i * T * pitch + (j + 1) * T) : uint32_t((i + 1) * T * pitch + j * T);
          const uint64_t word = uint64_t(b0) | (uint64_t(len) << 32) | (uint64_t(vertical) << 40);
          uint64_t key = 0;
          const uint64_t pos = (uint64_t(i) * ntx + j) * 2 + (vertical ? 0 : 1);
          switch (border_order)
          {
          case 1: key = vertical ? uint64_t(j) * nty + i : (1ull << 40) + uint64_t(i) * ntx + j; break; // sweep
          case 2: key = pos; break;                                             // tile by tile, row-major
          case 3: key = morton(j, i) * 2 + (vertical ? 0 : 1); break;           // tile by tile, Z-order
          case 4: key = (uint64_t(tz(vertical ? j + 1 : i + 1)) << 48) + morton(j, i) * 2 + (vertical ? 0 : 1); break; // fine quadtree levels first
          case 5: key = (uint64_t(63 - tz(vertical ? j + 1 : i + 1)) << 48) + morton(j, i) * 2 + (vertical ? 0 : 1); break; // coarse levels first
          // 7: row strips: the vertical borders of tile row i (the row becomes a strip), then the borders between
          // row i - 1 and row i (the strip joins the region above with a full row of edges)
          case 7: key = vertical ? (uint64_t(i) << 32) + uint64_t(j) : (uint64_t(i + 1) << 32) + (1ull << 31) + uint64_t(j); break;
          default:
            lcg ^= lcg << 13;
            lcg ^= lcg >> 7;
            lcg ^= lcg << 17;
            key = lcg; // 6: random
          }
          list.push_back(Seg{word, key});
        }
    std::stable_sort(list.begin(), list.end(), [](const Seg& a, const Seg& b) { return a.key < b.key; });
    nsegs = int(list.size());
    if (nsegs > 0)
    {
      std::vector<uint64_t> words(nsegs);
      for (int i = 0; i < nsegs; ++i)
        words[i] = list[i].word;
      cudaFree(sSegs);
      check_c2f(cudaMalloc(&dSegs, nsegs * sizeof(uint64_t)), "qt alloc segments");
      check_c2f(cudaMemcpy(dSegs, words.data(), nsegs * sizeof(uint64_t), cudaMemcpyHostToDevice), "qt segments");
      sSegs = dSegs;
      sSegCount = nsegs;
      std::copy(seg_key, seg_key + 5, sSegKey);
    }
  }
  // Design A (idea T1): 1D column pre-pass and in-tile edge filter; not combined with tile rounds
  const bool columns = (variant & kQTColumns) != 0 && !(mode & 1);
  const bool filter = (variant & kQTFilter) != 0 && !(mode & 1);
  if ((variant & (kQTColumns | kQTFilter)) && (mode & 1))
    check_c2f(cudaErrorInvalidValue, "kQTColumns / kQTFilter cannot be combined with tile rounds");
  cudaEvent_t ev[kQTPhases + 1];
  for (auto& e : ev)
    cudaEventCreate(&e);

  const dim3 tile_grid((width + T - 1) / T, (height + T - 1) / T);
  // 2026-11-10, copy / tile overlap: the tiles are independent, so the tile kernel of a band of tile rows can start as
  // soon as that band of the image is on the device, while the next band is still being copied. Two non-blocking
  // streams: one carries the copies, the other waits for each band and launches its tiles. The border kernel (default
  // stream) waits for the last band. Phase times: "copy in" = the first band only, "tile" = everything up to the last
  // tile kernel (it contains the rest of the copy).
  const int bands = (columns && bands_wanted > 1) ? std::min<int>(bands_wanted, int(tile_grid.y)) : 1;
  bool pipe = false; // borders already merged band by band (pipelined merge)
  if (bands > 1)
  {
    static cudaStream_t sCopy = nullptr, sKern = nullptr, sBorder = nullptr;
    static std::vector<cudaEvent_t> arrived, built;
    if (!sCopy)
    {
      check_c2f(cudaStreamCreateWithFlags(&sCopy, cudaStreamNonBlocking), "qt stream");
      check_c2f(cudaStreamCreateWithFlags(&sKern, cudaStreamNonBlocking), "qt stream");
      check_c2f(cudaStreamCreateWithFlags(&sBorder, cudaStreamNonBlocking), "qt stream");
    }
    while (int(arrived.size()) < bands)
    {
      cudaEvent_t e;
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
      arrived.push_back(e);
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
      built.push_back(e);
    }
    // 2026-11-11, pipelined border merge (Omar): with the tile-by-tile segment list (order 2) the borders of tile
    // rows [b0, b1) are one contiguous range of the list. After the tiles of a band exist, every border whose two
    // tiles exist is merged on a third stream, while the second stream builds the tiles of the next band. The
    // border walks only reach tiles that are already merged, the tile kernel only writes its own band: no overlap
    // of data. A tile row has 2 * ntx - 1 segments (the last row ntx - 1).
    pipe = g_qt_pipe > 0 && dSegs && border_order == 2 && jump_d > 0;
    int merged_rows = 0;
    cudaEventRecord(ev[0], sCopy);
    for (int i = 0; i < bands; ++i)
    {
      const int r0 = int((long long)tile_grid.y * i / bands), r1 = int((long long)tile_grid.y * (i + 1) / bands);
      const int y0 = r0 * T, y1 = std::min(height, r1 * T);
      check_c2f(cudaMemcpy2DAsync((char*)dF + size_t(y0) * fPitchBytes, fPitchBytes,
                                  (const char*)input_buffer + std::ptrdiff_t(y0) * input_stride, input_stride,
                                  width * sizeof(uint16_t), y1 - y0, cudaMemcpyHostToDevice, sCopy),
                "qt copy in (band)");
      cudaEventRecord(arrived[i], sCopy);
      if (i == 0)
        cudaEventRecord(ev[1], sCopy);
      cudaStreamWaitEvent(sKern, arrived[i], 0);
      const int k = g_qt_col_threads;
      const dim3 band_grid(tile_grid.x, r1 - r0);
      if (!(T == 64 ? launch_tile_1d<64>(k, band_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d, r0, sKern)
            : T == 16 ? launch_tile_1d<16>(k, band_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d, r0, sKern)
                    : launch_tile_1d<32>(k, band_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d, r0, sKern)))
        check_c2f(cudaErrorInvalidValue, "kQTColumns: threads per column must be 1, 2, 4, 8 or 16");
      if (pipe)
      {
        cudaEventRecord(built[i], sKern);
        const int b1 = i + 1 == bands ? int(tile_grid.y) : r1 - 1; // rows whose lower neighbours exist too
        if (b1 > merged_rows)
        {
          const int per_row = 2 * int(tile_grid.x) - 1;
          const int s0 = merged_rows * per_row, s1 = std::min(nsegs, b1 * per_row);
          // --qt-pipe 1: every band on the same stream (one band merge after the other);
          // --qt-pipe 2: one stream per band, so the long last zips of a band overlap with the next band
          static std::vector<cudaStream_t> sBand;
          while (int(sBand.size()) <= i)
          {
            cudaStream_t st;
            check_c2f(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "qt stream");
            sBand.push_back(st);
          }
          const cudaStream_t sb = g_qt_pipe >= 2 ? sBand[i] : sBorder;
          cudaStreamWaitEvent(sb, built[i], 0);
          if (s1 > s0)
            qt_border_segs_pkj<<<unsigned(((s1 - s0) * 32ll + 255) / 256), 256, 0, sb>>>(
              dF, dPacked, dSegs, s1, pitch, g_qt_jump_after, skel < 0 ? dRoots : nullptr, T, skel_tx, s0, dSub,
              sub_pairs);
          if (g_qt_pipe >= 2) // the default stream has to wait for every band stream
          {
            cudaEventRecord(built[i], sb);
            cudaStreamWaitEvent(0, built[i], 0);
          }
          merged_rows = b1;
        }
      }
    }
    cudaEventRecord(ev[2], sKern);
    cudaStreamWaitEvent(0, ev[2], 0); // the default stream (borders, flatten) continues after the last tile
    if (pipe)
    {
      static cudaEvent_t merged = nullptr;
      if (!merged)
        cudaEventCreateWithFlags(&merged, cudaEventDisableTiming);
      cudaEventRecord(merged, sBorder); // all border launches done
      cudaStreamWaitEvent(0, merged, 0);
    }
  }
  else
  {
  cudaEventRecord(ev[0]);
  check_c2f(cudaMemcpy2DAsync(dF, fPitchBytes, input_buffer, input_stride, width * sizeof(uint16_t), height,
                              cudaMemcpyHostToDevice),
            "qt copy in");
  cudaEventRecord(ev[1]);
  if (columns)
  {
    const int k = g_qt_col_threads;
    if (!(T == 64 ? launch_tile_1d<64>(k, tile_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d)
          : T == 16 ? launch_tile_1d<16>(k, tile_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d)
                  : launch_tile_1d<32>(k, tile_grid, dF, dParent, width, height, pitch, filter, dPacked, jump_d)))
      check_c2f(cudaErrorInvalidValue, "kQTColumns: threads per column must be 1, 2, 4, 8 or 16");
  }
  else
    qt_tile<32><<<tile_grid, dim3(32, 32)>>>(dF, dParent, width, height, pitch, (mode & 1) != 0, dPacked,
                                             filter);
  cudaEventRecord(ev[2]);
  }
#if PK_JUMP_STATS && !PK_USE_CAS // diagnostic build: snapshot of the records before the border merge
  if (packed)
  {
    std::vector<uint64_t> before(size_t(pitch) * height);
    cudaMemcpy(before.data(), dPacked, before.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    g_pk_before.swap(before);
  }
#endif
  if (!(mode & 2))
  {
    const int ncols = (width - 1) / T, nrows = (height - 1) / T;
    const long long n = (long long)ncols * height + (long long)nrows * width;
    if (n > 0 && sorted)
    {
      const unsigned blocks = unsigned((n + 255) / 256);
      qt_border_keys<<<blocks, 256>>>(dF, dSortKeys, dSortIds, n, width, height, pitch, T, ncols, nrows,
                                      g_qt_sort_order < 0);
      size_t bytes = sortBytes;
      cub::DeviceRadixSort::SortPairs(dSortTemp, bytes, dSortKeys, dSortKeysOut, dSortIds, dSortIdsOut, int(n),
                                      sort_begin_bit, 16);
      qt_border_sorted_pk<<<blocks, 256>>>(dF, dPacked, dSortIdsOut, n, width, height, pitch, T, ncols, nrows);
    }
#if !PK_USE_CAS
    if (dRoots && jump_d > 0 && skel > 0)
    {
      SkelPlan plan;
      plan.levels = 0;
      plan.off[0] = 0;
      for (int k = 0; k < std::min(skel, 9); ++k)
      {
        const int side = 1 << k, nbx = (skel_tx + side - 1) >> k, nby = (skel_ty + side - 1) >> k;
        const int cnt = (nbx - 1) * nby + nbx * (nby - 1);
        if (cnt <= 0)
          break;
        plan.off[k + 1] = plan.off[k] + cnt;
        plan.levels = k + 1;
      }
      if (plan.levels > 0)
        qt_skeleton_pkj<<<unsigned((plan.off[plan.levels] + 127) / 128), 128>>>(dF, dPacked, dRoots, skel_tx, skel_ty,
                                                                             pitch, g_qt_jump_after, plan);
    }
    if ((n > 0 && sorted) || pipe)
      ;
    else if (n > 0 && jump_d > 0 && dSegs)
      qt_border_segs_pkj<<<unsigned((nsegs * 32ll + 255) / 256), 256>>>(dF, dPacked, dSegs, nsegs, pitch,
                                                                       g_qt_jump_after,
                                                                       skel < 0 ? dRoots : nullptr, T,
                                                                       skel_tx, 0, dSub, sub_pairs);
    else if (n > 0 && jump_d > 0)
    {
      if (g_qt_dual)
        qt_border_all_pkj<true><<<unsigned((n + 255) / 256), 256>>>(dF, dPacked, width, height, pitch, T, ncols,
                                                                    nrows, g_qt_jump_after, g_qt_warp_groups);
      else
        qt_border_all_pkj<false><<<unsigned((n + 255) / 256), 256>>>(dF, dPacked, width, height, pitch, T, ncols,
                                                                     nrows, g_qt_jump_after, g_qt_warp_groups);
    }
#endif
    else if (n > 0 && packed)
      qt_border_all_pk<<<unsigned((n + 255) / 256), 256>>>(dF, dPacked, width, height, pitch, T, ncols, nrows,
                                                           g_qt_border_filter != 0);
    else if (n > 0 && (variant & kLockstep))
      qt_border_all_ls<<<lockstep_blocks(n, g_ls_jobs), 128>>>(dF, dParent, width, height, pitch, T, ncols, nrows,
                                                                g_ls_jobs);
    else if (n > 0)
      qt_border_all<<<unsigned((n + 255) / 256), 256>>>(dF, dParent, width, height, pitch, T, ncols, nrows);
  }
  else
  for (int k = 6; (1 << (k - 1)) < std::max(width, height); ++k) // T = 32 = 2^5: border rounds start at k = 6
  {
    const int step = 1 << k, off = 1 << (k - 1);
    const int ncols = width > off ? (width - off + step - 1) / step : 0;
    const int nrows = height > off ? (height - off + step - 1) / step : 0;
    const long long n = (long long)ncols * height + (long long)nrows * width;
    if (n > 0)
      qt_border_round<<<unsigned((n + 255) / 256), 256>>>(dF, dParent, width, height, pitch, k, ncols, nrows);
  }
  cudaEventRecord(ev[3]);
  if (packed)
    flatten_pk<<<dim3((width + 31) / 32, (height + 31) / 32), dim3(32, 32)>>>(dPacked, dParent, width, height, pitch);
  else
    flatten<<<dim3((width + 31) / 32, (height + 31) / 32), dim3(32, 32)>>>(dF, dParent, width, height, pitch, 0);
  cudaEventRecord(ev[4]);
  check_c2f(cudaGetLastError(), "qt kernel launch");
  check_c2f(cudaMemcpy2D(parent, parent_stride, dParent, pitch * sizeof(int32_t), width * sizeof(int32_t), height,
                         cudaMemcpyDeviceToHost),
            "qt copy out");
  for (int i = 0; i < kQTPhases; ++i)
    cudaEventElapsedTime(&g_qt_phase_ms[i], ev[i], ev[i + 1]);
#if PK_JUMP_STATS && !PK_USE_CAS
  if (packed)
  {
    unsigned long long st[10];
    cudaMemcpyFromSymbol(st, g_jstat, sizeof(st));
    const unsigned long long zero[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    // minimum: pixels whose parent index differs after the border merge (each needed at least one link)
    std::vector<uint64_t> after_merge(size_t(pitch) * height);
    cudaMemcpy(after_merge.data(), dPacked, after_merge.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    size_t changed = 0;
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
      {
        const size_t i = size_t(y) * pitch + x;
        changed += (g_pk_before[i] >> 16) != (after_merge[i] >> 16);
      }
    std::printf("  [link stats] zips %llu, links onto a root %llu, re-links %llu, lost races %llu, already linked %llu; "
                "pixels whose parent changed %zu (minimum links); links per needed change %.2f\n", st[5], st[6], st[7],
                st[8], st[9], changed, double(st[6] + st[7]) / double(changed + 1));
    cudaMemcpyToSymbol(g_jstat, zero, sizeof(zero));
    {
      unsigned long long zc[32], zm[32];
      const unsigned long long z32[32] = {};
      cudaMemcpyFromSymbol(zc, g_zcount, sizeof(zc));
      cudaMemcpyFromSymbol(zm, g_zmass, sizeof(zm));
      cudaMemcpyToSymbol(g_zcount, z32, sizeof(z32));
      cudaMemcpyToSymbol(g_zmass, z32, sizeof(z32));
      unsigned long long tc = 0, tm = 0;
      int top = 0;
      for (int i = 0; i < 32; ++i)
      {
        tc += zc[i];
        tm += zm[i];
        if (zc[i])
          top = i;
      }
      std::printf("  [zip length] link attempts per zip, bins [2^k - 1, 2^(k+1) - 1): share of zips / share of attempts\n   ");
      for (int i = 0; i <= top; ++i)
        std::printf(" k=%d: %.2f%% / %.1f%%;", i, 100.0 * double(zc[i]) / double(tc + 1), 100.0 * double(zm[i]) / double(tm + 1));
      std::printf("\n    zips %llu, attempts %llu, mean %.1f, longest bin k=%d (%llu zips)\n", tc, tm, double(tm) / double(tc + 1), top, zc[top]);
    }
    std::printf("  [jump stats] finds %llu, plain steps %llu (%.2f per find), jump tests %llu, jumps taken %llu "
                "(%.1f%% of tests), finds ending after a jump %llu\n", st[0], st[1], double(st[1]) / double(st[0] + 1), st[2],
                st[3], 100.0 * double(st[3]) / double(st[2] + 1), st[4]);
  }
#endif
  if (chrono)
  {
    float ms = 0;
    cudaEventElapsedTime(&ms, ev[0], ev[kQTPhases]);
    chrono->SetIterationTime(ms / 1000.);
  }
  for (auto& e : ev)
    cudaEventDestroy(e);
  ws_free(dF);
  ws_free(dParent);
  if (dPacked)
    ws_free(dPacked);
  cudaFree(dRoots);
  cudaFree(dSub);
  s_qt_roots = nullptr;
  s_qt_sub = nullptr;
  ws_free(dSortKeys);
  ws_free(dSortKeysOut);
  ws_free(dSortIds);
  ws_free(dSortIdsOut);
  ws_free(dSortTemp);
}
