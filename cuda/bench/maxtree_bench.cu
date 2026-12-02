// Driver for the authors' max-tree kernels (cuda/third_party/blin): replaces their Pylene / Google Benchmark
// harness. It loads an image, runs each GPU variant, times it the way the paper does (kernel-only time from CUDA
// events, plus wall time with transfers), and checks every result against the CPU reference (maxtree_ref.hpp).
//
//   maxtree_bench --devinfo                    device properties, incl. thread-block cluster support (idea C7)
//   maxtree_bench --selftest                   brute force vs CPU reference vs every GPU variant, random images
//   maxtree_bench IMAGE [--reps N] [--sweep] [--no-check] [--csv FILE] [--only 8|16]
//
// IMAGE: binary PPM (P6, 8-bit RGB, converted with the paper's protocol: L = 0.2126 R + 0.7152 G + 0.0722 B,
// 8-bit = (uint8)L, 16-bit = (uint16)(L * 257)) or binary PGM (P5, 8- or 16-bit gray; 16-bit gives 8-bit = f >> 8).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../third_party/blin/maxtree_defs.hpp"
#include "maxtree_ref.hpp"
#include "../c2f/maxtree_c2f.hpp"

// The authors' entry points (src/maxtree.cu, src/maxtree_hdr.cu).
void maxtree_cu(const uint8_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                std::ptrdiff_t parent_stride, uint32_t variant, Chrono* chrono);
void maxtree_cu(const uint16_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                std::ptrdiff_t parent_stride, uint32_t variant, Chrono* chrono);
void maxtree_allocate_output(int32_t** ptr, int width, int height, int size, int* pitch);

namespace
{
  void check(cudaError_t e, const char* what)
  {
    if (e != cudaSuccess)
    {
      std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
      std::exit(2);
    }
  }

  struct EventChrono : Chrono
  {
    double seconds = 0;
    void PauseTiming() override {}
    void ResumeTiming() override {}
    void SetIterationTime(double s) override { seconds = s; }
  };

  // Our variants, outside the authors' flag masks (0xFFF).
  constexpr uint32_t C2F = 0x1000;                                      // coarse-to-fine (cuda/c2f)
  constexpr uint32_t c2f_shift(int s) { return uint32_t(s + 1) << 16; } // forced split; 0 = automatic
  int c2f_forced_shift(uint32_t flags) { return int((flags >> 16) & 0x1F) - 1; }

  struct Variant
  {
    const char* name;
    int bits; // 8 or 16: which entry point
    uint32_t flags;
  };

  // The paper's benchmark set (tests/main.cpp), 4-connectivity, plus our 16-bit grid-simplification port.
  const Variant kVariants[] = {
    {"CUDA_BASE", 8, MAXTREE_BASE | MAXTREE_C4 | GRID_CONNECTION_OPTIM_OFF},
    {"CUDA_BASE+grid", 8, MAXTREE_BASE | MAXTREE_C4 | GRID_CONNECTION_OPTIM_ON},
    {"CUDA_OPTIM_1D", 8, MAXTREE_OPTIM_1D | MAXTREE_C4 | GRID_CONNECTION_OPTIM_OFF},
    {"CUDA_OPTIM_1D+grid", 8, MAXTREE_OPTIM_1D | MAXTREE_C4 | GRID_CONNECTION_OPTIM_ON},
    {"CUDA_BASE_HDR", 16, MAXTREE_BASE | MAXTREE_C4 | GRID_CONNECTION_OPTIM_OFF},
    {"CUDA_HALO_HDR", 16, MAXTREE_BASE | MAXTREE_C4 | GRID_HALO_ON},
    {"CUDA_BASE_HDR+grid", 16, MAXTREE_BASE | MAXTREE_C4 | GRID_CONNECTION_OPTIM_ON}, // ours (Design A, step 1)
    {"C2F naive (8+8)", 16, MAXTREE_C4 | C2F | kC2FNaive}, // ours (idea U1) v1: coarse = top 8 bits (auto split)
    {"C2F (8+8)", 16, MAXTREE_C4 | C2F},                   // v2: cross edges sorted into chains
    {"C2F (6+10)", 16, MAXTREE_C4 | C2F | c2f_shift(10)},   // v2, coarse = top 6 bits
    {"C2F (4+12)", 16, MAXTREE_C4 | C2F | c2f_shift(12)},   // v2, coarse = top 4 bits
    {"AUTO", 16, MAXTREE_C4 | C2F | kC2FAuto},              // per image: C2F (+square) if > 32768 levels, else TILE32
    {"C2F sq", 16, MAXTREE_C4 | C2F | kC2FSquare},        // v5: square filter on cross edges
    {"QT", 16, MAXTREE_C4 | c2f_qt_flag(3)},              // U5 (Omar): tiny trees first, in tiles and over borders
    {"QT tiles", 16, MAXTREE_C4 | c2f_qt_flag(1)},        // U5 inside tiles only, borders all at once
    {"QT borders", 16, MAXTREE_C4 | c2f_qt_flag(2)},      // U5 over tile borders only
    {"TILE32", 16, MAXTREE_C4 | c2f_qt_flag(0)},          // authors' algorithm, square 32x32 tiles, one border kernel
    {"TILE32 pk", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked}, // Design A (idea T2): packed 64-bit parent records
    {"TILE32 pk f", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTFilter},  // Design A (idea T1): in-tile edge filter
    {"TILE32 pk 1d", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns}, // T1: 1D column pre-pass
    {"TILE32 pk 1df", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns | kQTFilter}, // T1: both
    // + jump pointers in the border walks (S5 / C2, 2026-10-29)
    {"TILE32 pk 1df j", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns | kQTFilter | kQTJump},
    // + min-pooling skeleton and tile-by-tile border order (2026-11-10), + copy / tile overlap
    {"TILE32 pk 1df j sk", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns | kQTFilter | kQTJump | kQTSkel},
    {"TILE32 pk 1df j sk ov", 16,
     MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns | kQTFilter | kQTJump | kQTSkel | kQTOverlap},
    // + border edges sorted by level before the border kernel (ideas L1c / M1 / U6b)
    {"TILE32 pk 1df so", 16, MAXTREE_C4 | c2f_qt_flag(0) | kPacked | kQTColumns | kQTFilter | kQTSorted},
    {"C2F sq ls", 16, MAXTREE_C4 | C2F | kC2FSquare | kLockstep}, // v6: lockstep engine in the chain zip
    {"TILE32 ls", 16, MAXTREE_C4 | c2f_qt_flag(0) | kLockstep},   // lockstep engine in the border kernel
    {"AUTO ls", 16, MAXTREE_C4 | C2F | kC2FAuto | kLockstep},     // chooser, lockstep in the C2F path
    {"AUTO pk", 16, MAXTREE_C4 | C2F | kC2FAuto | kC2FPacked},    // chooser, packed records in both paths
    {"C2F sq pk", 16, MAXTREE_C4 | C2F | kC2FSquare | kC2FPacked}, // v7: packed records in C2F's fine union-find
    // chooser; the fallback is TILE32 pk with the column pre-pass and the in-tile edge filter (authors' flag names)
    {"AUTO pk 1df", 16, MAXTREE_C4 | C2F | kC2FAuto | kC2FPacked | MAXTREE_OPTIM_1D | GRID_CONNECTION_OPTIM_ON},
    {"C2F tiles<=256", 16, MAXTREE_C4 | C2F | c2f_tile_flag(256)},   // v4 per-tile hybrid: tiles with <= T levels
    {"C2F tiles<=512", 16, MAXTREE_C4 | C2F | c2f_tile_flag(512)},   //   process every edge directly
    {"C2F tiles<=768", 16, MAXTREE_C4 | C2F | c2f_tile_flag(768)},
    {"C2F tiles<=1024", 16, MAXTREE_C4 | C2F | c2f_tile_flag(1024)}, // every tile smooth: authors' work + coarse tree
  };

  struct Image
  {
    int W = 0, H = 0;
    std::vector<uint8_t> f8;
    std::vector<uint16_t> f16;
  };

  bool read_token(std::istream& in, int& v)
  {
    std::string t;
    while (in >> t)
    {
      if (t[0] == '#')
      {
        std::getline(in, t);
        continue;
      }
      v = std::atoi(t.c_str());
      return true;
    }
    return false;
  }

  Image load(const char* path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
      std::fprintf(stderr, "cannot open %s\n", path);
      std::exit(1);
    }
    std::string magic;
    in >> magic;
    int W, H, maxv;
    if (!read_token(in, W) || !read_token(in, H) || !read_token(in, maxv))
    {
      std::fprintf(stderr, "bad header in %s\n", path);
      std::exit(1);
    }
    in.get(); // single whitespace before the raster
    Image im;
    im.W = W;
    im.H = H;
    const size_t N = size_t(W) * H;
    im.f8.resize(N);
    im.f16.resize(N);
    if (magic == "P6" && maxv <= 255)
    {
      std::vector<uint8_t> rgb(3 * N);
      in.read((char*)rgb.data(), rgb.size());
      for (size_t i = 0; i < N; ++i)
      {
        float v = 0.2126f * rgb[3 * i] + 0.7152f * rgb[3 * i + 1] + 0.0722f * rgb[3 * i + 2];
        im.f8[i] = (uint8_t)v;
        im.f16[i] = (uint16_t)(v * (UINT16_MAX / UINT8_MAX)); // same expression as the authors' main.cpp
      }
    }
    else if (magic == "P5" && maxv <= 255)
    {
      in.read((char*)im.f8.data(), N);
      for (size_t i = 0; i < N; ++i)
        im.f16[i] = uint16_t(im.f8[i] * 257);
    }
    else if (magic == "P5")
    {
      std::vector<uint8_t> raw(2 * N);
      in.read((char*)raw.data(), raw.size());
      for (size_t i = 0; i < N; ++i)
      {
        im.f16[i] = uint16_t(raw[2 * i] << 8 | raw[2 * i + 1]); // PGM is big-endian
        im.f8[i] = uint8_t(im.f16[i] >> 8);
      }
    }
    else
    {
      std::fprintf(stderr, "unsupported format %s (maxval %d)\n", magic.c_str(), maxv);
      std::exit(1);
    }
    if (!in)
    {
      std::fprintf(stderr, "truncated raster in %s\n", path);
      std::exit(1);
    }
    return im;
  }

  struct RunResult
  {
    std::vector<double> kernel_ms, wall_ms;
    std::vector<std::vector<double>> phase_ms; // per phase, per run (coarse-to-fine only)
    int shift = -1;                            // coarse-to-fine split used
    int auto_levels = -1, auto_choice = -1;    // AUTO: sampled levels and choice in the last call
    bool auto_packed = false;                  // AUTO: the TILE32 fallback uses packed records
    std::vector<double> qt_ms;                 // QT: phase times, median of the timed runs
    std::vector<std::vector<double>> qt_runs;  // QT: phase times of every timed run
    double auto_choose_ms = 0;
    std::vector<int32_t> parent; // W x H, indices in W units (-1 = root)
  };

  // Calls the authors' entry point `reps` times (+1 warm-up) on one image.
  template <class T>
  RunResult run(const std::vector<T>& img, int W, int H, uint32_t flags, int reps)
  {
    RunResult r;
    const size_t bytes = img.size() * sizeof(T);
    // The authors pin the input with cudaHostRegister, and the halo variant's add_halo kernel then dereferences
    // the host pointer on the device. That works on Linux, but on Windows (WDDM) a registered host pointer is not
    // a valid device pointer (cudaDevAttrCanUseHostPointerForRegisteredMem = 0): illegal memory access. Memory
    // from cudaMallocHost has the same address on host and device under unified addressing, so we stage the
    // image there instead. Same pinned memory for every variant, so timings stay comparable.
    T* pinned;
    check(cudaMallocHost(&pinned, bytes), "cudaMallocHost");
    std::memcpy(pinned, img.data(), bytes);

    int32_t* out;
    int pitch;
    maxtree_allocate_output(&out, W, H, sizeof(T), &pitch);

    // Hazard: the non-halo paths copy the result back using the *device* pitch as the host pitch.
    if (!(flags & GRID_HALO_ON))
    {
      void* probe;
      size_t dpitch;
      check(cudaMallocPitch(&probe, &dpitch, W * sizeof(T), 1), "cudaMallocPitch");
      cudaFree(probe);
      if (int(dpitch / sizeof(T)) != pitch)
      {
        std::fprintf(stderr, "pitch mismatch: host %d vs device %d elements; results would be garbled\n", pitch,
                     int(dpitch / sizeof(T)));
        std::exit(3);
      }
    }

    if constexpr (std::is_same_v<T, uint16_t>)
      if (flags & C2F)
      {
        int maxval = img.empty() ? 0 : *std::max_element(img.begin(), img.end());
        r.shift = std::max(c2f_auto_shift(maxval), c2f_forced_shift(flags));
        if (!(flags & kC2FAuto))
          r.phase_ms.resize(kC2FPhases);
      }

    for (int i = 0; i <= reps; ++i)
    {
      EventChrono chrono;
      auto t0 = std::chrono::steady_clock::now();
      if constexpr (std::is_same_v<T, uint16_t>)
      {
        if (flags & kC2FAuto)
        {
          maxtree_auto(pinned, W * sizeof(T), W, H, out, pitch * sizeof(int32_t), flags, r.shift, &chrono);
          r.auto_levels = g_auto_last_levels;
          r.auto_choice = g_auto_last_choice;
          r.auto_choose_ms = g_auto_last_choose_ms;
          r.auto_packed = (flags & kC2FPacked) != 0;
        }
        else if (flags & C2F)
          maxtree_c2f(pinned, W * sizeof(T), W, H, out, pitch * sizeof(int32_t), flags, r.shift, &chrono);
        else if (flags & kQT)
        {
          maxtree_qt(pinned, W * sizeof(T), W, H, out, pitch * sizeof(int32_t), flags, &chrono);
          r.qt_ms.assign(g_qt_phase_ms, g_qt_phase_ms + kQTPhases);
        }
        else
          maxtree_cu(pinned, W * sizeof(T), W, H, out, pitch * sizeof(int32_t), flags, &chrono);
      }
      else
        maxtree_cu(pinned, W * sizeof(T), W, H, out, pitch * sizeof(int32_t), flags, &chrono);
      check(cudaDeviceSynchronize(), "maxtree_cu");
      check(cudaGetLastError(), "maxtree_cu (last error)");
      auto t1 = std::chrono::steady_clock::now();
      if (i == 0 && reps > 0)
        continue; // warm-up (--reps 0: one call, recorded; used for profiling)
      r.kernel_ms.push_back(chrono.seconds * 1e3);
      if (!r.qt_ms.empty())
      {
        r.qt_runs.resize(kQTPhases);
        for (int ph = 0; ph < kQTPhases; ++ph)
          r.qt_runs[ph].push_back(g_qt_phase_ms[ph]);
      }
      r.wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      for (size_t ph = 0; ph < r.phase_ms.size(); ++ph)
        r.phase_ms[ph].push_back(g_c2f_phase_ms[ph]);
    }

    for (size_t ph = 0; ph < r.qt_runs.size(); ++ph) // median of each phase over the timed runs
    {
      std::vector<double> v = r.qt_runs[ph];
      std::sort(v.begin(), v.end());
      r.qt_ms[ph] = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    }
    r.parent.resize(size_t(W) * H);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
      {
        int q = out[size_t(y) * pitch + x];
        r.parent[size_t(y) * W + x] = q < 0 ? -1 : (q / pitch) * W + (q % pitch);
      }
    cudaFreeHost(out);
    cudaFreeHost(pinned);
    return r;
  }

  // --variant takes one exact name or a comma-separated list; no list selects every variant.
  bool variant_selected(const char* list, const char* name)
  {
    if (!list)
      return true;
    std::string l = std::string(",") + list + ",";
    return l.find(std::string(",") + name + ",") != std::string::npos;
  }

  double median(std::vector<double> v)
  {
    if (v.empty())
      return 0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  }

  template <class T>
  size_t mismatches(const RunResult& r, const std::vector<T>& img, int W, int H, const std::vector<int32_t>& ref)
  {
    auto c = ref::canonicalize(r.parent, img.data(), W, H);
    size_t bad = 0;
    for (size_t i = 0; i < c.size(); ++i)
      bad += c[i] != ref[i];
    return bad;
  }

  template <class T>
  size_t distinct(const std::vector<T>& v)
  {
    std::vector<uint8_t> seen(65536, 0);
    for (T x : v)
      seen[x] = 1;
    return std::count(seen.begin(), seen.end(), 1);
  }

  __global__ void dummy_kernel(int* p)
  {
    if (p)
      p[threadIdx.x] = 0;
  }

  int devinfo()
  {
    int dev = 0, drv = 0, rt = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, dev), "cudaGetDeviceProperties");
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    int clusterLaunch = 0, l2 = 0, smemOptin = 0, clockKHz = 0, memClockKHz = 0;
    cudaDeviceGetAttribute(&clusterLaunch, cudaDevAttrClusterLaunch, dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    std::printf("device            %s (CC %d.%d), %d SMs\n", p.name, p.major, p.minor, p.multiProcessorCount);
    std::printf("driver / runtime  %d / %d\n", drv, rt);
    std::printf("global memory     %.2f GB, bus %d bit, L2 %d KB\n", p.totalGlobalMem / 1e9, p.memoryBusWidth,
                l2 / 1024);
    std::printf("clocks            SM %d MHz, memory %d MHz\n", clockKHz / 1000, memClockKHz / 1000);
    std::printf("shared memory     %zu KB/SM, %zu KB/block default, %d KB/block opt-in\n",
                p.sharedMemPerMultiprocessor / 1024, p.sharedMemPerBlock / 1024, smemOptin / 1024);
    std::printf("threads           %d/SM, %d/block, %d blocks/SM, regs %d/SM\n", p.maxThreadsPerMultiProcessor,
                p.maxThreadsPerBlock, p.maxBlocksPerMultiProcessor, p.regsPerMultiprocessor);
    int hostPtrOk = 0;
    cudaDeviceGetAttribute(&hostPtrOk, cudaDevAttrCanUseHostPointerForRegisteredMem, dev);
    std::printf("unified addressing %d, can map host memory %d, pageable access %d\n", p.unifiedAddressing,
                p.canMapHostMemory, p.pageableMemoryAccess);
    std::printf("host pointer usable for registered memory %d (0: the halo variant needs a pinned copy)\n",
                hostPtrOk);

    void* probe;
    size_t dpitch;
    check(cudaMallocPitch(&probe, &dpitch, 1000, 1), "cudaMallocPitch");
    cudaFree(probe);
    std::printf("cudaMallocPitch   1000 B row -> %zu B pitch\n", dpitch);

    std::printf("cluster launch    %s\n", clusterLaunch ? "supported" : "NOT supported");
    if (clusterLaunch)
    {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(256);
      cfg.blockDim = dim3(128);
      int portable = 0, nonportable = 0;
      check(cudaOccupancyMaxPotentialClusterSize(&portable, (void*)dummy_kernel, &cfg), "cluster size");
      if (cudaFuncSetAttribute(dummy_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess)
        cudaOccupancyMaxPotentialClusterSize(&nonportable, (void*)dummy_kernel, &cfg);
      std::printf("max cluster size  %d (portable), %d (non-portable allowed), 128 threads/block\n", portable,
                  nonportable);
    }
    return 0;
  }

  // Random images with few levels (long flat zones) and many levels (long chains), odd sizes (partial tiles).
  int selftest()
  {
    std::mt19937 rng(12345);
    int failures = 0, checks = 0;

    // 1. CPU reference vs the definition, tiny images.
    for (int t = 0; t < 400; ++t)
    {
      int W = 1 + rng() % 12, H = 1 + rng() % 12, L = 1 + rng() % (t % 2 ? 6 : 200);
      int conn = t % 3 ? 4 : 8;
      std::vector<uint16_t> f(W * H);
      for (auto& v : f)
        v = uint16_t(rng() % L);
      ++checks;
      if (ref::maxtree(f.data(), W, H, conn) != ref::brute_force(f.data(), W, H, conn))
      {
        ++failures;
        std::printf("FAIL reference vs brute force: %dx%d, %d levels, c%d\n", W, H, L, conn);
      }
    }
    std::printf("reference vs brute force: %d checks\n", checks);

    // 2. Every GPU variant vs the CPU reference: sizes around tile borders (64x16) and multi-tile images.
    const int sizes[][2] = {{1, 1}, {63, 15}, {64, 16}, {65, 17}, {130, 33}, {200, 150}, {517, 389}, {1024, 768}};
    for (auto& s : sizes)
      for (int mode = 0; mode < 4; ++mode)
      {
        int W = s[0], H = s[1];
        std::vector<uint16_t> f16(W * H);
        std::vector<uint8_t> f8(W * H);
        for (int y = 0; y < H; ++y)
          for (int x = 0; x < W; ++x)
          {
            int v;
            if (mode == 0)
              v = rng() % 4; // few levels, big flat zones
            else if (mode == 1)
              v = rng() % 65536; // white noise, full 16-bit
            else if (mode == 2)
              v = (x * 37 + y * 101) % 65536 ^ (rng() % 64); // ramps (long chains) + noise
            else
              v = (rng() % 2) ? 65535 - (x + y) : (x * y) % 65536; // mixed extremes
            f16[y * W + x] = uint16_t(v);
            f8[y * W + x] = uint8_t(v >> 8);
          }
        for (int conn : {4, 8})
        {
          auto r8 = ref::maxtree(f8.data(), W, H, conn);
          auto r16 = ref::maxtree(f16.data(), W, H, conn);
          for (const Variant& v : kVariants)
          {
            uint32_t flags = (v.flags & ~uint32_t(MAXTREE_CONNECTIVITY_MASK)) | uint32_t(conn);
            std::fprintf(stderr, "[selftest] %-20s c%d %dx%d mode %d\n", v.name, conn, W, H, mode); // locates crashes
            size_t bad = v.bits == 8 ? mismatches(run(f8, W, H, flags, 1), f8, W, H, r8)
                                     : mismatches(run(f16, W, H, flags, 1), f16, W, H, r16);
            ++checks;
            if (bad)
            {
              ++failures;
              std::printf("FAIL %-20s c%d %dx%d mode %d: %zu pixels differ\n", v.name, conn, W, H, mode, bad);
            }
          }
        }
      }
    std::printf("selftest: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
  }
} // namespace

int main(int argc, char** argv)
{
  const char* path = nullptr;
  const char* csv = nullptr;
  const char* runs_csv = nullptr; // long format, every run: kernel, wall and phase times (paper-style charts)
  const char* only_variant = nullptr; // run selected variants (exact names, comma-separated), e.g. for profiling
  int reps = 10, only = 0;
  bool sweep = false, nocheck = false;
  for (int i = 1; i < argc; ++i)
  {
    std::string a = argv[i];
    if (a == "--alloc-once")
    {
      g_alloc_once = 1;
      continue;
    }
    if (a == "--devinfo")
      return devinfo();
    if (a == "--selftest")
      return selftest();
    if (a == "--reps" && i + 1 < argc)
      reps = std::atoi(argv[++i]);
    else if (a == "--csv" && i + 1 < argc)
      csv = argv[++i];
    else if (a == "--runs-csv" && i + 1 < argc)
      runs_csv = argv[++i];
    else if (a == "--only" && i + 1 < argc)
      only = std::atoi(argv[++i]);
    else if (a == "--qt-mode" && i + 1 < argc)
      g_qt_mode = std::atoi(argv[++i]);
    else if (a == "--qt-sort-bits" && i + 1 < argc)
      g_qt_sort_bits = std::atoi(argv[++i]);
    else if (a == "--qt-sort-order" && i + 1 < argc)
      g_qt_sort_order = std::atoi(argv[++i]);
    else if (a == "--qt-border-filter" && i + 1 < argc)
      g_qt_border_filter = std::atoi(argv[++i]);
    else if (a == "--qt-jump-after" && i + 1 < argc)
      g_qt_jump_after = std::max(0, std::atoi(argv[++i]));
    else if (a == "--qt-jump" && i + 1 < argc)
      g_qt_jump = std::atoi(argv[++i]);
    else if (a == "--qt-tile-passes" && i + 1 < argc)
      g_qt_tile_passes = std::atoi(argv[++i]);
    else if (a == "--qt-sub" && i + 1 < argc)
      g_qt_sub = std::atoi(argv[++i]);
    else if (a == "--qt-pipe" && i + 1 < argc)
      g_qt_pipe = std::atoi(argv[++i]);
    else if (a == "--qt-skel" && i + 1 < argc)
      g_qt_skel = std::atoi(argv[++i]);
    else if (a == "--qt-border-order" && i + 1 < argc)
      g_qt_border_order = std::atoi(argv[++i]);
    else if (a == "--qt-wgroups" && i + 1 < argc)
      g_qt_warp_groups = std::atoi(argv[++i]);
    else if (a == "--qt-bands" && i + 1 < argc)
      g_qt_bands = std::atoi(argv[++i]);
    else if (a == "--qt-dual" && i + 1 < argc)
      g_qt_dual = std::atoi(argv[++i]);
    else if (a == "--qt-flat" && i + 1 < argc)
      g_qt_flat = std::atoi(argv[++i]);
    else if (a == "--qt-tile" && i + 1 < argc)
      g_qt_tile = std::atoi(argv[++i]);
    else if (a == "--qt-k" && i + 1 < argc)
      g_qt_col_threads = std::atoi(argv[++i]);
    else if (a == "--ls-jobs" && i + 1 < argc)
      g_ls_jobs = std::atoi(argv[++i]);
    else if (a == "--c2f-items" && i + 1 < argc)
      g_c2f_items = std::atoi(argv[++i]);
    else if (a == "--variant" && i + 1 < argc)
      only_variant = argv[++i];
    else if (a == "--sweep")
      sweep = true;
    else if (a == "--no-check")
      nocheck = true;
    else
      path = argv[i];
  }
  if (!path)
  {
    std::fprintf(stderr, "usage: %s --devinfo | --selftest | IMAGE [--reps N] [--sweep] [--no-check] "
                         "[--csv FILE] [--runs-csv FILE] [--only 8|16] [--variant NAME] [--c2f-items N] [--alloc-once]\n", argv[0]);
    return 1;
  }

  Image im = load(path);
  const int W = im.W, H = im.H;
  const double mpix = double(W) * H / 1e6;
  std::string name = path;
  name = name.substr(name.find_last_of("/\\") + 1);
  std::printf("%s: %dx%d (%.2f MPix), %zu distinct 8-bit levels, %zu distinct 16-bit levels, %d reps\n",
              name.c_str(), W, H, mpix, distinct(im.f8), distinct(im.f16), reps);
  if (g_alloc_once)
    std::printf("alloc-once: device buffers of C2F / AUTO / TILE32 are kept between calls\n");

  FILE* out = nullptr;
  if (csv)
  {
    bool fresh = !std::ifstream(csv).good();
    out = std::fopen(csv, "a");
    if (fresh)
      std::fprintf(out, "image,width,height,bits,variant,kernel_ms_median,kernel_ms_min,wall_ms_median,"
                        "kernel_mpix_s,mismatches,kernel_ms_mean,kernel_ms_std,wall_ms_mean,wall_ms_std,runs,"
                        "phase_copy_ms,phase_tile_ms,phase_border_ms,phase_flatten_ms\n");
  }
  FILE* runs_out = nullptr;
  if (runs_csv)
  {
    bool fresh = !std::ifstream(runs_csv).good();
    runs_out = std::fopen(runs_csv, "a");
    if (fresh)
      std::fprintf(runs_out, "image,width,height,bits,variant,run,metric,ms\n");
  }

  std::vector<int32_t> ref8, ref16;
  if (!nocheck)
  {
    auto t0 = std::chrono::steady_clock::now();
    ref8 = ref::maxtree(im.f8.data(), W, H, 4);
    ref16 = ref::maxtree(im.f16.data(), W, H, 4);
    std::printf("CPU reference (2 trees): %.0f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  std::printf("%-20s %5s %12s %12s %12s %10s %s\n", "variant", "bits", "kernel med", "kernel min", "wall med",
              "MPix/s", "check");
  auto report = [&](const char* vname, int bits, const RunResult& r, long long bad) {
    double km = median(r.kernel_ms), kmin = *std::min_element(r.kernel_ms.begin(), r.kernel_ms.end());
    double wm = median(r.wall_ms);
    std::printf("%-20s %5d %9.3f ms %9.3f ms %9.3f ms %10.1f %s\n", vname, bits, km, kmin, wm, mpix / (km / 1e3),
                bad < 0 ? "skipped" : bad == 0 ? "exact" : "MISMATCH");
    if (bad > 0)
      std::printf("  !! %lld pixels differ from the CPU reference\n", bad);
    if (!r.qt_ms.empty())
    {
      std::printf("  ");
      for (int ph = 0; ph < kQTPhases; ++ph)
        std::printf("%s %.2f ", g_qt_phase_names[ph], r.qt_ms[ph]);
      std::printf("(ms, median)\n");
    }
    if (r.auto_choice >= 0)
      std::printf("  chose %s: %d sampled levels (threshold %d), level count %.3f ms included\n",
                  r.auto_choice ? (r.auto_packed ? "C2F pk" : "C2F") : r.auto_packed ? "TILE32 pk (+1df if set)" : "TILE32", r.auto_levels, kAutoLevelThreshold,
                  r.auto_choose_ms);
    if (!r.phase_ms.empty())
    {
      std::printf("  coarse = f >> %d, sort key %d bits, smooth tiles %.0f%% |", r.shift, g_c2f_last_key_bits,
                  100.0 * g_c2f_last_smooth_share);
      for (int ph = 0; ph < kC2FPhases; ++ph)
        std::printf(" %s %.2f", g_c2f_phase_names[ph], median(r.phase_ms[ph]));
      std::printf(" (ms)\n");
    }
    if (out)
    {
      // mean and sample standard deviation over the timed runs (the paper reports mean +- std of 10 runs)
      auto mean_std = [](const std::vector<double>& v, double& m, double& sd) {
        m = 0;
        for (double x : v)
          m += x;
        m /= double(std::max<size_t>(1, v.size()));
        sd = 0;
        for (double x : v)
          sd += (x - m) * (x - m);
        sd = v.size() > 1 ? std::sqrt(sd / double(v.size() - 1)) : 0.0;
      };
      double kmean, ksd, wmean, wsd;
      mean_std(r.kernel_ms, kmean, ksd);
      mean_std(r.wall_ms, wmean, wsd);
      std::fprintf(out, "%s,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.2f,%lld,%.4f,%.4f,%.4f,%.4f,%zu,", name.c_str(), W, H, bits,
                   vname, km, kmin, wm, mpix / (km / 1e3), bad, kmean, ksd, wmean, wsd, r.kernel_ms.size());
      if (r.qt_ms.size() == size_t(kQTPhases)) // copy in, tile, borders, flatten: medians of the timed runs
        std::fprintf(out, "%.4f,%.4f,%.4f,%.4f\n", r.qt_ms[0], r.qt_ms[1], r.qt_ms[2], r.qt_ms[3]);
      else
        std::fprintf(out, ",,,\n");
    }
    if (runs_out && bad <= 0) // only exact (or unchecked) runs; a mismatching variant has no timing to chart
    {
      auto row = [&](size_t i, const char* metric, double ms) {
        std::fprintf(runs_out, "%s,%d,%d,%d,%s,%zu,%s,%.4f\n", name.c_str(), W, H, bits, vname, i, metric, ms);
      };
      for (size_t i = 0; i < r.kernel_ms.size(); ++i)
      {
        row(i, "kernel", r.kernel_ms[i]);
        row(i, "wall", r.wall_ms[i]);
        for (size_t ph = 0; ph < r.qt_runs.size(); ++ph)
          if (i < r.qt_runs[ph].size())
            row(i, g_qt_phase_names[ph], r.qt_runs[ph][i]);
        for (size_t ph = 0; ph < r.phase_ms.size(); ++ph)
          if (i < r.phase_ms[ph].size())
            row(i, g_c2f_phase_names[ph], r.phase_ms[ph][i]);
      }
    }
  };

  for (const Variant& v : kVariants)
  {
    if ((only && only != v.bits) || !variant_selected(only_variant, v.name))
      continue;
    if (v.bits == 8)
    {
      auto r = run(im.f8, W, H, v.flags, reps);
      report(v.name, 8, r, nocheck ? -1 : (long long)mismatches(r, im.f8, W, H, ref8));
    }
    else
    {
      auto r = run(im.f16, W, H, v.flags, reps);
      report(v.name, 16, r, nocheck ? -1 : (long long)mismatches(r, im.f16, W, H, ref16));
    }
  }

  if (sweep) // RQ1: the 16-bit kernels on the same image quantized to fewer bits
  {
    std::printf("-- bit-depth sweep (16-bit kernels, values >> (16 - b)) --\n");
    for (int b : {8, 10, 12, 14, 16})
    {
      std::vector<uint16_t> f(im.f16.size());
      for (size_t i = 0; i < f.size(); ++i)
        f[i] = uint16_t(im.f16[i] >> (16 - b));
      std::vector<int32_t> rf;
      if (!nocheck)
        rf = ref::maxtree(f.data(), W, H, 4);
      for (const Variant& v : kVariants)
      {
        if (v.bits != 16 || !variant_selected(only_variant, v.name))
          continue;
        auto r = run(f, W, H, v.flags, reps);
        std::string vn = std::string(v.name) + "@" + std::to_string(b);
        report(vn.c_str(), b, r, nocheck ? -1 : (long long)mismatches(r, f, W, H, rf));
      }
    }
  }
  if (out)
    std::fclose(out);
  if (runs_out)
    std::fclose(runs_out);
  return 0;
}
