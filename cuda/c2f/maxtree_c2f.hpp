#pragma once
// Coarse-to-fine 16-bit max-tree (idea U1 / Design B), see maxtree_c2f.cu.
#include <cstddef>
#include <cstdint>

#include "../third_party/blin/maxtree_defs.hpp"

constexpr int kC2FPhases = 7;
constexpr uint32_t kC2FNaive = 0x2000; // variant flag: zip cross edges straight into the contracted vertex (v1)
// Per-tile hybrid (v4): tiles with at most T distinct levels process every edge directly (authors' way).
// T is stored in variant bits 21-31; 0 = no smooth tile (v3 behaviour).
constexpr uint32_t kC2FSquare = 0x4000; // square filter on cross edges (4-connectivity)
// Lockstep zip engine (idea L2) in the C2F chain zip and the TILE32 border kernel. 0x800 is free in our variants
// (the authors' grid mask is never passed through for C2F / QT).
constexpr uint32_t kLockstep = 0x800;
// Packed 64-bit parent record (idea T2, Design A): TILE32 keeps (parent level, parent index) in one word, so a walk
// step is one load. Bit 19 is free (qt mode uses bits 17-18, the C2F tile threshold starts at bit 21).
constexpr uint32_t kPacked = 0x80000;
// The same request when the C2F flag is set (there bits 16-20 hold the forced split, so kPacked cannot be used):
// C2F keeps its fine union-find (tile commit, fine borders, chain zip, stitch) in packed records, and AUTO falls
// back to TILE32 with packed records. 0x400 is free for the same reason as kLockstep.
constexpr uint32_t kC2FPacked = 0x400;
extern int g_ls_jobs; // jobs per lane in a warp's range (default 8)
extern int g_alloc_once; // 1 = keep device buffers of C2F / AUTO / TILE32 between calls (--alloc-once)
extern int g_c2f_items;                // work items per thread in the balanced zip kernels (1 = one per thread)
constexpr int kC2FTileShift = 21;
constexpr uint32_t c2f_tile_flag(int threshold) { return uint32_t(threshold) << kC2FTileShift; }
constexpr int c2f_tile_threshold(uint32_t variant) { return int(variant >> kC2FTileShift); }
extern float g_c2f_phase_ms[kC2FPhases];        // GPU time of each phase in the last call
extern const char* g_c2f_phase_names[kC2FPhases];
extern float g_c2f_last_smooth_share; // per-tile hybrid: share of smooth tiles in the last call
extern int g_c2f_last_key_bits; // sorted key width in bits in the last call (<= 32: 32-bit keys)

// Per-image chooser (maxtree_auto): coarse-to-fine wins where long, divergent chain walks dominate the authors'
// merge, which on our 21 real images is exactly the images with many distinct levels (losers <= 12,097 levels,
// winners >= 53,999). Threshold in the middle of that gap. Fallback path: TILE32 (maxtree_qt mode 0).
constexpr uint32_t kC2FAuto = 0x8000;   // variant flag: choose per image
constexpr int kAutoLevelThreshold = 32768;
constexpr int kAutoRowStep = 4;         // the level count samples every 4th row
extern int g_auto_last_levels;          // sampled distinct levels in the last call
extern int g_auto_last_choice;          // 1 = C2F, 0 = TILE32 (packed records with kC2FPacked)
extern float g_auto_last_choose_ms;     // time of the level count

// Exact for any choice: both paths produce the same canonical parent image. input must be device-accessible
// (cudaMallocHost memory); timing = level count + the chosen path's kernel time.
void maxtree_auto(const uint16_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                  std::ptrdiff_t parent_stride, uint32_t variant, int shift, Chrono* chrono);

// Smallest shift s such that maxval >> s fits 8 bits (the coarse image).
int c2f_auto_shift(int maxval);

// Same contract as the authors' maxtree_cu(uint16_t...): pitched host input, pitched host parent output (indices in
// output-pitch units, -1 for the root). shift: coarse = f >> shift, must give values <= 255.
void maxtree_c2f(const uint16_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                 std::ptrdiff_t parent_stride, uint32_t variant, int shift, Chrono* chrono);

// U5 (Omar): merge tiny neighbouring trees first (quadtree rounds), the authors' 16-bit algorithm reordered.
// Variant flag only meaningful without the C2F flag (bits 16+ are C2F fields when C2F is set).
constexpr uint32_t kQT = 1u << 16;
// QT mode in bits 17-18: bit 0 = quadtree rounds inside 32x32 tiles, bit 1 = quadtree rounds over tile borders.
// Mode 0 = the authors' algorithm with square 32x32 tiles and all borders merged in one kernel ("TILE32").
constexpr uint32_t c2f_qt_flag(int mode) { return kQT | (uint32_t(mode) << 17); }
constexpr int c2f_qt_mode(uint32_t variant) { return int((variant >> 17) & 3); }
// Design A (idea T1), QT variants only (bits 20-21 are free without the C2F flag): the tile kernel builds each
// column's tree with a stack first (one thread per column), and / or skips horizontal in-tile edges that the row
// above makes redundant (4-connectivity).
constexpr uint32_t kQTColumns = 1u << 20;
constexpr uint32_t kQTFilter = 1u << 21;
// Sorted border order (ideas L1c / M1 / U6b), with kPacked: the border edges are sorted by level (the darker pixel
// of the edge) before the border kernel, so a warp gets edges of similar level and darker edges tend to go first.
constexpr uint32_t kQTSorted = 1u << 22;
// S5 / C2 (2026-10-29): jump pointers next to the parent word, used by the border walks (with kPacked + kQTColumns)
constexpr uint32_t kQTJump = 1u << 23;
// 2026-11-10: min-pooling skeleton + tile-by-tile border order (kQTSkel), copy / tile overlap in bands (kQTOverlap);
// with kQTJump. cuda/results/2026-11-10-skeleton-and-border-order.md
constexpr uint32_t kQTSkel = 1u << 24;
constexpr uint32_t kQTOverlap = 1u << 25;
constexpr int kQTUnset = -99; // option not given on the command line: the variant decides
extern int g_qt_jump;       // jump distance in node-steps (default 4); --qt-jump
extern int g_qt_jump_after; // plain steps before a find uses jumps (default 4); --qt-jump-after
extern int g_qt_border_filter; // row-above edge filter on vertical tile borders (0 / 1); --qt-border-filter
extern int g_qt_sort_bits;  // top bits of the level used as the sort key (default 16); --qt-sort-bits
extern int g_qt_sort_order; // 1 = darkest edges first (default), -1 = brightest first; --qt-sort-order
extern int g_qt_col_threads; // kQTColumns: threads per tile column (1, 2, 4, 8 or 16; default 8); --qt-k
extern int g_qt_tile;        // kQTColumns: tile size, 32 (default) or 64; --qt-tile
extern int g_qt_tile_passes; // kQTColumns: 2 = dark-first passes inside the tile kernel; --qt-tile-passes
extern int g_qt_sub;          // N10: sub-block starting points for the border merge (0 off, 1-3 levels); --qt-sub
extern int g_qt_pipe;         // pipelined border merge per band (needs bands > 1 and border order 2); --qt-pipe
extern int g_qt_skel;         // kQTJump: min-pooling skeleton, pyramid levels (0 = off); --qt-skel
extern int g_qt_border_order; // kQTJump: spatial order of the border segments (0 = plain kernel); --qt-border-order
extern int g_qt_warp_groups; // kQTJump: dark-first groups per warp in the border kernel (1 = off); --qt-wgroups
extern int g_qt_bands;       // kQTColumns: bands for the copy / tile overlap (1 = off); --qt-bands
extern int g_qt_dual;        // kQTJump: paired finds in the border zips (0 / 1); --qt-dual
extern int g_qt_flat;        // kQTColumns: skip flat tiles (default 1); --qt-flat
constexpr int kQTPhases = 4;
extern float g_qt_phase_ms[kQTPhases];
extern const char* g_qt_phase_names[kQTPhases];
extern int g_qt_mode; // --qt-mode override; -1 = the variant's mode
void maxtree_qt(const uint16_t* input, std::ptrdiff_t input_stride, int width, int height, int32_t* parent,
                std::ptrdiff_t parent_stride, uint32_t variant, Chrono* chrono);
