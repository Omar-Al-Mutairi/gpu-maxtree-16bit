# Modifications to the authors' files (GPL-3.0 section 5a notice)

The files in this folder are from https://gitlab.lre.epita.fr/nblin/max-tree, commit `ca50417` (2022-03-25), by
N. Blin, E. Carlinet, F. Lemaitre, L. Lacassagne and T. Géraud, under GPL-3.0 (`LICENSE.txt`). They were modified by
Omar S. Almutairi on 2026-10-09 as follows (changes are marked `[ours]` in the source):

- 2026-10-09 `maxtree.cuh`: three device functions declared before use (needed by nvcc 13.1 with MSVC).
- 2026-10-09 `maxtree_hdr.cu`: the 16-bit path can use the grid simplification (it was commented out);
  `merge_tree.cu`: the optimized merge kernels are templated on the pixel type so the 16-bit path can call them;
  `maxtree.cu`: its cache settings name the 8-bit instances of those kernels.
- 2026-10-09 `merge_tree.cu`: optional paired loads in the chain walk (`MAXTREE_PAIRED_LOADS`, off by default; an
  experiment reported as negative in the article).

`all.cu`, `maxtree1d.cu`, `maxtree_defs.hpp` and `tile.cuh` are unchanged. The full diff against the original files:

```diff
diff --git a/cuda/third_party/blin/maxtree.cu b/cuda/third_party/blin/maxtree.cu
index 6fa5f7c..b6f4579 100644
--- a/cuda/third_party/blin/maxtree.cu
+++ b/cuda/third_party/blin/maxtree.cu
@@ -32,9 +32,9 @@ void maxtree_cu(const uint8_t* input_buffer, std::ptrdiff_t input_stride, int wi
   cudaFuncSetCacheConfig(compute_maxtree_tile_base<TILE_WIDTH, TILE_HEIGHT>, cudaFuncCachePreferShared);
   cudaFuncSetCacheConfig(compute_maxtree_tile_optim_1d<TILE_WIDTH, TILE_HEIGHT>, cudaFuncCachePreferShared);
   cudaFuncSetCacheConfig(merge_maxtree_v<uint8_t>, cudaFuncCachePreferL1);
-  cudaFuncSetCacheConfig(merge_maxtree_v_optim, cudaFuncCachePreferL1);
+  cudaFuncSetCacheConfig(merge_maxtree_v_optim<uint8_t>, cudaFuncCachePreferL1);
   cudaFuncSetCacheConfig(merge_maxtree_h<uint8_t>, cudaFuncCachePreferL1);
-  cudaFuncSetCacheConfig(merge_maxtree_h_optim, cudaFuncCachePreferL1);
+  cudaFuncSetCacheConfig(merge_maxtree_h_optim<uint8_t>, cudaFuncCachePreferL1);
   cudaFuncSetCacheConfig((void(*)(const uint8_t*, int32_t*, int, int, int, int)) flatten, cudaFuncCachePreferL1);
 
 
diff --git a/cuda/third_party/blin/maxtree.cuh b/cuda/third_party/blin/maxtree.cuh
index 6a01d5a..ca69827 100644
--- a/cuda/third_party/blin/maxtree.cuh
+++ b/cuda/third_party/blin/maxtree.cuh
@@ -73,6 +73,9 @@ static_assert(sizeof(info_t) == sizeof(uint32_t));
 
 
 __device__ void compute_maxtree_uf(info_t* parent, int pitch, int connectivity);
+__device__ void compute_maxtree_uf_optim(info_t* parent, int pitch, int connectivity);
+__device__ void merge_columns_with_one_thread(info_t* parent, int pitch, int n, int connectivity);
+__device__ void merge_columns_with_one_thread_optim(info_t* parent, int pitch, int n, int connectivity);
 __device__ int flatten(uint32_t* tile, int pitch, int x, int y);
 __device__ void flatten_column(uint32_t* tile, int pitch, int n);
 
diff --git a/cuda/third_party/blin/maxtree_hdr.cu b/cuda/third_party/blin/maxtree_hdr.cu
index fcbe693..ea218f3 100644
--- a/cuda/third_party/blin/maxtree_hdr.cu
+++ b/cuda/third_party/blin/maxtree_hdr.cu
@@ -269,10 +269,12 @@ void maxtree_cu(const uint16_t* input_buffer, std::ptrdiff_t input_stride, int w
     dim3 threads_per_block(NTHREAD_MERGE_X, NTHREAD_MERGE_Y);
     dim3 grid_size(nbloc_x, nbloc_y);
 
-    // if ((variant & GRID_CONNECTION_OPTIM_MASK) == GRID_CONNECTION_OPTIM_ON)
-    //  merge_maxtree_h_optim<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_WIDTH,
-    //                                                          TILE_HEIGHT, connectivity);
-    // else
+    // [ours] enabled for 16-bit: grid simplification (paper Sec. 5, Props. 1-3) skips border edges that are
+    // redundant with a parallel edge; the kernels were uint8_t-only, now templated in merge_tree.cu.
+    if ((variant & GRID_CONNECTION_OPTIM_MASK) == GRID_CONNECTION_OPTIM_ON)
+      merge_maxtree_h_optim<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_WIDTH,
+                                                              TILE_HEIGHT, connectivity);
+    else
     merge_maxtree_h<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_WIDTH, connectivity);
     err = cudaGetLastError();
     checkError(err, "Unable to execute the kernel MERGE");
@@ -289,10 +291,11 @@ void maxtree_cu(const uint16_t* input_buffer, std::ptrdiff_t input_stride, int w
     dim3 threads_per_block(NTHREAD_MERGE_X, NTHREAD_MERGE_Y);
     dim3 grid_size(nbloc_x, nbloc_y);
 
-    // if ((variant & GRID_CONNECTION_OPTIM_MASK) == GRID_CONNECTION_OPTIM_ON)
-    //  merge_maxtree_v_optim<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_HEIGHT,
-    //                                                          connectivity);
-    // else
+    // [ours] see the horizontal merge above
+    if ((variant & GRID_CONNECTION_OPTIM_MASK) == GRID_CONNECTION_OPTIM_ON)
+      merge_maxtree_v_optim<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_HEIGHT,
+                                                              connectivity);
+    else
     merge_maxtree_v<<<grid_size, threads_per_block>>>(dInput, dParent, pitch, width, height, TILE_HEIGHT, connectivity);
     err = cudaGetLastError();
     checkError(err, "Unable to execute the kernel MERGE");
diff --git a/cuda/third_party/blin/merge_tree.cu b/cuda/third_party/blin/merge_tree.cu
index 5c30b59..6c442aa 100644
--- a/cuda/third_party/blin/merge_tree.cu
+++ b/cuda/third_party/blin/merge_tree.cu
@@ -52,11 +52,29 @@ namespace
     assert(a >= 0);
     assert(level <= input[a]);
 
+#if MAXTREE_PAIRED_LOADS
+    // [ours] Same walk, but parent[q] is loaded together with input[q] instead of after the level test, so each
+    // step costs one memory latency instead of two (Nsight: these walks are latency-bound, 80-90% of stalls wait
+    // on loads that hit L2). Reading parent[q] early is safe: q >= 0 is a valid index, and the concurrent algorithm
+    // already tolerates parents changing between reads.
+    q = parent[a];
+    while (q >= 0)
+    {
+      int vq = input[q];
+      int pq = parent[q];
+      if (level > vq)
+        break;
+      assert(input[q] < input[level_root] || (input[level_root] == input[q] && q < level_root));
+      level_root = q;
+      q = pq;
+    }
+#else
     for (q = parent[a]; q >= 0 && level <= input[q]; q = parent[q])
     {
       assert(input[q] < input[level_root] || (input[level_root] == input[q] && q < level_root));
       level_root = q;
     }
+#endif
 
     if (parent_A)
       *parent_A = q;
@@ -406,7 +424,9 @@ void flatten(const T* __restrict__ input, int32_t* __restrict__ parent, int widt
   }
 }
 
-__global__ void merge_maxtree_v_optim(const uint8_t* __restrict__ input, int32_t*__restrict__ parent, int pitch, int width, int height, int tile_size, int connectivity)
+// [ours] templated on the pixel type so the 16-bit path can use it (was uint8_t only)
+template <class T>
+__global__ void merge_maxtree_v_optim(const T* __restrict__ input, int32_t*__restrict__ parent, int pitch, int width, int height, int tile_size, int connectivity)
 {
   int     y = (blockIdx.y * blockDim.y + threadIdx.y + 1) * tile_size;
   int     x = (blockIdx.x * blockDim.x + threadIdx.x);
@@ -449,7 +469,9 @@ __global__ void merge_maxtree_v_optim(const uint8_t* __restrict__ input, int32_t
 }
 
 // Horizontal merge is called first
-__global__ void merge_maxtree_h_optim(const uint8_t* __restrict__ input, int32_t* __restrict__ parent, int pitch, int width, int height, int tile_width, int tile_height, int connectivity)
+// [ours] templated on the pixel type so the 16-bit path can use it (was uint8_t only)
+template <class T>
+__global__ void merge_maxtree_h_optim(const T* __restrict__ input, int32_t* __restrict__ parent, int pitch, int width, int height, int tile_width, int tile_height, int connectivity)
 {
   int     y = (blockIdx.y * blockDim.y + threadIdx.y);
   int     x = (blockIdx.x * blockDim.x + threadIdx.x + 1) * tile_width;
```
