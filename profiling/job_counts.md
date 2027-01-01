# Why the fused path makes 378 GPU jobs per frame on the RTX PRO 6000 and 256 on the L4

One frame at 64 users, RTX PRO 6000, from `gpu_trace_fused_64_users.json`. All 10 traced frames have the same counts.

| GPU jobs | RTX PRO 6000 |
|---|---|
| Matrix multiplies (4 per layer pass, 1 per code) | 153 |
| Our Triton kernels (2 per layer pass, 2 per code) | 90 |
| cuBLAS `splitKreduce` | 117 |
| Small PyTorch jobs (set-up, random numbers, copies) | 21 |
| Total | 381 |

The code starts the first two rows, 243 jobs, on any GPU. The L4 made 256 jobs in all, so at most 13 are left there for everything else.
On the RTX PRO 6000, cuBLAS picked a "splitK" version for 117 of the 153 matrix multiplies. Each of those starts one extra job that adds the parts together.
That is 117 of the 122 jobs between 378 and 256.

We did not find out where the last few come from. The two counts were also made in slightly different ways: 378 is the whole Fast AR call in a CUDA graph, and 256 is the fused `run()` without a graph.
This trace is from the older version of the branch, which had no NaN check, so its total (381, which includes 12 to 13 jobs just after the Fast AR) is not the 378 of `fast_ar_alone.txt`.
We have no list of job names from the L4, only the totals. We traced the fused path only at 64 users, so this does not explain the 1-user count (346 against 255) or the original path (2,270 to 2,301 against 2,105 to 2,134).

## All jobs of one fused frame

| Jobs | Name |
|---|---|
| 117 | `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false, float, __nv` |
| 36 | `_fast_attn_kernel` |
| 36 | `_silu_mul_rms_kernel` |
| 32 | `nvjet_sm120_tst_mma_128x80x64_3_32x40x64_tmaAB_alignCD4_splitK_TNNN` |
| 32 | `nvjet_sm120_tst_mma_128x64x64_4_32x32x64_tmaAB_alignCD4_splitK_TNNN` |
| 32 | `nvjet_sm120_tst_mma_112x64x64_4_112x16x64_tmaAB_alignCD4_bz_TNNN` |
| 32 | `nvjet_sm120_tst_mma_128x72x64_3_32x72x64_tmaAB_alignCD4_splitK_TNNN` |
| 9 | `_rms_rows_kernel` |
| 9 | `nvjet_sm120_tst_mma_64x64x64_6_16x64x64_tmaAB_alignCD4_splitK_TNNN` |
| 9 | `_fish_sample_kernel` |
| 8 | `nvjet_sm120_tst_mma_128x128x64_3_32x64x64_tmaAB_alignCD4_splitK_TNNN` |
| 4 | `nvjet_sm120_tst_mma_192x128x64_2_48x64x64_tmaAB_alignCD4_splitK_TNNN` |
| 4 | `nvjet_sm120_tst_mma_128x128x64_3_64x32x64_tmaAB_alignCD4_bz_TNNN` |
| 2 | `void at::native::vectorized_elementwise_kernel<2, at::native::FillFunctor<long>, std::array<char*, 1ul>, false` |
| 2 | `void at::native::vectorized_elementwise_kernel<2, at::native::(anonymous namespace)::launch_clamp_scalar(at::T` |
| 2 | `void at::native::vectorized_gather_kernel<16, long>(char*, char*, long*, int, long, long, long, long, bool)` |
| 2 | `void at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel<long>(at::TensorIteratorBa` |
| 1 | `void at::native::vectorized_elementwise_kernel<2, at::native::CUDAFunctorOnSelf_add<long>, std::array<char*, 2` |
| 1 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_` |
| 1 | `void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<float, 4, at::native::temp` |
| 1 | `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonymous namespace)::Opaq` |
| 1 | `memcpy32_post` |
| 1 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<bool, bool, bool, at::native::Bitw` |
| 1 | `void (anonymous namespace)::elementwise_kernel_with_index<int, at::native::arange_cuda_out(c10::Scalar const&,` |
| 1 | `void at::native::vectorized_elementwise_kernel<2, at::native::AUnaryFunctor<long, long, long, at::native::bina` |
| 1 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<lon` |
| 1 | `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<c10::BFloat16, at::native::func_wrapper_t<c10::BFl` |
| 1 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*` |
| 1 | `void at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<c10::BFloat16, c10::BFloat16, c10:` |
| 1 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespac` |
