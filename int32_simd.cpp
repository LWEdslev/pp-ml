// AVX-512 int32 matvec/matmul for PyTorch CPU tensors.
// Build with AVX-512 flags; no runtime dispatch.
// NOTE: int32 accumulation can overflow for large K or big values.

#include <immintrin.h>
#include <torch/extension.h>
#include <ATen/Parallel.h>

static inline int32_t hsum512_epi32(__m512i v) {
    __m256i lo256 = _mm512_castsi512_si256(v);
    __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    __m256i sum256 = _mm256_add_epi32(lo256, hi256);
    __m128i lo128 = _mm256_castsi256_si128(sum256);
    __m128i hi128 = _mm256_extracti128_si256(sum256, 1);
    __m128i sum128 = _mm_add_epi32(lo128, hi128);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    return _mm_cvtsi128_si32(sum128);
}

torch::Tensor matvec_i32(torch::Tensor A, torch::Tensor x) {
#ifndef __AVX512F__
#error "This file must be compiled with AVX-512 enabled."
#endif
    TORCH_CHECK(A.device().is_cpu() && x.device().is_cpu(), "CPU tensors only");
    TORCH_CHECK(A.scalar_type() == at::kInt && x.scalar_type() == at::kInt, "int32 only");
    TORCH_CHECK(A.dim() == 2 && x.dim() == 1, "A[M,K], x[K]");
    TORCH_CHECK(A.size(1) == x.size(0), "shape mismatch");

    auto Ac = A.contiguous();
    auto xc = x.contiguous();
    const int64_t M = Ac.size(0), K = Ac.size(1);

    auto y = torch::empty({M}, torch::dtype(torch::kInt32).device(torch::kCPU));

    const int32_t* Adata = Ac.data_ptr<int32_t>();
    const int32_t* xdata = xc.data_ptr<int32_t>();
    int32_t* ydata = y.data_ptr<int32_t>();

    const int step = 16; // __m512i lanes

    at::parallel_for(0, M, 0, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t* arow = Adata + i * K;
            __m512i acc = _mm512_setzero_si512();

            int64_t k = 0;
            for (; k + step <= K; k += step) {
                __m512i va = _mm512_loadu_si512((const __m512i*)(arow + k));
                __m512i vx = _mm512_loadu_si512((const __m512i*)(xdata + k));
                __m512i prod = _mm512_mullo_epi32(va, vx);
                acc = _mm512_add_epi32(acc, prod);
            }
            int32_t sum = hsum512_epi32(acc);
            for (; k < K; ++k) sum += arow[k] * xdata[k];
            ydata[i] = sum;
        }
    });

    return y;
}

// Transpose B to Bt (N,K) int32
static torch::Tensor transpose_B(torch::Tensor B) {
    auto Bc = B.contiguous();
    const int64_t K = Bc.size(0), N = Bc.size(1);
    auto Bt = torch::empty({N, K}, torch::dtype(torch::kInt32).device(torch::kCPU));
    const int32_t* src = Bc.data_ptr<int32_t>();
    int32_t* dst = Bt.data_ptr<int32_t>();
    at::parallel_for(0, N, 0, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; ++n) {
            int32_t* drow = dst + n * K;
            for (int64_t k = 0; k < K; ++k) drow[k] = src[k * N + n];
        }
    });
    return Bt;
}

torch::Tensor matmul_i32(torch::Tensor A, torch::Tensor B) {
#ifndef __AVX512F__
#error "This file must be compiled with AVX-512 enabled."
#endif
    TORCH_CHECK(A.device().is_cpu() && B.device().is_cpu(), "CPU tensors only");
    TORCH_CHECK(A.scalar_type() == at::kInt && B.scalar_type() == at::kInt, "int32 only");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A[M,K], B[K,N]");
    TORCH_CHECK(A.size(1) == B.size(0), "shape mismatch");

    auto Ac = A.contiguous();
    auto Bt = transpose_B(B); // N×K
    const int64_t M = Ac.size(0), K = Ac.size(1), N = B.size(1);

    auto C = torch::empty({M, N}, torch::dtype(torch::kInt32).device(torch::kCPU));
    const int32_t* Adata = Ac.data_ptr<int32_t>();
    const int32_t* Btdata = Bt.data_ptr<int32_t>();
    int32_t* Cdata = C.data_ptr<int32_t>();

    const int step = 16; // lanes

    // Parallelize over rows; inner loop over columns
    at::parallel_for(0, M, 0, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t* arow = Adata + i * K;
            for (int64_t n = 0; n < N; ++n) {
                const int32_t* brow = Btdata + n * K; // B[:,n], now contiguous
                __m512i acc = _mm512_setzero_si512();
                int64_t k = 0;
                for (; k + step <= K; k += step) {
                    __m512i va = _mm512_loadu_si512((const __m512i*)(arow + k));
                    __m512i vb = _mm512_loadu_si512((const __m512i*)(brow + k));
                    __m512i prod = _mm512_mullo_epi32(va, vb);
                    acc = _mm512_add_epi32(acc, prod);
                }
                int32_t sum = hsum512_epi32(acc);
                for (; k < K; ++k) sum += arow[k] * brow[k];
                Cdata[i * N + n] = sum;
            }
        }
    });
    return C;
}

torch::Tensor matvec_i32_to_i64(torch::Tensor A, torch::Tensor x) {
#ifndef __AVX512F__
#error "This file must be compiled with AVX-512 enabled."
#endif
    TORCH_CHECK(A.device().is_cpu() && x.device().is_cpu(), "CPU tensors only");
    TORCH_CHECK(A.scalar_type() == at::kInt && x.scalar_type() == at::kInt, "int32 only");
    TORCH_CHECK(A.dim() == 2 && x.dim() == 1, "A[M,K], x[K]");
    TORCH_CHECK(A.size(1) == x.size(0), "shape mismatch");

    auto Ac = A.contiguous();
    auto xc = x.contiguous();
    const int64_t M = Ac.size(0), K = Ac.size(1);

    auto y = torch::empty({M}, torch::dtype(torch::kInt64).device(torch::kCPU));
    const int32_t* Adata = Ac.data_ptr<int32_t>();
    const int32_t* xdata = xc.data_ptr<int32_t>();
    int64_t* ydata = y.data_ptr<int64_t>();

    const int step = 8; // 8 int32 → int64 in __m512i

    at::parallel_for(0, M, 0, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t* arow = Adata + i * K;
            __m512i acc = _mm512_setzero_si512(); // 8×int64 accumulator
            int64_t k = 0;

            for (; k + step <= K; k += step) {
                __m256i va32 = _mm256_loadu_si256((__m256i*)(arow + k));
                __m256i vx32 = _mm256_loadu_si256((__m256i*)(xdata + k));

                __m512i va64 = _mm512_cvtepi32_epi64(va32); // widen 8 ints
                __m512i vx64 = _mm512_cvtepi32_epi64(vx32); // widen 8 ints
                __m512i prod = _mm512_mullo_epi64(va64, vx64);
                acc = _mm512_add_epi64(acc, prod);
            }

            // Horizontal sum of 8 int64 in acc
            alignas(64) int64_t tmp[8];
            _mm512_store_si512((__m512i*)tmp, acc);
            int64_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];

            // Remainder
            for (; k < K; ++k) sum += (int64_t)arow[k] * xdata[k];

            ydata[i] = sum;
        }
    });

    return y;
}

torch::Tensor matmul_i32_to_i64(torch::Tensor A, torch::Tensor B) {
#ifndef __AVX512F__
#error "This file must be compiled with AVX-512 enabled."
#endif
    TORCH_CHECK(A.device().is_cpu() && B.device().is_cpu(), "CPU tensors only");
    TORCH_CHECK(A.scalar_type() == at::kInt && B.scalar_type() == at::kInt, "int32 only");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A[M,K], B[K,N]");
    TORCH_CHECK(A.size(1) == B.size(0), "shape mismatch");

    auto Ac = A.contiguous();
    auto Bc = B.contiguous();
    const int64_t M = Ac.size(0), K = Ac.size(1), N = Bc.size(1);

    auto C = torch::empty({M, N}, torch::dtype(torch::kInt64).device(torch::kCPU));
    const int32_t* Adata = Ac.data_ptr<int32_t>();
    const int32_t* Bdata = Bc.data_ptr<int32_t>();
    int64_t* Cdata = C.data_ptr<int64_t>();

    const int step = 8; // process 8 int32 → int64 per loop

    at::parallel_for(0, M, 0, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t* arow = Adata + i * K;
            for (int64_t j = 0; j < N; ++j) {
                const int32_t* bcol = Bdata + j; // column-major access via stride
                __m512i acc = _mm512_setzero_si512();
                int64_t k = 0;

                for (; k + step <= K; k += step) {
                    __m256i va32 = _mm256_loadu_si256((__m256i*)(arow + k));
                    int32_t btmp[step];
                    for (int t = 0; t < step; ++t)
                        btmp[t] = bcol[(k + t) * N];
                    __m256i vb32 = _mm256_loadu_si256((__m256i*)btmp);

                    __m512i va64 = _mm512_cvtepi32_epi64(va32);
                    __m512i vb64 = _mm512_cvtepi32_epi64(vb32);
                    __m512i prod = _mm512_mullo_epi64(va64, vb64);
                    acc = _mm512_add_epi64(acc, prod);
                }

                alignas(64) int64_t tmp[step];
                _mm512_store_si512((__m512i*)tmp, acc);
                int64_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];

                for (; k < K; ++k)
                    sum += (int64_t)arow[k] * bcol[k * N];

                Cdata[i * N + j] = sum;
            }
        }
    });

    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matvec_i32", &matvec_i32, "AVX-512 int32 matvec (CPU)");
    m.def("matmul_i32", &matmul_i32, "AVX-512 int32 matmul (CPU)");
    m.def("matvec_i32_to_i64", &matvec_i32_to_i64, "AVX-512 int32 -> int64 matvec (CPU)");
    m.def("matmul_i32_to_i64", &matmul_i32_to_i64, "AVX-512 int32 -> int64 matmul (CPU)");
}
