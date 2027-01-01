#ifdef CPU_QUANTS_VARIANT


#define CPU_QUANTS_JOIN2(a, b) a##b
#define CPU_QUANTS_JOIN(a, b) CPU_QUANTS_JOIN2(a, b)
#define CPU_QUANTS_SUFFIX CPU_QUANTS_JOIN(__, CPU_QUANTS_VARIANT)
#define CPU_QUANTS_RENAME(x) CPU_QUANTS_JOIN(x, CPU_QUANTS_SUFFIX)

#define dequant_bf16_row CPU_QUANTS_RENAME(dequant_bf16_row)
#define dequant_f16_row CPU_QUANTS_RENAME(dequant_f16_row)
#define dequant_iq3_s_row CPU_QUANTS_RENAME(dequant_iq3_s_row)
#define dequant_iq4_nl_row CPU_QUANTS_RENAME(dequant_iq4_nl_row)
#define dequant_q4_0_row CPU_QUANTS_RENAME(dequant_q4_0_row)
#define dequant_q4_1_row CPU_QUANTS_RENAME(dequant_q4_1_row)
#define dequant_q5_0_row CPU_QUANTS_RENAME(dequant_q5_0_row)
#define dequant_q5_1_row CPU_QUANTS_RENAME(dequant_q5_1_row)
#define dot_f32 CPU_QUANTS_RENAME(dot_f32)
#define matmul_bf16_f32 CPU_QUANTS_RENAME(matmul_bf16_f32)
#define matmul_bf16_f32_batch CPU_QUANTS_RENAME(matmul_bf16_f32_batch)
#define matmul_bf16_f32_repacked_batch CPU_QUANTS_RENAME(matmul_bf16_f32_repacked_batch)
#define matmul_f16_f32 CPU_QUANTS_RENAME(matmul_f16_f32)
#define matmul_f16_f32_batch CPU_QUANTS_RENAME(matmul_f16_f32_batch)
#define matmul_f16_f32_repacked_batch CPU_QUANTS_RENAME(matmul_f16_f32_repacked_batch)
#define matmul_f32_f32 CPU_QUANTS_RENAME(matmul_f32_f32)
#define matmul_f32_f32_batch CPU_QUANTS_RENAME(matmul_f32_f32_batch)
#define matmul_f32_f32_repacked_batch CPU_QUANTS_RENAME(matmul_f32_f32_repacked_batch)
#define matmul_generic_f32 CPU_QUANTS_RENAME(matmul_generic_f32)
#define matmul_iq2_s_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_s_q8_k_qonly_f32)
#define matmul_iq2_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_s_repacked_q8_k_qonly_f32)
#define matmul_iq2_xxs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_xxs_q8_k_qonly_f32)
#define matmul_iq2_xxs_repacked_q8_k_qonly_f32                                                     \
	CPU_QUANTS_RENAME(matmul_iq2_xxs_repacked_q8_k_qonly_f32)
#define matmul_iq3_s_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_s_q8_k_qonly_f32)
#define matmul_iq3_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_s_repacked_q8_k_qonly_f32)
#define matmul_iq3_xxs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_xxs_q8_k_qonly_f32)
#define matmul_iq3_xxs_repacked_q8_k_qonly_f32                                                     \
	CPU_QUANTS_RENAME(matmul_iq3_xxs_repacked_q8_k_qonly_f32)
#define matmul_iq4_nl_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_nl_q8_qonly_f32)
#define matmul_iq4_nl_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_nl_repacked_q8_qonly_f32)
#define matmul_iq4_xs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_xs_q8_k_qonly_f32)
#define matmul_iq4_xs_repacked_q8_k_qonly_f32                                                      \
	CPU_QUANTS_RENAME(matmul_iq4_xs_repacked_q8_k_qonly_f32)
#define matmul_q3_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q3_k_q8_k_qonly_f32)
#define matmul_q3_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q3_k_repacked_q8_k_qonly_f32)
#define matmul_q4_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_0_repacked_q8_qonly_f32)
#define matmul_q4_1_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_1_q8_qonly_f32)
#define matmul_q4_1_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q4_1_repacked_q8_f32)
#define matmul_q4_1_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_1_repacked_q8_qonly_f32)
#define matmul_q4_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_k_q8_k_qonly_f32)
#define matmul_q4_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_k_repacked_q8_k_qonly_f32)
#define matmul_q4_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_q8_qonly_f32)
#define matmul_q5_0_q8_f32 CPU_QUANTS_RENAME(matmul_q5_0_q8_f32)
#define matmul_q5_0_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_0_q8_qonly_f32)
#define matmul_q5_0_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q5_0_repacked_q8_f32)
#define matmul_q5_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_0_repacked_q8_qonly_f32)
#define matmul_q5_1_q8_f32 CPU_QUANTS_RENAME(matmul_q5_1_q8_f32)
#define matmul_q5_1_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_1_q8_qonly_f32)
#define matmul_q5_1_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q5_1_repacked_q8_f32)
#define matmul_q5_1_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_1_repacked_q8_qonly_f32)
#define matmul_q5_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_k_q8_k_qonly_f32)
#define matmul_q5_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_k_repacked_q8_k_qonly_f32)
#define matmul_q6_k_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q6_k_q8_qonly_f32)
#define matmul_q6_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q6_k_repacked_q8_k_qonly_f32)
#define matmul_q8_0_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q8_0_q8_qonly_f32)
#define matmul_q8_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q8_0_repacked_q8_qonly_f32)
#define moe_activate_gelu CPU_QUANTS_RENAME(moe_activate_gelu)
#define moe_activate_silu CPU_QUANTS_RENAME(moe_activate_silu)
#define quantize_q8_0 CPU_QUANTS_RENAME(quantize_q8_0)
#define quantize_q8_1 CPU_QUANTS_RENAME(quantize_q8_1)
#define quantize_q8_k CPU_QUANTS_RENAME(quantize_q8_k)
#define rmsnorm CPU_QUANTS_RENAME(rmsnorm)
#define rmsnorm_noweight CPU_QUANTS_RENAME(rmsnorm_noweight)
#define rmsnorm_per_head CPU_QUANTS_RENAME(rmsnorm_per_head)
#define softmax_masked CPU_QUANTS_RENAME(softmax_masked)

#define matmul_q2_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q2_k_repacked_q8_k_qonly_f32)
#define matmul_iq2_xs_repacked_q8_k_qonly_f32                                                      \
	CPU_QUANTS_RENAME(matmul_iq2_xs_repacked_q8_k_qonly_f32)
#define matmul_iq1_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq1_s_repacked_q8_k_qonly_f32)
#define matmul_iq1_m_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq1_m_repacked_q8_k_qonly_f32)
#define matmul_tq1_0_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_tq1_0_repacked_q8_k_qonly_f32)
#define matmul_tq2_0_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_tq2_0_repacked_q8_k_qonly_f32)
#define matmul_q1_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q1_0_repacked_q8_qonly_f32)
#define matmul_q2_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q2_0_repacked_q8_qonly_f32)

#include "backend/cpu/x86_64/quants.h"
#include "common.h"
#include "threadpool.h"

#include <stdint.h>
#include <string.h>

#define MR 8


static inline void	  q5_0_unpack(const q5_0_block *b, __m128i *lo, __m128i *hi);
static inline void	  q5_1_unpack(const q5_1_block *b, __m128i *lo, __m128i *hi);
static inline int32_t q5_dot(__m128i lo, __m128i hi, __m256i xq);
static inline void	  q4k_block_dot(const q4_k_block *b, const q8_k_block *xb, int32_t *sumi_out,
									int32_t *summ_out);
static inline void	  q5k_block_dot(const q5_k_block *b, const q8_k_block *xb, int32_t *sumi_out,
									int32_t *summ_out);
static inline void	  q6_k_unpack_ymm(const uint8_t *restrict ql, const uint8_t *restrict qh,
									  __m256i out[8]);
static inline int32_t q6k_dot_ymm(const __m256i a[8], const __m256i xv[8], const int8_t *sc);
static inline int32_t iq3s_block_dot(const iq3s_block *restrict b, const int8_t *restrict q8);

static inline float mk_x86_q4_0_acc(const void *wb, const void *xb, float acc) {
	const q4_0_block *b	   = wb;
	const q8_0_block *x	   = xb;
	const __m128i	  q	   = _mm_loadu_si128((const __m128i *)(b->qs));
	const __m128i	  lo_u = _mm_and_si128(q, _mm_set1_epi8(0x0F));
	const __m128i	  hi_u = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
	const __m128i	  lo   = _mm_sub_epi8(lo_u, _mm_set1_epi8(8));
	const __m128i	  hi   = _mm_sub_epi8(hi_u, _mm_set1_epi8(8));
	const __m256i	  q32  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	const __m256i	  xq32 = _mm256_loadu_si256((const __m256i *)(x->qs));
	const int32_t	  sumi = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)sumi, acc);
}

static inline float mk_x86_q4_1_acc(const void *wb, const void *xb, float acc) {
	const q4_1_block *b	   = wb;
	const q8_1_block *x	   = xb;
	const __m128i	  q	   = _mm_loadu_si128((const __m128i *)(b->qs));
	const __m128i	  lo   = _mm_and_si128(q, _mm_set1_epi8(0x0F));
	const __m128i	  hi   = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
	const __m256i	  q32  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	const __m256i	  xq32 = _mm256_loadu_si256((const __m256i *)(x->qs));
	const int32_t	  sumi = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32));
	acc					   = fmaf(f16_to_f32_fast(b->m), f16_to_f32_fast(x->s), acc);
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)sumi, acc);
}

static inline float mk_x86_q5_0_acc(const void *wb, const void *xb, float acc) {
	const q5_0_block *b = wb;
	const q8_0_block *x = xb;
	__m128i			  lo, hi;
	q5_0_unpack(b, &lo, &hi);
	const __m256i xq32 = _mm256_loadu_si256((const __m256i *)(x->qs));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)q5_dot(lo, hi, xq32), acc);
}

static inline float mk_x86_q5_1_acc(const void *wb, const void *xb, float acc) {
	const q5_1_block *b = wb;
	const q8_1_block *x = xb;
	__m128i			  lo, hi;
	q5_1_unpack(b, &lo, &hi);
	const __m256i xq32 = _mm256_loadu_si256((const __m256i *)(x->qs));
	acc				   = fmaf(f16_to_f32_fast(b->m), f16_to_f32_fast(x->s), acc);
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)q5_dot(lo, hi, xq32), acc);
}

static inline float mk_x86_q8_0_acc(const void *wb, const void *xb, float acc) {
	const q8_0_block *b	   = wb;
	const q8_0_block *x	   = xb;
	const __m256i	  q32  = _mm256_loadu_si256((const __m256i *)(b->qs));
	const __m256i	  xq32 = _mm256_loadu_si256((const __m256i *)(x->qs));
	const int32_t	  sumi = vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(q32, xq32));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)sumi, acc);
}

static inline float mk_x86_iq4_nl_acc(const void *wb, const void *xb, float acc) {
	const iq4_nl_block *b		  = wb;
	const q8_0_block   *x		  = xb;
	const __m128i		kvalues_u = _mm_loadu_si128((const __m128i *)(kvalues_iq4nl));
	const __m128i		lo_mask	  = _mm_set1_epi8(0x0F);
	const __m128i		q		  = _mm_loadu_si128((const __m128i *)(b->qs));
	const __m128i		lo_idx	  = _mm_and_si128(q, lo_mask);
	const __m128i		hi_idx	  = _mm_and_si128(_mm_srli_epi16(q, 4), lo_mask);
	const __m128i		lo		  = _mm_shuffle_epi8(kvalues_u, lo_idx);
	const __m128i		hi		  = _mm_shuffle_epi8(kvalues_u, hi_idx);
	const __m256i		q32		  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	const __m256i		xq32	  = _mm256_loadu_si256((const __m256i *)(x->qs));
	const int32_t		sumi	  = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)sumi, acc);
}

static inline float mk_x86_q4_k_acc(const void *wb, const void *xb, float acc) {
	const q4_k_block *b = wb;
	const q8_k_block *x = xb;
	int32_t			  sumi, summ;
	q4k_block_dot(b, x, &sumi, &summ);
	const float d	 = f16_to_f32_fast(b->d);
	const float dmin = f16_to_f32_fast(b->dmin);
	return fmaf(x->d, fmaf(d, (float)sumi, -(dmin * (float)summ)), acc);
}

static inline float mk_x86_q5_k_acc(const void *wb, const void *xb, float acc) {
	const q5_k_block *b = wb;
	const q8_k_block *x = xb;
	int32_t			  sumi, summ;
	q5k_block_dot(b, x, &sumi, &summ);
	const float d	 = f16_to_f32_fast(b->d);
	const float dmin = f16_to_f32_fast(b->dmin);
	return fmaf(x->d, fmaf(d, (float)sumi, -(dmin * (float)summ)), acc);
}

static inline float mk_x86_q6_k_acc(const void *wb, const void *xb, float acc) {
	const q6_k_block *b = wb;
	const q8_k_block *x = xb;
	__m256i			  ay[8];
	__m256i			  xv[8];
	q6_k_unpack_ymm(b->ql, b->qh, ay);
	for (int j = 0; j < 8; j++)
		xv[j] = _mm256_loadu_si256((const __m256i *)(x->qs + j * 32));
	return fmaf(f16_to_f32_fast(b->d) * x->d, (float)q6k_dot_ymm(ay, xv, b->scales), acc);
}

static inline float mk_x86_iq3_s_acc(const void *wb, const void *xb, float acc) {
	const iq3s_block *b = wb;
	const q8_k_block *x = xb;
	return fmaf(f16_to_f32_fast(b->d) * x->d, (float)iq3s_block_dot(b, x->qs), acc);
}

static uint8_t iq3s_sign_pattern_internal[256][8];
#define iq3s_sign_pattern iq3s_sign_pattern_internal

static inline __m128i iq_flip8_u64(uint64_t g, uint8_t signs) {
	__m128i gv = _mm_cvtsi64_si128((long long)g);
	__m128i m  = _mm_loadl_epi64((const __m128i *)iq3s_sign_pattern[signs]);
	return _mm_sub_epi8(_mm_xor_si128(gv, m), m);
}

static inline int32_t iq_dot16_avx2(const int8_t *vals, const int8_t *q8) {
	__m128i v  = _mm_loadu_si128((const __m128i *)vals);
	__m128i q  = _mm_loadu_si128((const __m128i *)q8);
	__m256i vv = _mm256_inserti128_si256(_mm256_setzero_si256(), v, 0);
	__m256i qq = _mm256_inserti128_si256(_mm256_setzero_si256(), q, 0);
	return vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(vv, qq));
}

static inline int32_t iq_dot32_avx2(const int8_t *vals, const int8_t *q8) {
	__m256i v = _mm256_loadu_si256((const __m256i *)vals);
	__m256i q = _mm256_loadu_si256((const __m256i *)q8);
	return vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(v, q));
}

static inline int32_t iq_dot32_dual16_avx2(const int8_t *vals, const int8_t *q8, int m0, int m1) {
	__m256i v  = _mm256_loadu_si256((const __m256i *)vals);
	__m256i q  = _mm256_loadu_si256((const __m256i *)q8);
	__m256i d  = dotprod_s8_s8_i32_noclamp(v, q);
	__m256i sc = _mm256_setr_epi32(m0, m0, m0, m0, m1, m1, m1, m1);
	return vreduce_add_epi32(_mm256_mullo_epi32(d, sc));
}

static inline __m256i iq_pack16(__m128i lo, __m128i hi) {
	return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static int32_t iq2_xxs_block_tot(const void *b_, const int8_t *restrict q8) {
	const iq2_xxs_block *b	 = b_;
	const uint8_t		*qs	 = (const uint8_t *)b->qs;
	int32_t				 tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint32_t aux[2];
		memcpy(aux, qs + (8 * ib), 8);
		const uint8_t *a  = (const uint8_t *)aux;
		uint32_t	   s  = aux[1];
		__m256i		   wv = iq_pack16(
			_mm_unpacklo_epi64(
				iq_flip8_u64(ggml_iq2xxs_grid[a[0]], ggml_ksigns_iq2xs[s & 127]),
				iq_flip8_u64(ggml_iq2xxs_grid[a[1]], ggml_ksigns_iq2xs[(s >> 7) & 127])),
			_mm_unpacklo_epi64(
				iq_flip8_u64(ggml_iq2xxs_grid[a[2]], ggml_ksigns_iq2xs[(s >> 14) & 127]),
				iq_flip8_u64(ggml_iq2xxs_grid[a[3]], ggml_ksigns_iq2xs[(s >> 21) & 127])));
		tot += (1 + 2 * (int)(s >> 28)) * iq_dot32_avx2((const int8_t *)&wv, q8 + (ib * 32));
	}
	return tot;
}

static int32_t iq3_xxs_block_tot(const void *b_, const int8_t *restrict q8) {
	const iq3_xxs_block *b	 = b_;
	const uint8_t		*qs	 = b->qs;
	const uint8_t		*ss	 = b->qs + 64;
	int32_t				 tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint32_t saux;
		memcpy(&saux, ss + (4 * ib), 4);
		const uint8_t *q = qs + (8 * ib);
		uint64_t c0 = (uint64_t)ggml_iq3xxs_grid[q[0]] | ((uint64_t)ggml_iq3xxs_grid[q[1]] << 32);
		uint64_t c1 = (uint64_t)ggml_iq3xxs_grid[q[2]] | ((uint64_t)ggml_iq3xxs_grid[q[3]] << 32);
		uint64_t c2 = (uint64_t)ggml_iq3xxs_grid[q[4]] | ((uint64_t)ggml_iq3xxs_grid[q[5]] << 32);
		uint64_t c3 = (uint64_t)ggml_iq3xxs_grid[q[6]] | ((uint64_t)ggml_iq3xxs_grid[q[7]] << 32);
		__m256i	 wv =
			iq_pack16(_mm_unpacklo_epi64(iq_flip8_u64(c0, ggml_ksigns_iq2xs[saux & 127]),
										 iq_flip8_u64(c1, ggml_ksigns_iq2xs[(saux >> 7) & 127])),
					  _mm_unpacklo_epi64(iq_flip8_u64(c2, ggml_ksigns_iq2xs[(saux >> 14) & 127]),
										 iq_flip8_u64(c3, ggml_ksigns_iq2xs[(saux >> 21) & 127])));
		tot += (1 + 2 * (int)(saux >> 28)) * iq_dot32_avx2((const int8_t *)&wv, q8 + (ib * 32));
	}
	return tot;
}

static int32_t iq2_s_block_tot(const void *b_, const int8_t *restrict q8) {
	const iq2_s_block *b	 = b_;
	const uint8_t	  *qs	 = b->qs;
	const uint8_t	  *signs = b->qs + 32;
	const uint8_t	  *qh	 = b->qh;
	int32_t			   tot	 = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint8_t sb	= b->scales[ib];
		__m128i w01 = _mm_unpacklo_epi64(
			iq_flip8_u64(ggml_iq2s_grid[qs[0] | ((qh[ib] << 8) & 0x300)], signs[0]),
			iq_flip8_u64(ggml_iq2s_grid[qs[1] | ((qh[ib] << 6) & 0x300)], signs[1]));
		__m128i w23 = _mm_unpacklo_epi64(
			iq_flip8_u64(ggml_iq2s_grid[qs[2] | ((qh[ib] << 4) & 0x300)], signs[2]),
			iq_flip8_u64(ggml_iq2s_grid[qs[3] | ((qh[ib] << 2) & 0x300)], signs[3]));
		__m256i wv = iq_pack16(w01, w23);
		tot += iq_dot32_dual16_avx2((const int8_t *)&wv, q8 + (ib * 32), 1 + 2 * (sb & 0xf),
									1 + 2 * (sb >> 4));
		qs += 4;
		signs += 4;
	}
	return tot;
}

static int32_t iq4_xs_block_tot(const void *b_, const int8_t *restrict q8) {
	const iq4_xs_block *b	= b_;
	const __m128i		lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
	const __m128i		nib = _mm_set1_epi8(0x0f);
	const uint8_t	   *qs	= b->qs;
	int32_t				tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		int		sl = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
		int		sh = (b->scales_h >> (2 * ib)) & 3;
		int		dl = (sl | (sh << 4)) - 32;
		__m128i q  = _mm_loadu_si128((const __m128i *)(qs + (ib * 16)));
		__m128i w0 = _mm_shuffle_epi8(lut, _mm_and_si128(q, nib));
		__m128i w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), nib));
		__m256i wv = iq_pack16(w0, w1);
		tot += dl * iq_dot32_avx2((const int8_t *)&wv, q8 + (ib * 32));
	}
	return tot;
}

#define MK_X86_ROW_DRIVER(fn, wblk_t, xqblk_t, elems, acc_fn)                                      \
	static void fn(const void *w, const xqblk_t *restrict xq, float *restrict y, int n, int k) {   \
		const int	   bpr		  = k / (elems);                                                   \
		const size_t   row_stride = (size_t)bpr * sizeof(wblk_t);                                  \
		const uint8_t *wb		  = w;                                                             \
		for (int i = 0; i < n; i++) {                                                              \
			const uint8_t *row = wb + ((size_t)i * row_stride);                                    \
			float		   acc = 0.0f;                                                             \
			for (int bi = 0; bi < bpr; bi++)                                                       \
				acc = acc_fn(row + ((size_t)bi * sizeof(wblk_t)), &xq[bi], acc);                   \
			y[i] = acc;                                                                            \
		}                                                                                          \
	}


static void q4_1_repacked_rows_range(const void *w, const q8_1_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k);
static void q5_0_repacked_rows_range(const void *w, const q8_0_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k);
static void q5_1_repacked_rows_range(const void *w, const q8_1_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k);

static void matmul_q8k_repacked_q8_k_f32_generic(
	const void *w, const float *restrict x, float *restrict y, int n, int k, quant_scratch *qs,
	void (*qonly)(const void *, const q8_k_block *, size_t, float *, int, int, int, int));

void matmul_q4_1_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								 int k, quant_scratch *qs);
void matmul_q5_0_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								 int k, quant_scratch *qs);
void matmul_q5_1_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								 int k, quant_scratch *qs);

_Static_assert(MR % 4 == 0, "matmul_iq4_nl_q8_qonly_f32 assumes MR is a multiple of 4");

#define IQ3_S_REPACKED_OFF_D 0
#define IQ3_S_REPACKED_OFF_SCALES (IQ3_S_REPACKED_ROWS * sizeof(uint16_t))
#define IQ3_S_REPACKED_OFF_IDX (IQ3_S_REPACKED_OFF_SCALES + IQ3_S_REPACKED_ROWS * 4)

#define IQ4_NL_REPACKED_GROUP_BYTES                                                                \
	(IQ4_NL_REPACKED_ROWS * sizeof(uint16_t) + IQ4_NL_REPACKED_ROWS * 16)

typedef int32_t (*iq_block_tot_fn)(const void *b, const int8_t *restrict q8);

static inline void *grow_avx_cache(void *old, size_t count, size_t item_size) {
	if (count > SIZE_MAX / item_size)
		oom_abort(SIZE_MAX);
	void *p = xmalloc_aligned(count * item_size, 32);
	xfree(old);
	return p;
}

static inline __m128 loadu_f16x4_to_ps_128(const uint16_t *p) {
	__m128i h = _mm_loadl_epi64((const __m128i *)(p));
	return _mm_cvtph_ps(h);
}

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

#define X86_ZMM_REPACKED 1

static inline __m512i x86_bcast_xq2(__m256i x) {
	return _mm512_inserti64x4(_mm512_castsi256_si512(x), x, 1);
}

static inline __m512i x86_bcast_xq4(__m128i x) {
	return _mm512_broadcast_i32x4(x);
}

static inline int x86_sum128_s8(__m128i v) {
	__m256i e =
		_mm256_add_epi32(_mm256_cvtepi8_epi32(v), _mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
	return vreduce_add_epi32(e);
}

static inline int x86_sum256_s8(__m256i v) {
	return x86_sum128_s8(_mm256_castsi256_si128(v)) + x86_sum128_s8(_mm256_extracti128_si256(v, 1));
}

static inline __m512i x86_shifted_tbl64(__m128i tbl) {
	__m512i t = _mm512_broadcast_i32x4(tbl);
	return _mm512_add_epi8(t, _mm512_set1_epi8(0x80));
}

static inline void x86_nib8_dots4(const uint8_t *qs4, __m512i tbl, __m256i xv, __m512i *dots_lo,
								  __m512i *dots_hi) {
	__m512i qv = _mm512_loadu_si512(qs4);
	__m512i lo = _mm512_shuffle_epi8(tbl, _mm512_and_si512(qv, _mm512_set1_epi8(0x0F)));
	__m512i hi = _mm512_shuffle_epi8(
		tbl, _mm512_and_si512(_mm512_srli_epi16(qv, 4), _mm512_set1_epi8(0x0F)));
	*dots_lo =
		_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, x86_bcast_xq4(_mm256_castsi256_si128(xv)));
	*dots_hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), hi,
								   x86_bcast_xq4(_mm256_extracti128_si256(xv, 1)));
}

static inline void x86_fold_rows4(__m512i acc, __m128i *rows01, __m128i *rows23) {
	__m512i t  = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, 0x4E));
	t		   = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, 0xB1));
	__m128i q0 = _mm512_extracti32x4_epi32(t, 0);
	__m128i q1 = _mm512_extracti32x4_epi32(t, 1);
	__m128i q2 = _mm512_extracti32x4_epi32(t, 2);
	__m128i q3 = _mm512_extracti32x4_epi32(t, 3);
	*rows01	   = _mm_shuffle_epi32(_mm_unpacklo_epi64(q0, q1), 0xD8);
	*rows23	   = _mm_shuffle_epi32(_mm_unpacklo_epi64(q2, q3), 0xD8);
}

static inline void x86_fold_rows2(__m512i acc, __m128i *rows01) {
	__m512i t  = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, 0x4E));
	t		   = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, 0xB1));
	t		   = _mm512_add_epi32(t, _mm512_shuffle_i32x4(t, t, 0xB1));
	__m128i q0 = _mm512_extracti32x4_epi32(t, 0);
	__m128i q2 = _mm512_extracti32x4_epi32(t, 2);
	*rows01	   = _mm_shuffle_epi32(_mm_unpacklo_epi64(q0, q2), 0xD8);
}

#endif

void dequant_iq3_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq3s_block *b = blocks;

	const __m256i mask_vals_all =
		_mm256_setr_epi32(kmask_iq2xs[0], kmask_iq2xs[1], kmask_iq2xs[2], kmask_iq2xs[3],
						  kmask_iq2xs[4], kmask_iq2xs[5], kmask_iq2xs[6], kmask_iq2xs[7]);
	const __m256i zero = _mm256_setzero_si256();

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d	 = f16_to_f32_fast(b[bi].d);
		const uint8_t *qs	 = b[bi].qs;
		const uint8_t *qh	 = b[bi].qh;
		const uint8_t *signs = b[bi].signs;
		float		  *y	 = dst + (bi * 256);

		for (int ib32 = 0; ib32 < 8; ib32 += 2) {
			const uint8_t scales_byte = b[bi].scales[ib32 / 2];
			const float	  db1		  = d * (1.0f + (2.0f * (scales_byte & 0xf)));
			const float	  db2		  = d * (1.0f + (2.0f * (scales_byte >> 4)));

			__m256 db1_vec = _mm256_set1_ps(db1);
			__m256 db2_vec = _mm256_set1_ps(db2);
			__m256 neg_db1 = _mm256_sub_ps(_mm256_setzero_ps(), db1_vec);
			__m256 neg_db2 = _mm256_sub_ps(_mm256_setzero_ps(), db2_vec);

			uint8_t qh0 = qh[0];
			uint8_t qh1 = qh[1];

			for (int l = 0; l < 4; l++) {
				uint8_t	 q0	  = qs[2 * l];
				uint8_t	 q1	  = qs[(2 * l) + 1];
				uint32_t idx0 = q0 | ((qh0 << (8 - (2 * l))) & 256);
				uint32_t idx1 = q1 | ((qh0 << (7 - (2 * l))) & 256);

				uint32_t g0 = ggml_iq3s_grid[idx0];
				uint32_t g1 = ggml_iq3s_grid[idx1];

				uint8_t bytes[8];
				memcpy(bytes, &g0, 4);
				memcpy(bytes + 4, &g1, 4);
				__m256i grid_i = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bytes)));
				__m256	grid_f = _mm256_cvtepi32_ps(grid_i);

				__m256i sign_vec  = _mm256_set1_epi32(signs[l]);
				__m256i test	  = _mm256_and_si256(sign_vec, mask_vals_all);
				__m256i msk		  = _mm256_cmpgt_epi32(test, zero);
				__m256	signed_db = _mm256_blendv_ps(db1_vec, neg_db1, _mm256_castsi256_ps(msk));

				_mm256_storeu_ps(y, _mm256_mul_ps(signed_db, grid_f));
				y += 8;
			}
			qs += 8;
			signs += 4;

			for (int l = 0; l < 4; l++) {
				uint8_t	 q0	  = qs[2 * l];
				uint8_t	 q1	  = qs[(2 * l) + 1];
				uint32_t idx0 = q0 | ((qh1 << (8 - (2 * l))) & 256);
				uint32_t idx1 = q1 | ((qh1 << (7 - (2 * l))) & 256);

				uint32_t g0 = ggml_iq3s_grid[idx0];
				uint32_t g1 = ggml_iq3s_grid[idx1];

				uint8_t bytes[8];
				memcpy(bytes, &g0, 4);
				memcpy(bytes + 4, &g1, 4);
				__m256i grid_i = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(bytes)));
				__m256	grid_f = _mm256_cvtepi32_ps(grid_i);

				__m256i sign_vec  = _mm256_set1_epi32(signs[l]);
				__m256i test	  = _mm256_and_si256(sign_vec, mask_vals_all);
				__m256i msk		  = _mm256_cmpgt_epi32(test, zero);
				__m256	signed_db = _mm256_blendv_ps(db2_vec, neg_db2, _mm256_castsi256_ps(msk));

				_mm256_storeu_ps(y, _mm256_mul_ps(signed_db, grid_f));
				y += 8;
			}
			qh += 2;
			qs += 8;
			signs += 4;
		}
	}
}

static inline __m256i iq3_s_repacked_unpack_group(const uint8_t *idx_ptr, __m256i tbl) {
	__m128i packed = _mm_loadu_si128((const __m128i *)(idx_ptr));
	__m128i lo	   = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
	__m128i hi	   = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0F));
	__m256i nib	   = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	return _mm256_shuffle_epi8(tbl, nib);
}

static void matmul_iq3_s_repacked_q8_k_qonly_f32_row(const void *w, const q8_k_block *restrict xq,
													 float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 256;
	const size_t   row_stride	  = (size_t)blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
	const uint8_t *Wb			  = w;
	__m256i		   tbl =
		_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq3_s_repacked_decode)));
	int i = 0;

	for (; i + 8 <= n; i += 8) {
		__m128 acc0 = _mm_setzero_ps();
		__m128 acc1 = _mm_setzero_ps();

		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const q8_k_block *restrict yb = &xq[bi];
			const float d_xq			  = yb->d;
			const int8_t *restrict q8	  = yb->qs;

			const uint8_t *blk = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;

			if (bi + 2 < blocks_per_row)
				__builtin_prefetch(blk + IQ3_S_REPACKED_GROUP_BYTES, 0, 1);

			const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
			const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
			const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

			int32_t sumi_lane[8];
			float	d_w[8];

			for (int r = 0; r < 8; r++) {
				d_w[r]				  = f16_to_f32_fast(d_ptr[r]);
				const uint8_t *scales = scales_all + (size_t)r * 4;
				const uint8_t *idx	  = idx_all + (size_t)r * 128;

				__m256i acc = _mm256_setzero_si256();

				for (int g = 0; g < 8; g += 2) {
					uint8_t sb	= scales[g / 2];
					int32_t sc0 = 1 + 2 * (sb & 0xf);
					int32_t sc1 = 1 + 2 * (sb >> 4);

					__m256i d0 = iq3_s_repacked_unpack_group(idx + g * 16, tbl);
					__m256i d1 = iq3_s_repacked_unpack_group(idx + (g + 1) * 16, tbl);

					const int8_t *restrict qg0 = q8 + g * 32;
					const int8_t *restrict qg1 = q8 + (g + 1) * 32;

					acc = _mm256_add_epi32(
						acc, _mm256_mullo_epi32(dotprod_s8_s8_i32_noclamp(
													d0, _mm256_loadu_si256((const __m256i *)(qg0))),
												_mm256_set1_epi32(sc0)));
					acc = _mm256_add_epi32(
						acc, _mm256_mullo_epi32(dotprod_s8_s8_i32_noclamp(
													d1, _mm256_loadu_si256((const __m256i *)(qg1))),
												_mm256_set1_epi32(sc1)));
				}
				sumi_lane[r] = vreduce_add_epi32(acc);
			}

			__m128 sumi0  = _mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *)(sumi_lane)));
			__m128 sumi1  = _mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *)(sumi_lane + 4)));
			__m128 d_w0	  = _mm_loadu_ps(d_w);
			__m128 d_w1	  = _mm_loadu_ps(d_w + 4);
			__m128 d_xq_v = _mm_set1_ps(d_xq);

			acc0 = _mm_fmadd_ps(sumi0, _mm_mul_ps(d_w0, d_xq_v), acc0);
			acc1 = _mm_fmadd_ps(sumi1, _mm_mul_ps(d_w1, d_xq_v), acc1);
		}

		float tmp0[4], tmp1[4];
		_mm_storeu_ps(tmp0, acc0);
		_mm_storeu_ps(tmp1, acc1);
		for (int r = 0; r < 4; r++) {
			y[i + r]	 = tmp0[r];
			y[i + 4 + r] = tmp1[r];
		}
	}

	for (; i < n; i++) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		float		   sumf	 = 0.0f;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const q8_k_block *restrict yb = &xq[bi];
			const float d_xq			  = yb->d;
			const int8_t *restrict q8	  = yb->qs;

			const uint8_t  *blk		   = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
			const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
			const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
			const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

			float		   d_w	  = f16_to_f32_fast(d_ptr[i % 8]);
			const uint8_t *scales = scales_all + (size_t)(i % 8) * 4;
			const uint8_t *idx	  = idx_all + (size_t)(i % 8) * 128;

			__m256i acc = _mm256_setzero_si256();

			for (int g = 0; g < 8; g += 2) {
				uint8_t sb	= scales[g / 2];
				int32_t sc0 = 1 + 2 * (sb & 0xf);
				int32_t sc1 = 1 + 2 * (sb >> 4);

				__m256i d0 = iq3_s_repacked_unpack_group(idx + g * 16, tbl);
				__m256i d1 = iq3_s_repacked_unpack_group(idx + (g + 1) * 16, tbl);

				const int8_t *restrict qg0 = q8 + g * 32;
				const int8_t *restrict qg1 = q8 + (g + 1) * 32;

				acc = _mm256_add_epi32(
					acc, _mm256_mullo_epi32(dotprod_s8_s8_i32_noclamp(
												d0, _mm256_loadu_si256((const __m256i *)(qg0))),
											_mm256_set1_epi32(sc0)));
				acc = _mm256_add_epi32(
					acc, _mm256_mullo_epi32(dotprod_s8_s8_i32_noclamp(
												d1, _mm256_loadu_si256((const __m256i *)(qg1))),
											_mm256_set1_epi32(sc1)));
			}

			sumf = fmaf(d_w * d_xq, (float)vreduce_add_epi32(acc), sumf);
		}
		y[i] = sumf;
	}
}

#define NR_IQ3S_REPACKED 4
void matmul_iq3_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	const int	   blocks_per_row = k / 256;
	const size_t   row_stride	  = (size_t)blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
	const uint8_t *Wb			  = w;
	__m256i		   tbl =
		_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq3_s_repacked_decode)));
	int i = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		int			   t	 = 0;

		for (; t + NR_IQ3S_REPACKED <= m; t += NR_IQ3S_REPACKED) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_k_block *xrow[NR_IQ3S_REPACKED];

			for (int c = 0; c < NR_IQ3S_REPACKED; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
				if (bi + 1 < blocks_per_row)
					__builtin_prefetch(blk + IQ3_S_REPACKED_GROUP_BYTES, 0, 1);

				const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
				const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
				const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

				float	d_w[MR];
				__m256i decoded[MR][8];
				int32_t sc0[MR][4], sc1[MR][4];

				for (int r = 0; r < MR; r++) {
					d_w[r]				  = f16_to_f32_fast(d_ptr[r]);
					const uint8_t *scales = scales_all + (size_t)r * 4;
					const uint8_t *idx	  = idx_all + (size_t)r * 128;

					for (int g = 0; g < 8; g += 2) {
						uint8_t sb	  = scales[g / 2];
						sc0[r][g / 2] = 1 + 2 * (sb & 0xf);
						sc1[r][g / 2] = 1 + 2 * (sb >> 4);

						decoded[r][g]	  = iq3_s_repacked_unpack_group(idx + g * 16, tbl);
						decoded[r][g + 1] = iq3_s_repacked_unpack_group(idx + (g + 1) * 16, tbl);
					}
				}

				float xd[NR_IQ3S_REPACKED];
				const int8_t *restrict q8p[NR_IQ3S_REPACKED];
				for (int c = 0; c < NR_IQ3S_REPACKED; c++) {
					xd[c]  = xrow[c][bi].d;
					q8p[c] = xrow[c][bi].qs;
				}
				__m128 xd_vec = _mm_loadu_ps(xd);

				for (int r = 0; r < MR; r++) {
					__m256i acc[4];
					for (int c = 0; c < 4; c++)
						acc[c] = _mm256_setzero_si256();

					for (int g = 0; g < 8; g += 2) {
						const __m256i c0   = decoded[r][g];
						const __m256i c1   = decoded[r][g + 1];
						const int	  sc0v = sc0[r][g / 2];
						const int	  sc1v = sc1[r][g / 2];

						for (int c = 0; c < 4; c++) {
							const int8_t *restrict qg0 = q8p[c] + g * 32;
							const int8_t *restrict qg1 = q8p[c] + (g + 1) * 32;
							acc[c]					   = _mm256_add_epi32(
								acc[c], _mm256_mullo_epi32(
											dotprod_s8_s8_i32_noclamp(
												c0, _mm256_loadu_si256((const __m256i *)(qg0))),
											_mm256_set1_epi32(sc0v)));
							acc[c] = _mm256_add_epi32(
								acc[c], _mm256_mullo_epi32(
											dotprod_s8_s8_i32_noclamp(
												c1, _mm256_loadu_si256((const __m256i *)(qg1))),
											_mm256_set1_epi32(sc1v)));
						}
					}

					int32_t total_arr[4];
					for (int c = 0; c < 4; c++)
						total_arr[c] = vreduce_add_epi32(acc[c]);

					const __m128i total4  = _mm_loadu_si128((const __m128i *)total_arr);
					__m128		  total4f = _mm_cvtepi32_ps(total4);
					__m128		  dw	  = _mm_set1_ps(d_w[r]);
					acc_row[r] = _mm_fmadd_ps(total4f, _mm_mul_ps(dw, xd_vec), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR_IQ3S_REPACKED; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			 *yrow = y + ((size_t)t * y_row_stride) + i;
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(group, xrow, yrow, MR, k);
		}
	}

	for (; i < n; i++) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			 *yrow = y + ((size_t)t * y_row_stride) + i;
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(group, xrow, yrow, 1, k);
		}
	}
}
#undef NR_IQ3S_REPACKED

static uint8_t iq3s_sign_pattern[256][8];

static void __attribute__((constructor)) iq3s_sign_pattern_init(void) {
	for (int byte = 0; byte < 256; byte++) {
		for (int j = 0; j < 8; j++) {
			iq3s_sign_pattern[byte][j] = (byte & (1 << j)) ? 0xFF : 0x00;
		}
	}
}

static inline __m128i iq3s_flip8(uint8_t q0, uint8_t q1, uint8_t qh, uint8_t sign_byte, int sh0,
								 int sh1) {
	uint32_t idx0 = q0 | ((qh << sh0) & 256);
	uint32_t idx1 = q1 | ((qh << sh1) & 256);

	uint32_t g0 = ggml_iq3s_grid[idx0];
	uint32_t g1 = ggml_iq3s_grid[idx1];

	uint8_t gr[8];
	memcpy(gr, &g0, 4);
	memcpy(gr + 4, &g1, 4);

	const uint8_t *nm = iq3s_sign_pattern[sign_byte];
	uint8_t		   out[8];
	for (int j = 0; j < 8; j++)
		out[j] = (uint8_t)((gr[j] ^ nm[j]) - nm[j]);

	return _mm_loadl_epi64((const __m128i *)(out));
}

static inline int32_t iq3s_block_dot(const iq3s_block *restrict b, const int8_t *restrict q8) {
	const uint8_t *restrict qs	  = b->qs;
	const uint8_t *restrict qh	  = b->qh;
	const uint8_t *restrict signs = b->signs;

	__m128i decoded[16];

	{
		const uint8_t *restrict qs_p	= qs;
		const uint8_t *restrict qh_p	= qh;
		const uint8_t *restrict signs_p = signs;

		for (int ib32 = 0; ib32 < 8; ib32 += 2) {
			const uint8_t qh0 = qh_p[0];
			const uint8_t qh1 = qh_p[1];
			const int	  vi  = ib32 * 2;

			const __m128i f00 = iq3s_flip8(qs_p[0], qs_p[1], qh0, signs_p[0], 8, 7);
			const __m128i f01 = iq3s_flip8(qs_p[2], qs_p[3], qh0, signs_p[1], 6, 5);
			const __m128i f02 = iq3s_flip8(qs_p[4], qs_p[5], qh0, signs_p[2], 4, 3);
			const __m128i f03 = iq3s_flip8(qs_p[6], qs_p[7], qh0, signs_p[3], 2, 1);
			const __m128i f10 = iq3s_flip8(qs_p[8], qs_p[9], qh1, signs_p[4], 8, 7);
			const __m128i f11 = iq3s_flip8(qs_p[10], qs_p[11], qh1, signs_p[5], 6, 5);
			const __m128i f12 = iq3s_flip8(qs_p[12], qs_p[13], qh1, signs_p[6], 4, 3);
			const __m128i f13 = iq3s_flip8(qs_p[14], qs_p[15], qh1, signs_p[7], 2, 1);

			decoded[vi + 0] = _mm_unpacklo_epi64(f00, f01);
			decoded[vi + 1] = _mm_unpacklo_epi64(f02, f03);
			decoded[vi + 2] = _mm_unpacklo_epi64(f10, f11);
			decoded[vi + 3] = _mm_unpacklo_epi64(f12, f13);

			qh_p += 2;
			qs_p += 16;
			signs_p += 8;
		}
	}

	__m256i acc = _mm256_setzero_si256();
	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		const int	  g0  = ib32;
		const uint8_t sb  = b->scales[ib32 / 2];
		const int	  sc0 = 1 + (2 * (sb & 0xf));
		const int	  sc1 = 1 + (2 * (sb >> 4));
		const int	  vi  = ib32 * 2;

		const __m128i c00 = decoded[vi + 0];
		const __m128i c01 = decoded[vi + 1];
		const __m128i c10 = decoded[vi + 2];
		const __m128i c11 = decoded[vi + 3];

		__m256i dec0 = _mm256_inserti128_si256(_mm256_castsi128_si256(c00), c01, 1);
		__m256i dec1 = _mm256_inserti128_si256(_mm256_castsi128_si256(c10), c11, 1);

		const int8_t *restrict qg0 = q8 + (g0 * 32);
		const int8_t *restrict qg1 = q8 + ((g0 + 1) * 32);

		acc = _mm256_add_epi32(
			acc, _mm256_mullo_epi32(
					 dotprod_s8_s8_i32_noclamp(dec0, _mm256_loadu_si256((const __m256i *)(qg0))),
					 _mm256_set1_epi32(sc0)));
		acc = _mm256_add_epi32(
			acc, _mm256_mullo_epi32(
					 dotprod_s8_s8_i32_noclamp(dec1, _mm256_loadu_si256((const __m256i *)(qg1))),
					 _mm256_set1_epi32(sc1)));
	}
	return vreduce_add_epi32(acc);
}

MK_X86_ROW_DRIVER(matmul_iq3_s_q8_k_qonly_f32_row, iq3s_block, q8_k_block, 256, mk_x86_iq3_s_acc)

#define NR 4
void matmul_iq3_s_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								 size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								 int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(iq3s_block);
	const iq3s_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				__m128i decoded[MR][16];
				int32_t sc0[MR][4];
				int32_t sc1[MR][4];
				float	d_w[MR];

				for (int r = 0; r < MR; r++) {
					const iq3s_block *restrict b =
						(const iq3s_block *)(row_base[r] + ((size_t)bi * sizeof(iq3s_block)));
					d_w[r] = f16_to_f32_fast(b->d);

					const uint8_t *restrict qs	  = b->qs;
					const uint8_t *restrict qh	  = b->qh;
					const uint8_t *restrict signs = b->signs;

					for (int ib32 = 0; ib32 < 8; ib32 += 2) {
						const uint8_t sb = b->scales[ib32 / 2];
						sc0[r][ib32 / 2] = 1 + (2 * (sb & 0xf));
						sc1[r][ib32 / 2] = 1 + (2 * (sb >> 4));

						const uint8_t qh0 = qh[0];
						const uint8_t qh1 = qh[1];
						const int	  vi  = ib32 * 2;

						const __m128i f00 = iq3s_flip8(qs[0], qs[1], qh0, signs[0], 8, 7);
						const __m128i f01 = iq3s_flip8(qs[2], qs[3], qh0, signs[1], 6, 5);
						const __m128i f02 = iq3s_flip8(qs[4], qs[5], qh0, signs[2], 4, 3);
						const __m128i f03 = iq3s_flip8(qs[6], qs[7], qh0, signs[3], 2, 1);
						const __m128i f10 = iq3s_flip8(qs[8], qs[9], qh1, signs[4], 8, 7);
						const __m128i f11 = iq3s_flip8(qs[10], qs[11], qh1, signs[5], 6, 5);
						const __m128i f12 = iq3s_flip8(qs[12], qs[13], qh1, signs[6], 4, 3);
						const __m128i f13 = iq3s_flip8(qs[14], qs[15], qh1, signs[7], 2, 1);

						decoded[r][vi + 0] = _mm_unpacklo_epi64(f00, f01);
						decoded[r][vi + 1] = _mm_unpacklo_epi64(f02, f03);
						decoded[r][vi + 2] = _mm_unpacklo_epi64(f10, f11);
						decoded[r][vi + 3] = _mm_unpacklo_epi64(f12, f13);

						qh += 2;
						qs += 16;
						signs += 8;
					}
				}

				float xd[NR];
				const int8_t *restrict q8p[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]  = xrow[c][bi].d;
					q8p[c] = xrow[c][bi].qs;
				}
				__m128 xd_vec = _mm_loadu_ps(xd);

				for (int r = 0; r < MR; r++) {
					__m256i acc[4];
					for (int c = 0; c < 4; c++)
						acc[c] = _mm256_setzero_si256();

					for (int ib32 = 0; ib32 < 8; ib32 += 2) {
						const __m128i c00 = decoded[r][(ib32 * 2) + 0];
						const __m128i c01 = decoded[r][(ib32 * 2) + 1];
						const __m128i c10 = decoded[r][(ib32 * 2) + 2];
						const __m128i c11 = decoded[r][(ib32 * 2) + 3];

						__m256i dec0 = _mm256_inserti128_si256(_mm256_castsi128_si256(c00), c01, 1);
						__m256i dec1 = _mm256_inserti128_si256(_mm256_castsi128_si256(c10), c11, 1);

						for (int c = 0; c < 4; c++) {
							const int8_t *restrict qg0 = q8p[c] + (ib32 * 32);
							const int8_t *restrict qg1 = q8p[c] + ((ib32 + 1) * 32);
							acc[c]					   = _mm256_add_epi32(
								acc[c], _mm256_mullo_epi32(
											dotprod_s8_s8_i32_noclamp(
												dec0, _mm256_loadu_si256((const __m256i *)(qg0))),
											_mm256_set1_epi32(sc0[r][ib32 / 2])));
							acc[c] = _mm256_add_epi32(
								acc[c], _mm256_mullo_epi32(
											dotprod_s8_s8_i32_noclamp(
												dec1, _mm256_loadu_si256((const __m256i *)(qg1))),
											_mm256_set1_epi32(sc1[r][ib32 / 2])));
						}
					}

					int32_t total_arr[4];
					for (int c = 0; c < 4; c++)
						total_arr[c] = vreduce_add_epi32(acc[c]);

					const __m128i total4  = _mm_loadu_si128((const __m128i *)total_arr);
					__m128		  total4f = _mm_cvtepi32_ps(total4);
					__m128		  dw	  = _mm_set1_ps(d_w[r]);
					acc_row[r] = _mm_fmadd_ps(total4f, _mm_mul_ps(dw, xd_vec), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_iq3_s_q8_k_qonly_f32_row((const uint8_t *)Wb + ((size_t)i * row_stride),
											xq + ((size_t)t * xq_row_stride_blocks),
											y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const iq3s_block *row =
			(const iq3s_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const iq3s_block *restrict b  = &row[bi];
				const q8_k_block *restrict xb = &xrow[bi];
				const float d				  = f16_to_f32_fast(b->d) * xb->d;
				int32_t		total			  = iq3s_block_dot(b, xb->qs);
				sumf						  = fmaf(d, (float)total, sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}
#undef NR

void dequant_f16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	int				i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256 v = loadu_f16x8_to_ps(s + i);
		_mm256_storeu_ps(dst + i, v);
	}
	for (; i < n; i++)
		dst[i] = f16_to_f32_fast(s[i]);
}

void dequant_bf16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	int				i = 0;
	for (; i + 8 <= n; i += 8) {
		__m128i v  = _mm_loadu_si128((const __m128i *)(s + i));
		__m256i lo = _mm256_cvtepu16_epi32(v);
		__m256i hi = _mm256_slli_epi32(lo, 16);
		_mm256_storeu_ps(dst + i, _mm256_castsi256_ps(hi));
	}
	for (; i < n; i++)
		dst[i] = bf16_to_f32(s[i]);
}

void matmul_generic_f32(const void *w, uint32_t w_type, const float *x, float *y, int n, int k) {
	switch (w_type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_Q8_0_REPACKED:
	case GGML_TYPE_Q4_0_REPACKED:
	case GGML_TYPE_IQ4_NL_REPACKED:
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q4_1_REPACKED:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q5_K:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q5_1:
	case GGML_TYPE_Q5_0_REPACKED:
	case GGML_TYPE_Q5_1_REPACKED:
	case GGML_TYPE_IQ4_XS_REPACKED:
	case GGML_TYPE_IQ3_XXS_REPACKED:
	case GGML_TYPE_IQ2_XXS_REPACKED:
	case GGML_TYPE_IQ2_S_REPACKED:
	case GGML_TYPE_Q4_K_REPACKED:
	case GGML_TYPE_Q5_K_REPACKED:
	case GGML_TYPE_Q6_K_REPACKED:
	case GGML_TYPE_Q3_K_REPACKED:
	case GGML_TYPE_IQ3_S:
	case GGML_TYPE_IQ3_S_REPACKED: {
		static _Thread_local quant_scratch qs = {NULL, 0};
		if (!qs.q8_buf.p)
			tlocal_register((void **)&qs.q8_buf.p);
		switch (w_type) {
		case GGML_TYPE_Q4_0:
			matmul_q4_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q8_0:
			matmul_q8_0_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q8_0_REPACKED:
			matmul_q8_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_0_REPACKED:
			matmul_q4_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_NL_REPACKED:
			matmul_iq4_nl_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_1:
			matmul_q4_1_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_1_REPACKED:
			matmul_q4_1_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_NL:
			matmul_iq4_nl_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q6_K:
			matmul_q6_k_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_K:
			matmul_q4_k_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_K:
			matmul_q5_k_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_0:
			matmul_q5_0_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1:
			matmul_q5_1_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_0_REPACKED:
			matmul_q5_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1_REPACKED:
			matmul_q5_1_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_XS_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_iq4_xs_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_IQ3_XXS_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_iq3_xxs_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_IQ2_XXS_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_iq2_xxs_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_IQ2_S_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_iq2_s_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_Q4_K_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_q4_k_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_Q5_K_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_q5_k_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_Q6_K_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_q6_k_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_Q3_K_REPACKED:
			matmul_q8k_repacked_q8_k_f32_generic(w, x, y, n, k, &qs,
												 matmul_q3_k_repacked_q8_k_qonly_f32);
			break;
		case GGML_TYPE_IQ3_S:
			matmul_iq3_s_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ3_S_REPACKED:
			matmul_iq3_s_repacked_q8_k_f32(w, x, y, n, k, &qs);
			break;
		}
		return;
	}
	case GGML_TYPE_F32:
		matmul_f32_f32(w, x, y, n, k);
		return;
	case GGML_TYPE_F16:
		matmul_f16_f32(w, x, y, n, k);
		return;
	case GGML_TYPE_BF16:
		matmul_bf16_f32(w, x, y, n, k);
		return;
	default:
		break;
	}

	static _Thread_local float *row_buf		= NULL;
	static _Thread_local size_t row_buf_cap = 0;
	if (!row_buf || (size_t)k > row_buf_cap) {
		row_buf		= xrealloc(row_buf, (size_t)k * sizeof(float));
		row_buf_cap = (size_t)k;
		tlocal_register((void **)&row_buf);
	}

	for (int i = 0; i < n; i++) {
		if (dequant_row_any(w_type, w, i, k, row_buf) != OK)
			memset(row_buf, 0, (size_t)k * sizeof(float));
		y[i] = dot_f32(row_buf, x, k);
	}
}

static inline __m256i q8_k_round(__m256 val, __m256i mant, __m256i bias) {
	return _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(val), mant), bias);
}

void quantize_q8_0(const float *x, q8_0_block *dst, int n) {
	int nb = n / 32;
	for (int i = 0; i < nb; i++) {
		__m256 v0	= _mm256_loadu_ps(x);
		__m256 v1	= _mm256_loadu_ps(x + 8);
		__m256 v2	= _mm256_loadu_ps(x + 16);
		__m256 v3	= _mm256_loadu_ps(x + 24);
		__m256 a0	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v0);
		__m256 a1	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v1);
		__m256 a2	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v2);
		__m256 a3	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v3);
		__m256 m	= _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
		float  amax = vreduce_max_ps(m);

		float d	 = amax / 127.0f;
		float id = d > 0 ? 1.0f / d : 0.0f;
		dst[i].d = f32_to_f16(d);

		__m256	id_v = _mm256_set1_ps(id);
		__m256i q0	 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, id_v));
		__m256i q1	 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, id_v));
		__m256i q2	 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, id_v));
		__m256i q3	 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, id_v));

		__m128i n0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
		__m128i n1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
		__m128i n2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
		__m128i n3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
		__m128i b0 = _mm_packs_epi16(n0, n1);
		__m128i b1 = _mm_packs_epi16(n2, n3);
		_mm_storeu_si128((__m128i *)(dst[i].qs), b0);
		_mm_storeu_si128((__m128i *)(dst[i].qs + 16), b1);

		x += 32;
	}
}

void quantize_q8_1(const float *x, void *dst, int n) {
	int			nb = n / 32;
	q8_1_block *y  = dst;
	for (int i = 0; i < nb; i++) {
		__m256 v0	= _mm256_loadu_ps(x);
		__m256 v1	= _mm256_loadu_ps(x + 8);
		__m256 v2	= _mm256_loadu_ps(x + 16);
		__m256 v3	= _mm256_loadu_ps(x + 24);
		__m256 a0	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v0);
		__m256 a1	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v1);
		__m256 a2	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v2);
		__m256 a3	= _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v3);
		__m256 m	= _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
		float  amax = vreduce_max_ps(m);

		float d	 = amax / 127.0f;
		float id = d > 0 ? 1.0f / d : 0.0f;
		y[i].d	 = f32_to_f16(d);

		__m256	id_v = _mm256_set1_ps(id);
		__m256i q0	 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, id_v));
		__m256i q1	 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, id_v));
		__m256i q2	 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, id_v));
		__m256i q3	 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, id_v));

		__m256i s01	  = _mm256_add_epi32(q0, q1);
		__m256i s23	  = _mm256_add_epi32(q2, q3);
		__m256i s_all = _mm256_add_epi32(s01, s23);
		int32_t sum	  = vreduce_add_epi32(s_all);

		__m128i n0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
		__m128i n1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
		__m128i n2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
		__m128i n3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
		__m128i b0 = _mm_packs_epi16(n0, n1);
		__m128i b1 = _mm_packs_epi16(n2, n3);
		_mm_storeu_si128((__m128i *)(y[i].qs), b0);
		_mm_storeu_si128((__m128i *)(y[i].qs + 16), b1);

		if (sum > 127 * 32)
			sum = 127 * 32;
		if (sum < -127 * 32)
			sum = -127 * 32;
		y[i].s = f32_to_f16(d * (float)sum);

		x += 32;
	}
}

void quantize_q8_k(const float *x, q8_k_block *y, int n) {
	int nb = n / 256;
	for (int i = 0; i < nb; i++) {
		float  max	   = 0;
		__m256 amax_v0 = _mm256_setzero_ps();
		__m256 max_v0  = _mm256_setzero_ps();
		__m256 idx_v0  = _mm256_setzero_ps();
		__m256 idx_cur = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
		for (int j = 0; j < 256; j += 8) {
			__m256 v0 = _mm256_loadu_ps(x + j);
			__m256 a0 = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v0);
			__m256 m0 = _mm256_cmp_ps(a0, amax_v0, _CMP_GT_OQ);
			amax_v0	  = _mm256_max_ps(amax_v0, a0);
			max_v0	  = _mm256_blendv_ps(max_v0, v0, m0);
			idx_v0	  = _mm256_blendv_ps(idx_v0, idx_cur, m0);
			idx_cur	  = _mm256_add_ps(idx_cur, _mm256_set1_ps(8.0f));
		}
		float amax_lanes[8] __attribute__((aligned(32)));
		float max_lanes[8] __attribute__((aligned(32)));
		float idx_lanes[8] __attribute__((aligned(32)));
		_mm256_store_ps(amax_lanes, amax_v0);
		_mm256_store_ps(max_lanes, max_v0);
		_mm256_store_ps(idx_lanes, idx_v0);
		float amax = amax_lanes[0];
		float best = idx_lanes[0];
		max		   = max_lanes[0];
		for (int lane = 1; lane < 8; lane++) {
			if (amax_lanes[lane] > amax || (amax_lanes[lane] == amax && idx_lanes[lane] < best)) {
				amax = amax_lanes[lane];
				best = idx_lanes[lane];
				max	 = max_lanes[lane];
			}
		}
		if (!amax) {
			y[i].d = 0;
			memset(y[i].qs, 0, 256);
			memset(y[i].bsums, 0, 16 * sizeof(int16_t));
			x += 256;
			continue;
		}
		float		 iscale = -127.0f / max;
		__m256		 is_v	= _mm256_set1_ps(iscale);
		__m256		 magic	= _mm256_set1_ps(12582912.0f);
		__m256i		 mant	= _mm256_set1_epi32(0x7FFFFF);
		__m256i		 bias	= _mm256_set1_epi32(0x400000);
		int8_t		*qsp	= y[i].qs;
		const float *xp		= x;
		for (int outer = 0; outer < 4; outer++) {
			for (int sub = 0; sub < 4; sub++) {
				__m256	v0	  = _mm256_loadu_ps(xp);
				__m256	v1	  = _mm256_loadu_ps(xp + 8);
				__m256i q0	  = q8_k_round(_mm256_fmadd_ps(is_v, v0, magic), mant, bias);
				__m256i q1	  = q8_k_round(_mm256_fmadd_ps(is_v, v1, magic), mant, bias);
				__m256i lo	  = _mm256_set1_epi32(-127);
				__m256i hi	  = _mm256_set1_epi32(127);
				q0			  = _mm256_max_epi32(_mm256_min_epi32(q0, hi), lo);
				q1			  = _mm256_max_epi32(_mm256_min_epi32(q1, hi), lo);
				__m256i s_all = _mm256_add_epi32(q0, q1);
				int32_t sum	  = vreduce_add_epi32(s_all);
				__m128i n0 =
					_mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
				__m128i n1 =
					_mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
				__m128i b0 = _mm_packs_epi16(n0, n1);
				_mm_storeu_si128((__m128i *)(qsp), b0);
				y[i].bsums[(outer * 4) + sub] = (int16_t)sum;
				qsp += 16;
				xp += 16;
			}
		}
		y[i].d = 1.0f / iscale;
		x += 256;
	}
}

MK_X86_ROW_DRIVER(matmul_q4_q8_qonly_f32_row, q4_0_block, q8_0_block, 32, mk_x86_q4_0_acc)

MK_X86_ROW_DRIVER(matmul_q8_0_q8_qonly_f32_row, q8_0_block, q8_0_block, 32, mk_x86_q8_0_acc)

#define NR 8
#define RT 32
static inline __attribute__((always_inline)) void
matmul_q4q8_qonly_common(const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,
						 float *restrict y, int y_row_stride, int n, int k, int m, int is_q8) {
	const int	   blocks_per_row = k / 32;
	const size_t   block_bytes	  = is_q8 ? sizeof(q8_0_block) : sizeof(q4_0_block);
	const size_t   row_stride	  = (size_t)blocks_per_row * block_bytes;
	const uint8_t *Wb			  = w;

	int t = 0;
	for (; t + NR <= m; t += NR) {
		const q8_0_block *xrow[NR];
		for (int c = 0; c < NR; c++)
			xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

		int16_t _Alignas(64) xq16[NR][blocks_per_row][32];
		float d_xq[NR][blocks_per_row];
		for (int c = 0; c < NR; c++) {
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const int8_t *restrict qs = xrow[c][bi].qs;
				for (int j = 0; j < 32; j++)
					xq16[c][bi][j] = qs[j];
				d_xq[c][bi] = f16_to_f32_fast(xrow[c][bi].d);
			}
		}

		int i = 0;
		for (; i < n; i += RT) {
			const int	   rmax	   = RT < n - i ? RT : n - i;
			const uint8_t *rowbase = Wb + ((size_t)i * row_stride);

			for (int r = 0; r < rmax; r++) {
				const uint8_t *row = rowbase + ((size_t)r * blocks_per_row * block_bytes);
				float		   acc_s[NR];
				for (int c = 0; c < NR; c++)
					acc_s[c] = 0.0f;

				for (int bi = 0; bi < blocks_per_row; bi++) {
					if (bi + 1 < blocks_per_row)
						__builtin_prefetch(row + (size_t)(bi + 1) * block_bytes, 0, 1);

					const uint8_t *b   = row + (size_t)bi * block_bytes;
					const float	   d_w = f16_to_f32_fast(*(const uint16_t *)b);
					const uint8_t *qs  = b + 2;
					__m256i		   q32_lo;
					__m256i		   q32_hi;
					if (is_q8) {
						const __m256i q8 = _mm256_loadu_si256((const __m256i *)qs);
						q32_lo			 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q8));
						q32_hi			 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q8, 1));
					} else {
						const __m128i q	   = _mm_loadu_si128((const __m128i *)qs);
						const __m128i lo_u = _mm_and_si128(q, _mm_set1_epi8(0x0F));
						const __m128i hi_u =
							_mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
						const __m128i lo = _mm_sub_epi8(lo_u, _mm_set1_epi8(8));
						const __m128i hi = _mm_sub_epi8(hi_u, _mm_set1_epi8(8));
						q32_lo			 = _mm256_cvtepi8_epi16(lo);
						q32_hi			 = _mm256_cvtepi8_epi16(hi);
					}

					for (int c = 0; c < NR; c++) {
						const __m256i x_lo = _mm256_loadu_si256((const __m256i *)(&xq16[c][bi][0]));
						const __m256i x_hi =
							_mm256_loadu_si256((const __m256i *)(&xq16[c][bi][16]));
						__m256i dot = _mm256_madd_epi16(q32_lo, x_lo);
						dot			= _mm256_add_epi32(dot, _mm256_madd_epi16(q32_hi, x_hi));
						__m128i s4	= _mm_add_epi32(_mm256_castsi256_si128(dot),
													_mm256_extracti128_si256(dot, 1));
						s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
						s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
						acc_s[c] = fmaf(d_w * d_xq[c][bi], (float)_mm_cvtsi128_si32(s4), acc_s[c]);
					}
				}

				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = acc_s[c];
			}
		}
	}

	for (; t < m; t++) {
		const q8_0_block *restrict xrow = xq + ((size_t)t * xq_row_stride_blocks);
		float *restrict yrow			= y + ((size_t)t * y_row_stride);
		for (int i = 0; i < n; i += MR) {
			if (is_q8)
				matmul_q8_0_q8_qonly_f32_row(Wb + ((size_t)i * row_stride), xrow, yrow + i,
											 n - i < MR ? n - i : MR, k);
			else
				matmul_q4_q8_qonly_f32_row(Wb + ((size_t)i * row_stride), xrow, yrow + i,
										   n - i < MR ? n - i : MR, k);
		}
	}
}

void matmul_q4_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
							int k, int m) {
	matmul_q4q8_qonly_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 0);
}

void matmul_q8_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
	matmul_q4q8_qonly_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 1);
}
#undef NR
#undef RT

static void matmul_q8_0_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q8_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;
#if defined(X86_ZMM_REPACKED)
	const size_t qs_off = Q8_0_REPACKED_ROWS * sizeof(uint16_t);
	for (; i + MR <= n; i += MR) {
		__m128		   acc_lo = _mm_setzero_ps();
		__m128		   acc_hi = _mm_setzero_ps();
		const uint8_t *group  = Wb + ((size_t)i * row_stride);
		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;
			__builtin_prefetch(blk + Q8_0_REPACKED_GROUP_BYTES, 0, 1);
			const __m256i xv  = _mm256_loadu_si256((const __m256i *)(xq[bi].qs));
			const __m128i cv  = _mm_set1_epi32(-(128 * x86_sum256_s8(xv)));
			const __m512i s	  = _mm512_set1_epi8(0x80);
			const __m512i xb  = x86_bcast_xq2(xv);
			const __m512i d01 = _mm512_dpbusd_epi32(
				_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(blk + qs_off), s), xb);
			const __m512i d23 =
				_mm512_dpbusd_epi32(_mm512_setzero_si512(),
									_mm512_xor_si512(_mm512_loadu_si512(blk + qs_off + 64), s), xb);
			const __m512i d45 = _mm512_dpbusd_epi32(
				_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(blk + qs_off + 128), s),
				xb);
			const __m512i d67 = _mm512_dpbusd_epi32(
				_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512(blk + qs_off + 192), s),
				xb);
			__m128i f01, f23, f45, f67;
			x86_fold_rows2(d01, &f01);
			x86_fold_rows2(d23, &f23);
			x86_fold_rows2(d45, &f45);
			x86_fold_rows2(d67, &f67);
			const __m128i row_lo = _mm_add_epi32(_mm_blend_epi32(f01, f23, 0xC), cv);
			const __m128i row_hi = _mm_add_epi32(_mm_blend_epi32(f45, f67, 0xC), cv);
			const __m256  d_w	 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)blk));
			const __m256  dwv	 = _mm256_mul_ps(d_w, _mm256_set1_ps(f16_to_f32_fast(xq[bi].d)));
			acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(row_lo), _mm256_castps256_ps128(dwv), acc_lo);
			acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(row_hi), _mm256_extractf128_ps(dwv, 1), acc_hi);
		}
		float lo[4], hi[4];
		_mm_storeu_ps(lo, acc_lo);
		_mm_storeu_ps(hi, acc_hi);
		for (int r = 0; r < 4; r++) {
			y[i + r]	 = lo[r];
			y[i + 4 + r] = hi[r];
		}
	}
#else
	for (; i + MR <= n; i += MR) {
		__m128 acc_lo = _mm_setzero_ps();
		__m128 acc_hi = _mm_setzero_ps();

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int bi = 0;
		for (; bi + 1 < blocks_per_row; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = group + (size_t)(bi + 1) * Q8_0_REPACKED_GROUP_BYTES;

			if (bi + 2 < blocks_per_row)
				__builtin_prefetch(group + (size_t)(bi + 2) * Q8_0_REPACKED_GROUP_BYTES, 0, 1);

			const float	  d_xq0 = f16_to_f32_fast(xq[bi].d);
			const float	  d_xq1 = f16_to_f32_fast(xq[bi + 1].d);
			const __m256i xq0	= _mm256_loadu_si256((const __m256i *)(xq[bi].qs));
			const __m256i xq1	= _mm256_loadu_si256((const __m256i *)(xq[bi + 1].qs));

			const uint16_t *d_ptr0 = (const uint16_t *)blk0;
			const uint16_t *d_ptr1 = (const uint16_t *)blk1;
			const int8_t   *qs0	   = (const int8_t *)(blk0 + Q8_0_REPACKED_ROWS * sizeof(uint16_t));
			const int8_t   *qs1	   = (const int8_t *)(blk1 + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

			int32_t dots_a[8], dots_b[8];
			for (int r = 0; r < 8; r++) {
				dots_a[r] = vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(
					_mm256_loadu_si256((const __m256i *)(qs0 + (size_t)r * 32)), xq0));
				dots_b[r] = vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(
					_mm256_loadu_si256((const __m256i *)(qs1 + (size_t)r * 32)), xq1));
			}

			__m128i sumi_loa = _mm_setr_epi32(dots_a[0], dots_a[1], dots_a[2], dots_a[3]);
			__m128i sumi_hia = _mm_setr_epi32(dots_a[4], dots_a[5], dots_a[6], dots_a[7]);
			__m128i sumi_lob = _mm_setr_epi32(dots_b[0], dots_b[1], dots_b[2], dots_b[3]);
			__m128i sumi_hib = _mm_setr_epi32(dots_b[4], dots_b[5], dots_b[6], dots_b[7]);

			__m128 d_f32_lo0 = loadu_f16x4_to_ps_128(d_ptr0);
			__m128 d_f32_hi0 = loadu_f16x4_to_ps_128(d_ptr0 + 4);
			__m128 d_f32_lo1 = loadu_f16x4_to_ps_128(d_ptr1);
			__m128 d_f32_hi1 = loadu_f16x4_to_ps_128(d_ptr1 + 4);

			__m128 d_xq_v0 = _mm_set1_ps(d_xq0);
			__m128 d_xq_v1 = _mm_set1_ps(d_xq1);
			__m128 dw_lo0  = _mm_mul_ps(d_f32_lo0, d_xq_v0);
			__m128 dw_hi0  = _mm_mul_ps(d_f32_hi0, d_xq_v0);
			__m128 dw_lo1  = _mm_mul_ps(d_f32_lo1, d_xq_v1);
			__m128 dw_hi1  = _mm_mul_ps(d_f32_hi1, d_xq_v1);

			acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_loa), dw_lo0, acc_lo);
			acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_hia), dw_hi0, acc_hi);
			acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_lob), dw_lo1, acc_lo);
			acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_hib), dw_hi1, acc_hi);
		}

		for (; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;

			const float	  d_xq = f16_to_f32_fast(xq[bi].d);
			const __m256i xq8  = _mm256_loadu_si256((const __m256i *)(xq[bi].qs));

			const uint16_t *d_ptr  = (const uint16_t *)blk;
			const int8_t   *qs_ptr = (const int8_t *)(blk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

			int32_t dots[8];
			for (int r = 0; r < 8; r++)
				dots[r] = vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(
					_mm256_loadu_si256((const __m256i *)(qs_ptr + (size_t)r * 32)), xq8));

			__m128i sumi_lo = _mm_setr_epi32(dots[0], dots[1], dots[2], dots[3]);
			__m128i sumi_hi = _mm_setr_epi32(dots[4], dots[5], dots[6], dots[7]);

			__m128 d_f32_lo = loadu_f16x4_to_ps_128(d_ptr);
			__m128 d_f32_hi = loadu_f16x4_to_ps_128(d_ptr + 4);

			__m128 d_xq_v = _mm_set1_ps(d_xq);
			__m128 dw_lo  = _mm_mul_ps(d_f32_lo, d_xq_v);
			__m128 dw_hi  = _mm_mul_ps(d_f32_hi, d_xq_v);

			acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_lo), dw_lo, acc_lo);
			acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_hi), dw_hi, acc_hi);
		}

		float lo[4], hi[4];
		_mm_storeu_ps(lo, acc_lo);
		_mm_storeu_ps(hi, acc_hi);
		for (int r = 0; r < 4; r++) {
			y[i + r]	 = lo[r];
			y[i + 4 + r] = hi[r];
		}
	}
#endif
}

static inline void matmul_4bit_repacked_row_accum(const uint8_t *group, int blocks_per_row,
												  const q8_0_block *restrict xq, size_t group_bytes,
												  int prefetch_groups, __m128i values, __m128i mask,
												  __m128 *acc_lo, __m128 *acc_hi) {
	for (int bi = 0; bi < blocks_per_row; bi++) {
		const uint8_t *blk = group + (size_t)bi * group_bytes;

		if (bi + prefetch_groups < blocks_per_row)
			__builtin_prefetch(blk + (size_t)prefetch_groups * group_bytes, 0, 1);

		const float	  d_xq = f16_to_f32_fast(xq[bi].d);
		const __m256i xq8  = _mm256_loadu_si256((const __m256i *)(xq[bi].qs));

		const uint16_t *d_ptr  = (const uint16_t *)blk;
		const uint8_t  *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);

		__m256i dots[Q4_0_REPACKED_ROWS];
		for (int r = 0; r < Q4_0_REPACKED_ROWS; r++) {
			const __m128i q		 = _mm_loadu_si128((const __m128i *)(qs_ptr + (size_t)r * 16));
			const __m128i lo_idx = _mm_and_si128(q, mask);
			const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
			const __m128i lo	 = _mm_shuffle_epi8(values, lo_idx);
			const __m128i hi	 = _mm_shuffle_epi8(values, hi_idx);
			const __m256i q32	 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
			dots[r]				 = dotprod_s8_s8_i32(q32, xq8);
		}

		__m128i sumi_lo = vreduce4_add_epi32(dots[0], dots[1], dots[2], dots[3]);
		__m128i sumi_hi = vreduce4_add_epi32(dots[4], dots[5], dots[6], dots[7]);

		__m128 d_w0	  = loadu_f16x4_to_ps_128(d_ptr);
		__m128 d_w1	  = loadu_f16x4_to_ps_128(d_ptr + 4);
		__m128 d_xq_v = _mm_set1_ps(d_xq);

		*acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_lo), _mm_mul_ps(d_w0, d_xq_v), *acc_lo);
		*acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi_hi), _mm_mul_ps(d_w1, d_xq_v), *acc_hi);
	}
}

static void matmul_q4_0_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q4_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		__m128 acc_lo = _mm_setzero_ps();
		__m128 acc_hi = _mm_setzero_ps();

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		matmul_4bit_repacked_row_accum(
			group, blocks_per_row, xq, Q4_0_REPACKED_GROUP_BYTES, 1,
			_mm_setr_epi8(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7),
			_mm_set1_epi8(0x0F), &acc_lo, &acc_hi);

		float tmp0[4], tmp1[4];
		_mm_storeu_ps(tmp0, acc_lo);
		_mm_storeu_ps(tmp1, acc_hi);
		for (int r = 0; r < 4; r++) {
			y[i + r]	 = tmp0[r];
			y[i + 4 + r] = tmp1[r];
		}
	}
}

#define NR 4
static inline __attribute__((always_inline)) void
matmul_q4q8_repacked_common(const void *w, const q8_0_block *restrict xq,
							size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
							int k, int m, int is_q8) {
	int n_full = n - (n % Q8_0_REPACKED_ROWS);
	if (n_full < n) {
		for (int t = 0; t < m; t++) {
			if (is_q8)
				matmul_q8_0_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
			else
				matmul_q4_0_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
	}
	n							= n_full;
	const int	 blocks_per_row = k / 32;
	const size_t group_bytes	= is_q8 ? Q8_0_REPACKED_GROUP_BYTES : Q4_0_REPACKED_GROUP_BYTES;
	const size_t row_stride =
		(size_t)blocks_per_row * (is_q8 ? sizeof(q8_0_block) : sizeof(q4_0_block));
	const uint8_t *Wb = w;
	int			   i  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * group_bytes;

				if (bi + 1 < blocks_per_row)
					__builtin_prefetch(blk + group_bytes, 0, 1);

				float	xd[NR];
				__m256i xq32[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	= f16_to_f32_fast(xrow[c][bi].d);
					xq32[c] = _mm256_loadu_si256((const __m256i *)(xrow[c][bi].qs));
				}
				const __m128 xd_vec = _mm_loadu_ps(xd);

				const uint16_t *d_ptr = (const uint16_t *)blk;
				if (is_q8) {
					const int8_t *qs_ptr =
						(const int8_t *)(blk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));
					for (int r = 0; r < MR; r++) {
						const float	  d_w = f16_to_f32_fast(d_ptr[r]);
						const __m256i qs8 =
							_mm256_loadu_si256((const __m256i *)(qs_ptr + (size_t)r * 32));
						int32_t sumi_arr[NR];
						for (int c = 0; c < NR; c++)
							sumi_arr[c] =
								vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(qs8, xq32[c]));
						const __m128i sumi4	 = _mm_loadu_si128((const __m128i *)sumi_arr);
						const __m128  sumi_f = _mm_cvtepi32_ps(sumi4);
						acc_row[r] =
							_mm_fmadd_ps(sumi_f, _mm_mul_ps(xd_vec, _mm_set1_ps(d_w)), acc_row[r]);
					}
				} else {
					const uint8_t *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
					for (int r = 0; r < MR; r++) {
						const float	  d_w = f16_to_f32_fast(d_ptr[r]);
						const __m128i q =
							_mm_loadu_si128((const __m128i *)(qs_ptr + (size_t)r * 16));
						const __m128i lo_u = _mm_and_si128(q, _mm_set1_epi8(0x0F));
						const __m128i hi_u =
							_mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
						const __m128i lo = _mm_sub_epi8(lo_u, _mm_set1_epi8(8));
						const __m128i hi = _mm_sub_epi8(hi_u, _mm_set1_epi8(8));
						const __m256i q32 =
							_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
						int32_t sumi_arr[NR];
						for (int c = 0; c < NR; c++)
							sumi_arr[c] = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32[c]));
						const __m128i sumi4	 = _mm_loadu_si128((const __m128i *)sumi_arr);
						const __m128  sumi_f = _mm_cvtepi32_ps(sumi4);
						acc_row[r] =
							_mm_fmadd_ps(sumi_f, _mm_mul_ps(xd_vec, _mm_set1_ps(d_w)), acc_row[r]);
					}
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			if (is_q8)
				matmul_q8_0_repacked_q8_qonly_f32_row(group,
													  xq + ((size_t)t * xq_row_stride_blocks),
													  y + ((size_t)t * y_row_stride) + i, MR, k);
			else
				matmul_q4_0_repacked_q8_qonly_f32_row(group,
													  xq + ((size_t)t * xq_row_stride_blocks),
													  y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}
}

void matmul_q4_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	matmul_q4q8_repacked_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 0);
}

void matmul_q8_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	matmul_q4q8_repacked_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 1);
}
#undef NR

static void matmul_iq4_nl_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
													float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const uint8_t *Wb			  = w;
	const __m128i  kvalues_u	  = _mm_loadu_si128((const __m128i *)(kvalues_iq4nl));
	const __m128i  lo_mask		  = _mm_set1_epi8(0x0F);
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		__m128 acc_lo = _mm_setzero_ps();
		__m128 acc_hi = _mm_setzero_ps();

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		matmul_4bit_repacked_row_accum(group, blocks_per_row, xq, IQ4_NL_REPACKED_GROUP_BYTES, 8,
									   kvalues_u, lo_mask, &acc_lo, &acc_hi);

		float tmp0[4], tmp1[4];
		_mm_storeu_ps(tmp0, acc_lo);
		_mm_storeu_ps(tmp1, acc_hi);
		for (int r = 0; r < 4; r++) {
			y[i + r]	 = tmp0[r];
			y[i + 4 + r] = tmp1[r];
		}
	}
}

#define NR 4
void matmul_iq4_nl_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	{
		int n_full = n - (n % IQ4_NL_REPACKED_ROWS);
		if (n_full < n) {
			for (int t = 0; t < m; t++)
				matmul_iq4_nl_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
		n = n_full;
	}
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const uint8_t *Wb			  = w;
	const __m128i  kvalues_u	  = _mm_loadu_si128((const __m128i *)(kvalues_iq4nl));
	const __m128i  lo_mask		  = _mm_set1_epi8(0x0F);
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * IQ4_NL_REPACKED_GROUP_BYTES;

				if (bi + 8 < blocks_per_row)
					__builtin_prefetch(blk + 8 * IQ4_NL_REPACKED_GROUP_BYTES, 0, 1);

				float	xd[NR];
				__m256i xq32[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	= f16_to_f32_fast(xrow[c][bi].d);
					xq32[c] = _mm256_loadu_si256((const __m256i *)(xrow[c][bi].qs));
				}
				const __m128 xd_vec = _mm_loadu_ps(xd);

				const uint16_t *d_ptr  = (const uint16_t *)blk;
				const uint8_t  *qs_ptr = blk + IQ4_NL_REPACKED_ROWS * sizeof(uint16_t);

				for (int r = 0; r < MR; r++) {
					const float	  d_w = f16_to_f32_fast(d_ptr[r]);
					const __m128i q	  = _mm_loadu_si128((const __m128i *)(qs_ptr + (size_t)r * 16));
					const __m128i lo_idx = _mm_and_si128(q, lo_mask);
					const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), lo_mask);
					const __m128i lo	 = _mm_shuffle_epi8(kvalues_u, lo_idx);
					const __m128i hi	 = _mm_shuffle_epi8(kvalues_u, hi_idx);
					const __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);

					int32_t sumi_arr[NR];
					for (int c = 0; c < NR; c++)
						sumi_arr[c] = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32[c]));
					const __m128i sumi4 = _mm_loadu_si128((const __m128i *)sumi_arr);

					const __m128 sumi_f = _mm_cvtepi32_ps(sumi4);
					acc_row[r] =
						_mm_fmadd_ps(sumi_f, _mm_mul_ps(xd_vec, _mm_set1_ps(d_w)), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_iq4_nl_repacked_q8_qonly_f32_row(group, xq + ((size_t)t * xq_row_stride_blocks),
													y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}
}
#undef NR

void dequant_iq4_nl_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq4_nl_block *b		  = blocks;
	const __m128i		kvalues_u = _mm_loadu_si128((const __m128i *)(kvalues_iq4nl));
	const __m128i		lo_mask	  = _mm_set1_epi8(0x0F);

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	  d		 = f16_to_f32_fast(b[bi].d);
		const __m256  d_vec	 = _mm256_set1_ps(d);
		const __m128i q		 = _mm_loadu_si128((const __m128i *)(b[bi].qs));
		const __m128i lo_idx = _mm_and_si128(q, lo_mask);
		const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), lo_mask);
		const __m128i lo	 = _mm_shuffle_epi8(kvalues_u, lo_idx);
		const __m128i hi	 = _mm_shuffle_epi8(kvalues_u, hi_idx);

		float *dst_lo = dst + (bi * 32);
		float *dst_hi = dst_lo + 16;

		__m256 lo_f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
		__m256 lo_f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
		__m256 hi_f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
		__m256 hi_f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));

		_mm256_storeu_ps(dst_lo + 0, _mm256_mul_ps(lo_f0, d_vec));
		_mm256_storeu_ps(dst_lo + 8, _mm256_mul_ps(lo_f1, d_vec));
		_mm256_storeu_ps(dst_hi + 0, _mm256_mul_ps(hi_f0, d_vec));
		_mm256_storeu_ps(dst_hi + 8, _mm256_mul_ps(hi_f1, d_vec));
	}
}

MK_X86_ROW_DRIVER(matmul_iq4_nl_q8_qonly_f32_row, iq4_nl_block, q8_0_block, 32, mk_x86_iq4_nl_acc)

#define NR 4
void matmul_iq4_nl_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	const int			blocks_per_row = k / 32;
	const size_t		row_stride	   = (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const iq4_nl_block *Wb			   = w;
	const __m128i		kvalues_u	   = _mm_loadu_si128((const __m128i *)(kvalues_iq4nl));
	const __m128i		lo_mask		   = _mm_set1_epi8(0x0F);
	int					i			   = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	xd[NR];
				__m256i xq32[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	= f16_to_f32_fast(xrow[c][bi].d);
					xq32[c] = _mm256_loadu_si256((const __m256i *)(xrow[c][bi].qs));
				}
				const __m128 xd_vec = _mm_loadu_ps(xd);

				if (bi + 1 < blocks_per_row) {
					for (int r = 0; r < MR; r++)
						__builtin_prefetch(row_base[r] + ((size_t)(bi + 1) * sizeof(iq4_nl_block)),
										   0, 1);
				}

				for (int r = 0; r < MR; r++) {
					const iq4_nl_block *b =
						(const iq4_nl_block *)(row_base[r] + ((size_t)bi * sizeof(iq4_nl_block)));
					const float	  d_w	 = f16_to_f32_fast(b->d);
					const __m128i q		 = _mm_loadu_si128((const __m128i *)(b->qs));
					const __m128i lo_idx = _mm_and_si128(q, lo_mask);
					const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), lo_mask);
					const __m128i lo	 = _mm_shuffle_epi8(kvalues_u, lo_idx);
					const __m128i hi	 = _mm_shuffle_epi8(kvalues_u, hi_idx);
					const __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);

					int32_t sumi_arr[NR];
					for (int c = 0; c < NR; c++)
						sumi_arr[c] = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq32[c]));
					const __m128i sumi4 = _mm_loadu_si128((const __m128i *)sumi_arr);

					const __m128 sumi_f = _mm_cvtepi32_ps(sumi4);
					acc_row[r] =
						_mm_fmadd_ps(sumi_f, _mm_mul_ps(xd_vec, _mm_set1_ps(d_w)), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_iq4_nl_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const iq4_nl_block *row =
			(const iq4_nl_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_0_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const __m128i q		 = _mm_loadu_si128((const __m128i *)(row[bi].qs));
				const __m128i lo_idx = _mm_and_si128(q, lo_mask);
				const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), lo_mask);
				const __m128i lo	 = _mm_shuffle_epi8(kvalues_u, lo_idx);
				const __m128i hi	 = _mm_shuffle_epi8(kvalues_u, hi_idx);
				const __m256i q32	 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
				const __m256i xq8	 = _mm256_loadu_si256((const __m256i *)(xrow[bi].qs));
				const int32_t sumi	 = vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq8));
				const float	  d		 = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf				 = fmaf(d, (float)sumi, sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}
#undef NR

MK_X86_ROW_DRIVER(matmul_q4_1_q8_qonly_f32_row, q4_1_block, q8_1_block, 32, mk_x86_q4_1_acc)

#define NR 4
#undef NR

static inline __m128i spread_byte_bits(uint8_t b) {
	__m128i v = _mm_set1_epi8((char)b);
	__m128i m = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
	return _mm_min_epu8(_mm_and_si128(v, m), _mm_set1_epi8(1));
}

static inline __m128i q5_bitmask_lo(uint32_t qh) {
	const __m128i lo_mask = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
	__m128i		  b0	  = spread_byte_bits(qh & 0xFF);
	__m128i		  b1	  = spread_byte_bits((qh >> 8) & 0xFF);
	return _mm_or_si128(_mm_and_si128(b0, lo_mask), _mm_andnot_si128(lo_mask, b1));
}

static inline __m128i q5_bitmask_hi(uint32_t qh) {
	const __m128i lo_mask = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
	__m128i		  b0	  = spread_byte_bits((qh >> 16) & 0xFF);
	__m128i		  b1	  = spread_byte_bits((qh >> 24) & 0xFF);
	return _mm_or_si128(_mm_and_si128(b0, lo_mask), _mm_andnot_si128(lo_mask, b1));
}

static inline void q5_0_unpack(const q5_0_block *b, __m128i *lo, __m128i *hi) {
	uint32_t qh;
	memcpy(&qh, b->qh, 4);

	const __m128i qs	 = _mm_loadu_si128((const __m128i *)(b->qs));
	const __m128i nib_lo = _mm_and_si128(qs, _mm_set1_epi8(0x0F));
	const __m128i nib_hi = _mm_and_si128(_mm_srli_epi16(qs, 4), _mm_set1_epi8(0x0F));

	const __m128i qh_lo = _mm_slli_epi16(q5_bitmask_lo(qh), 4);
	const __m128i qh_hi = _mm_slli_epi16(q5_bitmask_hi(qh), 4);

	*lo = _mm_sub_epi8(_mm_or_si128(nib_lo, qh_lo), _mm_set1_epi8(16));
	*hi = _mm_sub_epi8(_mm_or_si128(nib_hi, qh_hi), _mm_set1_epi8(16));
}

static inline void q5_1_unpack(const q5_1_block *b, __m128i *lo, __m128i *hi) {
	uint32_t qh;
	memcpy(&qh, b->qh, 4);

	const __m128i qs	 = _mm_loadu_si128((const __m128i *)(b->qs));
	const __m128i nib_lo = _mm_and_si128(qs, _mm_set1_epi8(0x0F));
	const __m128i nib_hi = _mm_and_si128(_mm_srli_epi16(qs, 4), _mm_set1_epi8(0x0F));

	const __m128i qh_lo = _mm_slli_epi16(q5_bitmask_lo(qh), 4);
	const __m128i qh_hi = _mm_slli_epi16(q5_bitmask_hi(qh), 4);

	*lo = _mm_or_si128(nib_lo, qh_lo);
	*hi = _mm_or_si128(nib_hi, qh_hi);
}

static inline int32_t q5_dot(__m128i lo, __m128i hi, __m256i xq) {
	const __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
	return vreduce_add_epi32(dotprod_s8_s8_i32(q32, xq));
}

MK_X86_ROW_DRIVER(matmul_q5_0_q8_qonly_f32_row, q5_0_block, q8_0_block, 32, mk_x86_q5_0_acc)

#define NR 4
#undef NR

void matmul_q5_0_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs) {
	quant_scratch_ensure(qs, (size_t)(k / 32) * sizeof(q8_0_block));
	quantize_q8_0(x, (q8_0_block *)qs->q8_buf.p, k);
	matmul_q5_0_q8_qonly_f32_row(w, (const q8_0_block *)qs->q8_buf.p, y, n, k);
}

MK_X86_ROW_DRIVER(matmul_q5_1_q8_qonly_f32_row, q5_1_block, q8_1_block, 32, mk_x86_q5_1_acc)

#define NR 4
static inline __attribute__((always_inline)) void
matmul_q5q51_qonly_common(const void *w, const void *xq, size_t xq_row_stride_blocks,
						  float *restrict y, int y_row_stride, int n, int k, int m, int mode) {
	const int	 blocks_per_row = k / 32;
	const size_t block_bytes =
		mode == 0 ? sizeof(q5_0_block) : (mode == 1 ? sizeof(q5_1_block) : sizeof(q4_1_block));
	const size_t	  row_stride = (size_t)blocks_per_row * block_bytes;
	const uint8_t	 *Wb		 = w;
	const q8_0_block *xq0		 = xq;
	const q8_1_block *xq1		 = xq;
	int				  i			 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_0_block *xrow0[NR];
			const q8_1_block *xrow1[NR];
			for (int c = 0; c < NR; c++) {
				if (mode != 0)
					xrow1[c] = xq1 + ((size_t)(t + c) * xq_row_stride_blocks);
				else
					xrow0[c] = xq0 + ((size_t)(t + c) * xq_row_stride_blocks);
			}

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	xd[NR];
				float	xs[NR];
				__m256i xq32[NR];
				for (int c = 0; c < NR; c++) {
					if (mode != 0) {
						xd[c]	= f16_to_f32_fast(xrow1[c][bi].d);
						xs[c]	= f16_to_f32_fast(xrow1[c][bi].s);
						xq32[c] = _mm256_loadu_si256((const __m256i *)(xrow1[c][bi].qs));
					} else {
						xd[c]	= f16_to_f32_fast(xrow0[c][bi].d);
						xq32[c] = _mm256_loadu_si256((const __m256i *)(xrow0[c][bi].qs));
					}
				}
				const __m128 xd_vec = _mm_loadu_ps(xd);
				const __m128 xs_vec = _mm_loadu_ps(xs);

				if (bi + 1 < blocks_per_row) {
					for (int r = 0; r < MR; r++)
						__builtin_prefetch(row_base[r] + ((size_t)(bi + 1) * block_bytes), 0, 1);
				}

				for (int r = 0; r < MR; r++) {
					const uint8_t *b = row_base[r] + ((size_t)bi * block_bytes);
					__m128i		   lo, hi;
					__m256i		   q32 = {0};
					if (mode == 1)
						q5_1_unpack((const q5_1_block *)b, &lo, &hi);
					else if (mode == 0)
						q5_0_unpack((const q5_0_block *)b, &lo, &hi);
					else {
						const __m128i q	  = _mm_loadu_si128((const __m128i *)(b + 4));
						const __m128i lo4 = _mm_and_si128(q, _mm_set1_epi8(0x0F));
						const __m128i hi4 =
							_mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
						q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo4), hi4, 1);
					}
					const float d_w = f16_to_f32_fast(*(const uint16_t *)b);
					const float m_w =
						mode != 0 ? f16_to_f32_fast(*(const uint16_t *)(b + 2)) : 0.0f;

					int32_t sumi_arr[NR];
					for (int c = 0; c < NR; c++)
						sumi_arr[c] = mode == 2 ? vreduce_add_epi32(dotprod_u8_s8_i32(q32, xq32[c]))
												: q5_dot(lo, hi, xq32[c]);
					const __m128i sumi4	 = _mm_loadu_si128((const __m128i *)sumi_arr);
					const __m128  sumi_f = _mm_cvtepi32_ps(sumi4);
					if (mode != 0)
						acc_row[r] = _mm_fmadd_ps(xs_vec, _mm_set1_ps(m_w), acc_row[r]);
					acc_row[r] =
						_mm_fmadd_ps(sumi_f, _mm_mul_ps(xd_vec, _mm_set1_ps(d_w)), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			if (mode == 1)
				matmul_q5_1_q8_qonly_f32_row(row_base[0], xq1 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, MR, k);
			else if (mode == 0)
				matmul_q5_0_q8_qonly_f32_row(row_base[0], xq0 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, MR, k);
			else
				matmul_q4_1_q8_qonly_f32_row(row_base[0], xq1 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const uint8_t *row = Wb + ((size_t)i * row_stride);
		for (int t = 0; t < m; t++) {
			if (mode == 1)
				matmul_q5_1_q8_qonly_f32_row(row, xq1 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, 1, k);
			else if (mode == 0)
				matmul_q5_0_q8_qonly_f32_row(row, xq0 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, 1, k);
			else
				matmul_q4_1_q8_qonly_f32_row(row, xq1 + ((size_t)t * xq_row_stride_blocks),
											 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}

void matmul_q4_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
	matmul_q5q51_qonly_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 2);
}

void matmul_q5_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
	matmul_q5q51_qonly_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 0);
}

void matmul_q5_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
	matmul_q5q51_qonly_common(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 1);
}
#undef NR
#undef NR

void matmul_q5_1_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs) {
	quant_scratch_ensure(qs, (size_t)(k / 32) * sizeof(q8_1_block));
	quantize_q8_1(x, qs->q8_buf.p, k);
	matmul_q5_1_q8_qonly_f32_row(w, (const q8_1_block *)qs->q8_buf.p, y, n, k);
}

static inline int32_t dot16_u8_s8(__m128i a, __m128i b) {
	__m256i a32 = _mm256_zextsi128_si256(a);
	__m256i b32 = _mm256_zextsi128_si256(b);
	return vreduce_add_epi32(dotprod_u8_s8_i32(a32, b32));
}

static inline __m256i q6_pack32(__m128i a, __m128i b, __m128i sub_32) {
	return _mm256_set_m128i(_mm_sub_epi8(b, sub_32), _mm_sub_epi8(a, sub_32));
}

static inline void q6_k_unpack_ymm(const uint8_t *restrict ql, const uint8_t *restrict qh,
								   __m256i out[8]) {
	const __m128i mask_0F = _mm_set1_epi8(0x0F);
	const __m128i mask_03 = _mm_set1_epi8(0x03);
	const __m128i mask_F0 = _mm_set1_epi8(0xF0);
	const __m128i sub_32  = _mm_set1_epi8(32);

	for (int n_iter = 0; n_iter < 2; n_iter++) {
		__m128i ql0 = _mm_loadu_si128((const __m128i *)(ql));
		__m128i ql1 = _mm_loadu_si128((const __m128i *)(ql + 16));
		__m128i ql2 = _mm_loadu_si128((const __m128i *)(ql + 32));
		__m128i ql3 = _mm_loadu_si128((const __m128i *)(ql + 48));
		__m128i qh0 = _mm_loadu_si128((const __m128i *)(qh));
		__m128i qh1 = _mm_loadu_si128((const __m128i *)(qh + 16));

		__m128i s0a = _mm_and_si128(qh0, mask_03);
		__m128i s1a = _mm_and_si128(_mm_srli_epi16(qh0, 2), mask_03);
		__m128i s2a = _mm_and_si128(_mm_srli_epi16(qh0, 4), mask_03);
		__m128i s3a = _mm_and_si128(_mm_srli_epi16(qh0, 6), mask_03);
		__m128i s0b = _mm_and_si128(qh1, mask_03);
		__m128i s1b = _mm_and_si128(_mm_srli_epi16(qh1, 2), mask_03);
		__m128i s2b = _mm_and_si128(_mm_srli_epi16(qh1, 4), mask_03);
		__m128i s3b = _mm_and_si128(_mm_srli_epi16(qh1, 6), mask_03);

		__m128i v0 = _mm_or_si128(_mm_and_si128(ql0, mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s0a, 4), mask_F0));
		__m128i v1 = _mm_or_si128(_mm_and_si128(ql1, mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s0b, 4), mask_F0));
		__m128i v2 = _mm_or_si128(_mm_and_si128(ql2, mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s1a, 4), mask_F0));
		__m128i v3 = _mm_or_si128(_mm_and_si128(ql3, mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s1b, 4), mask_F0));
		__m128i v4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s2a, 4), mask_F0));
		__m128i v5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s2b, 4), mask_F0));
		__m128i v6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql2, 4), mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s3a, 4), mask_F0));
		__m128i v7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql3, 4), mask_0F),
								  _mm_and_si128(_mm_slli_epi16(s3b, 4), mask_F0));

		__m256i *dst = out + n_iter * 4;
		dst[0]		 = q6_pack32(v0, v1, sub_32);
		dst[1]		 = q6_pack32(v2, v3, sub_32);
		dst[2]		 = q6_pack32(v4, v5, sub_32);
		dst[3]		 = q6_pack32(v6, v7, sub_32);
		ql += 64;
		qh += 32;
	}
}

static inline int32_t q6k_dot_ymm(const __m256i a[8], const __m256i xv[8], const int8_t *sc) {
	__m256i acc = _mm256_setzero_si256();
	for (int j = 0; j < 8; j++) {
		__m256i d	= dotprod_s8_s8_i32_noclamp(xv[j], a[j]);
		__m256i scv = _mm256_set_m128i(_mm_set1_epi32((int32_t)sc[2 * j + 1]),
									   _mm_set1_epi32((int32_t)sc[2 * j]));
		acc			= _mm256_add_epi32(acc, _mm256_mullo_epi32(d, scv));
	}
	return vreduce_add_epi32(acc);
}

MATMUL_REPACKED_QX_BATCH(q4_1_repacked_q8, q8_1_block, q4_1_repacked_rows_range)

MATMUL_Q8_F32(q4_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q4_1_repacked_q8_qonly_f32)

MATMUL_REPACKED_QX_BATCH(q5_0_repacked_q8, q8_0_block, q5_0_repacked_rows_range)

MATMUL_Q8_F32(q5_0_repacked_q8, q8_0_block, 32, quantize_q8_0, matmul_q5_0_repacked_q8_qonly_f32)

MATMUL_REPACKED_QX_BATCH(q5_1_repacked_q8, q8_1_block, q5_1_repacked_rows_range)

MATMUL_Q8_F32(q5_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q5_1_repacked_q8_qonly_f32)

static void matmul_q8k_repacked_q8_k_f32_generic(
	const void *w, const float *restrict x, float *restrict y, int n, int k, quant_scratch *qs,
	void (*qonly)(const void *, const q8_k_block *, size_t, float *, int, int, int, int)) {
	int blocks_per_row = k / 256;
	quant_scratch_ensure(qs, (size_t)blocks_per_row * sizeof(q8_k_block));
	q8_k_block *xq = qs->q8_buf.p;
	quantize_q8_k(x, xq, k);
	qonly(w, xq, 0, y, 0, n, k, 1);
}

MK_X86_ROW_DRIVER(matmul_q6_k_q8_qonly_f32_row, q6_k_block, q8_k_block, 256, mk_x86_q6_k_acc)

#define NR 8
void matmul_q6_k_q8_qonly_f32(const void *w, const q8_k_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q6_k_block);
	const q6_k_block *Wb			 = w;
	int				  i				 = 0;
	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 0 ? blocks_per_row : 0;

		static _Thread_local __m256i(*q_ymm_cache)[MR][8] = NULL;
		static _Thread_local int8_t (*sc_cache)[MR][16]	  = NULL;
		static _Thread_local float (*d_w_cache)[MR]		  = NULL;
		static _Thread_local int cache_cap				  = 0;

		if (n_bi_tiles > 0) {
			if (cache_cap < n_bi_tiles || !d_w_cache) {
				q_ymm_cache = grow_avx_cache(q_ymm_cache, (size_t)n_bi_tiles, sizeof(*q_ymm_cache));
				sc_cache	= xrealloc(sc_cache, sizeof(*sc_cache) * n_bi_tiles);
				d_w_cache	= xrealloc(d_w_cache, sizeof(*d_w_cache) * n_bi_tiles);
				cache_cap	= n_bi_tiles;
				tlocal_register((void **)&q_ymm_cache);
				tlocal_register((void **)&sc_cache);
				tlocal_register((void **)&d_w_cache);
			}

			for (int bi = 0; bi < n_bi_tiles; bi++) {
				if (bi + 1 < blocks_per_row) {
					for (int r = 0; r < MR; r++)
						__builtin_prefetch(row_base[r] + ((size_t)(bi + 1) * sizeof(q6_k_block)), 0,
										   1);
				}
				for (int r = 0; r < MR; r++) {
					const q6_k_block *restrict b =
						(const q6_k_block *)(row_base[r] + ((size_t)bi * sizeof(q6_k_block)));
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
					memcpy(sc_cache[bi][r], b->scales, 16);
					q6_k_unpack_ymm(b->ql, b->qh, q_ymm_cache[bi][r]);
				}
			}
		}

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m256 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm256_setzero_ps();

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float *d_w = d_w_cache[bi];

				for (int r = 0; r < MR; r++) {
					const int8_t *restrict sc = sc_cache[bi][r];
					const __m256i *restrict a = q_ymm_cache[bi][r];

					int32_t total_arr[NR];
					float	d_xq_arr[NR];

					for (int c = 0; c < NR; c++) {
						const q8_k_block *restrict yb = &xrow[c][bi];
						d_xq_arr[c]					  = yb->d;
						__m256i xv[8];
						for (int jj = 0; jj < 8; jj++)
							xv[jj] = _mm256_loadu_si256((const __m256i *)(yb->qs + jj * 32));
						total_arr[c] = q6k_dot_ymm(a, xv, sc);
					}

					__m256 total_f =
						_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(total_arr)));
					__m256 xd_vec = _mm256_loadu_ps(d_xq_arr);
					acc_row[r]	  = _mm256_fmadd_ps(
						total_f, _mm256_mul_ps(xd_vec, _mm256_set1_ps(d_w[r])), acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[8];
				_mm256_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q6_k_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q6_k_block *bx = (const q6_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q6_k_block *restrict b  = &bx[bi];
				const q8_k_block *restrict yb = &xrow[bi];
				float	d					  = f16_to_f32_fast(b->d) * yb->d;
				__m256i ay[8];
				__m256i xv[8];
				q6_k_unpack_ymm(b->ql, b->qh, ay);
				for (int jj = 0; jj < 8; jj++)
					xv[jj] = _mm256_loadu_si256((const __m256i *)(yb->qs + jj * 32));
				sumf = fmaf(d, (float)q6k_dot_ymm(ay, xv, b->scales), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}
#undef NR

static void q5_k_repacked_q8_k_rows(const void *w, const q8_k_block *restrict xq, float *restrict y,
									int row_begin, int row_end, int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;
	const __m256i  mask			  = _mm256_set1_epi8(0x0f);
	const __m256i  m16			  = _mm256_set1_epi8(16);
	const __m256i  zero			  = _mm256_setzero_si256();

	for (int g = row_begin - (row_begin % Q5_K_REPACKED_ROWS); g < row_end;
		 g += Q5_K_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + ((size_t)g / Q5_K_REPACKED_ROWS) * (size_t)blocks_per_row *
										 Q5_K_REPACKED_GROUP_BYTES;
		float		   sumf[Q5_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *block		  = dgroup + (size_t)bi * Q5_K_REPACKED_GROUP_BYTES;
			const uint16_t *ds			  = (const uint16_t *)(block + Q5_K_REPACKED_OFF_D);
			const uint16_t *mins		  = (const uint16_t *)(block + Q5_K_REPACKED_OFF_DMIN);
			const q8_k_block *restrict xb = &xq[bi];
			__m256i xlo[4], xhi[4];
			int32_t bslo[4], bshi[4];
			for (int gr = 0; gr < 4; gr++) {
				xlo[gr]	 = _mm256_loadu_si256((const __m256i *)(xb->qs + gr * 64));
				xhi[gr]	 = _mm256_loadu_si256((const __m256i *)(xb->qs + gr * 64 + 32));
				bslo[gr] = xb->bsums[gr * 4] + xb->bsums[gr * 4 + 1];
				bshi[gr] = xb->bsums[gr * 4 + 2] + xb->bsums[gr * 4 + 3];
			}
			for (int r = 0; r < Q5_K_REPACKED_ROWS; r++) {
				int row = g + r;
				if (row < row_begin || row >= row_end)
					continue;
				const uint8_t *se	= block + Q5_K_REPACKED_OFF_SE + (size_t)r * 16;
				const uint8_t *qh	= block + Q5_K_REPACKED_OFF_QH + (size_t)r * 32;
				const uint8_t *qb	= block + Q5_K_REPACKED_OFF_QS + (size_t)r * 128;
				__m256i		   qhv	= _mm256_loadu_si256((const __m256i *)qh);
				__m256i		   acc	= _mm256_setzero_si256();
				int32_t		   summ = 0;
				for (int gr = 0; gr < 4; gr++) {
					__m256i qg	 = _mm256_loadu_si256((const __m256i *)(qb + gr * 32));
					__m256i bit0 = _mm256_and_si256(qhv, _mm256_set1_epi8(1 << (2 * gr)));
					__m256i bit1 = _mm256_and_si256(qhv, _mm256_set1_epi8(2 << (2 * gr)));
					__m256i add0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(bit0, zero), m16);
					__m256i add1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(bit1, zero), m16);
					__m256i lo	 = _mm256_or_si256(_mm256_and_si256(qg, mask), add0);
					__m256i hi =
						_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qg, 4), mask), add1);
					__m256i s0 = _mm256_set1_epi32(se[gr * 4]);
					__m256i s1 = _mm256_set1_epi32(se[gr * 4 + 2]);
					acc = _mm256_add_epi32(acc,
										   _mm256_mullo_epi32(dotprod_u8_s8_i32(lo, xlo[gr]), s0));
					acc = _mm256_add_epi32(acc,
										   _mm256_mullo_epi32(dotprod_u8_s8_i32(hi, xhi[gr]), s1));
					summ += se[gr * 4 + 1] * bslo[gr] + se[gr * 4 + 3] * bshi[gr];
				}
				float d	   = f16_to_f32_fast(ds[r]);
				float dmin = f16_to_f32_fast(mins[r]);
				sumf[r] = fmaf(xb->d, fmaf(d, (float)vreduce_add_epi32(acc), -(dmin * (float)summ)),
							   sumf[r]);
			}
		}
		for (int r = 0; r < Q5_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

typedef void (*repacked_rows_fn)(const void *, const q8_k_block *, float *, int, int, int);

static int repacked_k_prepare(const void *w, const q8_k_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int *n_ptr, int k, int m, int rows, int min_m, repacked_rows_fn fn) {
	int n = *n_ptr;
	if (n <= 0 || m <= 0)
		return 0;
	int n_full = n - (n % rows);
	if (n_full < n) {
		for (int t = 0; t < m; t++)
			fn(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full, n,
			   k);
		n	   = n_full;
		*n_ptr = n;
	}
	if (n <= 0)
		return 0;
	if (m < min_m) {
		for (int t = 0; t < m; t++)
			fn(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, 0, n, k);
		return 0;
	}
	return 1;
}

static inline __attribute__((always_inline)) void
matmul_q45k_repacked_main(const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,
						  float *restrict y, int y_row_stride, int n, int k, int m, int is_q5) {
	const int	  blocks_per_row = k / 256;
	const __m256i mask			 = _mm256_set1_epi8(0x0f);
	const __m256i m16			 = _mm256_set1_epi8(16);
	const __m256i zero			 = _mm256_setzero_si256();
	const size_t  group_bytes	 = is_q5 ? Q5_K_REPACKED_GROUP_BYTES : Q4_K_REPACKED_GROUP_BYTES;

	for (size_t row = 0; row < (size_t)n; row += Q4_K_REPACKED_ROWS) {
		const uint8_t *group =
			(const uint8_t *)w + (row / Q4_K_REPACKED_ROWS) * (size_t)blocks_per_row * group_bytes;
		int rows = n - (int)row;
		if (rows > Q4_K_REPACKED_ROWS)
			rows = Q4_K_REPACKED_ROWS;

		for (int t0 = 0; t0 < m;) {
			int	  tile						  = m - t0 < 8 ? m - t0 : 8;
			float sums[8][Q4_K_REPACKED_ROWS] = {{0}};
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t  *block = group + (size_t)bi * group_bytes;
				const uint16_t *ds =
					(const uint16_t *)(block + (is_q5 ? Q5_K_REPACKED_OFF_D : Q4_K_REPACKED_OFF_D));
				const uint16_t *mins = (const uint16_t *)(block + (is_q5 ? Q5_K_REPACKED_OFF_DMIN
																		 : Q4_K_REPACKED_OFF_DMIN));
				__m256i			xlo[8][4], xhi[8][4];
				int				bslo[8][4], bshi[8][4];
				float			xd[8];
				for (int c = 0; c < tile; c++) {
					const q8_k_block *xb = xq + (size_t)(t0 + c) * xq_row_stride_blocks + bi;
					xd[c]				 = xb->d;
					for (int gr = 0; gr < 4; gr++) {
						xlo[c][gr]	= _mm256_loadu_si256((const __m256i *)(xb->qs + gr * 64));
						xhi[c][gr]	= _mm256_loadu_si256((const __m256i *)(xb->qs + gr * 64 + 32));
						bslo[c][gr] = xb->bsums[gr * 4] + xb->bsums[gr * 4 + 1];
						bshi[c][gr] = xb->bsums[gr * 4 + 2] + xb->bsums[gr * 4 + 3];
					}
				}
				for (int r = 0; r < rows; r++) {
					__m256i acc[8];
					int32_t summ[8] = {0};
					for (int c = 0; c < tile; c++)
						acc[c] = _mm256_setzero_si256();

					if (is_q5) {
						const uint8_t *se  = block + Q5_K_REPACKED_OFF_SE + (size_t)r * 16;
						const uint8_t *qh  = block + Q5_K_REPACKED_OFF_QH + (size_t)r * 32;
						const uint8_t *qb  = block + Q5_K_REPACKED_OFF_QS + (size_t)r * 128;
						__m256i		   qhv = _mm256_loadu_si256((const __m256i *)qh);
						for (int gr = 0; gr < 4; gr++) {
							__m256i qg	 = _mm256_loadu_si256((const __m256i *)(qb + gr * 32));
							__m256i bit0 = _mm256_and_si256(qhv, _mm256_set1_epi8(1 << (2 * gr)));
							__m256i bit1 = _mm256_and_si256(qhv, _mm256_set1_epi8(2 << (2 * gr)));
							__m256i add0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(bit0, zero), m16);
							__m256i add1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(bit1, zero), m16);
							__m256i lo	 = _mm256_or_si256(_mm256_and_si256(qg, mask), add0);
							__m256i hi	 = _mm256_or_si256(
								_mm256_and_si256(_mm256_srli_epi16(qg, 4), mask), add1);
							__m256i s0 = _mm256_set1_epi32(se[gr * 4]);
							__m256i s1 = _mm256_set1_epi32(se[gr * 4 + 2]);
							for (int c = 0; c < tile; c++) {
								acc[c] = _mm256_add_epi32(
									acc[c],
									_mm256_add_epi32(
										_mm256_mullo_epi32(dotprod_u8_s8_i32(lo, xlo[c][gr]), s0),
										_mm256_mullo_epi32(dotprod_u8_s8_i32(hi, xhi[c][gr]), s1)));
								summ[c] +=
									se[gr * 4 + 1] * bslo[c][gr] + se[gr * 4 + 3] * bshi[c][gr];
							}
						}
					} else {
						const uint8_t *se = block + Q4_K_REPACKED_OFF_SE + (size_t)r * 12;
						const uint8_t *qs = block + Q4_K_REPACKED_OFF_QS + (size_t)r * 128;
						uint8_t		   sl[4], ml[4], sh[4], mh[4];
						for (int gr = 0; gr < 4; gr++) {
							get_scale_min_k4(gr * 2 + 0, se, &sl[gr], &ml[gr]);
							get_scale_min_k4(gr * 2 + 1, se, &sh[gr], &mh[gr]);
						}
						for (int gr = 0; gr < 4; gr++) {
							__m256i q		 = _mm256_loadu_si256((const __m256i *)(qs + gr * 32));
							__m256i lo		 = _mm256_and_si256(q, mask);
							__m256i hi		 = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask);
							__m256i scale_lo = _mm256_set1_epi32(sl[gr]);
							__m256i scale_hi = _mm256_set1_epi32(sh[gr]);
							for (int c = 0; c < tile; c++) {
								__m256i d0 = dotprod_u8_s8_i32(lo, xlo[c][gr]);
								__m256i d1 = dotprod_u8_s8_i32(hi, xhi[c][gr]);
								acc[c]	   = _mm256_add_epi32(
									acc[c], _mm256_add_epi32(_mm256_mullo_epi32(d0, scale_lo),
															 _mm256_mullo_epi32(d1, scale_hi)));
								summ[c] += ml[gr] * bslo[c][gr] + mh[gr] * bshi[c][gr];
							}
						}
					}

					float d	   = f16_to_f32_fast(ds[r]);
					float dmin = f16_to_f32_fast(mins[r]);
					for (int c = 0; c < tile; c++)
						sums[c][r] = fmaf(
							xd[c],
							fmaf(d, (float)vreduce_add_epi32(acc[c]), -(dmin * (float)summ[c])),
							sums[c][r]);
				}
			}
			for (int c = 0; c < tile; c++)
				for (int r = 0; r < rows; r++)
					y[(size_t)(t0 + c) * y_row_stride + row + r] = sums[c][r];
			t0 += tile;
		}
	}
}

void matmul_q4_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	if (n <= 0 || m <= 0)
		return;
	if (m < 8) {
		for (int t = 0; t < m; t++)
			matmul_q4_k_repacked_q8_k_qonly_f32_rows_range(w, xq + (size_t)t * xq_row_stride_blocks,
														   y + (size_t)t * y_row_stride, 0, n, k);
		return;
	}
	matmul_q45k_repacked_main(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 0);
}

void matmul_q5_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	if (!repacked_k_prepare(w, xq, xq_row_stride_blocks, y, y_row_stride, &n, k, m,
							Q5_K_REPACKED_ROWS, 4, q5_k_repacked_q8_k_rows))
		return;
	matmul_q45k_repacked_main(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, 1);
}

static void q6_k_repacked_q8_k_rows(const void *w, const q8_k_block *restrict xq, float *restrict y,
									int row_begin, int row_end, int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q6_K_REPACKED_ROWS); g < row_end;
		 g += Q6_K_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + ((size_t)g / Q6_K_REPACKED_ROWS) * (size_t)blocks_per_row *
										 Q6_K_REPACKED_GROUP_BYTES;
		float		   sumf[Q6_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *block		  = dgroup + (size_t)bi * Q6_K_REPACKED_GROUP_BYTES;
			const uint16_t *ds			  = (const uint16_t *)(block + Q6_K_REPACKED_OFF_D);
			const q8_k_block *restrict xb = &xq[bi];
			__m256i xv[8];
			for (int jj = 0; jj < 8; jj++)
				xv[jj] = _mm256_loadu_si256((const __m256i *)(xb->qs + jj * 32));
			for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
				int row = g + r;
				if (row < row_begin || row >= row_end)
					continue;
				const uint8_t *ql_r = block + Q6_K_REPACKED_OFF_QL + (size_t)r * 128;
				const uint8_t *qh_r = block + Q6_K_REPACKED_OFF_QH + (size_t)r * 64;
				const int8_t  *sc_r =
					(const int8_t *)(block + Q6_K_REPACKED_OFF_SCALES + (size_t)r * 16);
				__m256i ay[8];
				q6_k_unpack_ymm(ql_r, qh_r, ay);
				sumf[r] =
					fmaf(xb->d * f16_to_f32_fast(ds[r]), (float)q6k_dot_ymm(ay, xv, sc_r), sumf[r]);
			}
		}
		for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_q6_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	if (!repacked_k_prepare(w, xq, xq_row_stride_blocks, y, y_row_stride, &n, k, m,
							Q6_K_REPACKED_ROWS, 4, q6_k_repacked_q8_k_rows))
		return;
	const int blocks_per_row = k / 256;

	for (size_t row = 0; row < (size_t)n; row += Q6_K_REPACKED_ROWS) {
		const uint8_t *group = (const uint8_t *)w + (row / Q6_K_REPACKED_ROWS) *
														(size_t)blocks_per_row *
														Q6_K_REPACKED_GROUP_BYTES;
		for (int t0 = 0; t0 < m;) {
			int	  tile						  = m - t0 < 8 ? m - t0 : 8;
			float sums[8][Q6_K_REPACKED_ROWS] = {{0}};
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t  *block = group + (size_t)bi * Q6_K_REPACKED_GROUP_BYTES;
				const uint16_t *ds	  = (const uint16_t *)(block + Q6_K_REPACKED_OFF_D);
				__m256i			xv[8][8];
				float			xd[8];
				for (int c = 0; c < tile; c++) {
					const q8_k_block *xb = xq + (size_t)(t0 + c) * xq_row_stride_blocks + bi;
					xd[c]				 = xb->d;
					for (int jj = 0; jj < 8; jj++)
						xv[c][jj] = _mm256_loadu_si256((const __m256i *)(xb->qs + jj * 32));
				}
				for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
					const uint8_t *ql_r = block + Q6_K_REPACKED_OFF_QL + (size_t)r * 128;
					const uint8_t *qh_r = block + Q6_K_REPACKED_OFF_QH + (size_t)r * 64;
					const int8_t  *sc_r =
						(const int8_t *)(block + Q6_K_REPACKED_OFF_SCALES + (size_t)r * 16);
					__m256i ay[8];
					q6_k_unpack_ymm(ql_r, qh_r, ay);
					float d = f16_to_f32_fast(ds[r]);
					for (int c = 0; c < tile; c++)
						sums[c][r] =
							fmaf(xd[c] * d, (float)q6k_dot_ymm(ay, xv[c], sc_r), sums[c][r]);
				}
			}
			for (int c = 0; c < tile; c++)
				for (int r = 0; r < Q6_K_REPACKED_ROWS; r++)
					y[(size_t)(t0 + c) * y_row_stride + row + r] = sums[c][r];
			t0 += tile;
		}
	}
}

static inline void q3_k_scales_i32(const uint8_t *src, int32_t out[16]) {
	const uint32_t kmask1 = 0x03030303;
	const uint32_t kmask2 = 0x0f0f0f0f;
	uint32_t	   aux[4];
	memcpy(aux, src, 12);
	uint32_t tmp		 = aux[2];
	aux[2]				 = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
	aux[3]				 = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
	aux[0]				 = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
	aux[1]				 = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
	const int8_t *scales = (const int8_t *)aux;
	for (int i = 0; i < 16; i++)
		out[i] = (int32_t)scales[i] - 32;
}

static inline float q3_k_repacked_dot_block_avx2(const uint8_t *block, int r,
												 const q8_k_block *restrict xb) {
	const __m256i cmask = _mm256_set1_epi8(3);
	const __m256i four	= _mm256_set1_epi8(4);
	const __m256i zero	= _mm256_setzero_si256();

	const uint8_t *hm = block + Q3_K_REPACKED_OFF_HM + (size_t)r * 32;
	const uint8_t *qb = block + Q3_K_REPACKED_OFF_QS + (size_t)r * 64;
	int32_t		   scl[16];
	q3_k_scales_i32(block + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12, scl);

	__m256i dacc = zero;
	for (int half = 0; half < 2; half++) {
		__m256i qv	= _mm256_loadu_si256((const __m256i *)(qb + half * 32));
		__m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
		for (int j = 0; j < 4; j++) {
			__m256i tq	 = _mm256_and_si256(_mm256_srli_epi16(qv, 2 * j), cmask);
			__m256i bit	 = _mm256_set1_epi8((char)(1 << (j + 4 * half)));
			__m256i nset = _mm256_cmpeq_epi8(_mm256_and_si256(hmv, bit), zero);
			tq			 = _mm256_sub_epi8(tq, _mm256_and_si256(nset, four));
			__m256i xv	 = _mm256_loadu_si256((const __m256i *)(xb->qs + half * 128 + j * 32));
			__m256i dd	 = dotprod_s8_s8_i32_noclamp(tq, xv);
			int		si	 = half * 8 + 2 * j;
			__m256i sc	 = _mm256_setr_epi32(scl[si], scl[si], scl[si], scl[si], scl[si + 1],
											 scl[si + 1], scl[si + 1], scl[si + 1]);
			dacc		 = _mm256_add_epi32(dacc, _mm256_mullo_epi32(dd, sc));
		}
	}
	float d = f16_to_f32_fast(*(const uint16_t *)(block + Q3_K_REPACKED_OFF_D + (size_t)r * 2));
	return d * xb->d * (float)vreduce_add_epi32(dacc);
}

static void q3_k_repacked_q8_k_rows(const void *w, const q8_k_block *restrict xq, float *restrict y,
									int row_begin, int row_end, int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q3_K_REPACKED_ROWS); g < row_end;
		 g += Q3_K_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + ((size_t)g / Q3_K_REPACKED_ROWS) * (size_t)blocks_per_row *
										 Q3_K_REPACKED_GROUP_BYTES;
		float		   sumf[Q3_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *block		  = dgroup + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;
			const q8_k_block *restrict xb = &xq[bi];
			for (int r = 0; r < Q3_K_REPACKED_ROWS; r++)
				sumf[r] += q3_k_repacked_dot_block_avx2(block, r, xb);
		}
		for (int r = 0; r < Q3_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_q3_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	matmul_q3_k_q8_k_qonly_f32_generic(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
}

void matmul_q3_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	if (!repacked_k_prepare(w, xq, xq_row_stride_blocks, y, y_row_stride, &n, k, m,
							Q3_K_REPACKED_ROWS, 4, q3_k_repacked_q8_k_rows))
		return;
	for (int t = 0; t < m; t++)
		q3_k_repacked_q8_k_rows(w, xq + (size_t)t * xq_row_stride_blocks,
								y + (size_t)t * y_row_stride, 0, n, k);
}

typedef struct {
	size_t group_bytes;
	size_t off_d;
	size_t off_m;
	size_t off_qh;
	size_t off_qs;
	int	   rows;
	bool   has_qh;
	bool   has_min;
	int	   bias;
	bool   xq_has_scale;
} x86_repack_qx_layout;

static void repacked_qx_rows_range(const void *w, const void *xq, const x86_repack_qx_layout *l,
								   float *restrict y, int row_begin, int row_end, int k) {
	const int	   bpr = k / 32;
	const uint8_t *wb  = w;
	_Static_assert(Q5_0_REPACKED_ROWS == Q5_1_REPACKED_ROWS &&
					   Q5_0_REPACKED_ROWS >= Q4_1_REPACKED_ROWS,
				   "repacked row counts differ");
	for (int g = row_begin - (row_begin % l->rows); g < row_end; g += l->rows) {
		const uint8_t *dgroup					= wb + (size_t)(g / l->rows) * bpr * l->group_bytes;
		float		   sumf[Q5_0_REPACKED_ROWS] = {0};
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * l->group_bytes;
			const uint16_t *dd	 = (const uint16_t *)(dblk + l->off_d);
			const uint16_t *dm	 = l->has_min ? (const uint16_t *)(dblk + l->off_m) : NULL;
			const uint8_t  *dqh	 = l->has_qh ? dblk + l->off_qh : NULL;
			const uint8_t  *dq	 = dblk + l->off_qs;
			const uint8_t  *xb =
				(const uint8_t *)xq +
				(size_t)bi * (l->xq_has_scale ? sizeof(q8_1_block) : sizeof(q8_0_block));
			const int8_t *xq8 = (const int8_t *)(xb + (l->xq_has_scale ? 4u : 2u));
			const float	  dx  = f16_to_f32_fast(*(const uint16_t *)xb);
			const float sx = l->xq_has_scale ? f16_to_f32_fast(*(const uint16_t *)(xb + 2u)) : 0.0f;
			const __m128i bit_mask =
				_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
			const __m128i nib_mask = _mm_set1_epi8(0x0F);
			const __m128i bit_add  = _mm_set1_epi8(0x10);
			const __m256i bias_v   = _mm256_set1_epi8((char)l->bias);
			for (int r = 0; r < l->rows; r++) {
				const uint8_t *qs	= dq + (size_t)r * 16;
				int32_t		   sumi = 0;
				if (l->has_qh) {
					uint32_t qh;
					memcpy(&qh, dqh + (size_t)r * 4, 4);
					const __m128i qv	 = _mm_loadu_si128((const __m128i *)qs);
					const __m128i lo_nib = _mm_and_si128(qv, nib_mask);
					const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(qv, 4), nib_mask);
					const __m128i e0	 = _mm_and_si128(
						_mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)qh), bit_mask), bit_mask),
						bit_add);
					const __m128i e1 = _mm_and_si128(
						_mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)(qh >> 8)), bit_mask),
									   bit_mask),
						bit_add);
					const __m128i e2 = _mm_and_si128(
						_mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)(qh >> 16)), bit_mask),
									   bit_mask),
						bit_add);
					const __m128i e3 = _mm_and_si128(
						_mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)(qh >> 24)), bit_mask),
									   bit_mask),
						bit_add);
					const __m128i lo_bits = _mm_unpacklo_epi64(e0, e1);
					const __m128i hi_bits = _mm_unpacklo_epi64(e2, e3);
					__m256i		  vals	  = _mm256_inserti128_si256(
						_mm256_castsi128_si256(_mm_or_si128(lo_nib, lo_bits)),
						_mm_or_si128(hi_nib, hi_bits), 1);
					vals			 = _mm256_sub_epi8(vals, bias_v);
					const __m256i xv = _mm256_loadu_si256((const __m256i *)xq8);
					sumi			 = vreduce_add_epi32(dotprod_s8_s8_i32_noclamp(vals, xv));
				} else {
					for (int j = 0; j < 16; j++)
						sumi += (((qs[j] & 0xF) - l->bias) * (int32_t)xq8[j]) +
								(((qs[j] >> 4) - l->bias) * (int32_t)xq8[j + 16]);
				}
				float acc = sumf[r];
				if (l->has_min)
					acc = fmaf(f16_to_f32_fast(dm[r]), sx, acc);
				sumf[r] = fmaf(f16_to_f32_fast(dd[r]) * dx, (float)sumi, acc);
			}
		}
		for (int r = 0; r < l->rows; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

static void q4_1_repacked_rows_range(const void *w, const q8_1_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k) {
	const int	   bpr = k / 32;
	const uint8_t *wb  = w;
	for (int g = row_begin - (row_begin % Q4_1_REPACKED_ROWS); g < row_end;
		 g += Q4_1_REPACKED_ROWS) {
		const uint8_t *group =
			wb + (size_t)(g / Q4_1_REPACKED_ROWS) * bpr * Q4_1_REPACKED_GROUP_BYTES;
		__m128 acc_lo = _mm_setzero_ps();
		__m128 acc_hi = _mm_setzero_ps();
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t	 *blk	= group + (size_t)bi * Q4_1_REPACKED_GROUP_BYTES;
			const q8_1_block *xb	= xq + bi;
			const __m256i	  xq8	= _mm256_loadu_si256((const __m256i *)xb->qs);
			const __m128	  d_xq	= _mm_set1_ps(f16_to_f32_fast(xb->d));
			const __m128	  s_xq	= _mm_set1_ps(f16_to_f32_fast(xb->s));
			const uint16_t	 *d_ptr = (const uint16_t *)(blk + Q4_1_REPACKED_OFF_D);
			const uint16_t	 *m_ptr = (const uint16_t *)(blk + Q4_1_REPACKED_OFF_M);
			const uint8_t	 *qs	= blk + Q4_1_REPACKED_OFF_QS;

			__m256i dots[Q4_1_REPACKED_ROWS];
			for (int r = 0; r < Q4_1_REPACKED_ROWS; r++) {
				const __m128i q	  = _mm_loadu_si128((const __m128i *)(qs + (size_t)r * 16));
				const __m128i lo  = _mm_and_si128(q, _mm_set1_epi8(0x0F));
				const __m128i hi  = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
				const __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
				dots[r]			  = dotprod_u8_s8_i32(q32, xq8);
			}

			const __m128i sum0_3 = vreduce4_add_epi32(dots[0], dots[1], dots[2], dots[3]);
			const __m128i sum4_7 = vreduce4_add_epi32(dots[4], dots[5], dots[6], dots[7]);
			const __m256  d_w	 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)d_ptr));
			const __m256  m_w	 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)m_ptr));

			acc_lo = _mm_fmadd_ps(_mm256_castps256_ps128(m_w), s_xq, acc_lo);
			acc_hi = _mm_fmadd_ps(_mm256_extractf128_ps(m_w, 1), s_xq, acc_hi);
			acc_lo = _mm_fmadd_ps(_mm_cvtepi32_ps(sum0_3),
								  _mm_mul_ps(_mm256_castps256_ps128(d_w), d_xq), acc_lo);
			acc_hi = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4_7),
								  _mm_mul_ps(_mm256_extractf128_ps(d_w, 1), d_xq), acc_hi);
		}

		float lo[4], hi[4];
		_mm_storeu_ps(lo, acc_lo);
		_mm_storeu_ps(hi, acc_hi);
		for (int r = 0; r < 4; r++) {
			if (g + r >= row_begin && g + r < row_end)
				y[g + r] = lo[r];
			if (g + 4 + r >= row_begin && g + 4 + r < row_end)
				y[g + 4 + r] = hi[r];
		}
	}
}

static void q5_0_repacked_rows_range(const void *w, const q8_0_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k) {
	static const x86_repack_qx_layout l = {Q5_0_REPACKED_GROUP_BYTES,
										   Q5_0_REPACKED_OFF_D,
										   0,
										   Q5_0_REPACKED_OFF_QH,
										   Q5_0_REPACKED_OFF_QS,
										   Q5_0_REPACKED_ROWS,
										   true,
										   false,
										   16,
										   false};
	repacked_qx_rows_range(w, xq, &l, y, row_begin, row_end, k);
}

static void q5_1_repacked_rows_range(const void *w, const q8_1_block *restrict xq,
									 float *restrict y, int row_begin, int row_end, int k) {
	static const x86_repack_qx_layout l = {Q5_1_REPACKED_GROUP_BYTES,
										   Q5_1_REPACKED_OFF_D,
										   Q5_1_REPACKED_OFF_M,
										   Q5_1_REPACKED_OFF_QH,
										   Q5_1_REPACKED_OFF_QS,
										   Q5_1_REPACKED_ROWS,
										   true,
										   true,
										   0,
										   true};
	repacked_qx_rows_range(w, xq, &l, y, row_begin, row_end, k);
}

static inline int32_t lane_sum_epi32(__m128i v) {
	v = _mm_hadd_epi32(v, v);
	v = _mm_hadd_epi32(v, v);
	return _mm_cvtsi128_si32(v);
}

static void iq_nk_repacked_rows_range(const void *w, const q8_k_block *restrict xq,
									  float *restrict y, int row_begin, int row_end, int k,
									  const int8_t *cb, float factor, size_t row_bytes,
									  size_t off_scales, size_t off_qs, int nscales) {
	const int	   bpr	 = k / 256;
	const size_t   group = row_bytes * IQ4_XS_REPACKED_ROWS;
	const uint8_t *wb	 = w;
	const __m256i  table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)cb));
	const __m128i  nib	 = _mm_set1_epi8(0x0F);
	for (int g = row_begin - (row_begin % IQ4_XS_REPACKED_ROWS); g < row_end;
		 g += IQ4_XS_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + (size_t)(g / IQ4_XS_REPACKED_ROWS) * bpr * group;
		float		   acc[IQ4_XS_REPACKED_ROWS] = {0};
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t	 *blk	 = dgroup + (size_t)bi * group;
			const uint16_t	 *dd	 = (const uint16_t *)(blk + IQ4_XS_REPACKED_OFF_D);
			const int8_t	 *scales = (const int8_t *)(blk + off_scales);
			const uint8_t	 *qs_all = blk + off_qs;
			const q8_k_block *xb	 = &xq[bi];
			const float		  dx	 = xb->d;
			for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
				const uint8_t *qrow = qs_all + (size_t)r * 128;
				const int8_t  *sc	= scales + r * nscales;
				int32_t		   tot	= 0;
				for (int ib = 0; ib < 8; ib++) {
					const __m128i q	   = _mm_loadu_si128((const __m128i *)(qrow + (size_t)ib * 16));
					const __m128i lo   = _mm_and_si128(q, nib);
					const __m128i hi   = _mm_and_si128(_mm_srli_epi16(q, 4), nib);
					const __m256i idx  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
					const __m256i vals = _mm256_shuffle_epi8(table, idx);
					const __m256i xv   = _mm256_loadu_si256((const __m256i *)(xb->qs + ib * 32));
					const __m256i d	   = dotprod_s8_s8_i32_noclamp(vals, xv);
					const int32_t s0   = lane_sum_epi32(_mm256_castsi256_si128(d));
					const int32_t s1   = lane_sum_epi32(_mm256_extracti128_si256(d, 1));
					if (nscales == 16)
						tot += sc[2 * ib + 0] * s0 + sc[2 * ib + 1] * s1;
					else
						tot += sc[ib] * (s0 + s1);
				}
				acc[r] += f16_to_f32_fast(dd[r]) * dx * factor * (float)tot;
			}
		}
		for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = acc[r];
		}
	}
}

static void iq_nk_repacked_matmul(const void *w, const q8_k_block *restrict xq,
								  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								  int n, int k, int m, const int8_t *cb, float factor,
								  size_t row_bytes, size_t off_scales, size_t off_qs, int nscales) {
	for (int t = 0; t < m; t++)
		iq_nk_repacked_rows_range(w, xq + (size_t)t * xq_row_stride_blocks,
								  y + (size_t)t * y_row_stride, 0, n, k, cb, factor, row_bytes,
								  off_scales, off_qs, nscales);
}

void matmul_iq2_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	iq_nk_repacked_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m,
						  iq2_repacked_decode, 0.125f, IQ2_XXS_REPACKED_ROW_BYTES,
						  IQ2_XXS_REPACKED_OFF_SCALES, IQ2_XXS_REPACKED_OFF_QS, 8);
}

void matmul_iq2_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	iq_nk_repacked_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m,
						  iq2_repacked_decode, 0.125f, IQ2_S_REPACKED_ROW_BYTES,
						  IQ2_S_REPACKED_OFF_SCALES, IQ2_S_REPACKED_OFF_QS, 16);
}

void matmul_iq3_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	iq_nk_repacked_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m,
						  iq3_xxs_repacked_decode, 0.25f, IQ3_XXS_REPACKED_ROW_BYTES,
						  IQ3_XXS_REPACKED_OFF_SCALES, IQ3_XXS_REPACKED_OFF_QS, 8);
}

void matmul_iq4_xs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										   size_t	   xq_row_stride_blocks, float *restrict y,
										   int y_row_stride, int n, int k, int m) {
	iq_nk_repacked_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, kvalues_iq4nl,
						  1.0f, IQ4_XS_REPACKED_ROW_BYTES, IQ4_XS_REPACKED_OFF_SCALES,
						  IQ4_XS_REPACKED_OFF_QS, 8);
}

static inline void q4k_block_dot(const q4_k_block *b, const q8_k_block *xb, int32_t *sumi_out,
								 int32_t *summ_out) {
	const uint8_t *restrict qbytes = b->qs;
	const uint8_t *restrict sc	   = b->scales;
	const int8_t *restrict xq8	   = xb->qs;
	const int16_t *restrict bs	   = xb->bsums;
	__m256i		  sumi_v		   = _mm256_setzero_si256();
	int32_t		  summ			   = 0;
	int			  is			   = 0;
	int			  ib			   = 0;
	const __m256i lo_mask		   = _mm256_set1_epi8(0x0F);
	for (int g = 0; g < 4; g++) {
		uint8_t scu8;
		uint8_t mu8;
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		int s0 = scu8;
		int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		int s1					   = scu8;
		int m1					   = mu8;
		const uint8_t *restrict qg = qbytes + (g * 32);
		const int8_t *restrict xq0 = xq8 + (g * 64);
		const int8_t *restrict xq1 = xq8 + (g * 64) + 32;
		const __m256i qg_v		   = _mm256_loadu_si256((const __m256i *)qg);
		const __m256i lo_u		   = _mm256_and_si256(qg_v, lo_mask);
		const __m256i hi_u		   = _mm256_and_si256(_mm256_srli_epi16(qg_v, 4), lo_mask);
		const __m256i xq0v		   = _mm256_loadu_si256((const __m256i *)xq0);
		const __m256i xq1v		   = _mm256_loadu_si256((const __m256i *)xq1);
		const __m256i d0		   = dotprod_u8_s8_i32(lo_u, xq0v);
		const __m256i d1		   = dotprod_u8_s8_i32(hi_u, xq1v);
		sumi_v = _mm256_add_epi32(sumi_v,
								  _mm256_add_epi32(_mm256_mullo_epi32(d0, _mm256_set1_epi32(s0)),
												   _mm256_mullo_epi32(d1, _mm256_set1_epi32(s1))));
		summ += m0 * (int32_t)((int32_t)bs[ib] + (int32_t)bs[ib + 1]);
		ib += 2;
		summ += m1 * (int32_t)((int32_t)bs[ib] + (int32_t)bs[ib + 1]);
		ib += 2;
		is += 2;
	}
	*sumi_out = vreduce_add_epi32(sumi_v);
	*summ_out = summ;
}

MK_X86_ROW_DRIVER(matmul_q4_k_q8_k_qonly_f32_row, q4_k_block, q8_k_block, 256, mk_x86_q4_k_acc)

#define NR 8
void matmul_q4_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q4_k_block);
	const q4_k_block *Wb			 = w;
	int				  i				 = 0;
	const __m256i	  lo_mask		 = _mm256_set1_epi8(0x0F);

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 0 ? blocks_per_row : 0;

		static _Thread_local __m256i(*wlo_cache)[MR][4]	  = NULL;
		static _Thread_local __m256i(*whi_cache)[MR][4]	  = NULL;
		static _Thread_local int32_t (*s_lo_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*s_hi_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*m_lo_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*m_hi_cache)[MR][4] = NULL;
		static _Thread_local float (*d_w_cache)[MR]		  = NULL;
		static _Thread_local float (*dmin_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap				  = 0;

		if (n_bi_tiles > 0) {
			if (cache_cap < n_bi_tiles || !d_w_cache) {
				wlo_cache	 = grow_avx_cache(wlo_cache, (size_t)n_bi_tiles, sizeof(*wlo_cache));
				whi_cache	 = grow_avx_cache(whi_cache, (size_t)n_bi_tiles, sizeof(*whi_cache));
				s_lo_cache	 = xrealloc(s_lo_cache, sizeof(*s_lo_cache) * n_bi_tiles);
				s_hi_cache	 = xrealloc(s_hi_cache, sizeof(*s_hi_cache) * n_bi_tiles);
				m_lo_cache	 = xrealloc(m_lo_cache, sizeof(*m_lo_cache) * n_bi_tiles);
				m_hi_cache	 = xrealloc(m_hi_cache, sizeof(*m_hi_cache) * n_bi_tiles);
				d_w_cache	 = xrealloc(d_w_cache, sizeof(*d_w_cache) * n_bi_tiles);
				dmin_w_cache = xrealloc(dmin_w_cache, sizeof(*dmin_w_cache) * n_bi_tiles);
				cache_cap	 = n_bi_tiles;
				tlocal_register((void **)&wlo_cache);
				tlocal_register((void **)&whi_cache);
				tlocal_register((void **)&s_lo_cache);
				tlocal_register((void **)&s_hi_cache);
				tlocal_register((void **)&m_lo_cache);
				tlocal_register((void **)&m_hi_cache);
				tlocal_register((void **)&d_w_cache);
				tlocal_register((void **)&dmin_w_cache);
			}

			for (int bi = 0; bi < n_bi_tiles; bi++) {
				if (bi + 1 < blocks_per_row) {
					for (int r = 0; r < MR; r++)
						__builtin_prefetch(row_base[r] + ((size_t)(bi + 1) * sizeof(q4_k_block)), 0,
										   1);
				}
				for (int r = 0; r < MR; r++) {
					const q4_k_block *restrict b =
						(const q4_k_block *)(row_base[r] + ((size_t)bi * sizeof(q4_k_block)));
					d_w_cache[bi][r]			   = f16_to_f32_fast(b->d);
					dmin_w_cache[bi][r]			   = f16_to_f32_fast(b->dmin);
					const uint8_t *restrict qbytes = b->qs;
					const uint8_t *restrict sc	   = b->scales;

					int is = 0;
					for (int g = 0; g < 4; g++) {
						uint8_t scu8;
						uint8_t mu8;
						get_scale_min_k4(is + 0, sc, &scu8, &mu8);
						s_lo_cache[bi][r][g] = (int32_t)scu8;
						m_lo_cache[bi][r][g] = (int32_t)mu8;
						get_scale_min_k4(is + 1, sc, &scu8, &mu8);
						s_hi_cache[bi][r][g] = (int32_t)scu8;
						m_hi_cache[bi][r][g] = (int32_t)mu8;
						is += 2;

						const __m256i qg_v = _mm256_loadu_si256((const __m256i *)(qbytes + g * 32));
						wlo_cache[bi][r][g] = _mm256_and_si256(qg_v, lo_mask);
						whi_cache[bi][r][g] = _mm256_and_si256(_mm256_srli_epi16(qg_v, 4), lo_mask);
					}
				}
			}
		}

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m256 acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = _mm256_setzero_ps();

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				__m256i(*wlo)[4]   = wlo_cache[bi];
				__m256i(*whi)[4]   = whi_cache[bi];
				int32_t (*s_lo)[4] = s_lo_cache[bi];
				int32_t (*s_hi)[4] = s_hi_cache[bi];
				int32_t (*m_lo)[4] = m_lo_cache[bi];
				int32_t (*m_hi)[4] = m_hi_cache[bi];
				float *d_w		   = d_w_cache[bi];
				float *dmin_w	   = dmin_w_cache[bi];

				int32_t sumi_arr[MR][NR];
				int32_t summ_arr[MR][NR];
				float	xd_arr[NR];

				for (int c = 0; c < NR; c++) {
					const q8_k_block *restrict xb = &xrow[c][bi];
					xd_arr[c]					  = xb->d;
					const int8_t *restrict xq8	  = xb->qs;
					const int16_t *restrict bs	  = xb->bsums;

					int32_t bsum_pre[8];
					for (int g = 0; g < 4; g++) {
						int ib				  = g * 4;
						bsum_pre[g * 2]		  = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
						bsum_pre[(g * 2) + 1] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
					}

					__m256i xq0_v[4];
					__m256i xq1_v[4];
					for (int g = 0; g < 4; g++) {
						xq0_v[g] = _mm256_loadu_si256((const __m256i *)(xq8 + g * 64));
						xq1_v[g] = _mm256_loadu_si256((const __m256i *)(xq8 + g * 64 + 32));
					}

					for (int r = 0; r < MR; r++) {
						__m256i acc	 = _mm256_setzero_si256();
						int32_t summ = 0;
						for (int g = 0; g < 4; g++) {
							__m256i d0 = dotprod_u8_s8_i32(wlo[r][g], xq0_v[g]);
							__m256i d1 = dotprod_u8_s8_i32(whi[r][g], xq1_v[g]);
							acc		   = _mm256_add_epi32(
								acc, _mm256_add_epi32(
										 _mm256_mullo_epi32(d0, _mm256_set1_epi32(s_lo[r][g])),
										 _mm256_mullo_epi32(d1, _mm256_set1_epi32(s_hi[r][g]))));
							summ += m_lo[r][g] * bsum_pre[g * 2];
							summ += m_hi[r][g] * bsum_pre[(g * 2) + 1];
						}
						sumi_arr[r][c] = vreduce_add_epi32(acc);
						summ_arr[r][c] = summ;
					}
				}

				const __m256 xd_vec = _mm256_loadu_ps(xd_arr);
				for (int r = 0; r < MR; r++) {
					__m256 sumi_f =
						_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(sumi_arr[r])));
					__m256 summ_f =
						_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(summ_arr[r])));
					__m256 d_w_v	= _mm256_set1_ps(d_w[r]);
					__m256 dmin_w_v = _mm256_set1_ps(dmin_w[r]);
					__m256 val = _mm256_fmsub_ps(d_w_v, sumi_f, _mm256_mul_ps(dmin_w_v, summ_f));
					acc_row[r] = _mm256_fmadd_ps(xd_vec, val, acc_row[r]);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[8];
				_mm256_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q4_k_q8_k_qonly_f32_row((const uint8_t *)Wb + ((size_t)i * row_stride),
										   xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_k_block *row =
			(const q4_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q4_k_block *restrict b  = &row[bi];
				const q8_k_block *restrict xb = &xrow[bi];
				float	d					  = f16_to_f32_fast(b->d);
				float	dmin				  = f16_to_f32_fast(b->dmin);
				float	xd					  = xb->d;
				int32_t sumi;
				int32_t summ;
				q4k_block_dot(b, xb, &sumi, &summ);
				sumf = fmaf(xd, fmaf(d, (float)sumi, -(dmin * (float)summ)), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}
#undef NR

static inline void q5k_block_dot(const q5_k_block *b, const q8_k_block *xb, int32_t *sumi_out,
								 int32_t *summ_out) {
	const uint8_t *restrict qbytes = b->qs;
	const uint8_t *restrict qh	   = b->qh;
	const uint8_t *restrict sc	   = b->scales;
	const int8_t *restrict xq8	   = xb->qs;
	const int16_t *restrict bs	   = xb->bsums;
	int32_t		  sumi			   = 0;
	int32_t		  summ			   = 0;
	int			  is			   = 0;
	int			  ib			   = 0;
	uint8_t		  u1			   = 1;
	uint8_t		  u2			   = 2;
	const __m128i zero			   = _mm_setzero_si128();
	const __m128i mask_0F		   = _mm_set1_epi8(0x0F);
	const __m128i mask_16		   = _mm_set1_epi8(16);

	for (int g = 0; g < 4; g++) {
		uint8_t scu8;
		uint8_t mu8;
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		int s0 = scu8;
		int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		int s1						= scu8;
		int m1						= mu8;
		const uint8_t *restrict qsg = qbytes + (g * 32);
		const int8_t *restrict xq0	= xq8 + (g * 64);
		const int8_t *restrict xq1	= xq8 + (g * 64) + 32;
		int32_t d0					= 0;
		int32_t d1					= 0;
		__m128i u1_vec				= _mm_set1_epi8((char)u1);
		__m128i u2_vec				= _mm_set1_epi8((char)u2);

		for (int half = 0; half < 2; half++) {
			__m128i qg_v	  = _mm_loadu_si128((const __m128i *)(qsg + half * 16));
			__m128i qh_v	  = _mm_loadu_si128((const __m128i *)(qh + half * 16));
			__m128i lo_nibble = _mm_and_si128(qg_v, mask_0F);
			__m128i hi_nibble = _mm_and_si128(_mm_srli_epi16(qg_v, 4), mask_0F);
			__m128i bit0	  = _mm_and_si128(qh_v, u1_vec);
			__m128i bit1	  = _mm_and_si128(qh_v, u2_vec);
			__m128i add0	  = _mm_andnot_si128(_mm_cmpeq_epi8(bit0, zero), mask_16);
			__m128i add1	  = _mm_andnot_si128(_mm_cmpeq_epi8(bit1, zero), mask_16);
			__m128i lo_u	  = _mm_add_epi8(lo_nibble, add0);
			__m128i hi_u	  = _mm_add_epi8(hi_nibble, add1);
			__m128i xq0v	  = _mm_loadu_si128((const __m128i *)(xq0 + half * 16));
			__m128i xq1v	  = _mm_loadu_si128((const __m128i *)(xq1 + half * 16));
			d0 += dot16_u8_s8(lo_u, xq0v);
			d1 += dot16_u8_s8(hi_u, xq1v);
		}

		sumi += (s0 * d0) + (s1 * d1);
		summ += m0 * (int32_t)((int32_t)bs[ib] + (int32_t)bs[ib + 1]);
		summ += m1 * (int32_t)((int32_t)bs[ib + 2] + (int32_t)bs[ib + 3]);
		ib += 4;
		is += 2;
		u1 <<= 2;
		u2 <<= 2;
	}
	*sumi_out = sumi;
	*summ_out = summ;
}

MK_X86_ROW_DRIVER(matmul_q5_k_q8_k_qonly_f32_row, q5_k_block, q8_k_block, 256, mk_x86_q5_k_acc)

#define NR 4
void matmul_q5_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q5_k_block);
	const q5_k_block *Wb			 = w;
	int				  i				 = 0;

	const __m128i zero	  = _mm_setzero_si128();
	const __m128i mask_0F = _mm_set1_epi8(0x0F);
	const __m128i mask_16 = _mm_set1_epi8(16);

	for (; i + MATMUL_MR <= n; i += MATMUL_MR) {
		const uint8_t *row_base[MATMUL_MR];
		for (int r = 0; r < MATMUL_MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 0 ? blocks_per_row : 0;

		static _Thread_local __m128i(*lo_cache)[MATMUL_MR][4][2] = NULL;
		static _Thread_local __m128i(*hi_cache)[MATMUL_MR][4][2] = NULL;
		static _Thread_local int32_t (*s0_cache)[MATMUL_MR][4]	 = NULL;
		static _Thread_local int32_t (*s1_cache)[MATMUL_MR][4]	 = NULL;
		static _Thread_local int32_t (*m0_cache)[MATMUL_MR][4]	 = NULL;
		static _Thread_local int32_t (*m1_cache)[MATMUL_MR][4]	 = NULL;
		static _Thread_local float (*d_cache)[MATMUL_MR]		 = NULL;
		static _Thread_local float (*dmin_cache)[MATMUL_MR]		 = NULL;
		static _Thread_local int cache_cap						 = 0;

		if (n_bi_tiles > 0) {
			if (cache_cap < n_bi_tiles || !lo_cache) {
				lo_cache   = xrealloc(lo_cache, sizeof(*lo_cache) * n_bi_tiles);
				hi_cache   = xrealloc(hi_cache, sizeof(*hi_cache) * n_bi_tiles);
				s0_cache   = xrealloc(s0_cache, sizeof(*s0_cache) * n_bi_tiles);
				s1_cache   = xrealloc(s1_cache, sizeof(*s1_cache) * n_bi_tiles);
				m0_cache   = xrealloc(m0_cache, sizeof(*m0_cache) * n_bi_tiles);
				m1_cache   = xrealloc(m1_cache, sizeof(*m1_cache) * n_bi_tiles);
				d_cache	   = xrealloc(d_cache, sizeof(*d_cache) * n_bi_tiles);
				dmin_cache = xrealloc(dmin_cache, sizeof(*dmin_cache) * n_bi_tiles);
				cache_cap  = n_bi_tiles;
				tlocal_register((void **)&lo_cache);
				tlocal_register((void **)&hi_cache);
				tlocal_register((void **)&s0_cache);
				tlocal_register((void **)&s1_cache);
				tlocal_register((void **)&m0_cache);
				tlocal_register((void **)&m1_cache);
				tlocal_register((void **)&d_cache);
				tlocal_register((void **)&dmin_cache);
			}

			for (int bi = 0; bi < n_bi_tiles; bi++) {
				if (bi + 1 < blocks_per_row) {
					for (int r = 0; r < MATMUL_MR; r++)
						__builtin_prefetch(row_base[r] + ((size_t)(bi + 1) * sizeof(q5_k_block)), 0,
										   1);
				}

				for (int r = 0; r < MATMUL_MR; r++) {
					const q5_k_block *restrict b =
						(const q5_k_block *)(row_base[r] + ((size_t)bi * sizeof(q5_k_block)));
					d_cache[bi][r]				   = f16_to_f32_fast(b->d);
					dmin_cache[bi][r]			   = f16_to_f32_fast(b->dmin);
					const uint8_t *restrict qbytes = b->qs;
					const uint8_t *restrict qh	   = b->qh;
					const uint8_t *restrict sc	   = b->scales;

					int		is = 0;
					uint8_t u1 = 1;
					uint8_t u2 = 2;

					for (int g = 0; g < 4; g++) {
						uint8_t scu8;
						uint8_t mu8;
						get_scale_min_k4(is + 0, sc, &scu8, &mu8);
						s0_cache[bi][r][g] = (int32_t)scu8;
						m0_cache[bi][r][g] = (int32_t)mu8;
						get_scale_min_k4(is + 1, sc, &scu8, &mu8);
						s1_cache[bi][r][g] = (int32_t)scu8;
						m1_cache[bi][r][g] = (int32_t)mu8;
						is += 2;

						const uint8_t *restrict qsg = qbytes + (g * 32);
						__m128i u1_vec				= _mm_set1_epi8((char)u1);
						__m128i u2_vec				= _mm_set1_epi8((char)u2);

						for (int half = 0; half < 2; half++) {
							__m128i qg_v	  = _mm_loadu_si128((const __m128i *)(qsg + half * 16));
							__m128i qh_v	  = _mm_loadu_si128((const __m128i *)(qh + half * 16));
							__m128i lo_nibble = _mm_and_si128(qg_v, mask_0F);
							__m128i hi_nibble = _mm_and_si128(_mm_srli_epi16(qg_v, 4), mask_0F);
							__m128i bit0	  = _mm_and_si128(qh_v, u1_vec);
							__m128i bit1	  = _mm_and_si128(qh_v, u2_vec);
							__m128i add0 = _mm_andnot_si128(_mm_cmpeq_epi8(bit0, zero), mask_16);
							__m128i add1 = _mm_andnot_si128(_mm_cmpeq_epi8(bit1, zero), mask_16);
							__m128i lo_u = _mm_add_epi8(lo_nibble, add0);
							__m128i hi_u = _mm_add_epi8(hi_nibble, add1);
							lo_cache[bi][r][g][half] = lo_u;
							hi_cache[bi][r][g][half] = hi_u;
						}

						u1 <<= 2;
						u2 <<= 2;
					}
				}
			}
		}

		int t = 0;
		for (; t + NR <= m; t += NR) {
			__m128 acc_row[MATMUL_MR];
			for (int r = 0; r < MATMUL_MR; r++)
				acc_row[r] = _mm_setzero_ps();

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				__m128i(*lo)[4][2] = lo_cache[bi];
				__m128i(*hi)[4][2] = hi_cache[bi];
				int32_t (*s0)[4]   = s0_cache[bi];
				int32_t (*s1)[4]   = s1_cache[bi];
				int32_t (*m0)[4]   = m0_cache[bi];
				int32_t (*m1)[4]   = m1_cache[bi];
				float *d		   = d_cache[bi];
				float *dmin		   = dmin_cache[bi];

				int32_t sumi_arr[MATMUL_MR][NR];
				int32_t summ_arr[MATMUL_MR][NR];
				float	xd_arr[NR];

				for (int c = 0; c < NR; c++) {
					const q8_k_block *restrict xb = &xrow[c][bi];
					xd_arr[c]					  = xb->d;
					const int8_t *restrict xq8	  = xb->qs;
					const int16_t *restrict bs	  = xb->bsums;

					__m128i xq_cache[4][2][2];
					for (int g = 0; g < 4; g++) {
						const int8_t *xq0 = xq8 + (g * 64);
						const int8_t *xq1 = xq8 + (g * 64) + 32;
						for (int half = 0; half < 2; half++) {
							xq_cache[g][half][0] =
								_mm_loadu_si128((const __m128i *)(xq0 + half * 16));
							xq_cache[g][half][1] =
								_mm_loadu_si128((const __m128i *)(xq1 + half * 16));
						}
					}

					for (int r = 0; r < MATMUL_MR; r++) {
						int32_t sumi = 0;
						int32_t summ = 0;
						int		ib	 = 0;

						for (int g = 0; g < 4; g++) {
							int32_t d0 = 0;
							int32_t d1 = 0;
							for (int half = 0; half < 2; half++) {
								d0 += dot16_u8_s8(lo[r][g][half], xq_cache[g][half][0]);
								d1 += dot16_u8_s8(hi[r][g][half], xq_cache[g][half][1]);
							}

							sumi += (s0[r][g] * d0) + (s1[r][g] * d1);
							summ += m0[r][g] * (int32_t)((int32_t)bs[ib] + (int32_t)bs[ib + 1]);
							summ += m1[r][g] * (int32_t)((int32_t)bs[ib + 2] + (int32_t)bs[ib + 3]);
							ib += 4;
						}
						sumi_arr[r][c] = sumi;
						summ_arr[r][c] = summ;
					}
				}

				const __m128 xd_vec = _mm_loadu_ps(xd_arr);
				for (int r = 0; r < MATMUL_MR; r++) {
					__m128 sumi_f =
						_mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *)(sumi_arr[r])));
					__m128 summ_f =
						_mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *)(summ_arr[r])));
					__m128 d_v	  = _mm_set1_ps(d[r]);
					__m128 dmin_v = _mm_set1_ps(dmin[r]);
					__m128 val	  = _mm_fmsub_ps(d_v, sumi_f, _mm_mul_ps(dmin_v, summ_f));
					acc_row[r]	  = _mm_fmadd_ps(xd_vec, val, acc_row[r]);
				}
			}

			for (int r = 0; r < MATMUL_MR; r++) {
				float tmp[4];
				_mm_storeu_ps(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q5_k_q8_k_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MATMUL_MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_k_block *row =
			(const q5_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q5_k_q8_k_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#undef NR

static inline float x86_dot16_finish(__m256 acc0, __m256 acc1, const float *a, const float *b,
									 int j, int k) {
	if (j < k) {
		float lane[NUM_DOT_LANES];
		_mm256_storeu_ps(lane, acc0);
		_mm256_storeu_ps(lane + 8, acc1);
		for (; j < k; j++)
			lane[j & (NUM_DOT_LANES - 1)] = fmaf(a[j], b[j], lane[j & (NUM_DOT_LANES - 1)]);
		acc0 = _mm256_loadu_ps(lane);
		acc1 = _mm256_loadu_ps(lane + 8);
	}
	__m256 sum8 = _mm256_add_ps(acc0, acc1);
	__m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
	sum4		= _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
	return _mm_cvtss_f32(_mm_add_ss(sum4, _mm_shuffle_ps(sum4, sum4, 1)));
}

void matmul_f32_f32(const float *restrict w, const float *restrict x, float *restrict y, int n,
					int k) {
	const int mr = 4;
	int		  i	 = 0;
	for (; i + mr <= n; i += mr) {
		const float *rows[4];
		__m256		 acc[4][2];
		for (int r = 0; r < mr; r++) {
			rows[r]	  = w + ((size_t)(i + r) * k);
			acc[r][0] = _mm256_setzero_ps();
			acc[r][1] = _mm256_setzero_ps();
		}
		int j = 0;
		for (; j + 16 <= k; j += 16) {
			__builtin_prefetch(x + j + 64, 0, 1);
			__m256 x0 = _mm256_loadu_ps(x + j);
			__m256 x1 = _mm256_loadu_ps(x + j + 8);
			for (int r = 0; r < mr; r++) {
				__builtin_prefetch(rows[r] + j + 64, 0, 1);
				acc[r][0] = _mm256_fmadd_ps(_mm256_loadu_ps(rows[r] + j), x0, acc[r][0]);
				acc[r][1] = _mm256_fmadd_ps(_mm256_loadu_ps(rows[r] + j + 8), x1, acc[r][1]);
			}
		}
		for (int r = 0; r < mr; r++)
			y[i + r] = x86_dot16_finish(acc[r][0], acc[r][1], rows[r], x, j, k);
	}
	for (; i < n; i++)
		y[i] = dot_f32(w + ((size_t)i * k), x, k);
}

void matmul_f32_f32_batch(const float *restrict w, const float *restrict x, float *restrict y,
						  int n, int k, int m, int x_row_stride, int y_row_stride) {
	const int MB = 2;
	const int NR = 2;
	int		  mb = 0;
	for (; mb + MB <= m; mb += MB) {
		const float *xb[2];
		for (int t = 0; t < MB; t++)
			xb[t] = x + (size_t)(mb + t) * x_row_stride;

		int i = 0;
		for (; i + NR <= n; i += NR) {
			const float *rows[2];
			for (int r = 0; r < NR; r++)
				rows[r] = w + (size_t)(i + r) * k;

			__m256 acc[2][2][2];
			for (int t = 0; t < MB; t++)
				for (int r = 0; r < NR; r++) {
					acc[t][r][0] = _mm256_setzero_ps();
					acc[t][r][1] = _mm256_setzero_ps();
				}

			int j = 0;
			for (; j + 16 <= k; j += 16) {
				if (j + 64 < k) {
					__builtin_prefetch(xb[0] + j + 64, 0, 1);
					for (int r = 0; r < NR; r++)
						__builtin_prefetch(rows[r] + j + 64, 0, 1);
				}
				__m256 w0[2];
				__m256 w1[2];
				for (int r = 0; r < NR; r++) {
					w0[r] = _mm256_loadu_ps(rows[r] + j);
					w1[r] = _mm256_loadu_ps(rows[r] + j + 8);
				}
				for (int t = 0; t < MB; t++) {
					__m256 x0 = _mm256_loadu_ps(xb[t] + j);
					__m256 x1 = _mm256_loadu_ps(xb[t] + j + 8);
					for (int r = 0; r < NR; r++) {
						acc[t][r][0] = _mm256_fmadd_ps(w0[r], x0, acc[t][r][0]);
						acc[t][r][1] = _mm256_fmadd_ps(w1[r], x1, acc[t][r][1]);
					}
				}
			}
			for (int t = 0; t < MB; t++)
				for (int r = 0; r < NR; r++)
					y[(size_t)(mb + t) * y_row_stride + i + r] =
						x86_dot16_finish(acc[t][r][0], acc[t][r][1], rows[r], xb[t], j, k);
		}
		for (; i < n; i++)
			for (int t = 0; t < MB; t++)
				y[(size_t)(mb + t) * y_row_stride + i] = dot_f32(w + (size_t)i * k, xb[t], k);
	}
	for (; mb < m; mb++)
		matmul_f32_f32(w, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride, n, k);
}

static inline __m256 x86_load_f16x8(const uint16_t *p) {
	return loadu_f16x8_to_ps(p);
}

static inline __m256 x86_load_bf16x8(const uint16_t *p) {
	return _mm256_castsi256_ps(
		_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}

static inline float x86_cvt_f16(uint16_t h) {
	return f16_to_f32_fast(h);
}

static inline float x86_cvt_bf16(uint16_t h) {
	return num_bits_f32((uint32_t)h << 16);
}

#define X86_HALF_MATMUL(SUF)                                                                       \
	static inline float x86_half_##SUF##_finish(__m256 acc0, __m256 acc1, const float *x,          \
												const uint16_t *w, int j, int k) {                 \
		if (j < k) {                                                                               \
			float lane[NUM_DOT_LANES];                                                             \
			_mm256_storeu_ps(lane, acc0);                                                          \
			_mm256_storeu_ps(lane + 8, acc1);                                                      \
			for (; j < k; j++)                                                                     \
				lane[j & (NUM_DOT_LANES - 1)] =                                                    \
					fmaf(x[j], x86_cvt_##SUF(w[j]), lane[j & (NUM_DOT_LANES - 1)]);                \
			acc0 = _mm256_loadu_ps(lane);                                                          \
			acc1 = _mm256_loadu_ps(lane + 8);                                                      \
		}                                                                                          \
		__m256 sum8 = _mm256_add_ps(acc0, acc1);                                                   \
		__m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));    \
		sum4		= _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));                                 \
		return _mm_cvtss_f32(_mm_add_ss(sum4, _mm_shuffle_ps(sum4, sum4, 1)));                     \
	}                                                                                              \
                                                                                                   \
	void matmul_##SUF##_f32(const void *restrict w, const float *restrict x, float *restrict y,    \
							int n, int k) {                                                        \
		const uint16_t *Wb = w;                                                                    \
		int				i  = 0;                                                                    \
		for (; i + 4 <= n; i += 4) {                                                               \
			const uint16_t *r0	= Wb + ((size_t)(i + 0) * k);                                      \
			const uint16_t *r1	= Wb + ((size_t)(i + 1) * k);                                      \
			const uint16_t *r2	= Wb + ((size_t)(i + 2) * k);                                      \
			const uint16_t *r3	= Wb + ((size_t)(i + 3) * k);                                      \
			__m256			a00 = _mm256_setzero_ps();                                             \
			__m256			a01 = _mm256_setzero_ps();                                             \
			__m256			a10 = _mm256_setzero_ps();                                             \
			__m256			a11 = _mm256_setzero_ps();                                             \
			__m256			a20 = _mm256_setzero_ps();                                             \
			__m256			a21 = _mm256_setzero_ps();                                             \
			__m256			a30 = _mm256_setzero_ps();                                             \
			__m256			a31 = _mm256_setzero_ps();                                             \
			int				j	= 0;                                                               \
			for (; j + 16 <= k; j += 16) {                                                         \
				__m256 x0 = _mm256_loadu_ps(x + j);                                                \
				__m256 x1 = _mm256_loadu_ps(x + j + 8);                                            \
				a00		  = _mm256_fmadd_ps(x0, x86_load_##SUF##x8(r0 + j), a00);                  \
				a01		  = _mm256_fmadd_ps(x1, x86_load_##SUF##x8(r0 + j + 8), a01);              \
				a10		  = _mm256_fmadd_ps(x0, x86_load_##SUF##x8(r1 + j), a10);                  \
				a11		  = _mm256_fmadd_ps(x1, x86_load_##SUF##x8(r1 + j + 8), a11);              \
				a20		  = _mm256_fmadd_ps(x0, x86_load_##SUF##x8(r2 + j), a20);                  \
				a21		  = _mm256_fmadd_ps(x1, x86_load_##SUF##x8(r2 + j + 8), a21);              \
				a30		  = _mm256_fmadd_ps(x0, x86_load_##SUF##x8(r3 + j), a30);                  \
				a31		  = _mm256_fmadd_ps(x1, x86_load_##SUF##x8(r3 + j + 8), a31);              \
			}                                                                                      \
			y[i + 0] = x86_half_##SUF##_finish(a00, a01, x, r0, j, k);                             \
			y[i + 1] = x86_half_##SUF##_finish(a10, a11, x, r1, j, k);                             \
			y[i + 2] = x86_half_##SUF##_finish(a20, a21, x, r2, j, k);                             \
			y[i + 3] = x86_half_##SUF##_finish(a30, a31, x, r3, j, k);                             \
		}                                                                                          \
		for (; i < n; i++) {                                                                       \
			const uint16_t *row	 = Wb + ((size_t)i * k);                                           \
			__m256			acc0 = _mm256_setzero_ps();                                            \
			__m256			acc1 = _mm256_setzero_ps();                                            \
			int				j	 = 0;                                                              \
			for (; j + 16 <= k; j += 16) {                                                         \
				acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), x86_load_##SUF##x8(row + j), acc0); \
				acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 8),                                 \
									   x86_load_##SUF##x8(row + j + 8), acc1);                     \
			}                                                                                      \
			y[i] = x86_half_##SUF##_finish(acc0, acc1, x, row, j, k);                              \
		}                                                                                          \
	}                                                                                              \
                                                                                                   \
	void matmul_##SUF##_f32_batch(const void *restrict w, const float *restrict x,                 \
								  float *restrict y, int n, int k, int m, int x_row_stride,        \
								  int y_row_stride) {                                              \
		const uint16_t *Wb = w;                                                                    \
		const int		MB = 2;                                                                    \
		const int		NR = 2;                                                                    \
		int				mb = 0;                                                                    \
		for (; mb + MB <= m; mb += MB) {                                                           \
			const float *xb[2];                                                                    \
			for (int t = 0; t < MB; t++)                                                           \
				xb[t] = x + (size_t)(mb + t) * x_row_stride;                                       \
			int i = 0;                                                                             \
			for (; i + NR <= n; i += NR) {                                                         \
				const uint16_t *rows[2];                                                           \
				for (int r = 0; r < NR; r++)                                                       \
					rows[r] = Wb + (size_t)(i + r) * k;                                            \
				__m256 acc[2][2][2];                                                               \
				for (int t = 0; t < MB; t++)                                                       \
					for (int r = 0; r < NR; r++) {                                                 \
						acc[t][r][0] = _mm256_setzero_ps();                                        \
						acc[t][r][1] = _mm256_setzero_ps();                                        \
					}                                                                              \
				int j = 0;                                                                         \
				for (; j + 16 <= k; j += 16) {                                                     \
					__m256 w0[2];                                                                  \
					__m256 w1[2];                                                                  \
					for (int r = 0; r < NR; r++) {                                                 \
						w0[r] = x86_load_##SUF##x8(rows[r] + j);                                   \
						w1[r] = x86_load_##SUF##x8(rows[r] + j + 8);                               \
					}                                                                              \
					for (int t = 0; t < MB; t++) {                                                 \
						__m256 x0 = _mm256_loadu_ps(xb[t] + j);                                    \
						__m256 x1 = _mm256_loadu_ps(xb[t] + j + 8);                                \
						for (int r = 0; r < NR; r++) {                                             \
							acc[t][r][0] = _mm256_fmadd_ps(x0, w0[r], acc[t][r][0]);               \
							acc[t][r][1] = _mm256_fmadd_ps(x1, w1[r], acc[t][r][1]);               \
						}                                                                          \
					}                                                                              \
				}                                                                                  \
				for (int t = 0; t < MB; t++)                                                       \
					for (int r = 0; r < NR; r++)                                                   \
						y[(size_t)(mb + t) * y_row_stride + i + r] = x86_half_##SUF##_finish(      \
							acc[t][r][0], acc[t][r][1], xb[t], rows[r], j, k);                     \
			}                                                                                      \
			for (; i < n; i++)                                                                     \
				for (int t = 0; t < MB; t++)                                                       \
					matmul_##SUF##_f32(Wb + (size_t)i * k, xb[t],                                  \
									   y + (size_t)(mb + t) * y_row_stride + i, 1, k);             \
		}                                                                                          \
		for (; mb < m; mb++)                                                                       \
			matmul_##SUF##_f32(Wb, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride,   \
							   n, k);                                                              \
	}

X86_HALF_MATMUL(f16)
X86_HALF_MATMUL(bf16)

#define X86_DENSE_REP_BATCH(SUF, W_T)                                                              \
	static inline void x86_dense_rep_##SUF##_4x2(const W_T *const rows[4], const float *x0,        \
												 const float *x1, float *out, int k,               \
												 int y_row_stride, int n_tail, int j_begin) {      \
		__m256 acc[2][4][2];                                                                       \
		for (int t = 0; t < 2; t++)                                                                \
			for (int r = 0; r < n_tail; r++) {                                                     \
				acc[t][r][0] = _mm256_setzero_ps();                                                \
				acc[t][r][1] = _mm256_setzero_ps();                                                \
			}                                                                                      \
		int j = j_begin;                                                                           \
		for (; j + 16 <= k; j += 16) {                                                             \
			__m256 wv[4][2];                                                                       \
			for (int r = 0; r < n_tail; r++) {                                                     \
				wv[r][0] = x86_load_##SUF##x8(rows[r] + j);                                        \
				wv[r][1] = x86_load_##SUF##x8(rows[r] + j + 8);                                    \
			}                                                                                      \
			for (int t = 0; t < 2; t++) {                                                          \
				const float *xt	 = t == 0 ? x0 : x1;                                               \
				__m256		 x0v = _mm256_loadu_ps(xt + j);                                        \
				__m256		 x1v = _mm256_loadu_ps(xt + j + 8);                                    \
				for (int r = 0; r < n_tail; r++) {                                                 \
					acc[t][r][0] = _mm256_fmadd_ps(x0v, wv[r][0], acc[t][r][0]);                   \
					acc[t][r][1] = _mm256_fmadd_ps(x1v, wv[r][1], acc[t][r][1]);                   \
				}                                                                                  \
			}                                                                                      \
		}                                                                                          \
		for (int t = 0; t < 2; t++)                                                                \
			for (int r = 0; r < n_tail; r++)                                                       \
				out[(size_t)t * y_row_stride + r] = x86_half_##SUF##_finish(                       \
					acc[t][r][0], acc[t][r][1], t == 0 ? x0 : x1, rows[r], j, k);                  \
	}                                                                                              \
                                                                                                   \
	void matmul_##SUF##_f32_repacked_batch(const void *restrict w, const float *restrict x,        \
										   float *restrict y, int n, int k, int m,                 \
										   int x_row_stride, int y_row_stride) {                   \
		const W_T *Wb = (const W_T *)w;                                                            \
		int		   mb = 0;                                                                         \
		for (; mb + 2 <= m; mb += 2) {                                                             \
			const float *x0 = x + (size_t)mb * x_row_stride;                                       \
			const float *x1 = x0 + x_row_stride;                                                   \
			int			 i	= 0;                                                                   \
			for (; i + 4 <= n; i += 4) {                                                           \
				const W_T *rows[4];                                                                \
				for (int r = 0; r < 4; r++)                                                        \
					rows[r] = Wb + (size_t)(i + r) * k;                                            \
				x86_dense_rep_##SUF##_4x2(rows, x0, x1, y + (size_t)mb * y_row_stride + i, k,      \
										  y_row_stride, 4, 0);                                     \
			}                                                                                      \
			if (i < n) {                                                                           \
				const W_T *rows[4];                                                                \
				int		   nr = n - i;                                                             \
				for (int r = 0; r < nr; r++)                                                       \
					rows[r] = Wb + (size_t)(i + r) * k;                                            \
				x86_dense_rep_##SUF##_4x2(rows, x0, x1, y + (size_t)mb * y_row_stride + i, k,      \
										  y_row_stride, nr, 0);                                    \
			}                                                                                      \
		}                                                                                          \
		for (; mb < m; mb++)                                                                       \
			matmul_##SUF##_f32(Wb, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride,   \
							   n, k);                                                              \
	}

X86_DENSE_REP_BATCH(f16, uint16_t)
X86_DENSE_REP_BATCH(bf16, uint16_t)
#undef X86_DENSE_REP_BATCH

void matmul_f32_f32_repacked_batch(const float *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride) {
	int mb = 0;
	for (; mb + 2 <= m; mb += 2) {
		const float *x0 = x + (size_t)mb * x_row_stride;
		const float *x1 = x0 + x_row_stride;
		int			 i	= 0;
		for (; i + 4 <= n; i += 4) {
			const float *rows[4];
			for (int r = 0; r < 4; r++)
				rows[r] = w + (size_t)(i + r) * k;
			__m256 acc[2][4][2];
			for (int t = 0; t < 2; t++)
				for (int r = 0; r < 4; r++) {
					acc[t][r][0] = _mm256_setzero_ps();
					acc[t][r][1] = _mm256_setzero_ps();
				}
			int j = 0;
			for (; j + 16 <= k; j += 16) {
				__m256 wv[4][2];
				for (int r = 0; r < 4; r++) {
					wv[r][0] = _mm256_loadu_ps(rows[r] + j);
					wv[r][1] = _mm256_loadu_ps(rows[r] + j + 8);
				}
				for (int t = 0; t < 2; t++) {
					const float *xt	 = t == 0 ? x0 : x1;
					__m256		 x0v = _mm256_loadu_ps(xt + j);
					__m256		 x1v = _mm256_loadu_ps(xt + j + 8);
					for (int r = 0; r < 4; r++) {
						acc[t][r][0] = _mm256_fmadd_ps(x0v, wv[r][0], acc[t][r][0]);
						acc[t][r][1] = _mm256_fmadd_ps(x1v, wv[r][1], acc[t][r][1]);
					}
				}
			}
			for (int t = 0; t < 2; t++)
				for (int r = 0; r < 4; r++)
					y[(size_t)mb * y_row_stride + (size_t)t * y_row_stride + i + r] =
						x86_dot16_finish(acc[t][r][0], acc[t][r][1], t == 0 ? x0 : x1, rows[r], j,
										 k);
		}
		for (; i < n; i++)
			for (int t = 0; t < 2; t++) {
				const float *xt	  = t == 0 ? x0 : x1;
				const float *row  = w + (size_t)i * k;
				__m256		 acc0 = _mm256_setzero_ps();
				__m256		 acc1 = _mm256_setzero_ps();
				int			 j	  = 0;
				for (; j + 16 <= k; j += 16) {
					acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + j), _mm256_loadu_ps(row + j), acc0);
					acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + j + 8),
										   _mm256_loadu_ps(row + j + 8), acc1);
				}
				y[(size_t)mb * y_row_stride + (size_t)t * y_row_stride + i] =
					x86_dot16_finish(acc0, acc1, xt, row, j, k);
			}
	}
	for (; mb < m; mb++)
		matmul_f32_f32(w, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride, n, k);
}

float dot_f32(const float *restrict a, const float *restrict b, int n) {
	__m256 acc0 = _mm256_setzero_ps();
	__m256 acc1 = _mm256_setzero_ps();
	int	   i	= 0;
	for (; i + 16 <= n; i += 16) {
		__builtin_prefetch(a + i + 64, 0, 1);
		__builtin_prefetch(b + i + 64, 0, 1);
		acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
		acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
	}
	return x86_dot16_finish(acc0, acc1, a, b, i, n);
}

void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
	double ss	   = rmsnorm_sum_sq(x, n);
	float  scale   = num_rms_scale(ss, n, eps);
	__m128 scale_v = _mm_set1_ps(scale);
	int	   i	   = 0;
	for (; i + 16 <= n; i += 16) {
		_mm_storeu_ps(y + i,
					  _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i), scale_v), _mm_loadu_ps(w + i)));
		_mm_storeu_ps(y + i + 4, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i + 4), scale_v),
											_mm_loadu_ps(w + i + 4)));
		_mm_storeu_ps(y + i + 8, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i + 8), scale_v),
											_mm_loadu_ps(w + i + 8)));
		_mm_storeu_ps(y + i + 12, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i + 12), scale_v),
											 _mm_loadu_ps(w + i + 12)));
	}
	for (; i + 4 <= n; i += 4)
		_mm_storeu_ps(y + i,
					  _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(x + i), scale_v), _mm_loadu_ps(w + i)));
	for (; i < n; i++)
		y[i] = x[i] * scale * w[i];
}

void rmsnorm_noweight(const float *x, float *y, int n, float eps) {
	double ss	   = rmsnorm_sum_sq(x, n);
	float  scale   = num_rms_scale(ss, n, eps);
	__m128 scale_v = _mm_set1_ps(scale);
	int	   i	   = 0;
	for (; i + 16 <= n; i += 16) {
		_mm_storeu_ps(y + i, _mm_mul_ps(_mm_loadu_ps(x + i), scale_v));
		_mm_storeu_ps(y + i + 4, _mm_mul_ps(_mm_loadu_ps(x + i + 4), scale_v));
		_mm_storeu_ps(y + i + 8, _mm_mul_ps(_mm_loadu_ps(x + i + 8), scale_v));
		_mm_storeu_ps(y + i + 12, _mm_mul_ps(_mm_loadu_ps(x + i + 12), scale_v));
	}
	for (; i + 4 <= n; i += 4)
		_mm_storeu_ps(y + i, _mm_mul_ps(_mm_loadu_ps(x + i), scale_v));
	for (; i < n; i++)
		y[i] = x[i] * scale;
}

void rmsnorm_per_head(const float *x, const float *w, float *y, int n_heads, int head_dim,
					  float eps) {
	for (int h = 0; h < n_heads; h++) {
		const float *xh		 = x + ((size_t)h * head_dim);
		float		*yh		 = y + ((size_t)h * head_dim);
		double		 ss		 = rmsnorm_sum_sq(xh, head_dim);
		float		 scale	 = num_rms_scale(ss, head_dim, eps);
		__m128		 scale_v = _mm_set1_ps(scale);
		int			 j		 = 0;
		for (; j + 16 <= head_dim; j += 16) {
			_mm_storeu_ps(
				yh + j, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xh + j), scale_v), _mm_loadu_ps(w + j)));
			_mm_storeu_ps(yh + j + 4, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xh + j + 4), scale_v),
												 _mm_loadu_ps(w + j + 4)));
			_mm_storeu_ps(yh + j + 8, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xh + j + 8), scale_v),
												 _mm_loadu_ps(w + j + 8)));
			_mm_storeu_ps(yh + j + 12, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xh + j + 12), scale_v),
												  _mm_loadu_ps(w + j + 12)));
		}
		for (; j + 4 <= head_dim; j += 4)
			_mm_storeu_ps(
				yh + j, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xh + j), scale_v), _mm_loadu_ps(w + j)));
		for (; j < head_dim; j++)
			yh[j] = xh[j] * scale * w[j];
	}
}

float softmax_masked(float *restrict scores, int n_valid) {
	if (n_valid <= 0)
		return 0.0f;
	__m256 mx_v = _mm256_set1_ps(-INFINITY);
	int	   i	= 0;
	for (; i + 32 <= n_valid; i += 32) {
		mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(scores + i));
		mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(scores + i + 8));
		mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(scores + i + 16));
		mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(scores + i + 24));
	}
	for (; i + 8 <= n_valid; i += 8)
		mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(scores + i));
	float mx = vreduce_max_ps(mx_v);
	for (; i < n_valid; i++)
		if (scores[i] > mx)
			mx = scores[i];

	__m256 mx_vec = _mm256_set1_ps(mx);
	__m256 sum_v  = _mm256_setzero_ps();
	i			  = 0;
	for (; i + 32 <= n_valid; i += 32) {
		__m256 s0 = _mm256_sub_ps(_mm256_loadu_ps(scores + i), mx_vec);
		__m256 s1 = _mm256_sub_ps(_mm256_loadu_ps(scores + i + 8), mx_vec);
		__m256 s2 = _mm256_sub_ps(_mm256_loadu_ps(scores + i + 16), mx_vec);
		__m256 s3 = _mm256_sub_ps(_mm256_loadu_ps(scores + i + 24), mx_vec);
		__m256 v0 = vexp_ps(s0);
		__m256 v1 = vexp_ps(s1);
		__m256 v2 = vexp_ps(s2);
		__m256 v3 = vexp_ps(s3);
		_mm256_storeu_ps(scores + i, v0);
		_mm256_storeu_ps(scores + i + 8, v1);
		_mm256_storeu_ps(scores + i + 16, v2);
		_mm256_storeu_ps(scores + i + 24, v3);
		sum_v = _mm256_add_ps(sum_v, v0);
		sum_v = _mm256_add_ps(sum_v, v1);
		sum_v = _mm256_add_ps(sum_v, v2);
		sum_v = _mm256_add_ps(sum_v, v3);
	}
	for (; i + 8 <= n_valid; i += 8) {
		__m256 s = _mm256_sub_ps(_mm256_loadu_ps(scores + i), mx_vec);
		__m256 v = vexp_ps(s);
		_mm256_storeu_ps(scores + i, v);
		sum_v = _mm256_add_ps(sum_v, v);
	}
	float sum = vreduce_add_ps(sum_v);
	for (; i < n_valid; i++) {
		scores[i] = num_expf(scores[i] - mx);
		sum += scores[i];
	}
	return sum == 0.0f ? 0.0f : 1.0f / sum;
}

void moe_activate_silu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	__m256 gs_v = _mm256_set1_ps(gs);
	__m256 us_v = _mm256_set1_ps(us);
	int	   i	= 0;
	for (; i + 8 <= n; i += 8) {
		__m256 s = vsilu_ps(_mm256_mul_ps(_mm256_loadu_ps(gate + i), gs_v));
		_mm256_storeu_ps(act + i, _mm256_mul_ps(s, _mm256_mul_ps(_mm256_loadu_ps(up + i), us_v)));
	}
	for (; i < n; i++)
		act[i] = num_silu(gate[i] * gs) * (up[i] * us);
}

void moe_activate_gelu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	__m256 gs_v = _mm256_set1_ps(gs);
	__m256 us_v = _mm256_set1_ps(us);
	int	   i	= 0;
	for (; i + 8 <= n; i += 8) {
		__m256 s = vgelu_ps(_mm256_mul_ps(_mm256_loadu_ps(gate + i), gs_v));
		_mm256_storeu_ps(act + i, _mm256_mul_ps(s, _mm256_mul_ps(_mm256_loadu_ps(up + i), us_v)));
	}
	for (; i < n; i++)
		act[i] = num_gelu_tanh(gate[i] * gs) * (up[i] * us);
}

static void iq_run_rows(const void *w, size_t row_stride, int bpr, size_t block_size,
						iq_block_tot_fn tot_fn, float factor, const q8_k_block *restrict xq,
						float *restrict y, int		  n) {
	const uint8_t *wb = w;
	for (int i = 0; i < n; i++) {
		const uint8_t *row	= wb + ((size_t)i * row_stride);
		float		   sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const void *b = row + ((size_t)bi * block_size);
			if (bi + 1 < bpr)
				__builtin_prefetch(row + ((size_t)(bi + 1) * block_size), 0, 1);
			int32_t tot = tot_fn(b, xq[bi].qs);
			sumf =
				fmaf(factor * f16_to_f32_fast(*(const uint16_t *)b) * xq[bi].d, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

static void iq_qonly_dispatch(const void *w, int bpr, size_t block_size, iq_block_tot_fn tot_fn,
							  float factor, const q8_k_block *restrict xq, size_t xs,
							  float *restrict y, int ys, int n, int m) {
	size_t row_stride = (size_t)bpr * block_size;
	if (m <= 1 || row_stride == 0) {
		for (int t = 0; t < m; t++)
			iq_run_rows(w, row_stride, bpr, block_size, tot_fn, factor, xq + ((size_t)t * xs),
						y + ((size_t)t * ys), n);
		return;
	}
	int nb = (int)(((size_t)128 << 10) / row_stride);
	if (nb < 1)
		nb = 1;
	for (int i0 = 0; i0 < n; i0 += nb) {
		int			   nn = (n - i0) < nb ? (n - i0) : nb;
		const uint8_t *wp = (const uint8_t *)w + ((size_t)i0 * row_stride);
		for (int t = 0; t < m; t++)
			iq_run_rows(wp, row_stride, bpr, block_size, tot_fn, factor, xq + ((size_t)t * xs),
						y + ((size_t)t * ys) + i0, nn);
	}
}

#define MATMUL_IQ_QONLY_X86(name, block_t, tot_fn, factor)                                         \
	void matmul_##name##_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,              \
										size_t		xq_row_stride_blocks, float *restrict y,       \
										int y_row_stride, int n, int k, int m) {                   \
		int bpr = k / 256;                                                                         \
		iq_qonly_dispatch(w, bpr, sizeof(block_t), tot_fn, factor, xq, xq_row_stride_blocks, y,    \
						  y_row_stride, n, m);                                                     \
	}
MATMUL_IQ_QONLY_X86(iq2_s, iq2_s_block, iq2_s_block_tot, 0.125f)
MATMUL_IQ_QONLY_X86(iq2_xxs, iq2_xxs_block, iq2_xxs_block_tot, 0.125f)
MATMUL_IQ_QONLY_X86(iq3_xxs, iq3_xxs_block, iq3_xxs_block_tot, 0.25f)
MATMUL_IQ_QONLY_X86(iq4_xs, iq4_xs_block, iq4_xs_block_tot, 1.0f)
#undef MATMUL_IQ_QONLY_X86

void dequant_q4_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q4_0_block *b	  = blocks;
	const __m128i	  m0f = _mm_set1_epi8(0x0F);
	const __m128i	  m8  = _mm_set1_epi8(8);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const __m256 d = _mm256_set1_ps(f16_to_f32(b[bi].d));
		for (int j = 0; j < 16; j += 8) {
			__m128i bytes = _mm_loadl_epi64((const __m128i *)(b[bi].qs + j));
			__m128i lo	  = _mm_sub_epi8(_mm_and_si128(bytes, m0f), m8);
			__m128i hi	  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), m8);
			_mm256_storeu_ps(dst + bi * 32 + j,
							 _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d));
			_mm256_storeu_ps(dst + bi * 32 + j + 16,
							 _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d));
		}
	}
}

void dequant_q4_1_row(const void *blocks, size_t n_blocks, float *dst) {
	const q4_1_block *b	  = blocks;
	const __m128i	  m0f = _mm_set1_epi8(0x0F);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const __m256 d = _mm256_set1_ps(f16_to_f32(b[bi].d));
		const __m256 m = _mm256_set1_ps(f16_to_f32(b[bi].m));
		for (int j = 0; j < 16; j += 8) {
			__m128i bytes = _mm_loadl_epi64((const __m128i *)(b[bi].qs + j));
			__m128i lo	  = _mm_and_si128(bytes, m0f);
			__m128i hi	  = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
			_mm256_storeu_ps(
				dst + bi * 32 + j,
				_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d), m));
			_mm256_storeu_ps(
				dst + bi * 32 + j + 16,
				_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d), m));
		}
	}
}

static uint64_t q5_spread4(uint8_t x) {
	uint64_t r = 0;
	for (int k = 0; k < 8; k++)
		r |= (uint64_t)((x >> k) & 1) << (8 * k + 4);
	return r;
}

static const uint64_t *q5_spread_table(void) {
	static uint64_t tbl[256];
	static int		init = 0;
	if (!init) {
		for (int i = 0; i < 256; i++)
			tbl[i] = q5_spread4((uint8_t)i);
		init = 1;
	}
	return tbl;
}

void dequant_q5_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q5_0_block *b		 = blocks;
	const __m128i	  m0f	 = _mm_set1_epi8(0x0F);
	const __m128i	  m16	 = _mm_set1_epi8(16);
	const uint64_t	 *spread = q5_spread_table();
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const __m256 d = _mm256_set1_ps(f16_to_f32(b[bi].d));
		uint32_t	 qh;
		memcpy(&qh, b[bi].qh, 4);
		for (int j = 0; j < 16; j += 8) {
			__m128i raw		= _mm_loadl_epi64((const __m128i *)(b[bi].qs + j));
			__m128i bits_lo = _mm_loadl_epi64((const __m128i *)(spread + ((qh >> j) & 0xFF)));
			__m128i bits_hi =
				_mm_loadl_epi64((const __m128i *)(spread + ((qh >> (j + 16)) & 0xFF)));
			__m128i lo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(raw, m0f), bits_lo), m16);
			__m128i hi = _mm_sub_epi8(
				_mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), bits_hi), m16);
			_mm256_storeu_ps(dst + bi * 32 + j,
							 _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d));
			_mm256_storeu_ps(dst + bi * 32 + j + 16,
							 _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d));
		}
	}
}

void dequant_q5_1_row(const void *blocks, size_t n_blocks, float *dst) {
	const q5_1_block *b		 = blocks;
	const __m128i	  m0f	 = _mm_set1_epi8(0x0F);
	const uint64_t	 *spread = q5_spread_table();
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const __m256 d = _mm256_set1_ps(f16_to_f32(b[bi].d));
		const __m256 m = _mm256_set1_ps(f16_to_f32(b[bi].m));
		uint32_t	 qh;
		memcpy(&qh, b[bi].qh, 4);
		for (int j = 0; j < 16; j += 8) {
			__m128i raw		= _mm_loadl_epi64((const __m128i *)(b[bi].qs + j));
			__m128i bits_lo = _mm_loadl_epi64((const __m128i *)(spread + ((qh >> j) & 0xFF)));
			__m128i bits_hi =
				_mm_loadl_epi64((const __m128i *)(spread + ((qh >> (j + 16)) & 0xFF)));
			__m128i lo = _mm_or_si128(_mm_and_si128(raw, m0f), bits_lo);
			__m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), bits_hi);
			_mm256_storeu_ps(
				dst + bi * 32 + j,
				_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d), m));
			_mm256_storeu_ps(
				dst + bi * 32 + j + 16,
				_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d), m));
		}
	}
}

#define PLANE_ROWS 8
#define PLANE_LANES 16
#define pl8_set1(v) _mm256_set1_ps(v)

#if defined(__AVX512F__)
#define PLANE_RT 4
#define PLANE_MT 4

typedef __m512	  plane_f16;
typedef __m512i	  plane_i16;
typedef __mmask16 plane_m16;

#define pl_fmadd(a, b, c) _mm512_fmadd_ps((a), (b), (c))
#define pl_mul(a, b) _mm512_mul_ps((a), (b))
#define pl_add(a, b) _mm512_add_ps((a), (b))
#define pl_sub(a, b) _mm512_sub_ps((a), (b))
#define pl_xor(a, b) _mm512_xor_ps((a), (b))
#define pl_cvt(a) _mm512_cvtepi32_ps(a)
#define pl_set1(v) _mm512_set1_ps(v)
#define pl_zero() _mm512_setzero_ps()
#define pl_loadu(p) _mm512_loadu_ps(p)
#define pl_storeu(p, v) _mm512_storeu_ps((p), (v))
#define pl_join8(lo, hi) _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1)
#define pl_mask_mov(s, m, v) _mm512_mask_mov_ps((s), (m), (v))
#define pl_mask_xor(a, m, b) _mm512_mask_xor_ps((a), (m), (a), (b))
#define pl_i_loadu(p) _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p)))
#define pl_i_load_s8(p) _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p)))
#define pl_i_cvt_u8(x) _mm512_cvtepu8_epi32(x)
#define pl_i_cvt_s8(x) _mm512_cvtepi8_epi32(x)
#define pl_i_load(p) _mm512_loadu_si512((const void *)(p))
#define pl_i_set1(v) _mm512_set1_epi32(v)
#define pl_i_srl(a, s) _mm512_srlv_epi32((a), (s))
#define pl_i_srli(a, n) _mm512_srli_epi32((a), (n))
#define pl_i_and(a, b) _mm512_and_si512((a), (b))
#define pl_i_sub(a, b) _mm512_sub_epi32((a), (b))
#define pl_i_mullo(a, b) _mm512_mullo_epi32((a), (b))
#define pl_i_gt(a, b) _mm512_cmpgt_epi32_mask((a), (b))
#define pl_i_mask_add(a, m, b) _mm512_mask_add_epi32((a), (m), (a), (b))

static inline __m256 plane_halves_sum(plane_f16 a) {
	return _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
}
#else
#define PLANE_RT 1
#define PLANE_MT 4

typedef struct {
	__m256 lo, hi;
} plane_f16;
typedef struct {
	__m256i lo, hi;
} plane_i16;
typedef plane_i16 plane_m16;

static inline plane_f16 plane_f2(__m256 lo, __m256 hi) {
	return (plane_f16){lo, hi};
}
static inline plane_i16 plane_i2(__m256i lo, __m256i hi) {
	return (plane_i16){lo, hi};
}
static inline plane_f16 pl_fmadd(plane_f16 a, plane_f16 b, plane_f16 c) {
	return plane_f2(_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi));
}
static inline plane_f16 pl_mul(plane_f16 a, plane_f16 b) {
	return plane_f2(_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi));
}
static inline plane_f16 pl_add(plane_f16 a, plane_f16 b) {
	return plane_f2(_mm256_add_ps(a.lo, b.lo), _mm256_add_ps(a.hi, b.hi));
}
static inline plane_f16 pl_sub(plane_f16 a, plane_f16 b) {
	return plane_f2(_mm256_sub_ps(a.lo, b.lo), _mm256_sub_ps(a.hi, b.hi));
}
static inline plane_f16 pl_xor(plane_f16 a, plane_f16 b) {
	return plane_f2(_mm256_xor_ps(a.lo, b.lo), _mm256_xor_ps(a.hi, b.hi));
}
static inline plane_f16 pl_cvt(plane_i16 a) {
	return plane_f2(_mm256_cvtepi32_ps(a.lo), _mm256_cvtepi32_ps(a.hi));
}
static inline plane_f16 pl_set1(float v) {
	return plane_f2(_mm256_set1_ps(v), _mm256_set1_ps(v));
}
static inline plane_f16 pl_zero(void) {
	return plane_f2(_mm256_setzero_ps(), _mm256_setzero_ps());
}
static inline plane_f16 pl_loadu(const float *p) {
	return plane_f2(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8));
}
static inline void pl_storeu(float *p, plane_f16 v) {
	_mm256_storeu_ps(p, v.lo);
	_mm256_storeu_ps(p + 8, v.hi);
}
static inline plane_f16 pl_join8(__m256 lo, __m256 hi) {
	return plane_f2(lo, hi);
}
static inline plane_f16 pl_mask_mov(plane_f16 s, plane_m16 m, plane_f16 v) {
	return plane_f2(_mm256_blendv_ps(s.lo, v.lo, _mm256_castsi256_ps(m.lo)),
					_mm256_blendv_ps(s.hi, v.hi, _mm256_castsi256_ps(m.hi)));
}
static inline plane_f16 pl_mask_xor(plane_f16 a, plane_m16 m, plane_f16 b) {
	return plane_f2(_mm256_blendv_ps(a.lo, _mm256_xor_ps(a.lo, b.lo), _mm256_castsi256_ps(m.lo)),
					_mm256_blendv_ps(a.hi, _mm256_xor_ps(a.hi, b.hi), _mm256_castsi256_ps(m.hi)));
}
static inline plane_i16 pl_i_loadu(const uint8_t *p) {
	return plane_i2(_mm256_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p)),
					_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p + 8))));
}
static inline plane_i16 pl_i_load_s8(const int8_t *p) {
	return plane_i2(_mm256_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)p)),
					_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 8))));
}
static inline plane_i16 pl_i_cvt_u8(__m128i x) {
	return plane_i2(_mm256_cvtepu8_epi32(x), _mm256_cvtepu8_epi32(_mm_srli_si128(x, 8)));
}
static inline plane_i16 pl_i_cvt_s8(__m128i x) {
	return plane_i2(_mm256_cvtepi8_epi32(x), _mm256_cvtepi8_epi32(_mm_srli_si128(x, 8)));
}
static inline plane_i16 pl_i_load(const int32_t *p) {
	return plane_i2(_mm256_loadu_si256((const __m256i *)p),
					_mm256_loadu_si256((const __m256i *)(p + 8)));
}
static inline plane_i16 pl_i_set1(int32_t v) {
	return plane_i2(_mm256_set1_epi32(v), _mm256_set1_epi32(v));
}
static inline plane_i16 pl_i_srl(plane_i16 a, plane_i16 s) {
	return plane_i2(_mm256_srlv_epi32(a.lo, s.lo), _mm256_srlv_epi32(a.hi, s.hi));
}
static inline plane_i16 pl_i_srli(plane_i16 a, int n) {
	return plane_i2(_mm256_srli_epi32(a.lo, n), _mm256_srli_epi32(a.hi, n));
}
static inline plane_i16 pl_i_and(plane_i16 a, plane_i16 b) {
	return plane_i2(_mm256_and_si256(a.lo, b.lo), _mm256_and_si256(a.hi, b.hi));
}
static inline plane_i16 pl_i_sub(plane_i16 a, plane_i16 b) {
	return plane_i2(_mm256_sub_epi32(a.lo, b.lo), _mm256_sub_epi32(a.hi, b.hi));
}
static inline plane_i16 pl_i_mullo(plane_i16 a, plane_i16 b) {
	return plane_i2(_mm256_mullo_epi32(a.lo, b.lo), _mm256_mullo_epi32(a.hi, b.hi));
}
static inline plane_m16 pl_i_gt(plane_i16 a, plane_i16 b) {
	return plane_i2(_mm256_cmpgt_epi32(a.lo, b.lo), _mm256_cmpgt_epi32(a.hi, b.hi));
}
static inline plane_i16 pl_i_mask_add(plane_i16 a, plane_m16 m, plane_i16 b) {
	return plane_i2(_mm256_add_epi32(a.lo, _mm256_and_si256(m.lo, b.lo)),
					_mm256_add_epi32(a.hi, _mm256_and_si256(m.hi, b.hi)));
}

static inline __m256 plane_halves_sum(plane_f16 a) {
	return _mm256_add_ps(a.lo, a.hi);
}
#endif

static const int32_t plane_lane_shifts[PLANE_LANES]	 = {0, 1, 2,  3,  4,  5,  6,  7,
														8, 9, 10, 11, 12, 13, 14, 15};
static const int32_t plane_q2_shifts[PLANE_LANES]	 = {0,	2,	4,	6,	8,	10, 12, 14,
														16, 18, 20, 22, 24, 26, 28, 30};
static const int32_t plane_trit_powers[PLANE_LANES]	 = {1, 1, 1, 1, 3,	3,	3,	3,
														9, 9, 9, 9, 27, 27, 27, 27};
static const int8_t	 plane_qh_replicate[PLANE_LANES] = {0, 1, 2, 3, 0, 1, 2, 3,
														0, 1, 2, 3, 0, 1, 2, 3};

static inline uint16_t plane_u16(const uint8_t *p) {
	uint16_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static inline uint32_t plane_u32(const uint8_t *p) {
	uint32_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static inline float plane_f32_bits(uint32_t b) {
	float f;
	memcpy(&f, &b, sizeof(f));
	return f;
}

static inline float plane_reduce(plane_f16 a) {
	__m256 s8 = plane_halves_sum(a);
	__m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
	__m128 p  = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, _MM_SHUFFLE(2, 3, 0, 1)));
	return _mm_cvtss_f32(_mm_add_ss(p, _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 2, 2, 2))));
}

static inline __attribute__((always_inline)) void plane_store_trits(plane_i16 v, plane_i16 ones,
																	plane_f16 dv, float *dst) {
	v			 = pl_i_and(v, pl_i_set1(0xFF));
	plane_m16 m1 = pl_i_gt(v, pl_i_set1(85));
	plane_m16 m2 = pl_i_gt(v, pl_i_set1(170));
	plane_i16 t	 = pl_i_mask_add(pl_i_mask_add(pl_i_set1(-1), m1, ones), m2, ones);
	pl_storeu(dst, pl_mul(pl_cvt(t), dv));
}

static inline __attribute__((always_inline)) void plane_decode_tq2_0(const uint8_t *blk, int r,
																	 float *dst) {
	const uint8_t *qs = blk + PLANE_ROWS * 2 + 64 * r;
	plane_f16	   dv = pl_set1(f16_to_f32_fast(plane_u16(blk + 2 * r)));
	for (int c = 0; c < 16; c++) {
		plane_i16 q =
			pl_i_and(pl_i_srli(pl_i_loadu(qs + 32 * (c >> 3) + 16 * (c & 1)), 2 * ((c >> 1) & 3)),
					 pl_i_set1(3));
		pl_storeu(dst + 16 * c, pl_mul(pl_cvt(pl_i_sub(q, pl_i_set1(1))), dv));
	}
}

static inline __attribute__((always_inline)) void plane_decode_tq1_0(const uint8_t *blk, int r,
																	 float *dst) {
	static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
	const uint8_t		*qh		 = blk + PLANE_ROWS * 2 + 4 * r;
	const uint8_t		*qs		 = blk + PLANE_ROWS * 6 + 48 * r;
	plane_f16			 dv		 = pl_set1(f16_to_f32_fast(plane_u16(blk + 2 * r)));
	plane_i16			 ones	 = pl_i_set1(1);
	for (int c = 0; c < 10; c++)
		plane_store_trits(pl_i_mullo(pl_i_loadu(qs + 16 * (c & 1)), pl_i_set1(pow3[c >> 1])), ones,
						  dv, dst + 16 * c);
	for (int c = 0; c < 5; c++)
		plane_store_trits(pl_i_mullo(pl_i_loadu(qs + 32), pl_i_set1(pow3[c])), ones, dv,
						  dst + 160 + 16 * c);
	__m128i bytes = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)plane_u32(qh)),
									 _mm_loadu_si128((const __m128i *)plane_qh_replicate));
	plane_store_trits(pl_i_mullo(pl_i_cvt_u8(bytes), pl_i_load(plane_trit_powers)), ones, dv,
					  dst + 240);
}

static inline __attribute__((always_inline)) void plane_decode_q1_0(const uint8_t *blk, int r,
																	float *dst) {
	const uint8_t *qs	  = blk + PLANE_ROWS * 2 + 16 * r;
	plane_f16	   dv	  = pl_set1(f16_to_f32_fast(plane_u16(blk + 2 * r)));
	plane_f16	   ndv	  = pl_xor(dv, pl_set1(-0.0f));
	plane_i16	   shifts = pl_i_load(plane_lane_shifts);
	plane_i16	   zero	  = pl_i_set1(0);
	plane_i16	   one	  = pl_i_set1(1);
	for (int c = 0; c < 8; c++) {
		plane_i16 bits = pl_i_and(pl_i_srl(pl_i_set1((int32_t)plane_u16(qs + 2 * c)), shifts), one);
		pl_storeu(dst + 16 * c, pl_mask_mov(ndv, pl_i_gt(bits, zero), dv));
	}
}

static inline __attribute__((always_inline)) void plane_decode_q2_0(const uint8_t *blk, int r,
																	float *dst) {
	const uint8_t *qs	  = blk + PLANE_ROWS * 2 + 16 * r;
	plane_f16	   dv	  = pl_set1(f16_to_f32_fast(plane_u16(blk + 2 * r)));
	plane_i16	   shifts = pl_i_load(plane_q2_shifts);
	uint32_t	   words[4];
	memcpy(words, qs, sizeof(words));
	for (int c = 0; c < 4; c++) {
		plane_i16 q = pl_i_sub(
			pl_i_and(pl_i_srl(pl_i_set1((int32_t)words[c]), shifts), pl_i_set1(3)), pl_i_set1(1));
		pl_storeu(dst + 16 * c, pl_mul(pl_cvt(q), dv));
	}
}

static inline __attribute__((always_inline)) void plane_decode_q2_k(const uint8_t *blk, int r,
																	float *dst) {
	const float	   d	  = f16_to_f32_fast(plane_u16(blk + 2 * r));
	const float	   dmin	  = f16_to_f32_fast(plane_u16(blk + PLANE_ROWS * 2 + 2 * r));
	const uint8_t *scales = blk + PLANE_ROWS * 4 + 16 * r;
	const uint8_t *qs	  = blk + PLANE_ROWS * 20 + 64 * r;
	plane_i16	   sc	  = pl_i_loadu(scales);
	float		   scale_f[16], min_f[16];
	pl_storeu(scale_f, pl_mul(pl_cvt(pl_i_and(sc, pl_i_set1(0xF))), pl_set1(d)));
	pl_storeu(min_f, pl_mul(pl_cvt(pl_i_srli(sc, 4)), pl_set1(dmin)));
	for (int g = 0; g < 16; g++) {
		plane_i16 q =
			pl_i_and(pl_i_srli(pl_i_loadu(qs + 32 * (g >> 3) + 16 * (g & 1)), 2 * ((g & 7) >> 1)),
					 pl_i_set1(3));
		pl_storeu(dst + 16 * g, pl_sub(pl_mul(pl_cvt(q), pl_set1(scale_f[g])), pl_set1(min_f[g])));
	}
}

static inline __attribute__((always_inline)) void plane_decode_iq2_xs(const uint8_t *blk, int r,
																	  float *dst) {
	const float	   d	   = f16_to_f32_fast(plane_u16(blk + 2 * r));
	const uint8_t *low	   = blk + PLANE_ROWS * 2 + 32 * r;
	const uint8_t *high	   = blk + PLANE_ROWS * 34 + 32 * r;
	const uint8_t *scales  = blk + PLANE_ROWS * 66 + 8 * r;
	plane_i16	   shifts  = pl_i_load(plane_lane_shifts);
	plane_i16	   one	   = pl_i_set1(1);
	plane_i16	   zero	   = pl_i_set1(0);
	plane_f16	   signbit = pl_set1(-0.0f);
	float		   scale_f[16];
	for (int c = 0; c < 16; c++)
		scale_f[c] = (d * (0.5f + (float)((scales[c >> 1] >> (4 * (c & 1))) & 0xF))) * 0.25f;
	for (int c = 0; c < 16; c++) {
		int		  g		= 2 * c;
		uint64_t  grid0 = ggml_iq2xs_grid[low[g] | ((high[g] & 1) << 8)];
		uint64_t  grid1 = ggml_iq2xs_grid[low[g + 1] | ((high[g + 1] & 1) << 8)];
		uint32_t  signs = (uint32_t)ggml_ksigns_iq2xs[high[g] >> 1] |
						  ((uint32_t)ggml_ksigns_iq2xs[high[g + 1] >> 1] << 8);
		plane_f16 f =
			pl_mul(pl_cvt(pl_i_cvt_u8(_mm_set_epi64x(grid1, grid0))), pl_set1(scale_f[c]));
		plane_i16 bits = pl_i_and(pl_i_srl(pl_i_set1((int32_t)signs), shifts), one);
		pl_storeu(dst + 16 * c, pl_mask_xor(f, pl_i_gt(bits, zero), signbit));
	}
}

static inline __attribute__((always_inline)) void plane_decode_iq1_s(const uint8_t *blk, int r,
																	 float *dst) {
	const float		d  = f16_to_f32_fast(plane_u16(blk + 2 * r));
	const uint16_t *qh = (const uint16_t *)(blk + PLANE_ROWS * 2 + 16 * r);
	const uint8_t  *qs = blk + PLANE_ROWS * 18 + 32 * r;
	for (int c = 0; c < 16; c++) {
		int		  g		 = 2 * c;
		uint16_t  h		 = qh[c >> 1];
		uint16_t  idx0	 = qs[g] | (((h >> (3 * (g & 3))) & 7) << 8);
		uint16_t  idx1	 = qs[g + 1] | (((h >> (3 * ((g + 1) & 3))) & 7) << 8);
		float	  scale	 = d * (float)(2 * ((h >> 12) & 7) + 1);
		plane_f16 deltas = pl_set1(plane_f32_bits(0x3E000000u | ((uint32_t)(h & 0x8000) << 16)));
		plane_i16 grid	 = pl_i_cvt_s8(_mm_set_epi64x(ggml_iq1s_grid[idx1], ggml_iq1s_grid[idx0]));
		plane_f16 f		 = pl_mul(pl_add(pl_cvt(grid), deltas), pl_set1(scale));
		pl_storeu(dst + 16 * c, f);
	}
}

static inline __attribute__((always_inline)) void plane_decode_iq1_m(const uint8_t *blk, int r,
																	 float *dst) {
	const float	   d   = f16_to_f32_fast(plane_u16(blk + 2 * r));
	const uint8_t *qh  = blk + PLANE_ROWS * 8 + 16 * r;
	const uint8_t *qs  = blk + PLANE_ROWS * 24 + 32 * r;
	uint64_t	   sub = 0;
	memcpy(&sub, blk + PLANE_ROWS * 2 + 6 * r, 6);
	for (int c = 0; c < 16; c++) {
		uint8_t	  b		= qh[c];
		uint16_t  idx0	= qs[2 * c] | ((b & 7) << 8);
		uint16_t  idx1	= qs[2 * c + 1] | (((b >> 4) & 7) << 8);
		float	  scale = d * (float)(2 * ((sub >> (3 * c)) & 7) + 1);
		plane_f16 deltas =
			pl_join8(pl8_set1(plane_f32_bits(0x3E000000u | ((uint32_t)(b & 8) << 28))),
					 pl8_set1(plane_f32_bits(0x3E000000u | ((uint32_t)(b & 0x80) << 24))));
		plane_i16 grid = pl_i_cvt_s8(_mm_set_epi64x(ggml_iq1s_grid[idx1], ggml_iq1s_grid[idx0]));
		plane_f16 f	   = pl_mul(pl_add(pl_cvt(grid), deltas), pl_set1(scale));
		pl_storeu(dst + 16 * c, f);
	}
}

typedef void (*plane_decode_fn)(const uint8_t *blk, int r, float *dst);
typedef void (*plane_dequant_x_fn)(const void *x, int k, float *dst);

static inline __attribute__((always_inline)) void plane_dequant_x_q8_k(const void *x, int k,
																	   float *dst) {
	const q8_k_block *b = x;
	for (int bi = 0; bi < k / 256; bi++) {
		plane_f16 dv = pl_set1(b[bi].d);
		for (int c = 0; c < 16; c++)
			pl_storeu(dst + 256 * bi + 16 * c, pl_mul(pl_cvt(pl_i_load_s8(b[bi].qs + 16 * c)), dv));
	}
}

static inline __attribute__((always_inline)) void plane_dequant_x_q8_0(const void *x, int k,
																	   float *dst) {
	const q8_0_block *b = x;
	for (int bi = 0; bi < k / 32; bi++) {
		plane_f16 dv = pl_set1(f16_to_f32_fast(b[bi].d));
		for (int c = 0; c < 2; c++)
			pl_storeu(dst + 32 * bi + 16 * c, pl_mul(pl_cvt(pl_i_load_s8(b[bi].qs + 16 * c)), dv));
	}
}

static float *plane_scratch(size_t n_floats) {
	static _Thread_local float *buf;
	static _Thread_local size_t cap;
	if (!buf || cap < n_floats) {
		xfree(buf);
		buf = xmalloc_aligned(n_floats * sizeof(float), 64);
		tlocal_register((void **)&buf);
		cap = n_floats;
	}
	return buf;
}

#define PLANE_DOT_TILE(rt, mt)                                                                     \
	{                                                                                              \
		plane_f16 acc[rt][mt];                                                                     \
		for (int i = 0; i < (rt); i++)                                                             \
			for (int e = 0; e < (mt); e++)                                                         \
				acc[i][e] = pl_zero();                                                             \
		for (int j = 0; j < k; j += PLANE_LANES) {                                                 \
			for (int e = 0; e < (mt); e++) {                                                       \
				plane_f16 xv = pl_loadu(xf + (size_t)(t0 + e) * k + j);                            \
				for (int i = 0; i < (rt); i++)                                                     \
					acc[i][e] = pl_fmadd(pl_loadu(wrow + (size_t)i * k + j), xv, acc[i][e]);       \
			}                                                                                      \
		}                                                                                          \
		for (int i = 0; i < (rt); i++)                                                             \
			for (int e = 0; e < (mt); e++)                                                         \
				y[(size_t)(t0 + e) * y_row_stride + row0 + i] = plane_reduce(acc[i][e]);           \
	}

#define PLANE_DOT_RT(mt)                                                                           \
	do {                                                                                           \
		if (rt == PLANE_RT)                                                                        \
			PLANE_DOT_TILE(PLANE_RT, mt)                                                           \
		else if (rt == 3)                                                                          \
			PLANE_DOT_TILE(3, mt)                                                                  \
		else if (rt == 2)                                                                          \
			PLANE_DOT_TILE(2, mt)                                                                  \
		else                                                                                       \
			PLANE_DOT_TILE(1, mt)                                                                  \
	} while (0)

static inline
	__attribute__((always_inline)) void plane_dot_tiles(const float *wrow, const float *xf,
														float *restrict y, int y_row_stride, int k,
														int m, int row0, int rt) {
	int t0 = 0;
	for (; t0 + PLANE_MT <= m; t0 += PLANE_MT)
		PLANE_DOT_RT(PLANE_MT);
	for (; t0 < m; t0++)
		PLANE_DOT_RT(1);
}

static inline __attribute__((always_inline)) void
plane_matmul(const void *w, const void *xq, size_t xq_row_stride_blocks, size_t xq_block_bytes,
			 float *restrict y, int y_row_stride, int n, int k, int m, int block_elems,
			 size_t block_bytes, plane_dequant_x_fn dequant_x, plane_decode_fn decode) {
	float *buf	= plane_scratch(((size_t)m + PLANE_RT) * (size_t)k);
	float *xf	= buf;
	float *wrow = buf + (size_t)m * k;
	for (int t = 0; t < m; t++)
		dequant_x((const uint8_t *)xq + (size_t)t * xq_row_stride_blocks * xq_block_bytes, k,
				  xf + (size_t)t * k);
	int blocks = k / block_elems;
	for (int row0 = 0; row0 < n; row0 += PLANE_RT) {
		int rt = n - row0 < PLANE_RT ? n - row0 : PLANE_RT;
		for (int i = 0; i < rt; i++) {
			int			   row	 = row0 + i;
			const uint8_t *group = (const uint8_t *)w +
								   (size_t)(row / PLANE_ROWS) * blocks * (PLANE_ROWS * block_bytes);
			for (int bi = 0; bi < blocks; bi++)
				decode(group + (size_t)bi * PLANE_ROWS * block_bytes, row % PLANE_ROWS,
					   wrow + (size_t)i * k + (size_t)bi * block_elems);
		}
		plane_dot_tiles(wrow, xf, y, y_row_stride, k, m, row0, rt);
	}
}

#define PLANE_KERNEL(type, act, elems, xq_type, xq_fn)                                             \
	void matmul_##type##_repacked_##act##_qonly_f32(                                               \
		const void *w, const xq_type *restrict xq, size_t xq_row_stride_blocks, float *restrict y, \
		int y_row_stride, int n, int k, int m) {                                                   \
		plane_matmul(w, xq, xq_row_stride_blocks, sizeof(xq_type), y, y_row_stride, n, k, m,       \
					 elems, sizeof(type##_block), xq_fn, plane_decode_##type);                     \
	}

PLANE_KERNEL(q1_0, q8, 128, q8_0_block, plane_dequant_x_q8_0)
PLANE_KERNEL(q2_0, q8, 64, q8_0_block, plane_dequant_x_q8_0)
PLANE_KERNEL(q2_k, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)
PLANE_KERNEL(tq1_0, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)
PLANE_KERNEL(tq2_0, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)
PLANE_KERNEL(iq1_s, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)
PLANE_KERNEL(iq1_m, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)
PLANE_KERNEL(iq2_xs, q8_k, 256, q8_k_block, plane_dequant_x_q8_k)

#else
#include "backend/cpu/x86_64/quants.h"
#include "log.h"

#include <stdlib.h>
#include <string.h>

#define CPU_Q8_F32(X, name)                                                                        \
	X(name, (const void *w, const float *x, float *y, int n, int k, quant_scratch *qs),            \
	  (w, x, y, n, k, qs))
#define CPU_QONLY(X, name, blk)                                                                    \
	X(name,                                                                                        \
	  (const void *w, const blk *xq, size_t xq_row_stride_blocks, float *y, int y_row_stride,      \
	   int n, int k, int m),                                                                       \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))

#define CPU_QUANT_VOID_FUNCS(X)                                                                    \
	X(dequant_f16_row, (const void *src, int n, float *dst), (src, n, dst))                        \
	X(dequant_bf16_row, (const void *src, int n, float *dst), (src, n, dst))                       \
	X(dequant_q4_0_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q4_1_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q5_0_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q5_1_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq3_s_row, (const void *blocks, size_t n_blocks, float *dst),                        \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq4_nl_row, (const void *blocks, size_t n_blocks, float *dst),                       \
	  (blocks, n_blocks, dst))                                                                     \
	X(matmul_f32_f32,                                                                              \
	  (const float *restrict w, const float *restrict x, float *restrict y, int n, int k),         \
	  (w, x, y, n, k))                                                                             \
	X(matmul_f32_f32_batch,                                                                        \
	  (const float *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,   \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f32_f32_repacked_batch,                                                               \
	  (const float *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,   \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f16_f32,                                                                              \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k),          \
	  (w, x, y, n, k))                                                                             \
	X(matmul_f16_f32_batch,                                                                        \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,    \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f16_f32_repacked_batch,                                                               \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,    \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_bf16_f32,                                                                             \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k),          \
	  (w, x, y, n, k))                                                                             \
	X(matmul_bf16_f32_batch,                                                                       \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,    \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_bf16_f32_repacked_batch,                                                              \
	  (const void *restrict w, const float *restrict x, float *restrict y, int n, int k, int m,    \
	   int x_row_stride, int y_row_stride),                                                        \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_generic_f32,                                                                          \
	  (const void *w, uint32_t w_type, const float *x, float *y, int n, int k),                    \
	  (w, w_type, x, y, n, k))                                                                     \
	X(matmul_q4_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q4_1_q8_qonly_f32,                                                                    \
	  (const void *w, const q8_1_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q4_1_repacked_q8_f32,                                                                 \
	  (const void *w, const float *restrict x, float *restrict y, int n, int k,                    \
	   quant_scratch *qs),                                                                         \
	  (w, x, y, n, k, qs))                                                                         \
	X(matmul_q4_1_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_1_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q3_k_q8_k_qonly_f32,                                                                  \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q3_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q4_k_q8_k_qonly_f32,                                                                  \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q4_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq2_xxs_q8_k_qonly_f32,                                                               \
	  (const void *w, const q8_k_block *x, size_t xs, float *y, int ys, int n, int k, int m),      \
	  (w, x, xs, y, ys, n, k, m))                                                                  \
	X(matmul_iq2_xxs_repacked_q8_k_qonly_f32,                                                      \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq2_s_q8_k_qonly_f32,                                                                 \
	  (const void *w, const q8_k_block *x, size_t xs, float *y, int ys, int n, int k, int m),      \
	  (w, x, xs, y, ys, n, k, m))                                                                  \
	X(matmul_iq2_s_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq3_xxs_q8_k_qonly_f32,                                                               \
	  (const void *w, const q8_k_block *x, size_t xs, float *y, int ys, int n, int k, int m),      \
	  (w, x, xs, y, ys, n, k, m))                                                                  \
	X(matmul_iq3_xxs_repacked_q8_k_qonly_f32,                                                      \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq3_s_q8_k_qonly_f32,                                                                 \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq3_s_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq4_nl_q8_qonly_f32,                                                                  \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq4_nl_repacked_q8_qonly_f32,                                                         \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq4_xs_q8_k_qonly_f32,                                                                \
	  (const void *w, const q8_k_block *x, size_t xs, float *y, int ys, int n, int k, int m),      \
	  (w, x, xs, y, ys, n, k, m))                                                                  \
	X(matmul_iq4_xs_repacked_q8_k_qonly_f32,                                                       \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q4_q8_qonly_f32,                                                                      \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q1_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q2_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_0_q8_f32,                                                                          \
	  (const void *w, const float *restrict x, float *restrict y, int n, int k,                    \
	   quant_scratch *qs),                                                                         \
	  (w, x, y, n, k, qs))                                                                         \
	X(matmul_q5_0_q8_qonly_f32,                                                                    \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_0_repacked_q8_f32,                                                                 \
	  (const void *w, const float *restrict x, float *restrict y, int n, int k,                    \
	   quant_scratch *qs),                                                                         \
	  (w, x, y, n, k, qs))                                                                         \
	X(matmul_q5_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_1_q8_f32,                                                                          \
	  (const void *w, const float *restrict x, float *restrict y, int n, int k,                    \
	   quant_scratch *qs),                                                                         \
	  (w, x, y, n, k, qs))                                                                         \
	X(matmul_q5_1_q8_qonly_f32,                                                                    \
	  (const void *w, const q8_1_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_1_repacked_q8_f32,                                                                 \
	  (const void *w, const float *restrict x, float *restrict y, int n, int k,                    \
	   quant_scratch *qs),                                                                         \
	  (w, x, y, n, k, qs))                                                                         \
	X(matmul_q5_1_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_1_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q8_0_q8_qonly_f32,                                                                    \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q8_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q2_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_k_q8_k_qonly_f32,                                                                  \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q5_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q6_k_q8_qonly_f32,                                                                    \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q6_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_tq1_0_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_tq2_0_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq1_s_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq1_m_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq2_xs_repacked_q8_k_qonly_f32,                                                       \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(moe_activate_gelu,                                                                           \
	  (float *restrict act, const float *restrict gate, const float *restrict up, int n, float gs, \
	   float us),                                                                                  \
	  (act, gate, up, n, gs, us))                                                                  \
	X(moe_activate_silu,                                                                           \
	  (float *restrict act, const float *restrict gate, const float *restrict up, int n, float gs, \
	   float us),                                                                                  \
	  (act, gate, up, n, gs, us))                                                                  \
	X(quantize_q8_0, (const float *x, q8_0_block *dst, int n), (x, dst, n))                        \
	X(quantize_q8_1, (const float *x, void *dst, int n), (x, dst, n))                              \
	X(quantize_q8_k, (const float *x, q8_k_block *y, int n), (x, y, n))                            \
	X(rmsnorm, (const float *x, const float *w, float *y, int n, float eps), (x, w, y, n, eps))    \
	X(rmsnorm_noweight, (const float *x, float *y, int n, float eps), (x, y, n, eps))              \
	X(rmsnorm_per_head,                                                                            \
	  (const float *x, const float *w, float *y, int n_heads, int head_dim, float eps),            \
	  (x, w, y, n_heads, head_dim, eps))

#define CPU_QUANT_FLOAT_FUNCS(X)                                                                   \
	X(dot_f32, (const float *restrict a, const float *restrict b, int n), (a, b, n))               \
	X(softmax_masked, (float *restrict scores, int n_valid), (scores, n_valid))

typedef struct {
#define CPU_DECL_VOID(name, params, args) void(*name) params;
#define CPU_DECL_FLOAT(name, params, args) float(*name) params;
	CPU_QUANT_VOID_FUNCS(CPU_DECL_VOID)
	CPU_QUANT_FLOAT_FUNCS(CPU_DECL_FLOAT)
#undef CPU_DECL_VOID
#undef CPU_DECL_FLOAT
} cpu_quants_impl;

#define CPU_DISPATCH_JOIN2(a, b) a##b
#define CPU_DISPATCH_JOIN(a, b) CPU_DISPATCH_JOIN2(a, b)
#define CPU_DISPATCH_SYMBOL(name) CPU_DISPATCH_JOIN(name, CPU_VARIANT_SUFFIX)


#define CPU_EXTERN_VOID(name, params, args) extern void CPU_DISPATCH_SYMBOL(name) params;
#define CPU_EXTERN_FLOAT(name, params, args) extern float CPU_DISPATCH_SYMBOL(name) params;
#define CPU_IMPL_ENTRY(name, params, args) .name = CPU_DISPATCH_SYMBOL(name),
#define CPU_DECLARE_VARIANT()                                                                      \
	CPU_QUANT_VOID_FUNCS(CPU_EXTERN_VOID)                                                          \
	CPU_QUANT_FLOAT_FUNCS(CPU_EXTERN_FLOAT)
#define CPU_DEFINE_VARIANT(name)                                                                   \
	static const cpu_quants_impl name = {CPU_QUANT_VOID_FUNCS(CPU_IMPL_ENTRY)                      \
											 CPU_QUANT_FLOAT_FUNCS(CPU_IMPL_ENTRY)};

#define CPU_WRAP_VOID(name, params, args)                                                          \
	void name params {                                                                             \
		g_impl->name args;                                                                         \
	}
#define CPU_WRAP_FLOAT(name, params, args)                                                         \
	float name params {                                                                            \
		return g_impl->name args;                                                                  \
	}


#define CPU_VARIANT_SUFFIX __avx2
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_avx2)
#undef CPU_VARIANT_SUFFIX

#define CPU_VARIANT_SUFFIX __avx512
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_avx512)
#undef CPU_VARIANT_SUFFIX

static const cpu_quants_impl *g_impl;
static cpu_variant			  g_variant;

static const cpu_quants_impl *impl_for(cpu_variant variant) {
	switch (variant) {
	case CPU_VARIANT_AVX512:
		return &impl_avx512;
	default:
		return &impl_avx2;
	}
}


static bool variant_parse(const char *text, cpu_variant *out) {
	for (int v = 0; v < CPU_VARIANT_COUNT; v++) {
		if (strcmp(text, cpu_variant_name((cpu_variant)v)) == 0) {
			*out = (cpu_variant)v;
			return true;
		}
	}
	return false;
}

static cpu_variant select_variant(void) {
	const char *requested = getenv("KAPPAI_CPU_VARIANT");
	if (requested && *requested && strcmp(requested, "auto") != 0) {
		cpu_variant variant;
		if (!variant_parse(requested, &variant)) {
			WARN("cpu: unknown KAPPAI_CPU_VARIANT '%s'; using automatic selection", requested);
		} else if (!cpu_variant_available(variant)) {
			WARN("cpu: KAPPAI_CPU_VARIANT '%s' is not supported by this CPU; using automatic "
				 "selection",
				 requested);
		} else {
			INFO("cpu: using forced quant variant '%s'", requested);
			return variant;
		}
	}
	return cpu_variant_select();
}

static void __attribute__((constructor)) cpu_quants_dispatch_init(void) {
	g_variant = select_variant();
	g_impl	  = impl_for(g_variant);
}


const char *cpu_variant_name(cpu_variant variant) {
	switch (variant) {
	case CPU_VARIANT_AVX512:
		return "avx512";
	default:
		return "avx2";
	}
}

bool cpu_variant_available(cpu_variant variant) {
	const cpu_features *f = cpu_features_get();
	if (variant == CPU_VARIANT_AVX512)
		return f->avx512f && f->avx512bw && f->avx512dq && f->avx512vl && f->avx512vnni;
	return f->avx2 && f->fma && f->f16c;
}

cpu_variant cpu_variant_select(void) {
	if (cpu_variant_available(CPU_VARIANT_AVX512))
		return CPU_VARIANT_AVX512;
	return CPU_VARIANT_AVX2;
}

CPU_QUANT_VOID_FUNCS(CPU_WRAP_VOID)
CPU_QUANT_FLOAT_FUNCS(CPU_WRAP_FLOAT)

#endif
