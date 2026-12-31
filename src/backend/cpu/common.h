#ifndef CPU_COMMON_H
#define CPU_COMMON_H

#include "backend/backend.h"
#include "loader/gguf.h"
#include "log.h"
#include "threadpool.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define NUM_EXP_LIMIT 88.0f
#define NUM_TANH_LIMIT 10.0f
#define NUM_INV_LN2 1.4426950408889634f
#define NUM_LN2_HI 6.9314718055994529e-01f
#define NUM_LN2_LO (-1.9046542121259336e-09f)
#define NUM_RMS_LANES 256
#define NUM_DOT_LANES 16
#define NUM_ATTN_BLOCK 4

static inline uint32_t num_f32_bits(float f) {
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	return u;
}

static inline float num_bits_f32(uint32_t u) {
	float f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

static inline float num_exp_poly(float r) {
	const float c0 = 0x1.ffffecp-1f;
	const float c1 = 0x1.fffdb6p-2f;
	const float c2 = 0x1.555e66p-3f;
	const float c3 = 0x1.573e2ep-5f;
	const float c4 = 0x1.0e4020p-7f;
	float		u  = r * r;
	float		p  = fmaf(c2, r, c1);
	float		q  = fmaf(c4, r, c3);
	p			   = fmaf(q, u, p);
	return fmaf(p, u, c0 * r);
}

static inline float num_expf(float x) {
	const float r = 0x1.8p23f;
	float		z = fmaf(x, 0x1.715476p+0f, r);
	float		n = z - r;
	float		b = fmaf(-n, 0x1.62e4p-1f, x);
	b			  = fmaf(-n, 0x1.7f7d1cp-20f, b);
	uint32_t e	  = num_f32_bits(z) << 23;
	float	 k	  = num_bits_f32(e + num_f32_bits(1.0f));
	if (fabsf(n) <= 126.0f)
		return fmaf(k, num_exp_poly(b), k);
	uint32_t d	= (n <= 0.0f) ? 0x82000000u : 0u;
	float	 s1 = num_bits_f32(d + 0x7f000000u);
	float	 s2 = num_bits_f32(e - d);
	float	 j	= num_exp_poly(b);
	if (fabsf(n) > 192.0f)
		return s1 * s1;
	return fmaf(s2, j, s2) * s1;
}

static inline float num_expm1f(float x) {
	return expm1f(x);
}

static inline float num_tanhf(float x) {
	return tanhf(x);
}

static inline float num_sigmoidf(float x) {
	return 1.0f / (1.0f + expf(-x));
}

static inline float num_silu(float x) {
	return x / (1.0f + num_expf(-x));
}

extern float		   num_gelu_table[1u << 16];
static inline uint16_t num_f32_to_f16(float f);

static inline float num_gelu_tanh(float x) {
	if (x <= -10.0f)
		return 0.0f;
	if (x >= 10.0f)
		return x;
	return num_gelu_table[num_f32_to_f16(x)];
}

static inline float num_rms_scale(double sum_sq, int n, float eps) {
	float mean = (float)(sum_sq / (double)n);
	float v	   = mean + eps;
	return v > 0.0f ? 1.0f / sqrtf(v) : 0.0f;
}

static inline float num_f16_to_f32(uint16_t h) {
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits;
	if (exp == 0) {
		if (mant == 0) {
			bits = sign;
		} else {
			int e = -14;
			while ((mant & 0x400u) == 0) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
		}
	} else if (exp == 31) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static inline uint16_t num_f32_to_f16(float f) {
	uint32_t bits = num_f32_bits(f);
	uint32_t sign = (bits >> 16) & 0x8000u;
	uint32_t a	  = bits & 0x7FFFFFFFu;
	if (a >= 0x7F800000u)
		return (uint16_t)(sign | (a > 0x7F800000u ? 0x7E00u : 0x7C00u));
	if (a >= 0x477FF000u)
		return (uint16_t)(sign | 0x7C00u);
	if (a <= 0x33000000u)
		return (uint16_t)sign;
	if (a < 0x38800000u) {
		uint32_t shift = 126u - (a >> 23);
		uint32_t m	   = (a & 0x7FFFFFu) | 0x800000u;
		uint32_t h	   = m >> shift;
		uint32_t rem   = m & ((1u << shift) - 1u);
		uint32_t half  = 1u << (shift - 1u);
		if (rem > half || (rem == half && (h & 1u)))
			h++;
		return (uint16_t)(sign | h);
	}
	uint32_t r = a + 0xFFFu + ((a >> 13) & 1u);
	return (uint16_t)(sign | ((r - 0x38000000u) >> 13));
}

#define MATMUL_MR 8
#define Q8_0_REPACKED_ROWS 8
#define Q4_0_REPACKED_ROWS 8
#define Q8_0_REPACKED_GROUP_BYTES (Q8_0_REPACKED_ROWS * sizeof(uint16_t) + Q8_0_REPACKED_ROWS * 32)
#define Q4_0_REPACKED_GROUP_BYTES (Q4_0_REPACKED_ROWS * sizeof(uint16_t) + Q4_0_REPACKED_ROWS * 16)
#define Q4_1_REPACKED_ROWS 8
#define Q4_1_REPACKED_OFF_D 0
#define Q4_1_REPACKED_OFF_M 16
#define Q4_1_REPACKED_OFF_QS 32
#define Q4_1_REPACKED_GROUP_BYTES (Q4_1_REPACKED_OFF_QS + Q4_1_REPACKED_ROWS * 16)
#define Q5_0_REPACKED_ROWS 8
#define Q5_0_REPACKED_OFF_D 0
#define Q5_0_REPACKED_OFF_QH 16
#define Q5_0_REPACKED_OFF_QS 48
#define Q5_0_REPACKED_GROUP_BYTES (Q5_0_REPACKED_OFF_QS + Q5_0_REPACKED_ROWS * 16)
#define Q5_1_REPACKED_ROWS 8
#define Q5_1_REPACKED_OFF_D 0
#define Q5_1_REPACKED_OFF_M 16
#define Q5_1_REPACKED_OFF_QH 32
#define Q5_1_REPACKED_OFF_QS 64
#define Q5_1_REPACKED_GROUP_BYTES (Q5_1_REPACKED_OFF_QS + Q5_1_REPACKED_ROWS * 16)
#define IQ4_NL_REPACKED_ROWS 8
#define IQ3_S_REPACKED_BLOCK_BYTES 134
#define IQ3_S_REPACKED_ROWS 8
#define IQ3_S_REPACKED_GROUP_BYTES                                                                 \
	(IQ3_S_REPACKED_ROWS * sizeof(uint16_t) + IQ3_S_REPACKED_ROWS * 4 + IQ3_S_REPACKED_ROWS * 128)
#define IQ4_XS_REPACKED_ROWS 8
#define IQ4_XS_REPACKED_ROW_BYTES (sizeof(uint16_t) + 8 + 128)
#define IQ4_XS_REPACKED_GROUP_BYTES (IQ4_XS_REPACKED_ROWS * IQ4_XS_REPACKED_ROW_BYTES)
#define IQ4_XS_REPACKED_OFF_D 0
#define IQ4_XS_REPACKED_OFF_SCALES (IQ4_XS_REPACKED_ROWS * sizeof(uint16_t))
#define IQ4_XS_REPACKED_OFF_QS (IQ4_XS_REPACKED_OFF_SCALES + IQ4_XS_REPACKED_ROWS * 8)
#define IQ3_XXS_REPACKED_ROWS 8
#define IQ3_XXS_REPACKED_ROW_BYTES (sizeof(uint16_t) + 8 + 128)
#define IQ3_XXS_REPACKED_GROUP_BYTES (IQ3_XXS_REPACKED_ROWS * IQ3_XXS_REPACKED_ROW_BYTES)
#define IQ3_XXS_REPACKED_OFF_D 0
#define IQ3_XXS_REPACKED_OFF_SCALES (IQ3_XXS_REPACKED_ROWS * sizeof(uint16_t))
#define IQ3_XXS_REPACKED_OFF_QS (IQ3_XXS_REPACKED_OFF_SCALES + IQ3_XXS_REPACKED_ROWS * 8)
#define IQ2_XXS_REPACKED_ROWS 8
#define IQ2_XXS_REPACKED_ROW_BYTES (sizeof(uint16_t) + 8 + 128)
#define IQ2_XXS_REPACKED_GROUP_BYTES (IQ2_XXS_REPACKED_ROWS * IQ2_XXS_REPACKED_ROW_BYTES)
#define IQ2_XXS_REPACKED_OFF_D 0
#define IQ2_XXS_REPACKED_OFF_SCALES (IQ2_XXS_REPACKED_ROWS * sizeof(uint16_t))
#define IQ2_XXS_REPACKED_OFF_QS (IQ2_XXS_REPACKED_OFF_SCALES + IQ2_XXS_REPACKED_ROWS * 8)
#define IQ2_S_REPACKED_ROWS 8
#define IQ2_S_REPACKED_ROW_BYTES (sizeof(uint16_t) + 16 + 128)
#define IQ2_S_REPACKED_GROUP_BYTES (IQ2_S_REPACKED_ROWS * IQ2_S_REPACKED_ROW_BYTES)
#define IQ2_S_REPACKED_OFF_D 0
#define IQ2_S_REPACKED_OFF_SCALES (IQ2_S_REPACKED_ROWS * sizeof(uint16_t))
#define IQ2_S_REPACKED_OFF_QS (IQ2_S_REPACKED_OFF_SCALES + IQ2_S_REPACKED_ROWS * 16)

#define Q4_K_REPACKED_ROWS 8
#define Q4_K_REPACKED_OFF_D 0
#define Q4_K_REPACKED_OFF_DMIN 16
#define Q4_K_REPACKED_OFF_SCALES 32
#define Q4_K_REPACKED_OFF_SE 32

#define Q4_K_REPACKED_OFF_QS (Q4_K_REPACKED_OFF_SCALES + Q4_K_REPACKED_ROWS * 12)
#define Q4_K_REPACKED_GROUP_BYTES (Q4_K_REPACKED_OFF_QS + Q4_K_REPACKED_ROWS * 128)

#define Q5_K_REPACKED_ROWS 8
#define Q5_K_REPACKED_OFF_D 0
#define Q5_K_REPACKED_OFF_DMIN 16
#define Q5_K_REPACKED_OFF_SE 32
#define Q5_K_REPACKED_OFF_QH 160
#define Q5_K_REPACKED_OFF_QS 416
#define Q5_K_REPACKED_GROUP_BYTES (Q5_K_REPACKED_OFF_QS + Q5_K_REPACKED_ROWS * 128)

#define Q6_K_REPACKED_ROWS 8
#define Q6_K_REPACKED_OFF_QL 0
#define Q6_K_REPACKED_OFF_QH (Q6_K_REPACKED_OFF_QL + Q6_K_REPACKED_ROWS * 128)
#define Q6_K_REPACKED_OFF_SCALES (Q6_K_REPACKED_OFF_QH + Q6_K_REPACKED_ROWS * 64)
#define Q6_K_REPACKED_OFF_D (Q6_K_REPACKED_OFF_SCALES + Q6_K_REPACKED_ROWS * 16)
#define Q6_K_REPACKED_GROUP_BYTES (Q6_K_REPACKED_OFF_D + Q6_K_REPACKED_ROWS * 2)

#define Q3_K_REPACKED_ROWS 8
#define Q3_K_REPACKED_OFF_D 0
#define Q3_K_REPACKED_OFF_SCALES (Q3_K_REPACKED_OFF_D + Q3_K_REPACKED_ROWS * 2)
#define Q3_K_REPACKED_OFF_HM (Q3_K_REPACKED_OFF_SCALES + Q3_K_REPACKED_ROWS * 12)
#define Q3_K_REPACKED_OFF_QS (Q3_K_REPACKED_OFF_HM + Q3_K_REPACKED_ROWS * 32)
#define Q3_K_REPACKED_GROUP_BYTES (Q3_K_REPACKED_OFF_QS + Q3_K_REPACKED_ROWS * 64)
#define Q3_K_REPACKED_ROW_BYTES (Q3_K_REPACKED_GROUP_BYTES / Q3_K_REPACKED_ROWS)

typedef struct {
	uint16_t d;
	uint8_t	 qs[16];
} q4_0_block;
_Static_assert(sizeof(q4_0_block) == 18, "");

typedef struct {
	uint16_t d;
	uint16_t m;
	uint8_t	 qs[16];
} q4_1_block;
_Static_assert(sizeof(q4_1_block) == 20, "");

typedef struct {
	uint16_t d;
	uint8_t	 qh[4];
	uint8_t	 qs[16];
} q5_0_block;
_Static_assert(sizeof(q5_0_block) == 22, "");

typedef struct {
	uint16_t d;
	uint16_t m;
	uint8_t	 qh[4];
	uint8_t	 qs[16];
} q5_1_block;
_Static_assert(sizeof(q5_1_block) == 24, "");

typedef struct {
	uint16_t d;
	uint8_t	 qs[16];
} iq4_nl_block;
_Static_assert(sizeof(iq4_nl_block) == 18, "");

typedef struct {
	uint16_t d;
	uint8_t	 qs[64];
	uint8_t	 qh[8];
	uint8_t	 signs[32];
	uint8_t	 scales[4];
} iq3_s_block;
_Static_assert(sizeof(iq3_s_block) == 110, "wrong iq3s block size");

typedef struct {
	uint16_t d;
	uint16_t qs[32];
} iq2_xxs_block;
_Static_assert(sizeof(iq2_xxs_block) == 66, "wrong iq2_xxs block size");

typedef struct {
	uint16_t d;
	uint8_t	 qs[96];
} iq3_xxs_block;
_Static_assert(sizeof(iq3_xxs_block) == 98, "wrong iq3_xxs block size");

typedef struct {
	uint16_t d;
	uint8_t	 qs[64];
	uint8_t	 qh[8];
	uint8_t	 scales[8];
} iq2_s_block;
_Static_assert(sizeof(iq2_s_block) == 82, "wrong iq2_s block size");

typedef struct {
	uint16_t d;
	uint16_t scales_h;
	uint8_t	 scales_l[4];
	uint8_t	 qs[128];
} iq4_xs_block;
_Static_assert(sizeof(iq4_xs_block) == 136, "wrong iq4_xs block size");

typedef struct {
	uint16_t d;
	uint8_t	 qs[16];
} q1_0_block;
_Static_assert(sizeof(q1_0_block) == 18, "wrong q1_0 block size");

typedef struct {
	uint16_t d;
	uint8_t	 qs[16];
} q2_0_block;
_Static_assert(sizeof(q2_0_block) == 18, "wrong q2_0 block size");

typedef struct {
	uint8_t	 scales[16];
	uint8_t	 qs[64];
	uint16_t d;
	uint16_t dmin;
} q2_k_block;
_Static_assert(sizeof(q2_k_block) == 84, "wrong q2_k block size");

typedef struct {
	uint16_t d;
	uint16_t qs[32];
	uint8_t	 scales[8];
} iq2_xs_block;
_Static_assert(sizeof(iq2_xs_block) == 74, "wrong iq2_xs block size");

typedef struct {
	uint16_t d;
	uint8_t	 qs[32];
	uint16_t qh[8];
} iq1_s_block;
_Static_assert(sizeof(iq1_s_block) == 50, "wrong iq1_s block size");

typedef struct {
	uint8_t qs[32];
	uint8_t qh[16];
	uint8_t scales[8];
} iq1_m_block;
_Static_assert(sizeof(iq1_m_block) == 56, "wrong iq1_m block size");

typedef struct {
	uint16_t d;
	uint8_t	 index_low[32];
	uint8_t	 index_high_signs[32];
	uint8_t	 scales[8];
} iq2_xs_repacked_block;
_Static_assert(sizeof(iq2_xs_repacked_block) == sizeof(iq2_xs_block), "");

typedef struct {
	uint16_t d;
	uint8_t	 sub_scales[6];
	uint8_t	 qs[32];
	uint8_t	 qh[16];
} iq1_m_repacked_block;
_Static_assert(sizeof(iq1_m_repacked_block) == sizeof(iq1_m_block), "");

typedef struct {
	uint8_t	 qs[48];
	uint8_t	 qh[4];
	uint16_t d;
} tq1_0_block;
_Static_assert(sizeof(tq1_0_block) == 54, "wrong tq1_0 block size");

typedef struct {
	uint8_t	 qs[64];
	uint16_t d;
} tq2_0_block;
_Static_assert(sizeof(tq2_0_block) == 66, "wrong tq2_0 block size");

typedef struct {
	uint8_t	 hmask[32];
	uint8_t	 qs[64];
	uint8_t	 scales[12];
	uint16_t d;
} q3_k_block;
_Static_assert(sizeof(q3_k_block) == 110, "");

typedef struct {
	uint16_t d;
	uint16_t dmin;
	uint8_t	 scales[12];
	uint8_t	 qs[128];
} q4_k_block;
_Static_assert(sizeof(q4_k_block) == 144, "");

typedef struct {
	uint16_t d;
	uint16_t dmin;
	uint8_t	 scales[12];
	uint8_t	 qh[32];
	uint8_t	 qs[128];
} q5_k_block;
_Static_assert(sizeof(q5_k_block) == 176, "");

typedef struct {
	uint8_t	 ql[128];
	uint8_t	 qh[64];
	int8_t	 scales[16];
	uint16_t d;
} q6_k_block;
_Static_assert(sizeof(q6_k_block) == 210, "");

typedef struct {
	uint16_t d;
	int8_t	 qs[32];
} q8_0_block;
_Static_assert(sizeof(q8_0_block) == 34, "");

typedef struct {
	uint16_t d;
	uint16_t s;
	int8_t	 qs[32];
} q8_1_block;
_Static_assert(sizeof(q8_1_block) == 36, "");

typedef struct {
	float	d;
	int8_t	qs[256];
	int16_t bsums[16];
} q8_k_block;
_Static_assert(sizeof(q8_k_block) == 292, "");

float f16_to_f32(uint16_t h);

static inline void q3_k_repacked_unpack_scales(const uint8_t *src, int8_t out[16]) {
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
		out[i] = (int8_t)(scales[i] - 32);
}

static inline float q3_k_dot_block(const uint8_t *hm, const uint8_t *qb, const uint8_t *scale_bytes,
								   uint16_t d_raw, const q8_k_block *restrict xb) {
	int8_t scales[16];
	q3_k_repacked_unpack_scales(scale_bytes, scales);

	int32_t total = 0;
	for (int half = 0; half < 2; half++) {
		const uint8_t *q = qb + half * 32;
		const int8_t  *x = xb->qs + half * 128;
		for (int j = 0; j < 4; j++) {
			const uint8_t mask = (uint8_t)(1u << (j + 4 * half));
			int32_t		  acc0 = 0;
			int32_t		  acc1 = 0;
			for (int l = 0; l < 16; l++) {
				int q0 = (q[l] >> (2 * j)) & 3;
				int q1 = (q[l + 16] >> (2 * j)) & 3;
				int h0 = (hm[l] & mask) ? 0 : 4;
				int h1 = (hm[l + 16] & mask) ? 0 : 4;
				acc0 += (q0 - h0) * x[j * 32 + l];
				acc1 += (q1 - h1) * x[j * 32 + 16 + l];
			}
			int si = half * 8 + 2 * j;
			total += scales[si] * acc0 + scales[si + 1] * acc1;
		}
	}
	return f16_to_f32(d_raw) * xb->d * (float)total;
}

static inline float q3_k_repacked_dot_block(const uint8_t *block, int r,
											const q8_k_block *restrict xb) {
	return q3_k_dot_block(block + Q3_K_REPACKED_OFF_HM + (size_t)r * 32,
						  block + Q3_K_REPACKED_OFF_QS + (size_t)r * 64,
						  block + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12,
						  *(const uint16_t *)(block + Q3_K_REPACKED_OFF_D + (size_t)r * 2), xb);
}

static inline void q3_k_q8_k_rows_generic(const void *w, const q8_k_block *restrict xq,
										  float *restrict y, int row_begin, int row_end, int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q3_k_block);

	for (int row = row_begin; row < row_end; row++) {
		const q3_k_block *blocks = (const q3_k_block *)(wb + (size_t)row * row_stride);
		float			  sum	 = 0;
		for (int bi = 0; bi < blocks_per_row; bi++)
			sum += q3_k_dot_block(blocks[bi].hmask, blocks[bi].qs, blocks[bi].scales, blocks[bi].d,
								  &xq[bi]);
		y[row] = sum;
	}
}

static inline void matmul_q3_k_q8_k_qonly_f32_generic(const void *w, const q8_k_block *restrict xq,
													  size_t	  xq_row_stride_blocks,
													  float *restrict y, int y_row_stride, int n,
													  int k, int m) {
	for (int t = 0; t < m; t++)
		q3_k_q8_k_rows_generic(w, xq + (size_t)t * xq_row_stride_blocks,
							   y + (size_t)t * y_row_stride, 0, n, k);
}

static inline void q3_k_repacked_q8_k_rows_generic(const void *w, const q8_k_block *restrict xq,
												   float *restrict y, int row_begin, int row_end,
												   int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q3_K_REPACKED_ROWS); g < row_end;
		 g += Q3_K_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + ((size_t)g / Q3_K_REPACKED_ROWS) * (size_t)blocks_per_row *
										 Q3_K_REPACKED_GROUP_BYTES;
		float		   sumf[Q3_K_REPACKED_ROWS] = {0};
		int			   rmax						= row_end - g;
		if (rmax > Q3_K_REPACKED_ROWS)
			rmax = Q3_K_REPACKED_ROWS;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t	 *block = dgroup + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;
			const q8_k_block *xb	= &xq[bi];
			for (int r = 0; r < rmax; r++)
				sumf[r] += q3_k_repacked_dot_block(block, r, xb);
		}
		for (int r = 0; r < rmax; r++) {
			int row = g + r;
			if (row >= row_begin)
				y[row] = sumf[r];
		}
	}
}

static inline void matmul_q3_k_repacked_q8_k_qonly_f32_generic(const void *w,
															   const q8_k_block *restrict xq,
															   size_t xq_row_stride_blocks,
															   float *restrict y, int y_row_stride,
															   int n, int k, int m) {
	for (int t = 0; t < m; t++)
		q3_k_repacked_q8_k_rows_generic(w, xq + (size_t)t * xq_row_stride_blocks,
										y + (size_t)t * y_row_stride, 0, n, k);
}

typedef struct {
	grow_buf q8_buf;
} quant_scratch;

float cpu_generic_f16_to_f32(uint16_t h);
float cpu_generic_bf16_to_f32(uint16_t h);
void  cpu_generic_f32_to_f16_row(const float *src, uint16_t *dst, int n);
void  cpu_generic_scale_f32(float *x, float s, int n);
void  cpu_generic_add_scale_f32(float *x, const float *y, float s, int n);
void  cpu_generic_gdn_decay_accum_f32(float *restrict row, float *restrict mem, float decay,
									  float ks, int n);
void  cpu_generic_gdn_update_accum_f32(float *restrict row, float *restrict y,
									   const float *restrict delta, float ks, float qs, int n);
void  cpu_generic_gdn_out_norm_f32(float *restrict y, const float *restrict norm_w,
								   const float *restrict z, float inv_rms, int n);
void  cpu_generic_dequant_q8_0_row(const void *blocks, size_t n_blocks, float *dst);
void  cpu_generic_dequant_iq2_s_row(const void *blocks, size_t n_blocks, float *dst);
void  cpu_generic_dequant_iq2_xxs_row(const void *blocks, size_t n_blocks, float *dst);
void  cpu_generic_dequant_iq3_xxs_row(const void *blocks, size_t n_blocks, float *dst);
void  cpu_generic_dequant_iq4_xs_row(const void *blocks, size_t n_blocks, float *dst);

typedef void (*dequant_blocks_fn)(const void *src, size_t n_blocks, float *dst);

static const int8_t kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static const int8_t iq3_xxs_repacked_decode[16] = {
	4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62,
};

static const int8_t iq2_repacked_decode[16] = {
	8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

typedef iq3_s_block iq3s_block;

static const uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

static const int8_t iq3_s_repacked_decode[16] = {
	1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15,
};

#define MATMUL_Q8_F32(name, xq_t, qk, quantize_fn, qonly_fn)                                       \
	void matmul_##name##_f32(const void *w, const float *restrict x, float *restrict y, int n,     \
							 int k, quant_scratch *qs) {                                           \
		int blocks_per_row = k / (qk);                                                             \
		quant_scratch_ensure(qs, (size_t)blocks_per_row * sizeof(xq_t));                           \
		xq_t *xq = qs->q8_buf.p;                                                                   \
		quantize_fn(x, xq, k);                                                                     \
		qonly_fn(w, xq, 0, y, n, n, k, 1);                                                         \
	}

#define MATMUL_REPACKED_QX_BATCH(name, xq_t, rows_fn)                                              \
	void matmul_##name##_qonly_f32(const void *w, const xq_t *restrict xq,                         \
								   size_t	   xq_row_stride_blocks, float *restrict y,            \
								   int y_row_stride, int n, int k, int m) {                        \
		for (int t = 0; t < m; t++)                                                                \
			rows_fn(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, 0, n,  \
					k);                                                                            \
	}

#define Q4_K_REPACKED_ROW_BYTES (Q4_K_REPACKED_GROUP_BYTES / Q4_K_REPACKED_ROWS)

#define Q5_K_REPACKED_ROW_BYTES (Q5_K_REPACKED_GROUP_BYTES / Q5_K_REPACKED_ROWS)

static inline uint16_t f32_to_f16(float f) {
	return num_f32_to_f16(f);
}
void f32_to_f16_row(const float *src, uint16_t *dst, int n);
void scale_f32(float *x, float s, int n);
void add_scale_f32(float *x, const float *y, float s, int n);
void gdn_decay_accum_f32(float *restrict row, float *restrict mem, float decay, float ks, int n);
void gdn_out_norm_f32(float *restrict y, const float *restrict norm_w, const float *restrict z,
					  float inv_rms, int n);
void gdn_update_accum_f32(float *restrict row, float *restrict y, const float *restrict delta,
						  float ks, float qs, int n);

void dequant_q4_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q4_1_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q5_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q5_1_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q8_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q3_k_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q4_k_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q5_k_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q6_k_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq4_nl_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq3_s_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq2_xxs_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq3_xxs_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq2_s_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq4_xs_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q1_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q2_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_q2_k_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq2_xs_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq1_s_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_iq1_m_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_tq1_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_tq2_0_row(const void *blocks, size_t n_blocks, float *dst);
void dequant_f16_row(const void *src, int n, float *dst);
void dequant_bf16_row(const void *src, int n, float *dst);

void dequant_row_dispatch(uint32_t type, const void *src, int n_elems, float *dst);

status_code dequant_row_any(uint32_t type, const void *base, int row, int k, float *dst);

void dequant_row_plan(uint32_t type, dequant_blocks_fn *fn_out, int *divisor_out);

double rmsnorm_sum_sq(const float *x, int n);

void cpu_attention_decode_f16(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
							  const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
							  float scale);

float bf16_to_f32(uint16_t h);

void matmul_generic_f32(const void *w, uint32_t w_type, const float *x, float *y, int n, int k);

void quantize_q8_0(const float *x, q8_0_block *dst, int n);
void quantize_q8_1(const float *x, void *dst, int n);
void quantize_q8_k(const float *x, q8_k_block *y, int n);
void quant_scratch_ensure(quant_scratch *qs, size_t need);

void matmul_q4_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
					  quant_scratch *qs);
void matmul_q8_0_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs);
void matmul_q4_1_q8_f32(const void *w, const float *x, float *y, int n, int k, quant_scratch *qs);
void matmul_iq4_nl_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						  quant_scratch *qs);
void matmul_q6_k_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs);
void matmul_q4_k_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						  quant_scratch *qs);
void matmul_q5_k_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						  quant_scratch *qs);
void matmul_q8_0_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								 int k, quant_scratch *qs);
void matmul_q4_0_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								 int k, quant_scratch *qs);
void matmul_iq3_s_repacked_q8_k_f32(const void *w, const float *restrict x, float *restrict y,
									int n, int k, quant_scratch *qs);

void repack_iq4_nl_to_iq4_nl_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										   int k);
void matmul_iq4_nl_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);
void matmul_iq4_nl_repacked_q8_f32(const void *w, const float *restrict x, float *restrict y, int n,
								   int k, quant_scratch *qs);

void repack_q8_0_to_q8_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q8_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);

void repack_q2_k_to_q2_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void repack_iq2_xs_to_iq2_xs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										   int k);
void repack_iq1_s_to_iq1_s_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);
void repack_iq1_m_to_iq1_m_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);
void repack_tq1_0_to_tq1_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);
void repack_tq2_0_to_tq2_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);
void repack_q1_0_to_q1_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void repack_q2_0_to_q2_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q2_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);
void matmul_iq2_xs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										   size_t	   xq_row_stride_blocks, float *restrict y,
										   int y_row_stride, int n, int k, int m);
void matmul_iq1_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);
void matmul_iq1_m_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);
void matmul_tq1_0_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);
void matmul_tq2_0_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);
void matmul_q1_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);
void matmul_q2_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);
void repack_q4_0_to_q4_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void repack_q4_1_to_q4_1_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void repack_q5_0_to_q5_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void repack_q5_1_to_q5_1_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q4_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);
void matmul_q4_1_repacked_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);
void matmul_q5_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);
void matmul_q5_1_repacked_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);

void repack_q4_k_to_q4_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q4_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);

void repack_q5_k_to_q5_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q5_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);

void repack_q6_k_to_q6_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q6_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);

void matmul_q3_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m);
void repack_q3_k_to_q3_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k);
void matmul_q3_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);

void repack_iq3_s_to_iq3_s_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);

void repack_iq4_xs_to_iq4_xs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										   int k);
void matmul_iq4_xs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										   size_t	   xq_row_stride_blocks, float *restrict y,
										   int y_row_stride, int n, int k, int m);
void repack_iq3_xxs_to_iq3_xxs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
											 int k);
void matmul_iq3_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m);
void repack_iq2_xxs_to_iq2_xxs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
											 int k);
void matmul_iq2_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m);
void repack_iq2_s_to_iq2_s_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k);
void matmul_iq2_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);

void matmul_iq3_s_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													 float *restrict y, int row_begin, int row_end,
													 int k);
void matmul_iq4_nl_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k);
void matmul_q8_0_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k);
void matmul_q4_0_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k);
void matmul_q4_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k);
void matmul_q5_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k);
void matmul_q6_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k);

void matmul_iq3_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m);

void matmul_iq3_s_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						   quant_scratch *qs);

void matmul_q4_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
							int k, int m);
void matmul_q8_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m);
void matmul_iq4_nl_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m);
void matmul_q4_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m);
void matmul_q5_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m);
void matmul_q5_0_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs);
void matmul_q5_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m);
void matmul_q5_1_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs);
void matmul_q6_k_q8_qonly_f32(const void *w, const q8_k_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m);
void matmul_q4_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m);
void matmul_q5_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m);
void matmul_iq3_s_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								 size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								 int n, int k, int m);

void matmul_iq2_s_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y, int ys,
								 int n, int k, int m);
void matmul_iq2_xxs_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y, int ys,
								   int n, int k, int m);
void matmul_iq3_xxs_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y, int ys,
								   int n, int k, int m);
void matmul_iq4_xs_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y, int ys,
								  int n, int k, int m);
void matmul_f32_f32(const float *restrict w, const float *restrict x, float *restrict y, int n,
					int k);
void matmul_f32_f32_batch(const float *restrict w, const float *restrict x, float *restrict y,
						  int n, int k, int m, int x_row_stride, int y_row_stride);
void matmul_f16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					int k);
void matmul_f16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y, int n,
						  int k, int m, int x_row_stride, int y_row_stride);
void matmul_bf16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					 int k);
void matmul_bf16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y,
						   int n, int k, int m, int x_row_stride, int y_row_stride);
void matmul_f32_f32_repacked_batch(const float *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride);
void matmul_f16_f32_repacked_batch(const void *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride);
void matmul_bf16_f32_repacked_batch(const void *restrict w, const float *restrict x,
									float *restrict y, int n, int k, int m, int x_row_stride,
									int y_row_stride);

float dot_f32(const float *restrict a, const float *restrict b, int n);

void rmsnorm(const float *x, const float *w, float *y, int n, float eps);

static inline float num_dot_f32_f16(const float *a, const uint16_t *b, int n) {
	float lane[NUM_DOT_LANES] = {0};
	for (int d = 0; d < n; d++)
		lane[d & (NUM_DOT_LANES - 1)] = fmaf(a[d], f16_to_f32(b[d]), lane[d & (NUM_DOT_LANES - 1)]);
	for (int s = NUM_DOT_LANES / 2; s >= 4; s >>= 1)
		for (int l = 0; l < s; l++)
			lane[l] += lane[l + s];
	return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

static inline float num_dot_f32(const float *a, const float *b, int n) {
	float lane[NUM_DOT_LANES] = {0};
	for (int d = 0; d < n; d++)
		lane[d & (NUM_DOT_LANES - 1)] = fmaf(a[d], b[d], lane[d & (NUM_DOT_LANES - 1)]);
	for (int s = NUM_DOT_LANES / 2; s >= 4; s >>= 1)
		for (int l = 0; l < s; l++)
			lane[l] += lane[l + s];
	return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

static inline float num_dot_f32_sgemm4(const float *a, const float *b, int n) {
	float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
	for (int i = 0; i < n; i += 4) {
		acc0 = fmaf(a[i], b[i], acc0);
		acc1 = fmaf(a[i + 1], b[i + 1], acc1);
		acc2 = fmaf(a[i + 2], b[i + 2], acc2);
		acc3 = fmaf(a[i + 3], b[i + 3], acc3);
	}
	return (acc0 + acc1) + (acc2 + acc3);
}

static inline uint16_t num_f32_to_bf16_llama(float f) {
	uint32_t u = num_f32_bits(f);
	if ((u & 0x7fffffffu) > 0x7f800000u)
		return (uint16_t)((u >> 16) | 64u);
	u += 0x7fffu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static inline float num_dot_bf16_llama(const float *a, const uint16_t *b, int n) {
	double sum = 0.0;
	for (int i = 0; i < n; i++) {
		uint16_t ah = num_f32_to_bf16_llama(a[i]);
		float	 af = num_bits_f32((uint32_t)ah << 16);
		float	 bf = num_bits_f32((uint32_t)b[i] << 16);
		sum += (double)(af * bf);
	}
	return (float)sum;
}

static inline float num_dot_f32_bf16(const float *a, const uint16_t *b, int n) {
	float lane[NUM_DOT_LANES] = {0};
	for (int d = 0; d < n; d++)
		lane[d & (NUM_DOT_LANES - 1)] =
			fmaf(a[d], num_bits_f32((uint32_t)b[d] << 16), lane[d & (NUM_DOT_LANES - 1)]);
	for (int s = NUM_DOT_LANES / 2; s >= 4; s >>= 1)
		for (int l = 0; l < s; l++)
			lane[l] += lane[l + s];
	return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

static inline float attn_block_sum4(const float *w) {
	return (w[0] + w[1]) + (w[2] + w[3]);
}

static inline float softplusf(float x) {
	if (x > 20.0f)
		return x;
	if (x < -20.0f)
		return num_expf(x);
	return log1pf(num_expf(x));
}

static inline void rope_rotate_neox(float *v, int n_heads, int head_dim, int rope_dim,
									const float *rope_cos, const float *rope_sin) {
	int half = rope_dim / 2;
	for (int h = 0; h < n_heads; h++) {
		float *vh = v + ((size_t)h * head_dim);
		for (int j = 0; j < half; j++) {
			float c		 = rope_cos[j];
			float s		 = rope_sin[j];
			float v0	 = vh[j];
			float v1	 = vh[j + half];
			vh[j]		 = fmaf(-v1, s, v0 * c);
			vh[j + half] = fmaf(v0, s, v1 * c);
		}
	}
}

static inline void rope_rotate_rows(float *v, int n_heads, int row_stride, int half,
									const float *cs, int neox) {
	if (neox) {
		for (int h = 0; h < n_heads; h++) {
			float *vh = v + ((size_t)h * row_stride);
			for (int j = 0; j < half; j++) {
				float c		 = cs[2 * j];
				float s		 = cs[(2 * j) + 1];
				float v0	 = vh[j];
				float v1	 = vh[j + half];
				vh[j]		 = fmaf(-v1, s, v0 * c);
				vh[j + half] = fmaf(v0, s, v1 * c);
			}
		}
		return;
	}
	for (int h = 0; h < n_heads; h++) {
		float *vh = v + ((size_t)h * row_stride);
		for (int j = 0; j < half; j++) {
			float c			= cs[2 * j];
			float s			= cs[(2 * j) + 1];
			float v0		= vh[2 * j];
			float v1		= vh[(2 * j) + 1];
			vh[2 * j]		= fmaf(-v1, s, v0 * c);
			vh[(2 * j) + 1] = fmaf(v0, s, v1 * c);
		}
	}
}

void moe_activate_silu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us);
void moe_activate_gelu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us);

float softmax_masked(float *restrict scores, int n_valid);

void rmsnorm_noweight(const float *x, float *y, int n, float eps);

void rmsnorm_per_head(const float *x, const float *w, float *y, int n_heads, int head_dim,
					  float eps);

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
	if (j < 4) {
		*d = q[j] & 63;
		*m = q[j + 4] & 63;
	} else {
		*d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
		*m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
	}
}

static inline uint8_t iq3_xxs_repacked_code(int v) {
	return (uint8_t)(((((v < 0) ? -v : v) - 4) >> 3) | ((v < 0) ? 8 : 0));
}

static inline uint8_t iq2_repacked_code(int v) {
	const int a = (v < 0) ? -v : v;
	return (uint8_t)(((a == 8) ? 0 : (a == 25) ? 1 : 2) | ((v < 0) ? 4 : 0));
}

struct cpu_cache_info {
	int	   line_bytes;
	size_t l1d_bytes;
	size_t l2_bytes;
	size_t l3_bytes;
	int	   n_cpus;
	int	   detected;
};

extern cpu_cache_info g_cpu_cache;

static inline int cpu_matmul_col_block(size_t xq_row_bytes, int m) {
	enum { MIN_COLS = 32, COL_TILE = 8 };
	if (m <= MIN_COLS || xq_row_bytes == 0)
		return m;
	size_t cores  = g_cpu_cache.n_cpus > 0 ? (size_t)g_cpu_cache.n_cpus : 1;
	size_t budget = (g_cpu_cache.l2_bytes + g_cpu_cache.l3_bytes / cores) / 4 * 3;
	size_t fit	  = budget / xq_row_bytes;
	if (fit >= (size_t)m)
		return m;
	int limit  = fit < MIN_COLS ? MIN_COLS : (int)fit;
	int blocks = (m + limit - 1) / limit;
	int even   = (m + blocks - 1) / blocks;
	even	   = (even + COL_TILE - 1) / COL_TILE * COL_TILE;
	return even < m ? even : m;
}

typedef struct {
	bool neon;
	bool fma;
	bool fp16;
	bool fp16fml;
	bool dotprod;
	bool i8mm;
	bool sve;
	bool bf16;
	bool avx2;
	bool f16c;
	bool avx512f;
	bool avx512bw;
	bool avx512dq;
	bool avx512vl;
	bool avx512vnni;
	bool avx512bf16;
	bool avx512fp16;
} cpu_features;

const cpu_features *cpu_features_get(void);
const char		   *cpu_arch_name(void);

#define CPU_ELEMWISE_MIN_PER_THREAD 4096

#define MLA_KROT_PARALLEL_MIN_POS 64

#define ATTN_BITREV_MIN_M 8

#define ATTN_POOL_MIN_WORK 65536

#define HC_SUPPORTED 4

#define CPU_BACKEND_CAPS                                                                           \
	(BCAP_IS_HOST | BCAP_MULTI_MATMUL | BCAP_ROPE_QK_FUSED | BCAP_MATMUL_RESIDUAL |                \
	 BCAP_MATMUL_QONLY | BCAP_RMSNORM_ADD | BCAP_RMSNORM_MATMUL | BCAP_MATMUL_FFN_DOWN |           \
	 BCAP_KV_QUANT_Q8_0 | BCAP_KV_POS_CAP | BCAP_KV_SHIFT | BCAP_MEM_BANDWIDTH)

#define CPU_BACKEND_REGISTER(name_str, ctor_fn, prio, desc_str, init_fn)                           \
	static status_code ctor_fn(backend *out) {                                                     \
		memset(out, 0, sizeof(*out));                                                              \
		out->name	  = name_str;                                                                  \
		out->priority = prio;                                                                      \
		out->caps	  = CPU_BACKEND_CAPS;                                                          \
		out->desc	  = desc_str;                                                                  \
		return cpu_backend_fill(out, init_fn);                                                     \
	}                                                                                              \
	BACKEND_REGISTER(name_str, ctor_fn)

typedef struct {
	_Alignas(64) quant_scratch qscratch;
	grow_buf scores;
} cpu_thread_scratch;

_Static_assert(sizeof(cpu_thread_scratch) % 64 == 0, "thread scratch must not share cache lines");

typedef struct {
	grow_buf	 buf;
	const float *layer_c_cached;
	uint16_t	 layer_cached;
	uint16_t	 total_dim_cached;
	uint16_t	 kv_lora_cached;
	uint16_t	 qk_rope_cached;
	uint16_t	 half_rope_cached;
	uint32_t	 n_pos_cached;
} cpu_mla_krot_cache;

typedef struct {
	double		 theta_scale;
	double		 theta_cached;
	uint16_t	 head_dim_cached;
	grow_buf	 cs;
	uint32_t	 cs_rows;
	float		 theta_cs_cached;
	uint16_t	 head_dim_cs_cached;
	const float *freq_factors_cached;
	grow_buf	 batch_cs;
	uint16_t	 batch_head_dim;
	uint32_t	 batch_pos_start;
	uint32_t	 batch_rows;
	float		 batch_theta;
	const float *batch_freq_factors;
} cpu_rope_cs_cache;

typedef struct {
	const uint32_t *w_types;
	int				n_w_types;
	status_code (*prepare)(tpool *pool, const void *xq, size_t row_stride_blocks, int k, int m,
						   uint32_t w_type, void **out, size_t *capacity);
	status_code (*prepare_f32)(tpool *pool, const float *x, int k, int m, uint32_t w_type,
							   void **out, size_t *capacity);
	void (*matmul)(const void *w, const void *packed, float *y, int y_row_stride, int n, int k,
				   int m, uint32_t w_type, int col_begin);
} cpu_matmul_packing;

static inline bool cpu_is_qk_repacked(uint32_t type) {
	return type == GGML_TYPE_Q3_K_REPACKED || type == GGML_TYPE_Q4_K_REPACKED ||
		   type == GGML_TYPE_Q5_K_REPACKED || type == GGML_TYPE_Q6_K_REPACKED;
}

static inline bool cpu_packing_accepts(const cpu_matmul_packing *plan, uint32_t type) {
	for (int i = 0; i < plan->n_w_types; i++)
		if (plan->w_types[i] == type)
			return true;
	return false;
}

#define CPU_MATMUL_MULTI_MAX 8

typedef struct {
	quant_scratch			  qscratch;
	kv_quant_type			  kv_quant;
	uint16_t				  kv_n_layers;
	uint16_t				  n_threads;
	const cpu_matmul_packing *matmul_packing;
	tpool_chunk_fn			  shortconv_centered_chunk;
	grow_buf				  matmul_packed;
	grow_buf				  matmul_packed_k;

	grow_buf xq8_buf;
	grow_buf scores;
	size_t	 scores_want;

	size_t *kv_pos_cap;
	size_t *kv_base_pos;

	size_t *kv_layer_off;
	size_t	kv_k_bytes;

	grow_buf residual_tmp;

	grow_buf bitrev_perm_cache;

	cpu_mla_krot_cache mla_krot;
	cpu_rope_cs_cache  rope_cs;

	tpool			   *pool;
	cpu_thread_scratch *thread_scratch;

	quant_scratch matmul_multi_scratch[4];
	quant_scratch matmul_task_scratch[CPU_MATMUL_MULTI_MAX];
} cpu_priv;

typedef struct {
	uint16_t	hd_stride;
	size_t		kvh_stride;
	const void *k_base;
	const void *v_base;
} cpu_kv_layer_view;

typedef struct {
	const uint16_t *kl_base, *vl_base;
	const float	   *qf;
	float		   *outf;
	uint16_t		n_groups, head_dim, hd_stride;
	uint32_t		n_pos;
	bool			flash_attn;
	uint16_t		n_heads;
	bool			decode_order;
	bool			group_kv;
	float			scale;
	size_t			kvh_stride;
	cpu_priv	   *p;
	kv_quant_type	kv_quant;
} cpu_attn_job;

typedef struct {
	const uint16_t *kl_base, *vl_base;
	const float	   *klf_base, *vlf_base;
	const int	   *key_pos;
	const float	   *qf;
	float		   *outf;
	uint16_t		n_groups, head_dim, hd_stride;
	uint16_t		n_heads;
	uint32_t		pos_start, m, sliding_window, n_keys;
	bool			flash_attn;
	bool			decode_order;
	bool			group_kv;
	bool			kv_f32;
	float			scale;
	size_t			kvh_stride;
	cpu_priv	   *p;
	const uint32_t *bitrev_perm;
	size_t			kv_rows, kv_base;
} cpu_attn_batch_job;

static inline size_t cpu_kv_row_offset(const int *key_pos, int t, int kv_stride) {
	return (size_t)(key_pos ? key_pos[t] : t) * kv_stride;
}

typedef struct {
	const float *g, *u;
	float		*o;
} cpu_ffn_act_args;

typedef struct {
	const float *qf;
	float		*outf;
	const float *layer_c;
	const void	*k_b;
	const void	*v_b;
	uint32_t	 k_b_type, v_b_type;
	const float *k_pe_rot_all;
	const float *rope_cos_base;
	const float *rope_sin_base;
	uint16_t	 qk_head, qk_rope, qk_nope, v_head, kv_lora, half_rope;
	uint32_t	 n_pos, pos;
	float		 scale;
} cpu_mla_job;

typedef struct {
	const float *q_src;
	const float *rope_cos;
	const float *rope_sin;
	const float *k_b_h;
	const float *v_b_h;
	const float *layer_c;
	const float *k_pe_rot_all;
	uint16_t	 qk_head, qk_nope, qk_rope, kv_lora, v_head, total_dim;
	uint32_t	 n_pos;
	float		 scale;
} cpu_mla_head_args;

typedef struct {
	const float *layer_c;
	float		*k_pe_rot_all;
	const float *rope_cos_base;
	const float *rope_sin_base;
	uint16_t	 total_dim;
	uint16_t	 kv_lora;
	uint16_t	 qk_rope;
	uint16_t	 half_rope;
} cpu_mla_krot_job;

typedef struct {
	const float *g;
	const float *u;
	float		*o;
	int			 activation;
} cpu_ffn_down_act_args;

typedef struct {
	float		*vec;
	uint16_t	 n_heads, head_dim;
	uint32_t	 pos_start;
	const float *rope_cos_base, *rope_sin_base;
	bool		 rope_neox;
} cpu_rope_batch_job;

typedef struct {
	float		*q, *k;
	uint16_t	 n_heads, n_kv_heads, head_dim;
	uint32_t	 pos_start;
	const float *rope_cos_base, *rope_sin_base;
	bool		 rope_neox;
} cpu_rope_qk_batch_job;

typedef struct {
	float		*base;
	uint16_t	 n_heads, head_dim;
	uint32_t	 row_stride, pos_start;
	float		 theta;
	bool		 neox;
	const float *freq_factors;
	const float *cos_base, *sin_base;
	const float *cs_table;
} cpu_rope_ext_batch_job;

typedef struct {
	float		*x;
	const float *y;
	uint32_t	 n;
} cpu_add_batch_job;

typedef struct {
	const float *x, *w, *residual;
	float		*y;
	uint32_t	 n;
	float		 eps;
	float		 out_scale;
} cpu_rmsnorm_add_batch_job;

typedef struct {
	const float *g, *u;
	float		*o;
	uint32_t	 n;
	int			 activation;
} cpu_ffn_act_batch_job;

typedef struct {
	float *x;
	float  inv_cap;
	float  cap;
} cpu_softcap_job;

typedef struct {
	const float *mixed;
	float		*q, *gate;
	uint16_t	 n_heads, head_dim;
} cpu_split_qgate_job;

typedef struct {
	float		*out;
	const float *gate;
	uint32_t	 n;
} cpu_attn_output_gate_job;

typedef struct {
	float		*q, *k;
	const float *cos_base, *sin_base;
	uint16_t	 qn, kn, half, rope_dim, n_heads, n_kv_heads, head_dim;
	uint32_t	 pos0;
} cpu_partial_rope_qk_job;

typedef struct {
	int			 dim, n_hc;
	const float *x;
	float		*hc;
} hc_init_host_desc;

typedef struct {
	int			 dim, n_hc;
	const float *hc;
	float		*x;
} hc_final_host_desc;

typedef struct {
	int			   dim, n_hc, sinkhorn_iters;
	float		   norm_eps, eps;
	const float	  *stream;
	backend_weight fn;
	const float	  *base, *scale;
	float		  *x, *coef;
	float		  *ws;
} hc_pre_host_desc;

typedef struct {
	int			 dim, n_hc;
	const float *sub, *coef, *hc_cur;
	float		*hc_next;
} hc_post_host_desc;

typedef struct {
	int			   dim, n_heads, head_dim, conv_kernel;
	float		   gate_lower_bound, norm_eps;
	const float	  *x;
	backend_weight wq, wk, wv, wo, f_a, f_b, g_a, g_b, beta;
	const float	  *conv_q, *conv_k, *conv_v, *dt_bias, *ssm_a, *out_norm;
	float		  *conv_state, *state;
	float		  *out;
	float		  *ws;
} kda_host_desc;

typedef struct {
	int			   dim, n_heads, kv_lora, qk_head, v_head, q_lora, pos, n_threads;
	float		   norm_eps;
	const float	  *x;
	backend_weight q_a, q_b, kv_a, wo;
	const float	  *q_a_norm, *kv_a_norm;
	const void	  *k_b, *v_b;
	uint32_t	   k_b_type, v_b_type;
	float		  *latent_cache;
	float		  *out;
	float		  *ws;
} mla_absorbed_host_desc;

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>

static inline size_t cpu_host_mem_available(void) {
	mach_port_t host = mach_host_self();
	if (host == MACH_PORT_NULL)
		return 0;
	vm_size_t			   page_size = 0;
	vm_statistics64_data_t vm		 = {0};
	mach_msg_type_number_t count	 = HOST_VM_INFO64_COUNT;
	kern_return_t		   status	 = host_page_size(host, &page_size);
	if (status == KERN_SUCCESS)
		status = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
	mach_port_deallocate(mach_task_self(), host);
	if (status != KERN_SUCCESS || page_size == 0 ||
		(size_t)count * sizeof(integer_t) <
			offsetof(vm_statistics64_data_t, inactive_count) + sizeof(vm.inactive_count))
		return 0;
	uint64_t pages = (uint64_t)vm.free_count + vm.inactive_count;
	return pages > SIZE_MAX / page_size ? SIZE_MAX : (size_t)pages * (size_t)page_size;
}

static inline size_t cpu_host_mem_total(void) {
	uint64_t total = 0;
	size_t	 len   = sizeof(total);
	if (sysctlbyname("hw.memsize", &total, &len, NULL, 0) != 0 || len != sizeof(total))
		return 0;
	return total > SIZE_MAX ? SIZE_MAX : (size_t)total;
}
#endif

status_code cpu_backend_fill(backend *out, status_code (*init)(backend *, int));

int32_t cpu_argmax_f32(const float *logits, int vocab);

static inline quant_scratch *cpu_scratch_for_tid(cpu_priv *p, int tid) {
	if (p->thread_scratch && tid >= 0 && tid < p->n_threads)
		return &p->thread_scratch[tid].qscratch;
	return &p->qscratch;
}

void feat_add(char *buf, size_t cap, const char *name);
void detect_features(char *buf, size_t cap);

static inline float *cpu_grow_scores(cpu_priv *p, int tid, int need) {
	cpu_thread_scratch *ts =
		(p->thread_scratch && tid >= 0 && tid < p->n_threads) ? &p->thread_scratch[tid] : NULL;
	grow_buf *buf;
	if (ts)
		buf = &ts->scores;
	else if (p->thread_scratch && p->n_threads > 0)
		buf = &p->thread_scratch[0].scores;
	else
		buf = &p->scores;
	size_t need_bytes = (size_t)need * sizeof(float);
	if (buf->cap < need_bytes) {
		size_t	 want = (size_t)need > p->scores_want ? (size_t)need : p->scores_want;
		grow_buf g	  = {.p = buf->p};
		buf->p		  = grow_buf_ensure(&g, want * sizeof(float), 64);
		buf->cap	  = g.cap;
	}
	return buf->p;
}

static inline size_t cpu_kv_uniform_rows(const cpu_priv *p, const kv_desc *desc) {
	if (!p->kv_pos_cap || !desc->n_kv_layers)
		return (size_t)desc->n_ctx;
	size_t r = p->kv_pos_cap[0];
	for (int i = 1; i < desc->n_kv_layers; i++)
		if (p->kv_pos_cap[i] < r)
			r = p->kv_pos_cap[i];
	return r;
}

static inline void cpu_kv_layer_check(const cpu_priv *p, int layer) {
	if (p->kv_n_layers > 0 && (layer < 0 || layer >= p->kv_n_layers)) {
		ERROR("kv: layer %d is outside the %d allocated KV layers (shared-KV layers must be "
			  "remapped to their store layer)",
			  layer, p->kv_n_layers);
		abort();
	}
}

static inline size_t cpu_kv_layer_rows(const cpu_priv *p, int layer, int n_ctx) {
	cpu_kv_layer_check(p, layer);
	if (p->kv_pos_cap && p->kv_pos_cap[layer] > 0)
		return p->kv_pos_cap[layer];
	return (size_t)n_ctx;
}

static inline size_t cpu_kv_layer_base(const cpu_priv *p, int layer, size_t layer_stride,
									   size_t elem_bytes) {
	if (p->kv_layer_off)
		return p->kv_layer_off[layer] / elem_bytes;
	return (size_t)layer * layer_stride;
}

static inline cpu_kv_layer_view cpu_kv_layer_view_get(const cpu_priv *p, const buffer *k_cache,
													  const buffer *v_cache, int layer,
													  int n_kv_heads, int head_dim, size_t rows) {
	cpu_kv_layer_view v;
	if (p->kv_quant == KV_QUANT_Q8_0) {
		size_t n_blocks = ((size_t)head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
		v.hd_stride		= (int)(n_blocks * KV_Q8_0_BLOCK_BYTES);
		v.kvh_stride	= rows * (size_t)v.hd_stride;
		size_t base		= cpu_kv_layer_base(p, layer, (size_t)n_kv_heads * v.kvh_stride, 1);
		v.k_base		= (const uint8_t *)k_cache->handle + base;
		v.v_base		= (const uint8_t *)v_cache->handle + base;
		return v;
	}
	v.hd_stride	 = head_dim;
	v.kvh_stride = rows * (size_t)head_dim;
	size_t base	 = cpu_kv_layer_base(p, layer, (size_t)n_kv_heads * v.kvh_stride, sizeof(uint16_t));
	v.k_base	 = (const uint16_t *)k_cache->handle + base;
	v.v_base	 = (const uint16_t *)v_cache->handle + base;
	return v;
}

static inline void cpu_kv_window_to_slots_base(size_t b, int *attn_start, int *n_pos) {
	if (!b)
		return;
	if (*attn_start < (int)b) {
		*n_pos -= (int)b - *attn_start;
		*attn_start = 0;
		if (*n_pos < 0)
			*n_pos = 0;
	} else {
		*attn_start -= (int)b;
	}
}

static inline void cpu_kv_window_to_slots(const cpu_priv *p, int layer, int *attn_start,
										  int *n_pos) {
	if (!p->kv_base_pos)
		return;
	cpu_kv_window_to_slots_base(p->kv_base_pos[layer], attn_start, n_pos);
}

static inline size_t cpu_kv_put_slot(cpu_priv *p, int layer, int pos, int n_ctx, void *kbase,
									 void *vbase, size_t layer_off, size_t kvh_stride,
									 size_t row_bytes, int n_kv_heads) {
	if (!p->kv_base_pos || !p->kv_pos_cap)
		return (size_t)pos;
	cpu_kv_layer_check(p, layer);
	size_t pcap = p->kv_pos_cap[layer];
	if (pcap == 0 || pcap >= (size_t)n_ctx)
		return (size_t)pos;
	size_t bpos = p->kv_base_pos[layer];
	if (p->kv_k_bytes) {
		size_t need = layer_off + (size_t)n_kv_heads * kvh_stride;
		if (need > p->kv_k_bytes) {
			ERROR("kv compaction: layer %d needs %zu bytes (off %zu + %d heads x %zu stride) "
				  "but the cache holds %zu -- layout does not match this buffer",
				  layer, need, layer_off, n_kv_heads, kvh_stride, p->kv_k_bytes);
			abort();
		}
	}
	if ((size_t)pos >= bpos + pcap) {
		size_t shift = (size_t)pos - bpos - pcap + 1;
		if (shift > pcap)
			shift = pcap;
		for (int kvh = 0; kvh < n_kv_heads; kvh++) {
			char *kr = (char *)kbase + layer_off + ((size_t)kvh * kvh_stride);
			char *vr = (char *)vbase + layer_off + ((size_t)kvh * kvh_stride);
			memmove(kr, kr + shift * row_bytes, (pcap - shift) * row_bytes);
			memmove(vr, vr + shift * row_bytes, (pcap - shift) * row_bytes);
		}
		bpos += shift;
		p->kv_base_pos[layer] = bpos;
	}
	if ((size_t)pos < bpos)
		return 0;
	return (size_t)pos - bpos;
}

static inline void *cpu_ptr(const buffer *b) {
	if (b->owner && !backend_has_cap(b->owner, BCAP_IS_HOST) &&
		!backend_has_cap(b->owner, BCAP_HOST_VISIBLE_BUFFERS)) {
		ERROR("cpu_ptr: buffer owned by backend '%s' passed to CPU compute path; "
			  "this backend is missing a native op and silently fell back to host, "
			  "which corrupts memory for non-CPU-resident buffers",
			  b->owner->name);
		abort();
	}
	return (void *)((char *)b->handle + b->offset);
}

static inline float *cpu_f32(const buffer *b) {
	return cpu_ptr(b);
}

static inline const float *cpu_cf32(const buffer *b) {
	return cpu_ptr(b);
}

static inline uint8_t *cpu_bytes(const buffer *b) {
	return cpu_ptr(b);
}

static inline void cpu_kv_put_q8_0_head(uint8_t *kd, uint8_t *vd, const float *kfh,
										const float *vfh, int head_dim) {
	int	  n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	float padded[KV_Q8_0_BLOCK];
	for (int b = 0; b < n_blocks; b++) {
		int base = b * KV_Q8_0_BLOCK;
		int n	 = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;
		const float *ksrc = kfh + base;
		const float *vsrc = vfh + base;
		if (n < KV_Q8_0_BLOCK) {
			memset(padded, 0, sizeof(padded));
			memcpy(padded, ksrc, (size_t)n * sizeof(float));
			quantize_q8_0(padded, (q8_0_block *)(kd + ((size_t)b * KV_Q8_0_BLOCK_BYTES)),
						  KV_Q8_0_BLOCK);
			memset(padded, 0, sizeof(padded));
			memcpy(padded, vsrc, (size_t)n * sizeof(float));
			quantize_q8_0(padded, (q8_0_block *)(vd + ((size_t)b * KV_Q8_0_BLOCK_BYTES)),
						  KV_Q8_0_BLOCK);
		} else {
			quantize_q8_0(ksrc, (q8_0_block *)(kd + ((size_t)b * KV_Q8_0_BLOCK_BYTES)),
						  KV_Q8_0_BLOCK);
			quantize_q8_0(vsrc, (q8_0_block *)(vd + ((size_t)b * KV_Q8_0_BLOCK_BYTES)),
						  KV_Q8_0_BLOCK);
		}
	}
}

static inline void cpu_kv_put_f16_head(uint16_t *kd, uint16_t *vd, const float *kfh,
									   const float *vfh, int head_dim) {
	f32_to_f16_row(kfh, kd, head_dim);
	f32_to_f16_row(vfh, vd, head_dim);
}

static inline uint32_t *cpu_bitrev_perm_get(cpu_priv *p, int m_pow2) {
	size_t bytes = (size_t)m_pow2 * sizeof(uint32_t);
	if (p->bitrev_perm_cache.cap == bytes && p->bitrev_perm_cache.p)
		return p->bitrev_perm_cache.p;
	xfree(p->bitrev_perm_cache.p);
	p->bitrev_perm_cache = (grow_buf){0};
	uint32_t *perm		 = GROW(p->bitrev_perm_cache, uint32_t, m_pow2);
	unsigned  bits		 = 0;
	while ((1u << bits) < (unsigned)m_pow2)
		bits++;
	for (int r = 0; r < m_pow2; r++) {
		unsigned rev = 0, tmp = (unsigned)r;
		for (unsigned b = 0; b < bits; b++) {
			rev = (rev << 1) | (tmp & 1u);
			tmp >>= 1;
		}
		perm[r] = rev;
	}
	return perm;
}

void cpu_mla_head_canonical(const cpu_mla_head_args *a, float *out_h);

const float *cpu_mla_head_weight(const void *weights, uint32_t type, int h, int len, int slot);
void		 cpu_mla_absorbed_heads(tpool *pool, const mla_absorbed_host_desc *d, const float *q,
									float *q_abs, float *out, float *scratch);
void		 cpu_l2_normalize_heads(float *x, int n_heads, int head_dim);
void		 cpu_causal_conv_silu(float *state, const float *w, float *x, int channels, int kernel);
void cpu_kda_gates(float *g, float *beta, const float *dt_bias, const float *ssm_a, int n_heads,
				   int head_dim, float lower_bound);
void cpu_kda_heads_range(float *state, const float *q, const float *k, const float *v,
						 const float *g, const float *beta, float *out, int S, int begin, int end);

static inline void cpu_run_batch_full(tpool *pool, int m, int grain, int min_m,
									  tpool_chunk_fn chunk, void *job) {
	if (tpool_current_tid() < 0 && pool && m >= min_m)
		tpool_parallel_for(pool, m, grain, chunk, job);
	else
		chunk(0, m, 0, job);
}

static inline void cpu_run_batch(tpool *pool, int m, tpool_chunk_fn chunk, void *job) {
	cpu_run_batch_full(pool, m, 1, 2, chunk, job);
}

status_code cpu_hc_init(backend *self, const hc_init_host_desc *d);
status_code cpu_hc_final(backend *self, const hc_final_host_desc *d);
status_code cpu_hc_pre(backend *self, const hc_pre_host_desc *d);
status_code cpu_hc_post(backend *self, const hc_post_host_desc *d);
status_code cpu_kda(backend *self, const kda_host_desc *d);
status_code cpu_mla_absorbed(backend *self, const mla_absorbed_host_desc *d);

status_code cpu_probe(void);
status_code cpu_init(backend *self, int device_index);
void		cpu_free(backend *self);
status_code cpu_buffer_alloc_weight(backend *self, const tensor_desc *desc, buffer *out);
status_code cpu_buffer_alloc_scratch(backend *self, size_t size, buffer *out);
void		cpu_buffer_free(backend *self, buffer *buf);
status_code cpu_copy_buffer(backend *self, const buffer *src, buffer *dst, int n);
status_code cpu_buffer_read_f32(backend *self, const buffer *buf, float *host_dst, int n);
status_code cpu_buffer_write_f32(backend *self, buffer *buf, const float *host_src, int n);
status_code cpu_kv_alloc(backend *self, const kv_desc *desc, buffer *k_out, buffer *v_out);
status_code cpu_kv_put(backend *self, buffer *k, buffer *v, int layer, int pos, const buffer *k_in,
					   const buffer *v_in, int n_kv_heads, int head_dim, int n_ctx,
					   int n_kv_heads_active);
status_code cpu_kv_put_batch(backend *self, buffer *k, buffer *v, int layer, int pos_start,
							 const buffer *k_in, const buffer *v_in, int in_row_stride,
							 int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active, int m);
status_code cpu_kv_shift(backend *self, buffer *k, buffer *v, int layer,
						 const kv_shift_chunk *chunks, int n_chunks, const float *cos_tbl,
						 const float *sin_tbl, int n_kv_heads, int head_dim, int n_ctx,
						 int n_kv_heads_active);
status_code cpu_kv_export(backend *self, const buffer *k, const buffer *v, int layer, int pos_start,
						  int n_rows, int n_kv_heads, int head_dim, int n_ctx,
						  int n_kv_heads_active, void *k_dst, void *v_dst);
status_code cpu_kv_import(backend *self, buffer *k, buffer *v, int layer, int pos_start, int n_rows,
						  int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active,
						  const void *k_src, const void *v_src);
status_code cpu_embd_lookup(backend *self, const buffer *tok_embd, uint32_t tok_embd_type,
							int token, int dim, buffer *x_out);
status_code cpu_rmsnorm(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
						float eps);
status_code cpu_matmul(backend *self, const buffer *w, uint32_t w_type, const buffer *x, buffer *y,
					   int n, int k);
status_code cpu_matmul_residual(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
								const buffer *residual, buffer *y, int n, int k);
status_code cpu_matmul_batch(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
							 buffer *y, int n, int k, int m);
status_code cpu_matmul_independent(backend *self, const backend_matmul_task *tasks, int n_tasks,
								   int k);
status_code cpu_matmul_multi(backend *self, const buffer **w, const uint32_t *w_types,
							 const buffer *x, buffer **y, const int *n_list, int k, int n_matmuls);
status_code cpu_matmul_multi_batch(backend *self, const buffer **w, const uint32_t *w_types,
								   const buffer *x, buffer **y, const int *n_list, int k,
								   int n_matmuls, int m);
status_code cpu_matmul_qonly(backend *self, const buffer *w, uint32_t w_type, const buffer *x_q8,
							 uint32_t q8_type, buffer *y, int n, int k, int m);
status_code cpu_prequantize_x(backend *self, const buffer *x, int k, uint32_t q8_type,
							  buffer *x_q8_out);
status_code cpu_rope(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
					 const float *rope_cos_base, const float *rope_sin_base);
status_code cpu_rope_qk(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
						int head_dim, int pos, const float *rope_cos_base,
						const float *rope_sin_base);
status_code cpu_rope_ext(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
						 const float *rope_cos_base, const float *rope_sin_base,
						 const float *freq_factors);
status_code cpu_rope_ext_batch(backend *self, buffer *vec, int n_heads, int head_dim, int pos_start,
							   const float *rope_cos_base, const float *rope_sin_base,
							   const float *freq_factors, int m);
status_code cpu_attention(backend *self, const buffer *q, const buffer *k_cache,
						  const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
						  int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
						  int n_kv_heads_active);
status_code cpu_attention_swa(backend *self, const buffer *q, const buffer *k_cache,
							  const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							  int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							  int sliding_window, int n_kv_heads_active);
status_code cpu_add_inplace(backend *self, buffer *x, const buffer *y, int n);
status_code cpu_ffn_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n);
status_code cpu_ffn_activate_ex(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n, int activation);
status_code cpu_ffn_activate_fused_batch(backend *self, const buffer *fused, buffer *out, int n,
										 int activation, int m);
status_code cpu_rmsnorm_per_head(backend *self, const buffer *x, const buffer *w, buffer *y,
								 int n_heads, int head_dim, float eps);
status_code cpu_rmsnorm_per_head_batch(backend *self, const buffer *x, const buffer *w, buffer *y,
									   int n_heads, int head_dim, float eps, int m);
status_code cpu_rmsnorm_noweight_batch(backend *self, const buffer *x, buffer *y, int n, float eps,
									   int m);
status_code cpu_rmsnorm_noweight_per_head_batch(backend *self, const buffer *x, buffer *y,
												int n_heads, int head_dim, float eps, int m);
status_code cpu_rmsnorm_noweight(backend *self, const buffer *x, buffer *y, int n, float eps);
status_code cpu_rmsnorm_noweight_per_head(backend *self, const buffer *x, buffer *y, int n_heads,
										  int head_dim, float eps);
status_code cpu_argmax(backend *self, const buffer *logits, int n, int32_t *out_idx);
status_code cpu_gated_delta_net(backend *self, const gdn_desc *d);
status_code cpu_shortconv(backend *self, const shortconv_desc *d);
status_code cpu_dequant_row(backend *self, uint32_t type, const void *src, int n_elems, float *dst);
status_code cpu_moe_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n, float gate_scale, float up_scale, int use_gelu);
void		cpu_synchronize(backend *self);
status_code cpu_attention_mla(backend *self, const buffer *q, const buffer *kv_cache,
							  const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
							  int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
							  int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
							  const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
							  float scale);
status_code cpu_kv_alloc_mla(backend *self, int n_layers, int n_ctx, int kv_lora, int qk_rope,
							 buffer *kv_out);
status_code cpu_kv_put_mla(backend *self, buffer *kv_cache, int layer, int pos,
						   const buffer *kv_a_in, const buffer *kv_a_norm_w, int kv_lora,
						   int qk_rope, int n_ctx, float eps);
tpool	   *cpu_get_pool(backend *self);
status_code cpu_matmul_thread_local(backend *self, const void *W, uint32_t w_type, const float *x,
									float *y, int n, int k, int tid);
size_t		cpu_mem_available(backend *self);
size_t		cpu_mem_total(backend *self);
status_code cpu_rmsnorm_batch(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
							  float eps, int m);
status_code cpu_rmsnorm_matmul_batch(backend *self, const buffer *x, const buffer *norm_w,
									 buffer *tmp, const buffer **w, const uint32_t *w_types,
									 buffer **y, const int *n_list, int n_matmuls, int n, int k,
									 float eps, int m);
status_code cpu_add_batch(backend *self, buffer *x, const buffer *y, int n, int m);
status_code cpu_layernorm_modulate(backend *self, const buffer *x, const buffer *scale, buffer *y,
								   int rows, int dim, float eps);
status_code cpu_gated_add(backend *self, buffer *x, const buffer *y, const buffer *gate, int rows,
						  int dim);
status_code cpu_add_bias(backend *self, buffer *x, const buffer *bias, int rows, int dim);
status_code cpu_activate(backend *self, buffer *x, int n, int activation);
status_code cpu_rope_table(backend *self, buffer *x, const buffer *table, int rows, int heads,
						   int head_dim);
status_code cpu_attention_dense(backend *self, const dense_attention_desc *d);
status_code cpu_im2col3x3(backend *self, const im2col_desc *d);
status_code cpu_upsample_shortcut_add(backend *self, const upsample_shortcut_desc *d);
status_code cpu_ffn_activate_batch(backend *self, const buffer *gate, const buffer *up, buffer *out,
								   int n, int activation, int m);
status_code cpu_rope_batch(backend *self, buffer *vec, int n_heads, int head_dim, int pos_start,
						   const float *rope_cos_base, const float *rope_sin_base, int m);
status_code cpu_rope_qk_batch(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
							  int head_dim, int pos_start, const float *rope_cos_base,
							  const float *rope_sin_base, int m);
status_code cpu_attention_batch(backend *self, const buffer *q, const buffer *k_cache,
								const buffer *v_cache, buffer *out, int layer, int pos_start,
								int n_heads, int n_kv_heads, int head_dim, int n_ctx,
								int flash_attn, float scale, int n_kv_heads_active, int m);
status_code cpu_attention_swa_batch(backend *self, const buffer *q, const buffer *k_cache,
									const buffer *v_cache, buffer *out, int layer, int pos_start,
									int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									int flash_attn, float scale, int sliding_window,
									int n_kv_heads_active, int m);
status_code cpu_rmsnorm_add(backend *self, const buffer *x, const buffer *w, const buffer *residual,
							buffer *y, int n, float eps, float out_scale);
status_code cpu_rmsnorm_add_batch(backend *self, const buffer *x, const buffer *w,
								  const buffer *residual, buffer *y, int n, float eps,
								  float out_scale, int m);
status_code cpu_rmsnorm_add_norm_batch(backend *self, const buffer *x, const buffer *w_add,
									   const buffer *residual, buffer *y_add, const buffer *w_norm,
									   buffer *y_norm, int n, float eps, float out_scale, int m);
status_code cpu_rmsnorm_preadd_batch(backend *self, const buffer *x, const buffer *residual,
									 const buffer *w, buffer *y, int n, float eps, int m);
status_code cpu_scale_inplace(backend *self, buffer *x, float scale, int n);
status_code cpu_softcap(backend *self, buffer *x, float cap, int n);
status_code cpu_split_qgate(backend *self, const buffer *mixed, buffer *q, buffer *gate,
							int n_heads, int head_dim, int n_rows);
status_code cpu_attn_output_gate(backend *self, buffer *out, const buffer *gate, int n, int n_rows);
status_code cpu_partial_rope_qk(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
								int head_dim, int rope_dim, int pos_start,
								const float *rope_cos_base, const float *rope_sin_base, int n_rows);
status_code cpu_ple_combine(backend *self, buffer *ple, const buffer *proj, int n,
							float combine_scale);
status_code cpu_matmul_ffn_down(backend *self, const buffer *w, uint32_t w_type, const buffer *gate,
								const buffer *up, buffer *y, int n, int k, int activation);
status_code cpu_matmul_ffn_down_batch(backend *self, const buffer *w, uint32_t w_type,
									  const buffer *gate, const buffer *up, buffer *y, int n, int k,
									  int activation, int m);
status_code cpu_matmul_ffn_down_fused_batch(backend *self, const buffer *w, uint32_t w_type,
											const buffer *gate_up, buffer *y, int n, int k,
											int activation, int m);
void		cpu_kv_free(backend *self, buffer *k, buffer *v);
void		cpu_ffn_down_act_chunk(int begin, int end, int tid, void *ctx);

void cpu_softcap_chunk(int begin, int end, int tid, void *ctx);
void cpu_split_qgate_chunk(int begin, int end, int tid, void *ctx);
void cpu_attn_output_gate_chunk(int begin, int end, int tid, void *ctx);
void cpu_partial_rope_qk_chunk(int begin, int end, int tid, void *ctx);
void cpu_rope_one(float *v, int n_heads, int head_dim, const float *rope_cos, const float *rope_sin,
				  int neox);
void cpu_rope_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_rope_qk_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_rope_ext_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_attn_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_add_inplace_chunk(int begin, int end, int tid, void *ctx);
void cpu_add_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_rmsnorm_add_batch_chunk(int begin, int end, int tid, void *ctx);
void cpu_ffn_act_batch_chunk(int begin, int end, int tid, void *ctx);
typedef struct {
	float		*state;
	const float *q, *k, *v, *g, *beta;
	float		*out;
	int			 head_dim;
} kda_job;

typedef struct {
	const mla_absorbed_host_desc *d;
	const float					 *q;
	float						 *q_abs, *out, *scratch;
	int							  width;
} mla_job;
void		cpu_hc_sinkhorn(float comb[HC_SUPPORTED * HC_SUPPORTED], int iters, float eps);
void		cpu_attention_mla_head(int begin, int end, int tid, void *ctx);
void		cpu_mla_krot_one(const cpu_mla_krot_job *j, int t);
void		cpu_mla_krot_chunk(int begin, int end, int tid, void *ctx);
status_code cpu_matmul_vec(backend *self, const backend_weight *w, const float *x, float *y, int n,
						   int k);
status_code cpu_attention_impl(backend *self, const buffer *q, const buffer *k_cache,
							   const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							   int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							   int sliding_window, int n_kv_heads_active);
status_code cpu_attention_batch_impl(backend *self, const buffer *q, const buffer *k_cache,
									 const buffer *v_cache, buffer *out, int layer, int pos_start,
									 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									 int flash_attn, float scale, int sliding_window,
									 int n_kv_heads_active, int m);
status_code cpu_rope_cs_cached(cpu_priv *p, int head_dim, int pos, float theta,
							   const float *freq_factors, float **cs_out);
void cpu_attention_flash_f16_llama(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
								   const float *qh, float *out_h, int head_dim, int n_pos,
								   float scale);

void cpu_attention_inner_f32_fallback(const float *k_slice, const float *v_slice, int kv_stride,
									  const int *key_pos, const float *qh, float *out_h,
									  int head_dim, int n_pos, float scale, int flash_attn,
									  float *scores);

cpu_attn_batch_job cpu_full_attn_job(backend *self, const buffer *q, const buffer *k,
									 const buffer *v, buffer *out, int n_heads, int n_kv_heads,
									 int head_dim, int n_rows, int flash_attn, float scale);
status_code cpu_attention_selected_batch(backend *self, const buffer *q, const buffer *k,
										 const buffer *v, const int *key_pos, buffer *out,
										 int n_heads, int n_kv_heads, int head_dim, int n_keys,
										 int n_q, int flash_attn, float scale);
status_code cpu_attention_full_batch(backend *self, const buffer *q, const buffer *k,
									 const buffer *v, buffer *out, int n_heads, int n_kv_heads,
									 int head_dim, int n_rows, int flash_attn, float scale);

#endif
