#ifndef QUANTS_H
#define QUANTS_H

#include "../../common.h"
#include "backend/cpu/scalar/numeric.h"
#include "loader/gguf.h"
#include <math.h>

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
	void  *q8_buf;
	size_t q8_buf_elems;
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
		xq_t *xq = qs->q8_buf;                                                                     \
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

static inline float silu(float x) {
	return num_silu(x);
}

static inline float gelu_tanh(float x) {
	return num_gelu_tanh(x);
}

static inline float sigmoidf(float x) {
	return num_sigmoidf(x);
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

#endif
