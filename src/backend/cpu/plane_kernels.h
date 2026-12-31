#ifndef CPU_PLANE_KERNELS_H
#define CPU_PLANE_KERNELS_H

#include "backend/cpu/common.h"
#include "loader/gguf.h"

#define PLANE_ROWS 8
#define PLANE_MAX_ELEMS 256
#define PLANE_MAX_GROUPS 32

typedef uint8_t plane_u8x16 __attribute__((vector_size(16)));
typedef int8_t	plane_i8x16 __attribute__((vector_size(16)));
typedef int8_t	plane_i8x8 __attribute__((vector_size(8)));

typedef struct {
	int8_t q[PLANE_MAX_ELEMS] __attribute__((aligned(32)));
	float  scale[PLANE_MAX_GROUPS];
	float  offset[PLANE_MAX_GROUPS];
} plane_block;

typedef void (*plane_decode_fn)(const uint8_t *group, int r, plane_block *out);

#define PLANE_FIELD(group, preceding, r, bytes)                                                    \
	((group) + (PLANE_ROWS * (preceding)) + ((size_t)(r) * (bytes)))

static inline float plane_f16(const uint8_t *src) {
	uint16_t h;
	memcpy(&h, src, sizeof(h));
	return f16_to_f32(h);
}

static inline void plane_fill_scales(plane_block *out, int n_groups, float scale) {
	for (int i = 0; i < n_groups; i++)
		out->scale[i] = scale;
}

static inline uint64_t plane_bits_to_bytes(uint8_t bits) {
	uint64_t selected = ((uint64_t)bits * 0x0101010101010101ULL) & 0x8040201008040201ULL;
	return ((selected + 0x7F7F7F7F7F7F7F7FULL) >> 7) & 0x0101010101010101ULL;
}

static inline void plane_store_2bit_minus_one(const uint8_t *src, int shift, int8_t *dst) {
	plane_u8x16 v;
	memcpy(&v, src, sizeof(v));
	plane_i8x16 q = (plane_i8x16)((v >> shift) & 3) - 1;
	memcpy(dst, &q, sizeof(q));
}

static inline void plane_decode_q1_0(const uint8_t *group, int r, plane_block *out) {
	const uint8_t *qs = PLANE_FIELD(group, 2, r, 16);
	for (int j = 0; j < 16; j++) {
		uint64_t ones = plane_bits_to_bytes(qs[j]);
		uint64_t q	  = ones | ((ones ^ 0x0101010101010101ULL) * 0xFF);
		memcpy(out->q + (8 * j), &q, sizeof(q));
	}
	plane_fill_scales(out, 4, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_decode_q2_0(const uint8_t *group, int r, plane_block *out) {
	const uint8_t *qs = PLANE_FIELD(group, 2, r, 16);
	for (int j = 0; j < 16; j++) {
		uint32_t x = qs[j];
		uint32_t q = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
		memcpy(out->q + (4 * j), &q, sizeof(q));
	}
	for (int i = 0; i < 64; i++)
		out->q[i] = (int8_t)(out->q[i] - 1);
	plane_fill_scales(out, 2, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_decode_q2_k(const uint8_t *group, int r, plane_block *out) {
	float		   d	  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	float		   dmin	  = plane_f16(PLANE_FIELD(group, 2, r, 2));
	const uint8_t *scales = PLANE_FIELD(group, 4, r, 16);
	const uint8_t *qs	  = PLANE_FIELD(group, 20, r, 64);
	for (int g = 0; g < 16; g++) {
		plane_u8x16 v;
		memcpy(&v, qs + (32 * (g / 8)) + (16 * (g % 2)), sizeof(v));
		v = (v >> (2 * ((g % 8) / 2))) & 3;
		memcpy(out->q + (16 * g), &v, sizeof(v));
		out->scale[g]  = d * (float)(scales[g] & 0xF);
		out->offset[g] = dmin * (float)(scales[g] >> 4);
	}
}

static inline void plane_decode_tq2_0(const uint8_t *group, int r, plane_block *out) {
	const uint8_t *qs  = PLANE_FIELD(group, 2, r, 64);
	int8_t		  *dst = out->q;
	for (int chunk = 0; chunk < 64; chunk += 32)
		for (int shift = 0; shift < 8; shift += 2, dst += 32) {
			plane_store_2bit_minus_one(qs + chunk, shift, dst);
			plane_store_2bit_minus_one(qs + chunk + 16, shift, dst + 16);
		}
	plane_fill_scales(out, 8, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_store_trits(const uint8_t *src, uint8_t power, int8_t *dst) {
	plane_u8x16 v;
	memcpy(&v, src, sizeof(v));
	v *= power;
	plane_i8x16 q = -1 - (plane_i8x16)(v > 85) - (plane_i8x16)(v > 170);
	memcpy(dst, &q, sizeof(q));
}

static inline void plane_decode_tq1_0(const uint8_t *group, int r, plane_block *out) {
	static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
	const uint8_t		*qs		 = PLANE_FIELD(group, 6, r, 48);
	int8_t				*dst	 = out->q;
	for (int n = 0; n < 5; n++, dst += 32) {
		plane_store_trits(qs, pow3[n], dst);
		plane_store_trits(qs + 16, pow3[n], dst + 16);
	}
	for (int n = 0; n < 5; n++, dst += 16)
		plane_store_trits(qs + 32, pow3[n], dst);
	uint8_t qh[16] = {0};
	for (int n = 0; n < 4; n++)
		for (int h = 0; h < 4; h++)
			qh[(4 * n) + h] = (uint8_t)(PLANE_FIELD(group, 2, r, 4)[h] * pow3[n]);
	plane_store_trits(qh, 1, dst);
	plane_fill_scales(out, 8, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_decode_iq2_xs(const uint8_t *group, int r, plane_block *out) {
	float		   d	  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t *low	  = PLANE_FIELD(group, 2, r, 32);
	const uint8_t *high	  = PLANE_FIELD(group, 34, r, 32);
	const uint8_t *scales = PLANE_FIELD(group, 66, r, 8);
	for (int g = 0; g < 32; g++) {
		uint64_t grid	= ggml_iq2xs_grid[low[g] | ((high[g] & 1) << 8)];
		uint64_t negate = plane_bits_to_bytes(ggml_ksigns_iq2xs[high[g] >> 1]);
		uint64_t q		= (grid ^ (negate * 0xFF)) + negate;
		memcpy(out->q + (8 * g), &q, sizeof(q));
		int nibble	  = (scales[g / 4] >> (4 * ((g / 2) % 2))) & 0xF;
		out->scale[g] = d * (0.5f + (float)nibble) * 0.25f;
	}
}

static inline void plane_store_iq1(int index, int negative_delta, int8_t *dst) {
	plane_i8x8 q;
	memcpy(&q, &ggml_iq1s_grid[index], sizeof(q));
	q = (q * 8) + (int8_t)(negative_delta ? -1 : 1);
	memcpy(dst, &q, sizeof(q));
}

static inline void plane_decode_iq1_s(const uint8_t *group, int r, plane_block *out) {
	float		   d  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t *qh = PLANE_FIELD(group, 2, r, 16);
	const uint8_t *qs = PLANE_FIELD(group, 18, r, 32);
	for (int g = 0; g < 32; g++) {
		uint16_t high;
		memcpy(&high, qh + (2 * (g / 4)), sizeof(high));
		plane_store_iq1(qs[g] | (((high >> (3 * (g % 4))) & 7) << 8), high & 0x8000,
						out->q + (8 * g));
		out->scale[g] = d * 0.125f * (float)((2 * ((high >> 12) & 7)) + 1);
	}
}

static inline void plane_decode_iq1_m(const uint8_t *group, int r, plane_block *out) {
	float		   d		  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t *qh		  = PLANE_FIELD(group, 8, r, 16);
	const uint8_t *qs		  = PLANE_FIELD(group, 24, r, 32);
	uint64_t	   sub_scales = 0;
	memcpy(&sub_scales, PLANE_FIELD(group, 2, r, 6), 6);
	for (int g = 0; g < 32; g++) {
		int high = qh[(2 * (g / 4)) + ((g % 4) / 2)] >> (4 * (g % 2));
		int n	 = (2 * (g / 4)) + ((g % 4) / 2);
		plane_store_iq1(qs[g] | ((high & 7) << 8), high & 8, out->q + (8 * g));
		out->scale[g] = d * 0.125f * (float)((2 * ((sub_scales >> (3 * n)) & 7)) + 1);
	}
}

static inline __attribute__((always_inline)) void
plane_matmul_q8_k(const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,
				  float *restrict y, int y_row_stride, int n, int k, int m, int sub,
				  size_t block_bytes, int has_offset, plane_decode_fn decode) {
	int			blocks = k / 256;
	plane_block block;
	for (int row = 0; row < n; row++) {
		const uint8_t *groups =
			(const uint8_t *)w + ((size_t)(row / PLANE_ROWS) * blocks * PLANE_ROWS * block_bytes);
		for (int t = 0; t < m; t++)
			y[((size_t)t * y_row_stride) + row] = 0.0f;
		for (int bi = 0; bi < blocks; bi++) {
			decode(groups + ((size_t)bi * PLANE_ROWS * block_bytes), row % PLANE_ROWS, &block);
			for (int t = 0; t < m; t++) {
				const q8_k_block *x	  = xq + ((size_t)t * xq_row_stride_blocks) + bi;
				float			  sum = 0.0f;
				for (int i = 0; i < 256 / sub; i++) {
					sum += block.scale[i] *
						   (float)plane_dot_i8(block.q + (i * sub), x->qs + (i * sub), sub);
					if (has_offset)
						sum -= block.offset[i] * (float)x->bsums[i];
				}
				y[((size_t)t * y_row_stride) + row] += sum * x->d;
			}
		}
	}
}

static inline __attribute__((always_inline)) void
plane_matmul_q8_0(const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,
				  float *restrict y, int y_row_stride, int n, int k, int m, int elems,
				  size_t block_bytes, plane_decode_fn decode) {
	int			blocks = k / elems;
	plane_block block;
	for (int row = 0; row < n; row++) {
		const uint8_t *groups =
			(const uint8_t *)w + ((size_t)(row / PLANE_ROWS) * blocks * PLANE_ROWS * block_bytes);
		for (int t = 0; t < m; t++)
			y[((size_t)t * y_row_stride) + row] = 0.0f;
		for (int bi = 0; bi < blocks; bi++) {
			decode(groups + ((size_t)bi * PLANE_ROWS * block_bytes), row % PLANE_ROWS, &block);
			for (int t = 0; t < m; t++) {
				const q8_0_block *x =
					xq + ((size_t)t * xq_row_stride_blocks) + ((size_t)bi * (elems / 32));
				float sum = 0.0f;
				for (int i = 0; i < elems / 32; i++)
					sum += block.scale[i] * f16_to_f32(x[i].d) *
						   (float)plane_dot_i8(block.q + (i * 32), x[i].qs, 32);
				y[((size_t)t * y_row_stride) + row] += sum;
			}
		}
	}
}

#define PLANE_KERNEL_Q8_K(type, sub, has_offset)                                                   \
	void matmul_##type##_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,     \
												 size_t xq_row_stride_blocks, float *restrict y,   \
												 int y_row_stride, int n, int k, int m) {          \
		plane_matmul_q8_k(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, sub,              \
						  sizeof(type##_block), has_offset, plane_decode_##type);                  \
	}

#define PLANE_KERNEL_Q8_0(type, elems)                                                              \
	void matmul_##type##_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,        \
											   size_t	   xq_row_stride_blocks, float *restrict y, \
											   int y_row_stride, int n, int k, int m) {             \
		plane_matmul_q8_0(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, elems,             \
						  sizeof(type##_block), plane_decode_##type);                               \
	}

PLANE_KERNEL_Q8_K(q2_k, 16, 1)
PLANE_KERNEL_Q8_K(iq2_xs, 8, 0)
PLANE_KERNEL_Q8_K(iq1_s, 8, 0)
PLANE_KERNEL_Q8_K(iq1_m, 8, 0)
PLANE_KERNEL_Q8_K(tq1_0, 32, 0)
PLANE_KERNEL_Q8_K(tq2_0, 32, 0)
PLANE_KERNEL_Q8_0(q1_0, 128)
PLANE_KERNEL_Q8_0(q2_0, 64)

#endif
