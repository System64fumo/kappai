#include "backend/cpu/scalar/quants.h"


#define MATMUL_K_BLOCK 64

static inline float scalar_q4_0_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q4_0_block *blk	= wb;
	const q8_0_block *xblk	= xb;
	const uint8_t	 *qs	= blk->qs;
	const int8_t	 *xq8	= xblk->qs;
	int				  sumi0 = 0;
	int				  sumi1 = 0;
	for (int j = 0; j < 16; j++) {
		sumi0 += ((int)(qs[j] & 0xF) - 8) * (int)xq8[j];
		sumi1 += ((int)(qs[j] >> 4) - 8) * (int)xq8[j + 16];
	}
	return fmaf(f16_to_f32(blk->d) * f16_to_f32(xblk->d), (float)(sumi0 + sumi1), acc);
}

static inline float scalar_q8_0_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q8_0_block *blk  = wb;
	const q8_0_block *xblk = xb;
	const int8_t	 *qs   = blk->qs;
	const int8_t	 *xq8  = xblk->qs;
	int				  sumi = 0;
	for (int j = 0; j < 32; j++)
		sumi += (int)qs[j] * (int)xq8[j];
	return fmaf(f16_to_f32(blk->d) * f16_to_f32(xblk->d), (float)sumi, acc);
}

static inline float scalar_iq4_nl_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const iq4_nl_block *blk	  = wb;
	const q8_0_block   *xblk  = xb;
	const uint8_t	   *qs	  = blk->qs;
	const int8_t	   *xq8	  = xblk->qs;
	int					sumi0 = 0;
	int					sumi1 = 0;
	for (int j = 0; j < 16; j++) {
		sumi0 += (int)xq8[j] * (int)kvalues_iq4nl[qs[j] & 0xF];
		sumi1 += (int)xq8[j + 16] * (int)kvalues_iq4nl[qs[j] >> 4];
	}
	float d	 = f16_to_f32(blk->d) * f16_to_f32(xblk->d);
	float pr = d * (float)(sumi0 + sumi1);
	return acc + pr;
}

static inline float scalar_q4_1_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q4_1_block *blk	= wb;
	const q8_1_block *xblk	= xb;
	const uint8_t	 *qs	= blk->qs;
	const int8_t	 *xq8	= xblk->qs;
	int				  sumi0 = 0;
	int				  sumi1 = 0;
	for (int j = 0; j < 16; j++) {
		sumi0 += (int)(qs[j] & 0xF) * (int)xq8[j];
		sumi1 += (int)(qs[j] >> 4) * (int)xq8[j + 16];
	}
	return fmaf(f16_to_f32(blk->d) * f16_to_f32(xblk->d), (float)(sumi0 + sumi1),
				fmaf(f16_to_f32(blk->m), f16_to_f32(xblk->s), acc));
}

static inline float scalar_q5_0_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q5_0_block *blk  = wb;
	const q8_0_block *xblk = xb;
	const uint8_t	 *qs   = blk->qs;
	const int8_t	 *xq8  = xblk->qs;
	uint32_t		  qh;
	memcpy(&qh, blk->qh, 4);
	int sumi0 = 0;
	int sumi1 = 0;
	for (int j = 0; j < 16; j++) {
		int lo = (int)(qs[j] & 0xF) | (int)((qh >> j) & 1) << 4;
		int hi = (int)(qs[j] >> 4) | (int)((qh >> (j + 16)) & 1) << 4;
		sumi0 += (lo - 16) * (int)xq8[j];
		sumi1 += (hi - 16) * (int)xq8[j + 16];
	}
	return fmaf(f16_to_f32(blk->d) * f16_to_f32(xblk->d), (float)(sumi0 + sumi1), acc);
}

static inline float scalar_q5_1_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q5_1_block *blk  = wb;
	const q8_1_block *xblk = xb;
	const uint8_t	 *qs   = blk->qs;
	const int8_t	 *xq8  = xblk->qs;
	uint32_t		  qh;
	memcpy(&qh, blk->qh, 4);
	int sumi0 = 0;
	int sumi1 = 0;
	for (int j = 0; j < 16; j++) {
		int lo = (int)(qs[j] & 0xF) | (int)((qh >> j) & 1) << 4;
		int hi = (int)(qs[j] >> 4) | (int)((qh >> (j + 16)) & 1) << 4;
		sumi0 += lo * (int)xq8[j];
		sumi1 += hi * (int)xq8[j + 16];
	}
	return fmaf(f16_to_f32(blk->d) * f16_to_f32(xblk->d), (float)(sumi0 + sumi1),
				fmaf(f16_to_f32(blk->m), f16_to_f32(xblk->s), acc));
}

static inline float scalar_q6_k_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	const q6_k_block *blk  = wb;
	const q8_k_block *xblk = xb;
	const uint8_t	 *ql   = blk->ql;
	const uint8_t	 *qh   = blk->qh;
	int8_t			 *a	   = scratch;
	for (int n_iter = 0; n_iter < 2; n_iter++) {
		for (int l = 0; l < 32; l++) {
			a[l]	  = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
			a[l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
			a[l + 64] = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
			a[l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
		}
		a += 128;
		ql += 64;
		qh += 32;
	}
	a				   = scratch;
	const int8_t *q8   = xblk->qs;
	const int8_t *sc   = blk->scales;
	int32_t		  acc0 = 0;
	int32_t		  acc1 = 0;
	for (int j = 0; j < 16; j++) {
		int		s  = (int)sc[j];
		int32_t l0 = 0;
		int32_t l1 = 0;
		for (int l = 0; l < 8; l++) {
			l0 += (int)q8[l] * (int)a[l];
			l1 += (int)q8[l + 8] * (int)a[l + 8];
		}
		acc0 += s * l0;
		acc1 += s * l1;
		q8 += 16;
		a += 16;
	}
	return fmaf(f16_to_f32(blk->d) * xblk->d, (float)(acc0 + acc1), acc);
}

static inline float scalar_q4_k_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q4_k_block *blk	 = wb;
	const q8_k_block *xblk	 = xb;
	const float		  d		 = xblk->d * f16_to_f32(blk->d);
	const float		  dmin	 = xblk->d * f16_to_f32(blk->dmin);
	const uint8_t	 *qbytes = blk->qs;
	const uint8_t	 *sc	 = blk->scales;
	const int8_t	 *xq8	 = xblk->qs;
	const int16_t	 *bs	 = xblk->bsums;
	int32_t			  summ	 = 0;
	int				  is	 = 0;
	int				  ib	 = 0;
	uint8_t			  scu8;
	uint8_t			  mu8;
	for (int g = 0; g < 4; g++) {
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		int s0 = scu8;
		int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		int			   s1	= scu8;
		int			   m1	= mu8;
		const uint8_t *qg	= qbytes + (ptrdiff_t)(g * 32);
		const int8_t  *xq0	= xq8 + (ptrdiff_t)(g * 64);
		const int8_t  *xq1	= xq8 + (ptrdiff_t)(g * 64) + 32;
		int32_t		   dot0 = 0;
		int32_t		   dot1 = 0;
		for (int l = 0; l < 32; l++) {
			uint8_t byte = qg[l];
			dot0 += (int32_t)(byte & 0xF) * (int32_t)xq0[l];
			dot1 += (int32_t)(byte >> 4) * (int32_t)xq1[l];
		}
		acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
		summ += m0 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		summ += m1 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		is += 2;
	}
	float prod = (float)summ * dmin;
	return acc - prod;
}

static inline float scalar_q5_k_dot(const void *wb, const void *xb, int8_t *scratch, float acc) {
	(void)scratch;
	const q5_k_block *blk	 = wb;
	const q8_k_block *xblk	 = xb;
	const float		  d		 = xblk->d * f16_to_f32(blk->d);
	const float		  dmin	 = xblk->d * f16_to_f32(blk->dmin);
	const uint8_t	 *qbytes = blk->qs;
	const uint8_t	 *qh	 = blk->qh;
	const uint8_t	 *sc	 = blk->scales;
	const int8_t	 *xq8	 = xblk->qs;
	const int16_t	 *bs	 = xblk->bsums;
	int32_t			  summ	 = 0;
	int				  is	 = 0;
	int				  ib	 = 0;
	uint8_t			  scu8;
	uint8_t			  mu8;
	uint8_t			  u1 = 1;
	uint8_t			  u2 = 2;
	for (int g = 0; g < 4; g++) {
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		int s0 = scu8;
		int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		int			   s1	= scu8;
		int			   m1	= mu8;
		const uint8_t *qsg	= qbytes + (ptrdiff_t)(g * 32);
		const int8_t  *xq0	= xq8 + (ptrdiff_t)(g * 64);
		const int8_t  *xq1	= xq8 + (ptrdiff_t)(g * 64) + 32;
		int32_t		   dot0 = 0;
		int32_t		   dot1 = 0;
		for (int l = 0; l < 32; l++) {
			uint8_t byte = qsg[l];
			int		hi0	 = (qh[l] & u1) ? 16 : 0;
			int		hi1	 = (qh[l] & u2) ? 16 : 0;
			dot0 += (int32_t)((byte & 0xF) + hi0) * (int32_t)xq0[l];
			dot1 += (int32_t)((byte >> 4) + hi1) * (int32_t)xq1[l];
		}
		acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
		summ += m0 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		summ += m1 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		is += 2;
		u1 <<= 2;
		u2 <<= 2;
	}
	float prod = (float)summ * dmin;
	return acc - prod;
}

static inline void iq3s_unpack_i8_generic(const iq3s_block *b, int8_t *a) {
	const uint8_t *qs	 = b->qs;
	const uint8_t *qh	 = b->qh;
	const uint8_t *signs = b->signs;
	int8_t		  *ap	 = a;

	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		for (int l = 0; l < 4; l++) {
			const uint8_t *grid1 =
				(const uint8_t
					 *)(&ggml_iq3s_grid[qs[(ptrdiff_t)(2 * l)] | ((qh[0] << (8 - (2 * l))) & 256)]);
			const uint8_t *grid2 =
				(const uint8_t
					 *)(&ggml_iq3s_grid[qs[(2 * l) + 1] | ((qh[0] << (7 - (2 * l))) & 256)]);
			uint8_t sign_byte = signs[l];
			for (int j = 0; j < 4; j++) {
				ap[j]	  = (sign_byte & kmask_iq2xs[j]) ? -(int8_t)grid1[j] : (int8_t)grid1[j];
				ap[j + 4] = (sign_byte & kmask_iq2xs[j + 4]) ? -(int8_t)grid2[j] : (int8_t)grid2[j];
			}
			ap += 8;
		}
		qs += 8;
		signs += 4;

		for (int l = 0; l < 4; l++) {
			const uint8_t *grid1 =
				(const uint8_t
					 *)(&ggml_iq3s_grid[qs[(ptrdiff_t)(2 * l)] | ((qh[1] << (8 - (2 * l))) & 256)]);
			const uint8_t *grid2 =
				(const uint8_t
					 *)(&ggml_iq3s_grid[qs[(2 * l) + 1] | ((qh[1] << (7 - (2 * l))) & 256)]);
			uint8_t sign_byte = signs[l];
			for (int j = 0; j < 4; j++) {
				ap[j]	  = (sign_byte & kmask_iq2xs[j]) ? -(int8_t)grid1[j] : (int8_t)grid1[j];
				ap[j + 4] = (sign_byte & kmask_iq2xs[j + 4]) ? -(int8_t)grid2[j] : (int8_t)grid2[j];
			}
			ap += 8;
		}
		qh += 2;
		qs += 8;
		signs += 4;
	}
}

typedef int32_t (*iq_block_tot_fn)(const void *b, const int8_t *q8);

static int32_t iq_dot8_signed(uint64_t grid, uint8_t signs, const int8_t *q8) {
	int32_t sum = 0;
	for (int j = 0; j < 8; j++) {
		int v = (int)((grid >> (8 * j)) & 0xff);
		sum += ((signs >> j) & 1 ? -v : v) * (int)q8[j];
	}
	return sum;
}

static int32_t iq2_xxs_block_tot(const void *b_, const int8_t *q8) {
	const iq2_xxs_block *b	 = b_;
	const uint8_t		*qs	 = (const uint8_t *)b->qs;
	int32_t				 tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint32_t aux[2];
		memcpy(aux, qs + (8 * ib), 8);
		const uint8_t *a   = (const uint8_t *)aux;
		uint32_t	   s   = aux[1];
		int32_t		   sum = 0;
		for (int l = 0; l < 4; l++)
			sum += iq_dot8_signed(ggml_iq2xxs_grid[a[l]], ggml_ksigns_iq2xs[(s >> (7 * l)) & 127],
								  q8 + (ib * 32) + (l * 8));
		tot += (1 + 2 * (int)(s >> 28)) * sum;
	}
	return tot;
}

static int32_t iq3_xxs_block_tot(const void *b_, const int8_t *q8) {
	const iq3_xxs_block *b	 = b_;
	const uint8_t		*qs	 = b->qs;
	const uint8_t		*ss	 = b->qs + 64;
	int32_t				 tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint32_t saux;
		memcpy(&saux, ss + (4 * ib), 4);
		const uint8_t *q   = qs + (8 * ib);
		int32_t		   sum = 0;
		for (int l = 0; l < 4; l++) {
			uint64_t grid = (uint64_t)ggml_iq3xxs_grid[q[2 * l]] |
							((uint64_t)ggml_iq3xxs_grid[q[(2 * l) + 1]] << 32);
			sum += iq_dot8_signed(grid, ggml_ksigns_iq2xs[(saux >> (7 * l)) & 127],
								  q8 + (ib * 32) + (l * 8));
		}
		tot += (1 + 2 * (int)(saux >> 28)) * sum;
	}
	return tot;
}

static int32_t iq2_s_block_tot(const void *b_, const int8_t *q8) {
	const iq2_s_block *b	 = b_;
	const uint8_t	  *qs	 = b->qs;
	const uint8_t	  *signs = b->qs + 32;
	int32_t			   tot	 = 0;
	for (int ib = 0; ib < 8; ib++) {
		uint8_t sb	 = b->scales[ib];
		int32_t sum0 = 0;
		int32_t sum1 = 0;
		for (int l = 0; l < 4; l++) {
			uint64_t grid = ggml_iq2s_grid[qs[l] | ((b->qh[ib] << (8 - (2 * l))) & 0x300)];
			int32_t	 part = iq_dot8_signed(grid, signs[l], q8 + (ib * 32) + (l * 8));
			if (l < 2)
				sum0 += part;
			else
				sum1 += part;
		}
		tot += ((1 + (2 * (sb & 0xf))) * sum0) + ((1 + (2 * (sb >> 4))) * sum1);
		qs += 4;
		signs += 4;
	}
	return tot;
}

static int32_t iq4_xs_block_tot(const void *b_, const int8_t *q8) {
	const iq4_xs_block *b	= b_;
	const uint8_t	   *qs	= b->qs;
	int32_t				tot = 0;
	for (int ib = 0; ib < 8; ib++) {
		int		sl	= (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
		int		sh	= (b->scales_h >> (2 * ib)) & 3;
		int		dl	= (sl | (sh << 4)) - 32;
		int32_t sum = 0;
		for (int j = 0; j < 16; j++) {
			sum += (int)q8[(ib * 32) + j] * (int)kvalues_iq4nl[qs[(ib * 16) + j] & 0xF];
			sum += (int)q8[(ib * 32) + j + 16] * (int)kvalues_iq4nl[qs[(ib * 16) + j] >> 4];
		}
		tot += dl * sum;
	}
	return tot;
}

static void iq_qonly_scalar(const void *w, size_t block_size, iq_block_tot_fn tot_fn, float factor,
							const q8_k_block *xq, size_t xs, float *y, int ys, int n, int k,
							int m) {
	int			   bpr		  = k / 256;
	size_t		   row_stride = (size_t)bpr * block_size;
	const uint8_t *wb		  = w;
	for (int t = 0; t < m; t++) {
		const q8_k_block *xb = xq + ((size_t)t * xs);
		for (int i = 0; i < n; i++) {
			const uint8_t *row	= wb + ((size_t)i * row_stride);
			float		   sumf = 0.0f;
			for (int bi = 0; bi < bpr; bi++) {
				const void *b	= row + ((size_t)bi * block_size);
				int32_t		tot = tot_fn(b, xb[bi].qs);
				sumf = fmaf(factor * f16_to_f32(*(const uint16_t *)b) * xb[bi].d, (float)tot, sumf);
			}
			y[((size_t)t * ys) + i] = sumf;
		}
	}
}

#define MK_SCALAR_ROW_DRIVER(fn, wblk_t, xqblk_t, elems, dot_fn)                                   \
	static void fn(const void *w, const xqblk_t *restrict xq, float *restrict y, int n, int k) {   \
		const int	   bpr		  = k / (elems);                                                   \
		const size_t   row_stride = (size_t)bpr * sizeof(wblk_t);                                  \
		const uint8_t *wb		  = w;                                                             \
		int8_t		   scratch[256];                                                               \
		int			   i = 0;                                                                      \
		for (; i + MATMUL_MR <= n; i += MATMUL_MR) {                                               \
			float sumf[MATMUL_MR];                                                                 \
			for (int r = 0; r < MATMUL_MR; r++)                                                    \
				sumf[r] = 0.0f;                                                                    \
			for (int kb0 = 0; kb0 < bpr; kb0 += MATMUL_K_BLOCK) {                                  \
				const int kb_end = kb0 + MATMUL_K_BLOCK < bpr ? kb0 + MATMUL_K_BLOCK : bpr;        \
				for (int bi = kb0; bi < kb_end; bi++) {                                            \
					for (int r = 0; r < MATMUL_MR; r++) {                                          \
						const void *row =                                                          \
							wb + ((size_t)(i + r) * row_stride) + ((size_t)bi * sizeof(wblk_t));   \
						sumf[r] = dot_fn(row, &xq[bi], scratch, sumf[r]);                          \
					}                                                                              \
				}                                                                                  \
			}                                                                                      \
			for (int r = 0; r < MATMUL_MR; r++)                                                    \
				y[i + r] = sumf[r];                                                                \
		}                                                                                          \
		for (; i < n; i++) {                                                                       \
			float sumf = 0.0f;                                                                     \
			for (int bi = 0; bi < bpr; bi++) {                                                     \
				const void *row = wb + ((size_t)i * row_stride) + ((size_t)bi * sizeof(wblk_t));   \
				sumf			= dot_fn(row, &xq[bi], scratch, sumf);                             \
			}                                                                                      \
			y[i] = sumf;                                                                           \
		}                                                                                          \
	}


#include "threadpool.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void dequant_q4_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q4_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int j = 0; j < 16; j++) {
			uint8_t byte			= b[bi].qs[j];
			dst[(bi * 32) + j]		= (float)((int8_t)(byte & 0xF) - 8) * d;
			dst[(bi * 32) + j + 16] = (float)((int8_t)(byte >> 4) - 8) * d;
		}
	}
}

void dequant_q4_1_row(const void *blocks, size_t n_blocks, float *dst) {
	const q4_1_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		float m = f16_to_f32(b[bi].m);
		for (int j = 0; j < 16; j++) {
			uint8_t byte			= b[bi].qs[j];
			dst[(bi * 32) + j]		= ((float)(byte & 0xF) * d) + m;
			dst[(bi * 32) + j + 16] = ((float)(byte >> 4) * d) + m;
		}
	}
}

void dequant_q5_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q5_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float	 d = f16_to_f32(b[bi].d);
		uint32_t qh;
		memcpy(&qh, b[bi].qh, 4);
		for (int j = 0; j < 16; j++) {
			uint8_t byte			= b[bi].qs[j];
			int		lo				= (byte & 0xF) | ((int)((qh >> j) & 1) << 4);
			int		hi				= (byte >> 4) | ((int)((qh >> (j + 16)) & 1) << 4);
			dst[(bi * 32) + j]		= (float)(lo - 16) * d;
			dst[(bi * 32) + j + 16] = (float)(hi - 16) * d;
		}
	}
}

void dequant_q5_1_row(const void *blocks, size_t n_blocks, float *dst) {
	const q5_1_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float	 d = f16_to_f32(b[bi].d);
		float	 m = f16_to_f32(b[bi].m);
		uint32_t qh;
		memcpy(&qh, b[bi].qh, 4);
		for (int j = 0; j < 16; j++) {
			uint8_t byte			= b[bi].qs[j];
			int		lo				= (byte & 0xF) | ((int)((qh >> j) & 1) << 4);
			int		hi				= (byte >> 4) | ((int)((qh >> (j + 16)) & 1) << 4);
			dst[(bi * 32) + j]		= ((float)lo * d) + m;
			dst[(bi * 32) + j + 16] = ((float)hi * d) + m;
		}
	}
}

static void dequant_iq3s_quad(float *y, const uint8_t *qs, const uint8_t *signs, uint8_t qh,
							  float db) {
	for (int l = 0; l < 4; l++) {
		const uint8_t *grid1 =
			(const uint8_t *)(&ggml_iq3s_grid[qs[(2 * l) + 0] | ((qh << (8 - (2 * l))) & 256)]);
		const uint8_t *grid2 =
			(const uint8_t *)(&ggml_iq3s_grid[qs[(2 * l) + 1] | ((qh << (7 - (2 * l))) & 256)]);

		const uint8_t sign_byte = signs[l];
		const float	  s0		= (sign_byte & kmask_iq2xs[0]) ? -db : db;
		const float	  s1		= (sign_byte & kmask_iq2xs[1]) ? -db : db;
		const float	  s2		= (sign_byte & kmask_iq2xs[2]) ? -db : db;
		const float	  s3		= (sign_byte & kmask_iq2xs[3]) ? -db : db;
		const float	  s4		= (sign_byte & kmask_iq2xs[4]) ? -db : db;
		const float	  s5		= (sign_byte & kmask_iq2xs[5]) ? -db : db;
		const float	  s6		= (sign_byte & kmask_iq2xs[6]) ? -db : db;
		const float	  s7		= (sign_byte & kmask_iq2xs[7]) ? -db : db;

		y[0] = s0 * grid1[0];
		y[1] = s1 * grid1[1];
		y[2] = s2 * grid1[2];
		y[3] = s3 * grid1[3];
		y[4] = s4 * grid2[0];
		y[5] = s5 * grid2[1];
		y[6] = s6 * grid2[2];
		y[7] = s7 * grid2[3];

		y += 8;
	}
}

void dequant_iq3_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq3s_block *b = blocks;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d	 = f16_to_f32(b[bi].d);
		const uint8_t *qs	 = b[bi].qs;
		const uint8_t *qh	 = b[bi].qh;
		const uint8_t *signs = b[bi].signs;
		float		  *y	 = dst + (bi * 256);

		for (int ib32 = 0; ib32 < 8; ib32 += 2) {
			const uint8_t scales_byte = b[bi].scales[ib32 / 2];
			const float	  db1		  = d * (1.0f + (2.0f * (scales_byte & 0xf)));
			const float	  db2		  = d * (1.0f + (2.0f * (scales_byte >> 4)));

			dequant_iq3s_quad(y, qs, signs, qh[0], db1);
			y += 32;
			qs += 8;
			signs += 4;

			dequant_iq3s_quad(y, qs, signs, qh[1], db2);
			y += 32;
			qh += 2;
			qs += 8;
			signs += 4;
		}
	}
}

static void matmul_iq3_s_q8_k_qonly_f32_row(const void *w, const q8_k_block *restrict xq,
											float *restrict y, int n, int k) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(iq3s_block);
	const iq3s_block *wb			 = w;
	int8_t			  a[256];

	for (int i = 0; i < n; i++) {
		const iq3s_block *bx = (const iq3s_block *)((const uint8_t *)wb + ((size_t)i * row_stride));
		float			  sumf = 0.0f;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const iq3s_block *b	 = &bx[bi];
			const q8_k_block *yb = &xq[bi];
			const float		  d	 = f16_to_f32(b->d) * yb->d;

			iq3s_unpack_i8_generic(b, a);

			const int8_t *q8	= yb->qs;
			int32_t		  total = 0;
			for (int g = 0; g < 8; g++) {
				uint8_t scale_byte = b->scales[g / 2];
				int sc = (g & 1) ? (1 + (2 * (scale_byte >> 4))) : (1 + (2 * (scale_byte & 0xf)));
				int32_t group_sum = 0;
				for (int j = 0; j < 32; j++)
					group_sum += (int32_t)a[(g * 32) + j] * (int32_t)q8[(g * 32) + j];
				total += sc * group_sum;
			}
			sumf = fmaf(d, (float)total, sumf);
		}
		y[i] = sumf;
	}
}

typedef void (*matmul_row_fn)(const void *w, const float *restrict x, float *restrict y, int n,
							  int k);

#define MATMUL_QONLY_PANEL_BYTES ((size_t)128 << 10)

typedef void (*matmul_qonly_row_fn)(const void *w, const void *xq, float *restrict y, int n, int k);

static void matmul_qonly_dispatch(const void *w, const void *xq, size_t xq_elem,
								  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								  int n, int k, int m, size_t w_row_bytes, int row_align,
								  matmul_qonly_row_fn row) {
	size_t w_row = w_row_bytes;
	if (m <= 1 || w_row == 0) {
		for (int t = 0; t < m; t++)
			row(w, (const char *)xq + ((size_t)t * xq_row_stride_blocks) * xq_elem,
				y + ((size_t)t * y_row_stride), n, k);
		return;
	}
	int nb = (int)(MATMUL_QONLY_PANEL_BYTES / w_row);
	if (nb < row_align)
		nb = row_align;
	nb -= nb % row_align;
	if (nb < row_align)
		nb = row_align;
	for (int i0 = 0; i0 < n; i0 += nb) {
		int			   nn = (n - i0) < nb ? (n - i0) : nb;
		const uint8_t *wp = (const uint8_t *)w + ((size_t)i0 * w_row);
		for (int t = 0; t < m; t++)
			row(wp, (const char *)xq + ((size_t)t * xq_row_stride_blocks) * xq_elem,
				y + ((size_t)t * y_row_stride) + i0, nn, k);
	}
}

#define MATMUL_QONLY_F32(name, xq_type, block_type, row_fn, elems)                                 \
	void matmul_##name##_qonly_f32(const void *w, const xq_type *restrict xq,                      \
								   size_t	   xq_row_stride_blocks, float *restrict y,            \
								   int y_row_stride, int n, int k, int m) {                        \
		matmul_qonly_dispatch(w, xq, sizeof(xq_type), xq_row_stride_blocks, y, y_row_stride, n, k, \
							  m, (((size_t)k / (elems)) * sizeof(block_type)), (1),                \
							  (matmul_qonly_row_fn)(row_fn));                                      \
	}

#define MATMUL_QONLY_PANEL(name, xq_type, w_row_bytes, row_align, row_fn)                          \
	void matmul_##name##_qonly_f32(const void *w, const xq_type *restrict xq,                      \
								   size_t	   xq_row_stride_blocks, float *restrict y,            \
								   int y_row_stride, int n, int k, int m) {                        \
		matmul_qonly_dispatch(w, xq, sizeof(xq_type), xq_row_stride_blocks, y, y_row_stride, n, k, \
							  m, (w_row_bytes), (row_align), (matmul_qonly_row_fn)(row_fn));       \
	}

MATMUL_QONLY_F32(iq3_s_q8_k, q8_k_block, iq3s_block, matmul_iq3_s_q8_k_qonly_f32_row, 256)

#define MATMUL_ROWS_ROW(name, xq_t, rows_fn)                                                       \
	static void matmul_##name##_qonly_f32_row(const void *w, const xq_t *restrict xq,              \
											  float *restrict y, int n, int k) {                   \
		rows_fn(w, xq, y, 0, n, k);                                                                \
	}

#define MATMUL_IQ_REPACKED_ROW(name, decode, factor, row_bytes, off_scales, off_qs, nscales)       \
	static void matmul_##name##_repacked_q8_k_qonly_f32_row(                                       \
		const void *w, const q8_k_block *restrict xq, float *restrict y, int n, int k) {           \
		iq4b_rp_rows_range(w, xq, y, 0, n, k, decode, factor, row_bytes, off_scales, off_qs,       \
						   nscales);                                                               \
	}

MATMUL_ROWS_ROW(iq3_s_repacked_q8_k, q8_k_block, matmul_iq3_s_repacked_q8_k_qonly_f32_rows_range)

void matmul_iq3_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	matmul_qonly_dispatch(w, xq, sizeof(q8_k_block), xq_row_stride_blocks, y, y_row_stride, n, k, m,
						  (((size_t)k / 256) * IQ3_S_REPACKED_BLOCK_BYTES), (IQ3_S_REPACKED_ROWS),
						  (matmul_qonly_row_fn)matmul_iq3_s_repacked_q8_k_qonly_f32_row);
}

void dequant_iq4_nl_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq4_nl_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int j = 0; j < 16; j++) {
			uint8_t byte			= b[bi].qs[j];
			dst[(bi * 32) + j]		= d * kvalues_iq4nl[byte & 0xF];
			dst[(bi * 32) + j + 16] = d * kvalues_iq4nl[byte >> 4];
		}
	}
}

static void iq4b_rp_rows_range(const void *w, const q8_k_block *restrict xq, float *restrict y,
							   int row_begin, int row_end, int k, const int8_t *cb, float factor,
							   size_t row_bytes, size_t off_scales, size_t off_qs, int nscales) {
	const int	   bpr	 = k / 256;
	const size_t   group = row_bytes * IQ4_XS_REPACKED_ROWS;
	const uint8_t *wb	 = w;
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
				int32_t		   tot	= 0;
				const int8_t  *sc	= scales + r * nscales;
				for (int ib = 0; ib < 8; ib++) {
					const uint8_t *q  = qrow + (size_t)ib * 16;
					const int8_t  *x  = xb->qs + ib * 32;
					int32_t		   s0 = 0, s1 = 0;
					for (int j = 0; j < 16; j++) {
						s0 += cb[q[j] & 0xF] * (int32_t)x[j];
						s1 += cb[q[j] >> 4] * (int32_t)x[j + 16];
					}
					if (nscales == 16)
						tot += sc[2 * ib + 0] * s0 + sc[2 * ib + 1] * s1;
					else
						tot += sc[ib] * (s0 + s1);
				}
				acc[r] = fmaf((factor * f16_to_f32(dd[r])) * dx, (float)tot, acc[r]);
			}
		}
		for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = acc[r];
		}
	}
}

MATMUL_IQ_REPACKED_ROW(iq4_xs, kvalues_iq4nl, 1.0f, IQ4_XS_REPACKED_ROW_BYTES,
					   IQ4_XS_REPACKED_OFF_SCALES, IQ4_XS_REPACKED_OFF_QS, 8)

MATMUL_QONLY_PANEL(iq4_xs_repacked_q8_k, q8_k_block,
				   (((size_t)k / 256) * IQ4_XS_REPACKED_ROW_BYTES), IQ4_XS_REPACKED_ROWS,
				   matmul_iq4_xs_repacked_q8_k_qonly_f32_row)

MATMUL_IQ_REPACKED_ROW(iq3_xxs, iq3_xxs_repacked_decode, 0.25f, IQ3_XXS_REPACKED_ROW_BYTES,
					   IQ3_XXS_REPACKED_OFF_SCALES, IQ3_XXS_REPACKED_OFF_QS, 8)

MATMUL_QONLY_PANEL(iq3_xxs_repacked_q8_k, q8_k_block,
				   (((size_t)k / 256) * IQ3_XXS_REPACKED_ROW_BYTES), IQ3_XXS_REPACKED_ROWS,
				   matmul_iq3_xxs_repacked_q8_k_qonly_f32_row)

MATMUL_IQ_REPACKED_ROW(iq2_xxs, iq2_repacked_decode, 0.125f, IQ2_XXS_REPACKED_ROW_BYTES,
					   IQ2_XXS_REPACKED_OFF_SCALES, IQ2_XXS_REPACKED_OFF_QS, 8)

MATMUL_QONLY_PANEL(iq2_xxs_repacked_q8_k, q8_k_block,
				   (((size_t)k / 256) * IQ2_XXS_REPACKED_ROW_BYTES), IQ2_XXS_REPACKED_ROWS,
				   matmul_iq2_xxs_repacked_q8_k_qonly_f32_row)

MATMUL_IQ_REPACKED_ROW(iq2_s, iq2_repacked_decode, 0.125f, IQ2_S_REPACKED_ROW_BYTES,
					   IQ2_S_REPACKED_OFF_SCALES, IQ2_S_REPACKED_OFF_QS, 16)

MATMUL_QONLY_PANEL(iq2_s_repacked_q8_k, q8_k_block, (((size_t)k / 256) * IQ2_S_REPACKED_ROW_BYTES),
				   IQ2_S_REPACKED_ROWS, matmul_iq2_s_repacked_q8_k_qonly_f32_row)

MATMUL_ROWS_ROW(iq4_nl_repacked_q8, q8_0_block, matmul_iq4_nl_repacked_q8_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(iq4_nl_repacked_q8, q8_0_block, (((size_t)k / 32) * sizeof(iq4_nl_block)),
				   IQ4_NL_REPACKED_ROWS, matmul_iq4_nl_repacked_q8_qonly_f32_row)

MATMUL_ROWS_ROW(q8_0_repacked_q8, q8_0_block, matmul_q8_0_repacked_q8_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(q8_0_repacked_q8, q8_0_block, (((size_t)k / 32) * sizeof(q8_0_block)),
				   Q8_0_REPACKED_ROWS, matmul_q8_0_repacked_q8_qonly_f32_row)

MATMUL_ROWS_ROW(q4_k_repacked_q8_k, q8_k_block, matmul_q4_k_repacked_q8_k_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(q4_k_repacked_q8_k, q8_k_block, (((size_t)k / 256) * Q4_K_REPACKED_ROW_BYTES),
				   Q4_K_REPACKED_ROWS, matmul_q4_k_repacked_q8_k_qonly_f32_row)

MATMUL_ROWS_ROW(q5_k_repacked_q8_k, q8_k_block, matmul_q5_k_repacked_q8_k_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(q5_k_repacked_q8_k, q8_k_block, (((size_t)k / 256) * Q5_K_REPACKED_ROW_BYTES),
				   Q5_K_REPACKED_ROWS, matmul_q5_k_repacked_q8_k_qonly_f32_row)

MATMUL_ROWS_ROW(q6_k_repacked_q8_k, q8_k_block, matmul_q6_k_repacked_q8_k_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(q6_k_repacked_q8_k, q8_k_block,
				   (((size_t)k / 256) * (Q6_K_REPACKED_GROUP_BYTES / Q6_K_REPACKED_ROWS)),
				   Q6_K_REPACKED_ROWS, matmul_q6_k_repacked_q8_k_qonly_f32_row)

MATMUL_ROWS_ROW(q3_k_q8_k, q8_k_block, q3_k_q8_k_rows_generic)

MATMUL_QONLY_F32(q3_k_q8_k, q8_k_block, q3_k_block, matmul_q3_k_q8_k_qonly_f32_row, 256)

MATMUL_ROWS_ROW(q3_k_repacked_q8_k, q8_k_block, q3_k_repacked_q8_k_rows_generic)

MATMUL_QONLY_PANEL(q3_k_repacked_q8_k, q8_k_block, (((size_t)k / 256) * Q3_K_REPACKED_ROW_BYTES),
				   Q3_K_REPACKED_ROWS, matmul_q3_k_repacked_q8_k_qonly_f32_row)

MATMUL_ROWS_ROW(q4_0_repacked_q8, q8_0_block, matmul_q4_0_repacked_q8_qonly_f32_rows_range)

MATMUL_QONLY_PANEL(q4_0_repacked_q8, q8_0_block, (((size_t)k / 32) * sizeof(q4_0_block)),
				   Q4_0_REPACKED_ROWS, matmul_q4_0_repacked_q8_qonly_f32_row)

typedef struct {
	size_t group_bytes;
	size_t off_d;
	size_t off_m;
	size_t off_qh;
	size_t off_qs;
	int	   rows;
	bool   has_qh;
	bool   has_min;
	bool   sub16;
	bool   xq_has_scale;
	size_t xq_block_bytes;
} scalar_repack_qx_layout;

static void scalar_repack_qx_rows_range(const void *w, const void *xq,
										const scalar_repack_qx_layout *l, float *restrict y,
										int row_begin, int row_end, int k) {
	const int	   bpr	= k / 32;
	const int	   rows = l->rows;
	const uint8_t *wb	= w;
	for (int g = row_begin - (row_begin % rows); g < row_end; g += rows) {
		const uint8_t *dgroup  = wb + (size_t)(g / rows) * (size_t)bpr * l->group_bytes;
		float		   sumf[8] = {0};
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * l->group_bytes;
			const uint16_t *dd	 = (const uint16_t *)(dblk + l->off_d);
			const uint16_t *dm	 = l->has_min ? (const uint16_t *)(dblk + l->off_m) : NULL;
			const uint8_t  *dqh	 = l->has_qh ? dblk + l->off_qh : NULL;
			const uint8_t  *dq	 = dblk + l->off_qs;
			const uint8_t  *xb	 = (const uint8_t *)xq + (size_t)bi * l->xq_block_bytes;
			const int8_t   *xq8	 = (const int8_t *)(xb + (l->xq_has_scale ? 4u : 2u));
			const float		dx	 = f16_to_f32(*(const uint16_t *)xb);
			const float		sx = l->xq_has_scale ? f16_to_f32(*(const uint16_t *)(xb + 2u)) : 0.0f;
			for (int r = 0; r < rows; r++) {
				uint32_t qh = 0;
				if (l->has_qh)
					memcpy(&qh, dqh + (size_t)r * 4u, 4u);
				const uint8_t *qs	 = dq + (size_t)r * 16u;
				int32_t		   sumi0 = 0, sumi1 = 0;
				for (int j = 0; j < 16; j++) {
					int lo = qs[j] & 0xF;
					int hi = qs[j] >> 4;
					if (l->has_qh) {
						lo |= (int)((qh >> j) & 1u) << 4;
						hi |= (int)((qh >> (j + 16)) & 1u) << 4;
					}
					if (l->sub16) {
						lo -= 16;
						hi -= 16;
					}
					sumi0 += lo * (int32_t)xq8[j];
					sumi1 += hi * (int32_t)xq8[j + 16];
				}
				float acc = sumf[r];
				if (l->has_min)
					acc = fmaf(f16_to_f32(dm[r]), sx, acc);
				sumf[r] = fmaf(f16_to_f32(dd[r]) * dx, (float)(sumi0 + sumi1), acc);
			}
		}
		for (int r = 0; r < rows; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_q4_1_repacked_q8_qonly_f32_rows_range(const void *w, const q8_1_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k) {
	static const scalar_repack_qx_layout l = {Q4_1_REPACKED_GROUP_BYTES,
											  Q4_1_REPACKED_OFF_D,
											  Q4_1_REPACKED_OFF_M,
											  0,
											  Q4_1_REPACKED_OFF_QS,
											  Q4_1_REPACKED_ROWS,
											  false,
											  true,
											  false,
											  true,
											  sizeof(q8_1_block)};
	scalar_repack_qx_rows_range(w, xq, &l, y, row_begin, row_end, k);
}

void matmul_q5_0_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k) {
	static const scalar_repack_qx_layout l = {Q5_0_REPACKED_GROUP_BYTES,
											  Q5_0_REPACKED_OFF_D,
											  0,
											  Q5_0_REPACKED_OFF_QH,
											  Q5_0_REPACKED_OFF_QS,
											  Q5_0_REPACKED_ROWS,
											  true,
											  false,
											  true,
											  false,
											  sizeof(q8_0_block)};
	scalar_repack_qx_rows_range(w, xq, &l, y, row_begin, row_end, k);
}

void matmul_q5_1_repacked_q8_qonly_f32_rows_range(const void *w, const q8_1_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k) {
	static const scalar_repack_qx_layout l = {Q5_1_REPACKED_GROUP_BYTES,
											  Q5_1_REPACKED_OFF_D,
											  Q5_1_REPACKED_OFF_M,
											  Q5_1_REPACKED_OFF_QH,
											  Q5_1_REPACKED_OFF_QS,
											  Q5_1_REPACKED_ROWS,
											  true,
											  true,
											  false,
											  true,
											  sizeof(q8_1_block)};
	scalar_repack_qx_rows_range(w, xq, &l, y, row_begin, row_end, k);
}

MATMUL_REPACKED_QX_BATCH(q4_1_repacked_q8, q8_1_block, matmul_q4_1_repacked_q8_qonly_f32_rows_range)

MATMUL_REPACKED_QX_BATCH(q5_0_repacked_q8, q8_0_block, matmul_q5_0_repacked_q8_qonly_f32_rows_range)

MATMUL_REPACKED_QX_BATCH(q5_1_repacked_q8, q8_1_block, matmul_q5_1_repacked_q8_qonly_f32_rows_range)

MATMUL_Q8_F32(q4_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q4_1_repacked_q8_qonly_f32)
MATMUL_Q8_F32(q5_0_repacked_q8, q8_0_block, 32, quantize_q8_0, matmul_q5_0_repacked_q8_qonly_f32)
MATMUL_Q8_F32(q5_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q5_1_repacked_q8_qonly_f32)

void dequant_f16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	for (int i = 0; i < n; i++)
		dst[i] = f16_to_f32(s[i]);
}

void dequant_bf16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	for (int i = 0; i < n; i++)
		dst[i] = bf16_to_f32(s[i]);
}

void matmul_generic_f32(const void *w, uint32_t w_type, const float *x, float *y, int n, int k) {
	switch (w_type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_Q8_0_REPACKED:
	case GGML_TYPE_Q4_0_REPACKED:
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q4_1_REPACKED:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q5_0_REPACKED:
	case GGML_TYPE_Q5_1:
	case GGML_TYPE_Q5_1_REPACKED:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_IQ4_NL_REPACKED:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q5_K:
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
		case GGML_TYPE_Q5_0:
			matmul_q5_0_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_0_REPACKED:
			matmul_q5_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1:
			matmul_q5_1_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1_REPACKED:
			matmul_q5_1_repacked_q8_f32(w, x, y, n, k, &qs);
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
		case GGML_TYPE_IQ3_S:
			matmul_iq3_s_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ3_S_REPACKED:
			matmul_iq3_s_repacked_q8_k_f32(w, x, y, n, k, &qs);
			break;
		default:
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

	float *row_buf = xnew(float, (size_t)k);
	memset(row_buf, 0, (size_t)k * sizeof(float));

	for (int i = 0; i < n; i++) {
		if (dequant_row_any(w_type, w, i, k, row_buf) != OK)
			memset(row_buf, 0, (size_t)k * sizeof(float));
		y[i] = dot_f32(row_buf, x, k);
	}
	xfree(row_buf);
}

static void quantize_q8_32block(const float *x, uint16_t *d_out, int8_t *qs_out, int32_t *sum_out,
								uint16_t *s_out) {
	float amax = 0;
	for (int j = 0; j < 32; j++) {
		float ax = fabsf(x[j]);
		if (ax > amax)
			amax = ax;
	}
	float d		= amax / 127.0f;
	float id	= d > 0 ? 1.0f / d : 0.0f;
	*d_out		= f32_to_f16(d);
	int32_t sum = 0;
	for (int j = 0; j < 32; j++) {
		int v = (int)lrintf(x[j] * id);
		if (v > 127)
			v = 127;
		if (v < -127)
			v = -127;
		qs_out[j] = (int8_t)v;
		sum += v;
	}
	if (sum_out)
		*sum_out = sum;
	if (s_out)
		*s_out = f32_to_f16(d * (float)sum);
}

void quantize_q8_0(const float *x, q8_0_block *dst, int n) {
	int nb = n / 32;
	for (int i = 0; i < nb; i++) {
		quantize_q8_32block(x + (size_t)i * 32, &dst[i].d, dst[i].qs, NULL, NULL);
	}
}

void quantize_q8_1(const float *x, void *dst, int n) {
	int			nb = n / 32;
	q8_1_block *y  = dst;
	for (int i = 0; i < nb; i++) {
		quantize_q8_32block(x + (size_t)i * 32, &y[i].d, y[i].qs, NULL, &y[i].s);
	}
}

void quantize_q8_k(const float *x, q8_k_block *y, int n) {
	int nb = n / 256;
	for (int i = 0; i < nb; i++) {
		float max  = 0;
		float amax = 0;
		for (int j = 0; j < 256; j++) {
			float ax = fabsf(x[j]);
			if (ax > amax) {
				amax = ax;
				max	 = x[j];
			}
		}
		if (!amax) {
			y[i].d = 0;
			memset(y[i].qs, 0, 256);
			memset(y[i].bsums, 0, 16 * sizeof(int16_t));
			x += 256;
			continue;
		}
		float iscale = -127.0f / max;
		for (int j = 0; j < 256; j++) {
			float	 val  = fmaf(iscale, x[j], 12582912.0f);
			uint32_t bits = num_f32_bits(val);
			int		 v	  = (int)(bits & 0x7FFFFFu) - 0x400000;
			if (v > 127)
				v = 127;
			if (v < -127)
				v = -127;
			y[i].qs[j] = (int8_t)v;
		}
		for (int j = 0; j < 16; j++) {
			int sum = 0;
			for (int ii = 0; ii < 16; ii++)
				sum += y[i].qs[(j * 16) + ii];
			y[i].bsums[j] = (int16_t)sum;
		}
		y[i].d = 1.0f / iscale;
		x += 256;
	}
}

MK_SCALAR_ROW_DRIVER(matmul_q4_q8_qonly_f32_row, q4_0_block, q8_0_block, 32, scalar_q4_0_dot)

MK_SCALAR_ROW_DRIVER(matmul_q8_0_q8_qonly_f32_row, q8_0_block, q8_0_block, 32, scalar_q8_0_dot)

MATMUL_QONLY_F32(q4_q8, q8_0_block, q4_0_block, matmul_q4_q8_qonly_f32_row, 32)

MATMUL_QONLY_F32(q8_0_q8, q8_0_block, q8_0_block, matmul_q8_0_q8_qonly_f32_row, 32)

MK_SCALAR_ROW_DRIVER(matmul_iq4_nl_q8_qonly_f32_row, iq4_nl_block, q8_0_block, 32,
					 scalar_iq4_nl_dot)

MATMUL_QONLY_F32(iq4_nl_q8, q8_0_block, iq4_nl_block, matmul_iq4_nl_q8_qonly_f32_row, 32)

MK_SCALAR_ROW_DRIVER(matmul_q4_1_q8_qonly_f32_row, q4_1_block, q8_1_block, 32, scalar_q4_1_dot)

MATMUL_QONLY_F32(q4_1_q8, q8_1_block, q4_1_block, matmul_q4_1_q8_qonly_f32_row, 32)

MK_SCALAR_ROW_DRIVER(matmul_q5_0_q8_qonly_f32_row, q5_0_block, q8_0_block, 32, scalar_q5_0_dot)

MATMUL_Q8_F32(q5_0_q8, q8_0_block, 32, quantize_q8_0, matmul_q5_0_q8_qonly_f32)

MATMUL_QONLY_F32(q5_0_q8, q8_0_block, q5_0_block, matmul_q5_0_q8_qonly_f32_row, 32)

MK_SCALAR_ROW_DRIVER(matmul_q5_1_q8_qonly_f32_row, q5_1_block, q8_1_block, 32, scalar_q5_1_dot)

MATMUL_Q8_F32(q5_1_q8, q8_1_block, 32, quantize_q8_1, matmul_q5_1_q8_qonly_f32)

MATMUL_QONLY_F32(q5_1_q8, q8_1_block, q5_1_block, matmul_q5_1_q8_qonly_f32_row, 32)

MK_SCALAR_ROW_DRIVER(matmul_q6_k_q8_qonly_f32_row, q6_k_block, q8_k_block, 256, scalar_q6_k_dot)

MATMUL_QONLY_F32(q6_k_q8, q8_k_block, q6_k_block, matmul_q6_k_q8_qonly_f32_row, 256)

MK_SCALAR_ROW_DRIVER(matmul_q4_k_q8_k_qonly_f32_row, q4_k_block, q8_k_block, 256, scalar_q4_k_dot)

MATMUL_QONLY_F32(q4_k_q8_k, q8_k_block, q4_k_block, matmul_q4_k_q8_k_qonly_f32_row, 256)

MK_SCALAR_ROW_DRIVER(matmul_q5_k_q8_k_qonly_f32_row, q5_k_block, q8_k_block, 256, scalar_q5_k_dot)

MATMUL_QONLY_F32(q5_k_q8_k, q8_k_block, q5_k_block, matmul_q5_k_q8_k_qonly_f32_row, 256)

void matmul_f32_f32(const float *restrict w, const float *restrict x, float *restrict y, int n,
					int k) {
	for (int i = 0; i < n; i++)
		y[i] = num_dot_f32(w + ((size_t)i * k), x, k);
}

void matmul_bf16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					 int k) {
	const uint16_t *wb = w;
	for (int i = 0; i < n; i++)
		y[i] = num_dot_bf16_llama(x, wb + ((size_t)i * k), k);
}

static void matmul_f32_row_thunk(const void *w, const float *restrict x, float *restrict y, int n,
								 int k) {
	matmul_f32_f32((const float *)w, x, y, n, k);
}

static void matmul_panel_batch(const void *restrict w, const float *restrict x, float *restrict y,
							   int n, int k, int m, int x_row_stride, int y_row_stride,
							   size_t row_bytes, matmul_row_fn row_fn) {
	if (m <= 1) {
		for (int t = 0; t < m; t++)
			row_fn(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);
		return;
	}
	int nb = (int)(MATMUL_QONLY_PANEL_BYTES / row_bytes);
	if (nb < 1)
		nb = 1;
	for (int i0 = 0; i0 < n; i0 += nb) {
		int			nn = (n - i0) < nb ? (n - i0) : nb;
		const void *wp = (const uint8_t *)w + ((size_t)i0 * row_bytes);
		for (int t = 0; t < m; t++)
			row_fn(wp, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride + i0, nn, k);
	}
}

void matmul_bf16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y,
						   int n, int k, int m, int x_row_stride, int y_row_stride) {
	for (int t = 0; t < m; t++)
		matmul_bf16_f32(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);
}

void matmul_f32_f32_batch(const float *restrict w, const float *restrict x, float *restrict y,
						  int n, int k, int m, int x_row_stride, int y_row_stride) {
	if (m >= 2 && k % 4 == 0) {
		for (int t = 0; t < m; t++)
			for (int i = 0; i < n; i++)
				y[(size_t)t * y_row_stride + i] =
					num_dot_f32_sgemm4(w + ((size_t)i * k), x + ((size_t)t * x_row_stride), k);
		return;
	}
	matmul_panel_batch(w, x, y, n, k, m, x_row_stride, y_row_stride, (size_t)k * sizeof(float),
					   matmul_f32_row_thunk);
}

void matmul_f16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					int k) {
	const uint16_t *wb = w;
	for (int i = 0; i < n; i++)
		y[i] = num_dot_f32_f16(x, wb + ((size_t)i * k), k);
}

void matmul_f16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y, int n,
						  int k, int m, int x_row_stride, int y_row_stride) {
	for (int t = 0; t < m; t++)
		matmul_f16_f32(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);
}

void matmul_f32_f32_repacked_batch(const float *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride) {
	matmul_f32_f32_batch(w, x, y, n, k, m, x_row_stride, y_row_stride);
}

void matmul_f16_f32_repacked_batch(const void *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride) {
	matmul_f16_f32_batch(w, x, y, n, k, m, x_row_stride, y_row_stride);
}

void matmul_bf16_f32_repacked_batch(const void *restrict w, const float *restrict x,
									float *restrict y, int n, int k, int m, int x_row_stride,
									int y_row_stride) {
	matmul_bf16_f32_batch(w, x, y, n, k, m, x_row_stride, y_row_stride);
}

float dot_f32(const float *restrict a, const float *restrict b, int n) {
	return num_dot_f32(a, b, n);
}

void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
	double ss	 = rmsnorm_sum_sq(x, n);
	float  scale = num_rms_scale(ss, n, eps);
	for (int i = 0; i < n; i++)
		y[i] = x[i] * scale * w[i];
}

void rmsnorm_noweight(const float *x, float *y, int n, float eps) {
	double ss	 = rmsnorm_sum_sq(x, n);
	float  scale = num_rms_scale(ss, n, eps);
	for (int i = 0; i < n; i++)
		y[i] = x[i] * scale;
}

void rmsnorm_per_head(const float *x, const float *w, float *y, int n_heads, int head_dim,
					  float eps) {
	for (int h = 0; h < n_heads; h++) {
		const float *xh	   = x + ((size_t)h * head_dim);
		float		*yh	   = y + ((size_t)h * head_dim);
		double		 ss	   = rmsnorm_sum_sq(xh, head_dim);
		float		 scale = num_rms_scale(ss, head_dim, eps);
		for (int j = 0; j < head_dim; j++)
			yh[j] = xh[j] * scale * w[j];
	}
}

float softmax_masked(float *restrict scores, int n_valid) {
	if (n_valid <= 0)
		return 0.0f;
	float mx = scores[0];
	for (int i = 1; i < n_valid; i++)
		if (scores[i] > mx)
			mx = scores[i];
	double sum = 0.0;
	for (int i = 0; i < n_valid; i++) {
		scores[i] = num_expf(scores[i] - mx);
		sum += (double)scores[i];
	}
	return sum == 0.0 ? 0.0f : (float)(1.0 / sum);
}

void moe_activate_silu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	for (int i = 0; i < n; i++)
		act[i] = num_silu(gate[i] * gs) * (up[i] * us);
}

void moe_activate_gelu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	for (int i = 0; i < n; i++)
		act[i] = num_gelu_tanh(gate[i] * gs) * (up[i] * us);
}

static void dequant_xq_row(const void *xq, size_t stride_blocks, int t, int k, int is_q8_k,
						   float *dst) {
	if (is_q8_k) {
		const q8_k_block *b = (const q8_k_block *)xq + ((size_t)t * stride_blocks);
		for (int j = 0; j < k; j++)
			dst[j] = b[j / 256].d * (float)b[j / 256].qs[j % 256];
		return;
	}
	const q8_0_block *b = (const q8_0_block *)xq + ((size_t)t * stride_blocks);
	for (int j = 0; j < k; j++)
		dst[j] = f16_to_f32(b[j / 32].d) * (float)b[j / 32].qs[j % 32];
}

static void matmul_plane_reference(uint32_t type, const void *w, const void *xq,
								   size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								   int n, int k, int m, int is_q8_k) {
	float *row_w = xnew(float, (size_t)k);
	float *row_x = xnew(float, (size_t)k *(size_t)m);
	for (int t = 0; t < m; t++)
		dequant_xq_row(xq, xq_row_stride_blocks, t, k, is_q8_k, row_x + ((size_t)t * k));
	for (int row = 0; row < n; row++) {
		if (dequant_row_any(type, w, row, k, row_w) != OK)
			memset(row_w, 0, (size_t)k * sizeof(float));
		for (int t = 0; t < m; t++)
			y[((size_t)t * y_row_stride) + row] = dot_f32(row_w, row_x + ((size_t)t * k), k);
	}
	xfree(row_w);
	xfree(row_x);
}

#define MATMUL_PLANE_REFERENCE(name, type, xq_type, is_q8_k)                                       \
	void name(const void *w, const xq_type *restrict xq, size_t xq_row_stride_blocks,              \
			  float *restrict y, int y_row_stride, int n, int k, int m) {                          \
		matmul_plane_reference(type, w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m,        \
							   is_q8_k);                                                           \
	}

MATMUL_PLANE_REFERENCE(matmul_q2_k_repacked_q8_k_qonly_f32, GGML_TYPE_Q2_K_REPACKED, q8_k_block, 1)
MATMUL_PLANE_REFERENCE(matmul_iq2_xs_repacked_q8_k_qonly_f32, GGML_TYPE_IQ2_XS_REPACKED, q8_k_block,
					   1)
MATMUL_PLANE_REFERENCE(matmul_iq1_s_repacked_q8_k_qonly_f32, GGML_TYPE_IQ1_S_REPACKED, q8_k_block,
					   1)
MATMUL_PLANE_REFERENCE(matmul_iq1_m_repacked_q8_k_qonly_f32, GGML_TYPE_IQ1_M_REPACKED, q8_k_block,
					   1)
MATMUL_PLANE_REFERENCE(matmul_tq1_0_repacked_q8_k_qonly_f32, GGML_TYPE_TQ1_0_REPACKED, q8_k_block,
					   1)
MATMUL_PLANE_REFERENCE(matmul_tq2_0_repacked_q8_k_qonly_f32, GGML_TYPE_TQ2_0_REPACKED, q8_k_block,
					   1)
MATMUL_PLANE_REFERENCE(matmul_q1_0_repacked_q8_qonly_f32, GGML_TYPE_Q1_0_REPACKED, q8_0_block, 0)
MATMUL_PLANE_REFERENCE(matmul_q2_0_repacked_q8_qonly_f32, GGML_TYPE_Q2_0_REPACKED, q8_0_block, 0)

#define MATMUL_IQ_QONLY_SCALAR(name, block_t, tot_fn, factor)                                      \
	void matmul_##name##_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y,   \
										int ys, int n, int k, int m) {                             \
		iq_qonly_scalar(w, sizeof(block_t), tot_fn, factor, x, xs ? xs : (size_t)(k / 256), y, ys, \
						n, k, m);                                                                  \
	}
MATMUL_IQ_QONLY_SCALAR(iq2_s, iq2_s_block, iq2_s_block_tot, 0.125f)
MATMUL_IQ_QONLY_SCALAR(iq2_xxs, iq2_xxs_block, iq2_xxs_block_tot, 0.125f)
MATMUL_IQ_QONLY_SCALAR(iq3_xxs, iq3_xxs_block, iq3_xxs_block_tot, 0.25f)
MATMUL_IQ_QONLY_SCALAR(iq4_xs, iq4_xs_block, iq4_xs_block_tot, 1.0f)
#undef MATMUL_IQ_QONLY_SCALAR
