#define _GNU_SOURCE
#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/quants.h"
#include "common.h"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif

#define GQA_GROUP_SIZE 8

#define ATTN_DEC_WG 64

#define ATTN_DEC_GROUP_MAX MAX(2 * ATTN_DEC_WG, HEAD_DIM_MAX)
#define ATTN_DEC_MAX_SPLITS 64

#define ATTN_DEC_PASS_HEADS 4

enum { MATMUL_MULTI_VEC_MAX = 8, MLA_QABS_MIN_ROWS_PER_THREAD = 16 };

typedef struct {
	float		 qscale;
	int8_t		 qa[HEAD_DIM_MAX];
	const float *qf;
} q8_preq;

typedef struct {
	float		*state;
	const float *q, *k, *v, *g, *beta;
	float		*out;
	int			 head_dim;
} kda_job_neon;

typedef struct {
	const float *q;
	const float *k_b;
	float		*q_abs;
	int			 kv_lora, qk_head;
} mla_qabs_job;

typedef struct {
	const float *q_abs;
	const float *cache;
	const float *v_b;
	float		*out;
	float		*scratch;
	int			 n_pos, kv_lora, v_head, scratch_stride;
	float		 scale;
} mla_attn_job_neon;

typedef struct {
	float o_s[ATTN_DEC_MAX_SPLITS * HEAD_DIM_MAX];
	float o_g[GQA_GROUP_SIZE][ATTN_DEC_GROUP_MAX];
	float l_g[GQA_GROUP_SIZE][ATTN_DEC_GROUP_MAX / 2];
	float l_s[GQA_GROUP_SIZE][ATTN_DEC_WG];
	float m_s[GQA_GROUP_SIZE][ATTN_DEC_WG];
	float scor[GQA_GROUP_SIZE][ATTN_DEC_WG];
	float etl[GQA_GROUP_SIZE][ATTN_DEC_WG];
	float etl_pack[ATTN_DEC_WG][GQA_GROUP_SIZE];
	float red[ATTN_DEC_WG];
} attn_dec_scratch;

static _Thread_local attn_dec_scratch attn_dec_ws;

enum {
	CPU_FEATURE_NEON	= 1u << 0,
	CPU_FEATURE_FMA		= 1u << 1,
	CPU_FEATURE_FP16	= 1u << 2,
	CPU_FEATURE_DOTPROD = 1u << 3,
	CPU_FEATURE_SVE		= 1u << 4,
	CPU_FEATURE_I8MM	= 1u << 5,
};

typedef struct {
	const char *name;
	unsigned	need;
	cpu_variant variant;
} cpu_feature_desc;

static const cpu_feature_desc k_aarch64_features[] = {
	{"i8mm", CPU_FEATURE_I8MM | CPU_FEATURE_DOTPROD, CPU_VARIANT_I8MM},
	{"sve", CPU_FEATURE_SVE | CPU_FEATURE_DOTPROD, CPU_VARIANT_SVE},
	{"dotprod", CPU_FEATURE_DOTPROD, CPU_VARIANT_DOTPROD},
	{"neon", CPU_FEATURE_NEON, CPU_VARIANT_BASE},
	{"fp16", CPU_FEATURE_FP16, CPU_VARIANT_COUNT},
	{"fma", CPU_FEATURE_FMA, CPU_VARIANT_COUNT},
};

static cpu_features	  g_features;
static pthread_once_t g_features_once = PTHREAD_ONCE_INIT;

static inline void neon_zero_f32(float *dst, int n) {
	float32x4_t zero = vdupq_n_f32(0.0f);
	int			d	 = 0;
	for (; d + 32 <= n; d += 32) {
		vst1q_f32(dst + d, zero);
		vst1q_f32(dst + d + 4, zero);
		vst1q_f32(dst + d + 8, zero);
		vst1q_f32(dst + d + 12, zero);
		vst1q_f32(dst + d + 16, zero);
		vst1q_f32(dst + d + 20, zero);
		vst1q_f32(dst + d + 24, zero);
		vst1q_f32(dst + d + 28, zero);
	}
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(dst + d, zero);
		vst1q_f32(dst + d + 4, zero);
		vst1q_f32(dst + d + 8, zero);
		vst1q_f32(dst + d + 12, zero);
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(dst + d, zero);
	for (; d < n; d++)
		dst[d] = 0.0f;
}

static inline void scale_f32_vec(float *restrict x, int n, float s) {
	float32x4_t s_v = vdupq_n_f32(s);
	int			d	= 0;
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(x + d, vmulq_f32(vld1q_f32(x + d), s_v));
		vst1q_f32(x + d + 4, vmulq_f32(vld1q_f32(x + d + 4), s_v));
		vst1q_f32(x + d + 8, vmulq_f32(vld1q_f32(x + d + 8), s_v));
		vst1q_f32(x + d + 12, vmulq_f32(vld1q_f32(x + d + 12), s_v));
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(x + d, vmulq_f32(vld1q_f32(x + d), s_v));
	for (; d < n; d++)
		x[d] *= s;
}

static inline void scale_store_f32_vec(float *restrict dst, const float *restrict src, int n,
									   float s) {
	float32x4_t s_v = vdupq_n_f32(s);
	int			d	= 0;
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), s_v));
		vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(src + d + 4), s_v));
		vst1q_f32(dst + d + 8, vmulq_f32(vld1q_f32(src + d + 8), s_v));
		vst1q_f32(dst + d + 12, vmulq_f32(vld1q_f32(src + d + 12), s_v));
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), s_v));
	for (; d < n; d++)
		dst[d] = src[d] * s;
}

static inline float attn_softmax_step(float ss, float *M, float *S, float *restrict vkq,
									  int head_dim) {
	const float M_old = *M;
	const float M_new = fmaxf(ss, M_old);
	const float alpha = (*S > 0.0f) ? num_expf(M_old - M_new) : 1.0f;
	const float vs	  = num_expf(ss - M_new);

	if (alpha != 1.0f)
		scale_f32_vec(vkq, head_dim, alpha);
	*M = M_new;
	*S = fmaf(*S, alpha, vs);
	return vs;
}
static void rope_rotate_neox_dim_neon(float *v, int n_heads, int head_dim, int half,
									  const float *rope_cos, const float *rope_sin);

void cpu_rope_one(float *v, int n_heads, int head_dim, const float *rope_cos, const float *rope_sin,
				  int neox) {
	int half = head_dim / 2;
	if (neox) {
		rope_rotate_neox_dim_neon(v, n_heads, head_dim, half, rope_cos, rope_sin);
	} else {
		if (n_heads == 1) {
			float *vh = v;
			int	   j  = 0;
			for (; j + 8 <= half; j += 8) {
				float32x4_t	  c0  = vld1q_f32(rope_cos + j);
				float32x4_t	  c1  = vld1q_f32(rope_cos + j + 4);
				float32x4_t	  s0  = vld1q_f32(rope_sin + j);
				float32x4_t	  s1  = vld1q_f32(rope_sin + j + 4);
				float32x4_t	  p0  = vld1q_f32(vh + 2 * j);
				float32x4_t	  p1  = vld1q_f32(vh + 2 * j + 4);
				float32x4_t	  p2  = vld1q_f32(vh + 2 * j + 8);
				float32x4_t	  p3  = vld1q_f32(vh + 2 * j + 12);
				float32x4x2_t t0  = vuzpq_f32(p0, p1);
				float32x4x2_t t1  = vuzpq_f32(p2, p3);
				float32x4_t	  v0a = t0.val[0];
				float32x4_t	  v1a = t0.val[1];
				float32x4_t	  v0b = t1.val[0];
				float32x4_t	  v1b = t1.val[1];
				float32x4_t	  ra0 = vfmaq_f32(vmulq_f32(v0a, c0), vnegq_f32(v1a), s0);
				float32x4_t	  rb0 = vfmaq_f32(vmulq_f32(v1a, c0), v0a, s0);
				float32x4_t	  ra1 = vfmaq_f32(vmulq_f32(v0b, c1), vnegq_f32(v1b), s1);
				float32x4_t	  rb1 = vfmaq_f32(vmulq_f32(v1b, c1), v0b, s1);
				float32x4x2_t z0  = vzipq_f32(ra0, rb0);
				float32x4x2_t z1  = vzipq_f32(ra1, rb1);
				vst1q_f32(vh + 2 * j, z0.val[0]);
				vst1q_f32(vh + 2 * j + 4, z0.val[1]);
				vst1q_f32(vh + 2 * j + 8, z1.val[0]);
				vst1q_f32(vh + 2 * j + 12, z1.val[1]);
			}
			for (; j < half; j++) {
				float c			= rope_cos[j];
				float s			= rope_sin[j];
				float v0		= vh[2 * j];
				float v1		= vh[(2 * j) + 1];
				vh[2 * j]		= fmaf(-v1, s, v0 * c);
				vh[(2 * j) + 1] = fmaf(v0, s, v1 * c);
			}
			return;
		}
		int j = 0;
		for (; j + 8 <= half; j += 8) {
			const float32x4_t c0 = vld1q_f32(rope_cos + j);
			const float32x4_t c1 = vld1q_f32(rope_cos + j + 4);
			const float32x4_t s0 = vld1q_f32(rope_sin + j);
			const float32x4_t s1 = vld1q_f32(rope_sin + j + 4);
			for (int h = 0; h < n_heads; h++) {
				float		 *vh  = v + ((size_t)h * head_dim);
				float32x4x2_t pa0 = vld2q_f32(vh + 2 * j);
				float32x4x2_t pa1 = vld2q_f32(vh + 2 * j + 8);
				float32x4_t	  v0a = pa0.val[0];
				float32x4_t	  v1a = pa0.val[1];
				float32x4_t	  v0b = pa1.val[0];
				float32x4_t	  v1b = pa1.val[1];
				float32x4_t	  ra0 = vfmaq_f32(vmulq_f32(v0a, c0), vnegq_f32(v1a), s0);
				float32x4_t	  ra1 = vfmaq_f32(vmulq_f32(v0b, c1), vnegq_f32(v1b), s1);
				float32x4_t	  rb0 = vfmaq_f32(vmulq_f32(v1a, c0), v0a, s0);
				float32x4_t	  rb1 = vfmaq_f32(vmulq_f32(v1b, c1), v0b, s1);
				float32x4x2_t ro0 = {{ra0, rb0}};
				float32x4x2_t ro1 = {{ra1, rb1}};
				vst2q_f32(vh + 2 * j, ro0);
				vst2q_f32(vh + 2 * j + 8, ro1);
			}
		}
		for (; j < half; j++) {
			const float c = rope_cos[j];
			const float s = rope_sin[j];
			for (int h = 0; h < n_heads; h++) {
				float *vh		= v + ((size_t)h * head_dim);
				float  v0		= vh[2 * j];
				float  v1		= vh[(2 * j) + 1];
				vh[2 * j]		= fmaf(-v1, s, v0 * c);
				vh[(2 * j) + 1] = fmaf(v0, s, v1 * c);
			}
		}
	}
}

static void cpu_rope_cs_one_neon(float *vh, int half, const float *cs, int neox) {
	int j = 0;
	if (neox) {
		for (; j + 4 <= half; j += 4) {
			float32x4x2_t cos_sin = vld2q_f32(cs + (2 * j));
			float32x4_t	  v0	  = vld1q_f32(vh + j);
			float32x4_t	  v1	  = vld1q_f32(vh + j + half);
			vst1q_f32(vh + j,
					  vfmaq_f32(vmulq_f32(v0, cos_sin.val[0]), vnegq_f32(v1), cos_sin.val[1]));
			vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(v1, cos_sin.val[0]), v0, cos_sin.val[1]));
		}
		for (; j < half; j++) {
			float c		 = cs[2 * j];
			float s		 = cs[(2 * j) + 1];
			float v0	 = vh[j];
			float v1	 = vh[j + half];
			vh[j]		 = fmaf(-v1, s, v0 * c);
			vh[j + half] = fmaf(v0, s, v1 * c);
		}
		return;
	}
	for (; j + 4 <= half; j += 4) {
		float32x4x2_t cos_sin = vld2q_f32(cs + (2 * j));
		float32x4x2_t pair	  = vld2q_f32(vh + (2 * j));
		float32x4x2_t rotated;
		rotated.val[0] = vfmaq_f32(vmulq_f32(pair.val[0], cos_sin.val[0]), vnegq_f32(pair.val[1]),
								   cos_sin.val[1]);
		rotated.val[1] =
			vfmaq_f32(vmulq_f32(pair.val[1], cos_sin.val[0]), pair.val[0], cos_sin.val[1]);
		vst2q_f32(vh + (2 * j), rotated);
	}
	for (; j < half; j++) {
		float c			= cs[2 * j];
		float s			= cs[(2 * j) + 1];
		float v0		= vh[2 * j];
		float v1		= vh[(2 * j) + 1];
		vh[2 * j]		= fmaf(-v1, s, v0 * c);
		vh[(2 * j) + 1] = fmaf(v0, s, v1 * c);
	}
}

status_code cpu_rope_ext(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
						 const float *rope_cos_base, const float *rope_sin_base,
						 const float *freq_factors) {
	float *v = cpu_ptr(vec);
	if (!freq_factors) {
		int half = head_dim / 2;
		cpu_rope_one(v, n_heads, head_dim, rope_cos_base + ((size_t)pos * half),
					 rope_sin_base + ((size_t)pos * half), self->rope_neox);
		return OK;
	}
	float	   *cs;
	status_code st =
		cpu_rope_cs_cached(self->priv, head_dim, pos, self->rope_theta, freq_factors, &cs);
	if (st != OK)
		return st;
	for (int h = 0; h < n_heads; h++)
		cpu_rope_cs_one_neon(v + ((size_t)h * head_dim), head_dim / 2, cs, self->rope_neox);
	return OK;
}

void cpu_rope_ext_batch_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_rope_ext_batch_job *j	 = ctx;
	int						half = j->head_dim / 2;

	for (int r = begin; r < end; r++) {
		int	   pos = j->pos_start + r;
		float *v   = j->base + (size_t)r * j->row_stride;
		if (!j->freq_factors) {
			cpu_rope_one(v, j->n_heads, j->head_dim, j->cos_base + ((size_t)pos * half),
						 j->sin_base + ((size_t)pos * half), j->neox);
			continue;
		}
		const float *cs = j->cs_table + (size_t)r * (size_t)half * 2;
		for (int h = 0; h < j->n_heads; h++)
			cpu_rope_cs_one_neon(v + ((size_t)h * j->head_dim), half, cs, j->neox);
	}
}

static void rope_rotate_neox_dim_neon(float *v, int n_heads, int head_dim, int half,
									  const float *rope_cos, const float *rope_sin) {
	int j = 0;
	for (; j + 8 <= half; j += 8) {
		const float32x4_t c0 = vld1q_f32(rope_cos + j);
		const float32x4_t c1 = vld1q_f32(rope_cos + j + 4);
		const float32x4_t s0 = vld1q_f32(rope_sin + j);
		const float32x4_t s1 = vld1q_f32(rope_sin + j + 4);
		for (int h = 0; h < n_heads; h++) {
			float	   *vh	= v + ((size_t)h * head_dim);
			float32x4_t v0a = vld1q_f32(vh + j);
			float32x4_t v0b = vld1q_f32(vh + j + 4);
			float32x4_t v1a = vld1q_f32(vh + j + half);
			float32x4_t v1b = vld1q_f32(vh + j + half + 4);
			vst1q_f32(vh + j, vfmaq_f32(vmulq_f32(v0a, c0), vnegq_f32(v1a), s0));
			vst1q_f32(vh + j + 4, vfmaq_f32(vmulq_f32(v0b, c1), vnegq_f32(v1b), s1));
			vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(v1a, c0), v0a, s0));
			vst1q_f32(vh + j + half + 4, vfmaq_f32(vmulq_f32(v1b, c1), v0b, s1));
		}
	}
	for (; j + 4 <= half; j += 4) {
		const float32x4_t c0 = vld1q_f32(rope_cos + j);
		const float32x4_t s0 = vld1q_f32(rope_sin + j);
		for (int h = 0; h < n_heads; h++) {
			float	   *vh	= v + ((size_t)h * head_dim);
			float32x4_t v0a = vld1q_f32(vh + j);
			float32x4_t v1a = vld1q_f32(vh + j + half);
			vst1q_f32(vh + j, vfmaq_f32(vmulq_f32(v0a, c0), vnegq_f32(v1a), s0));
			vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(v1a, c0), v0a, s0));
		}
	}
	for (; j < half; j++) {
		const float c = rope_cos[j];
		const float s = rope_sin[j];
		for (int h = 0; h < n_heads; h++) {
			float *vh	 = v + ((size_t)h * head_dim);
			float  v0	 = vh[j];
			float  v1	 = vh[j + half];
			vh[j]		 = fmaf(-v1, s, v0 * c);
			vh[j + half] = fmaf(v0, s, v1 * c);
		}
	}
}

void cpu_partial_rope_qk_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_partial_rope_qk_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float *cosv = j->cos_base + (size_t)(j->pos0 + row) * j->half;
		const float *sinv = j->sin_base + (size_t)(j->pos0 + row) * j->half;
		rope_rotate_neox_dim_neon(j->q + (size_t)row * j->qn, j->n_heads, j->head_dim, j->half,
								  cosv, sinv);
		rope_rotate_neox_dim_neon(j->k + (size_t)row * j->kn, j->n_kv_heads, j->head_dim, j->half,
								  cosv, sinv);
	}
}

void cpu_split_qgate_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_split_qgate_job *j			  = ctx;
	const int			 hd			  = j->head_dim;
	int					 q_out		  = j->n_heads * hd;
	int					 mixed_stride = 2 * q_out;
	for (int row = begin; row < end; row++) {
		const float *src = j->mixed + (size_t)row * mixed_stride;
		float		*qd	 = j->q + (size_t)row * q_out;
		float		*gd	 = j->gate + (size_t)row * q_out;
		for (int h = 0; h < j->n_heads; h++, src += 2 * hd) {
			int jj = 0;
			for (; jj + 4 <= hd; jj += 4) {
				vst1q_f32(qd + jj, vld1q_f32(src + jj));
				vst1q_f32(gd + jj, vld1q_f32(src + hd + jj));
			}
			for (; jj < hd; jj++) {
				qd[jj] = src[jj];
				gd[jj] = src[hd + jj];
			}
			qd += hd;
			gd += hd;
		}
	}
}

static float32x4_t sigmoid_mul_vec4(float32x4_t g, float32x4_t u) {
	return vmulq_f32(u, vsigmoidq_f32(g));
}

void cpu_attn_output_gate_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_attn_output_gate_job *j = ctx;
	int						  n = j->n;
	for (int row = begin; row < end; row++) {
		float		*o = j->out + (size_t)row * n;
		const float *g = j->gate + (size_t)row * n;
		int			 i = 0;
		for (; i + 4 <= n; i += 4)
			vst1q_f32(o + i, sigmoid_mul_vec4(vld1q_f32(g + i), vld1q_f32(o + i)));
		for (; i < n; i++)
			o[i] *= sigmoidf(g[i]);
	}
}

void cpu_softcap_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_softcap_job *j		 = ctx;
	const float		 inv_cap = j->inv_cap;
	const float		 cap	 = j->cap;
	int				 i		 = begin;
	for (; i + 4 <= end; i += 4) {
		float32x4_t x = vmulq_n_f32(vld1q_f32(j->x + i), inv_cap);
		vst1q_f32(j->x + i, vmulq_n_f32(vtanhq_f32(x), cap));
	}
	for (; i < end; i++)
		j->x[i] = cap * num_tanhf(j->x[i] * inv_cap);
}

float dot8(const float *restrict a, const float *restrict b, int head_dim) {
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	float32x4_t acc2 = vdupq_n_f32(0.0f);
	float32x4_t acc3 = vdupq_n_f32(0.0f);
	int			d	 = 0;

	for (; d + 32 <= head_dim; d += 32) {

		float32x4_t a0 = vld1q_f32(a + d);
		float32x4_t a1 = vld1q_f32(a + d + 4);
		float32x4_t a2 = vld1q_f32(a + d + 8);
		float32x4_t a3 = vld1q_f32(a + d + 12);
		float32x4_t a4 = vld1q_f32(a + d + 16);
		float32x4_t a5 = vld1q_f32(a + d + 20);
		float32x4_t a6 = vld1q_f32(a + d + 24);
		float32x4_t a7 = vld1q_f32(a + d + 28);

		acc0 = vfmaq_f32(acc0, a0, vld1q_f32(b + d));
		acc1 = vfmaq_f32(acc1, a1, vld1q_f32(b + d + 4));
		acc2 = vfmaq_f32(acc2, a2, vld1q_f32(b + d + 8));
		acc3 = vfmaq_f32(acc3, a3, vld1q_f32(b + d + 12));
		acc0 = vfmaq_f32(acc0, a4, vld1q_f32(b + d + 16));
		acc1 = vfmaq_f32(acc1, a5, vld1q_f32(b + d + 20));
		acc2 = vfmaq_f32(acc2, a6, vld1q_f32(b + d + 24));
		acc3 = vfmaq_f32(acc3, a7, vld1q_f32(b + d + 28));
	}

	for (; d + 16 <= head_dim; d += 16) {
		float32x4_t a0 = vld1q_f32(a + d);
		float32x4_t a1 = vld1q_f32(a + d + 4);
		float32x4_t a2 = vld1q_f32(a + d + 8);
		float32x4_t a3 = vld1q_f32(a + d + 12);

		acc0 = vfmaq_f32(acc0, a0, vld1q_f32(b + d));
		acc1 = vfmaq_f32(acc1, a1, vld1q_f32(b + d + 4));
		acc2 = vfmaq_f32(acc2, a2, vld1q_f32(b + d + 8));
		acc3 = vfmaq_f32(acc3, a3, vld1q_f32(b + d + 12));
	}

	for (; d + 4 <= head_dim; d += 4) {
		acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
	}

	float32x4_t acc01 = vaddq_f32(acc0, acc1);
	float32x4_t acc23 = vaddq_f32(acc2, acc3);
	float32x4_t acc	  = vaddq_f32(acc01, acc23);
	float		s	  = vaddvq_f32(acc);

	for (; d < head_dim; d++) {
		s += a[d] * b[d];
	}

	return s;
}

float dot8_f16(const float *restrict a, const uint16_t *restrict b, int head_dim) {
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	float32x4_t acc2 = vdupq_n_f32(0.0f);
	float32x4_t acc3 = vdupq_n_f32(0.0f);
	int			d	 = 0;

	for (; d + 32 <= head_dim; d += 32) {

		float32x4_t a0 = vld1q_f32(a + d);
		float32x4_t a1 = vld1q_f32(a + d + 4);
		float32x4_t a2 = vld1q_f32(a + d + 8);
		float32x4_t a3 = vld1q_f32(a + d + 12);
		float32x4_t a4 = vld1q_f32(a + d + 16);
		float32x4_t a5 = vld1q_f32(a + d + 20);
		float32x4_t a6 = vld1q_f32(a + d + 24);
		float32x4_t a7 = vld1q_f32(a + d + 28);

		float16x8_t bh0 = vld1q_f16((const float16_t *)(b + d));
		float16x8_t bh1 = vld1q_f16((const float16_t *)(b + d + 8));
		float16x8_t bh2 = vld1q_f16((const float16_t *)(b + d + 16));
		float16x8_t bh3 = vld1q_f16((const float16_t *)(b + d + 24));
		float32x4_t b0	= vcvt_f32_f16(vget_low_f16(bh0));
		float32x4_t b1	= vcvt_f32_f16(vget_high_f16(bh0));
		float32x4_t b2	= vcvt_f32_f16(vget_low_f16(bh1));
		float32x4_t b3	= vcvt_f32_f16(vget_high_f16(bh1));
		float32x4_t b4	= vcvt_f32_f16(vget_low_f16(bh2));
		float32x4_t b5	= vcvt_f32_f16(vget_high_f16(bh2));
		float32x4_t b6	= vcvt_f32_f16(vget_low_f16(bh3));
		float32x4_t b7	= vcvt_f32_f16(vget_high_f16(bh3));

		acc0 = vfmaq_f32(acc0, a0, b0);
		acc1 = vfmaq_f32(acc1, a1, b1);
		acc2 = vfmaq_f32(acc2, a2, b2);
		acc3 = vfmaq_f32(acc3, a3, b3);
		acc0 = vfmaq_f32(acc0, a4, b4);
		acc1 = vfmaq_f32(acc1, a5, b5);
		acc2 = vfmaq_f32(acc2, a6, b6);
		acc3 = vfmaq_f32(acc3, a7, b7);
	}

	for (; d + 16 <= head_dim; d += 16) {
		float32x4_t a0 = vld1q_f32(a + d);
		float32x4_t a1 = vld1q_f32(a + d + 4);
		float32x4_t a2 = vld1q_f32(a + d + 8);
		float32x4_t a3 = vld1q_f32(a + d + 12);

		float16x8_t bh0 = vld1q_f16((const float16_t *)(b + d));
		float16x8_t bh1 = vld1q_f16((const float16_t *)(b + d + 8));
		float32x4_t b0	= vcvt_f32_f16(vget_low_f16(bh0));
		float32x4_t b1	= vcvt_f32_f16(vget_high_f16(bh0));
		float32x4_t b2	= vcvt_f32_f16(vget_low_f16(bh1));
		float32x4_t b3	= vcvt_f32_f16(vget_high_f16(bh1));

		acc0 = vfmaq_f32(acc0, a0, b0);
		acc1 = vfmaq_f32(acc1, a1, b1);
		acc2 = vfmaq_f32(acc2, a2, b2);
		acc3 = vfmaq_f32(acc3, a3, b3);
	}

	for (; d + 8 <= head_dim; d += 8) {
		float32x4_t a0	= vld1q_f32(a + d);
		float32x4_t a1	= vld1q_f32(a + d + 4);
		float16x8_t bh0 = vld1q_f16((const float16_t *)(b + d));
		float32x4_t b0	= vcvt_f32_f16(vget_low_f16(bh0));
		float32x4_t b1	= vcvt_f32_f16(vget_high_f16(bh0));
		acc0			= vfmaq_f32(acc0, a0, b0);
		acc1			= vfmaq_f32(acc1, a1, b1);
	}

	if (d < head_dim) {
		float lane[NUM_DOT_LANES];
		vst1q_f32(lane, acc0);
		vst1q_f32(lane + 4, acc1);
		vst1q_f32(lane + 8, acc2);
		vst1q_f32(lane + 12, acc3);
		for (; d < head_dim; d++)
			lane[d & (NUM_DOT_LANES - 1)] =
				fmaf(a[d], f16_to_f32(b[d]), lane[d & (NUM_DOT_LANES - 1)]);
		acc0 = vld1q_f32(lane);
		acc1 = vld1q_f32(lane + 4);
		acc2 = vld1q_f32(lane + 8);
		acc3 = vld1q_f32(lane + 12);
	}

	acc0			 = vaddq_f32(acc0, acc2);
	acc1			 = vaddq_f32(acc1, acc3);
	acc0			 = vaddq_f32(acc0, acc1);
	float32x2_t pair = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
	return vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
}

static inline float32x4_t vld1q_f16_to_f32(const uint16_t *ptr) {
	float16x4_t h = vld1_f16((const float16_t *)ptr);
	return vcvt_f32_f16(h);
}

static inline void vld1q_f16x8_to_f32x2(const uint16_t *ptr, float32x4_t *lo, float32x4_t *hi) {
	float16x8_t h = vld1q_f16((const float16_t *)ptr);
	*lo			  = vcvt_f32_f16(vget_low_f16(h));
	*hi			  = vcvt_f32_f16(vget_high_f16(h));
}

static inline void accum_v_f16(float *restrict out_h, const uint16_t *restrict v, float weight,
							   int head_dim) {
	float32x4_t w_v = vdupq_n_f32(weight);
	int			d	= 0;
	for (; d + 16 <= head_dim; d += 16) {
		float32x4_t v0, v1, v2, v3;
		vld1q_f16x8_to_f32x2(v + d, &v0, &v1);
		vld1q_f16x8_to_f32x2(v + d + 8, &v2, &v3);
		vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), w_v, v0));
		vst1q_f32(out_h + d + 4, vfmaq_f32(vld1q_f32(out_h + d + 4), w_v, v1));
		vst1q_f32(out_h + d + 8, vfmaq_f32(vld1q_f32(out_h + d + 8), w_v, v2));
		vst1q_f32(out_h + d + 12, vfmaq_f32(vld1q_f32(out_h + d + 12), w_v, v3));
	}
	for (; d + 8 <= head_dim; d += 8) {
		float32x4_t v0, v1;
		vld1q_f16x8_to_f32x2(v + d, &v0, &v1);
		vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), w_v, v0));
		vst1q_f32(out_h + d + 4, vfmaq_f32(vld1q_f32(out_h + d + 4), w_v, v1));
	}
	for (; d + 4 <= head_dim; d += 4) {
		float32x4_t v0 = vld1q_f16_to_f32(v + d);
		vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), w_v, v0));
	}
	for (; d < head_dim; d++)
		out_h[d] = fmaf(weight, f16_to_f32_fast(v[d]), out_h[d]);
}

static inline void accum_v_f16_x4(float *restrict acc, const uint16_t *restrict v0,
								  const uint16_t *restrict v1, const uint16_t *restrict v2,
								  const uint16_t *restrict v3, float w0, float w1, float w2,
								  float w3, int head_dim) {
	float32x4_t a0 = vdupq_n_f32(w0), a1 = vdupq_n_f32(w1);
	float32x4_t a2 = vdupq_n_f32(w2), a3 = vdupq_n_f32(w3);
	int			d = 0;
	for (; d + 8 <= head_dim; d += 8) {
		float32x4_t b0, b1, c0, c1, e0, e1, f0, f1;
		vld1q_f16x8_to_f32x2(v0 + d, &b0, &b1);
		vld1q_f16x8_to_f32x2(v1 + d, &c0, &c1);
		vld1q_f16x8_to_f32x2(v2 + d, &e0, &e1);
		vld1q_f16x8_to_f32x2(v3 + d, &f0, &f1);
		b0 = vfmaq_f32(vld1q_f32(acc + d), a0, b0);
		c0 = vfmaq_f32(b0, a1, c0);
		e0 = vfmaq_f32(c0, a2, e0);
		f0 = vfmaq_f32(e0, a3, f0);
		vst1q_f32(acc + d, f0);
		b1 = vfmaq_f32(vld1q_f32(acc + d + 4), a0, b1);
		c1 = vfmaq_f32(b1, a1, c1);
		e1 = vfmaq_f32(c1, a2, e1);
		f1 = vfmaq_f32(e1, a3, f1);
		vst1q_f32(acc + d + 4, f1);
	}
	for (; d + 4 <= head_dim; d += 4) {
		float32x4_t b = vld1q_f32(acc + d);
		b			  = vfmaq_f32(b, a0, vld1q_f16_to_f32(v0 + d));
		b			  = vfmaq_f32(b, a1, vld1q_f16_to_f32(v1 + d));
		b			  = vfmaq_f32(b, a2, vld1q_f16_to_f32(v2 + d));
		b			  = vfmaq_f32(b, a3, vld1q_f16_to_f32(v3 + d));
		vst1q_f32(acc + d, b);
	}
	for (; d < head_dim; d++)
		acc[d] =
			fmaf(f16_to_f32_fast(v0[d]), w0,
				 fmaf(f16_to_f32_fast(v1[d]), w1,
					  fmaf(f16_to_f32_fast(v2[d]), w2, fmaf(f16_to_f32_fast(v3[d]), w3, acc[d]))));
}

static void cpu_attention_inner(uint16_t *restrict k_slice, uint16_t *restrict v_slice,
								int kv_stride, const float *qh, float *out_h, int head_dim,
								int n_pos, float scale, int flash_attn, float *restrict scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX] __attribute__((aligned(64)));
		neon_zero_f32(VKQ, head_dim);

		int t = 0;
		for (; t + 4 <= n_pos; t += 4) {
			const uint16_t *kb = k_slice + ((size_t)t * kv_stride);
			const uint16_t *v0 = v_slice + ((size_t)t * kv_stride);
			const uint16_t *v1 = v0 + kv_stride;
			const uint16_t *v2 = v1 + kv_stride;
			const uint16_t *v3 = v2 + kv_stride;

			float sb[4] __attribute__((aligned(16)));
			sb[0] = dot8_f16(qh, kb, head_dim) * scale;
			sb[1] = dot8_f16(qh, kb + kv_stride, head_dim) * scale;
			sb[2] = dot8_f16(qh, kb + 2 * kv_stride, head_dim) * scale;
			sb[3] = dot8_f16(qh, kb + 3 * kv_stride, head_dim) * scale;

			float bmax	= fmaxf(fmaxf(sb[0], sb[1]), fmaxf(sb[2], sb[3]));
			float M_new = bmax > M ? bmax : M;
			float alpha = (S > 0.0f && bmax > M) ? num_expf(M - M_new) : 1.0f;

			float ds[4] __attribute__((aligned(16)));
			ds[0] = sb[0] - M_new;
			ds[1] = sb[1] - M_new;
			ds[2] = sb[2] - M_new;
			ds[3] = sb[3] - M_new;

			float32x4_t w = vexpq_f32(vld1q_f32(ds));
			if (alpha != 1.0f)
				scale_f32_vec(VKQ, head_dim, alpha);
			accum_v_f16_x4(VKQ, v0, v1, v2, v3, vgetq_lane_f32(w, 0), vgetq_lane_f32(w, 1),
						   vgetq_lane_f32(w, 2), vgetq_lane_f32(w, 3), head_dim);
			float wl[NUM_ATTN_BLOCK];
			vst1q_f32(wl, w);
			S = fmaf(S, alpha, attn_block_sum4(wl));
			M = M_new;
		}

		for (; t < n_pos; t++) {
			const uint16_t *kt = k_slice + ((size_t)t * kv_stride);
			const uint16_t *vt = v_slice + ((size_t)t * kv_stride);
			float			ss = dot8_f16(qh, kt, head_dim) * scale;

			float vs = attn_softmax_step(ss, &M, &S, VKQ, head_dim);

			accum_v_f16(VKQ, vt, vs, head_dim);
		}

		float S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
		scale_store_f32_vec(out_h, VKQ, head_dim, S_inv);
		return;
	}

	if (n_pos == 0) {
		neon_zero_f32(out_h, head_dim);
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint16_t *kt = k_slice + ((size_t)t * kv_stride);
		scores[t]		   = dot8_f16(qh, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	neon_zero_f32(out_h, head_dim);
	for (int t = 0; t < n_pos; t++) {
		const uint16_t *vt = v_slice + ((size_t)t * kv_stride);
		accum_v_f16(out_h, vt, scores[t], head_dim);
	}
	scale_f32_vec(out_h, head_dim, inv);
}

static inline void accum_v_f32(float *restrict out_h, const float *restrict v, float weight,
							   int head_dim) {
	float32x4_t w_v = vdupq_n_f32(weight);
	int			d	= 0;
	for (; d + 16 <= head_dim; d += 16) {
		vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), w_v, vld1q_f32(v + d)));
		vst1q_f32(out_h + d + 4, vfmaq_f32(vld1q_f32(out_h + d + 4), w_v, vld1q_f32(v + d + 4)));
		vst1q_f32(out_h + d + 8, vfmaq_f32(vld1q_f32(out_h + d + 8), w_v, vld1q_f32(v + d + 8)));
		vst1q_f32(out_h + d + 12, vfmaq_f32(vld1q_f32(out_h + d + 12), w_v, vld1q_f32(v + d + 12)));
	}
	for (; d + 4 <= head_dim; d += 4)
		vst1q_f32(out_h + d, vfmaq_f32(vld1q_f32(out_h + d), w_v, vld1q_f32(v + d)));
	for (; d < head_dim; d++)
		out_h[d] = fmaf(weight, v[d], out_h[d]);
}

static void cpu_attention_inner_f32(const float *restrict k_slice, const float *restrict v_slice,
									int kv_stride, const float *qh, float *out_h, int head_dim,
									int n_pos, float scale, int flash_attn,
									float *restrict scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX] __attribute__((aligned(64)));
		neon_zero_f32(VKQ, head_dim);
		for (int t = 0; t < n_pos; t++) {
			const float *kt = k_slice + ((size_t)t * kv_stride);
			float		 ss = dot8(qh, kt, head_dim) * scale;
			float		 vs = attn_softmax_step(ss, &M, &S, VKQ, head_dim);
			accum_v_f32(VKQ, v_slice + ((size_t)t * kv_stride), vs, head_dim);
		}
		float S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
		scale_store_f32_vec(out_h, VKQ, head_dim, S_inv);
		return;
	}

	for (int t = 0; t < n_pos; t++)
		scores[t] = dot8(qh, k_slice + ((size_t)t * kv_stride), head_dim) * scale;
	float inv = softmax_masked(scores, n_pos);
	if (n_pos == 0) {
		neon_zero_f32(out_h, head_dim);
		return;
	}
	neon_zero_f32(out_h, head_dim);
	for (int t = 0; t < n_pos; t++)
		accum_v_f32(out_h, v_slice + ((size_t)t * kv_stride), scores[t], head_dim);
	scale_f32_vec(out_h, head_dim, inv);
}

static inline void vld1q_s8_to_f32x4(const int8_t *p, float32x4_t *o0, float32x4_t *o1,
									 float32x4_t *o2, float32x4_t *o3) {
	int8x16_t v	 = vld1q_s8(p);
	int16x8_t lo = vmovl_s8(vget_low_s8(v));
	int16x8_t hi = vmovl_s8(vget_high_s8(v));
	*o0			 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
	*o1			 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
	*o2			 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
	*o3			 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
}

static inline void vld1_s8x8_to_f32x2(const int8_t *p, float32x4_t *o0, float32x4_t *o1) {
	int16x8_t s16 = vmovl_s8(vld1_s8(p));
	*o0			  = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
	*o1			  = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16)));
}

static inline float32x4_t vld1_s8x4_to_f32(const int8_t *p) {
	int8x8_t v	  = vdup_n_s8(0);
	v			  = vld1_lane_s8(p, v, 0);
	v			  = vld1_lane_s8(p + 1, v, 1);
	v			  = vld1_lane_s8(p + 2, v, 2);
	v			  = vld1_lane_s8(p + 3, v, 3);
	int16x8_t s16 = vmovl_s8(v);
	return vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
}

static void prequantize_q8_0(const float *restrict qh, int head_dim, q8_preq *out) {
	if (head_dim <= 0 || head_dim > HEAD_DIM_MAX) {
		out->qf		= qh;
		out->qscale = 0.0f;
		return;
	}
	float32x4_t m0 = vdupq_n_f32(0.0f);
	float32x4_t m1 = vdupq_n_f32(0.0f);
	float32x4_t m2 = vdupq_n_f32(0.0f);
	float32x4_t m3 = vdupq_n_f32(0.0f);
	int			i  = 0;
	for (; i + 16 <= head_dim; i += 16) {
		float32x4_t a0 = vld1q_f32(qh + i);
		float32x4_t a1 = vld1q_f32(qh + i + 4);
		float32x4_t a2 = vld1q_f32(qh + i + 8);
		float32x4_t a3 = vld1q_f32(qh + i + 12);
		m0			   = vmaxq_f32(m0, vabsq_f32(a0));
		m1			   = vmaxq_f32(m1, vabsq_f32(a1));
		m2			   = vmaxq_f32(m2, vabsq_f32(a2));
		m3			   = vmaxq_f32(m3, vabsq_f32(a3));
	}
	for (; i + 4 <= head_dim; i += 4)
		m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(qh + i)));
	float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
	for (; i < head_dim; i++) {
		float v = fabsf(qh[i]);
		if (v > amax)
			amax = v;
	}
	out->qf = qh;
	if (amax == 0.0f) {
		out->qscale = 0.0f;
		memset(out->qa, 0, (size_t)head_dim);
		return;
	}
	float qinv		   = 127.0f / amax;
	out->qscale		   = amax / 127.0f;
	float32x4_t qinv_v = vdupq_n_f32(qinv);
	float32x4_t hi_v   = vdupq_n_f32(127.0f);
	float32x4_t lo_v   = vdupq_n_f32(-128.0f);
	i				   = 0;
	for (; i + 16 <= head_dim; i += 16) {
		float32x4_t a0	= vmulq_f32(vld1q_f32(qh + i), qinv_v);
		float32x4_t a1	= vmulq_f32(vld1q_f32(qh + i + 4), qinv_v);
		float32x4_t a2	= vmulq_f32(vld1q_f32(qh + i + 8), qinv_v);
		float32x4_t a3	= vmulq_f32(vld1q_f32(qh + i + 12), qinv_v);
		int32x4_t	q0	= vcvtnq_s32_f32(vminq_f32(vmaxq_f32(a0, lo_v), hi_v));
		int32x4_t	q1	= vcvtnq_s32_f32(vminq_f32(vmaxq_f32(a1, lo_v), hi_v));
		int32x4_t	q2	= vcvtnq_s32_f32(vminq_f32(vmaxq_f32(a2, lo_v), hi_v));
		int32x4_t	q3	= vcvtnq_s32_f32(vminq_f32(vmaxq_f32(a3, lo_v), hi_v));
		int16x8_t	s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
		int16x8_t	s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
		vst1q_s8(out->qa + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
	}
	for (; i < head_dim; i++) {
		int q	   = (int)lrintf(qh[i] * qinv);
		out->qa[i] = (int8_t)(q > 127 ? 127 : (q < -128 ? -128 : q));
	}
	int pad_end = (head_dim + 15) & ~15;
	for (; i < pad_end; i++)
		out->qa[i] = 0;
}

static float dot8_q8_0(const q8_preq *restrict q, const uint8_t *restrict block_ptr, int head_dim) {
	int	  n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	float sum	   = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD)
	if (q->qscale == 0.0f)
		return 0.0f;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32_fast(blk->d);
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;
		const int8_t *qs	= blk->qs;
		int32x4_t	  acc	= vdupq_n_s32(0);
		int			  j		= 0;
		int			  n_dot = (n + 15) & ~15;
		for (; j + 16 <= n_dot; j += 16)
			acc = vdotq_s32(acc, vld1q_s8(qs + j), vld1q_s8(q->qa + base + j));
		int32_t s = vaddvq_s32(acc);
		sum += (float)s * (d * q->qscale);
	}
	return sum;
#else
	static _Thread_local int have_dotprod = -1;
	if (have_dotprod < 0)
		have_dotprod = cpu_features_get()->dotprod ? 1 : 0;
	if (have_dotprod) {
		if (q->qscale == 0.0f)
			return 0.0f;
		for (int b = 0; b < n_blocks; b++) {
			const q8_0_block *blk =
				(const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
			float d	   = f16_to_f32_fast(blk->d);
			int	  base = b * KV_Q8_0_BLOCK;
			int	  n	   = head_dim - base;
			if (n > KV_Q8_0_BLOCK)
				n = KV_Q8_0_BLOCK;
			const int8_t *qs	= blk->qs;
			int32x4_t	  acc	= vdupq_n_s32(0);
			int			  j		= 0;
			int			  n_dot = (n + 15) & ~15;
			for (; j + 16 <= n_dot; j += 16) {
				int8x16_t qa = vld1q_s8(q->qa + base + j);
				int8x16_t qb = vld1q_s8(qs + j);
				__asm__ __volatile__(".arch_extension dotprod\n\tsdot %0.4s, %1.16b, %2.16b"
									 : "+w"(acc)
									 : "w"(qa), "w"(qb));
			}
			int32_t s = vaddvq_s32(acc);
			sum += (float)s * (d * q->qscale);
		}
		return sum;
	}
	const float *a = q->qf;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32_fast(blk->d);
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;

		const int8_t *qs   = blk->qs;
		const float	 *av   = a + base;
		int			  j	   = 0;
		float32x4_t	  acc0 = vdupq_n_f32(0.0f);
		float32x4_t	  acc1 = vdupq_n_f32(0.0f);
		float32x4_t	  acc2 = vdupq_n_f32(0.0f);
		float32x4_t	  acc3 = vdupq_n_f32(0.0f);
		for (; j + 32 <= n; j += 32) {
			float32x4_t a0 = vld1q_f32(av + j);
			float32x4_t a1 = vld1q_f32(av + j + 4);
			float32x4_t a2 = vld1q_f32(av + j + 8);
			float32x4_t a3 = vld1q_f32(av + j + 12);
			float32x4_t a4 = vld1q_f32(av + j + 16);
			float32x4_t a5 = vld1q_f32(av + j + 20);
			float32x4_t a6 = vld1q_f32(av + j + 24);
			float32x4_t a7 = vld1q_f32(av + j + 28);
			float32x4_t q0, q1, q2, q3, q4, q5, q6, q7;
			vld1q_s8_to_f32x4(qs + j, &q0, &q1, &q2, &q3);
			vld1q_s8_to_f32x4(qs + j + 16, &q4, &q5, &q6, &q7);
			acc0 = vfmaq_f32(acc0, a0, q0);
			acc1 = vfmaq_f32(acc1, a1, q1);
			acc2 = vfmaq_f32(acc2, a2, q2);
			acc3 = vfmaq_f32(acc3, a3, q3);
			acc0 = vfmaq_f32(acc0, a4, q4);
			acc1 = vfmaq_f32(acc1, a5, q5);
			acc2 = vfmaq_f32(acc2, a6, q6);
			acc3 = vfmaq_f32(acc3, a7, q7);
		}
		for (; j + 16 <= n; j += 16) {
			float32x4_t a0 = vld1q_f32(av + j);
			float32x4_t a1 = vld1q_f32(av + j + 4);
			float32x4_t a2 = vld1q_f32(av + j + 8);
			float32x4_t a3 = vld1q_f32(av + j + 12);
			float32x4_t q0, q1, q2, q3;
			vld1q_s8_to_f32x4(qs + j, &q0, &q1, &q2, &q3);
			acc0 = vfmaq_f32(acc0, a0, q0);
			acc1 = vfmaq_f32(acc1, a1, q1);
			acc2 = vfmaq_f32(acc2, a2, q2);
			acc3 = vfmaq_f32(acc3, a3, q3);
		}
		for (; j + 8 <= n; j += 8) {
			float32x4_t a0 = vld1q_f32(av + j);
			float32x4_t a1 = vld1q_f32(av + j + 4);
			float32x4_t q0, q1;
			vld1_s8x8_to_f32x2(qs + j, &q0, &q1);
			acc0 = vfmaq_f32(acc0, a0, q0);
			acc1 = vfmaq_f32(acc1, a1, q1);
		}
		for (; j + 4 <= n; j += 4) {
			float32x4_t a0 = vld1q_f32(av + j);
			float32x4_t q0 = vld1_s8x4_to_f32(qs + j);
			acc0		   = vfmaq_f32(acc0, a0, q0);
		}
		float32x4_t acc01	= vaddq_f32(acc0, acc1);
		float32x4_t acc23	= vaddq_f32(acc2, acc3);
		float32x4_t acc		= vaddq_f32(acc01, acc23);
		float		partial = vaddvq_f32(acc);
		for (; j < n; j++)
			partial += av[j] * (float)qs[j];
		sum += partial * d;
	}
#endif
	return sum;
}

static void accum_v_q8_0(float *restrict out_h, const uint8_t *restrict block_ptr, float weight,
						 int head_dim) {
	int n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32_fast(blk->d) * weight;
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;

		const int8_t *qs  = blk->qs;
		float		 *oh  = out_h + base;
		float32x4_t	  d_v = vdupq_n_f32(d);
		int			  j	  = 0;
		for (; j + 32 <= n; j += 32) {
			float32x4_t q0, q1, q2, q3, q4, q5, q6, q7;
			vld1q_s8_to_f32x4(qs + j, &q0, &q1, &q2, &q3);
			vld1q_s8_to_f32x4(qs + j + 16, &q4, &q5, &q6, &q7);
			vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), d_v, q0));
			vst1q_f32(oh + j + 4, vfmaq_f32(vld1q_f32(oh + j + 4), d_v, q1));
			vst1q_f32(oh + j + 8, vfmaq_f32(vld1q_f32(oh + j + 8), d_v, q2));
			vst1q_f32(oh + j + 12, vfmaq_f32(vld1q_f32(oh + j + 12), d_v, q3));
			vst1q_f32(oh + j + 16, vfmaq_f32(vld1q_f32(oh + j + 16), d_v, q4));
			vst1q_f32(oh + j + 20, vfmaq_f32(vld1q_f32(oh + j + 20), d_v, q5));
			vst1q_f32(oh + j + 24, vfmaq_f32(vld1q_f32(oh + j + 24), d_v, q6));
			vst1q_f32(oh + j + 28, vfmaq_f32(vld1q_f32(oh + j + 28), d_v, q7));
		}
		for (; j + 16 <= n; j += 16) {
			float32x4_t q0, q1, q2, q3;
			vld1q_s8_to_f32x4(qs + j, &q0, &q1, &q2, &q3);
			vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), d_v, q0));
			vst1q_f32(oh + j + 4, vfmaq_f32(vld1q_f32(oh + j + 4), d_v, q1));
			vst1q_f32(oh + j + 8, vfmaq_f32(vld1q_f32(oh + j + 8), d_v, q2));
			vst1q_f32(oh + j + 12, vfmaq_f32(vld1q_f32(oh + j + 12), d_v, q3));
		}
		for (; j + 8 <= n; j += 8) {
			float32x4_t q0, q1;
			vld1_s8x8_to_f32x2(qs + j, &q0, &q1);
			vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), d_v, q0));
			vst1q_f32(oh + j + 4, vfmaq_f32(vld1q_f32(oh + j + 4), d_v, q1));
		}
		for (; j + 4 <= n; j += 4) {
			float32x4_t q0 = vld1_s8x4_to_f32(qs + j);
			vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), d_v, q0));
		}
		for (; j < n; j++)
			oh[j] = fmaf((float)qs[j], d, oh[j]);
	}
}

static void cpu_attention_inner_q8_0(const uint8_t *restrict k_slice,
									 const uint8_t *restrict v_slice, int kv_stride,
									 const q8_preq *restrict q, float *out_h, int head_dim,
									 int n_pos, float scale, int flash_attn,
									 float *restrict scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX] __attribute__((aligned(64)));
		neon_zero_f32(VKQ, head_dim);
		for (int t = 0; t < n_pos; t++) {
			const uint8_t *kt = k_slice + ((size_t)t * kv_stride);
			float		   ss = dot8_q8_0(q, kt, head_dim) * scale;

			const uint8_t *vt = v_slice + ((size_t)t * kv_stride);
			const float	   vs = attn_softmax_step(ss, &M, &S, VKQ, head_dim);
			accum_v_q8_0(VKQ, vt, vs, head_dim);
		}

		float S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
		scale_store_f32_vec(out_h, VKQ, head_dim, S_inv);
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint8_t *kt = k_slice + ((size_t)t * kv_stride);
		scores[t]		  = dot8_q8_0(q, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	if (n_pos == 0) {
		neon_zero_f32(out_h, head_dim);
		return;
	}

	memset(out_h, 0, (size_t)head_dim * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const uint8_t *vt = v_slice + ((size_t)t * kv_stride);
		accum_v_q8_0(out_h, vt, scores[t], head_dim);
	}
	scale_f32_vec(out_h, head_dim, inv);
}

static void accum_v_q8_0_x4_group(float (*restrict vkq)[HEAD_DIM_MAX], const float (*w)[4], int ng,
								  const uint8_t *const *rows, int head_dim) {
	const int n_blocks = head_dim / KV_Q8_0_BLOCK;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk[4];
		float			  d[4] __attribute__((aligned(16)));
		for (int r = 0; r < 4; r++) {
			blk[r] = (const q8_0_block *)(rows[r] + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
			d[r]   = f16_to_f32_fast(blk[r]->d);
		}
		float32x4_t dv[GQA_GROUP_SIZE];
		for (int g = 0; g < ng; g++)
			dv[g] = vmulq_f32(vld1q_f32(d), vld1q_f32(w[g]));
		for (int j = 0; j < KV_Q8_0_BLOCK; j += 16) {
			float32x4_t q[4][4];
			for (int r = 0; r < 4; r++)
				vld1q_s8_to_f32x4(blk[r]->qs + j, &q[r][0], &q[r][1], &q[r][2], &q[r][3]);
			for (int g = 0; g < ng; g++) {
				float *o = vkq[g] + ((size_t)b * KV_Q8_0_BLOCK) + j;
				for (int v = 0; v < 4; v++) {
					float32x4_t acc = vld1q_f32(o + (4 * v));
					acc				= vfmaq_laneq_f32(acc, q[0][v], dv[g], 0);
					acc				= vfmaq_laneq_f32(acc, q[1][v], dv[g], 1);
					acc				= vfmaq_laneq_f32(acc, q[2][v], dv[g], 2);
					acc				= vfmaq_laneq_f32(acc, q[3][v], dv[g], 3);
					vst1q_f32(o + (4 * v), acc);
				}
			}
		}
	}
}

static void cpu_attn_gqa_flash_q8_0(const uint8_t *k_slice, const uint8_t *v_slice, int kv_stride,
									const float *qh_base, int n_group, int head_dim, int n_pos,
									float scale, float *out_base) {
	float	M[GQA_GROUP_SIZE], S[GQA_GROUP_SIZE];
	float	VKQ[GQA_GROUP_SIZE][HEAD_DIM_MAX] __attribute__((aligned(64)));
	q8_preq qpq[GQA_GROUP_SIZE];
	for (int g = 0; g < n_group; g++) {
		M[g] = -INFINITY;
		S[g] = 0.0f;
		neon_zero_f32(VKQ[g], head_dim);
		prequantize_q8_0(qh_base + ((size_t)g * head_dim), head_dim, &qpq[g]);
	}
	int t = 0;
	for (; t + 4 <= n_pos; t += 4) {
		const uint8_t *kb = k_slice + ((size_t)t * kv_stride);
		const uint8_t *v0 = v_slice + ((size_t)t * kv_stride);
		const uint8_t *v1 = v0 + kv_stride;
		const uint8_t *v2 = v1 + kv_stride;
		const uint8_t *v3 = v2 + kv_stride;
		float		   wt[GQA_GROUP_SIZE][4] __attribute__((aligned(16)));
		for (int g = 0; g < n_group; g++) {
			float sb[4] __attribute__((aligned(16)));
			sb[0] = dot8_q8_0(&qpq[g], kb, head_dim) * scale;
			sb[1] = dot8_q8_0(&qpq[g], kb + kv_stride, head_dim) * scale;
			sb[2] = dot8_q8_0(&qpq[g], kb + 2 * kv_stride, head_dim) * scale;
			sb[3] = dot8_q8_0(&qpq[g], kb + 3 * kv_stride, head_dim) * scale;

			float bmax	= fmaxf(fmaxf(sb[0], sb[1]), fmaxf(sb[2], sb[3]));
			float M_new = bmax > M[g] ? bmax : M[g];
			float alpha = (S[g] > 0.0f && bmax > M[g]) ? num_expf(M[g] - M_new) : 1.0f;

			float ds[4] __attribute__((aligned(16)));
			ds[0] = sb[0] - M_new;
			ds[1] = sb[1] - M_new;
			ds[2] = sb[2] - M_new;
			ds[3] = sb[3] - M_new;

			float32x4_t w = vexpq_f32(vld1q_f32(ds));
			if (alpha != 1.0f)
				scale_f32_vec(VKQ[g], head_dim, alpha);
			vst1q_f32(wt[g], w);
			S[g] = S[g] * alpha + vaddvq_f32(w);
			M[g] = M_new;
		}
		if (head_dim % KV_Q8_0_BLOCK == 0) {
			const uint8_t *rows[4] = {v0, v1, v2, v3};
			accum_v_q8_0_x4_group(VKQ, (const float (*)[4])wt, n_group, rows, head_dim);
			continue;
		}
		for (int g = 0; g < n_group; g++) {
			accum_v_q8_0(VKQ[g], v0, wt[g][0], head_dim);
			accum_v_q8_0(VKQ[g], v1, wt[g][1], head_dim);
			accum_v_q8_0(VKQ[g], v2, wt[g][2], head_dim);
			accum_v_q8_0(VKQ[g], v3, wt[g][3], head_dim);
		}
	}
	for (; t < n_pos; t++) {
		const uint8_t *kt = k_slice + ((size_t)t * kv_stride);
		const uint8_t *vt = v_slice + ((size_t)t * kv_stride);
		for (int g = 0; g < n_group; g++) {
			float ss = dot8_q8_0(&qpq[g], kt, head_dim) * scale;
			float vs = attn_softmax_step(ss, &M[g], &S[g], VKQ[g], head_dim);
			accum_v_q8_0(VKQ[g], vt, vs, head_dim);
		}
	}
	for (int g = 0; g < n_group; g++) {
		float Si = (S[g] == 0.0f) ? 0.0f : 1.0f / S[g];
		scale_store_f32_vec(out_base + ((size_t)g * head_dim), VKQ[g], head_dim, Si);
	}
}

static void cpu_attention_decode_f16_gqa(const uint16_t *k_slice, const uint16_t *v_slice,
										 int kv_stride, const float *qh, float *out_h, int head_dim,
										 int n_pos, int n_heads, int ng, float scale);
static inline float attn_flash_dot_f16_chunk_neon(const float *q, const uint16_t *k, int n);

static void cpu_attention_flash_f16_llama_gqa2(const uint16_t *k_slice, const uint16_t *v_slice,
											   int kv_stride, const float *qh, float *out_h,
											   int head_dim, int n_pos, float scale);

static void cpu_attention_flash_f16_llama_gqa4(const uint16_t *k_slice, const uint16_t *v_slice,
											   int kv_stride, const float *qh, float *out_h,
											   int head_dim, int n_pos, float scale);

static void cpu_attn_head_chunk_neon(int begin, int end, int tid, void *ctx) {
	cpu_attn_job *j = ctx;
	if (j->group_kv) {
		if (j->kv_quant == KV_QUANT_Q8_0) {
			for (int u = begin; u < end; u++) {
				int h0 = u * j->n_groups;
				int ng = j->n_heads - h0 < j->n_groups ? j->n_heads - h0 : j->n_groups;
				if (ng <= 0)
					continue;
				const float	  *qh_base	= j->qf + ((size_t)h0 * j->head_dim);
				float		  *out_base = j->outf + ((size_t)h0 * j->head_dim);
				const uint8_t *k_slice	= (const uint8_t *)j->kl_base + ((size_t)u * j->kvh_stride);
				const uint8_t *v_slice	= (const uint8_t *)j->vl_base + ((size_t)u * j->kvh_stride);
				for (int g0 = 0; g0 < ng; g0 += GQA_GROUP_SIZE) {
					int n_group = ng - g0 < GQA_GROUP_SIZE ? ng - g0 : GQA_GROUP_SIZE;
					cpu_attn_gqa_flash_q8_0(k_slice, v_slice, j->hd_stride,
											qh_base + ((size_t)g0 * j->head_dim), n_group,
											j->head_dim, j->n_pos, j->scale,
											out_base + ((size_t)g0 * j->head_dim));
				}
			}
			return;
		}
		const int n_active = j->n_groups > 0 ? j->n_heads / j->n_groups : 1;
		const int nthreads = j->p && j->p->n_threads > 0 ? j->p->n_threads : 1;
		const int gh =
			j->flash_attn && j->n_groups >= 4 && n_active * ((j->n_groups + 3) / 4) >= nthreads ? 4
																								: 2;
		const int n_group_tasks = (j->n_groups + gh - 1) / gh;
		for (int u = begin; u < end; u++) {
			const int kvh = u / n_group_tasks;
			const int gti = u % n_group_tasks;
			int		  h0  = kvh * j->n_groups + gti * gh;
			int		  ng  = j->n_groups - gti * gh;
			if (ng > gh)
				ng = gh;
			if (h0 >= j->n_heads)
				continue;
			if (h0 + ng > j->n_heads)
				ng = j->n_heads - h0;
			if (ng <= 0)
				continue;
			const uint16_t *k_slice	 = j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint16_t *v_slice	 = j->vl_base + ((size_t)kvh * j->kvh_stride);
			const float	   *qh_base	 = j->qf + ((size_t)h0 * j->head_dim);
			float		   *out_base = j->outf + ((size_t)h0 * j->head_dim);
			if (ng == 4)
				cpu_attention_flash_f16_llama_gqa4(k_slice, v_slice, j->hd_stride, qh_base,
												   out_base, j->head_dim, j->n_pos, j->scale);
			else if (ng == 2)
				cpu_attention_flash_f16_llama_gqa2(k_slice, v_slice, j->hd_stride, qh_base,
												   out_base, j->head_dim, j->n_pos, j->scale);
			else if (j->flash_attn)
				cpu_attention_flash_f16_llama(k_slice, v_slice, j->hd_stride, qh_base, out_base,
											  j->head_dim, j->n_pos, j->scale);
			else
				cpu_attention_decode_f16(k_slice, v_slice, j->hd_stride, qh_base, out_base,
										 j->head_dim, j->n_pos, j->n_heads, j->scale);
		}
		return;
	}
	float *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, j->n_pos);
	for (int h = begin; h < end; h++) {
		int kvh = h / j->n_groups;
		if (j->kv_quant == KV_QUANT_Q8_0) {
			const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride);
			if (j->flash_attn) {
				cpu_attn_gqa_flash_q8_0(k_slice, v_slice, j->hd_stride,
										j->qf + ((size_t)h * j->head_dim), 1, j->head_dim, j->n_pos,
										j->scale, j->outf + ((size_t)h * j->head_dim));
			} else {
				q8_preq qpq;
				prequantize_q8_0(j->qf + ((size_t)h * j->head_dim), j->head_dim, &qpq);
				cpu_attention_inner_q8_0(k_slice, v_slice, j->hd_stride, &qpq,
										 j->outf + ((size_t)h * j->head_dim), j->head_dim, j->n_pos,
										 j->scale, j->flash_attn, scores);
			}
		} else {
			const uint16_t *k_slice = j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint16_t *v_slice = j->vl_base + ((size_t)kvh * j->kvh_stride);
			if (j->decode_order) {
				if (j->flash_attn)
					cpu_attention_flash_f16_llama(
						k_slice, v_slice, j->hd_stride, j->qf + ((size_t)h * j->head_dim),
						j->outf + ((size_t)h * j->head_dim), j->head_dim, j->n_pos, j->scale);
				else
					cpu_attention_decode_f16(k_slice, v_slice, j->hd_stride,
											 j->qf + ((size_t)h * j->head_dim),
											 j->outf + ((size_t)h * j->head_dim), j->head_dim,
											 j->n_pos, j->n_heads, j->scale);
			} else {
				cpu_attention_inner((uint16_t *)k_slice, (uint16_t *)v_slice, j->hd_stride,
									j->qf + ((size_t)h * j->head_dim),
									j->outf + ((size_t)h * j->head_dim), j->head_dim, j->n_pos,
									j->scale, j->flash_attn, scores);
			}
		}
	}
}

status_code cpu_attention_impl(backend *self, const buffer *q, const buffer *k_cache,
							   const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							   int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							   int sliding_window, int n_kv_heads_active) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	if (n_active <= 0)
		return ERR_INVALID_ARG;

	int			 n_groups = (n_heads + n_active - 1) / n_active;
	const float *qf		  = (const float *)cpu_ptr(q);
	float		*outf	  = (float *)cpu_ptr(out);

	int hd_stride_elems = head_dim;

	int attn_start = 0;
	int n_pos	   = pos + 1;
	if (sliding_window > 0 && n_pos > sliding_window) {
		attn_start = n_pos - sliding_window;
		n_pos	   = sliding_window;
	}
	cpu_kv_window_to_slots(p, layer, &attn_start, &n_pos);

	int can_recurse = (tpool_current_tid() < 0);

	if (p->kv_quant == KV_QUANT_Q8_0) {
		size_t n_blocks	   = ((size_t)hd_stride_elems + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
		size_t elem_stride = n_blocks * KV_Q8_0_BLOCK_BYTES;
		size_t kvh_stride  = cpu_kv_layer_rows(p, layer, n_ctx) * elem_stride;

		size_t		   layer_stride = (size_t)n_kv_heads * kvh_stride;
		size_t		   layer_base	= cpu_kv_layer_base(p, layer, layer_stride, 1);
		const uint8_t *kl_base =
			(const uint8_t *)k_cache->handle + layer_base + ((size_t)attn_start * elem_stride);
		const uint8_t *vl_base =
			(const uint8_t *)v_cache->handle + layer_base + ((size_t)attn_start * elem_stride);

		if (can_recurse && p->pool && p->thread_scratch && n_heads > 1 &&
			(size_t)n_heads * (size_t)n_pos * (size_t)head_dim >= ATTN_POOL_MIN_WORK) {
			cpu_attn_job job = {.kl_base	= (const uint16_t *)kl_base,
								.vl_base	= (const uint16_t *)vl_base,
								.qf			= qf,
								.outf		= outf,
								.n_groups	= n_groups,
								.head_dim	= head_dim,
								.hd_stride	= (int)elem_stride,
								.n_pos		= n_pos,
								.flash_attn = flash_attn,
								.n_heads	= n_heads,
								.scale		= scale,
								.kvh_stride = kvh_stride,
								.p			= p,
								.group_kv	= n_groups > 1 && n_active >= tpool_n_threads(p->pool),
								.kv_quant	= KV_QUANT_Q8_0};
			tpool_parallel_for(p->pool, job.group_kv ? n_active : n_heads, 1,
							   cpu_attn_head_chunk_neon, &job);
			return OK;
		}

		float *scores = flash_attn ? NULL : cpu_grow_scores(p, -1, n_pos);
		for (int h = 0; h < n_heads; h++) {
			int			   kvh	   = h / n_groups;
			const uint8_t *k_slice = kl_base + ((size_t)kvh * kvh_stride);
			const uint8_t *v_slice = vl_base + ((size_t)kvh * kvh_stride);
			const float	  *qh	   = qf + ((size_t)h * head_dim);
			float		  *out_h   = outf + ((size_t)h * head_dim);
			q8_preq		   qpq;
			prequantize_q8_0(qh, head_dim, &qpq);
			cpu_attention_inner_q8_0(k_slice, v_slice, (int)elem_stride, &qpq, out_h, head_dim,
									 n_pos, scale, flash_attn, scores);
		}
		return OK;
	}

	int	   hd_stride  = hd_stride_elems;
	size_t kvh_stride = cpu_kv_layer_rows(p, layer, n_ctx) * hd_stride;

	size_t layer_stride = (size_t)n_kv_heads * kvh_stride;
	size_t layer_base	= cpu_kv_layer_base(p, layer, layer_stride, sizeof(uint16_t));

	uint16_t *kl_base = (uint16_t *)k_cache->handle + layer_base;
	uint16_t *vl_base = (uint16_t *)v_cache->handle + layer_base;
	kl_base += (size_t)attn_start * hd_stride;
	vl_base += (size_t)attn_start * hd_stride;

	if (can_recurse && p->pool && p->thread_scratch && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)head_dim >= ATTN_POOL_MIN_WORK) {
		const int	 nthreads = tpool_n_threads(p->pool);
		const int	 gh	 = n_groups >= 4 && n_active * ((n_groups + 3) / 4) >= nthreads ? 4 : 2;
		cpu_attn_job job = {.kl_base	  = kl_base,
							.vl_base	  = vl_base,
							.qf			  = qf,
							.outf		  = outf,
							.n_groups	  = n_groups,
							.head_dim	  = head_dim,
							.hd_stride	  = hd_stride,
							.n_pos		  = n_pos,
							.flash_attn	  = flash_attn,
							.n_heads	  = n_heads,
							.decode_order = 1,
							.group_kv	  = flash_attn && n_groups > 1,
							.scale		  = scale,
							.kvh_stride	  = kvh_stride,
							.p			  = p,
							.kv_quant	  = KV_QUANT_F16};
		const int	 n_group_tasks = (n_groups + gh - 1) / gh;
		tpool_parallel_for(p->pool, job.group_kv ? n_active * n_group_tasks : n_heads, 1,
						   cpu_attn_head_chunk_neon, &job);
		return OK;
	}

	float *scores = flash_attn ? NULL : cpu_grow_scores(p, -1, n_pos);
	for (int h = 0; h < n_heads; h++) {
		int		  kvh	  = h / n_groups;
		uint16_t *k_slice = kl_base + ((size_t)kvh * kvh_stride);
		uint16_t *v_slice = vl_base + ((size_t)kvh * kvh_stride);

		const float *qh	   = qf + ((size_t)h * head_dim);
		float		*out_h = outf + ((size_t)h * head_dim);
		if (p->kv_quant == KV_QUANT_F16) {
			if (flash_attn)
				cpu_attention_flash_f16_llama(k_slice, v_slice, hd_stride, qh, out_h, head_dim,
											  n_pos, scale);
			else
				cpu_attention_decode_f16(k_slice, v_slice, hd_stride, qh, out_h, head_dim, n_pos,
										 n_heads, scale);
		} else
			cpu_attention_inner(k_slice, v_slice, hd_stride, qh, out_h, head_dim, n_pos, scale,
								flash_attn, scores);
	}
	return OK;
}

static void cpu_attn_row_head(cpu_attn_batch_job *j, int row, int h, float *scores) {
	int pos		   = (int)j->pos_start + row;
	int win		   = (int)j->sliding_window;
	int n_pos	   = j->n_keys > 0 ? (int)j->n_keys : pos + 1;
	int attn_start = 0;
	if (win > 0 && n_pos > win) {
		attn_start = n_pos - win;
		n_pos	   = win;
	}
	cpu_kv_window_to_slots_base(j->kv_base, &attn_start, &n_pos);

	int			 kvh   = h / j->n_groups;
	const float *qh	   = j->qf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
	float		*out_h = j->outf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
	if (j->kv_f32) {
		const float *k_slice =
			j->klf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		const float *v_slice =
			j->vlf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		cpu_attention_inner_f32(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim, n_pos,
								j->scale, j->flash_attn, scores);
		return;
	}
	if (j->decode_order && j->p->kv_quant == KV_QUANT_F16) {
		const uint16_t *k16 =
			j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		const uint16_t *v16 =
			j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		if (j->flash_attn)
			cpu_attention_flash_f16_llama(k16, v16, j->hd_stride, qh, out_h, j->head_dim, n_pos,
										  j->scale);
		else
			cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim, n_pos,
									 j->n_heads, j->scale);
		return;
	}
	if (j->p->kv_quant == KV_QUANT_Q8_0) {
		const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride) +
								 ((size_t)attn_start * (size_t)j->hd_stride);
		const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride) +
								 ((size_t)attn_start * (size_t)j->hd_stride);
		q8_preq		   qpq;
		prequantize_q8_0(qh, j->head_dim, &qpq);
		cpu_attention_inner_q8_0(k_slice, v_slice, j->hd_stride, &qpq, out_h, j->head_dim, n_pos,
								 j->scale, j->flash_attn, scores);
	} else {
		const uint16_t *k_slice =
			j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		const uint16_t *v_slice =
			j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
		cpu_attention_inner((uint16_t *)k_slice, (uint16_t *)v_slice, j->hd_stride, qh, out_h,
							j->head_dim, n_pos, j->scale, j->flash_attn, scores);
	}
}

static void cpu_attn_row_group(cpu_attn_batch_job *j, int row, int kvh) {
	int pos		   = (int)j->pos_start + row;
	int win		   = (int)j->sliding_window;
	int n_pos	   = j->n_keys > 0 ? (int)j->n_keys : pos + 1;
	int attn_start = 0;
	if (win > 0 && n_pos > win) {
		attn_start = n_pos - win;
		n_pos	   = win;
	}
	cpu_kv_window_to_slots_base(j->kv_base, &attn_start, &n_pos);

	const float *qh =
		j->qf + (((size_t)row * j->n_heads) + (size_t)kvh * j->n_groups) * j->head_dim;
	float *out_h = j->outf + (((size_t)row * j->n_heads) + (size_t)kvh * j->n_groups) * j->head_dim;
	const uint16_t *k_slice =
		j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
	const uint16_t *v_slice =
		j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
	cpu_attention_decode_f16_gqa(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim, n_pos,
								 j->n_heads, j->n_groups, j->scale);
}

void cpu_attn_batch_chunk(int begin, int end, int tid, void *ctx) {
	cpu_attn_batch_job *j		= ctx;
	int					n_heads = (int)j->n_heads;
	int					m		= (int)j->m;
	if (j->group_kv) {
		int n_active = n_heads / (int)j->n_groups;
		for (int idx = begin; idx < end; idx++) {
			int row	 = idx / n_active;
			int kvh	 = idx % n_active;
			int head = kvh * (int)j->n_groups;
			if (row < m && head < n_heads)
				cpu_attn_row_group(j, row, kvh);
		}
		return;
	}
	int need_scores = (int)j->pos_start + m;
	if (j->kv_rows && (size_t)need_scores > j->kv_rows)
		need_scores = (int)j->kv_rows;
	float *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, need_scores);

	for (int idx = begin; idx < end; idx++) {
		int dispatch_row = idx / n_heads;
		int h			 = idx % n_heads;
		int row			 = j->bitrev_perm ? (int)j->bitrev_perm[dispatch_row] : dispatch_row;
		if (row < m)
			cpu_attn_row_head(j, row, h, scores);
	}
}

status_code cpu_attention_batch_impl(backend *self, const buffer *q, const buffer *k_cache,
									 const buffer *v_cache, buffer *out, int layer, int pos_start,
									 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									 int flash_attn, float scale, int sliding_window,
									 int n_kv_heads_active, int m) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	if (n_active <= 0)
		return ERR_INVALID_ARG;
	int n_groups = (n_heads + n_active - 1) / n_active;

	size_t			  rows = cpu_kv_layer_rows(p, layer, n_ctx);
	size_t			  base = p->kv_base_pos ? p->kv_base_pos[layer] : 0;
	cpu_kv_layer_view view =
		cpu_kv_layer_view_get(p, k_cache, v_cache, layer, n_kv_heads, head_dim, rows);

	int use_bitrev = (m >= ATTN_BITREV_MIN_M);
	int m_pow2	   = 1;
	while (m_pow2 < m)
		m_pow2 <<= 1;

	uint32_t *bitrev_perm = NULL;
	if (use_bitrev)
		bitrev_perm = cpu_bitrev_perm_get(p, m_pow2);

	int group_kv = 0;

	cpu_attn_batch_job job = {.kl_base		  = view.k_base,
							  .vl_base		  = view.v_base,
							  .qf			  = (const float *)cpu_ptr(q),
							  .outf			  = (float *)cpu_ptr(out),
							  .n_groups		  = n_groups,
							  .head_dim		  = head_dim,
							  .hd_stride	  = view.hd_stride,
							  .n_heads		  = n_heads,
							  .pos_start	  = pos_start,
							  .m			  = m,
							  .flash_attn	  = flash_attn,
							  .decode_order	  = 1,
							  .scale		  = scale,
							  .sliding_window = sliding_window,
							  .kvh_stride	  = view.kvh_stride,
							  .p			  = p,
							  .bitrev_perm	  = bitrev_perm,
							  .kv_rows		  = rows,
							  .kv_base		  = base,
							  .group_kv		  = group_kv};

	int total		= group_kv ? (n_active * m) : use_bitrev ? (n_heads * m_pow2) : (n_heads * m);
	int cur_tid		= tpool_current_tid();
	int can_recurse = (cur_tid < 0);
	if (can_recurse && p->pool && p->thread_scratch && total >= 2) {
		tpool_parallel_for(p->pool, total, 1, cpu_attn_batch_chunk, &job);
	} else {
		cpu_attn_batch_chunk(0, total, 0, &job);
	}

	return OK;
}

void cpu_add_inplace_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	float **pp				 = ctx;
	float *restrict xf		 = pp[0];
	const float *restrict yf = pp[1];
	int i					 = begin;
	int n					 = end;
	for (; i + 16 <= n; i += 16) {
		vst1q_f32(xf + i, vaddq_f32(vld1q_f32(xf + i), vld1q_f32(yf + i)));
		vst1q_f32(xf + i + 4, vaddq_f32(vld1q_f32(xf + i + 4), vld1q_f32(yf + i + 4)));
		vst1q_f32(xf + i + 8, vaddq_f32(vld1q_f32(xf + i + 8), vld1q_f32(yf + i + 8)));
		vst1q_f32(xf + i + 12, vaddq_f32(vld1q_f32(xf + i + 12), vld1q_f32(yf + i + 12)));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(xf + i, vaddq_f32(vld1q_f32(xf + i), vld1q_f32(yf + i)));
	for (; i < n; i++)
		xf[i] += yf[i];
}

void cpu_rmsnorm_add_batch_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_rmsnorm_add_batch_job *j	  = ctx;
	const int				   n	  = j->n;
	const float				  *w	  = j->w;
	const float				   oscale = j->out_scale;
	for (int row = begin; row < end; row++) {
		const float *xr = j->x + ((size_t)row * n);
		const float *rr = j->residual + ((size_t)row * n);
		float		*yr = j->y + ((size_t)row * n);

		double		ss		 = rmsnorm_sum_sq_neon(xr, n);
		float		scale	 = num_rms_scale(ss, n, j->eps);
		float32x4_t scale_v	 = vdupq_n_f32(scale);
		float32x4_t oscale_v = vdupq_n_f32(oscale);

		int i = 0;
		for (; i + 16 <= n; i += 16) {
			float32x4_t t0 = vmulq_f32(vld1q_f32(xr + i), scale_v);
			float32x4_t t1 = vmulq_f32(vld1q_f32(xr + i + 4), scale_v);
			float32x4_t t2 = vmulq_f32(vld1q_f32(xr + i + 8), scale_v);
			float32x4_t t3 = vmulq_f32(vld1q_f32(xr + i + 12), scale_v);
			t0 = vmulq_f32(vmlaq_f32(vld1q_f32(rr + i), t0, vld1q_f32(w + i)), oscale_v);
			t1 = vmulq_f32(vmlaq_f32(vld1q_f32(rr + i + 4), t1, vld1q_f32(w + i + 4)), oscale_v);
			t2 = vmulq_f32(vmlaq_f32(vld1q_f32(rr + i + 8), t2, vld1q_f32(w + i + 8)), oscale_v);
			t3 = vmulq_f32(vmlaq_f32(vld1q_f32(rr + i + 12), t3, vld1q_f32(w + i + 12)), oscale_v);
			vst1q_f32(yr + i, t0);
			vst1q_f32(yr + i + 4, t1);
			vst1q_f32(yr + i + 8, t2);
			vst1q_f32(yr + i + 12, t3);
		}
		for (; i + 4 <= n; i += 4) {
			float32x4_t t = vmulq_f32(vld1q_f32(xr + i), scale_v);
			vst1q_f32(yr + i,
					  vmulq_f32(vmlaq_f32(vld1q_f32(rr + i), t, vld1q_f32(w + i)), oscale_v));
		}
		for (; i < n; i++) {
			float nw = (xr[i] * scale) * w[i];
			__asm__ volatile("" : "+w"(nw));
			yr[i] = (rr[i] + nw) * oscale;
		}
	}
}

static void cpu_ffn_silu_chunk_neon(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_ffn_act_args *a		= ctx;
	const float *restrict g = a->g;
	const float *restrict u = a->u;
	float *restrict o		= a->o;
	int i					= begin;
	int n					= end;
	for (; i + 16 <= n; i += 16) {
		vst1q_f32(o + i, silu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
		vst1q_f32(o + i + 4, silu_mul_vec4(vld1q_f32(g + i + 4), vld1q_f32(u + i + 4)));
		vst1q_f32(o + i + 8, silu_mul_vec4(vld1q_f32(g + i + 8), vld1q_f32(u + i + 8)));
		vst1q_f32(o + i + 12, silu_mul_vec4(vld1q_f32(g + i + 12), vld1q_f32(u + i + 12)));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(o + i, silu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
	for (; i < n; i++) {
		float gv = g[i];
		o[i]	 = gv / (1.0f + num_expf(-gv)) * u[i];
	}
}

status_code cpu_ffn_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n) {
	cpu_priv		*p = self->priv;
	cpu_ffn_act_args a = {.g = cpu_ptr(gate), .u = cpu_ptr(up), .o = cpu_ptr(out)};
	cpu_run_batch_full(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, 2 * CPU_ELEMWISE_MIN_PER_THREAD,
					   cpu_ffn_silu_chunk_neon, &a);
	return OK;
}

static void cpu_ffn_gelu_chunk_neon(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_ffn_act_args *a		= ctx;
	const float *restrict g = a->g;
	const float *restrict u = a->u;
	float *restrict o		= a->o;
	int i					= begin;
	int n					= end;
	for (; i + 16 <= n; i += 16) {
		vst1q_f32(o + i, gelu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
		vst1q_f32(o + i + 4, gelu_mul_vec4(vld1q_f32(g + i + 4), vld1q_f32(u + i + 4)));
		vst1q_f32(o + i + 8, gelu_mul_vec4(vld1q_f32(g + i + 8), vld1q_f32(u + i + 8)));
		vst1q_f32(o + i + 12, gelu_mul_vec4(vld1q_f32(g + i + 12), vld1q_f32(u + i + 12)));
	}
	for (; i < n; i++) {
		o[i] = gelu_tanh(g[i]) * u[i];
	}
}

void cpu_ffn_down_act_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_ffn_down_act_args *a = ctx;
	const float *restrict g	 = a->g;
	const float *restrict u	 = a->u;
	float *restrict o		 = a->o;
	int i					 = begin;
	int n					 = end;
	if (a->activation == 1) {
		for (; i + 16 <= n; i += 16) {
			vst1q_f32(o + i, gelu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
			vst1q_f32(o + i + 4, gelu_mul_vec4(vld1q_f32(g + i + 4), vld1q_f32(u + i + 4)));
			vst1q_f32(o + i + 8, gelu_mul_vec4(vld1q_f32(g + i + 8), vld1q_f32(u + i + 8)));
			vst1q_f32(o + i + 12, gelu_mul_vec4(vld1q_f32(g + i + 12), vld1q_f32(u + i + 12)));
		}
		for (; i < n; i++) {
			o[i] = gelu_tanh(g[i]) * u[i];
		}
		return;
	}
	for (; i + 16 <= n; i += 16) {
		vst1q_f32(o + i, silu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
		vst1q_f32(o + i + 4, silu_mul_vec4(vld1q_f32(g + i + 4), vld1q_f32(u + i + 4)));
		vst1q_f32(o + i + 8, silu_mul_vec4(vld1q_f32(g + i + 8), vld1q_f32(u + i + 8)));
		vst1q_f32(o + i + 12, silu_mul_vec4(vld1q_f32(g + i + 12), vld1q_f32(u + i + 12)));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(o + i, silu_mul_vec4(vld1q_f32(g + i), vld1q_f32(u + i)));
	for (; i < n; i++) {
		float gv = g[i];
		o[i]	 = gv / (1.0f + num_expf(-gv)) * u[i];
	}
}

status_code cpu_ffn_activate_ex(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n, int activation) {
	cpu_priv		*p	= self->priv;
	cpu_ffn_act_args a	= {.g = cpu_ptr(gate), .u = cpu_ptr(up), .o = cpu_ptr(out)};
	tpool_chunk_fn	 fn = activation == 1 ? cpu_ffn_gelu_chunk_neon : cpu_ffn_silu_chunk_neon;
	if (p->pool && n >= 2 * CPU_ELEMWISE_MIN_PER_THREAD) {
		tpool_parallel_for(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, fn, &a);
	} else {
		fn(0, n, 0, &a);
	}
	return OK;
}

status_code cpu_ffn_activate_batch(backend *self, const buffer *gate, const buffer *up, buffer *out,
								   int n, int activation, int m) {
	cpu_priv		*p	   = self->priv;
	tpool_chunk_fn	 fn	   = (activation == 1) ? cpu_ffn_gelu_chunk_neon : cpu_ffn_silu_chunk_neon;
	cpu_ffn_act_args a	   = {.g = cpu_ptr(gate), .u = cpu_ptr(up), .o = cpu_ptr(out)};
	const size_t	 total = (size_t)m * (size_t)n;

	cpu_run_batch_full(p->pool, (int)total, CPU_ELEMWISE_MIN_PER_THREAD,
					   2 * CPU_ELEMWISE_MIN_PER_THREAD, fn, &a);
	return OK;
}

int32_t cpu_argmax_f32(const float *restrict logits, int vocab) {
	if (vocab <= 0)
		return 0;
	float32x4_t		best_v0 = vdupq_n_f32(-INFINITY);
	float32x4_t		best_v1 = vdupq_n_f32(-INFINITY);
	int32x4_t		best_i0 = vdupq_n_s32(0);
	int32x4_t		best_i1 = vdupq_n_s32(0);
	int32x4_t		idx0	= {0, 1, 2, 3};
	int32x4_t		idx1	= {4, 5, 6, 7};
	const int32x4_t stride	= vdupq_n_s32(8);
	int32_t			i		= 0;
	for (; i + 8 <= vocab; i += 8) {
		float32x4_t v0 = vld1q_f32(logits + i);
		float32x4_t v1 = vld1q_f32(logits + i + 4);
		uint32x4_t	m0 = vcgtq_f32(v0, best_v0);
		uint32x4_t	m1 = vcgtq_f32(v1, best_v1);
		best_v0		   = vbslq_f32(m0, v0, best_v0);
		best_v1		   = vbslq_f32(m1, v1, best_v1);
		best_i0		   = vbslq_s32(m0, idx0, best_i0);
		best_i1		   = vbslq_s32(m1, idx1, best_i1);
		idx0		   = vaddq_s32(idx0, stride);
		idx1		   = vaddq_s32(idx1, stride);
	}
	uint32x4_t	msel = vcgtq_f32(best_v1, best_v0);
	float32x4_t bv	 = vbslq_f32(msel, best_v1, best_v0);
	int32x4_t	bi	 = vbslq_s32(msel, best_i1, best_i0);
	float		vals[4];
	int32_t		idxs[4];
	vst1q_f32(vals, bv);
	vst1q_s32(idxs, bi);
	int	  best	= idxs[0];
	float bestv = vals[0];
	for (int k = 1; k < 4; k++) {
		if (vals[k] > bestv) {
			bestv = vals[k];
			best  = idxs[k];
		}
	}
	for (; i < vocab; i++) {
		if (logits[i] > bestv) {
			bestv = logits[i];
			best  = i;
		}
	}
	return best;
}

void cpu_mla_krot_one(const cpu_mla_krot_job *j, int t) {
	const float *slot		= j->layer_c + ((size_t)t * j->total_dim);
	const float *k_pe		= slot + j->kv_lora;
	const float *t_rope_cos = j->rope_cos_base + ((size_t)t * j->half_rope);
	const float *t_rope_sin = j->rope_sin_base + ((size_t)t * j->half_rope);
	float		*dst		= j->k_pe_rot_all + ((size_t)t * j->qk_rope);

	int jj = 0;
	for (; jj + 4 <= j->half_rope; jj += 4) {
		float32x4x2_t pa  = vld2q_f32(k_pe + 2 * jj);
		float32x4_t	  c	  = vld1q_f32(t_rope_cos + jj);
		float32x4_t	  s	  = vld1q_f32(t_rope_sin + jj);
		float32x4_t	  re  = vfmaq_f32(vnegq_f32(vmulq_f32(pa.val[1], s)), pa.val[0], c);
		float32x4_t	  im  = vfmaq_f32(vmulq_f32(pa.val[1], c), pa.val[0], s);
		float32x4x2_t out = {.val = {re, im}};
		vst2q_f32(dst + 2 * jj, out);
	}
	for (; jj < j->half_rope; jj++) {
		float c			  = t_rope_cos[jj];
		float s			  = t_rope_sin[jj];
		float a			  = k_pe[2 * jj];
		float b			  = k_pe[(2 * jj) + 1];
		dst[2 * jj]		  = fmaf(a, c, -(b * s));
		dst[(2 * jj) + 1] = fmaf(a, s, b * c);
	}
}

static inline tpool *cpu_pool_of(backend *self) {
	cpu_priv *p = self->priv;
	return p ? p->pool : NULL;
}

static status_code matmul_multi_vec(backend *self, const backend_weight *const *w, const float *x,
									float *const *y, const int *n, int k, int count) {
	if (!self->matmul_multi || count > MATMUL_MULTI_VEC_MAX) {
		for (int i = 0; i < count; i++) {
			status_code st = cpu_matmul_vec(self, w[i], x, y[i], n[i], k);
			if (st != OK)
				return st;
		}
		return OK;
	}

	buffer		  xb = buffer_host_view(self, (void *)x, (size_t)k * sizeof(float));
	buffer		  yb[MATMUL_MULTI_VEC_MAX];
	const buffer *wb[MATMUL_MULTI_VEC_MAX];
	buffer		 *yp[MATMUL_MULTI_VEC_MAX];
	uint32_t	  wt[MATMUL_MULTI_VEC_MAX];
	for (int i = 0; i < count; i++) {
		wb[i] = w[i]->buf;
		wt[i] = w[i]->type;
		yb[i] = buffer_host_view(self, y[i], (size_t)n[i] * sizeof(float));
		yp[i] = &yb[i];
	}
	status_code st = self->matmul_multi(self, wb, wt, &xb, yp, n, k, count);
	ensure_sync(self);
	if (st == OK)
		return OK;
	for (int i = 0; i < count; i++) {
		st = cpu_matmul_vec(self, w[i], x, y[i], n[i], k);
		if (st != OK)
			return st;
	}
	return OK;
}

static void rmsnorm_inplace_neon(float *x, const float *w, int n, float eps) {
	float inv = num_rms_scale(rmsnorm_sum_sq_neon(x, n), n, eps);
	if (!w) {
		scale_f32_vec(x, n, inv);
		return;
	}
	float32x4_t inv_v = vdupq_n_f32(inv);
	int			i	  = 0;
	for (; i + 4 <= n; i += 4)
		vst1q_f32(x + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), inv_v), vld1q_f32(w + i)));
	for (; i < n; i++)
		x[i] = x[i] * inv * w[i];
}

static inline void dot_rows4_f32(const float *x, const float *rows, size_t ld, int len,
								 float *out) {
	for (int c = 0; c < 4; c++)
		out[c] = dot_f32(x, rows + (size_t)c * ld, len);
}

status_code cpu_hc_final(backend *self, const hc_final_host_desc *d) {
	(void)self;
	const float32x4_t n_v = vdupq_n_f32((float)d->n_hc);
	int				  i	  = 0;
	for (; i + 4 <= d->dim; i += 4) {
		float32x4_t acc = vdupq_n_f32(0.0f);
		for (int h = 0; h < d->n_hc; h++)
			acc = vaddq_f32(acc, vld1q_f32(d->hc + (size_t)h * d->dim + i));
		vst1q_f32(d->x + i, vdivq_f32(acc, n_v));
	}
	for (; i < d->dim; i++) {
		float acc = 0.0f;
		for (int h = 0; h < d->n_hc; h++)
			acc += d->hc[(size_t)h * d->dim + i];
		d->x[i] = acc / (float)d->n_hc;
	}
	return OK;
}

status_code cpu_hc_post(backend *self, const hc_post_host_desc *d) {
	(void)self;
	const int	 hc	  = d->n_hc;
	const int	 dim  = d->dim;
	const float *post = d->coef;
	const float *comb = d->coef + hc;
	for (int dst_h = 0; dst_h < hc; dst_h++) {
		float			 *dst	 = d->hc_next + (size_t)dst_h * dim;
		const float32x4_t post_v = vdupq_n_f32(post[dst_h]);
		int				  i		 = 0;
		for (; i + 4 <= dim; i += 4) {
			float32x4_t acc = vmulq_f32(vld1q_f32(d->sub + i), post_v);
			for (int src_h = 0; src_h < hc; src_h++)
				acc = vfmaq_n_f32(acc, vld1q_f32(d->hc_cur + (size_t)src_h * dim + i),
								  comb[dst_h + src_h * hc]);
			vst1q_f32(dst + i, acc);
		}
		for (; i < dim; i++) {
			float acc = d->sub[i] * post[dst_h];
			for (int src_h = 0; src_h < hc; src_h++)
				acc = fmaf(d->hc_cur[(size_t)src_h * dim + i], comb[dst_h + src_h * hc], acc);
			dst[i] = acc;
		}
	}
	return OK;
}

static void hc_sinkhorn_neon(float comb[16], int iters, float eps) {
	const float32x4_t eps_v = vdupq_n_f32(eps);
	float32x4_t		  row[4];
	for (int src = 0; src < 4; src++) {
		float32x4_t v = vld1q_f32(comb + src * 4);
		float32x4_t e = vexpq_f32(vsubq_f32(v, vdupq_n_f32(vmaxvq_f32(v))));
		row[src]	  = vaddq_f32(vdivq_f32(e, vdupq_n_f32(vaddvq_f32(e))), eps_v);
	}
	for (int it = 0; it < iters; it++) {
		if (it > 0)
			for (int src = 0; src < 4; src++)
				row[src] = vdivq_f32(row[src], vdupq_n_f32(eps + vaddvq_f32(row[src])));
		float32x4_t col = vaddq_f32(eps_v, row[0]);
		col				= vaddq_f32(col, row[1]);
		col				= vaddq_f32(col, row[2]);
		col				= vaddq_f32(col, row[3]);
		for (int src = 0; src < 4; src++)
			row[src] = vdivq_f32(row[src], col);
	}
	for (int src = 0; src < 4; src++)
		vst1q_f32(comb + src * 4, row[src]);
}

status_code cpu_hc_pre(backend *self, const hc_pre_host_desc *d) {
	const int hc = d->n_hc, dim = d->dim, flat = hc * dim;
	if (hc != 4)
		return ERR_UNSUPPORTED;

	float *normed = d->ws;
	float *mixes  = normed + flat;
	float  inv	  = num_rms_scale(rmsnorm_sum_sq_neon(d->stream, flat), flat, d->norm_eps);
	scale_store_f32_vec(normed, d->stream, flat, inv);

	status_code st = cpu_matmul_vec(self, &d->fn, normed, mixes, hc_mix_dim(hc), flat);
	if (st != OK)
		return st;

	float pre[4];
	for (int h = 0; h < hc; h++) {
		pre[h]	   = sigmoidf(fmaf(mixes[h], d->scale[0], d->base[h])) + d->eps;
		d->coef[h] = 2.0f * sigmoidf(fmaf(mixes[hc + h], d->scale[1], d->base[hc + h]));
	}
	float *comb = d->coef + hc;
	for (int j = 0; j < hc * hc; j++)
		comb[j] = fmaf(mixes[2 * hc + j], d->scale[2], d->base[2 * hc + j]);
	hc_sinkhorn_neon(comb, d->sinkhorn_iters, d->eps);

	int i = 0;
	for (; i + 4 <= dim; i += 4) {
		float32x4_t acc = vdupq_n_f32(0.0f);
		for (int h = 0; h < hc; h++)
			acc = vfmaq_n_f32(acc, vld1q_f32(d->stream + (size_t)h * dim + i), pre[h]);
		vst1q_f32(d->x + i, acc);
	}
	for (; i < dim; i++) {
		float acc = 0.0f;
		for (int h = 0; h < hc; h++)
			acc = fmaf(pre[h], d->stream[(size_t)h * dim + i], acc);
		d->x[i] = acc;
	}
	return OK;
}

static void l2_normalize_heads_neon(float *x, int n_heads, int head_dim) {
	for (int h = 0; h < n_heads; h++) {
		float	   *v	  = x + (size_t)h * head_dim;
		float		inv	  = 1.0f / sqrtf(dot_f32(v, v, head_dim) + 1e-6f);
		float32x4_t inv_v = vdupq_n_f32(inv);
		int			i	  = 0;
		for (; i + 16 <= head_dim; i += 16) {
			vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), inv_v));
			vst1q_f32(v + i + 4, vmulq_f32(vld1q_f32(v + i + 4), inv_v));
			vst1q_f32(v + i + 8, vmulq_f32(vld1q_f32(v + i + 8), inv_v));
			vst1q_f32(v + i + 12, vmulq_f32(vld1q_f32(v + i + 12), inv_v));
		}
		for (; i + 4 <= head_dim; i += 4)
			vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), inv_v));
		for (; i < head_dim; i++)
			v[i] *= inv;
	}
}

static void causal_conv_silu_neon(float *state, const float *w, float *x, int channels,
								  int kernel) {
	cpu_causal_conv_silu(state, w, x, channels, kernel);
}

static void kda_heads_neon(int begin, int end, int tid, void *arg) {
	(void)tid;
	kda_job_neon *j		= arg;
	const int	  S		= j->head_dim;
	const float	  scale = 1.0f / sqrtf((float)S);
	float		  delta[512];
	float		  decay[512];
	for (int h = begin; h < end; h++) {
		float		*M	= j->state + (size_t)h * S * S;
		const float *qh = j->q + (size_t)h * S;
		const float *kh = j->k + (size_t)h * S;
		const float *vh = j->v + (size_t)h * S;
		const float *gh = j->g + (size_t)h * S;
		float		*oh = j->out + (size_t)h * S;
		float		 b	= j->beta[h];
		for (int i = 0; i < S; i++)
			decay[i] = num_expf(gh[i]);
		for (int r = 0; r < S; r++) {
			float *row = M + (size_t)r * S;
			int	   i   = 0;
			for (; i + 16 <= S; i += 16) {
				vst1q_f32(row + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(decay + i)));
				vst1q_f32(row + i + 4, vmulq_f32(vld1q_f32(row + i + 4), vld1q_f32(decay + i + 4)));
				vst1q_f32(row + i + 8, vmulq_f32(vld1q_f32(row + i + 8), vld1q_f32(decay + i + 8)));
				vst1q_f32(row + i + 12,
						  vmulq_f32(vld1q_f32(row + i + 12), vld1q_f32(decay + i + 12)));
			}
			for (; i + 4 <= S; i += 4)
				vst1q_f32(row + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(decay + i)));
			for (; i < S; i++)
				row[i] *= decay[i];
			delta[r] = (vh[r] - dot_f32(row, kh, S)) * b;
		}
		for (int r = 0; r < S; r++) {
			float *row = M + (size_t)r * S;
			float  d   = delta[r];
			int	   i   = 0;
			for (; i + 16 <= S; i += 16) {
				vst1q_f32(row + i, vfmaq_n_f32(vld1q_f32(row + i), vld1q_f32(kh + i), d));
				vst1q_f32(row + i + 4,
						  vfmaq_n_f32(vld1q_f32(row + i + 4), vld1q_f32(kh + i + 4), d));
				vst1q_f32(row + i + 8,
						  vfmaq_n_f32(vld1q_f32(row + i + 8), vld1q_f32(kh + i + 8), d));
				vst1q_f32(row + i + 12,
						  vfmaq_n_f32(vld1q_f32(row + i + 12), vld1q_f32(kh + i + 12), d));
			}
			for (; i + 4 <= S; i += 4)
				vst1q_f32(row + i, vfmaq_n_f32(vld1q_f32(row + i), vld1q_f32(kh + i), d));
			for (; i < S; i++)
				row[i] = fmaf(d, kh[i], row[i]);
			oh[r] = dot_f32(row, qh, S) * scale;
		}
	}
}

status_code cpu_kda(backend *self, const kda_host_desc *d) {
	const int dim = d->dim, H = d->n_heads, S = d->head_dim, D = H * S;
	const int K = d->conv_kernel, hist = K - 1;

	float *q	 = d->ws;
	float *k	 = q + D;
	float *v	 = k + D;
	float *g	 = v + D;
	float *o	 = g + D;
	float *g2	 = o + D;
	float *tmp_f = g2 + D;
	float *tmp_g = tmp_f + S;
	float *beta	 = tmp_g + S;

	const backend_weight *proj_w[6] = {&d->wq, &d->wk, &d->wv, &d->f_a, &d->g_a, &d->beta};
	float *const		  proj_y[6] = {q, k, v, tmp_f, tmp_g, beta};
	const int			  proj_n[6] = {D, D, D, S, S, H};
	status_code			  st		= matmul_multi_vec(self, proj_w, d->x, proj_y, proj_n, dim, 6);
	if (st != OK)
		return st;

	causal_conv_silu_neon(d->conv_state, d->conv_q, q, D, K);
	causal_conv_silu_neon(d->conv_state + (size_t)D * hist, d->conv_k, k, D, K);
	causal_conv_silu_neon(d->conv_state + (size_t)2 * D * hist, d->conv_v, v, D, K);
	l2_normalize_heads_neon(q, H, S);
	l2_normalize_heads_neon(k, H, S);

	st = cpu_matmul_vec(self, &d->f_b, tmp_f, g, D, S);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->g_b, tmp_g, g2, D, S);
	if (st != OK)
		return st;
	cpu_kda_gates(g, beta, d->dt_bias, d->ssm_a, H, S, d->gate_lower_bound);

	kda_job_neon job  = {d->state, q, k, v, g, beta, o, S};
	tpool		*pool = cpu_pool_of(self);
	if (pool && tpool_current_tid() < 0)
		tpool_parallel_for(pool, H, 1, kda_heads_neon, &job);
	else
		kda_heads_neon(0, H, -1, &job);

	for (int h = 0; h < H; h++) {
		float			 *oh	= o + (size_t)h * S;
		const float		 *g2h	= g2 + (size_t)h * S;
		const float		  inv	= num_rms_scale(rmsnorm_sum_sq_neon(oh, S), S, d->norm_eps);
		const float32x4_t inv_v = vdupq_n_f32(inv);
		int				  i		= 0;
		for (; i + 4 <= S; i += 4) {
			float32x4_t x = vmulq_f32(vld1q_f32(oh + i), inv_v);
			if (d->out_norm)
				x = vmulq_f32(x, vld1q_f32(d->out_norm + i));
			vst1q_f32(oh + i, vmulq_f32(x, vsigmoidq_f32(vld1q_f32(g2h + i))));
		}
		for (; i < S; i++) {
			float x = oh[i] * inv * (d->out_norm ? d->out_norm[i] : 1.0f);
			oh[i]	= x * sigmoidf(g2h[i]);
		}
	}
	return cpu_matmul_vec(self, &d->wo, o, d->out, dim, D);
}

static void mla_qabs_rows(int begin, int end, int tid, void *arg) {
	(void)tid;
	mla_qabs_job *j = arg;
	const int	  R = j->kv_lora, qk = j->qk_head;
	int			  idx = begin;
	while (idx < end) {
		const int h		= idx / R;
		const int r		= idx % R;
		int		  count = R - r < end - idx ? R - r : end - idx;
		if (count > 4)
			count = 4;
		const float *qh	  = j->q + (size_t)h * qk;
		const float *rows = j->k_b + ((size_t)h * R + r) * qk;
		float		 out[4];
		if (count == 4) {
			dot_rows4_f32(qh, rows, qk, qk, out);
		} else {
			for (int c = 0; c < count; c++)
				out[c] = dot_f32(qh, rows + (size_t)c * qk, qk);
		}
		for (int c = 0; c < count; c++)
			j->q_abs[(size_t)h * R + r + c] = out[c];
		idx += count;
	}
}

static void mla_attn_heads_neon(int begin, int end, int tid, void *arg) {
	mla_attn_job_neon *j	= arg;
	float			  *sc	= j->scratch + (size_t)(tid < 0 ? 0 : tid) * j->scratch_stride;
	float			  *lat	= sc + j->n_pos;
	cpu_mla_abs_args   args = {.q_abs	= j->q_abs,
							   .cache	= j->cache,
							   .v_b		= j->v_b,
							   .out		= j->out,
							   .kv_lora = (uint16_t)j->kv_lora,
							   .v_head	= (uint16_t)j->v_head,
							   .n_pos	= (uint32_t)j->n_pos,
							   .scale	= j->scale};
	for (int h = begin; h < end; h++)
		cpu_mla_abs_head(&args, h, sc, lat);
}

status_code cpu_mla_absorbed(backend *self, const mla_absorbed_host_desc *d) {
	const int dim = d->dim, H = d->n_heads, R = d->kv_lora;
	const int qk = d->qk_head, vh = d->v_head, ql = d->q_lora;
	const int n_pos			 = d->pos + 1;
	const int scratch_stride = n_pos + R;

	float *qa	 = d->ws;
	float *q	 = qa + ql;
	float *q_abs = q + (size_t)H * qk;
	float *kv	 = q_abs + (size_t)H * R;
	float *ho	 = kv + R;
	float *scr	 = ho + (size_t)H * vh;

	const backend_weight *down_w[2] = {&d->q_a, &d->kv_a};
	float *const		  down_y[2] = {qa, kv};
	const int			  down_n[2] = {ql, R};
	status_code			  st		= matmul_multi_vec(self, down_w, d->x, down_y, down_n, dim, 2);
	if (st != OK)
		return st;
	rmsnorm_inplace_neon(qa, d->q_a_norm, ql, d->norm_eps);
	st = cpu_matmul_vec(self, &d->q_b, qa, q, H * qk, ql);
	if (st != OK)
		return st;
	rmsnorm_inplace_neon(kv, d->kv_a_norm, R, d->norm_eps);
	memcpy(d->latent_cache + (size_t)d->pos * R, kv, (size_t)R * sizeof(float));

	tpool *pool		= cpu_pool_of(self);
	bool   parallel = pool && tpool_current_tid() < 0 && tpool_n_threads(pool) <= d->n_threads + 1;

	mla_qabs_job qabs_job = {q, d->k_b, q_abs, R, qk};
	if (parallel)
		tpool_parallel_for(pool, H * R, MLA_QABS_MIN_ROWS_PER_THREAD, mla_qabs_rows, &qabs_job);
	else
		mla_qabs_rows(0, H * R, -1, &qabs_job);

	mla_attn_job_neon attn_job = {.q_abs		  = q_abs,
								  .cache		  = d->latent_cache,
								  .v_b			  = d->v_b,
								  .out			  = ho,
								  .scratch		  = scr,
								  .n_pos		  = n_pos,
								  .kv_lora		  = R,
								  .v_head		  = vh,
								  .scratch_stride = scratch_stride,
								  .scale		  = 1.0f / sqrtf((float)qk)};
	if (parallel)
		tpool_parallel_for(pool, H, 1, mla_attn_heads_neon, &attn_job);
	else
		mla_attn_heads_neon(0, H, -1, &attn_job);

	return cpu_matmul_vec(self, &d->wo, ho, d->out, dim, H * vh);
}

static void detect_features_once(void) {
#if defined(__linux__)
	unsigned long hwcap	 = getauxval(AT_HWCAP);
	unsigned long hwcap2 = getauxval(AT_HWCAP2);
	g_features.neon		 = (hwcap & HWCAP_ASIMD) != 0;
	g_features.fma		 = (hwcap & HWCAP_ASIMD) != 0;
	g_features.fp16		 = (hwcap & HWCAP_ASIMDHP) != 0;
	g_features.fp16fml	 = (hwcap & HWCAP_ASIMDFHM) != 0;
	g_features.dotprod	 = (hwcap & HWCAP_ASIMDDP) != 0;
	g_features.sve		 = (hwcap & HWCAP_SVE) != 0;
	g_features.i8mm		 = (hwcap2 & HWCAP2_I8MM) != 0;
	g_features.bf16		 = (hwcap2 & HWCAP2_BF16) != 0;
#elif defined(__APPLE__)
	int	   value = 0;
	size_t len	 = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &len, NULL, 0) == 0)
		g_features.dotprod = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &len, NULL, 0) == 0)
		g_features.i8mm = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_SVE", &value, &len, NULL, 0) == 0)
		g_features.sve = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_FP16", &value, &len, NULL, 0) == 0)
		g_features.fp16 = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_FHM", &value, &len, NULL, 0) == 0)
		g_features.fp16fml = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_BF16", &value, &len, NULL, 0) == 0)
		g_features.bf16 = value != 0;
	g_features.neon = true;
	g_features.fma	= true;
#else
	g_features.neon = true;
	g_features.fma	= true;
#endif
}

const cpu_features *cpu_features_get(void) {
	pthread_once(&g_features_once, detect_features_once);
	return &g_features;
}

const char *cpu_arch_name(void) {
	return "aarch64";
}

static unsigned cpu_feature_mask(const cpu_features *f) {
	unsigned mask = 0;
	if (f->neon)
		mask |= CPU_FEATURE_NEON;
	if (f->fma)
		mask |= CPU_FEATURE_FMA;
	if (f->fp16)
		mask |= CPU_FEATURE_FP16;
	if (f->dotprod)
		mask |= CPU_FEATURE_DOTPROD;
	if (f->sve)
		mask |= CPU_FEATURE_SVE;
	if (f->i8mm)
		mask |= CPU_FEATURE_I8MM;
	return mask;
}

const char *cpu_variant_name(cpu_variant variant) {
	switch (variant) {
	case CPU_VARIANT_DOTPROD:
		return "dotprod";
	case CPU_VARIANT_SVE:
		return "sve";
	case CPU_VARIANT_I8MM:
		return "i8mm";
	default:
		return "base";
	}
}

bool cpu_variant_available(cpu_variant variant) {
	unsigned mask = cpu_feature_mask(cpu_features_get());
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		if (k_aarch64_features[i].variant == variant)
			return (mask & k_aarch64_features[i].need) == k_aarch64_features[i].need;
	}
	return variant == CPU_VARIANT_BASE;
}

cpu_variant cpu_variant_select(void) {
	unsigned mask = cpu_feature_mask(cpu_features_get());
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		const cpu_feature_desc *d = &k_aarch64_features[i];
		if (d->variant < CPU_VARIANT_COUNT && (mask & d->need) == d->need)
			return d->variant;
	}
	return CPU_VARIANT_BASE;
}

void detect_features(char *buf, size_t cap) {
	buf[0]					 = '\0';
	const cpu_features *f	 = cpu_features_get();
	unsigned			mask = cpu_feature_mask(f);
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		const cpu_feature_desc *d = &k_aarch64_features[i];
		if ((mask & d->need) == d->need)
			feat_add(buf, cap, d->name);
	}
	if (f->fp16fml)
		feat_add(buf, cap, "fp16fml");
	if (f->bf16)
		feat_add(buf, cap, "bf16");
}
static void shortconv_centered_neon(int begin, int end, int tid, void *ctx) {
	(void)tid;
	const shortconv_desc *j = ctx;
	for (int t = begin; t < end; t++) {
		const float *b	 = j->mixed + (size_t)t * j->in_stride;
		const float *c	 = b + j->dim;
		const float *x	 = c + j->dim;
		float		*out = j->out + (size_t)t * j->out_stride;
		int			 i	 = 0;
		for (; i + 4 <= j->dim; i += 4) {
			float32x4x3_t w	  = vld3q_f32(j->conv_w + 3 * (size_t)i);
			float32x4_t	  bx  = vmulq_f32(vld1q_f32(b + i), vld1q_f32(x + i));
			float32x4_t	  sum = vmulq_f32(bx, w.val[1]);
			if (t > 0) {
				float32x4_t prev =
					vmulq_f32(vld1q_f32(b + i - j->in_stride), vld1q_f32(x + i - j->in_stride));
				sum = vmlaq_f32(sum, prev, w.val[0]);
			}
			if (t + 1 < j->n_rows) {
				float32x4_t next =
					vmulq_f32(vld1q_f32(b + i + j->in_stride), vld1q_f32(x + i + j->in_stride));
				sum = vmlaq_f32(sum, next, w.val[2]);
			}
			vst1q_f32(out + i, vmulq_f32(vld1q_f32(c + i), sum));
		}
		for (; i < j->dim; i++) {
			const float *w	 = j->conv_w + 3 * (size_t)i;
			float		 sum = (b[i] * x[i]) * w[1];
			if (t > 0)
				sum += (b[i - j->in_stride] * x[i - j->in_stride]) * w[0];
			if (t + 1 < j->n_rows)
				sum += (b[i + j->in_stride] * x[i + j->in_stride]) * w[2];
			out[i] = c[i] * sum;
		}
	}
}

static status_code cpu_arch_init(backend *self, int device_index) {
	status_code st = cpu_init(self, device_index);
	if (st != OK)
		return st;
	cpu_priv *p					= self->priv;
	p->shortconv_centered_chunk = shortconv_centered_neon;
	p->matmul_packing			= cpu_q8_x4_packing_get();
	return OK;
}

void cpu_mla_krot_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	cpu_mla_krot_job *j = ctx;
	for (int t = begin; t < end; t++)
		cpu_mla_krot_one(j, t);
}

static void cpu_mla_precompute_k_pe_rot(cpu_priv *p, const float *layer_c, float *k_pe_rot_all,
										const float *rope_cos_base, const float *rope_sin_base,
										int total_dim, int kv_lora, int qk_rope, int half_rope,
										int n_pos, int layer) {
	cpu_mla_krot_job job = {.layer_c	   = layer_c,
							.k_pe_rot_all  = k_pe_rot_all,
							.rope_cos_base = rope_cos_base,
							.rope_sin_base = rope_sin_base,
							.total_dim	   = total_dim,
							.kv_lora	   = kv_lora,
							.qk_rope	   = qk_rope,
							.half_rope	   = half_rope};

	int cached_n_pos = p->mla_krot.n_pos_cached;
	int can_incr =
		(cached_n_pos == n_pos - 1) && (p->mla_krot.layer_cached == layer) &&
		(p->mla_krot.layer_c_cached == layer_c) && (p->mla_krot.total_dim_cached == total_dim) &&
		(p->mla_krot.kv_lora_cached == kv_lora) && (p->mla_krot.qk_rope_cached == qk_rope) &&
		(p->mla_krot.half_rope_cached == half_rope);
	if (can_incr && n_pos >= 1) {
		cpu_mla_krot_one(&job, n_pos - 1);
		p->mla_krot.n_pos_cached = n_pos;
		return;
	}

	if (p->pool && n_pos >= MLA_KROT_PARALLEL_MIN_POS) {
		tpool_parallel_for(p->pool, n_pos, 1, cpu_mla_krot_chunk, &job);
	} else {
		cpu_mla_krot_chunk(0, n_pos, 0, &job);
	}
	p->mla_krot.layer_c_cached	 = layer_c;
	p->mla_krot.layer_cached	 = layer;
	p->mla_krot.total_dim_cached = total_dim;
	p->mla_krot.kv_lora_cached	 = kv_lora;
	p->mla_krot.qk_rope_cached	 = qk_rope;
	p->mla_krot.half_rope_cached = half_rope;
	p->mla_krot.n_pos_cached	 = n_pos;
}

status_code cpu_attention_mla(backend *self, const buffer *q, const buffer *kv_cache,
							  const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
							  int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
							  int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
							  const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
							  float scale) {
	(void)k_b_type;
	(void)v_b_type;
	cpu_priv	*p			  = self->priv;
	int			 total_dim	  = kv_lora + qk_rope;
	const float *qf			  = (const float *)cpu_ptr(q);
	float		*outf		  = (float *)cpu_ptr(out);
	const float *cache		  = (const float *)cpu_ptr(kv_cache);
	const float *k_b		  = (const float *)cpu_ptr(k_b_w);
	const float *v_b		  = (const float *)cpu_ptr(v_b_w);
	size_t		 layer_stride = (size_t)total_dim * (size_t)n_ctx;
	const float *layer_c	  = cache + ((size_t)layer * layer_stride);

	int n_pos	  = pos + 1;
	int half_rope = qk_rope / 2;

	size_t		krot_need = (size_t)n_pos * qk_rope * sizeof(float);
	status_code grow_st	  = cpu_buf_grow((void **)&p->mla_krot.buf, &p->mla_krot.cap, krot_need, 1);
	if (grow_st != OK)
		return grow_st;
	float *k_pe_rot_all = p->mla_krot.buf;
	cpu_mla_precompute_k_pe_rot(p, layer_c, k_pe_rot_all, rope_cos_base, rope_sin_base, total_dim,
								kv_lora, qk_rope, half_rope, n_pos, layer);

	for (int i = 0; i < n_heads * v_head; i++)
		outf[i] = 0.0f;

	cpu_mla_job job = {.qf			  = qf,
					   .outf		  = outf,
					   .layer_c		  = layer_c,
					   .k_b			  = k_b,
					   .v_b			  = v_b,
					   .k_pe_rot_all  = k_pe_rot_all,
					   .rope_cos_base = rope_cos_base,
					   .rope_sin_base = rope_sin_base,
					   .qk_head		  = qk_head,
					   .qk_rope		  = qk_rope,
					   .qk_nope		  = qk_nope,
					   .v_head		  = v_head,
					   .kv_lora		  = kv_lora,
					   .n_pos		  = n_pos,
					   .half_rope	  = half_rope,
					   .pos			  = pos,
					   .scale		  = scale};

	if (p->pool && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)(qk_head + v_head) >= ATTN_POOL_MIN_WORK) {
		tpool_parallel_for(p->pool, n_heads, 1, cpu_attention_mla_head, &job);
	} else {
		cpu_attention_mla_head(0, n_heads, 0, &job);
	}

	return OK;
}

CPU_BACKEND_REGISTER("cpu", cpu_arch_ctor, 10, NULL, cpu_arch_init)

static inline float attn_dec_score_scalar(const float *restrict qh, const uint16_t *restrict kt,
										  int dim) {
	float32x4_t lo = vdupq_n_f32(0.0f);
	float32x4_t hi = vdupq_n_f32(0.0f);
	int			i  = 0;
	for (; i + 8 <= dim; i += 8) {
		float16x8_t kh = vld1q_f16((const float16_t *)(kt + i));
		lo			   = vfmaq_f32(lo, vld1q_f32(qh + i), vcvt_f32_f16(vget_low_f16(kh)));
		hi			   = vfmaq_f32(hi, vld1q_f32(qh + i + 4), vcvt_f32_f16(vget_high_f16(kh)));
	}
	float l[4], h[4];
	vst1q_f32(l, lo);
	vst1q_f32(h, hi);
	for (int j = 0; i < dim; i++, j++) {
		if (j < 4)
			l[j] = fmaf(qh[i], f16_to_f32(kt[i]), l[j]);
		else
			h[j - 4] = fmaf(qh[i], f16_to_f32(kt[i]), h[j - 4]);
	}
	float tlo = (l[0] + l[1]) + (l[2] + l[3]);
	float thi = (h[0] + h[1]) + (h[2] + h[3]);
	return tlo + thi;
}

static inline __attribute__((always_inline)) void
attn_dec_scores_scalar_x4(const float *restrict qh, const uint16_t *restrict k0,
						  const uint16_t *restrict k1, const uint16_t *restrict k2,
						  const uint16_t *restrict k3, int dim, float scale, float *restrict out) {
	float32x4_t lo[4], hi[4];
	for (int t = 0; t < 4; t++) {
		lo[t] = vdupq_n_f32(0.0f);
		hi[t] = vdupq_n_f32(0.0f);
	}
	const uint16_t *ks[4] = {k0, k1, k2, k3};
	int				i	  = 0;
	for (; i + 8 <= dim; i += 8) {
		const float32x4_t qa = vld1q_f32(qh + i);
		const float32x4_t qb = vld1q_f32(qh + i + 4);
		for (int t = 0; t < 4; t++) {
			const float16x8_t kh = vld1q_f16((const float16_t *)(ks[t] + i));
			lo[t]				 = vfmaq_f32(lo[t], qa, vcvt_f32_f16(vget_low_f16(kh)));
			hi[t]				 = vfmaq_f32(hi[t], qb, vcvt_f32_f16(vget_high_f16(kh)));
		}
	}
	for (int t = 0; t < 4; t++) {
		float l[4], h[4];
		vst1q_f32(l, lo[t]);
		vst1q_f32(h, hi[t]);
		for (int d = i, j = 0; d < dim; d++, j++) {
			if (j < 4)
				l[j] = fmaf(qh[d], f16_to_f32(ks[t][d]), l[j]);
			else
				h[j - 4] = fmaf(qh[d], f16_to_f32(ks[t][d]), h[j - 4]);
		}
		out[t] = ((l[0] + l[1]) + (l[2] + l[3])) + ((h[0] + h[1]) + (h[2] + h[3]));
		out[t] *= scale;
	}
}

static inline float attn_flash_dot_f16_chunk_neon(const float *q, const uint16_t *k, int n) {
	float32x4_t lane0 = vdupq_n_f32(0.0f);
	float32x4_t lane1 = vdupq_n_f32(0.0f);
	float32x4_t lane2 = vdupq_n_f32(0.0f);
	float32x4_t lane3 = vdupq_n_f32(0.0f);
	int			d	  = 0;
	for (; d + 16 <= n; d += 16) {
		const uint16x8_t  k0 = vld1q_u16(k + d);
		const uint16x8_t  k1 = vld1q_u16(k + d + 8);
		const float32x4_t f0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(k0)));
		const float32x4_t f1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(k0)));
		const float32x4_t f2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(k1)));
		const float32x4_t f3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(k1)));
		lane0				 = vfmaq_f32(lane0, vld1q_f32(q + d), f0);
		lane1				 = vfmaq_f32(lane1, vld1q_f32(q + d + 4), f1);
		lane2				 = vfmaq_f32(lane2, vld1q_f32(q + d + 8), f2);
		lane3				 = vfmaq_f32(lane3, vld1q_f32(q + d + 12), f3);
	}
	if (d < n) {
		_Alignas(16) float lane[16];
		vst1q_f32(lane, lane0);
		vst1q_f32(lane + 4, lane1);
		vst1q_f32(lane + 8, lane2);
		vst1q_f32(lane + 12, lane3);
		for (; d < n; d++) {
			float *p = &lane[d & 15];
			*p		 = fmaf(q[d], f16_to_f32(k[d]), *p);
		}
		for (int step = 8; step >= 4; step >>= 1)
			for (int l = 0; l < step; l++)
				lane[l] += lane[l + step];
		return (lane[0] + lane[1]) + (lane[2] + lane[3]);
	}
	lane0 = vaddq_f32(lane0, lane2);
	lane1 = vaddq_f32(lane1, lane3);
	lane0 = vaddq_f32(lane0, lane1);
	_Alignas(16) float lane[4];
	vst1q_f32(lane, lane0);
	return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

static float attn_flash_dot_f16_f32_neon(const float *q, const uint16_t *k, int n) {
	double sumf = 0.0;
	int	   i	= 0;
	for (; i + 64 <= n; i += 64)
		sumf += (double)attn_flash_dot_f16_chunk_neon(q + i, k + i, 64);
	if (i < n)
		sumf += (double)attn_flash_dot_f16_chunk_neon(q + i, k + i, n - i);
	return (float)sumf;
}

static inline __attribute__((always_inline)) void
attn_flash_dot_f16_scores_x2(const float *restrict q, const uint16_t *restrict k0,
							 const uint16_t *restrict k1, int n, float scale, float *restrict out) {
	double sumf0 = 0.0, sumf1 = 0.0;
	int	   i = 0;
	for (; i + 64 <= n; i += 64) {
		float32x4_t l00 = vdupq_n_f32(0.0f), l01 = l00, l02 = l00, l03 = l00;
		float32x4_t l10 = l00, l11 = l00, l12 = l00, l13 = l00;
		for (int d = 0; d < 64; d += 16) {
			const float32x4_t q0 = vld1q_f32(q + i + d);
			const float32x4_t q1 = vld1q_f32(q + i + d + 4);
			const float32x4_t q2 = vld1q_f32(q + i + d + 8);
			const float32x4_t q3 = vld1q_f32(q + i + d + 12);
			const uint16x8_t  a0 = vld1q_u16(k0 + i + d);
			const uint16x8_t  a1 = vld1q_u16(k0 + i + d + 8);
			l00 = vfmaq_f32(l00, q0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(a0))));
			l01 = vfmaq_f32(l01, q1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(a0))));
			l02 = vfmaq_f32(l02, q2, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(a1))));
			l03 = vfmaq_f32(l03, q3, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(a1))));
			const uint16x8_t b0 = vld1q_u16(k1 + i + d);
			const uint16x8_t b1 = vld1q_u16(k1 + i + d + 8);
			l10 = vfmaq_f32(l10, q0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(b0))));
			l11 = vfmaq_f32(l11, q1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(b0))));
			l12 = vfmaq_f32(l12, q2, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(b1))));
			l13 = vfmaq_f32(l13, q3, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(b1))));
		}
		float32x4_t		   r0 = vaddq_f32(vaddq_f32(l00, l02), vaddq_f32(l01, l03));
		float32x4_t		   r1 = vaddq_f32(vaddq_f32(l10, l12), vaddq_f32(l11, l13));
		_Alignas(16) float lane0[4], lane1[4];
		vst1q_f32(lane0, r0);
		vst1q_f32(lane1, r1);
		sumf0 += (double)((lane0[0] + lane0[1]) + (lane0[2] + lane0[3]));
		sumf1 += (double)((lane1[0] + lane1[1]) + (lane1[2] + lane1[3]));
	}
	if (i < n) {
		sumf0 += (double)attn_flash_dot_f16_chunk_neon(q + i, k0 + i, n - i);
		sumf1 += (double)attn_flash_dot_f16_chunk_neon(q + i, k1 + i, n - i);
	}
	out[0] = (float)sumf0 * scale;
	out[1] = (float)sumf1 * scale;
}

static inline void attn_flash_dot_f16_heads2(const float *q0, const float *q1, const uint16_t *ka,
											 const uint16_t *kb, int n, float scale, float *out) {
	double s0a = 0.0, s1a = 0.0, s0b = 0.0, s1b = 0.0;
	int	   i = 0;
	for (; i + 64 <= n; i += 64) {
		float32x4_t		a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
		float32x4_t		b0 = a0, b1 = a0, b2 = a0, b3 = a0;
		float32x4_t		c0 = a0, c1 = a0, c2 = a0, c3 = a0;
		float32x4_t		d0 = a0, d1 = a0, d2 = a0, d3 = a0;
		const float	   *pa	= q0 + i;
		const float	   *pb	= q1 + i;
		const uint16_t *pka = ka + i;
		const uint16_t *pkb = kb + i;
#pragma GCC unroll 1
		for (int j = 0; j < 4; j++) {
			const float32x4x4_t qa = vld1q_f32_x4(pa);
			const float32x4x4_t qb = vld1q_f32_x4(pb);
			uint16x8_t			ka0, ka1;
			__asm__("ldp %q0, %q1, [%2]" : "=w"(ka0), "=w"(ka1) : "r"(pka));
			const float32x4_t f0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(ka0)));
			const float32x4_t f1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(ka0)));
			const float32x4_t f2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(ka1)));
			const float32x4_t f3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(ka1)));
			a0					 = vfmaq_f32(a0, qa.val[0], f0);
			a1					 = vfmaq_f32(a1, qa.val[1], f1);
			a2					 = vfmaq_f32(a2, qa.val[2], f2);
			a3					 = vfmaq_f32(a3, qa.val[3], f3);
			b0					 = vfmaq_f32(b0, qb.val[0], f0);
			b1					 = vfmaq_f32(b1, qb.val[1], f1);
			b2					 = vfmaq_f32(b2, qb.val[2], f2);
			b3					 = vfmaq_f32(b3, qb.val[3], f3);
			uint16x8_t kb0, kb1;
			__asm__("ldp %q0, %q1, [%2]" : "=w"(kb0), "=w"(kb1) : "r"(pkb));
			const float32x4_t g0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(kb0)));
			const float32x4_t g1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(kb0)));
			const float32x4_t g2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(kb1)));
			const float32x4_t g3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(kb1)));
			c0					 = vfmaq_f32(c0, qa.val[0], g0);
			c1					 = vfmaq_f32(c1, qa.val[1], g1);
			c2					 = vfmaq_f32(c2, qa.val[2], g2);
			c3					 = vfmaq_f32(c3, qa.val[3], g3);
			d0					 = vfmaq_f32(d0, qb.val[0], g0);
			d1					 = vfmaq_f32(d1, qb.val[1], g1);
			d2					 = vfmaq_f32(d2, qb.val[2], g2);
			d3					 = vfmaq_f32(d3, qb.val[3], g3);
			pa += 16;
			pb += 16;
			pka += 16;
			pkb += 16;
		}
		s0a += (double)vaddvq_f32(vaddq_f32(vaddq_f32(a0, a2), vaddq_f32(a1, a3)));
		s1a += (double)vaddvq_f32(vaddq_f32(vaddq_f32(b0, b2), vaddq_f32(b1, b3)));
		s0b += (double)vaddvq_f32(vaddq_f32(vaddq_f32(c0, c2), vaddq_f32(c1, c3)));
		s1b += (double)vaddvq_f32(vaddq_f32(vaddq_f32(d0, d2), vaddq_f32(d1, d3)));
	}
	if (i < n) {
		s0a += (double)attn_flash_dot_f16_chunk_neon(q0 + i, ka + i, n - i);
		s1a += (double)attn_flash_dot_f16_chunk_neon(q1 + i, ka + i, n - i);
		s0b += (double)attn_flash_dot_f16_chunk_neon(q0 + i, kb + i, n - i);
		s1b += (double)attn_flash_dot_f16_chunk_neon(q1 + i, kb + i, n - i);
	}
	out[0] = (float)s0a * scale;
	out[1] = (float)s1a * scale;
	out[2] = (float)s0b * scale;
	out[3] = (float)s1b * scale;
}

static void cpu_attention_flash_f16_llama_gqa2(const uint16_t *k_slice, const uint16_t *v_slice,
											   int kv_stride, const float *qh, float *out_h,
											   int head_dim, int n_pos, float scale) {
	static _Thread_local float *scratch = NULL;
	static _Thread_local int	cap		= 0;
	const int					need	= 4 * n_pos + (n_pos + 3) / 4;
	if (!scratch || cap < need) {
		float *grown = xrealloc(scratch, (size_t)need * sizeof(float));
		if (!scratch)
			tlocal_register((void **)&scratch);
		scratch = grown;
		cap		= need;
	}
	float		*ms	 = scratch;
	float		*vs	 = ms + 2 * n_pos;
	uint8_t		*upd = (uint8_t *)(vs + 2 * n_pos);
	const float *q0	 = qh;
	const float *q1	 = qh + head_dim;
	float		 M0 = -INFINITY, M1 = -INFINITY, S0 = 0.0f, S1 = 0.0f;
	for (int t = 0; t < n_pos;) {
		const int		   nt = n_pos - t >= 2 ? 2 : 1;
		const uint16_t	  *ka = k_slice + ((size_t)t * kv_stride);
		const uint16_t	  *kb = nt == 2 ? ka + kv_stride : ka;
		_Alignas(16) float sc[4];
		attn_flash_dot_f16_heads2(q0, q1, ka, kb, head_dim, scale, sc);
		for (int tt = 0; tt < nt; tt++) {
			const int	ti	 = t + tt;
			const float sc0	 = sc[2 * tt];
			const float sc1	 = sc[2 * tt + 1];
			uint8_t		any	 = 0;
			float		old0 = M0, ms_0 = 1.0f, vs_0 = 1.0f;
			if (sc0 > M0) {
				M0	 = sc0;
				ms_0 = expf(old0 - M0);
				any	 = 1;
			} else {
				vs_0 = expf(sc0 - M0);
			}
			ms[ti * 2] = ms_0;
			vs[ti * 2] = vs_0;
			S0		   = fmaf(S0, ms_0, vs_0);
			float old1 = M1, ms_1 = 1.0f, vs_1 = 1.0f;
			if (sc1 > M1) {
				M1	 = sc1;
				ms_1 = expf(old1 - M1);
				any	 = 1;
			} else {
				vs_1 = expf(sc1 - M1);
			}
			ms[ti * 2 + 1] = ms_1;
			vs[ti * 2 + 1] = vs_1;
			S1			   = fmaf(S1, ms_1, vs_1);
			upd[ti]		   = any;
		}
		t += nt;
	}
	const float sinv0 = S0 == 0.0f ? 0.0f : 1.0f / S0;
	const float sinv1 = S1 == 0.0f ? 0.0f : 1.0f / S1;
	int			d0	  = 0;
	for (; d0 + 32 <= head_dim; d0 += 32) {
		float32x4_t		a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
		float32x4_t		a4 = a0, a5 = a0, a6 = a0, a7 = a0;
		float32x4_t		b0 = a0, b1 = a0, b2 = a0, b3 = a0;
		float32x4_t		b4 = a0, b5 = a0, b6 = a0, b7 = a0;
		const uint16_t *vp = v_slice + d0;
		uint16x8_t		r0 = vdupq_n_u16(0), r1 = r0, r2 = r0, r3 = r0;
		if (n_pos > 0) {
			r0 = vld1q_u16(vp);
			r1 = vld1q_u16(vp + 8);
			r2 = vld1q_u16(vp + 16);
			r3 = vld1q_u16(vp + 24);
		}
		for (int t = 0; t < n_pos; t++) {
			if (upd[t]) {
				const float32x2_t m = vld1_f32(ms + t * 2);
				a0					= vmulq_lane_f32(a0, m, 0);
				a1					= vmulq_lane_f32(a1, m, 0);
				a2					= vmulq_lane_f32(a2, m, 0);
				a3					= vmulq_lane_f32(a3, m, 0);
				a4					= vmulq_lane_f32(a4, m, 0);
				a5					= vmulq_lane_f32(a5, m, 0);
				a6					= vmulq_lane_f32(a6, m, 0);
				a7					= vmulq_lane_f32(a7, m, 0);
				b0					= vmulq_lane_f32(b0, m, 1);
				b1					= vmulq_lane_f32(b1, m, 1);
				b2					= vmulq_lane_f32(b2, m, 1);
				b3					= vmulq_lane_f32(b3, m, 1);
				b4					= vmulq_lane_f32(b4, m, 1);
				b5					= vmulq_lane_f32(b5, m, 1);
				b6					= vmulq_lane_f32(b6, m, 1);
				b7					= vmulq_lane_f32(b7, m, 1);
			}
			const float32x2_t vw	= vld1_f32(vs + t * 2);
			const float		  v_0	= vget_lane_f32(vw, 0);
			const float		  v_1	= vget_lane_f32(vw, 1);
			const uint16_t	 *vnext = vp + (t + 1 < n_pos ? kv_stride : 0);
			const uint16x8_t  n0	= vld1q_u16(vnext);
			const uint16x8_t  n1	= vld1q_u16(vnext + 8);
			const uint16x8_t  n2	= vld1q_u16(vnext + 16);
			const uint16x8_t  n3	= vld1q_u16(vnext + 24);
			const float32x4_t f0	= vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r0)));
			const float32x4_t f1	= vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r0)));
			a0						= vfmaq_n_f32(a0, f0, v_0);
			a1						= vfmaq_n_f32(a1, f1, v_0);
			b0						= vfmaq_n_f32(b0, f0, v_1);
			b1						= vfmaq_n_f32(b1, f1, v_1);
			const float32x4_t f2	= vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r1)));
			const float32x4_t f3	= vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r1)));
			a2						= vfmaq_n_f32(a2, f2, v_0);
			a3						= vfmaq_n_f32(a3, f3, v_0);
			b2						= vfmaq_n_f32(b2, f2, v_1);
			b3						= vfmaq_n_f32(b3, f3, v_1);
			const float32x4_t f4	= vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r2)));
			const float32x4_t f5	= vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r2)));
			a4						= vfmaq_n_f32(a4, f4, v_0);
			a5						= vfmaq_n_f32(a5, f5, v_0);
			b4						= vfmaq_n_f32(b4, f4, v_1);
			b5						= vfmaq_n_f32(b5, f5, v_1);
			const float32x4_t f6	= vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r3)));
			const float32x4_t f7	= vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r3)));
			a6						= vfmaq_n_f32(a6, f6, v_0);
			a7						= vfmaq_n_f32(a7, f7, v_0);
			b6						= vfmaq_n_f32(b6, f6, v_1);
			b7						= vfmaq_n_f32(b7, f7, v_1);
			r0						= n0;
			r1						= n1;
			r2						= n2;
			r3						= n3;
			vp						= vnext;
		}
		const float32x4_t s0 = vdupq_n_f32(sinv0);
		const float32x4_t s1 = vdupq_n_f32(sinv1);
		float			 *o	 = out_h + d0;
		vst1q_f32(o + 0, vmulq_f32(a0, s0));
		vst1q_f32(o + 4, vmulq_f32(a1, s0));
		vst1q_f32(o + 8, vmulq_f32(a2, s0));
		vst1q_f32(o + 12, vmulq_f32(a3, s0));
		vst1q_f32(o + 16, vmulq_f32(a4, s0));
		vst1q_f32(o + 20, vmulq_f32(a5, s0));
		vst1q_f32(o + 24, vmulq_f32(a6, s0));
		vst1q_f32(o + 28, vmulq_f32(a7, s0));
		float *o1 = out_h + head_dim + d0;
		vst1q_f32(o1 + 0, vmulq_f32(b0, s1));
		vst1q_f32(o1 + 4, vmulq_f32(b1, s1));
		vst1q_f32(o1 + 8, vmulq_f32(b2, s1));
		vst1q_f32(o1 + 12, vmulq_f32(b3, s1));
		vst1q_f32(o1 + 16, vmulq_f32(b4, s1));
		vst1q_f32(o1 + 20, vmulq_f32(b5, s1));
		vst1q_f32(o1 + 24, vmulq_f32(b6, s1));
		vst1q_f32(o1 + 28, vmulq_f32(b7, s1));
	}
	for (; d0 < head_dim; d0++) {
		float acc0 = 0.0f, acc1 = 0.0f;
		for (int t = 0; t < n_pos; t++) {
			if (upd[t]) {
				acc0 *= ms[t * 2];
				acc1 *= ms[t * 2 + 1];
			}
			const float vv = f16_to_f32(v_slice[((size_t)t * kv_stride) + d0]);
			acc0		   = fmaf(vv, vs[t * 2], acc0);
			acc1		   = fmaf(vv, vs[t * 2 + 1], acc1);
		}
		out_h[d0]			 = acc0 * sinv0;
		out_h[head_dim + d0] = acc1 * sinv1;
	}
}

static void cpu_attention_flash_f16_llama_gqa4(const uint16_t *k_slice, const uint16_t *v_slice,
											   int kv_stride, const float *qh, float *out_h,
											   int head_dim, int n_pos, float scale) {
	static _Thread_local float *scratch	   = NULL;
	static _Thread_local int	cap		   = 0;
	const int					n_blocks   = (head_dim + 15) / 16;
	const int					acc_floats = n_blocks * 64;
	const int					need	   = 8 * n_pos + acc_floats + (n_pos + 3) / 4;
	if (!scratch || cap < need) {
		float *grown = xrealloc(scratch, (size_t)need * sizeof(float));
		if (!scratch)
			tlocal_register((void **)&scratch);
		scratch = grown;
		cap		= need;
	}
	float	*ms	 = scratch;
	float	*vs	 = ms + 4 * n_pos;
	float	*acc = vs + 4 * n_pos;
	uint8_t *upd = (uint8_t *)(acc + acc_floats);
	memset(acc, 0, (size_t)acc_floats * sizeof(float));
	const float *q0 = qh;
	const float *q1 = qh + head_dim;
	const float *q2 = qh + 2 * head_dim;
	const float *q3 = qh + 3 * head_dim;
	float		 M0 = -INFINITY, M1 = -INFINITY, M2 = -INFINITY, M3 = -INFINITY;
	float		 S0 = 0.0f, S1 = 0.0f, S2 = 0.0f, S3 = 0.0f;
	for (int t = 0; t < n_pos;) {
		const int		   nt = n_pos - t >= 2 ? 2 : 1;
		const uint16_t	  *ka = k_slice + ((size_t)t * kv_stride);
		const uint16_t	  *kb = nt == 2 ? ka + kv_stride : ka;
		_Alignas(16) float sc01[4], sc23[4];
		attn_flash_dot_f16_heads2(q0, q1, ka, kb, head_dim, scale, sc01);
		attn_flash_dot_f16_heads2(q2, q3, ka, kb, head_dim, scale, sc23);
		for (int tt = 0; tt < nt; tt++) {
			const int	  ti  = t + tt;
			const float	  sc0 = sc01[2 * tt], sc1 = sc01[2 * tt + 1];
			const float	  sc2 = sc23[2 * tt], sc3 = sc23[2 * tt + 1];
			const float	  d0 = sc0 - M0, d1 = sc1 - M1, d2 = sc2 - M2, d3 = sc3 - M3;
			const uint8_t g0 = sc0 > M0, g1 = sc1 > M1, g2 = sc2 > M2, g3 = sc3 > M3;
			ms[ti * 4]	   = g0 ? -d0 : d0;
			ms[ti * 4 + 1] = g1 ? -d1 : d1;
			ms[ti * 4 + 2] = g2 ? -d2 : d2;
			ms[ti * 4 + 3] = g3 ? -d3 : d3;
			if (g0)
				M0 = sc0;
			if (g1)
				M1 = sc1;
			if (g2)
				M2 = sc2;
			if (g3)
				M3 = sc3;
			upd[ti] = (uint8_t)(g0 | (g1 << 1) | (g2 << 2) | (g3 << 3));
		}
		t += nt;
	}
	int ei = 0;
	for (; ei + 4 <= n_pos * 4; ei += 4) {
		const float a0 = ms[ei], a1 = ms[ei + 1], a2 = ms[ei + 2], a3 = ms[ei + 3];
		const float e0 = expf(a0), e1 = expf(a1), e2 = expf(a2), e3 = expf(a3);
		ms[ei]	   = e0;
		ms[ei + 1] = e1;
		ms[ei + 2] = e2;
		ms[ei + 3] = e3;
	}
	for (; ei < n_pos * 4; ei++)
		ms[ei] = expf(ms[ei]);
	for (int t = 0; t < n_pos; t++) {
		const uint8_t fl = upd[t];
		const float	  e0 = ms[t * 4], e1 = ms[t * 4 + 1];
		const float	  e2 = ms[t * 4 + 2], e3 = ms[t * 4 + 3];
		const float	  m0 = (fl & 1) ? e0 : 1.0f, v0 = (fl & 1) ? 1.0f : e0;
		const float	  m1 = (fl & 2) ? e1 : 1.0f, v1 = (fl & 2) ? 1.0f : e1;
		const float	  m2 = (fl & 4) ? e2 : 1.0f, v2 = (fl & 4) ? 1.0f : e2;
		const float	  m3 = (fl & 8) ? e3 : 1.0f, v3 = (fl & 8) ? 1.0f : e3;
		ms[t * 4]	  = m0;
		vs[t * 4]	  = v0;
		ms[t * 4 + 1] = m1;
		vs[t * 4 + 1] = v1;
		ms[t * 4 + 2] = m2;
		vs[t * 4 + 2] = v2;
		ms[t * 4 + 3] = m3;
		vs[t * 4 + 3] = v3;
		S0			  = fmaf(S0, m0, v0);
		S1			  = fmaf(S1, m1, v1);
		S2			  = fmaf(S2, m2, v2);
		S3			  = fmaf(S3, m3, v3);
	}
	const float sinv0		 = S0 == 0.0f ? 0.0f : 1.0f / S0;
	const float sinv1		 = S1 == 0.0f ? 0.0f : 1.0f / S1;
	const float sinv2		 = S2 == 0.0f ? 0.0f : 1.0f / S2;
	const float sinv3		 = S3 == 0.0f ? 0.0f : 1.0f / S3;
	const int	n_vec_blocks = head_dim / 16;
	for (int tile = 0; tile < n_pos; tile += 256) {
		const int tile_end = n_pos - tile > 256 ? tile + 256 : n_pos;
		for (int b = 0; b < n_vec_blocks; b++) {
			const int	d0 = b * 16;
			float	   *ab = acc + (size_t)b * 64;
			float32x4_t a0, a1, a2, a3, b0, b1, b2, b3;
			float32x4_t c0, c1, c2, c3, d0v, d1v, d2v, d3v;
			if (tile == 0) {
				a0	= vdupq_n_f32(0.0f);
				a1	= a0;
				a2	= a0;
				a3	= a0;
				b0	= a0;
				b1	= a0;
				b2	= a0;
				b3	= a0;
				c0	= a0;
				c1	= a0;
				c2	= a0;
				c3	= a0;
				d0v = a0;
				d1v = a0;
				d2v = a0;
				d3v = a0;
			} else {
				a0	= vld1q_f32(ab + 0);
				a1	= vld1q_f32(ab + 4);
				a2	= vld1q_f32(ab + 8);
				a3	= vld1q_f32(ab + 12);
				b0	= vld1q_f32(ab + 16);
				b1	= vld1q_f32(ab + 20);
				b2	= vld1q_f32(ab + 24);
				b3	= vld1q_f32(ab + 28);
				c0	= vld1q_f32(ab + 32);
				c1	= vld1q_f32(ab + 36);
				c2	= vld1q_f32(ab + 40);
				c3	= vld1q_f32(ab + 44);
				d0v = vld1q_f32(ab + 48);
				d1v = vld1q_f32(ab + 52);
				d2v = vld1q_f32(ab + 56);
				d3v = vld1q_f32(ab + 60);
			}
			const uint16_t *vp = v_slice + (size_t)tile * kv_stride + d0;
			uint16x8_t		r0 = vld1q_u16(vp);
			uint16x8_t		r1 = vld1q_u16(vp + 8);
			float32x4_t		vw = vld1q_f32(vs + tile * 4);
			for (int t = tile; t < tile_end; t++) {
				if (upd[t]) {
					const float32x4_t m = vld1q_f32(ms + t * 4);
					a0					= vmulq_laneq_f32(a0, m, 0);
					a1					= vmulq_laneq_f32(a1, m, 0);
					a2					= vmulq_laneq_f32(a2, m, 0);
					a3					= vmulq_laneq_f32(a3, m, 0);
					b0					= vmulq_laneq_f32(b0, m, 1);
					b1					= vmulq_laneq_f32(b1, m, 1);
					b2					= vmulq_laneq_f32(b2, m, 1);
					b3					= vmulq_laneq_f32(b3, m, 1);
					c0					= vmulq_laneq_f32(c0, m, 2);
					c1					= vmulq_laneq_f32(c1, m, 2);
					c2					= vmulq_laneq_f32(c2, m, 2);
					c3					= vmulq_laneq_f32(c3, m, 2);
					d0v					= vmulq_laneq_f32(d0v, m, 3);
					d1v					= vmulq_laneq_f32(d1v, m, 3);
					d2v					= vmulq_laneq_f32(d2v, m, 3);
					d3v					= vmulq_laneq_f32(d3v, m, 3);
				}
				const float		  v_0 = vgetq_lane_f32(vw, 0), v_1 = vgetq_lane_f32(vw, 1);
				const float		  v_2 = vgetq_lane_f32(vw, 2), v_3 = vgetq_lane_f32(vw, 3);
				const float32x4_t vw_next = vld1q_f32(vs + (t + 1) * 4);
				const uint16_t	 *vnext	  = vp + (t + 1 < tile_end ? kv_stride : 0);
				const uint16x8_t  n0	  = vld1q_u16(vnext);
				const uint16x8_t  n1	  = vld1q_u16(vnext + 8);
				const float32x4_t f0	  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r0)));
				const float32x4_t f1	  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r0)));
				a0						  = vfmaq_n_f32(a0, f0, v_0);
				a1						  = vfmaq_n_f32(a1, f1, v_0);
				b0						  = vfmaq_n_f32(b0, f0, v_1);
				b1						  = vfmaq_n_f32(b1, f1, v_1);
				c0						  = vfmaq_n_f32(c0, f0, v_2);
				c1						  = vfmaq_n_f32(c1, f1, v_2);
				d0v						  = vfmaq_n_f32(d0v, f0, v_3);
				d1v						  = vfmaq_n_f32(d1v, f1, v_3);
				const float32x4_t f2	  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r1)));
				const float32x4_t f3	  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r1)));
				a2						  = vfmaq_n_f32(a2, f2, v_0);
				a3						  = vfmaq_n_f32(a3, f3, v_0);
				b2						  = vfmaq_n_f32(b2, f2, v_1);
				b3						  = vfmaq_n_f32(b3, f3, v_1);
				c2						  = vfmaq_n_f32(c2, f2, v_2);
				c3						  = vfmaq_n_f32(c3, f3, v_2);
				d2v						  = vfmaq_n_f32(d2v, f2, v_3);
				d3v						  = vfmaq_n_f32(d3v, f3, v_3);
				vw						  = vw_next;
				r0						  = n0;
				r1						  = n1;
				vp						  = vnext;
			}
			if (tile_end == n_pos) {
				const float32x4_t s0 = vdupq_n_f32(sinv0), s1 = vdupq_n_f32(sinv1);
				const float32x4_t s2 = vdupq_n_f32(sinv2), s3 = vdupq_n_f32(sinv3);
				float			 *o = out_h + d0;
				vst1q_f32(o + 0, vmulq_f32(a0, s0));
				vst1q_f32(o + 4, vmulq_f32(a1, s0));
				vst1q_f32(o + 8, vmulq_f32(a2, s0));
				vst1q_f32(o + 12, vmulq_f32(a3, s0));
				o = out_h + head_dim + d0;
				vst1q_f32(o + 0, vmulq_f32(b0, s1));
				vst1q_f32(o + 4, vmulq_f32(b1, s1));
				vst1q_f32(o + 8, vmulq_f32(b2, s1));
				vst1q_f32(o + 12, vmulq_f32(b3, s1));
				o = out_h + 2 * head_dim + d0;
				vst1q_f32(o + 0, vmulq_f32(c0, s2));
				vst1q_f32(o + 4, vmulq_f32(c1, s2));
				vst1q_f32(o + 8, vmulq_f32(c2, s2));
				vst1q_f32(o + 12, vmulq_f32(c3, s2));
				o = out_h + 3 * head_dim + d0;
				vst1q_f32(o + 0, vmulq_f32(d0v, s3));
				vst1q_f32(o + 4, vmulq_f32(d1v, s3));
				vst1q_f32(o + 8, vmulq_f32(d2v, s3));
				vst1q_f32(o + 12, vmulq_f32(d3v, s3));
			} else {
				vst1q_f32(ab + 0, a0);
				vst1q_f32(ab + 4, a1);
				vst1q_f32(ab + 8, a2);
				vst1q_f32(ab + 12, a3);
				vst1q_f32(ab + 16, b0);
				vst1q_f32(ab + 20, b1);
				vst1q_f32(ab + 24, b2);
				vst1q_f32(ab + 28, b3);
				vst1q_f32(ab + 32, c0);
				vst1q_f32(ab + 36, c1);
				vst1q_f32(ab + 40, c2);
				vst1q_f32(ab + 44, c3);
				vst1q_f32(ab + 48, d0v);
				vst1q_f32(ab + 52, d1v);
				vst1q_f32(ab + 56, d2v);
				vst1q_f32(ab + 60, d3v);
			}
		}
	}
	int d0 = n_vec_blocks * 16;
	for (; d0 < head_dim; d0++) {
		float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
		for (int t = 0; t < n_pos; t++) {
			if (upd[t]) {
				acc0 *= ms[t * 4];
				acc1 *= ms[t * 4 + 1];
				acc2 *= ms[t * 4 + 2];
				acc3 *= ms[t * 4 + 3];
			}
			const float vv = f16_to_f32(v_slice[((size_t)t * kv_stride) + d0]);
			acc0		   = fmaf(vv, vs[t * 4], acc0);
			acc1		   = fmaf(vv, vs[t * 4 + 1], acc1);
			acc2		   = fmaf(vv, vs[t * 4 + 2], acc2);
			acc3		   = fmaf(vv, vs[t * 4 + 3], acc3);
		}
		out_h[d0]				 = acc0 * sinv0;
		out_h[head_dim + d0]	 = acc1 * sinv1;
		out_h[2 * head_dim + d0] = acc2 * sinv2;
		out_h[3 * head_dim + d0] = acc3 * sinv3;
	}
}

void cpu_attention_flash_f16_llama(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
								   const float *qh, float *out_h, int head_dim, int n_pos,
								   float scale) {
	static _Thread_local float *scratch = NULL;
	static _Thread_local int	cap		= 0;
	if (!scratch || cap < 2 * n_pos) {
		float *grown = xrealloc(scratch, (size_t)2 * (size_t)n_pos * sizeof(float));
		if (!scratch)
			tlocal_register((void **)&scratch);
		scratch = grown;
		cap		= 2 * n_pos;
	}
	float *ms_buf = scratch;
	float *vs_buf = scratch + n_pos;

	float M = -INFINITY;
	float S = 0.0f;
	int	  t = 0;
	for (; t + 2 <= n_pos; t += 2) {
		float sc[2];
		attn_flash_dot_f16_scores_x2(qh, k_slice + ((size_t)t * kv_stride),
									 k_slice + ((size_t)(t + 1) * kv_stride), head_dim, scale, sc);
		for (int tt = 0; tt < 2; tt++) {
			const float s	 = sc[tt];
			float		Mold = M;
			float		ms = 1.0f, vs = 1.0f;
			if (s > M) {
				M  = s;
				ms = expf(Mold - M);
			} else {
				vs = expf(s - M);
			}
			ms_buf[t + tt] = ms;
			vs_buf[t + tt] = vs;
			S			   = fmaf(S, ms, vs);
		}
	}
	for (; t < n_pos; t++) {
		float s =
			attn_flash_dot_f16_f32_neon(qh, k_slice + ((size_t)t * kv_stride), head_dim) * scale;
		float Mold = M;
		float ms = 1.0f, vs = 1.0f;
		if (s > M) {
			M  = s;
			ms = expf(Mold - M);
		} else {
			vs = expf(s - M);
		}
		ms_buf[t] = ms;
		vs_buf[t] = vs;
		S		  = fmaf(S, ms, vs);
	}
	const float		  sinv	 = S == 0.0f ? 0.0f : 1.0f / S;
	const float32x4_t sinv_v = vdupq_n_f32(sinv);
	int				  d0	 = 0;
	for (; d0 + 32 <= head_dim; d0 += 32) {
		float32x4_t a0 = vdupq_n_f32(0.0f);
		float32x4_t a1 = vdupq_n_f32(0.0f);
		float32x4_t a2 = vdupq_n_f32(0.0f);
		float32x4_t a3 = vdupq_n_f32(0.0f);
		float32x4_t a4 = vdupq_n_f32(0.0f);
		float32x4_t a5 = vdupq_n_f32(0.0f);
		float32x4_t a6 = vdupq_n_f32(0.0f);
		float32x4_t a7 = vdupq_n_f32(0.0f);
		for (int ti = 0; ti < n_pos; ti++) {
			const float ms = ms_buf[ti];
			if (ms != 1.0f) {
				a0 = vmulq_n_f32(a0, ms);
				a1 = vmulq_n_f32(a1, ms);
				a2 = vmulq_n_f32(a2, ms);
				a3 = vmulq_n_f32(a3, ms);
				a4 = vmulq_n_f32(a4, ms);
				a5 = vmulq_n_f32(a5, ms);
				a6 = vmulq_n_f32(a6, ms);
				a7 = vmulq_n_f32(a7, ms);
			}
			const uint16_t	*vt = v_slice + ((size_t)ti * kv_stride) + d0;
			const float		 vv = vs_buf[ti];
			const uint16x8_t h0 = vld1q_u16(vt);
			const uint16x8_t h1 = vld1q_u16(vt + 8);
			const uint16x8_t h2 = vld1q_u16(vt + 16);
			const uint16x8_t h3 = vld1q_u16(vt + 24);
			a0 = vfmaq_n_f32(a0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0))), vv);
			a1 = vfmaq_n_f32(a1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0))), vv);
			a2 = vfmaq_n_f32(a2, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1))), vv);
			a3 = vfmaq_n_f32(a3, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1))), vv);
			a4 = vfmaq_n_f32(a4, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h2))), vv);
			a5 = vfmaq_n_f32(a5, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h2))), vv);
			a6 = vfmaq_n_f32(a6, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h3))), vv);
			a7 = vfmaq_n_f32(a7, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h3))), vv);
		}
		vst1q_f32(out_h + d0, vmulq_f32(a0, sinv_v));
		vst1q_f32(out_h + d0 + 4, vmulq_f32(a1, sinv_v));
		vst1q_f32(out_h + d0 + 8, vmulq_f32(a2, sinv_v));
		vst1q_f32(out_h + d0 + 12, vmulq_f32(a3, sinv_v));
		vst1q_f32(out_h + d0 + 16, vmulq_f32(a4, sinv_v));
		vst1q_f32(out_h + d0 + 20, vmulq_f32(a5, sinv_v));
		vst1q_f32(out_h + d0 + 24, vmulq_f32(a6, sinv_v));
		vst1q_f32(out_h + d0 + 28, vmulq_f32(a7, sinv_v));
	}
	for (; d0 < head_dim; d0++) {
		float acc = 0.0f;
		for (int ti = 0; ti < n_pos; ti++) {
			const float ms = ms_buf[ti];
			if (ms != 1.0f)
				acc *= ms;
			acc = fmaf(f16_to_f32(v_slice[((size_t)ti * kv_stride) + d0]), vs_buf[ti], acc);
		}
		out_h[d0] = acc * sinv;
	}
}
void cpu_attention_decode_f16(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
							  const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
							  float scale) {
	int pairs		 = head_dim / 2;
	int split_groups = pairs > ATTN_DEC_WG / 2 ? 1 : ATTN_DEC_WG / pairs;
	int chunk		 = (256 + n_heads - 1) / n_heads;
	if (chunk > 64)
		chunk = 64;
	int n_splits = (n_pos + 16 - 1) / 16;
	if (n_splits > chunk)
		n_splits = chunk;
	if (n_splits < 1)
		n_splits = 1;
	int chunk_r = (n_pos + n_splits - 1) / n_splits;

	attn_dec_scratch *ws   = &attn_dec_ws;
	float			 *o_s  = ws->o_s;
	float			 *l_s  = ws->l_s[0];
	float			 *m_s  = ws->m_s[0];
	float			 *o_g  = ws->o_g[0];
	float			 *l_g  = ws->l_g[0];
	float			 *scor = ws->scor[0];
	float			 *etl  = ws->etl[0];
	float			 *red  = ws->red;

	for (int split = 0; split < n_splits; split++) {
		int t_begin = split * chunk_r;
		int t_end	= t_begin + chunk_r;
		if (t_end > n_pos)
			t_end = n_pos;
		float m_run = -INFINITY;
		memset(o_g, 0, (size_t)split_groups * (size_t)pairs * 2 * sizeof(float));
		memset(l_g, 0, (size_t)split_groups * (size_t)pairs * sizeof(float));

		for (int t0 = t_begin; t0 < t_end; t0 += ATTN_DEC_WG) {
			int len = t_end - t0;
			if (len > ATTN_DEC_WG)
				len = ATTN_DEC_WG;
			for (int t = len; t < ATTN_DEC_WG; t++)
				scor[t] = -INFINITY;
			int t = 0;
			for (; t + 4 <= len; t += 4) {
				const uint16_t *k0 = k_slice + ((size_t)(t0 + t) * kv_stride);
				const uint16_t *k1 = k0 + kv_stride;
				const uint16_t *k2 = k1 + kv_stride;
				const uint16_t *k3 = k2 + kv_stride;
				attn_dec_scores_scalar_x4(qh, k0, k1, k2, k3, head_dim, scale, scor + t);
			}
			for (; t < len; t++) {
				const uint16_t *kt = k_slice + ((size_t)(t0 + t) * kv_stride);
				scor[t]			   = attn_dec_score_scalar(qh, kt, head_dim) * scale;
			}
			float mp[ATTN_DEC_WG / 4];
			for (int b = 0; b < ATTN_DEC_WG / 4; b++) {
				float x0 = scor[b * 4 + 0];
				float x1 = scor[b * 4 + 1];
				float x2 = scor[b * 4 + 2];
				float x3 = scor[b * 4 + 3];
				mp[b]	 = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
			}
			float m_tile = mp[0];
			for (int b = 1; b < ATTN_DEC_WG / 4; b++)
				m_tile = fmaxf(m_tile, mp[b]);
			float		m_new	= fmaxf(m_run, m_tile);
			int			te		= 0;
			float32x4_t m_new_v = vdupq_n_f32(m_new);
			for (; te + 4 <= len; te += 4)
				vst1q_f32(etl + te, vexpq_f32(vsubq_f32(vld1q_f32(scor + te), m_new_v)));
			for (; te < len; te++)
				etl[te] = num_expf(scor[te] - m_new);
			for (; te < ATTN_DEC_WG; te++)
				etl[te] = 0.0f;
			float alpha = (m_new == m_run) ? 1.0f : num_expf(m_run - m_new);
			m_run		= m_new;

			for (int g = 0; g < split_groups; g++) {
				float *og	 = o_g + (size_t)g * pairs * 2;
				int	   elems = pairs * 2;
				if (alpha != 1.0f) {
					float32x4_t av = vdupq_n_f32(alpha);
					int			i  = 0;
					for (; i + 4 <= elems; i += 4)
						vst1q_f32(og + i, vmulq_f32(vld1q_f32(og + i), av));
					for (; i < elems; i++)
						og[i] *= alpha;
				}
				float lval = l_g[(size_t)g * pairs] * alpha;
				for (int t = g; t < len; t += split_groups)
					lval += etl[t];
				l_g[(size_t)g * pairs] = lval;
				int p				   = 0;
				for (; p + 16 <= pairs; p += 16) {
					float32x4_t a0 = vld1q_f32(og + 2 * p);
					float32x4_t a1 = vld1q_f32(og + 2 * p + 4);
					float32x4_t a2 = vld1q_f32(og + 2 * p + 8);
					float32x4_t a3 = vld1q_f32(og + 2 * p + 12);
					float32x4_t a4 = vld1q_f32(og + 2 * p + 16);
					float32x4_t a5 = vld1q_f32(og + 2 * p + 20);
					float32x4_t a6 = vld1q_f32(og + 2 * p + 24);
					float32x4_t a7 = vld1q_f32(og + 2 * p + 28);
					for (int t = g; t < len; t += split_groups) {
						const uint16_t *vt	= v_slice + ((size_t)(t0 + t) * kv_stride);
						float16x8_t		vh0 = vld1q_f16((const float16_t *)(vt + 2 * p));
						float16x8_t		vh1 = vld1q_f16((const float16_t *)(vt + 2 * p + 8));
						float16x8_t		vh2 = vld1q_f16((const float16_t *)(vt + 2 * p + 16));
						float16x8_t		vh3 = vld1q_f16((const float16_t *)(vt + 2 * p + 24));
						float32x4_t		ev	= vdupq_n_f32(etl[t]);
						a0					= vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(vh0)), ev);
						a1					= vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(vh0)), ev);
						a2					= vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(vh1)), ev);
						a3					= vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(vh1)), ev);
						a4					= vfmaq_f32(a4, vcvt_f32_f16(vget_low_f16(vh2)), ev);
						a5					= vfmaq_f32(a5, vcvt_f32_f16(vget_high_f16(vh2)), ev);
						a6					= vfmaq_f32(a6, vcvt_f32_f16(vget_low_f16(vh3)), ev);
						a7					= vfmaq_f32(a7, vcvt_f32_f16(vget_high_f16(vh3)), ev);
					}
					vst1q_f32(og + 2 * p, a0);
					vst1q_f32(og + 2 * p + 4, a1);
					vst1q_f32(og + 2 * p + 8, a2);
					vst1q_f32(og + 2 * p + 12, a3);
					vst1q_f32(og + 2 * p + 16, a4);
					vst1q_f32(og + 2 * p + 20, a5);
					vst1q_f32(og + 2 * p + 24, a6);
					vst1q_f32(og + 2 * p + 28, a7);
				}
				for (; p + 4 <= pairs; p += 4) {
					float32x4_t a0 = vld1q_f32(og + 2 * p);
					float32x4_t a1 = vld1q_f32(og + 2 * p + 4);
					for (int t = g; t < len; t += split_groups) {
						const uint16_t *vt = v_slice + ((size_t)(t0 + t) * kv_stride);
						float16x8_t		vh = vld1q_f16((const float16_t *)(vt + 2 * p));
						float32x4_t		ev = vdupq_n_f32(etl[t]);
						a0				   = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(vh)), ev);
						a1				   = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(vh)), ev);
					}
					vst1q_f32(og + 2 * p, a0);
					vst1q_f32(og + 2 * p + 4, a1);
				}
				for (; p < pairs; p++) {
					float *o = og + 2 * p;
					for (int t = g; t < len; t += split_groups) {
						float			e  = etl[t];
						const uint16_t *vt = v_slice + ((size_t)(t0 + t) * kv_stride);
						o[0]			   = fmaf(e, f16_to_f32(vt[2 * p]), o[0]);
						o[1]			   = fmaf(e, f16_to_f32(vt[2 * p + 1]), o[1]);
					}
				}
			}
		}

		for (int p = 0; p < pairs; p++) {
			float o0 = o_g[p * 2];
			float o1 = o_g[p * 2 + 1];
			for (int g = 1; g < split_groups; g++) {
				o0 += o_g[((size_t)g * pairs + p) * 2];
				o1 += o_g[((size_t)g * pairs + p) * 2 + 1];
			}
			o_s[((size_t)split * pairs + p) * 2]	 = o0;
			o_s[((size_t)split * pairs + p) * 2 + 1] = o1;
		}
		m_s[split]	 = m_run;
		float lsplit = l_g[0];
		for (int g = 1; g < split_groups; g++)
			lsplit += l_g[(size_t)g * pairs];
		l_s[split] = lsplit;
	}

	if (n_splits == 1) {
		float inv = l_s[0] > 0.0f ? 1.0f / l_s[0] : 0.0f;
		for (int p = 0; p < pairs; p++) {
			out_h[2 * p]	 = o_s[p * 2] * inv;
			out_h[2 * p + 1] = o_s[p * 2 + 1] * inv;
		}
	} else {
		for (int i = 0; i < ATTN_DEC_WG; i++)
			red[i] = i < n_splits ? m_s[i] : -INFINITY;
		for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
			for (int i = 0; i < r; i++)
				red[i] = fmaxf(red[i], red[i + r]);
		float m_max = red[0];
		float w[64];
		for (int i = 0; i < ATTN_DEC_WG; i++)
			w[i] = (i < n_splits && m_s[i] != -INFINITY && m_max != -INFINITY)
					   ? num_expf(m_s[i] - m_max)
					   : 0.0f;
		for (int i = 0; i < ATTN_DEC_WG; i++)
			red[i] = i < n_splits ? w[i] * l_s[i] : 0.0f;
		for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
			for (int i = 0; i < r; i++)
				red[i] += red[i + r];
		float l		= red[0];
		float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
		for (int p = 0; p < pairs; p++) {
			float o0 = 0.0f;
			float o1 = 0.0f;
			for (int s = 0; s < n_splits; s++) {
				o0 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2], o0);
				o1 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2 + 1], o1);
			}
			out_h[2 * p]	 = o0 * inv_l;
			out_h[2 * p + 1] = o1 * inv_l;
		}
	}
}

static inline __attribute__((always_inline)) void
attn_dec_scores_row(const float *restrict qh, int head_dim, const uint16_t *restrict kt,
					float scale, float *restrict dst, const int ng) {
	float32x4_t lo[GQA_GROUP_SIZE];
	float32x4_t hi[GQA_GROUP_SIZE];
	for (int gi = 0; gi < ng; gi++) {
		lo[gi] = vdupq_n_f32(0.0f);
		hi[gi] = vdupq_n_f32(0.0f);
	}
	for (int i = 0; i < head_dim; i += 8) {
		const float16x8_t kh   = vld1q_f16((const float16_t *)(kt + i));
		const float32x4_t k_lo = vcvt_f32_f16(vget_low_f16(kh));
		const float32x4_t k_hi = vcvt_f32_f16(vget_high_f16(kh));
		for (int gi = 0; gi < ng; gi++) {
			const float *q = qh + ((size_t)gi * head_dim) + i;
			lo[gi]		   = vfmaq_f32(lo[gi], vld1q_f32(q), k_lo);
			hi[gi]		   = vfmaq_f32(hi[gi], vld1q_f32(q + 4), k_hi);
		}
	}
	for (int gi = 0; gi < ng; gi++)
		dst[(size_t)gi * ATTN_DEC_WG] = (vaddvq_f32(lo[gi]) + vaddvq_f32(hi[gi])) * scale;
}

static inline __attribute__((always_inline)) void
attn_dec_scores_row2(const float *restrict qh, int		 head_dim, const uint16_t *restrict kt0,
					 const uint16_t *restrict kt1, float scale, float *restrict dst0,
					 float *restrict dst1, const int	 ng) {
	float32x4_t lo0[ATTN_DEC_PASS_HEADS];
	float32x4_t hi0[ATTN_DEC_PASS_HEADS];
	float32x4_t lo1[ATTN_DEC_PASS_HEADS];
	float32x4_t hi1[ATTN_DEC_PASS_HEADS];
	for (int gi = 0; gi < ng; gi++) {
		lo0[gi] = vdupq_n_f32(0.0f);
		hi0[gi] = vdupq_n_f32(0.0f);
		lo1[gi] = vdupq_n_f32(0.0f);
		hi1[gi] = vdupq_n_f32(0.0f);
	}
	for (int i = 0; i < head_dim; i += 8) {
		const float16x8_t kh0	= vld1q_f16((const float16_t *)(kt0 + i));
		const float16x8_t kh1	= vld1q_f16((const float16_t *)(kt1 + i));
		const float32x4_t k0_lo = vcvt_f32_f16(vget_low_f16(kh0));
		const float32x4_t k0_hi = vcvt_f32_f16(vget_high_f16(kh0));
		const float32x4_t k1_lo = vcvt_f32_f16(vget_low_f16(kh1));
		const float32x4_t k1_hi = vcvt_f32_f16(vget_high_f16(kh1));
		for (int gi = 0; gi < ng; gi++) {
			const float		 *q	   = qh + ((size_t)gi * head_dim) + i;
			const float32x4_t q_lo = vld1q_f32(q);
			const float32x4_t q_hi = vld1q_f32(q + 4);
			lo0[gi]				   = vfmaq_f32(lo0[gi], q_lo, k0_lo);
			hi0[gi]				   = vfmaq_f32(hi0[gi], q_hi, k0_hi);
			lo1[gi]				   = vfmaq_f32(lo1[gi], q_lo, k1_lo);
			hi1[gi]				   = vfmaq_f32(hi1[gi], q_hi, k1_hi);
		}
	}
	for (int gi = 0; gi < ng; gi++) {
		dst0[(size_t)gi * ATTN_DEC_WG] = (vaddvq_f32(lo0[gi]) + vaddvq_f32(hi0[gi])) * scale;
		dst1[(size_t)gi * ATTN_DEC_WG] = (vaddvq_f32(lo1[gi]) + vaddvq_f32(hi1[gi])) * scale;
	}
}

static inline __attribute__((always_inline)) void
attn_dec_group_core(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
					const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
					float scale, const int ng, float *partial_o, float *partial_m,
					float *partial_l) {
	(void)n_heads;
	int pairs = head_dim / 2;

	attn_dec_scratch *ws = &attn_dec_ws;
	float			  m_run[GQA_GROUP_SIZE];
	float			  l_run[GQA_GROUP_SIZE] = {0};
	for (int gi = 0; gi < ng; gi++) {
		m_run[gi] = -INFINITY;
		memset(ws->o_g[gi], 0, (size_t)pairs * 2 * sizeof(float));
	}

	for (int t0 = 0; t0 < n_pos; t0 += ATTN_DEC_WG) {
		int len = n_pos - t0;
		if (len > ATTN_DEC_WG)
			len = ATTN_DEC_WG;
		for (int gi = 0; gi < ng; gi++)
			for (int t = len; t < ATTN_DEC_WG; t++)
				ws->scor[gi][t] = -INFINITY;

		if (ng <= ATTN_DEC_PASS_HEADS) {
			int t = 0;
			for (; t + 1 < len; t += 2)
				attn_dec_scores_row2(qh, head_dim, k_slice + ((size_t)(t0 + t) * kv_stride),
									 k_slice + ((size_t)(t0 + t + 1) * kv_stride), scale,
									 &ws->scor[0][t], &ws->scor[0][t + 1], ng);
			if (t < len)
				attn_dec_scores_row(qh, head_dim, k_slice + ((size_t)(t0 + t) * kv_stride), scale,
									&ws->scor[0][t], ng);
		} else {
			for (int t = 0; t < len; t++)
				attn_dec_scores_row(qh, head_dim, k_slice + ((size_t)(t0 + t) * kv_stride), scale,
									&ws->scor[0][t], ng);
		}

		float alpha[GQA_GROUP_SIZE];
		for (int gi = 0; gi < ng; gi++) {
			const float *scor = ws->scor[gi];
			float32x4_t	 vmax = vdupq_n_f32(-INFINITY);
			for (int t = 0; t < ATTN_DEC_WG; t += 4)
				vmax = vmaxq_f32(vmax, vld1q_f32(scor + t));
			float m_tile = vmaxvq_f32(vmax);
			float m_new	 = fmaxf(m_run[gi], m_tile);
			float l_add	 = 0.0f;
			for (int t = 0; t < ATTN_DEC_WG; t++) {
				float e				= t < len ? num_expf(scor[t] - m_new) : 0.0f;
				ws->etl_pack[t][gi] = e;
				l_add += e;
			}
			alpha[gi] = (m_new == m_run[gi]) ? 1.0f : num_expf(m_run[gi] - m_new);
			m_run[gi] = m_new;
			l_run[gi] = fmaf(alpha[gi], l_run[gi], l_add);
		}

		for (int gi = ng; gi < GQA_GROUP_SIZE; gi++)
			for (int t = 0; t < ATTN_DEC_WG; t++)
				ws->etl_pack[t][gi] = 0.0f;

		for (int gi = 0; gi < ng; gi++) {
			if (alpha[gi] == 1.0f)
				continue;
			float32x4_t alpha_v = vdupq_n_f32(alpha[gi]);
			float	   *o		= ws->o_g[gi];
			const int	elems	= pairs * 2;
			for (int i = 0; i < elems; i += 4)
				vst1q_f32(o + i, vmulq_f32(vld1q_f32(o + i), alpha_v));
		}

		int p = 0;
		if (ng <= ATTN_DEC_PASS_HEADS) {
			for (; p + 8 <= pairs; p += 8) {
				float32x4_t a0[ATTN_DEC_PASS_HEADS][2];
				float32x4_t a1[ATTN_DEC_PASS_HEADS][2];
				for (int gi = 0; gi < ng; gi++) {
					const float *o = ws->o_g[gi] + (p * 2);
					a0[gi][0]	   = vld1q_f32(o);
					a1[gi][0]	   = vld1q_f32(o + 4);
					a0[gi][1]	   = vld1q_f32(o + 8);
					a1[gi][1]	   = vld1q_f32(o + 12);
				}
				for (int t = 0; t < len; t++) {
					const uint16_t *vt = v_slice + ((size_t)(t0 + t) * kv_stride);
					for (int b = 0; b < 2; b++) {
						const float16x8_t vh =
							vld1q_f16((const float16_t *)(vt + (2 * p) + (8 * b)));
						const float32x4_t v_lo = vcvt_f32_f16(vget_low_f16(vh));
						const float32x4_t v_hi = vcvt_f32_f16(vget_high_f16(vh));
						for (int gi = 0; gi < ng; gi++) {
							const float32x4_t ev = vdupq_n_f32(ws->etl_pack[t][gi]);
							a0[gi][b]			 = vfmaq_f32(a0[gi][b], v_lo, ev);
							a1[gi][b]			 = vfmaq_f32(a1[gi][b], v_hi, ev);
						}
					}
				}
				for (int gi = 0; gi < ng; gi++) {
					float *o = ws->o_g[gi] + (p * 2);
					vst1q_f32(o, a0[gi][0]);
					vst1q_f32(o + 4, a1[gi][0]);
					vst1q_f32(o + 8, a0[gi][1]);
					vst1q_f32(o + 12, a1[gi][1]);
				}
			}
		}
		for (; p < pairs; p += 4) {
			float32x4_t a0[GQA_GROUP_SIZE];
			float32x4_t a1[GQA_GROUP_SIZE];
			for (int gi = 0; gi < ng; gi++) {
				const float *o = ws->o_g[gi] + (p * 2);
				a0[gi]		   = vld1q_f32(o);
				a1[gi]		   = vld1q_f32(o + 4);
			}
			for (int t = 0; t < len; t++) {
				const uint16_t	 *vt   = v_slice + ((size_t)(t0 + t) * kv_stride);
				const float16x8_t vh   = vld1q_f16((const float16_t *)(vt + (2 * p)));
				const float32x4_t v_lo = vcvt_f32_f16(vget_low_f16(vh));
				const float32x4_t v_hi = vcvt_f32_f16(vget_high_f16(vh));
				for (int gi = 0; gi < ng; gi++) {
					const float32x4_t ev = vdupq_n_f32(ws->etl_pack[t][gi]);
					a0[gi]				 = vfmaq_f32(a0[gi], v_lo, ev);
					a1[gi]				 = vfmaq_f32(a1[gi], v_hi, ev);
				}
			}
			for (int gi = 0; gi < ng; gi++) {
				float *o = ws->o_g[gi] + (p * 2);
				vst1q_f32(o, a0[gi]);
				vst1q_f32(o + 4, a1[gi]);
			}
		}
	}

	if (partial_o) {
		for (int gi = 0; gi < ng; gi++) {
			memcpy(partial_o + ((size_t)gi * head_dim), ws->o_g[gi],
				   (size_t)pairs * 2 * sizeof(float));
			partial_m[gi] = m_run[gi];
			partial_l[gi] = l_run[gi];
		}
		return;
	}

	for (int gi = 0; gi < ng; gi++) {
		float  inv = l_run[gi] > 0.0f ? 1.0f / l_run[gi] : 0.0f;
		float *o   = ws->o_g[gi];
		float *dst = out_h + ((size_t)gi * head_dim);
		for (int p = 0; p < pairs; p += 4) {
			vst1q_f32(dst + 2 * p, vmulq_f32(vld1q_f32(o), vdupq_n_f32(inv)));
			vst1q_f32(dst + 2 * p + 4, vmulq_f32(vld1q_f32(o + 4), vdupq_n_f32(inv)));
			o += 8;
		}
	}
}

static inline __attribute__((always_inline)) void
attn_dec_group_dispatch(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
						const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
						float scale, int ng, float *partial_o, float *partial_m, float *partial_l) {
	for (int g0 = 0; g0 < ng;) {
		const int	 left = ng - g0;
		const float *q	  = qh + ((size_t)g0 * head_dim);
		float		*o	  = out_h ? out_h + ((size_t)g0 * head_dim) : NULL;
		float		*po	  = partial_o ? partial_o + ((size_t)g0 * head_dim) : NULL;
		float		*pm	  = partial_m ? partial_m + g0 : NULL;
		float		*pl	  = partial_l ? partial_l + g0 : NULL;
		if (left >= GQA_GROUP_SIZE) {
			attn_dec_group_core(k_slice, v_slice, kv_stride, q, o, head_dim, n_pos, n_heads, scale,
								GQA_GROUP_SIZE, po, pm, pl);
			g0 += GQA_GROUP_SIZE;
		} else if (left >= ATTN_DEC_PASS_HEADS) {
			attn_dec_group_core(k_slice, v_slice, kv_stride, q, o, head_dim, n_pos, n_heads, scale,
								ATTN_DEC_PASS_HEADS, po, pm, pl);
			g0 += ATTN_DEC_PASS_HEADS;
		} else if (left >= 2) {
			attn_dec_group_core(k_slice, v_slice, kv_stride, q, o, head_dim, n_pos, n_heads, scale,
								2, po, pm, pl);
			g0 += 2;
		} else {
			attn_dec_group_core(k_slice, v_slice, kv_stride, q, o, head_dim, n_pos, n_heads, scale,
								1, po, pm, pl);
			g0 += 1;
		}
	}
}

static void cpu_attention_decode_f16_gqa(const uint16_t *k_slice, const uint16_t *v_slice,
										 int kv_stride, const float *qh, float *out_h, int head_dim,
										 int n_pos, int n_heads, int ng, float scale) {
	attn_dec_group_dispatch(k_slice, v_slice, kv_stride, qh, out_h, head_dim, n_pos, n_heads, scale,
							ng, NULL, NULL, NULL);
}
