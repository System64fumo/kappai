#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/aarch64/kernels.h"
#include "common.h"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	float		*state;
	const float *q, *k, *v, *g, *beta;
	float		*out;
	int			 head_dim;
} kda_job_neon;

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
	float *v = cpu_f32(vec);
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
	UNUSED(tid);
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
	UNUSED(tid);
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
	UNUSED(tid);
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
	UNUSED(tid);
	cpu_attn_output_gate_job *j = ctx;
	int						  n = j->n;
	for (int row = begin; row < end; row++) {
		float		*o = j->out + (size_t)row * n;
		const float *g = j->gate + (size_t)row * n;
		int			 i = 0;
		for (; i + 4 <= n; i += 4)
			vst1q_f32(o + i, sigmoid_mul_vec4(vld1q_f32(g + i), vld1q_f32(o + i)));
		for (; i < n; i++)
			o[i] *= num_sigmoidf(g[i]);
	}
}

void cpu_softcap_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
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


void cpu_add_inplace_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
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
	UNUSED(tid);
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
	UNUSED(tid);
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
	cpu_ffn_act_args a = {.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out)};
	cpu_run_batch_full(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, 2 * CPU_ELEMWISE_MIN_PER_THREAD,
					   cpu_ffn_silu_chunk_neon, &a);
	return OK;
}

static void cpu_ffn_gelu_chunk_neon(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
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
		o[i] = num_gelu_tanh(g[i]) * u[i];
	}
}

void cpu_ffn_act_batch_chunk(int begin, int end, int tid, void *ctx) {
	cpu_ffn_act_batch_job *j = ctx;
	tpool_chunk_fn fn		 = j->activation == 1 ? cpu_ffn_gelu_chunk_neon : cpu_ffn_silu_chunk_neon;
	cpu_ffn_act_args a		 = {.g = j->g, .u = j->u, .o = j->o};
	for (int row = begin; row < end; row++)
		fn(row * j->n, (row + 1) * j->n, tid, &a);
}

void cpu_ffn_down_act_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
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
			o[i] = num_gelu_tanh(g[i]) * u[i];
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
	cpu_ffn_act_args a	= {.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out)};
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
	cpu_ffn_act_args a	   = {.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out)};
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


status_code cpu_hc_final(backend *self, const hc_final_host_desc *d) {
	UNUSED(self);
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
	UNUSED(self);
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
		pre[h]	   = num_sigmoidf(fmaf(mixes[h], d->scale[0], d->base[h])) + d->eps;
		d->coef[h] = 2.0f * num_sigmoidf(fmaf(mixes[hc + h], d->scale[1], d->base[hc + h]));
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
	UNUSED(tid);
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
			oh[i]	= x * num_sigmoidf(g2h[i]);
		}
	}
	return cpu_matmul_vec(self, &d->wo, o, d->out, dim, D);
}


void shortconv_centered_neon(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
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


