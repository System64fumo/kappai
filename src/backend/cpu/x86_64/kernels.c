#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/x86_64/kernels.h"
#include "common.h"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static void cpu_rope_neox_one_avx(float *vh, int half, const float *rope_cos,
								  const float *rope_sin) {
	int j = 0;
	for (; j + 8 <= half; j += 8) {
		__m256 c0 = _mm256_loadu_ps(rope_cos + j);
		__m256 s0 = _mm256_loadu_ps(rope_sin + j);
		__m256 v0 = _mm256_loadu_ps(vh + j);
		__m256 v1 = _mm256_loadu_ps(vh + j + half);
		_mm256_storeu_ps(vh + j, _mm256_fnmadd_ps(v1, s0, _mm256_mul_ps(v0, c0)));
		_mm256_storeu_ps(vh + j + half, _mm256_fmadd_ps(v1, c0, _mm256_mul_ps(v0, s0)));
	}
	for (; j < half; j++) {
		float c		 = rope_cos[j];
		float s		 = rope_sin[j];
		float v0	 = vh[j];
		float v1	 = vh[j + half];
		vh[j]		 = fmaf(-v1, s, v0 * c);
		vh[j + half] = fmaf(v1, c, v0 * s);
	}
}

static void cpu_rope_interleave_one_avx(float *vh, int half, const float *rope_cos,
										const float *rope_sin) {
	int j = 0;
	for (; j + 2 <= half; j += 2) {
		float *base = vh + 2 * j;
		__m128 p	= _mm_loadu_ps(base);
		__m128 c	= _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(rope_cos + j)));
		__m128 s	= _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(rope_sin + j)));
		__m128 ev	= _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 0, 2, 0));
		__m128 od	= _mm_shuffle_ps(p, p, _MM_SHUFFLE(3, 1, 3, 1));
		__m128 re	= _mm_fnmadd_ps(od, s, _mm_mul_ps(ev, c));
		__m128 im	= _mm_fmadd_ps(od, c, _mm_mul_ps(ev, s));
		_mm_storeu_ps(base, _mm_unpacklo_ps(re, im));
	}
	for (; j < half; j++) {
		float c			= rope_cos[j];
		float s			= rope_sin[j];
		float v0		= vh[2 * j];
		float v1		= vh[(2 * j) + 1];
		vh[2 * j]		= fmaf(-v1, s, v0 * c);
		vh[(2 * j) + 1] = fmaf(v1, c, v0 * s);
	}
}

static void cpu_rope_cs_one_avx(float *vh, int half, const float *cs, int neox) {
	int j = 0;
	if (neox) {
		const __m256i idx_lo = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
		for (; j + 8 <= half; j += 8) {
			__m256 v0  = _mm256_loadu_ps(vh + j);
			__m256 v1  = _mm256_loadu_ps(vh + j + half);
			__m256 c_a = _mm256_loadu_ps(cs + (2 * j));
			__m256 c_b = _mm256_loadu_ps(cs + (2 * j) + 8);
			__m256 c   = _mm256_permutevar8x32_ps(
				_mm256_shuffle_ps(c_a, c_b, _MM_SHUFFLE(2, 0, 2, 0)), idx_lo);
			__m256 s = _mm256_permutevar8x32_ps(
				_mm256_shuffle_ps(c_a, c_b, _MM_SHUFFLE(3, 1, 3, 1)), idx_lo);
			_mm256_storeu_ps(vh + j, _mm256_fnmadd_ps(v1, s, _mm256_mul_ps(v0, c)));
			_mm256_storeu_ps(vh + j + half, _mm256_fmadd_ps(v1, c, _mm256_mul_ps(v0, s)));
		}
		for (; j < half; j++) {
			float c		 = cs[2 * j];
			float s		 = cs[(2 * j) + 1];
			float v0	 = vh[j];
			float v1	 = vh[j + half];
			vh[j]		 = fmaf(-v1, s, v0 * c);
			vh[j + half] = fmaf(v1, c, v0 * s);
		}
		return;
	}
	for (; j + 2 <= half; j += 2) {
		float *base = vh + 2 * j;
		__m128 p	= _mm_loadu_ps(base);
		__m128 cs_v = _mm_loadu_ps(cs + (2 * j));
		__m128 ev	= _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 0, 2, 0));
		__m128 od	= _mm_shuffle_ps(p, p, _MM_SHUFFLE(3, 1, 3, 1));
		__m128 c	= _mm_shuffle_ps(cs_v, cs_v, _MM_SHUFFLE(2, 0, 2, 0));
		__m128 s	= _mm_shuffle_ps(cs_v, cs_v, _MM_SHUFFLE(3, 1, 3, 1));
		__m128 re	= _mm_fnmadd_ps(od, s, _mm_mul_ps(ev, c));
		__m128 im	= _mm_fmadd_ps(od, c, _mm_mul_ps(ev, s));
		_mm_storeu_ps(base, _mm_unpacklo_ps(re, im));
	}
	for (; j < half; j++) {
		float c			= cs[2 * j];
		float s			= cs[(2 * j) + 1];
		float v0		= vh[2 * j];
		float v1		= vh[(2 * j) + 1];
		vh[2 * j]		= fmaf(-v1, s, v0 * c);
		vh[(2 * j) + 1] = fmaf(v1, c, v0 * s);
	}
}

void cpu_rope_one(float *v, int n_heads, int head_dim, const float *rope_cos, const float *rope_sin,
				  int neox) {
	for (int h = 0; h < n_heads; h++) {
		float *vh = v + ((size_t)h * head_dim);
		if (neox)
			cpu_rope_neox_one_avx(vh, head_dim / 2, rope_cos, rope_sin);
		else
			cpu_rope_interleave_one_avx(vh, head_dim / 2, rope_cos, rope_sin);
	}
}

status_code cpu_rope_ext(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
						 const float *rope_cos_base, const float *rope_sin_base,
						 const float *freq_factors) {
	float *v = cpu_f32(vec);
	if (freq_factors) {
		float	   *cs;
		status_code st =
			cpu_rope_cs_cached(self->priv, head_dim, pos, self->rope_theta, freq_factors, &cs);
		if (st != OK)
			return st;
		for (int h = 0; h < n_heads; h++)
			cpu_rope_cs_one_avx(v + ((size_t)h * head_dim), head_dim / 2, cs, self->rope_neox);
	} else {
		int			 half	  = head_dim / 2;
		const float *rope_cos = rope_cos_base + ((size_t)pos * half);
		const float *rope_sin = rope_sin_base + ((size_t)pos * half);
		cpu_rope_one(v, n_heads, head_dim, rope_cos, rope_sin, self->rope_neox);
	}
	return OK;
}

void cpu_rope_ext_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rope_ext_batch_job *j	 = ctx;
	int						half = j->head_dim / 2;

	for (int r = begin; r < end; r++) {
		int	   pos = j->pos_start + r;
		float *v   = j->base + (size_t)r * j->row_stride;
		if (j->freq_factors) {
			const float *cs = j->cs_table + (size_t)r * (size_t)half * 2;
			for (int h = 0; h < j->n_heads; h++)
				cpu_rope_cs_one_avx(v + ((size_t)h * j->head_dim), half, cs, j->neox);
		} else {
			const float *rc = j->cos_base + ((size_t)pos * half);
			const float *rs = j->sin_base + ((size_t)pos * half);
			cpu_rope_one(v, j->n_heads, j->head_dim, rc, rs, j->neox);
		}
	}
}

void cpu_partial_rope_qk_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_partial_rope_qk_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float *cosv = j->cos_base + (size_t)(j->pos0 + row) * j->half;
		const float *sinv = j->sin_base + (size_t)(j->pos0 + row) * j->half;
		float		*qr	  = j->q + (size_t)row * j->qn;
		float		*kr	  = j->k + (size_t)row * j->kn;
		for (int h = 0; h < j->n_heads; h++)
			cpu_rope_neox_one_avx(qr + ((size_t)h * j->head_dim), j->half, cosv, sinv);
		for (int h = 0; h < j->n_kv_heads; h++)
			cpu_rope_neox_one_avx(kr + ((size_t)h * j->head_dim), j->half, cosv, sinv);
	}
}


void cpu_add_inplace_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	float **pp				 = ctx;
	float *restrict xf		 = pp[0];
	const float *restrict yf = pp[1];
	int i					 = begin;
	int n					 = end;
	for (; i + 32 <= n; i += 32) {
		_mm256_storeu_ps(xf + i, _mm256_add_ps(_mm256_loadu_ps(xf + i), _mm256_loadu_ps(yf + i)));
		_mm256_storeu_ps(xf + i + 8,
						 _mm256_add_ps(_mm256_loadu_ps(xf + i + 8), _mm256_loadu_ps(yf + i + 8)));
		_mm256_storeu_ps(xf + i + 16,
						 _mm256_add_ps(_mm256_loadu_ps(xf + i + 16), _mm256_loadu_ps(yf + i + 16)));
		_mm256_storeu_ps(xf + i + 24,
						 _mm256_add_ps(_mm256_loadu_ps(xf + i + 24), _mm256_loadu_ps(yf + i + 24)));
	}
	for (; i + 8 <= n; i += 8)
		_mm256_storeu_ps(xf + i, _mm256_add_ps(_mm256_loadu_ps(xf + i), _mm256_loadu_ps(yf + i)));
	for (; i < n; i++)
		xf[i] += yf[i];
}

static void cpu_ffn_silu_chunk_avx(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_ffn_act_args *a		= ctx;
	const float *restrict g = a->g;
	const float *restrict u = a->u;
	float *restrict o		= a->o;
	int i					= begin;
	for (; i + 8 <= end; i += 8)
		_mm256_storeu_ps(o + i,
						 _mm256_mul_ps(vsilu_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
	for (; i < end; i++)
		o[i] = num_silu(g[i]) * u[i];
}

status_code cpu_ffn_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n) {
	cpu_priv		*p = self->priv;
	cpu_ffn_act_args a = {.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out)};
	cpu_run_batch_full(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, 2 * CPU_ELEMWISE_MIN_PER_THREAD,
					   cpu_ffn_silu_chunk_avx, &a);
	return OK;
}

static void cpu_ffn_gelu_chunk_avx(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_ffn_act_args *a		= ctx;
	const float *restrict g = a->g;
	const float *restrict u = a->u;
	float *restrict o		= a->o;
	int i					= begin;
	for (; i + 8 <= end; i += 8)
		_mm256_storeu_ps(o + i,
						 _mm256_mul_ps(vgelu_ps(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
	for (; i < end; i++)
		o[i] = num_gelu_tanh(g[i]) * u[i];
}

status_code cpu_ffn_activate_ex(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n, int activation) {
	cpu_priv		*p	= self->priv;
	cpu_ffn_act_args a	= {.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out)};
	tpool_chunk_fn	 fn = activation == 1 ? cpu_ffn_gelu_chunk_avx : cpu_ffn_silu_chunk_avx;
	cpu_run_batch_full(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, 2 * CPU_ELEMWISE_MIN_PER_THREAD, fn,
					   &a);
	return OK;
}

void cpu_ffn_act_batch_chunk(int begin, int end, int tid, void *ctx) {
	cpu_ffn_act_batch_job *j = ctx;
	tpool_chunk_fn fn		 = j->activation == 1 ? cpu_ffn_gelu_chunk_avx : cpu_ffn_silu_chunk_avx;
	for (int row = begin; row < end; row++) {
		cpu_ffn_act_args a = {
			.g = j->g + ((size_t)row * j->n),
			.u = j->u + ((size_t)row * j->n),
			.o = j->o + ((size_t)row * j->n),
		};
		fn(0, j->n, tid, &a);
	}
}

void cpu_ffn_down_act_chunk(int begin, int end, int tid, void *ctx) {
	cpu_ffn_down_act_args *a   = ctx;
	cpu_ffn_act_args	   sub = {.g = a->g, .u = a->u, .o = a->o};
	if (a->activation == 1)
		cpu_ffn_gelu_chunk_avx(begin, end, tid, &sub);
	else
		cpu_ffn_silu_chunk_avx(begin, end, tid, &sub);
}

void cpu_softcap_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_softcap_job *j		 = ctx;
	float			 inv_cap = j->inv_cap;
	float			 cap	 = j->cap;
	__m256			 vinv	 = _mm256_set1_ps(inv_cap);
	__m256			 vcap	 = _mm256_set1_ps(cap);
	int				 i		 = begin;
	for (; i + 8 <= end; i += 8) {
		__m256 x = _mm256_mul_ps(_mm256_loadu_ps(j->x + i), vinv);
		_mm256_storeu_ps(j->x + i, _mm256_mul_ps(vtanh_ps(x), vcap));
	}
	for (; i < end; i++)
		j->x[i] = cap * num_tanhf(j->x[i] * inv_cap);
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
			for (; jj + 8 <= hd; jj += 8) {
				_mm256_storeu_ps(qd + jj, _mm256_loadu_ps(src + jj));
				_mm256_storeu_ps(gd + jj, _mm256_loadu_ps(src + hd + jj));
			}
			for (; jj + 4 <= hd; jj += 4) {
				_mm_storeu_ps(qd + jj, _mm_loadu_ps(src + jj));
				_mm_storeu_ps(gd + jj, _mm_loadu_ps(src + hd + jj));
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

void cpu_attn_output_gate_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_attn_output_gate_job *j = ctx;
	int						  n = j->n;
	for (int row = begin; row < end; row++) {
		float		*o = j->out + (size_t)row * n;
		const float *g = j->gate + (size_t)row * n;
		int			 i = 0;
		for (; i + 8 <= n; i += 8) {
			__m256 gv  = _mm256_loadu_ps(g + i);
			__m256 sig = vsigmoid_ps(gv);
			_mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(o + i), sig));
		}
		for (; i < n; i++)
			o[i] *= num_sigmoidf(g[i]);
	}
}

void cpu_rmsnorm_add_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_add_batch_job *j	  = ctx;
	const int				   n	  = j->n;
	const float				  *w	  = j->w;
	const float				   oscale = j->out_scale;
	for (int row = begin; row < end; row++) {
		const float *xr		  = j->x + ((size_t)row * n);
		const float *rr		  = j->residual + ((size_t)row * n);
		float		*yr		  = j->y + ((size_t)row * n);
		double		 ss		  = rmsnorm_sum_sq(xr, n);
		float		 scale	  = num_rms_scale(ss, n, j->eps);
		__m256		 scale_v  = _mm256_set1_ps(scale);
		__m256		 oscale_v = _mm256_set1_ps(oscale);
		int			 i		  = 0;
		for (; i + 32 <= n; i += 32) {
			__m256 t0 = _mm256_mul_ps(_mm256_loadu_ps(xr + i), scale_v);
			__m256 t1 = _mm256_mul_ps(_mm256_loadu_ps(xr + i + 8), scale_v);
			__m256 t2 = _mm256_mul_ps(_mm256_loadu_ps(xr + i + 16), scale_v);
			__m256 t3 = _mm256_mul_ps(_mm256_loadu_ps(xr + i + 24), scale_v);
			_mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_fmadd_ps(t0, _mm256_loadu_ps(w + i),
																   _mm256_loadu_ps(rr + i)),
												   oscale_v));
			_mm256_storeu_ps(yr + i + 8,
							 _mm256_mul_ps(_mm256_fmadd_ps(t1, _mm256_loadu_ps(w + i + 8),
														   _mm256_loadu_ps(rr + i + 8)),
										   oscale_v));
			_mm256_storeu_ps(yr + i + 16,
							 _mm256_mul_ps(_mm256_fmadd_ps(t2, _mm256_loadu_ps(w + i + 16),
														   _mm256_loadu_ps(rr + i + 16)),
										   oscale_v));
			_mm256_storeu_ps(yr + i + 24,
							 _mm256_mul_ps(_mm256_fmadd_ps(t3, _mm256_loadu_ps(w + i + 24),
														   _mm256_loadu_ps(rr + i + 24)),
										   oscale_v));
		}
		for (; i + 8 <= n; i += 8) {
			__m256 t = _mm256_mul_ps(_mm256_loadu_ps(xr + i), scale_v);
			_mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_fmadd_ps(t, _mm256_loadu_ps(w + i),
																   _mm256_loadu_ps(rr + i)),
												   oscale_v));
		}
		for (; i < n; i++)
			yr[i] = fmaf(xr[i] * scale, w[i], rr[i]) * oscale;
	}
}

int32_t cpu_argmax_f32(const float *restrict logits, int vocab) {
	if (vocab <= 0)
		return 0;
	__m256		  best_v = _mm256_set1_ps(-INFINITY);
	__m256i		  best_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
	__m256i		  idx	 = best_i;
	const __m256i stride = _mm256_set1_epi32(8);
	int32_t		  i		 = 0;
	for (; i + 8 <= vocab; i += 8) {
		__m256 v	= _mm256_loadu_ps(logits + i);
		__m256 mask = _mm256_cmp_ps(v, best_v, _CMP_GT_OQ);
		best_v		= _mm256_blendv_ps(best_v, v, mask);
		best_i		= _mm256_blendv_epi8(best_i, idx, _mm256_castps_si256(mask));
		idx			= _mm256_add_epi32(idx, stride);
	}

	float	vals[8];
	int32_t idxs[8];
	_mm256_storeu_ps(vals, best_v);
	_mm256_storeu_si256((__m256i *)idxs, best_i);
	int	  best	= idxs[0];
	float bestv = vals[0];
	for (int k = 1; k < 8; k++) {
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


static void rmsnorm_inplace(float *x, const float *w, int n, float eps) {
	float  inv	 = num_rms_scale(rmsnorm_sum_sq(x, n), n, eps);
	__m256 inv_v = _mm256_set1_ps(inv);
	int	   i	 = 0;
	for (; i + 8 <= n; i += 8) {
		__m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_v);
		_mm256_storeu_ps(x + i, w ? _mm256_mul_ps(scaled, _mm256_loadu_ps(w + i)) : scaled);
	}
	for (; i < n; i++)
		x[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

status_code cpu_hc_final(backend *self, const hc_final_host_desc *d) {
	UNUSED(self);
	const __m256 n_hc_v = _mm256_set1_ps((float)d->n_hc);
	int			 i		= 0;
	for (; i + 8 <= d->dim; i += 8) {
		__m256 acc = _mm256_setzero_ps();
		for (int h = 0; h < d->n_hc; h++)
			acc = _mm256_add_ps(acc, _mm256_loadu_ps(d->hc + (size_t)h * d->dim + i));
		_mm256_storeu_ps(d->x + i, _mm256_div_ps(acc, n_hc_v));
	}
	for (; i < d->dim; i++) {
		float acc = 0.0f;
		for (int h = 0; h < d->n_hc; h++)
			acc += d->hc[(size_t)h * d->dim + i];
		d->x[i] = acc / (float)d->n_hc;
	}
	return OK;
}


static void kda_heads(int begin, int end, int tid, void *arg) {
	UNUSED(tid);
	kda_job *j = arg;
	cpu_kda_heads_range(j->state, j->q, j->k, j->v, j->g, j->beta, j->out, j->head_dim, begin, end);
}

status_code cpu_kda(backend *self, const kda_host_desc *d) {
	const int dim = d->dim, H = d->n_heads, S = d->head_dim, D = H * S;
	const int K = d->conv_kernel, hist = K - 1;

	float *q	= d->ws;
	float *k	= q + D;
	float *v	= k + D;
	float *g	= v + D;
	float *o	= g + D;
	float *g2	= o + D;
	float *tmp	= g2 + D;
	float *beta = tmp + S;

	status_code st = cpu_matmul_vec(self, &d->wq, d->x, q, D, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->wk, d->x, k, D, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->wv, d->x, v, D, dim);
	if (st != OK)
		return st;
	cpu_causal_conv_silu(d->conv_state, d->conv_q, q, D, K);
	cpu_causal_conv_silu(d->conv_state + (size_t)D * hist, d->conv_k, k, D, K);
	cpu_causal_conv_silu(d->conv_state + (size_t)2 * D * hist, d->conv_v, v, D, K);
	cpu_l2_normalize_heads(q, H, S);
	cpu_l2_normalize_heads(k, H, S);

	st = cpu_matmul_vec(self, &d->f_a, d->x, tmp, S, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->f_b, tmp, g, D, S);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->beta, d->x, beta, H, dim);
	if (st != OK)
		return st;
	cpu_kda_gates(g, beta, d->dt_bias, d->ssm_a, H, S, d->gate_lower_bound);

	kda_job job	 = {d->state, q, k, v, g, beta, o, S};
	tpool  *pool = self->get_pool ? self->get_pool(self) : NULL;
	if (pool && tpool_current_tid() < 0)
		tpool_parallel_for(pool, H, 1, kda_heads, &job);
	else
		kda_heads(0, H, -1, &job);

	st = cpu_matmul_vec(self, &d->g_a, d->x, tmp, S, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->g_b, tmp, g2, D, S);
	if (st != OK)
		return st;
	for (int h = 0; h < H; h++) {
		float *oh = o + (size_t)h * S;
		rmsnorm_inplace(oh, d->out_norm, S, d->norm_eps);
		for (int i = 0; i < S; i++)
			oh[i] *= num_sigmoidf(g2[h * S + i]);
	}
	return cpu_matmul_vec(self, &d->wo, o, d->out, dim, D);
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

	status_code st = cpu_matmul_vec(self, &d->q_a, d->x, qa, ql, dim);
	if (st != OK)
		return st;
	rmsnorm_inplace(qa, d->q_a_norm, ql, d->norm_eps);
	st = cpu_matmul_vec(self, &d->q_b, qa, q, H * qk, ql);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->kv_a, d->x, kv, R, dim);
	if (st != OK)
		return st;
	rmsnorm_inplace(kv, d->kv_a_norm, R, d->norm_eps);
	memcpy(d->latent_cache + (size_t)d->pos * R, kv, (size_t)R * sizeof(float));

	for (int h = 0; h < H; h++) {
		const float *qh = q + (size_t)h * qk;
		const float *kh = d->k_b + (size_t)h * R * qk;
		for (int r = 0; r < R; r++)
			q_abs[(size_t)h * R + r] = dot_f32(kh + (size_t)r * qk, qh, qk);
	}

	mla_job job	 = {q_abs,			d->latent_cache,		d->v_b, ho, scr, n_pos, R, vh,
					scratch_stride, 1.0f / sqrtf((float)qk)};
	tpool  *pool = self->get_pool ? self->get_pool(self) : NULL;
	if (pool && tpool_current_tid() < 0 && tpool_n_threads(pool) <= d->n_threads + 1)
		tpool_parallel_for(pool, H, 1, cpu_mla_heads_chunk, &job);
	else
		cpu_mla_heads_chunk(0, H, -1, &job);

	return cpu_matmul_vec(self, &d->wo, ho, d->out, dim, H * vh);
}

status_code cpu_ffn_activate_batch(backend *self, const buffer *gate, const buffer *up, buffer *out,
								   int n, int activation, int m) {
	cpu_priv			 *p	  = self->priv;
	cpu_ffn_act_batch_job job = {
		.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out), .n = n, .activation = activation};
	cpu_run_batch(p->pool, m, cpu_ffn_act_batch_chunk, &job);
	return OK;
}


status_code cpu_hc_pre(backend *self, const hc_pre_host_desc *d) {
	const int hc = d->n_hc, dim = d->dim, flat = hc * dim;
	if (hc != HC_SUPPORTED)
		return ERR_UNSUPPORTED;

	float *normed = d->ws;
	float *mixes  = normed + flat;
	memcpy(normed, d->stream, (size_t)flat * sizeof(float));
	rmsnorm_inplace(normed, NULL, flat, d->norm_eps);

	status_code st = cpu_matmul_vec(self, &d->fn, normed, mixes, hc_mix_dim(hc), flat);
	if (st != OK)
		return st;

	float pre[HC_SUPPORTED];
	for (int h = 0; h < hc; h++) {
		pre[h]	   = num_sigmoidf(fmaf(mixes[h], d->scale[0], d->base[h])) + d->eps;
		d->coef[h] = 2.0f * num_sigmoidf(fmaf(mixes[hc + h], d->scale[1], d->base[hc + h]));
	}
	float *comb = d->coef + hc;
	for (int j = 0; j < hc * hc; j++)
		comb[j] = fmaf(mixes[2 * hc + j], d->scale[2], d->base[2 * hc + j]);
	cpu_hc_sinkhorn(comb, d->sinkhorn_iters, d->eps);

	int i = 0;
	for (; i + 8 <= dim; i += 8) {
		__m256 acc = _mm256_setzero_ps();
		for (int h = 0; h < hc; h++)
			acc = _mm256_fmadd_ps(_mm256_set1_ps(pre[h]),
								  _mm256_loadu_ps(d->stream + (size_t)h * dim + i), acc);
		_mm256_storeu_ps(d->x + i, acc);
	}
	for (; i < dim; i++) {
		float acc = 0.0f;
		for (int h = 0; h < hc; h++)
			acc = fmaf(pre[h], d->stream[(size_t)h * dim + i], acc);
		d->x[i] = acc;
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
		float *dst = d->hc_next + (size_t)dst_h * dim;
		int	   i   = 0;
		for (; i + 8 <= dim; i += 8) {
			__m256 acc = _mm256_mul_ps(_mm256_loadu_ps(d->sub + i), _mm256_set1_ps(post[dst_h]));
			for (int src_h = 0; src_h < hc; src_h++)
				acc = _mm256_fmadd_ps(_mm256_loadu_ps(d->hc_cur + (size_t)src_h * dim + i),
									  _mm256_set1_ps(comb[dst_h + src_h * hc]), acc);
			_mm256_storeu_ps(dst + i, acc);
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



