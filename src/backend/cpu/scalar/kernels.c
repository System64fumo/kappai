#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/scalar/kernels.h"
#include "model.h"
#include "moe/moe_stream.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void cpu_rope_one(float *v, int n_heads, int head_dim, const float *rope_cos, const float *rope_sin,
				  int neox) {
	int half = head_dim / 2;
	if (neox) {
		rope_rotate_neox(v, n_heads, head_dim, head_dim, rope_cos, rope_sin);
		return;
	}
	for (int h = 0; h < n_heads; h++) {
		float *vh = v + ((size_t)h * head_dim);
		for (int j = 0; j < half; j++) {
			float c			= rope_cos[j];
			float s			= rope_sin[j];
			float v0		= vh[2 * j];
			float v1		= vh[(2 * j) + 1];
			vh[2 * j]		= fmaf(-v1, s, v0 * c);
			vh[(2 * j) + 1] = fmaf(v0, s, v1 * c);
		}
	}
}

static status_code cpu_rope_one_factored(cpu_priv *p, float *v, int n_heads, int head_dim, int pos,
										 float theta, const float *freq_factors, int neox) {
	float	   *cs;
	status_code st = cpu_rope_cs_cached(p, head_dim, pos, theta, freq_factors, &cs);
	if (st != OK)
		return st;
	rope_rotate_rows(v, n_heads, head_dim, head_dim / 2, cs, neox);
	return OK;
}

status_code cpu_rope_ext(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
						 const float *rope_cos_base, const float *rope_sin_base,
						 const float *freq_factors) {
	cpu_priv *p = self->priv;
	if (freq_factors) {
		status_code err = cpu_rope_one_factored(p, cpu_f32(vec), n_heads, head_dim, pos,
												self->rope_theta, freq_factors, self->rope_neox);
		if (err)
			return err;
	} else {
		int			 half	  = head_dim / 2;
		const float *rope_cos = rope_cos_base + ((size_t)pos * half);
		const float *rope_sin = rope_sin_base + ((size_t)pos * half);
		cpu_rope_one(cpu_f32(vec), n_heads, head_dim, rope_cos, rope_sin, self->rope_neox);
	}
	return OK;
}

static void cpu_rope_ext_batch_row(float *v, int n_heads, int half, const float *cs, int neox) {
	rope_rotate_rows(v, n_heads, half * 2, half, cs, neox);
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
			cpu_rope_ext_batch_row(v, j->n_heads, half, cs, j->neox);
		} else {
			const float *rc = j->cos_base + ((size_t)pos * half);
			const float *rs = j->sin_base + ((size_t)pos * half);
			for (int h = 0; h < j->n_heads; h++) {
				float *vh = v + ((size_t)h * j->head_dim);
				for (int jj = 0; jj < half; jj++) {
					float c = rc[jj];
					float s = rs[jj];
					if (j->neox) {
						float v0	  = vh[jj];
						float v1	  = vh[jj + half];
						vh[jj]		  = fmaf(-v1, s, v0 * c);
						vh[jj + half] = fmaf(v0, s, v1 * c);
					} else {
						float v0		 = vh[2 * jj];
						float v1		 = vh[(2 * jj) + 1];
						vh[2 * jj]		 = fmaf(-v1, s, v0 * c);
						vh[(2 * jj) + 1] = fmaf(v0, s, v1 * c);
					}
				}
			}
		}
	}
}


status_code cpu_ffn_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n) {
	return cpu_ffn_activate_batch(self, gate, up, out, n, 0, 1);
}

status_code cpu_ffn_activate_ex(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n, int activation) {
	return cpu_ffn_activate_batch(self, gate, up, out, n, activation, 1);
}

void cpu_add_inplace_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	float	   **pp = ctx;
	float		*x	= pp[0];
	const float *y	= pp[1];
	for (int i = begin; i < end; i++)
		x[i] += y[i];
}

void cpu_ffn_act_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_ffn_act_batch_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float *g = j->g + ((size_t)row * j->n);
		const float *u = j->u + ((size_t)row * j->n);
		float		*o = j->o + ((size_t)row * j->n);
		if (j->activation == 1) {
			for (int i = 0; i < j->n; i++)
				o[i] = num_gelu_tanh(g[i]) * u[i];
		} else {
			for (int i = 0; i < j->n; i++) {
				float gv = g[i];
				o[i]	 = gv / (1.0f + num_expf(-gv)) * u[i];
			}
		}
	}
}


void cpu_rmsnorm_add_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_add_batch_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float *xr	   = j->x + ((size_t)row * j->n);
		const float *rr	   = j->residual + ((size_t)row * j->n);
		float		*yr	   = j->y + ((size_t)row * j->n);
		double		 ss	   = rmsnorm_sum_sq(xr, j->n);
		float		 scale = num_rms_scale(ss, j->n, j->eps);
		for (int i = 0; i < j->n; i++) {
			float nw = (xr[i] * scale) * j->w[i];
			yr[i] = (rr[i] + nw) * j->out_scale;
		}
	}
}

void cpu_softcap_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_softcap_job *j		 = ctx;
	float			*x		 = j->x;
	float			 inv_cap = j->inv_cap;
	float			 cap	 = j->cap;
	for (int i = begin; i < end; i++)
		x[i] = cap * num_tanhf(x[i] * inv_cap);
}

void cpu_split_qgate_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_split_qgate_job *j			  = ctx;
	int					 q_out		  = j->n_heads * j->head_dim;
	int					 mixed_stride = 2 * q_out;
	for (int row = begin; row < end; row++) {
		const float *src = j->mixed + (size_t)row * mixed_stride;
		float		*qd	 = j->q + (size_t)row * q_out;
		float		*gd	 = j->gate + (size_t)row * q_out;
		for (int h = 0; h < j->n_heads; h++, src += 2 * j->head_dim) {
			for (int jj = 0; jj < j->head_dim; jj++) {
				qd[jj] = src[jj];
				gd[jj] = src[jj + j->head_dim];
			}
			qd += j->head_dim;
			gd += j->head_dim;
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
		for (int i = 0; i < n; i++)
			o[i] *= num_sigmoidf(g[i]);
	}
}

void cpu_partial_rope_qk_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_partial_rope_qk_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float *cosv = j->cos_base + (size_t)(j->pos0 + row) * j->half;
		const float *sinv = j->sin_base + (size_t)(j->pos0 + row) * j->half;
		rope_rotate_neox(j->q + (size_t)row * j->qn, j->n_heads, j->head_dim, j->rope_dim, cosv,
						 sinv);
		rope_rotate_neox(j->k + (size_t)row * j->kn, j->n_kv_heads, j->head_dim, j->rope_dim, cosv,
						 sinv);
	}
}

void cpu_ffn_down_act_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_ffn_down_act_args *a = ctx;
	const float *restrict g	 = a->g;
	const float *restrict u	 = a->u;
	float *restrict o		 = a->o;
	if (a->activation == 1) {
		for (int i = begin; i < end; i++)
			o[i] = num_gelu_tanh(g[i]) * u[i];
	} else {
		for (int i = begin; i < end; i++) {
			float gv = g[i];
			o[i]	 = gv / (1.0f + num_expf(-gv)) * u[i];
		}
	}
}

int32_t cpu_argmax_f32(const float *logits, int vocab) {
	if (vocab <= 0)
		return 0;
	int32_t best  = 0;
	float	bestv = logits[0];
	for (int i = 1; i < vocab; i++)
		if (logits[i] > bestv) {
			bestv = logits[i];
			best  = i;
		}
	return best;
}

static void rmsnorm_inplace(float *x, const float *w, int n, float eps) {
	float inv = num_rms_scale(rmsnorm_sum_sq(x, n), n, eps);
	for (int i = 0; i < n; i++)
		x[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

status_code cpu_hc_final(backend *self, const hc_final_host_desc *d) {
	UNUSED(self);
	for (int i = 0; i < d->dim; i++) {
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

	for (int i = 0; i < dim; i++) {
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
		for (int i = 0; i < dim; i++) {
			float acc = d->sub[i] * post[dst_h];
			for (int src_h = 0; src_h < hc; src_h++)
				acc = fmaf(d->hc_cur[(size_t)src_h * dim + i], comb[dst_h + src_h * hc], acc);
			dst[i] = acc;
		}
	}
	return OK;
}

