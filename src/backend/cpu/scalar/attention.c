#include "backend/cpu/scalar/attention.h"
#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "model.h"
#include "moe/moe_stream.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ATTN_DEC_WG 64

typedef struct {
	const float *qf;
	float		*outf;
	const float *k_b;
	const float *v_b;
	uint32_t	 k_b_type, v_b_type;
	const float *layer_c;
	const float *k_pe_rot_all;
	const float *rope_cos_base;
	const float *rope_sin_base;
	int			 qk_head;
	int			 qk_rope;
	int			 qk_nope;
	int			 v_head;
	int			 kv_lora;
	int			 total_dim;
	int			 pos;
	float		 scale;
} cpu_attn_mla_job;

float dot8(const float *restrict a, const float *restrict b, int head_dim) {
	float a0	  = 0;
	float a1	  = 0;
	float a2	  = 0;
	float a3	  = 0;
	int	  d		  = 0;
	int	  hd_main = head_dim - (head_dim % 8);
	for (; d < hd_main; d += 8) {
		a0 += (a[d] * b[d]) + (a[d + 4] * b[d + 4]);
		a1 += (a[d + 1] * b[d + 1]) + (a[d + 5] * b[d + 5]);
		a2 += (a[d + 2] * b[d + 2]) + (a[d + 6] * b[d + 6]);
		a3 += (a[d + 3] * b[d + 3]) + (a[d + 7] * b[d + 7]);
	}
	for (; d < head_dim; d++)
		a0 += a[d] * b[d];
	return (a0 + a1) + (a2 + a3);
}

float dot8_f16(const float *restrict a, const uint16_t *restrict b, int head_dim) {
	return num_dot_f32_f16(a, b, head_dim);
}

static inline float dot8_q8_0(const float *restrict a, const uint8_t *restrict block_ptr,
							  int head_dim) {
	int	  n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	float sum	   = 0.0f;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32(blk->d);
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;
		float partial = 0.0f;
		for (int j = 0; j < n; j++)
			partial += a[base + j] * (float)blk->qs[j];
		sum += partial * d;
	}
	return sum;
}

static inline void accum_v_q8_0(float *restrict out_h, const uint8_t *restrict block_ptr,
								float weight, int head_dim) {
	int n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32(blk->d) * weight;
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;
		for (int j = 0; j < n; j++)
			out_h[base + j] = fmaf((float)blk->qs[j], d, out_h[base + j]);
	}
}

static void cpu_attention_inner_q8_0(const uint8_t *k_slice, const uint8_t *v_slice,
									 size_t kv_stride_bytes, const float *qh, float *out_h,
									 int head_dim, int n_pos, float scale, int flash_attn,
									 float *scores) {
	if (flash_attn) {
		float M					= -INFINITY;
		float S					= 0.0f;
		float VKQ[HEAD_DIM_MAX] = {0};
		for (int t = 0; t < n_pos; t++) {
			const uint8_t *kt = k_slice + ((size_t)t * kv_stride_bytes);
			float		   ss = dot8_q8_0(qh, kt, head_dim) * scale;
			float		   ms = 1.0f;
			float		   vs = 1.0f;
			if (ss > M) {
				float Mold = M;
				M		   = ss;
				ms		   = num_expf(Mold - M);
				for (int d = 0; d < head_dim; d++)
					VKQ[d] *= ms;
			} else {
				vs = num_expf(ss - M);
			}
			const uint8_t *vt = v_slice + ((size_t)t * kv_stride_bytes);
			accum_v_q8_0(VKQ, vt, vs, head_dim);
			S = (S * ms) + vs;
		}
		float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
		for (int d = 0; d < head_dim; d++)
			out_h[d] = VKQ[d] * S_inv;
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint8_t *kt = k_slice + ((size_t)t * kv_stride_bytes);
		scores[t]		  = dot8_q8_0(qh, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	memset(out_h, 0, (size_t)head_dim * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const uint8_t *vt = v_slice + ((size_t)t * kv_stride_bytes);
		accum_v_q8_0(out_h, vt, scores[t], head_dim);
	}
	for (int d = 0; d < head_dim; d++)
		out_h[d] *= inv;
}

static void cpu_attention_inner(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
								const float *qh, float *out_h, int head_dim, int n_pos, float scale,
								int flash_attn, float *scores) {
	if (flash_attn) {
		float M					= -INFINITY;
		float S					= 0.0f;
		float VKQ[HEAD_DIM_MAX] = {0};
		int	  t					= 0;
		for (; t + NUM_ATTN_BLOCK <= n_pos; t += NUM_ATTN_BLOCK) {
			float sb[NUM_ATTN_BLOCK];
			for (int i = 0; i < NUM_ATTN_BLOCK; i++)
				sb[i] = dot8_f16(qh, k_slice + ((size_t)(t + i) * kv_stride), head_dim) * scale;
			float bmax	= fmaxf(fmaxf(sb[0], sb[1]), fmaxf(sb[2], sb[3]));
			float M_new = bmax > M ? bmax : M;
			float alpha = (S > 0.0f && bmax > M) ? num_expf(M - M_new) : 1.0f;
			float w[NUM_ATTN_BLOCK];
			for (int i = 0; i < NUM_ATTN_BLOCK; i++)
				w[i] = num_expf(sb[i] - M_new);
			if (alpha != 1.0f)
				for (int d = 0; d < head_dim; d++)
					VKQ[d] *= alpha;
			for (int i = 0; i < NUM_ATTN_BLOCK; i++) {
				const uint16_t *vt = v_slice + ((size_t)(t + i) * kv_stride);
				for (int d = 0; d < head_dim; d++)
					VKQ[d] = fmaf(f16_to_f32(vt[d]), w[i], VKQ[d]);
			}
			S = fmaf(S, alpha, attn_block_sum4(w));
			M = M_new;
		}
		for (; t < n_pos; t++) {
			float ss	= dot8_f16(qh, k_slice + ((size_t)t * kv_stride), head_dim) * scale;
			float M_new = ss > M ? ss : M;
			float alpha = S > 0.0f ? num_expf(M - M_new) : 1.0f;
			float vs	= num_expf(ss - M_new);
			if (alpha != 1.0f)
				for (int d = 0; d < head_dim; d++)
					VKQ[d] *= alpha;
			const uint16_t *vt = v_slice + ((size_t)t * kv_stride);
			for (int d = 0; d < head_dim; d++)
				VKQ[d] = fmaf(f16_to_f32(vt[d]), vs, VKQ[d]);
			S = fmaf(S, alpha, vs);
			M = M_new;
		}
		float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
		for (int d = 0; d < head_dim; d++)
			out_h[d] = VKQ[d] * S_inv;
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint16_t *kt = k_slice + ((size_t)t * kv_stride);
		scores[t]		   = dot8_f16(qh, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	if (n_pos > 0) {
		float			sv0 = scores[0];
		const uint16_t *vt0 = v_slice;
		for (int d = 0; d < head_dim; d++)
			out_h[d] = sv0 * f16_to_f32(vt0[d]);
	}
	for (int t = 1; t < n_pos; t++) {
		float			sv = scores[t];
		const uint16_t *vt = v_slice + ((size_t)t * kv_stride);
		for (int d = 0; d < head_dim; d++)
			out_h[d] += sv * f16_to_f32(vt[d]);
	}
	for (int d = 0; d < head_dim; d++)
		out_h[d] *= inv;
}

static void cpu_attn_head_chunk(int begin, int end, int tid, void *ctx) {
	cpu_attn_job *j		 = ctx;
	float		 *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, j->n_pos);
	for (int h = begin; h < end; h++) {
		int			 kvh   = h / j->n_groups;
		const float *qh	   = j->qf + ((size_t)h * j->head_dim);
		float		*out_h = j->outf + ((size_t)h * j->head_dim);
		if (j->decode_order && j->kv_quant == KV_QUANT_F16) {
			const uint16_t *k16 = j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint16_t *v16 = j->vl_base + ((size_t)kvh * j->kvh_stride);
			if (j->flash_attn)
				cpu_attention_flash_f16_llama(k16, v16, j->hd_stride, qh, out_h, j->head_dim,
											  j->n_pos, j->scale);
			else
				cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim, j->n_pos,
										 j->n_heads, j->scale);
			continue;
		}
		if (j->kv_quant == KV_QUANT_Q8_0) {
			const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride);
			cpu_attention_inner_q8_0(k_slice, v_slice, (size_t)j->hd_stride, qh, out_h, j->head_dim,
									 j->n_pos, j->scale, j->flash_attn, scores);
		} else {
			const uint16_t *k_slice = j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint16_t *v_slice = j->vl_base + ((size_t)kvh * j->kvh_stride);
			cpu_attention_inner(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim, j->n_pos,
								j->scale, j->flash_attn, scores);
		}
	}
}

static void cpu_attn_kvh_chunk(int begin, int end, int tid, void *ctx) {
	cpu_attn_job *j		 = ctx;
	float		 *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, j->n_pos);
	for (int kvh = begin; kvh < end; kvh++) {
		int h_start = kvh * j->n_groups;
		int h_end	= h_start + j->n_groups;
		if (h_end > j->n_heads)
			h_end = j->n_heads;
		const void *k_slice;
		const void *v_slice;
		if (j->kv_quant == KV_QUANT_Q8_0) {
			k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride);
			v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride);
		} else {
			k_slice = j->kl_base + ((size_t)kvh * j->kvh_stride);
			v_slice = j->vl_base + ((size_t)kvh * j->kvh_stride);
		}
		for (int h = h_start; h < h_end; h++) {
			const float *qh	   = j->qf + ((size_t)h * j->head_dim);
			float		*out_h = j->outf + ((size_t)h * j->head_dim);
			if (j->decode_order && j->kv_quant == KV_QUANT_F16) {
				const uint16_t *k16 = j->kl_base + ((size_t)kvh * j->kvh_stride);
				const uint16_t *v16 = j->vl_base + ((size_t)kvh * j->kvh_stride);
				if (j->flash_attn)
					cpu_attention_flash_f16_llama(k16, v16, j->hd_stride, qh, out_h, j->head_dim,
												  j->n_pos, j->scale);
				else
					cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim,
											 j->n_pos, j->n_heads, j->scale);
				continue;
			}
			if (j->kv_quant == KV_QUANT_Q8_0) {
				cpu_attention_inner_q8_0(k_slice, v_slice, (size_t)j->hd_stride, qh, out_h,
										 j->head_dim, j->n_pos, j->scale, j->flash_attn, scores);
			} else {
				cpu_attention_inner(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim,
									j->n_pos, j->scale, j->flash_attn, scores);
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
	const float *qf		  = cpu_cf32(q);
	float		*outf	  = cpu_f32(out);

	int hd_stride_elems = head_dim;

	int attn_start = 0;
	int n_pos	   = pos + 1;
	if (sliding_window > 0 && n_pos > sliding_window) {
		attn_start = n_pos - sliding_window;
		n_pos	   = sliding_window;
	}
	cpu_kv_window_to_slots(p, layer, &attn_start, &n_pos);

	int cur_tid		= tpool_current_tid();
	int can_recurse = (cur_tid < 0);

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
								.kv_quant	= KV_QUANT_Q8_0};
			if (n_groups > 1)
				tpool_parallel_for(p->pool, n_active, 1, cpu_attn_kvh_chunk, &job);
			else
				tpool_parallel_for(p->pool, n_heads, 1, cpu_attn_head_chunk, &job);
			return OK;
		}

		float *scores = flash_attn ? NULL : cpu_grow_scores(p, cur_tid, n_pos);
		for (int h = 0; h < n_heads; h++) {
			int			   kvh	   = h / n_groups;
			const uint8_t *k_slice = kl_base + ((size_t)kvh * kvh_stride);
			const uint8_t *v_slice = vl_base + ((size_t)kvh * kvh_stride);
			const float	  *qh	   = qf + ((size_t)h * head_dim);
			float		  *out_h   = outf + ((size_t)h * head_dim);
			cpu_attention_inner_q8_0(k_slice, v_slice, elem_stride, qh, out_h, head_dim, n_pos,
									 scale, flash_attn, scores);
		}
		return OK;
	}

	int	   hd_stride	= hd_stride_elems;
	size_t kvh_stride	= cpu_kv_layer_rows(p, layer, n_ctx) * hd_stride;
	size_t layer_stride = (size_t)n_kv_heads * kvh_stride;
	size_t layer_base	= cpu_kv_layer_base(p, layer, layer_stride, sizeof(uint16_t));

	uint16_t *kl_base = (uint16_t *)k_cache->handle + layer_base;
	uint16_t *vl_base = (uint16_t *)v_cache->handle + layer_base;
	kl_base += (size_t)attn_start * hd_stride;
	vl_base += (size_t)attn_start * hd_stride;

	if (can_recurse && p->pool && p->thread_scratch && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)head_dim >= ATTN_POOL_MIN_WORK) {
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
							.scale		  = scale,
							.kvh_stride	  = kvh_stride,
							.p			  = p,
							.kv_quant	  = KV_QUANT_F16};
		if (n_groups > 1)
			tpool_parallel_for(p->pool, n_active, 1, cpu_attn_kvh_chunk, &job);
		else
			tpool_parallel_for(p->pool, n_heads, 1, cpu_attn_head_chunk, &job);
		return OK;
	}

	float *scores = flash_attn ? NULL : cpu_grow_scores(p, cur_tid, n_pos);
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

void cpu_attn_batch_chunk(int begin, int end, int tid, void *ctx) {
	cpu_attn_batch_job *j			= ctx;
	int					need_scores = j->pos_start + j->m;
	if (j->kv_rows && (size_t)need_scores > j->kv_rows)
		need_scores = (int)j->kv_rows;
	float *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, need_scores);

	for (int idx = begin; idx < end; idx++) {
		int dispatch_row = idx / j->n_heads;
		int h			 = idx % j->n_heads;

		int row = j->bitrev_perm ? j->bitrev_perm[dispatch_row] : dispatch_row;
		if (row >= j->m)
			continue;

		int pos		   = j->pos_start + row;
		int n_pos	   = j->n_keys > 0 ? j->n_keys : pos + 1;
		int attn_start = 0;
		if (j->sliding_window > 0 && n_pos > j->sliding_window) {
			attn_start = n_pos - j->sliding_window;
			n_pos	   = j->sliding_window;
		}
		cpu_kv_window_to_slots_base(j->kv_base, &attn_start, &n_pos);

		int			 kvh   = h / j->n_groups;
		const float *qh	   = j->qf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
		float		*out_h = j->outf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
		if (j->p->kv_quant == KV_QUANT_F16 && !j->kv_f32 && j->flash_attn) {
			const uint16_t *k16 =
				j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const uint16_t *v16 =
				j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_flash_f16_llama(k16, v16, j->hd_stride, qh, out_h, j->head_dim, n_pos,
										  j->scale);
			continue;
		}
		if (j->kv_f32) {
			const float *k_slice =
				j->klf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const float *v_slice =
				j->vlf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_inner_f32_fallback(k_slice, v_slice, j->hd_stride, j->key_pos, qh, out_h,
											 j->head_dim, n_pos, j->scale, j->flash_attn, scores);
			continue;
		}
		if (j->decode_order && j->p->kv_quant == KV_QUANT_F16) {
			const uint16_t *k16 =
				j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const uint16_t *v16 =
				j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim, n_pos,
									 j->n_heads, j->scale);
			continue;
		}
		if (j->p->kv_quant == KV_QUANT_Q8_0) {
			const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride) +
									 ((size_t)attn_start * (size_t)j->hd_stride);
			const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride) +
									 ((size_t)attn_start * (size_t)j->hd_stride);
			cpu_attention_inner_q8_0(k_slice, v_slice, (size_t)j->hd_stride, qh, out_h, j->head_dim,
									 n_pos, j->scale, j->flash_attn, scores);
		} else {
			const uint16_t *k_slice =
				j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const uint16_t *v_slice =
				j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_inner(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim, n_pos,
								j->scale, j->flash_attn, scores);
		}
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

	cpu_attn_batch_job job = {.kl_base		  = view.k_base,
							  .vl_base		  = view.v_base,
							  .qf			  = cpu_cf32(q),
							  .outf			  = cpu_f32(out),
							  .n_groups		  = n_groups,
							  .head_dim		  = head_dim,
							  .hd_stride	  = view.hd_stride,
							  .n_heads		  = n_heads,
							  .pos_start	  = pos_start,
							  .m			  = m,
							  .sliding_window = sliding_window,
							  .flash_attn	  = flash_attn,
							  .decode_order	  = 1,
							  .scale		  = scale,
							  .kvh_stride	  = view.kvh_stride,
							  .p			  = p,
							  .bitrev_perm	  = bitrev_perm,
							  .kv_rows		  = rows,
							  .kv_base		  = base};

	int total		= use_bitrev ? (n_heads * m_pow2) : (n_heads * m);
	int cur_tid		= tpool_current_tid();
	int can_recurse = (cur_tid < 0);
	if (can_recurse && p->pool && p->thread_scratch && total >= 2) {
		tpool_parallel_for(p->pool, total, 1, cpu_attn_batch_chunk, &job);
	} else {
		cpu_attn_batch_chunk(0, total, 0, &job);
	}

	return OK;
}

static void cpu_attn_mla_head_compute(const cpu_attn_mla_job *j, int h) {
	int				  half_rope = j->qk_rope / 2;
	cpu_mla_head_args args		= {
		.q_src		  = j->qf + ((size_t)h * j->qk_head),
		.rope_cos	  = j->rope_cos_base + ((size_t)j->pos * half_rope),
		.rope_sin	  = j->rope_sin_base + ((size_t)j->pos * half_rope),
		.k_b_h		  = cpu_mla_head_weight(j->k_b, j->k_b_type, h, j->qk_nope * j->kv_lora, 0),
		.v_b_h		  = cpu_mla_head_weight(j->v_b, j->v_b_type, h, j->kv_lora * j->v_head, 1),
		.layer_c	  = j->layer_c,
		.k_pe_rot_all = j->k_pe_rot_all,
		.qk_head	  = j->qk_head,
		.qk_nope	  = j->qk_nope,
		.qk_rope	  = j->qk_rope,
		.kv_lora	  = j->kv_lora,
		.v_head		  = j->v_head,
		.total_dim	  = j->total_dim,
		.n_pos		  = j->pos + 1,
		.scale		  = j->scale,
	};
	cpu_mla_head_canonical(&args, j->outf + ((size_t)h * j->v_head));
}

static void cpu_attn_mla_head_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_attn_mla_job *j = ctx;
	for (int h = begin; h < end; h++)
		cpu_attn_mla_head_compute(j, h);
}

status_code cpu_attention_mla(backend *self, const buffer *q, const buffer *kv_cache,
							  const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
							  int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
							  int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
							  const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
							  float scale) {
	cpu_priv	*p			  = self->priv;
	int			 total_dim	  = kv_lora + qk_rope;
	const float *qf			  = cpu_cf32(q);
	float		*outf		  = cpu_f32(out);
	const float *cache		  = cpu_cf32(kv_cache);
	const float *k_b		  = cpu_cf32(k_b_w);
	const float *v_b		  = cpu_cf32(v_b_w);
	size_t		 layer_stride = (size_t)total_dim * (size_t)n_ctx;
	const float *layer_c	  = cache + ((size_t)layer * layer_stride);

	int n_pos	  = pos + 1;
	int half_rope = qk_rope / 2;

	size_t krot_need = (size_t)n_pos * qk_rope * sizeof(float);
	grow_buf_ensure(&p->mla_krot.buf, krot_need, 1);
	float *k_pe_rot_all = p->mla_krot.buf.p;

	int cached_n_pos = p->mla_krot.n_pos_cached;
	int can_incr =
		(cached_n_pos == n_pos - 1) && (p->mla_krot.layer_cached == layer) &&
		(p->mla_krot.layer_c_cached == layer_c) && (p->mla_krot.total_dim_cached == total_dim) &&
		(p->mla_krot.kv_lora_cached == kv_lora) && (p->mla_krot.qk_rope_cached == qk_rope) &&
		(p->mla_krot.half_rope_cached == half_rope);

	if (can_incr && n_pos >= 1) {
		int			 t			= n_pos - 1;
		const float *slot		= layer_c + ((size_t)t * total_dim);
		const float *k_pe		= slot + kv_lora;
		const float *t_rope_cos = rope_cos_base + ((size_t)t * half_rope);
		const float *t_rope_sin = rope_sin_base + ((size_t)t * half_rope);
		float		*dst		= k_pe_rot_all + ((size_t)t * qk_rope);
		for (int j = 0; j < half_rope; j++) {
			float c			 = t_rope_cos[j];
			float s			 = t_rope_sin[j];
			float a			 = k_pe[2 * j];
			float b			 = k_pe[(2 * j) + 1];
			dst[2 * j]		 = fmaf(a, c, -(b * s));
			dst[(2 * j) + 1] = fmaf(a, s, b * c);
		}
		p->mla_krot.n_pos_cached = n_pos;
	} else {
		for (int t = 0; t < n_pos; t++) {
			const float *slot		= layer_c + ((size_t)t * total_dim);
			const float *k_pe		= slot + kv_lora;
			const float *t_rope_cos = rope_cos_base + ((size_t)t * half_rope);
			const float *t_rope_sin = rope_sin_base + ((size_t)t * half_rope);
			float		*dst		= k_pe_rot_all + ((size_t)t * qk_rope);
			for (int j = 0; j < half_rope; j++) {
				float c			 = t_rope_cos[j];
				float s			 = t_rope_sin[j];
				float a			 = k_pe[2 * j];
				float b			 = k_pe[(2 * j) + 1];
				dst[2 * j]		 = fmaf(a, c, -(b * s));
				dst[(2 * j) + 1] = fmaf(a, s, b * c);
			}
		}
		p->mla_krot.layer_c_cached	 = layer_c;
		p->mla_krot.layer_cached	 = layer;
		p->mla_krot.total_dim_cached = total_dim;
		p->mla_krot.kv_lora_cached	 = kv_lora;
		p->mla_krot.qk_rope_cached	 = qk_rope;
		p->mla_krot.half_rope_cached = half_rope;
		p->mla_krot.n_pos_cached	 = n_pos;
	}

	for (int i = 0; i < n_heads * v_head; i++)
		outf[i] = 0.0f;

	cpu_attn_mla_job job = {
		.qf			   = qf,
		.outf		   = outf,
		.k_b		   = k_b,
		.v_b		   = v_b,
		.k_b_type	   = k_b_type,
		.v_b_type	   = v_b_type,
		.layer_c	   = layer_c,
		.k_pe_rot_all  = k_pe_rot_all,
		.rope_cos_base = rope_cos_base,
		.rope_sin_base = rope_sin_base,
		.qk_head	   = qk_head,
		.qk_rope	   = qk_rope,
		.qk_nope	   = qk_nope,
		.v_head		   = v_head,
		.kv_lora	   = kv_lora,
		.total_dim	   = total_dim,
		.pos		   = pos,
		.scale		   = scale,
	};

	if (p->pool && p->thread_scratch && n_heads >= 2) {
		tpool_parallel_for(p->pool, n_heads, 1, cpu_attn_mla_head_chunk, &job);
		return OK;
	}

	for (int h = 0; h < n_heads; h++)
		cpu_attn_mla_head_compute(&job, h);

	return OK;
}

static inline float attn_dec_score_c(const float *restrict qh, const uint16_t *restrict kt,
									 int dim) {
	float lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	int	  i		= 0;
	for (; i + 8 <= dim; i += 8) {
		for (int j = 0; j < 4; j++)
			lo[j] = fmaf(qh[i + j], f16_to_f32(kt[i + j]), lo[j]);
		for (int j = 0; j < 4; j++)
			hi[j] = fmaf(qh[i + 4 + j], f16_to_f32(kt[i + 4 + j]), hi[j]);
	}
	for (int j = 0; i < dim; i++, j++) {
		if (j < 4)
			lo[j] = fmaf(qh[i], f16_to_f32(kt[i]), lo[j]);
		else
			hi[j - 4] = fmaf(qh[i], f16_to_f32(kt[i]), hi[j - 4]);
	}
	float tlo = (lo[0] + lo[1]) + (lo[2] + lo[3]);
	float thi = (hi[0] + hi[1]) + (hi[2] + hi[3]);
	return tlo + thi;
}

static inline int attn_dec_split_groups(int pairs) {
	return pairs > ATTN_DEC_WG / 2 ? 1 : ATTN_DEC_WG / pairs;
}

static inline int attn_dec_n_splits(int n_pos, int n_heads) {
	int chunk = (256 + n_heads - 1) / n_heads;
	if (chunk > 64)
		chunk = 64;
	int n_splits = (n_pos + 16 - 1) / 16;
	if (n_splits > chunk)
		n_splits = chunk;
	return n_splits < 1 ? 1 : n_splits;
}

static inline float attn_dec_tile_max(const float *scor) {
	float mp[ATTN_DEC_WG / 4];
	for (int b = 0; b < ATTN_DEC_WG / 4; b++)
		mp[b] =
			fmaxf(fmaxf(scor[b * 4 + 0], scor[b * 4 + 1]), fmaxf(scor[b * 4 + 2], scor[b * 4 + 3]));
	float m_tile = mp[0];
	for (int b = 1; b < ATTN_DEC_WG / 4; b++)
		m_tile = fmaxf(m_tile, mp[b]);
	return m_tile;
}

static inline void attn_dec_collapse_groups(const float *o_g, const float *l_g, int pairs,
											int split_groups, float *o_split, float *l_split) {
	for (int p = 0; p < pairs; p++) {
		float o0 = o_g[p * 2];
		float o1 = o_g[p * 2 + 1];
		for (int g = 1; g < split_groups; g++) {
			o0 += o_g[((size_t)g * pairs + p) * 2];
			o1 += o_g[((size_t)g * pairs + p) * 2 + 1];
		}
		o_split[p * 2]	   = o0;
		o_split[p * 2 + 1] = o1;
	}
	float l = l_g[0];
	for (int g = 1; g < split_groups; g++)
		l += l_g[(size_t)g * pairs];
	*l_split = l;
}

static inline void attn_dec_merge_splits(const float *o_s, const float *l_s, const float *m_s,
										 float *red, int n_splits, int pairs, float *out_h) {
	if (n_splits == 1) {
		float inv = l_s[0] > 0.0f ? 1.0f / l_s[0] : 0.0f;
		for (int p = 0; p < pairs; p++) {
			out_h[2 * p]	 = o_s[p * 2] * inv;
			out_h[2 * p + 1] = o_s[p * 2 + 1] * inv;
		}
		return;
	}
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

void cpu_attention_decode_f16(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
							  const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
							  float scale) {
	int pairs		 = head_dim / 2;
	int split_groups = attn_dec_split_groups(pairs);
	int n_splits	 = attn_dec_n_splits(n_pos, n_heads);
	int chunk_r		 = (n_pos + n_splits - 1) / n_splits;

	static _Thread_local float *dec_scratch		= NULL;
	static _Thread_local size_t dec_scratch_cap = 0;
	size_t need = (size_t)n_splits * (size_t)pairs * 2 + (size_t)n_splits * 2 +
				  (size_t)split_groups * (size_t)pairs * 3 + (size_t)ATTN_DEC_WG * 4;
	if (!dec_scratch || dec_scratch_cap < need) {
		dec_scratch		= xrealloc(dec_scratch, need * sizeof(float));
		dec_scratch_cap = need;
		tlocal_register((void **)&dec_scratch);
	}
	float *o_s	= dec_scratch;
	float *l_s	= o_s + (size_t)n_splits * (size_t)pairs * 2;
	float *m_s	= l_s + n_splits;
	float *o_g	= m_s + n_splits;
	float *l_g	= o_g + (size_t)split_groups * (size_t)pairs * 2;
	float *scor = l_g + (size_t)split_groups * (size_t)pairs;
	float *etl	= scor + ATTN_DEC_WG;
	float *red	= etl + ATTN_DEC_WG;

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
			for (int t = 0; t < len; t++) {
				const uint16_t *kt = k_slice + ((size_t)(t0 + t) * kv_stride);
				scor[t]			   = attn_dec_score_c(qh, kt, head_dim) * scale;
			}
			float m_new = fmaxf(m_run, attn_dec_tile_max(scor));
			for (int t = 0; t < ATTN_DEC_WG; t++)
				etl[t] = t < len ? num_expf(scor[t] - m_new) : 0.0f;
			float alpha = (m_new == m_run) ? 1.0f : num_expf(m_run - m_new);
			m_run		= m_new;

			for (int g = 0; g < split_groups; g++) {
				for (int p = 0; p < pairs; p++) {
					float *o = o_g + ((size_t)g * pairs + p) * 2;
					float *l = l_g + (size_t)g * pairs + p;
					o[0] *= alpha;
					o[1] *= alpha;
					*l *= alpha;
					for (int t = g; t < len; t += split_groups) {
						float			e  = etl[t];
						const uint16_t *vt = v_slice + ((size_t)(t0 + t) * kv_stride);
						o[0]			   = fmaf(e, f16_to_f32(vt[2 * p]), o[0]);
						o[1]			   = fmaf(e, f16_to_f32(vt[2 * p + 1]), o[1]);
						*l += e;
					}
				}
			}
		}

		attn_dec_collapse_groups(o_g, l_g, pairs, split_groups, o_s + (size_t)split * pairs * 2,
								 l_s + split);
		m_s[split] = m_run;
	}

	attn_dec_merge_splits(o_s, l_s, m_s, red, n_splits, pairs, out_h);
}
