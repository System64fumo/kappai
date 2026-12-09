#include "recipe/internal.h"

static const void *qsa_weight_ptr(const weight_ref *w) {
	if (!w->buf.handle)
		return w->host_ptr;
	return (const char *)w->buf.handle + w->buf.offset;
}

static void qsa_rms(float *v, const float *w, int n, float eps) {
	float ss = 0.0f;
	for (int i = 0; i < n; i++)
		ss += v[i] * v[i];
	float inv = 1.0f / sqrtf(ss / (float)n + eps);
	for (int i = 0; i < n; i++)
		v[i] = v[i] * inv * w[i];
}

static void qsa_rope(float *v, int n_heads, int head_dim, int rope_dim, int pos,
					 const float *cos_base, const float *sin_base) {
	if (rope_dim <= 0)
		return;
	int			 half = rope_dim / 2;
	const float *c	  = cos_base + (size_t)pos * half;
	const float *s	  = sin_base + (size_t)pos * half;
	for (int h = 0; h < n_heads; h++) {
		float *vh = v + (size_t)h * head_dim;
		for (int i = 0; i < half; i++) {
			float v0	 = vh[i];
			float v1	 = vh[i + half];
			vh[i]		 = v0 * c[i] - v1 * s[i];
			vh[i + half] = v0 * s[i] + v1 * c[i];
		}
	}
}

static void qsa_heap_swap(kvcache_qsa *s, int a, int b) {
	float sf		 = s->heap_score[a];
	int	  si		 = s->heap_idx[a];
	s->heap_score[a] = s->heap_score[b];
	s->heap_idx[a]	 = s->heap_idx[b];
	s->heap_score[b] = sf;
	s->heap_idx[b]	 = si;
}

static void qsa_heap_up(kvcache_qsa *s, int i) {
	while (i > 0) {
		int p = (i - 1) / 2;
		if (s->heap_score[p] <= s->heap_score[i])
			break;
		qsa_heap_swap(s, p, i);
		i = p;
	}
}

static void qsa_heap_down(kvcache_qsa *s, int i, int n) {
	for (;;) {
		int l = 2 * i + 1, r = l + 1, m = i;
		if (l < n && s->heap_score[l] < s->heap_score[m])
			m = l;
		if (r < n && s->heap_score[r] < s->heap_score[m])
			m = r;
		if (m == i)
			break;
		qsa_heap_swap(s, i, m);
		i = m;
	}
}

status_code op_qsa_attention(exec_ctx *ctx) {
	model *m = ctx->m;
	if (!ctx->rows.cache || !ctx->rows.cache->qsa)
		return ERR_INVALID_ARG;
	kvcache_qsa *s		= ctx->rows.cache->qsa;
	const int	 n		= ctx->rows.n_rows;
	const int	 dim	= m->dim;
	const int	 nheads = m->qsa.n_heads;
	const int	 idxdim = m->qsa.head_dim;
	const int	 nh		= m->n_heads;
	const int	 nkv	= m->n_kv_heads;
	const int	 hd		= m->head_dim;
	const int	 kpool	= m->qsa.kpool;
	if (ctx->li < 0 || ctx->li >= s->n_layers || !s->k[ctx->li] || !s->v[ctx->li])
		return ERR_INVALID_ARG;

	layer_weights *L = &m->layers[ctx->li];
	const float	  *q_all =
		recipe_slot_read_f32(ctx, ctx->op->in[0], &ctx->s->run.stage_a, (size_t)n * nh * hd);
	const float *k_all =
		recipe_slot_read_f32(ctx, ctx->op->in[1], &ctx->s->hybrid.host, (size_t)n * nkv * hd);
	const float *v_all =
		recipe_slot_read_f32(ctx, ctx->op->in[2], &ctx->s->hybrid.host2, (size_t)n * nkv * hd);
	const float *x_all =
		recipe_slot_read_f32(ctx, ctx->op->in[3], &ctx->s->ple.inpL_host, (size_t)n * dim);
	float *out =
		recipe_slot_write_stage(ctx, ctx->op->out, &ctx->s->run.stage_b, (size_t)n * nh * hd);
	if (!q_all || !k_all || !v_all || !x_all || !out)
		return ERR_INVALID_ARG;

	const void *wq	= qsa_weight_ptr(&L->indexer_q_proj_w);
	const void *wk	= qsa_weight_ptr(&L->indexer_k_proj_w);
	const void *wnq = qsa_weight_ptr(&L->indexer_q_norm_w);
	const void *wnk = qsa_weight_ptr(&L->indexer_k_norm_w);
	if (!wq || !wk || !wnq || !wnk)
		return ERR_INVALID_ARG;

	float *idx_q = xmalloc((size_t)n * nheads * idxdim * sizeof(float));
	float *idx_k = xmalloc((size_t)n * idxdim * sizeof(float));
	if (!idx_q || !idx_k) {
		xfree(idx_q);
		xfree(idx_k);
		return ERR_OUT_OF_MEMORY;
	}
	qwen4_host_matmul(wq, L->indexer_q_proj_w.type, x_all, idx_q, nheads * idxdim, dim, n);
	qwen4_host_matmul(wk, L->indexer_k_proj_w.type, x_all, idx_k, idxdim, dim, n);

	const int	kv_row	  = nkv * hd;
	const int	idx_scale = idxdim;
	status_code st		  = OK;
	for (int r = 0; r < n && st == OK; r++) {
		int pos = exec_row_pos(ctx, r);
		if (pos < 0 || pos >= s->n_ctx) {
			st = ERR_INVALID_ARG;
			break;
		}
		float *krow = s->k[ctx->li] + (size_t)pos * kv_row;
		float *vrow = s->v[ctx->li] + (size_t)pos * kv_row;
		memcpy(krow, k_all + (size_t)r * kv_row, (size_t)kv_row * sizeof(float));
		memcpy(vrow, v_all + (size_t)r * kv_row, (size_t)kv_row * sizeof(float));

		float *ik = idx_k + (size_t)r * idxdim;

		float *iq = idx_q + (size_t)r * nheads * idxdim;
		for (int h = 0; h < nheads; h++) {
			float *qh = iq + (size_t)h * idxdim;
			qsa_rms(qh, wnq, idxdim, m->norm_eps);
			qsa_rope(qh, 1, idxdim, m->rope_dim, pos, ctx->s->model.rope_cos,
					 ctx->s->model.rope_sin);
		}

		int block	  = pos / kpool;
		int block_off = pos % kpool;
		memcpy(s->acc[ctx->li] + (size_t)block_off * idxdim, ik, (size_t)idxdim * sizeof(float));

		int n_complete = block;
		int n_sel	   = 0;
		if (n_complete > 0) {
			int K	   = s->top_blocks < n_complete ? s->top_blocks : n_complete;
			int heap_n = 0;
			for (int b = 0; b < n_complete; b++) {
				const float *pk	   = s->pool[ctx->li] + (size_t)b * idxdim;
				float		 score = 0.0f;
				for (int h = 0; h < nheads; h++) {
					const float *qh	 = iq + (size_t)h * idxdim;
					float		 dot = 0.0f;
					for (int i = 0; i < idxdim; i++)
						dot += qh[i] * pk[i];
					dot /= sqrtf((float)idx_scale);
					score += dot > 0.0f ? dot : 0.0f;
				}
				if (K == n_complete) {
					s->heap_idx[heap_n]	  = b;
					s->heap_score[heap_n] = score;
					heap_n++;
					continue;
				}
				if (heap_n < K) {
					s->heap_idx[heap_n]	  = b;
					s->heap_score[heap_n] = score;
					qsa_heap_up(s, heap_n);
					heap_n++;
				} else if (score > s->heap_score[0]) {
					s->heap_idx[0]	 = b;
					s->heap_score[0] = score;
					qsa_heap_down(s, 0, heap_n);
				}
			}
			if (K == n_complete)
				for (int i = 0; i < heap_n; i++)
					for (int j = i + 1; j < heap_n; j++)
						if (s->heap_score[j] > s->heap_score[i]) {
							float ts		 = s->heap_score[i];
							int	  ti		 = s->heap_idx[i];
							s->heap_score[i] = s->heap_score[j];
							s->heap_idx[i]	 = s->heap_idx[j];
							s->heap_score[j] = ts;
							s->heap_idx[j]	 = ti;
						}
			for (int i = 0; i < heap_n && n_sel + kpool <= s->max_sel; i++) {
				int b = s->heap_idx[i];
				for (int j = 0; j < kpool; j++)
					s->sel_pos[n_sel++] = b * kpool + j;
			}
		}
		int tail = block * kpool;
		for (int p = tail; p <= pos && n_sel < s->max_sel; p++)
			s->sel_pos[n_sel++] = p;

		for (int i = 0; i < n_sel; i++) {
			int p = s->sel_pos[i];
			memcpy(s->sel_k + (size_t)i * kv_row, s->k[ctx->li] + (size_t)p * kv_row,
				   (size_t)kv_row * sizeof(float));
			memcpy(s->sel_v + (size_t)i * kv_row, s->v[ctx->li] + (size_t)p * kv_row,
				   (size_t)kv_row * sizeof(float));
		}
		backend *be = backend_host();
		buffer	 qb = buffer_host_view(be, (void *)(q_all + (size_t)r * nh * hd),
									   (size_t)nh * hd * sizeof(float));
		buffer	 kb = buffer_host_view(be, s->sel_k, (size_t)n_sel * kv_row * sizeof(float));
		buffer	 vb = buffer_host_view(be, s->sel_v, (size_t)n_sel * kv_row * sizeof(float));
		buffer	 ob =
			buffer_host_view(be, out + (size_t)r * nh * hd, (size_t)nh * hd * sizeof(float));
		st = be->attention_selected_batch(be, &qb, &kb, &vb, &ob, nh, nkv, hd, n_sel, 1,
										  ctx->flash_attn, 1.0f / sqrtf((float)hd));

		if (st == OK && block_off == kpool - 1) {
			float *pooled = s->pool[ctx->li] + (size_t)block * idxdim;
			for (int i = 0; i < idxdim; i++)
				pooled[i] = 0.0f;
			for (int j = 0; j < kpool; j++)
				for (int i = 0; i < idxdim; i++)
					pooled[i] += s->acc[ctx->li][(size_t)j * idxdim + i];
			for (int i = 0; i < idxdim; i++)
				pooled[i] /= (float)kpool;
			qsa_rms(pooled, wnk, idxdim, m->norm_eps);
			qsa_rope(pooled, 1, idxdim, m->rope_dim, block * kpool, ctx->s->model.rope_cos,
					 ctx->s->model.rope_sin);
		}
	}
	xfree(idx_q);
	xfree(idx_k);
	if (st != OK)
		return st;
	return recipe_slot_write_commit(ctx, ctx->op->out, out, (size_t)n * nh * hd);
}
