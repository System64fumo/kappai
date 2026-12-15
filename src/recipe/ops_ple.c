#include "config.h"
#include "memory.h"
#include "recipe/internal.h"

typedef struct {
	struct model *m;
	backend		 *host;
	backend		 *dev;
	int			  total_ple;
	int			  dim;
	int			  n_embd_per_layer;
	int			  n_layers;
	float		  n_embd_sqrt;
	float		  inv_sqrt_ple;
	float		  eps;
} ple_build_plan;

typedef struct {
	struct model			   *m;
	const struct layer_weights *L;
	int							li;
	int							n_embd_per_layer;
	int							total_ple;
	int							inj_dim;
	float						eps;
	const buffer			   *gate_w;
	const buffer			   *proj_w;
	const buffer			   *post_norm_w;
	uint32_t					gate_type;
	uint32_t					proj_type;
} ple_inject_plan;

enum { PLE_BUILD_AUTO, PLE_BUILD_DEVICE, PLE_BUILD_HOST };

static status_code qwen4_ngram_row(model *m, uint32_t row, float *dst) {
	model_ngram_params *p	 = &m->ngram;
	status_code			init = model_ngram_cache_init(m);
	if (init != OK)
		return init;
	if (p->cache_keys) {
		uint32_t slot = row % p->cache_cap;
		if (p->cache_keys[slot] == row) {
			memcpy(dst, p->cache_rows + (size_t)slot * p->head_dim,
				   (size_t)p->head_dim * sizeof(float));
			return OK;
		}
	}
	const gguf_tensor *t = gguf_find_tensor(&m->gctx, "per_layer_token_embd.weight");
	if (!t)
		return ERR_FORMAT;
	size_t		row_bytes = ggml_row_size(t->type, (size_t)p->head_dim);
	uint8_t	   *raw		  = xmalloc(row_bytes);
	status_code st =
		raw ? gguf_tensor_read_rows(&m->gctx, t, row, row_bytes, 1, raw) : ERR_OUT_OF_MEMORY;
	if (st == OK) {
		backend *host = backend_host();
		st			  = host->dequant_row(host, t->type, raw, p->head_dim, dst);
	}
	xfree(raw);
	if (st != OK)
		return st;
	if (p->cache_keys) {
		uint32_t slot		= row % p->cache_cap;
		p->cache_keys[slot] = row;
		memcpy(p->cache_rows + (size_t)slot * p->head_dim, dst,
			   (size_t)p->head_dim * sizeof(float));
	}
	return OK;
}

static status_code qwen4_ple_build(exec_ctx *ctx) {
	model					 *m	   = ctx->m;
	const model_ngram_params *p	   = &m->ngram;
	backend					 *a	   = exec_layer_backend(ctx);
	const int				  n	   = ctx->rows.n_rows;
	const int				  cols = p->n_heads * p->head_dim;
	status_code st = buffer_ensure_scratch(a, &ctx->bs->ple_all, (size_t)n * cols * sizeof(float));
	if (st != OK)
		return st;
	float *emb = xmalloc((size_t)n * cols * sizeof(float));
	if (!emb)
		return ERR_OUT_OF_MEMORY;
	int32_t idx[64];
	for (int r = 0; r < n && st == OK; r++) {
		int32_t tok = ctx->bs->tokens ? ctx->bs->tokens[r] : 0;
		int		pos = exec_row_pos(ctx, r);
		if (pos >= 0 && pos < p->history_cap)
			p->history[pos] = tok;
		int64_t nctx[8];
		nctx[0] = tok;
		int cut = 0;
		for (int s = 1; s < p->ngram_size; s++) {
			int32_t prev = (pos - s >= 0 && pos - s < p->history_cap) ? p->history[pos - s] : -1;
			cut			 = cut || prev < 0 || prev == p->eos_token_id;
			nctx[s]		 = cut ? p->eos_token_id : prev;
		}
		for (int ng = 2; ng <= p->ngram_size; ng++) {
			uint64_t mixed = (uint64_t)nctx[0] * p->layer_multipliers[0];
			for (int j = 1; j < ng; j++)
				mixed ^= (uint64_t)nctx[j] * p->layer_multipliers[j];
			int base = (ng - 2) * p->heads_per_ngram;
			for (int g = 0; g < p->heads_per_ngram; g++) {
				int h  = base + g;
				idx[h] = (int32_t)(mixed % p->head_vocab_sizes[h] + p->head_offsets[h]);
			}
		}
		for (int h = 0; h < p->n_heads; h++) {
			st = qwen4_ngram_row(m, (uint32_t)idx[h],
								 emb + ((size_t)r * p->n_heads + h) * p->head_dim);
			if (st != OK)
				break;
		}
	}
	if (st == OK)
		st = a->buffer_write_f32(a, &ctx->bs->ple_all, emb, n * cols);
	xfree(emb);
	return st;
}

static const void *ple_weight_ptr(const weight_ref *w) {
	if (!w->buf.handle)
		return w->host_ptr;
	return (const char *)w->buf.handle + w->buf.offset;
}

status_code op_ple_ngram(exec_ctx *ctx) {
	model					 *m	  = ctx->m;
	layer_weights			 *L	  = &m->layers[ctx->li];
	const model_ngram_params *p	  = &m->ngram;
	const int				  hc  = m->kda.hc_count;
	const int				  dim = m->dim;
	const int				  hcd = hc * dim;
	const int				  n	  = ctx->rows.n_rows;
	float  *x = recipe_slot_write_stage(ctx, ctx->op->out, &ctx->s->hybrid.host, (size_t)n * hcd);
	buffer *emb_b = &ctx->bs->ple_all;
	float  *emb	  = buffer_is_host_resident(emb_b)
						? buffer_f32(emb_b)
						: float_buf_ensure(&ctx->s->ple.inpL_host, (size_t)n * dim);
	const float *xsrc =
		recipe_slot_read_f32(ctx, ctx->op->in[0], &ctx->s->hybrid.host2, (size_t)n * hcd);
	if (!x || !emb || !xsrc)
		return ERR_INVALID_ARG;
	if (xsrc != x)
		memcpy(x, xsrc, (size_t)n * hcd * sizeof(float));
	if (!buffer_is_host_resident(emb_b) &&
		emb_b->owner->buffer_read_f32(emb_b->owner, emb_b, emb, n * dim) != OK)
		return ERR_INVALID_ARG;
	kvcache_hybrid *hc_state = ctx->rows.cache ? ctx->rows.cache->hybrid : NULL;
	if (!hc_state || !hc_state->ple_state || !hc_state->ple_state_stride)
		return ERR_INVALID_ARG;

	const void *wk	= ple_weight_ptr(&L->ple_key_w);
	const void *wv	= ple_weight_ptr(&L->ple_value_w);
	const void *wnk = ple_weight_ptr(&L->ple_norm_key_w);
	const void *wnq = ple_weight_ptr(&L->ple_norm_query_w);
	const void *wnc = ple_weight_ptr(&L->ple_norm_conv_w);
	const void *wcv = ple_weight_ptr(&L->ple_conv1d_w);
	if (!wk || !wv || !wnk || !wnq || !wnc || !wcv)
		return ERR_INVALID_ARG;
	const int	kern  = p->conv_kernel;
	const int	dil	  = p->ngram_size;
	const int	hist  = (kern - 1) * dil;
	float	   *cw	  = xmalloc((size_t)kern * hcd * sizeof(float));
	float	   *key	  = xmalloc((size_t)hcd * sizeof(float));
	float	   *val	  = xmalloc((size_t)dim * sizeof(float));
	float	   *qry	  = xmalloc((size_t)hcd * sizeof(float));
	float	   *gated = xmalloc((size_t)hcd * sizeof(float));
	float	   *normd = xmalloc((size_t)hcd * sizeof(float));
	status_code st	  = OK;
	if (!cw || !key || !val || !qry || !gated || !normd) {
		st = ERR_OUT_OF_MEMORY;
	} else {
		backend *host = backend_host();
		st			  = host->dequant_row(host, L->ple_conv1d_w.type, wcv, kern * hcd, cw);
	}
	for (int r = 0; r < n && st == OK; r++) {
		const float *er = emb + (size_t)r * dim;
		float		*xr = x + (size_t)r * hcd;
		qwen4_host_matmul(wk, L->ple_key_w.type, er, key, hcd, dim, 1);
		qwen4_host_matmul(wv, L->ple_value_w.type, er, val, dim, dim, 1);
		qwen4_group_rms(qry, xr, wnq, hc, dim, m->norm_eps);
		qwen4_group_rms(key, key, wnk, hc, dim, m->norm_eps);
		float gate[8];
		for (int s = 0; s < hc; s++) {
			float sum = 0.0f;
			for (int i = 0; i < dim; i++)
				sum += key[(size_t)s * dim + i] * qry[(size_t)s * dim + i];
			sum /= sqrtf((float)dim);
			float mag = sqrtf(fmaxf(fabsf(sum), 1e-6f));
			gate[s]	  = 1.0f / (1.0f + expf(-(sum < 0.0f ? -mag : mag)));
		}
		for (int s = 0; s < hc; s++)
			for (int i = 0; i < dim; i++)
				gated[(size_t)s * dim + i] = val[i] * gate[s];
		qwen4_group_rms(normd, gated, wnc, hc, dim, m->norm_eps);
		for (int c = 0; c < hcd; c++) {
			float acc = 0.0f;
			for (int k = 0; k < kern; k++) {
				float srcv =
					(k == kern - 1) ? normd[c] : hc_state->ple_state[(size_t)k * dil * hcd + c];
				acc += cw[(size_t)c * kern + k] * srcv;
			}
			key[c] = acc / (1.0f + expf(-acc));
		}
		if (hist > 0) {
			memmove(hc_state->ple_state, hc_state->ple_state + hcd,
					(size_t)(hist - 1) * hcd * sizeof(float));
			memcpy(hc_state->ple_state + (size_t)(hist - 1) * hcd, normd,
				   (size_t)hcd * sizeof(float));
		}
		for (int i = 0; i < hcd; i++)
			xr[i] += gated[i] + key[i];
	}
	xfree(cw);
	xfree(key);
	xfree(val);
	xfree(qry);
	xfree(gated);
	xfree(normd);
	if (st != OK)
		return st;
	return recipe_slot_write_commit(ctx, ctx->op->out, x, (size_t)n * hcd);
}

static status_code ple_ensure_norm_w(backend *a, compute_scratch *s, model *m,
									 int n_embd_per_layer) {
	if (s->model.ple_proj_norm_w_uploaded)
		return OK;
	status_code st = buffer_ensure_scratch(a, &s->model.ple_proj_norm_w,
										   (size_t)n_embd_per_layer * sizeof(float));
	if (st != OK)
		return st;
	const weight_ref *norm = &m->layer_dims.per_layer_proj_norm_w;
	float			 *tmp  = xmalloc((size_t)n_embd_per_layer * sizeof(float));
	if (!tmp)
		return ERR_OUT_OF_MEMORY;
	if (norm->host_ptr) {
		memcpy(tmp, norm->host_ptr, (size_t)n_embd_per_layer * sizeof(float));
		st = OK;
	} else if (a->buffer_read_f32 && norm->buf.handle && norm->buf.owner == a) {
		st = a->buffer_read_f32(a, &norm->buf, tmp, n_embd_per_layer);
	} else if (norm->buf.handle && norm->buf.owner == a && norm->buf.host_ptr) {
		memcpy(tmp, norm->buf.host_ptr, (size_t)n_embd_per_layer * sizeof(float));
		st = OK;
	} else {
		st = ERR_UNSUPPORTED;
	}
	if (st == OK) {
		const float input_scale = 1.0f / sqrtf(2.0f);
		for (int i = 0; i < n_embd_per_layer; i++)
			tmp[i] *= input_scale;
		st = a->buffer_write_f32(a, &s->model.ple_proj_norm_w, tmp, n_embd_per_layer);
	}
	xfree(tmp);
	if (st != OK)
		return st;
	s->model.ple_proj_norm_w_uploaded = 1;
	return OK;
}

static void ple_build_plan_fill(ple_build_plan *p, struct model *m, backend *dev) {
	p->m				= m;
	p->host				= NULL;
	p->dev				= dev;
	p->n_embd_per_layer = m->layer_dims.n_embd_per_layer;
	p->n_layers			= m->n_layers;
	p->total_ple		= p->n_embd_per_layer * p->n_layers;
	p->dim				= m->dim;
	p->n_embd_sqrt		= sqrtf((float)p->n_embd_per_layer) / sqrtf(2.0f);
	float proj_scale	= 1.0f / sqrtf((float)m->dim);
	p->inv_sqrt_ple		= proj_scale;
	p->eps				= m->norm_eps / (proj_scale * proj_scale);
}

static int ple_build_dev_caps_ok(backend *a, const struct model *m, int batched) {
	int has_proj = batched ? (a->matmul_batch != NULL) : (a->matmul != NULL);
	int has_norm = batched ? (a->rmsnorm_batch != NULL) : (a->rmsnorm != NULL);
	return has_proj && a->scale_inplace && has_norm && a->ple_combine &&
		   matmul_type_ok(a, m->layer_dims.per_layer_model_proj.type);
}

int ple_build_dev_path_ok(backend *a, const struct model *m, int batched) {
	return ple_build_dev_caps_ok(a, m, batched) && m->layer_dims.per_layer_model_proj.buf.handle &&
		   m->layer_dims.per_layer_tok_embd.buf.handle;
}

int ple_device_path_possible(const struct model *m) {
	return !m->mixed_backend_mode && m->backend && ple_build_dev_caps_ok(m->backend, m, 0) &&
		   ple_build_dev_caps_ok(m->backend, m, 1);
}

int ple_table_host_only(const struct model *m) {
	return m->has_per_layer_embeddings && m->mixed_backend_mode && m->backend &&
		   backend_has_cap(m->backend, BCAP_REMOTE);
}

static status_code ple_host_decode_row(const ple_build_plan *p, int token, float *ple_row) {
	const weight_ref  *w = &p->m->layer_dims.per_layer_tok_embd;
	const gguf_tensor *t = gguf_find_tensor(&p->m->gctx, "per_layer_token_embd.weight");
	const uint8_t	  *embd;
	uint8_t			  *raw	= NULL;
	uint32_t		   type = w->type;
	status_code		   st	= OK;

	if (w->host_ptr && t && t->data == w->host_ptr) {
		size_t row_stride = ggml_row_size(type, p->total_ple);
		embd			  = (const uint8_t *)w->host_ptr + ((size_t)token * row_stride);
	} else if (t) {
		type			 = t->type;
		size_t row_bytes = ggml_row_size(type, p->total_ple);
		raw				 = xmalloc(row_bytes);
		if (!raw)
			return ERR_OUT_OF_MEMORY;
		st = gguf_tensor_read_rows(&p->m->gctx, t, token, row_bytes, 1, raw);
		if (st != OK) {
			xfree(raw);
			return st;
		}
		embd = raw;
	} else {
		ERROR("ple_build: PLE host table and source tensor are unavailable");
		return ERR_UNSUPPORTED;
	}

	backend *dq = (p->dev && p->dev->dequant_row) ? p->dev : NULL;
	if (!dq) {
		ple_build_plan *mp = (ple_build_plan *)p;
		if (!mp->host)
			mp->host = backend_host();
		dq = mp->host;
	}
	if (!dq || !dq->dequant_row) {
		ERROR("ple_build: no backend available to dequantize the PLE host table");
		xfree(raw);
		return ERR_UNSUPPORTED;
	}
	st = dq->dequant_row(dq, type, embd, p->total_ple, ple_row);
	if (st != OK && !backend_has_cap(dq, BCAP_IS_HOST)) {
		backend *host = backend_host();
		st			  = host->dequant_row(host, type, embd, p->total_ple, ple_row);
	}
	xfree(raw);
	if (st != OK)
		return st;
	for (int i = 0; i < p->total_ple; i++)
		ple_row[i] *= p->n_embd_sqrt;
	return OK;
}

static status_code ple_host_load_f32_row(model *m, const char *name, float *dst, int n) {
	const gguf_tensor *t = gguf_find_tensor(&m->gctx, name);
	if (!t)
		return ERR_FORMAT;
	size_t		row_bytes = ggml_row_size(t->type, (size_t)n);
	uint8_t	   *raw		  = xmalloc(row_bytes);
	status_code st =
		raw ? gguf_tensor_read_rows(&m->gctx, t, 0, row_bytes, 1, raw) : ERR_OUT_OF_MEMORY;
	if (st == OK) {
		if (t->type == GGML_TYPE_F32)
			memcpy(dst, raw, (size_t)n * sizeof(float));
		else
			st = backend_host()->dequant_row(backend_host(), t->type, raw, n, dst);
	}
	xfree(raw);
	return st;
}

static status_code ple_norm_layers(backend *a, const buffer *norm_w, buffer *x, int n_layers,
								   int slice_elems, float eps) {
	if (a->rmsnorm_batch && n_layers > 1)
		return a->rmsnorm_batch(a, x, norm_w, x, slice_elems, eps, n_layers);
	for (int l = 0; l < n_layers; l++) {
		buffer xs	   = *x;
		xs.offset	   = x->offset + (size_t)l * slice_elems * sizeof(float);
		status_code st = a->rmsnorm(a, &xs, norm_w, &xs, slice_elems, eps);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code ple_host_project_row(const ple_build_plan *p, const float *inp_row,
										float *proj_row) {
	const gguf_tensor *t = gguf_find_tensor(&p->m->gctx, "per_layer_model_proj.weight");
	if (!t)
		return ERR_FORMAT;

	backend *host = backend_host();
	if (!host || !host->dequant_row)
		return ERR_UNSUPPORTED;

	const int	 dim	   = p->dim;
	const size_t row_bytes = ggml_row_size(t->type, (size_t)dim);
	if (row_bytes == 0)
		return ERR_FORMAT;
	int chunk = (int)((4u * 1024u * 1024u) / row_bytes);
	if (chunk < 1)
		chunk = 1;
	if (chunk > p->total_ple)
		chunk = p->total_ple;

	uint8_t *raw = xmalloc(row_bytes * (size_t)chunk);
	float	*f32 =
		t->type == GGML_TYPE_F32 ? NULL : xmalloc((size_t)chunk * (size_t)dim * sizeof(float));
	status_code st = (raw && (t->type == GGML_TYPE_F32 || f32)) ? OK : ERR_OUT_OF_MEMORY;
	for (int row0 = 0; row0 < p->total_ple && st == OK; row0 += chunk) {
		int n_rows = p->total_ple - row0 < chunk ? p->total_ple - row0 : chunk;
		st		   = gguf_tensor_read_rows(&p->m->gctx, t, (uint64_t)row0, row_bytes, n_rows, raw);
		if (st != OK)
			break;
		const void *w	= raw;
		uint32_t	w_t = t->type;
		if (t->type != GGML_TYPE_F32) {
			for (int r = 0; r < n_rows; r++) {
				st = host->dequant_row(host, t->type, raw + (size_t)r * row_bytes, dim,
									   f32 + (size_t)r * dim);
				if (st != OK)
					break;
			}
			w	= f32;
			w_t = GGML_TYPE_F32;
		}
		if (st == OK)
			host_matmul_generic(w, w_t, inp_row, proj_row + row0, n_rows, dim);
	}
	xfree(raw);
	xfree(f32);
	return st;
}

static void ple_host_finish(const ple_build_plan *p, float *ple, float *proj, int n_rows,
							const float *norm_w) {
	ple_build_plan *mp = (ple_build_plan *)p;
	if (!mp->host)
		mp->host = backend_host();
	backend *host = mp->host;
	buffer	 w_view =
		buffer_host_view(host, (void *)norm_w, (size_t)p->n_embd_per_layer * sizeof(float));
	for (int row = 0; row < n_rows; row++) {
		buffer row_buf = buffer_host_view(host, proj + (size_t)row * p->total_ple,
										  (size_t)p->total_ple * sizeof(float));
		ple_norm_layers(host, &w_view, &row_buf, p->n_layers, p->n_embd_per_layer, p->eps);
	}
	buffer ple_view	  = buffer_host_view(host, ple, (size_t)n_rows * p->total_ple * sizeof(float));
	buffer proj_view2 = buffer_host_view(host, proj, (size_t)n_rows * p->total_ple * sizeof(float));
	host->ple_combine(host, &ple_view, &proj_view2, n_rows * p->total_ple, 1.0f);
}

static int ple_inject_plan_fill(ple_inject_plan *p, struct model *m, int li) {
	if (li < 0 || li >= m->n_layers)
		return 0;
	p->m				= m;
	p->L				= &m->layers[li];
	p->li				= li;
	p->n_embd_per_layer = m->layer_dims.n_embd_per_layer;
	p->total_ple		= p->n_embd_per_layer * m->n_layers;
	p->inj_dim			= m->dim;
	p->eps				= m->norm_eps;
	p->gate_w			= &p->L->ple_inp_gate_w.buf;
	p->proj_w			= &p->L->ple_proj_w.buf;
	p->post_norm_w		= &p->L->ple_post_norm_w.buf;
	p->gate_type		= p->L->ple_inp_gate_w.type;
	p->proj_type		= p->L->ple_proj_w.type;
	return 1;
}

static status_code ple_device_project(exec_ctx *ctx, const ple_build_plan *p, backend *a,
									  buffer *xb, float *proj_host, int n_rows) {
	const weight_ref *w = &p->m->layer_dims.per_layer_model_proj;
	if (!a->matmul_batch || !a->buffer_read_f32 || !w->buf.handle || !matmul_type_ok(a, w->type))
		return ERR_UNSUPPORTED;
	size_t		n  = (size_t)n_rows * p->total_ple;
	status_code st = buffer_ensure_scratch(a, &ctx->bs->ple_proj_dev, n * sizeof(float));
	if (st != OK)
		return st;
	st = a->matmul_batch(a, &w->buf, w->type, xb, &ctx->bs->ple_proj_dev, p->total_ple, p->dim,
						 n_rows);
	if (st != OK)
		return st;
	ensure_sync(a);
	return a->buffer_read_f32(a, &ctx->bs->ple_proj_dev, proj_host, (int)n);
}

static status_code ple_build_run(exec_ctx *ctx, int mode) {

	if (ctx->m->ngram.n_heads > 0)
		return qwen4_ple_build(ctx);
	if (!ctx->m->has_per_layer_embeddings)
		return OK;
	struct model  *m = ctx->m;
	backend		  *a = exec_layer_backend(ctx);
	ple_build_plan plan;
	ple_build_plan_fill(&plan, m, a);
	const int	total_ple = plan.total_ple;
	const int	n_layers  = plan.n_layers;
	const int	dim		  = plan.dim;
	const int	n_rows	  = ctx->rows.n_rows;
	status_code st;

	st = buffer_ensure_scratch(a, &ctx->bs->ple_all, (size_t)n_rows * total_ple * sizeof(float));
	if (st != OK)
		return st;

	int dev_path_ok =
		mode == PLE_BUILD_AUTO ? ple_build_dev_path_cached(m, a, 1) : mode == PLE_BUILD_DEVICE;
	ctx->bs->ple_host_valid[ctx->bs->ple_cur] = 0;

	if (dev_path_ok) {
		st = embd_fill_rows(a, &m->layer_dims.per_layer_tok_embd.buf,
							m->layer_dims.per_layer_tok_embd.type, ctx->bs->tokens,
							&ctx->bs->ple_all, n_rows, total_ple, 1.0f);
		if (st != OK)
			return st;
		st = a->scale_inplace(a, &ctx->bs->ple_all, plan.n_embd_sqrt, n_rows * total_ple);
		if (st != OK)
			return st;

		buffer *xb = batch_slot(ctx->bs, ctx->op->in[0]);

		size_t n_proj	= (size_t)n_rows * total_ple;
		buffer proj_buf = {0};
		if (backend_has_cap(a, BCAP_IS_HOST)) {
			float_buf_ensure(&ctx->bs->ple_proj, n_proj);
			proj_buf = bs_cached_view(&ctx->bs->ple_proj, a, n_proj);
		} else {
			st = buffer_ensure_scratch(a, &ctx->bs->ple_proj_dev, n_proj * sizeof(float));
			if (st != OK)
				return st;
			proj_buf = ctx->bs->ple_proj_dev;
		}

		backend *mm_be = op_backend_pick(a, a->matmul_batch != NULL);
		st = mm_be->matmul_batch(mm_be, &m->layer_dims.per_layer_model_proj.buf,
								 m->layer_dims.per_layer_model_proj.type, xb, &proj_buf, total_ple,
								 dim, n_rows);
		if (st != OK)
			return st;

		st = ple_ensure_norm_w(a, ctx->s, m, plan.n_embd_per_layer);
		if (st != OK)
			return st;

		for (int row = 0; row < n_rows; row++) {
			buffer row_view = proj_buf;
			row_view.offset = (size_t)row * total_ple * sizeof(float);
			st = ple_norm_layers(a, &ctx->s->model.ple_proj_norm_w, &row_view, n_layers,
								 plan.n_embd_per_layer, plan.eps);
			if (st != OK)
				return st;
		}

		return a->ple_combine(a, &ctx->bs->ple_all, &proj_buf, n_rows * total_ple, 1.0f);
	}

	ensure_sync(a);

	float_buf *ple_host_buf = &ctx->bs->ple_buf[ctx->bs->ple_cur];
	float_buf_ensure(ple_host_buf, (size_t)n_rows * total_ple);
	float_buf_ensure(&ctx->bs->ple_proj, (size_t)n_rows * total_ple);
	float *ple = ple_host_buf->p;
	for (int row = 0; row < n_rows; row++) {
		int token = ctx->bs->tokens ? ctx->bs->tokens[row] : 0;
		st		  = ple_host_decode_row(&plan, token, ple + (size_t)row * total_ple);
		if (st != OK)
			return st;
	}

	float  *ple_proj = float_buf_ensure(&ctx->s->ple.proj_host, (size_t)n_rows * total_ple);
	buffer *xb		 = batch_slot(ctx->bs, ctx->op->in[0]);

	if (ple_device_project(ctx, &plan, a, xb, ple_proj, n_rows) != OK) {
		float	*inpL_host = float_buf_ensure(&ctx->s->ple.inpL_host, (size_t)n_rows * dim);
		backend *x_owner   = xb->owner;
		st				   = x_owner->buffer_read_f32(x_owner, xb, inpL_host, n_rows * dim);
		if (st != OK)
			return st;

		for (int row = 0; row < n_rows; row++) {
			st = ple_host_project_row(&plan, inpL_host + (size_t)row * dim,
									  ple_proj + (size_t)row * total_ple);
			if (st != OK)
				return st;
		}
	}

	const float *norm_raw = m->layer_dims.per_layer_proj_norm_w.host_ptr;
	float		*norm_buf = xmalloc((size_t)plan.n_embd_per_layer * sizeof(float));
	if (!norm_buf)
		return ERR_OUT_OF_MEMORY;
	if (norm_raw)
		memcpy(norm_buf, norm_raw, (size_t)plan.n_embd_per_layer * sizeof(float));
	else {
		st =
			ple_host_load_f32_row(m, "per_layer_proj_norm.weight", norm_buf, plan.n_embd_per_layer);
		if (st != OK) {
			xfree(norm_buf);
			return st;
		}
	}
	const float input_scale = 1.0f / sqrtf(2.0f);
	for (int i = 0; i < plan.n_embd_per_layer; i++)
		norm_buf[i] *= input_scale;
	ple_host_finish(&plan, ple, ple_proj, n_rows, norm_buf);
	xfree(norm_buf);

	if (!a->buffer_write_f32) {
		ERROR("ple_build: backend '%s' lacks buffer_write_f32; cannot upload host-built PLE",
			  a->name);
		return ERR_UNSUPPORTED;
	}
	st = a->buffer_write_f32(a, &ctx->bs->ple_all, ple, n_rows * total_ple);
	if (st != OK)
		return st;
	ctx->bs->ple_host_valid[ctx->bs->ple_cur] = 1;

	return OK;
}

status_code ple_build_batch(exec_ctx *ctx) {
	return ple_build_run(ctx, PLE_BUILD_AUTO);
}

status_code ple_build_device(exec_ctx *ctx) {
	return ple_build_run(ctx, PLE_BUILD_DEVICE);
}

status_code ple_build_host(exec_ctx *ctx) {
	return ple_build_run(ctx, PLE_BUILD_HOST);
}

status_code ple_proj_inject_batch(exec_ctx *ctx) {

	if (ctx->li < 0)
		return ERR_INVALID_ARG;
	if (!ctx->m->has_per_layer_embeddings)
		return OK;
	ple_inject_plan plan;
	if (!ple_inject_plan_fill(&plan, ctx->m, ctx->li))
		return ERR_INVALID_ARG;
	backend		  *a				= exec_layer_backend(ctx);
	const int	   n_embd_per_layer = plan.n_embd_per_layer;
	const int	   total_ple		= plan.total_ple;
	const int	   inj_dim			= plan.inj_dim;
	const int	   n_rows			= ctx->rows.n_rows;
	const float	   eps				= plan.eps;
	batch_scratch *ple_src_bs		= ctx->s->bs;

	float_buf_ensure(&ctx->bs->ple_inp, (size_t)n_rows * n_embd_per_layer);
	float_buf_ensure(&ctx->bs->ple_slice, (size_t)n_rows * n_embd_per_layer);

	status_code st;
	size_t		n_ple	  = (size_t)n_rows * n_embd_per_layer;
	buffer		ple_inp_b = {0}, ple_slice_b = {0};
	uint32_t	caps = exec_caps(ctx, ple_inject_caps);
	int			heap = (caps & PLE_CAP_HEAP) != 0;
	int			slice_in_place =
		heap && n_rows == 1 && ple_src_bs->ple_all.handle && ple_src_bs->ple_all.owner == a;
	if (heap) {
		st = buffer_ensure_scratch(a, &ctx->bs->ple_inp_dev, n_ple * sizeof(float));
		if (st != OK)
			return st;
		ple_inp_b = ctx->bs->ple_inp_dev;
		if (slice_in_place) {
			ple_slice_b = ple_src_bs->ple_all;
			ple_slice_b.offset += (size_t)ctx->li * n_embd_per_layer * sizeof(float);
		} else {
			st = buffer_ensure_scratch(a, &ctx->bs->ple_slice_dev, n_ple * sizeof(float));
			if (st != OK)
				return st;
			ple_slice_b = ctx->bs->ple_slice_dev;
		}
	} else {
		ple_inp_b	= bs_cached_view(&ctx->bs->ple_inp, a, n_ple);
		ple_slice_b = bs_cached_view(&ctx->bs->ple_slice, a, n_ple);
	}

	const float *ple_host_src = ple_src_bs->ple_host_valid[ple_src_bs->ple_cur]
									? ple_src_bs->ple_buf[ple_src_bs->ple_cur].p
									: NULL;
	int			 use_host_src = !slice_in_place && ple_host_src && backend_has_cap(a, BCAP_IS_HOST);

	if (!slice_in_place && !use_host_src && ple_src_bs->ple_all.handle) {
		for (int row = 0; row < n_rows; row++) {
			buffer ple_src = ple_src_bs->ple_all;
			ple_src.offset +=
				((size_t)row * total_ple + (size_t)ctx->li * n_embd_per_layer) * sizeof(float);
			buffer dst_row = batch_row_view(&ple_slice_b, row, n_embd_per_layer);
			st = compute_copy_buffer_cross(ctx->s, &ple_src, &dst_row, n_embd_per_layer);
			if (st != OK) {
				ERROR("ple_proj_inject_batch: copy_buffer_cross(ple_src->slice) failed (st=%d)",
					  (int)st);
				goto ple_cleanup;
			}
		}
	} else if (!slice_in_place) {
		for (int row = 0; row < n_rows; row++) {
			const float *ple_row = ple_src_bs->ple_buf[ple_src_bs->ple_cur].p +
								   (size_t)row * total_ple + (size_t)ctx->li * n_embd_per_layer;
			buffer		 dst_row = batch_row_view(&ple_slice_b, row, n_embd_per_layer);
			st					 = a->buffer_write_f32(a, &dst_row, ple_row, n_embd_per_layer);
			if (st != OK)
				goto ple_cleanup;
		}
	}

	buffer		 *xb2b	= batch_slot(ctx->bs, ctx->op->in[0]);
	backend		 *mm_be = op_backend_pick(a, a->matmul_batch != NULL);
	profile_scope pps	= profile_begin(&ctx->s->prof, ctx->op->stage);
	profile_weight_bytes(&ctx->s->prof, ctx->op->stage, plan.gate_type, inj_dim, n_embd_per_layer);
	profile_weight_bytes(&ctx->s->prof, ctx->op->stage, plan.proj_type, n_embd_per_layer, inj_dim);
	st = mm_be->matmul_batch(mm_be, plan.gate_w, plan.gate_type, xb2b, &ple_inp_b, n_embd_per_layer,
							 inj_dim, n_rows);
	if (st != OK) {
		ERROR("ple_proj_inject_batch: matmul_batch(ple_inp_gate) failed (st=%d)", (int)st);
		goto ple_cleanup;
	}

	buffer	*aob	 = batch_slot(ctx->bs, ctx->op->in[1]);
	backend *down_be = op_backend_pick(a, a->matmul_ffn_down_batch != NULL);
	backend *act_be	 = a;
	if (caps & PLE_CAP_FUSED_DOWN) {
		st = down_be->matmul_ffn_down_batch(down_be, plan.proj_w, plan.proj_type, &ple_inp_b,
											&ple_slice_b, aob, inj_dim, n_embd_per_layer,
											ACTIVATION_GELU, n_rows);
		if (st != OK) {
			ERROR("ple_proj_inject_batch: matmul_ffn_down_batch failed (st=%d)", (int)st);
			goto ple_cleanup;
		}
	} else {
		if (!a->ffn_activate_batch) {
			act_be = backend_host();
			if (!act_be || !act_be->ffn_activate_batch) {
				st = ERR_UNSUPPORTED;
				goto ple_cleanup;
			}
			ensure_sync(a);
		}
		st = act_be->ffn_activate_batch(act_be, &ple_inp_b, &ple_slice_b, &ple_inp_b,
										n_embd_per_layer, ACTIVATION_GELU, n_rows);
		if (st != OK) {
			ERROR("ple_proj_inject_batch: ffn_activate_batch failed (st=%d)", (int)st);
			goto ple_cleanup;
		}
		st = mm_be->matmul_batch(mm_be, plan.proj_w, plan.proj_type, &ple_inp_b, aob, inj_dim,
								 n_embd_per_layer, n_rows);
		if (st != OK) {
			ERROR("ple_proj_inject_batch: matmul_batch(ple_proj) failed (st=%d)", (int)st);
			goto ple_cleanup;
		}
	}
	if (!model_layer_has_kv(ctx->m, ctx->li) && n_rows > 1) {
		buffer x_row	 = batch_row_view(xb2b, n_rows - 1, inj_dim);
		buffer gate_row	 = batch_row_view(&ple_inp_b, n_rows - 1, n_embd_per_layer);
		buffer slice_row = batch_row_view(&ple_slice_b, n_rows - 1, n_embd_per_layer);
		buffer out_row	 = batch_row_view(aob, n_rows - 1, inj_dim);
		st = mm_be->matmul_batch(mm_be, plan.gate_w, plan.gate_type, &x_row, &gate_row,
								 n_embd_per_layer, inj_dim, 1);
		if (st != OK)
			goto ple_cleanup;
		if (caps & PLE_CAP_FUSED_DOWN) {
			st = down_be->matmul_ffn_down_batch(down_be, plan.proj_w, plan.proj_type, &gate_row,
												&slice_row, &out_row, inj_dim, n_embd_per_layer,
												ACTIVATION_GELU, 1);
		} else {
			st = act_be->ffn_activate_batch(act_be, &gate_row, &slice_row, &gate_row,
											n_embd_per_layer, ACTIVATION_GELU, 1);
			if (st == OK)
				st = mm_be->matmul_batch(mm_be, plan.proj_w, plan.proj_type, &gate_row, &out_row,
										 inj_dim, n_embd_per_layer, 1);
		}
		if (st != OK)
			goto ple_cleanup;
	}
	profile_end(&ctx->s->prof, &pps);

	if (caps & PLE_CAP_FUSED_NORM) {
		float out_scale = 1.0f;
		if (ctx->m->arch_info->has_layer_output_scale && ctx->li >= 0 &&
			ctx->li < ctx->m->n_layers && ctx->m->layers[ctx->li].layer_out_scale != 1.0f)
			out_scale = ctx->m->layers[ctx->li].layer_out_scale;
		st = a->rmsnorm_add_batch(a, aob, plan.post_norm_w, xb2b, xb2b, inj_dim, eps, out_scale,
								  n_rows);
		if (st != OK)
			ERROR("ple_proj_inject_batch: rmsnorm_add_batch failed (st=%d)", (int)st);
	} else {
		backend *norm_be = a;
		if (!a->rmsnorm_batch) {
			norm_be = backend_host();
			if (!norm_be || !norm_be->rmsnorm_batch) {
				st = ERR_UNSUPPORTED;
				goto ple_cleanup;
			}
			ensure_sync(a);
		}
		st = norm_be->rmsnorm_batch(norm_be, aob, plan.post_norm_w, aob, inj_dim, eps, n_rows);
		if (st != OK) {
			ERROR("ple_proj_inject_batch: rmsnorm_batch failed (st=%d)", (int)st);
			goto ple_cleanup;
		}

		backend *add_be = a;
		if (!a->add_batch) {
			add_be = backend_host();
			if (!add_be || !add_be->add_batch) {
				st = ERR_UNSUPPORTED;
				goto ple_cleanup;
			}
			ensure_sync(a);
		}
		st = add_be->add_batch(add_be, xb2b, aob, inj_dim, n_rows);
		if (st != OK) {
			ERROR("ple_proj_inject_batch: add_batch failed (st=%d)", (int)st);
			goto ple_cleanup;
		}
		float out_scale = 1.0f;
		if (ctx->m->arch_info->has_layer_output_scale && ctx->li >= 0 &&
			ctx->li < ctx->m->n_layers && ctx->m->layers[ctx->li].layer_out_scale != 1.0f)
			out_scale = ctx->m->layers[ctx->li].layer_out_scale;
		if (out_scale != 1.0f) {
			if (a->scale_inplace)
				st = a->scale_inplace(a, xb2b, out_scale, inj_dim * n_rows);
			else
				st = scale_inplace_fallback(ctx->s, a, xb2b, inj_dim * n_rows, out_scale);
			if (st != OK)
				ERROR("ple_proj_inject_batch: scale fallback failed (st=%d)", (int)st);
		}
	}

ple_cleanup:
	return st;
}
