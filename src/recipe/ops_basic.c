#include "recipe/internal.h"

typedef struct {
	const float *cos;
	const float *sin;
	const float *freq_factors;
} rope_tables;

typedef struct {
	int			n_heads;
	int			head_dim;
	int			row_stride;
	rope_tables rt;
} rope_ext_args;

typedef struct {
	const buffer *w;
	uint32_t	  wt;
	int			  n, k, act;
	int			  fused_gate_up;
} ffn_down_args;

typedef struct {
	backend		 *t;
	const buffer *w;
	int			  n_heads;
	int			  head_dim;
	float		  eps;
} rmsnorm_ph_row_ud;

typedef struct {
	backend *t;
	float	 eps;
	int		 n;
} rmsnorm_nw_row_ud;

_Atomic(backend *) cached_host_backend = NULL;

static status_code batch_copy_k_to_v(model *m, batch_scratch *bs, int n_tokens, uint8_t k_slot,
									 uint8_t v_slot, int kv_row_stride);

static status_code ffn_activate_fused_device_fallback(exec_ctx *ctx, backend *a, int n, int act,
													  int fused_stride, int n_rows);
static status_code ffn_activate_ex_rows(backend *t, const float *fused, float *out, int n, int act,
										int n_rows, int fused_stride);

const float *recipe_slot_read_f32(const exec_ctx *ctx, uint8_t idx, float_buf *stage, int n) {
	buffer *b = exec_slot(ctx, idx);
	if (!b)
		return NULL;
	if (buffer_is_host_resident(b))
		return (const float *)(b->handle ? (char *)b->handle + b->offset : b->host_ptr);
	float *dst = float_buf_ensure_nocopy(stage, (size_t)n, 64);
	if (!dst || b->owner->buffer_read_f32(b->owner, b, dst, n) != OK)
		return NULL;
	return dst;
}

float *recipe_slot_write_stage(const exec_ctx *ctx, uint8_t idx, float_buf *stage, int n) {
	buffer *b = exec_slot(ctx, idx);
	if (!b)
		return NULL;
	if (buffer_is_host_resident(b))
		return (float *)(b->handle ? (char *)b->handle + b->offset : b->host_ptr);
	return float_buf_ensure_nocopy(stage, (size_t)n, 64);
}

status_code recipe_slot_write_commit(const exec_ctx *ctx, uint8_t idx, const float *staged, int n) {
	buffer *b = exec_slot(ctx, idx);
	if (!b)
		return ERR_INVALID_ARG;
	if (buffer_is_host_resident(b)) {
		float *dst = (float *)(b->handle ? (char *)b->handle + b->offset : (char *)b->host_ptr);
		if (dst && (const float *)dst != staged)
			memcpy(dst, staged, (size_t)n * sizeof(float));
		return OK;
	}
	return b->owner->buffer_write_f32(b->owner, b, staged, n);
}

static status_code copy_k_to_v_buffers(backend *a, buffer *kb, buffer *vb, int kv_out,
									   int kv_stride, int n_rows, float_buf *stage) {
	if (n_rows <= 0 || kv_out <= 0)
		return OK;
	bool contiguous = kv_stride == kv_out;
	if (a->copy_buffer && kb->owner == vb->owner) {
		if (contiguous) {
			buffer krows = buffer_rows(kb, 0, n_rows, (size_t)kv_stride * sizeof(float));
			buffer vrows = buffer_rows(vb, 0, n_rows, (size_t)kv_stride * sizeof(float));
			return a->copy_buffer(a, &krows, &vrows, n_rows * kv_out);
		}
		for (int row = 0; row < n_rows; row++) {
			buffer		krow = batch_row_view(kb, row, kv_stride);
			buffer		vrow = batch_row_view(vb, row, kv_stride);
			status_code st	 = a->copy_buffer(a, &krow, &vrow, kv_out);
			if (st != OK)
				return st;
		}
		return OK;
	}
	if (!buffer_is_host_resident(kb) || !buffer_is_host_resident(vb))
		ensure_sync(a);
	if (!kb->host_ptr || !vb->host_ptr) {
		if (contiguous) {
			size_t total = (size_t)n_rows * (size_t)kv_out;
			float_buf_ensure_nocopy(stage, total, 64);
			buffer		krows = buffer_rows(kb, 0, n_rows, (size_t)kv_stride * sizeof(float));
			buffer		vrows = buffer_rows(vb, 0, n_rows, (size_t)kv_stride * sizeof(float));
			status_code st	  = kb->owner->buffer_read_f32(kb->owner, &krows, stage->p, (int)total);
			if (st == OK)
				st = vb->owner->buffer_write_f32(vb->owner, &vrows, stage->p, (int)total);
			return st;
		}
		float_buf_ensure_nocopy(stage, (size_t)kv_out, 64);
		float	   *tmp = stage->p;
		status_code st	= OK;
		for (int row = 0; row < n_rows && st == OK; row++) {
			buffer krow = batch_row_view(kb, row, kv_stride);
			buffer vrow = batch_row_view(vb, row, kv_stride);
			st			= kb->owner->buffer_read_f32(kb->owner, &krow, tmp, kv_out);
			if (st == OK)
				st = vb->owner->buffer_write_f32(vb->owner, &vrow, tmp, kv_out);
		}
		return st;
	}
	if (contiguous) {
		size_t total = (size_t)n_rows * (size_t)kv_out * sizeof(float);
		memcpy((char *)vb->host_ptr + vb->offset, (const char *)kb->host_ptr + kb->offset, total);
		return OK;
	}
	for (int row = 0; row < n_rows; row++) {
		const float *k =
			(const float *)((const char *)kb->host_ptr + kb->offset) + (size_t)row * kv_stride;
		float *v = (float *)((char *)vb->host_ptr + vb->offset) + (size_t)row * kv_stride;
		memcpy(v, k, (size_t)kv_out * sizeof(float));
	}
	return OK;
}

void profile_weight_bytes(profile *prof, stage s, uint32_t w_type, int rows, int k) {
	if (rows <= 0 || k <= 0)
		return;
	size_t rb = ggml_row_size(w_type, (size_t)k);
	profile_add_bytes(prof, s, (uint64_t)rb * (uint64_t)rows);
}

static inline weight_ref *coalesced_weight_ref(weight_ref *const *wtab_row, const model *m, int li,
											   uint8_t w_idx) {
	if (wtab_row && wtab_row[w_idx])
		return wtab_row[w_idx];
	return resolve_weight_ref(m, li, w_idx);
}

int exec_matmul_run_coalesced_batch(const recipe_op *ops, int n_ops, model *m, compute_scratch *s,
									int li, weight_ref *const *wtab_row, buffer *xb, buffer *ys[],
									int n_rows, status_code *out_status) {
	backend *a = model_layer_backend(m, li);
	if (!a->matmul_multi_batch || n_ops < 2) {
		*out_status = OK;
		return 0;
	}

	int			  n = n_ops > RECIPE_COALESCE_MAX ? RECIPE_COALESCE_MAX : n_ops;
	const buffer *w_list[RECIPE_COALESCE_MAX];
	uint32_t	  w_types[RECIPE_COALESCE_MAX];
	int			  n_out[RECIPE_COALESCE_MAX];
	int			  k = ops[0].u.matmul.k;

	for (int i = 0; i < n; i++) {
		weight_ref *w = coalesced_weight_ref(wtab_row, m, li, ops[i].w_idx);
		w_list[i]	  = &w->buf;
		w_types[i]	  = w->type;
		n_out[i]	  = ops[i].u.matmul.n;
	}

	profile		 *prof = &s->prof;
	profile_scope ps   = profile_begin(prof, ops[0].stage);
	for (int i = 0; i < n; i++)
		profile_weight_bytes(prof, ops[0].stage, w_types[i], n_out[i], k);
	status_code st = a->matmul_multi_batch(a, w_list, w_types, xb, ys, n_out, k, n, n_rows);
	profile_end(prof, &ps);

	if (st == ERR_UNSUPPORTED) {
		*out_status = OK;
		return 0;
	}
	*out_status = st;
	return n;
}

int exec_matmul_run_qonly(const recipe_op *ops, int n_ops, model *m, weight_ref *const *wtab_row,
						  buffer *xb, buffer **y_list, int li, int n_rows,
						  status_code *out_status) {
	backend *a	= model_layer_backend(m, li);
	*out_status = OK;
	if (n_ops < 2 || !backend_has_cap(a, BCAP_MATMUL_QONLY) || !a->prequantize_x ||
		!a->matmul_qonly)
		return 0;

	int n = n_ops > RECIPE_COALESCE_MAX ? RECIPE_COALESCE_MAX : n_ops;

	int		 k	= ops[0].u.matmul.k;
	uint32_t q8 = wtype_to_q8type(coalesced_weight_ref(wtab_row, m, li, ops[0].w_idx)->type);
	if (!q8)
		return 0;
	for (int i = 1; i < n; i++) {
		if (ops[i].u.matmul.k != k ||
			wtype_to_q8type(coalesced_weight_ref(wtab_row, m, li, ops[i].w_idx)->type) != q8) {
			n = i;
			break;
		}
	}
	if (n < 2)
		return 0;

	buffer		xq = {0};
	status_code st = a->prequantize_x(a, xb, k, q8, &xq);
	if (st != OK) {
		if (st == ERR_UNSUPPORTED || st == ERR_INVALID_ARG) {
			*out_status = OK;
			return 0;
		}
		*out_status = st;
		return -1;
	}

	for (int i = 0; i < n; i++) {
		weight_ref *w = coalesced_weight_ref(wtab_row, m, li, ops[i].w_idx);
		status_code ost =
			a->matmul_qonly(a, &w->buf, w->type, &xq, q8, y_list[i], ops[i].u.matmul.n, k, n_rows);
		if (ost != OK) {
			*out_status = ost;
			return -1;
		}
	}
	*out_status = OK;
	return n;
}

static inline void backend_sync_rope(backend *t, backend *a) {
	if (t != a) {
		t->rope_neox  = a->rope_neox;
		t->rope_theta = a->rope_theta;
	}
}

status_code op_ffn_activate_ex(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps;
	status_code	  st;
	int			  intermediate = ctx->op->u.matmul.n;
	int			  activation   = ctx->op->u.ffn_act.activation;
	ps						   = profile_begin(prof, ctx->op->stage);
	st = a->ffn_activate_batch(a, exec_slot(ctx, ctx->op->in[0]), exec_slot(ctx, ctx->op->in[1]),
							   exec_slot(ctx, ctx->op->out), intermediate, activation,
							   ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st;
}

static rope_tables exec_rope_setup(const exec_ctx *ctx, backend *a, int rope_neox,
								   int use_freq_factors) {
	const struct model	*m	= ctx->m;
	const op_layer_geom *lc = &ctx->op->geom;
	a->rope_neox			= rope_neox;
	a->rope_theta = lc->is_global ? m->layer_dims.rope_theta_global : m->layer_dims.rope_theta_swa;
	if (lc->is_global)
		return (rope_tables){ctx->s->model.rope_cos, ctx->s->model.rope_sin,
							 use_freq_factors ? m->rope_freqs : NULL};
	return (rope_tables){ctx->s->model.rope_cos_swa, ctx->s->model.rope_sin_swa, NULL};
}

static rope_ext_args rope_ext_args_of(exec_ctx *ctx, backend *a) {
	const recipe_op		*op	  = ctx->op;
	const op_layer_geom *lc	  = &ctx->op->geom;
	int					 is_q = op->u.rope_ext.is_q;
	rope_ext_args		 g	  = {.n_heads	 = op->u.rope_ext.n_heads,
								 .head_dim	 = lc->head_dim,
								 .row_stride = is_q ? lc->q_row_stride : lc->kv_row_stride};
	if (g.n_heads == 0)
		g.n_heads = is_q ? ctx->m->n_heads : lc->n_kv_heads;
	g.rt = exec_rope_setup(ctx, a, op->u.rope_ext.rope_neox, op->u.rope_ext.use_freq_factors);
	return g;
}

static status_code rope_ext_batched(exec_ctx *ctx, backend *a) {
	if (ctx->li < 0)
		return ERR_INVALID_ARG;
	rope_ext_args g		= rope_ext_args_of(ctx, a);
	buffer		 *whole = batch_slot(ctx->bs, ctx->op->in[0]);
	exec_segments seg	= exec_segments_of(ctx);
	status_code	  st	= OK;
	for (int c = 0; c < seg.n_calls && st == OK; c++) {
		buffer view = batch_row_view(whole, exec_seg_row0(&seg, c), g.row_stride);
		st = a->rope_ext_batch(a, &view, g.n_heads, g.head_dim, exec_segment_pos(ctx, c), g.rt.cos,
							   g.rt.sin, g.rt.freq_factors, exec_seg_rows(&seg, c));
	}
	return st;
}

static status_code rope_ext_rows(exec_ctx *ctx, backend *a) {
	if (ctx->li < 0)
		return ERR_INVALID_ARG;
	rope_ext_args g = rope_ext_args_of(ctx, a);
	backend		 *t = a->rope_ext ? a : OP_BACKEND(a, rope);
	backend_sync_rope(t, a);
	backend *t2 = NULL;
	if (!t->rope_ext) {
		t2 = OP_BACKEND(a, rope);
		backend_sync_rope(t2, a);
	}
	status_code st = OK;
	for (int r = 0; r < ctx->rows.n_rows && st == OK; r++) {
		int	   row_pos = exec_row_pos(ctx, r);
		buffer vec	   = batch_row_view(batch_slot(ctx->bs, ctx->op->in[0]), r, g.row_stride);
		st = t->rope_ext ? t->rope_ext(t, &vec, g.n_heads, g.head_dim, row_pos, g.rt.cos, g.rt.sin,
									   g.rt.freq_factors)
						 : t2->rope(t2, &vec, g.n_heads, g.head_dim, row_pos, g.rt.cos, g.rt.sin);
	}
	return st;
}

static status_code rope_ext_dynamic(exec_ctx *ctx) {
	backend *a = exec_layer_backend(ctx);
	return a->rope_ext_batch && a->rope_ext ? rope_ext_batched(ctx, a) : rope_ext_rows(ctx, a);
}

status_code op_rope_ext_batched(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rope_ext_batched(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rope_ext(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rope_ext_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code qk_norm_rope_unfused(exec_ctx *ctx, const op_layer_geom *lc) {
	const float eps		 = ctx->op->u.qk_norm_rope.eps;
	const int	neox	 = ctx->op->u.qk_norm_rope.rope_neox;
	recipe_op	steps[4] = {
		mk_rmsnorm_per_head(ctx->op->in[0], WIDX_ATTN_Q_NORM, eps, 0),
		mk_rmsnorm_per_head(ctx->op->in[1], WIDX_ATTN_K_NORM, eps, 0),
		mk_rope_ext(ctx->op->in[0], 1, neox),
		mk_rope_ext(ctx->op->in[1], 0, neox),
	};
	exec_ctx	sub = *ctx;
	status_code st	= OK;
	for (int i = 0; i < 4 && st == OK; i++) {
		if (ctx->op->u.qk_norm_rope.q_only && (i == 1 || i == 3))
			continue;
		steps[i].geom = *lc;
		sub.op		  = &steps[i];
		st			  = i < 2 ? op_rmsnorm_per_head(&sub) : op_rope_ext(&sub);
	}
	return st;
}

static status_code qk_norm_rope_fused(exec_ctx *ctx) {
	backend				*a			= exec_layer_backend(ctx);
	const op_layer_geom *lc			= &ctx->op->geom;
	profile_scope		 ps			= profile_begin(&ctx->s->prof, ctx->op->stage);
	rope_tables			 rt			= exec_rope_setup(ctx, a, ctx->op->u.qk_norm_rope.rope_neox, 1);
	const int			 n_kv_heads = ctx->op->u.qk_norm_rope.q_only ? 0 : lc->n_kv_heads;
	exec_segments		 seg		= exec_segments_of(ctx);
	buffer				*q_all		= exec_slot(ctx, ctx->op->in[0]);
	buffer				*k_all		= n_kv_heads ? exec_slot(ctx, ctx->op->in[1]) : NULL;
	status_code			 st			= OK;
	for (int c = 0; c < seg.n_calls && st == OK; c++) {
		buffer q_view = batch_row_view(q_all, exec_seg_row0(&seg, c), lc->q_row_stride);
		buffer k_view = {0};
		if (n_kv_heads)
			k_view = batch_row_view(k_all, exec_seg_row0(&seg, c), lc->kv_row_stride);
		st = a->qk_norm_rope(a, &q_view, n_kv_heads ? &k_view : NULL,
							 exec_weight(ctx, WIDX_ATTN_Q_NORM), exec_weight(ctx, WIDX_ATTN_K_NORM),
							 ctx->m->n_heads, n_kv_heads, lc->head_dim, ctx->op->u.qk_norm_rope.eps,
							 exec_segment_pos(ctx, c), rt.cos, rt.sin, rt.freq_factors,
							 exec_seg_rows(&seg, c));
		if (st == ERR_UNSUPPORTED && c == 0) {
			profile_end(&ctx->s->prof, &ps);
			return qk_norm_rope_unfused(ctx, lc);
		}
	}
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_qk_norm_rope_unfused(exec_ctx *ctx) {
	return qk_norm_rope_unfused(ctx, &ctx->op->geom);
}

status_code op_qk_norm_rope(exec_ctx *ctx) {
	return exec_layer_backend(ctx)->qk_norm_rope ? qk_norm_rope_fused(ctx)
												 : op_qk_norm_rope_unfused(ctx);
}

status_code scale_inplace_fallback(struct compute_scratch *s, backend *sync_be, buffer *xb, int n,
								   float scale) {
	ensure_sync(sync_be);
	float	   *xf	  = float_buf_ensure(&s->run.scale_tmp, (size_t)n);
	backend	   *owner = xb->owner;
	status_code st	  = owner->buffer_read_f32(owner, xb, xf, n);
	if (st == OK) {
		for (int i = 0; i < n; i++)
			xf[i] *= scale;
		st = owner->buffer_write_f32(owner, xb, xf, n);
	}
	return st;
}

status_code op_rmsnorm(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	const buffer *w	   = exec_weight(ctx, ctx->op->w_idx);
	status_code	  st;
	st = a->rmsnorm_batch(a, exec_slot(ctx, ctx->op->in[0]), w, exec_slot(ctx, ctx->op->out),
						  ctx->m->dim, ctx->op->u.rmsnorm.eps, ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st;
}

static status_code matmul_softcap_apply(exec_ctx *ctx, backend *a, float cap, int n) {
	backend *t = a->softcap ? a : backend_host();
	if (!t || !t->softcap)
		return ERR_UNSUPPORTED;
	if (t != a) {
		ensure_sync(a);
	}
	return t->softcap(t, exec_slot(ctx, ctx->op->out), cap, n * ctx->rows.n_rows);
}

status_code op_matmul_gate(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	backend		 *a	 = exec_layer_backend(ctx);
	weight_ref	 *wr = exec_weight_ref(ctx, ctx->op->w_idx);
	int			  n	 = ctx->op->u.matmul.n;
	int			  k	 = ctx->op->u.matmul.k;
	status_code	  st = ERR_UNSUPPORTED;
	if (a->matmul_gate_batch)
		st = a->matmul_gate_batch(a, &wr->buf, wr->type, exec_slot(ctx, ctx->op->in[0]),
								  exec_slot(ctx, ctx->op->in[1]), exec_slot(ctx, ctx->op->out), n,
								  k, ctx->rows.n_rows);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_matmul_plain(exec_ctx *ctx) {
	const recipe_op *op	  = ctx->op;
	weight_ref		*wref = exec_weight_ref(ctx, op->w_idx);
	int				 n = op->u.matmul.n, k = op->u.matmul.k;
	profile_scope	 ps = profile_begin(&ctx->s->prof, op->stage);
	profile_weight_bytes(&ctx->s->prof, op->stage, wref->type, n, k);
	backend	   *a	= exec_layer_backend(ctx);
	float		cap = op->u.matmul.softcap;
	status_code st	= ERR_UNSUPPORTED;
	if (cap > 0.0f && a->matmul_softcap_batch)
		st = a->matmul_softcap_batch(a, &wref->buf, wref->type, exec_slot(ctx, op->in[0]),
									 exec_slot(ctx, op->out), n, k, ctx->rows.n_rows, cap);
	if (st == ERR_UNSUPPORTED) {
		st = a->matmul_batch(a, &wref->buf, wref->type, exec_slot(ctx, op->in[0]),
							 exec_slot(ctx, op->out), n, k, ctx->rows.n_rows);
		if (st == OK && cap > 0.0f)
			st = matmul_softcap_apply(ctx, a, cap, n);
	}
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_copy_k_to_v(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = batch_copy_k_to_v(ctx->m, ctx->bs, ctx->rows.n_rows, ctx->op->in[0],
										 ctx->op->out, ctx->op->geom.kv_row_stride);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_matmul_residual(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	status_code	  st;
	weight_ref	 *wref = exec_weight_ref(ctx, ctx->op->w_idx);
	const buffer *w	   = &wref->buf;
	uint32_t	  wt   = wref->type;
	int			  n	   = ctx->op->u.matmul.n;
	int			  k	   = ctx->op->u.matmul.k;
	profile_weight_bytes(prof, ctx->op->stage, wt, n, k);
	if (ctx->rows.n_rows == 1 && a->matmul_residual && backend_has_cap(a, BCAP_MATMUL_RESIDUAL)) {
		buffer *out = exec_slot(ctx, ctx->op->out);
		st			= a->matmul_residual(a, w, wt, exec_slot(ctx, ctx->op->in[0]), out, out, n, k);
		goto out;
	}
	buffer *tmp = batch_slot(ctx->bs, RECIPE_SLOT_RESID_TMP);
	st = a->matmul_batch(a, w, wt, exec_slot(ctx, ctx->op->in[0]), tmp, n, k, ctx->rows.n_rows);
	if (st != OK)
		goto out;
	backend *add_be = a;
	if (!a->add_batch) {
		add_be = backend_host();
		if (!add_be || !add_be->add_batch) {
			st = ERR_UNSUPPORTED;
			goto out;
		}
		ensure_sync(a);
	}
	st = add_be->add_batch(add_be, exec_slot(ctx, ctx->op->out), tmp, n, ctx->rows.n_rows);
out:
	profile_end(prof, &ps);
	return st;
}

static ffn_down_args ffn_down_args_of(exec_ctx *ctx) {
	weight_ref	 *wref = exec_weight_ref(ctx, ctx->op->w_idx);
	ffn_down_args g	   = {&wref->buf,
						  wref->type,
						  ctx->op->u.matmul_ffn_down.n,
						  ctx->op->u.matmul_ffn_down.k,
						  ctx->op->u.matmul_ffn_down.activation,
						  ctx->op->u.matmul_ffn_down.fused_gate_up};
	if (g.n == 0)
		g.n = ctx->m->dim;
	profile_weight_bytes(&ctx->s->prof, ctx->op->stage, g.wt, g.n, g.k);
	return g;
}

static status_code ffn_down_fused(exec_ctx *ctx, backend *a) {
	ffn_down_args g = ffn_down_args_of(ctx);
	if (g.fused_gate_up && a->matmul_ffn_down_fused_batch)
		return a->matmul_ffn_down_fused_batch(a, g.w, g.wt, exec_slot(ctx, ctx->op->in[0]),
											  exec_slot(ctx, ctx->op->out), g.n, g.k, g.act,
											  ctx->rows.n_rows);
	return a->matmul_ffn_down_batch(a, g.w, g.wt, exec_slot(ctx, ctx->op->in[0]),
									exec_slot(ctx, ctx->op->in[1]), exec_slot(ctx, ctx->op->out),
									g.n, g.k, g.act, ctx->rows.n_rows);
}

static status_code ffn_down_composed(exec_ctx *ctx, backend *a) {
	ffn_down_args g		 = ffn_down_args_of(ctx);
	buffer		 *act	 = batch_slot(ctx->bs, RECIPE_SLOT_FFN_ACT);
	backend		 *act_be = a;
	if (!a->ffn_activate_batch) {
		act_be = backend_host();
		if (!act_be || !act_be->ffn_activate_batch)
			return ERR_UNSUPPORTED;
		ensure_sync(a);
	}
	status_code st = act_be->ffn_activate_batch(act_be, exec_slot(ctx, ctx->op->in[0]),
												exec_slot(ctx, ctx->op->in[1]), act, g.k, g.act,
												ctx->rows.n_rows);
	if (st != OK)
		return st;
	return a->matmul_batch(a, g.w, g.wt, act, exec_slot(ctx, ctx->op->out), g.n, g.k,
						   ctx->rows.n_rows);
}

status_code op_matmul_ffn_down(exec_ctx *ctx) {
	backend		 *a	 = exec_layer_backend(ctx);
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_down_native(a) ? ffn_down_fused(ctx, a) : ffn_down_composed(ctx, a);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_matmul_ffn_down_fused(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_down_fused(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_matmul_ffn_down_composed(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_down_composed(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rope(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	status_code	  st;
	int			  n_heads  = ctx->op->u.rope.n_heads;
	int			  head_dim = ctx->op->u.rope.head_dim;
	a->rope_neox		   = ctx->op->u.rope.rope_neox;
	exec_segments seg	   = exec_segments_of(ctx);
	buffer		 *whole	   = exec_slot(ctx, ctx->op->in[0]);
	st					   = OK;
	for (int c = 0; c < seg.n_calls && st == OK; c++) {
		buffer view = batch_row_view(whole, exec_seg_row0(&seg, c), n_heads * head_dim);
		st = a->rope_batch(a, &view, n_heads, head_dim, exec_segment_pos(ctx, c),
						   ctx->s->model.rope_cos, ctx->s->model.rope_sin, exec_seg_rows(&seg, c));
	}
	profile_end(prof, &ps);
	return st;
}

status_code op_rope_qk_fused(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	status_code	  st;
	int			  n_heads	 = ctx->op->u.rope.n_heads;
	int			  n_kv_heads = ctx->op->u.rope.n_kv_heads;
	int			  head_dim	 = ctx->op->u.rope.head_dim;
	a->rope_neox			 = ctx->op->u.rope.rope_neox;
	exec_segments seg		 = exec_segments_of(ctx);
	buffer		 *q_all		 = exec_slot(ctx, ctx->op->in[0]);
	buffer		 *k_all		 = exec_slot(ctx, ctx->op->in[1]);
	st						 = OK;
	for (int c = 0; c < seg.n_calls && st == OK; c++) {
		buffer q_view = batch_row_view(q_all, exec_seg_row0(&seg, c), n_heads * head_dim);
		buffer k_view = batch_row_view(k_all, exec_seg_row0(&seg, c), n_kv_heads * head_dim);
		st			  = a->rope_qk_batch(a, &q_view, &k_view, n_heads, n_kv_heads, head_dim,
										 exec_segment_pos(ctx, c), ctx->s->model.rope_cos,
										 ctx->s->model.rope_sin, exec_seg_rows(&seg, c));
	}
	profile_end(prof, &ps);
	return st;
}

status_code op_kv_put(exec_ctx *ctx) {
	profile_scope ps			= profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st			= OK;
	int			  kv_row_stride = ctx->op->geom.kv_row_stride;
	exec_segments seg			= exec_segments_of(ctx);
	buffer		 *k_all			= batch_slot(ctx->bs, ctx->op->in[0]);
	buffer		 *v_all			= batch_slot(ctx->bs, ctx->op->in[1]);
	if (ctx->rows.seg_rows) {
		scratch_run *run	= &ctx->s->run;
		run->seg_kv_k		= ctx->op->in[0];
		run->seg_kv_v		= ctx->op->in[1];
		run->seg_kv_stride	= kv_row_stride;
		run->seg_kv_pending = 1;
		profile_end(&ctx->s->prof, &ps);
		return OK;
	}
	for (int c = 0; c < seg.n_calls; c++) {
		buffer k_view = batch_row_view(k_all, exec_seg_row0(&seg, c), kv_row_stride);
		buffer v_view = batch_row_view(v_all, exec_seg_row0(&seg, c), kv_row_stride);
		st =
			kvcache_put_batch(exec_segment_cache(ctx, c), ctx->m, ctx->li, exec_segment_pos(ctx, c),
							  &k_view, &v_view, kv_row_stride, exec_seg_rows(&seg, c));
		if (st != OK)
			break;
	}
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code attention_multi_run(exec_ctx *ctx, backend *a, buffer *q_all, buffer *o_all,
									   const exec_segments *seg, int use_swa) {
	int	  n_heads			= ctx->op->u.attention.n_heads;
	int	  n_kv_heads		= ctx->op->u.attention.n_kv_heads;
	int	  head_dim			= ctx->op->u.attention.head_dim;
	float scale				= ctx->op->u.attention.scale;
	int	  sliding_window	= ctx->op->u.attention.sliding_window;
	int	  n_kv_heads_active = ctx->op->u.attention.n_kv_heads_active;
	int	  kv_layer =
		ctx->m->arch_info->has_variable_layer_dims ? ctx->op->u.attention.kv_layer : ctx->li;
	size_t			 bytes	= (size_t)seg->n_calls * sizeof(attn_batch_call);
	size_t			 floats = (bytes + sizeof(float) - 1) / sizeof(float);
	attn_batch_call *calls =
		(attn_batch_call *)float_buf_ensure_nocopy(&ctx->bs->op_scratch, floats, 64);
	status_code st = OK;
	for (int c = 0; c < seg->n_calls && st == OK; c++) {
		kvcache *cache = exec_segment_cache(ctx, c);
		buffer	*kb;
		buffer	*vb;
		int		 kv_slot;
		kvcache_attn_view(cache, ctx->m, ctx->li, kv_layer, &kb, &vb, &kv_slot);
		backend *kv_owner = kb->owner ? kb->owner : cache->backend;
		if (a != kv_owner && !backend_has_cap(kv_owner, BCAP_IS_HOST) &&
			!backend_has_cap(kv_owner, BCAP_HOST_VISIBLE_BUFFERS)) {
			st = ERR_UNSUPPORTED;
			break;
		}
		calls[c] = (attn_batch_call){.k			= kb,
									 .v			= vb,
									 .layer		= kv_slot,
									 .pos_start = exec_segment_pos(ctx, c),
									 .row0		= exec_seg_row0(seg, c),
									 .rows		= exec_seg_rows(seg, c)};
	}
	if (st == OK)
		st = a->attention_batch_multi(a, q_all, o_all, calls, seg->n_calls, n_heads, n_kv_heads,
									  head_dim, ctx->flash_attn, scale, n_kv_heads_active,
									  use_swa ? sliding_window : 0);
	return st;
}

static status_code attention_run(exec_ctx *ctx, backend *a, int use_swa) {
	int	  n_heads			= ctx->op->u.attention.n_heads;
	int	  n_kv_heads		= ctx->op->u.attention.n_kv_heads;
	int	  head_dim			= ctx->op->u.attention.head_dim;
	float scale				= ctx->op->u.attention.scale;
	int	  sliding_window	= ctx->op->u.attention.sliding_window;
	int	  n_kv_heads_active = ctx->op->u.attention.n_kv_heads_active;
	int	  kv_layer =
		ctx->m->arch_info->has_variable_layer_dims ? ctx->op->u.attention.kv_layer : ctx->li;

	exec_segments seg	= exec_segments_of(ctx);
	buffer		 *q_all = batch_slot(ctx->bs, ctx->op->in[0]);
	buffer		 *o_all = batch_slot(ctx->bs, ctx->op->out);
	status_code	  st	= OK;
	if (seg.n_calls > 1 && !ctx->rows.seg_rows && a->attention_batch_multi) {
		st = attention_multi_run(ctx, a, q_all, o_all, &seg, use_swa);
		if (st != ERR_UNSUPPORTED)
			return st;
		st = OK;
	}
	for (int c = 0; c < seg.n_calls && st == OK; c++) {
		buffer	 q_view = batch_row_view(q_all, exec_seg_row0(&seg, c), n_heads * head_dim);
		buffer	 o_view = batch_row_view(o_all, exec_seg_row0(&seg, c), n_heads * head_dim);
		buffer	*kb;
		buffer	*vb;
		int		 kv_slot;
		kvcache *seg_cache = exec_segment_cache(ctx, c);
		int		 n_ctx	   = seg_cache->n_ctx;
		if (ctx->rows.seg_rows) {
			scratch_run *run = &ctx->s->run;
			if (!run->seg_kv_pending) {
				st = ERR_INVALID_ARG;
				break;
			}
			buffer k_view = batch_row_view(batch_slot(ctx->bs, run->seg_kv_k),
										   exec_seg_row0(&seg, c), run->seg_kv_stride);
			buffer v_view = batch_row_view(batch_slot(ctx->bs, run->seg_kv_v),
										   exec_seg_row0(&seg, c), run->seg_kv_stride);
			st = kvcache_put_batch(seg_cache, ctx->m, ctx->li, exec_segment_pos(ctx, c), &k_view,
								   &v_view, run->seg_kv_stride, exec_seg_rows(&seg, c));
			if (st != OK)
				break;
		}
		kvcache_attn_view(seg_cache, ctx->m, ctx->li, kv_layer, &kb, &vb, &kv_slot);
		backend *kv_owner = kb->owner ? kb->owner : seg_cache->backend;
		if (a != kv_owner && !backend_has_cap(kv_owner, BCAP_IS_HOST) &&
			!backend_has_cap(kv_owner, BCAP_HOST_VISIBLE_BUFFERS)) {
			st = ERR_UNSUPPORTED;
			break;
		}
		if (use_swa)
			st = a->attention_swa_batch(a, &q_view, kb, vb, &o_view, kv_slot,
										exec_segment_pos(ctx, c), n_heads, n_kv_heads, head_dim,
										n_ctx, ctx->flash_attn, scale, sliding_window,
										n_kv_heads_active, exec_seg_rows(&seg, c));
		else
			st = a->attention_batch(a, &q_view, kb, vb, &o_view, kv_slot, exec_segment_pos(ctx, c),
									n_heads, n_kv_heads, head_dim, n_ctx, ctx->flash_attn, scale,
									n_kv_heads_active, exec_seg_rows(&seg, c));
	}
	ctx->s->run.seg_kv_pending = 0;
	return st;
}

static status_code attention_dynamic(exec_ctx *ctx) {
	backend *a		 = exec_layer_backend(ctx);
	int		 sliding = ctx->op->u.attention.sliding_window > 0 && ctx->li >= 0 &&
					   model_layer_is_sliding(ctx->m, ctx->li);
	if (sliding && !a->attention_swa_batch) {
		backend *host = backend_host();
		if (!host || !host->attention_swa_batch)
			return ERR_UNSUPPORTED;
		a = host;
	}
	return attention_run(ctx, a, sliding);
}

status_code op_attention_global(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = attention_run(ctx, exec_layer_backend(ctx), 0);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_attention_swa(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st =
		attention_run(ctx, exec_layer_backend(ctx), model_layer_is_sliding(ctx->m, ctx->li));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_attention(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = attention_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_add(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	status_code	  st;
	const int	  dim = ctx->m->dim;
	st = a->add_batch(a, exec_slot(ctx, ctx->op->in[0]), exec_slot(ctx, ctx->op->in[1]), dim,
					  ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st;
}

status_code op_swap(exec_ctx *ctx) {
	buffer *s0	= exec_slot(ctx, ctx->op->in[0]);
	buffer *s1	= exec_slot(ctx, ctx->op->in[1]);
	buffer	tmp = *s0;
	*s0			= *s1;
	*s1			= tmp;
	return OK;
}

status_code op_ffn_activate(exec_ctx *ctx) {
	backend		 *a	   = exec_layer_backend(ctx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, ctx->op->stage);
	status_code	  st;
	int			  n	  = ctx->op->u.ffn_act.n;
	int			  act = ctx->op->u.ffn_act.activation;
	st = a->ffn_activate_batch(a, exec_slot(ctx, ctx->op->in[0]), exec_slot(ctx, ctx->op->in[1]),
							   exec_slot(ctx, ctx->op->out), n, act, ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st;
}

static status_code ffn_fused_device(exec_ctx *ctx, backend *a) {
	int n = ctx->op->u.ffn_act.n;
	return ffn_activate_fused_device_fallback(ctx, a, n, ctx->op->u.ffn_act.activation, 2 * n,
											  ctx->rows.n_rows);
}

static status_code ffn_fused_host(exec_ctx *ctx) {
	int			 n	   = ctx->op->u.ffn_act.n;
	const float *fused = batch_buf_ptr(batch_slot(ctx->bs, ctx->op->in[0]));
	float		*out   = batch_buf_ptr(batch_slot(ctx->bs, ctx->op->out));
	backend		*t	   = exec_layer_backend(ctx);
	if (!t->ffn_activate_ex)
		return ERR_UNSUPPORTED;
	return ffn_activate_ex_rows(t, fused, out, n, ctx->op->u.ffn_act.activation, ctx->rows.n_rows,
								2 * n);
}

static status_code ffn_fused_dynamic(exec_ctx *ctx) {
	backend *a = exec_layer_backend(ctx);
	if (a->ffn_activate_fused_batch) {
		status_code st = a->ffn_activate_fused_batch(
			a, batch_slot(ctx->bs, ctx->op->in[0]), batch_slot(ctx->bs, ctx->op->out),
			ctx->op->u.ffn_act.n, ctx->op->u.ffn_act.activation, ctx->rows.n_rows);
		if (st != ERR_UNSUPPORTED)
			return st;
	}
	return backend_has_cap(a, BCAP_IS_HOST) ? ffn_fused_host(ctx) : ffn_fused_device(ctx, a);
}

status_code op_ffn_activate_fused_device(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_fused_device(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_ffn_activate_fused_host(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_fused_host(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_ffn_activate_fused(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = ffn_fused_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code softcap_run(exec_ctx *ctx, backend *t) {
	float cap = ctx->op->u.softcap.cap;
	if (cap <= 0.0f)
		return OK;
	return t->softcap(t, exec_slot(ctx, ctx->op->in[0]), cap,
					  ctx->m->vocab_size * ctx->rows.n_rows);
}

status_code op_softcap_native(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = softcap_run(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_softcap(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = softcap_run(ctx, OP_BACKEND(exec_layer_backend(ctx), softcap));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_logits_readback(exec_ctx *ctx) {
	if (!ctx->logits_out) {
		ctx->s->logits_view = NULL;
		return OK;
	}
	buffer *logits		= exec_slot(ctx, ctx->op->in[0]);
	ctx->s->logits_view = NULL;
	bool primary_synced = false;
	if (ctx->m->final_logit_softcap > 0.0f) {
		backend *owner = logits->owner ? logits->owner : ctx->m->backend;
		backend *t	   = owner->softcap ? owner : backend_host();
		if (!t || !t->softcap)
			return ERR_UNSUPPORTED;
		ensure_sync(owner);
		primary_synced = owner == ctx->m->backend;
		status_code st = t->softcap(t, logits, ctx->m->final_logit_softcap,
									ctx->rows.n_rows * model_output_size(ctx->m));
		if (st != OK)
			return st;
	}
	if (!primary_synced)
		ensure_sync(ctx->m->backend);
	float *view = logits->host_ptr ? (float *)((char *)logits->host_ptr + logits->offset)
								   : (buffer_is_host_resident(logits) ? buffer_f32(logits) : NULL);
	if (view && ctx->logits_out == ctx->s->logits_host) {
		ctx->s->logits_view = view;
		return OK;
	}
	return logits->owner->buffer_read_f32(logits->owner, logits, ctx->logits_out,
										  ctx->rows.n_rows * model_output_size(ctx->m));
}

typedef status_code (*batch_row_fn)(buffer *row, void *ud);

static status_code batch_row_each(exec_ctx *ctx, uint8_t slot, int row_elems, batch_row_fn fn,
								  void *ud) {
	for (int row = 0; row < ctx->rows.n_rows; row++) {
		buffer		rowb = batch_row_view(batch_slot(ctx->bs, slot), row, row_elems);
		status_code st	 = fn(&rowb, ud);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code rmsnorm_ph_row_fn(buffer *rowb, void *v) {
	rmsnorm_ph_row_ud *u = v;
	return u->t->rmsnorm_per_head(u->t, rowb, u->w, rowb, u->n_heads, u->head_dim, u->eps);
}

static status_code rmsnorm_nw_row_fn(buffer *rowb, void *v) {
	rmsnorm_nw_row_ud *u = v;
	return u->t->rmsnorm_noweight(u->t, rowb, rowb, u->n, u->eps);
}

static status_code rmsnorm_per_head_batched(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc = &ctx->op->geom;
	int n_heads				= ctx->op->w_idx == WIDX_ATTN_Q_NORM ? ctx->m->n_heads : lc->n_kv_heads;
	return t->rmsnorm_per_head_batch(
		t, exec_slot(ctx, ctx->op->in[0]), exec_weight(ctx, ctx->op->w_idx),
		exec_slot(ctx, ctx->op->in[0]), n_heads, lc->head_dim, ctx->m->norm_eps, ctx->rows.n_rows);
}

static status_code rmsnorm_per_head_rows(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc	  = &ctx->op->geom;
	int					 is_q = ctx->op->w_idx == WIDX_ATTN_Q_NORM;
	rmsnorm_ph_row_ud	 ud	  = {t, exec_weight(ctx, ctx->op->w_idx),
								 is_q ? ctx->m->n_heads : lc->n_kv_heads, lc->head_dim,
								 ctx->m->norm_eps};
	return batch_row_each(ctx, ctx->op->in[0], is_q ? lc->q_row_stride : lc->kv_row_stride,
						  rmsnorm_ph_row_fn, &ud);
}

status_code op_rmsnorm_per_head_batch(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_per_head_batched(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rmsnorm_per_head_rows(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_per_head_rows(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code rmsnorm_per_head_dynamic(exec_ctx *ctx) {
	backend *t = OP_BACKEND(exec_layer_backend(ctx), rmsnorm_per_head);
	return t->rmsnorm_per_head_batch ? rmsnorm_per_head_batched(ctx, t)
									 : rmsnorm_per_head_rows(ctx, t);
}

status_code op_rmsnorm_per_head(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_per_head_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code rmsnorm_noweight_ph_batched(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc = &ctx->op->geom;
	return t->rmsnorm_noweight_per_head_batch(t, exec_slot(ctx, ctx->op->in[0]),
											  exec_slot(ctx, ctx->op->in[0]), lc->n_kv_heads,
											  lc->head_dim, ctx->m->norm_eps, ctx->rows.n_rows);
}

static status_code rmsnorm_noweight_batched(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc = &ctx->op->geom;
	return t->rmsnorm_noweight_batch(t, exec_slot(ctx, ctx->op->in[0]),
									 exec_slot(ctx, ctx->op->in[0]), lc->kv_row_stride,
									 ctx->m->norm_eps, ctx->rows.n_rows);
}

static status_code rmsnorm_noweight_ph_rows(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc = &ctx->op->geom;
	for (int row = 0; row < ctx->rows.n_rows; row++) {
		buffer rowb = batch_row_view(batch_slot(ctx->bs, ctx->op->in[0]), row, lc->kv_row_stride);
		status_code st = t->rmsnorm_noweight_per_head(t, &rowb, &rowb, lc->n_kv_heads, lc->head_dim,
													  ctx->m->norm_eps);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code rmsnorm_noweight_rows(exec_ctx *ctx, backend *t) {
	const op_layer_geom *lc = &ctx->op->geom;
	rmsnorm_nw_row_ud	 ud = {t, ctx->m->norm_eps, lc->kv_row_stride};
	return batch_row_each(ctx, ctx->op->in[0], lc->kv_row_stride, rmsnorm_nw_row_fn, &ud);
}

status_code op_rmsnorm_noweight_ph_batch(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_noweight_ph_batched(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rmsnorm_noweight_batch(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_noweight_batched(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rmsnorm_noweight_ph_rows(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_noweight_ph_rows(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rmsnorm_noweight_rows(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_noweight_rows(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code rmsnorm_noweight_dynamic(exec_ctx *ctx) {
	backend *a = exec_layer_backend(ctx);
	backend *t = OP_BACKEND(a, rmsnorm_noweight_per_head);
	if (t->rmsnorm_noweight_per_head_batch)
		return rmsnorm_noweight_ph_batched(ctx, t);
	if (t->rmsnorm_noweight_batch)
		return rmsnorm_noweight_batched(ctx, t);
	if (t->rmsnorm_noweight_per_head)
		return rmsnorm_noweight_ph_rows(ctx, t);
	return rmsnorm_noweight_rows(ctx, OP_BACKEND(a, rmsnorm_noweight));
}

status_code op_rmsnorm_noweight(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_noweight_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code rmsnorm_add_fused(exec_ctx *ctx, backend *a) {
	return a->rmsnorm_add_batch(a, exec_slot(ctx, ctx->op->in[0]), exec_weight(ctx, ctx->op->w_idx),
								exec_slot(ctx, ctx->op->in[1]), exec_slot(ctx, ctx->op->out),
								ctx->m->dim, ctx->op->u.rmsnorm.eps, ctx->op->u.rmsnorm.out_scale,
								ctx->rows.n_rows);
}

static status_code rmsnorm_add_rows(exec_ctx *ctx, backend *a) {
	const buffer *w = exec_weight(ctx, ctx->op->w_idx);
	int			  n = ctx->m->dim;
	for (int row = 0; row < ctx->rows.n_rows; row++) {
		buffer		xrow   = batch_row_view(exec_slot(ctx, ctx->op->in[0]), row, n);
		buffer		resrow = batch_row_view(exec_slot(ctx, ctx->op->in[1]), row, n);
		buffer		outrow = batch_row_view(exec_slot(ctx, ctx->op->out), row, n);
		status_code st = a->rmsnorm_add(a, &xrow, w, &resrow, &outrow, n, ctx->op->u.rmsnorm.eps,
										ctx->op->u.rmsnorm.out_scale);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code rmsnorm_add_composed(exec_ctx *ctx, backend *a) {
	int			n		  = ctx->m->dim;
	float		out_scale = ctx->op->u.rmsnorm.out_scale;
	buffer	   *outb	  = exec_slot(ctx, ctx->op->out);
	status_code st =
		a->rmsnorm_batch(a, exec_slot(ctx, ctx->op->in[0]), exec_weight(ctx, ctx->op->w_idx), outb,
						 n, ctx->op->u.rmsnorm.eps, ctx->rows.n_rows);
	if (st == OK)
		st = a->add_batch(a, outb, exec_slot(ctx, ctx->op->in[1]), n, ctx->rows.n_rows);
	if (st != OK || out_scale == 1.0f)
		return st;
	if (a->scale_inplace)
		return a->scale_inplace(a, outb, out_scale, n * ctx->rows.n_rows);
	return scale_inplace_fallback(ctx->s, a, outb, n * ctx->rows.n_rows, out_scale);
}

status_code op_rmsnorm_add_fused(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_add_fused(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_rmsnorm_add_composed(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_add_composed(ctx, exec_layer_backend(ctx));
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code rmsnorm_add_dynamic(exec_ctx *ctx) {
	backend *a = exec_layer_backend(ctx);
	if (a->rmsnorm_add_batch)
		return rmsnorm_add_fused(ctx, a);
	if (a->rmsnorm_add && backend_has_cap(a, BCAP_RMSNORM_ADD) && ctx->rows.n_rows < 4)
		return rmsnorm_add_rows(ctx, a);
	return rmsnorm_add_composed(ctx, a);
}

status_code op_rmsnorm_add(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = rmsnorm_add_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

int exec_rmsnorm_add_norm(exec_ctx *ctx, const recipe_op *add, const recipe_op *norm) {
	backend *a = exec_layer_backend(ctx);
	if (!a->rmsnorm_add_norm_batch || norm->kind != OP_RMSNORM || norm->in[0] != add->out ||
		norm->u.rmsnorm.eps != add->u.rmsnorm.eps)
		return 0;
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, add->stage);
	status_code	  st   = a->rmsnorm_add_norm_batch(
		a, exec_slot(ctx, add->in[0]), exec_weight(ctx, add->w_idx), exec_slot(ctx, add->in[1]),
		exec_slot(ctx, add->out), exec_weight(ctx, norm->w_idx), exec_slot(ctx, norm->out),
		ctx->m->dim, add->u.rmsnorm.eps, add->u.rmsnorm.out_scale, ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st == OK ? 2 : 0;
}

int exec_add_scale(exec_ctx *ctx, const recipe_op *add, const recipe_op *scale) {
	if (add->kind != OP_ADD || scale->kind != OP_SCALE || scale->in[0] != add->out)
		return 0;
	backend *a = exec_layer_backend(ctx);
	if (!a->add_batch || !a->scale_inplace)
		return 0;
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, add->stage);
	status_code	  st   = a->add_batch(a, exec_slot(ctx, add->in[0]), exec_slot(ctx, add->in[1]),
									  ctx->m->dim, ctx->rows.n_rows);
	if (st == OK)
		st = a->scale_inplace(a, exec_slot(ctx, add->in[0]), scale->u.scale.scale,
							  ctx->m->dim * ctx->rows.n_rows);
	profile_end(prof, &ps);
	return st == OK ? 2 : 0;
}

int exec_matmul_residual_norm(exec_ctx *ctx, const recipe_op *mm, const recipe_op *norm) {
	if (ctx->rows.n_rows != 1 || mm->kind != OP_MATMUL_RESIDUAL || norm->kind != OP_RMSNORM ||
		norm->in[0] != mm->out || norm->w_idx == RECIPE_NO_WEIGHT)
		return 0;
	backend		 *a	   = exec_layer_backend(ctx);
	weight_ref	 *wref = exec_weight_ref(ctx, mm->w_idx);
	profile		 *prof = &ctx->s->prof;
	profile_scope ps   = profile_begin(prof, mm->stage);
	status_code	  st   = a->matmul_residual(a, &wref->buf, wref->type, exec_slot(ctx, mm->in[0]),
											exec_slot(ctx, mm->in[1]), exec_slot(ctx, mm->out),
											mm->u.matmul.n, mm->u.matmul.k);
	if (st == OK) {
		buffer *tmp = exec_slot(ctx, mm->out);
		st = a->rmsnorm_batch(a, tmp, exec_weight(ctx, norm->w_idx), exec_slot(ctx, norm->out),
							  ctx->m->dim, norm->u.rmsnorm.eps, ctx->rows.n_rows);
	}
	profile_end(prof, &ps);
	return st == OK ? 2 : 0;
}

int exec_add_norm(exec_ctx *ctx, const recipe_op *add, const recipe_op *norm) {
	if (add->kind != OP_ADD || norm->kind != OP_RMSNORM || norm->in[0] != add->out)
		return 0;
	backend *a = exec_layer_backend(ctx);
	if (a->rmsnorm_preadd_batch) {
		profile		 *prof = &ctx->s->prof;
		profile_scope ps   = profile_begin(prof, add->stage);
		status_code	  st =
			a->rmsnorm_preadd_batch(a, exec_slot(ctx, add->in[0]), exec_slot(ctx, add->in[1]),
									exec_weight(ctx, norm->w_idx), exec_slot(ctx, norm->out),
									ctx->m->dim, norm->u.rmsnorm.eps, ctx->rows.n_rows);
		profile_end(prof, &ps);
		return st == OK ? 2 : 0;
	}
	if (!a->add_batch || !a->rmsnorm_batch)
		return 0;
	status_code st = a->add_batch(a, exec_slot(ctx, add->in[0]), exec_slot(ctx, add->in[1]),
								  ctx->m->dim, ctx->rows.n_rows);
	if (st != OK)
		return 0;
	st = a->rmsnorm_batch(a, exec_slot(ctx, add->in[0]), exec_weight(ctx, norm->w_idx),
						  exec_slot(ctx, norm->out), ctx->m->dim, norm->u.rmsnorm.eps,
						  ctx->rows.n_rows);
	return st == OK ? 2 : 0;
}

static status_code scale_run(exec_ctx *ctx, int native) {
	backend					   *a	 = exec_layer_backend(ctx);
	profile					   *prof = &ctx->s->prof;
	profile_scope				ps	 = profile_begin(prof, ctx->op->stage);
	status_code					st	 = OK;
	const struct layer_weights *L	 = &ctx->m->layers[ctx->li];
	float						sc	 = ctx->op->u.scale.scale;
	if (ctx->m->arch_info->has_layer_output_scale && L && L->layer_out_scale != 1.0f)
		sc = L->layer_out_scale;
	if (sc == 1.0f)
		return OK;
	int scale_dim = ctx->m->dim;
	if (native) {
		st = a->scale_inplace(a, exec_slot(ctx, ctx->op->in[0]), sc, scale_dim * ctx->rows.n_rows);
	} else {
		st = scale_inplace_fallback(ctx->s, a, exec_slot(ctx, ctx->op->in[0]),
									scale_dim * ctx->rows.n_rows, sc);
	}
	profile_end(prof, &ps);
	return st;
}

status_code op_scale(exec_ctx *ctx) {
	return scale_run(ctx, exec_layer_backend(ctx)->scale_inplace != NULL);
}

status_code op_scale_native(exec_ctx *ctx) {
	return scale_run(ctx, 1);
}

status_code op_scale_host(exec_ctx *ctx) {
	return scale_run(ctx, 0);
}

static status_code ffn_activate_ex_rows(backend *t, const float *fused, float *out, int n, int act,
										int n_rows, int fused_stride) {
	for (int row = 0; row < n_rows; row++) {
		const float *g	= fused + (size_t)row * fused_stride;
		const float *u	= g + n;
		float		*o	= out + (size_t)row * n;
		buffer		 gb = buffer_host_view(t, (void *)g, (size_t)n * sizeof(float));
		buffer		 ub = buffer_host_view(t, (void *)u, (size_t)n * sizeof(float));
		buffer		 ob = buffer_host_view(t, o, (size_t)n * sizeof(float));
		status_code	 st = t->ffn_activate_ex(t, &gb, &ub, &ob, n, act);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code ffn_activate_fused_device_fallback(exec_ctx *ctx, backend *a, int n, int act,
													  int fused_stride, int n_rows) {
	buffer *fused_buf = batch_slot(ctx->bs, ctx->op->in[0]);
	buffer *out_buf	  = batch_slot(ctx->bs, ctx->op->out);
	float  *fused_host =
		float_buf_ensure_nocopy(&ctx->bs->moe_fused_host, (size_t)n_rows * fused_stride, 64);
	float	   *out_host = float_buf_ensure_nocopy(&ctx->bs->moe_fact_out, (size_t)n_rows * n, 64);
	status_code st		 = a->buffer_read_f32(a, fused_buf, fused_host, n_rows * fused_stride);
	if (st != OK)
		return st;
	backend *t = op_host_backend();
	if (!t->ffn_activate_ex)
		return ERR_UNSUPPORTED;
	st = ffn_activate_ex_rows(t, fused_host, out_host, n, act, n_rows, fused_stride);
	if (st != OK)
		return st;
	return a->buffer_write_f32(a, out_buf, out_host, n_rows * n);
}

static status_code matmul_multi_activate(exec_ctx *ctx, backend *a, int n, int activation) {
	backend *t = a->ffn_activate_batch ? a : backend_host();
	if (!t || !t->ffn_activate_batch)
		return ERR_UNSUPPORTED;
	if (t != a) {
		ensure_sync(a);
	}
	buffer *act = batch_slot(ctx->bs, ctx->op->out);
	return t->ffn_activate_batch(t, act, batch_slot(ctx->bs, ctx->op->out1), act, n, activation,
								 ctx->rows.n_rows);
}

static status_code matmul_multi_run(exec_ctx *ctx, backend *a, int fused) {
	const layer_weights *lw = &ctx->m->layers[ctx->li];
	int					 k	= ctx->op->u.matmul_multi.k;
	if (ctx->op->w_idx == WIDX_WQ) {
		const int *n_out  = ctx->op->u.matmul_multi.n_out;
		int		   n_mats = ctx->op->u.matmul_multi.v_from_k ? 2 : 3;
		if (fused) {
			const buffer *ws[3]	 = {&lw->wq.buf, &lw->wk.buf, &lw->wv.buf};
			uint32_t	  wts[3] = {lw->wq.type, lw->wk.type, lw->wv.type};
			int			  nb	 = n_mats;
			for (int i = 0; i < nb; i++)
				profile_weight_bytes(&ctx->s->prof, ctx->op->stage, wts[i], n_out[i], k);
			buffer *ys[3]  = {batch_slot(ctx->bs, ctx->op->out), batch_slot(ctx->bs, ctx->op->out1),
							  batch_slot(ctx->bs, ctx->op->out2)};
			status_code st = a->matmul_multi_batch(a, ws, wts, batch_slot(ctx->bs, ctx->op->in[0]),
												   ys, n_out, k, n_mats, ctx->rows.n_rows);
			if (st == OK && ctx->op->u.matmul_multi.v_from_k)
				st = batch_copy_k_to_v(ctx->m, ctx->bs, ctx->rows.n_rows, ctx->op->out1,
									   ctx->op->out2, ctx->op->geom.kv_row_stride);
			return st;
		}
		status_code st =
			a->matmul_batch(a, &lw->wq.buf, lw->wq.type, batch_slot(ctx->bs, ctx->op->in[0]),
							batch_slot(ctx->bs, ctx->op->out), n_out[0], k, ctx->rows.n_rows);
		if (st == OK)
			st = a->matmul_batch(a, &lw->wk.buf, lw->wk.type, batch_slot(ctx->bs, ctx->op->in[0]),
								 batch_slot(ctx->bs, ctx->op->out1), n_out[1], k, ctx->rows.n_rows);
		if (st == OK && !ctx->op->u.matmul_multi.v_from_k)
			st = a->matmul_batch(a, &lw->wv.buf, lw->wv.type, batch_slot(ctx->bs, ctx->op->in[0]),
								 batch_slot(ctx->bs, ctx->op->out2), n_out[2], k, ctx->rows.n_rows);
		if (st == OK && ctx->op->u.matmul_multi.v_from_k)
			st = batch_copy_k_to_v(ctx->m, ctx->bs, ctx->rows.n_rows, ctx->op->out1, ctx->op->out2,
								   ctx->op->geom.kv_row_stride);
		return st;
	}
	if (ctx->op->w_idx == WIDX_GATE) {
		const int *n_out	= ctx->op->u.matmul_multi.n_out;
		int		   act_fuse = ctx->op->u.matmul_multi.act_fuse;
		if (fused) {
			const buffer *ws[2]	 = {&lw->gate_w.buf, &lw->up_w.buf};
			uint32_t	  wts[2] = {lw->gate_w.type, lw->up_w.type};
			profile_weight_bytes(&ctx->s->prof, ctx->op->stage, wts[0], n_out[0], k);
			profile_weight_bytes(&ctx->s->prof, ctx->op->stage, wts[1], n_out[1], k);
			buffer *ys[2] = {batch_slot(ctx->bs, ctx->op->out), batch_slot(ctx->bs, ctx->op->out1)};
			status_code st = ERR_UNSUPPORTED;
			if (act_fuse && a->matmul_gate_act_batch)
				st = a->matmul_gate_act_batch(a, ws[0], wts[0], ws[1], wts[1],
											  batch_slot(ctx->bs, ctx->op->in[0]), ys[0], ys[1],
											  n_out[0], k, act_fuse - 1, ctx->rows.n_rows);
			if (st == OK)
				return OK;
			if (st != ERR_UNSUPPORTED)
				return st;
			st = a->matmul_multi_batch(a, ws, wts, batch_slot(ctx->bs, ctx->op->in[0]), ys, n_out,
									   k, 2, ctx->rows.n_rows);
			return st == OK && act_fuse ? matmul_multi_activate(ctx, a, n_out[0], act_fuse - 1)
										: st;
		}
		status_code st = a->matmul_batch(
			a, &lw->gate_w.buf, lw->gate_w.type, batch_slot(ctx->bs, ctx->op->in[0]),
			batch_slot(ctx->bs, ctx->op->out), n_out[0], k, ctx->rows.n_rows);
		if (st == OK)
			st = a->matmul_batch(a, &lw->up_w.buf, lw->up_w.type,
								 batch_slot(ctx->bs, ctx->op->in[0]),
								 batch_slot(ctx->bs, ctx->op->out1), n_out[1], k, ctx->rows.n_rows);
		return st == OK && act_fuse ? matmul_multi_activate(ctx, a, n_out[0], act_fuse - 1) : st;
	}
	return ERR_INVALID_ARG;
}

static status_code matmul_multi_dynamic(exec_ctx *ctx) {
	backend *a = exec_layer_backend(ctx);
	return matmul_multi_run(ctx, a, a->matmul_multi_batch != NULL);
}

status_code op_matmul_multi_fused(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = matmul_multi_run(ctx, exec_layer_backend(ctx), 1);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code op_matmul_multi_split(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = matmul_multi_run(ctx, exec_layer_backend(ctx), 0);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

status_code matmul_multi_batch_body(exec_ctx *ctx) {
	profile_scope ps = profile_begin(&ctx->s->prof, ctx->op->stage);
	status_code	  st = matmul_multi_dynamic(ctx);
	profile_end(&ctx->s->prof, &ps);
	return st;
}

static status_code batch_copy_k_to_v(model *m, batch_scratch *bs, int n_tokens, uint8_t k_slot,
									 uint8_t v_slot, int kv_row_stride) {
	backend *a	= m->backend;
	buffer	*kb = &bs->pair[k_slot].b;
	buffer	*vb = &bs->pair[v_slot].b;

	return copy_k_to_v_buffers(a, kb, vb, kv_row_stride, kv_row_stride, n_tokens, &bs->copy_tmp);
}

status_code op_rmsnorm_matmul(exec_ctx *ctx) {
	profile_scope	 ps	   = profile_begin(&ctx->s->prof, ctx->op->stage);
	backend			*a	   = exec_layer_backend(ctx);
	const recipe_op *op	   = ctx->op;
	const buffer	*x	   = exec_slot(ctx, op->in[0]);
	const buffer	*gamma = exec_weight(ctx, op->w_idx2);
	buffer			*tmp   = batch_slot(ctx->bs, op->in[3]);
	const buffer	*ws[3];
	uint32_t		 wts[3];
	buffer			*ys[3];
	int				 ns[3];
	int				 n_mats = 1;
	int				 k		= 0;
	int				 n		= ctx->m->dim;
	int				 rows	= ctx->rows.n_rows;

	if (op->inner_kind == OP_MATMUL) {
		weight_ref *wr = exec_weight_ref(ctx, op->w_idx);
		ws[0]		   = &wr->buf;
		wts[0]		   = wr->type;
		ys[0]		   = batch_slot(ctx->bs, op->out);
		ns[0]		   = op->u.matmul.n;
		k			   = op->u.matmul.k;
	} else if (op->inner_kind == OP_MATMUL_MULTI) {
		const layer_weights *lw = &ctx->m->layers[ctx->li];
		const int			*no = op->u.matmul_multi.n_out;
		if (op->w_idx == WIDX_WQ) {
			ws[0]  = &lw->wq.buf;
			ws[1]  = &lw->wk.buf;
			ws[2]  = &lw->wv.buf;
			wts[0] = lw->wq.type;
			wts[1] = lw->wk.type;
			wts[2] = lw->wv.type;
			ys[0]  = batch_slot(ctx->bs, op->out);
			ys[1]  = batch_slot(ctx->bs, op->out1);
			ys[2]  = batch_slot(ctx->bs, op->out2);
			n_mats = op->u.matmul_multi.v_from_k ? 2 : 3;
			k	   = op->u.matmul_multi.k;
		} else if (op->w_idx == WIDX_GATE) {
			ws[0]  = &lw->gate_w.buf;
			ws[1]  = &lw->up_w.buf;
			wts[0] = lw->gate_w.type;
			wts[1] = lw->up_w.type;
			ys[0]  = batch_slot(ctx->bs, op->out);
			ys[1]  = batch_slot(ctx->bs, op->out1);
			n_mats = 2;
			k	   = op->u.matmul_multi.k;
		} else {
			profile_end(&ctx->s->prof, &ps);
			return ERR_INVALID_ARG;
		}
		for (int i = 0; i < n_mats; i++)
			ns[i] = no[i];
	} else {
		profile_end(&ctx->s->prof, &ps);
		return ERR_INVALID_ARG;
	}

	status_code st = ERR_UNSUPPORTED;
	if (a->rmsnorm_matmul_batch)
		st = a->rmsnorm_matmul_batch(a, x, gamma, tmp, ws, wts, ys, ns, n_mats, n, k, op->norm_eps,
									 rows);
	if (st == ERR_UNSUPPORTED) {
		backend *nb = a->rmsnorm_batch ? a : backend_host();
		if (!nb || !nb->rmsnorm_batch) {
			profile_end(&ctx->s->prof, &ps);
			return ERR_UNSUPPORTED;
		}
		if (nb != a)
			ensure_sync(a);
		st = nb->rmsnorm_batch(nb, x, gamma, tmp, n, op->norm_eps, rows);
		if (st == OK) {
			recipe_op inner = *op;
			inner.kind		= op->inner_kind;
			inner.in[0]		= op->in[3];
			exec_ctx ictx	= *ctx;
			ictx.op			= &inner;
			st = inner.kind == OP_MATMUL ? op_matmul_plain(&ictx) : matmul_multi_batch_body(&ictx);
		}
		profile_end(&ctx->s->prof, &ps);
		return st;
	}
	if (st == OK && op->inner_kind == OP_MATMUL_MULTI) {
		if (op->u.matmul_multi.v_from_k)
			st = batch_copy_k_to_v(ctx->m, ctx->bs, rows, op->out1, op->out2,
								   op->geom.kv_row_stride);
		if (st == OK && op->u.matmul_multi.act_fuse)
			st = matmul_multi_activate(ctx, a, ns[0], op->u.matmul_multi.act_fuse - 1);
	}
	profile_end(&ctx->s->prof, &ps);
	return st;
}
