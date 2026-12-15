#include "mtp.h"
#include "loader/loader.h"

#include "context.h"
#include "log.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MTP_PREFILL_CHUNK 256
#define MTP_PROBE_PERIOD 64
#define MTP_EXPLORE_PERIOD 16
#define MTP_EXPLORE_PERIOD_MAX 1024
#define MTP_QUEUE_MAX 1024
#define MTP_EMA 0.2

typedef struct {
	int	 block;
	bool nextn_norm;
	bool nextn_head;
	bool nextn_embd;
} mtp_view;

#define MTP_DEPTH_DECAY 0.97

static const float mtp_conf_edge[MTP_CONF_BUCKETS - 1] = {0.5f, 0.7f, 0.85f, 0.95f};

static const float mtp_conf_prior[MTP_CONF_BUCKETS] = {0.35f, 0.6f, 0.78f, 0.9f, 0.975f};

static void mtp_ema(double *v, double sample) {
	*v = *v < 0.0 ? sample : *v + MTP_EMA * (sample - *v);
}

static bool mtp_find_prefix(const gguf_ctx *g, const char **prefix) {
	return gguf_get_str(g, "general.architecture", prefix) == OK && *prefix;
}

static int mtp_head_block(const gguf_ctx *g) {
	const char *prefix = NULL;
	if (!mtp_find_prefix(g, &prefix))
		return -1;
	char	key[160];
	int32_t all = 0, nextn = 0;
	snprintf(key, sizeof(key), "%s.block_count", prefix);
	if (gguf_get_i32(g, key, &all) != OK)
		return -1;
	snprintf(key, sizeof(key), "%s.nextn_predict_layers", prefix);
	if (gguf_get_i32(g, key, &nextn) != OK || nextn < 1 || nextn >= all)
		return -1;
	int block = all - nextn;
	snprintf(key, sizeof(key), "blk.%d.nextn.eh_proj.weight", block);
	return gguf_find_tensor(g, key) ? block : -1;
}

int mtp_probe_gguf(const gguf_ctx *g) {
	return g ? mtp_head_block(g) : -1;
}

int mtp_probe(const char *path) {
	if (!path || !path[0])
		return -1;
	gguf_ctx g;
	if (loader_load_metadata(&g, path) != OK)
		return -1;
	int block = mtp_probe_gguf(&g);
	gguf_free(&g);
	return block;
}

static bool mtp_has_nextn(const gguf_ctx *g, int block, const char *suffix) {
	char name[128];
	snprintf(name, sizeof(name), "blk.%d.nextn.%s", block, suffix);
	return gguf_find_tensor(g, name) != NULL;
}

static const char *mtp_rename(const char *name, char *buf, size_t cap, void *ud) {
	const mtp_view *v = ud;
	int				k, used = 0;
	if (sscanf(name, "blk.%d.%n", &k, &used) == 1 && used > 0) {
		const char *rest = name + used;
		if (k != v->block) {
			snprintf(buf, cap, "main.%s", name);
			return buf;
		}
		if (strncmp(rest, "nextn.", 6) != 0) {
			snprintf(buf, cap, "blk.0.%s", rest);
			return buf;
		}
		rest += 6;
		if (!strcmp(rest, "eh_proj.weight"))
			return "mtp.eh_proj.weight";
		if (!strcmp(rest, "enorm.weight"))
			return "mtp.enorm.weight";
		if (!strcmp(rest, "hnorm.weight"))
			return "mtp.hnorm.weight";
		if (!strcmp(rest, "shared_head_norm.weight"))
			return "output_norm.weight";
		if (!strcmp(rest, "shared_head_head.weight"))
			return "output.weight";
		if (!strcmp(rest, "embed_tokens.weight"))
			return "token_embd.weight";
		snprintf(buf, cap, "mtp.unused.%s", rest);
		return buf;
	}
	if ((v->nextn_norm && !strcmp(name, "output_norm.weight")) ||
		(v->nextn_head && !strcmp(name, "output.weight")) ||
		(v->nextn_embd && !strcmp(name, "token_embd.weight"))) {
		snprintf(buf, cap, "main.%s", name);
		return buf;
	}
	return name;
}

static status_code mtp_apply_view(gguf_ctx *g, void *ud) {
	mtp_view *v = ud;
	v->block	= mtp_head_block(g);
	if (v->block < 0)
		return ERR_NOT_FOUND;
	v->nextn_norm = mtp_has_nextn(g, v->block, "shared_head_norm.weight");
	v->nextn_head = mtp_has_nextn(g, v->block, "shared_head_head.weight");
	v->nextn_embd = mtp_has_nextn(g, v->block, "embed_tokens.weight");

	const char *prefix = NULL;
	if (!mtp_find_prefix(g, &prefix))
		return ERR_FORMAT;
	const arch_info *ai = arch_lookup(arch_detect(g));
	char			 key[160];
	snprintf(key, sizeof(key), "%s.block_count", prefix);
	status_code s = gguf_set_i32(g, key, 1);
	snprintf(key, sizeof(key), "%s.nextn_predict_layers", prefix);
	if (s == OK)
		s = gguf_set_i32(g, key, 0);
	if (s == OK && ai && ai->is_hybrid_recurrent) {
		snprintf(key, sizeof(key), "%s.full_attention_interval", prefix);
		s = gguf_set_i32(g, key, 1);
		snprintf(key, sizeof(key), "%s.attention.full_attention_interval", prefix);
		if (s == OK)
			s = gguf_set_i32(g, key, 1);
	}
	if (s == OK && ai && ai->is_moe) {
		snprintf(key, sizeof(key), "%s.leading_dense_block_count", prefix);
		s = gguf_set_i32(g, key, 0);
	}
	if (s != OK)
		return s;
	return gguf_rename_tensors(g, mtp_rename, v);
}

static bool mtp_arch_supported(const model *m) {
	const arch_info *a = m->arch_info;
	return a && !a->is_kda && !a->hybrid_shortconv && !a->has_hyper_connections &&
		   !a->has_scale_embeddings && !a->has_variable_layer_dims && !a->has_post_norm_ple &&
		   m->sliding_window <= 0 && !m->has_per_layer_embeddings;
}

static void mtp_free_buffers(mtp_state *st) {
	xfree(st->pending_hidden);
	xfree(st->hid_main);
	xfree(st->hid_head);
	xfree(st->x_buf);
	xfree(st->cat_buf);
	xfree(st->norm_buf);
	xfree(st->head_logits);
	xfree(st->verify_logits);
	xfree(st->tok_buf);
	xfree(st->queue_hid);
	xfree(st->queue_tok);
	xfree(st->carry_buf.p);
	st->carry_buf.p	  = NULL;
	st->carry_buf.cap = 0;
	for (int i = 0; st->snapshot && i < st->snap_n; i++)
		xfree(st->snapshot[i]);
	xfree(st->snapshot);
	xfree(st->snapshot_bytes);
	for (int i = 0; st->ckpt && i < st->snap_n; i++)
		xfree(st->ckpt[i]);
	xfree(st->ckpt);
}

static void mtp_destroy(mtp_state *st) {
	if (!st)
		return;
	if (st->scratch.model.backend)
		compute_scratch_free(&st->scratch);
	kvcache_free(&st->kv);
	model_free(&st->head.m);
	mtp_free_buffers(st);
	xfree(st);
}

static status_code mtp_alloc_buffers(mtp_state *st, const context *c) {
	int dim			   = c->m.dim;
	int rows		   = MTP_PREFILL_CHUNK + MTP_MAX_DRAFT + 2;
	int out_sz		   = model_output_size(&c->m);
	int head_sz		   = model_output_size(&st->head.m);
	st->rows_cap	   = rows;
	st->pending_hidden = xcalloc((size_t)dim, sizeof(float));
	st->hid_main	   = xcalloc((size_t)rows * dim, sizeof(float));
	st->hid_head	   = xcalloc((size_t)rows * dim, sizeof(float));
	st->x_buf		   = xcalloc((size_t)rows * dim, sizeof(float));
	st->cat_buf		   = xcalloc((size_t)rows * 2 * dim, sizeof(float));
	st->norm_buf	   = xcalloc((size_t)rows * dim, sizeof(float));
	st->head_logits	   = xcalloc((size_t)head_sz, sizeof(float));
	st->verify_logits  = xcalloc((size_t)(MTP_MAX_DRAFT + 1) * out_sz, sizeof(float));
	st->tok_buf		   = xcalloc((size_t)rows, sizeof(int32_t));
	st->queue_hid	   = xcalloc((size_t)MTP_QUEUE_MAX * dim, sizeof(float));
	st->queue_tok	   = xcalloc((size_t)MTP_QUEUE_MAX, sizeof(int32_t));
	st->snapshot	   = xcalloc((size_t)c->m.n_layers, sizeof(float *));
	st->snapshot_bytes = xcalloc((size_t)c->m.n_layers, sizeof(size_t));
	st->ckpt		   = xcalloc((size_t)c->m.n_layers, sizeof(float *));
	st->snap_n		   = c->m.n_layers;
	return OK;
}

status_code mtp_init(context *c, const config *cfg, backend *be) {
	const char *path	= cfg->mtp_model && cfg->mtp_model[0] ? cfg->mtp_model : cfg->model;
	int			n_draft = cfg->mtp_draft < 1 ? 1 : MIN(cfg->mtp_draft, MTP_MAX_DRAFT);
	if (!mtp_arch_supported(&c->m)) {
		WARN("mtp: architecture '%s' is not supported; MTP disabled",
			 c->m.arch_info ? c->m.arch_info->gguf_name : "?");
		return ERR_UNSUPPORTED;
	}
	if (mtp_probe(path) < 0) {
		WARN("mtp: no MTP/NextN head found in '%s'; load one with the MTP model setting",
			 path ? path : "(none)");
		return ERR_NOT_FOUND;
	}

	mtp_state *st	   = xcalloc(1, sizeof(*st));
	st->be			   = be ? be : c->backend;
	st->n_draft		   = n_draft;
	st->min_prob	   = cfg->mtp_min_prob;
	st->t_tok_us	   = -1.0;
	st->t_head_us	   = -1.0;
	st->t_row_us	   = -1.0;
	st->explore_period = MTP_EXPLORE_PERIOD;

	mtp_view	view = {0};
	status_code s	 = model_load_parse_view(&st->head.m, path, st->be, 1, cfg->repack, NULL,
											 mtp_apply_view, &view);
	if (s != OK) {
		ERROR("mtp: failed to parse head from '%s'", path);
		xfree(st);
		return s;
	}
	model *h = &st->head.m;
	if (h->arch != c->m.arch || h->dim != c->m.dim || h->vocab_size != c->m.vocab_size) {
		ERROR("mtp: head in '%s' does not match the main model (arch/dim/vocab)", path);
		s = ERR_FORMAT;
		goto fail;
	}
	st->head.head_block = view.block;
	st->head.eh_proj	= gguf_find_tensor(&h->gctx, "mtp.eh_proj.weight");
	st->head.enorm		= gguf_find_tensor(&h->gctx, "mtp.enorm.weight");
	st->head.hnorm		= gguf_find_tensor(&h->gctx, "mtp.hnorm.weight");
	st->head.embd		= gguf_find_tensor(&h->gctx, "token_embd.weight");
	if (!st->head.eh_proj || !st->head.enorm || !st->head.hnorm || !st->head.embd ||
		!st->head.eh_proj->data || !st->head.enorm->data || !st->head.hnorm->data ||
		!st->head.embd->data || st->head.enorm->type != GGML_TYPE_F32 ||
		st->head.hnorm->type != GGML_TYPE_F32 ||
		st->head.eh_proj->dims[0] != (uint64_t)2 * h->dim ||
		st->head.eh_proj->dims[1] != (uint64_t)h->dim) {
		ERROR("mtp: head tensors (eh_proj/enorm/hnorm/token_embd) missing or malformed");
		s = ERR_FORMAT;
		goto fail;
	}

	backend_host_request();
	st->be->rope_neox = h->arch_info->uses_neox_rope;
	h->topo			  = c->m.topo;

	s = model_upload_weights(h);
	if (s != OK)
		goto fail;
	s = model_build_recipe(h);
	if (s != OK)
		goto fail;
	s = kvcache_init(&st->kv, h, c->n_ctx, (kv_quant_type)c->kv.kv_quant);
	if (s != OK)
		goto fail_kv;
	compute_scratch_init(&st->scratch);
	st->scratch.interrupt	  = &c->interrupt;
	st->scratch.model.backend = st->be;
	mtp_alloc_buffers(st, c);

	c->mtp = st;
	INFO("mtp: head block %d loaded from '%s' on '%s' (draft=%d)", view.block, path_basename(path),
		 st->be->name, n_draft);
	return OK;

fail_kv:
	kvcache_free(&st->kv);
fail:
	model_free(h);
	xfree(st);
	return s;
}

void mtp_free(context *c) {
	if (!c || !c->mtp)
		return;
	mtp_destroy(c->mtp);
	c->mtp = NULL;
}

void mtp_reset(context *c) {
	mtp_state *st = c ? c->mtp : NULL;
	if (!st)
		return;
	kvcache_reset(&st->kv);
	st->has_pending = false;
	st->queue_n		= 0;
}

bool mtp_active(const context *c) {
	const mtp_state *st = c->mtp;
	return st && !st->disabled && !c->decode_step && !c->debug_forward;
}

static void mtp_disable(mtp_state *st, const char *why) {
	if (!st->disabled)
		WARN("mtp: disabled (%s); continuing without speculation", why);
	st->disabled	= true;
	st->has_pending = false;
}

static status_code mtp_prelude(mtp_state *st, const context *c, const int32_t *next,
							   const float *hidden, int n) {
	const int		   dim		 = c->m.dim;
	const float		   eps		 = st->head.m.norm_eps;
	backend			  *hb		 = backend_host();
	const gguf_tensor *emb		 = st->head.embd;
	size_t			   row_bytes = ggml_row_size(emb->type, (size_t)dim);
	for (int r = 0; r < n; r++) {
		int32_t t = next[r];
		if (t < 0 || t >= c->m.vocab_size)
			return ERR_INVALID_ARG;
		hb->dequant_row(hb, emb->type, (const char *)emb->data + (size_t)t * row_bytes, dim,
						st->norm_buf + (size_t)r * dim);
	}
	buffer		wn = buffer_host_view(hb, (void *)st->head.enorm->data, st->head.enorm->byte_size);
	buffer		xb = buffer_host_view(hb, st->norm_buf, (size_t)n * dim * sizeof(float));
	buffer		yb = buffer_host_view(hb, st->x_buf, (size_t)n * dim * sizeof(float));
	status_code s  = hb->rmsnorm_batch(hb, &xb, &wn, &yb, dim, eps, n);
	if (s != OK)
		return s;
	for (int r = 0; r < n; r++)
		memcpy(st->cat_buf + (size_t)r * 2 * dim, st->x_buf + (size_t)r * dim,
			   (size_t)dim * sizeof(float));

	buffer wh	 = buffer_host_view(hb, (void *)st->head.hnorm->data, st->head.hnorm->byte_size);
	buffer hb_in = buffer_host_view(hb, (void *)hidden, (size_t)n * dim * sizeof(float));
	s			 = hb->rmsnorm_batch(hb, &hb_in, &wh, &yb, dim, eps, n);
	if (s != OK)
		return s;
	for (int r = 0; r < n; r++)
		memcpy(st->cat_buf + (size_t)r * 2 * dim + dim, st->x_buf + (size_t)r * dim,
			   (size_t)dim * sizeof(float));

	const gguf_tensor *eh = st->head.eh_proj;
	if (hb->matmul_type_native && !hb->matmul_type_native(hb, eh->type)) {
		for (int r = 0; r < n; r++)
			host_matmul_generic(eh->data, eh->type, st->cat_buf + (size_t)r * 2 * dim,
								st->x_buf + (size_t)r * dim, dim, 2 * dim);
		return OK;
	}
	buffer w  = buffer_host_view(hb, (void *)eh->data, eh->byte_size);
	buffer cb = buffer_host_view(hb, st->cat_buf, (size_t)n * 2 * dim * sizeof(float));
	return hb->matmul_batch(hb, &w, eh->type, &cb, &yb, dim, 2 * dim, n);
}

static status_code mtp_head_run(mtp_state *st, context *c, const int32_t *next, const float *hidden,
								int n, int q0, bool want_logits, float *hidden_out) {
	if (n < 1 || n > st->rows_cap || q0 < 0 || q0 + n > c->n_ctx)
		return ERR_INVALID_ARG;
	uint64_t	t0 = time_us();
	status_code s  = mtp_prelude(st, c, next, hidden, n);
	if (s == OK) {
		memset(st->tok_buf, 0, (size_t)n * sizeof(int32_t));
		s = compute_forward_batch_ex(&st->head.m, &st->kv, &st->scratch, st->tok_buf, n, q0,
									 c->flash_attn, st->x_buf, false,
									 want_logits ? st->head_logits : NULL, hidden_out);
		if (s == OK && q0 + n > st->kv.n_pos)
			st->kv.n_pos = q0 + n;
	}
	ensure_sync(st->be);
	uint64_t elapsed = time_us() - t0;
	st->stats.head_us += elapsed;
	if (n == 1 && s == OK)
		mtp_ema(&st->t_head_us, (double)elapsed);
	return s;
}

static float mtp_pick(const float *logits, int vocab, bool need_prob, int32_t *arg) {
	int32_t best = 0;
	for (int i = 1; i < vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	*arg = best;
	if (!need_prob)
		return 1.0f;
	float sum = 0.0f;
	for (int i = 0; i < vocab; i++)
		sum += expf(logits[i] - logits[best]);
	return 1.0f / sum;
}

static int mtp_conf_bucket(float prob) {
	int b = 0;
	while (b < MTP_CONF_BUCKETS - 1 && prob >= mtp_conf_edge[b])
		b++;
	return b;
}

static double mtp_depth_rate(const mtp_state *st, int depth, int conf_bucket) {
	if (depth == 0)
		return (st->conf_ok[conf_bucket] + 2.0 * mtp_conf_prior[conf_bucket]) /
			   (st->conf_seen[conf_bucket] + 2.0);
	return (st->depth_ok[depth] + 1.0) / (st->depth_seen[depth] + 2.0);
}

static double mtp_row_cost(const mtp_state *st) {
	return st->t_row_us >= 0.0 ? st->t_row_us : 0.5 * st->t_tok_us;
}

static bool mtp_depth_pays(const mtp_state *st, int depth, int conf_bucket, double *cumulative) {
	double previous = *cumulative;
	*cumulative *= mtp_depth_rate(st, depth, conf_bucket);
	double replay  = st->t_replay_us >= 0.0 ? st->t_replay_us : st->t_tok_us;
	double restore = st->t_restore_us >= 0.0 ? st->t_restore_us : 0.1 * st->t_tok_us;
	double row	   = mtp_row_cost(st);
	double extra   = st->t_row_extra_us >= 0.0 ? st->t_row_extra_us : row * 0.65;
	double head	   = MAX(0.0, st->t_head_us);
	double cost	   = depth > 0 ? extra + head : row + head;
	if (st->hybrid)
		cost += (previous - *cumulative) * (st->ckpt_ok ? restore : replay);
	return *cumulative * st->t_tok_us >= cost;
}

static bool mtp_explore_allowed(const mtp_state *st) {
	if (st->idle_rounds < st->explore_period)
		return false;
	if (st->idle_rounds >= MTP_EXPLORE_PERIOD_MAX || st->t_head_us < 0.0)
		return true;
	return st->t_tok_us > MAX(0.0, st->t_row_us) + st->t_head_us;
}

static bool mtp_probing(const mtp_state *st) {
	return st->t_tok_us < 0.0 || st->total_rounds % MTP_PROBE_PERIOD == MTP_PROBE_PERIOD - 1;
}

static void mtp_learn_round(mtp_state *st, int k, int accepted, double verify_us, int conf_bucket) {
	st->total_rounds++;
	if (k == 0) {
		mtp_ema(&st->t_tok_us, verify_us);
		return;
	}
	st->conf_seen[conf_bucket] = st->conf_seen[conf_bucket] * MTP_DEPTH_DECAY + 1.0;
	st->conf_ok[conf_bucket] =
		st->conf_ok[conf_bucket] * MTP_DEPTH_DECAY + (accepted > 0 ? 1.0 : 0.0);
	for (int j = 0; j < MTP_MAX_DRAFT; j++) {
		st->depth_seen[j] *= MTP_DEPTH_DECAY;
		st->depth_ok[j] *= MTP_DEPTH_DECAY;
		if (j >= k || j > accepted)
			continue;
		st->depth_seen[j] += 1.0;
		if (j < accepted)
			st->depth_ok[j] += 1.0;
	}
	if (k == 1)
		mtp_ema(&st->t_row_us, MAX(0.0, verify_us - st->t_tok_us));
	else
		mtp_ema(&st->t_row_extra_us,
				MAX(0.0, (verify_us - st->t_tok_us - mtp_row_cost(st)) / (k - 1)));
}

static void mtp_set_pending(mtp_state *st, const context *c, const float *hidden, int pos) {
	memcpy(st->pending_hidden, hidden, (size_t)c->m.dim * sizeof(float));
	st->pending_pos = pos;
	st->has_pending = true;
}

static status_code mtp_flush_queue(mtp_state *st, context *c, bool want_last) {
	const int	dim	   = c->m.dim;
	int			total  = st->queue_n;
	int			off	   = 0;
	int			last_n = 0;
	status_code s	   = OK;
	st->queue_n		   = 0;
	while (off < total && s == OK) {
		int	 n		= MIN(MTP_PREFILL_CHUNK, total - off);
		bool last	= off + n == total;
		bool wanted = last && want_last;
		s			= mtp_head_run(st, c, st->queue_tok + off, st->queue_hid + (size_t)off * dim, n,
								   st->queue_pos0 + off, wanted, wanted ? st->hid_head : NULL);
		last_n		= n;
		off += n;
	}
	if (s == OK && want_last && last_n > 0)
		memmove(st->hid_head, st->hid_head + (size_t)(last_n - 1) * dim,
				(size_t)dim * sizeof(float));
	return s;
}

static void mtp_queue_push(mtp_state *st, context *c, const int32_t *next, const float *hidden,
						   int n, int q0) {
	const int dim = c->m.dim;
	if (st->queue_n + n > MTP_QUEUE_MAX && mtp_flush_queue(st, c, false) != OK)
		mtp_disable(st, "head failed");
	if (st->queue_n == 0)
		st->queue_pos0 = q0;
	memcpy(st->queue_tok + st->queue_n, next, (size_t)n * sizeof(int32_t));
	memcpy(st->queue_hid + (size_t)st->queue_n * dim, hidden, (size_t)n * dim * sizeof(float));
	st->queue_n += n;
}

int mtp_feed_tokens_batch(context *c, const int32_t *tokens, int n, bool quiet) {
	mtp_state *st = c->mtp;
	if (n <= 0)
		return 0;
	if (c->kv.n_pos + n > c->n_ctx)
		return ERR_INVALID_ARG;
	context_fed_ids_sync(c);
	if (!st->disabled && mtp_flush_queue(st, c, false) != OK)
		mtp_disable(st, "head failed");

	const int				 dim = c->m.dim;
	const int				 pos = c->kv.n_pos;
	prefill_progress_handle *pg	 = n > 1 && !quiet ? context_prefill_progress_begin(c, n) : NULL;

	bool carry		= st->has_pending && st->pending_pos == pos - 1;
	int	 carry_pos	= pos - 1;
	st->has_pending = false;
	float *carry_h	= float_buf_ensure_nocopy(&st->carry_buf, (size_t)dim, 64);
	if (carry)
		memcpy(carry_h, st->pending_hidden, (size_t)dim * sizeof(float));

	int status = OK;
	int done   = 0;
	for (int off = 0; off < n; off += MTP_PREFILL_CHUNK) {
		if (c->interrupt) {
			status = ERR_INTERRUPTED;
			break;
		}
		int	 cn	  = MIN(MTP_PREFILL_CHUNK, n - off);
		bool last = off + cn == n;
		if (pg)
			context_prefill_progress_chunk(pg, off, cn);
		status_code s = compute_forward_batch_ex(
			&c->m, &c->kv, &c->scratch, tokens + off, cn, pos + off, c->flash_attn, NULL, false,
			last ? c->scratch.logits_host : NULL, st->hid_main);
		if (s != OK) {
			status = s == ERR_INTERRUPTED ? ERR_INTERRUPTED : ERR_COMPUTE_FAIL;
			break;
		}
		done = off + cn;

		if (!st->disabled) {
			int m = 0;
			if (carry) {
				memcpy(st->hid_head, carry_h, (size_t)dim * sizeof(float));
				st->tok_buf[0] = tokens[off];
				m			   = 1;
			}
			for (int r = 0; r + 1 < cn; r++, m++) {
				memcpy(st->hid_head + (size_t)m * dim, st->hid_main + (size_t)r * dim,
					   (size_t)dim * sizeof(float));
				st->tok_buf[m] = tokens[off + r + 1];
			}
			if (m > 0) {
				int			q0 = carry ? carry_pos : pos + off;
				status_code hs = mtp_head_run(st, c, st->tok_buf, st->hid_head, m, q0, false, NULL);
				if (hs != OK)
					mtp_disable(st, "head prefill failed");
			}
		}
		memcpy(carry_h, st->hid_main + (size_t)(cn - 1) * dim, (size_t)dim * sizeof(float));
		carry	  = true;
		carry_pos = pos + off + cn - 1;
		if (c->yield && !last)
			c->yield(c->yield_ud);
	}
	if (pg)
		context_prefill_progress_end(c, pg);

	c->kv.n_pos += done;
	for (int i = 0; i < done; i++)
		context_fed_ids_append(c, tokens[i]);
	if (status == OK && carry)
		mtp_set_pending(st, c, carry_h, carry_pos);
	return status == OK ? pos + n : status;
}

static void mtp_snapshot_reserve(mtp_state *st, context *c) {
	for (int li = 0; li < c->m.n_layers; li++) {
		size_t bytes = kvcache_state_bytes(&c->kv, &c->m, li);
		if (!bytes || st->snapshot_bytes[li] == bytes)
			continue;
		st->snapshot[li]	   = xrealloc(st->snapshot[li], bytes);
		st->snapshot_bytes[li] = bytes;
	}
}

static void mtp_snapshot_save(mtp_state *st, context *c) {
	mtp_snapshot_reserve(st, c);
	for (int li = 0; li < c->m.n_layers; li++)
		if (st->snapshot_bytes[li])
			kvcache_export_state(&c->kv, &c->m, li, st->snapshot[li]);
}

static bool mtp_state_is_host(const context *c) {
	const kvcache_hybrid *h = c->kv.hybrid;
	if (!h)
		return false;
	if (!h->conv_buf)
		return true;
	for (int li = 0; li < c->m.n_layers; li++) {
		if (!kvcache_state_bytes(&c->kv, &c->m, li))
			continue;
		const backend *owner = h->conv_buf[li].owner ? h->conv_buf[li].owner : c->kv.backend;
		return owner && backend_has_cap(owner, BCAP_IS_HOST);
	}
	return false;
}

static void mtp_ckpt_reserve(mtp_state *st, context *c, int rows) {
	if (rows <= st->ckpt_cap_rows)
		return;
	for (int li = 0; li < c->m.n_layers; li++) {
		size_t bytes = kvcache_state_bytes(&c->kv, &c->m, li);
		if (bytes)
			st->ckpt[li] = xrealloc(st->ckpt[li], bytes * (size_t)rows);
	}
	st->ckpt_cap_rows = rows;
}

static void mtp_ckpt_restore(mtp_state *st, context *c, int rows_kept) {
	for (int li = 0; li < c->m.n_layers; li++) {
		size_t bytes = kvcache_state_bytes(&c->kv, &c->m, li);
		if (bytes)
			kvcache_import_state(&c->kv, &c->m, li,
								 st->ckpt[li] + (size_t)(rows_kept - 1) * (bytes / sizeof(float)));
	}
}

static void mtp_snapshot_restore(mtp_state *st, context *c) {
	for (int li = 0; li < c->m.n_layers; li++)
		if (st->snapshot_bytes[li])
			kvcache_import_state(&c->kv, &c->m, li, st->snapshot[li]);
}

static void mtp_emit(context *c, int32_t tok, int index,
					 void (*on_token)(int32_t, const char *, int, void *), void *ud,
					 uint64_t ttft_start_us, uint64_t *out_ttft_us, bool *ttft_done) {
	char piece[256];
	int	 pn = tokenizer_decode(&c->tok, &tok, 1, piece, sizeof(piece), &c->scratch.prof);
	if (pn < 0)
		pn = 0;
	piece[pn] = '\0';
	if (!on_token && !monitor_active(&c->monitor))
		return;
	if (!*ttft_done) {
		if (out_ttft_us)
			*out_ttft_us = time_us() - ttft_start_us;
		*ttft_done = true;
	}
	if (on_token)
		on_token(tok, piece, pn, ud);
	if (monitor_active(&c->monitor))
		monitor_emit_token(&c->monitor, index, tok, c->kv.n_pos, piece, pn);
}

static int32_t mtp_sample_row(context *c, float *row) {
	int32_t t = sampler_sample(&c->samp, row, c->m.vocab_size);
	sampler_observe(&c->samp, t);
	return t;
}

int mtp_decode_loop(context *c, int												max_tokens,
					void (*on_token)(int32_t, const char *, int, void *), void *ud,
					uint64_t ttft_start_us, uint64_t *out_ttft_us, bool *out_unfed_tail) {
	mtp_state *st = c->mtp;
	if (!mtp_active(c) || !st->has_pending || st->pending_pos != c->kv.n_pos - 1 || c->kv.n_pos < 1)
		return -1;

	memset(&st->stats, 0, sizeof(st->stats));
	const int  dim		 = c->m.dim;
	const int  vocab	 = c->m.vocab_size;
	const int  out_sz	 = model_output_size(&c->m);
	const bool hybrid	 = c->m.arch_info->is_hybrid_recurrent;
	bool	   ttft_done = out_ttft_us == NULL;
	int		   generated = 0;
	int32_t	   d[MTP_MAX_DRAFT];
	int32_t	   toks[MTP_MAX_DRAFT + 1];

	int32_t cur		= mtp_sample_row(c, compute_logits_host_view(&c->scratch));
	bool	have_d0 = false;
	int32_t d0		= 0;
	float	d0_prob = 0.0f;
	if (mtp_flush_queue(st, c, false) != OK)
		mtp_disable(st, "head failed");
	{
		int n0 = c->kv.n_pos;
		if (mtp_head_run(st, c, &cur, st->pending_hidden, 1, n0 - 1, true, st->hid_head) == OK) {
			d0		= 0;
			d0_prob = mtp_pick(st->head_logits, model_output_size(&st->head.m), true, &d0);
			have_d0 = true;
		} else {
			mtp_disable(st, "head failed");
		}
	}

	st->ckpt_ok = hybrid && mtp_state_is_host(c);

	while (!c->interrupt) {
		if (tokenizer_is_eog(&c->tok, cur))
			break;
		if (max_tokens >= 0 && generated >= max_tokens)
			break;
		int n = c->kv.n_pos;
		if (n >= c->n_ctx) {
			c->context_limit_hit = true;
			break;
		}
		mtp_emit(c, cur, generated, on_token, ud, ttft_start_us, out_ttft_us, &ttft_done);
		generated++;

		int remaining = max_tokens < 0 ? MTP_MAX_DRAFT : max_tokens - generated;
		int k		  = MIN(MIN(st->n_draft, remaining), c->n_ctx - n - 1);
		if (k < 0 || mtp_probing(st))
			k = 0;
		if (st->disabled || !have_d0 || d0_prob < st->min_prob || d0 < 0 || d0 >= vocab)
			k = 0;

		const int conf_bucket = mtp_conf_bucket(d0_prob);
		int		  nd		  = 0;
		double	  cumulative  = 1.0;
		while (nd < k && mtp_depth_pays(st, nd, conf_bucket, &cumulative)) {
			if (nd == 0) {
				d[nd++] = d0;
				continue;
			}
			int32_t in	 = d[nd - 1];
			int32_t pick = 0;
			if (mtp_head_run(st, c, &in, st->hid_head, 1, n + nd - 1, true, st->hid_head) != OK) {
				mtp_disable(st, "head failed");
				break;
			}
			float p = mtp_pick(st->head_logits, model_output_size(&st->head.m), st->min_prob > 0.0f,
							   &pick);
			if (p < st->min_prob || pick < 0 || pick >= vocab)
				break;
			d[nd++] = pick;
		}
		bool can_draft = k > 0 && !st->disabled;
		if (nd > 0) {
			st->explore_period = MTP_EXPLORE_PERIOD;
		} else if (can_draft && st->t_tok_us >= 0.0 && mtp_explore_allowed(st)) {
			d[nd++]			   = d0;
			st->explore_period = MIN(st->explore_period * 2, MTP_EXPLORE_PERIOD_MAX);
		}
		st->idle_rounds = nd == 0 ? st->idle_rounds + 1 : 0;
		k				= nd;

		toks[0] = cur;
		for (int i = 0; i < k; i++)
			toks[i + 1] = d[i];
		uint64_t   t0	= time_us();
		const bool ckpt = st->ckpt_ok && k > 0;
		if (ckpt) {
			mtp_ckpt_reserve(st, c, k);
			c->scratch.hybrid.ckpt		= st->ckpt;
			c->scratch.hybrid.ckpt_rows = k;
		} else if (hybrid && k > 0) {
			mtp_snapshot_save(st, c);
		}

		status_code vs =
			compute_forward_batch_ex(&c->m, &c->kv, &c->scratch, toks, k + 1, n, c->flash_attn,
									 NULL, true, st->verify_logits, st->hid_main);
		c->scratch.hybrid.ckpt_rows = 0;
		uint64_t verify_us			= time_us() - t0;
		st->stats.verify_us += verify_us;
		if (vs != OK) {
			if (vs == ERR_INTERRUPTED) {
				if (hybrid)
					c->session_poisoned = true;
			} else {
				ERROR("mtp: verify failed (%s) at pos %d", status_str(vs), n);
				c->session_poisoned = true;
			}
			*out_unfed_tail = true;
			break;
		}

		int		a	 = 0;
		int32_t next = mtp_sample_row(c, st->verify_logits);
		while (a < k && next == d[a]) {
			if (tokenizer_is_eog(&c->tok, next) || (max_tokens >= 0 && generated >= max_tokens))
				break;
			mtp_emit(c, next, generated, on_token, ud, ttft_start_us, out_ttft_us, &ttft_done);
			generated++;
			a++;
			next = mtp_sample_row(c, st->verify_logits + (size_t)a * out_sz);
		}
		int keep = a + 1;
		mtp_learn_round(st, k, a, (double)verify_us, conf_bucket);
		if (k > 0) {
			st->stats.rounds++;
			st->stats.drafted += (uint64_t)k;
			st->stats.accepted += (uint64_t)a;
			st->stats.accepted_hist[MIN(a, MTP_MAX_DRAFT)]++;
			st->stats.depth_sum += (uint64_t)k;
		}

		if (keep < k + 1 && hybrid) {
			uint64_t tr = time_us();
			if (ckpt)
				mtp_ckpt_restore(st, c, keep);
			else
				mtp_snapshot_restore(st, c);
			if (!ckpt) {
				status_code rs = compute_forward_batch_ex(&c->m, &c->kv, &c->scratch, toks, keep, n,
														  c->flash_attn, NULL, false, NULL, NULL);
				if (rs != OK) {
					ERROR("mtp: state replay failed (%s)", status_str(rs));
					c->session_poisoned = true;
					*out_unfed_tail		= true;
					break;
				}
			}
			uint64_t replay_us = time_us() - tr;
			st->stats.replay_us += replay_us;
			mtp_ema(ckpt ? &st->t_restore_us : &st->t_replay_us, (double)replay_us);
		}
		c->kv.n_pos = n + keep;
		for (int i = 0; i < keep; i++)
			context_fed_ids_append(c, toks[i]);

		mtp_set_pending(st, c, st->hid_main + (size_t)(keep - 1) * dim, n + keep - 1);
		cur		= next;
		have_d0 = false;
		if (!st->disabled) {
			int32_t nx[MTP_MAX_DRAFT + 1];
			for (int i = 0; i < keep - 1; i++)
				nx[i] = toks[i + 1];
			nx[keep - 1] = cur;
			mtp_queue_push(st, c, nx, st->hid_main, keep, n);
			bool defer = k == 0 && !mtp_explore_allowed(st);
			if (!defer && !st->disabled) {
				if (mtp_flush_queue(st, c, true) == OK) {
					d0		= 0;
					d0_prob = mtp_pick(st->head_logits, model_output_size(&st->head.m), true, &d0);
					have_d0 = true;
				} else {
					mtp_disable(st, "head failed");
				}
			}
		}
		if (c->yield)
			c->yield(c->yield_ud);
	}

	return generated;
}

void mtp_stats_clear(context *c) {
	if (c && c->mtp)
		memset(&c->mtp->stats, 0, sizeof(c->mtp->stats));
}

const mtp_stats *mtp_get_stats(const context *c) {
	return c && c->mtp ? &c->mtp->stats : NULL;
}

void mtp_print_stats(const context *c) {
	const mtp_state *st = c ? c->mtp : NULL;
	if (!st || st->stats.rounds == 0 || log_get_level() > LOG_DEBUG)
		return;
	const mtp_stats *s	  = &st->stats;
	double			 rate = 100.0 * (double)s->accepted / (double)s->drafted;
	double			 tpr  = 1.0 + (double)s->accepted / (double)s->rounds;
	fprintf(
		stderr,
		"[ MTP: drafted %llu | accepted %llu (%.1f%%) | rounds %llu | %.2f tok/round | avg depth "
		"%.2f | head %.1f ms | verify %.1f ms | replay %.1f ms ]\n",
		(unsigned long long)s->drafted, (unsigned long long)s->accepted, rate,
		(unsigned long long)s->rounds, tpr, (double)s->depth_sum / (double)s->rounds,
		(double)s->head_us / 1000.0, (double)s->verify_us / 1000.0, (double)s->replay_us / 1000.0);
	fprintf(
		stderr,
		"[ MTP cost: plain token %.1f ms | extra verify row %.1f ms | head step %.1f ms | plain "
		"rounds %llu ]\n",
		st->t_tok_us / 1000.0, st->t_row_us / 1000.0, st->t_head_us / 1000.0,
		(unsigned long long)(st->total_rounds - s->rounds));
	fprintf(stderr, "[ MTP accepted per round:");
	for (int i = 0; i <= st->n_draft; i++)
		fprintf(stderr, " %d=%llu", i, (unsigned long long)s->accepted_hist[i]);
	fprintf(stderr, " ]\n");
}
