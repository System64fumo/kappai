#include "loader/loader.h"
#include "test_core.h"
#include "test_synth_gguf.h"

#include "loader/gguf.h"
#include "recipe/internal.h"

#include <sys/stat.h>

#define CROSS_DEFAULT_PREFILL 24
#define CROSS_DEFAULT_DECODE 8
#define CROSS_MAX_ARCH_FILTERS 16

static int cross_verbose;
#define CROSS_MAX_QUANT_FILTERS 32
#define CROSS_MAX_QUANTS 32

typedef struct {
	const char *name;
	void (*build)(const char *path, const tsg_arch_spec *spec);
	model_arch arch;
	int		   n_layers;
} cross_arch;

typedef struct {
	const char *name;
	uint32_t	type;
	int			wide_dims;
} cross_quant;

static void cross_build_llama(const char *path, const tsg_arch_spec *s) {
	tsg_llama_spec spec = {.dim			 = s->dim,
						   .n_heads		 = s->n_heads,
						   .n_kv_heads	 = s->n_kv_heads,
						   .head_dim	 = s->head_dim,
						   .n_layers	 = s->n_layers,
						   .intermediate = s->intermediate,
						   .ctx			 = s->ctx,
						   .seed		 = s->seed};
	tsg_build_chat_llama(path, &spec);
}

static void cross_build_lfm2(const char *path, const tsg_arch_spec *s) {
	static const uint8_t conv_pattern[6] = {1, 1, 0, 1, 0, 1};
	tsg_lfm2_spec		 spec			 = {.dim		  = s->dim,
											.n_heads	  = s->n_heads,
											.n_kv_heads	  = s->n_kv_heads,
											.head_dim	  = s->head_dim,
											.n_layers	  = s->n_layers,
											.intermediate = s->intermediate,
											.conv_kernel  = 4,
											.ctx		  = s->ctx,
											.vocab		  = s->vocab,
											.seed		  = s->seed,
											.is_conv	  = conv_pattern};
	tsg_build_lfm2(path, &spec);
}

static void cross_build_lfm2moe(const char *path, const tsg_arch_spec *s) {
	static const uint8_t conv_pattern[6] = {1, 1, 0, 1, 0, 1};
	tsg_lfm2_spec		 spec			 = {.dim			= s->dim,
											.n_heads		= s->n_heads,
											.n_kv_heads		= s->n_kv_heads,
											.head_dim		= s->head_dim,
											.n_layers		= s->n_layers,
											.intermediate	= s->intermediate,
											.conv_kernel	= 4,
											.ctx			= s->ctx,
											.vocab			= s->vocab,
											.n_experts		= 4,
											.n_experts_used = 2,
											.moe_inter		= s->intermediate / 2,
											.dense_layers	= 2,
											.seed			= s->seed,
											.is_conv		= conv_pattern};
	tsg_build_lfm2(path, &spec);
}

static void cross_build_glm_dsa(const char *path, const tsg_arch_spec *s) {
	tsg_dsa_spec spec = {.dim			 = s->dim,
						 .n_heads		 = s->n_heads,
						 .head_dim		 = s->head_dim,
						 .n_layers		 = s->n_layers,
						 .dense_layers	 = s->n_layers > 1 ? s->n_layers / 2 : 1,
						 .intermediate	 = s->dim,
						 .moe_inter		 = s->dim / 2,
						 .n_experts		 = 6,
						 .n_experts_used = 4,
						 .q_lora		 = s->dim / 2,
						 .kv_lora		 = s->dim / 4,
						 .qk_rope		 = s->head_dim / 2,
						 .qk_nope		 = s->head_dim / 2,
						 .qk_head		 = s->head_dim,
						 .v_head		 = s->head_dim,
						 .ctx			 = s->ctx,
						 .vocab			 = s->vocab,
						 .seed			 = s->seed};
	tsg_build_glm_dsa(path, &spec);
}

static const cross_arch CROSS_ARCHS[] = {
	{"llama", cross_build_llama, ARCH_LLAMA, 2},
	{"lfm2", cross_build_lfm2, ARCH_LFM2, 6},
	{"lfm2moe", cross_build_lfm2moe, ARCH_LFM2MOE, 6},
	{"glm-dsa", cross_build_glm_dsa, ARCH_GLM_DSA, 4},
	{"gemma4", tsg_build_gemma4, ARCH_GEMMA4, 6},
	{"gemma4-moe", tsg_build_gemma4_moe, ARCH_GEMMA4_MOE, 6},
	{"qwen35", tsg_build_qwen35, ARCH_QWEN35, 4},
	{"lfm3", tsg_build_lfm3, ARCH_LFM3, 6},
	{"glm5-next", tsg_build_glm5_next, ARCH_GLM5_NEXT, 4},
	{"qwen3vl", tsg_build_qwen3vl, ARCH_QWEN3VL, 3},
};

static int cross_fixture_fresh(const char *path) {
	struct stat fixture;
	struct stat exe;
	if (stat(path, &fixture) != 0 || fixture.st_size <= 0)
		return 0;
	if (stat("/proc/self/exe", &exe) != 0)
		return 0;
	return fixture.st_mtime > exe.st_mtime;
}

static const char *cross_fixture(const cross_arch *e, const cross_quant *q, char *buf, size_t sz) {
	tsg_arch_spec spec = {.dim			= q->wide_dims ? 256 : 64,
						  .n_heads		= 4,
						  .n_kv_heads	= 2,
						  .head_dim		= q->wide_dims ? 64 : 16,
						  .n_layers		= e->n_layers,
						  .intermediate = q->wide_dims ? 512 : 96,
						  .ctx			= 256,
						  .vocab		= 96,
						  .seed			= 0xA2C4ULL + (uint64_t)e->arch};
	snprintf(buf, sz, "%s/archs_%s_%s.gguf", synth_fixture_dir, e->name, q->name);
	if (cross_fixture_fresh(buf))
		return buf;
	tsg_set_quant(q->type);
	e->build(buf, &spec);
	return buf;
}

typedef struct {
	double max_abs;
	size_t at;
	double ref_at;
	double got_at;
	double sum_d2;
	double sum_r2;
	double max_ref;
	size_t nonfinite;
	size_t nonfinite_ref;
	size_t nonfinite_got;
	size_t bit_diff;
} div_stats;

static void div_measure(const float *ref, const float *got, size_t n, div_stats *o) {
	memset(o, 0, sizeof(*o));
	for (size_t i = 0; i < n; i++) {
		uint32_t rb, gb;
		memcpy(&rb, &ref[i], sizeof(rb));
		memcpy(&gb, &got[i], sizeof(gb));
		if (rb != gb)
			o->bit_diff++;
		if (!isfinite(ref[i]) || !isfinite(got[i])) {
			o->nonfinite++;
			if (!isfinite(ref[i]))
				o->nonfinite_ref++;
			if (!isfinite(got[i]))
				o->nonfinite_got++;
			continue;
		}
		double d = fabs((double)ref[i] - (double)got[i]);
		o->sum_d2 += d * d;
		o->sum_r2 += (double)ref[i] * (double)ref[i];
		if (fabs((double)ref[i]) > o->max_ref)
			o->max_ref = fabs((double)ref[i]);
		if (d > o->max_abs) {
			o->max_abs = d;
			o->at	   = i;
			o->ref_at  = ref[i];
			o->got_at  = got[i];
		}
	}
}

static double div_rel_rms(const div_stats *s) {
	return s->sum_r2 > 0.0 ? sqrt(s->sum_d2 / s->sum_r2) : (s->sum_d2 > 0.0 ? INFINITY : 0.0);
}

static double div_rel_peak(const div_stats *s) {
	return s->max_ref > 0.0 ? s->max_abs / s->max_ref : (s->max_abs > 0.0 ? INFINITY : 0.0);
}

static double top1_margin(const float *logits, int n, int *top) {
	int	  best	 = 0;
	float second = -INFINITY;
	for (int i = 1; i < n; i++) {
		if (logits[i] > logits[best]) {
			second = logits[best];
			best   = i;
		} else if (logits[i] > second) {
			second = logits[i];
		}
	}
	*top = best;
	return (double)logits[best] - (double)second;
}

typedef struct {
	model			*m;
	compute_scratch *s;
	float		   **hid;
	int				 hid_width;
	int				 total_tokens;
	int				 chunk_offset;
	int				 chunk_tokens;
} capture_ctx;

static status_code capture_after(void *ud, int layer) {
	capture_ctx *c	= ud;
	backend		*be = c->m->backend;
	if (!be || !be->buffer_read_f32 || !c->s->bs || layer < 0 || layer >= c->m->n_layers)
		return OK;
	if (be->synchronize)
		be->synchronize(be);
	size_t dim	 = (size_t)c->hid_width;
	size_t n	 = (size_t)c->chunk_tokens * dim;
	float *chunk = xmalloc(n * sizeof(float));
	uint8_t slot = c->m->arch_info->has_hyper_connections ? RECIPE_SLOT_HC : RECIPE_SLOT_X;
	if (be->buffer_read_f32(be, &c->s->bs->pair[slot].b, chunk, (int)n) != OK) {
		xfree(chunk);
		return OK;
	}
	if (!c->hid[layer])
		c->hid[layer] = xcalloc((size_t)c->total_tokens * dim, sizeof(float));
	memcpy(c->hid[layer] + ((size_t)c->chunk_offset * dim), chunk, n * sizeof(float));
	xfree(chunk);
	return OK;
}

typedef struct {
	model			m;
	kvcache			kv;
	compute_scratch s;
	backend		   *be;
	float		  **hid;
	int				n_layers;
	int				hid_width;
	int				loaded;
} cross_side;

typedef struct {
	int		li;
	int		op_index;
	op_kind kind;
	uint8_t slot;
	int		n;
	float  *data;
	int		in_n;
	float  *in_data;
} cross_trace_rec;

typedef struct {
	cross_trace_rec *rec;
	int				 n;
	int				 cap;
} cross_trace;

static size_t cross_trace_op_elems(const exec_ctx *ctx) {
	size_t rows = (size_t)ctx->rows.n_rows;
	switch (ctx->op->kind) {
	case OP_MATMUL:
	case OP_MATMUL_GATE:
	case OP_MATMUL_RESIDUAL:
		return rows * (size_t)ctx->op->u.matmul.n;
	case OP_RMSNORM:
	case OP_RMSNORM_NOWEIGHT:
	case OP_RMSNORM_ADD:
	case OP_RMSNORM_MATMUL:
		return rows * (size_t)ctx->m->dim;
	case OP_RMSNORM_PER_HEAD:
		return rows * (size_t)ctx->op->u.attention.n_heads * (size_t)ctx->op->u.attention.head_dim;
	case OP_ATTENTION:
	case OP_ATTENTION_FULL:
		return rows * (size_t)ctx->op->u.attention.n_heads * (size_t)ctx->op->u.attention.head_dim;
	case OP_SHORTCONV:
		return rows * (size_t)ctx->m->dim;
	default:
		return 0;
	}
}

static void cross_trace_add(cross_trace *t, const exec_ctx *ctx, int op_index, size_t out_elems) {
	if (ctx->li < 0 || ctx->op->out == RECIPE_SLOT_NONE)
		return;
	buffer *b = batch_slot(ctx->bs, ctx->op->out);
	if (!b || !b->size)
		return;
	backend *be = b->owner ? b->owner : ctx->layer_be;
	if (!be || !be->buffer_read_f32)
		return;
	if (be->synchronize)
		be->synchronize(be);
	int	   n		= (int)(b->size / sizeof(float));
	size_t expected = cross_trace_op_elems(ctx);
	if (expected > 0 && expected < (size_t)n)
		n = (int)expected;
	else if (ctx->m->n_ctx > 0 && ctx->rows.n_rows < ctx->m->n_ctx && n % ctx->m->n_ctx == 0) {
		int cap = n / ctx->m->n_ctx * ctx->rows.n_rows;
		if (n > cap)
			n = cap;
	}
	if (out_elems > 0 && out_elems < (size_t)n)
		n = (int)out_elems;
	if (n <= 0)
		return;
	float *data = xmalloc((size_t)n * sizeof(float));
	if (be->buffer_read_f32(be, b, data, n) != OK) {
		xfree(data);
		return;
	}
	int	   in_n	   = 0;
	float *in_data = NULL;
	if (ctx->op->in[0] != RECIPE_SLOT_NONE) {
		buffer *ib = batch_slot(ctx->bs, ctx->op->in[0]);
		if (ib && ib->size) {
			in_n = (int)(ib->size / sizeof(float));
			if (ctx->m->n_ctx > 0 && ctx->rows.n_rows < ctx->m->n_ctx &&
				in_n % ctx->m->n_ctx == 0) {
				int cap = in_n / ctx->m->n_ctx * ctx->rows.n_rows;
				if (in_n > cap)
					in_n = cap;
			}
			in_data		 = xmalloc((size_t)in_n * sizeof(float));
			backend *ibe = ib->owner ? ib->owner : ctx->layer_be;
			if (ibe && ibe->buffer_read_f32) {
				if (ibe->synchronize)
					ibe->synchronize(ibe);
				if (ibe->buffer_read_f32(ibe, ib, in_data, in_n) != OK) {
					xfree(in_data);
					in_data = NULL;
					in_n	= 0;
				}
			}
		}
	}
	arr_reserve((void **)&t->rec, t->n, &t->cap, sizeof(*t->rec));
	cross_trace_rec *r = &t->rec[t->n++];
	r->li			   = ctx->li;
	r->op_index		   = op_index;
	r->kind			   = ctx->op->kind;
	r->slot			   = ctx->op->out;
	r->n			   = n;
	r->data			   = data;
	r->in_n			   = in_n;
	r->in_data		   = in_data;
}

static status_code cross_trace_after(void *ud, const exec_ctx *ctx, int op_index,
									 size_t out_elems) {
	cross_trace_add((cross_trace *)ud, ctx, op_index, out_elems);
	return OK;
}

static void cross_trace_free(cross_trace *t) {
	for (int i = 0; i < t->n; i++) {
		xfree(t->rec[i].data);
		xfree(t->rec[i].in_data);
	}
	xfree(t->rec);
	memset(t, 0, sizeof(*t));
}

static void cross_trace_compare(const cross_trace *r, const cross_trace *t, int step) {
	enum { MAX_TRACE_LAYERS = 512, MAX_WRITES = 16 };
	int t_map[MAX_TRACE_LAYERS][RECIPE_SLOT_MAX][MAX_WRITES];
	for (int l = 0; l < MAX_TRACE_LAYERS; l++)
		for (int q = 0; q < RECIPE_SLOT_MAX; q++)
			for (int w = 0; w < MAX_WRITES; w++)
				t_map[l][q][w] = -1;
	int t_ord[MAX_TRACE_LAYERS][RECIPE_SLOT_MAX] = {0};
	for (int i = 0; i < t->n; i++) {
		const cross_trace_rec *e = &t->rec[i];
		if (e->li < 0 || e->li >= MAX_TRACE_LAYERS || e->slot >= RECIPE_SLOT_MAX)
			continue;
		int ord = t_ord[e->li][e->slot]++;
		if (ord < MAX_WRITES)
			t_map[e->li][e->slot][ord] = i;
	}
	int ord_r[MAX_TRACE_LAYERS][RECIPE_SLOT_MAX] = {0};
	for (int i = 0; i < r->n; i++) {
		const cross_trace_rec *a = &r->rec[i];
		if (a->li < 0 || a->li >= MAX_TRACE_LAYERS || a->slot >= RECIPE_SLOT_MAX)
			continue;
		int ord = ord_r[a->li][a->slot]++;
		if (ord >= MAX_WRITES)
			continue;
		int it = t_map[a->li][a->slot][ord];
		if (it < 0)
			continue;
		const cross_trace_rec *b = &t->rec[it];
		if (a->n != b->n)
			continue;
		double max = 0, se = 0, ss = 0;
		for (int j = 0; j < a->n; j++) {
			double d = fabs((double)a->data[j] - b->data[j]);
			max		 = d > max ? d : max;
			se += d * d;
			ss += (double)a->data[j] * a->data[j];
		}
		double rms = sqrt(se / a->n);
		double rr  = rms / (sqrt(ss / a->n) + 1e-12);
		if (getenv("DEBUG_T") && a->li == 0 && step >= 0 && a->slot < 8)
			fprintf(stderr, "DBG step=%d kind=%s slot=%d ord=%d n=%d max=%.3e ref0=%.5g got0=%.5g ref1=%.5g got1=%.5g\n", step, recipe_op_name(a->kind), a->slot, ord, a->n, max, a->data[0], b->data[0], a->data[1], b->data[1]);
		if (max > 1e-6 && rr > 1e-5) {
			double in_max = 0, in_se = 0, in_ss = 0;
			if (a->in_n == b->in_n && a->in_data && b->in_data) {
				for (int j = 0; j < a->in_n; j++) {
					double d = fabs((double)a->in_data[j] - b->in_data[j]);
					in_max	 = d > in_max ? d : in_max;
					in_se += d * d;
					in_ss += (double)a->in_data[j] * a->in_data[j];
				}
			}
			double in_rr =
				in_se > 0 ? sqrt(in_se / a->in_n) / (sqrt(in_ss / a->in_n) + 1e-12) : 0.0;
			printf("  trace %s: first divergence li=%d slot=%d write=%d max|d|=%.3e "
				   "rel_rms=%.3e in_max|d|=%.3e in_rel=%.3e (ref %s, tgt %s)\n",
				   step < 0 ? "prefill" : "decode", a->li, a->slot, ord, max, rr, in_max, in_rr,
				   recipe_op_name(a->kind), recipe_op_name(b->kind));
			return;
		}
	}
}

static void cross_side_free(cross_side *c) {
	if (c->be && c->be->synchronize)
		c->be->synchronize(c->be);
	if (c->hid) {
		for (int i = 0; i < c->n_layers; i++)
			xfree(c->hid[i]);
		xfree(c->hid);
	}
	if (c->loaded) {
		compute_scratch_free(&c->s);
		kvcache_free(&c->kv);
		model_free(&c->m);
	}
	memset(c, 0, sizeof(*c));
}

static status_code cross_side_init(cross_side *c, const char *path, backend *be, int n_ctx) {
	memset(c, 0, sizeof(*c));
	c->be = be;
	if (model_load_backend_ex_repack(&c->m, path, be, 1, NULL) != OK)
		return ERR_FORMAT;
	c->loaded  = 1;
	c->m.n_ctx = n_ctx;
	if (c->m.recipe)
		recipe_free(c->m.recipe);
	c->m.recipe = recipe_build(&c->m);
	compute_scratch_init(&c->s);
	if (kvcache_init(&c->kv, &c->m, n_ctx, KV_QUANT_F16) != OK)
		return ERR_OUT_OF_MEMORY;
	c->n_layers  = c->m.n_layers;
	c->hid_width = c->m.dim *
				   (c->m.arch_info->has_hyper_connections ? c->m.kda.hc_count : 1);
	c->hid = xcalloc((size_t)c->n_layers, sizeof(float *));
	return compute_scratch_ensure(&c->s, &c->m, n_ctx);
}

static int cross_chunk_limit(const model *m, int n_ctx) {
	if (m->sliding_window <= 0)
		return n_ctx;
	int limit = n_ctx;
	for (int li = 0; li < m->n_layers; li++) {
		int cap = model_kv_layer_pos_cap(m, n_ctx, li);
		if (cap < n_ctx && cap - m->sliding_window < limit)
			limit = cap - m->sliding_window;
	}
	return limit < 1 ? 1 : limit;
}

static status_code cross_prefill(cross_side *c, const int32_t *toks, int n, int chunk, int flash,
								 float *logits, cross_trace *trace) {
	status_code st = OK;
	capture_ctx cc = {.m = &c->m, .s = &c->s, .hid = c->hid, .hid_width = c->hid_width, .total_tokens = n};
	for (int off = 0; off < n && st == OK; off += chunk) {
		int rows = n - off < chunk ? n - off : chunk;
		compute_scratch_reserve_rows(&c->m, &c->s, rows);
		backend_bind_phase(TPOOL_PHASE_PREFILL);
		cc.chunk_offset				  = off;
		cc.chunk_tokens				  = rows;
		recipe_layer_gate gate		  = {.after = capture_after, .ud = &cc};
		int				  trace_chunk = trace && off + rows == n;
		recipe_op_gate	  ogate		  = {.after = cross_trace_after, .ud = trace};
		st = trace_chunk
				 ? compute_prefill_range_traced_recipe(&c->m, &c->kv, &c->s, toks + off, rows, off,
													   flash, &gate, &ogate, logits)
				 : compute_prefill_range(&c->m, &c->kv, &c->s, toks + off, rows, off, flash, &gate,
										 logits);
		if (st == ERR_UNSUPPORTED)
			st = compute_forward_batch(&c->m, &c->kv, &c->s, toks + off, rows, off, flash, logits);
		if (c->be->synchronize)
			c->be->synchronize(c->be);
	}
	return st;
}

static status_code cross_decode_traced(cross_side *c, int32_t token, int pos, int flash,
									   float *logits, cross_trace *trace) {
	recipe_op_gate gate = {.after = cross_trace_after, .ud = trace};
	status_code	   st =
		compute_forward_traced_recipe(&c->m, &c->kv, &c->s, token, pos, flash, &gate, logits);
	if (c->be->synchronize)
		c->be->synchronize(c->be);
	return st;
}

static status_code cross_decode(cross_side *c, int32_t token, int pos, int flash, float *logits) {
	status_code st = compute_forward(&c->m, &c->kv, &c->s, token, pos, flash, logits);
	if (c->be->synchronize)
		c->be->synchronize(c->be);
	return st;
}

typedef struct {
	int	   n_steps;
	int	   argmax_match;
	double worst_rel_peak;
	int	   worst_step;
	int	   nonfinite;
	int	   not_exact;
	int	   first_layer_diff;
} cross_summary;

typedef struct {
	const char *arch;
	const char *quant;
	char		target[BACKEND_DEVICE_NAME_MAX];
	verdict		v;
	char		detail[256];
	int			n_steps;
	int			argmax_match;
	double		worst_rel_peak;
	int			worst_step;
	int			first_layer_diff;
	int			nonfinite;
} cross_row;

static void cross_row_fail(cross_row *row, const char *label, const char *detail) {
	row->v = V_FAIL;
	snprintf(row->detail, sizeof(row->detail), "%s", detail);
	record_result(OPFAM_ARCH_PIPELINE, label, V_FAIL, detail);
}

static void cross_report_layers(const cross_side *r, const cross_side *t, int n_tokens, int dim,
								cross_summary *sum) {
	sum->first_layer_diff = -1;
	int have			  = 0;
	for (int l = 0; l < r->n_layers; l++)
		if (r->hid[l] && t->hid[l])
			have = 1;
	if (!have) {
		if (cross_verbose)
			printf("  per-layer residual: not captured (backend has no readback or plan is split)\n");
		return;
	}
	if (cross_verbose) {
		printf("  per-layer residual comparison after each layer (%d tokens x %d dims):\n",
			   n_tokens, dim);
		printf("    %-6s %-12s %-12s %-12s %-10s %s\n", "layer", "max|d|", "rel_rms",
			   "rel_peak", "bit_diffs", "worst (token,dim)  ref -> got");
	}
	for (int l = 0; l < r->n_layers; l++) {
		if (!r->hid[l] || !t->hid[l])
			continue;
		div_stats st;
		div_measure(r->hid[l], t->hid[l], (size_t)n_tokens * (size_t)dim, &st);
		double rel	 = div_rel_rms(&st);
		int	   diff = st.bit_diff > 0 || st.nonfinite_ref > 0 || st.nonfinite_got > 0;
		if (diff && sum->first_layer_diff < 0)
			sum->first_layer_diff = l;
		if (cross_verbose)
			printf("    %-6d %-12.3e %-12.3e %-12.3e %-10zu (%zu,%zu)  %.6g -> %.6g%s\n", l,
				   st.max_abs, rel, div_rel_peak(&st), st.bit_diff, st.at / (size_t)dim,
				   st.at % (size_t)dim, st.ref_at, st.got_at,
				   st.nonfinite ? "  NON-FINITE" : (diff ? "  DIFF" : ""));
	}
	if (cross_verbose) {
		if (sum->first_layer_diff >= 0)
			printf("  first layer not bit-identical: %d\n", sum->first_layer_diff);
		else
			printf("  all layers bit-identical\n");
	}
}

static void cross_report_step(const char *label, const float *lr, const float *lt, int vocab,
							  cross_summary *sum, int step) {
	div_stats st;
	div_measure(lr, lt, (size_t)vocab, &st);
	int	   top_r	= 0;
	int	   top_t	= 0;
	double margin_r = top1_margin(lr, vocab, &top_r);
	top1_margin(lt, vocab, &top_t);
	double	rel_peak = div_rel_peak(&st);
	int		same	 = top_r == top_t;
	int		exact	 = st.bit_diff == 0 && st.nonfinite_ref == 0 && st.nonfinite_got == 0;

	sum->n_steps++;
	sum->argmax_match += same;
	sum->nonfinite += st.nonfinite_got > 0;
	sum->not_exact += !exact;
	if (rel_peak > sum->worst_rel_peak) {
		sum->worst_rel_peak = rel_peak;
		sum->worst_step		= step;
	}
	if (cross_verbose)
		printf("    %-9s max|d|=%-10.3e rel_peak=%-10.3e rel_rms=%-10.3e worst_idx=%-6zu "
			   "bit_diffs=%-6zu top1 %d/%d margin=%.3e %s%s%s%s\n",
			   label, st.max_abs, rel_peak, div_rel_rms(&st), st.at, st.bit_diff, top_r, top_t,
			   margin_r, exact ? "bit-identical" : "DIFF",
			   same ? "" : " MISMATCH", st.nonfinite ? " NON-FINITE" : "",
			   st.nonfinite_ref ? " REF-NON-FINITE" : "");
}

static void cross_quant_summary(const char *path, const cross_quant *q, char *out, size_t sz) {
	gguf_ctx ctx;
	memset(&ctx, 0, sizeof(ctx));
	snprintf(out, sz, "unknown");
	if (loader_load_metadata(&ctx, path) != OK)
		return;
	size_t weights	 = 0;
	size_t quantized = 0;
	for (size_t i = 0; i < ctx.n_tensors; i++) {
		if (ctx.tensors[i].n_dims < 2)
			continue;
		weights++;
		quantized += ctx.tensors[i].type != GGML_TYPE_F32;
	}
	snprintf(out, sz, "%zu of %zu matrices stored as %s", quantized, weights, q->name);
	gguf_free(&ctx);
}

static uint32_t cross_rng_state;

static uint32_t cross_rng(void) {
	cross_rng_state = cross_rng_state * 1664525u + 1013904223u;
	return cross_rng_state >> 8;
}

static void cross_run_arch(const cross_arch *e, backend *ref, const char *ref_spec, backend *tgt,
						   const char *tgt_spec, const cross_quant *q, int n_prefill, int n_decode,
						   int flash, int trace, cross_row *row) {
	memset(row, 0, sizeof(*row));
	row->arch			  = e->name;
	row->quant			  = q->name;
	row->v				  = V_FAIL;
	row->worst_step		  = -1;
	row->first_layer_diff = -1;
	snprintf(row->target, sizeof(row->target), "%s", tgt_spec);

	char label[160];
	snprintf(label, sizeof(label), "archs.%s[%s] %s vs %s", e->name, q->name, tgt_spec, ref_spec);

	char		built_path[512];
	const char *path = cross_fixture(e, q, built_path, sizeof(built_path));

	if (cross_verbose) {
		printf("\n=== %s[%s]: %s vs %s ===\n", e->name, q->name, tgt_spec, ref_spec);
		char quant_info[96];
		cross_quant_summary(path, q, quant_info, sizeof(quant_info));
		printf("  weights: %s\n", quant_info);
	}

	int		   n_ctx = n_prefill + n_decode + 16;
	cross_side r;
	cross_side t;
	if (cross_side_init(&r, path, ref, n_ctx) != OK) {
		cross_row_fail(row, label, "failed to load fabricated GGUF on ref");
		cross_side_free(&r);
		return;
	}
	if (cross_side_init(&t, path, tgt, n_ctx) != OK) {
		cross_row_fail(row, label, "failed to load fabricated GGUF on target");
		cross_side_free(&r);
		cross_side_free(&t);
		return;
	}
	if (r.m.arch != e->arch) {
		cross_row_fail(row, label, "fixture loaded as a different arch");
		cross_side_free(&r);
		cross_side_free(&t);
		return;
	}

	int vocab		= r.m.vocab_size;
	int dim			= r.m.dim;
	cross_rng_state = 0x9E3779B9u;
	int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = 1 + (int32_t)(cross_rng() % (uint32_t)(vocab - 1));

	float *lr = xmalloc((size_t)vocab * sizeof(float));
	float *lt = xmalloc((size_t)vocab * sizeof(float));

	cross_summary sum	  = {.first_layer_diff = -1};
	int			  chunk	  = cross_chunk_limit(&r.m, n_ctx);
	int			  chunk_t = cross_chunk_limit(&t.m, n_ctx);
	if (chunk_t < chunk)
		chunk = chunk_t;
	cross_trace pre_r = {0}, pre_t = {0};
	status_code sr = cross_prefill(&r, prompt, n_prefill, chunk, flash, lr, trace ? &pre_r : NULL);
	status_code st = cross_prefill(&t, prompt, n_prefill, chunk, flash, lt, trace ? &pre_t : NULL);
	if (trace && sr == OK && st == OK)
		cross_trace_compare(&pre_r, &pre_t, -1);
	cross_trace_free(&pre_r);
	cross_trace_free(&pre_t);
	if (sr != OK || st != OK) {
		char detail[128];
		snprintf(detail, sizeof(detail), "prefill failed (ref status %d, target status %d)",
				 (int)sr, (int)st);
		cross_row_fail(row, label, detail);
		goto done;
	}

	if (cross_verbose)
		printf("  prefill %d tokens in chunks of %d, then %d teacher-forced decode steps "
			   "(flash=%d)\n",
			   n_prefill, chunk, n_decode, flash);
	cross_report_layers(&r, &t, n_prefill, r.hid_width, &sum);
	if (cross_verbose)
		printf("  logits per step:\n");
	cross_report_step("prefill", lr, lt, vocab, &sum, -1);

	int32_t next = sampler_argmax(lr, vocab);
	for (int i = 0; i < n_decode; i++) {
		int pos = n_prefill + i;
		if (trace) {
			cross_trace tr = {0}, tt = {0};
			sr = cross_decode_traced(&r, next, pos, flash, lr, &tr);
			st = cross_decode_traced(&t, next, pos, flash, lt, &tt);
			if (sr == OK && st == OK)
				cross_trace_compare(&tr, &tt, i);
			cross_trace_free(&tr);
			cross_trace_free(&tt);
		} else {
			sr = cross_decode(&r, next, pos, flash, lr);
			st = cross_decode(&t, next, pos, flash, lt);
		}
		if (sr != OK || st != OK) {
			char detail[128];
			snprintf(detail, sizeof(detail), "decode step %d failed (ref %d, target %d)", i,
					 (int)sr, (int)st);
			cross_row_fail(row, label, detail);
			goto done;
		}
		char step_label[24];
		snprintf(step_label, sizeof(step_label), "decode+%d", i);
		cross_report_step(step_label, lr, lt, vocab, &sum, i);
		next = sampler_argmax(lr, vocab);
	}

	{
		int	 ok = sum.argmax_match == sum.n_steps && sum.nonfinite == 0 &&
				  sum.not_exact == 0 && sum.first_layer_diff < 0;
		char where[32];
		if (sum.worst_step < 0)
			snprintf(where, sizeof(where), "prefill");
		else
			snprintf(where, sizeof(where), "decode+%d", sum.worst_step);
		char layer[48];
		if (sum.first_layer_diff < 0)
			snprintf(layer, sizeof(layer), "none");
		else
			snprintf(layer, sizeof(layer), "layer %d", sum.first_layer_diff);
		char detail[256];
		snprintf(detail, sizeof(detail),
				 "argmax %d/%d, worst logit rel_peak %.2e @ %s, first layer bit-diff: %s",
				 sum.argmax_match, sum.n_steps, sum.worst_rel_peak, where, layer);
		if (cross_verbose)
			printf("  => %s\n", detail);
		row->v				  = ok ? V_PASS : V_FAIL;
		row->n_steps		  = sum.n_steps;
		row->argmax_match	  = sum.argmax_match;
		row->worst_rel_peak	  = sum.worst_rel_peak;
		row->worst_step		  = sum.worst_step;
		row->first_layer_diff = sum.first_layer_diff;
		row->nonfinite		  = sum.nonfinite;
		snprintf(row->detail, sizeof(row->detail), "%s", detail);
		record_result(OPFAM_ARCH_PIPELINE, label, row->v, detail);
		printf("  %-8s %-10s %-8s argmax %d/%d worst_rel %.2e\n", verdict_str(row->v), e->name,
			   q->name, row->argmax_match, row->n_steps, row->worst_rel_peak);
	}

done:
	xfree(prompt);
	xfree(lr);
	xfree(lt);
	cross_side_free(&r);
	cross_side_free(&t);
}

typedef struct {
	int			n_prefill;
	int			n_decode;
	int			flash;
	int			trace;
	int			verbose;
	const char *quant_filters[CROSS_MAX_QUANT_FILTERS];
	int			n_quant_filters;
	const char *filters[CROSS_MAX_ARCH_FILTERS];
	int			n_filters;
} cross_options;

typedef struct {
	cross_row *items;
	size_t	   n;
	size_t	   cap;
} cross_table;

static int cross_parse_options(int argc, char **argv, cross_options *o) {
	o->n_prefill	   = CROSS_DEFAULT_PREFILL;
	o->n_decode		   = CROSS_DEFAULT_DECODE;
	o->flash		   = 1;
	o->trace		   = 0;
	o->verbose		   = 0;
	o->n_quant_filters = 0;
	o->n_filters	   = 0;
	for (int ai = 1; ai < argc; ai++) {
		if (strcmp(argv[ai], "--n-prefill") == 0 && ai + 1 < argc) {
			o->n_prefill = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--n-decode") == 0 && ai + 1 < argc) {
			o->n_decode = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--no-flash") == 0) {
			o->flash = 0;
		} else if (strcmp(argv[ai], "--trace") == 0) {
			o->trace   = 1;
			o->verbose = 1;
		} else if (strcmp(argv[ai], "--verbose") == 0) {
			o->verbose = 1;
		} else if (strcmp(argv[ai], "--quant") == 0 && ai + 1 < argc) {
			if (o->n_quant_filters >= CROSS_MAX_QUANT_FILTERS) {
				fprintf(stderr, "error: too many --quant filters\n");
				return -1;
			}
			const char *name = argv[++ai];
			if (tsg_quant_by_name(name) == UINT32_MAX) {
				fprintf(stderr, "error: unknown quant '%s' (choose from: %s)\n", name,
						tsg_quant_names());
				return -1;
			}
			o->quant_filters[o->n_quant_filters++] = name;
		} else if (strcmp(argv[ai], "--arch") == 0 && ai + 1 < argc) {
			if (o->n_filters >= CROSS_MAX_ARCH_FILTERS) {
				fprintf(stderr, "error: too many --arch filters\n");
				return -1;
			}
			const char *name  = argv[++ai];
			int			found = 0;
			for (size_t i = 0; i < ARRAY_LEN(CROSS_ARCHS); i++)
				found |= strcmp(CROSS_ARCHS[i].name, name) == 0;
			if (!found) {
				fprintf(stderr, "error: unknown architecture '%s'\n", name);
				return -1;
			}
			o->filters[o->n_filters++] = name;
		}
	}
	if (o->n_prefill < 1 || o->n_decode < 0) {
		fprintf(stderr, "error: --n-prefill must be >= 1 and --n-decode >= 0\n");
		return -1;
	}
	return 0;
}

static int cross_wanted(const char *const *filters, int n_filters, const char *name) {
	if (n_filters == 0)
		return 1;
	for (int i = 0; i < n_filters; i++)
		if (strcmp(filters[i], name) == 0)
			return 1;
	return 0;
}

static int cross_collect_quants(const cross_options *o, cross_quant *out, int max) {
	tsg_quant_info infos[CROSS_MAX_QUANTS];
	int			   n	= tsg_quant_list(infos, CROSS_MAX_QUANTS);
	int			   kept = 0;
	for (int i = 0; i < n && kept < max; i++) {
		if (!cross_wanted(o->quant_filters, o->n_quant_filters, infos[i].name))
			continue;
		out[kept].name		= infos[i].name;
		out[kept].type		= infos[i].type;
		out[kept].wide_dims = tsg_quant_block_elems(infos[i].type) >= 256;
		kept++;
	}
	return kept;
}

static void cross_table_add(cross_table *t, const cross_row *row) {
	arr_reserve((void **)&t->items, t->n, &t->cap, sizeof(*t->items));
	t->items[t->n++] = *row;
}

static void cross_print_table(const cross_table *t) {
	printf("\n=== arch/quant sweep ===\n");
	printf("  %-12s %-10s %-8s %-6s %-7s %-12s %-11s %-11s %s\n", "target", "model", "quant",
		   "result", "argmax", "worst_rel", "worst_step", "first_diff", "detail");
	for (size_t i = 0; i < t->n; i++) {
		const cross_row *r			= &t->items[i];
		char			 argmax[24] = "-";
		char			 worst[24]	= "-";
		char			 step[24]	= "-";
		char			 layer[24]	= "-";
		if (r->n_steps > 0) {
			snprintf(argmax, sizeof(argmax), "%d/%d", r->argmax_match, r->n_steps);
			snprintf(worst, sizeof(worst), "%.2e", r->worst_rel_peak);
			if (r->worst_step < 0)
				snprintf(step, sizeof(step), "prefill");
			else
				snprintf(step, sizeof(step), "decode+%d", r->worst_step);
			if (r->first_layer_diff < 0)
				snprintf(layer, sizeof(layer), "none");
			else
				snprintf(layer, sizeof(layer), "layer %d", r->first_layer_diff);
		}
		printf("  %-12s %-10s %-8s %s%-6s%s %-7s %-12s %-11s %-11s %s\n", r->target, r->arch,
			   r->quant, verdict_color(r->v), verdict_str(r->v), color_reset(), argmax, worst, step,
			   layer, r->detail);
	}
}

int run_arch_cross_mode(int argc, char **argv, test_device *devs, int n_devs) {
	stats_reset();

	cross_options opt;
	if (cross_parse_options(argc, argv, &opt) != 0)
		return 1;
	cross_verbose = opt.verbose;

	device_selection sel;
	if (test_parse_device_selection(argc, argv, devs, n_devs, &sel) != 0) {
		usage(argv[0]);
		return 1;
	}

	backend *ref = test_reference_create(devs, n_devs);
	if (!ref) {
		fprintf(stderr, "ERROR: reference device '%s' is unavailable\n", TEST_REFERENCE_DEVICE);
		return 1;
	}
	printf("reference device: %s\n", TEST_REFERENCE_DEVICE);

	synth_suite_env_init();
	cross_quant quants[CROSS_MAX_QUANTS];
	int			n_quants = cross_collect_quants(&opt, quants, CROSS_MAX_QUANTS);
	if (n_quants == 0) {
		fprintf(stderr, "error: no matching quants selected\n");
		backend_destroy(ref);
		return 1;
	}

	cross_table table	= {0};
	int			run_all = wants_all(argc, argv);
	int			any_run = 0;
	for (int di = 0; di < n_devs; di++) {
		int want = run_all;
		for (int t = 0; t < sel.n_targets && !want; t++)
			want = strcmp(sel.targets[t], devs[di].spec) == 0;
		if (!want || strcmp(devs[di].spec, TEST_REFERENCE_DEVICE) == 0)
			continue;
		backend *tgt = NULL;
		if (test_device_create(&devs[di], &tgt) != OK) {
			any_run = 1;
			printf("\n=== %s: SKIPPED (failed to init) ===\n", devs[di].spec);
			continue;
		}
		any_run = 1;
		for (size_t ai = 0; ai < ARRAY_LEN(CROSS_ARCHS); ai++) {
			if (!cross_wanted(opt.filters, opt.n_filters, CROSS_ARCHS[ai].name))
				continue;
			for (int qi = 0; qi < n_quants; qi++) {
				cross_row row;
				cross_run_arch(&CROSS_ARCHS[ai], ref, TEST_REFERENCE_DEVICE, tgt, devs[di].spec,
							   &quants[qi], opt.n_prefill, opt.n_decode, opt.flash, opt.trace,
							   &row);
				cross_table_add(&table, &row);
			}
		}
		backend_destroy(tgt);
	}
	if (!any_run)
		fprintf(stderr, "No matching/available devices were tested.\n");
	flush_family(OPFAM_ARCH_PIPELINE);
	print_final_results();
	cross_print_table(&table);
	xfree(table.items);
	backend_destroy(ref);
	return g_fail > 0 ? 1 : 0;
}
