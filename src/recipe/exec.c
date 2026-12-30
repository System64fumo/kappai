#include "recipe/exec.h"
#include "profile.h"
#include "recipe/ffn_shard.h"
#include "recipe/internal.h"
#include "recipe/shard.h"

typedef status_code (*op_handler)(exec_ctx *ctx);

typedef struct {
	const recipe_op *op;
	op_handler		 fn;
	uint32_t		 caps;
	int				 node;
	int				 op_index;
	int				 coalesce_run_len;
	_Atomic uint64_t us;
	_Atomic uint64_t calls;
} exec_step;

typedef struct {
	exec_step		*steps;
	int				 n_steps;
	const recipe_op *ops;
	int				 n_ops;
	int				 weight_layer;
} exec_schedule;

struct exec_plan {
	exec_schedule  pre;
	exec_schedule  post;
	exec_schedule *layer;
	int			   n_variants;
	int			   n_layers;
	int			   post_reads_logits;
	weight_ref	 **wtab;
};

typedef struct {
	struct model		   *m;
	row_desc				rows;
	struct compute_scratch *s;
	batch_scratch		   *bs;
	int						li;
	int						flash_attn;
	const struct cg_set	   *graphs;
	const struct exec_plan *plan;
} layer_run;

static const op_handler g_op_handlers[OP_KIND_COUNT];
static status_code		op_host_dispatch(exec_ctx *ctx);

uint32_t ple_inject_caps(const backend *a) {
	return (backend_has_cap(a, BCAP_IS_HOST) ? 0 : PLE_CAP_HEAP) |
		   (a->matmul_ffn_down_batch ? PLE_CAP_FUSED_DOWN : 0) |
		   (a->rmsnorm_add_batch ? PLE_CAP_FUSED_NORM : 0);
}

uint32_t moe_shared_caps(const backend *a) {
	return (a->ffn_activate_fused_batch ? MOE_SH_FUSED_ACT : 0) |
		   (a->matmul_multi_batch ? MOE_SH_MULTI : 0) | (a->ffn_activate_batch ? MOE_SH_ACT : 0) |
		   (a->copy_buffer ? MOE_SH_COPY : 0);
}

uint32_t mla_qkv_caps(const backend *a) {
	return a->matmul_multi_batch ? MLA_QKV_MULTI : 0;
}

uint32_t gdn_caps(const backend *a) {
	return a && a->gated_delta_net ? GDN_NATIVE : 0;
}

static uint32_t exec_pick_caps(op_kind kind, const backend *a) {
	switch (kind) {
	case OP_PLE_PROJ_INJECT:
		return ple_inject_caps(a) | EXEC_CAPS_RESOLVED;
	case OP_MOE_SHARED:
		return moe_shared_caps(a) | EXEC_CAPS_RESOLVED;
	case OP_MLA_QKV_PROJ_FUSED:
		return mla_qkv_caps(a) | EXEC_CAPS_RESOLVED;
	case OP_GATED_DELTA_NET:
		return gdn_caps(a) | EXEC_CAPS_RESOLVED;
	default:
		return 0;
	}
}

static inline int backend_native_or_host(const backend *a, int has_fn) {
	return has_fn || backend_has_cap(a, BCAP_IS_HOST);
}

static op_handler exec_pick_variant(const recipe_op *op, const backend *a) {
	switch (op->kind) {
	case OP_MATMUL_FFN_DOWN:
		return ffn_down_native(a) ? op_matmul_ffn_down_fused : op_matmul_ffn_down_composed;
	case OP_ROPE_EXT:
		return a->rope_ext_batch && a->rope_ext ? op_rope_ext_batched : NULL;
	case OP_QK_NORM_ROPE:
		return a->qk_norm_rope ? NULL : op_qk_norm_rope_unfused;
	case OP_PARTIAL_ROPE_QK:
		return backend_native_or_host(a, a->partial_rope_qk != NULL) ? op_partial_rope_qk_native
																	 : NULL;
	case OP_ATTENTION:
		return op->u.attention.sliding_window > 0 && a->attention_swa_batch ? op_attention_swa
																			: op_attention_global;
	case OP_FFN_ACTIVATE_FUSED:
		if (a->ffn_activate_fused_batch)
			return NULL;
		return backend_has_cap(a, BCAP_IS_HOST) ? op_ffn_activate_fused_host
												: op_ffn_activate_fused_device;
	case OP_SOFTCAP:
		return backend_native_or_host(a, a->softcap != NULL) ? op_softcap_native : NULL;
	case OP_SPLIT_QGATE:
		return backend_native_or_host(a, a->split_qgate != NULL) ? op_split_qgate_native : NULL;
	case OP_ATTN_OUTPUT_GATE:
		return backend_native_or_host(a, a->attn_output_gate != NULL) ? op_attn_output_gate_native
																	  : NULL;
	case OP_MATMUL_MULTI:
		return a->matmul_multi_batch ? op_matmul_multi_fused : op_matmul_multi_split;
	case OP_RMSNORM_PER_HEAD:
		if (!backend_native_or_host(a, a->rmsnorm_per_head != NULL))
			return NULL;
		return a->rmsnorm_per_head_batch ? op_rmsnorm_per_head_batch : op_rmsnorm_per_head_rows;
	case OP_RMSNORM_NOWEIGHT:
		if (!backend_native_or_host(a, a->rmsnorm_noweight_per_head != NULL))
			return NULL;
		if (a->rmsnorm_noweight_per_head_batch)
			return op_rmsnorm_noweight_ph_batch;
		if (a->rmsnorm_noweight_batch)
			return op_rmsnorm_noweight_batch;
		if (a->rmsnorm_noweight_per_head)
			return op_rmsnorm_noweight_ph_rows;
		return backend_native_or_host(a, a->rmsnorm_noweight != NULL) ? op_rmsnorm_noweight_rows
																	  : NULL;
	case OP_RMSNORM_ADD:
		if (a->rmsnorm_add_batch)
			return op_rmsnorm_add_fused;
		if (!(a->rmsnorm_add && backend_has_cap(a, BCAP_RMSNORM_ADD)))
			return op_rmsnorm_add_composed;
		return NULL;
	default:
		return NULL;
	}
}

static exec_ctx layer_run_ctx(layer_run *w) {
	model	*m		  = w->m;
	int		 li		  = w->li;
	backend *layer_be = NULL;
	if (m->mixed_backend_mode) {
		layer_be = graph_set_backend(w->graphs, li);
		if (!layer_be)
			layer_be = model_layer_backend(m, li);
	} else {
		layer_be = m->backend;
	}
	weight_ref **wtab_row =
		&w->plan->wtab[(size_t)((li >= 0 && li < w->plan->n_layers) ? li : 0) * WIDX_COUNT];
	return (exec_ctx){
		.op			= NULL,
		.m			= m,
		.rows		= w->rows,
		.s			= w->s,
		.bs			= w->bs,
		.li			= li,
		.flash_attn = w->flash_attn,
		.layer_be	= layer_be,
		.wtab_row	= wtab_row,
	};
}

static status_code layer_run_step(layer_run *w, exec_ctx *ctx, const recipe_op *lops, int n_ops,
								  const exec_step *step, int *advance) {
	model			*m	 = w->m;
	int				 li	 = w->li;
	int				 j	 = step->op_index;
	const recipe_op *rop = &lops[j];
	*advance			 = 1;

	int run_len = step->coalesce_run_len;
	if (run_len > 1) {
		status_code coalesced_status;
		buffer	   *ys[RECIPE_COALESCE_MAX];
		for (int q = 0; q < run_len; q++)
			ys[q] = batch_slot(w->bs, lops[j + q].out);
		int consumed = exec_matmul_run_coalesced_batch(&lops[j], run_len, m, w->s, li,
													   ctx->wtab_row, batch_slot(w->bs, rop->in[0]),
													   ys, w->rows.n_rows, &coalesced_status);
		if (consumed == 0 && coalesced_status == OK)
			consumed = exec_matmul_run_qonly(&lops[j], run_len, m, ctx->wtab_row,
											 batch_slot(w->bs, rop->in[0]), ys, li, w->rows.n_rows,
											 &coalesced_status);
		if (consumed != 0 && coalesced_status != OK) {
			ERROR("layer %d op[%d] node %d coalesced matmul failed: %s", li, j, step->node,
				  status_str(coalesced_status));
			return coalesced_status;
		}
		if (consumed < 0)
			return coalesced_status;
		if (consumed > 0) {
			*advance = consumed;
			return coalesced_status;
		}
	}

	if (rop->kind == OP_RMSNORM_ADD && j + 1 < n_ops && rop->fuse_next) {
		int fused = exec_rmsnorm_add_norm(ctx, rop, &lops[j + 1]);
		if (fused > 0) {
			*advance = fused;
			return OK;
		}
	}

	if (rop->kind == OP_ADD && j + 1 < n_ops && rop->fuse_next) {
		int fused = exec_add_norm(ctx, rop, &lops[j + 1]);
		if (fused > 0) {
			*advance = fused;
			return OK;
		}
	}

	if (rop->kind == OP_MATMUL_RESIDUAL && j + 1 < n_ops && rop->fuse_next) {
		int fused = exec_matmul_residual_norm(ctx, rop, &lops[j + 1]);
		if (fused > 0) {
			*advance = fused;
			return OK;
		}
	}

	if (rop->kind == OP_ADD && j + 1 < n_ops && rop->fuse_next) {
		int fused = exec_add_scale(ctx, rop, &lops[j + 1]);
		if (fused > 0) {
			*advance = fused;
			return OK;
		}
	}

	if (!step->fn)
		return ERR_INVALID_ARG;
	ctx->op		   = rop;
	ctx->caps	   = step->caps;
	status_code st = step->fn(ctx);
	if (st != OK)
		ERROR("layer %d op[%d] node %d kind=%d (stage=%d) w_idx=%d failed: %s", li, j, step->node,
			  rop->kind, rop->stage, rop->w_idx, status_str(st));
	return st;
}

static status_code layer_run_finish(layer_run *w) {
	if (w->s->layer_cb)
		w->s->layer_cb(w->li + 1, w->m->n_layers, -1, 1, w->s->layer_cb_ud);
	if (w->s->interrupt && *w->s->interrupt)
		return ERR_INTERRUPTED;
	return OK;
}

static inline void exec_step_account(exec_step *step, uint64_t t0) {
	atomic_fetch_add_explicit(&step->us, (time_ns() - t0) / 1000, memory_order_relaxed);
	atomic_fetch_add_explicit(&step->calls, 1, memory_order_relaxed);
}

typedef struct {
	int				 step, next_op;
	const recipe_op *paused_at;
} layer_cursor;

static status_code layer_run_resume(layer_run *w, layer_cursor *cursor, bool pause_at_ffn) {
	const exec_schedule *sch	 = &w->plan->layer[w->graphs->layer_graph[w->li]];
	exec_ctx			 ctx	 = layer_run_ctx(w);
	const int			 prof_on = w->s->prof.enabled;
	int					 next	 = cursor->next_op;
	cursor->paused_at			 = NULL;
	for (int k = cursor->step; k < sch->n_steps; k++) {
		exec_step *step = &sch->steps[k];
		if (step->op_index < next)
			continue;
		if (pause_at_ffn && sch->ops[step->op_index].kind == OP_MATMUL_FFN_DOWN) {
			*cursor = (layer_cursor){.step		= k + 1,
									 .next_op	= step->op_index + 1,
									 .paused_at = &sch->ops[step->op_index]};
			return OK;
		}
		int		 advance;
		uint64_t t0		 = prof_on ? time_ns() : 0;
		backend *busy_be = step->fn == op_host_dispatch ? backend_host() : ctx.layer_be;
		if (!busy_be)
			busy_be = w->m->backend;
		uint64_t	busy_t0 = backend_busy_enabled() ? time_ns() : 0;
		status_code st		= layer_run_step(w, &ctx, sch->ops, sch->n_ops, step, &advance);
		if (busy_t0)
			backend_busy_add(busy_be, time_ns() - busy_t0);
		if (prof_on)
			exec_step_account(step, t0);
		if (st != OK)
			return st;
		if (ctx.rows.op_gate && ctx.rows.op_gate->after) {
			size_t			out_elems = 0;
			const cg_graph *g		  = w->graphs->graphs[w->graphs->layer_graph[w->li]];
			const cg_node  *n =
				step->node >= 0 && step->node < g->n_nodes ? &g->nodes[step->node] : NULL;
			if (n && n->n_out > 0 && n->out[0] >= 0 && n->out[0] < g->n_values)
				out_elems = g->values[n->out[0]].elems;
			st = ctx.rows.op_gate->after(ctx.rows.op_gate->ud, &ctx, step->op_index, out_elems);
			if (st != OK)
				return st;
		}
		next = step->op_index + advance;
	}
	return layer_run_finish(w);
}

static status_code layer_run_schedule(layer_run *w) {
	layer_cursor cursor = {0};
	return layer_run_resume(w, &cursor, false);
}

static status_code exec_outer_schedule(const struct exec_plan *plan, const exec_schedule *sch,
									   op_kind skip_a, op_kind skip_b, model *m, kvcache *cache,
									   compute_scratch *s, batch_scratch *bs, int pos_start,
									   int n_tokens, int flash_attn, float *logits_out) {
	const int prof_on = s->prof.enabled;
	for (int k = 0; k < sch->n_steps; k++) {
		exec_step *step = &sch->steps[k];
		if (step->op->kind == skip_a || step->op->kind == skip_b)
			continue;
		if (!step->fn)
			return ERR_INVALID_ARG;
		exec_ctx ctx = {
			.op			= step->op,
			.m			= m,
			.rows		= {.cache = cache, .pos_start = pos_start, .n_rows = n_tokens},
			.s			= s,
			.bs			= bs,
			.li			= -1,
			.flash_attn = flash_attn,
			.wtab_row	= plan->wtab + (size_t)sch->weight_layer * WIDX_COUNT,
			.logits_out = logits_out,
			.caps		= step->caps,
		};
		uint64_t	t0		= prof_on ? time_ns() : 0;
		backend	   *busy_be = step->fn == op_host_dispatch ? backend_host() : m->backend;
		uint64_t	busy_t0 = backend_busy_enabled() ? time_ns() : 0;
		status_code st		= step->fn(&ctx);
		if (busy_t0)
			backend_busy_add(busy_be, time_ns() - busy_t0);
		if (prof_on)
			exec_step_account(step, t0);
		if (st != OK) {
			ERROR("graph: node %d (%s) stage=%d failed: %s", step->node,
				  recipe_op_name(step->op->kind), step->op->stage, status_str(st));
			return st;
		}
	}
	return OK;
}

static int exec_schedule_build(exec_schedule *sch, const cg_graph *g, cg_section section,
							   const recipe_op *ops, int n_ops) {
	int begin	 = g->section_begin[section];
	sch->n_steps = g->section_begin[section + 1] - begin;
	sch->ops	 = ops;
	sch->n_ops	 = n_ops;
	sch->steps	 = xnew0(exec_step, (size_t)sch->n_steps + 1);
	for (int k = 0; k < sch->n_steps; k++) {
		const cg_node	*n	= &g->nodes[begin + k];
		const recipe_op *op = &ops[n->recipe_index];
		if (op->kind < 0 || op->kind >= OP_KIND_COUNT)
			return CG_NONE;
		sch->steps[k].op			   = op;
		sch->steps[k].fn			   = g_op_handlers[op->kind];
		sch->steps[k].node			   = begin + k;
		sch->steps[k].op_index		   = n->recipe_index;
		sch->steps[k].coalesce_run_len = op->coalesce_run_len;
	}
	return OK;
}

static int exec_variant_impl(const cg_set *gs, int variant, int node) {
	if (variant < 0)
		return graph_set_impl(gs, 0, node);
	int impl = -1;
	for (int li = 0; li < gs->n_layers; li++) {
		if (gs->layer_graph[li] != variant)
			continue;
		int layer_impl = graph_set_impl(gs, li, node);
		if (impl >= 0 && impl != layer_impl)
			return -1;
		impl = layer_impl;
	}
	return impl;
}

static const backend *exec_variant_backend(const cg_set *gs, int variant) {
	const backend *be = NULL;
	for (int li = 0; li < gs->n_layers; li++) {
		if (gs->layer_graph[li] != variant)
			continue;
		const backend *layer_be = graph_set_backend(gs, li);
		if (be && be != layer_be)
			return NULL;
		be = layer_be;
	}
	return be;
}

static status_code op_host_dispatch(exec_ctx *ctx) {
	backend	   *saved = ctx->layer_be;
	backend	   *host  = backend_host();
	op_handler	fn;
	status_code st;
	ctx->layer_be = host;
	if (!host) {
		ctx->layer_be = saved;
		return ERR_UNSUPPORTED;
	}
	fn = exec_pick_variant(ctx->op, host);
	if (!fn)
		fn = g_op_handlers[ctx->op->kind];
	st			  = fn(ctx);
	ctx->layer_be = saved;
	return st;
}

static void exec_resolve_steps(exec_schedule *sch, const cg_set *gs, int variant,
							   const backend *outer_be) {
	const backend *variant_be = variant >= 0 ? exec_variant_backend(gs, variant) : outer_be;
	for (int k = 0; k < sch->n_steps; k++) {
		exec_step *step = &sch->steps[k];
		op_kind	   kind = step->op->kind;
		if (kind != OP_SCALE && kind != OP_PLE_BUILD) {
			op_handler fn = variant_be ? exec_pick_variant(step->op, variant_be) : NULL;
			if (fn)
				step->fn = fn;
			step->caps = variant_be ? exec_pick_caps(kind, variant_be) : 0;
			if (variant_be && !backend_has_cap(variant_be, BCAP_IS_HOST) &&
				recipe_op_missing_fn((backend *)variant_be, kind))
				step->fn = op_host_dispatch;
			continue;
		}
		int impl = exec_variant_impl(gs, variant, step->node);
		if (impl < 0)
			continue;
		if (kind == OP_SCALE)
			step->fn = impl == CAP_HOST ? op_scale_host : op_scale_native;
		else
			step->fn = impl == CAP_HOST ? ple_build_host : ple_build_device;
	}
}

void exec_plan_free(struct exec_plan *p) {
	if (!p)
		return;
	xfree(p->pre.steps);
	xfree(p->post.steps);
	for (int v = 0; v < p->n_variants; v++)
		xfree(p->layer[v].steps);
	xfree(p->layer);
	xfree(p->wtab);
	xfree(p);
}

status_code exec_plan_build(model_recipe *r, const struct model *m) {
	if (r->post_weight_layer < 0 || r->post_weight_layer >= MAX(m->n_layers, 1))
		return ERR_INVALID_ARG;
	const cg_set *gs = r->graphs;
	if (!graph_set_executable(gs)) {
		ERROR("graph: the optimized graph could not be lowered to an execution schedule");
		return ERR_UNSUPPORTED;
	}
	struct exec_plan *p	 = xcalloc(1, sizeof(*p));
	p->n_variants		 = gs->n_graphs;
	p->n_layers			 = m->n_layers;
	p->layer			 = xnew0(exec_schedule, (size_t)gs->n_graphs);
	p->post.weight_layer = r->post_weight_layer;
	int ok = exec_schedule_build(&p->pre, gs->graphs[0], CG_SECTION_PRE, graph_set_pre_ops(gs),
								 r->n_pre_ops) == OK &&
			 exec_schedule_build(&p->post, gs->graphs[0], CG_SECTION_POST, graph_set_post_ops(gs),
								 r->n_post_ops) == OK;
	for (int v = 0; ok && v < gs->n_graphs; v++)
		ok = exec_schedule_build(&p->layer[v], gs->graphs[v], CG_SECTION_LAYER,
								 graph_set_layer_ops(gs, gs->first_layer[v]), r->layer.n_ops) == OK;
	if (!ok) {
		ERROR("graph: execution plan failed");
		exec_plan_free(p);
		return ERR_UNSUPPORTED;
	}
	exec_resolve_steps(&p->pre, gs, -1, m->backend);
	exec_resolve_steps(&p->post, gs, -1, m->backend);
	for (int v = 0; v < gs->n_graphs; v++)
		exec_resolve_steps(&p->layer[v], gs, v, NULL);
	p->wtab = xnew0(weight_ref *, (size_t)MAX(m->n_layers, 1) * WIDX_COUNT);
	for (int li = 0; li < m->n_layers; li++)
		for (int w = 0; w < WIDX_COUNT; w++)
			p->wtab[(size_t)li * WIDX_COUNT + w] = resolve_weight_ref(m, li, (uint8_t)w);
	for (int k = 0; k < p->post.n_steps; k++)
		p->post_reads_logits |= p->post.steps[k].op->kind == OP_LOGITS_READBACK;
	r->exec = p;
	return OK;
}

static int exec_schedule_report(exec_schedule *sch, const char *where, int variant, int *printed,
								const char *label, FILE *fp) {
	for (int k = 0; k < sch->n_steps; k++) {
		exec_step *step	 = &sch->steps[k];
		uint64_t   calls = atomic_exchange_explicit(&step->calls, 0, memory_order_relaxed);
		uint64_t   us	 = atomic_exchange_explicit(&step->us, 0, memory_order_relaxed);
		if (!calls)
			continue;
		if (!*printed) {
			fprintf(fp, "[profile] %s  per graph node (host dispatch time)\n", label);
			*printed = 1;
		}
		fprintf(fp, "  %-5s v%-2d n%-3d %-22s calls=%-6llu us=%-9llu us/call=%.1f\n", where,
				variant, step->node, recipe_op_name(step->op->kind), (unsigned long long)calls,
				(unsigned long long)us, (double)us / (double)calls);
	}
	return *printed;
}

void recipe_exec_profile_report(const model_recipe *r, const char *label, FILE *fp) {
	if (!r || !r->exec)
		return;
	int printed = 0;
	exec_schedule_report(&r->exec->pre, "pre", 0, &printed, label, fp);
	for (int v = 0; v < r->exec->n_variants; v++)
		exec_schedule_report(&r->exec->layer[v], "layer", v, &printed, label, fp);
	exec_schedule_report(&r->exec->post, "post", 0, &printed, label, fp);
}

status_code compute_forward_recipe(struct model *m, struct kvcache *cache,
								   struct compute_scratch *s, int token, int pos, int flash_attn,
								   float *logits_out) {
	const int32_t tok = token;
	return compute_forward_decode_batch_recipe(m, &cache, s, &tok, &pos, NULL, 1, flash_attn,
											   logits_out);
}

static const op_handler g_op_handlers[OP_KIND_COUNT] = {
	[OP_RMSNORM]			= op_rmsnorm,
	[OP_RMSNORM_PER_HEAD]	= op_rmsnorm_per_head,
	[OP_RMSNORM_NOWEIGHT]	= op_rmsnorm_noweight,
	[OP_RMSNORM_ADD]		= op_rmsnorm_add,
	[OP_RMSNORM_MATMUL]		= op_rmsnorm_matmul,
	[OP_MATMUL]				= op_matmul_plain,
	[OP_MATMUL_GATE]		= op_matmul_gate,
	[OP_COPY_K_TO_V]		= op_copy_k_to_v,
	[OP_MATMUL_RESIDUAL]	= op_matmul_residual,
	[OP_MATMUL_MULTI]		= matmul_multi_batch_body,
	[OP_MATMUL_FFN_DOWN]	= op_matmul_ffn_down,
	[OP_ROPE]				= op_rope,
	[OP_ROPE_QK_FUSED]		= op_rope_qk_fused,
	[OP_ROPE_EXT]			= op_rope_ext,
	[OP_QK_NORM_ROPE]		= op_qk_norm_rope,
	[OP_KV_PUT]				= op_kv_put,
	[OP_ATTENTION]			= op_attention,
	[OP_ADD]				= op_add,
	[OP_SWAP]				= op_swap,
	[OP_FFN_ACTIVATE]		= op_ffn_activate,
	[OP_FFN_ACTIVATE_EX]	= op_ffn_activate_ex,
	[OP_FFN_ACTIVATE_FUSED] = op_ffn_activate_fused,
	[OP_SCALE]				= op_scale,
	[OP_SOFTCAP]			= op_softcap,
	[OP_LAYERNORM]			= op_layernorm,
	[OP_ADD_BIAS]			= op_add_bias,
	[OP_ADD_TYPE_EMBD]		= op_add_bias,
	[OP_SPLIT_QKV]			= op_split_qkv,
	[OP_ACTIVATE]			= op_activate,
	[OP_ATTENTION_FULL]		= op_attention_full,
	[OP_LOGITS_READBACK]	= op_logits_readback,
	[OP_PLE_BUILD]			= ple_build_batch,
	[OP_PLE_PROJ_INJECT]	= ple_proj_inject_batch,
	[OP_MLA_Q_PROJ]			= op_mla_q_proj,
	[OP_MLA_KV_PROJ]		= op_mla_kv_proj,
	[OP_MLA_QKV_PROJ_FUSED] = op_mla_qkv_proj_fused,
	[OP_ATTENTION_MLA]		= op_attention_mla,
	[OP_MOE_ROUTER]			= moe_router_batch,
	[OP_MOE_EXPERTS]		= moe_experts_batch,
	[OP_MOE_SHARED]			= moe_shared_batch,
	[OP_SPLIT_QGATE]		= op_split_qgate,
	[OP_PARTIAL_ROPE_QK]	= op_partial_rope_qk,
	[OP_ATTN_OUTPUT_GATE]	= op_attn_output_gate,
	[OP_GATED_DELTA_NET]	= op_gated_delta_net,
	[OP_SHORTCONV]			= op_shortconv,
	[OP_HC_INIT]			= op_hc_init,
	[OP_HC_PRE]				= op_hc_pre,
	[OP_HC_POST]			= op_hc_post,
	[OP_HC_FINAL]			= op_hc_final,
	[OP_PLE_NGRAM]			= op_ple_ngram,
	[OP_HC_QWEN4_MIX]		= op_hc_qwen4_mix,
	[OP_HC_QWEN4_POST]		= op_hc_qwen4_post,
	[OP_HC_QWEN4_HEAD]		= op_hc_qwen4_head,
	[OP_QSA_ATTENTION]		= op_qsa_attention,
	[OP_KDA]				= op_kda,
	[OP_MLA_ABSORBED]		= op_mla_absorbed,
};

static int batch_op_available(const backend *a, int has_fn) {
	if (has_fn)
		return 1;
	if (!backend_has_cap(a, BCAP_HOST_VISIBLE_BUFFERS))
		return 0;
	backend *host = backend_host();
	return host && host != a;
}

static int backend_has_batch_ops(const model *m, const backend *a) {
	if (!(batch_op_available(a, a->matmul_batch != NULL) &&
		  batch_op_available(a, a->rmsnorm_batch != NULL) &&
		  batch_op_available(a, a->add_batch != NULL) &&
		  batch_op_available(a, a->ffn_activate_batch != NULL) &&
		  batch_op_available(a, a->rope_batch != NULL) &&
		  batch_op_available(a, a->rope_qk_batch != NULL) &&
		  batch_op_available(a, a->attention_batch != NULL)))
		return 0;
	int has_sliding = m->recipe ? m->recipe->has_sliding_layers : model_has_sliding_layers(m);
	if (has_sliding && !batch_op_available(a, a->attention_swa_batch != NULL))
		return 0;
	return 1;
}

static int compute_supports_batch_ops(const model *m) {
	if (!model_mixed_backend_mode(m))
		return backend_has_batch_ops(m, m->backend);
	for (int li = 0; li < m->n_layers; li++)
		if (!backend_has_batch_ops(m, model_layer_backend(m, li)))
			return 0;
	return backend_has_batch_ops(m, m->backend);
}

static int backend_supports_batch_ops(const model *m) {
	model_recipe *r = m->recipe;
	if (r->batch_ops_state == BATCH_OPS_UNKNOWN)
		r->batch_ops_state = compute_supports_batch_ops(m) ? BATCH_OPS_YES : BATCH_OPS_NO;
	return r->batch_ops_state == BATCH_OPS_YES;
}

static status_code batch_run_post_ops(model *m, kvcache *cache, compute_scratch *s,
									  batch_scratch *bs, int n_rows, int flash_attn,
									  float *logits_out) {
	backend			   *a	  = m->backend;
	const model_recipe *r	  = m->recipe;
	const int			total = n_rows * model_output_size(m);
	bs_ensure_slot(bs, a, r->logits_slot, (size_t)total);
	status_code st = exec_outer_schedule(r->exec, &r->exec->post, OP_NONE, OP_NONE, m, cache, s, bs,
										 0, n_rows, flash_attn, logits_out);
	if (st != OK || r->exec->post_reads_logits)
		return st;
	if (!logits_out)
		return OK;
	ensure_sync(a);
	buffer *logits = batch_slot(bs, r->logits_slot);
	return logits->owner->buffer_read_f32(logits->owner, logits, logits_out, total);
}

static int row_needs_logits(const row_desc *rows, int row) {
	if (rows->last_only)
		return row == rows->n_rows - 1;
	return !rows->needs_logits || rows->needs_logits[row];
}

static status_code x_rows_write(buffer *x, const float *src, int n_floats);

static int rows_n_logit_rows(const row_desc *rows) {
	if (rows->last_only)
		return 1;
	if (!rows->needs_logits)
		return rows->n_rows;
	int n = 0;
	for (int i = 0; i < rows->n_rows; i++)
		n += rows->needs_logits[i] != 0;
	return n;
}

static batch_scratch *part_scratch(model *m, compute_scratch *s, const backend *be) {
	if (be == m->backend)
		return s->bs;
	int dev = compute_device_index(s, be);
	if (dev < 1) {
		ERROR("partition: backend '%s' is not a device of this model", be->name);
		return NULL;
	}
	return s->mirror[dev - 1].bs;
}

static status_code part_run_transfer(model *m, compute_scratch *s, const part_plan *p,
									 const part_node *node, int n_rows, const int32_t *tokens) {
	batch_scratch *from = part_scratch(m, s, node->src);
	batch_scratch *to	= part_scratch(m, s, node->be);
	if (!from || !to)
		return ERR_UNSUPPORTED;
	for (int c = 0; c < p->n_carry; c += 2) {
		const part_carry *a	 = &p->carry[c];
		status_code		  st = OK;
		if (c + 1 < p->n_carry) {
			const part_carry *b = &p->carry[c + 1];
			st					= compute_copy_buffer_cross_pair(
				s, batch_slot(from, a->slot), batch_slot(to, a->slot), n_rows * a->row_elems,
				batch_slot(from, b->slot), batch_slot(to, b->slot), n_rows * b->row_elems);
		} else {
			st = compute_copy_buffer_cross(s, batch_slot(from, a->slot), batch_slot(to, a->slot),
										   n_rows * a->row_elems);
		}
		if (st != OK)
			return st;
	}
	to->tokens = tokens;
	return OK;
}

static status_code part_run_layers(model *m, compute_scratch *s, const row_desc *rows,
								   const part_node *node, const int32_t *tokens, int flash_attn) {
	batch_scratch *bs = part_scratch(m, s, node->be);
	if (!bs)
		return ERR_UNSUPPORTED;
	bs->tokens			  = tokens;
	backend			   *a = node->be;
	const model_recipe *r = m->recipe;

	if (a->begin_batch)
		a->begin_batch(a);
	status_code st = OK;
	for (int li = node->first_layer; st == OK && li < node->first_layer + node->n_layers; li++) {
		layer_run w = {.m		   = m,
					   .rows	   = *rows,
					   .s		   = s,
					   .bs		   = bs,
					   .li		   = li,
					   .flash_attn = flash_attn,
					   .graphs	   = r->graphs,
					   .plan	   = r->exec};
		st			= layer_run_schedule(&w);
	}
	if (a->end_batch)
		a->end_batch(a);
	return st;
}

static status_code part_run_gather(model *m, compute_scratch *s, const part_plan *p,
								   const part_node *node, const row_desc *rows) {
	if (!rows->needs_logits && !rows->last_only)
		return OK;
	batch_scratch *bs  = part_scratch(m, s, node->be);
	int			   dst = 0;
	for (int src = 0; src < rows->n_rows;) {
		if (!row_needs_logits(rows, src)) {
			src++;
			continue;
		}
		int run = 1;
		while (src + run < rows->n_rows && row_needs_logits(rows, src + run))
			run++;
		if (src != dst) {
			int gap = src - dst;
			int off = 0;
			while (off < run) {
				int n = MIN(run - off, gap);
				for (int c = 0; c < p->n_carry; c++) {
					const buffer *whole = batch_slot(bs, p->carry[c].slot);
					size_t		  e		= (size_t)p->carry[c].row_elems * sizeof(float);
					buffer		  from	= buffer_rows(whole, src + off, n, e);
					buffer		  to	= buffer_rows(whole, dst + off, n, e);
					status_code	  st	= compute_copy_buffer_cross(
						s, &from, &to, (int)((size_t)n * p->carry[c].row_elems));
					if (st != OK)
						return st;
				}
				off += n;
			}
		}
		src += run;
		dst += run;
	}
	return OK;
}

static status_code part_run(model *m, compute_scratch *s, const row_desc *rows,
							const int32_t *tokens, int flash_attn) {
	const part_plan *p = m->recipe->part;
	for (int i = 0; i < p->n_nodes; i++) {
		const part_node *node = &p->nodes[i];
		status_code		 st	  = OK;
		switch (node->kind) {
		case PART_TRANSFER:
			st = part_run_transfer(m, s, p, node, rows->n_rows, tokens);
			break;
		case PART_COMPUTE:
			st = part_run_layers(m, s, rows, node, tokens, flash_attn);
			break;
		case PART_GATHER:
			st = part_run_gather(m, s, p, node, rows);
			break;
		}
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code compute_forward_rows(struct model *m, const row_desc *rows,
										struct compute_scratch *s, const int32_t *tokens,
										int flash_attn, float *logits_out, float *hidden_out) {
	struct kvcache *cache	  = rows->cache;
	const int		n_tokens  = rows->n_rows;
	const int		pos_start = rows->pos_start;
	if (n_tokens < 1)
		return OK;
	if (!recipe_is_decode_batchable(m)) {
		ERROR("model cannot run on the graph executor: a backend holding layers lacks batch ops");
		return ERR_UNSUPPORTED;
	}

	backend			   *a	  = m->backend;
	const model_recipe *r	  = m->recipe;
	const int			dim	  = m->dim;
	const int			n_out = rows_n_logit_rows(rows);

	status_code st = OK;

	if (model_mixed_backend_mode(m)) {
		st = compute_scratch_ensure_mirror(s, m);
		if (st != OK)
			return st;
	}

	batch_scratch *bs = batch_scratch_prepare(m, s, n_tokens);
	bs->tokens		  = tokens;

	if (rows->x_in) {
		st = x_rows_write(&bs->pair[r->embd_slot].b, rows->x_in, n_tokens * dim);
	} else {
		st =
			embd_fill_rows(a, &m->tok_embd.buf, m->tok_embd.type, tokens, &bs->pair[r->embd_slot].b,
						   n_tokens, dim, m->arch_info->has_scale_embeddings ? m->dim_sqrt : 1.0f);
		if (st == OK)
			st = exec_outer_schedule(r->exec, &r->exec->pre, OP_EMBD_LOOKUP, OP_SCALE_EMBEDDINGS, m,
									 cache, s, bs, pos_start, n_tokens, flash_attn, NULL);
	}
	if (st != OK)
		goto done;

	st = part_run(m, s, rows, tokens, flash_attn);
	if (st != OK)
		goto done;
	if (hidden_out) {
		ensure_sync(a);
		buffer *x = batch_slot(bs, RECIPE_SLOT_X);
		st		  = x->owner->buffer_read_f32(x->owner, x, hidden_out, n_tokens * dim);
		if (st != OK || !logits_out)
			goto done;
	}
	st = batch_run_post_ops(m, cache, s, bs, n_out, flash_attn, logits_out);

done:
	if (st != OK && logits_out)
		memset(logits_out, 0, (size_t)n_out * model_output_size(m) * sizeof(float));
	return st;
}

static status_code x_rows_write(buffer *x, const float *src, int n_floats) {
	if (buffer_is_host_resident(x)) {
		memcpy(buffer_f32(x), src, (size_t)n_floats * sizeof(float));
		return OK;
	}
	backend *owner = x->owner;
	if (!owner || !owner->buffer_write_f32)
		return ERR_UNSUPPORTED;
	return owner->buffer_write_f32(owner, x, src, n_floats);
}

static int pipe_stage_count(const part_plan *p) {
	return (p->n_nodes - 1) / 2;
}

static const part_node *pipe_stage(const part_plan *p, int stage) {
	return &p->nodes[2 * stage];
}

static bool pipe_has_posted_reads(const backend *be) {
	return backend_has_cap(be, BCAP_REMOTE) && be->buffer_read_f32_post && be->buffer_read_f32_wait;
}

static bool pipe_stage_usable(const part_plan *p, int stage) {
	const part_node *node = pipe_stage(p, stage);
	if (node->kind != PART_COMPUTE)
		return false;
	for (int other = 0; other < stage; other++)
		if (pipe_stage(p, other)->be == node->be)
			return false;
	return backend_has_cap(node->be, BCAP_IS_HOST) || node->be->buffer_read_f32;
}

int recipe_prefill_pipelinable(const model *m) {
	const part_plan *p = m->recipe ? m->recipe->part : NULL;
	if (!p || !model_mixed_backend_mode(m) || m->full_sequence || !recipe_is_decode_batchable(m))
		return 0;
	const arch_info *ai = m->arch_info;
	if (ai->is_moe || ai->hybrid_shortconv || ai->is_hybrid_recurrent || ai->is_kda || ai->is_mla)
		return 0;
	int n_stages = pipe_stage_count(p);
	if (n_stages < 2 || n_stages > PIPE_STAGES_MAX || p->n_nodes != 2 * n_stages + 1 ||
		p->n_carry < 1 || p->n_carry > PART_CARRY_MAX || pipe_stage(p, 0)->be != m->backend)
		return 0;
	bool remote = false;
	for (int stage = 0; stage < n_stages; stage++) {
		if (!pipe_stage_usable(p, stage))
			return 0;
		remote |= pipe_has_posted_reads(pipe_stage(p, stage)->be);
	}
	return remote;
}

typedef struct {
	model			*m;
	compute_scratch *s;
	kvcache			*cache;
	const int32_t	*tokens;
	int				 pos_start;
	int				 chunk;
	int				 n_tokens;
	int				 flash_attn;
	float			*carry[PIPE_STAGES_MAX][PART_CARRY_MAX];
} pipe_job;

typedef struct {
	int			   off;
	int			   n;
	const int32_t *tokens;
	row_desc	   rows;
} pipe_chunk;

static pipe_chunk pipe_chunk_of(const pipe_job *j, int k) {
	pipe_chunk c;
	c.off	 = k * j->chunk;
	c.n		 = MIN(j->chunk, j->n_tokens - c.off);
	c.tokens = j->tokens + c.off;
	c.rows	 = (row_desc){
		.n_rows = c.n, .pos_start = j->pos_start + c.off, .cache = j->cache, .last_only = 1};
	return c;
}

static batch_scratch *pipe_bind(const pipe_job *j, int k) {
	batch_scratch *bs  = batch_scratch_prepare(j->m, j->s, j->chunk);
	bs->ple_cur		   = k % pipe_stage_count(j->m->recipe->part);
	bs->ple_force_host = 1;
	return bs;
}

static status_code pipe_embed(const pipe_job *j, int k) {
	pipe_chunk			c  = pipe_chunk_of(j, k);
	model			   *m  = j->m;
	const model_recipe *r  = m->recipe;
	batch_scratch	   *bs = pipe_bind(j, k);
	bs->tokens			   = c.tokens;
	status_code st = embd_fill_rows(m->backend, &m->tok_embd.buf, m->tok_embd.type, c.tokens,
									&bs->pair[r->embd_slot].b, c.n, m->dim,
									m->arch_info->has_scale_embeddings ? m->dim_sqrt : 1.0f);
	if (st != OK)
		return st;
	return exec_outer_schedule(r->exec, &r->exec->pre, OP_EMBD_LOOKUP, OP_SCALE_EMBEDDINGS, m,
							   j->cache, j->s, bs, c.rows.pos_start, c.n, j->flash_attn, NULL);
}

static status_code pipe_capture(const pipe_job *j, int stage, int k) {
	pipe_chunk		 c	= pipe_chunk_of(j, k);
	const part_plan *p	= j->m->recipe->part;
	backend			*be = pipe_stage(p, stage)->be;
	pipe_bind(j, k);
	batch_scratch *from = part_scratch(j->m, j->s, be);
	if (!from)
		return ERR_UNSUPPORTED;
	const buffer *slots[PART_CARRY_MAX]	 = {NULL};
	int			  floats[PART_CARRY_MAX] = {0};
	for (int i = 0; i < p->n_carry; i++) {
		slots[i]  = batch_slot(from, p->carry[i].slot);
		floats[i] = c.n * p->carry[i].row_elems;
	}
	if (pipe_has_posted_reads(be))
		return be->buffer_read_f32_post(be, slots[0], floats[0], slots[1], floats[1]);
	if (!backend_has_cap(be, BCAP_IS_HOST))
		ensure_sync(be);
	for (int i = 0; i < p->n_carry; i++) {
		if (buffer_is_host_resident(slots[i])) {
			memcpy(j->carry[stage][i], buffer_f32(slots[i]), (size_t)floats[i] * sizeof(float));
			continue;
		}
		status_code st = be->buffer_read_f32(be, slots[i], j->carry[stage][i], floats[i]);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code pipe_collect(const pipe_job *j, int stage) {
	const part_plan *p	= j->m->recipe->part;
	backend			*be = pipe_stage(p, stage)->be;
	if (!pipe_has_posted_reads(be))
		return OK;
	return be->buffer_read_f32_wait(be, j->carry[stage][0],
									p->n_carry > 1 ? j->carry[stage][1] : NULL);
}

static status_code pipe_deliver(const pipe_job *j, int stage, const backend *to_be, int k) {
	pipe_chunk		 c	= pipe_chunk_of(j, k);
	const part_plan *p	= j->m->recipe->part;
	status_code		 st = pipe_collect(j, stage);
	if (st != OK)
		return st;
	pipe_bind(j, k);
	batch_scratch *to = part_scratch(j->m, j->s, to_be);
	if (!to)
		return ERR_UNSUPPORTED;
	for (int i = 0; i < p->n_carry; i++) {
		st = x_rows_write(batch_slot(to, p->carry[i].slot), j->carry[stage][i],
						  c.n * p->carry[i].row_elems);
		if (st != OK)
			return st;
	}
	to->tokens = c.tokens;
	return OK;
}

static status_code pipe_compute(const pipe_job *j, int stage, int k) {
	pipe_chunk		 c	= pipe_chunk_of(j, k);
	const part_plan *p	= j->m->recipe->part;
	status_code		 st = OK;
	if (stage == 0)
		st = pipe_embed(j, k);
	else
		pipe_bind(j, k);
	if (st == OK)
		st = part_run_layers(j->m, j->s, &c.rows, pipe_stage(p, stage), c.tokens, j->flash_attn);
	if (st == OK)
		st = pipe_capture(j, stage, k);
	return st;
}

static status_code pipe_logits(const pipe_job *j, int k, float *logits_out) {
	pipe_chunk		 c	= pipe_chunk_of(j, k);
	model			*m	= j->m;
	const part_plan *p	= m->recipe->part;
	status_code		 st = pipe_deliver(j, pipe_stage_count(p) - 1, m->backend, k);
	if (st == OK)
		st = part_run_gather(m, j->s, p, &p->nodes[p->n_nodes - 1], &c.rows);
	if (st == OK)
		st = batch_run_post_ops(m, j->cache, j->s, j->s->bs, rows_n_logit_rows(&c.rows),
								j->flash_attn, logits_out);
	return st;
}

typedef struct {
	const part_node *node;
	int				 stage, k;
	pipe_chunk		 chunk;
	layer_run		 run;
	layer_cursor	 cursor;
} pipe_lane;

static batch_scratch *pipe_lane_bind(const pipe_job *j, const pipe_lane *lane) {
	pipe_bind(j, lane->k);
	batch_scratch *bs = part_scratch(j->m, j->s, lane->node->be);
	if (bs)
		bs->tokens = lane->chunk.tokens;
	return bs;
}

static status_code pipe_lane_open(const pipe_job *j, pipe_lane *lane) {
	if (lane->stage == 0) {
		status_code st = pipe_embed(j, lane->k);
		if (st != OK)
			return st;
	}
	batch_scratch *bs = pipe_lane_bind(j, lane);
	if (!bs)
		return ERR_UNSUPPORTED;
	lane->run = (layer_run){.m			= j->m,
							.rows		= lane->chunk.rows,
							.s			= j->s,
							.bs			= bs,
							.flash_attn = j->flash_attn,
							.graphs		= j->m->recipe->graphs,
							.plan		= j->m->recipe->exec};
	if (lane->node->be->begin_batch)
		lane->node->be->begin_batch(lane->node->be);
	return OK;
}

static status_code pipe_lanes_layer(const pipe_job *j, pipe_lane *lanes, int n_lanes, int depth) {
	ffn_request requests[SHARD_MAX_DEVICES];
	pipe_lane  *paused[SHARD_MAX_DEVICES];
	int			n_paused = 0;
	for (int i = 0; i < n_lanes; i++) {
		pipe_lane *lane = &lanes[i];
		if (depth >= lane->node->n_layers)
			continue;
		pipe_lane_bind(j, lane);
		lane->run.li   = lane->node->first_layer + depth;
		lane->cursor   = (layer_cursor){0};
		status_code st = layer_run_resume(&lane->run, &lane->cursor, true);
		if (st != OK)
			return st;
		if (!lane->cursor.paused_at)
			continue;
		requests[n_paused] =
			(ffn_request){.li		  = lane->run.li,
						  .rows		  = lane->chunk.n,
						  .activation = lane->cursor.paused_at->u.matmul_ffn_down.activation,
						  .owner	  = lane->node->be,
						  .x		  = *batch_slot(lane->run.bs, lane->cursor.paused_at->in[0]),
						  .y		  = *batch_slot(lane->run.bs, lane->cursor.paused_at->out)};
		bool direct;
		st = ffn_shard_start(j->m->ffn_shard, &requests[n_paused], &direct);
		if (st == OK && direct)
			st = layer_run_resume(&lane->run, &lane->cursor, false);
		if (st != OK)
			return st;
		if (!direct)
			paused[n_paused++] = lane;
	}
	if (!n_paused)
		return OK;
	status_code st = ffn_shard_forward(j->m->ffn_shard, requests, n_paused);
	for (int i = 0; st == OK && i < n_paused; i++) {
		pipe_lane_bind(j, paused[i]);
		st = layer_run_resume(&paused[i]->run, &paused[i]->cursor, false);
	}
	return st;
}

static status_code pipe_compute_lockstep(const pipe_job *j, int tick, int n_chunks) {
	const part_plan *p		  = j->m->recipe->part;
	int				 n_stages = pipe_stage_count(p);
	pipe_lane		 lanes[SHARD_MAX_DEVICES];
	int				 n_lanes = 0, depth = 0;
	for (int on_host = 0; on_host <= 1; on_host++)
		for (int stage = 0; stage < n_stages && n_lanes < SHARD_MAX_DEVICES; stage++) {
			const part_node *node	 = pipe_stage(p, stage);
			bool			 is_host = backend_has_cap(node->be, BCAP_IS_HOST);
			if (is_host != on_host || tick < stage || tick - stage >= n_chunks)
				continue;
			lanes[n_lanes++] = (pipe_lane){.node  = node,
										   .stage = stage,
										   .k	  = tick - stage,
										   .chunk = pipe_chunk_of(j, tick - stage)};
			depth			 = MAX(depth, node->n_layers);
		}
	status_code st = OK;
	for (int i = 0; st == OK && i < n_lanes; i++)
		st = pipe_lane_open(j, &lanes[i]);
	for (int layer = 0; st == OK && layer < depth; layer++)
		st = pipe_lanes_layer(j, lanes, n_lanes, layer);
	for (int i = 0; st == OK && i < n_lanes; i++) {
		if (lanes[i].node->be->end_batch)
			lanes[i].node->be->end_batch(lanes[i].node->be);
		st = pipe_capture(j, lanes[i].stage, lanes[i].k);
	}
	return st;
}

static status_code pipe_tick(const pipe_job *j, int tick, int n_chunks) {
	const part_plan *p		  = j->m->recipe->part;
	int				 n_stages = pipe_stage_count(p);
	status_code		 st		  = OK;
	int				 previous = tick - n_stages;
	if (previous >= 0 && previous < n_chunks)
		st = pipe_collect(j, n_stages - 1);
	for (int stage = n_stages - 1; st == OK && stage > 0; stage--)
		if (tick >= stage && tick - stage < n_chunks)
			st = pipe_deliver(j, stage - 1, pipe_stage(p, stage)->be, tick - stage);
	if (st == OK && j->m->ffn_shard)
		return pipe_compute_lockstep(j, tick, n_chunks);
	for (int on_host = 0; on_host <= 1; on_host++)
		for (int stage = 0; st == OK && stage < n_stages; stage++) {
			bool is_host = backend_has_cap(pipe_stage(p, stage)->be, BCAP_IS_HOST);
			if (is_host == on_host && tick >= stage && tick - stage < n_chunks)
				st = pipe_compute(j, stage, tick - stage);
		}
	return st;
}

status_code compute_prefill_pipelined_recipe(struct model *m, struct kvcache *cache,
											 struct compute_scratch *s, const int32_t *tokens,
											 int n_tokens, int pos_start, int chunk, int flash_attn,
											 float *logits_out, prefill_chunk_cb done, void *ud) {
	if (n_tokens < 1)
		return OK;
	if (chunk < 1 || !recipe_prefill_pipelinable(m))
		return ERR_UNSUPPORTED;
	status_code st = compute_scratch_ensure_mirror(s, m);
	if (st != OK)
		return st;
	const part_plan *p		  = m->recipe->part;
	pipe_job		 j		  = {.m			 = m,
								 .s			 = s,
								 .cache		 = cache,
								 .tokens	 = tokens,
								 .pos_start	 = pos_start,
								 .chunk		 = chunk,
								 .n_tokens	 = n_tokens,
								 .flash_attn = flash_attn};
	int				 n_stages = pipe_stage_count(p);
	int				 n_chunks = (n_tokens + chunk - 1) / chunk;
	for (int stage = 0; stage < n_stages; stage++)
		for (int i = 0; i < p->n_carry; i++)
			j.carry[stage][i] =
				xnew(float, (size_t)MIN(chunk, n_tokens) * (size_t)p->carry[i].row_elems);

	for (int tick = 0; st == OK && tick < n_chunks + n_stages - 1; tick++) {
		st	  = pipe_tick(&j, tick, n_chunks);
		int k = tick - (n_stages - 1);
		if (st != OK || k < 0)
			continue;
		if (k + 1 == n_chunks)
			st = pipe_logits(&j, k, logits_out);
		if (st == OK && done) {
			pipe_chunk c = pipe_chunk_of(&j, k);
			st			 = done(ud, c.off, c.n);
		}
	}

	batch_scratch_prepare(m, s, 1)->ple_force_host = 0;

	for (int stage = 0; stage < n_stages; stage++)
		for (int i = 0; i < p->n_carry; i++)
			xfree(j.carry[stage][i]);
	if (st != OK && logits_out)
		memset(logits_out, 0, (size_t)model_output_size(m) * sizeof(float));
	return st;
}

int recipe_is_decode_batchable(const model *m) {
	return m->recipe && backend_supports_batch_ops(m);
}

status_code compute_forward_decode_batch_recipe(struct model *m, struct kvcache **caches,
												struct compute_scratch *s, const int32_t *tokens,
												const int *positions, const uint8_t *needs_logits,
												int n_seqs, int flash_attn, float *logits_out) {
	row_desc rows = {.n_rows	   = n_seqs,
					 .pos_start	   = positions[0],
					 .pos		   = positions,
					 .cache		   = caches[0],
					 .caches	   = caches,
					 .needs_logits = needs_logits};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, logits_out, NULL);
}

status_code compute_forward_segments_recipe(struct model *m, struct kvcache **caches,
											struct compute_scratch *s, const int32_t *tokens,
											const int *seg_rows, const int *seg_pos, int n_segs,
											int flash_attn, float *logits_out) {
	if (n_segs < 1)
		return OK;
	if (!m->arch_info->hybrid_shortconv || m->arch_info->is_kda || m->arch_info->is_mla ||
		m->full_sequence || model_mixed_backend_mode(m) ||
		(m->recipe && m->recipe->has_sliding_layers))
		return ERR_UNSUPPORTED;
	int total = 0;
	for (int i = 0; i < n_segs; i++) {
		if (seg_rows[i] < 1)
			return ERR_INVALID_ARG;
		total += seg_rows[i];
	}
	uint8_t *needs_logits = xcalloc((size_t)total, 1);
	int		 row		  = 0;
	for (int i = 0; i < n_segs; i++) {
		row += seg_rows[i];
		needs_logits[row - 1] = 1;
	}
	row_desc	rows = {.n_rows		  = total,
						.pos_start	  = seg_pos[0],
						.cache		  = caches[0],
						.caches		  = caches,
						.needs_logits = needs_logits,
						.seg_rows	  = seg_rows,
						.seg_pos	  = seg_pos,
						.n_segs		  = n_segs};
	status_code st	 = compute_forward_rows(m, &rows, s, tokens, flash_attn, logits_out, NULL);
	xfree(needs_logits);
	return st;
}

status_code compute_forward_batch_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int pos_start, int flash_attn,
										 float *logits_out) {
	if (n_tokens < 1)
		return OK;
	row_desc rows = {.n_rows = n_tokens, .pos_start = pos_start, .cache = cache, .last_only = 1};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, logits_out, NULL);
}

status_code compute_forward_traced_recipe(struct model *m, struct kvcache *cache,
										  struct compute_scratch *s, int token, int pos,
										  int flash_attn, const recipe_op_gate *gate,
										  float *logits_out) {
	row_desc rows = {
		.n_rows = 1, .pos_start = pos, .cache = cache, .last_only = 1, .op_gate = gate};
	return compute_forward_rows(m, &rows, s, &token, flash_attn, logits_out, NULL);
}

status_code compute_forward_batch_traced_recipe(struct model *m, struct kvcache *cache,
												struct compute_scratch *s, const int32_t *tokens,
												int n_tokens, int pos_start, int flash_attn,
												const recipe_op_gate *gate, float *logits_out) {
	row_desc rows = {.n_rows	= n_tokens,
					 .pos_start = pos_start,
					 .cache		= cache,
					 .last_only = 1,
					 .op_gate	= gate};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, logits_out, NULL);
}

status_code compute_forward_batch_ex_recipe(struct model *m, struct kvcache *cache,
											struct compute_scratch *s, const int32_t *tokens,
											int n_tokens, int pos_start, int flash_attn,
											const float *x_in, bool all_logits, float *logits_out,
											float *hidden_out) {
	if (n_tokens < 1)
		return OK;
	row_desc rows = {.n_rows	= n_tokens,
					 .pos_start = pos_start,
					 .cache		= cache,
					 .last_only = all_logits ? 0 : 1,
					 .x_in		= x_in};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, logits_out, hidden_out);
}

status_code compute_hidden_states_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int flash_attn, float *hidden_out) {
	row_desc rows = {.n_rows = n_tokens, .pos_start = 0, .cache = cache};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, NULL, hidden_out);
}

typedef struct {
	const char *name;
	size_t		off;
} df_req;

#define DF_REQ(f) {#f, offsetof(backend, f)}

static buffer df_value_buffer(const cg_exec *x, int v) {
	const cg_value *val = &x->graph->g->values[v];
	if (val->alias_of != CG_NONE)
		return df_value_buffer(x, val->alias_of);
	if (val->view_of != CG_NONE) {
		buffer parent = df_value_buffer(x, val->view_of);
		return buffer_slice(&parent, val->view_offset * sizeof(float), val->elems * sizeof(float));
	}
	if (val->external == CG_EXT_LAYER)
		return buffer_slice(&x->args->layer_ext[val->bind],
							(size_t)x->layer * val->layer_stride * sizeof(float),
							val->elems * sizeof(float));
	return buffer_slice(&x->arena->buf, x->plan->layout.offset[v] * sizeof(float),
						val->elems * sizeof(float));
}

static buffer df_in_buffer(const cg_exec *x, const cg_node *n, int i) {
	return df_value_buffer(x, n->in[i]);
}

static const cg_param *df_node_param(const cg_exec *x, const cg_node *n) {
	return cg_builder_param(x->graph, n->param, x->layer);
}

static status_code df_run_matmul(const cg_exec *x, const cg_node *n) {
	buffer		  in = df_in_buffer(x, n, 0), out = df_value_buffer(x, n->out[0]);
	const weight *w = df_node_param(x, n)->mat;
	return x->be->matmul_batch(x->be, &w->buf, w->type, &in, &out, n->params.df_matmul.n,
							   n->params.df_matmul.k, n->params.df_matmul.rows);
}

static status_code df_run_conv(const cg_exec *x, const cg_node *n) {
	buffer		in = df_in_buffer(x, n, 0), out = df_value_buffer(x, n->out[0]);
	conv_layer *c = (conv_layer *)df_node_param(x, n)->conv;
	return conv_forward(x->be, c, &in, &out, n->params.df_conv.height, n->params.df_conv.width,
						n->params.df_conv.shift);
}

static status_code df_run_rmsnorm(const cg_exec *x, const cg_node *n) {
	buffer in = df_in_buffer(x, n, 0), out = df_value_buffer(x, n->out[0]);
	return x->be->rmsnorm_batch(x->be, &in, df_node_param(x, n)->vec, &out, n->params.df_norm.dim,
								n->params.df_norm.eps, n->params.df_norm.rows);
}

static status_code df_run_rmsnorm_per_head(const cg_exec *x, const cg_node *n) {
	buffer in = df_in_buffer(x, n, 0), out = df_value_buffer(x, n->out[0]);
	return x->be->rmsnorm_per_head_batch(
		x->be, &in, df_node_param(x, n)->vec, &out, n->params.df_head_norm.heads,
		n->params.df_head_norm.head_dim, n->params.df_head_norm.eps, n->params.df_head_norm.rows);
}

static status_code df_run_layernorm_modulate(const cg_exec *x, const cg_node *n) {
	buffer in = df_in_buffer(x, n, 0), scale = df_in_buffer(x, n, 1),
		   out = df_value_buffer(x, n->out[0]);
	return x->be->layernorm_modulate(x->be, &in, &scale, &out, n->params.df_norm.rows,
									 n->params.df_norm.dim, n->params.df_norm.eps);
}

static status_code df_run_add(const cg_exec *x, const cg_node *n) {
	buffer acc = df_value_buffer(x, n->out[0]), addend = df_in_buffer(x, n, 1);
	return x->be->add_batch(x->be, &acc, &addend, n->params.df_add.dim, n->params.df_add.rows);
}

static status_code df_run_gated_add(const cg_exec *x, const cg_node *n) {
	buffer acc = df_value_buffer(x, n->out[0]), addend = df_in_buffer(x, n, 1),
		   gate = df_in_buffer(x, n, 2);
	return x->be->gated_add(x->be, &acc, &addend, &gate, n->params.df_add.rows,
							n->params.df_add.dim);
}

static status_code df_run_activate(const cg_exec *x, const cg_node *n) {
	buffer io = df_value_buffer(x, n->out[0]);
	return x->be->activate(x->be, &io, n->params.df_activate.n, n->params.df_activate.activation);
}

static status_code df_run_ffn_activate(const cg_exec *x, const cg_node *n) {
	buffer gate = df_in_buffer(x, n, 0), up = df_in_buffer(x, n, 1),
		   out = df_value_buffer(x, n->out[0]);
	return x->be->ffn_activate_batch(x->be, &gate, &up, &out, n->params.df_ffn.inter,
									 n->params.df_ffn.activation, n->params.df_ffn.rows);
}

static status_code df_run_rope_table(const cg_exec *x, const cg_node *n) {
	buffer io = df_value_buffer(x, n->out[0]), table = df_in_buffer(x, n, 1);
	return x->be->rope_table(x->be, &io, &table, n->params.df_rope.rows, n->params.df_rope.heads,
							 n->params.df_rope.head_dim);
}

static status_code df_run_attention(const cg_exec *x, const cg_node *n) {
	buffer q = df_in_buffer(x, n, 0), k0 = df_in_buffer(x, n, 1), v0 = df_in_buffer(x, n, 2);
	buffer out = df_value_buffer(x, n->out[0]), k1 = {0}, v1 = {0};
	const df_attention_dims *a = &n->params.df_attention;
	dense_attention_desc	 d = {.q		= &q,
								  .k0		= &k0,
								  .v0		= &v0,
								  .out		= &out,
								  .n_q		= a->n_q,
								  .n_heads	= a->n_heads,
								  .head_dim = a->head_dim,
								  .n0		= a->n0,
								  .n1		= a->n1,
								  .causal	= a->causal};
	if (n->n_in > 3) {
		k1	 = df_in_buffer(x, n, 3);
		v1	 = df_in_buffer(x, n, 4);
		d.k1 = &k1;
		d.v1 = &v1;
	}
	return x->be->attention_dense(x->be, &d);
}

static status_code df_run_upsample_shortcut_add(const cg_exec *x, const cg_node *n) {
	buffer					in = df_in_buffer(x, n, 0), out = df_value_buffer(x, n->out[0]);
	const df_upsample_dims *u = &n->params.df_upsample;
	upsample_shortcut_desc	d = {.in		   = &in,
								 .out		   = &out,
								 .height	   = u->height,
								 .width		   = u->width,
								 .in_channels  = u->in_channels,
								 .out_channels = u->out_channels,
								 .repeats	   = u->repeats,
								 .frames_up	   = u->frames_up,
								 .factor	   = u->factor};
	return x->be->upsample_shortcut_add(x->be, &d);
}

static const cg_node_handler G_DF_HANDLERS[OP_KIND_COUNT] = {
	[OP_DF_MATMUL]				  = df_run_matmul,
	[OP_DF_CONV]				  = df_run_conv,
	[OP_DF_RMSNORM]				  = df_run_rmsnorm,
	[OP_DF_RMSNORM_PER_HEAD]	  = df_run_rmsnorm_per_head,
	[OP_DF_LAYERNORM_MODULATE]	  = df_run_layernorm_modulate,
	[OP_DF_ADD]					  = df_run_add,
	[OP_DF_GATED_ADD]			  = df_run_gated_add,
	[OP_DF_ACTIVATE]			  = df_run_activate,
	[OP_DF_FFN_ACTIVATE]		  = df_run_ffn_activate,
	[OP_DF_ROPE_TABLE]			  = df_run_rope_table,
	[OP_DF_ATTENTION]			  = df_run_attention,
	[OP_DF_UPSAMPLE_SHORTCUT_ADD] = df_run_upsample_shortcut_add,
};

cg_node_handler cg_node_handler_for(op_kind kind) {
	return kind >= 0 && kind < OP_KIND_COUNT ? G_DF_HANDLERS[kind] : NULL;
}

bool cg_backend_supported(backend *be) {
	static const df_req runtime[] = {DF_REQ(buffer_alloc_scratch), DF_REQ(buffer_write_f32),
									 DF_REQ(buffer_read_f32)};
	bool				ok		  = true;
	for (size_t i = 0; i < ARRAY_LEN(runtime); i++)
		if (!*(void **)((char *)be + runtime[i].off)) {
			ERROR("backend '%s' does not implement '%s'", be->name, runtime[i].name);
			ok = false;
		}
	for (op_kind k = OP_DF_FIRST; k <= OP_DF_LAST; k++) {
		const char *missing = recipe_op_missing_fn(be, k);
		if (missing) {
			ERROR("backend '%s' does not implement '%s' (needed by %s)", be->name, missing,
				  recipe_op_name(k));
			ok = false;
		}
	}
	return ok;
}

status_code cg_backend_open(const char *spec, backend **out) {
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 index = 0;
	if (backend_parse_device(spec, name, sizeof(name), &index) != 0) {
		ERROR("invalid device spec '%s' (expected <backend><n>, e.g. vulkan0)", spec);
		return ERR_INVALID_ARG;
	}
	status_code s = backend_create(name, index, out);
	if (s != OK) {
		ERROR("failed to initialize device '%s'", spec);
		return s;
	}
	if (!cg_backend_supported(*out))
		return ERR_UNSUPPORTED;
	backend_host_use(*out);
	return OK;
}

static status_code df_arena_reserve(backend *be, cg_arena *a, size_t floats) {
	if (floats <= a->floats)
		return OK;
	cg_arena_free(a);
	status_code s = buffer_alloc_f32(be, floats, &a->buf);
	if (s == OK)
		a->floats = floats;
	return s;
}

void cg_arena_free(cg_arena *a) {
	buffer_release(&a->buf);
	a->floats = 0;
}

static status_code df_upload_inputs(const cg_exec *x) {
	for (int v = 0; v < x->graph->g->n_values; v++) {
		const cg_value *val = &x->graph->g->values[v];
		if (val->external != CG_EXT_HOST_INPUT || x->plan->layout.offset[v] == CG_NO_OFFSET)
			continue;
		const float *host = x->args->host_in[val->bind];
		if (!host) {
			ERROR("%s: input %d not bound", x->plan->label, val->bind);
			return ERR_INVALID_ARG;
		}
		buffer		b = df_value_buffer(x, v);
		status_code s = x->be->buffer_write_f32(x->be, &b, host, (int)val->elems);
		if (s != OK)
			return s;
	}
	return OK;
}

static status_code df_read_outputs(const cg_exec *x) {
	for (int o = 0; o < x->graph->n_outputs; o++) {
		const cg_output *out = &x->graph->outputs[o];
		float			*dst = x->args->host_out[out->bind];
		if (!dst) {
			ERROR("%s: output %d not bound", x->plan->label, out->bind);
			return ERR_INVALID_ARG;
		}
		buffer		b = df_value_buffer(x, out->value);
		status_code s =
			x->be->buffer_read_f32(x->be, &b, dst, (int)x->graph->g->values[out->value].elems);
		if (s != OK)
			return s;
	}
	return OK;
}

static status_code df_run_nodes(const cg_exec *x, int begin, int end) {
	for (int i = begin; i < end; i++) {
		const cg_node *n  = &x->graph->g->nodes[i];
		cg_node_step  *st = &x->plan->steps[i];
		uint64_t	   t0 = x->plan->profiling ? time_us() : 0;
		status_code	   s  = st->fn(x, n);
		if (x->plan->profiling) {
			st->us += time_us() - t0;
			st->calls++;
		}
		if (s != OK) {
			ERROR("%s: n%d %s failed (layer %d)", x->plan->label, i, recipe_op_name(n->kind),
				  x->layer);
			return s;
		}
	}
	return OK;
}

static bool df_layer_buffers_bound(const cg_exec_args *args, const cg_graph *c) {
	for (int v = 0; v < c->n_values; v++)
		if (c->values[v].external == CG_EXT_LAYER && !args->layer_ext[c->values[v].bind].owner)
			return false;
	return true;
}

status_code cg_graph_run(backend *be, cg_arena *arena, cg_plan *plan, const cg_exec_args *args) {
	const cg_graph *c = plan->graph->g;
	if (!df_layer_buffers_bound(args, c)) {
		ERROR("%s: layer-external buffer not bound", plan->label);
		return ERR_INVALID_ARG;
	}
	status_code s = df_arena_reserve(be, arena, plan->layout.arena_floats);
	cg_exec		x = {be, plan->graph, plan, arena, args, 0};
	if (s == OK)
		s = df_upload_inputs(&x);
	if (s == OK)
		s = df_run_nodes(&x, c->section_begin[CG_SECTION_PRE], c->section_begin[CG_SECTION_LAYER]);
	for (x.layer = 0; x.layer < plan->graph->n_layers && s == OK; x.layer++)
		s = df_run_nodes(&x, c->section_begin[CG_SECTION_LAYER], c->section_begin[CG_SECTION_POST]);
	x.layer = 0;
	if (s == OK)
		s = df_run_nodes(&x, c->section_begin[CG_SECTION_POST], c->section_begin[CG_SECTION_COUNT]);
	if (s == OK)
		s = df_read_outputs(&x);
	return s;
}

status_code compute_forward_sequence_recipe(model *m, compute_scratch *s, const int32_t *tokens,
											int n_tokens, const uint8_t *outputs, int token_type,
											int flash_attn, float *scores) {
	if (!m || !m->full_sequence || n_tokens < 1 || n_tokens > m->n_ctx)
		return ERR_INVALID_ARG;
	status_code st = compute_scratch_ensure(s, m, n_tokens);
	if (st != OK)
		return st;
	row_desc rows = {.n_rows = n_tokens, .needs_logits = outputs, .token_type = token_type};
	return compute_forward_rows(m, &rows, s, tokens, flash_attn, scores, NULL);
}

static status_code compute_prefill_range_impl(struct model *m, struct kvcache *cache,
											  struct compute_scratch *s, const int32_t *tokens,
											  int n_tokens, int pos_start, int flash_attn,
											  const recipe_layer_gate *gate,
											  const recipe_op_gate *op_gate, float *logits_out) {
	if (n_tokens < 1)
		return OK;
	if (!recipe_is_decode_batchable(m) || model_mixed_backend_mode(m))
		return ERR_UNSUPPORTED;
	const model_recipe *r = m->recipe;
	const part_plan	   *p = r->part;
	if (!p || p->n_nodes != 2 || p->nodes[0].kind != PART_COMPUTE)
		return ERR_UNSUPPORTED;

	row_desc	   rows = {.n_rows	  = n_tokens,
						   .pos_start = pos_start,
						   .cache	  = cache,
						   .last_only = 1,
						   .op_gate	  = op_gate};
	batch_scratch *bs	= batch_scratch_prepare(m, s, n_tokens);
	bs->tokens			= tokens;

	status_code st = embd_fill_rows(m->backend, &m->tok_embd.buf, m->tok_embd.type, tokens,
									&bs->pair[r->embd_slot].b, n_tokens, m->dim,
									m->arch_info->has_scale_embeddings ? m->dim_sqrt : 1.0f);
	if (st != OK)
		return st;
	st = exec_outer_schedule(r->exec, &r->exec->pre, OP_EMBD_LOOKUP, OP_SCALE_EMBEDDINGS, m, cache,
							 s, bs, pos_start, n_tokens, flash_attn, NULL);
	if (st != OK)
		return st;

	const part_node span = p->nodes[0];
	for (int li = span.first_layer; li < span.first_layer + span.n_layers; li++) {
		if (gate && gate->before) {
			st = gate->before(gate->ud, li);
			if (st != OK)
				return st;
		}
		part_node one	= span;
		one.first_layer = li;
		one.n_layers	= 1;
		st				= part_run_layers(m, s, &rows, &one, tokens, flash_attn);
		if (st != OK)
			return st;
		if (gate && gate->after) {
			st = gate->after(gate->ud, li);
			if (st != OK)
				return st;
		}
	}
	if (!logits_out)
		return OK;
	st = part_run_gather(m, s, p, &p->nodes[1], &rows);
	if (st != OK)
		return st;
	return batch_run_post_ops(m, cache, s, bs, rows_n_logit_rows(&rows), flash_attn, logits_out);
}
status_code compute_prefill_range_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int pos_start, int flash_attn,
										 const recipe_layer_gate *gate, float *logits_out) {
	return compute_prefill_range_impl(m, cache, s, tokens, n_tokens, pos_start, flash_attn, gate,
									  NULL, logits_out);
}

status_code compute_prefill_range_traced_recipe(struct model *m, struct kvcache *cache,
												struct compute_scratch *s, const int32_t *tokens,
												int n_tokens, int pos_start, int flash_attn,
												const recipe_layer_gate *gate,
												const recipe_op_gate *op_gate, float *logits_out) {
	return compute_prefill_range_impl(m, cache, s, tokens, n_tokens, pos_start, flash_attn, gate,
									  op_gate, logits_out);
}

status_code compute_logits_publish(struct model *m, struct compute_scratch *s,
								   const float *logits) {
	const model_recipe *r	  = m->recipe;
	const size_t		total = (size_t)model_output_size(m);
	bs_ensure_slot(s->bs, m->backend, r->logits_slot, total);
	buffer *dst = batch_slot(s->bs, r->logits_slot);
	return dst->owner->buffer_write_f32(dst->owner, dst, logits, total);
}
