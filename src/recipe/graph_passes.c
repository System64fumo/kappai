#include "recipe/graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*backend_pred)(const backend *be);

typedef struct {
	const cg_graph *g;
	uint8_t		   *coalesced;
	int			   *write_prefix;
	int			   *prev_touch;
} pass_index;

int graph_fuse_ffn_down(cg_graph *g, const cg_pass_ctx *ctx);
int graph_eliminate_redundant(cg_graph *g, const cg_pass_ctx *ctx);
int graph_fuse_add_norm(cg_graph *g, const cg_pass_ctx *ctx);
int graph_fuse_add_scale(cg_graph *g, const cg_pass_ctx *ctx);
int graph_fuse_matmul_residual_norm(cg_graph *g, const cg_pass_ctx *ctx);

static const graph_pass OPTIMIZE_PASSES[] = {
	{"fuse_output_scale", graph_fuse_output_scale},
	{"eliminate_redundant", graph_eliminate_redundant},
	{"fuse_gate_up_multi", graph_fuse_gate_up_multi},
	{"fuse_rmsnorm_matmul", graph_fuse_rmsnorm_matmul},
	{"fuse_add_norm", graph_fuse_add_norm},
	{"fuse_add_scale", graph_fuse_add_scale},
	{"coalesce_matmul_runs", graph_coalesce_matmul_runs},
	{"fuse_ffn_down", graph_fuse_ffn_down},
	{"fuse_rmsnorm_add_norm", graph_fuse_rmsnorm_add_norm},
	{"fuse_matmul_residual", graph_fuse_matmul_residual},
	{"fuse_matmul_residual_norm", graph_fuse_matmul_residual_norm},
	{"fuse_attn_gate_matmul", graph_fuse_attn_gate_matmul},
};

enum { N_PASSES = ARRAY_LEN(OPTIMIZE_PASSES) };

static void graph_compact(cg_graph *g) {
	int *remap = xmalloc((size_t)g->n_nodes * sizeof(int));
	int	 kept  = 0;
	int	 begin[CG_SECTION_COUNT + 1];
	for (int s = 0; s < CG_SECTION_COUNT; s++) {
		begin[s] = kept;
		for (int i = g->section_begin[s]; i < g->section_begin[s + 1]; i++) {
			if (g->nodes[i].kind == OP_NONE) {
				remap[i] = CG_NONE;
				continue;
			}
			remap[i]		 = kept;
			g->nodes[kept++] = g->nodes[i];
		}
	}
	begin[CG_SECTION_COUNT] = kept;
	memcpy(g->section_begin, begin, sizeof(begin));
	for (int v = 0; v < g->n_values; v++)
		if (g->values[v].producer != CG_NONE)
			g->values[v].producer = remap[g->values[v].producer];
	for (int i = 0; i < kept; i++)
		for (int k = 0; k < CG_STATE_SLOTS; k++)
			if (g->nodes[i].state_dep[k] != CG_NONE)
				g->nodes[i].state_dep[k] = remap[g->nodes[i].state_dep[k]];
	g->n_nodes = kept;
	graph_index_consumers(g);
	xfree(remap);
}

static int graph_remove_dead_nodes(cg_graph *g) {
	uint8_t *live  = xcalloc((size_t)g->n_nodes, 1);
	int		*stack = xmalloc((size_t)g->n_nodes * sizeof(int));
	int		 top   = 0;

	for (int v = 0; v < g->n_values; v++)
		g->values[v].n_uses = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind == OP_NONE)
			continue;
		for (int j = 0; j < n->n_in; j++)
			g->values[n->in[j]].n_uses++;
	}

	for (int c = 0; c < g->n_carry; c++) {
		int producer = g->values[g->carry[c].out].producer;
		if (producer != CG_NONE && g->nodes[producer].kind != OP_NONE && !live[producer]) {
			live[producer] = 1;
			stack[top++]   = producer;
		}
	}
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind == OP_NONE || live[i])
			continue;
		int sink = 1;
		for (int j = 0; j < n->n_out && sink; j++)
			sink = g->values[n->out[j]].n_uses == 0;
		if (!n->state_writes && !sink)
			continue;
		live[i]		 = 1;
		stack[top++] = i;
	}

	while (top > 0) {
		int i = stack[--top];
		for (int j = 0; j < g->nodes[i].n_in; j++) {
			int producer = g->values[g->nodes[i].in[j]].producer;
			if (producer == CG_NONE || g->nodes[producer].kind == OP_NONE || live[producer])
				continue;
			live[producer] = 1;
			stack[top++]   = producer;
		}
	}

	int removed = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind == OP_NONE || live[i] || n->coalesce_run_len > 1)
			continue;
		n->kind = OP_NONE;
		removed++;
	}

	for (int v = 0; v < g->n_values; v++)
		g->values[v].n_uses = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind == OP_NONE)
			continue;
		for (int j = 0; j < n->n_in; j++)
			g->values[n->in[j]].n_uses++;
	}

	xfree(stack);
	xfree(live);
	return removed;
}

static int pass_removes_nodes(const graph_pass *pass) {
	return pass->name && strncmp(pass->name, "fuse_", 5) == 0;
}

int graph_run_passes(cg_graph *g, const graph_pass *passes, int n_passes, const cg_pass_ctx *ctx,
					 int *per_pass) {
	if (g->frozen) {
		ERROR("graph: passes cannot run on a frozen graph");
		return 0;
	}
	int total = 0;
	for (int i = 0; i < n_passes; i++) {
		int changed = passes[i].run(g, ctx);
		if (changed == 0)
			continue;
		int removed = pass_removes_nodes(&passes[i]) ? graph_remove_dead_nodes(g) : 0;
		if (per_pass)
			per_pass[i] += changed + removed;
		total += changed + removed;
	}
	if (total > 0) {
		graph_compact(g);
#ifdef KAPPAI_DEBUG
		graph_validate(g);
#endif
	}
	return total;
}

static int has_matmul_residual(const backend *be) {
	return backend_has_cap(be, BCAP_MATMUL_RESIDUAL);
}

static int has_multi_matmul(const backend *be) {
	return backend_has_cap(be, BCAP_MULTI_MATMUL);
}

static int supports_coalescing(const backend *be) {
	return be->matmul_multi_batch != NULL || backend_has_cap(be, BCAP_MATMUL_QONLY);
}

static int has_add_norm(const backend *be) {
	return be->rmsnorm_add_norm_batch != NULL;
}

static int has_preadd_norm(const backend *be) {
	return be->rmsnorm_preadd_batch != NULL;
}

static int has_norm_matmul(const backend *be) {
	return backend_has_cap(be, BCAP_RMSNORM_MATMUL) && be->rmsnorm_matmul_batch != NULL;
}

static int has_matmul_gate(const backend *be) {
	return backend_has_cap(be, BCAP_MATMUL_GATE) && be->matmul_gate_batch != NULL;
}

static int pass_backends_ok(const cg_pass_ctx *ctx, cg_section section, backend_pred pred) {
	if (!ctx || !ctx->m)
		return 1;
	const struct model *m = ctx->m;
	if (section != CG_SECTION_LAYER || !m->mixed_backend_mode)
		return !m->backend || pred(m->backend);
	int first = ctx->layer >= 0 ? ctx->layer : 0;
	int last  = ctx->layer >= 0 ? ctx->layer + 1 : m->n_layers;
	for (int li = first; li < last; li++) {
		backend *be = model_layer_backend(m, li);
		if (be && !pred(be))
			return 0;
	}
	return 1;
}

static int value_is_carry_out(const cg_graph *g, int value) {
	for (int i = 0; i < g->n_carry; i++)
		if (g->carry[i].out == value)
			return 1;
	return 0;
}

static void pass_index_build(pass_index *pi, const cg_graph *g, int want_coalesced, int want_writes,
							 int want_touch) {
	memset(pi, 0, sizeof(*pi));
	pi->g = g;
	if (want_coalesced) {
		pi->coalesced = xcalloc((size_t)g->n_nodes + 1, sizeof(uint8_t));
		for (int i = 0; i < g->n_nodes; i++) {
			const cg_node *head = &g->nodes[i];
			if (head->kind != OP_MATMUL || head->coalesce_run_len <= 1)
				continue;
			int begin = head->recipe_index;
			int end	  = begin + head->coalesce_run_len;
			for (int j = 0; j < g->n_nodes; j++)
				if (g->nodes[j].recipe_index >= begin && g->nodes[j].recipe_index < end)
					pi->coalesced[j] = 1;
		}
	}
	if (want_writes) {
		size_t count	 = ((size_t)g->n_nodes + 1) * RECIPE_SLOT_MAX;
		pi->write_prefix = xcalloc(count, sizeof(int));
		for (int i = 0; i < g->n_nodes; i++) {
			int *cur  = &pi->write_prefix[(size_t)(i + 1) * RECIPE_SLOT_MAX];
			int *prev = &pi->write_prefix[(size_t)i * RECIPE_SLOT_MAX];
			memcpy(cur, prev, RECIPE_SLOT_MAX * sizeof(int));
			for (int o = 0; o < g->nodes[i].n_out; o++)
				cur[g->values[g->nodes[i].out[o]].slot]++;
		}
	}
	if (want_touch) {
		size_t count   = (size_t)g->n_nodes * RECIPE_SLOT_MAX;
		pi->prev_touch = xmalloc(count * sizeof(int));
		int last[RECIPE_SLOT_MAX];
		for (int slot = 0; slot < RECIPE_SLOT_MAX; slot++)
			last[slot] = -1;
		for (int i = 0; i < g->n_nodes; i++) {
			int *row = &pi->prev_touch[(size_t)i * RECIPE_SLOT_MAX];
			memcpy(row, last, RECIPE_SLOT_MAX * sizeof(int));
			if (g->nodes[i].kind == OP_NONE)
				continue;
			for (int j = 0; j < g->nodes[i].n_in + g->nodes[i].n_out; j++) {
				int v = j < g->nodes[i].n_in ? g->nodes[i].in[j]
											 : g->nodes[i].out[j - g->nodes[i].n_in];
				last[g->values[v].slot] = i;
			}
		}
	}
}

static void pass_index_free(pass_index *pi) {
	xfree(pi->coalesced);
	xfree(pi->write_prefix);
	xfree(pi->prev_touch);
	memset(pi, 0, sizeof(*pi));
}

static int in_coalesced_run(const pass_index *pi, int node) {
	return pi->coalesced && node >= 0 && node < pi->g->n_nodes && pi->coalesced[node];
}

static int writes_slot_between(const pass_index *pi, int first, int last, uint8_t slot) {
	if (!pi->write_prefix || last <= first + 1)
		return 0;
	int *prefix = pi->write_prefix;
	return prefix[(size_t)last * RECIPE_SLOT_MAX + slot] >
		   prefix[(size_t)(first + 1) * RECIPE_SLOT_MAX + slot];
}

static int try_fuse_matmul_residual(cg_graph *g, const pass_index *pi, int add_index) {
	cg_node *add = &g->nodes[add_index];
	if (add->kind != OP_ADD || add->section != CG_SECTION_LAYER || add->n_in != 2 ||
		add->n_out != 1)
		return 0;
	int		  y		   = add->in[CG_ADD_ADDEND];
	cg_value *yv	   = &g->values[y];
	int		  mm_index = yv->producer;
	if (mm_index == CG_NONE || yv->n_uses != 1 || yv->loop_carried || value_is_carry_out(g, y))
		return 0;
	cg_node *mm = &g->nodes[mm_index];
	if (mm->kind != OP_MATMUL || mm->section != add->section || mm->n_in != 1 || mm->n_out != 1)
		return 0;
	if (in_coalesced_run(pi, mm_index))
		return 0;
	int input = mm->in[0];
	if (writes_slot_between(pi, mm_index, add_index, g->values[input].slot))
		return 0;

	add->kind				= OP_MATMUL_RESIDUAL;
	add->stage				= mm->stage;
	add->w_idx				= mm->w_idx;
	add->params				= mm->params;
	add->in[CG_RESID_ACC]	= add->in[CG_ADD_ACC];
	add->in[CG_RESID_INPUT] = input;
	yv->n_uses				= 0;
	mm->kind				= OP_NONE;
	return 1;
}

int graph_fuse_matmul_residual(cg_graph *g, const cg_pass_ctx *ctx) {
	if (!pass_backends_ok(ctx, CG_SECTION_LAYER, has_matmul_residual))
		return 0;
	pass_index pi;
	pass_index_build(&pi, g, 1, 1, 0);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++)
		changed += try_fuse_matmul_residual(g, &pi, i);
	pass_index_free(&pi);
	return changed;
}

int graph_refine_matmul_stages(cg_graph *g, const cg_pass_ctx *ctx) {
	(void)ctx;
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (!recipe_op_has_matmul_substage(n->kind) || n->stage != STAGE_MATMUL)
			continue;
		stage refined = recipe_matmul_substage(n->w_idx);
		if (refined == n->stage)
			continue;
		n->stage = refined;
		changed++;
	}
	return changed;
}

static void replace_value(cg_graph *g, int from, int to) {
	for (int i = 0; i < g->n_nodes; i++)
		for (int j = 0; j < g->nodes[i].n_in; j++)
			if (g->nodes[i].in[j] == from)
				g->nodes[i].in[j] = to;
	for (int c = 0; c < g->n_carry; c++)
		if (g->carry[c].out == from)
			g->carry[c].out = to;
	for (int v = 0; v < g->n_values; v++) {
		if (g->values[v].alias_of == from)
			g->values[v].alias_of = to;
		if (g->values[v].view_of == from)
			g->values[v].view_of = to;
	}
	g->values[to].n_uses += g->values[from].n_uses - 1;
	g->values[from].n_uses = 0;
}

static void drop_scale_node(cg_graph *g, cg_node *scale) {
	replace_value(g, scale->out[0], scale->in[0]);
	scale->kind = OP_NONE;
}

static float layer_output_scale(const cg_node *scale, const cg_pass_ctx *ctx) {
	const struct model *m = ctx->m;
	if (m->arch_info->has_layer_output_scale && ctx->layer >= 0 && ctx->layer < m->n_layers &&
		m->layers[ctx->layer].layer_out_scale != 1.0f)
		return m->layers[ctx->layer].layer_out_scale;
	return scale->params.scale.scale;
}

static int fold_scale_node(cg_graph *g, const pass_index *pi, const cg_pass_ctx *ctx, int index) {
	cg_node *scale = &g->nodes[index];
	uint8_t	 slot  = g->values[scale->in[0]].slot;
	float	 sc	   = layer_output_scale(scale, ctx);
	for (int k									  = pi->prev_touch[index * RECIPE_SLOT_MAX + slot];
		 k >= g->section_begin[scale->section]; k = pi->prev_touch[k * RECIPE_SLOT_MAX + slot]) {
		cg_node *prev = &g->nodes[k];
		if (prev->kind == OP_NONE)
			continue;
		if (prev->kind == OP_RMSNORM_ADD &&
			(g->values[prev->out[0]].slot == slot || g->values[prev->in[0]].slot == slot)) {
			prev->params.rmsnorm.out_scale *= sc;
			drop_scale_node(g, scale);
			return 1;
		}
		if (prev->kind == OP_PLE_PROJ_INJECT && g->values[prev->in[0]].slot == slot) {
			if (!ctx->m->has_per_layer_embeddings)
				continue;
			drop_scale_node(g, scale);
			return 1;
		}
		break;
	}
	return 0;
}

int graph_fuse_output_scale(cg_graph *g, const cg_pass_ctx *ctx) {
	if (!ctx || !ctx->m || ctx->layer < 0)
		return 0;
	pass_index pi;
	pass_index_build(&pi, g, 0, 0, 1);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++)
		if (g->nodes[i].kind == OP_SCALE && g->nodes[i].section == CG_SECTION_LAYER)
			changed += fold_scale_node(g, &pi, ctx, i);
	pass_index_free(&pi);
	return changed;
}

int graph_eliminate_redundant(cg_graph *g, const cg_pass_ctx *ctx) {
	(void)ctx;
	pass_index pi;
	pass_index_build(&pi, g, 0, 1, 0);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind == OP_SCALE && n->params.scale.scale == 1.0f) {
			drop_scale_node(g, n);
			changed++;
			continue;
		}
		if (n->kind != OP_COPY_K_TO_V || n->n_in != 1 || n->n_out != 1)
			continue;
		int src = n->in[0], dst = n->out[0];
		if (value_is_carry_out(g, dst) || src == dst)
			continue;
		const int *consumers;
		int		   n_consumers = graph_consumers(g, dst, &consumers);
		int		   safe		   = 1;
		for (int c = 0; c < n_consumers && safe; c++)
			safe = !writes_slot_between(&pi, i, consumers[c], g->values[src].slot);
		if (!safe)
			continue;
		replace_value(g, dst, src);
		n->kind = OP_NONE;
		changed++;
	}
	pass_index_free(&pi);
	return changed;
}

static int can_merge_gate_up(const cg_graph *g, const cg_node *gate, const cg_node *up) {
	if (gate->kind != OP_MATMUL || up->kind != OP_MATMUL || gate->section != CG_SECTION_LAYER ||
		up->section != CG_SECTION_LAYER)
		return 0;
	if (gate->w_idx != WIDX_GATE || up->w_idx != WIDX_UP ||
		up->recipe_index != gate->recipe_index + 1)
		return 0;
	if (gate->n_in != 1 || up->n_in != 1 || gate->n_out != 1 || up->n_out != 1 ||
		gate->in[0] != up->in[0])
		return 0;
	return gate->params.matmul.k == up->params.matmul.k &&
		   g->values[up->out[0]].slot == g->values[gate->out[0]].slot + 1;
}

static void merge_gate_up(cg_graph *g, int gate_index) {
	cg_node	 *gate	 = &g->nodes[gate_index];
	cg_node	 *up	 = &g->nodes[gate_index + 1];
	int		  up_out = up->out[0];
	op_params params;
	memset(&params, 0, sizeof(params));
	params.matmul_multi.n		 = 2;
	params.matmul_multi.k		 = gate->params.matmul.k;
	params.matmul_multi.n_out[0] = gate->params.matmul.n;
	params.matmul_multi.n_out[1] = up->params.matmul.n;
	g->values[gate->in[0]].n_uses--;
	g->values[up_out].producer = gate_index;
	g->values[up_out].port	   = 1;
	gate->kind				   = OP_MATMUL_MULTI;
	gate->params			   = params;
	gate->n_out				   = 2;
	gate->out[1]			   = up_out;
	up->kind				   = OP_NONE;
}

int graph_fuse_gate_up_multi(cg_graph *g, const cg_pass_ctx *ctx) {
	if (!pass_backends_ok(ctx, CG_SECTION_LAYER, has_multi_matmul))
		return 0;
	int changed = 0;
	for (int i = 0; i + 1 < g->n_nodes; i++) {
		if (!can_merge_gate_up(g, &g->nodes[i], &g->nodes[i + 1]))
			continue;
		merge_gate_up(g, i);
		changed++;
	}
	return changed;
}

static int try_fuse_rmsnorm_matmul(cg_graph *g, const pass_index *pi, const cg_pass_ctx *ctx,
								   int norm_index) {
	cg_node *norm = &g->nodes[norm_index];
	if (norm->kind != OP_RMSNORM || norm->n_in != 1 || norm->n_out != 1 ||
		(norm->section != CG_SECTION_LAYER && norm->section != CG_SECTION_POST) ||
		norm->w_idx == RECIPE_NO_WEIGHT)
		return 0;
	int		  norm_out = norm->out[0];
	cg_value *outv	   = &g->values[norm_out];
	if (outv->n_uses != 1 || outv->loop_carried || outv->view_of != CG_NONE ||
		value_is_carry_out(g, norm_out))
		return 0;
	const int *consumers;
	if (graph_consumers(g, norm_out, &consumers) != 1)
		return 0;
	int		 mm_index = consumers[0];
	cg_node *mm		  = &g->nodes[mm_index];
	if (mm_index <= norm_index || mm->section != norm->section || mm->n_in != 1 ||
		mm->in[0] != norm_out || (mm->kind != OP_MATMUL && mm->kind != OP_MATMUL_MULTI) ||
		mm->w_idx == RECIPE_NO_WEIGHT)
		return 0;
	if (in_coalesced_run(pi, mm_index))
		return 0;
	int k = mm->kind == OP_MATMUL ? mm->params.matmul.k : mm->params.matmul_multi.k;
	if (k <= 0 || (ctx && ctx->m && ctx->m->dim != k))
		return 0;
	int input = norm->in[0];
	if (writes_slot_between(pi, norm_index, mm_index, g->values[input].slot))
		return 0;

	uint8_t inner  = mm->kind;
	mm->kind	   = OP_RMSNORM_MATMUL;
	mm->in[0]	   = input;
	mm->w_idx2	   = norm->w_idx;
	mm->inner_kind = inner;
	mm->scratch	   = g->values[norm_out].slot;
	mm->norm_eps   = norm->params.rmsnorm.eps;
	norm->kind	   = OP_NONE;
	outv->n_uses   = 0;
	outv->producer = CG_NONE;
	return 1;
}

int graph_fuse_add_scale(cg_graph *g, const cg_pass_ctx *ctx) {
	(void)ctx;
	int changed = 0;
	for (int i = 0; i + 1 < g->n_nodes; i++) {
		cg_node *add   = &g->nodes[i];
		cg_node *scale = &g->nodes[i + 1];
		if (add->kind != OP_ADD || add->fuse_next || add->section != CG_SECTION_LAYER ||
			add->n_in != 2 || add->n_out != 1 || scale->kind != OP_SCALE ||
			scale->section != add->section || scale->recipe_index != add->recipe_index + 1 ||
			scale->in[0] != add->out[0])
			continue;
		add->fuse_next = 1;
		changed++;
	}
	return changed;
}

int graph_fuse_add_norm(cg_graph *g, const cg_pass_ctx *ctx) {
	if (!pass_backends_ok(ctx, CG_SECTION_LAYER, has_preadd_norm))
		return 0;
	int changed = 0;
	for (int i = 0; i + 1 < g->n_nodes; i++) {
		cg_node *add  = &g->nodes[i];
		cg_node *norm = &g->nodes[i + 1];
		if (add->kind != OP_ADD || add->fuse_next || add->section != CG_SECTION_LAYER ||
			add->n_in != 2 || add->n_out != 1 || norm->kind != OP_RMSNORM ||
			norm->section != add->section || norm->recipe_index != add->recipe_index + 1 ||
			norm->in[0] != add->out[0] || norm->w_idx == RECIPE_NO_WEIGHT ||
			g->values[add->out[0]].n_uses != 1 || value_is_carry_out(g, add->out[0]))
			continue;
		add->fuse_next = 1;
		changed++;
	}
	return changed;
}

int graph_fuse_rmsnorm_matmul(cg_graph *g, const cg_pass_ctx *ctx) {
	int layer_ok = pass_backends_ok(ctx, CG_SECTION_LAYER, has_norm_matmul);
	int post_ok	 = pass_backends_ok(ctx, CG_SECTION_POST, has_norm_matmul);
	if (!layer_ok && !post_ok)
		return 0;
	pass_index pi;
	pass_index_build(&pi, g, 1, 1, 0);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_section sec = g->nodes[i].section;
		if ((sec == CG_SECTION_LAYER && !layer_ok) || (sec == CG_SECTION_POST && !post_ok))
			continue;
		changed += try_fuse_rmsnorm_matmul(g, &pi, ctx, i);
	}
	pass_index_free(&pi);
	return changed;
}

static int try_fuse_attn_gate_matmul(cg_graph *g, const pass_index *pi, int gate_index) {
	cg_node *gate = &g->nodes[gate_index];
	if (gate->kind != OP_ATTN_OUTPUT_GATE || gate->section != CG_SECTION_LAYER || gate->n_in != 2 ||
		gate->n_out != 1)
		return 0;
	int		  gate_out = gate->out[0];
	cg_value *gv	   = &g->values[gate_out];
	if (gv->n_uses != 1 || gv->loop_carried || value_is_carry_out(g, gate_out))
		return 0;
	int input = gate->in[0];
	if (g->values[input].n_uses != 1)
		return 0;
	const int *consumers;
	if (graph_consumers(g, gate_out, &consumers) != 1)
		return 0;
	int		 mm_index = consumers[0];
	cg_node *mm		  = &g->nodes[mm_index];
	if (mm_index <= gate_index || mm->kind != OP_MATMUL || mm->section != gate->section ||
		mm->n_in != 1 || mm->in[0] != gate_out)
		return 0;
	if (writes_slot_between(pi, gate_index, mm_index, g->values[input].slot))
		return 0;
	mm->kind	 = OP_MATMUL_GATE;
	mm->n_in	 = 2;
	mm->in[0]	 = input;
	mm->in[1]	 = gate->in[1];
	gate->kind	 = OP_NONE;
	gv->n_uses	 = 0;
	gv->producer = CG_NONE;
	return 1;
}

int graph_fuse_attn_gate_matmul(cg_graph *g, const cg_pass_ctx *ctx) {
	if (!pass_backends_ok(ctx, CG_SECTION_LAYER, has_matmul_gate))
		return 0;
	pass_index pi;
	pass_index_build(&pi, g, 0, 1, 0);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++)
		changed += try_fuse_attn_gate_matmul(g, &pi, i);
	pass_index_free(&pi);
	return changed;
}

static int coalesce_run_at(const cg_graph *g, int index) {
	const cg_node *head = &g->nodes[index];
	int			   end	= g->section_begin[head->section + 1];
	int			   run	= 1;
	while (run < RECIPE_COALESCE_MAX && index + run < end) {
		const cg_node *next = &g->nodes[index + run];
		if (next->kind != OP_MATMUL || next->params.matmul.n == 0 || next->params.matmul.k == 0 ||
			next->recipe_index != head->recipe_index + run ||
			g->values[next->in[0]].slot != g->values[head->in[0]].slot ||
			next->params.matmul.k != head->params.matmul.k)
			break;
		run++;
	}
	return run;
}

static int coalescing_supported(const cg_pass_ctx *ctx) {
	if (!pass_backends_ok(ctx, CG_SECTION_LAYER, supports_coalescing))
		return 0;
	return !ctx || !ctx->m || !ctx->m->backend || supports_coalescing(ctx->m->backend);
}

int graph_coalesce_matmul_runs(cg_graph *g, const cg_pass_ctx *ctx) {
	int supported = coalescing_supported(ctx);
	int changed	  = 0;
	for (int i = 0; i < g->n_nodes; i++) {
		cg_node *n = &g->nodes[i];
		if (n->kind != OP_MATMUL || n->section != CG_SECTION_LAYER || n->params.matmul.n == 0 ||
			n->params.matmul.k == 0)
			continue;
		int want = supported ? coalesce_run_at(g, i) : 1;
		if (want != n->coalesce_run_len && (want > 1 || n->coalesce_run_len > 1))
			changed++;
		n->coalesce_run_len = (uint8_t)want;
	}
	return changed;
}

static int has_ffn_down(const backend *be) {
	return be->matmul_ffn_down_batch != NULL;
}

static int has_ffn_down_fused(const backend *be) {
	return be->matmul_ffn_down_fused_batch != NULL;
}

static int try_fuse_ffn_down(cg_graph *g, const pass_index *pi, int act_index, int allow_plain,
							 int allow_fused) {
	cg_node *act   = &g->nodes[act_index];
	int		 fused = act->kind == OP_FFN_ACTIVATE_FUSED;
	if ((!fused && act->kind != OP_FFN_ACTIVATE && act->kind != OP_FFN_ACTIVATE_EX) ||
		(fused && (!allow_fused || act->n_in != 1)) ||
		(!fused && (!allow_plain || act->n_in != 2)) || act->section != CG_SECTION_LAYER ||
		act->n_out != 1)
		return 0;
	int		  act_out = act->out[0];
	cg_value *av	  = &g->values[act_out];
	if (av->n_uses != 1 || av->loop_carried || value_is_carry_out(g, act_out))
		return 0;
	const int *consumers;
	if (graph_consumers(g, act_out, &consumers) != 1)
		return 0;
	int		 mm_index = consumers[0];
	cg_node *mm		  = &g->nodes[mm_index];
	if (mm_index <= act_index || mm->kind != OP_MATMUL || mm->section != act->section ||
		mm->n_in != 1 || mm->in[0] != act_out || mm->coalesce_run_len > 1)
		return 0;
	if (writes_slot_between(pi, act_index, mm_index, g->values[act->in[0]].slot) ||
		(!fused && writes_slot_between(pi, act_index, mm_index, g->values[act->in[1]].slot)))
		return 0;
	mm->kind								 = OP_MATMUL_FFN_DOWN;
	mm->n_in								 = fused ? 1 : 2;
	mm->in[0]								 = act->in[0];
	mm->in[1]								 = fused ? RECIPE_SLOT_NONE : act->in[1];
	mm->params.matmul_ffn_down.n			 = mm->params.matmul.n;
	mm->params.matmul_ffn_down.k			 = mm->params.matmul.k;
	mm->params.matmul_ffn_down.activation	 = act->params.ffn_act.activation;
	mm->params.matmul_ffn_down.fused_gate_up = fused;
	act->kind								 = OP_NONE;
	av->n_uses								 = 0;
	av->producer							 = CG_NONE;
	return 1;
}

int graph_fuse_ffn_down(cg_graph *g, const cg_pass_ctx *ctx) {
	int allow_plain = pass_backends_ok(ctx, CG_SECTION_LAYER, has_ffn_down);
	int allow_fused = pass_backends_ok(ctx, CG_SECTION_LAYER, has_ffn_down_fused);
	if (!allow_plain && !allow_fused)
		return 0;
	pass_index pi;
	pass_index_build(&pi, g, 0, 1, 0);
	int changed = 0;
	for (int i = 0; i < g->n_nodes; i++)
		changed += try_fuse_ffn_down(g, &pi, i, allow_plain, allow_fused);
	pass_index_free(&pi);
	return changed;
}

int graph_fuse_rmsnorm_add_norm(cg_graph *g, const cg_pass_ctx *ctx) {
	int backend_ok[CG_SECTION_COUNT];
	for (int s = 0; s < CG_SECTION_COUNT; s++)
		backend_ok[s] = -1;
	int changed = 0;
	for (int i = 0; i + 1 < g->n_nodes; i++) {
		cg_node *add  = &g->nodes[i];
		cg_node *norm = &g->nodes[i + 1];
		if (add->kind != OP_RMSNORM_ADD || norm->kind != OP_RMSNORM || add->fuse_next ||
			norm->section != add->section || norm->recipe_index != add->recipe_index + 1 ||
			norm->in[0] != add->out[0] || norm->params.rmsnorm.eps != add->params.rmsnorm.eps)
			continue;
		if (backend_ok[add->section] < 0)
			backend_ok[add->section] = pass_backends_ok(ctx, add->section, has_add_norm);
		if (!backend_ok[add->section])
			continue;
		add->fuse_next = 1;
		changed++;
	}
	return changed;
}

static uint8_t node_in_slot(const cg_graph *g, const cg_node *n, int index) {
	return g->values[n->in[index]].slot;
}

int graph_fuse_matmul_residual_norm(cg_graph *g, const cg_pass_ctx *ctx) {
	(void)ctx;
	int changed = 0;
	for (int i = 0; i + 1 < g->n_nodes; i++) {
		cg_node *mm	  = &g->nodes[i];
		cg_node *norm = &g->nodes[i + 1];
		if (mm->kind != OP_MATMUL_RESIDUAL || mm->fuse_next || mm->n_out != 1 ||
			norm->kind != OP_RMSNORM || norm->section != mm->section ||
			norm->recipe_index != mm->recipe_index + 1 || norm->in[0] != mm->out[0] ||
			norm->w_idx == RECIPE_NO_WEIGHT)
			continue;
		mm->fuse_next = 1;
		changed++;
	}
	return changed;
}

static recipe_op lower_fused_node(const cg_graph *g, const cg_node *n) {
	uint8_t residual = node_in_slot(g, n, CG_RESID_ACC);
	return mk_matmul_residual(node_in_slot(g, n, CG_RESID_INPUT), residual, residual, n->w_idx,
							  n->params.matmul.n, n->params.matmul.k);
}

static recipe_op lower_ffn_down_node(const cg_graph *g, const cg_node *n) {
	uint8_t up = n->params.matmul_ffn_down.fused_gate_up ? RECIPE_SLOT_NONE : node_in_slot(g, n, 1);
	recipe_op op = mk_matmul_ffn_down(
		node_in_slot(g, n, 0), up, g->values[n->out[0]].slot, n->w_idx, n->params.matmul_ffn_down.n,
		n->params.matmul_ffn_down.k, n->params.matmul_ffn_down.activation);
	op.u.matmul_ffn_down.fused_gate_up = n->params.matmul_ffn_down.fused_gate_up;
	return op;
}

static recipe_op lower_multi_node(const cg_graph *g, const cg_node *n) {
	if (n->n_out >= 3)
		return mk_matmul_multi3(node_in_slot(g, n, 0), g->values[n->out[0]].slot,
								g->values[n->out[1]].slot, g->values[n->out[2]].slot, n->w_idx,
								n->params.matmul_multi.n_out[0], n->params.matmul_multi.n_out[1],
								n->params.matmul_multi.n_out[2], n->params.matmul_multi.k);
	return mk_matmul_multi2(node_in_slot(g, n, 0), g->values[n->out[0]].slot,
							g->values[n->out[1]].slot, n->w_idx, n->params.matmul_multi.n_out[0],
							n->params.matmul_multi.n_out[1], n->params.matmul_multi.k);
}

static recipe_op lower_norm_matmul_node(const cg_graph *g, const cg_node *n,
										const recipe_op *orig) {
	recipe_op op  = *orig;
	op.kind		  = OP_RMSNORM_MATMUL;
	op.in[0]	  = g->values[n->in[0]].slot;
	op.in[1]	  = RECIPE_SLOT_NONE;
	op.in[2]	  = RECIPE_SLOT_NONE;
	op.in[3]	  = n->scratch;
	op.w_idx	  = n->w_idx;
	op.w_idx2	  = n->w_idx2;
	op.inner_kind = n->inner_kind;
	op.norm_eps	  = n->norm_eps;
	return op;
}

static recipe_op lower_gate_node(const cg_graph *g, const cg_node *n) {
	return mk_matmul_gate(node_in_slot(g, n, 0), node_in_slot(g, n, 1), g->values[n->out[0]].slot,
						  n->w_idx, n->params.matmul.n, n->params.matmul.k);
}

static int lowerable_rewrite(op_kind lowered, op_kind original) {
	return (lowered == OP_MATMUL_RESIDUAL && original == OP_ADD) ||
		   (lowered == OP_MATMUL_MULTI && original == OP_MATMUL) ||
		   (lowered == OP_MATMUL_GATE && original == OP_MATMUL) ||
		   (lowered == OP_MATMUL_FFN_DOWN && original == OP_MATMUL) ||
		   (lowered == OP_RMSNORM_MATMUL && (original == OP_MATMUL || original == OP_MATMUL_MULTI));
}

static recipe_op lower_node(const cg_graph *g, const cg_node *n, const recipe_op *orig) {
	recipe_op op = *orig;
	if (n->kind != orig->kind) {
		if (n->kind == OP_MATMUL_RESIDUAL)
			op = lower_fused_node(g, n);
		else if (n->kind == OP_MATMUL_FFN_DOWN)
			op = lower_ffn_down_node(g, n);
		else if (n->kind == OP_RMSNORM_MATMUL)
			op = lower_norm_matmul_node(g, n, orig);
		else if (n->kind == OP_MATMUL_GATE)
			op = lower_gate_node(g, n);
		else
			op = lower_multi_node(g, n);
		op.geom = orig->geom;
	}
	if (n->kind == orig->kind)
		op.stage = n->stage;
	op.coalesce_run_len = n->coalesce_run_len;
	op.fuse_next		= n->fuse_next;
	op.u				= n->params;
	return op;
}

int graph_lower_section(const cg_graph *g, cg_section section, const recipe_op *orig, int n_orig,
						recipe_op *out) {
	if (n_orig <= 0)
		return 0;
	memcpy(out, orig, (size_t)n_orig * sizeof(recipe_op));
	for (int i = 0; i < n_orig; i++)
		out[i].kind = OP_NONE;
	int n_lowered = 0;
	for (int i = g->section_begin[section]; i < g->section_begin[section + 1]; i++) {
		const cg_node *n = &g->nodes[i];
		if (n->recipe_index >= n_orig)
			return CG_NONE;
		const recipe_op *base = &orig[n->recipe_index];
		if (n->kind != base->kind && !lowerable_rewrite(n->kind, base->kind))
			return CG_NONE;
		n_lowered += n->kind != base->kind;
		out[n->recipe_index] = lower_node(g, n, base);
	}
	recipe_refine_matmul_stages(out, n_orig);
	return n_lowered;
}

static void log_pass_totals(const int *totals) {
	char   line[256] = "";
	size_t used		 = 0;
	for (int i = 0; i < N_PASSES && used < sizeof(line); i++) {
		if (!totals[i])
			continue;
		int n = snprintf(line + used, sizeof(line) - used, "%s%s=%d", used ? " " : "",
						 OPTIMIZE_PASSES[i].name, totals[i]);
		if (n < 0)
			break;
		used += (size_t)n;
	}
	DEBUG("graph: optimization passes changed: %s", used ? line : "nothing");
}

void graph_optimize_set(cg_set *s, const model_recipe *r, const struct model *m) {
	if (!s)
		return;
	int totals[N_PASSES];
	memset(totals, 0, sizeof(totals));
	for (int g = 0; g < s->n_graphs; g++) {
		cg_pass_ctx ctx = {.m = m, .layer = r->per_layer_ops ? s->first_layer[g] : CG_NONE};
		graph_run_passes(s->graphs[g], OPTIMIZE_PASSES, N_PASSES, &ctx, totals);
	}
	log_pass_totals(totals);
}
