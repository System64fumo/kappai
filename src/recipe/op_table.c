#include "recipe/internal.h"

static stage matmul_substage(uint8_t w_idx);

typedef struct {
	const char *name;
	size_t		slot;
} op_also;

typedef struct {
	const char *fn_name;
	size_t		slot0;
	size_t		slot1;
	const char *name;
	op_also		also[2];
	uint32_t	batch_extra_mask;
	uint8_t		state_reads;
	uint8_t		state_writes;
	uint8_t		layer_geom;
	int8_t		reads[4];
	int8_t		writes[4];
} op_requirement;

#define OP_NO_SLOT ((size_t)-1)

#define OP_FN_SLOT(fn) offsetof(backend, fn)

#define OP_ENTRY(kind_, name_, fn_, ...)                                                           \
	[kind_] = {.name	= name_,                                                                   \
			   .fn_name = #fn_,                                                                    \
			   .slot0	= OP_FN_SLOT(fn_),                                                         \
			   .slot1	= OP_NO_SLOT,                                                              \
			   __VA_ARGS__}

static const op_requirement OP_REQUIREMENTS[OP_KIND_COUNT] = {

	[OP_LAYERNORM]	   = {.name = "layernorm", .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}},
	[OP_ADD_BIAS]	   = {.name = "add_bias", .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}},
	[OP_ADD_TYPE_EMBD] = {.name	  = "add_type_embd",
						  .reads  = {OP_TOUCH_IN0},
						  .writes = {OP_TOUCH_OUT}},
	[OP_SPLIT_QKV]	   = {.name	  = "split_qkv",
						  .reads  = {OP_TOUCH_IN0},
						  .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1, OP_TOUCH_OUT2}},
	[OP_ACTIVATE]	   = {.name = "activate", .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}},
	OP_ENTRY(OP_ATTENTION_FULL, "attention_full", attention_full_batch,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2}, .writes = {OP_TOUCH_OUT}),
	[OP_NONE] =
		{
			.name = "none",
		},
	[OP_PLE_BUILD] =
		{
			.name		  = "ple_build",
			.state_writes = CG_STATE_PLE,
			.reads		  = {OP_TOUCH_IN0},
		},
	OP_ENTRY(OP_EMBD_LOOKUP, "embd_lookup", embd_lookup, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_SCALE_EMBEDDINGS, "scale_embeddings", scale_inplace, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_SCALE, "scale", scale_inplace, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_RMSNORM, "rmsnorm", rmsnorm, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_RMSNORM_PER_HEAD, "rmsnorm_per_head", rmsnorm_per_head, .layer_geom = 1,
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_RMSNORM_NOWEIGHT, "rmsnorm_noweight", rmsnorm_noweight, .layer_geom = 1,
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_RMSNORM_ADD, "rmsnorm_add", rmsnorm_add, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	[OP_RMSNORM_MATMUL] =
		{
			.name		= "rmsnorm_matmul",
			.layer_geom = 1,
			.reads		= {OP_TOUCH_IN0},
			.writes		= {OP_TOUCH_OUT, OP_TOUCH_OUT1, OP_TOUCH_OUT2, OP_TOUCH_IN3},
		},
	OP_ENTRY(OP_MATMUL, "matmul", matmul, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MATMUL_GATE, "matmul_gate", matmul, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MATMUL_MULTI, "matmul_multi", matmul, .layer_geom = 1, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1, OP_TOUCH_OUT2}),
	OP_ENTRY(OP_MATMUL_RESIDUAL, "matmul_residual", matmul,
			 .batch_extra_mask = (1u << RECIPE_SLOT_RESID_TMP),
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MATMUL_FFN_DOWN, "matmul_ffn_down", matmul,
			 .batch_extra_mask = (1u << RECIPE_SLOT_FFN_ACT), .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MLA_Q_PROJ, "mla_q_proj", matmul, .batch_extra_mask = 1u << RECIPE_SLOT_FFN_GATE,
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MLA_KV_PROJ, "mla_kv_proj", matmul, .state_writes = CG_STATE_MLA,
			 .batch_extra_mask = 1u << RECIPE_SLOT_FFN_UP, .reads = {OP_TOUCH_IN0}),
	OP_ENTRY(OP_MLA_QKV_PROJ_FUSED, "mla_qkv_proj_fused", matmul, .state_writes = CG_STATE_MLA,
			 .batch_extra_mask = (1u << RECIPE_SLOT_FFN_GATE) | (1u << RECIPE_SLOT_FFN_UP),
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MOE_ROUTER, "moe_router", matmul,
			 .batch_extra_mask = (1u << RECIPE_SLOT_XB) | (1u << RECIPE_SLOT_XB2) |
								 (1u << RECIPE_SLOT_FFN_ACT) | (1u << RECIPE_SLOT_RESID_TMP),
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1}),
	OP_ENTRY(OP_ROPE, "rope", rope, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	[OP_ROPE_QK_FUSED] =
		{
			.name	 = "rope_qk_fused",
			.fn_name = "rope_qk",
			.slot0	 = OP_FN_SLOT(rope_qk),
			.slot1	 = OP_FN_SLOT(rope),
			.reads	 = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			.writes	 = {OP_TOUCH_OUT, OP_TOUCH_OUT1},
		},
	[OP_ROPE_EXT] =
		{
			.name		= "rope_ext",
			.layer_geom = 1,
			.fn_name	= "rope_ext",
			.slot0		= OP_FN_SLOT(rope_ext),
			.slot1		= OP_FN_SLOT(rope),
			.reads		= {OP_TOUCH_IN0},
			.writes		= {OP_TOUCH_OUT},
		},
	OP_ENTRY(OP_QK_NORM_ROPE, "qk_norm_rope", qk_norm_rope, .layer_geom = 1,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1}),
	OP_ENTRY(OP_KV_PUT, "kv_put", kv_put, .layer_geom = 1, .state_writes = CG_STATE_KV,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}),
	[OP_COPY_K_TO_V] =
		{
			.name		= "copy_k_to_v",
			.layer_geom = 1,
			.reads		= {OP_TOUCH_IN0},
			.writes		= {OP_TOUCH_OUT},
		},
	OP_ENTRY(OP_ATTENTION, "attention", attention, .state_reads = CG_STATE_KV,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_ATTENTION_MLA, "attention_mla", attention, .state_reads = CG_STATE_MLA,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_MLA_ABSORBED, "mla_absorbed", mla_absorbed, .state_reads = CG_STATE_MLA,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_ADD, "add", add_inplace, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_IN0}),
	[OP_SWAP] =
		{
			.name	= "swap",
			.reads	= {OP_TOUCH_IN0, OP_TOUCH_IN1},
			.writes = {OP_TOUCH_IN0, OP_TOUCH_IN1},
		},
	OP_ENTRY(OP_FFN_ACTIVATE, "ffn_activate", ffn_activate, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	[OP_FFN_ACTIVATE_EX] =
		{
			.name	 = "ffn_activate_ex",
			.fn_name = "ffn_activate_ex",
			.slot0	 = OP_FN_SLOT(ffn_activate_ex),
			.slot1	 = OP_FN_SLOT(ffn_activate),
			.reads	 = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			.writes	 = {OP_TOUCH_OUT},
		},
	OP_ENTRY(OP_FFN_ACTIVATE_FUSED, "ffn_activate_fused", ffn_activate, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_SOFTCAP, "softcap", softcap, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_SPLIT_QGATE, "split_qgate", split_qgate, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1}),
	OP_ENTRY(OP_PARTIAL_ROPE_QK, "partial_rope_qk", partial_rope_qk,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1}),
	OP_ENTRY(OP_ATTN_OUTPUT_GATE, "attn_output_gate", attn_output_gate,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_GATED_DELTA_NET, "gated_delta_net", gated_delta_net,
			 .state_reads = CG_STATE_RECURRENT, .state_writes = CG_STATE_RECURRENT,
			 .reads	 = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2, OP_TOUCH_IN3},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_SHORTCONV, "shortconv", shortconv, .state_reads = CG_STATE_RECURRENT,
			 .state_writes = CG_STATE_RECURRENT, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_HC_INIT, "hc_init", hc_init, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_HC_PRE, "hc_pre", hc_pre, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1}),
	OP_ENTRY(OP_HC_POST, "hc_post", hc_post, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_HC_FINAL, "hc_final", hc_final, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	[OP_PLE_NGRAM] =
		{
			.name		  = "ple_ngram",
			.state_reads  = CG_STATE_RECURRENT,
			.state_writes = CG_STATE_RECURRENT,
			.reads		  = {OP_TOUCH_IN0},
			.writes		  = {OP_TOUCH_OUT},
		},
	[OP_HC_QWEN4_MIX] =
		{
			.name	= "hc_qwen4_mix",
			.reads	= {OP_TOUCH_IN0},
			.writes = {OP_TOUCH_OUT, OP_TOUCH_OUT1},
		},
	[OP_HC_QWEN4_POST] =
		{
			.name	= "hc_qwen4_post",
			.reads	= {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2},
			.writes = {OP_TOUCH_OUT},
		},
	[OP_HC_QWEN4_HEAD] =
		{
			.name	= "hc_qwen4_head",
			.reads	= {OP_TOUCH_IN0},
			.writes = {OP_TOUCH_OUT},
		},
	[OP_QSA_ATTENTION] =
		{
			.name		  = "qsa_attention",
			.state_reads  = CG_STATE_KV | CG_STATE_RECURRENT,
			.state_writes = CG_STATE_KV | CG_STATE_RECURRENT,
			.reads		  = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2, OP_TOUCH_IN3},
			.writes		  = {OP_TOUCH_OUT},
		},
	OP_ENTRY(OP_KDA, "kda", kda, .state_reads = CG_STATE_RECURRENT,
			 .state_writes = CG_STATE_RECURRENT, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	[OP_LOGITS_READBACK] =
		{
			.name		  = "logits_readback",
			.state_writes = CG_STATE_LOGITS,
			.reads		  = {OP_TOUCH_IN0, OP_TOUCH_IN1},
		},
	[OP_PLE_PROJ_INJECT] =
		{
			.name		 = "ple_proj_inject",
			.state_reads = CG_STATE_PLE,
			.reads		 = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			.writes		 = {OP_TOUCH_IN0, OP_TOUCH_IN1},
		},
	OP_ENTRY(OP_MOE_SHARED, "moe_shared", moe_activate,
			 .batch_extra_mask = (1u << RECIPE_SLOT_XB) | (1u << RECIPE_SLOT_XB2) |
								 (1u << RECIPE_SLOT_FFN_ACT) | (1u << RECIPE_SLOT_RESID_TMP) |
								 (1u << RECIPE_SLOT_FFN_GATE) | (1u << RECIPE_SLOT_FFN_UP) |
								 (1u << RECIPE_SLOT_FFN_GATE_UP),
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	[OP_MOE_EXPERTS] =
		{
			.name			  = "moe_experts",
			.fn_name		  = "moe_experts",
			.slot0			  = OP_FN_SLOT(moe_experts_batch),
			.slot1			  = OP_FN_SLOT(matmul_thread_local),
			.batch_extra_mask = (1u << RECIPE_SLOT_XB) | (1u << RECIPE_SLOT_XB2) |
								(1u << RECIPE_SLOT_FFN_ACT) | (1u << RECIPE_SLOT_RESID_TMP),
			.reads			  = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2},
			.writes			  = {OP_TOUCH_OUT},
		},
	OP_ENTRY(OP_DF_MATMUL, "df_matmul", matmul_batch, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_CONV, "df_conv", matmul_batch, .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT},
			 .also = {{"add_bias", OP_FN_SLOT(add_bias)}, {"im2col3x3", OP_FN_SLOT(im2col3x3)}}),
	OP_ENTRY(OP_DF_RMSNORM, "df_rmsnorm", rmsnorm_batch, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_RMSNORM_PER_HEAD, "df_rmsnorm_per_head", rmsnorm_per_head_batch,
			 .reads = {OP_TOUCH_IN0}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_LAYERNORM_MODULATE, "df_layernorm_modulate", layernorm_modulate,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_ADD, "df_add", add_batch, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_GATED_ADD, "df_gated_add", gated_add,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_ACTIVATE, "df_activate", activate, .reads = {OP_TOUCH_IN0},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_FFN_ACTIVATE, "df_ffn_activate", ffn_activate_batch,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_ROPE_TABLE, "df_rope_table", rope_table, .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_ATTENTION, "df_attention", attention_dense,
			 .reads	 = {OP_TOUCH_IN0, OP_TOUCH_IN1, OP_TOUCH_IN2, OP_TOUCH_IN3},
			 .writes = {OP_TOUCH_OUT}),
	OP_ENTRY(OP_DF_UPSAMPLE_SHORTCUT_ADD, "df_upsample_shortcut_add", upsample_shortcut_add,
			 .reads = {OP_TOUCH_IN0, OP_TOUCH_IN1}, .writes = {OP_TOUCH_OUT}),
};

const char *recipe_op_name(op_kind k) {
	if ((int)k < 0 || k >= OP_KIND_COUNT || !OP_REQUIREMENTS[k].name)
		return "?";
	return OP_REQUIREMENTS[k].name;
}

uint8_t recipe_op_state_reads(op_kind k) {
	return ((int)k < 0 || k >= OP_KIND_COUNT) ? 0 : OP_REQUIREMENTS[k].state_reads;
}

uint8_t recipe_op_state_writes(op_kind k) {
	return ((int)k < 0 || k >= OP_KIND_COUNT) ? 0 : OP_REQUIREMENTS[k].state_writes;
}

const char *recipe_op_missing_fn(const backend *a, op_kind k) {
	if ((int)k < 0 || k >= OP_KIND_COUNT)
		return NULL;
	const op_requirement *req  = &OP_REQUIREMENTS[k];
	const char			 *base = (const char *)a;
	for (int i = 0; i < 2 && req->also[i].name; i++)
		if (!*(const void *const *)(base + req->also[i].slot))
			return req->also[i].name;
	if (!req->fn_name)
		return NULL;
	if (*(const void *const *)(base + req->slot0))
		return NULL;
	if (req->slot1 != OP_NO_SLOT && *(const void *const *)(base + req->slot1))
		return NULL;
	return req->fn_name;
}

static void touch_push(uint8_t *list, int *n, uint8_t slot) {
	if (slot == RECIPE_SLOT_NONE || *n >= OP_TOUCH_MAX)
		return;
	for (int i = 0; i < *n; i++)
		if (list[i] == slot)
			return;
	list[(*n)++] = slot;
}

static uint8_t touch_resolve(int8_t t, const recipe_op *op) {
	if (t == OP_TOUCH_IN3)
		return op->in[3];
	if (t <= OP_TOUCH_IN2)
		return op->in[t - 1];
	if (t == OP_TOUCH_OUT)
		return op->out;
	if (t == OP_TOUCH_OUT1)
		return op->out1;
	if (t == OP_TOUCH_OUT2)
		return op->out2;
	return RECIPE_SLOT_NONE;
}

int recipe_op_touch(const recipe_op *op, uint8_t *reads, int *n_reads, uint8_t *writes,
					int *n_writes) {
	if (op->kind < 0 || op->kind >= OP_KIND_COUNT)
		return 0;
	const op_requirement *req = &OP_REQUIREMENTS[op->kind];
	for (int i = 0; i < 4 && req->reads[i]; i++)
		touch_push(reads, n_reads, touch_resolve(req->reads[i], op));
	for (int i = 0; i < 4 && req->writes[i]; i++)
		touch_push(writes, n_writes, touch_resolve(req->writes[i], op));
	return 1;
}

static int matmul_op_uses_substage(op_kind k) {
	return k == OP_MATMUL || k == OP_MATMUL_GATE || k == OP_MATMUL_MULTI ||
		   k == OP_MATMUL_RESIDUAL || k == OP_MATMUL_FFN_DOWN || k == OP_RMSNORM_MATMUL;
}

void recipe_refine_matmul_stages(recipe_op *ops, int n_ops) {
	for (int i = 0; i < n_ops; i++) {
		recipe_op *op = &ops[i];
		if (!matmul_op_uses_substage(op->kind) || op->stage != STAGE_MATMUL)
			continue;
		op->stage = matmul_substage(op->w_idx);
	}
}

stage recipe_matmul_substage(uint8_t w_idx) {
	return matmul_substage(w_idx);
}

int recipe_op_has_matmul_substage(op_kind k) {
	return matmul_op_uses_substage(k);
}

static stage matmul_substage(uint8_t w_idx) {
	switch ((weight_idx)w_idx) {
	case WIDX_WQ:
	case WIDX_WK:
	case WIDX_WV:
	case WIDX_MLA_Q_A:
	case WIDX_MLA_Q_B:
	case WIDX_MLA_KV_A:
	case WIDX_MLA_K_B:
	case WIDX_MLA_V_B:
		return STAGE_MATMUL_QKV;
	case WIDX_WO:
		return STAGE_MATMUL_ATTN_OUT;
	case WIDX_GATE:
	case WIDX_UP:
	case WIDX_GATE_UP:
	case WIDX_SHEXP_GATE:
	case WIDX_SHEXP_UP:
		return STAGE_MATMUL_FFN_GATE_UP;
	case WIDX_DOWN:
	case WIDX_SHEXP_DOWN:
		return STAGE_MATMUL_FFN_DOWN;
	case WIDX_OUTPUT_W:
		return STAGE_LOGITS_MATMUL;
	default:
		return STAGE_MATMUL;
	}
}

uint32_t recipe_op_batch_extra_mask(op_kind k) {
	return ((int)k < 0 || k >= OP_KIND_COUNT) ? 0 : OP_REQUIREMENTS[k].batch_extra_mask;
}

int recipe_op_has_layer_geom(op_kind k) {
	return ((int)k < 0 || k >= OP_KIND_COUNT) ? 0 : OP_REQUIREMENTS[k].layer_geom;
}
