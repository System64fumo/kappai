#include "backend/backend.h"
#include "common.h"
#include "kvcache.h"
#include "model.h"
#include "recipe.h"

enum { LFM_MAX_OPS_PER_LAYER = 24 };

static void lfm3_append_conv_block(op_emitter *e, const model *m, int li) {
	const float eps = m->norm_eps;
	int			act =
		m->arch_info && m->arch_info->uses_gelu_activation ? ACTIVATION_GELU : ACTIVATION_SILU;

	recipe_emit_lfm_conv(e, m);
	OP_EMIT(e, mk_rmsnorm_add(RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_X, RECIPE_SLOT_ATTN_OUT,
							  WIDX_POST_ATTN_NORM, eps, STAGE_ADD));
	OP_EMIT(e, mk_rmsnorm(RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_XB, WIDX_FFN_NORM, eps, STAGE_RMSNORM));
	recipe_emit_ffn_activation(e, m->dim, m->intermediate, li >= 0 && m->layers[li].gate_up_fused,
							   backend_has_cap(m->backend, BCAP_MULTI_MATMUL), act);
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_FFN_ACT, RECIPE_SLOT_XB2, WIDX_DOWN, m->dim, m->intermediate,
						 STAGE_MATMUL));
	OP_EMIT(e, mk_rmsnorm_add(RECIPE_SLOT_XB2, RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_XB2,
							  WIDX_POST_FFN_NORM, eps, STAGE_ADD));
	OP_EMIT(e, mk_swap(RECIPE_SLOT_X, RECIPE_SLOT_XB2, STAGE_ADD));
}

static void lfm3_append_attention_block(op_emitter *e, const model *m, int li) {
	const float eps = m->norm_eps;

	recipe_emit_lfm_attention(e, m, li);
	OP_EMIT(e, mk_rmsnorm_add(RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_X, RECIPE_SLOT_ATTN_OUT,
							  WIDX_POST_ATTN_NORM, eps, STAGE_ADD));

	int act =
		m->arch_info && m->arch_info->uses_gelu_activation ? ACTIVATION_GELU : ACTIVATION_SILU;
	OP_EMIT(e, mk_rmsnorm(RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_XB, WIDX_FFN_NORM, eps, STAGE_RMSNORM));
	recipe_emit_ffn_activation(e, m->dim, m->intermediate, li >= 0 && m->layers[li].gate_up_fused,
							   backend_has_cap(m->backend, BCAP_MULTI_MATMUL), act);
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_FFN_ACT, RECIPE_SLOT_XB2, WIDX_DOWN, m->dim, m->intermediate,
						 STAGE_MATMUL));
	OP_EMIT(e, mk_rmsnorm_add(RECIPE_SLOT_XB2, RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_XB2,
							  WIDX_POST_FFN_NORM, eps, STAGE_ADD));
	OP_EMIT(e, mk_swap(RECIPE_SLOT_X, RECIPE_SLOT_XB2, STAGE_ADD));
}

void recipe_emit_lfm3_layer(op_emitter *e, const model *m, int li) {
	if (model_layer_is_recurrent(m, li))
		lfm3_append_conv_block(e, m, li);
	else
		lfm3_append_attention_block(e, m, li);
}

static model_recipe *build_lfm3_recipe(const model *m) {
	model_recipe *r = xcalloc(1, sizeof(*r));
	recipe_build_pre_ops(r, m);

	recipe_build_layers(r, m, LFM_MAX_OPS_PER_LAYER, "lfm3", recipe_emit_lfm3_layer);
	recipe_build_post_ops(r, m);
	return r;
}

RECIPE_REGISTER(lfm3, "lfm3", build_lfm3_recipe)
