#include "backend/backend.h"
#include "common.h"
#include "kvcache.h"
#include "model.h"
#include "moe/moe_common.h"
#include "moe/moe_stream.h"
#include "recipe.h"

#include <math.h>

enum { QWEN4_MAX_OPS_PER_LAYER = 28 };

static void qwen4_append_recurrent(op_emitter *e, const model *m) {
	const model_hybrid_params *p   = &m->hybrid;
	const int				   dim = m->dim;
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_HYB_PROJ, WIDX_ATTN_QKV, p->conv_dim, dim,
						 STAGE_MATMUL));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_HYB_GATE, WIDX_ATTN_GATE, p->value_dim, dim,
						 STAGE_MATMUL));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_HYB_ALPHA, WIDX_SSM_ALPHA, p->n_value_heads,
						 dim, STAGE_MATMUL));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_HYB_BETA, WIDX_SSM_BETA, p->n_value_heads, dim,
						 STAGE_MATMUL));
	OP_EMIT(e, mk_gated_delta_net(RECIPE_SLOT_HYB_PROJ, RECIPE_SLOT_HYB_GATE, RECIPE_SLOT_HYB_ALPHA,
								  RECIPE_SLOT_HYB_BETA, RECIPE_SLOT_XB2));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB2, RECIPE_SLOT_ATTN_OUT, WIDX_SSM_OUT, dim, p->value_dim,
						 STAGE_MATMUL));
}

static void qwen4_append_full_attention(op_emitter *e, const model *m) {
	const int dim	 = m->dim;
	const int q_out	 = m->n_heads * m->head_dim;
	const int kv_out = m->n_kv_heads * m->head_dim;
	OP_EMIT(e,
			mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_HYB_PROJ, WIDX_WQ, 2 * q_out, dim, STAGE_MATMUL));
	OP_EMIT(e, mk_split_qgate(RECIPE_SLOT_HYB_PROJ, RECIPE_SLOT_Q, RECIPE_SLOT_HYB_GATE));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_K, WIDX_WK, kv_out, dim, STAGE_MATMUL));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB, RECIPE_SLOT_V, WIDX_WV, kv_out, dim, STAGE_MATMUL));
	OP_EMIT(e, mk_rmsnorm_per_head(RECIPE_SLOT_Q, WIDX_ATTN_Q_NORM, m->norm_eps, m->n_heads));
	OP_EMIT(e, mk_rmsnorm_per_head(RECIPE_SLOT_K, WIDX_ATTN_K_NORM, m->norm_eps, m->n_kv_heads));
	OP_EMIT(e, mk_partial_rope_qk(RECIPE_SLOT_Q, RECIPE_SLOT_K));
	OP_EMIT(e, mk_qsa_attention(RECIPE_SLOT_Q, RECIPE_SLOT_K, RECIPE_SLOT_V, RECIPE_SLOT_XB,
								RECIPE_SLOT_XB2, m->n_heads, m->n_kv_heads, m->head_dim,
								1.0f / sqrtf((float)m->head_dim)));
	OP_EMIT(e, mk_attn_output_gate(RECIPE_SLOT_XB2, RECIPE_SLOT_HYB_GATE));
	OP_EMIT(e, mk_matmul(RECIPE_SLOT_XB2, RECIPE_SLOT_ATTN_OUT, WIDX_WO, dim, q_out, STAGE_MATMUL));
}

static void qwen4_append_moe(op_emitter *e, const model *m) {
	recipe_emit_moe_ffn(e, m, RECIPE_SLOT_XB, RECIPE_SLOT_XB, RECIPE_SLOT_XB2);
	OP_EMIT(e, mk_add(RECIPE_SLOT_XB2, RECIPE_SLOT_FFN_ACT, STAGE_ADD));
}

static void qwen4_append_layer(op_emitter *e, const model *m, int li) {
	if (m->ngram.n_layers == 1 && m->ngram.layers[0] == li)
		OP_EMIT(e, mk_ple_ngram(RECIPE_SLOT_HC));
	OP_EMIT(e,
			mk_qwen4_hc_mix(RECIPE_SLOT_HC, RECIPE_SLOT_XB, RECIPE_SLOT_HC_COEF, WIDX_HC_ATTN_FN));
	if (model_layer_is_recurrent(m, li))
		qwen4_append_recurrent(e, m);
	else
		qwen4_append_full_attention(e, m);
	OP_EMIT(e, mk_qwen4_hc_post(RECIPE_SLOT_ATTN_OUT, RECIPE_SLOT_HC_COEF, RECIPE_SLOT_HC));
	OP_EMIT(e,
			mk_qwen4_hc_mix(RECIPE_SLOT_HC, RECIPE_SLOT_XB, RECIPE_SLOT_HC_COEF, WIDX_HC_FFN_FN));
	qwen4_append_moe(e, m);
	OP_EMIT(e, mk_qwen4_hc_post(RECIPE_SLOT_XB2, RECIPE_SLOT_HC_COEF, RECIPE_SLOT_HC));
}

static model_recipe *build_qwen4_recipe(const model *m) {
	model_recipe *r = xcalloc(1, sizeof(*r));
	recipe_build_pre_ops(r, m);

	r->pre_ops = xrealloc(r->pre_ops, (size_t)(r->n_pre_ops + 1) * sizeof(recipe_op));
	r->pre_ops[r->n_pre_ops++] =
		mk_backend_op(OP_HC_INIT, RECIPE_SLOT_X, RECIPE_SLOT_HC, WIDX_NONE, STAGE_ADD);

	recipe_build_layers(r, m, QWEN4_MAX_OPS_PER_LAYER, "qwen4", qwen4_append_layer);

	r->post_ops		 = xrealloc(r->post_ops, 4 * sizeof(recipe_op));
	int n			 = 0;
	r->post_ops[n++] = mk_qwen4_hc_head(RECIPE_SLOT_HC, RECIPE_SLOT_X);
	r->post_ops[n++] = mk_matmul(RECIPE_SLOT_X, RECIPE_SLOT_LOGITS, WIDX_OUTPUT_W, m->vocab_size,
								 m->dim, STAGE_LOGITS_MATMUL);
	r->post_ops[n++] = mk_logits_readback();
	r->n_post_ops	 = n;

	if (moe_stream_cache_init((struct model *)m) != OK) {
		ERROR("recipe: failed to init MoE expert cache");
		recipe_free(r);
		return NULL;
	}
	return r;
}

RECIPE_REGISTER(qwen4, "qwen4exp", build_qwen4_recipe)
