#define _GNU_SOURCE
#include "model.h"
#include "config.h"
#include "decision.h"
#include "loader/loader.h"
#include "loader/repack.h"
#include "log.h"
#include "memory.h"
#include "moe/moe_stream.h"
#include "monitor/monitor.h"
#include "recipe.h"
#include "threadpool.h"
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define MODEL_READAHEAD_LAYERS 2

typedef enum {
	LAYER_LOAD_REQUIRED,
	LAYER_LOAD_OPTIONAL,
	LAYER_LOAD_ATTN_V,
} layer_load_mode;

typedef enum {
	LAYER_UPLOAD_F32,
	LAYER_UPLOAD_TYPED,
	LAYER_UPLOAD_REPACK,
} layer_upload_kind;

typedef enum {
	LAYER_BE_LAYER,
	LAYER_BE_HOST,
	LAYER_BE_HC,
	LAYER_BE_KDA,
	LAYER_BE_MLA,
	LAYER_BE_PLE,
	LAYER_BE_QWEN4_HOST,
} layer_upload_backend;

enum {
	LAYER_VD_NONE = 0,
	LAYER_VD_REQUIRED,
	LAYER_VD_IF_PRESENT,
	LAYER_VD_PRESENT_ONLY,
};

enum {
	LAYER_VF_NONE = 0,
	LAYER_VF_REQUIRED,
	LAYER_VF_IF_PRESENT,
};

enum {
	LAYER_SPEC_SKIP_IF_QKV_FUSED	 = 1u << 0,
	LAYER_SPEC_SKIP_IF_GATE_UP_FUSED = 1u << 1,
	LAYER_SPEC_SKIP_IF_SHEXP_FUSED	 = 1u << 2,
	LAYER_SPEC_UPLOAD_OWN_V			 = 1u << 3,
	LAYER_SPEC_UPLOAD_IF_LOADED		 = 1u << 4,
	LAYER_SPEC_LOAD_F32				 = 1u << 5,
};

typedef struct layer_tensor_spec {
	weight_idx	widx;
	uint16_t	offset;
	uint8_t		ndims;
	uint8_t		wclass;
	uint8_t		load_mode;
	uint8_t		upload_kind;
	uint8_t		upload_be;
	uint8_t		validate_dims;
	uint8_t		validate_f32;
	uint8_t		flags;
	const char *fmt;
	const char *alt_fmt;
	const char *alt_fmt2;
	uint64_t (*d0)(const model *m, int i);
	uint64_t (*d1)(const model *m, int i);
	bool (*applies)(const model *m, int i);
	bool (*validate_applies)(const model *m, int i);
} layer_tensor_spec;

static bool layer_is_rec(const model *m, int i) {
	return m->arch_info->is_hybrid_recurrent && m->layers && i >= 0 && i < m->n_layers &&
		   m->layers[i].is_recurrent;
}

static bool pred_attn_dense(const model *m, int i) {
	return !layer_is_rec(m, i) && !m->arch_info->is_mla;
}

static bool pred_attn_dense_k(const model *m, int i) {
	return pred_attn_dense(m, i) && model_layer_has_kv(m, i);
}

static bool pred_attn_v_validate(const model *m, int i) {
	return pred_attn_dense(m, i) && model_layer_has_kv(m, i) && model_layer_has_own_v(m, i);
}

static bool pred_mla(const model *m, int i) {
	return m->arch_info->is_mla && !layer_is_rec(m, i);
}

static bool pred_mla_kda(const model *m, int i) {
	return pred_mla(m, i) && m->arch_info->is_kda;
}

static bool pred_mla_non_kda(const model *m, int i) {
	return pred_mla(m, i) && !m->arch_info->is_kda;
}

static bool pred_kda_rec(const model *m, int i) {
	return m->arch_info->is_kda && layer_is_rec(m, i);
}

static bool pred_qwen4_rec(const model *m, int i) {
	return m->arch_info->uses_gdn_sigmoid_gate && layer_is_rec(m, i);
}

static bool pred_hybrid_shortconv(const model *m, int i) {
	return layer_is_rec(m, i) && m->arch_info->hybrid_shortconv;
}

static bool pred_hybrid_gdn(const model *m, int i) {
	return layer_is_rec(m, i) && !m->arch_info->hybrid_shortconv && !m->arch_info->is_kda &&
		   !m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_not_qwen4(const model *m, int i) {
	(void)i;
	return !m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_ffn_norm(const model *m, int i) {
	(void)i;
	return !m->arch_info->uses_gdn_sigmoid_gate && !m->arch_info->uses_post_attn_norm_for_ffn;
}

static bool pred_attn_post_norm(const model *m, int i) {
	(void)i;
	return m->arch_info->has_attn_post_norm;
}

static bool pred_ffn_post_norm(const model *m, int i) {
	(void)i;
	return m->arch_info->has_ffn_post_norm;
}

static bool pred_qk_norm(const model *m, int i) {
	return m->arch_info->has_qk_norm && !layer_is_rec(m, i);
}

static bool pred_qk_norm_validate(const model *m, int i) {
	return pred_qk_norm(m, i) && !m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_qk_norm_k_validate(const model *m, int i) {
	return pred_qk_norm_validate(m, i) && model_layer_has_kv(m, i);
}

static bool pred_qk_norm_k(const model *m, int i) {
	return pred_qk_norm(m, i) && model_layer_has_kv(m, i);
}

static bool pred_ple(const model *m, int i) {
	(void)i;
	return m->has_per_layer_embeddings;
}

static bool pred_ple_post_norm_validate(const model *m, int i) {
	(void)i;
	return m->has_per_layer_embeddings && m->arch_info->has_post_norm_ple;
}

static bool pred_layer_out_scale(const model *m, int i) {
	(void)i;
	return m->arch_info->has_layer_output_scale;
}

static bool pred_qwen4_hc(const model *m, int i) {
	(void)i;
	return m->arch_info->has_hyper_connections && m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_hc(const model *m, int i) {
	(void)i;
	return m->arch_info->has_hyper_connections && !m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_ngram_layer(const model *m, int i) {
	return m->ngram.n_layers == 1 && m->ngram.layers && m->ngram.layers[0] == i;
}

static bool pred_qwen4_full(const model *m, int i) {
	return m->arch_info->uses_gdn_sigmoid_gate && !layer_is_rec(m, i);
}

static bool pred_moe_layer(const model *m, int i) {
	return model_layer_is_moe(m, i);
}

static bool pred_qwen4_moe(const model *m, int i) {
	return m->arch_info->uses_gdn_sigmoid_gate && pred_moe_layer(m, i);
}

static bool pred_moe_layer_non_qwen4(const model *m, int i) {
	return pred_moe_layer(m, i) && !m->arch_info->uses_gdn_sigmoid_gate;
}

static bool pred_moe_shared(const model *m, int i) {
	return pred_moe_layer(m, i) && m->moe.n_shared_experts > 0;
}

static bool pred_moe_shared_validate(const model *m, int i) {
	return pred_moe_layer_non_qwen4(m, i) && m->moe.n_shared_experts > 0;
}

static bool pred_moe_softmax_router(const model *m, int i) {
	return pred_moe_layer(m, i) && !m->arch_info->uses_gdn_sigmoid_gate &&
		   m->arch_info->uses_moe_softmax_router;
}

static bool pred_moe_ffn_norms(const model *m, int i) {
	return pred_moe_layer(m, i) && m->arch_info->uses_moe_softmax_router;
}

static bool pred_moe_norms_validate(const model *m, int i) {
	return pred_moe_layer_non_qwen4(m, i);
}

static bool pred_dense_ffn(const model *m, int i) {
	return !m->arch_info->is_moe || !pred_moe_layer(m, i) ||
		   m->arch_info->uses_moe_shared_dense_ffn;
}

static uint64_t d_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->dim;
}

static uint64_t d_one(const model *m, int i) {
	(void)m;
	(void)i;
	return 1;
}

static uint64_t d_three(const model *m, int i) {
	(void)m;
	(void)i;
	return 3;
}

static uint64_t d_head_dim(const model *m, int i) {
	return (uint64_t)model_layer_head_dim(m, i);
}

static uint64_t d_q_out(const model *m, int i) {
	return (uint64_t)m->n_heads * (uint64_t)model_layer_head_dim(m, i);
}

static uint64_t d_q_weight_out(const model *m, int i) {
	uint64_t q = d_q_out(m, i);
	return m->arch_info->has_attn_output_gate ? 2 * q : q;
}

static uint64_t d_kv_out(const model *m, int i) {
	return (uint64_t)model_layer_kv_heads(m, i) * (uint64_t)model_layer_head_dim(m, i);
}

static uint64_t d_intermediate(const model *m, int i) {
	return (uint64_t)model_layer_intermediate(m, i);
}

static uint64_t d_hc_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->kda.hc_count * (uint64_t)m->dim;
}

static uint64_t d_hc_low_rank(const model *m, int i) {
	(void)i;
	return (uint64_t)m->kda.hc_low_rank;
}

static uint64_t d_hc_down_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)m->kda.hc_low_rank + (uint64_t)m->kda.hc_count;
}

static uint64_t d_hc_mix(const model *m, int i) {
	(void)i;
	return (uint64_t)(2 + m->kda.hc_count) * (uint64_t)m->kda.hc_count;
}

static uint64_t d_hybrid_conv_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.conv_dim;
}

static uint64_t d_hybrid_value_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.value_dim;
}

static uint64_t d_hybrid_value_heads(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.n_value_heads;
}

static uint64_t d_hybrid_conv_kernel(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.conv_kernel;
}

static uint64_t d_hybrid_value_head_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.value_head_dim;
}

static uint64_t d_qwen4_qkv_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.conv_dim + (uint64_t)m->hybrid.value_dim;
}

static uint64_t d_kda_head_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->kda.head_dim;
}

static uint64_t d_kda_d_inner(const model *m, int i) {
	(void)i;
	return (uint64_t)m->hybrid.value_dim;
}

static uint64_t d_kda_heads(const model *m, int i) {
	(void)i;
	return (uint64_t)m->n_heads;
}

static uint64_t d_qwen4_beta_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)2 * (uint64_t)m->hybrid.n_value_heads;
}

static uint64_t d_mla_q_lora(const model *m, int i) {
	(void)i;
	return (uint64_t)m->mla.q_lora;
}

static uint64_t d_mla_kv_lora(const model *m, int i) {
	(void)i;
	return (uint64_t)m->mla.kv_lora;
}

static uint64_t d_mla_kv_a_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)m->mla.kv_lora + (uint64_t)m->mla.qk_rope;
}

static uint64_t d_mla_q_b_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)m->n_heads * (uint64_t)m->mla.qk_head;
}

static uint64_t d_mla_kb_rows(const model *m, int i) {
	(void)i;
	return (uint64_t)m->mla.qk_nope * (uint64_t)m->mla.kv_lora;
}

static uint64_t d_mla_vb_rows(const model *m, int i) {
	(void)i;
	return (uint64_t)m->mla.kv_lora * (uint64_t)m->mla.v_head;
}

static uint64_t d_mla_heads(const model *m, int i) {
	(void)i;
	return (uint64_t)m->n_heads;
}

static uint64_t d_mla_wo_rows(const model *m, int i) {
	(void)i;
	return (uint64_t)m->n_heads * (uint64_t)m->mla.v_head;
}

static uint64_t d_moe_experts(const model *m, int i) {
	(void)i;
	return (uint64_t)m->moe.n_experts;
}

static uint64_t d_moe_sh_inter(const model *m, int i) {
	(void)i;
	return (uint64_t)m->moe.moe_intermediate * (uint64_t)m->moe.n_shared_experts;
}

static uint64_t d_ple_embd(const model *m, int i) {
	(void)i;
	return (uint64_t)m->layer_dims.n_embd_per_layer;
}

static uint64_t d_ngram_conv_kernel(const model *m, int i) {
	(void)i;
	return (uint64_t)m->ngram.conv_kernel;
}

static uint64_t d_qsa_q_cols(const model *m, int i) {
	(void)i;
	return (uint64_t)m->qsa.n_heads * (uint64_t)m->qsa.head_dim;
}

static uint64_t d_qsa_head_dim(const model *m, int i) {
	(void)i;
	return (uint64_t)m->qsa.head_dim;
}

#define SPEC_UPLOAD(kind, be) .upload_kind = LAYER_UPLOAD_##kind, .upload_be = LAYER_BE_##be

static const layer_tensor_spec layer_specs[] = {
	{.widx		= WIDX_ATTN_NORM,
	 .offset	= offsetof(layer_weights, attn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.attn_norm.weight",
	 .d0			= d_dim,
	 .applies		= pred_not_qwen4},
	{.widx		= WIDX_WQ,
	 .offset	= offsetof(layer_weights, wq),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .flags			= LAYER_SPEC_SKIP_IF_QKV_FUSED,
	 .fmt			= "blk.%d.attn_q.weight",
	 .d0			= d_dim,
	 .d1			= d_q_weight_out,
	 .applies		= pred_attn_dense},
	{.widx		= WIDX_WK,
	 .offset	= offsetof(layer_weights, wk),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .flags			= LAYER_SPEC_SKIP_IF_QKV_FUSED,
	 .fmt			= "blk.%d.attn_k.weight",
	 .d0			= d_dim,
	 .d1			= d_kv_out,
	 .applies		= pred_attn_dense_k},
	{.widx		= WIDX_WV,
	 .offset	= offsetof(layer_weights, wv),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_ATTN_V,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .flags			   = LAYER_SPEC_SKIP_IF_QKV_FUSED | LAYER_SPEC_UPLOAD_OWN_V,
	 .fmt			   = "blk.%d.attn_v.weight",
	 .d0			   = d_dim,
	 .d1			   = d_kv_out,
	 .applies		   = pred_attn_dense,
	 .validate_applies = pred_attn_v_validate},
	{.widx		= WIDX_WO,
	 .offset	= offsetof(layer_weights, wo),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_output.weight",
	 .d0			= d_q_out,
	 .d1			= d_dim,
	 .applies		= pred_attn_dense},

	{.widx		= WIDX_WQ,
	 .offset	= offsetof(layer_weights, wq),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_q.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_WK,
	 .offset	= offsetof(layer_weights, wk),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_k.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_WV,
	 .offset	= offsetof(layer_weights, wv),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_v.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_WO,
	 .offset	= offsetof(layer_weights, wo),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_output.weight",
	 .d0			= d_kda_d_inner,
	 .d1			= d_dim,
	 .applies		= pred_kda_rec},

	{.widx		= WIDX_ATTN_QKV,
	 .offset	= offsetof(layer_weights, attn_qkv_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.shortconv.in_proj.weight",
	 .d0			= d_dim,
	 .d1			= d_hybrid_conv_dim,
	 .applies		= pred_hybrid_shortconv},
	{.widx		= WIDX_SSM_OUT,
	 .offset	= offsetof(layer_weights, ssm_out_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.shortconv.out_proj.weight",
	 .d0			= d_hybrid_value_dim,
	 .d1			= d_dim,
	 .applies		= pred_hybrid_shortconv},
	{.widx		= WIDX_SSM_CONV1D,
	 .offset	= offsetof(layer_weights, ssm_conv1d_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.shortconv.conv.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_dim,
	 .applies		= pred_hybrid_shortconv},

	{.widx		= WIDX_ATTN_QKV,
	 .offset	= offsetof(layer_weights, attn_qkv_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_qkv.weight",
	 .d0			= d_dim,
	 .d1			= d_hybrid_conv_dim,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_ATTN_GATE,
	 .offset	= offsetof(layer_weights, attn_gate_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_gate.weight",
	 .d0			= d_dim,
	 .d1			= d_hybrid_value_dim,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_CONV1D,
	 .offset	= offsetof(layer_weights, ssm_conv1d_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_GATED_DELTA_NET,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_conv1d.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_hybrid_conv_dim,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_DT,
	 .offset	= offsetof(layer_weights, ssm_dt_b),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_dt.bias",
	 .d0			= d_hybrid_value_heads,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_A,
	 .offset	= offsetof(layer_weights, ssm_a),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_a",
	 .d0			= d_hybrid_value_heads,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_BETA,
	 .offset	= offsetof(layer_weights, ssm_beta_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_beta.weight",
	 .d0			= d_dim,
	 .d1			= d_hybrid_value_heads,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_ALPHA,
	 .offset	= offsetof(layer_weights, ssm_alpha_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_alpha.weight",
	 .d0			= d_dim,
	 .d1			= d_hybrid_value_heads,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_NORM,
	 .offset	= offsetof(layer_weights, ssm_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_norm.weight",
	 .d0			= d_hybrid_value_head_dim,
	 .applies		= pred_hybrid_gdn},
	{.widx		= WIDX_SSM_OUT,
	 .offset	= offsetof(layer_weights, ssm_out_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_out.weight",
	 .d0			= d_hybrid_value_dim,
	 .d1			= d_dim,
	 .applies		= pred_hybrid_gdn},

	{.widx		= WIDX_ATTN_QKV,
	 .offset	= offsetof(layer_weights, attn_qkv_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_qkv_gate.weight",
	 .d0			= d_dim,
	 .d1			= d_qwen4_qkv_cols,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_BETA,
	 .offset	= offsetof(layer_weights, ssm_beta_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_beta_alpha.weight",
	 .d0			= d_dim,
	 .d1			= d_qwen4_beta_cols,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_CONV1D,
	 .offset	= offsetof(layer_weights, ssm_conv1d_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_GATED_DELTA_NET,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_conv1d.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_hybrid_conv_dim,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_DT,
	 .offset	= offsetof(layer_weights, ssm_dt_b),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_dt.bias",
	 .d0			= d_hybrid_value_heads,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_A,
	 .offset	= offsetof(layer_weights, ssm_a),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_a",
	 .d0			= d_hybrid_value_heads,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_NORM,
	 .offset	= offsetof(layer_weights, ssm_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_norm.weight",
	 .d0			= d_hybrid_value_head_dim,
	 .applies		= pred_qwen4_rec},
	{.widx		= WIDX_SSM_OUT,
	 .offset	= offsetof(layer_weights, ssm_out_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_NONE,
	 .fmt			= "blk.%d.ssm_out.weight",
	 .d0			= d_hybrid_value_dim,
	 .d1			= d_dim,
	 .applies		= pred_qwen4_rec},

	{.widx		= WIDX_MLA_Q_A,
	 .offset	= offsetof(layer_weights, q_a_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_q_a.weight",
	 .d0			= d_dim,
	 .d1			= d_mla_q_lora,
	 .applies		= pred_mla},
	{.widx		= WIDX_MLA_Q_B,
	 .offset	= offsetof(layer_weights, q_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_q_b.weight",
	 .d0			= d_mla_q_lora,
	 .d1			= d_mla_q_b_cols,
	 .applies		= pred_mla},
	{.widx		= WIDX_MLA_Q_A_NORM,
	 .offset	= offsetof(layer_weights, q_a_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.attn_q_a_norm.weight",
	 .d0			= d_mla_q_lora,
	 .applies		= pred_mla},
	{.widx		= WIDX_MLA_KV_A,
	 .offset	= offsetof(layer_weights, kv_a_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_kv_a_mqa.weight",
	 .d0			= d_dim,
	 .d1			= d_mla_kv_a_cols,
	 .applies		= pred_mla},
	{.widx		= WIDX_MLA_KV_A_NORM,
	 .offset	= offsetof(layer_weights, kv_a_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.attn_kv_a_norm.weight",
	 .alt_fmt		= "blk.%d.attn_kv_a_lora_norm.weight",
	 .d0			= d_mla_kv_lora,
	 .applies		= pred_mla},
	{.widx		= WIDX_MLA_K_B,
	 .offset	= offsetof(layer_weights, k_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_k_b.weight",
	 .d0			= d_mla_kb_rows,
	 .d1			= d_mla_heads,
	 .applies		= pred_mla_non_kda},
	{.widx		= WIDX_MLA_V_B,
	 .offset	= offsetof(layer_weights, v_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_v_b.weight",
	 .d0			= d_mla_vb_rows,
	 .d1			= d_mla_heads,
	 .applies		= pred_mla_non_kda},
	{.widx		= WIDX_MLA_K_B,
	 .offset	= offsetof(layer_weights, k_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_k_b.weight",
	 .d0			= d_mla_kb_rows,
	 .d1			= d_mla_heads,
	 .applies		= pred_mla_kda},
	{.widx		= WIDX_MLA_V_B,
	 .offset	= offsetof(layer_weights, v_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_v_b.weight",
	 .d0			= d_mla_vb_rows,
	 .d1			= d_mla_heads,
	 .applies		= pred_mla_kda},
	{.widx		= WIDX_WO,
	 .offset	= offsetof(layer_weights, wo),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, MLA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.attn_output.weight",
	 .d0			= d_mla_wo_rows,
	 .d1			= d_dim,
	 .applies		= pred_mla},

	{.widx		= WIDX_SSM_F_A,
	 .offset	= offsetof(layer_weights, kda_f_a_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_f_a.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_head_dim,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_F_B,
	 .offset	= offsetof(layer_weights, kda_f_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_f_b.weight",
	 .d0			= d_kda_head_dim,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_G_A,
	 .offset	= offsetof(layer_weights, kda_g_a_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_g_a.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_head_dim,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_G_B,
	 .offset	= offsetof(layer_weights, kda_g_b_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_g_b.weight",
	 .d0			= d_kda_head_dim,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_BETA,
	 .offset	= offsetof(layer_weights, ssm_beta_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ssm_beta.weight",
	 .d0			= d_dim,
	 .d1			= d_kda_heads,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_A,
	 .offset	= offsetof(layer_weights, ssm_a),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_a",
	 .d0			= d_kda_heads,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_DT,
	 .offset	= offsetof(layer_weights, ssm_dt_b),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_dt.bias",
	 .d0			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_SSM_NORM,
	 .offset	= offsetof(layer_weights, ssm_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_norm.weight",
	 .d0			= d_kda_head_dim,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, kda_conv_q_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_PRESENT_ONLY,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_conv1d_q.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, kda_conv_k_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_PRESENT_ONLY,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_conv1d_k.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, kda_conv_v_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, KDA),
	 .validate_dims = LAYER_VD_PRESENT_ONLY,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ssm_conv1d_v.weight",
	 .d0			= d_hybrid_conv_kernel,
	 .d1			= d_kda_d_inner,
	 .applies		= pred_kda_rec},

	{.widx		= WIDX_FFN_NORM,
	 .offset	= offsetof(layer_weights, ffn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.ffn_norm.weight",
	 .d0			= d_dim,
	 .applies		= pred_ffn_norm},
	{.widx		= WIDX_POST_ATTN_NORM,
	 .offset	= offsetof(layer_weights, post_attn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.post_attention_norm.weight",
	 .d0			= d_dim,
	 .applies		= pred_attn_post_norm},
	{.widx		= WIDX_POST_FFN_NORM,
	 .offset	= offsetof(layer_weights, post_ffn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.post_ffw_norm.weight",
	 .d0			= d_dim,
	 .applies		= pred_ffn_post_norm},
	{.widx		= WIDX_ATTN_Q_NORM,
	 .offset	= offsetof(layer_weights, attn_q_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .validate_f32	   = LAYER_VF_REQUIRED,
	 .fmt			   = "blk.%d.attn_q_norm.weight",
	 .d0			   = d_head_dim,
	 .applies		   = pred_qk_norm,
	 .validate_applies = pred_qk_norm_validate},
	{.widx		= WIDX_ATTN_K_NORM,
	 .offset	= offsetof(layer_weights, attn_k_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .validate_f32	   = LAYER_VF_REQUIRED,
	 .fmt			   = "blk.%d.attn_k_norm.weight",
	 .d0			   = d_head_dim,
	 .applies		   = pred_qk_norm_k,
	 .validate_applies = pred_qk_norm_k_validate},
	{.widx		= WIDX_PLE_POST_NORM,
	 .offset	= offsetof(layer_weights, ple_post_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .validate_f32	   = LAYER_VF_REQUIRED,
	 .fmt			   = "blk.%d.post_norm.weight",
	 .d0			   = d_dim,
	 .applies		   = pred_ple,
	 .validate_applies = pred_ple_post_norm_validate},
	{.widx		= WIDX_PLE_INP_GATE,
	 .offset	= offsetof(layer_weights, ple_inp_gate_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.inp_gate.weight",
	 .d0			= d_dim,
	 .d1			= d_ple_embd,
	 .applies		= pred_ple},
	{.widx		= WIDX_PLE_PROJ,
	 .offset	= offsetof(layer_weights, ple_proj_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.proj.weight",
	 .d0			= d_ple_embd,
	 .d1			= d_dim,
	 .applies		= pred_ple},
	{.widx		= WIDX_LAYER_OUT_SCALE,
	 .offset	= offsetof(layer_weights, layer_out_scale_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .flags			= LAYER_SPEC_LOAD_F32,
	 .fmt			= "blk.%d.layer_output_scale.weight",
	 .d0			= d_one,
	 .applies		= pred_layer_out_scale},

	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_attn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.hc_attn_norm.weight",
	 .d0			= d_hc_dim,
	 .applies		= pred_qwen4_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_attn_up_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HC),
	 .fmt	  = "blk.%d.hc_attn_up.weight",
	 .d0	  = d_hc_low_rank,
	 .d1	  = d_hc_dim,
	 .applies = pred_qwen4_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_attn_down_inject_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HC),
	 .fmt	  = "blk.%d.hc_attn_down_inject.weight",
	 .d0	  = d_hc_dim,
	 .d1	  = d_hc_down_cols,
	 .applies = pred_qwen4_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_ffn_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.hc_ffn_norm.weight",
	 .d0			= d_hc_dim,
	 .applies		= pred_qwen4_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_ffn_up_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HC),
	 .fmt	  = "blk.%d.hc_ffn_up.weight",
	 .d0	  = d_hc_low_rank,
	 .d1	  = d_hc_dim,
	 .applies = pred_qwen4_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_ffn_down_inject_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HC),
	 .fmt	  = "blk.%d.hc_ffn_down_inject.weight",
	 .d0	  = d_hc_dim,
	 .d1	  = d_hc_down_cols,
	 .applies = pred_qwen4_hc},

	{.widx		= WIDX_HC_ATTN_FN,
	 .offset	= offsetof(layer_weights, hc_attn_fn_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.hc_attn_fn.weight",
	 .d0			= d_hc_dim,
	 .d1			= d_hc_mix,
	 .applies		= pred_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_attn_base_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.hc_attn_base.weight",
	 .d0			= d_hc_mix,
	 .applies		= pred_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_attn_scale_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.hc_attn_scale.weight",
	 .d0			= d_three,
	 .applies		= pred_hc},
	{.widx		= WIDX_HC_FFN_FN,
	 .offset	= offsetof(layer_weights, hc_ffn_fn_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.hc_ffn_fn.weight",
	 .d0			= d_hc_dim,
	 .d1			= d_hc_mix,
	 .applies		= pred_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_ffn_base_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.hc_ffn_base.weight",
	 .d0			= d_hc_mix,
	 .applies		= pred_hc},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, hc_ffn_scale_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HC),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .validate_f32	= LAYER_VF_REQUIRED,
	 .fmt			= "blk.%d.hc_ffn_scale.weight",
	 .d0			= d_three,
	 .applies		= pred_hc},

	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_key_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, PLE),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ple_key.weight",
	 .d0			= d_dim,
	 .d1			= d_hc_dim,
	 .applies		= pred_ngram_layer},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_value_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, PLE),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ple_value.weight",
	 .d0			= d_dim,
	 .d1			= d_dim,
	 .applies		= pred_ngram_layer},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_norm_key_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, PLE),
	 .fmt	  = "blk.%d.ple_norm_key.weight",
	 .d0	  = d_hc_dim,
	 .applies = pred_ngram_layer},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_norm_query_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, PLE),
	 .fmt	  = "blk.%d.ple_norm_query.weight",
	 .d0	  = d_hc_dim,
	 .applies = pred_ngram_layer},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_norm_conv_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, PLE),
	 .fmt	  = "blk.%d.ple_norm_conv.weight",
	 .d0	  = d_hc_dim,
	 .applies = pred_ngram_layer},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, ple_conv1d_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, PLE),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ple_conv1d.weight",
	 .d0			= d_ngram_conv_kernel,
	 .d1			= d_hc_dim,
	 .applies		= pred_ngram_layer},

	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, indexer_q_proj_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HOST),
	 .fmt	  = "blk.%d.indexer.q_proj.weight",
	 .d0	  = d_dim,
	 .d1	  = d_qsa_q_cols,
	 .applies = pred_qwen4_full},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, indexer_k_proj_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(TYPED, HOST),
	 .fmt	  = "blk.%d.indexer.k_proj.weight",
	 .d0	  = d_dim,
	 .d1	  = d_qsa_head_dim,
	 .applies = pred_qwen4_full},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, indexer_q_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HOST),
	 .fmt	  = "blk.%d.indexer.q_norm.weight",
	 .d0	  = d_qsa_head_dim,
	 .applies = pred_qwen4_full},
	{.widx		= WIDX_NONE,
	 .offset	= offsetof(layer_weights, indexer_k_norm_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HOST),
	 .fmt	  = "blk.%d.indexer.k_norm.weight",
	 .d0	  = d_qsa_head_dim,
	 .applies = pred_qwen4_full},

	{.widx		= WIDX_FFN_GATE_INP,
	 .offset	= offsetof(layer_weights, router_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .fmt			   = "blk.%d.ffn_gate_inp.weight",
	 .d0			   = d_dim,
	 .d1			   = d_moe_experts,
	 .applies		   = pred_moe_layer,
	 .validate_applies = pred_moe_layer_non_qwen4},
	{.widx		= WIDX_EXP_PROBS_BIAS,
	 .offset	= offsetof(layer_weights, router_bias),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_OPTIONAL,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_f32	   = LAYER_VF_IF_PRESENT,
	 .flags			   = LAYER_SPEC_UPLOAD_IF_LOADED,
	 .fmt			   = "blk.%d.exp_probs_b.bias",
	 .alt_fmt		   = "blk.%d.exp_probs_bias.bias",
	 .alt_fmt2		   = "blk.%d.ffn_gate_inp.bias",
	 .applies		   = pred_moe_layer,
	 .validate_applies = pred_moe_norms_validate},
	{.widx		= WIDX_FFN_GATE_INP_S,
	 .offset	= offsetof(layer_weights, router_scale_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(F32, HOST),
	 .fmt	  = "blk.%d.ffn_gate_inp_shexp.weight",
	 .d0	  = d_dim,
	 .applies = pred_qwen4_moe},
	{.widx		= WIDX_FFN_GATE_INP_S,
	 .offset	= offsetof(layer_weights, router_scale_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_MISC,
	 .load_mode = LAYER_LOAD_OPTIONAL,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_f32	   = LAYER_VF_IF_PRESENT,
	 .flags			   = LAYER_SPEC_UPLOAD_IF_LOADED,
	 .fmt			   = "blk.%d.ffn_gate_inp.scale",
	 .d0			   = d_dim,
	 .applies		   = pred_moe_softmax_router,
	 .validate_applies = pred_moe_norms_validate},
	{.widx		= WIDX_SHEXP_GATE,
	 .offset	= offsetof(layer_weights, shexp_gate_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .flags			   = LAYER_SPEC_SKIP_IF_SHEXP_FUSED,
	 .fmt			   = "blk.%d.ffn_gate_shexp.weight",
	 .d0			   = d_dim,
	 .d1			   = d_moe_sh_inter,
	 .applies		   = pred_moe_shared,
	 .validate_applies = pred_moe_shared_validate},
	{.widx		= WIDX_SHEXP_UP,
	 .offset	= offsetof(layer_weights, shexp_up_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .flags			   = LAYER_SPEC_SKIP_IF_SHEXP_FUSED,
	 .fmt			   = "blk.%d.ffn_up_shexp.weight",
	 .d0			   = d_dim,
	 .d1			   = d_moe_sh_inter,
	 .applies		   = pred_moe_shared,
	 .validate_applies = pred_moe_shared_validate},
	{.widx		= WIDX_SHEXP_DOWN,
	 .offset	= offsetof(layer_weights, shexp_down_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims	   = LAYER_VD_REQUIRED,
	 .fmt			   = "blk.%d.ffn_down_shexp.weight",
	 .d0			   = d_moe_sh_inter,
	 .d1			   = d_dim,
	 .applies		   = pred_moe_shared,
	 .validate_applies = pred_moe_shared_validate},
	{.widx		= WIDX_GATE,
	 .offset	= offsetof(layer_weights, gate_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .flags			= LAYER_SPEC_SKIP_IF_GATE_UP_FUSED,
	 .fmt			= "blk.%d.ffn_gate.weight",
	 .d0			= d_dim,
	 .d1			= d_intermediate,
	 .applies		= pred_dense_ffn},
	{.widx		= WIDX_UP,
	 .offset	= offsetof(layer_weights, up_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .flags			= LAYER_SPEC_SKIP_IF_GATE_UP_FUSED,
	 .fmt			= "blk.%d.ffn_up.weight",
	 .d0			= d_dim,
	 .d1			= d_intermediate,
	 .applies		= pred_dense_ffn},
	{.widx		= WIDX_DOWN,
	 .offset	= offsetof(layer_weights, down_w),
	 .ndims		= 2,
	 .wclass	= WCLASS_MATMUL,
	 .load_mode = LAYER_LOAD_REQUIRED,
	 SPEC_UPLOAD(REPACK, LAYER),
	 .validate_dims = LAYER_VD_REQUIRED,
	 .fmt			= "blk.%d.ffn_down.weight",
	 .d0			= d_intermediate,
	 .d1			= d_dim,
	 .applies		= pred_dense_ffn},
	{.widx		= WIDX_FFN_PRE_NORM_2,
	 .offset	= offsetof(layer_weights, ffn_pre_norm_2_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_OPTIONAL,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_f32	   = LAYER_VF_IF_PRESENT,
	 .flags			   = LAYER_SPEC_UPLOAD_IF_LOADED,
	 .fmt			   = "blk.%d.pre_ffw_norm_2.weight",
	 .alt_fmt		   = "blk.%d.ffn_pre_norm_2.weight",
	 .d0			   = d_dim,
	 .applies		   = pred_moe_ffn_norms,
	 .validate_applies = pred_moe_norms_validate},
	{.widx		= WIDX_FFN_POST_NORM_1,
	 .offset	= offsetof(layer_weights, ffn_post_norm_1_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_OPTIONAL,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_f32	   = LAYER_VF_IF_PRESENT,
	 .flags			   = LAYER_SPEC_UPLOAD_IF_LOADED,
	 .fmt			   = "blk.%d.post_ffw_norm_1.weight",
	 .alt_fmt		   = "blk.%d.ffn_post_norm_1.weight",
	 .d0			   = d_dim,
	 .applies		   = pred_moe_ffn_norms,
	 .validate_applies = pred_moe_norms_validate},
	{.widx		= WIDX_FFN_POST_NORM_2,
	 .offset	= offsetof(layer_weights, ffn_post_norm_2_w),
	 .ndims		= 1,
	 .wclass	= WCLASS_NORM,
	 .load_mode = LAYER_LOAD_OPTIONAL,
	 SPEC_UPLOAD(F32, LAYER),
	 .validate_f32	   = LAYER_VF_IF_PRESENT,
	 .flags			   = LAYER_SPEC_UPLOAD_IF_LOADED,
	 .fmt			   = "blk.%d.post_ffw_norm_2.weight",
	 .alt_fmt		   = "blk.%d.ffn_post_norm_2.weight",
	 .d0			   = d_dim,
	 .applies		   = pred_moe_ffn_norms,
	 .validate_applies = pred_moe_norms_validate},
	{.widx = WIDX_GATE_UP, .offset = offsetof(layer_weights, gate_up_w), .fmt = NULL},
	{.widx = WIDX_NONE, .offset = offsetof(layer_weights, qkv_w), .fmt = NULL},
};

#undef SPEC_UPLOAD

struct model_tensor_binding {
	struct model_tensor_binding *next;
	weight_ref					 ref;
	const gguf_tensor			*tensor;
	int							 layer;
	uint8_t						 index;
	weight_class				 wc;
};

status_code model_bind_tensor(model *m, int li, uint8_t index, const char *name, int n_dims,
							  uint64_t d0, uint64_t d1, weight_class wc) {
	const gguf_tensor *t = gguf_find_tensor(&m->gctx, name);
	if (!t || t->n_dims != (uint32_t)n_dims || t->dims[0] != d0 ||
		(n_dims == 2 && t->dims[1] != d1) || (wc != WCLASS_MATMUL && t->type != GGML_TYPE_F32)) {
		ERROR("model: missing or invalid tensor '%s'", name);
		return ERR_FORMAT;
	}
	struct model_tensor_binding *b = xcalloc(1, sizeof(*b));
	b->ref.host_ptr				   = t->data;
	b->ref.type					   = t->type;
	b->tensor					   = t;
	b->layer					   = li;
	b->index					   = index;
	b->wc						   = wc;
	b->next						   = m->bindings;
	m->bindings					   = b;
	return OK;
}

static int layer_has_bindings(const model *m, int li) {
	for (const struct model_tensor_binding *b = m->bindings; b; b = b->next)
		if (b->layer == li)
			return 1;
	return 0;
}

static void madvise_access_pattern(const void *map_base, size_t map_size, const void *ptr,
								   size_t bytes, int advice) {
	if (!map_base || map_size == 0 || !ptr || bytes == 0)
		return;
	page_span r = page_span_for(ptr, bytes, (size_t)page_size_cached());
	if (!page_span_clamp(&r, (uintptr_t)map_base, map_size) || r.len == 0)
		return;
	madvise((void *)r.start, r.len, advice);
}

static void madvise_dontneed(const void *map_base, size_t map_size, const void *ptr, size_t bytes) {
	madvise_access_pattern(map_base, map_size, ptr, bytes, MADV_DONTNEED);
}

static int mapped_pages_live(const model *m) {
	return m->gctx.map && m->gctx.map_size > 0 && !m->gctx.map_is_heap;
}

static int host_ptr_in_map(const model *m, const void *ptr) {
	if (!mapped_pages_live(m))
		return 0;
	uintptr_t base = (uintptr_t)m->gctx.map;
	uintptr_t addr = (uintptr_t)ptr;
	return addr >= base && addr < base + m->gctx.map_size;
}

static status_code akey_i32(const gguf_ctx *g, const char *prefix, const char *suffix,
							int32_t *out) {
	char key[160];
	snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
	return gguf_get_i32(g, key, out);
}

static status_code akey_f32(const gguf_ctx *g, const char *prefix, const char *suffix, float *out) {
	char key[160];
	snprintf(key, sizeof(key), "%s.%s", prefix, suffix);
	return gguf_get_f32(g, key, out);
}

static status_code req_i32(const gguf_ctx *g, const char *prefix, const char *suffix,
						   int32_t *out) {
	status_code s = akey_i32(g, prefix, suffix, out);
	if (s != OK)
		ERROR("model_load: missing required metadata key '%s.%s'", prefix, suffix);
	return s;
}

static status_code req_f32(const gguf_ctx *g, const char *prefix, const char *suffix, float *out) {
	status_code s = akey_f32(g, prefix, suffix, out);
	if (s != OK)
		ERROR("model_load: missing required metadata key '%s.%s'", prefix, suffix);
	return s;
}

typedef enum {
	META_I32,
	META_F32,
} meta_kind;

typedef struct {
	const char *key;
	const char *alt_key;
	uint16_t	offset;
	meta_kind	kind;
	uint8_t		required;
	uint8_t		has_def;
	double		def;
	double		min;
	double		max;
} meta_field;

static status_code meta_apply(model *m, const gguf_ctx *g, const char *prefix,
							  const meta_field *fields, size_t n) {
	for (size_t i = 0; i < n; i++) {
		const meta_field *f		= &fields[i];
		int32_t			  vi	= 0;
		float			  vf	= 0;
		bool			  found = false;
		if (f->kind == META_I32) {
			if (akey_i32(g, prefix, f->key, &vi) == OK ||
				(f->alt_key && akey_i32(g, prefix, f->alt_key, &vi) == OK))
				found = true;
		} else {
			if (akey_f32(g, prefix, f->key, &vf) == OK ||
				(f->alt_key && akey_f32(g, prefix, f->alt_key, &vf) == OK))
				found = true;
		}
		void *dst = (char *)m + f->offset;
		if (!found) {
			if (f->required) {
				ERROR("model_load: missing required metadata key '%s.%s'", prefix, f->key);
				return ERR_FORMAT;
			}
			if (f->has_def) {
				if (f->kind == META_I32)
					*(int32_t *)dst = (int32_t)f->def;
				else
					*(float *)dst = (float)f->def;
			}
			continue;
		}
		double v = f->kind == META_I32 ? (double)vi : (double)vf;
		if (v < f->min || v > f->max) {
			ERROR("model: invalid %s.%s=%g (expected %g..%g)", prefix, f->key, v, f->min, f->max);
			return ERR_FORMAT;
		}
		if (f->kind == META_I32)
			*(int32_t *)dst = vi;
		else
			*(float *)dst = vf;
	}
	return OK;
}

static status_code meta_dup_arr_i32(const gguf_ctx *g, const char *key, int expect_n, int32_t **out,
									int *out_n) {
	const int32_t *arr = NULL;
	size_t		   n   = 0;
	if (gguf_get_arr_i32(g, key, &arr, &n) != OK || n < (size_t)expect_n)
		return ERR_NOT_FOUND;
	*out = xnew(int32_t, (size_t)expect_n);
	memcpy(*out, arr, (size_t)expect_n * sizeof(int32_t));
	if (out_n)
		*out_n = (int)n;
	return OK;
}

static status_code meta_dup_arr_u64(const gguf_ctx *g, const char *key, int expect_n,
									uint64_t **out, int *out_n) {
	const uint64_t *arr = NULL;
	size_t			n	= 0;
	if (gguf_get_arr_u64(g, key, &arr, &n) != OK || n < (size_t)expect_n)
		return ERR_NOT_FOUND;
	*out = xnew(uint64_t, (size_t)expect_n);
	memcpy(*out, arr, (size_t)expect_n * sizeof(uint64_t));
	if (out_n)
		*out_n = (int)n;
	return OK;
}

static status_code meta_dup_arr_f32(const gguf_ctx *g, const char *key, int expect_n, float **out) {
	const float *arr = NULL;
	size_t		 n	 = 0;
	if (gguf_get_arr_f32(g, key, &arr, &n) != OK || n < (size_t)expect_n)
		return ERR_NOT_FOUND;
	*out = xnew(float, (size_t)expect_n);
	memcpy(*out, arr, (size_t)expect_n * sizeof(float));
	return OK;
}

static int check_dims_1d(const gguf_ctx *g, const char *name, uint64_t d0) {
	const gguf_tensor *t = gguf_find_tensor(g, name);
	if (!t)
		return -1;
	if (t->n_dims != 1)
		return -1;
	if (t->dims[0] != d0)
		return -1;
	return 0;
}

static int check_dims_2d(const gguf_ctx *g, const char *name, uint64_t d0, uint64_t d1) {
	const gguf_tensor *t = gguf_find_tensor(g, name);
	if (!t)
		return -1;
	if (t->n_dims != 2)
		return -1;
	if (t->dims[0] != d0 || t->dims[1] != d1)
		return -1;
	return 0;
}

static int require_dims_1d(const gguf_ctx *g, const char *name, uint64_t d0) {
	if (check_dims_1d(g, name, d0)) {
		ERROR("model: %s has wrong shape", name);
		return -1;
	}
	return 0;
}

static int require_dims_2d(const gguf_ctx *g, const char *name, uint64_t d0, uint64_t d1) {
	if (check_dims_2d(g, name, d0, d1)) {
		ERROR("model: %s has wrong shape", name);
		return -1;
	}
	return 0;
}

static int require_tensor_f32_if_present(const gguf_ctx *g, const char *name) {
	const gguf_tensor *t = gguf_find_tensor(g, name);
	if (!t || t->type == GGML_TYPE_F32)
		return 0;
	ERROR("model: tensor '%s' must be %s but the file stores %s", name,
		  ggml_type_name(GGML_TYPE_F32), ggml_type_name(t->type));
	return -1;
}

static int check_expert_tensor_dims(const gguf_ctx *g, const char *name, uint64_t d0,
									uint64_t d1_rows, int n_experts) {
	const gguf_tensor *t = gguf_find_tensor(g, name);
	if (!t)
		return 0;
	if (t->n_dims < 3 || t->dims[0] != d0 || t->dims[1] != d1_rows ||
		t->dims[t->n_dims - 1] != (uint64_t)n_experts) {
		ERROR("model: %s has wrong shape (expected [%llu, %llu, %d] expert-blocked, got "
			  "%u-D [%llu, %llu, ...])",
			  name, (unsigned long long)d0, (unsigned long long)d1_rows, n_experts, t->n_dims,
			  (unsigned long long)t->dims[0],
			  t->n_dims > 1 ? (unsigned long long)t->dims[1] : 0ULL);
		return -1;
	}
	return 0;
}

static const char *spec_fmt_at(const layer_tensor_spec *sp, int k) {
	if (k == 0)
		return sp->fmt;
	if (k == 1)
		return sp->alt_fmt;
	return sp->alt_fmt2;
}

static void spec_format(const char *fmt, int i, char *out, size_t out_sz) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	snprintf(out, out_sz, fmt, i);
#pragma GCC diagnostic pop
}

static const gguf_tensor *spec_find_load_tensor(const gguf_ctx *g, const layer_tensor_spec *sp,
												int i, char *name, size_t name_sz) {
	for (int k = 0; k < 3; k++) {
		const char *fmt = spec_fmt_at(sp, k);
		if (!fmt)
			continue;
		char candidate[128];
		spec_format(fmt, i, candidate, sizeof(candidate));
		const gguf_tensor *t = gguf_find_tensor(g, candidate);
		if (t) {
			if (name)
				snprintf(name, name_sz, "%s", candidate);
			return t;
		}
	}
	return NULL;
}

static void spec_dims(const layer_tensor_spec *sp, const model *m, int i, uint64_t *d0,
					  uint64_t *d1) {
	*d0 = sp->d0 ? sp->d0(m, i) : 0;
	*d1 = (sp->ndims == 2 && sp->d1) ? sp->d1(m, i) : 0;
}

uint16_t model_layer_tensor_spec_offset(const struct layer_tensor_spec *sp) {
	return sp->offset;
}

static bool spec_applies(const layer_tensor_spec *sp, const model *m, int i) {
	if (sp->applies && !sp->applies(m, i))
		return false;
	if (m->variant && m->variant->layer_spec_applies && !m->variant->layer_spec_applies(m, sp, i))
		return false;
	return true;
}

static bool spec_validate_applies(const layer_tensor_spec *sp, const model *m, int i) {
	if (sp->validate_applies)
		return sp->validate_applies(m, i);
	return spec_applies(sp, m, i);
}

static weight_ref *spec_ref(layer_weights *L, const layer_tensor_spec *sp) {
	return (weight_ref *)((char *)L + sp->offset);
}

static status_code load_spec_tensor(const model *m, const gguf_ctx *g, int i, layer_weights *L,
									const layer_tensor_spec *sp) {
	if (!sp->fmt || !spec_applies(sp, m, i))
		return OK;
	char			   tname[128] = {0};
	const gguf_tensor *t		  = spec_find_load_tensor(g, sp, i, tname, sizeof(tname));
	weight_ref		  *ref		  = spec_ref(L, sp);
	if (!t) {
		if (sp->load_mode == LAYER_LOAD_OPTIONAL)
			return OK;
		if (sp->load_mode == LAYER_LOAD_ATTN_V) {
			if (!model_layer_has_kv(m, i)) {
				L->has_own_v = 0;
				DEBUG("blk.%d.attn_v.weight not present (shared-KV layer); V reused from "
					  "KV-store layer",
					  i);
				return OK;
			}
			if (m->arch_info->has_variable_layer_dims && L->is_global_layer) {
				L->has_own_v = 0;
				DEBUG("blk.%d.attn_v.weight not present (global attention layer); using K=V "
					  "weight sharing for this layer",
					  i);
				return OK;
			}
		}
		spec_format(sp->fmt, i, tname, sizeof(tname));
		ERROR("model_load: missing required tensor '%s'", tname);
		return ERR_FORMAT;
	}
	if ((sp->flags & LAYER_SPEC_LOAD_F32) && t->type != GGML_TYPE_F32) {
		ERROR("model_load: '%s' must be %s but is %s", tname, ggml_type_name(GGML_TYPE_F32),
			  ggml_type_name(t->type));
		return ERR_FORMAT;
	}
	ref->host_ptr = t->data;
	ref->type	  = t->type;
	return OK;
}

static int validate_layer_specs(const model *m, const gguf_ctx *g, int i, char *tname,
								size_t tname_sz) {
	for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++) {
		const layer_tensor_spec *sp = &layer_specs[si];
		if (!sp->fmt || !spec_validate_applies(sp, m, i))
			continue;
		if (sp->validate_dims == LAYER_VD_NONE && sp->validate_f32 == LAYER_VF_NONE)
			continue;
		if (sp->validate_f32 == LAYER_VF_IF_PRESENT) {
			for (int k = 0; k < 3; k++) {
				const char *fmt = spec_fmt_at(sp, k);
				if (!fmt)
					continue;
				spec_format(fmt, i, tname, tname_sz);
				if (require_tensor_f32_if_present(g, tname))
					return -1;
			}
			continue;
		}
		if (sp->validate_dims == LAYER_VD_NONE)
			continue;
		uint64_t d0, d1;
		spec_dims(sp, m, i, &d0, &d1);
		char matched[128] = {0};
		bool found		  = false;
		for (int k = 0; k < 3; k++) {
			const char *fmt = spec_fmt_at(sp, k);
			if (!fmt)
				continue;
			spec_format(fmt, i, tname, tname_sz);
			const gguf_tensor *t = gguf_find_tensor(g, tname);
			if (!t)
				continue;
			if (sp->validate_dims == LAYER_VD_PRESENT_ONLY) {
				snprintf(matched, sizeof(matched), "%s", tname);
				found = true;
				break;
			}
			if (t->n_dims != sp->ndims || t->dims[0] != d0 || (sp->ndims == 2 && t->dims[1] != d1))
				continue;
			snprintf(matched, sizeof(matched), "%s", tname);
			found = true;
			break;
		}
		if (!found) {
			spec_format(sp->fmt, i, tname, tname_sz);
			if (sp->validate_dims == LAYER_VD_PRESENT_ONLY)
				ERROR("model: missing required tensor '%s'", tname);
			else
				ERROR("model: %s has wrong shape", tname);
			return -1;
		}
		if (sp->validate_f32 == LAYER_VF_REQUIRED || sp->validate_f32 == LAYER_VF_IF_PRESENT) {
			if (require_tensor_f32_if_present(g, matched))
				return -1;
		}
	}
	return 0;
}

static int validate_qwen4_dims(const model *m, const gguf_ctx *g) {
	char	 tname[128];
	uint64_t hc_dim = (uint64_t)m->kda.hc_count * m->dim;
	if (require_dims_2d(g, "token_embd.weight", m->dim, m->vocab_size) ||
		require_dims_1d(g, "output_hc_norm.weight", hc_dim) ||
		require_dims_2d(g, "per_layer_token_embd.weight", m->ngram.head_dim, m->ngram.total_rows))
		return -1;
	for (int i = 0; i < m->n_layers; i++) {
		if (validate_layer_specs(m, g, i, tname, sizeof(tname)))
			return -1;
	}
	if (m->ngram.n_layers != 1)
		return -1;
	return 0;
}

static int validate_moe_experts(const model *m, const gguf_ctx *g, int i) {
	char tname[160];
	snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_up_exps.weight", i);
	if (gguf_find_tensor(g, tname)) {
		if (check_expert_tensor_dims(g, tname, m->dim, (uint64_t)2 * m->moe.moe_intermediate,
									 m->moe.n_experts))
			return -1;
	} else {
		snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_exps.weight", i);
		if (gguf_find_tensor(g, tname) &&
			check_expert_tensor_dims(g, tname, m->dim, (uint64_t)m->moe.moe_intermediate,
									 m->moe.n_experts))
			return -1;
		snprintf(tname, sizeof(tname), "blk.%d.ffn_up_exps.weight", i);
		if (gguf_find_tensor(g, tname) &&
			check_expert_tensor_dims(g, tname, m->dim, (uint64_t)m->moe.moe_intermediate,
									 m->moe.n_experts))
			return -1;
	}
	snprintf(tname, sizeof(tname), "blk.%d.ffn_down_exps.weight", i);
	if (gguf_find_tensor(g, tname) &&
		check_expert_tensor_dims(g, tname, m->moe.moe_intermediate, m->dim, m->moe.n_experts))
		return -1;
	return 0;
}

static int validate_model_dims(const model *m, const gguf_ctx *g) {
	char tname[128];
	if (m->arch == ARCH_QWEN4)
		return validate_qwen4_dims(m, g);

	if (require_dims_2d(g, "token_embd.weight", m->dim, m->vocab_size))
		return -1;
	if (check_dims_1d(g, "output_norm.weight", m->dim) != 0 &&
		check_dims_1d(g, "token_embd_norm.weight", m->dim) != 0) {
		ERROR("model: missing or wrong-shape output norm tensor");
		return -1;
	}
	if (require_tensor_f32_if_present(g, "output_norm.weight") ||
		require_tensor_f32_if_present(g, "token_embd_norm.weight"))
		return -1;
	if (m->has_per_layer_embeddings &&
		require_tensor_f32_if_present(g, "per_layer_proj_norm.weight"))
		return -1;
	if (!m->tie_embeddings && m->output_w.host_ptr) {
		if (require_dims_2d(g, "output.weight", m->dim, m->vocab_size))
			return -1;
	}

	if (m->arch_info->is_mla) {
		if (m->mla.qk_head != m->mla.qk_nope + m->mla.qk_rope) {
			ERROR("model: MLA dims inconsistent: qk_head=%d but qk_nope(%d) + "
				  "qk_rope(%d) = %d; the query head must be nope+rope",
				  m->mla.qk_head, m->mla.qk_nope, m->mla.qk_rope, m->mla.qk_nope + m->mla.qk_rope);
			return -1;
		}
		if (m->mla.qk_head > HEAD_DIM_MAX || m->mla.v_head > HEAD_DIM_MAX ||
			m->mla.kv_lora > HEAD_DIM_MAX) {
			ERROR("model: MLA head dims exceed supported maximum %d "
				  "(qk_head=%d v_head=%d kv_lora=%d)",
				  HEAD_DIM_MAX, m->mla.qk_head, m->mla.v_head, m->mla.kv_lora);
			return -1;
		}
	}

	for (int i = 0; i < m->n_layers; i++) {
		if (layer_has_bindings(m, i))
			continue;
		int head_dim = model_layer_head_dim(m, i);
		if (head_dim > HEAD_DIM_MAX) {
			ERROR("model: layer %d head_dim=%d exceeds supported maximum %d", i, head_dim,
				  HEAD_DIM_MAX);
			return -1;
		}
		if (validate_layer_specs(m, g, i, tname, sizeof(tname)))
			return -1;
		if (pred_hybrid_gdn(m, i)) {
			const model_hybrid_params *q = &m->hybrid;
			snprintf(tname, sizeof(tname), "blk.%d.ssm_a", i);
			const gguf_tensor *ta = gguf_find_tensor(g, tname);
			if (ta && ta->data && ta->type == GGML_TYPE_F32) {
				const float *av = (const float *)ta->data;
				for (uint32_t h = 0; h < (uint32_t)q->n_value_heads && h < ta->dims[0]; h++) {
					if (av[h] > 0.0f) {
						ERROR("model: %s[%u]=%g > 0 violates the GDN convention "
							  "ssm_a = -exp(A_log) <= 0; the file appears to store "
							  "raw A_log values, which this engine does not accept",
							  tname, h, (double)av[h]);
						return -1;
					}
				}
			}
		}
		if (pred_moe_layer_non_qwen4(m, i)) {
			if (validate_moe_experts(m, g, i))
				return -1;
		}
	}

	return 0;
}

int model_layer_tensor_specs_for_layer(const model *m, int li, model_layer_tensor_desc *out,
									   int max) {
	int count = 0;
	for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++) {
		const layer_tensor_spec *sp = &layer_specs[si];
		if (!sp->fmt || !spec_applies(sp, m, li))
			continue;
		if (out && count < max) {
			model_layer_tensor_desc *d = &out[count];
			d->offset				   = sp->offset;
			d->ndims				   = sp->ndims;
			spec_dims(sp, m, li, &d->d0, &d->d1);
			spec_format(sp->fmt, li, d->name, sizeof(d->name));
		}
		count++;
	}
	return count;
}

static int cmp_tensor_slot(const void *a, const void *b) {
	const model_tensor_slot *x = (const model_tensor_slot *)a;
	const model_tensor_slot *y = (const model_tensor_slot *)b;
	if ((uintptr_t)x->data < (uintptr_t)y->data)
		return -1;
	if ((uintptr_t)x->data > (uintptr_t)y->data)
		return 1;
	return 0;
}

static void tensor_release_index_ensure(model *m) {
	if (m->tensor_data_order || m->gctx.n_tensors == 0)
		return;
	size_t live = 0;
	for (size_t i = 0; i < m->gctx.n_tensors; i++)
		if (m->gctx.tensors[i].data)
			live++;
	model_tensor_slot *order = xmalloc(live * sizeof(*order));
	size_t			   w	 = 0;
	for (size_t i = 0; i < m->gctx.n_tensors; i++)
		if (m->gctx.tensors[i].data) {
			order[w].data		= m->gctx.tensors[i].data;
			order[w].tensor_idx = i;
			w++;
		}
	qsort(order, live, sizeof(*order), cmp_tensor_slot);
	m->tensor_data_order   = order;
	m->tensor_data_order_n = live;
}

static void tensor_release_index_invalidate(model *m) {
	XFREE(m->tensor_data_order);
	m->tensor_data_order_n = 0;
}

static gguf_tensor *owned_tensor_for_ptr(model *m, const void *ptr) {
	if (!ptr || mapped_pages_live(m) || !m->gctx.owns_tensor_data)
		return NULL;
	tensor_release_index_ensure(m);
	uintptr_t key = (uintptr_t)ptr;
	size_t	  lo = 0, hi = m->tensor_data_order_n;
	while (lo < hi) {
		size_t	  mid = lo + (hi - lo) / 2;
		uintptr_t d	  = (uintptr_t)m->tensor_data_order[mid].data;
		if (d < key)
			lo = mid + 1;
		else if (d > key)
			hi = mid;
		else {
			gguf_tensor *t = &m->gctx.tensors[m->tensor_data_order[mid].tensor_idx];
			return t->data == ptr ? t : NULL;
		}
	}
	return NULL;
}

static int weight_retains_host_copy(const model *m, const gguf_tensor *t) {
	if (!t->data)
		return 0;
	if (gguf_tensor_is_eager(t))
		return 1;
	if (m->tie_embeddings && t->data == m->tok_embd.host_ptr)
		return 1;
	if (!m->has_per_layer_embeddings)
		return 0;
	int is_ple_host = t->data == m->layer_dims.per_layer_tok_embd.host_ptr ||
					  t->data == m->layer_dims.per_layer_model_proj.host_ptr ||
					  t->data == m->layer_dims.per_layer_proj_norm_w.host_ptr;
	return is_ple_host;
}

static status_code ensure_tensor_loaded(model *m, const void *host_ptr) {
	gguf_tensor *t = owned_tensor_for_ptr(m, host_ptr);
	if (!t || t->loaded)
		return OK;
	status_code s = gguf_sparse_read_tensor(&m->gctx, t);
	if (s != OK)
		return s;
	return t->loaded ? OK : ERR_IO;
}

static void release_original_weight_data(model *m, const void *host_ptr, size_t bytes);

static status_code upload_shared_desc(model *m, const tensor_desc *desc, size_t bytes,
									  backend *target, buffer *out) {
	mem_alloc  *a	 = NULL;
	void	   *host = NULL;
	status_code s	 = mem_store_alloc(m->mem_store, bytes, &a, &host);
	if (s != OK)
		return s;
	s = tensor_desc_read(desc, 0, host, bytes);
	if (s != OK) {
		mem_store_release_alloc(m->mem_store, a);
		return s;
	}
	s = mem_store_view(m->mem_store, a, 0, bytes, target, out);
	if (s != OK)
		mem_store_release_alloc(m->mem_store, a);
	return s;
}

static status_code upload_tensor_to(model *m, const void *host_ptr, gguf_tensor *owned,
									uint32_t type, int n_dims, uint64_t d0, uint64_t d1,
									weight_class wc, backend *target_backend, buffer *out,
									int repack) {
	tensor_desc desc = {
		.type	   = type,
		.n_dims	   = n_dims,
		.dims	   = {d0, d1, 0, 0},
		.host_data = host_ptr,
		.repack	   = repack,
	};
	backend *home	   = backend_weight_home(target_backend ? target_backend : m->backend, wc);
	int		 home_host = backend_has_cap(home, BCAP_IS_HOST);
	if (!owned)
		owned = owned_tensor_for_ptr(m, host_ptr);
	gguf_tensor_source source = {&m->gctx, owned};
	desc.name				  = owned ? owned->name : NULL;
	if (!home_host && owned && !owned->loaded && !weight_retains_host_copy(m, owned)) {
		desc.read_fn  = gguf_tensor_read;
		desc.read_ctx = &source;
	} else {
		status_code ls = ensure_tensor_loaded(m, host_ptr);
		if (ls != OK)
			return ls;
	}
	desc.release_host_source = !home_host && host_ptr_in_map(m, host_ptr);
	size_t bytes			 = ggml_row_size(type, (size_t)d0) * (n_dims == 1 ? 1u : (size_t)d1);
	if (m->mem_store) {
		status_code ss =
			upload_shared_desc(m, &desc, bytes, target_backend ? target_backend : m->backend, out);
		if (ss == OK) {
			release_original_weight_data(m, host_ptr, bytes);
			return OK;
		}
	}

	status_code s = home->buffer_alloc_weight(home, &desc, out);
	if (s != OK)
		return s;

	if (!backend_has_cap(home, BCAP_IS_HOST)) {
		release_original_weight_data(m, host_ptr, bytes);
		out->host_ptr = NULL;
	}

	return OK;
}

static void release_original_weight_data(model *m, const void *host_ptr, size_t bytes) {
	if (!host_ptr || bytes == 0)
		return;
	if (m->tie_embeddings && host_ptr == m->tok_embd.host_ptr)
		return;

	if (mapped_pages_live(m)) {
		madvise_dontneed(m->gctx.map, m->gctx.map_size, host_ptr, bytes);
		return;
	}
	gguf_tensor *t = owned_tensor_for_ptr(m, host_ptr);
	if (!t || weight_retains_host_copy(m, t))
		return;
	XFREE(t->data_alloc);
	t->data	  = NULL;
	t->loaded = 0;
}

int model_should_repack(uint32_t type, const char *repack_config) {
	if (!repack_config)
		return type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q4_0 ||
			   type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
			   type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K ||
			   type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_TQ1_0 ||
			   type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
			   type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
			   type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
			   type == GGML_TYPE_IQ4_XS;
	if (strcmp(repack_config, "all") == 0)
		return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
			   type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q4_0 ||
			   type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
			   type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K ||
			   type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_TQ1_0 ||
			   type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
			   type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
			   type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
			   type == GGML_TYPE_IQ4_XS;
	if (strcmp(repack_config, "none") == 0)
		return 0;

	const char *name = ggml_type_name(type);
	if (!name)
		return 0;
	const char *p = repack_config;
	while (*p) {
		const char *comma = strchr(p, ',');
		size_t		len	  = comma ? (size_t)(comma - p) : strlen(p);
		if (strlen(name) == len && strncmp(p, name, len) == 0)
			return 1;
		if (!comma)
			break;
		p = comma + 1;
	}
	return 0;
}

void model_repack_table_build(model *m) {
	memset(m->repack_table, 0, sizeof(m->repack_table));
	const char *cfg = m->repack_config;
	if (!cfg || strcmp(cfg, "all") == 0) {
		for (uint32_t t = 0; t < MODEL_REPACK_TABLE_SIZE; t++)
			m->repack_table[t] = model_should_repack(t, cfg) ? 1 : 0;
	} else if (strcmp(cfg, "none") == 0) {
	} else {
		const char *p = cfg;
		while (*p) {
			while (*p == ' ' || *p == '\t')
				p++;
			const char *comma = strchr(p, ',');
			size_t		len	  = comma ? (size_t)(comma - p) : strlen(p);
			while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t'))
				len--;
			if (len > 0) {
				for (uint32_t t = 0; t < MODEL_REPACK_TABLE_SIZE; t++) {
					const char *name = ggml_type_name(t);
					if (name && strlen(name) == len && strncmp(p, name, len) == 0)
						m->repack_table[t] = 1;
				}
			}
			if (!comma)
				break;
			p = comma + 1;
		}
	}
	m->repack_table_valid = true;
}

static status_code host_repack_weight(backend *home, const void *src, void *dst, uint32_t type,
									  int n_rows, int k) {
	if (!home || !home->repack_weight)
		return ERR_UNSUPPORTED;
	return home->repack_weight(home, type, src, dst, n_rows, k);
}

static void fill_expert_desc(struct expert_desc *ed, const void *gate_w, const void *up_w,
							 const void *down_w, uint16_t gate_type, uint16_t up_type,
							 uint16_t down_type, bool gate_up_fused, uint64_t gate_off,
							 uint64_t up_off, uint64_t down_off) {
	ed->gate_w		  = gate_w;
	ed->up_w		  = up_w;
	ed->down_w		  = down_w;
	ed->gate_type	  = gate_type;
	ed->up_type		  = up_type;
	ed->down_type	  = down_type;
	ed->gate_up_fused = gate_up_fused;
	ed->gate_scale	  = 1.0f;
	ed->up_scale	  = 1.0f;
	ed->down_scale	  = 1.0f;
	ed->gate_off	  = gate_off;
	ed->up_off		  = up_off;
	ed->down_off	  = down_off;
}

static status_code upload_tensor_repack_to(model *m, const void *host_ptr, uint32_t *type_io,
										   int n_dims, uint64_t d0, uint64_t d1, weight_class wc,
										   backend *target_backend, buffer *out) {
	uint32_t type = type_io ? *type_io : (host_ptr ? GGML_TYPE_F32 : 0);
	backend *home = backend_weight_home(target_backend ? target_backend : m->backend, wc);

	int home_is_cpu = backend_has_cap(home, BCAP_IS_HOST);

	int remote	   = backend_has_cap(home, BCAP_REMOTE);
	int can_repack = home_is_cpu || remote || (home && home->repack_plan && home->repack_weight);
	int do_repack  = can_repack && n_dims == 2 && wc == WCLASS_MATMUL && d0 > 0 && d1 > 0 &&
					model_should_repack_cached(m, type);

	uint32_t re_type = 0;
	if (do_repack && home->repack_plan)
		home->repack_plan(home, type, d0, d1, &re_type);

	if (re_type && remote) {
		status_code s =
			upload_tensor_to(m, host_ptr, NULL, type, n_dims, d0, d1, wc, target_backend, out, 1);
		if (s != OK)
			return s;
		out->size = ggml_row_size(re_type, (size_t)d0) * (size_t)d1;
		if (type_io)
			*type_io = re_type;
		return OK;
	}

	if (re_type) {
		status_code ls = ensure_tensor_loaded(m, host_ptr);
		if (ls != OK)
			return ls;
		int	   k			 = (int)d0;
		int	   n_rows		 = (int)d1;
		size_t src_row_bytes = ggml_row_size(type, (size_t)k);
		size_t src_total	 = src_row_bytes * (size_t)n_rows;
		size_t dst_row_bytes = ggml_row_size(re_type, (size_t)k);
		size_t dst_rows		 = ((size_t)n_rows + 7u) & ~(size_t)7u;
		size_t dst_total	 = dst_row_bytes * dst_rows;
		size_t logical_total = dst_row_bytes * (size_t)n_rows;

		if (m->mem_store) {
			mem_alloc  *a	 = NULL;
			void	   *host = NULL;
			status_code s	 = mem_store_alloc(m->mem_store, dst_total, &a, &host);
			if (s != OK) {
				mem_store_release_alloc(m->mem_store, a);
				return s;
			}
			s = host_repack_weight(home, host_ptr, host, type, n_rows, k);
			if (s == OK && dst_rows > (size_t)n_rows)
				memset((uint8_t *)host + dst_row_bytes * (size_t)n_rows, 0,
					   dst_row_bytes * (dst_rows - (size_t)n_rows));
			if (s == OK)
				s = mem_store_view(m->mem_store, a, 0, dst_total,
								   target_backend ? target_backend : m->backend, out);
			if (s != OK) {
				mem_store_release_alloc(m->mem_store, a);
				return s;
			}
			release_original_weight_data(m, host_ptr, src_total);
			if (type_io)
				*type_io = re_type;
			return OK;
		}

		void	   *repacked = xmalloc_huge(logical_total);
		status_code prs		 = host_repack_weight(home, host_ptr, repacked, type, n_rows, k);
		if (prs != OK) {
			xfree(repacked);
			return prs;
		}

		tensor_desc desc = {
			.type	   = re_type,
			.n_dims	   = n_dims,
			.dims	   = {d0, d1, 0, 0},
			.host_data = repacked,
		};
		status_code s = home->buffer_alloc_weight(home, &desc, out);
		if (s != OK) {
			xfree(repacked);
			return s;
		}

		if (out->handle != repacked)
			xfree(repacked);
		out->host_ptr = NULL;
		out->size	  = logical_total;

		release_original_weight_data(m, host_ptr, src_total);

		if (type_io)
			*type_io = re_type;
		return OK;
	}

	return upload_tensor_to(m, host_ptr, NULL, type, n_dims, d0, d1, wc, target_backend, out, 0);
}

static status_code dequant_base_row(void *ctx, uint32_t type, const void *src, int n_elems,
									float *dst) {
	backend *dq = ctx;
	return dq->dequant_row(dq, type, src, n_elems, dst);
}

static status_code dequant_weight_to_f32(const backend *dev, const void **w, uint32_t *type,
										 size_t row_len, size_t n_rows) {
	if (*type == GGML_TYPE_F32)
		return OK;
	backend *dq = (backend *)dev;
	if (!dq || !dq->dequant_row) {
		backend_report_host_fallback(dev, "weight_dequant", HFB_WEIGHT_TYPE,
									 "weight type '%s' (type=%u) has no native device upload path; "
									 "dequantized to f32 on host (cpu) before upload",
									 ggml_type_name(*type), *type);
		dq = backend_host();
	}
	if (!dq || !dq->dequant_row)
		return ERR_UNSUPPORTED;
	size_t		   row_bytes = ggml_row_size(*type, row_len);
	float		  *f32_buf	 = xnew(float, n_rows *row_len);
	const uint8_t *src		 = *w;
	for (size_t r = 0; r < n_rows; r++) {
		status_code s;
		if (repack_supported(*type))
			s = repack_row_f32(dq, dequant_base_row, *type, *w, (int)r, (int)row_len,
							   f32_buf + (r * row_len));
		else
			s = dq->dequant_row(dq, *type, src + (r * row_bytes), (int)row_len,
								f32_buf + (r * row_len));
		if (s != OK) {
			xfree(f32_buf);
			return s;
		}
	}
	*w	  = f32_buf;
	*type = GGML_TYPE_F32;
	return OK;
}

static int dequant_ref_to_host_f32(model *m, weight_ref *ref, size_t row_len, size_t n_rows,
								   backend *dev) {
	if (ensure_tensor_loaded(m, ref->host_ptr) != OK)
		return 0;
	const void *orig  = ref->host_ptr;
	size_t		bytes = ggml_row_size(ref->type, row_len) * n_rows;
	if (ref->type == GGML_TYPE_F32) {
		void *copy = xmalloc(bytes);
		memcpy(copy, orig, bytes);
		ref->host_ptr = copy;
	} else if (dequant_weight_to_f32(dev, &ref->host_ptr, &ref->type, row_len, n_rows) != OK) {
		return 0;
	}
	release_original_weight_data(m, orig, bytes);
	return 1;
}

static int dequant_ref_to_f32(model *m, weight_ref *ref, size_t row_len, size_t n_rows) {
	if (ref->type == GGML_TYPE_F32)
		return 0;
	backend *dev = m->backend;
	if (dev && dev->dequant_type_native && dev->dequant_weight &&
		dev->dequant_type_native(dev, ref->type, (int)row_len)) {
		ref->dequant_native = 1;
		ref->dequant_cols	= row_len;
		ref->dequant_rows	= n_rows;
		return 0;
	}
	return dequant_ref_to_host_f32(m, ref, row_len, n_rows, m->backend);
}

static void *build_fused_gate_up(model *m, const void *gate_w, const void *up_w, uint32_t type,
								 uint64_t dim, uint64_t intermediate) {
	if (ensure_tensor_loaded(m, gate_w) != OK || ensure_tensor_loaded(m, up_w) != OK)
		return NULL;
	size_t	 row_stride = ggml_row_size(type, dim);
	size_t	 half_bytes = row_stride * intermediate;
	uint8_t *buf		= xmalloc(half_bytes * 2);
	memcpy(buf, gate_w, half_bytes);
	memcpy(buf + half_bytes, up_w, half_bytes);

	if (mapped_pages_live(m)) {
		madvise_dontneed(m->gctx.map, m->gctx.map_size, gate_w, half_bytes);
		madvise_dontneed(m->gctx.map, m->gctx.map_size, up_w, half_bytes);
	}

	return buf;
}

static void *build_fused_qkv(model *m, const layer_weights *L, int has_kv, int has_own_v,
							 uint32_t type, uint64_t dim, uint64_t q_rows, uint64_t kv_rows,
							 uint64_t *total_rows_out) {
	if (!has_kv || !L->wk.host_ptr)
		return NULL;
	if (has_own_v && !L->wv.host_ptr)
		return NULL;
	if (ensure_tensor_loaded(m, L->wq.host_ptr) != OK ||
		ensure_tensor_loaded(m, L->wk.host_ptr) != OK ||
		(has_own_v && ensure_tensor_loaded(m, L->wv.host_ptr) != OK))
		return NULL;
	size_t	 row_stride = ggml_row_size(type, dim);
	size_t	 q_bytes	= row_stride * q_rows;
	size_t	 kv_bytes	= row_stride * kv_rows;
	size_t	 total		= q_bytes + (has_kv ? kv_bytes : 0) + (has_own_v && has_kv ? kv_bytes : 0);
	uint8_t *buf		= xmalloc(total);
	memcpy(buf, L->wq.host_ptr, q_bytes);
	size_t off = q_bytes;
	if (has_kv) {
		memcpy(buf + off, L->wk.host_ptr, kv_bytes);
		off += kv_bytes;
	}
	if (has_own_v && has_kv) {
		memcpy(buf + off, L->wv.host_ptr, kv_bytes);
		off += kv_bytes;
	}
	*total_rows_out = off / row_stride;

	if (mapped_pages_live(m)) {
		madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wq.host_ptr, q_bytes);
		if (has_kv)
			madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wk.host_ptr, kv_bytes);
		if (has_own_v && has_kv)
			madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wv.host_ptr, kv_bytes);
	}
	return buf;
}

static status_code upload_fused_gate_up_repack(model *m, const void *gate_w, const void *up_w,
											   uint32_t type, uint64_t dim, uint64_t intermediate,
											   backend *target_backend, buffer *out,
											   uint32_t *type_out) {
	backend *home =
		backend_weight_home(target_backend ? target_backend : m->backend, WCLASS_MATMUL);
	if (!home || !backend_has_cap(home, BCAP_IS_HOST))
		return ERR_FALLBACK;

	uint32_t re_type = 0;
	if (home->repack_plan)
		home->repack_plan(home, type, dim, intermediate, &re_type);

	if (!re_type || !model_should_repack_cached(m, type))
		return ERR_FALLBACK;
	status_code ls = ensure_tensor_loaded(m, gate_w);
	if (ls == OK)
		ls = ensure_tensor_loaded(m, up_w);
	if (ls != OK)
		return ls;

	size_t src_row_bytes = ggml_row_size(type, (size_t)dim);
	size_t dst_row_bytes = ggml_row_size(re_type, (size_t)dim);
	size_t half_src		 = src_row_bytes * (size_t)intermediate;
	size_t half_dst		 = dst_row_bytes * (size_t)intermediate;

	void	   *repacked = xmalloc_huge(half_dst * 2);
	status_code prs = host_repack_weight(home, gate_w, repacked, type, (int)intermediate, (int)dim);
	if (prs != OK) {
		xfree(repacked);
		return prs;
	}
	prs = host_repack_weight(home, up_w, (uint8_t *)repacked + half_dst, type, (int)intermediate,
							 (int)dim);
	if (prs != OK) {
		xfree(repacked);
		return prs;
	}

	if (mapped_pages_live(m)) {
		madvise_dontneed(m->gctx.map, m->gctx.map_size, gate_w, half_src);
		madvise_dontneed(m->gctx.map, m->gctx.map_size, up_w, half_src);
	}

	tensor_desc desc = {
		.type	   = re_type,
		.n_dims	   = 2,
		.dims	   = {dim, 2 * intermediate, 0, 0},
		.host_data = repacked,
	};
	status_code s = home->buffer_alloc_weight(home, &desc, out);
	if (s != OK) {
		xfree(repacked);
		return s;
	}

	if (out->handle != repacked)
		xfree(repacked);
	out->host_ptr = NULL;
	out->size	  = half_dst * 2;
	*type_out	  = re_type;
	return OK;
}

static status_code upload_fused_qkv_repack(model *m, const layer_weights *L, int has_kv,
										   int has_own_v, uint32_t type, uint64_t dim,
										   uint64_t q_rows, uint64_t kv_rows,
										   backend *target_backend, buffer *out, uint32_t *type_out,
										   uint64_t *total_rows_out) {
	backend *home =
		backend_weight_home(target_backend ? target_backend : m->backend, WCLASS_MATMUL);
	if (!home || !backend_has_cap(home, BCAP_IS_HOST))
		return ERR_FALLBACK;
	if (!has_kv || !L->wq.host_ptr || !L->wk.host_ptr)
		return ERR_FALLBACK;
	if (has_own_v && !L->wv.host_ptr)
		return ERR_FALLBACK;

	uint64_t total_rows = q_rows + (uint64_t)kv_rows + (uint64_t)(has_own_v ? kv_rows : 0);

	uint32_t re_type = 0;
	if (home->repack_plan)
		home->repack_plan(home, type, dim, total_rows, &re_type);

	if (!re_type || !model_should_repack_cached(m, type))
		return ERR_FALLBACK;
	int rows_per_group = repack_rows_per_group(re_type);
	if (rows_per_group <= 0 || q_rows % (uint64_t)rows_per_group ||
		kv_rows % (uint64_t)rows_per_group)
		return ERR_FALLBACK;
	status_code ls = ensure_tensor_loaded(m, L->wq.host_ptr);
	if (ls == OK)
		ls = ensure_tensor_loaded(m, L->wk.host_ptr);
	if (ls == OK && has_own_v)
		ls = ensure_tensor_loaded(m, L->wv.host_ptr);
	if (ls != OK)
		return ls;

	size_t src_row_bytes = ggml_row_size(type, (size_t)dim);
	size_t dst_row_bytes = ggml_row_size(re_type, (size_t)dim);
	size_t q_src		 = src_row_bytes * (size_t)q_rows;
	size_t kv_src		 = src_row_bytes * (size_t)kv_rows;
	size_t total_dst	 = dst_row_bytes * (size_t)total_rows;

	void	   *repacked = xmalloc_huge(total_dst);
	uint8_t	   *dst		 = repacked;
	status_code prs = host_repack_weight(home, L->wq.host_ptr, dst, type, (int)q_rows, (int)dim);
	if (prs != OK) {
		xfree(repacked);
		return prs;
	}
	dst += (size_t)q_rows * dst_row_bytes;
	prs = host_repack_weight(home, L->wk.host_ptr, dst, type, (int)kv_rows, (int)dim);
	if (prs != OK) {
		xfree(repacked);
		return prs;
	}
	dst += (size_t)kv_rows * dst_row_bytes;
	if (has_own_v) {
		prs = host_repack_weight(home, L->wv.host_ptr, dst, type, (int)kv_rows, (int)dim);
		if (prs != OK) {
			xfree(repacked);
			return prs;
		}
	}

	if (mapped_pages_live(m)) {
		madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wq.host_ptr, q_src);
		madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wk.host_ptr, kv_src);
		if (has_own_v)
			madvise_dontneed(m->gctx.map, m->gctx.map_size, L->wv.host_ptr, kv_src);
	}

	tensor_desc desc = {
		.type	   = re_type,
		.n_dims	   = 2,
		.dims	   = {dim, total_rows, 0, 0},
		.host_data = repacked,
	};
	status_code s = home->buffer_alloc_weight(home, &desc, out);
	if (s != OK) {
		xfree(repacked);
		return s;
	}

	if (out->handle != repacked)
		xfree(repacked);
	out->host_ptr	= NULL;
	out->size		= total_dst;
	*type_out		= re_type;
	*total_rows_out = total_rows;
	return OK;
}

static status_code upload_one_to(model *m, gguf_tensor *owned, weight_ref *ref, uint32_t wtype,
								 int ndims, uint64_t d0, uint64_t d1, weight_class wc,
								 backend *target) {
	ref->type = wtype;
	if (ref->dequant_native) {
		backend *home		 = backend_weight_home(target, wc);
		ref->dequant_native	 = 0;
		const uint32_t qtype = ref->type;
		size_t bytes = ggml_row_size(qtype, (size_t)ref->dequant_cols) * (size_t)ref->dequant_rows;
		status_code ls = ensure_tensor_loaded(m, ref->host_ptr);
		if (ls != OK)
			return ls;
		status_code ds =
			home->dequant_weight
				? home->dequant_weight(home, qtype, ref->host_ptr, (int)ref->dequant_rows,
									   (int)ref->dequant_cols, &ref->buf)
				: ERR_UNSUPPORTED;
		if (ds == OK) {
			release_original_weight_data(m, ref->host_ptr, bytes);
			ref->type		  = GGML_TYPE_F32;
			ref->buf.host_ptr = NULL;
			ref->host_ptr	  = NULL;
			return OK;
		}
		const void *orig	   = ref->host_ptr;
		status_code ds_dequant = dequant_weight_to_f32(target, &ref->host_ptr, &ref->type,
													   ref->dequant_cols, ref->dequant_rows);
		if (ds_dequant != OK)
			return ds_dequant;
		release_original_weight_data(m, orig, bytes);
	}
	return upload_tensor_to(m, ref->host_ptr, owned, ref->type, ndims, d0, d1, wc, target,
							&ref->buf, 0);
}

static status_code upload_one_repack_to(model *m, weight_ref *ref, int ndims, uint64_t d0,
										uint64_t d1, weight_class wc, backend *target) {
	return upload_tensor_repack_to(m, ref->host_ptr, &ref->type, ndims, d0, d1, wc, target,
								   &ref->buf);
}

static status_code upload_bound_tensors(model *m, int li) {
	backend *be = li < 0 ? m->backend : model_layer_backend(m, li);
	for (struct model_tensor_binding *b = m->bindings; b; b = b->next) {
		if (b->layer != li)
			continue;
		const gguf_tensor *t  = b->tensor;
		status_code		   st = b->wc == WCLASS_MATMUL
									? upload_one_repack_to(m, &b->ref, t->n_dims, t->dims[0],
													   t->n_dims == 2 ? t->dims[1] : 1, b->wc, be)
									: upload_one_to(m, NULL, &b->ref, t->type, t->n_dims, t->dims[0],
												t->n_dims == 2 ? t->dims[1] : 1, b->wc, be);
		if (st != OK)
			return st;
	}
	return OK;
}

static int tied_output_shares_buffer(const model *m) {
	return m->tie_embeddings && m->tok_embd.buf.owner != NULL;
}

static int tied_output_repacks(model *m) {
	if (!m->tie_embeddings || m->skip_output_head ||
		!model_should_repack_cached(m, m->tok_embd.type))
		return 0;
	backend *home = backend_weight_home(m->backend, WCLASS_MATMUL);
	if (home != backend_weight_home(m->backend, WCLASS_EMBEDDING) || !home->embd_type_native ||
		!home->repack_plan || !home->repack_weight)
		return 0;
	uint32_t re_type = 0;
	home->repack_plan(home, m->tok_embd.type, m->dim, m->vocab_size, &re_type);
	return re_type && home->embd_type_native(home, re_type);
}

static status_code upload_tok_embd(model *m) {
	if (!tied_output_repacks(m))
		return upload_one_to(m, NULL, &m->tok_embd, m->tok_embd.type, 2, m->dim, m->vocab_size,
							 WCLASS_EMBEDDING, m->backend);
	status_code s =
		upload_one_repack_to(m, &m->tok_embd, 2, m->dim, m->vocab_size, WCLASS_MATMUL, m->backend);
	if (s == OK)
		m->output_w.type = m->tok_embd.type;
	return s;
}

static uint64_t embedding_upload_steps(const model *m) {
	return 3 + (m->has_per_layer_embeddings ? 3 : 0) + (m->rope_freqs_count > 0 ? 1 : 0);
}

static void progress_step(progress *prog) {
	progress_update(prog, prog->current + 1);
}

static status_code upload_embeddings(model *m, progress *prog) {
	status_code s;

	s = upload_tok_embd(m);
	if (s != OK) {
		ERROR("model_upload: token_embd upload failed (%d)", s);
		return s;
	}
	progress_step(prog);
	if (!m->tie_embeddings && mapped_pages_live(m)) {
		size_t embd_bytes = ggml_row_size(m->tok_embd.type, (size_t)m->dim) * (size_t)m->vocab_size;
		madvise_access_pattern(m->gctx.map, m->gctx.map_size, m->tok_embd.host_ptr, embd_bytes,
							   MADV_RANDOM);
	}
	if (m->arch == ARCH_QWEN4) {
		const uint64_t hc_dim = (uint64_t)m->kda.hc_count * m->dim;
		s = upload_one_to(m, NULL, &m->hc_head_norm_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM,
						  backend_host());
		if (s == OK)
			s = upload_one_to(m, NULL, &m->hc_head_down_w, m->hc_head_down_w.type, 2, hc_dim,
							  (uint64_t)m->kda.hc_low_rank, WCLASS_MATMUL, backend_host());
		if (s == OK)
			s = upload_one_to(m, NULL, &m->hc_head_up_w, m->hc_head_up_w.type, 2,
							  (uint64_t)m->kda.hc_low_rank, hc_dim, WCLASS_MATMUL, backend_host());
		if (s != OK) {
			ERROR("model_upload: qwen4 output hyper-connection upload failed (%d)", s);
			return s;
		}
	} else {
		s = upload_one_to(m, NULL, &m->output_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM,
						  m->backend);
		if (s != OK) {
			ERROR("model_upload: output_norm upload failed (%d)", s);
			return s;
		}
	}
	progress_step(prog);

	if (tied_output_shares_buffer(m)) {
		m->output_w.buf = m->tok_embd.buf;
	} else if (m->output_w.host_ptr && !m->skip_output_head) {
		s = upload_one_repack_to(m, &m->output_w, 2, m->dim, m->vocab_size, WCLASS_MATMUL,
								 m->backend);
		if (s != OK) {
			ERROR("model_upload: output head upload failed (%d)", s);
			return s;
		}
	}
	progress_step(prog);

	if (m->has_per_layer_embeddings) {
		gguf_tensor *ple	   = gguf_find_tensor_mut(&m->gctx, "per_layer_token_embd.weight");
		backend		*embd_home = backend_weight_home(m->backend, WCLASS_EMBEDDING);
		int			 host_only = ple_table_host_only(m);
		if (ple && !m->layer_dims.per_layer_tok_embd.host_ptr &&
			(host_only || backend_has_cap(embd_home, BCAP_IS_HOST))) {
			s = gguf_sparse_load_tensor(&m->gctx, ple);
			if (s != OK) {
				ERROR("model_upload: per_layer_token_embd load failed (%d)", s);
				return s;
			}
			m->layer_dims.per_layer_tok_embd.host_ptr = ple->data;
			tensor_release_index_invalidate(m);
		}
		if (!host_only) {
			s = upload_one_to(m, ple, &m->layer_dims.per_layer_tok_embd,
							  m->layer_dims.per_layer_tok_embd.type, 2,
							  (uint64_t)m->layer_dims.n_embd_per_layer * m->n_layers, m->vocab_size,
							  WCLASS_EMBEDDING, m->backend);
			if (s != OK) {
				ERROR("model_upload: per_layer_token_embd upload failed (%d)", s);
				return s;
			}
		}
		progress_step(prog);
		s = upload_one_repack_to(m, &m->layer_dims.per_layer_model_proj, 2, m->dim,
								 (uint64_t)m->layer_dims.n_embd_per_layer * m->n_layers,
								 WCLASS_MATMUL, m->backend);
		if (s != OK) {
			ERROR("model_upload: per_layer_model_proj upload failed (%d)", s);
			return s;
		}
		progress_step(prog);
		s = upload_one_to(m, NULL, &m->layer_dims.per_layer_proj_norm_w, GGML_TYPE_F32, 1,
						  m->layer_dims.n_embd_per_layer, 0, WCLASS_NORM, m->backend);
		if (s != OK) {
			ERROR("model_upload: per_layer_proj_norm upload failed (%d)", s);
			return s;
		}
		progress_step(prog);
	}
	if (m->rope_freqs_count > 0) {
		m->rope_freqs_w.host_ptr = m->rope_freqs;
		s = upload_one_to(m, NULL, &m->rope_freqs_w, GGML_TYPE_F32, 1, m->rope_freqs_count, 0,
						  WCLASS_MISC, m->backend);
		if (s != OK) {
			ERROR("model_upload: rope_freqs upload failed (%d)", s);
			return s;
		}
		const buffer *rb = &m->rope_freqs_w.buf;
		m->rope_freqs =
			rb->host_ptr
				? rb->host_ptr
				: (rb->mem ? (const float *)((const char *)rb->mem->host + rb->offset) : NULL);
		progress_step(prog);
	}
	return OK;
}

static backend *pick_backend(backend *layer_be, int layer_is_host, int has_op) {
	return layer_is_host || has_op ? layer_be : NULL;
}

static backend *spec_upload_backend(layer_upload_backend kind, backend *layer_be, backend *hc_be,
									backend *kda_be, backend *mla_be, backend *ple_be) {
	switch (kind) {
	case LAYER_BE_HOST:
	case LAYER_BE_QWEN4_HOST:
		return backend_host();
	case LAYER_BE_HC:
		return hc_be ? hc_be : backend_host();
	case LAYER_BE_KDA:
		return kda_be ? kda_be : backend_host();
	case LAYER_BE_MLA:
		return mla_be ? mla_be : layer_be;
	case LAYER_BE_PLE:
		return ple_be ? ple_be : backend_host();
	case LAYER_BE_LAYER:
	default:
		return layer_be;
	}
}

static status_code upload_layer_weights(model *m, int i, progress *prog) {
	status_code	   s;
	layer_weights *L			 = &m->layers[i];
	backend		  *layer_be		 = model_layer_backend(m, i);
	int			   layer_is_host = backend_has_cap(layer_be, BCAP_IS_HOST) ||
						(layer_be && layer_be->mem.access == BACKEND_MEM_HOST_PTR);
	backend *hc_be		= pick_backend(layer_be, layer_is_host,
									   m->arch != ARCH_QWEN4 && layer_be && layer_be->hc_pre);
	backend *ple_be		= pick_backend(layer_be, layer_is_host, 0);
	backend *kda_be		= pick_backend(layer_be, layer_is_host, layer_be && layer_be->kda);
	backend *mla_abs_be = pick_backend(layer_be, layer_is_host, layer_be && layer_be->mla_absorbed);
	backend *mla_be		= pick_backend(layer_be, layer_is_host, 0);
	if (m->arch_info->is_kda) {
		if (!mla_abs_be)
			mla_abs_be = backend_host();
		mla_be = mla_abs_be;
	} else {
		mla_be = layer_be;
	}

	int q_out		  = m->n_heads * model_layer_head_dim(m, i);
	int q_weight_out  = m->arch_info->has_attn_output_gate ? 2 * q_out : q_out;
	int kv_out		  = model_layer_kv_heads(m, i) * model_layer_head_dim(m, i);
	int intermediate  = model_layer_intermediate(m, i);
	int is_moe_layer  = model_layer_is_moe(m, i);
	L->qkv_fused	  = 0;
	L->qkv_fused_host = NULL;
	memset(&L->qkv_w.buf, 0, sizeof(L->qkv_w.buf));
	L->gate_up_fused	  = 0;
	L->gate_up_fused_host = NULL;
	L->shexp_fused		  = 0;
	L->shexp_fused_host	  = NULL;
	memset(&L->gate_w.buf, 0, sizeof(L->gate_w.buf));
	memset(&L->up_w.buf, 0, sizeof(L->up_w.buf));
	memset(&L->down_w.buf, 0, sizeof(L->down_w.buf));
	memset(&L->shexp_gate_w.buf, 0, sizeof(L->shexp_gate_w.buf));
	memset(&L->shexp_up_w.buf, 0, sizeof(L->shexp_up_w.buf));
	memset(&L->shexp_down_w.buf, 0, sizeof(L->shexp_down_w.buf));

	if (pred_attn_dense(m, i)) {
		int fuse_qkv = !m->mem_store && m->fuse_config && strstr(m->fuse_config, "qkv") != NULL &&
					   !m->arch_info->has_variable_layer_dims;
		if (fuse_qkv && L->wq.host_ptr && L->wq.type == L->wk.type &&
			(!L->has_own_v || L->wq.type == L->wv.type)) {
			uint64_t fused_rows = 0;
			uint32_t fused_type = L->wq.type;
			s = upload_fused_qkv_repack(m, L, model_layer_has_kv(m, i), L->has_own_v, L->wq.type,
										(uint64_t)m->dim, (uint64_t)q_weight_out, (uint64_t)kv_out,
										layer_be, &L->qkv_w.buf, &fused_type, &fused_rows);
			if (s == ERR_FALLBACK) {
				void *fused = build_fused_qkv(m, L, model_layer_has_kv(m, i), L->has_own_v,
											  L->wq.type, (uint64_t)m->dim, (uint64_t)q_weight_out,
											  (uint64_t)kv_out, &fused_rows);
				if (fused) {
					fused_type = L->wq.type;
					s = upload_tensor_repack_to(m, fused, &fused_type, 2, m->dim, fused_rows,
												WCLASS_MATMUL, layer_be, &L->qkv_w.buf);
					if (s != OK) {
						xfree(fused);
						return s;
					}
					if (L->qkv_w.buf.host_ptr == fused) {
						L->qkv_fused_host = fused;
					} else {
						xfree(fused);
						L->qkv_fused_host = NULL;
					}
				}
			} else if (s != OK) {
				return s;
			} else {
				L->qkv_fused_host = NULL;
			}
			if (s == OK) {
				size_t row_bytes = ggml_row_size(fused_type, m->dim);
				L->wq.type		 = fused_type;
				L->wk.type		 = fused_type;
				if (L->has_own_v)
					L->wv.type = fused_type;
				L->wq.buf = L->qkv_w.buf;
				L->wk.buf = buffer_slice(&L->qkv_w.buf, (size_t)q_weight_out * row_bytes,
										 (size_t)kv_out * row_bytes);
				if (L->has_own_v)
					L->wv.buf = buffer_slice(&L->qkv_w.buf,
											 ((size_t)q_weight_out + (size_t)kv_out) * row_bytes,
											 (size_t)kv_out * row_bytes);
				L->qkv_fused = 1;
				m->qkv_fused_layers++;
			}
		}
	}

	if (is_moe_layer) {
		if (m->moe.n_shared_experts > 0 && !m->mem_store &&
			L->shexp_gate_w.type == L->shexp_up_w.type) {
			int		 sh_inter	= m->moe.moe_intermediate * m->moe.n_shared_experts;
			uint32_t fused_type = L->shexp_gate_w.type;
			s					= upload_fused_gate_up_repack(
				  m, L->shexp_gate_w.host_ptr, L->shexp_up_w.host_ptr, L->shexp_gate_w.type,
				  (uint64_t)m->dim, (uint64_t)sh_inter, layer_be, &L->shexp_gate_w.buf, &fused_type);
			if (s == OK) {
				L->shexp_fused_host = NULL;
			} else {
				if (s != ERR_FALLBACK)
					return s;
				void *fused =
					build_fused_gate_up(m, L->shexp_gate_w.host_ptr, L->shexp_up_w.host_ptr,
										L->shexp_gate_w.type, (uint64_t)m->dim, (uint64_t)sh_inter);
				fused_type = L->shexp_gate_w.type;
				s		   = upload_tensor_repack_to(m, fused, &fused_type, 2, m->dim,
													 (uint64_t)2 * sh_inter, WCLASS_MATMUL, layer_be,
													 &L->shexp_gate_w.buf);
				if (s != OK) {
					xfree(fused);
					return s;
				}
				if (L->shexp_gate_w.buf.host_ptr != fused) {
					xfree(fused);
					L->shexp_fused_host = NULL;
				} else {
					L->shexp_fused_host = fused;
				}
			}
			L->shexp_gate_w.type = fused_type;
			L->shexp_up_w.type	 = fused_type;
			size_t srow_bytes	 = ggml_row_size(fused_type, (size_t)m->dim);
			L->shexp_up_w.buf	 = buffer_slice(&L->shexp_gate_w.buf, (size_t)sh_inter * srow_bytes,
												(size_t)sh_inter * srow_bytes);
			L->shexp_fused		 = 1;
		}
	} else if (!m->mem_store && L->gate_w.type == L->up_w.type &&
			   !m->arch_info->has_variable_layer_dims) {
		uint32_t	fused_type = L->gate_w.type;
		status_code fs		   = upload_fused_gate_up_repack(
			m, L->gate_w.host_ptr, L->up_w.host_ptr, L->gate_w.type, (uint64_t)m->dim,
			(uint64_t)intermediate, layer_be, &L->gate_up_w.buf, &fused_type);
		if (fs == ERR_FALLBACK) {
			void *fused =
				build_fused_gate_up(m, L->gate_w.host_ptr, L->up_w.host_ptr, L->gate_w.type,
									(uint64_t)m->dim, (uint64_t)intermediate);
			fused_type = L->gate_w.type;
			s		   = upload_tensor_repack_to(m, fused, &fused_type, 2, m->dim,
												 (uint64_t)2 * intermediate, WCLASS_MATMUL, layer_be,
												 &L->gate_up_w.buf);
			if (s != OK) {
				xfree(fused);
				return s;
			}
			if (L->gate_up_w.buf.host_ptr == fused) {
				L->gate_up_fused_host = fused;
			} else {
				xfree(fused);
				L->gate_up_fused_host = NULL;
			}
		} else if (fs != OK) {
			return fs;
		} else {
			L->gate_up_fused_host = NULL;
		}
		L->gate_up_w.type = fused_type;
		L->gate_up_fused  = 1;
		size_t frow_bytes = ggml_row_size(L->gate_w.type, m->dim);
		release_original_weight_data(m, L->gate_w.host_ptr, frow_bytes * intermediate);
		release_original_weight_data(m, L->up_w.host_ptr, frow_bytes * intermediate);
		L->gate_w.host_ptr = NULL;
		L->up_w.host_ptr   = NULL;
	}

	for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++) {
		const layer_tensor_spec *sp = &layer_specs[si];
		if (!sp->fmt || !spec_applies(sp, m, i))
			continue;
		if ((sp->flags & LAYER_SPEC_SKIP_IF_QKV_FUSED) && L->qkv_fused)
			continue;
		if ((sp->flags & LAYER_SPEC_SKIP_IF_GATE_UP_FUSED) && L->gate_up_fused)
			continue;
		if ((sp->flags & LAYER_SPEC_SKIP_IF_SHEXP_FUSED) && L->shexp_fused)
			continue;
		if ((sp->flags & LAYER_SPEC_UPLOAD_OWN_V) && !L->has_own_v)
			continue;
		weight_ref *ref = spec_ref(L, sp);
		if ((sp->flags & LAYER_SPEC_UPLOAD_IF_LOADED) && !ref->host_ptr)
			continue;
		uint64_t d0, d1;
		spec_dims(sp, m, i, &d0, &d1);
		backend *be = spec_upload_backend((layer_upload_backend)sp->upload_be, layer_be, hc_be,
										  kda_be, mla_be, ple_be);
		switch ((layer_upload_kind)sp->upload_kind) {
		case LAYER_UPLOAD_F32:
			s = upload_one_to(m, NULL, ref, GGML_TYPE_F32, sp->ndims, d0, d1,
							  (weight_class)sp->wclass, be);
			break;
		case LAYER_UPLOAD_TYPED:
			s = upload_one_to(m, NULL, ref, ref->type, sp->ndims, d0, d1, (weight_class)sp->wclass,
							  be);
			break;
		case LAYER_UPLOAD_REPACK:
		default:
			s = upload_one_repack_to(m, ref, sp->ndims, d0, d1, (weight_class)sp->wclass, be);
			break;
		}
		if (s != OK)
			return s;
	}

	if (pred_qwen4_rec(m, i)) {
		const uint64_t conv_dim	 = (uint64_t)m->hybrid.conv_dim;
		const uint64_t value_dim = (uint64_t)m->hybrid.value_dim;
		const uint64_t n_beta	 = (uint64_t)m->hybrid.n_value_heads;
		size_t		   qkv_row	 = ggml_row_size(L->attn_qkv_w.type, (size_t)m->dim);
		L->attn_gate_w			 = L->attn_qkv_w;
		L->attn_gate_w.buf		 = buffer_slice(&L->attn_qkv_w.buf, (size_t)conv_dim * qkv_row,
												(size_t)value_dim * qkv_row);
		size_t ba_row			 = ggml_row_size(L->ssm_beta_w.type, (size_t)m->dim);
		L->ssm_alpha_w			 = L->ssm_beta_w;
		L->ssm_alpha_w.buf =
			buffer_slice(&L->ssm_beta_w.buf, (size_t)n_beta * ba_row, (size_t)n_beta * ba_row);
	}
	if (pred_layer_out_scale(m, i)) {
		const float *p	   = L->layer_out_scale_w.host_ptr;
		L->layer_out_scale = p ? p[0] : 1.0f;
	}

	progress_update(prog, prog->current + 1);
	return OK;
}

static void prefetch_layer_pages(model *m, int layer) {
	gguf_ctx *g = &m->gctx;
	if (g->fd < 0 || !g->map || g->map_is_heap)
		return;
	const int *list = NULL;
	size_t	   n	= 0;
	if (gguf_layer_tensor_list(g, layer, &list, &n) != OK)
		return;
	size_t	  ps   = (size_t)page_size_cached();
	uintptr_t base = (uintptr_t)g->map;
	for (size_t li = 0; li < n; li++) {
		const gguf_tensor *gt = &g->tensors[list[li]];
		page_span		   r  = page_span_for(gt->data, gt->byte_size, ps);
		if (!page_span_clamp(&r, base, g->map_size) || r.len == 0)
			continue;
#if defined(__linux__)
		readahead(g->fd, (off_t)(r.start - base), r.len);
#else
		weight_source_prefetch((const void *)r.start, r.len);
#endif
	}
}

typedef struct {
	gguf_ctx	   *ctx;
	int				layer;
	status_code		status;
	bool			active, pending, quit;
	pthread_t		thread;
	pthread_mutex_t mutex;
	pthread_cond_t	changed;
} layer_reader;

static void *layer_reader_main(void *ud) {
	layer_reader *r = ud;
	pthread_mutex_lock(&r->mutex);
	for (;;) {
		while (!r->pending && !r->quit)
			pthread_cond_wait(&r->changed, &r->mutex);
		if (!r->pending)
			break;
		pthread_mutex_unlock(&r->mutex);
		status_code status = gguf_sparse_read_tensors(r->ctx, r->layer);
		pthread_mutex_lock(&r->mutex);
		r->status  = status;
		r->pending = false;
		pthread_cond_signal(&r->changed);
	}
	pthread_mutex_unlock(&r->mutex);
	return NULL;
}

static void layer_reader_open(layer_reader *r, gguf_ctx *ctx) {
	r->ctx = ctx;
	pthread_mutex_init(&r->mutex, NULL);
	pthread_cond_init(&r->changed, NULL);
	r->active = pthread_create(&r->thread, NULL, layer_reader_main, r) == 0;
}

static void layer_reader_start(layer_reader *r, int layer) {
	if (!r->active) {
		r->status = gguf_sparse_read_tensors(r->ctx, layer);
		return;
	}
	pthread_mutex_lock(&r->mutex);
	r->layer   = layer;
	r->pending = true;
	pthread_cond_signal(&r->changed);
	pthread_mutex_unlock(&r->mutex);
}

static status_code layer_reader_wait(layer_reader *r) {
	if (!r->active)
		return r->status;
	pthread_mutex_lock(&r->mutex);
	while (r->pending)
		pthread_cond_wait(&r->changed, &r->mutex);
	pthread_mutex_unlock(&r->mutex);
	return r->status;
}

static void layer_reader_close(layer_reader *r) {
	if (!r->active)
		return;
	pthread_mutex_lock(&r->mutex);
	r->quit = true;
	pthread_cond_signal(&r->changed);
	pthread_mutex_unlock(&r->mutex);
	pthread_join(r->thread, NULL);
	pthread_mutex_destroy(&r->mutex);
	pthread_cond_destroy(&r->changed);
	r->active = false;
}

static bool global_tensor_loadable(const gguf_tensor *t) {
	return t->data && !t->loaded && !gguf_tensor_name_is_expert(t->name) &&
		   gguf_tensor_layer_index(t->name) < 0;
}

static size_t global_tensor_count(const gguf_ctx *g) {
	size_t total = 0;
	for (size_t i = 0; i < g->n_tensors; i++)
		total += global_tensor_loadable(&g->tensors[i]);
	return total;
}

static status_code upload_all_weights(model *m) {
	status_code s;

	bool		 bulk_read = !m->use_mmap && backend_has_cap(m->backend, BCAP_IS_HOST);
	layer_reader reader	   = {0};

	if (bulk_read) {
		progress read_prog;
		progress_start(&read_prog, "Loading model tensors", global_tensor_count(&m->gctx));
		for (size_t i = 0; i < m->gctx.n_tensors; i++) {
			gguf_tensor *t = &m->gctx.tensors[i];
			if (!global_tensor_loadable(t))
				continue;
			s = gguf_sparse_read_tensor(&m->gctx, t);
			if (s != OK) {
				progress_finish(&read_prog);
				return s;
			}
			progress_step(&read_prog);
		}
		progress_finish(&read_prog);
	}

	progress prog;
	progress_start(&prog, "Preparing weights", (uint64_t)m->n_layers + embedding_upload_steps(m));

	uint64_t ra_t0 = (g_monitor && g_monitor->fd >= 0) ? time_us() : 0;
	if (backend_has_cap(m->backend, BCAP_IS_HOST))
		prefetch_layer_pages(m, -1);
	for (int i = 0; i < MODEL_READAHEAD_LAYERS && i < m->n_layers; i++)
		prefetch_layer_pages(m, i);
	if (g_monitor && g_monitor->fd >= 0)
		monitor_emit_load_readahead_done(g_monitor, (time_us() - ra_t0) / 1000);

	if (bulk_read) {
		layer_reader_open(&reader, &m->gctx);
		layer_reader_start(&reader, 0);
	}

	progress_set_label(&prog, "Preparing embeddings");
	s = upload_bound_tensors(m, -1);
	if (s == OK)
		s = upload_embeddings(m, &prog);
	if (s != OK) {
		layer_reader_close(&reader);
		progress_finish(&prog);
		return s;
	}

	char stage[64];
	for (int i = 0; i < m->n_layers; i++) {
		if (g_monitor && g_monitor->fd >= 0) {
			monitor_emit_load_weights_progress(g_monitor, i, m->n_layers,
											   100.0 * (double)i / (double)m->n_layers);
		}

		if (i + MODEL_READAHEAD_LAYERS < m->n_layers)
			prefetch_layer_pages(m, i + MODEL_READAHEAD_LAYERS);

		if (bulk_read) {
			s = layer_reader_wait(&reader);
			if (s == OK && i + 1 < m->n_layers)
				layer_reader_start(&reader, i + 1);
			if (s != OK) {
				layer_reader_close(&reader);
				progress_finish(&prog);
				return s;
			}
		}

		snprintf(stage, sizeof(stage), "Preparing layer %d/%d", i + 1, m->n_layers);
		progress_set_label(&prog, stage);

		if (layer_has_bindings(m, i)) {
			s = upload_bound_tensors(m, i);
			progress_step(&prog);
		} else
			s = upload_layer_weights(m, i, &prog);
		if (s != OK) {
			layer_reader_close(&reader);
			progress_finish(&prog);
			return s;
		}
	}

	layer_reader_close(&reader);
	progress_finish(&prog);

	return OK;
}

static status_code load_gemma4_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	m->layer_dims.head_dim_swa	   = m->dim / m->n_heads;
	m->layer_dims.head_dim_global  = m->dim / m->n_heads;
	m->layer_dims.rope_dim_global  = 0;
	m->layer_dims.rope_dim_swa	   = 0;
	m->layer_dims.rope_theta_swa   = 10000.0f;
	m->layer_dims.n_embd_per_layer = 0;

	static const meta_field fields[] = {
		{"attention.key_length_swa", NULL, offsetof(model, layer_dims.head_dim_swa), META_I32, 0, 0,
		 0, INT_MIN, INT_MAX},
		{"attention.key_length", NULL, offsetof(model, layer_dims.head_dim_global), META_I32, 0, 0,
		 0, INT_MIN, INT_MAX},
		{"rope.freq_base_swa", NULL, offsetof(model, layer_dims.rope_theta_swa), META_F32, 0, 1,
		 10000.0, -INFINITY, INFINITY},
		{"embedding_length_per_layer_input", NULL, offsetof(model, layer_dims.n_embd_per_layer),
		 META_I32, 0, 1, 0, INT_MIN, INT_MAX},
		{"attention.sliding_window", NULL, offsetof(model, sliding_window), META_I32, 0, 1, 0,
		 INT_MIN, INT_MAX},
	};
	if (meta_apply(m, g, prefix, fields, ARRAY_LEN(fields)) != OK)
		return ERR_FORMAT;
	m->head_dim						= m->layer_dims.head_dim_global;
	m->layer_dims.rope_theta_global = m->rope_theta;
	m->has_per_layer_embeddings		= (m->layer_dims.n_embd_per_layer > 0);
	m->layer_dims.rope_dim_global	= m->layer_dims.head_dim_global;
	m->layer_dims.rope_dim_swa		= m->layer_dims.head_dim_swa;

	static const meta_field rope_fields[] = {
		{"rope.dimension_count", NULL, offsetof(model, layer_dims.rope_dim_global), META_I32, 0, 0,
		 0, INT_MIN, INT_MAX},
		{"rope.dimension_count_swa", NULL, offsetof(model, layer_dims.rope_dim_swa), META_I32, 0, 0,
		 0, INT_MIN, INT_MAX},
	};
	if (meta_apply(m, g, prefix, rope_fields, ARRAY_LEN(rope_fields)) != OK)
		return ERR_FORMAT;
	m->rope_dim = m->layer_dims.rope_dim_global;

	{
		char key1[128];
		char key2[128];
		snprintf(key1, sizeof(key1), "%s.attention.sliding_window_pattern", prefix);
		snprintf(key2, sizeof(key2), "%s.attention.layer_types", prefix);
		const int32_t *pattern;
		size_t		   n_pattern;
		if (gguf_get_arr_i32(g, key1, &pattern, &n_pattern) == OK ||
			gguf_get_arr_i32(g, key2, &pattern, &n_pattern) == OK) {
			m->layer_dims.is_global_layer = xnew0(uint8_t, m->n_layers);
			for (int i = 0; i < m->n_layers && i < (int)n_pattern; i++) {
				m->layer_dims.is_global_layer[i] = pattern[i] ? 0 : 1;
			}
		} else {
			m->layer_dims.is_global_layer = xnew0(uint8_t, m->n_layers);
			int period					  = m->arch_info->sliding_window_period;
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.is_global_layer[i] = ((i + 1) % period == 0) ? 1 : 0;
			}
			int			   used_period_heuristic = 1;
			const uint8_t *swa_bools			 = NULL;
			size_t		   swa_len				 = 0;
			if (gguf_get_arr_bool(g, key1, &swa_bools, &swa_len) == OK) {
				for (int j = 0; j < m->n_layers && j < (int)swa_len; j++) {
					m->layer_dims.is_global_layer[j] = swa_bools[j] ? 0 : 1;
				}
				used_period_heuristic = 0;
			}
			if (used_period_heuristic)
				WARN("model: SWA pattern keys '%s'/'%s' absent; guessing the pattern as "
					 "\"(layer mod %d) == 0 => global, all other layers sliding-window\" "
					 "(layers are 1-based). If the source model instead uses %d sliding "
					 "+ 1 global layers (period %d), every layer's polarity is inverted",
					 key1, key2, period, period, period + 1);
		}
	}

	{
		char	 ffn_key[128];
		int32_t *tmp = NULL;
		snprintf(ffn_key, sizeof(ffn_key), "%s.feed_forward_length", prefix);
		if (meta_dup_arr_i32(g, ffn_key, m->n_layers, &tmp, NULL) == OK) {
			m->layer_dims.ffn_lengths = tmp;
		} else {
			m->layer_dims.ffn_lengths = xnew0(int32_t, m->n_layers);
			for (int i = 0; i < m->n_layers; i++)
				m->layer_dims.ffn_lengths[i] = m->intermediate;
		}
	}

	{
		char		   kv_key[128];
		const int32_t *kv_arr = NULL;
		size_t		   kv_n	  = 0;
		int32_t		   kv_scalar;
		snprintf(kv_key, sizeof(kv_key), "%s.attention.head_count_kv", prefix);
		m->layer_dims.n_kv_heads_per_layer = xnew0(int32_t, m->n_layers);
		if (gguf_get_arr_i32(g, kv_key, &kv_arr, &kv_n) == OK && kv_n > 0) {
			int32_t *kv_copy = NULL;
			if (meta_dup_arr_i32(g, kv_key, (int)kv_n, &kv_copy, NULL) != OK) {
				ERROR("model_load: invalid '%s'", kv_key);
				return ERR_FORMAT;
			}
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.n_kv_heads_per_layer[i] =
					(i < (int)kv_n) ? kv_copy[i] : kv_copy[kv_n - 1];
			}
			XFREE(kv_copy);
			char  summary[128];
			char *p	   = summary;
			char *end  = summary + sizeof(summary);
			int	  show = m->n_layers < 6 ? m->n_layers : 6;
			p += snprintf(p, (size_t)(end - p), "[");
			for (int i = 0; i < show && p < end; i++) {
				p += snprintf(p, (size_t)(end - p), "%s%d", i ? ", " : "",
							  m->layer_dims.n_kv_heads_per_layer[i]);
			}
			if (m->n_layers > show && p < end)
				p += snprintf(p, (size_t)(end - p), ", ...");
			if (p < end)
				snprintf(p, (size_t)(end - p), "]");
			DEBUG("n_kv_heads per layer: %s", summary);
		} else if (akey_i32(g, prefix, "attention.head_count_kv", &kv_scalar) == OK) {
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.n_kv_heads_per_layer[i] = kv_scalar;
			}
			DEBUG("n_kv_heads = %d (all layers)", kv_scalar);
		} else {
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.n_kv_heads_per_layer[i] = m->n_kv_heads;
			}
			DEBUG("n_kv_heads = %d (no per-layer metadata)", m->n_kv_heads);
		}
	}

	{
		const gguf_tensor *t = gguf_find_tensor(g, "rope_freqs.weight");
		if (t && t->data) {
			if (t->type != GGML_TYPE_F32) {
				ERROR("model: 'rope_freqs.weight' must be %s but is %s",
					  ggml_type_name(GGML_TYPE_F32), ggml_type_name(t->type));
				return ERR_FORMAT;
			}
			m->rope_freqs		= t->data;
			m->rope_freqs_count = (int)t->dims[0];
			int			 n_rot	= 0;
			const float *ff		= (const float *)t->data;
			for (int i = 0; i < m->rope_freqs_count; i++) {
				if (ff[i] < 1e10f)
					n_rot++;
			}
			n_rot *= 2;
			DEBUG("rope_freqs: %d values, n_rot=%d", m->rope_freqs_count, n_rot);
		} else {
			m->rope_freqs		= NULL;
			m->rope_freqs_count = 0;
		}
	}

	{
		int32_t n_kv_shared = 0;
		if (akey_i32(g, prefix, "attention.shared_kv_layers", &n_kv_shared) == OK) {
			m->layer_dims.n_layer_kv_from_start = m->n_layers - (int)n_kv_shared;
		} else {
			m->layer_dims.n_layer_kv_from_start = m->n_layers;
		}
		m->layer_dims.kv_layer_swa	  = -1;
		m->layer_dims.kv_layer_global = -1;
		for (int i = 0; i < m->layer_dims.n_layer_kv_from_start && i < m->n_layers; i++) {
			if (m->layer_dims.is_global_layer[i]) {
				m->layer_dims.kv_layer_global = i;
			} else {
				m->layer_dims.kv_layer_swa = i;
			}
		}
		DEBUG("KV sharing: kv_store_layers=%d, last_swa_idx=%d, last_global_idx=%d",
			  m->layer_dims.n_layer_kv_from_start, m->layer_dims.kv_layer_swa,
			  m->layer_dims.kv_layer_global);

		int needs_swa_target	= 0;
		int needs_global_target = 0;
		for (int i = m->layer_dims.n_layer_kv_from_start; i < m->n_layers; i++) {
			if (m->layer_dims.is_global_layer[i])
				needs_global_target = 1;
			else
				needs_swa_target = 1;
		}
		if ((needs_swa_target && m->layer_dims.kv_layer_swa < 0) ||
			(needs_global_target && m->layer_dims.kv_layer_global < 0)) {
			ERROR("KV sharing: shared_kv_layers=%d leaves no local KV-store layer of a "
				  "type used by later shared layers (swa_target=%d found=%d, "
				  "global_target=%d found=%d)",
				  (int)n_kv_shared, needs_swa_target, m->layer_dims.kv_layer_swa,
				  needs_global_target, m->layer_dims.kv_layer_global);
			return ERR_FORMAT;
		}
	}

	return OK;
}

static int expert_scale_f32(const gguf_ctx *g, const char *name, int n_experts,
							const float **out_scale) {
	const gguf_tensor *s = gguf_find_tensor(g, name);
	if (s && s->data && s->type == GGML_TYPE_F32 && s->n_dims == 1 &&
		(int)s->dims[0] == n_experts) {
		*out_scale = (const float *)s->data;
		return 1;
	}
	return 0;
}

status_code model_load(model *m, const char *path) {
	backend	   *cpu;
	status_code s = backend_create("cpu", 0, &cpu);
	if (s != OK)
		return s;

	s = model_load_backend_ex_repack(m, path, cpu, 1, NULL);
	if (s != OK) {
		backend_destroy(cpu);
		return s;
	}
	m->owns_backend = 1;
	return OK;
}

static status_code load_moe_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	int32_t v32;
	if (m->arch_info->is_moe || akey_i32(g, prefix, "expert_count", &v32) == OK) {
		m->moe.first_dense_layer		 = m->arch_info->moe_first_dense_layers;
		static const meta_field fields[] = {
			{"expert_count", NULL, offsetof(model, moe.n_experts), META_I32, 1, 0, 0, 1, INT_MAX},
			{"expert_group_count", NULL, offsetof(model, moe.n_group), META_I32, 0, 1, 1, 1,
			 INT_MAX},
			{"expert_group_used_count", NULL, offsetof(model, moe.topk_group), META_I32, 0, 1, 1, 1,
			 INT_MAX},
			{"leading_dense_block_count", "first_dense_layer_count",
			 offsetof(model, moe.first_dense_layer), META_I32, 0, 0, 0, 0, INT_MAX},
			{"expert_weights_scale", "routed_scaling_factor", offsetof(model, moe.routed_scale),
			 META_F32, 0, 1, 1.0, -INFINITY, INFINITY},
		};
		status_code s = meta_apply(m, g, prefix, fields, ARRAY_LEN(fields));
		if (s != OK)
			return s;
		if (akey_i32(g, prefix, "expert_used_count", &v32) == OK) {
			m->moe.n_experts_used = v32;
		} else if (akey_i32(g, prefix, "expert_shared_count", &v32) == OK) {
			WARN("model_load: '%s.expert_used_count' missing; falling back to "
				 "'%s.expert_shared_count'=%d — the routed top-k is unverified for "
				 "this file and may be wrong",
				 prefix, prefix, v32);
			m->moe.n_experts_used = v32;
		} else {
			ERROR("model_load: missing '%s.expert_used_count'", prefix);
			return ERR_FORMAT;
		}
		if (akey_i32(g, prefix, "expert_shared_count", &v32) == OK) {
			m->moe.n_shared_experts = v32;
		} else {
			m->moe.n_shared_experts = m->arch_info->has_shared_expert ? 1 : 0;
		}
		if (akey_i32(g, prefix, "expert_feed_forward_length", &v32) == OK ||
			akey_i32(g, prefix, "moe_intermediate_size", &v32) == OK) {
			m->moe.moe_intermediate = v32;
		} else {
			m->moe.moe_intermediate = m->intermediate;
		}
		int	 bnorm;
		int	 bval;
		char norm_key[160];
		snprintf(norm_key, sizeof(norm_key), "%s.expert_weights_norm", prefix);
		if (gguf_get_bool(g, norm_key, &bval) == OK ||
			gguf_get_bool(g, "norm_topk_prob", &bval) == OK) {
			bnorm = bval ? 1 : 0;
		} else if (akey_i32(g, prefix, "expert_weights_norm", &v32) == OK ||
				   akey_i32(g, prefix, "norm_topk_prob", &v32) == OK) {
			bnorm = v32 ? 1 : 0;
		} else {
			bnorm = m->arch_info->uses_moe_norm_topk_prob;
		}
		if ((m->arch == ARCH_GEMMA4 || m->arch == ARCH_GEMMA4_MOE) && m->moe.n_experts > 0) {
			if (!bnorm) {
				DEBUG("norm_topk_prob forced to 1 (gemma4_moe convention)");
				bnorm = 1;
			}
		}
		m->moe.norm_topk_prob	= bnorm;
		m->moe.router_dim_scale = 1.0f / sqrtf((float)m->dim);

		DEBUG("MoE: %d experts, topk=%d, shared=%d, inter=%d, scale=%g", m->moe.n_experts,
			  m->moe.n_experts_used, m->moe.n_shared_experts, m->moe.moe_intermediate,
			  m->moe.routed_scale);

		if (m->arch == ARCH_GEMMA4 && m->moe.n_experts > 0) {
			m->arch		 = ARCH_GEMMA4_MOE;
			m->arch_info = arch_lookup(ARCH_GEMMA4_MOE);
			DEBUG("arch: gemma4 -> gemma4_moe (%d experts)", m->moe.n_experts);
		}
	}
	return OK;
}

static void load_mla_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	int32_t					v32;
	static const meta_field fields[] = {
		{"attention.q_lora_rank", NULL, offsetof(model, mla.q_lora), META_I32, 0, 1, 2048, INT_MIN,
		 INT_MAX},
		{"attention.kv_lora_rank", NULL, offsetof(model, mla.kv_lora), META_I32, 0, 1, 512, INT_MIN,
		 INT_MAX},
		{"attention.key_length_mla", NULL, offsetof(model, mla.qk_head), META_I32, 0, 1, 0, INT_MIN,
		 INT_MAX},
		{"attention.qk_nope_head_dim", NULL, offsetof(model, mla.qk_nope), META_I32, 0, 1, 0,
		 INT_MIN, INT_MAX},
	};
	if (meta_apply(m, g, prefix, fields, ARRAY_LEN(fields)) != OK)
		return;
	bool rope_key = false;
	int	 qk_rope  = 0;
	if (akey_i32(g, prefix, "rope.dimension_count", &v32) == OK ||
		akey_i32(g, prefix, "attention.qk_rope_head_dim", &v32) == OK) {
		qk_rope	 = v32;
		rope_key = true;
	}
	if (m->mla.qk_nope == 0 && m->mla.qk_head > 0 && (qk_rope > 0 || rope_key))
		m->mla.qk_nope = m->mla.qk_head - qk_rope;
	if (m->mla.qk_head == 0)
		m->mla.qk_head = m->mla.qk_nope + qk_rope;
	int v_head = 0;
	if (akey_i32(g, prefix, "attention.value_length_mla", &v32) == OK)
		v_head = v32;
	if (v_head == 0 && akey_i32(g, prefix, "attention.v_head_dim", &v32) == OK)
		v_head = v32;
	if (m->mla.q_lora <= 0)
		m->mla.q_lora = 2048;
	if (m->mla.kv_lora <= 0)
		m->mla.kv_lora = 512;
	if (qk_rope <= 0 && !rope_key)
		qk_rope = 64;
	if (m->mla.qk_nope <= 0 && !(rope_key && m->mla.qk_head > 0))
		m->mla.qk_nope = 192;
	if (m->mla.qk_head <= 0)
		m->mla.qk_head = 256;
	if (m->mla.qk_nope <= 0 && m->mla.qk_head > 0)
		m->mla.qk_nope = m->mla.qk_head - qk_rope;
	if (v_head <= 0)
		v_head = 256;
	m->mla.qk_rope = qk_rope;
	m->mla.v_head  = v_head;
	m->head_dim	   = m->mla.qk_head;
	m->rope_dim	   = m->mla.qk_rope;
	DEBUG("%s: MLA q_lora=%d kv_lora=%d qk_nope=%d qk_rope=%d "
		  "qk_head=%d v_head=%d (head_dim=%d, rope_dim=%d)",
		  m->arch_info->gguf_name, m->mla.q_lora, m->mla.kv_lora, m->mla.qk_nope, m->mla.qk_rope,
		  m->mla.qk_head, m->mla.v_head, m->head_dim, m->rope_dim);
}

static int hybrid_count_full_attention(const model *m) {
	int n = 0;
	for (int i = 0; i < m->n_layers; i++)
		n += !m->hybrid.recurrent_layers[i];
	return n;
}

static status_code load_hybrid_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	model_hybrid_params	   *q		 = &m->hybrid;
	static const meta_field fields[] = {
		{"ssm.conv_kernel", NULL, offsetof(model, hybrid.conv_kernel), META_I32, 1, 0, 0, 1,
		 INT_MAX},
		{"ssm.inner_size", NULL, offsetof(model, hybrid.inner_size), META_I32, 1, 0, 0, 1, INT_MAX},
		{"ssm.state_size", NULL, offsetof(model, hybrid.state_size), META_I32, 1, 0, 0, 1, INT_MAX},
		{"ssm.time_step_rank", NULL, offsetof(model, hybrid.n_value_heads), META_I32, 1, 0, 0, 1,
		 INT_MAX},
		{"ssm.group_count", NULL, offsetof(model, hybrid.n_key_heads), META_I32, 1, 0, 0, 1,
		 INT_MAX},
		{"attention.full_attention_interval", "full_attention_interval",
		 offsetof(model, hybrid.full_attention_interval), META_I32, 0, 1, 4, 1, INT_MAX},
	};
	status_code s = meta_apply(m, g, prefix, fields, ARRAY_LEN(fields));
	if (s != OK)
		return s;

	if (q->conv_kernel < 1 || q->inner_size < 1 || q->state_size < 1 || q->n_value_heads < 1 ||
		q->n_key_heads < 1 || q->inner_size % q->n_value_heads != 0 ||
		q->n_value_heads % q->n_key_heads != 0 || q->full_attention_interval < 1) {
		ERROR("hybrid: invalid recurrent dimensions (conv=%d inner=%d state=%d "
			  "value_heads=%d key_heads=%d interval=%d)",
			  q->conv_kernel, q->inner_size, q->state_size, q->n_value_heads, q->n_key_heads,
			  q->full_attention_interval);
		return ERR_FORMAT;
	}

	q->key_dim		  = q->state_size * q->n_key_heads;
	q->value_head_dim = q->inner_size / q->n_value_heads;
	q->value_dim	  = q->inner_size;
	q->conv_dim		  = 2 * q->key_dim + q->value_dim;

	q->recurrent_layers		= xmalloc((size_t)m->n_layers);
	const uint8_t *rec_bool = NULL;
	int32_t		  *rec_i32	= NULL;
	size_t		   rec_len	= 0;
	char		   key[128];
	snprintf(key, sizeof(key), "%s.attention.recurrent_layers", prefix);
	bool rec_explicit =
		gguf_get_arr_bool(g, key, &rec_bool, &rec_len) == OK ||
		(rec_bool = NULL, meta_dup_arr_i32(g, key, m->n_layers, &rec_i32, NULL) == OK);
	for (int i = 0; i < m->n_layers; i++) {
		int rec;
		if (rec_bool && (size_t)i < rec_len)
			rec = rec_bool[i] != 0;
		else if (rec_i32)
			rec = rec_i32[i] != 0;
		else
			rec = ((i + 1) % q->full_attention_interval) != 0;
		q->recurrent_layers[i] = rec ? 1 : 0;
	}
	XFREE(rec_i32);
	rec_i32 = NULL;
	DEBUG("hybrid GDN: conv=%d inner=%d state=%d key_heads=%d value_heads=%d interval=%d "
		  "recurrent=%d/%d%s",
		  q->conv_kernel, q->inner_size, q->state_size, q->n_key_heads, q->n_value_heads,
		  q->full_attention_interval, m->n_layers - hybrid_count_full_attention(m), m->n_layers,
		  rec_explicit ? " (explicit)" : "");
	return OK;
}

static status_code load_qwen4_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	model_ngram_params	   *p		 = &m->ngram;
	model_qsa_params	   *qsa		 = &m->qsa;
	static const meta_field fields[] = {
		{"hyper_connection.count", NULL, offsetof(model, kda.hc_count), META_I32, 1, 0, 0, INT_MIN,
		 INT_MAX},
		{"hyper_connection.low_rank", NULL, offsetof(model, kda.hc_low_rank), META_I32, 1, 0, 0,
		 INT_MIN, INT_MAX},
		{"ple.ngram_size", NULL, offsetof(model, ngram.ngram_size), META_I32, 1, 0, 0, INT_MIN,
		 INT_MAX},
		{"ple.heads_per_ngram", NULL, offsetof(model, ngram.heads_per_ngram), META_I32, 1, 0, 0,
		 INT_MIN, INT_MAX},
		{"ple.conv_kernel", NULL, offsetof(model, ngram.conv_kernel), META_I32, 1, 0, 0, INT_MIN,
		 INT_MAX},
		{"ple.eos_token_id", NULL, offsetof(model, ngram.eos_token_id), META_I32, 1, 0, 0, INT_MIN,
		 INT_MAX},
		{"embedding_length_per_layer_input", NULL, offsetof(model, ngram.head_dim), META_I32, 1, 0,
		 0, INT_MIN, INT_MAX},
		{"attention.indexer.head_count", NULL, offsetof(model, qsa.n_heads), META_I32, 1, 0, 0,
		 INT_MIN, INT_MAX},
		{"attention.indexer.key_length", NULL, offsetof(model, qsa.head_dim), META_I32, 1, 0, 0,
		 INT_MIN, INT_MAX},
		{"attention.indexer.top_k", NULL, offsetof(model, qsa.top_k), META_I32, 1, 0, 0, INT_MIN,
		 INT_MAX},
	};
	if (meta_apply(m, g, prefix, fields, ARRAY_LEN(fields)) != OK)
		return ERR_FORMAT;
	if (m->kda.hc_count < 2 || m->kda.hc_count > 8 || m->kda.hc_low_rank < 1) {
		ERROR("%s: invalid hyper-connection configuration (count=%d low_rank=%d)",
			  m->arch_info->gguf_name, m->kda.hc_count, m->kda.hc_low_rank);
		return ERR_FORMAT;
	}

	int layer_count = 0;
	if (meta_dup_arr_i32(g, "qwen4exp.ple.layers", 1, &p->layers, &layer_count) != OK ||
		layer_count != 1) {
		ERROR("qwen4exp: exactly one PLE layer is required");
		return ERR_FORMAT;
	}
	if (p->layers[0] < 0 || p->layers[0] >= m->n_layers) {
		ERROR("qwen4exp: PLE layer %d is out of range", p->layers[0]);
		return ERR_FORMAT;
	}
	p->image_token_id = p->eos_token_id;
	akey_i32(g, prefix, "ple.image_token_id", &p->image_token_id);
	p->n_heads = (p->ngram_size > 1) ? (p->ngram_size - 1) * p->heads_per_ngram : 0;
	if (p->ngram_size < 2 || p->ngram_size > 8 || p->heads_per_ngram < 1 || p->conv_kernel < 1 ||
		p->head_dim < 1 || p->n_heads < 1 || p->n_heads > 64) {
		ERROR("qwen4exp: invalid PLE configuration (ngram=%d heads/gram=%d conv=%d dim=%d)",
			  p->ngram_size, p->heads_per_ngram, p->conv_kernel, p->head_dim);
		return ERR_FORMAT;
	}
	p->n_layers = 1;

	if (meta_dup_arr_u64(g, "qwen4exp.ple.layer_multipliers", p->ngram_size, &p->layer_multipliers,
						 NULL) != OK) {
		ERROR("qwen4exp: missing or short ple.layer_multipliers");
		return ERR_FORMAT;
	}
	if (meta_dup_arr_u64(g, "qwen4exp.ple.head_offsets", p->n_heads, &p->head_offsets, NULL) !=
		OK) {
		ERROR("qwen4exp: missing or short ple.head_offsets");
		return ERR_FORMAT;
	}
	if (meta_dup_arr_u64(g, "qwen4exp.ple.head_vocab_sizes", p->n_heads, &p->head_vocab_sizes,
						 NULL) != OK) {
		ERROR("qwen4exp: missing or short ple.head_vocab_sizes");
		return ERR_FORMAT;
	}
	for (int h = 0; h < p->n_heads; h++) {
		if (p->head_vocab_sizes[h] == 0 ||
			p->head_offsets[h] + p->head_vocab_sizes[h] < p->head_offsets[h]) {
			ERROR("qwen4exp: invalid PLE head %d range", h);
			return ERR_FORMAT;
		}
		uint64_t end = p->head_offsets[h] + p->head_vocab_sizes[h];
		if (end > p->total_rows)
			p->total_rows = end;
	}

	int32_t *ratios = NULL;
	if (meta_dup_arr_i32(g, "qwen4exp.attention.compress_ratios", m->n_layers, &ratios, NULL) !=
		OK) {
		ERROR("qwen4exp: missing attention.compress_ratios");
		return ERR_FORMAT;
	}
	m->qsa.kpool = 0;
	for (int i = 0; i < m->n_layers; i++) {
		if (ratios[i] == 0)
			continue;
		if (m->qsa.kpool && m->qsa.kpool != ratios[i]) {
			XFREE(ratios);
			ERROR("qwen4exp: QSA layers disagree on compress ratio");
			return ERR_FORMAT;
		}
		m->qsa.kpool = ratios[i];
	}
	XFREE(ratios);
	if (m->qsa.n_heads < 1 || m->qsa.head_dim < 1 || m->qsa.top_k < 1 || m->qsa.kpool < 2 ||
		m->qsa.top_k % m->qsa.kpool != 0) {
		ERROR("qwen4exp: invalid QSA configuration");
		return ERR_FORMAT;
	}

	p->history_cap = m->n_ctx > 0 ? m->n_ctx : 1;
	p->history	   = xnew(int32_t, (size_t)p->history_cap);
	for (int i = 0; i < p->history_cap; i++)
		p->history[i] = -1;

	xfree(m->layer_dims.n_kv_heads_per_layer);
	m->layer_dims.n_kv_heads_per_layer = xnew0(int32_t, (size_t)m->n_layers);

	DEBUG("qwen4exp: HC count=%d rank=%d PLE ngram=%d heads=%d dim=%d layer=%d", m->kda.hc_count,
		  m->kda.hc_low_rank, p->ngram_size, p->n_heads, p->head_dim, p->layers[0]);
	return OK;
}

static status_code load_kda_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	model_hybrid_params	   *q		 = &m->hybrid;
	model_kda_params	   *k		 = &m->kda;
	static const meta_field fields[] = {
		{"ssm.conv_kernel", NULL, offsetof(model, hybrid.conv_kernel), META_I32, 1, 0, 0, 1,
		 INT_MAX},
		{"kda.head_dim", NULL, offsetof(model, kda.head_dim), META_I32, 1, 0, 0, 1, HEAD_DIM_MAX},
		{"hyper_connection.count", NULL, offsetof(model, kda.hc_count), META_I32, 1, 0, 0, 1,
		 INT_MAX},
		{"hyper_connection.sinkhorn_iterations", NULL, offsetof(model, kda.hc_sinkhorn_iters),
		 META_I32, 1, 0, 0, 1, INT_MAX},
		{"hyper_connection.epsilon", NULL, offsetof(model, kda.hc_eps), META_F32, 1, 0, 0,
		 -INFINITY, INFINITY},
		{"kda.gate_lower_bound", NULL, offsetof(model, kda.gate_lower_bound), META_F32, 0, 1,
		 -INFINITY, -INFINITY, INFINITY},
	};
	status_code s = meta_apply(m, g, prefix, fields, ARRAY_LEN(fields));
	if (s != OK)
		return s;

	if (q->conv_kernel < 2 || k->head_dim < 1 || k->head_dim > HEAD_DIM_MAX || k->hc_count != 4 ||
		k->hc_sinkhorn_iters < 1) {
		ERROR("%s: invalid KDA/mHC configuration (conv=%d head_dim=%d hc=%d iters=%d); "
			  "head_dim must be <= %d and only hc_count=4 is supported",
			  m->arch_info->gguf_name, q->conv_kernel, k->head_dim, k->hc_count,
			  k->hc_sinkhorn_iters, HEAD_DIM_MAX);
		return ERR_FORMAT;
	}

	char key[160];
	snprintf(key, sizeof(key), "%s.swiglu_clamp_exp", prefix);
	if (meta_dup_arr_f32(g, key, m->n_layers, &k->swiglu_clamp_exp) != OK)
		k->swiglu_clamp_exp = NULL;
	snprintf(key, sizeof(key), "%s.swiglu_clamp_shexp", prefix);
	if (meta_dup_arr_f32(g, key, m->n_layers, &k->swiglu_clamp_shexp) != OK) {
		k->swiglu_clamp_shexp = NULL;
	}
	if (!k->swiglu_clamp_shexp && k->swiglu_clamp_exp) {
		k->swiglu_clamp_shexp = xnew(float, (size_t)m->n_layers);
		memcpy(k->swiglu_clamp_shexp, k->swiglu_clamp_exp, (size_t)m->n_layers * sizeof(float));
	}

	int d_inner		  = k->head_dim * m->n_heads;
	q->n_value_heads  = m->n_heads;
	q->n_key_heads	  = m->n_heads;
	q->state_size	  = k->head_dim;
	q->value_head_dim = k->head_dim;
	q->value_dim	  = d_inner;
	q->key_dim		  = d_inner;
	q->inner_size	  = d_inner;
	q->conv_channels  = 3 * d_inner;
	q->conv_dim		  = 3 * d_inner;
	DEBUG("%s: KDA heads=%d head_dim=%d conv=%d gate_lb=%g hc=%d sinkhorn=%d clamp=%s",
		  m->arch_info->gguf_name, m->n_heads, k->head_dim, q->conv_kernel,
		  (double)k->gate_lower_bound, k->hc_count, k->hc_sinkhorn_iters,
		  k->swiglu_clamp_exp ? "yes" : "no");
	return OK;
}

static status_code model_load_open(model *m, const char *path, int use_mmap,
								   const char *repack_config, gguf_ctx *preparsed) {
	m->use_mmap		 = use_mmap;
	m->model_path	 = xstrdup(path);
	m->repack_config = repack_config ? xstrdup(repack_config) : NULL;
	model_repack_table_build(m);
	status_code s = OK;
	if (use_mmap)
		s = loader_load(&m->gctx, path);
	else if (preparsed && preparsed->valid)
		gguf_move(&m->gctx, preparsed);
	else
		s = loader_load_metadata(&m->gctx, path);
	mem_alloc_class prev = mem_account_set_class(MEM_ALLOC_WEIGHTS);
	if (s == OK && !use_mmap)
		s = gguf_sparse_alloc_tensors(&m->gctx, path);
	if (s == OK && !use_mmap)
		s = gguf_sparse_read_tensors(&m->gctx, GGUF_LAYER_EAGER);
	mem_account_set_class(prev);
	if (s != OK) {
		xfree(m->model_path);
		xfree((char *)m->repack_config);
		m->model_path	 = NULL;
		m->repack_config = NULL;
		return s;
	}

	return OK;
}

static status_code metadata_layer_counts(const gguf_ctx *g, const char *prefix, int *n_all,
										 int *n_nextn) {
	int32_t v32;
	if (req_i32(g, prefix, "block_count", &v32) != OK)
		return ERR_FORMAT;
	*n_all	 = v32;
	*n_nextn = 0;
	if (akey_i32(g, prefix, "nextn_predict_layers", &v32) == OK)
		*n_nextn = v32;
	if (*n_nextn < 0 || *n_nextn >= *n_all) {
		WARN("model_load: '%s.nextn_predict_layers'=%d is out of range for "
			 "block_count=%d; ignoring (treating as 0)",
			 prefix, *n_nextn, *n_all);
		*n_nextn = 0;
	}
	return OK;
}

bool model_probe_ngram(const char *path) {
	if (!path || !*path)
		return false;
	log_mute_push();
	gguf_ctx g;
	bool	 has = false;
	if (loader_load_metadata(&g, path) == OK) {
		const arch_info *ai = arch_lookup(arch_detect(&g));
		has					= ai && ai->has_ngram_ple;
		gguf_free(&g);
	}
	log_mute_pop();
	return has;
}

status_code model_probe_shape_gguf(const gguf_ctx *g, int *n_layers, int *n_experts,
								   int *n_kv_layers) {
	const char *prefix = NULL;
	int			n_all = 0, n_nextn = 0;
	model_arch	arch = arch_detect(g);
	if (arch == ARCH_UNKNOWN || gguf_get_str(g, "general.architecture", &prefix) != OK ||
		metadata_layer_counts(g, prefix, &n_all, &n_nextn) != OK)
		return ERR_FORMAT;

	status_code s		= OK;
	int32_t		experts = 0;
	if (akey_i32(g, prefix, "expert_count", &experts) != OK) {
		experts = 0;
		if (arch_lookup(arch)->is_moe)
			s = ERR_FORMAT;
	}

	int32_t kv_shared = 0;
	akey_i32(g, prefix, "attention.shared_kv_layers", &kv_shared);
	*n_layers	 = n_all - n_nextn;
	*n_experts	 = experts;
	*n_kv_layers = kv_shared > 0 && kv_shared < *n_layers ? *n_layers - kv_shared : *n_layers;
	return s;
}

status_code model_probe_shape(const char *path, int *n_layers, int *n_experts, int *n_kv_layers) {
	gguf_ctx	g;
	status_code s = loader_load_metadata(&g, path);
	if (s != OK)
		return s;
	s = model_probe_shape_gguf(&g, n_layers, n_experts, n_kv_layers);
	gguf_free(&g);
	return s;
}

static status_code model_load_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	int32_t v32;
	float	vf;
	int		n_layer_all, n_layer_nextn;
	if (metadata_layer_counts(g, prefix, &n_layer_all, &n_layer_nextn) != OK)
		return ERR_FORMAT;
	m->n_layers = n_layer_all - n_layer_nextn;
	if (n_layer_nextn > 0) {
		DEBUG("skipping %d NextN/MTP layers (n_layers=%d of %d)", n_layer_nextn, m->n_layers,
			  n_layer_all);
	}
	if (req_i32(g, prefix, "context_length", &v32) != OK) {
		return ERR_FORMAT;
	}
	m->n_ctx = v32;
	if (req_i32(g, prefix, "embedding_length", &v32) != OK) {
		return ERR_FORMAT;
	}
	m->dim		= v32;
	m->dim_sqrt = sqrtf((float)v32);
	if (m->arch_info->has_variable_layer_dims || m->arch_info->is_hybrid_recurrent) {
		const int32_t *ffn_arr;
		size_t		   ffn_n;
		char		   ffn_key[64];
		int			   qwen4_ffn = 0;
		snprintf(ffn_key, sizeof(ffn_key), "%s.feed_forward_length", prefix);
		if (m->arch == ARCH_QWEN4) {
			if (akey_i32(g, prefix, "expert_shared_feed_forward_length", &v32) == OK ||
				akey_i32(g, prefix, "expert_feed_forward_length", &v32) == OK) {
				m->intermediate = v32;
				qwen4_ffn		= 1;
			}
		}
		if (!qwen4_ffn) {
			if (gguf_get_arr_i32(g, ffn_key, &ffn_arr, &ffn_n) == OK && ffn_n > 0) {
				if (ffn_n < (size_t)m->n_layers)
					return ERR_FORMAT;
				int32_t *ffn_copy = NULL;
				if (meta_dup_arr_i32(g, ffn_key, m->n_layers, &ffn_copy, NULL) != OK)
					return ERR_FORMAT;
				m->intermediate = ffn_copy[0];
				if (!m->arch_info->has_variable_layer_dims)
					m->layer_dims.ffn_lengths = ffn_copy;
				else
					XFREE(ffn_copy);
			} else if (akey_i32(g, prefix, "feed_forward_length", &v32) == OK) {
				m->intermediate = v32;
				DEBUG("ffn_intermediate = %d (uniform)", v32);
			} else {
				ERROR("model_load: missing required metadata key '%s' "
					  "(neither array nor scalar form found)",
					  ffn_key);
				return ERR_FORMAT;
			}
		}
	} else {
		if (req_i32(g, prefix, "feed_forward_length", &v32) != OK) {
			return ERR_FORMAT;
		}
		m->intermediate = v32;
	}
	if (req_i32(g, prefix, "attention.head_count", &v32) != OK) {
		return ERR_FORMAT;
	}
	m->n_heads			   = v32;
	int kv_from_lfm2_array = 0;
	if (m->arch_info->is_hybrid_recurrent &&
		(m->arch_info->hybrid_shortconv || m->arch_info->is_kda)) {
		char key[128];
		snprintf(key, sizeof(key), "%s.attention.head_count_kv", prefix);
		const int32_t *kv_arr = NULL;
		size_t		   kv_n	  = 0;
		if (gguf_get_arr_i32(g, key, &kv_arr, &kv_n) != OK || !kv_arr ||
			kv_n < (size_t)m->n_layers || (!m->arch_info->is_kda && kv_n != (size_t)m->n_layers)) {
			ERROR("model_load: '%s' must be an i32 array of length %d for %s "
				  "(0 marks recurrent layers)",
				  key, m->n_layers, m->arch_info->gguf_name);
			return ERR_FORMAT;
		}
		m->n_kv_heads = 0;
		for (size_t i = 0; i < kv_n; i++) {
			if (kv_arr[i] > m->n_kv_heads)
				m->n_kv_heads = kv_arr[i];
		}
		xfree(m->hybrid.recurrent_layers);
		m->hybrid.recurrent_layers = xmalloc((size_t)m->n_layers);
		xfree(m->layer_dims.n_kv_heads_per_layer);
		m->layer_dims.n_kv_heads_per_layer = xnew0(int32_t, (size_t)m->n_layers);
		int n_recurrent					   = 0;
		for (int i = 0; i < m->n_layers; i++) {
			m->hybrid.recurrent_layers[i]		  = (kv_arr[i] == 0);
			m->layer_dims.n_kv_heads_per_layer[i] = kv_arr[i];
			n_recurrent += (kv_arr[i] == 0);
		}
		kv_from_lfm2_array = 1;
		DEBUG("%s: %d recurrent layers, %d attention layers (kv_heads=%d)", m->arch_info->gguf_name,
			  n_recurrent, m->n_layers - n_recurrent, m->n_kv_heads);
	}
	if (!kv_from_lfm2_array) {
		if (akey_i32(g, prefix, "attention.head_count_kv", &v32) == OK) {
			m->n_kv_heads = v32;
		} else {
			const int32_t *kv_arr;
			size_t		   kv_n;
			char		   kv_key[128];
			snprintf(kv_key, sizeof(kv_key), "%s.attention.head_count_kv", prefix);
			if (gguf_get_arr_i32(g, kv_key, &kv_arr, &kv_n) == OK && kv_n > 0) {
				m->n_kv_heads = kv_arr[0];
				int uniform	  = 1;
				for (size_t i = 1; i < kv_n; i++) {
					if (kv_arr[i] != kv_arr[0]) {
						uniform = 0;
						break;
					}
				}
				if (!uniform) {
					if (m->arch_info->has_variable_layer_dims) {
						DEBUG("n_kv_heads varies per layer ([%d, %d, ...] -- per-layer dims "
							  "supported)",
							  kv_arr[0], kv_n > 1 ? kv_arr[1] : kv_arr[0]);
					} else {
						ERROR("%s: %s varies per layer ([%d, %d, ...]); this engine "
							  "only supports a single model-wide KV head count for "
							  "this architecture",
							  m->arch_info->gguf_name, kv_key, kv_arr[0],
							  kv_n > 1 ? kv_arr[1] : kv_arr[0]);
						return ERR_FORMAT;
					}
				} else {
					DEBUG("n_kv_heads = %d (uniform)", m->n_kv_heads);
				}
			} else {
				m->n_kv_heads = m->n_heads;
			}
		}
	}
	if (req_f32(g, prefix, "attention.layer_norm_rms_epsilon", &vf) != OK) {
		return ERR_FORMAT;
	}
	m->norm_eps = vf;

	if (akey_i32(g, prefix, "attention.key_length", &v32) == OK) {
		m->head_dim = v32;
	} else {
		m->head_dim = m->dim / m->n_heads;
	}
	m->rope_dim = m->head_dim;
	if (akey_i32(g, prefix, "rope.dimension_count", &v32) == OK) {
		m->rope_dim = v32;
	}

	if (akey_f32(g, prefix, "rope.freq_base", &vf) == OK) {
		m->rope_theta = vf;
	} else {
		m->rope_theta = m->arch_info->default_rope_theta;
	}

	float attn_logit_softcap = 0.0f;
	akey_f32(g, prefix, "attn_logit_softcapping", &attn_logit_softcap);
	if (attn_logit_softcap != 0.0f) {
		ERROR("model_load: '%s.attn_logit_softcapping'=%g is set but attention-logit "
			  "softcapping is not implemented; refusing to load rather than producing "
			  "silently wrong outputs",
			  prefix, (double)attn_logit_softcap);
		return ERR_UNSUPPORTED;
	}
	m->final_logit_softcap = 0.0f;
	akey_f32(g, prefix, "final_logit_softcapping", &m->final_logit_softcap);

	m->sliding_window = 0;
	if (m->arch_info->sliding_window_period > 0) {
		if (akey_i32(g, prefix, "attention.sliding_window", &v32) == OK) {
			m->sliding_window = v32;
		} else {
			WARN("arch '%s' expects a sliding window but '%s.attention.sliding_window' is "
				 "missing; disabling",
				 m->arch_info->gguf_name, prefix);
		}
	}

	if (m->arch_info->has_variable_layer_dims) {
		if (load_gemma4_metadata(m, g, prefix) != OK)
			return ERR_FORMAT;
	}

	if (m->arch_info->is_moe || akey_i32(g, prefix, "expert_count", &v32) == OK) {
		if (load_moe_metadata(m, g, prefix) != OK)
			return ERR_FORMAT;
	}

	if (m->arch_info->is_mla) {
		load_mla_metadata(m, g, prefix);
	}
	if (m->arch_info->is_hybrid_recurrent) {
		if (m->arch_info->hybrid_shortconv) {
			int32_t l_cache = 0;
			if (!m->hybrid.recurrent_layers ||
				req_i32(g, prefix, "shortconv.l_cache", &l_cache) != OK || l_cache < 2 ||
				m->n_kv_heads < 1) {
				ERROR("model_load: invalid lfm2 shortconv configuration "
					  "(l_cache=%d kv_heads=%d)",
					  l_cache, m->n_kv_heads);
				return ERR_FORMAT;
			}
			model_hybrid_params *q	   = &m->hybrid;
			q->conv_kernel			   = l_cache;
			q->conv_dim				   = 3 * m->dim;
			q->conv_channels		   = m->dim;
			q->value_dim			   = m->dim;
			q->inner_size			   = m->dim;
			q->state_size			   = 1;
			q->n_key_heads			   = 1;
			q->n_value_heads		   = 1;
			q->value_head_dim		   = m->dim;
			q->key_dim				   = 1;
			q->full_attention_interval = 1;
		} else if (m->arch_info->is_kda) {
			if (load_kda_metadata(m, g, prefix) != OK)
				return ERR_FORMAT;
		} else if (load_hybrid_metadata(m, g, prefix) != OK) {
			return ERR_FORMAT;
		}
		if (m->arch == ARCH_QWEN4 && load_qwen4_metadata(m, g, prefix) != OK)
			return ERR_FORMAT;
	}

	return OK;
}

typedef struct {
	int		head_dim;
	int		intermediate;
	int		rope_dim;
	int		n_kv_heads;
	uint8_t is_global_layer;
} layer_geometry;

static layer_geometry model_layer_geometry(const model *m, int i) {
	layer_geometry geo = {
		.head_dim	  = m->head_dim,
		.intermediate = m->layer_dims.ffn_lengths ? m->layer_dims.ffn_lengths[i] : m->intermediate,
		.rope_dim	  = m->rope_dim,
		.n_kv_heads	  = m->n_kv_heads,
		.is_global_layer = 0,
	};
	if (m->arch_info->has_variable_layer_dims) {
		geo.is_global_layer = m->layer_dims.is_global_layer[i];
		geo.head_dim =
			geo.is_global_layer ? m->layer_dims.head_dim_global : m->layer_dims.head_dim_swa;
		geo.rope_dim =
			geo.is_global_layer ? m->layer_dims.rope_dim_global : m->layer_dims.rope_dim_swa;
	}
	if (m->layer_dims.n_kv_heads_per_layer && m->layer_dims.n_kv_heads_per_layer[i] > 0)
		geo.n_kv_heads = m->layer_dims.n_kv_heads_per_layer[i];
	return geo;
}

static status_code model_load_tensor_layout(model *m, const gguf_ctx *g) {
	{
		const gguf_tensor *t = gguf_find_tensor(g, "token_embd.weight");
		if (!t) {
			ERROR("model_load: missing required tensor 'token_embd.weight'");
			return ERR_FORMAT;
		}
		m->vocab_size		 = (int)t->dims[1];
		m->tok_embd.host_ptr = t->data;
		m->tok_embd.type	 = t->type;
		DEBUG("token_embd type=%u (%s)", t->type, ggml_type_name(t->type));
	}
	if (m->ngram.n_heads > 0) {
		const gguf_tensor *t = gguf_find_tensor(g, "per_layer_token_embd.weight");
		if (!t || t->n_dims != 2 || t->dims[0] != (uint64_t)m->ngram.head_dim) {
			ERROR("model_load: missing or invalid per_layer_token_embd.weight");
			return ERR_FORMAT;
		}
		if (t->dims[1] > m->ngram.total_rows)
			m->ngram.total_rows = t->dims[1];
		m->layer_dims.per_layer_tok_embd.host_ptr = t->data;
		m->layer_dims.per_layer_tok_embd.type	  = t->type;
		DEBUG("qwen4 PLE table: %llu rows, type=%u (%s)", (unsigned long long)t->dims[1], t->type,
			  ggml_type_name(t->type));
	}
	if (m->arch == ARCH_QWEN4) {
		const gguf_tensor *tn = gguf_find_tensor(g, "output_hc_norm.weight");
		const gguf_tensor *td = gguf_find_tensor(g, "output_hc_down.weight");
		const gguf_tensor *tu = gguf_find_tensor(g, "output_hc_up.weight");
		if (!tn || !td || !tu) {
			ERROR("model_load: missing qwen4 output hyper-connection tensors");
			return ERR_FORMAT;
		}
		m->hc_head_norm_w.host_ptr = tn->data;
		m->hc_head_down_w.host_ptr = td->data;
		m->hc_head_down_w.type	   = td->type;
		m->hc_head_up_w.host_ptr   = tu->data;
		m->hc_head_up_w.type	   = tu->type;
	} else {
		const gguf_tensor *t = gguf_find_tensor(g, "output_norm.weight");
		if (!t)
			t = gguf_find_tensor(g, "token_embd_norm.weight");
		if (!t) {
			ERROR("model_load: missing required tensor 'output_norm.weight'");
			return ERR_FORMAT;
		}
		m->output_norm_w.host_ptr = t->data;
	}
	{
		const gguf_tensor *t = gguf_find_tensor(g, "output.weight");
		m->tie_embeddings	 = (t == NULL && !m->full_sequence);
		if (m->tie_embeddings) {
			m->output_w = m->tok_embd;
			DEBUG("output tied to token_embd type=%u", m->tok_embd.type);
		} else if (t) {
			m->output_w.host_ptr = t->data;
			m->output_w.type	 = t->type;
			DEBUG("output type=%u (%s)", t->type, ggml_type_name(t->type));
		}
	}

	if (m->has_per_layer_embeddings) {
		const gguf_tensor *t = gguf_find_tensor(g, "per_layer_token_embd.weight");
		if (!t) {
			ERROR("model: per_layer_token_embd.weight not found but PLE is enabled");
			return ERR_FORMAT;
		}
		m->layer_dims.per_layer_tok_embd.host_ptr = t->data;
		m->layer_dims.per_layer_tok_embd.type	  = t->type;

		t = gguf_find_tensor(g, "per_layer_model_proj.weight");
		if (!t) {
			ERROR("model: per_layer_model_proj.weight not found");
			return ERR_FORMAT;
		}
		m->layer_dims.per_layer_model_proj.host_ptr = t->data;
		m->layer_dims.per_layer_model_proj.type		= t->type;

		t = gguf_find_tensor(g, "per_layer_proj_norm.weight");
		if (!t) {
			ERROR("model: per_layer_proj_norm.weight not found");
			return ERR_FORMAT;
		}
		m->layer_dims.per_layer_proj_norm_w.host_ptr = t->data;
	}

	m->layers = xnew0(layer_weights, m->n_layers);
	for (int i = 0; i < m->n_layers; i++) {
		layer_weights *L = &m->layers[i];

		layer_geometry geo = model_layer_geometry(m, i);
		L->head_dim		   = geo.head_dim;
		L->intermediate	   = geo.intermediate;
		L->is_global_layer = geo.is_global_layer;
		L->rope_dim		   = geo.rope_dim;
		L->n_kv_heads	   = geo.n_kv_heads;
		L->has_own_v	   = 1;
		if (m->arch_info->is_hybrid_recurrent)
			L->is_recurrent = m->hybrid.recurrent_layers[i] != 0;
		L->is_moe_layer = m->arch_info->is_moe && i >= m->moe.first_dense_layer;

		if (m->variant && m->variant->load_layer) {
			status_code st = m->variant->load_layer(m, i);
			if (st == OK)
				continue;
			if (st != ERR_NOT_FOUND)
				return st;
		}

		for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++) {
			if (load_spec_tensor(m, g, i, L, &layer_specs[si]) != OK)
				return ERR_FORMAT;
		}

		if (pred_qwen4_rec(m, i) || pred_hybrid_shortconv(m, i) || pred_hybrid_gdn(m, i)) {
			L->wq		 = (weight_ref){0};
			L->wk		 = (weight_ref){0};
			L->wv		 = (weight_ref){0};
			L->wo		 = (weight_ref){0};
			L->has_own_v = 0;
		} else if (pred_kda_rec(m, i)) {
			L->has_own_v = 0;
		} else if (pred_mla(m, i)) {
			if (m->backend && m->arch_info->has_hyper_connections &&
				!backend_has_cap(m->backend, BCAP_IS_HOST)) {
				if (L->k_b_w.type != GGML_TYPE_F32) {
					dequant_ref_to_f32(m, &L->k_b_w, (size_t)m->mla.qk_nope * m->mla.kv_lora,
									   (size_t)m->n_heads);
					L->mla_kb_f32 = 1;
				}
				if (L->v_b_w.type != GGML_TYPE_F32) {
					dequant_ref_to_f32(m, &L->v_b_w, (size_t)m->mla.kv_lora * m->mla.v_head,
									   (size_t)m->n_heads);
					L->mla_vb_f32 = 1;
				}
			} else if (m->backend && !(m->backend->attention_mla && m->backend->kv_put_mla)) {
				backend *host		= backend_host();
				L->kv_a_norm_w.type = GGML_TYPE_F32;
				L->mla_kvn_host =
					dequant_ref_to_host_f32(m, &L->kv_a_norm_w, m->mla.kv_lora, 1, host);
				L->mla_kb_f32 =
					dequant_ref_to_host_f32(m, &L->k_b_w, (size_t)m->mla.qk_nope * m->mla.kv_lora,
											(size_t)m->n_heads, host);
				L->mla_vb_f32 = dequant_ref_to_host_f32(
					m, &L->v_b_w, (size_t)m->mla.kv_lora * m->mla.v_head, (size_t)m->n_heads, host);
			}
			L->wq		 = (weight_ref){0};
			L->wk		 = (weight_ref){0};
			L->wv		 = (weight_ref){0};
			L->has_own_v = 0;
		}

		if (L->is_moe_layer) {
			if (m->moe.n_shared_experts > 0)
				L->intermediate = m->moe.moe_intermediate * m->moe.n_shared_experts;
			if (!m->arch_info->uses_moe_shared_dense_ffn) {
				L->gate_w = (weight_ref){0};
				L->up_w	  = (weight_ref){0};
				L->down_w = (weight_ref){0};
			}
			char ename[160];
			snprintf(ename, sizeof(ename), "blk.%d.ffn_gate_up_exps.weight", i);
			const gguf_tensor *gut = gguf_find_tensor(g, ename);
			snprintf(ename, sizeof(ename), "blk.%d.ffn_down_exps.weight", i);
			const gguf_tensor *dt = gguf_find_tensor(g, ename);
			snprintf(ename, sizeof(ename), "blk.%d.ffn_gate_exps.weight", i);
			const gguf_tensor *gt = gguf_find_tensor(g, ename);
			snprintf(ename, sizeof(ename), "blk.%d.ffn_up_exps.weight", i);
			const gguf_tensor *ut = gguf_find_tensor(g, ename);

			if (gut && dt) {
				size_t gate_up_row =
					ggml_row_size(gut->type, (size_t)m->moe.moe_intermediate * 2 * m->dim);
				size_t down_row = ggml_row_size(dt->type, (size_t)m->dim * m->moe.moe_intermediate);
				L->experts		= xcalloc(m->moe.n_experts, sizeof(*L->experts));
				for (int e = 0; e < m->moe.n_experts; e++) {
					fill_expert_desc(
						&L->experts[e], (const char *)gut->data + ((size_t)e * gate_up_row), NULL,
						(const char *)dt->data + ((size_t)e * down_row), gut->type, gut->type,
						dt->type, 1, gut->offset + ((uint64_t)e * gate_up_row), 0,
						dt->offset + ((uint64_t)e * down_row));
				}
				snprintf(ename, sizeof(ename), "blk.%d.ffn_gate_up_exps.scale", i);
				const float *sc = NULL;
				if (expert_scale_f32(g, ename, m->moe.n_experts, &sc)) {
					for (int e = 0; e < m->moe.n_experts; e++) {
						L->experts[e].gate_scale = sc[e];
						L->experts[e].up_scale	 = sc[e];
					}
					if (i == m->moe.first_dense_layer)
						DEBUG("MoE: gate_up scales loaded");
				}
				snprintf(ename, sizeof(ename), "blk.%d.ffn_down_exps.scale", i);
				sc = NULL;
				if (expert_scale_f32(g, ename, m->moe.n_experts, &sc)) {
					for (int e = 0; e < m->moe.n_experts; e++)
						L->experts[e].down_scale = sc[e];
					if (i == m->moe.first_dense_layer)
						DEBUG("MoE: down scales loaded");
				}
				if (i == m->moe.first_dense_layer) {
					DEBUG("MoE: %d experts, fused_gate_up, %s", m->moe.n_experts,
						  ggml_type_name(L->experts[0].gate_type));
				}
			} else if (gt && ut && dt) {
				size_t gate_row = ggml_row_size(gt->type, (size_t)m->moe.moe_intermediate * m->dim);
				size_t up_row	= ggml_row_size(ut->type, (size_t)m->moe.moe_intermediate * m->dim);
				size_t down_row = ggml_row_size(dt->type, (size_t)m->dim * m->moe.moe_intermediate);
				L->experts		= xcalloc(m->moe.n_experts, sizeof(*L->experts));
				for (int e = 0; e < m->moe.n_experts; e++) {
					fill_expert_desc(
						&L->experts[e], (const char *)gt->data + ((size_t)e * gate_row),
						(const char *)ut->data + ((size_t)e * up_row),
						(const char *)dt->data + ((size_t)e * down_row), gt->type, ut->type,
						dt->type, 0, gt->offset + ((uint64_t)e * gate_row),
						ut->offset + ((uint64_t)e * up_row), dt->offset + ((uint64_t)e * down_row));
				}
				snprintf(ename, sizeof(ename), "blk.%d.ffn_gate_exps.scale", i);
				const float *sc = NULL;
				if (expert_scale_f32(g, ename, m->moe.n_experts, &sc)) {
					for (int e = 0; e < m->moe.n_experts; e++)
						L->experts[e].gate_scale = sc[e];
				}
				snprintf(ename, sizeof(ename), "blk.%d.ffn_up_exps.scale", i);
				sc = NULL;
				if (expert_scale_f32(g, ename, m->moe.n_experts, &sc)) {
					for (int e = 0; e < m->moe.n_experts; e++)
						L->experts[e].up_scale = sc[e];
				}
				snprintf(ename, sizeof(ename), "blk.%d.ffn_down_exps.scale", i);
				sc = NULL;
				if (expert_scale_f32(g, ename, m->moe.n_experts, &sc)) {
					for (int e = 0; e < m->moe.n_experts; e++)
						L->experts[e].down_scale = sc[e];
				}
				if (i == m->moe.first_dense_layer) {
					DEBUG("MoE: %d experts, merged, %s", m->moe.n_experts,
						  ggml_type_name(L->experts[0].gate_type));
				}
			} else {
				L->experts		  = xcalloc(m->moe.n_experts, sizeof(*L->experts));
				int per_expert_ok = 1;
				for (int e = 0; e < m->moe.n_experts; e++) {
					snprintf(ename, sizeof(ename), "blk.%d.ffn_gate.%d.weight", i, e);
					const gguf_tensor *get = gguf_find_tensor(g, ename);
					snprintf(ename, sizeof(ename), "blk.%d.ffn_up.%d.weight", i, e);
					const gguf_tensor *uet = gguf_find_tensor(g, ename);
					snprintf(ename, sizeof(ename), "blk.%d.ffn_down.%d.weight", i, e);
					const gguf_tensor *det = gguf_find_tensor(g, ename);
					if (!get || !uet || !det) {
						per_expert_ok = 0;
						break;
					}
					fill_expert_desc(&L->experts[e], get->data, uet->data, det->data, get->type,
									 uet->type, det->type, 0, get->offset, uet->offset,
									 det->offset);
				}
				if (!per_expert_ok) {
					ERROR("missing expert tensors for MoE layer %d", i);
					DEBUG("layer %d: checked fused (ffn_gate_up_exps), merged "
						  "(ffn_*_exps.weight), and per-expert (ffn_*.{j}.weight) "
						  "tensor names, found none",
						  i);
					return ERR_FORMAT;
				}
				if (i == m->moe.first_dense_layer) {
					DEBUG("MoE: %d experts, per-expert tensors, %s", m->moe.n_experts,
						  ggml_type_name(L->experts[0].gate_type));
				}
			}
		}

		if (m->arch_info->has_variable_layer_dims) {
			char kname[128];
			snprintf(kname, sizeof(kname), "blk.%d.attn_k.weight", i);
			const gguf_tensor *kt = gguf_find_tensor(g, kname);
			if (kt && kt->n_dims == 2 && L->head_dim > 0) {
				uint64_t kv_out_dim = kt->dims[1];
				if (kv_out_dim % (uint64_t)L->head_dim != 0) {
					WARN("blk.%d.attn_k.weight kv_out=%llu not divisible by "
						 "head_dim=%d; keeping n_kv_heads=%d (from metadata)",
						 i, (unsigned long long)kv_out_dim, L->head_dim, L->n_kv_heads);
				} else {
					int inferred = (int)(kv_out_dim / (uint64_t)L->head_dim);
					if (m->layer_dims.n_kv_heads_per_layer &&
						m->layer_dims.n_kv_heads_per_layer[i] > 0 &&
						m->layer_dims.n_kv_heads_per_layer[i] != inferred) {
						WARN("blk.%d: metadata head_count_kv[%d]=%d disagrees "
							 "with tensor shape (kv_out=%llu / head_dim=%d => %d); "
							 "trusting metadata",
							 i, i, m->layer_dims.n_kv_heads_per_layer[i],
							 (unsigned long long)kv_out_dim, L->head_dim, inferred);
					} else if (!m->layer_dims.n_kv_heads_per_layer ||
							   m->layer_dims.n_kv_heads_per_layer[i] == 0) {
						L->n_kv_heads = inferred;
					}
				}
			}
		}

		if (pred_layer_out_scale(m, i)) {
			const float *p	   = L->layer_out_scale_w.host_ptr;
			L->layer_out_scale = p ? p[0] : 1.0f;
		}
		if (m->arch_info->has_variable_layer_dims) {
			L->is_sliding = !L->is_global_layer;
		} else if (m->sliding_window > 0) {
			int period	  = m->arch_info->sliding_window_period;
			L->is_sliding = ((i + 1) % period) != 0;
		}
	}

	model_build_weight_refs(m);

	return OK;
}

status_code model_build_weight_refs(model *m) {
	m->wrefs_by_layer = xnew0(weight_ref *, (size_t)m->n_layers * WIDX_COUNT);
	for (int li = 0; li < m->n_layers; li++) {
		layer_weights *L	  = &m->layers[li];
		weight_ref	 **row	  = &m->wrefs_by_layer[(size_t)li * WIDX_COUNT];
		row[WIDX_TOK_EMBD]	  = (weight_ref *)&m->tok_embd;
		row[WIDX_OUTPUT_NORM] = (weight_ref *)&m->output_norm_w;
		row[WIDX_OUTPUT_W]	  = (weight_ref *)&m->output_w;
		row[WIDX_ROPE_FREQS]  = m->rope_freqs_count > 0 ? (weight_ref *)&m->rope_freqs_w : NULL;
		row[WIDX_PER_LAYER_TOK_EMBD]   = (weight_ref *)&m->layer_dims.per_layer_tok_embd;
		row[WIDX_PER_LAYER_MODEL_PROJ] = (weight_ref *)&m->layer_dims.per_layer_model_proj;
		row[WIDX_PER_LAYER_PROJ_NORM]  = (weight_ref *)&m->layer_dims.per_layer_proj_norm_w;
		for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++)
			if (layer_specs[si].widx != WIDX_NONE)
				row[layer_specs[si].widx] = (weight_ref *)((char *)L + layer_specs[si].offset);
	}

	for (struct model_tensor_binding *b = m->bindings; b; b = b->next) {
		int first = b->layer < 0 ? 0 : b->layer;
		int end	  = b->layer < 0 ? m->n_layers : first + 1;
		for (int li = first; li < end; li++)
			m->wrefs_by_layer[(size_t)li * WIDX_COUNT + b->index] = &b->ref;
	}
	return OK;
}

status_code model_set_layer_backend_range(model *m, int begin, int end, backend *b) {
	if (!m || !m->layers || begin < 0 || end <= begin)
		return ERR_INVALID_ARG;
	if (end > m->n_layers)
		end = m->n_layers;
	if (!m->layer_backends) {
		m->layer_backends	= xnew0(backend *, (size_t)m->n_layers);
		m->n_layer_backends = m->n_layers;
		for (int i = 0; i < m->n_layers; i++)
			m->layer_backends[i] = m->backend;
	}
	for (int i = begin; i < end; i++)
		m->layer_backends[i] = b;
	if (b != m->backend)
		m->mixed_backend_mode = 1;
	return OK;
}

status_code model_load_parse_view(model *m, const char *path, backend *bk, int use_mmap,
								  const char *repack_config, gguf_ctx *preparsed,
								  model_gguf_view_fn view, void *view_ud) {
	memset(m, 0, sizeof(*m));
	m->backend = bk;

	status_code s = model_load_open(m, path, use_mmap, repack_config, preparsed);
	if (s != OK) {
		goto fail;
	}
	if (view) {
		s = view(&m->gctx, view_ud);
		if (s != OK)
			goto fail;
	}

	const gguf_ctx *g = &m->gctx;

	m->arch = arch_detect(g);
	if (m->arch == ARCH_UNKNOWN) {
		s = ERR_FORMAT;
		goto fail;
	}
	m->arch_info = arch_lookup(m->arch);

	const char *gguf_arch = NULL;
	if (gguf_get_str(g, "general.architecture", &gguf_arch) != OK || !gguf_arch) {
		ERROR(
			"model_load: missing 'general.architecture' (should have been caught by arch_detect)");
		s = ERR_FORMAT;
		goto fail;
	}
	const char *prefix = gguf_arch;

	s = model_load_metadata(m, g, prefix);
	if (s != OK) {
		goto fail;
	}

	const decision_ops *decision = decision_ops_of(g);
	m->variant					 = decision ? decision->variant : NULL;
	if (m->variant && m->variant->configure) {
		s = m->variant->configure(m);
		if (s != OK)
			goto fail;
	}

	s = model_load_tensor_layout(m, g);
	if (s != OK) {
		goto fail;
	}

	if (validate_model_dims(m, g)) {
		s = ERR_FORMAT;
		goto fail;
	}

	model_mem_estimates_ensure(m);

	return OK;

fail:
	ERROR("model_load_parse: aborting load of '%s' due to above error", path);
	model_free(m);
	return (s == OK) ? ERR_FORMAT : s;
}

status_code model_load_parse(model *m, const char *path, backend *bk, int use_mmap,
							 const char *repack_config, gguf_ctx *preparsed) {
	return model_load_parse_view(m, path, bk, use_mmap, repack_config, preparsed, NULL, NULL);
}

status_code model_upload_weights(model *m) {
	if (g_monitor && g_monitor->fd >= 0) {
		monitor_emit_load_upload_start(g_monitor);
	}
	uint64_t up_t0 = time_us();

	mem_alloc_class prev = mem_account_set_class(MEM_ALLOC_WEIGHTS);
	status_code		up_s = upload_all_weights(m);
	mem_account_set_class(prev);
	if (up_s != OK) {
		ERROR("model_upload: weight upload failed (%d)", up_s);
		return up_s;
	}
	if (m->mem_store) {
		status_code fs = mem_store_flush(m->mem_store);
		if (fs != OK)
			return fs;
		m->mem_non_expert_bytes = mem_store_bytes(m->mem_store);
		m->mem_estimates_valid	= true;
	}

	DEBUG("weights uploaded in %llu ms", (unsigned long long)((time_us() - up_t0) / 1000));
#ifdef __GLIBC__
	malloc_trim(0);
#endif
	if (g_monitor && g_monitor->fd >= 0) {
		monitor_emit_load_upload_done(g_monitor, (time_us() - up_t0) / 1000);
	}
	return OK;
}

status_code model_build_recipe(model *m) {
	m->recipe = recipe_build(m);
	if (!m->recipe) {
		ERROR("model_load: no recipe builder registered for arch '%s' "
			  "— cannot load model",
			  m->arch_info->gguf_name);
		return ERR_FORMAT;
	}
	DEBUG("recipe: built for arch '%s' (pre=%d layer=%d post=%d ops)", m->arch_info->gguf_name,
		  m->recipe->n_pre_ops, m->recipe->layer.n_ops, m->recipe->n_post_ops);
	return OK;
}

status_code model_load_backend_ex_repack(model *m, const char *path, backend *bk, int use_mmap,
										 const char *repack_config) {
	status_code s = model_load_parse(m, path, bk, use_mmap, repack_config, NULL);
	if (s != OK)
		return s;

	s = model_upload_weights(m);
	if (s != OK) {
		model_free(m);
		return s;
	}

	s = model_build_recipe(m);
	if (s != OK) {
		model_free(m);
		return s;
	}

	return OK;
}

status_code model_attach_weights(model *dst, const model *src, mem_role role) {
	if (role != MEM_ROLE_SHARED && role != MEM_ROLE_STAGED)
		return ERR_INVALID_ARG;
	if (!dst || !src || !src->mem_store || !src->layers || !dst->layers || !dst->wrefs_by_layer)
		return ERR_INVALID_ARG;
	if (dst->n_layers != src->n_layers || dst->dim != src->dim || dst->n_heads != src->n_heads)
		return ERR_INVALID_ARG;
	for (int li = 0; li < dst->n_layers; li++) {
		weight_ref **row = &dst->wrefs_by_layer[(size_t)li * WIDX_COUNT];
		for (int wi = 0; wi < WIDX_COUNT; wi++) {
			weight_ref *r = row[wi];
			if (r && r->buf.handle && (!r->buf.mem || !r->buf.mem->store))
				return ERR_UNSUPPORTED;
		}
	}

	dst->shares_weights = role == MEM_ROLE_SHARED;

	dst->tok_embd						  = src->tok_embd;
	dst->output_norm_w					  = src->output_norm_w;
	dst->output_w						  = src->output_w;
	dst->rope_freqs_w					  = src->rope_freqs_w;
	dst->rope_freqs						  = src->rope_freqs;
	dst->layer_dims.per_layer_tok_embd	  = src->layer_dims.per_layer_tok_embd;
	dst->layer_dims.per_layer_model_proj  = src->layer_dims.per_layer_model_proj;
	dst->layer_dims.per_layer_proj_norm_w = src->layer_dims.per_layer_proj_norm_w;
	memcpy(dst->layers, src->layers, (size_t)dst->n_layers * sizeof(*dst->layers));
	dst->qkv_fused_layers = src->qkv_fused_layers;

	struct model_tensor_binding *db = dst->bindings;
	struct model_tensor_binding *sb = src->bindings;
	while (db && sb) {
		if (db->tensor != sb->tensor &&
			(!db->tensor || !sb->tensor || strcmp(db->tensor->name, sb->tensor->name) != 0))
			return ERR_INVALID_ARG;
		db->ref = sb->ref;
		db		= db->next;
		sb		= sb->next;
	}
	if (db || sb)
		return ERR_INVALID_ARG;

	for (int li = 0; li < dst->n_layers; li++) {
		weight_ref **row = &dst->wrefs_by_layer[(size_t)li * WIDX_COUNT];
		for (int wi = 0; wi < WIDX_COUNT; wi++) {
			weight_ref *r = row[wi];
			if (!r || !r->buf.handle)
				continue;
			if (r->buf.owner == dst->backend)
				continue;
			if (!r->buf.mem || !r->buf.mem->store)
				return ERR_UNSUPPORTED;
			buffer		view;
			status_code s = mem_store_view(src->mem_store, r->buf.mem, r->buf.offset, r->buf.size,
										   dst->backend, &view);
			if (s != OK)
				return s;
			r->buf		= view;
			r->host_ptr = view.host_ptr;
		}
	}

	if (role == MEM_ROLE_STAGED) {
		for (int li = 0; li < dst->n_layers; li++) {
			layer_weights *L	  = &dst->layers[li];
			L->qkv_fused_host	  = NULL;
			L->shexp_fused_host	  = NULL;
			L->gate_up_fused_host = NULL;
			L->experts			  = NULL;
			if (L->mla_kb_f32)
				L->k_b_w.host_ptr = NULL;
			if (L->mla_vb_f32)
				L->v_b_w.host_ptr = NULL;
			if (L->mla_kvn_host)
				L->kv_a_norm_w.host_ptr = NULL;
		}
	}

	return OK;
}

static void free_weight_buf(buffer *buf) {
	buffer_release(buf);
}

static bool widx_is_model_global(weight_idx w) {
	switch (w) {
	case WIDX_TOK_EMBD:
	case WIDX_OUTPUT_NORM:
	case WIDX_OUTPUT_W:
	case WIDX_ROPE_FREQS:
	case WIDX_PER_LAYER_TOK_EMBD:
	case WIDX_PER_LAYER_MODEL_PROJ:
	case WIDX_PER_LAYER_PROJ_NORM:
		return true;
	default:
		return false;
	}
}

void model_free(model *m) {
	if (!m)
		return;

	if (m->moe_cache) {
		moe_stream_cache_free(m->moe_cache);
		m->moe_cache = NULL;
	}

	if (!m->shares_weights) {
		for (struct model_tensor_binding *b = m->bindings; b; b = b->next) {
			free_weight_buf(&b->ref.buf);
			memset(&b->ref.buf, 0, sizeof(b->ref.buf));
		}
	}
	if (m->backend && m->layers && !m->shares_weights) {
		for (int i = 0; i < m->n_layers; i++) {
			layer_weights *L = &m->layers[i];
			if (L->qkv_fused) {
				memset(&L->wq.buf, 0, sizeof(L->wq.buf));
				memset(&L->wk.buf, 0, sizeof(L->wk.buf));
				memset(&L->wv.buf, 0, sizeof(L->wv.buf));
			}
			if (L->shexp_fused)
				memset(&L->shexp_up_w.buf, 0, sizeof(L->shexp_up_w.buf));
			void *seen[WIDX_COUNT + 32];
			int	  n_seen = 0;
			if (m->wrefs_by_layer) {
				weight_ref **row = &m->wrefs_by_layer[(size_t)i * WIDX_COUNT];
				for (int w = 0; w < WIDX_COUNT; w++) {
					if (widx_is_model_global((weight_idx)w) || !row[w])
						continue;
					void *handle = row[w]->buf.handle;
					int	  dup	 = 0;
					for (int k = 0; handle && k < n_seen; k++)
						dup |= seen[k] == handle;
					if (dup)
						continue;
					free_weight_buf(&row[w]->buf);
					if (handle)
						seen[n_seen++] = handle;
				}
			}
			XFREE(L->qkv_fused_host);
			if (L->mla_kb_f32) {
				xfree((void *)L->k_b_w.host_ptr);
				L->k_b_w.host_ptr = NULL;
			}
			if (L->mla_vb_f32) {
				xfree((void *)L->v_b_w.host_ptr);
				L->v_b_w.host_ptr = NULL;
			}
			if (L->mla_kvn_host) {
				xfree((void *)L->kv_a_norm_w.host_ptr);
				L->kv_a_norm_w.host_ptr = NULL;
			}
			XFREE(L->shexp_fused_host);
			XFREE(L->experts);
			XFREE(L->gate_up_fused_host);
			for (size_t si = 0; si < ARRAY_LEN(layer_specs); si++) {
				if (layer_specs[si].widx != WIDX_NONE)
					continue;
				weight_ref *r	   = (weight_ref *)((char *)L + layer_specs[si].offset);
				void	   *handle = r->buf.handle;
				int			dup	   = 0;
				for (int k = 0; handle && k < n_seen; k++)
					dup |= seen[k] == handle;
				if (dup)
					continue;
				free_weight_buf(&r->buf);
				if (handle && n_seen < (int)ARRAY_LEN(seen))
					seen[n_seen++] = handle;
			}
		}
		bool output_shares_embd = m->output_w.buf.handle == m->tok_embd.buf.handle;
		free_weight_buf(&m->tok_embd.buf);
		free_weight_buf(&m->output_norm_w.buf);
		if (!output_shares_embd)
			free_weight_buf(&m->output_w.buf);
		free_weight_buf(&m->hc_head_norm_w.buf);
		free_weight_buf(&m->hc_head_down_w.buf);
		free_weight_buf(&m->hc_head_up_w.buf);
		free_weight_buf(&m->layer_dims.per_layer_tok_embd.buf);
		free_weight_buf(&m->layer_dims.per_layer_model_proj.buf);
		free_weight_buf(&m->layer_dims.per_layer_proj_norm_w.buf);
		free_weight_buf(&m->rope_freqs_w.buf);
	}

	while (m->bindings) {
		struct model_tensor_binding *next = m->bindings->next;
		xfree(m->bindings);
		m->bindings = next;
	}
	xfree(m->variant_data);
	xfree(m->layers);
	xfree(m->layer_dims.is_global_layer);
	xfree(m->layer_dims.ffn_lengths);
	xfree(m->layer_dims.n_kv_heads_per_layer);
	XFREE(m->hybrid.recurrent_layers);
	xfree(m->ngram.layers);
	xfree(m->ngram.layer_multipliers);
	xfree(m->ngram.head_offsets);
	xfree(m->ngram.head_vocab_sizes);
	xfree(m->ngram.history);
	xfree(m->ngram.cache_keys);
	xfree(m->ngram.cache_rows);
	xfree(m->ngram.table);
	memset(&m->ngram, 0, sizeof(m->ngram));
	gguf_free(&m->gctx);
	XFREE(m->model_path);
	xfree((char *)m->repack_config);
	m->repack_config = NULL;

	if (m->recipe) {
		recipe_free(m->recipe);
		m->recipe = NULL;
	}
	XFREE(m->wrefs_by_layer);
	XFREE(m->tensor_data_order);
	m->tensor_data_order_n = 0;

	if (m->layer_backends) {
		if (m->owns_backend) {
			for (int i = 0; i < m->n_layer_backends; i++) {
				if (m->layer_backends[i] && m->layer_backends[i] != m->backend &&
					!backend_has_cap(m->layer_backends[i], BCAP_IS_HOST)) {
					backend_destroy(m->layer_backends[i]);
				}
			}
		}
		XFREE(m->layer_backends);
		m->n_layer_backends = 0;
	}

	xfree(m->kda.swiglu_clamp_exp);
	xfree(m->kda.swiglu_clamp_shexp);

	if (m->owns_backend)
		backend_destroy(m->backend);

	memset(m, 0, sizeof(*m));
}
