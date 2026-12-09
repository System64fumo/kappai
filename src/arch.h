#ifndef ARCH_H
#define ARCH_H

#include "common.h"
#include "loader/gguf.h"

typedef enum {
	ARCH_UNKNOWN = 0,
	ARCH_LLAMA,
	ARCH_GEMMA4,
	ARCH_GEMMA4_MOE,
	ARCH_GLM_DSA,
	ARCH_QWEN35,
	ARCH_LFM2,
	ARCH_LFM2MOE,
	ARCH_LFM3,
	ARCH_GLM5_NEXT,
	ARCH_QWEN3VL,
	ARCH_QWEN3,
	ARCH_QWEN4,
} model_arch;

typedef struct {
	const char *gguf_name;
	const char *key_prefix;
	model_arch	arch;

	float default_rope_theta;
	int	  sliding_window_period;
	int	  moe_first_dense_layers;

	bool has_scale_embeddings;
	bool has_qk_norm;
	bool has_post_norm_ple;
	bool uses_gelu_activation;
	bool uses_norm_v_without_weight;
	bool has_attn_post_norm;
	bool has_ffn_post_norm;
	bool has_layer_output_scale;
	bool has_variable_layer_dims;
	bool uses_neox_rope;
	bool is_moe;
	bool uses_moe_softmax_router;
	bool has_shared_expert;
	bool uses_moe_shared_dense_ffn;
	bool is_mla;
	bool is_hybrid_recurrent;
	bool is_kda;
	bool has_hyper_connections;
	bool hybrid_shortconv;
	bool has_attn_output_gate;
	bool uses_post_attn_norm_for_ffn;
	bool uses_moe_norm_topk_prob;
	bool uses_moe_raw_router;
	bool has_ngram_ple;
	bool uses_gdn_sigmoid_gate;
} arch_info;

const arch_info *arch_lookup(model_arch a);

model_arch arch_detect(const gguf_ctx *g);

#endif
