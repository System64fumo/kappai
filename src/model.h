#ifndef MODEL_H
#define MODEL_H

#include "arch.h"
#include "backend/backend.h"
#include "common.h"
#include "config.h"
#include "loader/gguf.h"
#include "memory.h"

#define MODEL_MAX_EXPERT_PARTS 8
#define MODEL_REPACK_TABLE_SIZE 128

struct model_recipe;
typedef struct model_recipe model_recipe;

struct model;
struct layer_tensor_spec;

typedef struct {
	status_code (*configure)(struct model *m);
	status_code (*load_layer)(struct model *m, int li);
	model_recipe *(*recipe)(const struct model *m);
	bool (*layer_spec_applies)(const struct model *m, const struct layer_tensor_spec *spec, int li);
} model_variant;

typedef struct model_tensor_binding model_tensor_binding;

typedef struct weight_ref {
	buffer		buf;
	const void *host_ptr;
	uint64_t	dequant_rows, dequant_cols;
	uint32_t	type;
	bool		dequant_native;
} weight_ref;

struct expert_desc {
	const void *gate_w;
	const void *up_w;
	const void *down_w;
	uint64_t	gate_off, up_off, down_off;
	float		gate_scale, up_scale, down_scale;
	uint16_t	gate_type, up_type, down_type;
	bool		gate_up_fused;
};

typedef struct layer_weights {
	void			   *gate_up_fused_host;
	void			   *shexp_fused_host;
	void			   *qkv_fused_host;
	struct expert_desc *experts;

	weight_ref attn_norm_w;
	weight_ref wq, wk, wv, wo;
	weight_ref ffn_norm_w;
	weight_ref gate_w, up_w, down_w;

	weight_ref post_attn_norm_w;
	weight_ref post_ffn_norm_w;

	weight_ref gate_up_w;
	weight_ref qkv_w;

	weight_ref attn_q_norm_w;
	weight_ref attn_k_norm_w;
	weight_ref attn_qkv_w;
	weight_ref attn_gate_w;
	weight_ref ssm_conv1d_w;
	weight_ref ssm_dt_b;
	weight_ref ssm_a;
	weight_ref ssm_beta_w;
	weight_ref ssm_alpha_w;
	weight_ref ssm_norm_w;
	weight_ref ssm_out_w;
	weight_ref ple_post_norm_w;
	weight_ref ple_inp_gate_w;
	weight_ref ple_proj_w;
	weight_ref layer_out_scale_w;

	weight_ref kda_f_a_w, kda_f_b_w, kda_g_a_w, kda_g_b_w;
	weight_ref kda_conv_q_w, kda_conv_k_w, kda_conv_v_w;
	weight_ref hc_attn_fn_w, hc_attn_base_w, hc_attn_scale_w;
	weight_ref hc_ffn_fn_w, hc_ffn_base_w, hc_ffn_scale_w;

	weight_ref q_a_w, q_b_w, q_a_norm_w;
	weight_ref kv_a_w, k_b_w, v_b_w, kv_a_norm_w;

	weight_ref router_w;
	weight_ref router_bias;
	weight_ref router_scale_w;

	weight_ref shexp_gate_w, shexp_up_w, shexp_down_w;

	weight_ref hc_attn_norm_w, hc_attn_up_w, hc_attn_down_inject_w;
	weight_ref hc_ffn_norm_w, hc_ffn_up_w, hc_ffn_down_inject_w;

	weight_ref ple_key_w, ple_value_w;
	weight_ref ple_norm_key_w, ple_norm_query_w, ple_norm_conv_w, ple_conv1d_w;

	weight_ref indexer_q_proj_w, indexer_k_proj_w;
	weight_ref indexer_q_norm_w, indexer_k_norm_w;

	weight_ref ffn_pre_norm_2_w;
	weight_ref ffn_post_norm_1_w;
	weight_ref ffn_post_norm_2_w;

	int32_t head_dim;
	int32_t intermediate;
	float	layer_out_scale;
	int32_t n_kv_heads;
	int32_t rope_dim;

	bool	gate_up_fused;
	bool	shexp_fused;
	bool	qkv_fused;
	bool	is_sliding;
	uint8_t is_global_layer;
	bool	has_own_v;
	bool	is_recurrent;
	bool	mla_kb_f32;
	bool	mla_vb_f32;
	bool	mla_kvn_host;
	bool	is_moe_layer;
	bool	experts_resident;
} layer_weights;

typedef struct {
	struct backend *be;
	int				count;
	int				priority;
} model_expert_part;

typedef struct model_mla_params {
	int32_t q_lora;
	int32_t kv_lora;
	int32_t qk_nope;
	int32_t qk_rope;
	int32_t qk_head;
	int32_t v_head;
} model_mla_params;

typedef struct model_kda_params {
	int32_t head_dim;
	int32_t hc_count;
	int32_t hc_low_rank;
	int32_t hc_sinkhorn_iters;
	float	gate_lower_bound;
	float	hc_eps;
	float  *swiglu_clamp_exp;
	float  *swiglu_clamp_shexp;
} model_kda_params;

typedef struct model_moe_params {
	int32_t n_experts;
	int32_t n_experts_used;
	int32_t n_shared_experts;
	int32_t moe_intermediate;
	int32_t n_group;
	int32_t topk_group;
	int32_t first_dense_layer;
	float	routed_scale;
	float	router_dim_scale;
	bool	norm_topk_prob;
	bool	experts_resident;
} model_moe_params;

typedef struct model_layer_dims_params {
	int32_t	 head_dim_swa;
	int32_t	 head_dim_global;
	int32_t	 rope_dim_swa;
	int32_t	 rope_dim_global;
	int32_t	 n_embd_per_layer;
	int32_t	 n_layer_kv_from_start;
	int32_t	 kv_layer_swa;
	int32_t	 kv_layer_global;
	float	 rope_theta_swa;
	float	 rope_theta_global;
	uint8_t *is_global_layer;
	int32_t *ffn_lengths;
	int32_t *n_kv_heads_per_layer;

	weight_ref per_layer_tok_embd;
	weight_ref per_layer_model_proj;
	weight_ref per_layer_proj_norm_w;
} model_layer_dims_params;

typedef struct model_qsa_params {
	int32_t n_heads;
	int32_t head_dim;
	int32_t top_k;
	int32_t kpool;
} model_qsa_params;

typedef struct model_hybrid_params {
	int32_t conv_kernel;
	int32_t inner_size;
	int32_t state_size;
	int32_t n_value_heads;
	int32_t n_key_heads;
	int32_t full_attention_interval;
	int32_t key_dim;
	int32_t value_head_dim;
	int32_t value_dim;
	int32_t conv_dim;
	int32_t conv_channels;

	uint8_t *recurrent_layers;
} model_hybrid_params;

typedef struct model_ngram_params {
	int32_t	  ngram_size;
	int32_t	  heads_per_ngram;
	int32_t	  conv_kernel;
	int32_t	  head_dim;
	int32_t	  n_heads;
	int32_t	  eos_token_id;
	int32_t	  image_token_id;
	int32_t	 *layers;
	int32_t	  n_layers;
	uint64_t *layer_multipliers;
	uint64_t *head_offsets;
	uint64_t *head_vocab_sizes;
	uint64_t  total_rows;
	int32_t	 *history;
	int32_t	  history_cap;
	uint32_t *cache_keys;
	float	 *cache_rows;
	uint8_t	 *table;
	uint32_t  cache_cap;
	int		  cache_ready;
} model_ngram_params;

typedef struct model_tensor_slot {
	const void *data;
	size_t		tensor_idx;
} model_tensor_slot;

typedef struct split_head split_head;
typedef struct ffn_shard  ffn_shard;

typedef struct {
	backend *be;
	int		 weight;
} shard_share;

typedef struct model {
	const arch_info			*arch_info;
	const float				*rope_freqs;
	weight_ref				 rope_freqs_w;
	weight_ref				 tok_embd, output_norm_w, output_w;
	weight_ref				 hc_head_norm_w, hc_head_down_w, hc_head_up_w;
	layer_weights			*layers;
	struct moe_stream_cache *moe_cache;
	backend					*backend;
	mem_store				*mem_store;
	split_head				*split_head;
	ffn_shard				*ffn_shard;
	shard_share				 shares[CONFIG_MAX_HCS_DEVICES];
	int						 n_shares;
	char					*model_path;
	const char				*repack_config;
	const char				*fuse_config;
	model_recipe			*recipe;
	const model_variant		*variant;
	void					*variant_data;
	model_tensor_binding	*bindings;
	weight_ref			   **wrefs_by_layer;
	backend				   **layer_backends;
	const mem_topology		*topo;
	model_expert_part		 expert_parts[MODEL_MAX_EXPERT_PARTS];
	int						 n_expert_parts;
	int						 host_priority;
	model_tensor_slot		*tensor_data_order;
	size_t					 tensor_data_order_n;

	model_layer_dims_params layer_dims;
	model_hybrid_params		hybrid;
	gguf_ctx				gctx;

	model_mla_params   mla;
	model_kda_params   kda;
	model_moe_params   moe;
	model_ngram_params ngram;
	model_qsa_params   qsa;

	model_arch arch;
	int32_t	   n_layers, n_ctx, dim, n_heads, n_kv_heads, head_dim;
	int32_t	   max_batch;
	float	   dim_sqrt;
	int32_t	   intermediate, vocab_size, rope_dim;
	float	   norm_eps, rope_theta;
	float	   final_logit_softcap;
	int32_t	   sliding_window;
	int32_t	   rope_freqs_count;
	int32_t	   qkv_fused_layers;
	int32_t	   n_layer_backends;

	bool tie_embeddings;
	bool skip_output_head;
	bool has_per_layer_embeddings;
	bool moe_stream_enabled;
	bool owns_backend;
	bool use_mmap;
	bool mixed_backend_mode;
	bool shares_weights;
	bool full_sequence;
	int	 output_size;

	size_t mem_non_expert_bytes;
	size_t mem_per_expert_bytes;
	bool   mem_estimates_valid;

	uint8_t repack_table[MODEL_REPACK_TABLE_SIZE];
	bool	repack_table_valid;
} model;

status_code model_load(model *m, const char *path);
status_code model_load_backend_ex_repack(model *m, const char *path, backend *bk, int use_mmap,
										 const char *repack_config);

status_code model_load_parse(model *m, const char *path, backend *bk, int use_mmap,
							 const char *repack_config, gguf_ctx *preparsed);

typedef status_code (*model_gguf_view_fn)(gguf_ctx *g, void *ud);

status_code model_load_parse_view(model *m, const char *path, backend *bk, int use_mmap,
								  const char *repack_config, gguf_ctx *preparsed,
								  model_gguf_view_fn view, void *view_ud);
status_code model_probe_shape(const char *path, int *n_layers, int *n_experts, int *n_kv_layers);
status_code model_probe_shape_gguf(const gguf_ctx *g, int *n_layers, int *n_experts,
								   int *n_kv_layers);
bool		model_probe_ngram(const char *path);
status_code model_upload_weights(model *m);
status_code model_attach_weights(model *dst, const model *src, mem_role role);
status_code model_build_recipe(model *m);
status_code model_ensure_loaded(model *m, const void *host_ptr);
void		model_free(model *m);

int	 model_should_repack(uint32_t type, const char *repack_config);
void model_repack_table_build(model *m);

static inline int model_should_repack_cached(const model *m, uint32_t type) {
	if (m->repack_table_valid && type < MODEL_REPACK_TABLE_SIZE)
		return m->repack_table[type];
	return model_should_repack(type, m->repack_config);
}

static inline backend *model_layer_backend(const model *m, int li) {
	if (!m || !m->layer_backends || li < 0 || li >= m->n_layer_backends)
		return m ? m->backend : NULL;
	backend *b = m->layer_backends[li];
	return b ? b : m->backend;
}

static inline backend *model_pin_backend(const model *m, int li, int pin_index) {
	if (!m || m->n_expert_parts == 0)
		return model_layer_backend(m, li);
	int end = 0;
	for (int i = 0; i < m->n_expert_parts; i++) {
		end += m->expert_parts[i].count;
		if (pin_index < end)
			return m->expert_parts[i].be;
	}
	return NULL;
}

static inline int model_layer_backend_is_host(const model *m, int li) {
	backend *b = model_layer_backend(m, li);
	return b && backend_has_cap(b, BCAP_IS_HOST);
}

uint16_t	model_layer_tensor_spec_offset(const struct layer_tensor_spec *spec);
status_code model_set_layer_backend_range(model *m, int begin, int end, backend *b);
typedef struct {
	uint16_t offset;
	uint8_t	 ndims;
	uint64_t d0, d1;
	char	 name[128];
} model_layer_tensor_desc;

int model_layer_tensor_specs_for_layer(const model *m, int li, model_layer_tensor_desc *out,
									   int max);

status_code model_build_weight_refs(model *m);
status_code model_bind_tensor(model *m, int li, uint8_t index, const char *name, int n_dims,
							  uint64_t d0, uint64_t d1, weight_class wc);

static inline int model_output_size(const model *m) {
	return m->output_size > 0 ? m->output_size : m->vocab_size;
}

#define model_mixed_backend_mode(m) ((m) && (m)->mixed_backend_mode)
#define model_layer_is_sliding(m, li) ((m)->sliding_window > 0 && (m)->layers[li].is_sliding)

static inline int model_layer_head_dim(const model *m, int li) {
	if (!m->layers || li < 0 || li >= m->n_layers || m->layers[li].head_dim <= 0)
		return m->head_dim;
	return m->layers[li].head_dim;
}

static inline int model_layer_intermediate(const model *m, int li) {
	if (!m->layers || li < 0 || li >= m->n_layers || m->layers[li].intermediate <= 0)
		return m->intermediate;
	return m->layers[li].intermediate;
}

static inline int model_layer_kv_heads(const model *m, int li) {
	if (!m->layers || li < 0 || li >= m->n_layers || m->layers[li].n_kv_heads <= 0)
		return m->n_kv_heads;
	return m->layers[li].n_kv_heads;
}

static inline int model_layer_has_own_v(const model *m, int li) {
	if (!m->arch_info->has_variable_layer_dims)
		return 1;
	return m->layers[li].has_own_v;
}

static inline int model_layer_has_kv(const model *m, int li) {
	if (!m->arch_info->has_variable_layer_dims)
		return 1;
	if (m->layer_dims.n_layer_kv_from_start <= 0)
		return 1;
	return li < m->layer_dims.n_layer_kv_from_start;
}

static inline int model_layer_kv_layer(const model *m, int li) {
	if (model_layer_has_kv(m, li))
		return li;
	return m->layers[li].is_global_layer ? m->layer_dims.kv_layer_global
										 : m->layer_dims.kv_layer_swa;
}

static inline int model_layer_rope_dim(const model *m, int li) {
	if (!m->arch_info->has_variable_layer_dims)
		return m->rope_dim;
	return m->layers[li].rope_dim;
}

static inline int model_layer_is_moe(const model *m, int li) {
	if (!m->arch_info->is_moe)
		return 0;
	if (li < 0 || li >= m->n_layers)
		return 0;
	return m->layers[li].is_moe_layer;
}

static inline int model_layer_is_recurrent(const model *m, int li) {
	if (!m || !m->arch_info || !m->arch_info->is_hybrid_recurrent)
		return 0;
	if (li < 0 || li >= m->n_layers)
		return 0;
	return m->layers[li].is_recurrent;
}

static inline int model_hybrid_proj_size(const model *m) {
	int q_out = m->n_heads * m->head_dim;
	int s	  = m->hybrid.conv_dim > 2 * q_out ? m->hybrid.conv_dim : 2 * q_out;
	return s;
}

static inline int model_hybrid_gate_size(const model *m) {
	int q_out = m->n_heads * m->head_dim;
	int s	  = m->hybrid.value_dim > q_out ? m->hybrid.value_dim : q_out;
	return s;
}

static inline tpool *model_get_pool(const model *m) {
	if (m->backend && m->backend->get_pool)
		return m->backend->get_pool(m->backend);
	return tpool_fetch_pool();
}

#endif
