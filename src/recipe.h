#ifndef RECIPE_H
#define RECIPE_H

#include "backend/backend.h"
#include "common.h"
#include "loader/gguf.h"
#include "log.h"
#include "model.h"
#include "profile.h"

#define RECIPE_SLOT_X 0
#define RECIPE_SLOT_XB 1
#define RECIPE_SLOT_XB2 2
#define RECIPE_SLOT_ATTN_OUT 3
#define RECIPE_SLOT_Q 4
#define RECIPE_SLOT_K 5
#define RECIPE_SLOT_V 6
#define RECIPE_SLOT_FFN_GATE 7
#define RECIPE_SLOT_FFN_UP 8
#define RECIPE_SLOT_FFN_ACT 9
#define RECIPE_SLOT_FFN_GATE_UP 10
#define RECIPE_SLOT_RESID_TMP 11
#define RECIPE_SLOT_LOGITS 14
#define RECIPE_SLOT_ROUTER_IDS 15
#define RECIPE_SLOT_ROUTER_W 16
#define RECIPE_SLOT_HYB_PROJ 17
#define RECIPE_SLOT_HYB_GATE 18
#define RECIPE_SLOT_HYB_ALPHA 19
#define RECIPE_SLOT_HYB_BETA 20
#define RECIPE_SLOT_HC 21
#define RECIPE_SLOT_HC_COEF 22
#define RECIPE_SLOT_MAX 23

#define RECIPE_SLOT_NONE 0xFF

#define OP_TOUCH_NONE 0
#define OP_TOUCH_IN0 1
#define OP_TOUCH_IN1 2
#define OP_TOUCH_IN2 3
#define OP_TOUCH_OUT 4
#define OP_TOUCH_OUT1 5
#define OP_TOUCH_OUT2 6
#define OP_TOUCH_IN3 7
#define OP_TOUCH_MAX 6

#define RECIPE_NO_WEIGHT WIDX_NONE
#define RECIPE_COALESCE_MAX 4

#define RECIPE_REGISTER(id, arch_name_str, builder_fn)                                             \
	static void __attribute__((constructor)) recipe_autoreg_##id(void) {                           \
		recipe_register(arch_name_str, builder_fn);                                                \
	}

#define OP_EMIT(e, op_expr)                                                                        \
	do {                                                                                           \
		if ((e)->count >= (e)->cap) {                                                              \
			ERROR("%s: recipe op emitter overflow (capacity %d)", (e)->arch_name, (e)->cap);       \
			abort();                                                                               \
		}                                                                                          \
		(e)->ops[(e)->count++] = (op_expr);                                                        \
	} while (0)

struct model;
struct kvcache;
struct compute_scratch;
struct layer_weights;

struct batch_scratch;
typedef struct batch_scratch batch_scratch;

typedef enum {
	OP_NONE = 0,

	OP_EMBD_LOOKUP,
	OP_SCALE_EMBEDDINGS,
	OP_PLE_BUILD,

	OP_RMSNORM,
	OP_RMSNORM_PER_HEAD,
	OP_RMSNORM_NOWEIGHT,
	OP_RMSNORM_ADD,
	OP_RMSNORM_MATMUL,

	OP_MATMUL,
	OP_MATMUL_GATE,
	OP_MATMUL_RESIDUAL,
	OP_MATMUL_MULTI,
	OP_MATMUL_FFN_DOWN,

	OP_ROPE,
	OP_ROPE_QK_FUSED,
	OP_ROPE_EXT,
	OP_QK_NORM_ROPE,

	OP_KV_PUT,
	OP_COPY_K_TO_V,
	OP_ATTENTION,

	OP_ADD,
	OP_SWAP,
	OP_FFN_ACTIVATE,
	OP_FFN_ACTIVATE_EX,
	OP_FFN_ACTIVATE_FUSED,
	OP_SCALE,

	OP_PLE_PROJ_INJECT,

	OP_SOFTCAP,
	OP_LOGITS_READBACK,

	OP_MLA_Q_PROJ,
	OP_MLA_KV_PROJ,
	OP_MLA_QKV_PROJ_FUSED,
	OP_ATTENTION_MLA,
	OP_MOE_ROUTER,
	OP_MOE_EXPERTS,
	OP_MOE_SHARED,

	OP_SPLIT_QGATE,
	OP_PARTIAL_ROPE_QK,
	OP_ATTN_OUTPUT_GATE,
	OP_GATED_DELTA_NET,
	OP_SHORTCONV,

	OP_HC_INIT,
	OP_HC_PRE,
	OP_HC_POST,
	OP_HC_FINAL,
	OP_KDA,
	OP_MLA_ABSORBED,

	OP_DF_MATMUL,
	OP_DF_CONV,
	OP_DF_RMSNORM,
	OP_DF_RMSNORM_PER_HEAD,
	OP_DF_LAYERNORM_MODULATE,
	OP_DF_ADD,
	OP_DF_GATED_ADD,
	OP_DF_ACTIVATE,
	OP_DF_FFN_ACTIVATE,
	OP_DF_ROPE_TABLE,
	OP_DF_ATTENTION,
	OP_DF_UPSAMPLE_SHORTCUT_ADD,
	OP_LAYERNORM,
	OP_ADD_BIAS,
	OP_ADD_TYPE_EMBD,
	OP_SPLIT_QKV,
	OP_ACTIVATE,
	OP_ATTENTION_FULL,

	OP_PLE_NGRAM,
	OP_HC_QWEN4_MIX,
	OP_HC_QWEN4_POST,
	OP_HC_QWEN4_HEAD,
	OP_QSA_ATTENTION,

	OP_KIND_COUNT
} op_kind;

#define OP_DF_FIRST OP_DF_MATMUL
#define OP_DF_LAST OP_DF_UPSAMPLE_SHORTCUT_ADD

enum {
	ACTIVATION_SILU = 0,
	ACTIVATION_GELU = 1,
	ACTIVATION_RELU,
	ACTIVATION_GELU_ERF,
};

typedef enum {
	WIDX_NONE = 0,
	WIDX_TOK_EMBD,
	WIDX_OUTPUT_NORM,
	WIDX_OUTPUT_W,
	WIDX_ATTN_NORM,
	WIDX_WQ,
	WIDX_WK,
	WIDX_WV,
	WIDX_WO,
	WIDX_FFN_NORM,
	WIDX_GATE,
	WIDX_UP,
	WIDX_DOWN,
	WIDX_GATE_UP,
	WIDX_POST_ATTN_NORM,
	WIDX_POST_FFN_NORM,
	WIDX_ATTN_Q_NORM,
	WIDX_ATTN_K_NORM,
	WIDX_PLE_POST_NORM,
	WIDX_PLE_INP_GATE,
	WIDX_PLE_PROJ,
	WIDX_LAYER_OUT_SCALE,
	WIDX_ROPE_FREQS,
	WIDX_PER_LAYER_TOK_EMBD,
	WIDX_PER_LAYER_MODEL_PROJ,
	WIDX_PER_LAYER_PROJ_NORM,
	WIDX_FFN_GATE_INP,
	WIDX_EXP_PROBS_BIAS,
	WIDX_FFN_GATE_INP_S,
	WIDX_FFN_PRE_NORM_2,
	WIDX_FFN_POST_NORM_1,
	WIDX_FFN_POST_NORM_2,
	WIDX_SHEXP_GATE,
	WIDX_SHEXP_UP,
	WIDX_SHEXP_DOWN,
	WIDX_MLA_Q_A,
	WIDX_MLA_Q_B,
	WIDX_MLA_Q_A_NORM,
	WIDX_MLA_KV_A,
	WIDX_MLA_K_B,
	WIDX_MLA_V_B,
	WIDX_MLA_KV_A_NORM,
	WIDX_ATTN_QKV,
	WIDX_ATTN_GATE,
	WIDX_SSM_CONV1D,
	WIDX_SSM_DT,
	WIDX_SSM_A,
	WIDX_SSM_BETA,
	WIDX_SSM_ALPHA,
	WIDX_SSM_NORM,
	WIDX_SSM_OUT,
	WIDX_SSM_F_A,
	WIDX_SSM_F_B,
	WIDX_SSM_G_A,
	WIDX_SSM_G_B,
	WIDX_HC_ATTN_FN,
	WIDX_HC_FFN_FN,
	WIDX_ATTN_NORM_B,
	WIDX_ATTN_QKV_B,
	WIDX_WO_B,
	WIDX_FFN_NORM_B,
	WIDX_UP_B,
	WIDX_DOWN_B,
	WIDX_TYPE_EMBD,
	WIDX_CLS_NORM,
	WIDX_CLS_NORM_B,
	WIDX_CLS,
	WIDX_CLS_B,
	WIDX_CLS_OUT,
	WIDX_CLS_OUT_B,
	WIDX_COUNT
} weight_idx;

typedef struct {
	int n_q, n_heads, head_dim, n0, n1, causal;
} df_attention_dims;

typedef struct {
	int height, width, in_channels, out_channels, repeats, frames_up, factor;
} df_upsample_dims;

typedef union {
	struct {
		int n, k, rows;
	} df_matmul;
	struct {
		int height, width, shift;
	} df_conv;
	struct {
		int	  dim, rows;
		float eps;
	} df_norm;
	struct {
		int	  heads, head_dim, rows;
		float eps;
	} df_head_norm;
	struct {
		int dim, rows;
	} df_add;
	struct {
		int n, activation;
	} df_activate;
	struct {
		int inter, activation, rows;
	} df_ffn;
	struct {
		int rows, heads, head_dim;
	} df_rope;
	df_attention_dims df_attention;
	df_upsample_dims  df_upsample;
	struct {
		int		n;
		uint8_t bias_idx;
		float	eps;
	} layernorm;
	struct {
		int centered;
	} shortconv;
	struct {
		float eps;
		int	  n_heads;
		float out_scale;
	} rmsnorm;
	struct {
		int	  n;
		int	  k;
		float softcap;
	} matmul;
	struct {
		int n;
		int k;
		int n_out[3];
		int v_from_k;
		int act_fuse;
	} matmul_multi;
	struct {
		int n;
		int k;
		int activation;
		int fused_gate_up;
	} matmul_ffn_down;
	struct {
		int n_heads;
		int n_kv_heads;
		int head_dim;
		int rope_neox;
	} rope;
	struct {
		int n_heads;
		int head_dim;
		int use_freq_factors;
		int rope_neox;
		int is_q;
	} rope_ext;
	struct {
		float eps;
		int	  rope_neox;
		int	  q_only;
	} qk_norm_rope;
	struct {
		int	  n_heads;
		int	  n_kv_heads;
		int	  head_dim;
		int	  n_ctx;
		float scale;
		int	  sliding_window;
		int	  n_kv_heads_active;
		int	  kv_layer;
	} attention;
	struct {
		int n;
		int activation;
		int n_types;
	} ffn_act;
	struct {
		float scale;
	} scale;
	struct {
		float cap;
	} softcap;
} op_params;

typedef struct {
	int		head_dim;
	int		n_kv_heads;
	int		q_row_stride;
	int		kv_row_stride;
	uint8_t is_global;
} op_layer_geom;

typedef struct {
	op_kind		  kind;
	float		  norm_eps;
	stage		  stage;
	op_layer_geom geom;
	op_params	  u;
	uint8_t		  out;
	uint8_t		  out1;
	uint8_t		  out2;
	uint8_t		  w_idx;
	uint8_t		  w_idx2;
	uint8_t		  inner_kind;
	uint8_t		  coalesce_run_len;
	uint8_t		  fuse_next;
	uint8_t		  in[4];
} recipe_op;

typedef struct {
	recipe_op  *ops;
	int			cap;
	int			count;
	const char *arch_name;
} op_emitter;

typedef struct {
	recipe_op *ops;
	int		   n_ops;
} layer_recipe;

enum { BATCH_OPS_UNKNOWN, BATCH_OPS_YES, BATCH_OPS_NO };

typedef struct model_recipe {
	layer_recipe layer;
	recipe_op	*pre_ops;
	recipe_op	*post_ops;
	int			 n_pre_ops;
	int			 n_post_ops;
	int			 post_weight_layer;
	uint8_t		 embd_slot;
	uint8_t		 logits_slot;

	recipe_op *per_layer_ops;

	struct cg_set	 *graphs;
	struct exec_plan *exec;
	struct mem_plan	 *mem;
	struct part_plan *part;

	int has_sliding_layers;
	int batch_ops_state;
	int ple_build_dev_ok;
	int ple_build_dev_ok_batch;
} model_recipe;

struct recipe_op_gate;

typedef struct {
	int							 n_rows;
	int							 pos_start;
	const int					*pos;
	struct kvcache				*cache;
	struct kvcache			   **caches;
	const uint8_t				*needs_logits;
	const int					*seg_rows;
	const int					*seg_pos;
	int							 n_segs;
	int							 token_type;
	int							 last_only;
	const float					*x_in;
	const struct recipe_op_gate *op_gate;
} row_desc;

typedef struct {
	const recipe_op		   *op;
	struct model		   *m;
	row_desc				rows;
	struct compute_scratch *s;
	batch_scratch		   *bs;
	int						li, flash_attn;
	backend				   *layer_be;
	weight_ref			  **wtab_row;
	float				   *logits_out;
	uint32_t				caps;
} exec_ctx;

typedef struct recipe_op_gate {
	status_code (*after)(void *ud, const exec_ctx *ctx, int op_index, size_t out_elems);
	void *ud;
} recipe_op_gate;

typedef model_recipe *(*recipe_builder_fn)(const struct model *m);

typedef status_code (*prefill_chunk_cb)(void *ud, int offset, int size);

typedef struct recipe_layer_gate {
	status_code (*before)(void *ud, int layer);
	status_code (*after)(void *ud, int layer);
	void *ud;
} recipe_layer_gate;

typedef enum {
	CG_STATE_KV		   = 1 << 0,
	CG_STATE_MLA	   = 1 << 1,
	CG_STATE_RECURRENT = 1 << 2,
	CG_STATE_PLE	   = 1 << 3,
	CG_STATE_LOGITS	   = 1 << 4,
} cg_state;

static inline op_emitter op_emitter_make(recipe_op *ops, int cap, const char *arch_name) {
	op_emitter e = {ops, cap, 0, arch_name};
	return e;
}

void		  recipe_register(const char *arch_gguf_name, recipe_builder_fn builder);
model_recipe *recipe_build(const struct model *m);
void		  recipe_free(model_recipe *r);

status_code compute_forward_recipe(struct model *m, struct kvcache *cache,
								   struct compute_scratch *s, int token, int pos, int flash_attn,
								   float *logits_out);

status_code compute_forward_segments_recipe(struct model *m, struct kvcache **caches,
											struct compute_scratch *s, const int32_t *tokens,
											const int *seg_rows, const int *seg_pos, int n_segs,
											int flash_attn, float *logits_out);

status_code compute_forward_batch_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int pos_start, int flash_attn,
										 float *logits_out);

status_code compute_forward_batch_ex_recipe(struct model *m, struct kvcache *cache,
											struct compute_scratch *s, const int32_t *tokens,
											int n_tokens, int pos_start, int flash_attn,
											const float *x_in, bool all_logits, float *logits_out,
											float *hidden_out);
status_code compute_hidden_states_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int flash_attn, float *hidden_out);

int recipe_is_decode_batchable(const struct model *m);

int recipe_prefill_pipelinable(const struct model *m);

status_code compute_prefill_pipelined_recipe(struct model *m, struct kvcache *cache,
											 struct compute_scratch *s, const int32_t *tokens,
											 int n_tokens, int pos_start, int chunk, int flash_attn,
											 float *logits_out, prefill_chunk_cb done, void *ud);

status_code compute_logits_publish(struct model *m, struct compute_scratch *s, const float *logits);

status_code compute_prefill_range_recipe(struct model *m, struct kvcache *cache,
										 struct compute_scratch *s, const int32_t *tokens,
										 int n_tokens, int pos_start, int flash_attn,
										 const recipe_layer_gate *gate, float *logits_out);

status_code compute_prefill_range_traced_recipe(struct model *m, struct kvcache *cache,
												struct compute_scratch *s, const int32_t *tokens,
												int n_tokens, int pos_start, int flash_attn,
												const recipe_layer_gate *gate,
												const recipe_op_gate *op_gate, float *logits_out);

status_code compute_forward_traced_recipe(struct model *m, struct kvcache *cache,
										  struct compute_scratch *s, int token, int pos,
										  int flash_attn, const recipe_op_gate *gate,
										  float *logits_out);

status_code compute_forward_batch_traced_recipe(struct model *m, struct kvcache *cache,
												struct compute_scratch *s, const int32_t *tokens,
												int n_tokens, int pos_start, int flash_attn,
												const recipe_op_gate *gate, float *logits_out);

status_code compute_forward_decode_batch_recipe(struct model *m, struct kvcache **caches,
												struct compute_scratch *s, const int32_t *tokens,
												const int *positions, const uint8_t *needs_logits,
												int n_seqs, int flash_attn, float *logits_out);

void	batch_scratch_free(struct batch_scratch *bs);
size_t	batch_scratch_bytes(const struct batch_scratch *bs);
void	compute_scratch_reserve_rows(struct model *m, struct compute_scratch *s, int n_rows);
buffer *compute_logits_device(struct compute_scratch *s);

status_code compute_forward_sequence_recipe(struct model *m, struct compute_scratch *s,
											const int32_t *tokens, int n_tokens,
											const uint8_t *outputs, int token_type, int flash_attn,
											float *scores);

recipe_op mk_layernorm(uint8_t in, uint8_t out, uint8_t weight, uint8_t bias, int n, float eps);
recipe_op mk_add_bias(uint8_t io, uint8_t weight, int n);
recipe_op mk_add_type_embd(uint8_t io, uint8_t weight, int n, int n_types);
recipe_op mk_split_qkv(uint8_t in, int dim);
recipe_op mk_activate(uint8_t io, int n, int activation);
recipe_op mk_logits_readback(void);
void	  recipe_emit_lfm_layer(op_emitter *e, const model *m, int li);
void	  recipe_emit_lfm_conv(op_emitter *e, const model *m);
void	  recipe_emit_lfm_attention(op_emitter *e, const model *m, int li);

recipe_op mk_rmsnorm(uint8_t in, uint8_t out, uint8_t widx, float eps, stage stage);
recipe_op mk_rmsnorm_add(uint8_t in, uint8_t residual, uint8_t out, uint8_t widx, float eps,
						 stage stage);
recipe_op mk_matmul(uint8_t in, uint8_t out, uint8_t widx, int n, int k, stage stage);
recipe_op mk_matmul_gate(uint8_t in, uint8_t gate, uint8_t out, uint8_t widx, int n, int k);
recipe_op mk_copy_k_to_v(uint8_t k_slot, uint8_t v_slot);
void recipe_build_layers(model_recipe *r, const struct model *m, int cap, const char *arch_name,
						 void (*append_layer)(op_emitter *, const struct model *, int));
recipe_op mk_matmul_multi2(uint8_t in, uint8_t out0, uint8_t out1, uint8_t widx, int n0, int n1,
						   int k);
recipe_op mk_matmul_multi3(uint8_t in, uint8_t out0, uint8_t out1, uint8_t out2, uint8_t widx,
						   int n0, int n1, int n2, int k);
recipe_op mk_matmul_residual(uint8_t in, uint8_t residual, uint8_t out, uint8_t widx, int n, int k);
recipe_op mk_matmul_ffn_down(uint8_t gate_in, uint8_t up_in, uint8_t out, uint8_t widx, int n,
							 int k, int activation);
recipe_op mk_ffn_activate(uint8_t gate_in, uint8_t up_in, uint8_t out, int n, int activation);
recipe_op mk_ffn_activate_fused(uint8_t in, uint8_t out, int n, int activation);
recipe_op mk_rmsnorm_per_head(uint8_t io, uint8_t widx, float eps, int n_heads);
recipe_op mk_rmsnorm_noweight(uint8_t in);
recipe_op mk_split_qgate(uint8_t proj, uint8_t q, uint8_t gate);
recipe_op mk_attn_output_gate(uint8_t io, uint8_t gate);
recipe_op mk_gated_delta_net(uint8_t proj_in, uint8_t gate_in, uint8_t alpha_in, uint8_t beta_in,
							 uint8_t out);
recipe_op mk_hc_pre(uint8_t stream, uint8_t x, uint8_t coef, uint8_t widx);
recipe_op mk_hc_post(uint8_t sub, uint8_t coef, uint8_t hc);
recipe_op mk_qwen4_hc_mix(uint8_t stream, uint8_t x, uint8_t coef, uint8_t widx);
recipe_op mk_qwen4_hc_post(uint8_t sub, uint8_t coef, uint8_t hc);
recipe_op mk_qwen4_hc_head(uint8_t stream, uint8_t x);
recipe_op mk_ple_ngram(uint8_t stream);
recipe_op mk_qsa_attention(uint8_t q, uint8_t k, uint8_t v, uint8_t x, uint8_t out, int n_heads,
						   int n_kv_heads, int head_dim, float scale);
recipe_op mk_backend_op(op_kind kind, uint8_t in, uint8_t out, uint8_t widx, stage stage);
recipe_op mk_shortconv(uint8_t in, uint8_t out);
recipe_op mk_mla_qkv_proj_fused(uint8_t in, uint8_t out, int n, int k);
recipe_op mk_attention_mla(uint8_t q_in, uint8_t out, int n_heads, int head_dim, int n_ctx,
						   float scale);
recipe_op mk_scale(uint8_t io, uint8_t widx, float scale);
recipe_op mk_ple_proj_inject(uint8_t in, uint8_t residual, uint8_t widx);
recipe_op mk_add(uint8_t in0, uint8_t in1, stage stage);
recipe_op mk_swap(uint8_t in0, uint8_t in1, stage stage);
recipe_op mk_kvput(uint8_t k_in, uint8_t v_in);
recipe_op mk_attention(uint8_t q_in, uint8_t out, int n_heads, int n_kv_heads, int head_dim,
					   int n_ctx, float scale, int sliding_window);
recipe_op mk_attention_default_scale(uint8_t q_in, uint8_t out, int n_heads, int n_kv_heads,
									 int head_dim, int n_ctx, int sliding_window);
recipe_op mk_rope(uint8_t in, int n_heads, int head_dim, int rope_neox);
recipe_op mk_rope_qk_fused(uint8_t q, uint8_t k, int n_heads, int n_kv_heads, int head_dim,
						   int rope_neox);
recipe_op mk_rope_ext(uint8_t in, int is_q, int rope_neox);
recipe_op mk_qk_norm_rope(uint8_t q, uint8_t k, float eps, int rope_neox);
recipe_op mk_partial_rope_qk(uint8_t q, uint8_t k);
void	  recipe_emit_ffn_activation(op_emitter *e, int dim, int inter, int gate_up_fused,
									 int has_matmul_multi, int activation);
void	  recipe_emit_dense_ffn(op_emitter *e, const struct model *m, int li, uint8_t norm_widx);
void	  recipe_emit_qk_norm_attention(op_emitter *e, const struct model *m, int li);
void	  recipe_emit_moe_ffn(op_emitter *e, const struct model *m, uint8_t router_in_slot,
							  uint8_t experts_in_slot, uint8_t out_slot);

const recipe_op *recipe_layer_ops(const model_recipe *r, int li);
const char		*recipe_op_name(op_kind k);
uint8_t			 recipe_op_state_reads(op_kind k);
uint8_t			 recipe_op_state_writes(op_kind k);
weight_ref		*recipe_resolve_weight_ref(const struct model *m, int li, uint8_t w_idx);
void			 recipe_exec_profile_report(const model_recipe *r, const char *label, FILE *fp);
uint32_t		 recipe_op_batch_extra_mask(op_kind k);
int				 recipe_op_has_layer_geom(op_kind k);
const char		*recipe_op_missing_fn(const backend *a, op_kind kind);
int				 recipe_op_touch(const recipe_op *op, uint8_t *reads, int *n_reads, uint8_t *writes,
								 int *n_writes);
void			 recipe_refine_matmul_stages(recipe_op *ops, int n_ops);
stage			 recipe_matmul_substage(uint8_t w_idx);
int				 recipe_op_has_matmul_substage(op_kind k);

void recipe_build_post_ops(model_recipe *r, const struct model *m);
void recipe_build_pre_ops(model_recipe *r, const struct model *m);

int ple_device_path_possible(const struct model *m);
int ple_table_host_only(const struct model *m);
int ple_build_dev_path_ok(backend *a, const struct model *m, int batched);

#endif
