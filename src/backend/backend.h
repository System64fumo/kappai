#ifndef BACKEND_H
#define BACKEND_H

#include "common.h"
#include "loader/gguf.h"
#include "threadpool.h"

#define BACKEND_MAX 8

#define BACKEND_DEVICE_NAME_MAX 64

typedef struct backend		  backend;
typedef struct cpu_cache_info cpu_cache_info;
struct mem_alloc;

#define BACKEND_MEM_HOST_PTR (1u << 0)
#define BACKEND_MEM_DMA_BUF (1u << 1)
#define BACKEND_MEM_OPAQUE (1u << 2)
#define BACKEND_MEM_NATIVE (1u << 3)

typedef struct {
	uint32_t access;
	uint32_t alloc;
	uint32_t stage;
	int		 host_map;
} backend_mem_caps;

typedef status_code (*backend_ctor_fn)(backend *out);

typedef enum {
	BCAP_NONE				  = 0,
	BCAP_IS_HOST			  = 1 << 0,
	BCAP_MULTI_MATMUL		  = 1 << 1,
	BCAP_MATMUL_RESIDUAL	  = 1 << 2,
	BCAP_ROPE_QK_FUSED		  = 1 << 3,
	BCAP_RMSNORM_ADD		  = 1 << 4,
	BCAP_MATMUL_FFN_DOWN	  = 1 << 5,
	BCAP_MATMUL_QONLY		  = 1 << 6,
	BCAP_HOST_VISIBLE_BUFFERS = 1 << 7,
	BCAP_KV_QUANT_Q8_0		  = 1 << 8,
	BCAP_MOE_EXPERT_RESIDENT  = 1 << 9,
	BCAP_KV_POS_CAP			  = 1 << 10,
	BCAP_UNIFIED_MEMORY		  = 1 << 11,
	BCAP_IN_ORDER_QUEUE		  = 1 << 12,
	BCAP_KV_SHIFT			  = 1 << 13,
	BCAP_QK_NORM_ROPE		  = 1 << 14,
	BCAP_REMOTE				  = 1 << 15,
	BCAP_MEM_BANDWIDTH		  = 1 << 16,
	BCAP_RMSNORM_MATMUL		  = 1 << 17,
	BCAP_MATMUL_GATE		  = 1 << 18,
} backend_cap;

#define BACKEND_TOKEN_REGS 2
#define DEVICE_SAMPLE_SMALL_K 64
#define DEVICE_SAMPLE_LARGE_K 1024
#define DEVICE_SAMPLE_HIST_CAP 1024
#define DEVICE_SAMPLE_SLOTS 64

typedef enum {
	DEVICE_SAMPLE_NONE = -1,
	DEVICE_SAMPLE_SMALL,
	DEVICE_SAMPLE_LARGE,
	DEVICE_SAMPLE_FULL,
} device_sample_path;

typedef struct {
	int	  path;
	int	  top_k;
	float inv_temp;
	float top_p;
	float min_p;
	float uniform_sample;
	float repeat_penalty;
	int	  repeat_last_n;
	int	  history_slot;
} device_sample_params;

#define TOKEN_FROM_REG(reg) (-1 - (reg))

#define TOKEN_IS_REG(token) ((token) < 0)

#define TOKEN_REG_INDEX(token) (-1 - (token))

typedef struct {
	void			 *handle;
	size_t			  size;
	const void		 *host_ptr;
	size_t			  offset;
	backend			 *owner;
	struct mem_alloc *mem;
} buffer;

typedef struct {
	const buffer *gate_w;
	const buffer *up_w;
	const buffer *down_w;
	uint32_t	  gate_type;
	uint32_t	  up_type;
	uint32_t	  down_type;
	int			  gate_up_fused;
	int			  use_gelu;
	float		  gate_scale;
	float		  up_scale;
	float		  down_scale;
	float		  weight;
} moe_resident_expert;

typedef enum {
	WCLASS_MATMUL,
	WCLASS_NORM,
	WCLASS_EMBEDDING,
	WCLASS_GATED_DELTA_NET,
	WCLASS_MISC,
} weight_class;

typedef struct {
	uint32_t	type;
	int			n_dims;
	uint64_t	dims[4];
	const void *host_data;
	const char *name;
	int			release_host_source;
	int			repack;
	status_code (*read_fn)(void *ctx, size_t off, void *dst, size_t len);
	void *read_ctx;
} tensor_desc;

typedef uint8_t kv_quant_type;

enum {
	KV_QUANT_F16 = 0,
	KV_QUANT_Q8_0,
};

#define KV_Q8_0_BLOCK 32

#define KV_Q8_0_BLOCK_BYTES 34

typedef struct {
	int			  n_layers, n_kv_layers, n_kv_heads, head_dim, n_ctx;
	kv_quant_type kv_quant;
	const int	 *layer_head_dim;
	const int	 *layer_n_kv_heads;
	const int	 *layer_pos_cap;
} kv_desc;

typedef struct {
	const buffer *k;
	const buffer *v;
	int			  layer;
	int			  pos_start;
	int			  row0;
	int			  rows;
} attn_batch_call;

typedef struct {
	int src_pos;
	int dst_pos;
	int n_rows;
} kv_shift_chunk;

typedef struct {
	char	 name[32];
	int		 priority;
	int		 available;
	int		 n_devices;
	uint64_t caps;
} backend_info;

typedef struct {
	int			  n_tokens, n_value_heads, n_key_heads;
	int			  conv_dim, conv_kernel, key_dim, state_size, value_head_dim, value_dim;
	int			  reset;
	int			  sigmoid_gate;
	float		  eps;
	const buffer *mixed, *z, *alpha, *beta;
	const buffer *conv_w, *dt, *a_vec, *norm_w;
	buffer		 *conv_state, *state;
	buffer		 *out;
	float		 *ws;
} gdn_desc;

typedef struct {
	float		*out, *state;
	const float *mixed, *conv_w;
	int			 dim, kernel, in_stride, out_stride, n_rows;
	bool		 centered;
} shortconv_desc;

typedef struct {
	int			  n_rows, dim, kernel, in_stride, out_stride, reset;
	const buffer *mixed, *conv_w;
	buffer		 *state, *out;
} shortconv_dev_desc;

typedef struct {
	const buffer *buf;
	uint32_t	  type;
} backend_weight;

typedef struct {
	int			  dim, n_hc;
	const buffer *x;
	buffer		 *hc;
} hc_init_desc;

typedef struct {
	int			  dim, n_hc;
	const buffer *hc;
	buffer		 *x;
} hc_final_desc;

typedef struct {
	int			   dim, n_hc, sinkhorn_iters;
	float		   norm_eps, eps;
	const buffer  *stream;
	backend_weight fn;
	const buffer  *base, *scale;
	buffer		  *x, *coef;
	float		  *ws;
} hc_pre_desc;

typedef struct {
	int			  dim, n_hc;
	const buffer *sub, *coef;
	buffer		 *hc;
} hc_post_desc;

typedef struct {
	int			   dim, n_heads, head_dim, conv_kernel, reset;
	float		   gate_lower_bound, norm_eps;
	const buffer  *x;
	backend_weight wq, wk, wv, wo, f_a, f_b, g_a, g_b, beta;
	const buffer  *conv_q, *conv_k, *conv_v, *dt_bias, *ssm_a, *out_norm;
	buffer		  *conv_state, *state;
	buffer		  *out;
	float		  *ws;
} kda_desc;

typedef struct {
	int			   dim, n_heads, kv_lora, qk_head, v_head, q_lora, pos, n_threads;
	float		   norm_eps;
	const buffer  *x;
	backend_weight q_a, q_b, kv_a, wo;
	const buffer  *q_a_norm, *kv_a_norm, *k_b, *v_b;
	uint32_t	   k_b_type, v_b_type;
	buffer		  *latent_cache;
	buffer		  *out;
	float		  *ws;
} mla_absorbed_desc;

typedef struct {
	const buffer *q, *k0, *v0, *k1, *v1;
	buffer		 *out;
	int			  n_q, n_heads, head_dim, n0, n1;
	int			  causal;
} dense_attention_desc;

typedef struct {
	const buffer *in;
	buffer		 *col;
	int			  first_pixel, n_pixels, width, in_height, in_width, channels, shift;
} im2col_desc;

typedef struct {
	const buffer *in;
	buffer		 *out;
	int			  height, width, in_channels, out_channels, repeats, frames_up, factor;
} upsample_shortcut_desc;

#define backend_host() backend_host_at(__FILE__, __LINE__, __func__)

typedef enum {
	HFB_OP_NOT_NATIVE	  = 0,
	HFB_WEIGHT_TYPE		  = 2,
	HFB_BUF_HOST_RESIDENT = 3,
	HFB_CAPABILITY		  = 4,
	HFB_ERROR			  = 5,
} host_fallback_reason;

#define BACKEND_REGISTER(name_str, ctor_fn)                                                        \
	static void __attribute__((constructor)) backend_autoreg_##ctor_fn(void) {                     \
		backend_register(name_str, ctor_fn);                                                       \
	}

typedef void (*host_matmul_generic_fn)(const void *w, uint32_t w_type, const float *x, float *y,
									   int n, int k);

typedef struct {
	const void	*w;
	uint32_t	 w_type;
	const float *x;
	float		*y;
	int			 n;
} backend_matmul_task;

#define EXCHANGE_MAX_MEMBERS 32

typedef enum { EXCHANGE_SELF, EXCHANGE_PEER, EXCHANGE_INLINE } exchange_kind;

typedef struct {
	uint32_t	  index;
	exchange_kind kind;
	size_t		  first, len;
	backend		 *peer;
	bool		  receives;
	const void	 *rows_data;
} exchange_member;

typedef struct {
	uint64_t			   group;
	uint32_t			   self;
	int					   rows, n_members;
	size_t				   stride, own_len;
	const buffer		  *own;
	buffer				  *out;
	const exchange_member *members;
} exchange_desc;

typedef struct {
	uint32_t index, input_q8;
	int		 first, columns, out_first, outputs;
	backend *peer;
} ffn_member;

typedef struct {
	uint64_t		  group;
	uint32_t		  self, act_q8, types[3];
	int				  li, dim, inter, n_members;
	const buffer	 *weights[3];
	const ffn_member *members;
} ffn_publication;

struct backend {
	const char		*name;
	int				 priority;
	int				 device_index;
	uint64_t		 caps;
	backend_mem_caps mem;
	status_code (*probe)(void);
	int (*device_count)(void);
	status_code (*device_identity)(int device_index, char *out, size_t cap);
	status_code (*device_name)(int device_index, char *out, size_t cap);
	int (*device_uma)(int device_index);
	status_code (*init)(backend *self, int device_index);
	void (*free)(backend *self);
	status_code (*buffer_alloc_weight)(backend *self, const tensor_desc *desc, buffer *out);
	status_code (*buffer_alloc_scratch)(backend *self, size_t size, buffer *out);
	void (*buffer_free)(backend *self, buffer *buf);
	status_code (*kv_alloc)(backend *self, const kv_desc *desc, buffer *k_out, buffer *v_out);
	void (*kv_free)(backend *self, buffer *k, buffer *v);
	status_code (*kv_put)(backend *self, buffer *k, buffer *v, int layer, int pos,
						  const buffer *k_in, const buffer *v_in, int n_kv_heads, int head_dim,
						  int n_ctx, int n_kv_heads_active);
	status_code (*kv_put_batch)(backend *self, buffer *k, buffer *v, int layer, int pos_start,
								const buffer *k_in, const buffer *v_in, int in_row_stride,
								int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active,
								int m);
	status_code (*kv_export)(backend *self, const buffer *k, const buffer *v, int layer,
							 int pos_start, int n_rows, int n_kv_heads, int head_dim, int n_ctx,
							 int n_kv_heads_active, void *k_dst, void *v_dst);
	status_code (*kv_import)(backend *self, buffer *k, buffer *v, int layer, int pos_start,
							 int n_rows, int n_kv_heads, int head_dim, int n_ctx,
							 int n_kv_heads_active, const void *k_src, const void *v_src);
	status_code (*embd_lookup)(backend *self, const buffer *tok_embd, uint32_t tok_embd_type,
							   int token, int dim, buffer *x_out);
	status_code (*rmsnorm)(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
						   float eps);
	status_code (*matmul)(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
						  buffer *y, int n, int k);
	int (*matmul_type_native)(backend *self, uint32_t w_type);
	int (*embd_type_native)(backend *self, uint32_t type);
	status_code (*matmul_residual)(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
								   const buffer *residual, buffer *y, int n, int k);
	status_code (*matmul_independent)(backend *self, const backend_matmul_task *tasks, int n_tasks,
									  int k);
	status_code (*matmul_multi)(backend *self, const buffer **w, const uint32_t *w_types,
								const buffer *x, buffer **y, const int *n_list, int k,
								int n_matmuls);

	status_code (*matmul_qonly)(backend *self, const buffer *w, uint32_t w_type, const buffer *x_q8,
								uint32_t q8_type, buffer *y, int n, int k, int m);
	status_code (*matmul_multi_qonly)(backend *self, const buffer **w, const uint32_t *w_types,
									  const buffer *x_q8, uint32_t q8_type, buffer **y,
									  const int *n_list, int k, int n_matmuls, int m);
	status_code (*exchange)(backend *self, const exchange_desc *desc);
	status_code (*ffn_activate_quantize)(backend *self, const buffer *gate, const buffer *up,
										 buffer *act, buffer *packed, int n, int activation,
										 uint32_t q8_type, int m);
	status_code (*ffn_publish)(backend *self, const ffn_publication *publication);
	status_code (*ffn_run)(backend *self, uint64_t group, int li, int rows, int activation,
						   const buffer *x, const buffer *y);
	status_code (*quantize_rows)(backend *self, const buffer *x, int k, int rows, uint32_t q8_type,
								 buffer *out);
	status_code (*prequantize_x)(backend *self, const buffer *x, int k, uint32_t q8_type,
								 buffer *x_q8_out);
	status_code (*rope)(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
						const float *rope_cos_base, const float *rope_sin_base);
	status_code (*rope_qk)(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
						   int head_dim, int pos, const float *rope_cos_base,
						   const float *rope_sin_base);
	status_code (*rope_ext)(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
							const float *rope_cos_base, const float *rope_sin_base,
							const float *freq_factors);
	status_code (*rope_ext_batch)(backend *self, buffer *vec, int n_heads, int head_dim,
								  int pos_start, const float *rope_cos_base,
								  const float *rope_sin_base, const float *freq_factors, int m);
	status_code (*attention)(backend *self, const buffer *q, const buffer *k_cache,
							 const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							 int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							 int n_kv_heads_active);
	status_code (*attention_swa)(backend *self, const buffer *q, const buffer *k_cache,
								 const buffer *v_cache, buffer *out, int layer, int pos,
								 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
								 int flash_attn, float scale, int sliding_window,
								 int n_kv_heads_active);
	status_code (*add_inplace)(backend *self, buffer *x, const buffer *y, int n);
	status_code (*scale_inplace)(backend *self, buffer *x, float scale, int n);
	status_code (*softcap)(backend *self, buffer *x, float cap, int n);
	status_code (*split_qgate)(backend *self, const buffer *mixed, buffer *q, buffer *gate,
							   int n_heads, int head_dim, int n_rows);
	status_code (*attn_output_gate)(backend *self, buffer *out, const buffer *gate, int n,
									int n_rows);
	status_code (*partial_rope_qk)(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
								   int head_dim, int rope_dim, int pos_start,
								   const float *rope_cos_base, const float *rope_sin_base,
								   int n_rows);
	status_code (*copy_buffer)(backend *self, const buffer *src, buffer *dst, int n);
	status_code (*ple_combine)(backend *self, buffer *ple, const buffer *proj, int n,
							   float combine_scale);
	status_code (*ffn_activate)(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n);
	status_code (*ffn_activate_ex)(backend *self, const buffer *gate, const buffer *up, buffer *out,
								   int n, int activation);
	status_code (*rmsnorm_per_head)(backend *self, const buffer *x, const buffer *w, buffer *y,
									int n_heads, int head_dim, float eps);
	status_code (*rmsnorm_noweight)(backend *self, const buffer *x, buffer *y, int n, float eps);
	status_code (*rmsnorm_noweight_per_head)(backend *self, const buffer *x, buffer *y, int n_heads,
											 int head_dim, float eps);
	status_code (*rmsnorm_add)(backend *self, const buffer *x, const buffer *w,
							   const buffer *residual, buffer *y, int n, float eps,
							   float out_scale);
	status_code (*rmsnorm_add_batch)(backend *self, const buffer *x, const buffer *w,
									 const buffer *residual, buffer *y, int n, float eps,
									 float out_scale, int m);
	status_code (*rmsnorm_preadd_batch)(backend *self, const buffer *x, const buffer *residual,
										const buffer *w, buffer *y, int n, float eps, int m);
	status_code (*rmsnorm_add_norm_batch)(backend *self, const buffer *x, const buffer *w_add,
										  const buffer *residual, buffer *y_add,
										  const buffer *w_norm, buffer *y_norm, int n, float eps,
										  float out_scale, int m);
	status_code (*rmsnorm_per_head_batch)(backend *self, const buffer *x, const buffer *w,
										  buffer *y, int n_heads, int head_dim, float eps, int m);
	status_code (*rmsnorm_noweight_batch)(backend *self, const buffer *x, buffer *y, int n,
										  float eps, int m);
	status_code (*rmsnorm_noweight_per_head_batch)(backend *self, const buffer *x, buffer *y,
												   int n_heads, int head_dim, float eps, int m);
	status_code (*matmul_ffn_down)(backend *self, const buffer *w, uint32_t w_type,
								   const buffer *gate, const buffer *up, buffer *y, int n, int k,
								   int activation);
	status_code (*matmul_ffn_down_batch)(backend *self, const buffer *w, uint32_t w_type,
										 const buffer *gate, const buffer *up, buffer *y, int n,
										 int k, int activation, int m);
	status_code (*matmul_ffn_down_fused_batch)(backend *self, const buffer *w, uint32_t w_type,
											   const buffer *gate_up, buffer *y, int n, int k,
											   int activation, int m);
	status_code (*buffer_read_f32)(backend *self, const buffer *buf, float *host_dst, int n);
	status_code (*buffer_read_f32_x2)(backend *self, const buffer *a, float *dst_a, int n_a,
									  const buffer *b, float *dst_b, int n_b);
	status_code (*buffer_read_f32_post)(backend *self, const buffer *a, int n_a, const buffer *b,
										int n_b);
	status_code (*buffer_read_f32_wait)(backend *self, float *dst_a, float *dst_b);
	status_code (*buffer_write_f32)(backend *self, buffer *buf, const float *host_src, int n);
	status_code (*argmax)(backend *self, const buffer *logits, int n, int32_t *out_idx);
	status_code (*argmax_to_reg)(backend *self, const buffer *logits, int n, int reg);
	status_code (*read_token_reg)(backend *self, int reg, int32_t *out_token);
	status_code (*sample)(backend *self, const buffer *logits, int n,
						  const device_sample_params *params, int32_t *out_idx);
	status_code (*sample_to_reg)(backend *self, const buffer *logits, int n,
								 const device_sample_params *params, int reg);
	status_code (*sample_history_set)(backend *self, int slot, const int32_t *tokens, int n);
	status_code (*repack_plan)(backend *self, uint32_t type, uint64_t d0, uint64_t d1,
							   uint32_t *re_type_out);
	status_code (*repack_weight)(backend *self, uint32_t type, const void *src, void *dst,
								 int n_rows, int k);
	status_code (*dequant_row)(backend *self, uint32_t type, const void *src, int n_elems,
							   float *dst);
	int (*dequant_type_native)(backend *self, uint32_t type, int k);
	status_code (*dequant_weight)(backend *self, uint32_t type, const void *src, int n_rows, int k,
								  buffer *out);
	status_code (*mem_bandwidth_probe)(backend *self, double *bytes_per_sec);
	void (*synchronize)(backend *self);
	void (*set_gpu_profile)(backend *self, int enable);
	void (*submit)(backend *self);
	bool (*is_idle)(backend *self);
	void (*begin_batch)(backend *self);
	void (*end_batch)(backend *self);
	status_code (*rmsnorm_batch)(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
								 float eps, int m);
	status_code (*matmul_batch)(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
								buffer *y, int n, int k, int m);
	status_code (*rmsnorm_matmul_batch)(backend *self, const buffer *x, const buffer *norm_w,
										buffer *tmp, const buffer **w, const uint32_t *w_types,
										buffer **y, const int *n_list, int n_matmuls, int n, int k,
										float eps, int m);
	status_code (*matmul_gate_batch)(backend *self, const buffer *w, uint32_t w_type,
									 const buffer *x, const buffer *gate, buffer *y, int n, int k,
									 int m);
	status_code (*add_batch)(backend *self, buffer *x, const buffer *y, int n, int m);
	status_code (*ffn_activate_batch)(backend *self, const buffer *gate, const buffer *up,
									  buffer *out, int n, int activation, int m);
	status_code (*ffn_activate_fused_batch)(backend *self, const buffer *fused, buffer *out, int n,
											int activation, int m);
	status_code (*rope_batch)(backend *self, buffer *vec, int n_heads, int head_dim, int pos_start,
							  const float *rope_cos_base, const float *rope_sin_base, int m);
	status_code (*qk_norm_rope)(backend *self, buffer *q, buffer *k, const buffer *q_w,
								const buffer *k_w, int n_heads, int n_kv_heads, int head_dim,
								float eps, int pos_start, const float *rope_cos_base,
								const float *rope_sin_base, const float *freq_factors, int m);
	status_code (*rope_qk_batch)(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
								 int head_dim, int pos_start, const float *rope_cos_base,
								 const float *rope_sin_base, int m);
	status_code (*attention_full_batch)(struct backend *self, const buffer *q, const buffer *k,
										const buffer *v, buffer *out, int n_heads, int n_kv_heads,
										int head_dim, int n_rows, int flash_attn, float scale);
	status_code (*attention_selected_batch)(backend *self, const buffer *q, const buffer *k,
											const buffer *v, const int *key_pos, buffer *out,
											int n_heads, int n_kv_heads, int head_dim, int n_keys,
											int n_q, int flash_attn, float scale);
	status_code (*attention_batch)(backend *self, const buffer *q, const buffer *k_cache,
								   const buffer *v_cache, buffer *out, int layer, int pos_start,
								   int n_heads, int n_kv_heads, int head_dim, int n_ctx,
								   int flash_attn, float scale, int n_kv_heads_active, int m);
	status_code (*attention_batch_multi)(backend *self, const buffer *q, buffer *out,
										 const attn_batch_call *calls, int n_calls, int n_heads,
										 int n_kv_heads, int head_dim, int flash_attn, float scale,
										 int n_kv_heads_active, int window);
	status_code (*attention_swa_batch)(backend *self, const buffer *q, const buffer *k_cache,
									   const buffer *v_cache, buffer *out, int layer, int pos_start,
									   int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									   int flash_attn, float scale, int sliding_window,
									   int n_kv_heads_active, int m);
	status_code (*matmul_gate_act_batch)(backend *self, const buffer *w_gate, uint32_t gate_type,
										 const buffer *w_up, uint32_t up_type, const buffer *x,
										 buffer *act_out, buffer *up_out, int n, int k,
										 int activation, int m);
	status_code (*matmul_softcap_batch)(backend *self, const buffer *w, uint32_t w_type,
										const buffer *x, buffer *y, int n, int k, int m, float cap);
	status_code (*matmul_multi_batch)(backend *self, const buffer **w, const uint32_t *w_types,
									  const buffer *x, buffer **y, const int *n_list, int k,
									  int n_matmuls, int m);
	void *priv;
	int	  rope_neox;
	float rope_theta;
	status_code (*attention_mla)(backend *self, const buffer *q, const buffer *kv_cache,
								 const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
								 int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
								 int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
								 const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
								 float scale);
	status_code (*kv_alloc_mla)(backend *self, int n_layers, int n_ctx, int kv_lora, int qk_rope,
								buffer *kv_out);
	status_code (*kv_put_mla)(backend *self, buffer *kv_cache, int layer, int pos,
							  const buffer *kv_a_in, const buffer *kv_a_norm_w, int kv_lora,
							  int qk_rope, int n_ctx, float eps);
	status_code (*gated_delta_net)(backend *self, const gdn_desc *d);
	status_code (*shortconv)(backend *self, const shortconv_desc *d);
	status_code (*shortconv_dev)(backend *self, const shortconv_dev_desc *d);
	status_code (*hc_init)(backend *self, const hc_init_desc *d);
	status_code (*hc_pre)(backend *self, const hc_pre_desc *d);
	status_code (*hc_post)(backend *self, const hc_post_desc *d);
	status_code (*hc_final)(backend *self, const hc_final_desc *d);
	status_code (*kda)(backend *self, const kda_desc *d);
	status_code (*mla_absorbed)(backend *self, const mla_absorbed_desc *d);
	tpool *(*get_pool)(backend *self);
	status_code (*matmul_thread_local)(backend *self, const void *w, uint32_t w_type,
									   const float *x, float *y, int n, int k, int tid);
	status_code (*buffer_alloc_from_host)(backend *self, const void *host_data, size_t size,
										  buffer *out);
	status_code (*buffer_alloc_shared)(backend *self, size_t size, buffer *out, void **host);
	status_code (*buffer_view_shared)(backend *self, const struct mem_alloc *alloc, size_t off,
									  size_t size, buffer *out);
	status_code (*buffer_flush_shared)(backend *self, const buffer *buf);
	status_code (*moe_expert_ffn)(backend *self, const buffer *x, buffer *out,
								  const moe_resident_expert *e, int dim, int inter);
	status_code (*moe_experts_batch)(backend *self, const buffer *xb, buffer *out, int n_rows,
									 int dim, int inter, int use_gelu, int n_experts,
									 const moe_resident_expert *experts, const int *counts,
									 const int *rows_packed, const float *weights_packed);
	status_code (*moe_activate)(backend *self, const buffer *gate, const buffer *up, buffer *out,
								int n, float gate_scale, float up_scale, int use_gelu);
	status_code (*moe_router_topk)(backend *self, const buffer *logits, const buffer *bias,
								   buffer *out, int rows, int n_experts, int top_k, int use_softmax,
								   int norm_topk, float routed_scale, int n_group, int topk_group);
	size_t (*mem_available)(backend *self);
	size_t (*mem_total)(backend *self);
	cpu_cache_info (*cpu_info)(void);
	void (*release_thread)(backend *self);
	void (*bind_phase)(backend *self, unsigned phase);
	status_code (*kv_shift)(backend *self, buffer *k, buffer *v, int layer,
							const kv_shift_chunk *chunks, int n_chunks, const float *cos_tbl,
							const float *sin_tbl, int n_kv_heads, int head_dim, int n_ctx,
							int n_kv_heads_active);
	status_code (*layernorm_modulate)(backend *self, const buffer *x, const buffer *scale,
									  buffer *y, int rows, int dim, float eps);
	status_code (*gated_add)(backend *self, buffer *x, const buffer *y, const buffer *gate,
							 int rows, int dim);
	status_code (*add_bias)(backend *self, buffer *x, const buffer *bias, int rows, int dim);
	status_code (*activate)(backend *self, buffer *x, int n, int activation);
	status_code (*rope_table)(backend *self, buffer *x, const buffer *table, int rows, int heads,
							  int head_dim);
	status_code (*attention_dense)(backend *self, const dense_attention_desc *d);
	status_code (*im2col3x3)(backend *self, const im2col_desc *d);
	status_code (*upsample_shortcut_add)(backend *self, const upsample_shortcut_desc *d);
	_Atomic uint64_t busy_ns;
	_Atomic uint64_t busy_calls;
	_Atomic uint64_t sample_busy_ns;
	_Atomic uint64_t sample_time_ns;
	int				 sample_max_vocab;
	const char		*desc;
};

extern _Atomic int g_backend_busy_enabled;

void backend_busy_set_enabled(int enabled);

static inline int backend_busy_enabled(void) {
	return atomic_load_explicit(&g_backend_busy_enabled, memory_order_relaxed);
}

static inline void backend_busy_add(backend *b, uint64_t ns) {
	if (!b || !ns)
		return;
	atomic_fetch_add_explicit(&b->busy_ns, ns, memory_order_relaxed);
	atomic_fetch_add_explicit(&b->busy_calls, 1, memory_order_relaxed);
}

static inline int device_sample_plan(int top_k, float top_p, float min_p, int vocab, int *k_eff) {
	bool k_active = top_k > 0 && top_k < vocab;
	bool filtered = top_p < 1.0f || min_p > 0.0f;
	if (k_active) {
		*k_eff = top_k;
		if (top_k <= DEVICE_SAMPLE_SMALL_K)
			return DEVICE_SAMPLE_SMALL;
		return top_k <= DEVICE_SAMPLE_LARGE_K ? DEVICE_SAMPLE_LARGE : DEVICE_SAMPLE_NONE;
	}
	*k_eff = vocab < DEVICE_SAMPLE_LARGE_K ? vocab : DEVICE_SAMPLE_LARGE_K;
	return filtered ? DEVICE_SAMPLE_LARGE : DEVICE_SAMPLE_FULL;
}
static inline buffer buffer_slice(const buffer *parent, size_t byte_off, size_t byte_len) {
	buffer s   = *parent;
	s.host_ptr = parent->host_ptr ? (const char *)parent->host_ptr + byte_off : NULL;
	s.offset   = parent->offset + byte_off;
	s.size	   = byte_len;
	return s;
}

static inline buffer buffer_rows(const buffer *parent, int first, int count, size_t row_bytes) {
	return buffer_slice(parent, (size_t)first * row_bytes, (size_t)count * row_bytes);
}

static inline buffer buffer_host_view(backend *owner, void *ptr, size_t bytes) {
	buffer b   = {0};
	b.handle   = ptr;
	b.host_ptr = ptr;
	b.size	   = bytes;
	b.owner	   = owner;
	return b;
}

status_code tensor_desc_read(const tensor_desc *desc, size_t off, void *dst, size_t len);

static inline size_t kv_row_bytes(kv_quant_type quant, int head_dim) {
	if (quant == KV_QUANT_Q8_0)
		return ((size_t)head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK * KV_Q8_0_BLOCK_BYTES;
	return (size_t)head_dim * sizeof(uint16_t);
}

static inline float *buffer_f32(const buffer *b) {
	return (float *)(b->handle ? (char *)b->handle + b->offset : (char *)b->host_ptr);
}

static inline int hc_mix_dim(int n_hc) {
	return (2 + n_hc) * n_hc;
}

static inline size_t hc_pre_ws_floats(const hc_pre_desc *d) {
	return (size_t)d->n_hc * d->dim + hc_mix_dim(d->n_hc);
}

static inline size_t kda_ws_floats(const kda_desc *d) {
	size_t inner = (size_t)d->n_heads * d->head_dim;
	return 6 * inner + 2 * (size_t)d->head_dim + d->n_heads;
}

enum { MLA_ABS_HEAD_BLOCK = 8 };

static inline size_t mla_absorbed_ws_floats(const mla_absorbed_desc *d) {
	size_t stride = MLA_ABS_HEAD_BLOCK * ((size_t)d->pos + 1 + d->kv_lora);
	return (size_t)d->q_lora + (size_t)d->n_heads * d->qk_head + (size_t)d->n_heads * d->kv_lora +
		   d->kv_lora + (size_t)d->n_heads * d->v_head + (size_t)(d->n_threads + 1) * stride;
}

static inline int backend_can_device_sample(const backend *b, int vocab, int top_k, float top_p,
											float min_p) {
	int k_eff;
	return b && b->sample && b->sample_to_reg && b->sample_history_set &&
		   vocab <= b->sample_max_vocab &&
		   device_sample_plan(top_k, top_p, min_p, vocab, &k_eff) != DEVICE_SAMPLE_NONE;
}

static inline int backend_has_cap(const backend *b, uint64_t cap) {
	return b && (b->caps & cap) != 0;
}

static inline void backend_release_thread(backend *b) {
	if (b && b->release_thread)
		b->release_thread(b);
}

void backend_host_release_thread(void);

static inline tpool *backend_get_pool(backend *b) {
	if (b && b->get_pool)
		return b->get_pool(b);
	return NULL;
}

static inline int buffer_is_host_resident(const buffer *b) {
	if (!b->handle)
		return 1;
	return b->owner && backend_has_cap(b->owner, BCAP_IS_HOST);
}

static inline void ensure_sync(backend *a) {
	if (a && a->synchronize)
		a->synchronize(a);
}

void backend_register(const char *name, backend_ctor_fn ctor);

void backend_load(void);

int			backend_list(backend_info *out, int max);
status_code backend_create(const char *name, int device_index, backend **out);
status_code backend_create_best(backend **out);
status_code backend_create_host(backend **out);
void		backend_destroy(backend *b);
void		backend_destroyed(backend *b);

int			backend_enum_devices(char (*out)[BACKEND_DEVICE_NAME_MAX], int max);
bool		backend_device_is_host(const char *spec);
bool		backend_device_uma(const char *spec);
status_code backend_device_identity(const char *spec, char *out, size_t cap);
status_code backend_device_name(const char *spec, char *out, size_t cap);
status_code backend_identity(const backend *b, char *out, size_t cap);
void		backend_device_label(const char *spec, char *out, size_t cap);
int			backend_best_device(char *out, size_t out_cap);
int			backend_format_device(const char *name, int device_index, char *out, size_t out_cap);
size_t		backend_name_brief_len(const char *name);
int			backend_parse_device(const char *spec, char *name, size_t name_cap, int *device_index);

status_code buffer_ensure_scratch(backend *a, buffer *b, size_t bytes);
status_code buffer_alloc_f32(backend *a, size_t floats, buffer *out);
status_code buffer_upload_f32(backend *a, const float *host, size_t floats, buffer *out);
void		buffer_release(buffer *b);

void host_kernels_register(int priority, host_matmul_generic_fn mm);

void host_matmul_generic(const void *w, uint32_t w_type, const float *x, float *y, int n, int k);

backend *backend_host_at(const char *file, int line, const char *func);
void	 backend_host_use(backend *b);
void	 backend_bind_phase(unsigned phase);
void	 backend_host_request(void);

void backend_report_host_fallback(const backend *device, const char *op,
								  host_fallback_reason reason, const char *detail_fmt, ...)
	__attribute__((format(printf, 4, 5)));

void backend_fallback_report(void);

void backend_set_fallback_warn(int enable);

backend *backend_weight_home(backend *b, weight_class wc);

size_t		   backend_mem_available(const backend *b);
size_t		   backend_mem_total(const backend *b);
cpu_cache_info backend_host_cpu_info(void);

#endif
