#ifndef RPC_OPS_H
#define RPC_OPS_H

#define RPC_FIELD_OPS_DETAIL(X)                                                                    \
	X(kv_put,                                                                                      \
	  (buffer * k, buffer * v, int layer, int pos, const buffer *k_in, const buffer *v_in,         \
	   int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active),                            \
	  (RPC_V(k), RPC_V(v), RPC_V(layer), RPC_V(pos), RPC_V(k_in), RPC_V(v_in), RPC_V(n_kv_heads),  \
	   RPC_V(head_dim), RPC_V(n_ctx), RPC_V(n_kv_heads_active)),                                   \
	  (RPC_VB(0), RPC_VB(1), RPC_I(2), RPC_I(3), RPC_CB(4), RPC_CB(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9)))                                                                        \
	X(kv_put_batch,                                                                                \
	  (buffer * k, buffer * v, int layer, int pos_start, const buffer *k_in, const buffer *v_in,   \
	   int in_row_stride, int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active, int m),  \
	  (RPC_V(k), RPC_V(v), RPC_V(layer), RPC_V(pos_start), RPC_V(k_in), RPC_V(v_in),               \
	   RPC_V(in_row_stride), RPC_V(n_kv_heads), RPC_V(head_dim), RPC_V(n_ctx),                     \
	   RPC_V(n_kv_heads_active), RPC_V(m)),                                                        \
	  (RPC_VB(0), RPC_VB(1), RPC_I(2), RPC_I(3), RPC_CB(4), RPC_CB(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9), RPC_I(10), RPC_I(11)))                                                  \
	X(embd_lookup,                                                                                 \
	  (const buffer *tok_embd, uint32_t tok_embd_type, int token, int dim, buffer *x_out),         \
	  (RPC_V(tok_embd), RPC_V(tok_embd_type), RPC_V(token), RPC_V(dim), RPC_V(x_out)),             \
	  (RPC_CB(0), RPC_U(1), RPC_I(2), RPC_I(3), RPC_VB(4)))                                        \
	X(rmsnorm, (const buffer *x, const buffer *w, buffer *y, int n, float eps),                    \
	  (RPC_V(x), RPC_V(w), RPC_V(y), RPC_V(n), RPC_V(eps)),                                        \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_F(4)))                                       \
	X(matmul, (const buffer *w, uint32_t w_type, const buffer *x, buffer *y, int n, int k),        \
	  (RPC_V(w), RPC_V(w_type), RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(k)),                           \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5)))                             \
	X(matmul_residual,                                                                             \
	  (const buffer *w, uint32_t w_type, const buffer *x, const buffer *residual, buffer *y,       \
	   int n, int k),                                                                              \
	  (RPC_V(w), RPC_V(w_type), RPC_V(x), RPC_V(residual), RPC_V(y), RPC_V(n), RPC_V(k)),          \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_CB(3), RPC_VB(4), RPC_I(5), RPC_I(6)))                  \
	X(matmul_qonly,                                                                                \
	  (const buffer *w, uint32_t w_type, const buffer *x_q8, uint32_t q8_type, buffer *y, int n,   \
	   int k, int m),                                                                              \
	  (RPC_V(w), RPC_V(w_type), RPC_V(x_q8), RPC_V(q8_type), RPC_V(y), RPC_V(n), RPC_V(k),         \
	   RPC_V(m)),                                                                                  \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_U(3), RPC_VB(4), RPC_I(5), RPC_I(6), RPC_I(7)))         \
	X(prequantize_x, (const buffer *x, int k, uint32_t q8_type, buffer *x_q8_out),                 \
	  (RPC_V(x), RPC_V(k), RPC_V(q8_type), RPC_V(x_q8_out)),                                       \
	  (RPC_CB(0), RPC_I(1), RPC_U(2), RPC_VB(3)))                                                  \
	X(quantize_rows,                                                                               \
	  (const buffer *x, int k, int rows, uint32_t q8_type, buffer *out),                           \
	  (RPC_V(x), RPC_V(k), RPC_V(rows), RPC_V(q8_type), RPC_V(out)),                               \
	  (RPC_CB(0), RPC_I(1), RPC_I(2), RPC_U(3), RPC_VB(4)))                                        \
	X(add_inplace, (buffer * x, const buffer *y, int n), (RPC_V(x), RPC_V(y), RPC_V(n)),           \
	  (RPC_VB(0), RPC_CB(1), RPC_I(2)))                                                            \
	X(scale_inplace, (buffer * x, float scale, int n), (RPC_V(x), RPC_V(scale), RPC_V(n)),         \
	  (RPC_VB(0), RPC_F(1), RPC_I(2)))                                                             \
	X(softcap, (buffer * x, float cap, int n), (RPC_V(x), RPC_V(cap), RPC_V(n)),                   \
	  (RPC_VB(0), RPC_F(1), RPC_I(2)))                                                             \
	X(split_qgate,                                                                                 \
	  (const buffer *mixed, buffer *q, buffer *gate, int n_heads, int head_dim, int n_rows),       \
	  (RPC_V(mixed), RPC_V(q), RPC_V(gate), RPC_V(n_heads), RPC_V(head_dim), RPC_V(n_rows)),       \
	  (RPC_CB(0), RPC_VB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_I(5)))                             \
	X(attn_output_gate, (buffer * out, const buffer *gate, int n, int n_rows),                     \
	  (RPC_V(out), RPC_V(gate), RPC_V(n), RPC_V(n_rows)),                                          \
	  (RPC_VB(0), RPC_CB(1), RPC_I(2), RPC_I(3)))                                                  \
	X(copy_buffer, (const buffer *src, buffer *dst, int n), (RPC_V(src), RPC_V(dst), RPC_V(n)),    \
	  (RPC_CB(0), RPC_VB(1), RPC_I(2)))                                                            \
	X(ple_combine, (buffer * ple, const buffer *proj, int n, float combine_scale),                 \
	  (RPC_V(ple), RPC_V(proj), RPC_V(n), RPC_V(combine_scale)),                                   \
	  (RPC_VB(0), RPC_CB(1), RPC_I(2), RPC_F(3)))                                                  \
	X(ffn_activate, (const buffer *gate, const buffer *up, buffer *out, int n),                    \
	  (RPC_V(gate), RPC_V(up), RPC_V(out), RPC_V(n)), (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3))) \
	X(ffn_activate_ex, (const buffer *gate, const buffer *up, buffer *out, int n, int activation), \
	  (RPC_V(gate), RPC_V(up), RPC_V(out), RPC_V(n), RPC_V(activation)),                           \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4)))                                       \
	X(rmsnorm_per_head,                                                                            \
	  (const buffer *x, const buffer *w, buffer *y, int n_heads, int head_dim, float eps),         \
	  (RPC_V(x), RPC_V(w), RPC_V(y), RPC_V(n_heads), RPC_V(head_dim), RPC_V(eps)),                 \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_F(5)))                             \
	X(rmsnorm_noweight, (const buffer *x, buffer *y, int n, float eps),                            \
	  (RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(eps)), (RPC_CB(0), RPC_VB(1), RPC_I(2), RPC_F(3)))      \
	X(rmsnorm_noweight_per_head,                                                                   \
	  (const buffer *x, buffer *y, int n_heads, int head_dim, float eps),                          \
	  (RPC_V(x), RPC_V(y), RPC_V(n_heads), RPC_V(head_dim), RPC_V(eps)),                           \
	  (RPC_CB(0), RPC_VB(1), RPC_I(2), RPC_I(3), RPC_F(4)))                                        \
	X(rmsnorm_add,                                                                                 \
	  (const buffer *x, const buffer *w, const buffer *residual, buffer *y, int n, float eps,      \
	   float out_scale),                                                                           \
	  (RPC_V(x), RPC_V(w), RPC_V(residual), RPC_V(y), RPC_V(n), RPC_V(eps), RPC_V(out_scale)),     \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_F(5), RPC_F(6)))                  \
	X(rmsnorm_add_batch,                                                                           \
	  (const buffer *x, const buffer *w, const buffer *residual, buffer *y, int n, float eps,      \
	   float out_scale, int m),                                                                    \
	  (RPC_V(x), RPC_V(w), RPC_V(residual), RPC_V(y), RPC_V(n), RPC_V(eps), RPC_V(out_scale),      \
	   RPC_V(m)),                                                                                  \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_F(5), RPC_F(6), RPC_I(7)))        \
	X(rmsnorm_add_norm_batch,                                                                      \
	  (const buffer *x, const buffer *w_add, const buffer *residual, buffer *y_add,                \
	   const buffer *w_norm, buffer *y_norm, int n, float eps, float out_scale, int m),            \
	  (RPC_V(x), RPC_V(w_add), RPC_V(residual), RPC_V(y_add), RPC_V(w_norm), RPC_V(y_norm),        \
	   RPC_V(n), RPC_V(eps), RPC_V(out_scale), RPC_V(m)),                                          \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_CB(4), RPC_VB(5), RPC_I(6), RPC_F(7),       \
	   RPC_F(8), RPC_I(9)))                                                                        \
	X(rmsnorm_per_head_batch,                                                                      \
	  (const buffer *x, const buffer *w, buffer *y, int n_heads, int head_dim, float eps, int m),  \
	  (RPC_V(x), RPC_V(w), RPC_V(y), RPC_V(n_heads), RPC_V(head_dim), RPC_V(eps), RPC_V(m)),       \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_F(5), RPC_I(6)))                   \
	X(rmsnorm_noweight_batch, (const buffer *x, buffer *y, int n, float eps, int m),               \
	  (RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(eps), RPC_V(m)),                                        \
	  (RPC_CB(0), RPC_VB(1), RPC_I(2), RPC_F(3), RPC_I(4)))                                        \
	X(rmsnorm_noweight_per_head_batch,                                                             \
	  (const buffer *x, buffer *y, int n_heads, int head_dim, float eps, int m),                   \
	  (RPC_V(x), RPC_V(y), RPC_V(n_heads), RPC_V(head_dim), RPC_V(eps), RPC_V(m)),                 \
	  (RPC_CB(0), RPC_VB(1), RPC_I(2), RPC_I(3), RPC_F(4), RPC_I(5)))                              \
	X(matmul_ffn_down,                                                                             \
	  (const buffer *w, uint32_t w_type, const buffer *gate, const buffer *up, buffer *y, int n,   \
	   int k, int activation),                                                                     \
	  (RPC_V(w), RPC_V(w_type), RPC_V(gate), RPC_V(up), RPC_V(y), RPC_V(n), RPC_V(k),              \
	   RPC_V(activation)),                                                                         \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_CB(3), RPC_VB(4), RPC_I(5), RPC_I(6), RPC_I(7)))        \
	X(matmul_ffn_down_batch,                                                                       \
	  (const buffer *w, uint32_t w_type, const buffer *gate, const buffer *up, buffer *y, int n,   \
	   int k, int activation, int m),                                                              \
	  (RPC_V(w), RPC_V(w_type), RPC_V(gate), RPC_V(up), RPC_V(y), RPC_V(n), RPC_V(k),              \
	   RPC_V(activation), RPC_V(m)),                                                               \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_CB(3), RPC_VB(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8)))                                                                                  \
	X(rmsnorm_batch, (const buffer *x, const buffer *w, buffer *y, int n, float eps, int m),       \
	  (RPC_V(x), RPC_V(w), RPC_V(y), RPC_V(n), RPC_V(eps), RPC_V(m)),                              \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_F(4), RPC_I(5)))                             \
	X(matmul_batch,                                                                                \
	  (const buffer *w, uint32_t w_type, const buffer *x, buffer *y, int n, int k, int m),         \
	  (RPC_V(w), RPC_V(w_type), RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(k), RPC_V(m)),                 \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6)))                   \
	X(add_batch, (buffer * x, const buffer *y, int n, int m),                                      \
	  (RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(m)), (RPC_VB(0), RPC_CB(1), RPC_I(2), RPC_I(3)))        \
	X(ffn_activate_batch,                                                                          \
	  (const buffer *gate, const buffer *up, buffer *out, int n, int activation, int m),           \
	  (RPC_V(gate), RPC_V(up), RPC_V(out), RPC_V(n), RPC_V(activation), RPC_V(m)),                 \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_I(5)))                             \
	X(ffn_activate_fused_batch, (const buffer *fused, buffer *out, int n, int activation, int m),  \
	  (RPC_V(fused), RPC_V(out), RPC_V(n), RPC_V(activation), RPC_V(m)),                           \
	  (RPC_CB(0), RPC_VB(1), RPC_I(2), RPC_I(3), RPC_I(4)))                                        \
	X(attention,                                                                                   \
	  (const buffer *q, const buffer *k_cache, const buffer *v_cache, buffer *out, int layer,      \
	   int pos, int n_heads, int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale, \
	   int n_kv_heads_active),                                                                     \
	  (RPC_V(q), RPC_V(k_cache), RPC_V(v_cache), RPC_V(out), RPC_V(layer), RPC_V(pos),             \
	   RPC_V(n_heads), RPC_V(n_kv_heads), RPC_V(head_dim), RPC_V(n_ctx), RPC_V(flash_attn),        \
	   RPC_V(scale), RPC_V(n_kv_heads_active)),                                                    \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9), RPC_I(10), RPC_F(11), RPC_I(12)))                                       \
	X(attention_swa,                                                                               \
	  (const buffer *q, const buffer *k_cache, const buffer *v_cache, buffer *out, int layer,      \
	   int pos, int n_heads, int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale, \
	   int sliding_window, int n_kv_heads_active),                                                 \
	  (RPC_V(q), RPC_V(k_cache), RPC_V(v_cache), RPC_V(out), RPC_V(layer), RPC_V(pos),             \
	   RPC_V(n_heads), RPC_V(n_kv_heads), RPC_V(head_dim), RPC_V(n_ctx), RPC_V(flash_attn),        \
	   RPC_V(scale), RPC_V(sliding_window), RPC_V(n_kv_heads_active)),                             \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9), RPC_I(10), RPC_F(11), RPC_I(12), RPC_I(13)))                            \
	X(attention_batch,                                                                             \
	  (const buffer *q, const buffer *k_cache, const buffer *v_cache, buffer *out, int layer,      \
	   int pos_start, int n_heads, int n_kv_heads, int head_dim, int n_ctx, int flash_attn,        \
	   float scale, int n_kv_heads_active, int m),                                                 \
	  (RPC_V(q), RPC_V(k_cache), RPC_V(v_cache), RPC_V(out), RPC_V(layer), RPC_V(pos_start),       \
	   RPC_V(n_heads), RPC_V(n_kv_heads), RPC_V(head_dim), RPC_V(n_ctx), RPC_V(flash_attn),        \
	   RPC_V(scale), RPC_V(n_kv_heads_active), RPC_V(m)),                                          \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9), RPC_I(10), RPC_F(11), RPC_I(12), RPC_I(13)))                            \
	X(attention_swa_batch,                                                                         \
	  (const buffer *q, const buffer *k_cache, const buffer *v_cache, buffer *out, int layer,      \
	   int pos_start, int n_heads, int n_kv_heads, int head_dim, int n_ctx, int flash_attn,        \
	   float scale, int sliding_window, int n_kv_heads_active, int m),                             \
	  (RPC_V(q), RPC_V(k_cache), RPC_V(v_cache), RPC_V(out), RPC_V(layer), RPC_V(pos_start),       \
	   RPC_V(n_heads), RPC_V(n_kv_heads), RPC_V(head_dim), RPC_V(n_ctx), RPC_V(flash_attn),        \
	   RPC_V(scale), RPC_V(sliding_window), RPC_V(n_kv_heads_active), RPC_V(m)),                   \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_I(9), RPC_I(10), RPC_F(11), RPC_I(12), RPC_I(13), RPC_I(14)))                 \
	X(attention_full_batch,                                                                        \
	  (const buffer *q, const buffer *k, const buffer *v, buffer *out, int n_heads,                \
	   int n_kv_heads, int head_dim, int n_rows, int flash_attn, float scale),                     \
	  (RPC_V(q), RPC_V(k), RPC_V(v), RPC_V(out), RPC_V(n_heads), RPC_V(n_kv_heads),                \
	   RPC_V(head_dim), RPC_V(n_rows), RPC_V(flash_attn), RPC_V(scale)),                           \
	  (RPC_CB(0), RPC_CB(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),         \
	   RPC_I(8), RPC_F(9)))                                                                        \
	X(matmul_gate_act_batch,                                                                       \
	  (const buffer *w_gate, uint32_t gate_type, const buffer *w_up, uint32_t up_type,             \
	   const buffer *x, buffer *act_out, buffer *up_out, int n, int k, int activation, int m),     \
	  (RPC_V(w_gate), RPC_V(gate_type), RPC_V(w_up), RPC_V(up_type), RPC_V(x), RPC_V(act_out),     \
	   RPC_V(up_out), RPC_V(n), RPC_V(k), RPC_V(activation), RPC_V(m)),                            \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_U(3), RPC_CB(4), RPC_VB(5), RPC_VB(6), RPC_I(7),        \
	   RPC_I(8), RPC_I(9), RPC_I(10)))                                                             \
	X(matmul_softcap_batch,                                                                        \
	  (const buffer *w, uint32_t w_type, const buffer *x, buffer *y, int n, int k, int m,          \
	   float cap),                                                                                 \
	  (RPC_V(w), RPC_V(w_type), RPC_V(x), RPC_V(y), RPC_V(n), RPC_V(k), RPC_V(m), RPC_V(cap)),     \
	  (RPC_CB(0), RPC_U(1), RPC_CB(2), RPC_VB(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_F(7)))         \
	X(layernorm_modulate,                                                                          \
	  (const buffer *x, const buffer *scale, buffer *y, int rows, int dim, float eps),             \
	  (RPC_V(x), RPC_V(scale), RPC_V(y), RPC_V(rows), RPC_V(dim), RPC_V(eps)),                     \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_F(5)))                             \
	X(gated_add, (buffer * x, const buffer *y, const buffer *gate, int rows, int dim),             \
	  (RPC_V(x), RPC_V(y), RPC_V(gate), RPC_V(rows), RPC_V(dim)),                                  \
	  (RPC_VB(0), RPC_CB(1), RPC_CB(2), RPC_I(3), RPC_I(4)))                                       \
	X(add_bias, (buffer * x, const buffer *bias, int rows, int dim),                               \
	  (RPC_V(x), RPC_V(bias), RPC_V(rows), RPC_V(dim)),                                            \
	  (RPC_VB(0), RPC_CB(1), RPC_I(2), RPC_I(3)))                                                  \
	X(activate, (buffer * x, int n, int activation), (RPC_V(x), RPC_V(n), RPC_V(activation)),      \
	  (RPC_VB(0), RPC_I(1), RPC_I(2)))                                                             \
	X(rope_table, (buffer * x, const buffer *table, int rows, int heads, int head_dim),            \
	  (RPC_V(x), RPC_V(table), RPC_V(rows), RPC_V(heads), RPC_V(head_dim)),                        \
	  (RPC_VB(0), RPC_CB(1), RPC_I(2), RPC_I(3), RPC_I(4)))                                        \
	X(kv_put_mla,                                                                                  \
	  (buffer * kv_cache, int layer, int pos, const buffer *kv_a_in, const buffer *kv_a_norm_w,    \
	   int kv_lora, int qk_rope, int n_ctx, float eps),                                            \
	  (RPC_V(kv_cache), RPC_V(layer), RPC_V(pos), RPC_V(kv_a_in), RPC_V(kv_a_norm_w),              \
	   RPC_V(kv_lora), RPC_V(qk_rope), RPC_V(n_ctx), RPC_V(eps)),                                  \
	  (RPC_VB(0), RPC_I(1), RPC_I(2), RPC_CB(3), RPC_CB(4), RPC_I(5), RPC_I(6), RPC_I(7),          \
	   RPC_F(8)))                                                                                  \
	X(moe_activate,                                                                                \
	  (const buffer *gate, const buffer *up, buffer *out, int n, float gate_scale, float up_scale, \
	   int use_gelu),                                                                              \
	  (RPC_V(gate), RPC_V(up), RPC_V(out), RPC_V(n), RPC_V(gate_scale), RPC_V(up_scale),           \
	   RPC_V(use_gelu)),                                                                           \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_F(4), RPC_F(5), RPC_I(6)))                   \
	X(moe_router_topk,                                                                             \
	  (const buffer *logits, const buffer *bias, buffer *out, int rows, int n_experts, int top_k,  \
	   int use_softmax, int norm_topk, float routed_scale, int n_group, int topk_group),           \
	  (RPC_V(logits), RPC_V(bias), RPC_V(out), RPC_V(rows), RPC_V(n_experts), RPC_V(top_k),        \
	   RPC_V(use_softmax), RPC_V(norm_topk), RPC_V(routed_scale), RPC_V(n_group),                  \
	   RPC_V(topk_group)),                                                                         \
	  (RPC_CB(0), RPC_CB(1), RPC_VB(2), RPC_I(3), RPC_I(4), RPC_I(5), RPC_I(6), RPC_I(7),          \
	   RPC_F(8), RPC_I(9), RPC_I(10)))

#define RPC_SPECIAL_OPS(X)                                                                         \
	X(rope)                                                                                        \
	X(rope_qk)                                                                                     \
	X(rope_ext)                                                                                    \
	X(rope_ext_batch)                                                                              \
	X(rope_batch)                                                                                  \
	X(qk_norm_rope)                                                                                \
	X(rope_qk_batch)                                                                               \
	X(partial_rope_qk)                                                                             \
	X(attention_mla)                                                                               \
	X(matmul_multi)                                                                                \
	X(matmul_multi_batch)                                                                          \
	X(argmax)                                                                                      \
	X(argmax_to_reg)                                                                               \
	X(read_token_reg)                                                                              \
	X(sample)                                                                                      \
	X(sample_to_reg)                                                                               \
	X(sample_history_set)                                                                          \
	X(buffer_read_f32)                                                                             \
	X(buffer_read_f32_x2)                                                                          \
	X(buffer_write_f32)                                                                            \
	X(buffer_alloc_weight)                                                                         \
	X(buffer_alloc_scratch)                                                                        \
	X(buffer_free)                                                                                 \
	X(buffer_alloc_from_host)                                                                      \
	X(dequant_weight)                                                                              \
	X(kv_alloc)                                                                                    \
	X(kv_free)                                                                                     \
	X(kv_alloc_mla)                                                                                \
	X(gated_delta_net)                                                                             \
	X(hc_init)                                                                                     \
	X(hc_pre)                                                                                      \
	X(hc_post)                                                                                     \
	X(hc_final)                                                                                    \
	X(kda)                                                                                         \
	X(mla_absorbed)                                                                                \
	X(attention_dense)                                                                             \
	X(im2col3x3)                                                                                   \
	X(upsample_shortcut_add)                                                                       \
	X(moe_expert_ffn)                                                                              \
	X(moe_experts_batch)                                                                           \
	X(synchronize)                                                                                 \
	X(submit)                                                                                      \
	X(begin_batch)                                                                                 \
	X(end_batch)                                                                                   \
	X(set_gpu_profile)                                                                             \
	X(matmul_type_native)                                                                          \
	X(dequant_type_native)                                                                         \
	X(repack_plan)                                                                                 \
	X(mem_available)                                                                               \
	X(mem_total)

typedef enum {
	RPC_EXT_DEVICE = 1,
	RPC_EXT_MEM_TOTAL,
} rpc_hello_ext;

#endif
