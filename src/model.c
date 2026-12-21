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

static const gguf_tensor *find_tensor_fmt(const gguf_ctx *g, char *tname, size_t tname_sz,
										  const char *fmt, int i)
	__attribute__((format(printf, 4, 0)));

static const gguf_tensor *find_tensor_fmt(const gguf_ctx *g, char *tname, size_t tname_sz,
										  const char *fmt, int i) {

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	snprintf(tname, tname_sz, fmt, i);
#pragma GCC diagnostic pop
	const gguf_tensor *t = gguf_find_tensor(g, tname);
	if (!t)
		ERROR("model_load: missing required tensor '%s'", tname);
	return t;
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

static int require_layer_dims_1d(const gguf_ctx *g, char *tname, size_t tname_sz, const char *fmt,
								 int i, uint64_t d0) __attribute__((format(printf, 4, 0)));

static int require_layer_dims_1d(const gguf_ctx *g, char *tname, size_t tname_sz, const char *fmt,
								 int i, uint64_t d0) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	snprintf(tname, tname_sz, fmt, i);
#pragma GCC diagnostic pop
	return require_dims_1d(g, tname, d0);
}

static int require_layer_dims_2d(const gguf_ctx *g, char *tname, size_t tname_sz, const char *fmt,
								 int i, uint64_t d0, uint64_t d1)
	__attribute__((format(printf, 4, 0)));

static int require_layer_dims_2d(const gguf_ctx *g, char *tname, size_t tname_sz, const char *fmt,
								 int i, uint64_t d0, uint64_t d1) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	snprintf(tname, tname_sz, fmt, i);
#pragma GCC diagnostic pop
	return require_dims_2d(g, tname, d0, d1);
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

static int validate_hc_layer(const model *m, const gguf_ctx *g, int i, char *tname,
							 size_t tname_sz) {
	const uint64_t			 hc_dim = (uint64_t)m->kda.hc_count * (uint64_t)m->dim;
	const uint64_t			 hc_mix = (uint64_t)(2 + m->kda.hc_count) * (uint64_t)m->kda.hc_count;
	static const char *const sub[]	= {"attn", "ffn"};
	for (int k = 0; k < 2; k++) {
		char fmt[64];
		snprintf(fmt, sizeof(fmt), "blk.%%d.hc_%s_fn.weight", sub[k]);
		if (require_layer_dims_2d(g, tname, tname_sz, fmt, i, hc_dim, hc_mix))
			return -1;
		snprintf(fmt, sizeof(fmt), "blk.%%d.hc_%s_base.weight", sub[k]);
		if (require_layer_dims_1d(g, tname, tname_sz, fmt, i, hc_mix) ||
			require_tensor_f32_if_present(g, tname))
			return -1;
		snprintf(fmt, sizeof(fmt), "blk.%%d.hc_%s_scale.weight", sub[k]);
		if (require_layer_dims_1d(g, tname, tname_sz, fmt, i, 3) ||
			require_tensor_f32_if_present(g, tname))
			return -1;
	}
	return 0;
}

static int validate_kda_layer(const model *m, const gguf_ctx *g, int i, char *tname,
							  size_t tname_sz) {
	const uint64_t d_inner = (uint64_t)m->hybrid.value_dim;
	const uint64_t hd	   = (uint64_t)m->kda.head_dim;
	const uint64_t dim	   = (uint64_t)m->dim;
	if (require_layer_dims_2d(g, tname, tname_sz, "blk.%d.attn_q.weight", i, dim, d_inner) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.attn_k.weight", i, dim, d_inner) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.attn_v.weight", i, dim, d_inner) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.attn_output.weight", i, d_inner, dim) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.ssm_f_a.weight", i, dim, hd) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.ssm_f_b.weight", i, hd, d_inner) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.ssm_g_a.weight", i, dim, hd) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.ssm_g_b.weight", i, hd, d_inner) ||
		require_layer_dims_2d(g, tname, tname_sz, "blk.%d.ssm_beta.weight", i, dim,
							  (uint64_t)m->n_heads) ||
		require_layer_dims_1d(g, tname, tname_sz, "blk.%d.ssm_a", i, (uint64_t)m->n_heads) ||
		require_layer_dims_1d(g, tname, tname_sz, "blk.%d.ssm_dt.bias", i, d_inner) ||
		require_layer_dims_1d(g, tname, tname_sz, "blk.%d.ssm_norm.weight", i, hd))
		return -1;
	static const char *const f32_names[] = {"ssm_a",
											"ssm_dt.bias",
											"ssm_norm.weight",
											"ssm_conv1d_q.weight",
											"ssm_conv1d_k.weight",
											"ssm_conv1d_v.weight"};
	for (size_t k = 0; k < ARRAY_LEN(f32_names); k++) {
		snprintf(tname, tname_sz, "blk.%d.%s", i, f32_names[k]);
		if (!gguf_find_tensor(g, tname)) {
			ERROR("model: missing required tensor '%s'", tname);
			return -1;
		}
		if (require_tensor_f32_if_present(g, tname))
			return -1;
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
		if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.hc_attn_norm.weight", i,
								  hc_dim) ||
			require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.hc_ffn_norm.weight", i, hc_dim))
			return -1;
		if (model_layer_is_recurrent(m, i)) {
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_qkv_gate.weight", i,
									  m->dim, (uint64_t)m->hybrid.conv_dim + m->hybrid.value_dim))
				return -1;
		} else if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_q.weight", i, m->dim,
										 (uint64_t)2 * m->n_heads * m->head_dim) ||
				   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_k.weight", i, m->dim,
										 (uint64_t)m->n_kv_heads * m->head_dim) ||
				   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_v.weight", i, m->dim,
										 (uint64_t)m->n_kv_heads * m->head_dim) ||
				   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_output.weight", i,
										 (uint64_t)m->n_heads * m->head_dim, m->dim))
			return -1;
	}
	if (m->ngram.n_layers != 1)
		return -1;
	int ple = m->ngram.layers[0];
	if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ple_key.weight", ple, m->dim,
							  hc_dim) ||
		require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ple_value.weight", ple, m->dim,
							  m->dim) ||
		require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ple_conv1d.weight", ple,
							  m->ngram.conv_kernel, hc_dim))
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
		int q_out		 = m->n_heads * head_dim;
		int q_weight_out = m->arch_info->has_attn_output_gate ? 2 * q_out : q_out;
		int kv_heads	 = model_layer_kv_heads(m, i);
		int kv_out		 = kv_heads * head_dim;
		int intermediate = model_layer_intermediate(m, i);
		int is_mla_layer = m->arch_info->is_mla;
		int is_moe_layer = model_layer_is_moe(m, i);

		if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.attn_norm.weight", i, m->dim) ||
			require_tensor_f32_if_present(g, tname))
			return -1;
		if (m->arch_info->has_hyper_connections && validate_hc_layer(m, g, i, tname, sizeof(tname)))
			return -1;
		if (m->arch_info->is_kda && model_layer_is_recurrent(m, i)) {
			if (validate_kda_layer(m, g, i, tname, sizeof(tname)))
				return -1;
		} else if (model_layer_is_recurrent(m, i)) {
			const model_hybrid_params *q = &m->hybrid;
			if (m->arch_info->hybrid_shortconv) {
				if (require_layer_dims_2d(g, tname, sizeof(tname),
										  "blk.%d.shortconv.in_proj.weight", i, m->dim,
										  q->conv_dim) ||
					require_layer_dims_2d(g, tname, sizeof(tname),
										  "blk.%d.shortconv.out_proj.weight", i, q->value_dim,
										  m->dim) ||
					require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.shortconv.conv.weight",
										  i, q->conv_kernel, m->dim))
					return -1;
				snprintf(tname, sizeof(tname), "blk.%d.shortconv.conv.weight", i);
				if (require_tensor_f32_if_present(g, tname))
					return -1;
			} else if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_qkv.weight", i,
											 m->dim, q->conv_dim) ||
					   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_gate.weight", i,
											 m->dim, q->value_dim) ||
					   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ssm_conv1d.weight", i,
											 q->conv_kernel, q->conv_dim) ||
					   require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.ssm_dt.bias", i,
											 q->n_value_heads) ||
					   require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.ssm_a", i,
											 q->n_value_heads) ||
					   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ssm_beta.weight", i,
											 m->dim, q->n_value_heads) ||
					   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ssm_alpha.weight", i,
											 m->dim, q->n_value_heads) ||
					   require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.ssm_norm.weight", i,
											 q->value_head_dim) ||
					   require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ssm_out.weight", i,
											 q->value_dim, m->dim))
				return -1;
			snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d.weight", i);
			if (require_tensor_f32_if_present(g, tname))
				return -1;
			snprintf(tname, sizeof(tname), "blk.%d.ssm_dt.bias", i);
			if (require_tensor_f32_if_present(g, tname))
				return -1;
			snprintf(tname, sizeof(tname), "blk.%d.ssm_a", i);
			if (require_tensor_f32_if_present(g, tname))
				return -1;
			{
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
			snprintf(tname, sizeof(tname), "blk.%d.ssm_norm.weight", i);
			if (require_tensor_f32_if_present(g, tname))
				return -1;
		} else if (is_mla_layer) {
			int q_lora	  = m->mla.q_lora;
			int kv_lora	  = m->mla.kv_lora;
			int kv_a_rows = kv_lora + m->mla.qk_rope;
			int q_b_rows  = m->n_heads * m->mla.qk_head;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_q_a.weight", i, m->dim,
									  q_lora))
				return -1;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_q_b.weight", i, q_lora,
									  q_b_rows))
				return -1;
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.attn_q_a_norm.weight", i,
									  q_lora))
				return -1;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_kv_a_mqa.weight", i,
									  m->dim, kv_a_rows))
				return -1;
			snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a_norm.weight", i);
			if (check_dims_1d(g, tname, kv_lora) != 0) {
				snprintf(tname, sizeof(tname), "blk.%d.attn_kv_a_lora_norm.weight", i);
				if (check_dims_1d(g, tname, kv_lora) != 0) {
					ERROR("model: missing or wrong-shape kv_a_norm tensor");
					return -1;
				}
			}
			if (require_tensor_f32_if_present(g, tname))
				return -1;
			{
				char qan[128];
				snprintf(qan, sizeof(qan), "blk.%d.attn_q_a_norm.weight", i);
				if (require_tensor_f32_if_present(g, qan))
					return -1;
			}
			int wo_in = m->n_heads * m->mla.v_head;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_output.weight", i,
									  wo_in, m->dim))
				return -1;
		} else {
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_q.weight", i, m->dim,
									  q_weight_out))
				return -1;
			if (model_layer_has_kv(m, i))
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_k.weight", i,
										  m->dim, kv_out))
					return -1;
			if (model_layer_has_own_v(m, i) && model_layer_has_kv(m, i)) {
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_v.weight", i,
										  m->dim, kv_out))
					return -1;
			}
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.attn_output.weight", i,
									  q_out, m->dim))
				return -1;
		}
		if (!m->arch_info->uses_post_attn_norm_for_ffn) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.ffn_norm.weight", i, m->dim))
				return -1;
			if (require_tensor_f32_if_present(g, tname))
				return -1;
		}
		if (is_moe_layer) {
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", i,
									  m->dim, m->moe.n_experts))
				return -1;
			if (m->moe.n_shared_experts > 0) {
				int sh_inter = m->moe.moe_intermediate * m->moe.n_shared_experts;
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_gate_shexp.weight",
										  i, m->dim, sh_inter))
					return -1;
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_up_shexp.weight", i,
										  m->dim, sh_inter))
					return -1;
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_down_shexp.weight",
										  i, sh_inter, m->dim))
					return -1;
			}
			{
				char vname[160];
				snprintf(vname, sizeof(vname), "blk.%d.ffn_gate_up_exps.weight", i);
				if (gguf_find_tensor(g, vname)) {
					if (check_expert_tensor_dims(g, vname, m->dim,
												 (uint64_t)2 * m->moe.moe_intermediate,
												 m->moe.n_experts))
						return -1;
				} else {
					snprintf(vname, sizeof(vname), "blk.%d.ffn_gate_exps.weight", i);
					if (gguf_find_tensor(g, vname) &&
						check_expert_tensor_dims(
							g, vname, m->dim, (uint64_t)m->moe.moe_intermediate, m->moe.n_experts))
						return -1;
					snprintf(vname, sizeof(vname), "blk.%d.ffn_up_exps.weight", i);
					if (gguf_find_tensor(g, vname) &&
						check_expert_tensor_dims(
							g, vname, m->dim, (uint64_t)m->moe.moe_intermediate, m->moe.n_experts))
						return -1;
				}
				snprintf(vname, sizeof(vname), "blk.%d.ffn_down_exps.weight", i);
				if (gguf_find_tensor(g, vname) &&
					check_expert_tensor_dims(g, vname, m->moe.moe_intermediate, m->dim,
											 m->moe.n_experts))
					return -1;
				static const char *const f32_bias_norm_suffixes[] = {
					"exp_probs_b.bias",		  "exp_probs_bias.bias",	"ffn_gate_inp.bias",
					"ffn_gate_inp.scale",	  "pre_ffw_norm_2.weight",	"ffn_pre_norm_2.weight",
					"post_ffw_norm_1.weight", "ffn_post_norm_1.weight", "post_ffw_norm_2.weight",
					"ffn_post_norm_2.weight",
				};
				for (size_t fi = 0;
					 fi < sizeof(f32_bias_norm_suffixes) / sizeof(f32_bias_norm_suffixes[0]);
					 fi++) {
					snprintf(vname, sizeof(vname), "blk.%d.%s", i, f32_bias_norm_suffixes[fi]);
					if (require_tensor_f32_if_present(g, vname))
						return -1;
				}
			}
			if (m->arch_info->uses_moe_shared_dense_ffn) {
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_gate.weight", i,
										  m->dim, intermediate))
					return -1;
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_up.weight", i,
										  m->dim, intermediate))
					return -1;
				if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_down.weight", i,
										  intermediate, m->dim))
					return -1;
			}
		} else {
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_gate.weight", i, m->dim,
									  intermediate))
				return -1;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_up.weight", i, m->dim,
									  intermediate))
				return -1;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.ffn_down.weight", i,
									  intermediate, m->dim))
				return -1;
		}

		if (m->arch_info->has_attn_post_norm) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.post_attention_norm.weight",
									  i, m->dim) ||
				require_tensor_f32_if_present(g, tname))
				return -1;
		}
		if (m->arch_info->has_ffn_post_norm) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", i,
									  m->dim) ||
				require_tensor_f32_if_present(g, tname))
				return -1;
		}
		if (m->arch_info->has_qk_norm && !model_layer_is_recurrent(m, i)) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.attn_q_norm.weight", i,
									  head_dim) ||
				require_tensor_f32_if_present(g, tname))
				return -1;
			if (model_layer_has_kv(m, i)) {
				if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.attn_k_norm.weight", i,
										  head_dim) ||
					require_tensor_f32_if_present(g, tname))
					return -1;
			}
		}
		if (m->has_per_layer_embeddings && m->arch_info->has_post_norm_ple) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.post_norm.weight", i,
									  m->dim) ||
				require_tensor_f32_if_present(g, tname))
				return -1;
		}
		if (m->has_per_layer_embeddings) {
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.inp_gate.weight", i, m->dim,
									  m->layer_dims.n_embd_per_layer))
				return -1;
			if (require_layer_dims_2d(g, tname, sizeof(tname), "blk.%d.proj.weight", i,
									  m->layer_dims.n_embd_per_layer, m->dim))
				return -1;
		}
		if (m->arch_info->has_layer_output_scale) {
			if (require_layer_dims_1d(g, tname, sizeof(tname), "blk.%d.layer_output_scale.weight",
									  i, 1) ||
				require_tensor_f32_if_present(g, tname))
				return -1;
		}
	}

	return 0;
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
	xfree(m->tensor_data_order);
	m->tensor_data_order   = NULL;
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
	xfree(t->data_alloc);
	t->data_alloc = NULL;
	t->data		  = NULL;
	t->loaded	  = 0;
}

int model_should_repack(uint32_t type, const char *repack_config) {
	if (!repack_config)
		return type == GGML_TYPE_IQ3_S || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL ||
			   type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
			   type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
			   type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S ||
			   type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS;
	if (strcmp(repack_config, "all") == 0)
		return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
			   type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0 ||
			   type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
			   type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
			   type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S ||
			   type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS;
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
	int dense_home = !m->repack_config && home && home->name && strcmp(home->name, "vulkan") == 0 &&
					 (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);
	int do_repack  = can_repack && n_dims == 2 && wc == WCLASS_MATMUL && d0 > 0 && d1 > 0 &&
					 (model_should_repack_cached(m, type) || dense_home);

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
	float		  *f32_buf	 = xmalloc(n_rows * row_len * sizeof(float));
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
		const gguf_tensor *t = b->tensor;
		status_code st = b->wc == WCLASS_MATMUL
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

static uint64_t embedding_upload_steps(const model *m) {
	return 3 + (m->has_per_layer_embeddings ? 3 : 0) + (m->rope_freqs_count > 0 ? 1 : 0);
}

static void progress_step(progress *prog) {
	progress_update(prog, prog->current + 1);
}

static status_code upload_embeddings(model *m, progress *prog) {
	status_code s;

	s = upload_one_to(m, NULL, &m->tok_embd, m->tok_embd.type, 2, m->dim, m->vocab_size,
					  WCLASS_EMBEDDING, m->backend);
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

static status_code upload_layer_one(model *m, backend *target, weight_ref *ref, uint32_t wtype,
									int ndims, uint64_t d0, uint64_t d1, weight_class wc) {
	return upload_one_to(m, NULL, ref, wtype, ndims, d0, d1, wc, target);
}

static status_code upload_layer_one_repack(model *m, backend *target, weight_ref *ref, int ndims,
										   uint64_t d0, uint64_t d1, weight_class wc) {
	return upload_one_repack_to(m, ref, ndims, d0, d1, wc, target);
}

static status_code upload_layer_weights(model *m, int i, progress *prog) {
	status_code	   s;
	layer_weights *L			 = &m->layers[i];
	backend		  *layer_be		 = model_layer_backend(m, i);
	int			   layer_is_host = backend_has_cap(layer_be, BCAP_IS_HOST) ||
								   (layer_be && layer_be->mem.access == BACKEND_MEM_HOST_PTR);
	backend *hc_be = layer_is_host || (m->arch != ARCH_QWEN4 && layer_be->hc_pre) ? layer_be : NULL;
	backend *ple_be		= layer_is_host ? layer_be : NULL;
	backend *kda_be		= layer_is_host || layer_be->kda ? layer_be : NULL;
	backend *mla_abs_be = layer_is_host || layer_be->mla_absorbed ? layer_be : NULL;
	backend *mla_be		= layer_is_host ? layer_be : NULL;

	int q_out		  = m->n_heads * model_layer_head_dim(m, i);
	int q_weight_out  = m->arch_info->has_attn_output_gate ? 2 * q_out : q_out;
	int kv_out		  = model_layer_kv_heads(m, i) * model_layer_head_dim(m, i);
	int intermediate  = model_layer_intermediate(m, i);
	int is_mla_layer  = m->arch_info->is_mla;
	int is_moe_layer  = model_layer_is_moe(m, i);
	L->qkv_fused	  = 0;
	L->qkv_fused_host = NULL;
	memset(&L->qkv_w.buf, 0, sizeof(L->qkv_w.buf));

#define UPLOAD(ref, wtype, ndims, d0, d1, wc)                                                      \
	do {                                                                                           \
		s = upload_layer_one(m, layer_be, (ref), (wtype), (ndims), (d0), (d1), (wc));              \
		if (s != OK)                                                                               \
			return s;                                                                              \
	} while (0)

#define UPLOAD_ON(be, ref, wtype, ndims, d0, d1, wc)                                               \
	do {                                                                                           \
		s = upload_layer_one(m, (be), (ref), (wtype), (ndims), (d0), (d1), (wc));                  \
		if (s != OK)                                                                               \
			return s;                                                                              \
	} while (0)

#define UPLOAD_REP_ON(be, ref, ndims, d0, d1, wc)                                                  \
	do {                                                                                           \
		s = upload_layer_one_repack(m, (be), (ref), (ndims), (d0), (d1), (wc));                    \
		if (s != OK)                                                                               \
			return s;                                                                              \
	} while (0)

#define UPLOAD_REP(ref, ndims, d0, d1, wc)                                                         \
	do {                                                                                           \
		s = upload_layer_one_repack(m, layer_be, (ref), (ndims), (d0), (d1), (wc));                \
		if (s != OK)                                                                               \
			return s;                                                                              \
	} while (0)

	UPLOAD(&L->attn_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);

	if (m->arch_info->has_hyper_connections) {
		if (!hc_be)
			hc_be = backend_host();
		if (m->arch == ARCH_QWEN4) {
			const uint64_t hc_dim = (uint64_t)m->kda.hc_count * m->dim;
			const uint64_t hc_lr  = (uint64_t)m->kda.hc_low_rank;
			UPLOAD_ON(hc_be, &L->hc_attn_norm_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM);
			UPLOAD_ON(hc_be, &L->hc_attn_up_w, L->hc_attn_up_w.type, 2, hc_lr, hc_dim,
					  WCLASS_MATMUL);
			UPLOAD_ON(hc_be, &L->hc_attn_down_inject_w, L->hc_attn_down_inject_w.type, 2, hc_dim,
					  hc_lr + (uint64_t)m->kda.hc_count, WCLASS_MATMUL);
			UPLOAD_ON(hc_be, &L->hc_ffn_norm_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM);
			UPLOAD_ON(hc_be, &L->hc_ffn_up_w, L->hc_ffn_up_w.type, 2, hc_lr, hc_dim, WCLASS_MATMUL);
			UPLOAD_ON(hc_be, &L->hc_ffn_down_inject_w, L->hc_ffn_down_inject_w.type, 2, hc_dim,
					  hc_lr + (uint64_t)m->kda.hc_count, WCLASS_MATMUL);
		} else {
			UPLOAD_REP_ON(hc_be, &L->hc_attn_fn_w, 2, (uint64_t)m->kda.hc_count * m->dim,
						  (uint64_t)(2 + m->kda.hc_count) * m->kda.hc_count, WCLASS_MATMUL);
			UPLOAD_REP_ON(hc_be, &L->hc_ffn_fn_w, 2, (uint64_t)m->kda.hc_count * m->dim,
						  (uint64_t)(2 + m->kda.hc_count) * m->kda.hc_count, WCLASS_MATMUL);
			UPLOAD_ON(hc_be, &L->hc_attn_base_w, GGML_TYPE_F32, 1,
					  (uint64_t)(2 + m->kda.hc_count) * m->kda.hc_count, 0, WCLASS_MISC);
			UPLOAD_ON(hc_be, &L->hc_ffn_base_w, GGML_TYPE_F32, 1,
					  (uint64_t)(2 + m->kda.hc_count) * m->kda.hc_count, 0, WCLASS_MISC);
			UPLOAD_ON(hc_be, &L->hc_attn_scale_w, GGML_TYPE_F32, 1, 3, 0, WCLASS_MISC);
			UPLOAD_ON(hc_be, &L->hc_ffn_scale_w, GGML_TYPE_F32, 1, 3, 0, WCLASS_MISC);
		}
	}

	if (m->arch == ARCH_QWEN4 && model_layer_is_recurrent(m, i)) {
		const uint64_t conv_dim	 = (uint64_t)m->hybrid.conv_dim;
		const uint64_t value_dim = (uint64_t)m->hybrid.value_dim;
		const uint64_t n_beta	 = (uint64_t)m->hybrid.n_value_heads;
		UPLOAD_REP(&L->attn_qkv_w, 2, m->dim, conv_dim + value_dim, WCLASS_MATMUL);
		size_t qkv_row	   = ggml_row_size(L->attn_qkv_w.type, (size_t)m->dim);
		L->attn_gate_w	   = L->attn_qkv_w;
		L->attn_gate_w.buf = buffer_slice(&L->attn_qkv_w.buf, (size_t)conv_dim * qkv_row,
										  (size_t)value_dim * qkv_row);
		UPLOAD_REP(&L->ssm_beta_w, 2, m->dim, 2 * n_beta, WCLASS_MATMUL);
		size_t ba_row  = ggml_row_size(L->ssm_beta_w.type, (size_t)m->dim);
		L->ssm_alpha_w = L->ssm_beta_w;
		L->ssm_alpha_w.buf =
			buffer_slice(&L->ssm_beta_w.buf, (size_t)n_beta * ba_row, (size_t)n_beta * ba_row);
		UPLOAD(&L->ssm_conv1d_w, GGML_TYPE_F32, 2, m->hybrid.conv_kernel, m->hybrid.conv_dim,
			   WCLASS_GATED_DELTA_NET);
		UPLOAD(&L->ssm_dt_b, GGML_TYPE_F32, 1, m->hybrid.n_value_heads, 0, WCLASS_MISC);
		UPLOAD(&L->ssm_a, GGML_TYPE_F32, 1, m->hybrid.n_value_heads, 0, WCLASS_MISC);
		UPLOAD(&L->ssm_norm_w, GGML_TYPE_F32, 1, m->hybrid.value_head_dim, 0, WCLASS_NORM);
		UPLOAD_REP(&L->ssm_out_w, 2, m->hybrid.value_dim, m->dim, WCLASS_MATMUL);
	} else if (m->arch_info->is_kda && model_layer_is_recurrent(m, i)) {
		if (!kda_be)
			kda_be = backend_host();
		const uint64_t d_inner = (uint64_t)m->hybrid.value_dim;
		const uint64_t hd	   = (uint64_t)m->kda.head_dim;
		const uint64_t conv_k  = (uint64_t)m->hybrid.conv_kernel;
		UPLOAD_REP_ON(kda_be, &L->wq, 2, m->dim, d_inner, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->wk, 2, m->dim, d_inner, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->wv, 2, m->dim, d_inner, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->wo, 2, d_inner, m->dim, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->kda_f_a_w, 2, m->dim, hd, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->kda_f_b_w, 2, hd, d_inner, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->kda_g_a_w, 2, m->dim, hd, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->kda_g_b_w, 2, hd, d_inner, WCLASS_MATMUL);
		UPLOAD_REP_ON(kda_be, &L->ssm_beta_w, 2, m->dim, m->n_heads, WCLASS_MATMUL);
		UPLOAD_ON(kda_be, &L->ssm_a, GGML_TYPE_F32, 1, m->n_heads, 0, WCLASS_MISC);
		UPLOAD_ON(kda_be, &L->ssm_dt_b, GGML_TYPE_F32, 1, d_inner, 0, WCLASS_MISC);
		UPLOAD_ON(kda_be, &L->ssm_norm_w, GGML_TYPE_F32, 1, hd, 0, WCLASS_NORM);
		UPLOAD_ON(kda_be, &L->kda_conv_q_w, GGML_TYPE_F32, 2, conv_k, d_inner, WCLASS_MISC);
		UPLOAD_ON(kda_be, &L->kda_conv_k_w, GGML_TYPE_F32, 2, conv_k, d_inner, WCLASS_MISC);
		UPLOAD_ON(kda_be, &L->kda_conv_v_w, GGML_TYPE_F32, 2, conv_k, d_inner, WCLASS_MISC);
	} else if (model_layer_is_recurrent(m, i)) {
		if (m->arch_info->hybrid_shortconv) {
			UPLOAD_REP(&L->attn_qkv_w, 2, m->dim, m->hybrid.conv_dim, WCLASS_MATMUL);
			UPLOAD_REP(&L->ssm_out_w, 2, m->hybrid.value_dim, m->dim, WCLASS_MATMUL);
			UPLOAD(&L->ssm_conv1d_w, GGML_TYPE_F32, 2, m->hybrid.conv_kernel, m->dim, WCLASS_MISC);
		} else {
			UPLOAD_REP(&L->attn_qkv_w, 2, m->dim, m->hybrid.conv_dim, WCLASS_MATMUL);
			UPLOAD_REP(&L->attn_gate_w, 2, m->dim, m->hybrid.value_dim, WCLASS_MATMUL);
			UPLOAD(&L->ssm_conv1d_w, GGML_TYPE_F32, 2, m->hybrid.conv_kernel, m->hybrid.conv_dim,
				   WCLASS_GATED_DELTA_NET);
			UPLOAD(&L->ssm_dt_b, GGML_TYPE_F32, 1, m->hybrid.n_value_heads, 0, WCLASS_MISC);
			UPLOAD(&L->ssm_a, GGML_TYPE_F32, 1, m->hybrid.n_value_heads, 0, WCLASS_MISC);
			UPLOAD_REP(&L->ssm_beta_w, 2, m->dim, m->hybrid.n_value_heads, WCLASS_MATMUL);
			UPLOAD_REP(&L->ssm_alpha_w, 2, m->dim, m->hybrid.n_value_heads, WCLASS_MATMUL);
			UPLOAD(&L->ssm_norm_w, GGML_TYPE_F32, 1, m->hybrid.value_head_dim, 0, WCLASS_NORM);
			UPLOAD_REP(&L->ssm_out_w, 2, m->hybrid.value_dim, m->dim, WCLASS_MATMUL);
		}
	} else if (is_mla_layer) {
		if (m->arch_info->is_kda && !mla_abs_be)
			mla_abs_be = backend_host();
		mla_be		  = m->arch_info->is_kda ? mla_abs_be : layer_be;
		int q_lora	  = m->mla.q_lora;
		int kv_lora	  = m->mla.kv_lora;
		int kv_a_rows = kv_lora + m->mla.qk_rope;
		int q_b_rows  = m->n_heads * m->mla.qk_head;
		UPLOAD_REP_ON(mla_be, &L->q_a_w, 2, m->dim, q_lora, WCLASS_MATMUL);
		UPLOAD_REP_ON(mla_be, &L->q_b_w, 2, q_lora, q_b_rows, WCLASS_MATMUL);
		UPLOAD_ON(mla_be, &L->q_a_norm_w, GGML_TYPE_F32, 1, q_lora, 0, WCLASS_NORM);
		UPLOAD_REP_ON(mla_be, &L->kv_a_w, 2, m->dim, kv_a_rows, WCLASS_MATMUL);
		if (!m->arch_info->is_kda) {
			UPLOAD_REP(&L->k_b_w, 2, (uint64_t)m->mla.qk_nope * m->mla.kv_lora, m->n_heads,
					   WCLASS_MATMUL);
			UPLOAD_REP(&L->v_b_w, 2, (uint64_t)m->mla.kv_lora * m->mla.v_head, m->n_heads,
					   WCLASS_MATMUL);
		} else {
			UPLOAD_ON(mla_abs_be, &L->k_b_w, L->k_b_w.type, 2,
					  (uint64_t)m->mla.qk_nope * m->mla.kv_lora, m->n_heads, WCLASS_MATMUL);
			UPLOAD_ON(mla_abs_be, &L->v_b_w, L->v_b_w.type, 2,
					  (uint64_t)m->mla.kv_lora * m->mla.v_head, m->n_heads, WCLASS_MATMUL);
		}
		UPLOAD_ON(mla_be, &L->kv_a_norm_w, GGML_TYPE_F32, 1, kv_lora, 0, WCLASS_NORM);
		int wo_in = m->n_heads * m->mla.v_head;
		UPLOAD_REP_ON(mla_be, &L->wo, 2, wo_in, m->dim, WCLASS_MATMUL);
		memset(&L->wq.buf, 0, sizeof(L->wq.buf));
		memset(&L->wk.buf, 0, sizeof(L->wk.buf));
		memset(&L->wv.buf, 0, sizeof(L->wv.buf));
	} else {
		int fuse_qkv = !m->mem_store && m->fuse_config && strstr(m->fuse_config, "qkv") != NULL &&
					   !m->arch_info->has_variable_layer_dims;
		int did_qkv_fuse = 0;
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
				did_qkv_fuse = 1;
				m->qkv_fused_layers++;
			}
		}
		if (!did_qkv_fuse) {
			UPLOAD_REP(&L->wq, 2, m->dim, q_weight_out, WCLASS_MATMUL);
			if (model_layer_has_kv(m, i)) {
				UPLOAD_REP(&L->wk, 2, m->dim, kv_out, WCLASS_MATMUL);
			} else {
				memset(&L->wk.buf, 0, sizeof(L->wk.buf));
			}
			if (L->has_own_v) {
				UPLOAD_REP(&L->wv, 2, m->dim, kv_out, WCLASS_MATMUL);
			} else {
				memset(&L->wv.buf, 0, sizeof(L->wv.buf));
			}
		}
		UPLOAD_REP(&L->wo, 2, q_out, m->dim, WCLASS_MATMUL);
	}
	if (!m->arch_info->uses_post_attn_norm_for_ffn)
		UPLOAD(&L->ffn_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);

	if (m->arch_info->has_attn_post_norm) {
		UPLOAD(&L->post_attn_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
	}
	if (m->arch_info->has_ffn_post_norm) {
		UPLOAD(&L->post_ffn_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
	}

	if (m->arch_info->has_qk_norm && !model_layer_is_recurrent(m, i)) {
		UPLOAD(&L->attn_q_norm_w, GGML_TYPE_F32, 1, L->head_dim, 0, WCLASS_NORM);
		if (model_layer_has_kv(m, i))
			UPLOAD(&L->attn_k_norm_w, GGML_TYPE_F32, 1, L->head_dim, 0, WCLASS_NORM);
	}
	if (m->arch == ARCH_QWEN4 && !model_layer_is_recurrent(m, i)) {
		UPLOAD_ON(backend_host(), &L->indexer_q_proj_w, L->indexer_q_proj_w.type, 2, m->dim,
				  (uint64_t)m->qsa.n_heads * m->qsa.head_dim, WCLASS_MATMUL);
		UPLOAD_ON(backend_host(), &L->indexer_k_proj_w, L->indexer_k_proj_w.type, 2, m->dim,
				  (uint64_t)m->qsa.head_dim, WCLASS_MATMUL);
		UPLOAD_ON(backend_host(), &L->indexer_q_norm_w, GGML_TYPE_F32, 1, m->qsa.head_dim, 0,
				  WCLASS_NORM);
		UPLOAD_ON(backend_host(), &L->indexer_k_norm_w, GGML_TYPE_F32, 1, m->qsa.head_dim, 0,
				  WCLASS_NORM);
	}
	if (m->has_per_layer_embeddings) {
		UPLOAD(&L->ple_post_norm_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
		UPLOAD(&L->ple_inp_gate_w, L->ple_inp_gate_w.type, 2, m->dim,
			   m->layer_dims.n_embd_per_layer, WCLASS_MATMUL);
		UPLOAD(&L->ple_proj_w, L->ple_proj_w.type, 2, m->layer_dims.n_embd_per_layer, m->dim,
			   WCLASS_MATMUL);
	}
	if (m->ngram.n_layers == 1 && m->ngram.layers[0] == i) {
		if (!ple_be)
			ple_be = backend_host();
		const uint64_t hc_dim = (uint64_t)m->kda.hc_count * m->dim;
		UPLOAD_ON(ple_be, &L->ple_key_w, L->ple_key_w.type, 2, m->dim, hc_dim, WCLASS_MATMUL);
		UPLOAD_ON(ple_be, &L->ple_value_w, L->ple_value_w.type, 2, m->dim, m->dim, WCLASS_MATMUL);
		UPLOAD_ON(ple_be, &L->ple_norm_key_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM);
		UPLOAD_ON(ple_be, &L->ple_norm_query_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM);
		UPLOAD_ON(ple_be, &L->ple_norm_conv_w, GGML_TYPE_F32, 1, hc_dim, 0, WCLASS_NORM);
		UPLOAD_ON(ple_be, &L->ple_conv1d_w, L->ple_conv1d_w.type, 2, m->ngram.conv_kernel, hc_dim,
				  WCLASS_MISC);
	}
	if (m->arch_info->has_layer_output_scale) {
		UPLOAD(&L->layer_out_scale_w, GGML_TYPE_F32, 1, 1, 0, WCLASS_MISC);
		const float *p	   = L->layer_out_scale_w.host_ptr;
		L->layer_out_scale = p ? p[0] : 1.0f;
	}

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

	if (is_moe_layer) {
		UPLOAD_REP(&L->router_w, 2, m->dim, m->moe.n_experts, WCLASS_MATMUL);
		if (L->router_bias.host_ptr) {
			UPLOAD(&L->router_bias, GGML_TYPE_F32, 1, m->moe.n_experts, 0, WCLASS_MISC);
		} else {
			memset(&L->router_bias.buf, 0, sizeof(L->router_bias.buf));
		}
		if (m->moe.n_shared_experts > 0) {
			int sh_inter = m->moe.moe_intermediate * m->moe.n_shared_experts;
			if (!m->mem_store && L->shexp_gate_w.type == L->shexp_up_w.type) {
				uint32_t fused_type = L->shexp_gate_w.type;
				s = upload_fused_gate_up_repack(m, L->shexp_gate_w.host_ptr, L->shexp_up_w.host_ptr,
												L->shexp_gate_w.type, (uint64_t)m->dim,
												(uint64_t)sh_inter, layer_be, &L->shexp_gate_w.buf,
												&fused_type);
				if (s == OK) {
					L->shexp_fused_host = NULL;
				} else {
					if (s != ERR_FALLBACK)
						return s;
					void *fused = build_fused_gate_up(m, L->shexp_gate_w.host_ptr,
													  L->shexp_up_w.host_ptr, L->shexp_gate_w.type,
													  (uint64_t)m->dim, (uint64_t)sh_inter);
					fused_type	= L->shexp_gate_w.type;
					s = upload_tensor_repack_to(m, fused, &fused_type, 2, m->dim,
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
				L->shexp_up_w.buf =
					buffer_slice(&L->shexp_gate_w.buf, (size_t)sh_inter * srow_bytes,
								 (size_t)sh_inter * srow_bytes);
				L->shexp_fused = 1;
			} else {
				UPLOAD_REP(&L->shexp_gate_w, 2, m->dim, sh_inter, WCLASS_MATMUL);
				UPLOAD_REP(&L->shexp_up_w, 2, m->dim, sh_inter, WCLASS_MATMUL);
			}
			UPLOAD_REP(&L->shexp_down_w, 2, sh_inter, m->dim, WCLASS_MATMUL);
		}
		if (L->router_scale_w.host_ptr) {
			if (m->arch == ARCH_QWEN4)
				UPLOAD_ON(backend_host(), &L->router_scale_w, GGML_TYPE_F32, 1, m->dim, 0,
						  WCLASS_MISC);
			else
				UPLOAD(&L->router_scale_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_MISC);
		} else {
			memset(&L->router_scale_w.buf, 0, sizeof(L->router_scale_w.buf));
		}
		if (L->ffn_pre_norm_2_w.host_ptr) {
			UPLOAD(&L->ffn_pre_norm_2_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
		}
		if (L->ffn_post_norm_1_w.host_ptr) {
			UPLOAD(&L->ffn_post_norm_1_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
		}
		if (L->ffn_post_norm_2_w.host_ptr) {
			UPLOAD(&L->ffn_post_norm_2_w, GGML_TYPE_F32, 1, m->dim, 0, WCLASS_NORM);
		}
		if (m->arch_info->uses_moe_shared_dense_ffn) {
			UPLOAD_REP(&L->gate_w, 2, m->dim, intermediate, WCLASS_MATMUL);
			UPLOAD_REP(&L->up_w, 2, m->dim, intermediate, WCLASS_MATMUL);
			UPLOAD_REP(&L->down_w, 2, intermediate, m->dim, WCLASS_MATMUL);
		}
	} else {
		if (!m->mem_store && L->gate_w.type == L->up_w.type &&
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
				s = upload_tensor_repack_to(m, fused, &fused_type, 2, m->dim,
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
		if (!L->gate_up_fused) {
			UPLOAD_REP(&L->gate_w, 2, m->dim, intermediate, WCLASS_MATMUL);
			UPLOAD_REP(&L->up_w, 2, m->dim, intermediate, WCLASS_MATMUL);
		}
		UPLOAD_REP(&L->down_w, 2, intermediate, m->dim, WCLASS_MATMUL);
	}

#undef UPLOAD
#undef UPLOAD_REP
#undef UPLOAD_ON
#undef UPLOAD_REP_ON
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
	gguf_ctx   *ctx;
	int			layer;
	status_code status;
	bool		active;
	pthread_t	thread;
} layer_reader;

static void *layer_reader_main(void *ud) {
	layer_reader *r = ud;
	r->status		= gguf_sparse_read_tensors(r->ctx, r->layer);
	return NULL;
}

static void layer_reader_start(layer_reader *r, gguf_ctx *ctx, int layer) {
	r->ctx	  = ctx;
	r->layer  = layer;
	r->status = OK;
	r->active = pthread_create(&r->thread, NULL, layer_reader_main, r) == 0;
	if (!r->active)
		r->status = gguf_sparse_read_tensors(ctx, layer);
}

static status_code layer_reader_wait(layer_reader *r) {
	if (!r->active)
		return r->status;
	pthread_join(r->thread, NULL);
	r->active = false;
	return r->status;
}

static void layer_reader_stop(layer_reader *r) {
	if (r->active) {
		pthread_join(r->thread, NULL);
		r->active = false;
	}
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

	if (bulk_read)
		layer_reader_start(&reader, &m->gctx, 0);

	progress_set_label(&prog, "Preparing embeddings");
	s = upload_bound_tensors(m, -1);
	if (s == OK)
		s = upload_embeddings(m, &prog);
	if (s != OK) {
		layer_reader_stop(&reader);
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
				layer_reader_start(&reader, &m->gctx, i + 1);
			if (s != OK) {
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
			layer_reader_stop(&reader);
			progress_finish(&prog);
			return s;
		}
	}

	progress_finish(&prog);

	return OK;
}

static status_code load_gemma4_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	int32_t v32;
	float	vf;

	if (akey_i32(g, prefix, "attention.key_length_swa", &v32) == OK) {
		m->layer_dims.head_dim_swa = v32;
	} else {
		m->layer_dims.head_dim_swa = m->dim / m->n_heads;
	}
	if (akey_i32(g, prefix, "attention.key_length", &v32) == OK) {
		m->layer_dims.head_dim_global = v32;
	} else {
		m->layer_dims.head_dim_global = m->dim / m->n_heads;
	}
	m->head_dim = m->layer_dims.head_dim_global;

	if (akey_f32(g, prefix, "rope.freq_base_swa", &vf) == OK) {
		m->layer_dims.rope_theta_swa = vf;
	} else {
		m->layer_dims.rope_theta_swa = 10000.0f;
	}
	m->layer_dims.rope_theta_global = m->rope_theta;

	if (akey_i32(g, prefix, "embedding_length_per_layer_input", &v32) == OK) {
		m->layer_dims.n_embd_per_layer = v32;
	} else {
		m->layer_dims.n_embd_per_layer = 0;
	}
	m->has_per_layer_embeddings = (m->layer_dims.n_embd_per_layer > 0);

	if (akey_i32(g, prefix, "rope.dimension_count", &v32) == OK) {
		m->layer_dims.rope_dim_global = v32;
	} else {
		m->layer_dims.rope_dim_global = m->layer_dims.head_dim_global;
	}
	if (akey_i32(g, prefix, "rope.dimension_count_swa", &v32) == OK) {
		m->layer_dims.rope_dim_swa = v32;
	} else {
		m->layer_dims.rope_dim_swa = m->layer_dims.head_dim_swa;
	}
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
			m->layer_dims.is_global_layer = xcalloc(m->n_layers, sizeof(uint8_t));
			for (int i = 0; i < m->n_layers && i < (int)n_pattern; i++) {
				m->layer_dims.is_global_layer[i] = pattern[i] ? 0 : 1;
			}
		} else {
			m->layer_dims.is_global_layer = xcalloc(m->n_layers, sizeof(uint8_t));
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
		char ffn_key[128];
		snprintf(ffn_key, sizeof(ffn_key), "%s.feed_forward_length", prefix);
		const int32_t *ffn_lens;
		size_t		   n_ffn;
		m->layer_dims.ffn_lengths = xcalloc(m->n_layers, sizeof(int32_t));
		if (gguf_get_arr_i32(g, ffn_key, &ffn_lens, &n_ffn) == OK) {
			for (int i = 0; i < m->n_layers && i < (int)n_ffn; i++) {
				m->layer_dims.ffn_lengths[i] = ffn_lens[i];
			}
		} else {
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.ffn_lengths[i] = m->intermediate;
			}
		}
	}

	{
		char		   kv_key[128];
		const int32_t *kv_arr = NULL;
		size_t		   kv_n	  = 0;
		int32_t		   kv_scalar;
		snprintf(kv_key, sizeof(kv_key), "%s.attention.head_count_kv", prefix);
		m->layer_dims.n_kv_heads_per_layer = xcalloc(m->n_layers, sizeof(int32_t));
		if (gguf_get_arr_i32(g, kv_key, &kv_arr, &kv_n) == OK && kv_n > 0) {
			for (int i = 0; i < m->n_layers; i++) {
				m->layer_dims.n_kv_heads_per_layer[i] =
					(i < (int)kv_n) ? kv_arr[i] : kv_arr[kv_n - 1];
			}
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

	if (akey_i32(g, prefix, "attention.sliding_window", &v32) == OK) {
		m->sliding_window = v32;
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
		if (m->arch_info->is_moe) {
			if (req_i32(g, prefix, "expert_count", &v32) != OK) {
				return ERR_FORMAT;
			}
			m->moe.n_experts = v32;
		} else {
			m->moe.n_experts = v32;
		}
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
		if (akey_i32(g, prefix, "expert_group_count", &v32) == OK) {
			m->moe.n_group = v32;
		} else {
			m->moe.n_group = 1;
		}
		if (akey_i32(g, prefix, "expert_group_used_count", &v32) == OK) {
			m->moe.topk_group = v32;
		} else {
			m->moe.topk_group = 1;
		}
		float rsf;
		if (akey_f32(g, prefix, "expert_weights_scale", &rsf) == OK ||
			akey_f32(g, prefix, "routed_scaling_factor", &rsf) == OK) {
			m->moe.routed_scale = rsf;
		} else {
			m->moe.routed_scale = 1.0f;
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
		m->moe.norm_topk_prob	 = bnorm;
		m->moe.first_dense_layer = m->arch_info->moe_first_dense_layers;
		if (akey_i32(g, prefix, "leading_dense_block_count", &v32) == OK ||
			akey_i32(g, prefix, "first_dense_layer_count", &v32) == OK) {
			m->moe.first_dense_layer = v32;
		}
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
	int32_t v32;
	int		q_lora	= 2048;
	int		kv_lora = 512;
	int		qk_head = 0;
	int		qk_rope = 0;
	int		qk_nope = 0;
	int		v_head	= 0;
	if (akey_i32(g, prefix, "attention.q_lora_rank", &v32) == OK)
		q_lora = v32;
	if (akey_i32(g, prefix, "attention.kv_lora_rank", &v32) == OK)
		kv_lora = v32;
	if (akey_i32(g, prefix, "attention.key_length_mla", &v32) == OK)
		qk_head = v32;
	if (akey_i32(g, prefix, "attention.value_length_mla", &v32) == OK)
		v_head = v32;
	bool rope_key = false;
	if (akey_i32(g, prefix, "rope.dimension_count", &v32) == OK ||
		akey_i32(g, prefix, "attention.qk_rope_head_dim", &v32) == OK) {
		qk_rope	 = v32;
		rope_key = true;
	}
	if (akey_i32(g, prefix, "attention.qk_nope_head_dim", &v32) == OK)
		qk_nope = v32;
	else if (qk_head > 0 && (qk_rope > 0 || rope_key))
		qk_nope = qk_head - qk_rope;
	if (qk_head == 0)
		qk_head = qk_nope + qk_rope;
	if (v_head == 0) {
		if (akey_i32(g, prefix, "attention.v_head_dim", &v32) == OK)
			v_head = v32;
	}
	if (q_lora <= 0)
		q_lora = 2048;
	if (kv_lora <= 0)
		kv_lora = 512;
	if (qk_rope <= 0 && !rope_key)
		qk_rope = 64;
	if (qk_nope <= 0 && !(rope_key && qk_head > 0))
		qk_nope = 192;
	if (qk_head <= 0)
		qk_head = 256;
	if (qk_nope <= 0 && qk_head > 0)
		qk_nope = qk_head - qk_rope;
	if (v_head <= 0)
		v_head = 256;
	m->mla.q_lora  = q_lora;
	m->mla.kv_lora = kv_lora;
	m->mla.qk_nope = qk_nope;
	m->mla.qk_rope = qk_rope;
	m->mla.qk_head = qk_head;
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
	int32_t				 v32;
	model_hybrid_params *q = &m->hybrid;

	if (req_i32(g, prefix, "ssm.conv_kernel", &v32) != OK)
		return ERR_FORMAT;
	q->conv_kernel = v32;
	if (req_i32(g, prefix, "ssm.inner_size", &v32) != OK)
		return ERR_FORMAT;
	q->inner_size = v32;
	if (req_i32(g, prefix, "ssm.state_size", &v32) != OK)
		return ERR_FORMAT;
	q->state_size = v32;
	if (req_i32(g, prefix, "ssm.time_step_rank", &v32) != OK)
		return ERR_FORMAT;
	q->n_value_heads = v32;
	if (req_i32(g, prefix, "ssm.group_count", &v32) != OK)
		return ERR_FORMAT;
	q->n_key_heads = v32;

	q->full_attention_interval = 4;
	if (akey_i32(g, prefix, "attention.full_attention_interval", &v32) == OK ||
		akey_i32(g, prefix, "full_attention_interval", &v32) == OK)
		q->full_attention_interval = v32;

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
	const int32_t *rec_i32	= NULL;
	size_t		   rec_len	= 0;
	char		   key[128];
	snprintf(key, sizeof(key), "%s.attention.recurrent_layers", prefix);
	if (gguf_get_arr_bool(g, key, &rec_bool, &rec_len) != OK) {
		rec_bool = NULL;
		if (gguf_get_arr_i32(g, key, &rec_i32, &rec_len) != OK)
			rec_i32 = NULL;
	}
	for (int i = 0; i < m->n_layers; i++) {
		int rec;
		if (rec_bool && (size_t)i < rec_len)
			rec = rec_bool[i] != 0;
		else if (rec_i32 && (size_t)i < rec_len)
			rec = rec_i32[i] != 0;
		else
			rec = ((i + 1) % q->full_attention_interval) != 0;
		q->recurrent_layers[i] = rec ? 1 : 0;
	}
	DEBUG("hybrid GDN: conv=%d inner=%d state=%d key_heads=%d value_heads=%d interval=%d "
		  "recurrent=%d/%d%s",
		  q->conv_kernel, q->inner_size, q->state_size, q->n_key_heads, q->n_value_heads,
		  q->full_attention_interval, m->n_layers - hybrid_count_full_attention(m), m->n_layers,
		  (rec_bool || rec_i32) ? " (explicit)" : "");
	return OK;
}

static status_code load_qwen4_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	if (req_i32(g, prefix, "hyper_connection.count", &m->kda.hc_count) != OK ||
		req_i32(g, prefix, "hyper_connection.low_rank", &m->kda.hc_low_rank) != OK)
		return ERR_FORMAT;
	if (m->kda.hc_count < 2 || m->kda.hc_count > 8 || m->kda.hc_low_rank < 1) {
		ERROR("%s: invalid hyper-connection configuration (count=%d low_rank=%d)",
			  m->arch_info->gguf_name, m->kda.hc_count, m->kda.hc_low_rank);
		return ERR_FORMAT;
	}

	model_ngram_params *p = &m->ngram;
	const int32_t	   *layers;
	size_t				layer_count = 0;
	if (gguf_get_arr_i32(g, "qwen4exp.ple.layers", &layers, &layer_count) != OK ||
		layer_count != 1) {
		ERROR("qwen4exp: exactly one PLE layer is required");
		return ERR_FORMAT;
	}
	if (layers[0] < 0 || layers[0] >= m->n_layers) {
		ERROR("qwen4exp: PLE layer %d is out of range", layers[0]);
		return ERR_FORMAT;
	}
	if (req_i32(g, prefix, "ple.ngram_size", &p->ngram_size) != OK ||
		req_i32(g, prefix, "ple.heads_per_ngram", &p->heads_per_ngram) != OK ||
		req_i32(g, prefix, "ple.conv_kernel", &p->conv_kernel) != OK ||
		req_i32(g, prefix, "ple.eos_token_id", &p->eos_token_id) != OK ||
		req_i32(g, prefix, "embedding_length_per_layer_input", &p->head_dim) != OK)
		return ERR_FORMAT;
	p->image_token_id = p->eos_token_id;
	akey_i32(g, prefix, "ple.image_token_id", &p->image_token_id);
	p->n_heads = (p->ngram_size > 1) ? (p->ngram_size - 1) * p->heads_per_ngram : 0;
	if (p->ngram_size < 2 || p->ngram_size > 8 || p->heads_per_ngram < 1 || p->conv_kernel < 1 ||
		p->head_dim < 1 || p->n_heads < 1 || p->n_heads > 64) {
		ERROR("qwen4exp: invalid PLE configuration (ngram=%d heads/gram=%d conv=%d dim=%d)",
			  p->ngram_size, p->heads_per_ngram, p->conv_kernel, p->head_dim);
		return ERR_FORMAT;
	}
	p->layers	 = xmalloc(sizeof(int32_t));
	p->layers[0] = layers[0];
	p->n_layers	 = 1;

	const uint64_t *u64 = NULL;
	size_t			n	= 0;
	if (gguf_get_arr_u64(g, "qwen4exp.ple.layer_multipliers", &u64, &n) != OK ||
		n < (size_t)p->ngram_size) {
		ERROR("qwen4exp: missing or short ple.layer_multipliers");
		return ERR_FORMAT;
	}
	p->layer_multipliers = xmalloc((size_t)p->ngram_size * sizeof(uint64_t));
	memcpy(p->layer_multipliers, u64, (size_t)p->ngram_size * sizeof(uint64_t));

	if (gguf_get_arr_u64(g, "qwen4exp.ple.head_offsets", &u64, &n) != OK ||
		n < (size_t)p->n_heads) {
		ERROR("qwen4exp: missing or short ple.head_offsets");
		return ERR_FORMAT;
	}
	p->head_offsets = xmalloc((size_t)p->n_heads * sizeof(uint64_t));
	memcpy(p->head_offsets, u64, (size_t)p->n_heads * sizeof(uint64_t));

	if (gguf_get_arr_u64(g, "qwen4exp.ple.head_vocab_sizes", &u64, &n) != OK ||
		n < (size_t)p->n_heads) {
		ERROR("qwen4exp: missing or short ple.head_vocab_sizes");
		return ERR_FORMAT;
	}
	p->head_vocab_sizes = xmalloc((size_t)p->n_heads * sizeof(uint64_t));
	memcpy(p->head_vocab_sizes, u64, (size_t)p->n_heads * sizeof(uint64_t));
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

	if (req_i32(g, prefix, "attention.indexer.head_count", &m->qsa.n_heads) != OK ||
		req_i32(g, prefix, "attention.indexer.key_length", &m->qsa.head_dim) != OK ||
		req_i32(g, prefix, "attention.indexer.top_k", &m->qsa.top_k) != OK)
		return ERR_FORMAT;
	const int32_t *ratios;
	size_t		   n_ratios = 0;
	if (gguf_get_arr_i32(g, "qwen4exp.attention.compress_ratios", &ratios, &n_ratios) != OK ||
		n_ratios < (size_t)m->n_layers) {
		ERROR("qwen4exp: missing attention.compress_ratios");
		return ERR_FORMAT;
	}
	m->qsa.kpool = 0;
	for (size_t i = 0; i < (size_t)m->n_layers; i++) {
		if (ratios[i] == 0)
			continue;
		if (m->qsa.kpool && m->qsa.kpool != ratios[i]) {
			ERROR("qwen4exp: QSA layers disagree on compress ratio");
			return ERR_FORMAT;
		}
		m->qsa.kpool = ratios[i];
	}
	if (m->qsa.n_heads < 1 || m->qsa.head_dim < 1 || m->qsa.top_k < 1 || m->qsa.kpool < 2 ||
		m->qsa.top_k % m->qsa.kpool != 0) {
		ERROR("qwen4exp: invalid QSA configuration");
		return ERR_FORMAT;
	}

	p->history_cap = m->n_ctx > 0 ? m->n_ctx : 1;
	p->history	   = xmalloc((size_t)p->history_cap * sizeof(int32_t));
	for (int i = 0; i < p->history_cap; i++)
		p->history[i] = -1;

	xfree(m->layer_dims.n_kv_heads_per_layer);
	m->layer_dims.n_kv_heads_per_layer = xcalloc((size_t)m->n_layers, sizeof(int32_t));

	int32_t indexer = 0;
	akey_i32(g, prefix, "attention.indexer.head_count", &indexer);
	DEBUG("qwen4exp: HC count=%d rank=%d PLE ngram=%d heads=%d dim=%d layer=%d", m->kda.hc_count,
		  m->kda.hc_low_rank, p->ngram_size, p->n_heads, p->head_dim, p->layers[0]);
	return OK;
}

static status_code load_kda_metadata(model *m, const gguf_ctx *g, const char *prefix) {
	int32_t				 v32;
	float				 vf;
	model_hybrid_params *q = &m->hybrid;
	model_kda_params	*k = &m->kda;

	if (req_i32(g, prefix, "ssm.conv_kernel", &v32) != OK)
		return ERR_FORMAT;
	q->conv_kernel = v32;
	if (req_i32(g, prefix, "kda.head_dim", &v32) != OK)
		return ERR_FORMAT;
	k->head_dim = v32;
	if (req_i32(g, prefix, "hyper_connection.count", &k->hc_count) != OK ||
		req_i32(g, prefix, "hyper_connection.sinkhorn_iterations", &k->hc_sinkhorn_iters) != OK)
		return ERR_FORMAT;
	if (req_f32(g, prefix, "hyper_connection.epsilon", &vf) != OK)
		return ERR_FORMAT;
	k->hc_eps			= vf;
	k->gate_lower_bound = -INFINITY;
	akey_f32(g, prefix, "kda.gate_lower_bound", &k->gate_lower_bound);

	if (q->conv_kernel < 2 || k->head_dim < 1 || k->head_dim > HEAD_DIM_MAX || k->hc_count != 4 ||
		k->hc_sinkhorn_iters < 1) {
		ERROR("%s: invalid KDA/mHC configuration (conv=%d head_dim=%d hc=%d iters=%d); "
			  "head_dim must be <= %d and only hc_count=4 is supported",
			  m->arch_info->gguf_name, q->conv_kernel, k->head_dim, k->hc_count,
			  k->hc_sinkhorn_iters, HEAD_DIM_MAX);
		return ERR_FORMAT;
	}

	char		 key[160];
	const float *arr = NULL;
	size_t		 n	 = 0;
	snprintf(key, sizeof(key), "%s.swiglu_clamp_exp", prefix);
	if (gguf_get_arr_f32(g, key, &arr, &n) == OK && n >= (size_t)m->n_layers) {
		k->swiglu_clamp_exp = xmalloc((size_t)m->n_layers * sizeof(float));
		memcpy(k->swiglu_clamp_exp, arr, (size_t)m->n_layers * sizeof(float));
	}
	snprintf(key, sizeof(key), "%s.swiglu_clamp_shexp", prefix);
	if (gguf_get_arr_f32(g, key, &arr, &n) == OK && n >= (size_t)m->n_layers) {
		k->swiglu_clamp_shexp = xmalloc((size_t)m->n_layers * sizeof(float));
		memcpy(k->swiglu_clamp_shexp, arr, (size_t)m->n_layers * sizeof(float));
	} else if (k->swiglu_clamp_exp) {
		k->swiglu_clamp_shexp = xmalloc((size_t)m->n_layers * sizeof(float));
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
				m->intermediate = ffn_arr[0];
				if (!m->arch_info->has_variable_layer_dims) {
					m->layer_dims.ffn_lengths = xmalloc((size_t)m->n_layers * sizeof(int32_t));
					memcpy(m->layer_dims.ffn_lengths, ffn_arr,
						   (size_t)m->n_layers * sizeof(int32_t));
				}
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
		m->layer_dims.n_kv_heads_per_layer = xcalloc((size_t)m->n_layers, sizeof(int32_t));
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

static status_code load_layer_tensor(const gguf_ctx *g, char *tname, size_t tname_sz, int i,
									 weight_ref *ref, const char *fmt, int debug_first)
	__attribute__((format(printf, 6, 0)));

static status_code load_layer_tensor(const gguf_ctx *g, char *tname, size_t tname_sz, int i,
									 weight_ref *ref, const char *fmt, int debug_first) {
	const gguf_tensor *t = find_tensor_fmt(g, tname, tname_sz, fmt, i);
	if (!t)
		return ERR_FORMAT;
	ref->host_ptr = t->data;
	ref->type	  = t->type;
	if (debug_first && i == 0)
		DEBUG("%s type=%u (%s)", tname, t->type, ggml_type_name(t->type));
	return OK;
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

	m->layers = xcalloc(m->n_layers, sizeof(layer_weights));
	char tname[128];
	for (int i = 0; i < m->n_layers; i++) {
		layer_weights	  *L = &m->layers[i];
		const gguf_tensor *t;

		if (m->arch_info->has_variable_layer_dims) {
			L->head_dim		   = m->layer_dims.is_global_layer[i] ? m->layer_dims.head_dim_global
																  : m->layer_dims.head_dim_swa;
			L->intermediate	   = m->layer_dims.ffn_lengths[i];
			L->is_global_layer = m->layer_dims.is_global_layer[i];
			L->rope_dim		   = m->layer_dims.is_global_layer[i] ? m->layer_dims.rope_dim_global
																  : m->layer_dims.rope_dim_swa;
			L->n_kv_heads =
				(m->layer_dims.n_kv_heads_per_layer && m->layer_dims.n_kv_heads_per_layer[i] > 0)
					? m->layer_dims.n_kv_heads_per_layer[i]
					: m->n_kv_heads;
		} else {
			L->head_dim		   = m->head_dim;
			L->intermediate	   = m->intermediate;
			L->is_global_layer = 0;
			L->rope_dim		   = m->rope_dim;
			L->n_kv_heads	   = m->n_kv_heads;
		}
		L->has_own_v = 1;
		if (m->arch_info->is_hybrid_recurrent)
			L->is_recurrent = m->hybrid.recurrent_layers[i] != 0;

		if (m->layer_dims.ffn_lengths)
			L->intermediate = m->layer_dims.ffn_lengths[i];
		if (m->layer_dims.n_kv_heads_per_layer && m->layer_dims.n_kv_heads_per_layer[i] > 0)
			L->n_kv_heads = m->layer_dims.n_kv_heads_per_layer[i];
		if (m->variant && m->variant->load_layer) {
			status_code st = m->variant->load_layer(m, i);
			if (st == OK)
				continue;
			if (st != ERR_NOT_FOUND)
				return st;
		}

		if (m->arch != ARCH_QWEN4 && load_layer_tensor(g, tname, sizeof(tname), i, &L->attn_norm_w,
													   "blk.%d.attn_norm.weight", 0) != OK)
			return ERR_FORMAT;

		if (m->arch_info->has_hyper_connections) {
			if (m->arch == ARCH_QWEN4) {
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_norm_w,
									  "blk.%d.hc_attn_norm.weight", 0) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_up_w,
									  "blk.%d.hc_attn_up.weight", 1) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_down_inject_w,
									  "blk.%d.hc_attn_down_inject.weight", 1) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_norm_w,
									  "blk.%d.hc_ffn_norm.weight", 0) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_up_w,
									  "blk.%d.hc_ffn_up.weight", 1) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_down_inject_w,
									  "blk.%d.hc_ffn_down_inject.weight", 1) != OK)
					return ERR_FORMAT;
			} else if (load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_fn_w,
										 "blk.%d.hc_attn_fn.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_base_w,
										 "blk.%d.hc_attn_base.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_attn_scale_w,
										 "blk.%d.hc_attn_scale.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_fn_w,
										 "blk.%d.hc_ffn_fn.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_base_w,
										 "blk.%d.hc_ffn_base.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->hc_ffn_scale_w,
										 "blk.%d.hc_ffn_scale.weight", 0) != OK)
				return ERR_FORMAT;
		}

		if (m->arch == ARCH_QWEN4 && model_layer_is_recurrent(m, i)) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->attn_qkv_w,
								  "blk.%d.attn_qkv_gate.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_beta_w,
								  "blk.%d.ssm_beta_alpha.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_conv1d_w,
								  "blk.%d.ssm_conv1d.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_dt_b, "blk.%d.ssm_dt.bias",
								  0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_a, "blk.%d.ssm_a", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_norm_w,
								  "blk.%d.ssm_norm.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_out_w,
								  "blk.%d.ssm_out.weight", 1) != OK)
				return ERR_FORMAT;
			L->wq		 = (weight_ref){0};
			L->wk		 = (weight_ref){0};
			L->wv		 = (weight_ref){0};
			L->wo		 = (weight_ref){0};
			L->has_own_v = 0;
		} else if (m->arch_info->is_kda && model_layer_is_recurrent(m, i)) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->wq, "blk.%d.attn_q.weight", 1) !=
					OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->wk, "blk.%d.attn_k.weight", 1) !=
					OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->wv, "blk.%d.attn_v.weight", 1) !=
					OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->wo, "blk.%d.attn_output.weight",
								  1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_f_a_w,
								  "blk.%d.ssm_f_a.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_f_b_w,
								  "blk.%d.ssm_f_b.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_g_a_w,
								  "blk.%d.ssm_g_a.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_g_b_w,
								  "blk.%d.ssm_g_b.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_beta_w,
								  "blk.%d.ssm_beta.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_a, "blk.%d.ssm_a", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_dt_b, "blk.%d.ssm_dt.bias",
								  0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_norm_w,
								  "blk.%d.ssm_norm.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_conv_q_w,
								  "blk.%d.ssm_conv1d_q.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_conv_k_w,
								  "blk.%d.ssm_conv1d_k.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->kda_conv_v_w,
								  "blk.%d.ssm_conv1d_v.weight", 0) != OK)
				return ERR_FORMAT;
			L->has_own_v = 0;
		} else if (model_layer_is_recurrent(m, i)) {
			int is_conv = m->arch_info->hybrid_shortconv;
			if (is_conv) {
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->attn_qkv_w,
									  "blk.%d.shortconv.in_proj.weight", 1) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_out_w,
									  "blk.%d.shortconv.out_proj.weight", 1) != OK ||
					load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_conv1d_w,
									  "blk.%d.shortconv.conv.weight", 0) != OK)
					return ERR_FORMAT;
			} else if (load_layer_tensor(g, tname, sizeof(tname), i, &L->attn_qkv_w,
										 "blk.%d.attn_qkv.weight", 1) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->attn_gate_w,
										 "blk.%d.attn_gate.weight", 1) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_conv1d_w,
										 "blk.%d.ssm_conv1d.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_dt_b,
										 "blk.%d.ssm_dt.bias", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_a, "blk.%d.ssm_a",
										 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_beta_w,
										 "blk.%d.ssm_beta.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_alpha_w,
										 "blk.%d.ssm_alpha.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_norm_w,
										 "blk.%d.ssm_norm.weight", 0) != OK ||
					   load_layer_tensor(g, tname, sizeof(tname), i, &L->ssm_out_w,
										 "blk.%d.ssm_out.weight", 1) != OK)
				return ERR_FORMAT;
			L->wq		 = (weight_ref){0};
			L->wk		 = (weight_ref){0};
			L->wv		 = (weight_ref){0};
			L->wo		 = (weight_ref){0};
			L->has_own_v = 0;
		} else if (m->arch_info && m->arch_info->is_mla) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->q_a_w, "blk.%d.attn_q_a.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->q_b_w, "blk.%d.attn_q_b.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->q_a_norm_w,
								  "blk.%d.attn_q_a_norm.weight", 0) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->kv_a_w,
								  "blk.%d.attn_kv_a_mqa.weight", 1) != OK)
				return ERR_FORMAT;
			{
				char nname[128];
				snprintf(nname, sizeof(nname), "blk.%d.attn_kv_a_norm.weight", i);
				const gguf_tensor *nt = gguf_find_tensor(g, nname);
				if (!nt) {
					snprintf(nname, sizeof(nname), "blk.%d.attn_kv_a_lora_norm.weight", i);
					nt = gguf_find_tensor(g, nname);
				}
				if (!nt) {
					ERROR("model_load: missing required tensor 'blk.%d.attn_kv_a_norm.weight'", i);
					return ERR_FORMAT;
				}
				L->kv_a_norm_w.host_ptr = nt->data;
			}
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->k_b_w, "blk.%d.attn_k_b.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->v_b_w, "blk.%d.attn_v_b.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (m->backend && (m->arch_info->has_hyper_connections ||
							   backend_has_cap(m->backend, BCAP_IS_HOST))) {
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
		} else {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->wq, "blk.%d.attn_q.weight", 1) !=
				OK)
				return ERR_FORMAT;
			if (model_layer_has_kv(m, i)) {
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->wk, "blk.%d.attn_k.weight",
									  1) != OK)
					return ERR_FORMAT;
			} else {
				L->wk = (weight_ref){0};
				DEBUG("blk.%d.attn_k.weight not present (shared-KV layer); K "
					  "reused from KV-store layer",
					  i);
			}
			{
				char vname[128];
				snprintf(vname, sizeof(vname), "blk.%d.attn_v.weight", i);
				const gguf_tensor *vt = gguf_find_tensor(g, vname);
				if (vt) {
					L->wv.host_ptr = vt->data;
					L->wv.type	   = vt->type;
					L->has_own_v   = 1;
				} else if (!model_layer_has_kv(m, i)) {
					L->wv		 = (weight_ref){0};
					L->has_own_v = 0;
					DEBUG("blk.%d.attn_v.weight not present (shared-KV layer); V "
						  "reused from KV-store layer",
						  i);
				} else if (m->arch_info->has_variable_layer_dims && L->is_global_layer) {
					L->wv		 = (weight_ref){0};
					L->has_own_v = 0;
					DEBUG("blk.%d.attn_v.weight not present (global attention "
						  "layer); using K=V weight sharing for this layer",
						  i);
				} else {
					ERROR("model_load: missing required tensor '%s'", vname);
					return ERR_FORMAT;
				}
			}
		}

		if (!model_layer_is_recurrent(m, i)) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->wo, "blk.%d.attn_output.weight",
								  1) != OK)
				return ERR_FORMAT;
		}
		if (m->ngram.n_layers == 1 && m->ngram.layers[0] == i) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_key_w,
								  "blk.%d.ple_key.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_value_w,
								  "blk.%d.ple_value.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_norm_key_w,
								  "blk.%d.ple_norm_key.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_norm_query_w,
								  "blk.%d.ple_norm_query.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_norm_conv_w,
								  "blk.%d.ple_norm_conv.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->ple_conv1d_w,
								  "blk.%d.ple_conv1d.weight", 0) != OK)
				return ERR_FORMAT;
		}
		if (!m->arch_info->uses_post_attn_norm_for_ffn && m->arch != ARCH_QWEN4) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->ffn_norm_w,
								  "blk.%d.ffn_norm.weight", 0) != OK)
				return ERR_FORMAT;
		}

		if (m->arch_info->is_moe) {
			L->is_moe_layer = (i >= m->moe.first_dense_layer);
			if (L->is_moe_layer) {
				{
					char rname[128];
					snprintf(rname, sizeof(rname), "blk.%d.ffn_gate_inp.weight", i);
					const gguf_tensor *rt = gguf_find_tensor(g, rname);
					if (!rt) {
						ERROR("model_load: missing router tensor '%s'", rname);
						return ERR_FORMAT;
					}
					L->router_w.host_ptr = rt->data;
					L->router_w.type	 = rt->type;
					if (i == m->moe.first_dense_layer) {
						DEBUG("%s type=%u (%s)", rname, rt->type, ggml_type_name(rt->type));
					}
				}
				{
					char bname[128];
					snprintf(bname, sizeof(bname), "blk.%d.exp_probs_b.bias", i);
					const gguf_tensor *bt = gguf_find_tensor(g, bname);
					if (!bt) {
						snprintf(bname, sizeof(bname), "blk.%d.exp_probs_bias.bias", i);
						bt = gguf_find_tensor(g, bname);
					}
					if (!bt) {
						snprintf(bname, sizeof(bname), "blk.%d.ffn_gate_inp.bias", i);
						bt = gguf_find_tensor(g, bname);
					}
					L->router_bias.host_ptr = bt ? bt->data : NULL;
				}
				if (m->arch == ARCH_QWEN4) {
					char sname[128];
					snprintf(sname, sizeof(sname), "blk.%d.ffn_gate_inp_shexp.weight", i);
					const gguf_tensor *st	   = gguf_find_tensor(g, sname);
					L->router_scale_w.host_ptr = st ? st->data : NULL;
					if (!st) {
						ERROR("model_load: missing shared-expert gate '%s'", sname);
						return ERR_FORMAT;
					}
				} else if (m->arch_info->uses_moe_softmax_router) {
					char sname[128];
					snprintf(sname, sizeof(sname), "blk.%d.ffn_gate_inp.scale", i);
					const gguf_tensor *st	   = gguf_find_tensor(g, sname);
					L->router_scale_w.host_ptr = st ? st->data : NULL;
					if (st && i == m->moe.first_dense_layer) {
						DEBUG("%s type=%u (%s) dim=%llu", sname, st->type, ggml_type_name(st->type),
							  (unsigned long long)st->dims[0]);
					}
				}
				if (m->moe.n_shared_experts > 0) {
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->shexp_gate_w,
										  "blk.%d.ffn_gate_shexp.weight", 1) != OK)
						return ERR_FORMAT;
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->shexp_up_w,
										  "blk.%d.ffn_up_shexp.weight", 1) != OK)
						return ERR_FORMAT;
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->shexp_down_w,
										  "blk.%d.ffn_down_shexp.weight", 1) != OK)
						return ERR_FORMAT;
					L->intermediate = m->moe.moe_intermediate * m->moe.n_shared_experts;
				}
				{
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
						size_t down_row =
							ggml_row_size(dt->type, (size_t)m->dim * m->moe.moe_intermediate);
						L->experts = xcalloc(m->moe.n_experts, sizeof(*L->experts));
						for (int e = 0; e < m->moe.n_experts; e++) {
							fill_expert_desc(
								&L->experts[e], (const char *)gut->data + ((size_t)e * gate_up_row),
								NULL, (const char *)dt->data + ((size_t)e * down_row), gut->type,
								gut->type, dt->type, 1, gut->offset + ((uint64_t)e * gate_up_row),
								0, dt->offset + ((uint64_t)e * down_row));
						}
						{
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
						}
						if (i == m->moe.first_dense_layer) {
							DEBUG("MoE: %d experts, fused_gate_up, %s", m->moe.n_experts,
								  ggml_type_name(L->experts[0].gate_type));
						}
					} else if (gt && ut && dt) {
						size_t gate_row =
							ggml_row_size(gt->type, (size_t)m->moe.moe_intermediate * m->dim);
						size_t up_row =
							ggml_row_size(ut->type, (size_t)m->moe.moe_intermediate * m->dim);
						size_t down_row =
							ggml_row_size(dt->type, (size_t)m->dim * m->moe.moe_intermediate);
						L->experts = xcalloc(m->moe.n_experts, sizeof(*L->experts));
						for (int e = 0; e < m->moe.n_experts; e++) {
							fill_expert_desc(
								&L->experts[e], (const char *)gt->data + ((size_t)e * gate_row),
								(const char *)ut->data + ((size_t)e * up_row),
								(const char *)dt->data + ((size_t)e * down_row), gt->type, ut->type,
								dt->type, 0, gt->offset + ((uint64_t)e * gate_row),
								ut->offset + ((uint64_t)e * up_row),
								dt->offset + ((uint64_t)e * down_row));
						}
						{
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
							fill_expert_desc(&L->experts[e], get->data, uet->data, det->data,
											 get->type, uet->type, det->type, 0, get->offset,
											 uet->offset, det->offset);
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
				if (!m->arch_info->uses_moe_shared_dense_ffn) {
					L->gate_w = (weight_ref){0};
					L->up_w	  = (weight_ref){0};
					L->down_w = (weight_ref){0};
				} else {
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->gate_w,
										  "blk.%d.ffn_gate.weight", 1) != OK)
						return ERR_FORMAT;
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->up_w,
										  "blk.%d.ffn_up.weight", 1) != OK)
						return ERR_FORMAT;
					if (load_layer_tensor(g, tname, sizeof(tname), i, &L->down_w,
										  "blk.%d.ffn_down.weight", 1) != OK)
						return ERR_FORMAT;
				}
				if (m->arch_info->uses_moe_softmax_router) {
					{
						char			   nname[128];
						const gguf_tensor *nt = NULL;
						snprintf(nname, sizeof(nname), "blk.%d.pre_ffw_norm_2.weight", i);
						nt = gguf_find_tensor(g, nname);
						if (!nt) {
							snprintf(nname, sizeof(nname), "blk.%d.ffn_pre_norm_2.weight", i);
							nt = gguf_find_tensor(g, nname);
						}
						L->ffn_pre_norm_2_w.host_ptr = nt ? nt->data : NULL;
					}
					{
						char			   nname[128];
						const gguf_tensor *nt = NULL;
						snprintf(nname, sizeof(nname), "blk.%d.post_ffw_norm_1.weight", i);
						nt = gguf_find_tensor(g, nname);
						if (!nt) {
							snprintf(nname, sizeof(nname), "blk.%d.ffn_post_norm_1.weight", i);
							nt = gguf_find_tensor(g, nname);
						}
						L->ffn_post_norm_1_w.host_ptr = nt ? nt->data : NULL;
					}
					{
						char			   nname[128];
						const gguf_tensor *nt = NULL;
						snprintf(nname, sizeof(nname), "blk.%d.post_ffw_norm_2.weight", i);
						nt = gguf_find_tensor(g, nname);
						if (!nt) {
							snprintf(nname, sizeof(nname), "blk.%d.ffn_post_norm_2.weight", i);
							nt = gguf_find_tensor(g, nname);
						}
						L->ffn_post_norm_2_w.host_ptr = nt ? nt->data : NULL;
					}
					if (i == m->moe.first_dense_layer) {
						DEBUG("MoE: additional norms loaded (pre2/post1/post2)");
					}
				}
			} else {
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->gate_w,
									  "blk.%d.ffn_gate.weight", 1) != OK)
					return ERR_FORMAT;
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->up_w, "blk.%d.ffn_up.weight",
									  1) != OK)
					return ERR_FORMAT;
				if (load_layer_tensor(g, tname, sizeof(tname), i, &L->down_w,
									  "blk.%d.ffn_down.weight", 1) != OK)
					return ERR_FORMAT;
			}
		} else {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->gate_w, "blk.%d.ffn_gate.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->up_w, "blk.%d.ffn_up.weight",
								  1) != OK)
				return ERR_FORMAT;
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->down_w, "blk.%d.ffn_down.weight",
								  1) != OK)
				return ERR_FORMAT;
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

		if (m->arch_info->has_attn_post_norm) {
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.post_attention_norm.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->post_attn_norm_w.host_ptr = t->data;
		}
		if (m->arch_info->has_ffn_post_norm) {
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->post_ffn_norm_w.host_ptr = t->data;
		}

		if (m->arch == ARCH_QWEN4 && !model_layer_is_recurrent(m, i)) {
			if (load_layer_tensor(g, tname, sizeof(tname), i, &L->indexer_q_proj_w,
								  "blk.%d.indexer.q_proj.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->indexer_k_proj_w,
								  "blk.%d.indexer.k_proj.weight", 1) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->indexer_q_norm_w,
								  "blk.%d.indexer.q_norm.weight", 0) != OK ||
				load_layer_tensor(g, tname, sizeof(tname), i, &L->indexer_k_norm_w,
								  "blk.%d.indexer.k_norm.weight", 0) != OK)
				return ERR_FORMAT;
		}
		if (m->arch_info->has_qk_norm && !model_layer_is_recurrent(m, i)) {
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.attn_q_norm.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->attn_q_norm_w.host_ptr = t->data;
			if (model_layer_has_kv(m, i)) {
				t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.attn_k_norm.weight", i);
				if (!t) {
					return ERR_FORMAT;
				}
				L->attn_k_norm_w.host_ptr = t->data;
			} else {
				L->attn_k_norm_w = (weight_ref){0};
			}
		}
		if (m->has_per_layer_embeddings) {
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.post_norm.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->ple_post_norm_w.host_ptr = t->data;
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.inp_gate.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->ple_inp_gate_w.host_ptr = t->data;
			L->ple_inp_gate_w.type	   = t->type;
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.proj.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			L->ple_proj_w.host_ptr = t->data;
			L->ple_proj_w.type	   = t->type;
		}
		if (m->arch_info->has_layer_output_scale) {
			t = find_tensor_fmt(g, tname, sizeof(tname), "blk.%d.layer_output_scale.weight", i);
			if (!t) {
				return ERR_FORMAT;
			}
			if (t->type != GGML_TYPE_F32) {
				ERROR("model_load: '%s' must be %s but is %s", tname, ggml_type_name(GGML_TYPE_F32),
					  ggml_type_name(t->type));
				return ERR_FORMAT;
			}
			L->layer_out_scale_w.host_ptr = t->data;
			L->layer_out_scale			  = ((const float *)L->layer_out_scale_w.host_ptr)[0];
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
	m->wrefs_by_layer = xcalloc((size_t)m->n_layers * WIDX_COUNT, sizeof(weight_ref *));
	for (int li = 0; li < m->n_layers; li++) {
		layer_weights *L		  = &m->layers[li];
		weight_ref	 **row		  = &m->wrefs_by_layer[(size_t)li * WIDX_COUNT];
		row[WIDX_TOK_EMBD]		  = (weight_ref *)&m->tok_embd;
		row[WIDX_OUTPUT_NORM]	  = (weight_ref *)&m->output_norm_w;
		row[WIDX_OUTPUT_W]		  = (weight_ref *)&m->output_w;
		row[WIDX_ATTN_NORM]		  = &L->attn_norm_w;
		row[WIDX_WQ]			  = &L->wq;
		row[WIDX_WK]			  = &L->wk;
		row[WIDX_WV]			  = &L->wv;
		row[WIDX_WO]			  = &L->wo;
		row[WIDX_FFN_NORM]		  = &L->ffn_norm_w;
		row[WIDX_GATE]			  = &L->gate_w;
		row[WIDX_UP]			  = &L->up_w;
		row[WIDX_DOWN]			  = &L->down_w;
		row[WIDX_GATE_UP]		  = &L->gate_up_w;
		row[WIDX_POST_ATTN_NORM]  = &L->post_attn_norm_w;
		row[WIDX_POST_FFN_NORM]	  = &L->post_ffn_norm_w;
		row[WIDX_ATTN_Q_NORM]	  = &L->attn_q_norm_w;
		row[WIDX_ATTN_K_NORM]	  = &L->attn_k_norm_w;
		row[WIDX_PLE_POST_NORM]	  = &L->ple_post_norm_w;
		row[WIDX_PLE_INP_GATE]	  = &L->ple_inp_gate_w;
		row[WIDX_PLE_PROJ]		  = &L->ple_proj_w;
		row[WIDX_LAYER_OUT_SCALE] = &L->layer_out_scale_w;
		row[WIDX_ROPE_FREQS]	  = m->rope_freqs_count > 0 ? (weight_ref *)&m->rope_freqs_w : NULL;
		row[WIDX_PER_LAYER_TOK_EMBD]   = (weight_ref *)&m->layer_dims.per_layer_tok_embd;
		row[WIDX_PER_LAYER_MODEL_PROJ] = (weight_ref *)&m->layer_dims.per_layer_model_proj;
		row[WIDX_PER_LAYER_PROJ_NORM]  = (weight_ref *)&m->layer_dims.per_layer_proj_norm_w;
		row[WIDX_FFN_GATE_INP]		   = &L->router_w;
		row[WIDX_EXP_PROBS_BIAS]	   = &L->router_bias;
		row[WIDX_FFN_GATE_INP_S]	   = &L->router_scale_w;
		row[WIDX_FFN_PRE_NORM_2]	   = &L->ffn_pre_norm_2_w;
		row[WIDX_FFN_POST_NORM_1]	   = &L->ffn_post_norm_1_w;
		row[WIDX_FFN_POST_NORM_2]	   = &L->ffn_post_norm_2_w;
		row[WIDX_SHEXP_GATE]		   = &L->shexp_gate_w;
		row[WIDX_SHEXP_UP]			   = &L->shexp_up_w;
		row[WIDX_SHEXP_DOWN]		   = &L->shexp_down_w;
		row[WIDX_MLA_Q_A]			   = &L->q_a_w;
		row[WIDX_MLA_Q_B]			   = &L->q_b_w;
		row[WIDX_MLA_Q_A_NORM]		   = &L->q_a_norm_w;
		row[WIDX_MLA_KV_A]			   = &L->kv_a_w;
		row[WIDX_MLA_K_B]			   = &L->k_b_w;
		row[WIDX_MLA_V_B]			   = &L->v_b_w;
		row[WIDX_MLA_KV_A_NORM]		   = &L->kv_a_norm_w;
		row[WIDX_ATTN_QKV]			   = &L->attn_qkv_w;
		row[WIDX_ATTN_GATE]			   = &L->attn_gate_w;
		row[WIDX_SSM_CONV1D]		   = &L->ssm_conv1d_w;
		row[WIDX_SSM_DT]			   = &L->ssm_dt_b;
		row[WIDX_SSM_A]				   = &L->ssm_a;
		row[WIDX_SSM_BETA]			   = &L->ssm_beta_w;
		row[WIDX_SSM_ALPHA]			   = &L->ssm_alpha_w;
		row[WIDX_SSM_NORM]			   = &L->ssm_norm_w;
		row[WIDX_SSM_OUT]			   = &L->ssm_out_w;
		row[WIDX_SSM_F_A]			   = &L->kda_f_a_w;
		row[WIDX_SSM_F_B]			   = &L->kda_f_b_w;
		row[WIDX_SSM_G_A]			   = &L->kda_g_a_w;
		row[WIDX_SSM_G_B]			   = &L->kda_g_b_w;
		row[WIDX_HC_ATTN_FN]		   = &L->hc_attn_fn_w;
		row[WIDX_HC_FFN_FN]			   = &L->hc_ffn_fn_w;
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
		m->layer_backends	= xcalloc((size_t)m->n_layers, sizeof(backend *));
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
			if (m->wrefs_by_layer) {
				weight_ref **row = &m->wrefs_by_layer[(size_t)i * WIDX_COUNT];
				void		*seen[WIDX_COUNT];
				int			 n_seen = 0;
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
			free_weight_buf(&L->qkv_w.buf);
			xfree(L->qkv_fused_host);
			L->qkv_fused_host = NULL;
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
			xfree(L->shexp_fused_host);
			L->shexp_fused_host = NULL;
			xfree(L->experts);
			L->experts = NULL;
			xfree(L->gate_up_fused_host);
			L->gate_up_fused_host = NULL;
			weight_ref *extra[]	  = {
				&L->hc_attn_norm_w,	  &L->hc_attn_up_w,		&L->hc_attn_down_inject_w,
				&L->hc_ffn_norm_w,	  &L->hc_ffn_up_w,		&L->hc_ffn_down_inject_w,
				&L->ple_key_w,		  &L->ple_value_w,		&L->ple_norm_key_w,
				&L->ple_norm_query_w, &L->ple_norm_conv_w,	&L->ple_conv1d_w,
				&L->indexer_q_proj_w, &L->indexer_k_proj_w, &L->indexer_q_norm_w,
				&L->indexer_k_norm_w,
			};
			for (size_t w = 0; w < ARRAY_LEN(extra); w++)
				free_weight_buf(&extra[w]->buf);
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
	xfree(m->hybrid.recurrent_layers);
	m->hybrid.recurrent_layers = NULL;
	xfree(m->ngram.layers);
	xfree(m->ngram.layer_multipliers);
	xfree(m->ngram.head_offsets);
	xfree(m->ngram.head_vocab_sizes);
	xfree(m->ngram.history);
	xfree(m->ngram.cache_keys);
	xfree(m->ngram.cache_rows);
	memset(&m->ngram, 0, sizeof(m->ngram));
	gguf_free(&m->gctx);
	xfree(m->model_path);
	m->model_path = NULL;
	xfree((char *)m->repack_config);
	m->repack_config = NULL;

	if (m->recipe) {
		recipe_free(m->recipe);
		m->recipe = NULL;
	}
	xfree(m->wrefs_by_layer);
	m->wrefs_by_layer = NULL;
	xfree(m->tensor_data_order);
	m->tensor_data_order   = NULL;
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
		xfree(m->layer_backends);
		m->layer_backends	= NULL;
		m->n_layer_backends = 0;
	}

	xfree(m->kda.swiglu_clamp_exp);
	xfree(m->kda.swiglu_clamp_shexp);

	if (m->owns_backend)
		backend_destroy(m->backend);

	memset(m, 0, sizeof(*m));
}
