#define _GNU_SOURCE
#include "memory.h"
#include "config.h"
#include "kvcache.h"
#include "loader/gguf.h"
#include "log.h"
#include "model.h"
#include "moe/moe_stream.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
	size_t embd;
	size_t attn;
	size_t dense_ffn;
	size_t shexp;
	size_t router;
	size_t total;
} non_expert_breakdown;

struct mem_store {
	backend			 *provider;
	mem_alloc		**allocs;
	int				  n_allocs;
	int				  cap_allocs;
	size_t			  bytes;
	int				  n_members;
	backend			**members;
	mem_role		 *roles;
	mem_store_summary summary;
};

const char *format_size(size_t bytes, char *buf, size_t cap) {
	if (bytes < 1024) {
		snprintf(buf, cap, "%zu B", bytes);
		return buf;
	}
	double		value;
	const char *unit;
	if (bytes < 1024u * 1024u) {
		value = (double)bytes / 1024.0;
		unit  = "KB";
	} else if (bytes < 1024u * 1024u * 1024u) {
		value = (double)bytes / (1024.0 * 1024.0);
		unit  = "MB";
	} else {
		value = (double)bytes / (1024.0 * 1024.0 * 1024.0);
		unit  = "GB";
	}
	snprintf(buf, cap,
			 value < 10.0	 ? "%.2f %s"
			 : value < 100.0 ? "%.1f %s"
							 : "%.0f %s",
			 value, unit);
	return buf;
}

static bool shares_host_memory(const backend *b) {
	return backend_has_cap(b, BCAP_IS_HOST) || backend_has_cap(b, BCAP_UNIFIED_MEMORY);
}

static int compare_discrete(const void *a, const void *b) {
	const backend *x = *(backend *const *)a;
	const backend *y = *(backend *const *)b;
	if (x->priority != y->priority)
		return y->priority - x->priority;
	return x->device_index - y->device_index;
}

static void add_member(mem_pool *p, backend *b) {
	for (int i = 0; i < p->n_members; i++)
		if (p->members[i] == b)
			return;
	p->members[p->n_members++] = b;
}

static bool discrete_identity_match(const backend *a, const backend *b) {
	char ia[64];
	char ib[64];
	if (backend_identity(a, ia, sizeof(ia)) != OK || backend_identity(b, ib, sizeof(ib)) != OK)
		return false;
	return ia[0] && strcmp(ia, ib) == 0;
}

void mem_topology_build(mem_topology *t, backend *const *backends, int n) {
	memset(t, 0, sizeof(*t));
	mem_pool *host = NULL;
	backend	 *discrete[BACKEND_MAX];
	int		  n_discrete = 0;
	for (int i = 0; i < n; i++) {
		if (!backends[i])
			continue;
		if (!shares_host_memory(backends[i])) {
			if (n_discrete < BACKEND_MAX - 1)
				discrete[n_discrete++] = backends[i];
			continue;
		}
		if (!host) {
			host		  = &t->pools[t->n_pools++];
			host->is_host = true;
		}
		add_member(host, backends[i]);
		if (!host->capacity_source || (backend_has_cap(backends[i], BCAP_IS_HOST) &&
									   !backend_has_cap(host->capacity_source, BCAP_IS_HOST)))
			host->capacity_source = backends[i];
	}
	qsort(discrete, (size_t)n_discrete, sizeof(discrete[0]), compare_discrete);
	int pool_of[BACKEND_MAX];
	for (int i = 0; i < n_discrete; i++)
		pool_of[i] = i;
	for (int i = 0; i < n_discrete; i++) {
		for (int j = 0; j < i; j++) {
			if (pool_of[i] != i || !discrete_identity_match(discrete[i], discrete[j]))
				continue;
			int target = pool_of[j];
			for (int k = 0; k < n_discrete; k++)
				if (pool_of[k] == i)
					pool_of[k] = target;
		}
	}
	int reindex[BACKEND_MAX] = {0};
	int n_pools				 = 0;
	for (int i = 0; i < n_discrete; i++) {
		if (pool_of[i] != i)
			continue;
		reindex[i] = n_pools++;
	}
	for (int i = 0; i < n_discrete; i++)
		pool_of[i] = reindex[pool_of[i]];
	for (int p = 0; p < n_pools; p++) {
		mem_pool *pool = &t->pools[t->n_pools++];
		pool->is_host  = false;
		size_t best	   = 0;
		for (int i = 0; i < n_discrete; i++) {
			if (pool_of[i] != p)
				continue;
			add_member(pool, discrete[i]);
			if (!pool->capacity_source || backend_mem_total(discrete[i]) > best) {
				pool->capacity_source = discrete[i];
				best				  = backend_mem_total(discrete[i]);
			}
		}
	}
}

int mem_topology_pool_of(const mem_topology *t, const backend *b) {
	for (int i = 0; i < t->n_pools; i++)
		for (int m = 0; m < t->pools[i].n_members; m++)
			if (t->pools[i].members[m] == b)
				return i;
	return -1;
}

size_t mem_pool_available(const mem_pool *p) {
	return backend_mem_available(p->capacity_source);
}

size_t mem_pool_total(const mem_pool *p) {
	return backend_mem_total(p->capacity_source);
}

size_t mem_topology_host_available(const mem_topology *t) {
	if (t)
		for (int i = 0; i < t->n_pools; i++)
			if (t->pools[i].is_host)
				return backend_mem_available(t->pools[i].capacity_source);
	return backend_mem_available(backend_host());
}

size_t mem_topology_pool_available(const mem_topology *t, const backend *b) {
	int pool = mem_topology_pool_of(t, b);
	if (pool < 0)
		return backend_mem_available(b);
	return mem_pool_available(&t->pools[pool]);
}

size_t mem_topology_available(const mem_topology *t) {
	size_t total = 0;
	for (int i = 0; i < t->n_pools; i++)
		total += mem_pool_available(&t->pools[i]);
	return total;
}

size_t mem_topology_total(const mem_topology *t) {
	size_t total = 0;
	for (int i = 0; i < t->n_pools; i++)
		total += mem_pool_total(&t->pools[i]);
	return total;
}

static size_t calc_embeddings_bytes(const model *m) {
	size_t total = ggml_row_size(m->tok_embd.type, m->dim) * m->vocab_size;
	if (!m->tie_embeddings && m->output_w.host_ptr && !m->skip_output_head)
		total += ggml_row_size(m->output_w.type, m->dim) * m->vocab_size;
	if (m->has_per_layer_embeddings) {
		size_t n_ple = (size_t)m->layer_dims.n_embd_per_layer * (size_t)m->n_layers;
		if (m->arch != ARCH_QWEN4)
			total +=
				ggml_row_size(m->layer_dims.per_layer_tok_embd.type, n_ple) * (size_t)m->vocab_size;
		total += ggml_row_size(m->layer_dims.per_layer_model_proj.type, m->dim) * n_ple;
		total +=
			ggml_row_size(m->layer_dims.per_layer_proj_norm_w.type, m->layer_dims.n_embd_per_layer);
	}
	return total;
}

static size_t calc_ple_bytes(const model *m, int i) {
	if (m->ngram.n_layers == 1 && m->ngram.layers[0] == i) {
		const layer_weights *L	   = &m->layers[i];
		size_t				 hc	   = (size_t)m->kda.hc_count * m->dim;
		size_t				 total = ggml_row_size(L->ple_key_w.type, m->dim) * hc;
		total += ggml_row_size(L->ple_value_w.type, m->dim) * m->dim;
		total += 3 * hc * sizeof(float);
		total += ggml_row_size(L->ple_conv1d_w.type, m->ngram.conv_kernel) * hc;
		return total;
	}
	if (!m->has_per_layer_embeddings)
		return 0;
	const layer_weights *L	   = &m->layers[i];
	size_t				 n_ple = (size_t)m->layer_dims.n_embd_per_layer;
	size_t				 total = ggml_row_size(L->ple_inp_gate_w.type, m->dim) * n_ple;
	total += ggml_row_size(L->ple_proj_w.type, n_ple) * (size_t)m->dim;
	total += ggml_row_size(L->ple_post_norm_w.type, m->dim);
	if (m->arch_info->has_layer_output_scale)
		total += sizeof(float);
	return total;
}

static size_t calc_attn_bytes(const model *m, int i) {
	const layer_weights *L	   = &m->layers[i];
	size_t				 total = 0;
	if (m->arch_info->has_hyper_connections && m->arch == ARCH_QWEN4) {
		size_t hc	 = (size_t)m->kda.hc_count * m->dim;
		size_t hc_lr = (size_t)m->kda.hc_low_rank;
		total += 2 * hc * sizeof(float);
		total += ggml_row_size(L->hc_attn_up_w.type, hc_lr) * hc;
		total += ggml_row_size(L->hc_ffn_up_w.type, hc_lr) * hc;
		total +=
			ggml_row_size(L->hc_attn_down_inject_w.type, hc) * (hc_lr + (size_t)m->kda.hc_count);
		total +=
			ggml_row_size(L->hc_ffn_down_inject_w.type, hc) * (hc_lr + (size_t)m->kda.hc_count);
	}
	if (m->arch == ARCH_QWEN4 && model_layer_is_recurrent(m, i)) {
		total += ggml_row_size(L->attn_qkv_w.type, m->dim) *
				 ((size_t)m->hybrid.conv_dim + m->hybrid.value_dim);
		total += ggml_row_size(L->ssm_out_w.type, m->hybrid.value_dim) * m->dim;
	} else if (m->arch_info->is_kda && model_layer_is_recurrent(m, i)) {
		const size_t d_inner = (size_t)m->hybrid.value_dim;
		total += 3 * ggml_row_size(L->wq.type, m->dim) * d_inner;
		total += ggml_row_size(L->wo.type, d_inner) * m->dim;
		total += 2 * ggml_row_size(L->kda_f_a_w.type, m->dim) * m->kda.head_dim;
		total += 2 * ggml_row_size(L->kda_f_b_w.type, m->kda.head_dim) * d_inner;
	} else if (m->arch_info->is_mla) {
		total += ggml_row_size(L->q_a_w.type, m->dim) * m->mla.q_lora;
		total += ggml_row_size(L->q_b_w.type, m->mla.q_lora) * (m->n_heads * m->mla.qk_head);
		total += m->mla.q_lora * sizeof(float);
		total += ggml_row_size(L->kv_a_w.type, m->dim) * (m->mla.kv_lora + m->mla.qk_rope);
		total += ggml_row_size(L->k_b_w.type, m->mla.qk_nope * m->mla.kv_lora) * m->n_heads;
		total += ggml_row_size(L->v_b_w.type, m->mla.kv_lora * m->mla.v_head) * m->n_heads;
		total += m->mla.kv_lora * sizeof(float);
		int wo_in = m->n_heads * m->mla.v_head;
		total += ggml_row_size(L->wo.type, wo_in) * m->dim;
	} else {
		int head_dim = m->layers[i].head_dim;
		int q_out	 = m->n_heads * head_dim;
		int kv_out	 = m->layers[i].n_kv_heads * head_dim;
		total += ggml_row_size(L->wq.type, m->dim) * q_out;
		total += ggml_row_size(L->wk.type, m->dim) * kv_out;
		if (m->layers[i].has_own_v)
			total += ggml_row_size(L->wv.type, m->dim) * kv_out;
		total += ggml_row_size(L->wo.type, q_out) * m->dim;
	}
	total += m->dim * sizeof(float) * 4;
	return total;
}

static size_t calc_dense_ffn_bytes(const model *m, int i) {
	const layer_weights *L = &m->layers[i];
	if (L->is_moe_layer && !m->arch_info->uses_moe_shared_dense_ffn)
		return 0;
	int	   inter = m->layers[i].intermediate;
	size_t total = 0;
	total += ggml_row_size(L->gate_w.type, m->dim) * inter;
	total += ggml_row_size(L->up_w.type, m->dim) * inter;
	total += ggml_row_size(L->down_w.type, inter) * m->dim;
	return total;
}

static size_t calc_shared_expert_bytes(const model *m, int i) {
	const layer_weights *L = &m->layers[i];
	if (!L->is_moe_layer || m->moe.n_shared_experts <= 0)
		return 0;
	int	   sh	 = m->moe.moe_intermediate * m->moe.n_shared_experts;
	size_t total = 0;
	total += ggml_row_size(L->shexp_gate_w.type, m->dim) * sh;
	total += ggml_row_size(L->shexp_up_w.type, m->dim) * sh;
	total += ggml_row_size(L->shexp_down_w.type, sh) * m->dim;
	return total;
}

static size_t calc_router_bytes(const model *m, int i) {
	if (!m->layers[i].is_moe_layer)
		return 0;
	return m->dim * m->moe.n_experts * sizeof(float);
}

static size_t calc_per_expert_size(const model *m) {
	if (m->n_layers == 0)
		return 0;
	int first_moe = m->moe.first_dense_layer;
	if (first_moe < 0 || first_moe >= m->n_layers)
		first_moe = 0;
	return moe_calc_expert_bytes(m, first_moe, 0).total;
}

int model_kv_layer_pos_cap(const model *m, int n_ctx, int kv_layer) {
	if (kv_layer < 0 || kv_layer >= m->n_layers)
		return n_ctx;
	if (m->sliding_window <= 0 || !model_layer_is_sliding(m, kv_layer))
		return n_ctx;
	long w	   = m->sliding_window;
	long slack = w / 4;
	if (slack < 8)
		slack = 8;
	long cap = w + slack;
	return cap >= (long)n_ctx ? n_ctx : (int)cap;
}

size_t model_kv_slot_bytes(const model *m, int n_ctx, kv_quant_type kv_quant, int compacted,
						   int slot) {
	int kv_heads = model_layer_kv_heads(m, slot);
	if (!m->arch_info->has_variable_layer_dims && m->layer_dims.n_kv_heads_per_layer &&
		slot < m->n_layers)
		kv_heads = m->layer_dims.n_kv_heads_per_layer[slot] > 0
					   ? m->layer_dims.n_kv_heads_per_layer[slot]
					   : 0;
	int hdim = model_layer_head_dim(m, slot);
	int pcap = compacted ? model_kv_layer_pos_cap(m, n_ctx, slot) : n_ctx;
	if (kv_quant == KV_QUANT_Q8_0) {
		size_t n_blocks = ((size_t)hdim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
		return (size_t)kv_heads * n_blocks * KV_Q8_0_BLOCK_BYTES * (size_t)pcap * 2;
	}
	return (size_t)kv_heads * (size_t)hdim * (size_t)pcap * sizeof(uint16_t) * 2;
}

static size_t model_kda_state_bytes(const model *m, int n_ctx) {
	const size_t conv_floats =
		(size_t)m->hybrid.conv_channels * (size_t)(m->hybrid.conv_kernel - 1);
	const size_t recurrent_floats = (size_t)m->hybrid.n_value_heads * (size_t)m->hybrid.state_size *
									(size_t)m->hybrid.value_head_dim;
	const size_t latent_floats	  = (size_t)n_ctx * (size_t)m->mla.kv_lora;
	size_t		 total			  = 0;
	for (int i = 0; i < m->n_layers; i++)
		total += (model_layer_is_recurrent(m, i) ? conv_floats + recurrent_floats : latent_floats) *
				 sizeof(float);
	return total;
}

static size_t model_gdn_state_bytes(const model *m) {
	const size_t conv_floats = (size_t)m->hybrid.conv_dim * (size_t)(m->hybrid.conv_kernel - 1);
	const size_t recurrent_floats = (size_t)m->hybrid.n_value_heads * (size_t)m->hybrid.state_size *
									(size_t)m->hybrid.value_head_dim;
	size_t		 total			  = 0;
	for (int i = 0; i < m->n_layers; i++)
		if (model_layer_is_recurrent(m, i))
			total += (conv_floats + recurrent_floats) * sizeof(float);
	return total;
}

size_t model_kv_cache_bytes_quant(const model *m, int n_ctx, kv_quant_type kv_quant,
								  int compacted) {
	if (m->full_sequence)
		return 0;
	size_t kv_cache = 0;
	if (m->arch_info->is_kda)
		return model_kda_state_bytes(m, n_ctx);
	if (m->arch_info->is_mla) {
		kv_cache = ((size_t)m->mla.kv_lora + (size_t)m->mla.qk_rope) * (size_t)n_ctx *
				   (size_t)m->n_layers * sizeof(float);
		return kv_cache;
	}
	if (m->arch_info->is_hybrid_recurrent && !m->arch_info->hybrid_shortconv && m->backend &&
		m->backend->gated_delta_net)
		kv_cache += model_gdn_state_bytes(m);
	if (m->qsa.n_heads > 0) {
		int	   n_pool = (n_ctx + m->qsa.kpool - 1) / m->qsa.kpool;
		size_t per_kv =
			(size_t)n_ctx * (size_t)m->n_kv_heads * (size_t)m->head_dim * 2 * sizeof(float);
		size_t per_idx = (size_t)n_pool * (size_t)m->qsa.head_dim * sizeof(float) +
						 (size_t)m->qsa.kpool * (size_t)m->qsa.head_dim * sizeof(float);
		for (int i = 0; i < m->n_layers; i++)
			if (!model_layer_is_recurrent(m, i))
				kv_cache += per_kv + per_idx;
	}
	int n_kv_layers =
		m->layer_dims.n_layer_kv_from_start > 0 ? m->layer_dims.n_layer_kv_from_start : m->n_layers;
	if (n_kv_layers > m->n_layers)
		n_kv_layers = m->n_layers;
	for (int i = 0; i < n_kv_layers; i++)
		kv_cache += model_kv_slot_bytes(m, n_ctx, kv_quant, compacted, i);
	return kv_cache;
}

static int moe_layer_count(const model *m) {
	int n_layers = m->n_layers - m->moe.first_dense_layer;
	return n_layers < 0 ? 0 : n_layers;
}

static int moe_cache_cap(const model *m, const config *cfg) {
	int cache_cap = cfg->moe_cache_cap > 0 ? cfg->moe_cache_cap : MOE_DEFAULT_CACHE_CAP;
	if (cache_cap > 1024)
		cache_cap = 1024;
	if (cache_cap > m->moe.n_experts)
		cache_cap = m->moe.n_experts;
	return cache_cap;
}

static int moe_pinned_count(const config *cfg) {
	int n = MAX(cfg->moe_pin, 0);
	if (cfg->moe_pin_list && cfg->moe_pin_list[0]) {
		int listed = 1;
		for (const char *p = cfg->moe_pin_list; *p; p++)
			if (*p == ',')
				listed++;
		n = MAX(n, listed);
	}
	return n;
}

static non_expert_breakdown calc_non_expert_breakdown(const model *m) {
	non_expert_breakdown b = {0};
	if (m->full_sequence) {
		for (size_t i = 0; i < m->gctx.n_tensors; i++) {
			const gguf_tensor *t = &m->gctx.tensors[i];
			if (gguf_tensor_layer_index(t->name) < 0)
				b.embd += t->byte_size;
			else if (strstr(t->name, ".ffn_"))
				b.dense_ffn += t->byte_size;
			else
				b.attn += t->byte_size;
		}
		b.total = b.embd + b.attn + b.dense_ffn;
		return b;
	}
	b.embd = calc_embeddings_bytes(m);
	for (int i = 0; i < m->n_layers; i++) {
		b.attn += calc_attn_bytes(m, i);
		b.dense_ffn += calc_dense_ffn_bytes(m, i);
		b.shexp += calc_shared_expert_bytes(m, i);
		b.router += calc_router_bytes(m, i);
		b.embd += calc_ple_bytes(m, i);
	}
	b.total = b.embd + m->dim * sizeof(float) + b.attn + b.dense_ffn + b.shexp + b.router;
	return b;
}

static size_t calc_non_expert_bytes(const model *m) {
	if (m->mem_estimates_valid)
		return m->mem_non_expert_bytes;
	return calc_non_expert_breakdown(m).total;
}

static size_t model_cached_per_expert_size(const model *m) {
	if (m->mem_estimates_valid)
		return m->mem_per_expert_bytes;
	return calc_per_expert_size(m);
}

void model_mem_estimates_ensure(model *m) {
	if (m->mem_estimates_valid)
		return;
	m->mem_non_expert_bytes = calc_non_expert_breakdown(m).total;
	m->mem_per_expert_bytes = calc_per_expert_size(m);
	m->mem_estimates_valid	= true;
}

size_t model_device_weight_bytes(const model *m, const backend *b) {
	if (m->mem_store && b == m->backend)
		return mem_store_bytes(m->mem_store);
	size_t total = 0;
	if (m->full_sequence) {
		for (size_t i = 0; i < m->gctx.n_tensors; i++) {
			const gguf_tensor *t	 = &m->gctx.tensors[i];
			int				   li	 = gguf_tensor_layer_index(t->name);
			backend			  *owner = li < 0 ? m->backend : model_layer_backend(m, li);
			if (owner == b)
				total += t->byte_size;
		}
		return total;
	}
	for (int i = 0; i < m->n_layers; i++) {
		if (model_layer_backend(m, i) != b)
			continue;
		total += calc_attn_bytes(m, i) + calc_dense_ffn_bytes(m, i) +
				 calc_shared_expert_bytes(m, i) + calc_router_bytes(m, i);
	}
	if (b == m->backend)
		total += calc_embeddings_bytes(m) + m->dim * sizeof(float);
	return total;
}

static size_t model_total_weight_bytes(const model *m) {
	size_t non_expert	= calc_non_expert_bytes(m);
	size_t per_expert	= model_cached_per_expert_size(m);
	int	   n_layers		= moe_layer_count(m);
	size_t total_expert = per_expert * (size_t)m->moe.n_experts * (size_t)n_layers;
	return non_expert + total_expert;
}

static int hcs_expert_slots(const model *m, const config *cfg, int *primary_slots) {
	int	 n_experts	  = m->moe.n_experts;
	bool primary_host = cfg->device && backend_device_is_host(cfg->device);
	int	 total		  = 0;
	int	 on_primary	  = 0;
	int	 assigned	  = 0;
	for (int i = 0; i < cfg->n_expert_devices; i++) {
		int cnt = MIN(MAX(cfg->expert_counts[i], 0), n_experts - assigned);
		assigned += cnt;
		total += cnt;
		bool is_host = backend_device_is_host(cfg->expert_devices[i]);
		if (is_host ? primary_host
					: (cfg->device && strcmp(cfg->expert_devices[i], cfg->device) == 0))
			on_primary += cnt;
	}
	if (primary_slots)
		*primary_slots = on_primary;
	return MIN(total, n_experts);
}

static size_t hcs_pending_expert_bytes(const model *m, const config *cfg) {
	size_t per_expert	= model_cached_per_expert_size(m);
	int	   n_layers		= moe_layer_count(m);
	int	   n_experts	= m->moe.n_experts;
	bool   primary_host = cfg->device && backend_device_is_host(cfg->device);
	int	   on_primary	= 0;
	hcs_expert_slots(m, cfg, &on_primary);
	if (primary_host && on_primary <= 0) {
		if (cfg->moe_stream)
			on_primary = MIN(n_experts, MOE_DEFAULT_CACHE_CAP);
		else
			on_primary = n_experts;
	}
	if (on_primary > n_experts)
		on_primary = n_experts;
	return per_expert * (size_t)on_primary * (size_t)n_layers;
}

static size_t moe_expert_report_bytes(const model *m, const config *cfg) {
	if (!m->arch_info->is_moe)
		return 0;
	size_t per_expert = model_cached_per_expert_size(m);
	int	   n_layers	  = moe_layer_count(m);
	int	   n_experts  = m->moe.n_experts;
	int	   slots;
	if (cfg->n_expert_devices > 0)
		slots = hcs_expert_slots(m, cfg, NULL);
	else if (cfg->moe_stream)
		slots = moe_cache_cap(m, cfg) + moe_pinned_count(cfg);
	else
		slots = n_experts;
	if (slots > n_experts)
		slots = n_experts;
	if (slots < 0)
		slots = 0;
	return per_expert * (size_t)slots * (size_t)n_layers;
}

uint32_t model_ngram_cache_cap(const model *m, const config *cfg) {
	if (!m || m->ngram.n_heads <= 0 || m->ngram.head_dim <= 0)
		return 0;
	size_t row_len = (size_t)m->ngram.head_dim * sizeof(float);
	if (row_len == 0)
		return 0;
	int cache_mb = cfg ? cfg->ngram_cache_mb : 0;
	if (cache_mb <= 0)
		return 0;
	size_t cap = ((size_t)cache_mb << 20) / row_len;
	if (cap < 1024)
		cap = 1024;
	if (cap > (size_t)1 << 20)
		cap = (size_t)1 << 20;
	if (m->ngram.total_rows && cap > m->ngram.total_rows)
		cap = m->ngram.total_rows;
	return (uint32_t)cap;
}

static const gguf_tensor *ngram_table_tensor(const model *m) {
	return gguf_find_tensor(&m->gctx, "per_layer_token_embd.weight");
}

static status_code ngram_table_load(model *m) {
	const gguf_tensor *t = ngram_table_tensor(m);
	if (!t)
		return ERR_FORMAT;
	uint8_t *table = xmalloc(t->byte_size);
	if (!table)
		return ERR_OUT_OF_MEMORY;
	status_code st = gguf_tensor_read_rows(&m->gctx, t, 0, t->byte_size, 1, table);
	if (st != OK) {
		xfree(table);
		return st;
	}
	m->ngram.table		 = table;
	m->ngram.cache_ready = 1;
	return OK;
}

size_t model_ngram_cache_bytes(const model *m, const config *cfg) {
	if (!m || m->ngram.n_heads <= 0 || m->ngram.head_dim <= 0)
		return 0;
	if (!cfg || cfg->ngram_cache_mb <= 0) {
		const gguf_tensor *t = ngram_table_tensor(m);
		return t ? t->byte_size : 0;
	}
	uint32_t cap;
	if (m->ngram.cache_ready) {
		if (!m->ngram.cache_keys || !m->ngram.cache_rows)
			return 0;
		cap = m->ngram.cache_cap;
	} else {
		cap = model_ngram_cache_cap(m, cfg);
	}
	if (cap == 0)
		return 0;
	size_t row_len = (size_t)m->ngram.head_dim * sizeof(float);
	return (size_t)cap * (sizeof(uint32_t) + row_len);
}

status_code model_ngram_cache_init(model *m) {
	if (!m || m->ngram.n_heads <= 0 || m->ngram.cache_ready)
		return OK;
	if (config_get()->ngram_cache_mb <= 0)
		return ngram_table_load(m);
	size_t	 row_len = (size_t)m->ngram.head_dim * sizeof(float);
	uint32_t cap	 = model_ngram_cache_cap(m, config_get());
	if (cap == 0 || row_len == 0) {
		m->ngram.cache_ready = 1;
		return OK;
	}
	m->ngram.cache_keys = xnew(uint32_t, (size_t)cap);
	m->ngram.cache_rows = xmalloc((size_t)cap * row_len);
	if (!m->ngram.cache_keys || !m->ngram.cache_rows) {
		xfree(m->ngram.cache_keys);
		xfree(m->ngram.cache_rows);
		m->ngram.cache_keys = NULL;
		m->ngram.cache_rows = NULL;
		m->ngram.cache_cap	= 0;
		return ERR_OUT_OF_MEMORY;
	}
	memset(m->ngram.cache_keys, 0xFF, (size_t)cap * sizeof(uint32_t));
	m->ngram.cache_cap	 = cap;
	m->ngram.cache_ready = 1;
	return OK;
}

size_t model_pending_weight_bytes(const model *m, const config *cfg) {
	size_t total;
	if (m->arch_info->is_moe && cfg->n_expert_devices > 0)
		total = hcs_pending_expert_bytes(m, cfg);
	else if (!m->arch_info->is_moe)
		total = cfg->use_mmap ? model_device_weight_bytes(m, m->backend) : 0;
	else {
		int full_resident = !cfg->use_mmap && cfg->moe_stream == 0;
		if (full_resident) {
			total = cfg->use_mmap ? model_total_weight_bytes(m) : 0;
		} else {
			size_t per_expert = model_cached_per_expert_size(m);
			int	   n_layers	  = moe_layer_count(m);
			int	   cache_cap  = moe_cache_cap(m, cfg) + moe_pinned_count(cfg);
			if (cache_cap > m->moe.n_experts)
				cache_cap = m->moe.n_experts;
			total = per_expert * (size_t)cache_cap * (size_t)n_layers;
		}
	}
	return total + model_ngram_cache_bytes(m, cfg);
}

static void format_pool_users(const mem_pool *p, char *out, size_t cap) {
	size_t len = 0;
	out[0]	   = '\0';
	for (int i = 0; i < p->n_members && len < cap; i++) {
		char name[BACKEND_DEVICE_NAME_MAX];
		backend_format_device(p->members[i]->name, p->members[i]->device_index, name, sizeof(name));
		len += (size_t)snprintf(out + len, cap - len, "%s%s", i ? ", " : "", name);
	}
}

static void log_pools(const mem_topology *t) {
	char   pool_names[BACKEND_MAX * 8];
	size_t names_len = 0;
	pool_names[0]	 = '\0';
	for (int i = 0; i < t->n_pools; i++) {
		char users[256];
		char size[32];
		format_pool_users(&t->pools[i], users, sizeof(users));
		log_tag_c("\x1b[35m", "MEM", "pool%d: %s | Users: %s", i,
				  format_size(mem_pool_available(&t->pools[i]), size, sizeof(size)), users);
		names_len += (size_t)snprintf(pool_names + names_len, sizeof(pool_names) - names_len,
									  "%spool%d", i ? ", " : "", i);
	}
	char size[32];
	log_tag_c("\x1b[35m", "MEM", "Available memory: %s (%s)",
			  format_size(mem_topology_available(t), size, sizeof(size)), pool_names);
}

void report_memory(const model *m, const mem_topology *t, backend *kv_backend, int n_ctx,
				   kv_quant_type kv_quant, const memory_usage *usage) {
	if (n_ctx <= 0 || n_ctx > m->n_ctx)
		n_ctx = m->n_ctx;

	non_expert_breakdown bd			   = calc_non_expert_breakdown(m);
	size_t				 expert_total  = moe_expert_report_bytes(m, config_get());
	size_t				 lane_weights  = usage ? usage->lane_weights : 0;
	size_t				 weights_total = bd.total + expert_total + lane_weights;
	if (usage && usage->store.bytes + lane_weights > weights_total)
		weights_total = usage->store.bytes + lane_weights;
	size_t kv_cache = usage && usage->kv_cache
						  ? usage->kv_cache
						  : model_kv_cache_bytes_quant(
								m, n_ctx, kv_quant, backend_has_cap(kv_backend, BCAP_KV_POS_CAP));
	size_t other	= mem_account_bytes(MEM_ALLOC_OTHER);
	if (usage && usage->scratch > other)
		other = usage->scratch;
	size_t ngram_cache	   = model_ngram_cache_bytes(m, config_get());
	size_t categories	   = bd.embd + bd.attn + bd.dense_ffn + bd.shexp + bd.router;
	size_t norm_misc	   = bd.total > categories ? bd.total - categories : 0;
	size_t layout_base	   = bd.total + expert_total + lane_weights;
	size_t layout_overhead = weights_total > layout_base ? weights_total - layout_base : 0;
	bool   shared		   = usage && usage->store.bytes > 0 && usage->lane_weights == 0;

	log_pools(t);
	if (usage && usage->store.provider)
		log_tag_c("\x1b[35m", "MEM", "Weight provider: %s (%d/%d devices)", usage->store.provider,
				  usage->store.covered, usage->store.total);
	bool   moe	   = m->arch_info->is_moe;
	size_t weights = weights_total;
	char   sz[32];

	if (shared)
		log_tag_c("\x1b[35m", "MEM", "Model weights: %s (shared)",
				  format_size(weights, sz, sizeof(sz)));
	else if (moe) {
		log_tag_c("\x1b[35m", "MEM", "Dense weights: %s", format_size(bd.total, sz, sizeof(sz)));
		log_tag_c("\x1b[35m", "MEM", "Expert cache: %s", format_size(expert_total, sz, sizeof(sz)));
	} else
		log_tag_c("\x1b[35m", "MEM", "Model weights: %s", format_size(weights, sz, sizeof(sz)));

	log_tag_c("\x1b[35m", "MEM", "KV cache: %s", format_size(kv_cache, sz, sizeof(sz)));
	if (ngram_cache > 0)
		log_tag_c("\x1b[35m", "MEM", "N-gram cache: %s", format_size(ngram_cache, sz, sizeof(sz)));
	log_tag_c("\x1b[35m", "MEM", "Other: %s", format_size(other, sz, sizeof(sz)));
	log_tag_c("\x1b[35m", "MEM", "Total: %s",
			  format_size(weights + kv_cache + ngram_cache + other, sz, sizeof(sz)));

	if (LOG_DEBUG >= log_get_level()) {
		if (bd.embd > 0)
			DEBUG("  Embeddings: %s", format_size(bd.embd, sz, sizeof(sz)));
		if (bd.attn > 0)
			DEBUG("  Attention: %s", format_size(bd.attn, sz, sizeof(sz)));
		if (bd.dense_ffn > 0)
			DEBUG("  Feed-forward: %s", format_size(bd.dense_ffn, sz, sizeof(sz)));
		if (bd.shexp > 0)
			DEBUG("  Shared experts: %s", format_size(bd.shexp, sz, sizeof(sz)));
		if (bd.router > 0)
			DEBUG("  MoE routers: %s", format_size(bd.router, sz, sizeof(sz)));
		if (norm_misc > 0)
			DEBUG("  Norms / misc: %s", format_size(norm_misc, sz, sizeof(sz)));
		if (layout_overhead > 0)
			DEBUG("  Repack / padding: %s", format_size(layout_overhead, sz, sizeof(sz)));
		if (usage && usage->lane_weights > 0)
			DEBUG("  Lane weight copies: %s", format_size(usage->lane_weights, sz, sizeof(sz)));
		if (other > 0)
			DEBUG("  Other allocations: %s", format_size(other, sz, sizeof(sz)));
	}
}
#define MEM_SHARE_BITS (BACKEND_MEM_HOST_PTR | BACKEND_MEM_DMA_BUF | BACKEND_MEM_OPAQUE)

static mem_role mem_role_for(const backend *provider, const backend *be) {
	if (!provider || !be)
		return MEM_ROLE_NONE;
	if (be == provider)
		return MEM_ROLE_SHARED;
	uint32_t share = provider->mem.alloc & MEM_SHARE_BITS;
	if (be->buffer_view_shared && (be->mem.access & share))
		return MEM_ROLE_SHARED;
	if (be->buffer_view_shared && (be->mem.stage & share))
		return MEM_ROLE_STAGED;
	return MEM_ROLE_PRIVATE;
}

static int mem_store_add_member(backend **members, int n_members, backend *be) {
	for (int i = 0; i < n_members; i++)
		if (members[i] == be)
			return n_members;
	members[n_members] = be;
	return n_members + 1;
}

status_code mem_store_open(mem_store **out, backend *const *members, int n_members) {
	*out = NULL;
	if (n_members < 2)
		return OK;

	backend **unique   = xmalloc((size_t)n_members * sizeof(*unique));
	int		  n_unique = 0;
	for (int i = 0; i < n_members; i++)
		if (members[i])
			n_unique = mem_store_add_member(unique, n_unique, members[i]);
	if (n_unique < 2) {
		xfree(unique);
		return OK;
	}

	backend *provider = NULL;
	int		 best	  = 0;
	for (int i = 0; i < n_unique; i++) {
		backend *cand = unique[i];
		if (!cand->buffer_alloc_shared || !(cand->mem.alloc & BACKEND_MEM_HOST_PTR))
			continue;
		int count  = 0;
		int shared = 0;
		for (int j = 0; j < n_unique; j++) {
			mem_role role = mem_role_for(cand, unique[j]);
			if (role == MEM_ROLE_SHARED) {
				shared++;
				count++;
			} else if (role == MEM_ROLE_STAGED)
				count++;
		}
		if (count < 2)
			continue;
		int score = count * 256 + shared * 16 + cand->priority;
		if (!provider || score > best) {
			provider = cand;
			best	 = score;
		}
	}
	if (!provider) {
		xfree(unique);
		return OK;
	}

	mem_store *s		= xcalloc(1, sizeof(*s));
	s->provider			= provider;
	s->members			= unique;
	s->roles			= xcalloc((size_t)n_unique, sizeof(*s->roles));
	s->n_members		= n_unique;
	s->summary.provider = provider->name;
	s->summary.total	= n_unique;
	for (int i = 0; i < n_unique; i++) {
		mem_role role = mem_role_for(provider, s->members[i]);
		s->roles[i]	  = role;
		if (role == MEM_ROLE_SHARED || role == MEM_ROLE_STAGED)
			s->summary.covered++;
	}
	DEBUG("shared weight store: provider '%s' for %d/%d device(s)", provider->name,
		  s->summary.covered, s->summary.total);
	*out = s;
	return OK;
}

mem_role mem_store_role_of(const mem_store *s, const backend *be) {
	if (!s || !be)
		return MEM_ROLE_NONE;
	for (int i = 0; i < s->n_members; i++)
		if (s->members[i] == be)
			return s->roles[i];
	return MEM_ROLE_NONE;
}

const char *mem_role_label(mem_role role) {
	switch (role) {
	case MEM_ROLE_SHARED:
		return "shared weights";
	case MEM_ROLE_STAGED:
		return "staged weights";
	default:
		return "private weights";
	}
}

void mem_store_summary_get(const mem_store *s, mem_store_summary *out) {
	if (!out)
		return;
	*out = s ? s->summary : (mem_store_summary){0};
	if (s)
		out->bytes = s->bytes;
}

status_code mem_store_alloc(mem_store *s, size_t size, mem_alloc **out, void **host) {
	*out  = NULL;
	*host = NULL;
	if (!s || !size)
		return ERR_INVALID_ARG;

	mem_alloc *a   = xcalloc(1, sizeof(*a));
	a->store	   = s;
	a->provider	   = s->provider;
	status_code rc = s->provider->buffer_alloc_shared(s->provider, size, &a->base, &a->host);
	if (rc != OK || !a->host) {
		xfree(a);
		return rc == OK ? ERR_UNSUPPORTED : rc;
	}
	a->size = size;

	arr_reserve((void **)&s->allocs, s->n_allocs, &s->cap_allocs, sizeof(*s->allocs));
	s->allocs[s->n_allocs++] = a;
	s->bytes += size;
	*out  = a;
	*host = a->host;
	return OK;
}

status_code mem_store_view(mem_store *s, const mem_alloc *a, size_t off, size_t size, backend *be,
						   buffer *out) {
	mem_role role = mem_store_role_of(s, be);
	if (role != MEM_ROLE_SHARED && role != MEM_ROLE_STAGED)
		return ERR_UNSUPPORTED;
	if (!a || a->store != s || !be->buffer_view_shared)
		return ERR_UNSUPPORTED;
	if (off > a->size || size > a->size - off)
		return ERR_INVALID_ARG;
	return be->buffer_view_shared(be, a, off, size, out);
}

size_t mem_store_bytes(const mem_store *s) {
	return s ? s->bytes : 0;
}

status_code mem_store_flush(mem_store *s) {
	if (!s || !s->provider->buffer_flush_shared)
		return OK;
	for (int i = 0; i < s->n_allocs; i++) {
		status_code rc = s->provider->buffer_flush_shared(s->provider, &s->allocs[i]->base);
		if (rc != OK)
			return rc;
	}
	return OK;
}

void mem_store_release_alloc(mem_store *s, mem_alloc *a) {
	if (!s || !a)
		return;
	for (int i = 0; i < s->n_allocs; i++) {
		if (s->allocs[i] != a)
			continue;
		s->allocs[i] = s->allocs[--s->n_allocs];
		s->bytes -= a->size;
		break;
	}
	if (a->base.handle && a->provider->buffer_free)
		a->provider->buffer_free(a->provider, &a->base);
	xfree(a);
}

void mem_store_free(mem_store *s) {
	if (!s)
		return;
	for (int i = 0; i < s->n_allocs; i++) {
		mem_alloc *a = s->allocs[i];
		if (a->base.handle && a->provider->buffer_free)
			a->provider->buffer_free(a->provider, &a->base);
		xfree(a);
	}
	xfree(s->allocs);
	xfree(s->members);
	xfree(s->roles);
	xfree(s);
}
