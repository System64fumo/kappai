#include "kvcache.h"
#include "log.h"
#include "memory.h"
#include "recipe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int kvcache_layer_kv_heads(const model *m, int layer);

static inline bool kvcache_backend_is_primary_or_host(const model *m, const backend *be) {
	return be == m->backend || backend_has_cap((backend *)be, BCAP_IS_HOST);
}

static inline int kvcache_kv_heads_stride(const kvcache *c, const model *m, int layer,
										  const backend *be) {
	if (be && (m->arch_info->has_variable_layer_dims || m->arch_info->is_hybrid_recurrent) &&
		kvcache_backend_is_primary_or_host(m, be))
		return kvcache_layer_kv_heads(m, layer);
	return c->n_kv_heads_max;
}

static int kvcache_device_of(const kvcache *c, const backend *b) {
	if (b == c->backend)
		return 0;
	for (int i = 0; i < c->n_mirrors; i++)
		if (c->mirror[i].be == b)
			return i + 1;
	return -1;
}

int kvcache_layer_device(const kvcache *c, const model *m, int layer) {
	backend *lb = c->backend;
	if (m && layer >= 0 && layer < m->n_layer_backends && m->layer_backends[layer])
		lb = m->layer_backends[layer];
	return kvcache_device_of(c, lb);
}

static int kvcache_device_view(const kvcache *c, int dev, int layer, buffer **k, buffer **v,
							   int *slot) {
	if (dev <= 0) {
		*k		   = (buffer *)&c->k;
		*v		   = (buffer *)&c->v;
		int mapped = (c->primary_remap && layer >= 0 && layer < c->n_primary_remap)
						 ? c->primary_remap[layer]
						 : layer;
		*slot	   = mapped >= 0 ? mapped : layer;
		return mapped >= 0 ? 0 : -1;
	}
	const kv_mirror *mir	= &c->mirror[dev - 1];
	int				 mapped = (layer >= 0 && layer < mir->n_remap) ? mir->remap[layer] : -1;
	*k						= (buffer *)&mir->k;
	*v						= (buffer *)&mir->v;
	*slot					= mapped >= 0 ? mapped : layer;
	return mapped >= 0 ? 0 : -1;
}

void kvcache_attn_view(const kvcache *c, const model *m, int exec_layer, int kv_layer, buffer **k,
					   buffer **v, int *slot) {
	int dev = kvcache_layer_device(c, m, exec_layer);
	kvcache_device_view(c, dev, kv_layer, k, v, slot);
}

int kvcache_device_count(const kvcache *c) {
	return 1 + c->n_mirrors;
}

backend *kvcache_device_backend(const kvcache *c, int dev) {
	return dev <= 0 ? c->backend : c->mirror[dev - 1].be;
}

int kvcache_device_slots(const kvcache *c, int dev) {
	if (dev > 0)
		return c->mirror[dev - 1].n_slots;
	return c->primary_remap ? c->n_primary_slots : c->n_kv_layers;
}

size_t kvcache_device_bytes(const kvcache *c, const model *m, int dev) {
	if (c->is_mla || c->hybrid)
		return 0;
	backend *be		   = kvcache_device_backend(c, dev);
	int		 compacted = backend_has_cap(be, BCAP_KV_POS_CAP);
	size_t	 total	   = 0;
	for (int i = 0; i < c->n_kv_layers; i++) {
		int present = dev > 0 ? (c->slot_devices ? (c->slot_devices[i] >> dev) & 1u : 0)
							  : (!c->slot_devices || (c->slot_devices[i] & 1u));
		if (present)
			total += model_kv_slot_bytes(m, c->n_ctx, c->kv_quant, compacted, i);
	}
	return total;
}

static status_code kvcache_ensure_transfer_buf(kvcache *c, size_t need_floats);

static status_code kvcache_map_slots(kvcache *c, const model *m);
static status_code kvcache_alloc_slots(kvcache *c, const model *m, int dev, backend *be, buffer *k,
									   buffer *v, int **remap_out, int *n_slots_out);
static status_code kvcache_alloc_mla_buffer(kvcache *c, const model *m, backend *be, int n_layers,
											buffer *kv);
static status_code kvcache_alloc_primary_slots(kvcache *c, const model *m, backend *be, bool *held);

static status_code kvcache_alloc_layer_state(backend *be, buffer *out, size_t floats) {
	if (floats == 0)
		return OK;
	return buffer_alloc_f32(be, floats, out);
}

static int kvcache_layer_kv_heads(const model *m, int layer) {
	if (!m->arch_info->has_variable_layer_dims && m->layer_dims.n_kv_heads_per_layer &&
		layer < m->n_layers)
		return m->layer_dims.n_kv_heads_per_layer[layer] > 0
				   ? m->layer_dims.n_kv_heads_per_layer[layer]
				   : 0;
	return model_layer_kv_heads(m, layer);
}

static status_code kvcache_alloc_layer_state_bufs(kvcache_hybrid *q, const model *m,
												  int (*layer_wants)(const model *, int)) {
	const size_t n = (size_t)m->n_layers;
	q->conv_buf	   = xnew0(buffer, n);
	q->state_buf   = xnew0(buffer, n);
	q->latent_buf  = xnew0(buffer, n);
	for (int li = 0; li < m->n_layers; li++) {
		if (layer_wants && !layer_wants(m, li))
			continue;
		backend	   *be		  = model_layer_backend(m, li);
		const int	recurrent = model_layer_is_recurrent(m, li);
		status_code s =
			recurrent ? kvcache_alloc_layer_state(be, &q->conv_buf[li], q->conv_stride)
					  : kvcache_alloc_layer_state(be, &q->latent_buf[li], q->mla_latent_stride);
		if (s == OK && recurrent)
			s = kvcache_alloc_layer_state(be, &q->state_buf[li], q->recurrent_stride);
		if (s != OK)
			return s;
	}
	return OK;
}

static int kvcache_kda_layer(const model *m, int li) {
	UNUSED(m);
	UNUSED(li);
	return 1;
}

static status_code kvcache_alloc_kda_state(kvcache_hybrid *q, const model *m) {
	return kvcache_alloc_layer_state_bufs(q, m, kvcache_kda_layer);
}

static int kvcache_gdn_layer(const model *m, int li) {
	return model_layer_is_recurrent(m, li) && model_layer_backend(m, li)->gated_delta_net != NULL;
}

static int kvcache_gdn_state_device_backed(const model *m) {
	if (m->arch_info->hybrid_shortconv)
		return 0;
	for (int li = 0; li < m->n_layers; li++)
		if (model_layer_is_recurrent(m, li) && model_layer_backend(m, li)->gated_delta_net == NULL)
			return 0;
	return 1;
}

static status_code kvcache_alloc_gdn_state(kvcache_hybrid *q, const model *m) {
	return kvcache_alloc_layer_state_bufs(q, m, kvcache_gdn_layer);
}

static void kvcache_free_layer_states(kvcache_hybrid *q) {
	buffer *sets[3] = {q->conv_buf, q->state_buf, q->latent_buf};
	for (int i = 0; i < 3; i++) {
		for (int li = 0; sets[i] && li < q->n_layers; li++)
			buffer_release(&sets[i][li]);
		xfree(sets[i]);
	}
}

status_code kvcache_init(kvcache *c, const model *m, int n_ctx, kv_quant_type kv_quant) {
	memset(c, 0, sizeof(*c));
	c->n_ctx	= n_ctx;
	c->n_pos	= 0;
	c->backend	= m->backend;
	c->kv_quant = kv_quant;
	if (m->full_sequence)
		return OK;

	int is_mla	  = m->arch_info->is_mla;
	int is_hybrid = m->arch_info->is_hybrid_recurrent;

	if (kv_quant != KV_QUANT_F16 && is_mla) {
		ERROR("kvcache: quantized KV cache is not supported for MLA models");
		return ERR_UNSUPPORTED;
	}

	c->head_dim_max	  = m->head_dim;
	c->n_kv_heads_max = m->n_kv_heads;
	if (m->arch_info->has_variable_layer_dims) {
		for (int i = 0; i < m->n_layers; i++) {
			int hd = model_layer_head_dim(m, i);
			if (hd > c->head_dim_max)
				c->head_dim_max = hd;
			int kvh = model_layer_kv_heads(m, i);
			if (kvh > c->n_kv_heads_max)
				c->n_kv_heads_max = kvh;
		}
	}

	int n_kv_layers =
		m->layer_dims.n_layer_kv_from_start > 0 ? m->layer_dims.n_layer_kv_from_start : m->n_layers;
	c->n_kv_layers = n_kv_layers;

	if (is_mla && !m->arch_info->is_kda) {
		c->is_mla = true;
		if (!m->mixed_backend_mode)
			return kvcache_alloc_mla_buffer(c, m, m->backend, m->n_layers, &c->k);
		bool held;
		return kvcache_alloc_primary_slots(c, m, m->backend, &held);
	}

	if (is_hybrid) {
		int				conv_state_only = m->arch_info->hybrid_shortconv;
		size_t			chans = m->hybrid.conv_channels > 0 ? (size_t)m->hybrid.conv_channels
															: (size_t)m->hybrid.conv_dim;
		kvcache_hybrid *q	  = xcalloc(1, sizeof(*q));
		q->conv_stride		  = chans * (size_t)(m->hybrid.conv_kernel - 1);
		q->recurrent_stride = conv_state_only
								  ? 0
								  : (size_t)m->hybrid.n_value_heads * (size_t)m->hybrid.state_size *
										(size_t)m->hybrid.value_head_dim;
		q->conv_total		= (size_t)m->n_layers * q->conv_stride;
		q->recurrent_total	= (size_t)m->n_layers * q->recurrent_stride;
		if (m->ngram.n_heads > 0 && m->ngram.conv_kernel > 1) {
			q->ple_state_stride = (size_t)(m->ngram.conv_kernel - 1) * (size_t)m->ngram.ngram_size *
								  (size_t)m->kda.hc_count * (size_t)m->dim;
			q->ple_state		= xcalloc(1, q->ple_state_stride * sizeof(float));
		}
		q->n_layers = m->n_layers;

		if (m->qsa.n_heads > 0) {
			kvcache_qsa *s = xcalloc(1, sizeof(*s));
			s->n_layers	   = m->n_layers;
			s->n_ctx	   = n_ctx;
			s->n_pool	   = (n_ctx + m->qsa.kpool - 1) / m->qsa.kpool;
			s->n_kv_heads  = m->n_kv_heads;
			s->head_dim	   = m->head_dim;
			s->idx_heads   = m->qsa.n_heads;
			s->idx_dim	   = m->qsa.head_dim;
			s->kpool	   = m->qsa.kpool;
			s->top_blocks  = m->qsa.top_k / m->qsa.kpool;
			s->max_sel	   = m->qsa.top_k + m->qsa.kpool;
			s->sel_k	   = xnew0(float, (size_t)s->max_sel * s->n_kv_heads * s->head_dim);
			s->sel_v	   = xnew0(float, (size_t)s->max_sel * s->n_kv_heads * s->head_dim);
			s->sel_pos	   = xnew0(int, (size_t)s->max_sel);
			s->heap_score  = xnew0(float, (size_t)s->top_blocks);
			s->heap_idx	   = xnew0(int, (size_t)s->top_blocks);
			s->k		   = xnew0(float *, (size_t)m->n_layers);
			s->v		   = xnew0(float *, (size_t)m->n_layers);
			s->pool		   = xnew0(float *, (size_t)m->n_layers);
			s->acc		   = xnew0(float *, (size_t)m->n_layers);
			for (int li = 0; li < m->n_layers; li++) {
				if (model_layer_is_recurrent(m, li))
					continue;
				size_t kv	= (size_t)n_ctx * (size_t)m->n_kv_heads * (size_t)m->head_dim;
				s->k[li]	= kv ? xnew0(float, kv) : NULL;
				s->v[li]	= kv ? xnew0(float, kv) : NULL;
				s->pool[li] = xnew0(float, (size_t)s->n_pool *(size_t)s->idx_dim);
				s->acc[li]	= xnew0(float, (size_t)s->kpool *(size_t)s->idx_dim);
			}
			c->qsa = s;
		}
		c->hybrid = q;
		if (m->arch_info->is_kda) {
			q->mla_latent_stride = (size_t)n_ctx * (size_t)m->mla.kv_lora;
			q->owns_all_kv		 = 1;
			return kvcache_alloc_kda_state(q, m);
		}
		if (q->recurrent_stride > 0 && kvcache_gdn_state_device_backed(m)) {
			status_code ds = kvcache_alloc_gdn_state(q, m);
			if (ds != OK)
				return ds;
		} else {
			q->conv_state = xcalloc((size_t)m->n_layers, q->conv_stride * sizeof(float));
			if (q->recurrent_stride > 0)
				q->recurrent_state =
					xcalloc((size_t)m->n_layers, q->recurrent_stride * sizeof(float));
		}
	}

	backend *kv_backend = c->backend->kv_alloc ? c->backend : backend_host();
	if (kv_backend != c->backend)
		backend_report_host_fallback(
			c->backend, "kv_alloc", HFB_CAPABILITY,
			"backend '%s' has no kv_alloc; kv cache allocated in host (cpu) memory",
			c->backend->name);

	if (kv_quant == KV_QUANT_Q8_0 && !backend_has_cap(kv_backend, BCAP_KV_QUANT_Q8_0)) {
		ERROR("kvcache: backend '%s' does not support Q8_0 quantized KV cache; "
			  "use --kv-quant f16 or select a backend that supports it",
			  kv_backend->name);
		return ERR_UNSUPPORTED;
	}

	if (m->mixed_backend_mode && !is_hybrid) {
		bool		held;
		status_code s = kvcache_alloc_primary_slots(c, m, kv_backend, &held);
		if (s != OK || held) {
			if (s == OK)
				s = kvcache_ensure_transfer_buf(c, (size_t)2 * (size_t)c->n_kv_heads_max *
													   (size_t)c->head_dim_max);
			return s;
		}
	}

	int *layer_head_dim	  = NULL;
	int *layer_n_kv_heads = NULL;
	if ((m->arch_info->has_variable_layer_dims || is_hybrid) &&
		kvcache_backend_is_primary_or_host(m, kv_backend)) {
		layer_head_dim	 = xnew0(int, m->n_layers);
		layer_n_kv_heads = xnew0(int, m->n_layers);
		for (int i = 0; i < m->n_layers; i++) {
			layer_head_dim[i]	= model_layer_head_dim(m, i);
			layer_n_kv_heads[i] = kvcache_layer_kv_heads(m, i);
		}
	}

	int *layer_pos_cap = NULL;
	if (backend_has_cap(kv_backend, BCAP_KV_POS_CAP) && n_kv_layers > 0 && m->sliding_window > 0) {
		layer_pos_cap = xnew0(int, (size_t)n_kv_layers);
		for (int i = 0; i < n_kv_layers; i++)
			layer_pos_cap[i] = model_kv_layer_pos_cap(m, n_ctx, i);
	}

	kv_desc desc = {
		.n_layers		  = m->n_layers,
		.n_kv_layers	  = n_kv_layers,
		.n_kv_heads		  = c->n_kv_heads_max,
		.head_dim		  = c->head_dim_max,
		.n_ctx			  = n_ctx,
		.kv_quant		  = kv_quant,
		.layer_head_dim	  = layer_head_dim,
		.layer_n_kv_heads = layer_n_kv_heads,
		.layer_pos_cap	  = layer_pos_cap,
	};
	status_code s = kv_backend->kv_alloc(kv_backend, &desc, &c->k, &c->v);
	if (s == ERR_UNSUPPORTED && kv_backend != backend_host()) {
		backend_report_host_fallback(kv_backend, "kv_alloc", HFB_CAPABILITY,
									 "backend '%s' cannot hold this KV cache; using host memory",
									 kv_backend->name);
		kv_backend = backend_host();
		s		   = kv_backend->kv_alloc(kv_backend, &desc, &c->k, &c->v);
	}
	xfree(layer_head_dim);
	xfree(layer_n_kv_heads);
	xfree(layer_pos_cap);
	if (s != OK)
		return s;
	if (m->mixed_backend_mode || kv_backend != c->backend) {
		s = kvcache_ensure_transfer_buf(c, (size_t)2 * (size_t)c->n_kv_heads_max *
											   (size_t)c->head_dim_max);
		if (s != OK)
			return s;
	}
	return OK;
}

static void kv_pair_free(backend *be, buffer *k, buffer *v, bool mla) {
	if (!mla && be && be->kv_free) {
		be->kv_free(be, k, v);
		return;
	}
	buffer_release(k);
	buffer_release(v);
}

static void kvcache_qsa_free(kvcache_qsa *s) {
	if (!s)
		return;
	for (int i = 0; i < s->n_layers; i++) {
		xfree(s->k ? s->k[i] : NULL);
		xfree(s->v ? s->v[i] : NULL);
		xfree(s->pool ? s->pool[i] : NULL);
		xfree(s->acc ? s->acc[i] : NULL);
	}
	xfree(s->k);
	xfree(s->v);
	xfree(s->pool);
	xfree(s->acc);
	xfree(s->sel_k);
	xfree(s->sel_v);
	xfree(s->sel_pos);
	xfree(s->heap_score);
	xfree(s->heap_idx);
	xfree(s);
}

void kvcache_free(kvcache *c) {
	if (!c->backend)
		return;
	if (!(c->hybrid && c->hybrid->owns_all_kv)) {
		bool mla = c->is_mla;
		kv_pair_free(c->backend, &c->k, &c->v, mla);
		for (int i = 0; i < c->n_mirrors; i++) {
			kv_mirror *mir = &c->mirror[i];
			kv_pair_free(mir->be, &mir->k, &mir->v, mla);
			xfree(mir->remap);
		}
		c->n_mirrors = 0;
	}
	c->is_mla = false;
	if (c->hybrid) {
		kvcache_free_layer_states(c->hybrid);
		xfree(c->hybrid->conv_state);
		xfree(c->hybrid->recurrent_state);
		xfree(c->hybrid->ple_state);
		XFREE(c->hybrid);
	}
	kvcache_qsa_free(c->qsa);
	c->qsa = NULL;
	XFREE(c->primary_remap);
	c->n_primary_remap = 0;
	XFREE(c->slot_devices);
	c->n_slot_devices = 0;
	XFREE(c->kv_transfer_buf);
	for (int dev = 0; dev <= KV_MAX_MIRRORS; dev++)
		buffer_release(&c->remote_stage[dev]);
	c->kv_transfer_cap = 0;
	XFREE(c->kv_native_buf);
	c->kv_native_cap = 0;
	XFREE(c->shift_tables.p);
	c->shift_tables.cap = 0;
	memset(c, 0, sizeof(*c));
}

static int kvcache_register_device(kvcache *c, backend *b) {
	int dev = kvcache_device_of(c, b);
	if (dev >= 0)
		return dev;
	if (c->n_mirrors >= KV_MAX_MIRRORS)
		return -1;
	c->mirror[c->n_mirrors].be = b;
	return ++c->n_mirrors;
}

static status_code kvcache_map_slots(kvcache *c, const model *m) {
	if (c->slot_devices)
		return OK;
	c->slot_devices	  = xnew0(unsigned, (size_t)m->n_layers);
	c->n_slot_devices = m->n_layers;
	for (int i = 0; i < m->n_layers; i++) {
		backend *lb	 = model_layer_backend(m, i);
		int		 dev = kvcache_register_device(c, lb ? lb : c->backend);
		if (dev < 0) {
			ERROR("kvcache: more than %d devices hold layers", KV_MAX_MIRRORS + 1);
			return ERR_UNSUPPORTED;
		}
		int slot = i;
		if (m->recipe)
			slot = model_layer_kv_layer(m, i);
		if (slot >= 0 && slot < m->n_layers)
			c->slot_devices[slot] |= 1u << dev;
		if (i < c->n_kv_layers)
			c->slot_devices[i] |= 1u << dev;
	}
	return OK;
}

static int kvcache_slot_remap(const kvcache *c, const model *m, unsigned bit, int *remap) {
	int next = 0;
	for (int i = 0; i < m->n_layers; i++)
		remap[i] = (c->slot_devices[i] & bit) ? next++ : -1;
	return next;
}

static status_code kvcache_alloc_mla_buffer(kvcache *c, const model *m, backend *be, int n_layers,
											buffer *kv) {
	bool	 native = be->kv_alloc_mla && be->attention_mla && be->kv_put_mla;
	backend *owner	= native ? be : backend_host();
	if (!owner || !owner->kv_alloc_mla) {
		ERROR("kvcache: model is MLA but no backend can allocate its KV cache");
		return ERR_UNSUPPORTED;
	}
	if (!native)
		backend_report_host_fallback(
			be, "kv_alloc_mla", HFB_CAPABILITY,
			"backend '%s' has no native MLA; MLA kv cache allocated in host (cpu) memory",
			be->name);
	return owner->kv_alloc_mla(owner, n_layers, c->n_ctx, m->mla.kv_lora, m->mla.qk_rope, kv);
}

static status_code kvcache_alloc_primary_slots(kvcache *c, const model *m, backend *be,
											   bool *held) {
	*held		  = false;
	status_code s = kvcache_map_slots(c, m);
	if (s != OK)
		return s;
	for (int i = 0; i < m->n_layers; i++)
		*held |= (c->slot_devices[i] & 1u) != 0;
	if (!*held)
		return OK;
	s = kvcache_alloc_slots(c, m, 0, be, &c->k, &c->v, &c->primary_remap, &c->n_primary_slots);
	c->n_primary_remap = m->n_layers;
	return s;
}

static status_code kvcache_alloc_slots(kvcache *c, const model *m, int dev, backend *be, buffer *k,
									   buffer *v, int **remap_out, int *n_slots_out) {
	unsigned bit	 = 1u << dev;
	int		*remap	 = xnew0(int, (size_t)m->n_layers);
	int		 n_slots = kvcache_slot_remap(c, m, bit, remap);
	if (n_slots == 0) {
		xfree(remap);
		ERROR("kvcache: backend '%s' holds no KV slots", be->name);
		return ERR_INVALID_ARG;
	}

	if (c->is_mla) {
		status_code s = kvcache_alloc_mla_buffer(c, m, be, n_slots, k);
		if (s != OK) {
			xfree(remap);
			return s;
		}
		*remap_out	 = remap;
		*n_slots_out = n_slots;
		return OK;
	}

	if (!be->kv_alloc) {
		xfree(remap);
		ERROR("kvcache: backend '%s' has no kv_alloc; cannot hold KV for its layers", be->name);
		return ERR_UNSUPPORTED;
	}
	if (c->kv_quant == KV_QUANT_Q8_0 && !backend_has_cap(be, BCAP_KV_QUANT_Q8_0)) {
		xfree(remap);
		ERROR("kvcache: backend '%s' does not support Q8_0 quantized KV cache; "
			  "use --kv-quant f16",
			  be->name);
		return ERR_UNSUPPORTED;
	}

	bool per_layer_dims =
		(m->arch_info->has_variable_layer_dims || m->arch_info->is_hybrid_recurrent) &&
		kvcache_backend_is_primary_or_host(m, be);
	int *slot_list		= xnew0(int, (size_t)n_slots);
	int *layer_head_dim = per_layer_dims ? xnew0(int, (size_t)n_slots) : NULL;
	int *layer_n_kv		= per_layer_dims ? xnew0(int, (size_t)n_slots) : NULL;
	for (int i = 0; i < m->n_layers; i++) {
		if (remap[i] < 0)
			continue;
		int next		= remap[i];
		slot_list[next] = i;
		if (per_layer_dims) {
			int kvh = model_layer_kv_heads(m, i);
			if (!m->arch_info->has_variable_layer_dims && m->layer_dims.n_kv_heads_per_layer)
				kvh = m->layer_dims.n_kv_heads_per_layer[i] > 0
						  ? m->layer_dims.n_kv_heads_per_layer[i]
						  : 0;
			layer_head_dim[next] = model_layer_head_dim(m, i);
			layer_n_kv[next]	 = kvh;
		}
	}

	int *pos_cap = NULL;
	if (backend_has_cap(be, BCAP_KV_POS_CAP) && m->sliding_window > 0) {
		pos_cap = xnew0(int, (size_t)n_slots);
		for (int i = 0; i < n_slots; i++)
			pos_cap[i] = model_kv_layer_pos_cap(m, c->n_ctx, slot_list[i]);
	}

	kv_desc desc = {
		.n_layers		  = n_slots,
		.n_kv_layers	  = n_slots,
		.n_kv_heads		  = c->n_kv_heads_max,
		.head_dim		  = c->head_dim_max,
		.n_ctx			  = c->n_ctx,
		.kv_quant		  = c->kv_quant,
		.layer_head_dim	  = layer_head_dim,
		.layer_n_kv_heads = layer_n_kv,
		.layer_pos_cap	  = pos_cap,
	};
	status_code s = be->kv_alloc(be, &desc, k, v);
	xfree(layer_head_dim);
	xfree(layer_n_kv);
	xfree(pos_cap);
	xfree(slot_list);
	if (s != OK) {
		xfree(remap);
		return s;
	}
	*remap_out	 = remap;
	*n_slots_out = n_slots;
	return OK;
}

status_code kvcache_alloc_mirrors(kvcache *c, const model *m) {
	if (!c || !m || !m->mixed_backend_mode || (c->hybrid && c->hybrid->owns_all_kv))
		return OK;
	status_code s = kvcache_map_slots(c, m);
	for (int i = 0; s == OK && i < c->n_mirrors; i++) {
		kv_mirror *mir = &c->mirror[i];
		if (mir->remap)
			continue;
		s = kvcache_alloc_slots(c, m, i + 1, mir->be, &mir->k, &mir->v, &mir->remap, &mir->n_slots);
		mir->n_remap = m->n_layers;
	}
	if (s != OK)
		return s;
	return kvcache_ensure_transfer_buf(c, (size_t)2 * (size_t)c->n_kv_heads_max *
											  (size_t)c->head_dim_max);
}

void kvcache_reset(kvcache *c) {
	c->n_pos = 0;
	if (c->hybrid) {
		if (c->hybrid->conv_state && c->hybrid->conv_total > 0)
			memset(c->hybrid->conv_state, 0, c->hybrid->conv_total * sizeof(float));
		if (c->hybrid->recurrent_state && c->hybrid->recurrent_total > 0)
			memset(c->hybrid->recurrent_state, 0, c->hybrid->recurrent_total * sizeof(float));
		if (c->hybrid->ple_state && c->hybrid->ple_state_stride > 0)
			memset(c->hybrid->ple_state, 0, c->hybrid->ple_state_stride * sizeof(float));
	}
	kvcache_qsa *s = c->qsa;
	if (s) {
		size_t kv	= (size_t)s->n_ctx * (size_t)s->n_kv_heads * (size_t)s->head_dim;
		size_t pool = (size_t)s->n_pool * (size_t)s->idx_dim;
		size_t acc	= (size_t)s->kpool * (size_t)s->idx_dim;
		for (int i = 0; i < s->n_layers; i++) {
			if (s->k[i])
				memset(s->k[i], 0, kv * sizeof(float));
			if (s->v[i])
				memset(s->v[i], 0, kv * sizeof(float));
			if (s->pool[i])
				memset(s->pool[i], 0, pool * sizeof(float));
			if (s->acc[i])
				memset(s->acc[i], 0, acc * sizeof(float));
		}
	}
}

static status_code kvcache_ensure_transfer_buf(kvcache *c, size_t need_floats) {
	if (c->kv_transfer_cap >= need_floats)
		return OK;
	c->kv_transfer_buf = xrealloc(c->kv_transfer_buf, need_floats * sizeof(float));
	c->kv_transfer_cap = need_floats;
	return OK;
}

static void kv_host_pair_bufs(kvcache *c, int k_floats, buffer *k_out, buffer *v_out) {
	memset(k_out, 0, sizeof(*k_out));
	memset(v_out, 0, sizeof(*v_out));
	k_out->handle	= c->kv_transfer_buf;
	k_out->host_ptr = c->kv_transfer_buf;
	k_out->size		= (size_t)k_floats * sizeof(float);
	k_out->offset	= 0;
	k_out->owner	= backend_host();
	v_out->handle	= (char *)c->kv_transfer_buf + (size_t)k_floats * sizeof(float);
	v_out->host_ptr = v_out->handle;
	v_out->size		= (size_t)k_floats * sizeof(float);
	v_out->offset	= 0;
	v_out->owner	= backend_host();
}

typedef struct {
	buffer k;
	buffer v;
	bool   ready;
} kv_staged_pair;

static status_code kvcache_read_host_f32(const buffer *in, backend *owner, float *dst, int n) {
	if (owner && owner->buffer_read_f32)
		return owner->buffer_read_f32(owner, in, dst, n);
	if (!in->host_ptr)
		return ERR_UNSUPPORTED;
	memcpy(dst, in->host_ptr, (size_t)n * sizeof(float));
	return OK;
}

static status_code kvcache_stage_host(kvcache *c, int k_floats, backend *k_owner, backend *v_owner,
									  const buffer *k_in, const buffer *v_in,
									  kv_staged_pair *staged) {
	if (staged->ready)
		return OK;
	ensure_sync(k_owner);
	if (v_owner != k_owner)
		ensure_sync(v_owner);
	status_code st = kvcache_ensure_transfer_buf(c, (size_t)k_floats * 2);
	if (st != OK)
		return st;
	kv_host_pair_bufs(c, k_floats, &staged->k, &staged->v);
	st = kvcache_read_host_f32(k_in, k_owner, c->kv_transfer_buf, k_floats);
	if (st != OK)
		return st;
	st = kvcache_read_host_f32(v_in, v_owner, (float *)staged->v.handle, k_floats);
	if (st != OK)
		return st;
	staged->ready = true;
	return OK;
}

static void sync_before_put(const kvcache *c, backend *kv_backend) {
	if (kv_backend != c->backend && !backend_has_cap(kv_backend, BCAP_REMOTE))
		ensure_sync(kv_backend);
}

static status_code kvcache_put_device(kvcache *c, const model *m, int dev, int layer, int pos,
									  const buffer *k_in, const buffer *v_in,
									  kv_staged_pair *staged) {
	int hd		   = model_layer_head_dim(m, layer);
	int kvh_active = model_layer_kv_heads(m, layer);

	buffer *kb, *vb;
	int		slot;
	kvcache_device_view(c, dev, layer, &kb, &vb, &slot);
	backend *dev_backend = dev > 0 ? c->mirror[dev - 1].be : c->backend;
	backend *kv_backend	 = kb->owner ? kb->owner : dev_backend;
	int		 kvh_stride	 = kvcache_kv_heads_stride(c, m, layer, kv_backend);
	backend *k_in_owner	 = k_in->owner ? k_in->owner : kv_backend;
	backend *v_in_owner	 = v_in->owner ? v_in->owner : kv_backend;

	if (k_in_owner != kv_backend || v_in_owner != kv_backend) {
		status_code st =
			kvcache_stage_host(c, kvh_active * hd, k_in_owner, v_in_owner, k_in, v_in, staged);
		if (st != OK)
			return st;
		return kv_backend->kv_put(kv_backend, kb, vb, slot, pos, &staged->k, &staged->v, kvh_stride,
								  hd, c->n_ctx, kvh_active);
	}

	sync_before_put(c, kv_backend);
	return kv_backend->kv_put(kv_backend, kb, vb, slot, pos, k_in, v_in, kvh_stride, hd, c->n_ctx,
							  kvh_active);
}

static unsigned kvcache_put_mask(const kvcache *c, const model *m, int layer, int *owner) {
	int dev = kvcache_layer_device(c, m, layer);
	if (dev < 0)
		dev = 0;
	*owner		  = dev;
	unsigned mask = c->slot_devices && layer < c->n_slot_devices ? c->slot_devices[layer] : 1u;
	return mask | (1u << dev);
}

static buffer kvcache_row_view(const buffer *in, int row, int row_stride) {
	buffer view = *in;
	view.offset += (size_t)row * (size_t)row_stride * sizeof(float);
	return view;
}

static status_code kvcache_put_remote(kvcache *c, const model *m, int dev, int layer,
									  int pos_start, const buffer *k_in, const buffer *v_in,
									  int row_stride, int n_rows, backend *k_owner,
									  backend *v_owner) {
	buffer *kb, *vb;
	int		slot;
	kvcache_device_view(c, dev, layer, &kb, &vb, &slot);
	backend *remote = kb->owner ? kb->owner : kvcache_device_backend(c, dev);
	int		 stride = row_stride ? row_stride
								 : model_layer_kv_heads(m, layer) * model_layer_head_dim(m, layer);
	int		 floats = n_rows * stride;

	kv_staged_pair host = {0};
	status_code	   st =
		kvcache_stage_host(c, floats, k_owner, v_owner, k_in, v_in, &host);
	if (st != OK)
		return st;
	buffer *stage = &c->remote_stage[dev];
	st = buffer_ensure_scratch(remote, stage, (size_t)floats * 2 * sizeof(float));
	if (st != OK)
		return st;
	st = remote->buffer_write_f32(remote, stage, c->kv_transfer_buf, floats * 2);
	if (st != OK)
		return st;
	buffer v_stage = *stage;
	v_stage.offset += (size_t)floats * sizeof(float);
	return remote->kv_put_batch(remote, kb, vb, slot, pos_start, stage, &v_stage, stride,
								kvcache_kv_heads_stride(c, m, layer, remote),
								model_layer_head_dim(m, layer), c->n_ctx,
								model_layer_kv_heads(m, layer), n_rows);
}

static status_code kvcache_put_device_range(kvcache *c, const model *m, int dev, int layer,
											int pos_start, const buffer *k_in, const buffer *v_in,
											int row_stride, int n_rows, kv_staged_pair *staged) {
	buffer *kb, *vb;
	int		slot;
	kvcache_device_view(c, dev, layer, &kb, &vb, &slot);
	backend *kv_backend = kb->owner ? kb->owner : (dev > 0 ? c->mirror[dev - 1].be : c->backend);
	backend *k_owner	= k_in->owner ? k_in->owner : kv_backend;
	backend *v_owner	= v_in->owner ? v_in->owner : kv_backend;
	if (backend_has_cap(kv_backend, BCAP_REMOTE) && kv_backend->kv_put_batch &&
		(k_owner != kv_backend || v_owner != kv_backend))
		return kvcache_put_remote(c, m, dev, layer, pos_start, k_in, v_in, row_stride, n_rows,
								  k_owner, v_owner);
	bool	 batchable	= n_rows > 1 && kv_backend->kv_put_batch &&
						  (k_in->owner ? k_in->owner : kv_backend) == kv_backend &&
						  (v_in->owner ? v_in->owner : kv_backend) == kv_backend;
	if (batchable) {
		sync_before_put(c, kv_backend);
		return kv_backend->kv_put_batch(kv_backend, kb, vb, slot, pos_start, k_in, v_in, row_stride,
										kvcache_kv_heads_stride(c, m, layer, kv_backend),
										model_layer_head_dim(m, layer), c->n_ctx,
										model_layer_kv_heads(m, layer), n_rows);
	}
	for (int row = 0; row < n_rows; row++) {
		buffer		krow = kvcache_row_view(k_in, row, row_stride);
		buffer		vrow = kvcache_row_view(v_in, row, row_stride);
		status_code st =
			kvcache_put_device(c, m, dev, layer, pos_start + row, &krow, &vrow, staged);
		if (st != OK)
			return st;
		if (n_rows > 1)
			staged->ready = false;
	}
	return OK;
}

static bool kvcache_native_pair(const backend *src, const backend *dst) {
	return src != dst && src && dst && src->kv_export && dst->kv_import;
}

static status_code kvcache_native_export(kvcache *c, backend *be, buffer *kb, buffer *vb, int slot,
										 int pos_start, int n_rows, int hd, int kvh_active,
										 int kvh_stride, size_t *side) {
	*side = (size_t)kvh_active * (size_t)n_rows * kv_row_bytes(c->kv_quant, hd);
	if (c->kv_native_cap < *side * 2) {
		c->kv_native_buf = xrealloc(c->kv_native_buf, *side * 2);
		c->kv_native_cap = *side * 2;
	}
	ensure_sync(be);
	return be->kv_export(be, kb, vb, slot, pos_start, n_rows, kvh_stride, hd, c->n_ctx, kvh_active,
						 c->kv_native_buf, (uint8_t *)c->kv_native_buf + *side);
}

static status_code kvcache_put_range(kvcache *c, const model *m, int layer, int pos_start,
									 const buffer *k_in, const buffer *v_in, int row_stride,
									 int n_rows) {
	int			   owner;
	unsigned	   mask	  = kvcache_put_mask(c, m, layer, &owner);
	kv_staged_pair staged = {0};
	status_code st = kvcache_put_device_range(c, m, owner, layer, pos_start, k_in, v_in, row_stride,
											  n_rows, &staged);

	int		hd		   = model_layer_head_dim(m, layer);
	int		kvh_active = model_layer_kv_heads(m, layer);
	buffer *okb, *ovb;
	int		oslot;
	kvcache_device_view(c, owner, layer, &okb, &ovb, &oslot);
	backend *src		  = okb->owner ? okb->owner : kvcache_device_backend(c, owner);
	int		 kvh_stride	  = kvcache_kv_heads_stride(c, m, layer, src);
	bool	 native_ready = false;
	bool	 native_off	  = false;
	size_t	 side		  = 0;

	for (int dev = 0; st == OK && dev <= c->n_mirrors; dev++) {
		if (dev == owner || !(mask & (1u << dev)))
			continue;
		buffer *kb, *vb;
		int		slot;
		kvcache_device_view(c, dev, layer, &kb, &vb, &slot);
		backend *dst = kb->owner ? kb->owner : kvcache_device_backend(c, dev);

		if (!native_off && kvcache_native_pair(src, dst)) {
			if (!native_ready) {
				st			 = kvcache_native_export(c, src, okb, ovb, oslot, pos_start, n_rows, hd,
													 kvh_active, kvh_stride, &side);
				native_off	 = st == ERR_UNSUPPORTED;
				native_ready = st == OK;
				if (native_off)
					st = OK;
			}
			if (native_ready) {
				if (dst != c->backend)
					ensure_sync(dst);
				st = dst->kv_import(dst, kb, vb, slot, pos_start, n_rows, kvh_stride, hd, c->n_ctx,
									kvh_active, c->kv_native_buf,
									(const uint8_t *)c->kv_native_buf + side);
				if (st != ERR_UNSUPPORTED)
					continue;
				st		   = OK;
				native_off = true;
			}
		}
		if (st == OK)
			st = kvcache_put_device_range(c, m, dev, layer, pos_start, k_in, v_in, row_stride,
										  n_rows, &staged);
	}
	return st;
}

status_code kvcache_put(kvcache *c, const model *m, int layer, int pos, const buffer *k_in,
						const buffer *v_in) {
	if (pos < 0 || pos >= c->n_ctx)
		return ERR_INVALID_ARG;
	if (layer < 0 || layer >= m->n_layers)
		return ERR_INVALID_ARG;
	return kvcache_put_range(c, m, layer, pos, k_in, v_in, 0, 1);
}

static unsigned kvcache_slot_mask(const kvcache *c, int slot) {
	return c->slot_devices && slot < c->n_slot_devices ? c->slot_devices[slot] : 1u;
}

static backend *kvcache_shift_backend(const kvcache *c, int dev, const buffer *kb) {
	if (kb && kb->owner)
		return kb->owner;
	return kvcache_device_backend(c, dev);
}

bool kvcache_can_shift(const kvcache *c, const model *m) {
	if (!c || !m || c->is_mla || c->hybrid || c->n_kv_layers <= 0)
		return false;
	if (!m->arch_info->has_variable_layer_dims || !m->recipe)
		return false;
	for (int li = 0; li < c->n_kv_layers; li++) {
		unsigned mask = kvcache_slot_mask(c, li);
		for (int dev = 0; dev <= c->n_mirrors; dev++) {
			if (!(mask & (1u << dev)))
				continue;
			buffer *kb, *vb;
			int		slot;
			if (kvcache_device_view(c, dev, li, &kb, &vb, &slot) < 0)
				return false;
			backend *be = kvcache_shift_backend(c, dev, kb);
			if (!be || !be->kv_shift || !backend_has_cap(be, BCAP_KV_SHIFT))
				return false;
		}
	}
	return true;
}

static void kvcache_shift_tables(const model *m, int is_global, int head_dim,
								 const kv_shift_chunk *chunks, int n_chunks, float *cos_tbl,
								 float *sin_tbl) {
	const int	 half  = head_dim / 2;
	const float	 theta = is_global ? m->layer_dims.rope_theta_global : m->layer_dims.rope_theta_swa;
	const float *ff	   = is_global ? m->rope_freqs : NULL;
	const double theta_scale = pow((double)theta, -2.0 / (double)head_dim);
	for (int i = 0; i < n_chunks; i++)
		rope_cs_row(cos_tbl + ((size_t)i * half), sin_tbl + ((size_t)i * half), 1, half,
					(double)(chunks[i].dst_pos - chunks[i].src_pos), theta_scale, ff);
}

status_code kvcache_shift(kvcache *c, const model *m, const kv_shift_chunk *chunks, int n_chunks) {
	for (int li = 0; li < c->n_kv_layers; li++) {
		int is_global = m->layers[li].is_global_layer;
		int head_dim  = model_layer_head_dim(m, li);
		if (is_global && (!m->rope_freqs || m->rope_freqs_count < head_dim / 2))
			return ERR_UNSUPPORTED;
		size_t tbl_floats = (size_t)n_chunks * (size_t)(head_dim / 2);
		float *tables	  = float_buf_ensure_nocopy(&c->shift_tables, 2 * tbl_floats, 64);
		kvcache_shift_tables(m, is_global, head_dim, chunks, n_chunks, tables, tables + tbl_floats);
		unsigned	mask = kvcache_slot_mask(c, li);
		status_code st	 = OK;
		for (int dev = 0; dev <= c->n_mirrors && st == OK; dev++) {
			if (!(mask & (1u << dev)))
				continue;
			buffer *kb, *vb;
			int		slot;
			kvcache_device_view(c, dev, li, &kb, &vb, &slot);
			backend *be	  = kvcache_shift_backend(c, dev, kb);
			be->rope_neox = m->arch_info->uses_neox_rope;
			if (be != c->backend)
				ensure_sync(be);
			st = be->kv_shift(be, kb, vb, slot, chunks, n_chunks, tables, tables + tbl_floats,
							  kvcache_kv_heads_stride(c, m, li, be), head_dim, c->n_ctx,
							  model_layer_kv_heads(m, li));
			if (st == OK && be != c->backend)
				ensure_sync(be);
		}
		if (st != OK)
			return st;
	}
	return OK;
}

status_code kvcache_put_batch(kvcache *c, const model *m, int layer, int pos_start,
							  const buffer *k_in, const buffer *v_in, int kv_row_stride,
							  int n_rows) {
	if (!c || !m || n_rows <= 0)
		return ERR_INVALID_ARG;
	if (layer < 0 || layer >= m->n_layers)
		return ERR_INVALID_ARG;
	if (pos_start < 0 || pos_start + n_rows > c->n_ctx)
		return ERR_INVALID_ARG;
	return kvcache_put_range(c, m, layer, pos_start, k_in, v_in, kv_row_stride, n_rows);
}

static bool kvcache_range_view(const kvcache *c, const model *m, int layer, buffer **kb,
							   buffer **vb, int *slot, backend **be, int *hd, int *kvh) {
	if (c->is_mla || (c->hybrid && c->hybrid->owns_all_kv) || layer < 0 || layer >= c->n_kv_layers)
		return false;
	if (kvcache_device_view(c, 0, layer, kb, vb, slot) < 0)
		return false;
	*hd	 = model_layer_head_dim(m, layer);
	*kvh = kvcache_layer_kv_heads(m, layer);
	if (*kvh <= 0)
		return false;
	*be = (*kb)->owner ? (*kb)->owner : c->backend;
	return true;
}

size_t kvcache_range_bytes(const kvcache *c, const model *m, int layer, int n_rows) {
	buffer	*kb, *vb;
	backend *be;
	int		 slot, hd, kvh;
	if (!kvcache_range_view(c, m, layer, &kb, &vb, &slot, &be, &hd, &kvh))
		return 0;
	return 2 * (size_t)kvh * (size_t)n_rows * kv_row_bytes(c->kv_quant, hd);
}

status_code kvcache_export_range(kvcache *c, const model *m, int layer, int pos_start, int n_rows,
								 void *dst) {
	buffer	*kb, *vb;
	backend *be;
	int		 slot, hd, kvh;
	if (!kvcache_range_view(c, m, layer, &kb, &vb, &slot, &be, &hd, &kvh))
		return OK;
	if (!be->kv_export)
		return ERR_UNSUPPORTED;
	size_t side = (size_t)kvh * (size_t)n_rows * kv_row_bytes(c->kv_quant, hd);
	ensure_sync(be);
	return be->kv_export(be, kb, vb, slot, pos_start, n_rows,
						 kvcache_kv_heads_stride(c, m, layer, be), hd, c->n_ctx, kvh, dst,
						 (uint8_t *)dst + side);
}

status_code kvcache_import_range(kvcache *c, const model *m, int layer, int pos_start, int n_rows,
								 const void *src) {
	buffer	*kb, *vb;
	backend *be;
	int		 slot, hd, kvh;
	if (!kvcache_range_view(c, m, layer, &kb, &vb, &slot, &be, &hd, &kvh))
		return OK;
	if (!be->kv_import)
		return ERR_UNSUPPORTED;
	size_t side = (size_t)kvh * (size_t)n_rows * kv_row_bytes(c->kv_quant, hd);
	ensure_sync(be);
	return be->kv_import(be, kb, vb, slot, pos_start, n_rows,
						 kvcache_kv_heads_stride(c, m, layer, be), hd, c->n_ctx, kvh, src,
						 (const uint8_t *)src + side);
}

size_t kvcache_state_bytes(const kvcache *c, const model *m, int layer) {
	if (!c->hybrid || !model_layer_is_recurrent(m, layer))
		return 0;
	return (c->hybrid->conv_stride + c->hybrid->recurrent_stride) * sizeof(float);
}

status_code kvcache_export_state(kvcache *c, const model *m, int layer, float *dst) {
	kvcache_hybrid *q = c->hybrid;
	if (!kvcache_state_bytes(c, m, layer))
		return OK;
	if (!q->conv_buf) {
		memcpy(dst, q->conv_state + (size_t)layer * q->conv_stride, q->conv_stride * sizeof(float));
		if (q->recurrent_stride)
			memcpy(dst + q->conv_stride, q->recurrent_state + (size_t)layer * q->recurrent_stride,
				   q->recurrent_stride * sizeof(float));
		return OK;
	}
	buffer	*conv = &q->conv_buf[layer];
	backend *be	  = conv->owner ? conv->owner : c->backend;
	if (!be->buffer_read_f32)
		return ERR_UNSUPPORTED;
	ensure_sync(be);
	status_code st = be->buffer_read_f32(be, conv, dst, (int)q->conv_stride);
	if (st == OK && q->recurrent_stride)
		st = be->buffer_read_f32(be, &q->state_buf[layer], dst + q->conv_stride,
								 (int)q->recurrent_stride);
	return st;
}

status_code kvcache_import_state(kvcache *c, const model *m, int layer, const float *src) {
	kvcache_hybrid *q = c->hybrid;
	if (!kvcache_state_bytes(c, m, layer))
		return OK;
	if (!q->conv_buf) {
		memcpy(q->conv_state + (size_t)layer * q->conv_stride, src, q->conv_stride * sizeof(float));
		if (q->recurrent_stride)
			memcpy(q->recurrent_state + (size_t)layer * q->recurrent_stride, src + q->conv_stride,
				   q->recurrent_stride * sizeof(float));
		return OK;
	}
	buffer	*conv = &q->conv_buf[layer];
	backend *be	  = conv->owner ? conv->owner : c->backend;
	if (!be->buffer_write_f32)
		return ERR_UNSUPPORTED;
	ensure_sync(be);
	status_code st = be->buffer_write_f32(be, conv, src, (int)q->conv_stride);
	if (st == OK && q->recurrent_stride)
		st = be->buffer_write_f32(be, &q->state_buf[layer], src + q->conv_stride,
								  (int)q->recurrent_stride);
	return st;
}

static int kvcache_recurrent_layer(const model *m, int li) {
	return model_layer_is_recurrent(m, li);
}

status_code kvcache_adopt_device_conv_state(kvcache *c, const model *m) {
	kvcache_hybrid *q = c->hybrid;
	if (!q || !m->arch_info->hybrid_shortconv || q->conv_buf || q->recurrent_stride > 0)
		return OK;
	for (int li = 0; li < m->n_layers; li++)
		if (model_layer_is_recurrent(m, li) && !model_layer_backend(m, li)->shortconv_dev)
			return OK;
	status_code s = kvcache_alloc_layer_state_bufs(q, m, kvcache_recurrent_layer);
	if (s != OK)
		return s;
	XFREE(q->conv_state);
	return OK;
}
