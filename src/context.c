#include "context.h"
#include "backend/cpu/common.h"
#include "compute.h"
#include "config.h"
#include "coop.h"
#include "log.h"
#include "memory.h"
#include "model.h"
#include "moe/moe_stream.h"
#include "mtp.h"
#include "recipe.h"
#include "recipe/ffn_shard.h"
#include "recipe/plan.h"
#include "recipe/split_head.h"

#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MONITOR_POLL_INTERVAL_US 50000ull
#define KV_SHIFT_MIN_CHUNK 32
#define KV_SHIFT_MAX_CHUNKS 64
#define PREFILL_CHUNK_WS_TARGET_BYTES (8ull << 20)

#define PIPELINE_TARGET_CHUNKS 16
#define PIPELINE_MIN_CHUNK 16

typedef struct {
	progress		 *prog;
	int				  chunk_offset;
	int				  chunk_size;
	int				  total_tokens;
	int				  prev_layer_idx;
	int				  tokens_in_chunk_done;
	int				  slow_path;
	layer_progress_cb chained_cb;
	void			 *chained_ud;
} prefill_progress;

typedef struct {
	kv_shift_chunk chunks[KV_SHIFT_MAX_CHUNKS];
	int			   n;
} kv_reuse_plan;

typedef struct {
	char  *buf;
	size_t len;
	size_t cap;
	size_t last_piece_start;
	void (*on_token)(int32_t, const char *, int, void *);
	void *ud;
} assistant_capture_ud;

struct prefill_progress_handle {
	progress		  prog;
	prefill_progress  pp;
	layer_progress_cb saved_cb;
	void			 *saved_ud;
};

typedef struct {
	context	 *c;
	progress *prog;
	int		  n;
	int		  done;
} pipelined_prefill;

enum { PREFILL_BRANCHES_MAX_ROWS = 512 };

static void sync_invalidate_cb(void *ud);
static void sync_set(context *c, const char *render, size_t len, int32_t tok);

static void monitor_phase_begin(context *c, const char *phase, int tokens, uint64_t *out_t0) {
	if (!monitor_active(c->monitor))
		return;
	monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, phase, "begin", 0,
					   tokens);
	if (out_t0)
		*out_t0 = time_us();
}

static void monitor_phase_end(context *c, const char *phase, int tokens, uint64_t t0) {
	if (!monitor_active(c->monitor))
		return;
	uint64_t ms = t0 ? (time_us() - t0) / 1000 : 0;
	monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, phase, "end", ms,
					   tokens);
}

void context_monitor_note_token(context *c) {
	uint64_t now = time_us();
	if (c->monitor_last_token_us) {
		uint64_t delta = now - c->monitor_last_token_us;
		if (c->monitor_token_lat_n < (int)ARRAY_LEN(c->monitor_token_lat_us))
			c->monitor_token_lat_us[c->monitor_token_lat_n++] =
				(uint32_t)(delta > UINT32_MAX ? UINT32_MAX : delta);
	}
	c->monitor_last_token_us = now;
	if (!c->monitor_first_token_us)
		c->monitor_first_token_us = now;
	c->monitor_live_tokens++;
	if (monitor_active(c->monitor) && monitor_has_clients(c->monitor) &&
		now - c->monitor_last_live_metrics_us >= 200000) {
		uint64_t turn_start = c->monitor_turn_start_us ? c->monitor_turn_start_us : now;
		uint64_t dec_start	= c->monitor_decode_start_us ? c->monitor_decode_start_us : now;
		double	 elapsed_ms = (double)(now - dec_start) / 1000.0;
		double	 total_ms	= (double)(now - turn_start) / 1000.0;
		double	 ttft_ms =
			c->monitor_first_token_us && c->monitor_turn_start_us
				? (double)(c->monitor_first_token_us - c->monitor_turn_start_us) / 1000.0
				: 0.0;
		monitor_metrics mm = {
			.ttft_ms   = ttft_ms,
			.total_ms  = total_ms,
			.decode_ms = elapsed_ms,
			.decode_tps =
				elapsed_ms > 0 ? (double)c->monitor_live_tokens * 1000.0 / elapsed_ms : 0.0,
			.tokens_per_sec =
				total_ms > 0 ? (double)c->monitor_live_tokens * 1000.0 / total_ms : 0.0,
			.completion_tokens = c->monitor_live_tokens,
		};
		monitor_emit_metrics(c->monitor, c->monitor_session, c->monitor_request, "decode", &mm);
		c->monitor_last_live_metrics_us = now;
	}
}

static int cmp_u32(const void *a, const void *b) {
	uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
	return (x > y) - (x < y);
}

static void monitor_latency_percentiles(const context *c, double *p50, double *p95, double *p99) {
	*p50 = *p95 = *p99 = 0.0;
	int n			   = c->monitor_token_lat_n;
	if (n <= 0)
		return;
	uint32_t sorted[ARRAY_LEN(c->monitor_token_lat_us)];
	memcpy(sorted, c->monitor_token_lat_us, (size_t)n * sizeof(sorted[0]));
	qsort(sorted, (size_t)n, sizeof(sorted[0]), cmp_u32);
	int i50 = (int)(0.50 * (double)(n - 1) + 0.5);
	int i95 = (int)(0.95 * (double)(n - 1) + 0.5);
	int i99 = (int)(0.99 * (double)(n - 1) + 0.5);
	*p50	= (double)sorted[i50] / 1000.0;
	*p95	= (double)sorted[i95] / 1000.0;
	*p99	= (double)sorted[i99] / 1000.0;
}

static void prefill_progress_start_chunk(prefill_progress *pp, int chunk_offset, int chunk_size) {
	pp->chunk_offset		 = chunk_offset;
	pp->chunk_size			 = chunk_size;
	pp->prev_layer_idx		 = 0;
	pp->tokens_in_chunk_done = 0;
	pp->slow_path			 = 0;
}

static void prefill_progress_on_layer(int layer_idx, int n_layers, int token_progress, int batched,
									  void *ud) {
	prefill_progress *pp = (prefill_progress *)ud;
	UNUSED(token_progress);

	if (pp->prev_layer_idx > 0 && layer_idx <= pp->prev_layer_idx) {
		pp->slow_path = 1;
		pp->tokens_in_chunk_done++;
	}
	pp->prev_layer_idx = layer_idx;

	double chunk_progress;
	if (n_layers <= 0) {
		chunk_progress = 1.0;
	} else if (batched) {
		double token_frac = (double)layer_idx / (double)n_layers;
		chunk_progress	  = token_frac;
	} else if (pp->slow_path || pp->chunk_size <= 1) {
		double token_frac = (double)layer_idx / (double)n_layers;
		chunk_progress = ((double)pp->tokens_in_chunk_done + token_frac) / (double)pp->chunk_size;
	} else {
		double token_frac = (double)layer_idx / (double)n_layers;
		chunk_progress	  = token_frac / (double)pp->chunk_size;
	}
	if (chunk_progress > 1.0)
		chunk_progress = 1.0;

	uint64_t done =
		(uint64_t)pp->chunk_offset + (uint64_t)(chunk_progress * (double)pp->chunk_size);
	if (done > (uint64_t)pp->total_tokens)
		done = (uint64_t)pp->total_tokens;
	progress_update(pp->prog, done);

	if (pp->chained_cb)
		pp->chained_cb(layer_idx, n_layers, (int)done, batched, pp->chained_ud);
}

static void context_progress_sink(uint64_t current, uint64_t total, void *ud) {
	context		  *c		 = (context *)ud;
	int			   processed = c->prefill_base + (int)current;
	int			   all		 = MAX(c->last_prompt_tokens, c->prefill_base + (int)total);
	prefill_report report	 = {
		.processed = MIN(processed, all), .total = all, .cache = c->last_prompt_cached};
	c->prefill_cb(c->prefill_ud, &report);
}

static bool context_progress_open(context *c, progress *p, int n, bool quiet) {
	bool show	= n > 1 && !quiet;
	bool report = n > 1 && c->prefill_cb;
	if (!show && !report)
		return false;
	if (show)
		progress_start(p, "prompt processing", (uint64_t)n);
	else
		progress_start_quiet(p, "prompt processing", (uint64_t)n);
	if (report) {
		c->prefill_base = c->kv.n_pos;
		progress_set_sink(p, context_progress_sink, c);
		progress_update(p, 0);
	}
	return true;
}

prefill_progress_handle *context_prefill_progress_begin(context *c, int n_tokens, bool quiet) {
	progress prog;
	if (!context_progress_open(c, &prog, n_tokens, quiet))
		return NULL;
	prefill_progress_handle *h = xcalloc(1, sizeof(*h));
	h->prog					   = prog;
	h->saved_cb				   = c->scratch.layer_cb;
	h->saved_ud				   = c->scratch.layer_cb_ud;
	h->pp.prog				   = &h->prog;
	h->pp.total_tokens		   = n_tokens;
	h->pp.chained_cb		   = h->saved_cb;
	h->pp.chained_ud		   = h->saved_ud;
	compute_set_layer_progress_cb(&c->scratch, prefill_progress_on_layer, &h->pp);
	return h;
}

void context_prefill_progress_chunk(prefill_progress_handle *h, int chunk_offset, int chunk_size) {
	prefill_progress_start_chunk(&h->pp, chunk_offset, chunk_size);
}

void context_prefill_progress_end(context *c, prefill_progress_handle *h) {
	compute_set_layer_progress_cb(&c->scratch, h->saved_cb, h->saved_ud);
	progress_finish(&h->prog);
	xfree(h);
}

void context_set_debug_prompt(context *c, bool enabled) {
	c->debug_prompt = enabled;
}

static void context_release_backend(context *c) {
	if (!c->borrows_backend)
		backend_destroy(c->backend);
	c->backend = NULL;
}

static void context_destroy_extra_backends(context *c) {
	for (int i = 0; i < c->n_extra_backends; i++)
		backend_destroy(c->extra_backends[i]);
	c->n_extra_backends = 0;
}

static status_code context_open_device(context *c, const char *spec, backend **out) {
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 device_index = 0;
	if (backend_parse_device(spec, name, sizeof(name), &device_index) != 0) {
		ERROR("invalid device spec '%s' (expected <backend><n>, e.g. vulkan0)", spec);
		return ERR_INVALID_ARG;
	}
	char canonical[BACKEND_DEVICE_NAME_MAX];
	backend_format_device(name, device_index, canonical, sizeof(canonical));
	if (strcmp(canonical, c->device_spec) == 0) {
		*out = c->backend;
		return OK;
	}
	if (strcmp(name, "cpu") == 0) {
		backend_host_request();
		*out = backend_host();
		return OK;
	}
	for (int i = 0; i < c->n_extra_backends; i++) {
		if (strcmp(c->extra_specs[i], spec) == 0) {
			*out = c->extra_backends[i];
			return OK;
		}
	}
	if (c->n_extra_backends >= CONFIG_MAX_LAYER_DEVICES) {
		ERROR("too many devices opened (max %d)", CONFIG_MAX_LAYER_DEVICES);
		return ERR_INVALID_ARG;
	}
	status_code s = backend_create(name, device_index, out);
	if (s != OK) {
		ERROR("failed to initialize device '%s'", spec);
		return s;
	}
	snprintf(c->extra_specs[c->n_extra_backends], sizeof(c->extra_specs[0]), "%s", spec);
	c->extra_backends[c->n_extra_backends++] = *out;
	backend_host_use(*out);
	return OK;
}

static status_code context_open_mtp_device(context *c, const char *spec, backend **out) {
	if (!spec || !spec[0])
		spec = c->device_spec;
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 device_index = 0;
	if (backend_parse_device(spec, name, sizeof(name), &device_index) != 0) {
		ERROR("invalid device spec '%s' (expected <backend><n>, e.g. vulkan0)", spec);
		return ERR_INVALID_ARG;
	}
	if (c->n_extra_backends >= CONFIG_MAX_LAYER_DEVICES) {
		ERROR("too many devices opened (max %d)", CONFIG_MAX_LAYER_DEVICES);
		return ERR_INVALID_ARG;
	}
	status_code s = backend_create(name, device_index, out);
	if (s != OK) {
		ERROR("failed to initialize MTP device '%s'", spec);
		return s;
	}
	snprintf(c->extra_specs[c->n_extra_backends], sizeof(c->extra_specs[0]), "mtp:%s", spec);
	c->extra_backends[c->n_extra_backends++] = *out;
	backend_host_use(*out);
	return OK;
}

static status_code apply_layer_map(context *c, const config *cfg) {
	int n_layers = c->m.n_layers;
	int total	 = 0;
	for (int i = 0; i < cfg->n_layer_devices; i++)
		total += cfg->layer_counts[i];
	if (total != n_layers) {
		ERROR("layer map assigns %d layer(s) but the model has %d", total, n_layers);
		return ERR_INVALID_ARG;
	}

	int begin = 0;
	for (int i = 0; i < cfg->n_layer_devices; i++) {
		int			end = begin + cfg->layer_counts[i];
		backend	   *be	= NULL;
		status_code s	= context_open_device(c, cfg->layer_devices[i], &be);
		if (s != OK)
			return s;
		be->rope_neox = c->m.arch_info->uses_neox_rope;
		if (be != c->backend && model_set_layer_backend_range(&c->m, begin, end, be) != OK)
			return ERR_INVALID_ARG;
		begin = end;
	}
	return OK;
}

static status_code apply_expert_parts(context *c, const config *cfg) {
	c->m.host_priority = cfg->host_priority;
	if (cfg->n_expert_devices <= 0 || c->m.moe.n_experts <= 0)
		return OK;
	if (cfg->n_expert_devices > MODEL_MAX_EXPERT_PARTS) {
		ERROR("too many expert devices (max %d)", MODEL_MAX_EXPERT_PARTS);
		return ERR_INVALID_ARG;
	}
	for (int i = 0; i < cfg->n_expert_devices; i++) {
		backend	   *be = NULL;
		status_code s  = context_open_device(c, cfg->expert_devices[i], &be);
		if (s != OK)
			return s;
		bool is_host = backend_has_cap(be, BCAP_IS_HOST);
		if (!is_host && be != c->backend)
			be->rope_neox = c->m.arch_info->uses_neox_rope;
		c->m.expert_parts[i].be		  = is_host ? NULL : be;
		c->m.expert_parts[i].count	  = cfg->expert_counts[i];
		c->m.expert_parts[i].priority = cfg->expert_priorities[i];
	}
	c->m.n_expert_parts = cfg->n_expert_devices;
	return OK;
}

static status_code apply_layer_split(context *c, const config *cfg) {
	if (cfg->n_layer_devices > 1)
		return apply_layer_map(c, cfg);

	int n_layers = c->m.n_layers;
	int host	 = cfg->ngl >= 0 ? n_layers - MIN(cfg->ngl, n_layers) : 0;
	if (host == 0)
		return OK;
	if (model_set_layer_backend_range(&c->m, n_layers - host, n_layers, backend_host()) != OK)
		return ERR_INVALID_ARG;
	return OK;
}

static status_code context_assign_shares(context *c, const config *cfg) {
	for (int i = 0; i < cfg->n_hcs_devices; i++) {
		const config_hcs_device *d = &cfg->hcs_devices[i];
		if (!d->compute_share)
			continue;
		backend	   *be = NULL;
		status_code s  = context_open_device(c, d->name, &be);
		if (s != OK)
			return s;
		c->m.shares[c->m.n_shares++] = (shard_share){.be = be, .weight = d->compute_share};
	}
	return OK;
}

static bool shards_ffn(const model *m) {
	return m->n_shares && ffn_shard_supported(m);
}

static bool splits_head(const model *m) {
	return m->n_shares && m->output_w.host_ptr && backend_has_cap(m->backend, BCAP_IS_HOST) &&
		   model_output_size(m) == m->vocab_size;
}

static void warn_unused_shares(const model *m) {
	if (!m->n_shares)
		return;
	if (!shards_ffn(m))
		WARN("compute share: FFN is not split (needs a dense gated FFN)");
	if (!splits_head(m))
		WARN("compute share: output head is not split (needs a CPU primary)");
}

static void context_log_assignment(context *c, const config *cfg) {
	int n_layers = c->m.n_layers;
	if (cfg->n_layer_devices > 1) {
		int begin = 0;
		for (int i = 0; i < cfg->n_layer_devices; i++) {
			int		 end = begin + cfg->layer_counts[i];
			backend *be	 = c->backend;
			context_open_device(c, cfg->layer_devices[i], &be);
			INFO("layers %d-%d on '%s' (%s)", begin, end - 1, be->name, cfg->layer_devices[i]);
			begin = end;
		}
	} else {
		int host = cfg->ngl >= 0 ? n_layers - MIN(cfg->ngl, n_layers) : 0;
		if (host)
			INFO("mixed backend mode: %d layer(s) on '%s', %d on host", n_layers - host,
				 c->backend->name, host);
	}
	if (cfg->n_expert_devices <= 0 || c->m.moe.n_experts <= 0)
		return;
	for (int i = 0; i < cfg->n_expert_devices; i++) {
		backend *be = c->backend;
		context_open_device(c, cfg->expert_devices[i], &be);
		bool is_host = backend_has_cap(be, BCAP_IS_HOST);
		INFO("experts: %d/layer on '%s' (%s)", cfg->expert_counts[i], is_host ? "cpu" : be->name,
			 cfg->expert_devices[i]);
	}
}

static bool context_assigns_host(const context *c, const config *cfg) {
	for (int i = 0; i < cfg->n_layer_devices; i++)
		if (backend_device_is_host(cfg->layer_devices[i]))
			return true;
	if (c->m.moe.n_experts > 0)
		for (int i = 0; i < cfg->n_expert_devices; i++)
			if (backend_device_is_host(cfg->expert_devices[i]))
				return true;
	return cfg->ngl >= 0 && cfg->ngl < c->m.n_layers;
}

static void context_build_topology(context *c, bool host_assigned) {
	backend *all[CONFIG_MAX_LAYER_DEVICES + 2];
	int		 n = 0;
	all[n++]   = c->backend;
	for (int i = 0; i < c->n_extra_backends; i++)
		all[n++] = c->extra_backends[i];
	if (host_assigned) {
		backend_host_request();
		all[n++] = backend_host();
	}
	mem_topology_build(&c->topo, all, n);
	c->m.topo = &c->topo;
}

static void context_log_devices(context *c) {
	for (int d = 0; d < kvcache_device_count(&c->kv); d++) {
		backend *be	   = kvcache_device_backend(&c->kv, d);
		int		 first = -1;
		int		 last  = -1;
		int		 n	   = 0;
		for (int i = 0; i < c->m.n_layers; i++) {
			if (model_layer_backend(&c->m, i) != be)
				continue;
			first = first < 0 ? i : first;
			last  = i;
			n++;
		}
		size_t weights = model_device_weight_bytes(&c->m, be);
		size_t kv	   = kvcache_device_bytes(&c->kv, &c->m, d);
		size_t avail   = mem_topology_pool_available(&c->topo, be);
		INFO("device '%s': %d layer(s)%s, weights %.0f MB, KV %.0f MB (%d slot(s)), %.1f GB free",
			 be->name, n, n > 0 ? "" : " (none)", weights / (1024.0 * 1024.0),
			 kv / (1024.0 * 1024.0), kvcache_device_slots(&c->kv, d),
			 avail / (1024.0 * 1024.0 * 1024.0));
		if (n > 0 && last - first + 1 == n)
			DEBUG("device '%s' holds layers %d-%d", be->name, first, last);
	}
}

void context_release_thread(context *c) {
	backend_release_thread(c->backend);
	for (int i = 0; i < c->n_extra_backends; i++)
		backend_release_thread(c->extra_backends[i]);
	backend_host_release_thread();
}

static int g_next_hist_slot;

status_code context_init(context *c, const config *cfg) {
	memset(c, 0, sizeof(*c));
	c->device_hist_slot =
		__atomic_fetch_add(&g_next_hist_slot, 1, __ATOMIC_RELAXED) % DEVICE_SAMPLE_SLOTS;
	c->monitor_session		= 1;
	c->monitor_request_auto = true;
	c->monitor_slot			= -1;
	snprintf(c->monitor_kind, sizeof(c->monitor_kind), "%s", "cli");
	snprintf(c->monitor_label, sizeof(c->monitor_label), "%s", "cli");

	c->monitor = cfg->monitor ? monitor_acquire(cfg->monitor) : NULL;

	status_code s	   = ERR_INVALID_ARG;
	backend	   *mtp_be = NULL;
	if (cfg->shared_backend) {
		c->backend		   = cfg->shared_backend;
		c->borrows_backend = true;
		if (cfg->device)
			snprintf(c->device_spec, sizeof(c->device_spec), "%s", cfg->device);
		s = OK;
	} else {
		char best[BACKEND_DEVICE_NAME_MAX];
		char name[BACKEND_DEVICE_NAME_MAX];
		int	 device_index = 0;
		bool auto_device  = !cfg->device || strcmp(cfg->device, "auto") == 0;
		if (auto_device)
			backend_best_device(best, sizeof(best));
		const char *requested = auto_device ? best : cfg->device;
		if (backend_parse_device(requested, name, sizeof(name), &device_index) != 0) {
			monitor_release(c->monitor);
			ERROR("invalid device spec '%s' (expected <backend><n>, e.g. vulkan0)", requested);
			return ERR_INVALID_ARG;
		}
		backend_format_device(name, device_index, c->device_spec, sizeof(c->device_spec));
		s = backend_create(name, device_index, &c->backend);
	}
	if (s != OK) {
		ERROR("failed to initialize device '%s'", cfg->device ? cfg->device : "auto");
		monitor_release(c->monitor);
		return s;
	}
	backend_host_use(c->backend);
	backend_set_fallback_warn(0);

	monitor_emit_load_phase_backend(c->monitor, cfg->device);

	monitor_emit_load_phase_model_start(c->monitor, cfg->model);
	uint64_t load_phase_t0 = time_us();
	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, 0, 0, "load", "begin", 0, 0);

	uint64_t load_t0 = time_us();
	s				 = model_load_parse(&c->m, cfg->model, c->backend, cfg->use_mmap, cfg->repack,
										cfg->preparsed_gguf);
	if (s != OK) {
		ERROR("failed to parse model '%s'", cfg->model);
		monitor_emit_load_phase_model_failed(c->monitor, s);
		goto fail_backend;
	}
	c->m.max_batch = MAX(cfg->server_slots, 1);

	for (int i = 0; i < cfg->n_layer_devices; i++) {
		backend *be = NULL;
		s			= context_open_device(c, cfg->layer_devices[i], &be);
		if (s != OK)
			goto fail_model;
	}
	if (c->m.moe.n_experts > 0)
		for (int i = 0; i < cfg->n_expert_devices; i++) {
			backend *be = NULL;
			s			= context_open_device(c, cfg->expert_devices[i], &be);
			if (s != OK)
				goto fail_model;
		}

	if (cfg->mtp) {
		s = context_open_mtp_device(c, cfg->mtp_device, &mtp_be);
		if (s != OK)
			goto fail_model;
	}

	backend *prefill_backends[CONFIG_MAX_LAYER_DEVICES];
	int		 n_prefill_backends = 0;
	if (c->m.moe.n_experts > 0 && cfg->n_prefill_devices > 0)
		WARN("cooperative prefill disabled: mixture-of-experts models are not supported");
	if (c->m.moe.n_experts == 0)
		for (int i = 0; i < cfg->n_prefill_devices; i++) {
			s = context_open_device(c, cfg->prefill_devices[i],
									&prefill_backends[n_prefill_backends]);
			if (s != OK)
				goto fail_model;
			n_prefill_backends++;
		}

	if (cfg->shared_weights && cfg->n_layer_devices <= 1 && c->m.moe.n_experts == 0 &&
		n_prefill_backends > 0) {
		backend *members[CONFIG_MAX_LAYER_DEVICES + 1];
		int		 n_members	 = 0;
		members[n_members++] = c->backend;
		for (int i = 0; i < n_prefill_backends; i++)
			members[n_members++] = prefill_backends[i];
		s = mem_store_open(&c->mem_store, members, n_members);
		if (s != OK)
			goto fail_model;
		if (c->mem_store)
			c->m.mem_store = c->mem_store;
	}

	c->backend->rope_neox = c->m.arch_info->uses_neox_rope;

	if (cfg->fuse && cfg->fuse[0] && strcmp(cfg->fuse, "none") != 0)
		c->m.fuse_config = cfg->fuse;

	context_build_topology(c, context_assigns_host(c, cfg));
	context_log_assignment(c, cfg);

	s = apply_layer_split(c, cfg);
	if (s != OK)
		goto fail_model;

	s = apply_expert_parts(c, cfg);
	if (s != OK)
		goto fail_model;

	{
		int n_ctx_precheck = cfg->ctx_size;
		if (n_ctx_precheck <= 0)
			n_ctx_precheck = c->m.n_ctx;
		if (n_ctx_precheck > c->m.n_ctx)
			n_ctx_precheck = c->m.n_ctx;

		backend *kv_owner_precheck = c->backend->kv_alloc ? c->backend : backend_host();
		if (kv_owner_precheck != c->backend)
			backend_report_host_fallback(
				c->backend, "kv_alloc", HFB_CAPABILITY,
				"backend '%s' has no kv_alloc; kv cache allocated in host (cpu) memory",
				c->backend->name);
		kv_quant_type kv_quant_precheck = (kv_quant_type)cfg->kv_quant;
		size_t		  kv_bytes_precheck =
			model_kv_cache_bytes_quant(&c->m, n_ctx_precheck, kv_quant_precheck,
									   backend_has_cap(kv_owner_precheck, BCAP_KV_POS_CAP));
		size_t avail_precheck = mem_topology_pool_available(&c->topo, kv_owner_precheck);

		size_t reserve_for_weights = 0;
		if (kv_owner_precheck == c->backend)
			reserve_for_weights = model_pending_weight_bytes(&c->m, cfg);

		size_t needed_precheck = kv_bytes_precheck + reserve_for_weights;
		if (!cfg->disable_failsafes && avail_precheck > 0 && needed_precheck > avail_precheck) {
			ERROR("KV cache (ctx=%d, %.1f MB) + pending weights (%.1f MB) need %.1f MB but only "
				  "%.1f MB is available on backend '%s' -- refusing to run (see "
				  "--disable-failsafes).",
				  n_ctx_precheck, kv_bytes_precheck / (1024.0 * 1024.0),
				  reserve_for_weights / (1024.0 * 1024.0), needed_precheck / (1024.0 * 1024.0),
				  avail_precheck / (1024.0 * 1024.0), kv_owner_precheck->name);
			s = ERR_OUT_OF_MEMORY;
			goto fail_model;
		}
	}

	s = context_assign_shares(c, cfg);
	if (s == OK && shards_ffn(&c->m))
		s = ffn_shard_create(&c->m);
	if (s == OK && splits_head(&c->m))
		s = split_head_create(&c->m);
	warn_unused_shares(&c->m);
	if (s != OK) {
		monitor_emit_load_phase_model_failed(c->monitor, s);
		goto fail_model;
	}
	s = model_upload_weights(&c->m);
	if (s != OK) {
		ERROR("failed to upload weights for '%s'", cfg->model);
		monitor_emit_load_phase_model_failed(c->monitor, s);
		goto fail_model;
	}
	s = model_build_recipe(&c->m);
	if (s != OK) {
		ERROR("failed to build recipe for '%s'", cfg->model);
		monitor_emit_load_phase_model_failed(c->monitor, s);
		goto fail_model;
	}
	s = model_ngram_cache_init(&c->m);
	if (s != OK) {
		ERROR("failed to allocate n-gram row cache");
		monitor_emit_load_phase_model_failed(c->monitor, s);
		goto fail_model;
	}

	uint64_t load_us = time_us() - load_t0;
	monitor_emit_load_phase_model_done(c->monitor, load_us / 1000, c->m.n_layers, c->m.dim,
									   c->m.vocab_size);

	s = tokenizer_init(&c->tok, &c->m.gctx);
	if (s != OK) {
		ERROR("failed to init tokenizer");
		goto fail_model;
	}

	s = (c->m.full_sequence || cfg->raw) ? OK : chat_template_init(&c->chat, &c->m.gctx, &c->tok);
	if (s != OK) {
		ERROR("failed to init chat template");
		goto fail_tokenizer;
	}
	c->chat.keep_thinking_in_history = c->m.arch_info && c->m.arch_info->is_hybrid_recurrent;
	chat_template_set_invalidate_cb(&c->chat, sync_invalidate_cb, c);

	int n_ctx = cfg->ctx_size;
	if (n_ctx <= 0)
		n_ctx = c->m.n_ctx;
	if (n_ctx > c->m.n_ctx)
		n_ctx = c->m.n_ctx;
	c->n_ctx = n_ctx;

	backend *kv_owner = c->backend->kv_alloc ? c->backend : backend_host();
	if (kv_owner != c->backend)
		backend_report_host_fallback(
			c->backend, "kv_alloc", HFB_CAPABILITY,
			"backend '%s' has no kv_alloc; kv cache allocated in host (cpu) memory",
			c->backend->name);
	kv_quant_type kv_quant = (kv_quant_type)cfg->kv_quant;
	{
		size_t kv_bytes = model_kv_cache_bytes_quant(&c->m, n_ctx, kv_quant,
													 backend_has_cap(kv_owner, BCAP_KV_POS_CAP));
		size_t avail	= mem_topology_pool_available(&c->topo, kv_owner);
		if (!cfg->disable_failsafes && avail > 0 && kv_bytes > avail) {
			ERROR("KV cache (ctx=%d) needs %.1f MB but only %.1f MB is available on "
				  "backend '%s' after loading weights -- refusing to run (see "
				  "--disable-failsafes).",
				  n_ctx, kv_bytes / (1024.0 * 1024.0), avail / (1024.0 * 1024.0), kv_owner->name);
			s = ERR_OUT_OF_MEMORY;
			goto fail_chat;
		}
	}

	c->flash_attn = cfg->flash_attn ? 1 : 0;

	mem_alloc_class kv_prev = mem_account_set_class(MEM_ALLOC_KV);
	s						= kvcache_init(&c->kv, &c->m, n_ctx, kv_quant);
	if (s != OK) {
		mem_account_set_class(kv_prev);
		ERROR("failed to init KV cache");
		goto fail_kv;
	}
	if (c->m.mixed_backend_mode && !c->m.full_sequence) {
		s = kvcache_alloc_mirrors(&c->kv, &c->m);
		if (s != OK) {
			mem_account_set_class(kv_prev);
			ERROR("failed to allocate host-side KV cache mirror for mixed backend mode");
			goto fail_kv;
		}
		DEBUG("mixed backend mode: allocated host KV cache mirror");
	}
	mem_account_set_class(kv_prev);
	compute_scratch_init(&c->scratch);
	c->scratch.interrupt	 = &c->interrupt;
	c->scratch.model.backend = c->backend;
	coop_open(&c->coop, c, cfg, prefill_backends, n_prefill_backends);
	coop_prepare_scratch(c->coop);
	size_t kv_bytes = 0;
	for (int d = 0; d < kvcache_device_count(&c->kv); d++)
		kv_bytes += kvcache_device_bytes(&c->kv, &c->m, d);
	size_t lane_weights = 0, lane_kv = 0, lane_scratch = 0;
	coop_memory_usage(c->coop, &lane_weights, &lane_kv, &lane_scratch);
	mem_store_summary store;
	mem_store_summary_get(c->mem_store, &store);
	memory_usage usage = {
		.lane_weights = lane_weights,
		.kv_cache	  = kv_bytes + lane_kv,
		.scratch	  = batch_scratch_bytes(c->scratch.bs) + lane_scratch,
		.store		  = store,
	};
	report_memory(&c->m, &c->topo, c->backend->kv_alloc ? c->backend : backend_host(),
				  cfg->ctx_size, (kv_quant_type)cfg->kv_quant, &usage);
	context_log_devices(c);
	backend_set_fallback_warn(1);
	backend_fallback_report();

	if (c->m.qkv_fused_layers > 0)
		INFO("fused qkv: %d layer(s) use a single concatenated QKV matmul", c->m.qkv_fused_layers);
	if (n_prefill_backends > 0 && cfg->shared_weights) {
		if (!c->mem_store && (cfg->n_layer_devices > 1 || c->m.moe.n_experts > 0))
			WARN("shared weights disabled: %s",
				 cfg->n_layer_devices > 1 ? "layer-split mode" : "mixture-of-experts");
		else if (!c->mem_store)
			WARN("shared weights unavailable: no memory provider for %d prefill device(s)",
				 n_prefill_backends + 1);
		else
			for (int i = 0; i < n_prefill_backends; i++)
				if (mem_store_role_of(c->mem_store, prefill_backends[i]) == MEM_ROLE_PRIVATE)
					WARN("shared weights: device '%s' cannot import the store; using private "
						 "weights",
						 prefill_backends[i]->name);
	}
	coop_calibrate(c->coop, c->flash_attn);
	coop_log_rates(c->coop);

	sampler_init(&c->samp, cfg->seed);
	sampler_set_vocab(&c->samp, c->m.vocab_size);
	c->fed_ids.p   = xnew(int32_t, (size_t)n_ctx);
	c->fed_ids.cap = n_ctx;

	if (cfg->mtp && mtp_init(c, cfg, mtp_be) != OK)
		WARN("mtp: unavailable, running without multi-token prediction");

	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, 0, 0, "load", "end", (time_us() - load_phase_t0) / 1000, 0);
	monitor_emit_model_identity(c->monitor, &c->m);
	monitor_emit_runtime_config(c->monitor, c, cfg);
	monitor_emit_memory(c->monitor, c, cfg, "load");
	monitor_log_listening(c->monitor);
	return OK;

fail_kv:
	kvcache_free(&c->kv);
fail_chat:
	chat_template_free(&c->chat);
fail_tokenizer:
	tokenizer_free(&c->tok);
fail_model:
	backend_set_fallback_warn(1);
	backend_fallback_report();
	model_free(&c->m);
	mem_store_free(c->mem_store);
	c->mem_store = NULL;
fail_backend:
	context_destroy_extra_backends(c);
	monitor_release(c->monitor);
	context_release_backend(c);
	return s;
}

void context_free(context *c) {
	if (!c)
		return;
	context_idle_prefill_wait(c);
	context_release_thread(c);
	monitor_release(c->monitor);
	sampler_free(&c->samp);
	mtp_free(c);
	coop_close(c->coop);
	compute_scratch_free(&c->scratch);
	kvcache_free(&c->kv);
	chat_template_free(&c->chat);
	tokenizer_free(&c->tok);
	model_free(&c->m);
	mem_store_free(c->mem_store);
	c->mem_store = NULL;
	context_destroy_extra_backends(c);
	context_release_backend(c);
	xfree(c->ids_buf.p);
	xfree(c->idle_ids_buf.p);
	xfree(c->fed_ids.p);
	xfree(c->sync_render);
	xfree(c->tail_boundary_suffix);
	memset(c, 0, sizeof(*c));
}

void context_reset_session(context *c) {
	context_idle_prefill_wait(c);
	c->idle.prefilled		= false;
	c->idle.reuse			= 0;
	c->samp.recent_count	= 0;
	c->samp.recent_head		= 0;
	c->device_hist_valid	= false;
	c->cache_reused_tokens	= 0;
	c->cache_hits			= 0;
	c->cache_misses			= 0;
	c->cache_evicted_tokens = 0;
	c->cache_rewinds		= 0;
	c->cache_shifts			= 0;
	c->cache_shift_chunks	= 0;
	c->cache_shift_tokens	= 0;
	chat_template_clear_messages(&c->chat);
	c->tail_boundary_valid = false;
	sync_set(c, NULL, 0, 0);
	c->interrupt		 = 0;
	c->context_limit_hit = false;
}

void context_reset(context *c) {
	context_reset_session(c);
	kvcache_reset(&c->kv);
	if (c->m.ngram.history)
		for (int i = 0; i < c->m.ngram.history_cap; i++)
			c->m.ngram.history[i] = -1;
	mtp_reset(c);
	c->fed_ids.n		= 0;
	c->warmup_done		= false;
	c->session_poisoned = false;
}

status_code context_slot_init(context *s, const context *e) {
	memset(s, 0, sizeof(*s));
	*s = *e;

	s->interrupt			= 0;
	s->context_limit_hit	= false;
	s->session_poisoned		= false;
	s->last_prompt_tokens	= 0;
	s->sync_render			= e->sync_render ? xstrdup(e->sync_render) : NULL;
	s->tail_boundary_suffix = NULL;
	s->tail_boundary_cap	= 0;
	s->tail_boundary_valid	= false;
	s->coop					= NULL;
	s->mtp					= NULL;
	s->idle.active			= false;
	s->yield				= NULL;
	s->yield_ud				= NULL;
	s->decode_step			= NULL;
	s->decode_step_ud		= NULL;

	s->fed_ids.p   = xnew(int32_t, (size_t)e->fed_ids.cap);
	s->fed_ids.n   = e->fed_ids.n;
	s->fed_ids.cap = e->fed_ids.cap;
	memcpy(s->fed_ids.p, e->fed_ids.p, (size_t)e->fed_ids.n * sizeof(int32_t));

	s->ids_buf.p		= NULL;
	s->ids_buf.cap		= 0;
	s->idle_ids_buf.p	= NULL;
	s->idle_ids_buf.cap = 0;

	sampler_clone(&s->samp, &e->samp);
	chat_template_clone(&s->chat, &e->chat);
	chat_template_set_invalidate_cb(&s->chat, sync_invalidate_cb, s);

	context_idle_prefill_wait(s);
	memset(&s->scratch, 0, sizeof(s->scratch));
	s->scratch.prof		 = e->scratch.prof;
	s->scratch.interrupt = &s->interrupt;

	s->tok.bpe_work			  = NULL;
	s->tok.bpe_work_cap		  = 0;
	s->tok.bpe_arena		  = NULL;
	s->tok.bpe_arena_cap	  = 0;
	s->tok.bpe_pcs_cache	  = NULL;
	s->tok.bpe_pcs_cache_cap  = 0;
	s->tok.chunk_cache		  = xnew0(tok_cache_entry, (size_t)e->tok.chunk_cache_cap);
	s->tok.chunk_cache_gen	  = xnew0(uint32_t, (size_t)e->tok.chunk_cache_cap);
	s->tok.chunk_cache_used	  = 0;
	s->tok.chunk_cache_gen_id = 1;
	str_arena_init(&s->tok.chunk_cache_pool);
	s->tok.bpe_bucket_head = xnew(int32_t, (size_t)e->tok.bpe_rank_cap);
	s->tok.bpe_bucket_tail = xnew(int32_t, (size_t)e->tok.bpe_rank_cap);
	memset(s->tok.bpe_bucket_head, 0xff, (size_t)e->tok.bpe_rank_cap * sizeof(int32_t));
	memset(s->tok.bpe_bucket_tail, 0xff, (size_t)e->tok.bpe_rank_cap * sizeof(int32_t));
	uint32_t n0			   = (e->tok.bpe_rank_cap + 63u) / 64u;
	uint32_t n1			   = (n0 + 63u) / 64u;
	s->tok.bpe_bucket_bits = xnew0(uint64_t, (size_t)n0 + n1);
	memset(&s->tok.bpe_sp, 0, sizeof(s->tok.bpe_sp));
	memset(&s->tok.gpt2_scratch, 0, sizeof(s->tok.gpt2_scratch));

	mem_alloc_class kv_prev = mem_account_set_class(MEM_ALLOC_KV);
	status_code		s_st	= kvcache_init(&s->kv, &s->m, s->n_ctx, s->kv.kv_quant);
	if (s_st != OK) {
		mem_account_set_class(kv_prev);
		return s_st;
	}
	if (e->kv.n_mirrors > 0) {
		s_st = kvcache_alloc_mirrors(&s->kv, &s->m);
		if (s_st != OK) {
			mem_account_set_class(kv_prev);
			kvcache_free(&s->kv);
			return s_st;
		}
	}
	mem_account_set_class(kv_prev);
	return OK;
}

void context_slot_free(context *s) {
	if (!s)
		return;
	context_idle_prefill_wait(s);
	context_release_thread(s);
	kvcache_free(&s->kv);
	sampler_free(&s->samp);
	chat_template_free(&s->chat);
	compute_scratch_free(&s->scratch);
	str_arena_free(&s->tok.chunk_cache_pool);
	xfree(s->tok.chunk_cache);
	xfree(s->tok.chunk_cache_gen);
	xfree(s->tok.bpe_bucket_head);
	xfree(s->tok.bpe_bucket_tail);
	xfree(s->tok.bpe_bucket_bits);
	xfree(s->tok.bpe_work);
	xfree(s->tok.bpe_arena);
	xfree(s->tok.bpe_pcs_cache);
	sb_free(&s->tok.bpe_sp);
	sb_free(&s->tok.gpt2_scratch);
	xfree(s->fed_ids.p);
	xfree(s->ids_buf.p);
	xfree(s->idle_ids_buf.p);
	xfree(s->sync_render);
	xfree(s->tail_boundary_suffix);
	memset(s, 0, sizeof(*s));
}

static void fed_ids_append(context *c, int32_t token) {
	arr_reserve((void **)&(c->fed_ids.p), (c->fed_ids.n), &(c->fed_ids.cap),
				sizeof(*(c->fed_ids.p)));
	c->fed_ids.p[c->fed_ids.n++] = token;
}

static void fed_ids_sync(context *c) {
	if (c->fed_ids.n > c->kv.n_pos)
		c->fed_ids.n = c->kv.n_pos;
}

void context_fed_ids_append(context *c, int32_t token) {
	fed_ids_append(c, token);
}

void context_fed_ids_sync(context *c) {
	fed_ids_sync(c);
}

static int32_t fed_ids_common_prefix(const context *c, const int32_t *ids, int n) {
	int32_t common_max = (int32_t)MIN(c->fed_ids.n, n);
	int32_t reuse	   = 0;
	while (reuse < common_max && c->fed_ids.p[reuse] == ids[reuse])
		reuse++;
	return reuse;
}

static void sync_set(context *c, const char *render, size_t len, int32_t tok) {
	xfree(c->sync_render);
	c->sync_render = render ? xstrndup(render, len) : NULL;
	c->sync_tok	   = tok;
}

static void sync_invalidate_cb(void *ud) {
	sync_set(ud, NULL, 0, 0);
}

static bool sync_invariant_ok(const context *c) {
	if (!c->sync_render || c->sync_tok <= 0 || c->sync_tok > c->fed_ids.n)
		return false;
	size_t sync_len = strlen(c->sync_render);
	size_t last_len = strlen(c->chat.last_render);
	return sync_len <= last_len && memcmp(c->chat.last_render, c->sync_render, sync_len) == 0;
}

static bool tail_boundary_is_clean(context *c, const char *suffix, const int32_t *suffix_ids,
								   int n_suffix) {
	int32_t last_id = c->fed_ids.p[c->sync_tok - 1];
	size_t	n_suf	= strlen(suffix);
	if (c->tail_boundary_valid && c->tail_boundary_last_id == last_id &&
		c->tail_boundary_len == n_suf && memcmp(c->tail_boundary_suffix, suffix, n_suf) == 0)
		return c->tail_boundary_ok;

	char last_text[128];
	int	 lt = tokenizer_decode(&c->tok, &last_id, 1, last_text, sizeof(last_text) - 1, NULL);
	if (lt <= 0)
		return false;
	last_text[lt] = '\0';

	size_t n_last	  = strlen(last_text);
	size_t joined_len = n_last + n_suf + 1;
	size_t probe_off  = (joined_len + _Alignof(int32_t) - 1) & ~(_Alignof(int32_t) - 1);
	size_t probe_len  = (size_t)(n_suffix + 8) * sizeof(int32_t);
	char  *block	  = xmalloc(probe_off + probe_len);
	char  *joined	  = block;
	memcpy(joined, last_text, n_last);
	memcpy(joined + n_last, suffix, n_suf);
	joined[n_last + n_suf] = '\0';

	int32_t *probe = (int32_t *)(block + probe_off);
	int	 n_probe   = tokenizer_encode_with_specials(&c->tok, joined, 0, probe, n_suffix + 8, NULL);
	bool ok		   = n_probe == n_suffix + 1 && probe[0] == last_id &&
					 memcmp(probe + 1, suffix_ids, (size_t)n_suffix * sizeof(int32_t)) == 0;
	xfree(block);

	if (c->tail_boundary_cap < n_suf + 1) {
		c->tail_boundary_suffix = xrealloc(c->tail_boundary_suffix, n_suf + 1);
		c->tail_boundary_cap	= n_suf + 1;
	}
	memcpy(c->tail_boundary_suffix, suffix, n_suf);
	c->tail_boundary_suffix[n_suf] = '\0';
	c->tail_boundary_last_id	   = last_id;
	c->tail_boundary_len		   = n_suf;
	c->tail_boundary_ok			   = ok;
	c->tail_boundary_valid		   = true;
	return ok;
}

static bool tail_encode_ids(context *c, int32_t *ids, int *out_n) {
	const char *last = c->chat.last_render;

	if (sync_invariant_ok(c)) {
		const char *suffix = last + strlen(c->sync_render);
		int32_t		base   = c->sync_tok;
		memcpy(ids, c->fed_ids.p, (size_t)base * sizeof(int32_t));
		int suf = tokenizer_encode_with_specials(&c->tok, suffix, 0, ids + base, c->n_ctx - base,
												 &c->scratch.prof);
		if (suf < 0) {
			ERROR("prompt does not fit (%d tokens max)", c->n_ctx);
			return false;
		}
		if (tail_boundary_is_clean(c, suffix, ids + base, suf)) {
			*out_n = base + suf;
			return true;
		}
	}

	int n = tokenizer_encode_with_specials(&c->tok, last, 0, ids, c->n_ctx, &c->scratch.prof);
	if (n < 0) {
		ERROR("prompt does not fit (%d tokens max)", c->n_ctx);
		return false;
	}
	*out_n = n;
	return true;
}

static void context_rewind(context *c, int32_t pos) {
	if (pos < 0)
		pos = 0;
	if (pos > c->fed_ids.n)
		pos = c->fed_ids.n;
	if (pos > c->kv.n_pos)
		pos = c->kv.n_pos;
	if (c->kv.n_pos > pos) {
		c->cache_evicted_tokens += (uint64_t)(c->kv.n_pos - pos);
		c->cache_rewinds++;
	}
	c->fed_ids.n = pos;
	c->kv.n_pos	 = pos;
}

static void kv_reuse_plan_build(const context *c, const int32_t *ids, int n, int32_t reuse,
								kv_reuse_plan *plan) {
	plan->n	   = 0;
	int head_c = reuse;
	int head_p = reuse;
	while (head_c < c->fed_ids.n && head_p < n - 1 && plan->n < KV_SHIFT_MAX_CHUNKS) {
		int matched = 0;
		while (head_c + matched < c->fed_ids.n && head_p + matched < n - 1 &&
			   c->fed_ids.p[head_c + matched] == ids[head_p + matched])
			matched++;
		if (matched < KV_SHIFT_MIN_CHUNK) {
			head_c++;
			continue;
		}
		plan->chunks[plan->n++] = (kv_shift_chunk){head_c, head_p, matched};
		head_c += matched;
		head_p += matched;
	}
}

static bool kv_reuse_plan_shift(context *c, const kv_reuse_plan *plan) {
	kv_shift_chunk moves[KV_SHIFT_MAX_CHUNKS];
	int			   n_moves	= 0;
	int			   n_reused = 0;
	for (int i = 0; i < plan->n; i++) {
		n_reused += plan->chunks[i].n_rows;
		if (plan->chunks[i].src_pos != plan->chunks[i].dst_pos)
			moves[n_moves++] = plan->chunks[i];
	}
	if (n_moves > 0) {
		status_code st = kvcache_shift(&c->kv, &c->m, moves, n_moves);
		if (st != OK) {
			WARN("kv shift failed (%s); refeeding tail", status_str(st));
			return false;
		}
		c->cache_shifts++;
		c->cache_shift_chunks += (uint64_t)n_moves;
		for (int i = 0; i < n_moves; i++)
			c->cache_shift_tokens += (uint64_t)moves[i].n_rows;
	}
	INFO("kv shift: %d chunk(s), %d token(s) reused after mismatch", plan->n, n_reused);
	return true;
}

static int32_t context_reuse_prefix(context *c, const int32_t *ids, int n, kv_reuse_plan *plan) {
	plan->n		  = 0;
	int32_t reuse = fed_ids_common_prefix(c, ids, n);
	if (reuse > 0) {
		c->cache_hits++;
		c->cache_reused_tokens += (uint64_t)reuse;
	} else {
		c->cache_misses++;
	}
	if (n > 0 && reuse == n && reuse < c->fed_ids.n)
		reuse--;
	if (reuse >= c->fed_ids.n) {
		DEBUG("prefix reuse: %d of %d prompt tokens already cached", (int)reuse, n);
		return reuse;
	}
	DEBUG("prefix reuse: id mismatch at %d of %d cached positions; refeeding tail", (int)reuse,
		  (int)c->fed_ids.n);
	if (kvcache_can_shift(&c->kv, &c->m)) {
		kv_reuse_plan_build(c, ids, n, reuse, plan);
		if (plan->n > 0 && !kv_reuse_plan_shift(c, plan))
			plan->n = 0;
	}
	context_rewind(c, reuse);
	return reuse;
}

static prefill_result context_prefill_with_plan(context *c, const int32_t *tokens, int n_tokens,
												const kv_reuse_plan *plan, const char *phase,
												bool quiet) {
	prefill_result total = {0};
	int32_t		   base	 = c->kv.n_pos;
	int			   n_fed = 0;
	prefill_result part	 = {0};
	for (int i = 0; i < plan->n; i++) {
		const kv_shift_chunk *chunk = &plan->chunks[i];
		int					  gap	= chunk->dst_pos - c->kv.n_pos;
		if (gap > 0) {
			part = context_prefill_tokens(c, tokens + (c->kv.n_pos - base), gap, phase, quiet);
			total.us += part.us;
			if (part.rc < 0) {
				total.rc = part.rc;
				return total;
			}
			n_fed += gap;
		}
		for (int t = 0; t < chunk->n_rows; t++)
			fed_ids_append(c, tokens[chunk->dst_pos - base + t]);
		c->kv.n_pos = chunk->dst_pos + chunk->n_rows;
	}
	int done = c->kv.n_pos - base;
	part	 = context_prefill_tokens(c, tokens + done, n_tokens - done, phase, quiet);
	total.rc = part.rc;
	total.us += part.us;
	n_fed += n_tokens - done;
	total.n_fed = n_fed;
	total.tps	= total.us > 0 ? n_fed * 1.0e6 / (double)total.us : part.tps;
	return total;
}

prefill_result context_prefill_prompt(context *c, const int32_t *tokens, int n_tokens,
									  const char *phase, bool quiet) {
	fed_ids_sync(c);
	kv_reuse_plan plan;
	int32_t		  reuse = context_reuse_prefix(c, tokens, n_tokens, &plan);
	return context_prefill_with_plan(c, tokens + reuse, n_tokens - reuse, &plan, phase, quiet);
}

static int context_feed_token_inner(context *c, int32_t token, float *logits_out) {
	if (c->kv.n_pos >= c->n_ctx)
		return ERR_INVALID_ARG;
	if (token < 0 || token >= c->m.vocab_size)
		return ERR_INVALID_ARG;
	fed_ids_sync(c);
	int			pos = c->kv.n_pos;
	status_code cst;
	if (c->decode_step) {
		cst					   = c->decode_step(c->decode_step_ud, token, pos, logits_out);
		c->scratch.logits_view = NULL;
	} else
		cst = compute_forward(&c->m, &c->kv, &c->scratch, token, pos, c->flash_attn, logits_out);
	if (cst == ERR_INTERRUPTED)
		return ERR_INTERRUPTED;
	if (cst != OK) {
		ERROR("compute_forward failed: %s at pos=%d token=%d -- aborting feed", status_str(cst),
			  pos, (int)token);
		return ERR_COMPUTE_FAIL;
	}
	c->kv.n_pos++;
	fed_ids_append(c, token);
	return pos + 1;
}

static int context_feed_reg(context *c, int reg) {
	if (c->kv.n_pos >= c->n_ctx)
		return ERR_INVALID_ARG;
	fed_ids_sync(c);
	int			pos = c->kv.n_pos;
	status_code cst =
		compute_forward(&c->m, &c->kv, &c->scratch, TOKEN_FROM_REG(reg), pos, c->flash_attn, NULL);
	if (cst == ERR_INTERRUPTED || cst == ERR_UNSUPPORTED)
		return cst;
	if (cst != OK) {
		ERROR("compute_forward failed: %s at pos=%d (device-fed token) -- aborting feed",
			  status_str(cst), pos);
		return ERR_COMPUTE_FAIL;
	}
	c->kv.n_pos++;
	return pos + 1;
}

static bool context_token_regs_usable(const context *c, bool sample) {
	const backend *b = c->backend;
	if (!b || !b->read_token_reg || c->decode_step || c->debug_forward)
		return false;
	if (sample ? !b->sample_to_reg : !b->argmax_to_reg)
		return false;
	if (c->m.mixed_backend_mode)
		return false;
	return !c->m.has_per_layer_embeddings || ple_build_dev_path_ok(c->backend, &c->m, 1);
}

static size_t context_kv_bytes_per_token(const context *c) {
	size_t head_row;
	if (c->kv.kv_quant == KV_QUANT_Q8_0) {
		size_t n_blocks = ((size_t)c->kv.head_dim_max + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
		head_row		= n_blocks * KV_Q8_0_BLOCK_BYTES;
	} else {
		head_row = (size_t)c->kv.head_dim_max * sizeof(uint16_t);
	}
	return 2 * (size_t)c->kv.n_kv_heads_max * head_row *
		   (size_t)(c->kv.n_kv_layers > 0 ? c->kv.n_kv_layers : 1);
}

static size_t context_slot_bytes_per_token(const context *c) {
	return c->m.recipe ? mem_plan_row_bytes(c->m.recipe->mem) : 0;
}

static int pipelined_chunk_size(int chunk, int n_tokens) {
	int spread = (n_tokens / PIPELINE_TARGET_CHUNKS) & ~3;
	return MAX(PIPELINE_MIN_CHUNK, MIN(chunk, spread));
}

static int context_prefill_chunk_size(const context *c, int n_threads) {
	if (n_threads < 1)
		n_threads = 1;
	size_t		   ws_target = PREFILL_CHUNK_WS_TARGET_BYTES;
	cpu_cache_info cpu		 = backend_host_cpu_info();
	if (cpu.l2_bytes > 0) {
		size_t scaled = cpu.l2_bytes * (size_t)n_threads;
		if (scaled < (1ull << 20))
			scaled = (1ull << 20);
		if (scaled > PREFILL_CHUNK_WS_TARGET_BYTES)
			scaled = PREFILL_CHUNK_WS_TARGET_BYTES;
		ws_target = scaled;
	}
	size_t kv_per_tok	= context_kv_bytes_per_token(c);
	int	   chunk		= (int)(ws_target / (kv_per_tok > 0 ? kv_per_tok : 1));
	size_t slot_per_tok = context_slot_bytes_per_token(c);
	if (slot_per_tok > 0) {
		int by_slots = (int)(ws_target / slot_per_tok);
		if (by_slots < chunk)
			chunk = by_slots;
	}
	int floor = 4 * n_threads;
	if (floor < 32)
		floor = 32;
	if (floor > 512)
		floor = 512;
	if (chunk > 512)
		chunk = 512;
	if (chunk < floor)
		chunk = floor;
	else
		chunk &= ~3;
	if (chunk < floor)
		chunk = floor;
	return chunk;
}

static status_code pipelined_prefill_done(void *ud, int offset, int size) {
	pipelined_prefill *pf = ud;
	pf->done			  = offset + size;
	if (pf->prog)
		progress_update(pf->prog, (uint64_t)pf->done);
	if (pf->done >= pf->n)
		return OK;
	if (pf->c->interrupt)
		return ERR_INTERRUPTED;
	if (pf->c->yield)
		pf->c->yield(pf->c->yield_ud);
	return OK;
}

int context_feed_tokens_batch(context *c, const int32_t *tokens, int n, bool quiet) {
	if (n <= 0)
		return 0;
	if (c->kv.n_pos + n > c->n_ctx)
		return ERR_INVALID_ARG;
	if (mtp_active(c) && c->mtp)
		return mtp_feed_tokens_batch(c, tokens, n, quiet);
	fed_ids_sync(c);

	int pos = c->kv.n_pos;

	status_code est = compute_scratch_ensure(&c->scratch, &c->m, c->kv.n_ctx);
	if (est != OK)
		return (int)est;
	int chunk = context_prefill_chunk_size(c, tpool_n_threads(tpool_fetch_pool()));
	compute_scratch_reserve_rows(&c->m, &c->scratch, chunk);
	if (chunk > n)
		chunk = n;
	progress prog;
	bool	 show_progress = context_progress_open(c, &prog, n, quiet);

	prefill_progress  pp		  = {0};
	layer_progress_cb saved_cb	  = c->scratch.layer_cb;
	void			 *saved_cb_ud = c->scratch.layer_cb_ud;
	if (show_progress) {
		pp.prog			= &prog;
		pp.total_tokens = n;
		pp.chained_cb	= saved_cb;
		pp.chained_ud	= saved_cb_ud;
		compute_set_layer_progress_cb(&c->scratch, prefill_progress_on_layer, &pp);
	}

	int			status		 = ERR_COMPUTE_FAIL;
	int			chunk_offset = 0;
	status_code coop_st		 = ERR_UNSUPPORTED;
	if (coop_usable(c->coop, c, n)) {
		compute_set_layer_progress_cb(&c->scratch, NULL, NULL);
		coop_st = coop_prefill(c->coop, c, tokens, n, pos, chunk, show_progress ? &prog : NULL,
							   saved_cb, saved_cb_ud);
		if (show_progress)
			compute_set_layer_progress_cb(&c->scratch, prefill_progress_on_layer, &pp);
		else
			compute_set_layer_progress_cb(&c->scratch, saved_cb, saved_cb_ud);
	}
	if (coop_st != OK && coop_st != ERR_UNSUPPORTED) {
		status = coop_st;
		goto fail;
	}
	if (coop_st != OK && n > chunk && compute_prefill_pipelinable(&c->m)) {
		chunk				 = pipelined_chunk_size(chunk, n);
		pipelined_prefill pf = {.c = c, .prog = show_progress ? &prog : NULL, .n = n};
		compute_set_layer_progress_cb(&c->scratch, NULL, NULL);
		status_code pst = compute_forward_prefill_pipelined(
			&c->m, &c->kv, &c->scratch, tokens, n, pos, chunk, c->flash_attn,
			c->scratch.logits_host, pipelined_prefill_done, &pf);
		compute_set_layer_progress_cb(&c->scratch, saved_cb, saved_cb_ud);
		chunk_offset = pf.done;
		if (pst == ERR_INTERRUPTED) {
			status = ERR_INTERRUPTED;
			goto fail;
		}
		if (pst != OK) {
			ERROR("pipelined prefill failed: %s after %d/%d tokens -- prompt processing aborted",
				  status_str(pst), pf.done, n);
			status = ERR_COMPUTE_FAIL;
			goto fail;
		}
	} else if (coop_st != OK)
		for (chunk_offset = 0; chunk_offset < n; chunk_offset += chunk) {
			if (c->interrupt) {
				status = ERR_INTERRUPTED;
				goto fail;
			}

			int chunk_size = MIN(chunk, n - chunk_offset);
			prefill_progress_start_chunk(&pp, chunk_offset, chunk_size);

			status_code cfb_st = compute_forward_batch(
				&c->m, &c->kv, &c->scratch, tokens + chunk_offset, chunk_size, pos + chunk_offset,
				c->flash_attn, (chunk_offset + chunk_size == n) ? c->scratch.logits_host : NULL);
			if (cfb_st == ERR_INTERRUPTED) {
				status = ERR_INTERRUPTED;
				goto fail;
			}
			if (cfb_st != OK) {
				ERROR("compute_forward_batch failed: %s at chunk_offset=%d chunk_size=%d -- "
					  "prompt processing aborted",
					  status_str(cfb_st), chunk_offset, chunk_size);
				status = ERR_COMPUTE_FAIL;
				goto fail;
			}
			if (chunk_offset + chunk_size < n) {
				if (c->backend && c->backend->synchronize)
					c->backend->synchronize(c->backend);
				if (c->yield)
					c->yield(c->yield_ud);
			}
		}

	if (show_progress) {
		compute_set_layer_progress_cb(&c->scratch, saved_cb, saved_cb_ud);
		progress_finish(&prog);
	}

	c->kv.n_pos += n;
	for (int i = 0; i < n; i++)
		fed_ids_append(c, tokens[i]);
	return pos + n;

fail:
	if (show_progress) {
		compute_set_layer_progress_cb(&c->scratch, saved_cb, saved_cb_ud);
		progress_finish(&prog);
	}
	c->kv.n_pos += chunk_offset;
	for (int i = 0; i < chunk_offset; i++)
		fed_ids_append(c, tokens[i]);
	return status;
}

status_code context_prefill_branches(context *c, const int32_t *const *seqs, const int *lens,
									 int n_seq, float *logits_out) {
	if (!c || !seqs || !lens || !logits_out || n_seq < 2)
		return ERR_INVALID_ARG;
	const kvcache_hybrid *h = c->kv.hybrid;
	if (!c->m.arch_info || !c->m.arch_info->hybrid_shortconv || !h || !h->conv_state ||
		h->recurrent_total > 0 || h->conv_buf || h->state_buf || h->latent_buf ||
		c->kv.n_mirrors > 0 || !c->kv.backend || !backend_has_cap(c->kv.backend, BCAP_IS_HOST))
		return ERR_UNSUPPORTED;

	const int base	= c->kv.n_pos;
	int		  total = 0;
	for (int i = 0; i < n_seq; i++) {
		if (lens[i] < 1 || base + lens[i] > c->kv.n_ctx)
			return ERR_INVALID_ARG;
		total += lens[i];
	}
	if (total > PREFILL_BRANCHES_MAX_ROWS)
		return ERR_UNSUPPORTED;
	if (c->interrupt)
		return ERR_INTERRUPTED;

	status_code st = compute_scratch_ensure(&c->scratch, &c->m, c->kv.n_ctx);
	if (st != OK)
		return st;
	compute_scratch_reserve_rows(&c->m, &c->scratch, total);

	int32_t		   *tokens	 = xmalloc((size_t)total * sizeof(*tokens));
	int			   *seg_rows = xmalloc((size_t)n_seq * sizeof(*seg_rows));
	int			   *seg_pos	 = xmalloc((size_t)n_seq * sizeof(*seg_pos));
	kvcache		  **caches	 = xcalloc((size_t)n_seq, sizeof(*caches));
	kvcache		   *views	 = xcalloc((size_t)n_seq, sizeof(*views));
	kvcache_hybrid *states	 = xcalloc((size_t)n_seq, sizeof(*states));
	int				row		 = 0;
	for (int i = 0; i < n_seq; i++) {
		memcpy(tokens + row, seqs[i], (size_t)lens[i] * sizeof(*tokens));
		row += lens[i];
		seg_rows[i]			 = lens[i];
		seg_pos[i]			 = base;
		states[i]			 = *h;
		states[i].conv_state = xnew(float, h->conv_total);
		memcpy(states[i].conv_state, h->conv_state, h->conv_total * sizeof(float));
		views[i]		= c->kv;
		views[i].hybrid = &states[i];
		caches[i]		= &views[i];
	}

	st = compute_forward_segments(&c->m, caches, &c->scratch, tokens, seg_rows, seg_pos, n_seq,
								  c->flash_attn, logits_out);

	for (int i = 0; i < n_seq; i++)
		xfree(states[i].conv_state);
	xfree(states);
	xfree(views);
	xfree(caches);
	xfree(seg_pos);
	xfree(seg_rows);
	xfree(tokens);
	return st;
}

static void debug_print_logits(context *c) {
	buffer *logits = compute_logits_device(&c->scratch);
	if (c->backend && c->backend->argmax) {
		ensure_sync(c->backend);
		backend *owner = logits->owner ? logits->owner : c->backend;
		if (owner->buffer_read_f32) {
			owner->buffer_read_f32(owner, logits, c->scratch.logits_host, c->m.vocab_size);
		}
	}
	int	   vocab = c->m.vocab_size;
	float *lg	 = c->scratch.logits_host;

	str_builder sb;
	sb_init(&sb);
	if (vocab <= 128) {
		char head[64];
		snprintf(head, sizeof(head), "full logits (vocab=%d):", vocab);
		sb_puts(&sb, head);
		for (int i = 0; i < vocab; i++) {
			char piece[48];
			snprintf(piece, sizeof(piece), " [%d]=%.6f", i, lg[i]);
			sb_puts(&sb, piece);
		}
		sb_putc(&sb, '\n');
	}

	sampler_top_k_entry top[8];
	int					n_top = sampler_top_k(lg, vocab, 8, top);
	sb_puts(&sb, "top logits:");
	for (int i = 0; i < n_top; i++) {
		char piece[48];
		snprintf(piece, sizeof(piece), " [%d]=%.4f", top[i].i, top[i].v);
		sb_puts(&sb, piece);
	}
	DEBUG("%s", sb.p);
	sb_free(&sb);
}

static void context_sync_device_history(context *c) {
	const sampler *s = &c->samp;
	if (s->repeat_penalty == 1.0f)
		return;
	if (c->device_hist_valid && s->observed - c->device_hist_obs == c->device_hist_appends)
		return;
	int32_t window[DEVICE_SAMPLE_HIST_CAP];
	int		n = sampler_recent_window(s, window, DEVICE_SAMPLE_HIST_CAP);
	if (c->backend->sample_history_set(c->backend, c->device_hist_slot, window, n) != OK)
		return;
	c->device_hist_valid   = true;
	c->device_hist_obs	   = s->observed;
	c->device_hist_appends = 0;
}

static status_code context_device_pick(context *c, const buffer *logits, bool sample,
									   int32_t *tok) {
	if (!sample)
		return c->backend->argmax(c->backend, logits, c->m.vocab_size, tok);
	device_sample_params params;
	sampler_device_params(&c->samp, c->m.vocab_size, c->device_hist_slot, &params);
	status_code st = c->backend->sample(c->backend, logits, c->m.vocab_size, &params, tok);
	if (st == OK)
		c->device_hist_appends++;
	return st;
}

static status_code context_device_pick_reg(context *c, const buffer *logits, bool sample, int reg) {
	if (!sample)
		return c->backend->argmax_to_reg(c->backend, logits, c->m.vocab_size, reg);
	device_sample_params params;
	sampler_device_params(&c->samp, c->m.vocab_size, c->device_hist_slot, &params);
	status_code st = c->backend->sample_to_reg(c->backend, logits, c->m.vocab_size, &params, reg);
	if (st == OK)
		c->device_hist_appends++;
	return st;
}

bool context_can_sample_on_device(const context *c) {
	if (!c->backend || c->debug_forward || (c->m.arch_info && c->m.arch_info->is_hybrid_recurrent))
		return false;
	bool greedy = (c->samp.temperature <= 0.0f || c->samp.top_k == 1) &&
				  c->samp.repeat_penalty == 1.0f && c->backend->argmax;
	return greedy || sampler_device_eligible(&c->samp, c->backend, c->m.vocab_size);
}

status_code context_sample_device_row(context *c, const buffer *row, int32_t *tok) {
	if (!context_can_sample_on_device(c))
		return ERR_UNSUPPORTED;
	bool sample = sampler_device_eligible(&c->samp, c->backend, c->m.vocab_size);
	if (sample)
		context_sync_device_history(c);
	return context_device_pick(c, row, sample, tok);
}

int32_t context_sample_next(context *c) {
	if (c->has_presampled) {
		c->has_presampled = false;
		sampler_observe(&c->samp, c->presampled_token);
		return c->presampled_token;
	}
	if (c->debug_forward)
		debug_print_logits(c);
	bool greedy = (c->samp.temperature <= 0.0f || c->samp.top_k == 1) &&
				  c->samp.repeat_penalty == 1.0f && c->backend && c->backend->argmax;
	bool sample = sampler_device_eligible(&c->samp, c->backend, c->m.vocab_size);
	if (!c->logits_on_host && (greedy || sample)) {
		if (sample)
			context_sync_device_history(c);
		int32_t		idx;
		status_code st = context_device_pick(c, compute_logits_device(&c->scratch), sample, &idx);
		if (st == OK) {
			sampler_observe(&c->samp, idx);
			return idx;
		}
	}
	float  *logits = compute_logits_host_view(&c->scratch);
	int32_t tok	   = sampler_sample(&c->samp, logits, c->m.vocab_size);
	sampler_observe(&c->samp, tok);
	return tok;
}

static void sub_token_cb(int layer_idx, int n_layers, int token_progress, int batched, void *ud) {
	UNUSED(batched);
	context *c = ud;
	if (!monitor_active(c->monitor))
		return;
	moe_stats_summary ms;
	moe_stream_summarize(&c->m, &ms);
	monitor_record_layer_event(c->monitor, c->monitor_session, c->monitor_request,
							   &c->layer_tracker, layer_idx, n_layers, token_progress, &ms);
	if (!monitor_has_clients(c->monitor))
		return;
	uint64_t now = time_us();
	if (now - c->monitor_last_device_stats_us >= 500000) {
		monitor_emit_device_stats(c->monitor, c, "live");
		c->monitor_last_device_stats_us = now;
	}
	if (now - c->monitor_last_live_metrics_us < 200000)
		return;
	const char *phase = c->layer_tracker.phase;
	if (!phase || strcmp(phase, "decode") == 0)
		return;
	if (c->monitor_prefill_start_us && c->monitor_prefill_tokens > 0) {
		uint64_t turn_start = c->monitor_turn_start_us ? c->monitor_turn_start_us : now;
		double	 elapsed_ms = (double)(now - c->monitor_prefill_start_us) / 1000.0;
		double	 total_ms	= (double)(now - turn_start) / 1000.0;
		double	 frac		= n_layers > 0 ? (double)layer_idx / (double)n_layers : 0.0;
		if (frac > 1.0)
			frac = 1.0;
		int				done = (int)(frac * (double)c->monitor_prefill_tokens);
		monitor_metrics mm	 = {
			.total_ms		   = total_ms,
			.prefill_ms		   = elapsed_ms,
			.prefill_tps	   = elapsed_ms > 0 ? (double)done * 1000.0 / elapsed_ms : 0.0,
			.tokens_per_sec	   = total_ms > 0 ? (double)done * 1000.0 / total_ms : 0.0,
			.prompt_tokens	   = c->monitor_prefill_tokens,
			.completion_tokens = 0,
		};
		monitor_emit_metrics(c->monitor, c->monitor_session, c->monitor_request, "prefill", &mm);
		c->monitor_last_live_metrics_us = now;
	}
}

static void monitor_setup_cb(context *c, const char *phase, int token_idx, int phase_tokens) {
	if (!monitor_active(c->monitor))
		return;
	c->scratch.monitor_session = c->monitor_session;
	c->scratch.monitor_request = c->monitor_request;
	monitor_begin_phase(&c->layer_tracker, phase, token_idx, phase_tokens);
	compute_set_layer_progress_cb(&c->scratch, sub_token_cb, c);
}

static int context_decode_loop(context *c, int max_tokens, const sampler_params *samp,
							   void (*on_token)(int32_t, const char *, int, void *), void *ud,
							   uint64_t ttft_start_us, uint64_t *out_ttft_us,
							   bool *out_unfed_tail) {
	int	 generated		  = 0;
	bool ttft_captured	  = (out_ttft_us == NULL);
	bool decode_on_device = samp && c->backend && !c->debug_forward &&
							!(c->m.arch_info && c->m.arch_info->is_hybrid_recurrent);
	bool device_sample =
		decode_on_device && sampler_device_eligible(&c->samp, c->backend, c->m.vocab_size);
	bool device_pick =
		device_sample || (decode_on_device && samp->repeat_penalty == 1.0f &&
						  (samp->temperature <= 0.0f || samp->top_k == 1) && c->backend->argmax);
	if (device_sample)
		context_sync_device_history(c);
	bool	 pipelined		 = device_pick && context_token_regs_usable(c, device_sample);
	bool	 has_fed_tok	 = false;
	int32_t	 last_fed_tok	 = -1;
	uint64_t last_poll_us	 = 0;
	uint64_t decode_start_us = time_us();

	for (int i = 0; max_tokens < 0 || i < max_tokens; i++) {
		if (c->interrupt)
			break;
		if (monitor_active(c->monitor)) {
			uint64_t now_us = time_us();
			if (now_us - last_poll_us >= MONITOR_POLL_INTERVAL_US) {
				monitor_poll(c->monitor);
				last_poll_us = now_us;
			}
		}
		monitor_setup_cb(c, "decode", i, i + 1);

		uint64_t sampling_t0 = 0;
		monitor_phase_begin(c, "sampling", 1, &sampling_t0);
		int32_t tok		  = 0;
		bool	spec_fed  = false;
		bool	host_redo = false;
		int		pre_rc	  = 0;
		if (pipelined) {
			int			reg = i % BACKEND_TOKEN_REGS;
			status_code st =
				context_device_pick_reg(c, compute_logits_device(&c->scratch), device_sample, reg);
			if (st == OK) {
				pre_rc	 = context_feed_reg(c, reg);
				spec_fed = pre_rc >= 0;
				if (pre_rc == ERR_UNSUPPORTED) {
					pipelined = false;
					pre_rc	  = 0;
				}
				st = c->backend->read_token_reg(c->backend, reg, &tok);
			}
			if (st == OK) {
				sampler_observe(&c->samp, tok);
			} else {
				WARN("device token pipeline failed (%s); falling back to host sampling",
					 status_str(st));
				if (spec_fed)
					c->kv.n_pos--;
				spec_fed	= false;
				pre_rc		= 0;
				pipelined	= false;
				device_pick = false;
				host_redo	= true;
			}
		} else if (device_pick && !c->logits_on_host) {
			status_code st =
				context_device_pick(c, compute_logits_device(&c->scratch), device_sample, &tok);
			if (st == OK) {
				sampler_observe(&c->samp, tok);
			} else {
				WARN("device argmax failed (%s); falling back to host sampling", status_str(st));
				device_pick = false;
				host_redo	= true;
			}
		} else {
			tok = context_sample_next(c);
		}
		if (host_redo) {
			if (has_fed_tok) {
				c->kv.n_pos--;
				int rc = context_feed_token_inner(c, last_fed_tok, c->scratch.logits_host);
				if (rc < 0) {
					ERROR("device-argmax fallback redo failed (rc=%d); poisoning session", rc);
					c->session_poisoned = true;
					break;
				}
			}
			tok = context_sample_next(c);
		}
		monitor_phase_end(c, "sampling", 1, sampling_t0);
		if (tokenizer_is_eog(&c->tok, tok)) {
			if (spec_fed)
				c->kv.n_pos--;
			break;
		}
		char	 piece[256];
		uint64_t detok_t0 = 0;
		monitor_phase_begin(c, "detokenize", 1, &detok_t0);
		int pn = tokenizer_decode(&c->tok, &tok, 1, piece, sizeof(piece), &c->scratch.prof);
		monitor_phase_end(c, "detokenize", 1, detok_t0);
		if (pn < 0)
			pn = 0;
		piece[pn] = '\0';
		if (on_token || monitor_active(c->monitor)) {
			if (!ttft_captured) {
				if (out_ttft_us)
					*out_ttft_us = time_us() - ttft_start_us;
				ttft_captured = true;
			}
			if (on_token)
				on_token(tok, piece, pn, ud);
			if (monitor_active(c->monitor)) {
				monitor_emit_token(c->monitor, c->monitor_session, c->monitor_request, i, tok,
								   c->kv.n_pos - 1 - (spec_fed ? 1 : 0), piece, pn);
				context_monitor_note_token(c);
			}
		}
		generated++;
		float *logits_out = device_pick ? NULL : c->scratch.logits_host;
		int	   rc;
		if (spec_fed) {
			fed_ids_append(c, tok);
			rc = c->kv.n_pos;
		} else if (pre_rc < 0) {
			rc = pre_rc;
		} else {
			rc = context_feed_token_inner(c, tok, logits_out);
		}
		if (rc == ERR_COMPUTE_FAIL) {
			ERROR("decode aborted: device compute error at token %d (pos=%d)", i, c->kv.n_pos);
			c->session_poisoned = true;
			*out_unfed_tail		= true;
			break;
		}
		if (rc == ERR_INTERRUPTED) {
			if (c->m.arch_info && c->m.arch_info->is_hybrid_recurrent)
				c->session_poisoned = true;
			*out_unfed_tail = true;
			break;
		}
		if (rc < 0) {
			c->context_limit_hit = true;
			*out_unfed_tail		 = true;
			break;
		}
		has_fed_tok	 = true;
		last_fed_tok = tok;
		if (c->yield && !c->decode_step)
			c->yield(c->yield_ud);
	}

	compute_set_layer_progress_cb(&c->scratch, NULL, NULL);
	return generated;
}

static void send_generation_end(context *c, int generated, double pf_tps, double dec_tps,
								double ttft_ms) {
	moe_stats_summary ms;
	moe_stream_summarize(&c->m, &ms);
	monitor_emit_end(c->monitor, c->monitor_session, c->monitor_request, generated, pf_tps, dec_tps,
					 ttft_ms, &ms);
}

void context_monitor_send_start(context *c) {
	if (c->monitor_request_auto)
		c->monitor_request++;
	if (monitor_active(c->monitor)) {
		c->scratch.monitor_session = c->monitor_session;
		c->scratch.monitor_request = c->monitor_request;
	}
	monitor_emit_start(c->monitor, c->monitor_session, c->monitor_request, c->monitor_kind,
					   c->monitor_label, c->monitor_slot, c->monitor_session_key,
					   c->m.arch_info ? c->m.arch_info->gguf_name : "?", c->m.n_layers, c->m.dim,
					   c->n_ctx, c->m.vocab_size, c->m.arch_info ? c->m.arch_info->is_moe : 0,
					   c->m.moe.n_experts, c->m.moe.n_experts_used);
}

static void context_debug_print_feed(context *c, const char *phase, const int32_t *tokens,
									 int n_tokens, int pos_start) {
	if (!c->debug_prompt || n_tokens <= 0)
		return;

	size_t max_out = 16;
	for (int i = 0; i < n_tokens; i++) {
		int32_t id = tokens[i];
		if (id >= 0 && (size_t)id < c->tok.n_tokens)
			max_out += c->tok.tokens[id].text_len;
	}
	char *text = xmalloc(max_out + 1);
	int	  len  = tokenizer_decode(&c->tok, tokens, n_tokens, text, (int)max_out + 1, NULL);

	char preview[80];
	if (len >= 0) {
		snprintf(preview, sizeof(preview), "%s", text);
		for (char *p = preview; *p; p++)
			if (*p == '\n')
				*p = ' ';
	} else {
		snprintf(preview, sizeof(preview), "<decode failed>");
	}
	xfree(text);

	log_tag("PMT", "%-7s %3d tok  pos[%d..%d)  \"%s\"", phase, n_tokens, pos_start,
			pos_start + n_tokens, preview);
}

static prefill_result context_prefill_tokens_internal(context *c, const int32_t *tokens,
													  int n_tokens, const char *phase, bool quiet,
													  bool observe_tokens) {
	prefill_result result = {0};
	monitor_setup_cb(c, phase, 0, n_tokens);
	context_debug_print_feed(c, phase, tokens, n_tokens, c->kv.n_pos);
	uint64_t t_start			= time_us();
	c->monitor_prefill_start_us = t_start;
	c->monitor_prefill_tokens	= n_tokens;
	if (!c->monitor_turn_start_us)
		c->monitor_turn_start_us = t_start;
	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, phase, "begin", 0,
						   n_tokens);
	result.rc = context_feed_tokens_batch(c, tokens, n_tokens, quiet);
	ensure_sync(c->backend);
	uint64_t t_end = time_us();
	result.us	   = t_end - t_start;
	result.tps	   = n_tokens > 0 ? n_tokens * 1.0e6 / (double)result.us : 0.0;
	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, phase, "end",
						   result.us / 1000, n_tokens);
	if (observe_tokens)
		for (int i = 0; i < n_tokens; i++)
			sampler_observe(&c->samp, tokens[i]);
	monitor_emit_prefill(c->monitor, c->monitor_session, c->monitor_request, n_tokens,
						 result.us / 1000, result.tps);
	return result;
}

prefill_result context_prefill_tokens(context *c, const int32_t *tokens, int n_tokens,
									  const char *phase, bool quiet) {
	return context_prefill_tokens_internal(c, tokens, n_tokens, phase, quiet, true);
}

static void print_metrics(const char *spec, double pp, double tg, double ttft_ms,
						  const mtp_stats *mtp) {
	char		buf[160];
	size_t		pos	  = 0;
	const char *p	  = spec;
	int			first = 1;

	while (*p) {
		const char *seg = p;
		while (*p && *p != ',' && *p != ' ')
			p++;
		size_t seg_len = (size_t)(p - seg);
		while (*p == ',' || *p == ' ')
			p++;
		if (seg_len == 0)
			continue;

		char part[64];
		if (seg_len == 2 && (seg[0] | 0x20) == 'p' && (seg[1] | 0x20) == 'p')
			snprintf(part, sizeof(part), "PP: %.2f t/s", pp);
		else if (seg_len == 2 && (seg[0] | 0x20) == 't' && (seg[1] | 0x20) == 'g')
			snprintf(part, sizeof(part), "TG: %.2f t/s", tg);
		else if (seg_len == 4 && (seg[0] | 0x20) == 't' && (seg[1] | 0x20) == 't' &&
				 (seg[2] | 0x20) == 'f' && (seg[3] | 0x20) == 't') {
			if (ttft_ms >= 0)
				snprintf(part, sizeof(part), "TTFT: %.2f ms", ttft_ms);
			else
				snprintf(part, sizeof(part), "TTFT: --");
		} else if (seg_len == 3 && (seg[0] | 0x20) == 'm' && (seg[1] | 0x20) == 't' &&
				   (seg[2] | 0x20) == 'p' && mtp) {
			if (mtp->drafted > 0)
				snprintf(part, sizeof(part), "MTP: %llu/%llu (%.1f%%)",
						 (unsigned long long)mtp->accepted, (unsigned long long)mtp->drafted,
						 100.0 * (double)mtp->accepted / (double)mtp->drafted);
			else
				snprintf(part, sizeof(part), "MTP: --");
		} else
			continue;

		const char *sep	   = first ? "" : " | ";
		size_t		seplen = strlen(sep);
		size_t		plen   = strlen(part);
		if (pos + seplen + plen + 1 >= sizeof(buf))
			break;
		memcpy(buf + pos, sep, seplen);
		pos += seplen;
		memcpy(buf + pos, part, plen);
		pos += plen;
		first = 0;
	}
	buf[pos] = '\0';
	if (pos > 0 && log_get_level() <= LOG_INFO) {
		FILE *out = stderr;
		if (log_color_enabled())
			fprintf(out, "\033[35m[ %s ]\033[0m\n", buf);
		else
			fprintf(out, "[ %s ]\n", buf);
	}
}

static int run_generation(context *c, const int32_t *tokens, int n_tokens, int max_tokens,
						  const sampler_params *samp,
						  void (*on_token)(int32_t, const char *, int, void *), void *ud,
						  int show_pp_tg, const char *metrics_spec, uint64_t t_turn_start_us,
						  bool *out_unfed_tail, const kv_reuse_plan *plan) {
	context_monitor_send_start(c);
	bool prof_was_on = c->scratch.prof.enabled;

	int32_t n_pos_before = c->kv.n_pos;
	int		shifted		 = 0;
	for (int i = 0; i < plan->n; i++)
		shifted += plan->chunks[i].n_rows;
	c->last_prompt_cached = MAX(c->last_prompt_tokens - (n_tokens - shifted), 0);
	prefill_result pf	  = context_prefill_with_plan(c, tokens, n_tokens, plan, "prefill", false);
	c->last_prefill_us	  = pf.us;
	if (pf.rc >= 0)
		c->last_prompt_cached = MAX(c->last_prompt_tokens - pf.n_fed, 0);
	if (pf.rc == ERR_INTERRUPTED) {
		ERROR("prefill interrupted at pos %d of %d -- session poisoned, resetting before "
			  "the next turn",
			  n_pos_before, n_pos_before + n_tokens);
		c->session_poisoned = true;
		return 0;
	}
	if (pf.rc == ERR_COMPUTE_FAIL) {
		ERROR("prompt processing failed (device compute error at pos=%d); session poisoned",
			  c->kv.n_pos);
		c->session_poisoned = true;
		return ERR_COMPUTE_FAIL;
	}
	if (pf.rc < 0) {
		ERROR("prompt too long (pos=%d, ctx=%d)", c->kv.n_pos, c->n_ctx);
		return ERR_INVALID_ARG;
	}
	if (prof_was_on) {
		profile_set_wall(&c->scratch.prof, pf.us);
		profile_print(&c->scratch.prof, "prefill", stderr);
		recipe_exec_profile_report(c->m.recipe, "prefill", stderr);
		profile_reset(&c->scratch.prof);
	}

	sampler_set_params(&c->samp, samp->temperature, samp->top_k, samp->top_p, samp->min_p,
					   samp->repeat_penalty, samp->repeat_last_n);

	uint64_t t_dec_start	 = time_us();
	c->monitor_token_lat_n	 = 0;
	c->monitor_last_token_us = 0;
	uint64_t ttft_us		 = 0;
	int		 generated		 = -1;
	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, "decode", "begin", 0,
						   max_tokens);
	if (c->mtp)
		generated =
			mtp_decode_loop(c, max_tokens, on_token, ud, t_turn_start_us, &ttft_us, out_unfed_tail);
	if (generated < 0)
		generated = context_decode_loop(c, max_tokens, samp, on_token, ud, t_turn_start_us,
										&ttft_us, out_unfed_tail);
	ensure_sync(c->backend);
	uint64_t t_dec_end = time_us();
	if (monitor_active(c->monitor))
		monitor_emit_phase(c->monitor, c->monitor_session, c->monitor_request, "decode", "end",
						   (t_dec_end - t_dec_start) / 1000, generated > 0 ? generated : 0);

	uint64_t	decode_us	= t_dec_end - t_dec_start;
	double		decode_tps	= generated > 0 ? generated * 1.0e6 / (double)decode_us : 0.0;
	double		ttft_ms		= (double)ttft_us / 1000.0;
	uint64_t	total_us	= time_us() - t_turn_start_us;
	const char *stop_reason = generated < 0 || c->session_poisoned ? "error"
							  : c->interrupt					   ? "cancelled"
							  : c->context_limit_hit || (max_tokens >= 0 && generated >= max_tokens)
								  ? "length"
								  : "stop";
	(void)stop_reason;
	if (monitor_active(c->monitor)) {
		double p50, p95, p99;
		monitor_latency_percentiles(c, &p50, &p95, &p99);
		monitor_metrics mm = {
			.ttft_ms		   = ttft_ms,
			.total_ms		   = (double)total_us / 1000.0,
			.prefill_ms		   = (double)pf.us / 1000.0,
			.prefill_tps	   = pf.tps,
			.decode_ms		   = (double)decode_us / 1000.0,
			.decode_tps		   = decode_tps,
			.itl_p50_ms		   = p50,
			.itl_p95_ms		   = p95,
			.itl_p99_ms		   = p99,
			.tokens_per_sec	   = total_us > 0 ? (double)generated * 1.0e6 / (double)total_us : 0.0,
			.prompt_tokens	   = c->last_prompt_tokens,
			.prompt_cached	   = c->last_prompt_cached,
			.completion_tokens = generated > 0 ? generated : 0,
		};
		monitor_emit_metrics(c->monitor, c->monitor_session, c->monitor_request, "done", &mm);
		monitor_emit_device_stats(c->monitor, c, "request");
		monitor_emit_cache(c->monitor, c, "request");
		monitor_emit_memory(c->monitor, c, config_get(), "request");
	}
	if (log_get_level() <= LOG_INFO)
		fputc('\n', stderr);
	if (show_pp_tg && metrics_spec && metrics_spec[0])
		print_metrics(metrics_spec, pf.tps, decode_tps, ttft_us > 0 ? ttft_ms : -1,
					  mtp_get_stats(c));
	mtp_print_stats(c);
	if (prof_was_on) {
		profile_set_wall(&c->scratch.prof, decode_us);
		profile_print(&c->scratch.prof, "decode", stderr);
		recipe_exec_profile_report(c->m.recipe, "decode", stderr);
	}

	send_generation_end(c, generated, pf.tps, decode_tps, ttft_ms);
	return generated;
}

static void assistant_capture_cb(int32_t id, const char *piece, int n, void *ud_) {
	assistant_capture_ud *ud = (assistant_capture_ud *)ud_;
	if (n > 0) {
		if (ud->len + (size_t)n + 1 > ud->cap) {
			ud->cap = (ud->len + (size_t)n + 1) * 2;
			ud->buf = xrealloc(ud->buf, ud->cap);
		}
		ud->last_piece_start = ud->len;
		memcpy(ud->buf + ud->len, piece, (size_t)n);
		ud->len += (size_t)n;
		ud->buf[ud->len] = '\0';
	}
	if (ud->on_token)
		ud->on_token(id, piece, n, ud->ud);
}

int32_t *context_ids_scratch(context *c, int n) {
	arr_ensure((void **)&(c->ids_buf.p), (n), &(c->ids_buf.cap), sizeof(*(c->ids_buf.p)));
	return c->ids_buf.p;
}

static void rollback_unfed_turn(context *c, size_t n_messages, char *prev_render,
								bool prev_think_open) {
	while (c->chat.n_messages > n_messages) {
		chat_message *m = &c->chat.messages[--c->chat.n_messages];
		xfree(m->role);
		xfree(m->content);
		xfree(m->reasoning_content);
		if (m->tool_calls)
			json_object_put(m->tool_calls);
		if (m->jinja_cache)
			jinja_value_free_persistent(m->jinja_cache);
		xfree(m->tool_call_id);
		xfree(m->name);
		xfree(m->hash_src);
		memset(m, 0, sizeof(*m));
	}
	if (prev_render) {
		xfree(c->chat.last_render);
		c->chat.last_render = prev_render;
	}
	c->chat.think_open = prev_think_open;
}

int context_chat_turn_msg(context *c, const chat_message *msg, bool add_generation_prompt,
						  int max_tokens, const sampler_params						 *samp,
						  void (*on_token)(int32_t, const char *, int, void *), void *ud,
						  const char *metrics_spec) {
	if (c->session_poisoned) {
		ERROR("session state is inconsistent after an earlier failed turn; "
			  "context_reset() required");
		return ERR_INTERNAL;
	}

	uint64_t t_turn_start = time_us();
	char	 errbuf[512];
	char	*turn_str;

	char  *prev_render	   = NULL;
	size_t prev_n_messages = c->chat.n_messages;
	bool   prev_think_open = c->chat.think_open;

	if (chat_template_add_turn_ex_steal(&c->chat, msg, add_generation_prompt, &turn_str,
										&prev_render, errbuf, sizeof(errbuf)) != OK) {
		ERROR("chat template render failed: %s", errbuf);
		rollback_unfed_turn(c, prev_n_messages, prev_render, prev_think_open);
		return ERR_FORMAT;
	}

	xfree(turn_str);

	int32_t *ids = context_ids_scratch(c, c->n_ctx + 1);

	profile_reset(&c->scratch.prof);
	int n = -1;
	fed_ids_sync(c);
	uint64_t tok_t0 = 0;
	monitor_phase_begin(c, "tokenize", 1, &tok_t0);
	if (!tail_encode_ids(c, ids, &n))
		goto restore_fail;
	monitor_phase_end(c, "tokenize", n > 0 ? n : 0, tok_t0);

	kv_reuse_plan plan;
	uint64_t	  resync_t0 = 0;
	monitor_phase_begin(c, "cache_resync", 0, &resync_t0);
	int32_t reuse = context_reuse_prefix(c, ids, n, &plan);
	monitor_phase_end(c, "cache_resync", reuse, resync_t0);
	c->last_prompt_tokens = n;
	if (c->idle.prefilled) {
		if (reuse > c->idle.reuse)
			for (int32_t i = c->idle.reuse; i < reuse; i++)
				sampler_observe(&c->samp, ids[i]);
		c->idle.prefilled = false;
	}

	assistant_capture_ud acap = {0};
	acap.on_token			  = on_token;
	acap.ud					  = ud;
	if (max_tokens > 0) {
		size_t estimate = (size_t)max_tokens * 4 + 1;
		acap.cap		= estimate > 1024 ? estimate : 1024;
		acap.buf		= xmalloc(acap.cap);
	}

	sync_set(c, c->chat.last_render, strlen(c->chat.last_render), n);

	bool unfed_tail = false;
	int	 generated =
		run_generation(c, ids + reuse, n - reuse, max_tokens, samp,
					   add_generation_prompt ? assistant_capture_cb : on_token, &acap, 1,
					   metrics_spec ? metrics_spec : "pp,tg", t_turn_start, &unfed_tail, &plan);

	if (unfed_tail && acap.buf && acap.len > acap.last_piece_start) {
		acap.len			  = acap.last_piece_start;
		acap.buf[acap.len]	  = '\0';
		acap.last_piece_start = acap.len;
	}

	if (generated < 0 && !c->session_poisoned) {
		xfree(c->chat.last_render);
		c->chat.last_render = prev_render;
		prev_render			= NULL;
	} else if (add_generation_prompt && generated > 0) {
		char *discard;
		char *rec_content	= NULL;
		char *rec_reasoning = NULL;
		chat_template_split_thinking(&c->chat, acap.buf ? acap.buf : "", &rec_reasoning,
									 &rec_content);
		chat_message am = {.role			  = (char *)"assistant",
						   .content			  = rec_content,
						   .reasoning_content = rec_reasoning};
		if (chat_template_add_turn_ex(&c->chat, &am, 0, &discard, errbuf, sizeof(errbuf)) == OK)
			xfree(discard);
		else if (!c->session_poisoned) {
			ERROR("failed to record assistant turn; session poisoned");
			c->session_poisoned = true;
		}
		xfree(rec_content);
		xfree(rec_reasoning);
	}

	xfree(prev_render);
	xfree(acap.buf);
	return generated;

restore_fail:
	rollback_unfed_turn(c, prev_n_messages, prev_render, prev_think_open);
	return ERR_INVALID_ARG;
}

int context_chat_turn(context *c, const char *role, const char *content, bool add_generation_prompt,
					  int max_tokens, const sampler_params						 *samp,
					  void (*on_token)(int32_t, const char *, int, void *), void *ud,
					  const char *metrics_spec) {
	chat_message m = {.role	   = (char *)(role ? role : "user"),
					  .content = (char *)(content ? content : "")};
	return context_chat_turn_msg(c, &m, add_generation_prompt, max_tokens, samp, on_token, ud,
								 metrics_spec);
}

int context_completion_ids(context *c, const int32_t *ids, int n, int max_tokens,
						   const sampler_params *samp,
						   void (*on_token)(int32_t, const char *, int, void *), void *ud) {
	if (!c || !ids || n < 0)
		return ERR_INVALID_ARG;
	uint64_t t_turn_start = time_us();

	c->last_prompt_tokens = n;

	fed_ids_sync(c);
	kv_reuse_plan plan;
	uint64_t	  resync_t0 = 0;
	monitor_phase_begin(c, "cache_resync", 0, &resync_t0);
	int32_t reuse = context_reuse_prefix(c, ids, n, &plan);
	monitor_phase_end(c, "cache_resync", reuse, resync_t0);

	bool unfed_tail = false;
	return run_generation(c, ids + reuse, n - reuse, max_tokens, samp, on_token, ud, 1, "",
						  t_turn_start, &unfed_tail, &plan);
}

int context_completion(context *c, const char *prompt, int max_tokens, const sampler_params *samp,
					   void (*on_token)(int32_t, const char *, int, void *), void *ud) {
	if (!prompt)
		return ERR_INVALID_ARG;

	int		 cap = c->n_ctx;
	int32_t *ids = context_ids_scratch(c, cap + 2);
	int		 n	 = 0;
	if (c->tok.add_bos && c->tok.bos_id >= 0)
		ids[n++] = c->tok.bos_id;

	profile_reset(&c->scratch.prof);
	uint64_t tok_t0 = 0;
	monitor_phase_begin(c, "tokenize", 1, &tok_t0);
	int r = tokenizer_encode_with_specials(&c->tok, prompt, 0, ids + n, cap - n, &c->scratch.prof);
	monitor_phase_end(c, "tokenize", r > 0 ? r : 0, tok_t0);
	if (r < 0)
		return ERR_INVALID_ARG;
	n += r;

	return context_completion_ids(c, ids, n, max_tokens, samp, on_token, ud);
}

static void *idle_prefill_thread(void *arg) {
	context *c = (context *)arg;
	char	 errbuf[512];

	char	   *r1 = NULL, *r2 = NULL, *header = NULL;
	status_code s1 =
		chat_template_preview_next_turn(&c->chat, "user", "a", false, &r1, errbuf, sizeof(errbuf));
	status_code s2 = (s1 == OK) ? chat_template_preview_next_turn(&c->chat, "user", "b", false, &r2,
																  errbuf, sizeof(errbuf))
								: ERR_FORMAT;
	if (s1 != OK || s2 != OK || c->interrupt)
		goto out;

	size_t header_bytes = str_lcp_len(r1, r2);
	if (header_bytes == 0)
		goto out;

	header = xmalloc(header_bytes + 1);
	memcpy(header, r1, header_bytes);
	header[header_bytes] = '\0';

	arr_ensure((void **)&(c->idle_ids_buf.p), (c->n_ctx + 1), &(c->idle_ids_buf.cap),
			   sizeof(*(c->idle_ids_buf.p)));
	int32_t *ids = c->idle_ids_buf.p;
	int n = tokenizer_encode_with_specials(&c->tok, header, 0, ids, c->n_ctx, &c->scratch.prof);
	if (n < 0 || c->interrupt)
		goto out;

	int header_count = n;
	if (header_count == 0)
		goto out;

	fed_ids_sync(c);
	int32_t reuse	   = fed_ids_common_prefix(c, ids, header_count);
	int32_t common_max = (int32_t)MIN(c->fed_ids.n, header_count);
	if (c->debug_prompt && reuse < common_max) {
		int	 lo = reuse > 5 ? reuse - 5 : 0;
		int	 hi = reuse + 10 < common_max ? reuse + 10 : common_max;
		char cached_buf[256], wanted_buf[256];
		int	 blen;
		blen = tokenizer_decode(&c->tok, c->fed_ids.p + lo, hi - lo, cached_buf, sizeof(cached_buf),
								NULL);
		if (blen < 0)
			blen = 0;
		for (int k = 0; k < blen; k++)
			if (cached_buf[k] == '\n')
				cached_buf[k] = ' ';
		cached_buf[blen] = '\0';
		blen = tokenizer_decode(&c->tok, ids + lo, hi - lo, wanted_buf, sizeof(wanted_buf), NULL);
		if (blen < 0)
			blen = 0;
		for (int k = 0; k < blen; k++)
			if (wanted_buf[k] == '\n')
				wanted_buf[k] = ' ';
		wanted_buf[blen] = '\0';
		log_tag("PMT", "idle mismatch at %d/%d: cached=\"%s\" wanted=\"%s\"", reuse, common_max,
				cached_buf, wanted_buf);
	}
	if (reuse >= header_count || c->interrupt)
		goto out;

	if (reuse < c->fed_ids.n && c->m.arch_info && c->m.arch_info->is_hybrid_recurrent)
		goto out;
	c->idle.prefilled		  = false;
	int32_t sync_saved_tok	  = c->sync_tok;
	char   *sync_saved_render = c->sync_render;
	c->sync_render			  = NULL;
	c->sync_tok				  = 0;
	if (reuse < c->fed_ids.n)
		context_rewind(c, reuse);

	int			   to_prefill = header_count - reuse;
	prefill_result pf =
		context_prefill_tokens_internal(c, ids + reuse, to_prefill, "idle", true, false);
	if (pf.rc < 0 || c->kv.n_pos != header_count || c->fed_ids.n != header_count) {
		context_rewind(c, reuse);
		c->sync_render = sync_saved_render;
		c->sync_tok	   = sync_saved_tok;
		if (pf.rc == ERR_COMPUTE_FAIL)
			c->session_poisoned = true;
		goto out;
	}

	xfree(sync_saved_render);
	sync_set(c, header, header_bytes, header_count);
	c->idle.reuse	  = reuse;
	c->idle.prefilled = true;
	DEBUG("idle-prefill: %d tokens [%d..%d)", to_prefill, reuse, header_count);

out:
	context_release_thread(c);
	xfree(header);
	xfree(r1);
	xfree(r2);
	return NULL;
}

void context_idle_prefill_start(context *c) {
	if (!c || c->idle.active)
		return;
	c->idle.active = true;
	context_release_thread(c);
	if (pthread_create(&c->idle.thread, NULL, idle_prefill_thread, c) != 0)
		c->idle.active = false;
}

void context_idle_prefill_wait(context *c) {
	if (!c || !c->idle.active)
		return;
	pthread_join(c->idle.thread, NULL);
	c->idle.active = false;
}
