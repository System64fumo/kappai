#ifndef MONITOR_H
#define MONITOR_H

#include "common.h"
#include "moe/moe_stream.h"
#include "monitor/address.h"

#include <pthread.h>
#include <stdatomic.h>

#define MONITOR_MAX_CLIENTS 8
#define MONITOR_HISTORY_MAX (512 * 1024)
#define MONITOR_MAX_DEVICES 32
#define MONITOR_DEVICE_NAME_MAX 64

typedef struct {
	char	 name[MONITOR_DEVICE_NAME_MAX];
	uint64_t busy_ns;
	uint64_t time_ns;
} monitor_device_sample;

typedef struct {
	int	   fd;
	char  *out;
	size_t out_len;
	size_t out_off;
	size_t out_cap;
} monitor_client;

typedef struct monitor {
	int					  fd;
	monitor_client		  clients[MONITOR_MAX_CLIENTS];
	_Atomic int			  n_clients;
	char				  address[MONITOR_ADDRESS_MAX];
	pthread_mutex_t		  mtx;
	char				 *history;
	size_t				  history_len;
	pthread_t			  thread;
	bool				  thread_started;
	_Atomic bool		  thread_stop;
	_Atomic uint64_t	  peak_vram_bytes;
	monitor_device_sample dev_samples[MONITOR_MAX_DEVICES];
} monitor;

status_code monitor_init(monitor *mon, const char *address);

void monitor_log_listening(const monitor *mon);

void monitor_send(monitor *mon, const char *json_fmt, ...) __attribute__((format(printf, 2, 3)));

void monitor_poll(monitor *mon);

void monitor_free(monitor *mon);

monitor *monitor_acquire(const char *address);

void monitor_release(monitor *mon);

static inline int monitor_active(const monitor *mon) {
	return mon && mon->fd >= 0;
}

static inline int monitor_has_clients(const monitor *mon) {
	return mon && mon->fd >= 0 &&
		   atomic_load_explicit(&((monitor *)mon)->n_clients, memory_order_relaxed) > 0;
}

extern _Atomic(monitor *) g_monitor;

struct model;
struct context;
struct config;
struct gguf_ctx;

void monitor_emit_model_identity(monitor *mon, const struct model *m);

void monitor_emit_runtime_config(monitor *mon, const struct context *c, const struct config *cfg);

void monitor_emit_memory(monitor *mon, const struct context *c, const struct config *cfg,
						 const char *phase);

void monitor_emit_cache(monitor *mon, const struct context *c, const char *phase);

void monitor_emit_device_stats(monitor *mon, const struct context *c, const char *phase);

void monitor_emit_load_phase_backend(monitor *mon, const char *backend_name);
void monitor_emit_load_phase_model_start(monitor *mon, const char *model_path);
void monitor_emit_load_phase_model_done(monitor *mon, uint64_t ms, int n_layers, int dim,
										int vocab_size);
void monitor_emit_load_phase_model_failed(monitor *mon, status_code err);

void monitor_emit_load_readahead_done(monitor *mon, uint64_t ms);
void monitor_emit_load_weights_progress(monitor *mon, int layer, int n_layers, double pct);
void monitor_emit_load_prefetch_mmap(monitor *mon, const char *path);
void monitor_emit_load_prefetch_done(monitor *mon, uint64_t ms);
void monitor_emit_load_upload_start(monitor *mon);
void monitor_emit_load_upload_done(monitor *mon, uint64_t ms);
void monitor_emit_load_pin_copy_start(monitor *mon, int n_experts, int n_workers);
void monitor_emit_load_pin_copy_done(monitor *mon, int n_experts, double mb, uint64_t ms);

void monitor_emit_start(monitor *mon, uint64_t session, uint64_t request, const char *kind,
						const char *label, int slot, uint64_t session_key, const char *arch_name,
						int n_layers, int dim, int n_ctx, int vocab_size, int is_moe, int n_experts,
						int n_experts_used);

void monitor_emit_prefill(monitor *mon, uint64_t session, uint64_t request, int n_tokens,
						  uint64_t ms, double tps);

typedef struct {
	const char *phase;
	uint64_t	phase_cumulative_start_us;
	int			phase_cumulative_tokens;
	uint64_t	last_send_ms;
	uint64_t	phase_start_us;
	int			token_idx;
	int			phase_tokens;
} monitor_layer_tracker;

void monitor_begin_phase(monitor_layer_tracker *t, const char *phase, int token_idx,
						 int phase_tokens);
void monitor_record_layer_event(monitor *mon, uint64_t session, uint64_t request,
								monitor_layer_tracker *t, int layer_idx, int n_layers,
								int tokens_done, const moe_stats_summary *moe);

void monitor_emit_token(monitor *mon, uint64_t session, uint64_t request, int token_idx,
						int32_t token_id, int pos, const char *piece, int piece_len);

void monitor_emit_end(monitor *mon, uint64_t session, uint64_t request, int tokens_generated,
					  double pp_tps, double tg_tps, double ttft_ms, const moe_stats_summary *moe);

void monitor_emit_moe_experts(monitor *mon, uint64_t session, uint64_t request, int layer,
							  int token_idx, const int32_t *expert_ids, const float *weights,
							  int K);

typedef struct {
	uint64_t	session;
	uint64_t	request;
	const char *phase;
	const char *mode;
	const char *endpoint;
	const char *stop_reason;
	int			stream;
	int			prompt_tokens;
	int			completion_tokens;
	int			prompt_cached;
	uint64_t	total_ms;
	double		ttft_ms;
} monitor_request_event;

void monitor_emit_request(monitor *mon, const monitor_request_event *ev);

void monitor_emit_phase(monitor *mon, uint64_t session, uint64_t request, const char *phase,
						const char *state, uint64_t ms, int tokens);

typedef struct {
	double ttft_ms;
	double total_ms;
	double prefill_ms;
	double prefill_tps;
	double decode_ms;
	double decode_tps;
	double itl_p50_ms;
	double itl_p95_ms;
	double itl_p99_ms;
	double tokens_per_sec;
	int	   prompt_tokens;
	int	   prompt_cached;
	int	   completion_tokens;
} monitor_metrics;

void monitor_emit_metrics(monitor *mon, uint64_t session, uint64_t request, const char *phase,
						  const monitor_metrics *m);

#endif
