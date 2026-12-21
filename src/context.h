#ifndef CONTEXT_H
#define CONTEXT_H

#include "chat_template.h"
#include "common.h"
#include "compute.h"
#include "config.h"
#include "kvcache.h"
#include "memory.h"
#include "model.h"
#include "monitor/monitor.h"
#include "sampler.h"
#include "tokenizer.h"
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>

struct coop;
struct mtp_state;

typedef struct {
	int processed;
	int total;
	int cache;
} prefill_report;

typedef struct context {
	backend			 *backend;
	mem_store		 *mem_store;
	struct coop		 *coop;
	struct mtp_state *mtp;
	char			 *sync_render;
	void (*yield)(void *ud);
	void *yield_ud;
	status_code (*decode_step)(void *ud, int32_t token, int pos, float *logits_out);
	void	*decode_step_ud;
	uint64_t device_hist_obs;
	uint64_t device_hist_appends;
	struct {
		pthread_t thread;
		bool	  active;
		bool	  prefilled;
		int32_t	  reuse;
	} idle;
	struct {
		int32_t *p;
		int		 cap;
	} ids_buf;
	struct {
		int32_t *p;
		int		 cap;
	} idle_ids_buf;
	struct {
		int32_t *p;
		int		 cap;
		int32_t	 n;
	} fed_ids;
	monitor_layer_tracker layer_tracker;
	backend				 *extra_backends[CONFIG_MAX_LAYER_DEVICES];
	uint32_t			  monitor_token_lat_us[512];
	int					  monitor_token_lat_n;
	uint64_t			  monitor_last_token_us;
	uint64_t			  monitor_turn_start_us;
	uint64_t			  monitor_decode_start_us;
	uint64_t			  monitor_first_token_us;
	uint64_t			  monitor_prefill_start_us;
	uint64_t			  monitor_last_live_metrics_us;
	uint64_t			  monitor_last_device_stats_us;
	int					  monitor_live_tokens;
	int					  monitor_prefill_tokens;
	uint64_t			  cache_reused_tokens;
	uint64_t			  cache_hits;
	uint64_t			  cache_misses;
	uint64_t			  cache_evicted_tokens;
	uint64_t			  cache_rewinds;
	uint64_t			  cache_shifts;
	uint64_t			  cache_shift_chunks;
	uint64_t			  cache_shift_tokens;
	uint64_t			  monitor_session;
	uint64_t			  monitor_request;
	uint64_t			  monitor_session_key;
	int					  monitor_slot;
	bool				  monitor_request_auto;
	char				  monitor_kind[16];
	char				  monitor_label[80];
	sampler				  samp;
	chat_template_state	  chat;
	monitor				 *monitor;
	mem_topology		  topo;
	kvcache				  kv;
	model				  m;
	compute_scratch		  scratch;
	tokenizer			  tok;
	int					  n_ctx;
	_Atomic sig_atomic_t  interrupt;
	int					  last_prompt_tokens;
	int					  last_prompt_cached;
	uint64_t			  last_prefill_us;
	int					  prefill_base;
	void (*prefill_cb)(void *ud, const prefill_report *report);
	void   *prefill_ud;
	int		n_extra_backends;
	int32_t sync_tok;
	int		device_hist_slot;
	int32_t presampled_token;
	int32_t tail_boundary_last_id;
	char   *tail_boundary_suffix;
	size_t	tail_boundary_len;
	size_t	tail_boundary_cap;
	bool	tail_boundary_ok;
	bool	tail_boundary_valid;
	bool	flash_attn;
	bool	debug_forward;
	bool	context_limit_hit;
	bool	session_poisoned;
	bool	debug_prompt;
	bool	quiet_progress;
	bool	borrows_backend;
	bool	warmup_done;
	bool	logits_on_host;
	bool	device_hist_valid;
	bool	has_presampled;
	char	device_spec[BACKEND_DEVICE_NAME_MAX];
	char	extra_specs[CONFIG_MAX_LAYER_DEVICES][BACKEND_DEVICE_NAME_MAX + 4];
} context;

typedef struct {
	int		 rc;
	int		 n_fed;
	uint64_t us;
	double	 tps;
} prefill_result;

typedef struct {
	float temperature;
	int	  top_k;
	float top_p;
	float min_p;
	float repeat_penalty;
	int	  repeat_last_n;
} sampler_params;

void context_set_debug_prompt(context *c, bool enabled);

status_code context_init(context *c, const config *cfg);
void		context_free(context *c);
void		context_release_thread(context *c);
void		context_reset_session(context *c);
bool		context_can_sample_on_device(const context *c);
status_code context_sample_device_row(context *c, const buffer *row, int32_t *tok);
void		context_reset(context *c);

status_code context_slot_init(context *s, const context *e);
void		context_slot_free(context *s);

void context_monitor_note_token(context *c);
void context_monitor_send_start(context *c);

status_code context_prefill_branches(context *c, const int32_t *const *seqs, const int *lens,
									 int n_seq, float *logits_out);

prefill_result context_prefill_tokens(context *c, const int32_t *tokens, int n_tokens,
									  const char *phase, bool quiet);
prefill_result context_prefill_prompt(context *c, const int32_t *tokens, int n_tokens,
									  const char *phase, bool quiet);

int context_chat_turn(context *c, const char *role, const char *content, bool add_generation_prompt,
					  int max_tokens, const sampler_params						 *samp,
					  void (*on_token)(int32_t, const char *, int, void *), void *ud,
					  const char *metrics_spec);

int context_chat_turn_msg(context *c, const chat_message *msg, bool add_generation_prompt,
						  int max_tokens, const sampler_params						 *samp,
						  void (*on_token)(int32_t, const char *, int, void *), void *ud,
						  const char *metrics_spec);

int context_completion(context *c, const char *prompt, int max_tokens, const sampler_params *samp,
					   void (*on_token)(int32_t, const char *, int, void *), void *ud);
int context_completion_ids(context *c, const int32_t *ids, int n, int max_tokens,
						   const sampler_params *samp,
						   void (*on_token)(int32_t, const char *, int, void *), void *ud);

void context_idle_prefill_start(context *c);
void context_idle_prefill_wait(context *c);

int32_t								  *context_ids_scratch(context *c, int n);
typedef struct prefill_progress_handle prefill_progress_handle;

prefill_progress_handle *context_prefill_progress_begin(context *c, int n_tokens, bool quiet);
void context_prefill_progress_chunk(prefill_progress_handle *h, int chunk_offset, int chunk_size);
void context_prefill_progress_end(context *c, prefill_progress_handle *h);
void context_fed_ids_append(context *c, int32_t token);
void context_fed_ids_sync(context *c);

#endif
