#ifndef MTP_H
#define MTP_H

#include "common.h"
#include "compute.h"
#include "config.h"
#include "context.h"
#include "kvcache.h"
#include "model.h"

#define MTP_MAX_DRAFT 8
#define MTP_CONF_BUCKETS 5

typedef struct {
	uint64_t rounds;
	uint64_t drafted;
	uint64_t accepted;
	uint64_t accepted_hist[MTP_MAX_DRAFT + 1];
	uint64_t head_us;
	uint64_t verify_us;
	uint64_t replay_us;
	uint64_t depth_sum;
} mtp_stats;

typedef struct mtp_head {
	model			   m;
	const gguf_tensor *eh_proj;
	const gguf_tensor *enorm;
	const gguf_tensor *hnorm;
	const gguf_tensor *embd;
	int				   head_block;
} mtp_head;

typedef struct mtp_state {
	mtp_head		head;
	backend		   *be;
	kvcache			kv;
	compute_scratch scratch;
	int				n_draft;
	float			min_prob;
	bool			disabled;
	bool			hybrid;
	bool			ckpt_ok;
	int				ckpt_cap_rows;
	float		  **ckpt;
	bool			has_pending;
	int				pending_pos;
	int				rows_cap;
	int				snap_n;
	float		   *pending_hidden;
	float		   *hid_main;
	float		   *hid_head;
	float		   *x_buf;
	float		   *cat_buf;
	float		   *norm_buf;
	float		   *head_logits;
	float		   *verify_logits;
	int32_t		   *tok_buf;
	float		  **snapshot;
	size_t		   *snapshot_bytes;
	mtp_stats		stats;
	double			t_tok_us;
	double			t_head_us;
	double			t_row_us;
	double			t_replay_us;
	double			t_restore_us;
	double			t_row_extra_us;
	double			conf_seen[MTP_CONF_BUCKETS];
	double			conf_ok[MTP_CONF_BUCKETS];
	double			depth_seen[MTP_MAX_DRAFT];
	double			depth_ok[MTP_MAX_DRAFT];
	uint64_t		total_rounds;
	int				idle_rounds;
	int				explore_period;
	int				queue_n;
	int				queue_pos0;
	float		   *queue_hid;
	int32_t		   *queue_tok;
	float_buf		carry_buf;
} mtp_state;

int mtp_probe(const char *path);
int mtp_probe_gguf(const struct gguf_ctx *g);

status_code mtp_init(context *c, const config *cfg, backend *be);
void		mtp_free(context *c);
void		mtp_reset(context *c);
bool		mtp_active(const context *c);

int mtp_feed_tokens_batch(context *c, const int32_t *tokens, int n, bool quiet);
int mtp_decode_loop(context *c, int												max_tokens,
					void (*on_token)(int32_t, const char *, int, void *), void *ud,
					uint64_t ttft_start_us, uint64_t *out_ttft_us, bool *out_unfed_tail);

const mtp_stats *mtp_get_stats(const context *c);
void			 mtp_print_stats(const context *c);
void			 mtp_stats_clear(context *c);

#endif
