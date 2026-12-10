#include "compute.h"
#include "log.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define ROPE_TABLE_BLOCK 4096

typedef struct {
	float *cos_out;
	float *sin_out;
	int	   n_ctx;
	int	   half;
	double theta_scale;
} rope_table_job;

#define ROPE_CACHE_SHARDS 8

static pthread_mutex_t rope_cache_mtx[ROPE_CACHE_SHARDS] = {
	PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
	PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
	PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
};

void compute_scratch_init(compute_scratch *s) {
	memset(s, 0, sizeof(*s));
}

static void rope_table_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	rope_table_job *j = ctx;
	for (int col = begin; col < end; col++) {
		double freq		= pow(j->theta_scale, (double)col);
		double step_cos = cos(freq);
		double step_sin = sin(freq);
		float *cos_col	= j->cos_out + col;
		float *sin_col	= j->sin_out + col;
		for (int base = 0; base < j->n_ctx; base += ROPE_TABLE_BLOCK) {
			int	   stop	 = base + ROPE_TABLE_BLOCK > j->n_ctx ? j->n_ctx : base + ROPE_TABLE_BLOCK;
			double angle = freq * (double)base;
			double c	 = cos(angle);
			double s	 = sin(angle);
			cos_col[(ptrdiff_t)base * j->half] = (float)c;
			sin_col[(ptrdiff_t)base * j->half] = (float)s;
			for (int pos = base + 1; pos < stop; pos++) {
				double nc						  = (c * step_cos) - (s * step_sin);
				s								  = (c * step_sin) + (s * step_cos);
				c								  = nc;
				cos_col[(ptrdiff_t)pos * j->half] = (float)c;
				sin_col[(ptrdiff_t)pos * j->half] = (float)s;
			}
		}
	}
}

static void build_rope_table(float *cos_out, float *sin_out, int n_ctx, int head_dim, float theta) {
	const int	   half		   = head_dim / 2;
	const double   theta_scale = pow(theta, -2.0 / (double)head_dim);
	rope_table_job job		   = {.cos_out	   = cos_out,
								  .sin_out	   = sin_out,
								  .n_ctx	   = n_ctx,
								  .half		   = half,
								  .theta_scale = theta_scale};

	tpool *pool = tpool_fetch_pool();
	if (pool && tpool_n_threads(pool) > 1 && half >= tpool_n_threads(pool) &&
		tpool_current_tid() < 0) {
		tpool_parallel_for(pool, half, 1, rope_table_chunk, &job);
		return;
	}
	rope_table_chunk(0, half, -1, &job);
}

typedef struct rope_entry {
	struct rope_entry *next;
	float			  *cos_table;
	float			  *sin_table;
	float			   theta;
	int				   head_dim;
	int				   n_ctx;
	int				   refs;
} rope_entry;

static rope_entry *rope_cache[ROPE_CACHE_SHARDS];

static unsigned rope_shard(int head_dim, float theta) {
	uint32_t tb;
	memcpy(&tb, &theta, sizeof(tb));
	uint32_t h = (uint32_t)head_dim * 2654435761u ^ tb * 2246822519u;
	return h & (ROPE_CACHE_SHARDS - 1);
}

static void rope_table_acquire(int head_dim, float theta, int n_ctx, float **cos_out,
							   float **sin_out) {
	unsigned shard = rope_shard(head_dim, theta);
	pthread_mutex_lock(&rope_cache_mtx[shard]);
	rope_entry *e = rope_cache[shard];
	while (e && !(e->head_dim == head_dim && e->theta == theta && e->n_ctx >= n_ctx))
		e = e->next;
	if (!e) {
		const size_t n = (size_t)n_ctx * (size_t)(head_dim / 2);
		e			   = xcalloc(1, sizeof(*e));
		e->cos_table   = xmalloc_huge(n * sizeof(float));
		e->sin_table   = xmalloc_huge(n * sizeof(float));
		e->theta	   = theta;
		e->head_dim	   = head_dim;
		e->n_ctx	   = n_ctx;
		build_rope_table(e->cos_table, e->sin_table, n_ctx, head_dim, theta);
		e->next			  = rope_cache[shard];
		rope_cache[shard] = e;
	}
	e->refs++;
	*cos_out = e->cos_table;
	*sin_out = e->sin_table;
	pthread_mutex_unlock(&rope_cache_mtx[shard]);
}

static void rope_table_release(float **cos_table, float **sin_table) {
	if (!*cos_table)
		return;
	for (unsigned shard = 0; shard < ROPE_CACHE_SHARDS; shard++) {
		pthread_mutex_lock(&rope_cache_mtx[shard]);
		for (rope_entry **link = &rope_cache[shard]; *link; link = &(*link)->next) {
			rope_entry *e = *link;
			if (e->cos_table != *cos_table)
				continue;
			if (--e->refs == 0) {
				*link = e->next;
				xfree(e->cos_table);
				xfree(e->sin_table);
				xfree(e);
			}
			pthread_mutex_unlock(&rope_cache_mtx[shard]);
			*cos_table = NULL;
			*sin_table = NULL;
			return;
		}
		pthread_mutex_unlock(&rope_cache_mtx[shard]);
	}
	*cos_table = NULL;
	*sin_table = NULL;
}

static void free_buf(buffer *b) {
	buffer_release(b);
}

static void scratch_free_device_buffers(compute_scratch *s) {
	free_buf(&s->model.ple_proj_norm_w);
	for (int i = 0; i < MOE_STAGE_RING; i++)
		free_buf(&s->moe.stage[i]);

	for (int d = 0; d < s->n_mirrors; d++) {
		scratch_mirror *mir = &s->mirror[d];
		if (mir->bs) {
			batch_scratch_free(mir->bs);
			xfree(mir->bs);
			mir->bs = NULL;
		}
		mir->be = NULL;
	}
	s->n_mirrors	   = 0;
	s->mirrors_alloced = 0;
	xfree(s->run.transfer_buf);
	s->run.transfer_buf		= NULL;
	s->run.transfer_buf_cap = 0;
	xfree(s->logits_host);
	s->logits_host = NULL;
	s->logits_view = NULL;
}

static void scratch_free_host_buffers(compute_scratch *s) {
	rope_table_release(&s->model.rope_cos, &s->model.rope_sin);
	rope_table_release(&s->model.rope_cos_swa, &s->model.rope_sin_swa);
	xfree(s->ple.proj_host.p);
	xfree(s->ple.inpL_host.p);
	s->ple.proj_host.p	 = NULL;
	s->ple.proj_host.cap = 0;
	s->ple.inpL_host.p	 = NULL;
	s->ple.inpL_host.cap = 0;
	xfree(s->moe.all_scratch.p);
	xfree(s->moe.all_outs.p);
	xfree(s->moe.scratch.p);
	xfree(s->moe.xb_f.p);
	s->moe.all_scratch.p = NULL;
	s->moe.all_outs.p	 = NULL;
	s->moe.scratch.p	 = NULL;
	s->moe.xb_f.p		 = NULL;
	xfree(s->moe.slot_buf);
	s->moe.slot_buf = NULL;
	xfree(s->moe.slot_dev);
	s->moe.slot_dev = NULL;
	expert_dev_scratch_release(&s->moe.expert_dev);

	float_buf *buffers[] = {
		&s->hybrid.host,	  &s->hybrid.host2,	   &s->hybrid.gdn_ws,	&s->run.op_ws,
		&s->run.stage_a,	  &s->run.stage_b,	   &s->run.scale_tmp,	&s->hybrid.gdn_z,
		&s->hybrid.gdn_alpha, &s->hybrid.gdn_beta, &s->hybrid.gdn_out,	&s->hybrid.gdn_w[0],
		&s->hybrid.gdn_w[1],  &s->hybrid.gdn_w[2], &s->hybrid.gdn_w[3],
	};
	for (size_t i = 0; i < ARRAY_LEN(buffers); i++) {
		xfree(buffers[i]->p);
		*buffers[i] = (float_buf){0};
	}

	if (s->bs) {
		batch_scratch_free(s->bs);
		xfree(s->bs);
		s->bs = NULL;
	}
}

static void expert_dev_entry_release(expert_dev_entry *e) {
	buffer_release(&e->x);
	buffer_release(&e->out);
	memset(e, 0, sizeof(*e));
}

void expert_dev_scratch_release(expert_dev_scratch *ds) {
	for (int i = 0; i < EXPERT_DEV_MAX; i++)
		expert_dev_entry_release(&ds->entries[i]);
	xfree(ds->acc.p);
	xfree(ds->tmp.p);
	memset(ds, 0, sizeof(*ds));
}

expert_dev_entry *expert_dev_scratch_get(expert_dev_scratch *ds, backend *eb, size_t floats) {
	expert_dev_entry *slot = NULL;
	for (int i = 0; i < EXPERT_DEV_MAX; i++) {
		if (ds->entries[i].x.owner == eb) {
			slot = &ds->entries[i];
			break;
		}
		if (!slot && !ds->entries[i].x.owner)
			slot = &ds->entries[i];
	}
	if (!slot)
		return NULL;
	if (slot->x.owner == eb && slot->cap >= floats)
		return slot;
	expert_dev_entry_release(slot);
	size_t bytes = floats * sizeof(float);
	if (eb->buffer_alloc_scratch(eb, bytes, &slot->x) != OK ||
		eb->buffer_alloc_scratch(eb, bytes, &slot->out) != OK) {
		expert_dev_entry_release(slot);
		return NULL;
	}
	slot->cap = floats;
	return slot;
}

void compute_scratch_free(compute_scratch *s) {
	scratch_free_device_buffers(s);
	scratch_free_host_buffers(s);
	memset(s, 0, sizeof(*s));
}

status_code compute_scratch_ensure(compute_scratch *s, const model *m, int n_ctx) {
	if (s->model.last_model == m && s->model.allocated_n_ctx >= n_ctx)
		return OK;

	if (s->model.last_model == m) {
		rope_table_release(&s->model.rope_cos_swa, &s->model.rope_sin_swa);
		rope_table_release(&s->model.rope_cos, &s->model.rope_sin);
		xfree(s->run.scale_tmp.p);
		s->run.scale_tmp = (float_buf){0};
	} else {
		scratch_free_device_buffers(s);
		scratch_free_host_buffers(s);
	}
	s->model.backend = m->backend;

	if (!s->logits_host)
		s->logits_host = xmalloc_huge((size_t)model_output_size(m) * sizeof(float));

	if (m->arch_info->is_moe && !s->moe.slot_buf)
		s->moe.slot_buf = xcalloc(MOE_MAX_TOPK, sizeof(*s->moe.slot_buf));

	if (m->arch_info->has_variable_layer_dims) {
		rope_table_acquire(m->layer_dims.head_dim_swa, m->layer_dims.rope_theta_swa, n_ctx,
						   &s->model.rope_cos_swa, &s->model.rope_sin_swa);
		rope_table_acquire(m->layer_dims.head_dim_global, m->layer_dims.rope_theta_global, n_ctx,
						   &s->model.rope_cos, &s->model.rope_sin);
	} else {
		const int rope_head_dim =
			m->arch_info->is_mla ? m->mla.qk_rope
								 : (m->arch_info->is_hybrid_recurrent ? m->rope_dim : m->head_dim);
		if (rope_head_dim / 2 > 0)
			rope_table_acquire(rope_head_dim, m->rope_theta, n_ctx, &s->model.rope_cos,
							   &s->model.rope_sin);
	}

	s->model.allocated_n_ctx = n_ctx;
	s->model.last_model		 = m;

	return OK;
}
status_code compute_forward(model *m, kvcache *cache, compute_scratch *s, int token, int pos,
							int flash_attn, float *logits_out) {
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	compute_scratch_reserve_rows(m, s, MAX(m->max_batch, 1));
	backend_bind_phase(TPOOL_PHASE_DECODE);
	return compute_forward_recipe(m, cache, s, token, pos, flash_attn, logits_out);
}

static status_code batch_window_check(const model *m, int pos_start, int n_tokens) {
	long w = m->sliding_window;
	if (w <= 0)
		return OK;
	long slack = w / 4 < 8 ? 8 : w / 4;
	long cap   = w + slack;
	if (pos_start + n_tokens > cap && n_tokens > slack + 1) {
		ERROR("batch of %d tokens exceeds the %ld-token sliding-window slack (window %ld, "
			  "capacity %ld): rows early in this batch would lose window history. "
			  "Reduce the prefill chunk size to %ld.",
			  n_tokens, slack, w, cap, slack + 1);
		return ERR_INVALID_ARG;
	}
	return OK;
}

status_code compute_forward_batch(model *m, kvcache *cache, compute_scratch *s,
								  const int32_t *tokens, int n_tokens, int pos_start,
								  int flash_attn, float *logits_out) {
	status_code wst = batch_window_check(m, pos_start, n_tokens);
	if (wst != OK)
		return wst;
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	backend_bind_phase(TPOOL_PHASE_PREFILL);
	return compute_forward_batch_recipe(m, cache, s, tokens, n_tokens, pos_start, flash_attn,
										logits_out);
}

status_code compute_forward_batch_ex(model *m, kvcache *cache, compute_scratch *s,
									 const int32_t *tokens, int n_tokens, int pos_start,
									 int flash_attn, const float *x_in, bool all_logits,
									 float *logits_out, float *hidden_out) {
	status_code wst = batch_window_check(m, pos_start, n_tokens);
	if (wst != OK)
		return wst;
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	compute_scratch_reserve_rows(m, s, n_tokens);
	backend_bind_phase(n_tokens > 1 ? TPOOL_PHASE_PREFILL : TPOOL_PHASE_DECODE);
	return compute_forward_batch_ex_recipe(m, cache, s, tokens, n_tokens, pos_start, flash_attn,
										   x_in, all_logits, logits_out, hidden_out);
}

int compute_prefill_pipelinable(const model *m) {
	return recipe_prefill_pipelinable(m);
}

status_code compute_forward_prefill_pipelined(model *m, kvcache *cache, compute_scratch *s,
											  const int32_t *tokens, int n_tokens, int pos_start,
											  int chunk, int flash_attn, float *logits_out,
											  prefill_chunk_cb done, void *ud) {
	if (chunk < 1)
		return ERR_INVALID_ARG;
	for (int off = 0; off < n_tokens; off += chunk) {
		status_code wst = batch_window_check(m, pos_start + off, MIN(chunk, n_tokens - off));
		if (wst != OK)
			return wst;
	}
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	backend_bind_phase(TPOOL_PHASE_PREFILL);
	return compute_prefill_pipelined_recipe(m, cache, s, tokens, n_tokens, pos_start, chunk,
											flash_attn, logits_out, done, ud);
}

status_code compute_prefill_range(model *m, kvcache *cache, compute_scratch *s,
								  const int32_t *tokens, int n_tokens, int pos_start,
								  int flash_attn, const recipe_layer_gate *gate,
								  float *logits_out) {
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	return compute_prefill_range_recipe(m, cache, s, tokens, n_tokens, pos_start, flash_attn, gate,
										logits_out);
}

status_code compute_hidden_states(model *m, kvcache *cache, compute_scratch *s,
								  const int32_t *tokens, int n_tokens, int flash_attn,
								  float *hidden_out) {
	status_code st = compute_scratch_ensure(s, m, cache->n_ctx);
	if (st != OK)
		return st;
	compute_scratch_reserve_rows(m, s, n_tokens);
	backend_bind_phase(TPOOL_PHASE_PREFILL);
	return compute_hidden_states_recipe(m, cache, s, tokens, n_tokens, flash_attn, hidden_out);
}

status_code compute_forward_decode_batch(model *m, kvcache **caches, compute_scratch *s,
										 const int32_t *tokens, const int *positions,
										 const uint8_t *needs_logits, int n_seqs, int flash_attn,
										 float *logits_out) {
	status_code st = compute_scratch_ensure(s, m, caches[0]->n_ctx);
	if (st != OK)
		return st;
	compute_scratch_reserve_rows(m, s, MAX(m->max_batch, n_seqs));
	backend_bind_phase(TPOOL_PHASE_DECODE);
	return compute_forward_decode_batch_recipe(m, caches, s, tokens, positions, needs_logits,
											   n_seqs, flash_attn, logits_out);
}

status_code compute_forward_segments(model *m, kvcache **caches, compute_scratch *s,
									 const int32_t *tokens, const int *seg_rows, const int *seg_pos,
									 int n_segs, int flash_attn, float *logits_out) {
	int n_ctx = caches[0]->n_ctx;
	for (int i = 1; i < n_segs; i++)
		if (caches[i]->n_ctx > n_ctx)
			n_ctx = caches[i]->n_ctx;
	status_code st = compute_scratch_ensure(s, m, n_ctx);
	if (st != OK)
		return st;
	backend_bind_phase(TPOOL_PHASE_PREFILL);
	return compute_forward_segments_recipe(m, caches, s, tokens, seg_rows, seg_pos, n_segs,
										   flash_attn, logits_out);
}

void compute_set_layer_progress_cb(compute_scratch *s, layer_progress_cb cb, void *ud) {
	s->layer_cb	   = cb;
	s->layer_cb_ud = ud;
}

static status_code ensure_transfer_buf(compute_scratch *s, size_t need_floats) {
	if (s->run.transfer_buf_cap >= need_floats)
		return OK;
	s->run.transfer_buf		= xrealloc(s->run.transfer_buf, need_floats * sizeof(float));
	s->run.transfer_buf_cap = need_floats;
	return OK;
}

int compute_device_index(const compute_scratch *s, const backend *b) {
	if (b == s->model.backend)
		return 0;
	for (int i = 0; i < s->n_mirrors; i++)
		if (s->mirror[i].be == b)
			return i + 1;
	return -1;
}

status_code compute_scratch_ensure_mirror(compute_scratch *s, const model *m) {
	if (s->mirrors_alloced)
		return OK;
	if (!m || !m->mixed_backend_mode)
		return OK;

	for (int i = 0; i < m->n_layers; i++) {
		backend *lb = model_layer_backend(m, i);
		if (!lb || compute_device_index(s, lb) >= 0)
			continue;
		if (s->n_mirrors >= SCRATCH_MAX_MIRRORS) {
			ERROR("compute: more than %d devices hold layers", SCRATCH_MAX_MIRRORS + 1);
			return ERR_UNSUPPORTED;
		}
		s->mirror[s->n_mirrors++].be = lb;
	}

	s->mirrors_alloced = 1;
	return OK;
}

static bool remote_ordered_read(const backend *owner, const buffer *b) {
	return owner && backend_has_cap(owner, BCAP_REMOTE) && owner->buffer_read_f32 &&
		   !buffer_is_host_resident(b);
}

status_code compute_copy_buffer_cross(compute_scratch *s, const buffer *src, buffer *dst, int n) {
	if (!src || !dst || n <= 0)
		return ERR_INVALID_ARG;

	backend *src_owner = src->owner;
	backend *dst_owner = dst->owner;

	if (src_owner == dst_owner) {
		if (src_owner && src_owner->copy_buffer)
			return src_owner->copy_buffer(src_owner, src, dst, n);
		if (src_owner && src_owner->buffer_read_f32 && src_owner->buffer_write_f32) {
			status_code st = ensure_transfer_buf(s, (size_t)n);
			if (st != OK)
				return st;
			st = src_owner->buffer_read_f32(src_owner, src, s->run.transfer_buf, n);
			if (st != OK)
				return st;
			return src_owner->buffer_write_f32(src_owner, dst, s->run.transfer_buf, n);
		}
		if (src->host_ptr && dst->host_ptr) {
			memcpy((void *)dst->host_ptr, src->host_ptr, (size_t)n * sizeof(float));
			return OK;
		}
		return ERR_UNSUPPORTED;
	}

	if (!remote_ordered_read(src_owner, src))
		ensure_sync(src_owner);

	const int	 dst_direct = buffer_is_host_resident(dst);
	const float *from		= NULL;
	if (buffer_is_host_resident(src)) {
		from = buffer_f32(src);
	} else if (src_owner && src_owner->buffer_read_f32) {
		float *to = dst_direct ? buffer_f32(dst) : NULL;
		if (!to) {
			status_code st = ensure_transfer_buf(s, (size_t)n);
			if (st != OK)
				return st;
			to = s->run.transfer_buf;
		}
		status_code st = src_owner->buffer_read_f32(src_owner, src, to, n);
		if (st != OK || dst_direct)
			return st;
		from = to;
	} else if (src->host_ptr) {
		from = src->host_ptr;
	} else {
		return ERR_UNSUPPORTED;
	}

	if (dst_direct) {
		memcpy(buffer_f32(dst), from, (size_t)n * sizeof(float));
		return OK;
	}
	if (dst_owner && dst_owner->buffer_write_f32)
		return dst_owner->buffer_write_f32(dst_owner, dst, from, n);
	if (dst->host_ptr) {
		memcpy((void *)dst->host_ptr, from, (size_t)n * sizeof(float));
		return OK;
	}
	return ERR_UNSUPPORTED;
}

status_code compute_copy_buffer_cross_pair(compute_scratch *s, const buffer *src_a, buffer *dst_a,
										   int n_a, const buffer *src_b, buffer *dst_b, int n_b) {
	backend *owner = src_a->owner;
	bool	 fused = owner && owner == src_b->owner && owner->buffer_read_f32_x2 &&
					 remote_ordered_read(owner, src_a) && remote_ordered_read(owner, src_b) &&
					 buffer_is_host_resident(dst_a) && buffer_is_host_resident(dst_b) &&
					 dst_a->owner != owner && dst_b->owner != owner;
	if (fused)
		return owner->buffer_read_f32_x2(owner, src_a, buffer_f32(dst_a), n_a, src_b,
										 buffer_f32(dst_b), n_b);
	status_code st = compute_copy_buffer_cross(s, src_a, dst_a, n_a);
	return st != OK ? st : compute_copy_buffer_cross(s, src_b, dst_b, n_b);
}
