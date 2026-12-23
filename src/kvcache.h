#ifndef KVCACHE_H
#define KVCACHE_H

#include "backend/backend.h"
#include "common.h"
#include "model.h"

typedef struct kvcache_hybrid {
	float  *conv_state;
	float  *recurrent_state;
	size_t	conv_stride;
	size_t	recurrent_stride;
	size_t	conv_total;
	size_t	recurrent_total;
	size_t	mla_latent_stride;
	float  *ple_state;
	size_t	ple_state_stride;
	int		n_layers;
	int		owns_all_kv;
	buffer *conv_buf;
	buffer *state_buf;
	buffer *latent_buf;
} kvcache_hybrid;

typedef struct kvcache_qsa {
	int		n_layers;
	int		n_ctx;
	int		n_pool;
	int		n_kv_heads;
	int		head_dim;
	int		idx_heads;
	int		idx_dim;
	int		kpool;
	float **k;
	float **v;
	float **pool;
	float **acc;
	int		max_sel;
	int		top_blocks;
	float  *sel_k;
	float  *sel_v;
	int	   *sel_pos;
	float  *heap_score;
	int	   *heap_idx;
} kvcache_qsa;

#define KV_MAX_MIRRORS 7

typedef struct {
	backend *be;
	buffer	 k, v;
	int		*remap;
	int		 n_remap;
	int		 n_slots;
} kv_mirror;

typedef struct kvcache {
	int			  n_ctx, n_pos;
	int			  n_kv_layers;
	buffer		  k, v;
	kv_mirror	  mirror[KV_MAX_MIRRORS];
	int			  n_mirrors;
	int			 *primary_remap;
	int			  n_primary_remap;
	int			  n_primary_slots;
	unsigned	 *slot_devices;
	int			  n_slot_devices;
	float		 *kv_transfer_buf;
	buffer		  remote_stage[KV_MAX_MIRRORS + 1];
	size_t		  kv_transfer_cap;
	void		 *kv_native_buf;
	size_t		  kv_native_cap;
	float_buf	  shift_tables;
	kv_quant_type kv_quant;
	bool		  is_mla;
	backend		 *backend;

	int head_dim_max;
	int n_kv_heads_max;

	kvcache_hybrid *hybrid;
	kvcache_qsa	   *qsa;
} kvcache;

status_code kvcache_init(kvcache *c, const model *m, int n_ctx, kv_quant_type kv_quant);
void		kvcache_free(kvcache *c);
void		kvcache_reset(kvcache *c);

status_code kvcache_alloc_mirrors(kvcache *c, const model *m);
int			kvcache_layer_device(const kvcache *c, const model *m, int layer);
int			kvcache_device_count(const kvcache *c);
backend	   *kvcache_device_backend(const kvcache *c, int dev);
int			kvcache_device_slots(const kvcache *c, int dev);
size_t		kvcache_device_bytes(const kvcache *c, const model *m, int dev);
void kvcache_attn_view(const kvcache *c, const model *m, int exec_layer, int kv_layer, buffer **k,
					   buffer **v, int *slot);

status_code kvcache_put(kvcache *c, const model *m, int layer, int pos, const buffer *k_in,
						const buffer *v_in);

bool		kvcache_can_shift(const kvcache *c, const model *m);
status_code kvcache_shift(kvcache *c, const model *m, const kv_shift_chunk *chunks, int n_chunks);

status_code kvcache_adopt_device_conv_state(kvcache *c, const model *m);
size_t		kvcache_state_bytes(const kvcache *c, const model *m, int layer);
status_code kvcache_export_state(kvcache *c, const model *m, int layer, float *dst);
status_code kvcache_import_state(kvcache *c, const model *m, int layer, const float *src);
size_t		kvcache_range_bytes(const kvcache *c, const model *m, int layer, int n_rows);
status_code kvcache_export_range(kvcache *c, const model *m, int layer, int pos_start, int n_rows,
								 void *dst);
status_code kvcache_import_range(kvcache *c, const model *m, int layer, int pos_start, int n_rows,
								 const void *src);

status_code kvcache_put_batch(kvcache *c, const model *m, int layer, int pos_start,
							  const buffer *k_in, const buffer *v_in, int kv_row_stride,
							  int n_rows);

#endif
