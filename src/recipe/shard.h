#ifndef RECIPE_SHARD_H
#define RECIPE_SHARD_H

#include "common.h"
#include "config.h"
#include "model.h"

#define SHARD_ALIGN 32
#define SHARD_MAX_DEVICES (CONFIG_MAX_LAYER_DEVICES + 1)

typedef struct {
	backend *devices[SHARD_MAX_DEVICES];
	float	 shares[SHARD_MAX_DEVICES];
	float	 total;
	int		 n;
} shard_set;

status_code shard_set_build(const model *m, shard_set *set);
void shard_bounds(const shard_set *set, int length, int align, int index, int *first, int *count);
status_code shard_upload(const model *m, backend *be, const void *rows, int k, int n,
						 uint32_t *type, buffer *out);
status_code shard_upload_copy(const model *m, backend *be, void *copy, int k, int n, uint32_t *type,
							  buffer *out, void **borrowed);

uint32_t	shard_q8_type(const backend *owner, const backend *device, uint32_t weight_type);
status_code shard_send_quantized(backend *host, const float *x, int rows, int k, uint32_t q8_type,
								 grow_buf *staging, backend *device, buffer *to);

#endif
