#ifndef RECIPE_SHARD_H
#define RECIPE_SHARD_H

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
void		shard_bounds(const shard_set *set, int length, int index, int *first, int *count);
status_code shard_upload(const model *m, backend *be, const void *rows, int k, int n,
						 uint32_t *type, buffer *out);

#endif
