#include "recipe/shard.h"

#include "loader/gguf.h"


static void add_device(shard_set *set, backend *be, float share) {
	int index = 0;
	while (index < set->n && set->devices[index] != be)
		index++;
	if (index == SHARD_MAX_DEVICES)
		return;
	if (index == set->n) {
		set->devices[set->n]  = be;
		set->shares[set->n++] = 0.0f;
	}
	set->shares[index] += share;
	set->total += share;
}

status_code shard_set_build(const model *m, shard_set *set) {
	set->n	   = 0;
	set->total = 0.0f;
	add_device(set, m->backend, 0.0f);
	for (int i = 0; i < m->n_shares; i++)
		add_device(set, m->shares[i].be, (float)m->shares[i].weight);
	return set->total > 0.0f ? OK : ERR_INVALID_ARG;
}

static int shard_edge(const shard_set *set, int length, int index) {
	if (index == set->n)
		return length;
	float cumulative = 0.0f;
	for (int i = 0; i < index; i++)
		cumulative += set->shares[i];
	int edge = (int)((float)length * (cumulative / set->total)) / SHARD_ALIGN * SHARD_ALIGN;
	return edge < length ? edge : length;
}

void shard_bounds(const shard_set *set, int length, int index, int *first, int *count) {
	*first = shard_edge(set, length, index);
	*count = shard_edge(set, length, index + 1) - *first;
}

status_code shard_upload(const model *m, backend *be, const void *rows, int k, int n,
						 uint32_t *type, buffer *out) {
	uint32_t re_type = 0;
	if (backend_has_cap(be, BCAP_REMOTE) && model_should_repack_cached(m, *type) && be->repack_plan)
		be->repack_plan(be, *type, (uint64_t)k, (uint64_t)n, &re_type);
	tensor_desc desc = {.type	   = *type,
						.n_dims	   = 2,
						.dims	   = {(uint64_t)k, (uint64_t)n, 0, 0},
						.host_data = rows,
						.repack	   = re_type != 0};
	status_code st	 = be->buffer_alloc_weight(be, &desc, out);
	if (st != OK || !re_type)
		return st;
	*type	  = re_type;
	out->size = ggml_row_size(re_type, (size_t)k) * (size_t)n;
	return OK;
}
