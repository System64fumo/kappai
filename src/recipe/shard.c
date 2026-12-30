#include "recipe/shard.h"

#include "loader/gguf.h"

#include <string.h>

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

static int shard_edge(const shard_set *set, int length, int align, int index) {
	if (index == set->n)
		return length;
	float cumulative = 0.0f;
	for (int i = 0; i < index; i++)
		cumulative += set->shares[i];
	int edge = (int)((float)length * (cumulative / set->total)) / align * align;
	return edge < length ? edge : length;
}

void shard_bounds(const shard_set *set, int length, int align, int index, int *first, int *count) {
	*first = shard_edge(set, length, align, index);
	*count = shard_edge(set, length, align, index + 1) - *first;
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

status_code shard_upload_copy(const model *m, backend *be, void *copy, int k, int n, uint32_t *type,
							  buffer *out, void **borrowed) {
	status_code st = shard_upload(m, be, copy, k, n, type, out);
	if (st == OK && (out->host_ptr == copy || out->handle == copy))
		*borrowed = copy;
	else
		xfree(copy);
	return st;
}

uint32_t shard_q8_type(const backend *owner, const backend *device, uint32_t weight_type) {
	if (!backend_has_cap(owner, BCAP_IS_HOST) || !owner->prequantize_x)
		return 0;
	if (!backend_has_cap(device, BCAP_REMOTE) || !backend_has_cap(device, BCAP_MATMUL_QONLY) ||
		!device->matmul_qonly)
		return 0;
	return wtype_to_q8type(weight_type);
}

status_code shard_send_quantized(backend *host, const float *x, int rows, int k, uint32_t q8_type,
								 grow_buf *staging, backend *device, buffer *to) {
	size_t stride	 = ggml_row_size(q8_type, (size_t)k);
	size_t row_bytes = (size_t)k * sizeof(float);
	int	   n_floats	 = (int)(((size_t)rows * stride + sizeof(float) - 1) / sizeof(float));
	char  *packed	 = grow_buf_ensure(staging, (size_t)n_floats * sizeof(float), sizeof(float));
	for (int row = 0; row < rows; row++) {
		buffer		values = {.handle = (void *)(x + (size_t)row * (size_t)k), .size = row_bytes};
		buffer		quantized = {0};
		status_code st		  = host->prequantize_x(host, &values, k, q8_type, &quantized);
		if (st != OK)
			return st;
		memcpy(packed + (size_t)row * stride, quantized.handle, stride);
	}
	return device->buffer_write_f32(device, to, (const float *)packed, n_floats);
}
