#include "recipe/split_head.h"

#include "loader/gguf.h"
#include "log.h"
#include "recipe/shard.h"

#include <string.h>

typedef struct {
	backend *be;
	buffer	 weights, x, y;
	uint32_t type;
	float	*received;
	int		 first, n, capacity;
} head_slice;

struct split_head {
	head_slice slices[SHARD_MAX_DEVICES];
	int		   n_slices, dim, vocab;
};

static bool is_remote(const backend *be) {
	return backend_has_cap(be, BCAP_REMOTE);
}

static status_code load_slice(const model *m, head_slice *slice) {
	size_t row_bytes = ggml_row_size(slice->type, (size_t)m->dim);
	size_t offset	 = (size_t)slice->first * row_bytes;
	if (is_remote(slice->be))
		return shard_upload(m, slice->be, (const char *)m->tok_embd.host_ptr + offset, m->dim,
							slice->n, &slice->type, &slice->weights);
	slice->weights = buffer_slice(&m->output_w.buf, offset, (size_t)slice->n * row_bytes);
	return OK;
}

status_code split_head_create(model *m) {
	if (!m->tie_embeddings || !backend_has_cap(m->backend, BCAP_IS_HOST) ||
		model_output_size(m) != m->vocab_size) {
		ERROR("head split: needs tied embeddings and a CPU primary device");
		return ERR_UNSUPPORTED;
	}
	shard_set	set;
	status_code st = shard_set_build(m, &set);
	if (st != OK)
		return st;

	split_head *head = xnew0(split_head, 1);
	head->dim		 = m->dim;
	head->vocab		 = m->vocab_size;
	m->split_head	 = head;
	for (int i = 0; i < set.n; i++) {
		int first, count;
		shard_bounds(&set, m->vocab_size, i, &first, &count);
		if (!count)
			continue;
		head_slice *slice = &head->slices[head->n_slices++];
		*slice			  = (head_slice){
			.be = set.devices[i], .type = m->tok_embd.type, .first = first, .n = count};
		st = load_slice(m, slice);
		if (st != OK)
			return st;
		INFO("head split: '%s' holds tokens %d-%d", slice->be->name, first, first + count - 1);
	}
	return OK;
}

static void free_scratch(head_slice *slice) {
	if (!slice->capacity)
		return;
	if (is_remote(slice->be))
		slice->be->buffer_free(slice->be, &slice->x);
	slice->be->buffer_free(slice->be, &slice->y);
	XFREE(slice->received);
	slice->capacity = 0;
}

void split_head_free(split_head *head) {
	if (!head)
		return;
	for (int i = 0; i < head->n_slices; i++) {
		head_slice *slice = &head->slices[i];
		free_scratch(slice);
		if (is_remote(slice->be) && slice->weights.handle)
			slice->be->buffer_free(slice->be, &slice->weights);
	}
	xfree(head);
}

static status_code ensure_scratch(const split_head *head, head_slice *slice, int rows) {
	if (rows <= slice->capacity)
		return OK;
	free_scratch(slice);
	backend	   *be	  = slice->be;
	size_t		bytes = (size_t)rows * (size_t)slice->n * sizeof(float);
	status_code st	  = be->buffer_alloc_scratch(be, bytes, &slice->y);
	if (st != OK)
		return st;
	if (is_remote(be)) {
		st = be->buffer_alloc_scratch(be, (size_t)rows * (size_t)head->dim * sizeof(float),
									  &slice->x);
		if (st != OK) {
			be->buffer_free(be, &slice->y);
			return st;
		}
		slice->received = xnew(float, (size_t)rows * (size_t)slice->n);
	}
	slice->capacity = rows;
	return OK;
}

static status_code slice_matmul(const split_head *head, head_slice *slice, const buffer *x,
								int rows) {
	return slice->be->matmul_batch(slice->be, &slice->weights, slice->type, x, &slice->y, slice->n,
								   head->dim, rows);
}

static status_code post_remote(const split_head *head, head_slice *slice, const float *x,
							   int rows) {
	backend	   *be = slice->be;
	status_code st = be->buffer_write_f32(be, &slice->x, x, rows * head->dim);
	if (st == OK)
		st = slice_matmul(head, slice, &slice->x, rows);
	if (st == OK)
		st = be->buffer_read_f32_post(be, &slice->y, rows * slice->n, NULL, 0);
	return st;
}

static void scatter_rows(const split_head *head, const head_slice *slice, const float *from,
						 float *to, int rows) {
	for (int row = 0; row < rows; row++)
		memcpy(to + (size_t)row * (size_t)head->vocab + slice->first,
			   from + (size_t)row * (size_t)slice->n, (size_t)slice->n * sizeof(float));
}

status_code split_head_matmul(split_head *head, const buffer *x, buffer *y, int rows) {
	for (int i = 0; i < head->n_slices; i++) {
		head_slice *slice = &head->slices[i];
		status_code st	  = ensure_scratch(head, slice, rows);
		if (st == OK && is_remote(slice->be))
			st = post_remote(head, slice, buffer_f32(x), rows);
		if (st != OK)
			return st;
	}
	for (int i = 0; i < head->n_slices; i++) {
		head_slice *slice = &head->slices[i];
		if (is_remote(slice->be))
			continue;
		status_code st = slice_matmul(head, slice, x, rows);
		if (st != OK)
			return st;
		scatter_rows(head, slice, buffer_f32(&slice->y), buffer_f32(y), rows);
	}
	for (int i = 0; i < head->n_slices; i++) {
		head_slice *slice = &head->slices[i];
		if (!is_remote(slice->be))
			continue;
		status_code st = slice->be->buffer_read_f32_wait(slice->be, slice->received, NULL);
		if (st != OK)
			return st;
		scatter_rows(head, slice, slice->received, buffer_f32(y), rows);
	}
	return OK;
}
