#include "recipe/ffn_shard.h"

#include "loader/gguf.h"
#include "log.h"
#include "profile.h"
#include "recipe.h"
#include "recipe/shard.h"
#include "rpc/rpc.h"

#include <string.h>

typedef struct {
	buffer	 gate, up, down;
	uint32_t gate_type, up_type, down_type;
	void	*borrowed[3];
	int		 columns;
} layer_slice;

typedef struct {
	layer_slice *layers;
	buffer		 x, gate, up, act, out;
	float		*received;
	int			 columns, capacity;
} device_slices;

struct ffn_shard {
	model		 *owner;
	shard_set	  set;
	device_slices devices[SHARD_MAX_DEVICES];
	float		 *x_host, *sum;
	int			  host_capacity;
	uint32_t	  groups[SHARD_MAX_DEVICES];
	bool		  direct;
};

static void *copy_columns(const char *weights, uint32_t type, int columns, int first, int count,
						  int rows) {
	size_t stride = ggml_row_size(type, (size_t)columns);
	size_t skip	  = ggml_row_size(type, (size_t)first);
	size_t width  = ggml_row_size(type, (size_t)count);
	char  *copy	  = xmalloc(width * (size_t)rows);
	for (int row = 0; row < rows; row++)
		memcpy(copy + (size_t)row * width, weights + (size_t)row * stride + skip, width);
	return copy;
}

static status_code upload_copy(const model *m, backend *be, void *copy, int k, int n,
							   uint32_t *type, buffer *out, void **borrowed) {
	status_code st = shard_upload(m, be, copy, k, n, type, out);
	if (st == OK && (out->host_ptr == copy || out->handle == copy))
		*borrowed = copy;
	else
		xfree(copy);
	return st;
}

static status_code load_rows(model *m, backend *be, const weight_ref *ref, int first, int count,
							 uint32_t *type, buffer *out, void **borrowed) {
	status_code st = model_ensure_loaded(m, ref->host_ptr);
	if (st != OK)
		return st;
	size_t row_bytes = ggml_row_size(ref->type, (size_t)m->dim);
	size_t size		 = (size_t)count * row_bytes;
	void  *copy		 = xmalloc(size);
	memcpy(copy, (const char *)ref->host_ptr + (size_t)first * row_bytes, size);
	*type = ref->type;
	return upload_copy(m, be, copy, m->dim, count, type, out, borrowed);
}

static status_code load_columns(model *m, backend *be, const weight_ref *ref, int columns,
								int first, layer_slice *slice) {
	status_code st = model_ensure_loaded(m, ref->host_ptr);
	if (st != OK)
		return st;
	void *copy = copy_columns(ref->host_ptr, ref->type, columns, first, slice->columns, m->dim);
	slice->down_type = ref->type;
	return upload_copy(m, be, copy, slice->columns, m->dim, &slice->down_type, &slice->down,
					   &slice->borrowed[2]);
}

static void reserve_columns(device_slices *device, int columns) {
	if (columns > device->columns)
		device->columns = columns;
}

static status_code load_layer(model *m, ffn_shard *shard, int device, int li) {
	const layer_weights *weights = &m->layers[li];
	backend				*be		 = shard->set.devices[device];
	layer_slice			*slice	 = &shard->devices[device].layers[li];
	int					 columns = model_layer_intermediate(m, li);
	int					 first;
	shard_bounds(&shard->set, columns, device, &first, &slice->columns);
	if (!slice->columns)
		return OK;
	reserve_columns(&shard->devices[device], slice->columns);
	status_code st = load_rows(m, be, &weights->gate_w, first, slice->columns, &slice->gate_type,
							   &slice->gate, &slice->borrowed[0]);
	if (st == OK)
		st = load_rows(m, be, &weights->up_w, first, slice->columns, &slice->up_type, &slice->up,
					   &slice->borrowed[1]);
	if (st == OK)
		st = load_columns(m, be, &weights->down_w, columns, first, slice);
	return st;
}

static bool is_peer_capable(const backend *be) {
	return backend_has_cap(be, BCAP_REMOTE) && be->ffn_run;
}

static status_code publish_device(ffn_shard *shard, int index) {
	backend *be = shard->set.devices[index];
	for (int i = 1; i < shard->set.n; i++) {
		if (i == index)
			continue;
		status_code st = be->ffn_add_peer(be, (uint32_t)i, shard->set.devices[i]);
		if (st != OK)
			return st;
	}
	for (int li = 0; li < shard->owner->n_layers; li++) {
		layer_slice *slice = &shard->devices[index].layers[li];
		if (!slice->columns)
			continue;
		ffn_publication publication = {
			.group	 = shard->groups[index],
			.li		 = li,
			.dim	 = shard->owner->dim,
			.columns = slice->columns,
			.types	 = {slice->gate_type, slice->up_type, slice->down_type},
			.weights = {&slice->gate, &slice->up, &slice->down}};
		status_code st = be->ffn_publish(be, &publication);
		if (st != OK)
			return st;
	}
	return OK;
}

static status_code enable_direct(ffn_shard *shard) {
	if (shard->set.n < 3)
		return OK;
	for (int i = 1; i < shard->set.n; i++)
		if (!is_peer_capable(shard->set.devices[i]))
			return OK;
	uint32_t base = (uint32_t)time_us();
	for (int i = 1; i < shard->set.n; i++) {
		shard->groups[i] = base + (uint32_t)i;
		status_code st	 = publish_device(shard, i);
		if (st != OK)
			return st;
	}
	shard->direct = true;
	return OK;
}

static bool runs_direct(const ffn_shard *shard, const ffn_request *request) {
	return shard->direct && is_peer_capable(request->owner) &&
		   !shard->devices[0].layers[request->li].columns;
}

static status_code run_direct(const ffn_shard *shard, const ffn_request *request) {
	ffn_member members[SHARD_MAX_DEVICES];
	int		   n = 0;
	for (int i = 1; i < shard->set.n; i++) {
		if (!shard->devices[i].layers[request->li].columns)
			continue;
		bool self	 = shard->set.devices[i] == request->owner;
		members[n++] = (ffn_member){.peer  = self ? RPC_FFN_SELF : (uint32_t)i,
									.group = shard->groups[i]};
	}
	return request->owner->ffn_run(request->owner, request->li, &request->x, &request->y,
								   shard->owner->dim, request->rows, members, n);
}

status_code ffn_shard_start(const ffn_shard *shard, const ffn_request *request, bool *direct) {
	*direct = runs_direct(shard, request);
	return *direct ? run_direct(shard, request) : ffn_shard_post_input(shard, request);
}

status_code ffn_shard_create(model *m) {
	if (m->arch != ARCH_GEMMA4 || m->arch_info->is_moe) {
		ERROR("ffn shard: only dense gemma4 models are supported");
		return ERR_UNSUPPORTED;
	}
	ffn_shard  *shard = xnew0(ffn_shard, 1);
	status_code st	  = shard_set_build(m, &shard->set);
	if (st != OK) {
		xfree(shard);
		return st;
	}
	shard->owner = m;
	m->ffn_shard = shard;
	for (int i = 0; i < shard->set.n; i++) {
		shard->devices[i].layers = xnew0(layer_slice, (size_t)m->n_layers);
		for (int li = 0; li < m->n_layers; li++) {
			st = load_layer(m, shard, i, li);
			if (st != OK)
				return st;
		}
		INFO("ffn shard: '%s' loaded", shard->set.devices[i]->name);
	}
	return enable_direct(shard);
}

static void free_scratch(backend *be, device_slices *device) {
	if (!device->capacity)
		return;
	buffer_release(&device->x);
	buffer_release(&device->gate);
	buffer_release(&device->up);
	buffer_release(&device->act);
	buffer_release(&device->out);
	XFREE(device->received);
	device->capacity = 0;
}

void ffn_shard_free(model *m) {
	ffn_shard *shard = m->ffn_shard;
	m->ffn_shard	 = NULL;
	if (!shard || shard->owner != m)
		return;
	for (int i = 0; i < shard->set.n; i++) {
		device_slices *device = &shard->devices[i];
		free_scratch(shard->set.devices[i], device);
		for (int li = 0; device->layers && li < m->n_layers; li++) {
			layer_slice *slice = &device->layers[li];
			buffer_release(&slice->gate);
			buffer_release(&slice->up);
			buffer_release(&slice->down);
			for (int b = 0; b < 3; b++)
				xfree(slice->borrowed[b]);
		}
		xfree(device->layers);
	}
	xfree(shard->x_host);
	xfree(shard->sum);
	xfree(shard);
}

static status_code ensure_scratch(const ffn_shard *shard, int index, int rows) {
	device_slices *device = (device_slices *)&shard->devices[index];
	if (rows <= device->capacity)
		return OK;
	backend *be = shard->set.devices[index];
	free_scratch(be, device);
	size_t dim	   = (size_t)rows * (size_t)shard->owner->dim * sizeof(float);
	size_t columns = (size_t)rows * (size_t)device->columns * sizeof(float);
	status_code st = be->buffer_alloc_scratch(be, dim, &device->x);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, columns, &device->gate);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, columns, &device->up);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, columns, &device->act);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, dim, &device->out);
	if (st != OK)
		return st;
	device->received = xnew(float, (size_t)rows * (size_t)shard->owner->dim);
	device->capacity = rows;
	return OK;
}

static status_code post_read(backend *be, const buffer *from, int n) {
	return be->buffer_read_f32_post ? be->buffer_read_f32_post(be, from, n, NULL, 0) : OK;
}

static status_code finish_read(backend *be, const buffer *from, float *to, int n) {
	return be->buffer_read_f32_post ? be->buffer_read_f32_wait(be, to, NULL)
									: be->buffer_read_f32(be, from, to, n);
}

static int total_rows(const ffn_request *requests, int n_requests) {
	int rows = 0;
	for (int r = 0; r < n_requests; r++)
		rows += requests[r].rows;
	return rows;
}

static bool device_used(const ffn_shard *shard, int index, const ffn_request *requests,
						int n_requests) {
	for (int r = 0; r < n_requests; r++)
		if (shard->devices[index].layers[requests[r].li].columns)
			return true;
	return false;
}

static status_code run_slice(ffn_shard *shard, int index, const ffn_request *request, int offset) {
	backend		  *be	  = shard->set.devices[index];
	device_slices *device = &shard->devices[index];
	layer_slice	  *slice  = &device->layers[request->li];
	int			   dim	  = shard->owner->dim;
	int			   rows	  = request->rows;
	size_t		   start  = (size_t)offset * (size_t)dim * sizeof(float);
	size_t		   size	  = (size_t)rows * (size_t)dim * sizeof(float);
	buffer		   x	  = buffer_slice(&device->x, start, size);
	buffer		   out	  = buffer_slice(&device->out, start, size);
	const buffer  *input  = be == request->owner ? &request->x : &x;
	status_code	   st	  = OK;
	if (be != request->owner)
		st = be->buffer_write_f32(be, &x, shard->x_host + (size_t)offset * (size_t)dim, rows * dim);
	if (st == OK)
		st = be->matmul_batch(be, &slice->gate, slice->gate_type, input, &device->gate,
							  slice->columns, dim, rows);
	if (st == OK)
		st = be->matmul_batch(be, &slice->up, slice->up_type, input, &device->up, slice->columns,
							  dim, rows);
	if (st == OK)
		st = be->ffn_activate_batch(be, &device->gate, &device->up, &device->act, slice->columns,
									ACTIVATION_GELU, rows);
	if (st == OK)
		st = be->matmul_batch(be, &slice->down, slice->down_type, &device->act, &out, dim,
							  slice->columns, rows);
	return st;
}

static status_code post_device(ffn_shard *shard, int index, const ffn_request *requests,
							   int n_requests) {
	int			rows = total_rows(requests, n_requests);
	status_code st	 = ensure_scratch(shard, index, rows);
	for (int r = 0, offset = 0; st == OK && r < n_requests; offset += requests[r++].rows)
		if (shard->devices[index].layers[requests[r].li].columns)
			st = run_slice(shard, index, &requests[r], offset);
	if (st != OK)
		return st;
	return post_read(shard->set.devices[index], &shard->devices[index].out, rows * shard->owner->dim);
}

static status_code collect_device(ffn_shard *shard, int index, const ffn_request *requests,
								  int n_requests) {
	backend		  *be	  = shard->set.devices[index];
	device_slices *device = &shard->devices[index];
	int			   dim	  = shard->owner->dim;
	status_code	   st	  = finish_read(be, &device->out, device->received,
										total_rows(requests, n_requests) * dim);
	if (st != OK)
		return st;
	for (int r = 0, offset = 0; r < n_requests; offset += requests[r++].rows) {
		if (!device->layers[requests[r].li].columns)
			continue;
		for (int i = offset * dim; i < (offset + requests[r].rows) * dim; i++)
			shard->sum[i] += device->received[i];
	}
	return OK;
}

static void ensure_host(ffn_shard *shard, int rows) {
	if (rows <= shard->host_capacity)
		return;
	size_t n			 = (size_t)rows * (size_t)shard->owner->dim;
	shard->x_host		 = xrealloc(shard->x_host, n * sizeof(float));
	shard->sum			 = xrealloc(shard->sum, n * sizeof(float));
	shard->host_capacity = rows;
}

static status_code post_devices(ffn_shard *shard, const ffn_request *requests, int n_requests,
								bool remote) {
	for (int i = 0; i < shard->set.n; i++) {
		if (backend_has_cap(shard->set.devices[i], BCAP_REMOTE) != remote ||
			!device_used(shard, i, requests, n_requests))
			continue;
		status_code st = post_device(shard, i, requests, n_requests);
		if (st != OK)
			return st;
	}
	return OK;
}

status_code ffn_shard_post_input(const ffn_shard *shard, const ffn_request *request) {
	return post_read(request->owner, &request->x, request->rows * shard->owner->dim);
}

status_code ffn_shard_forward(ffn_shard *shard, const ffn_request *requests, int n_requests) {
	int dim	 = shard->owner->dim;
	int rows = total_rows(requests, n_requests);
	ensure_host(shard, rows);
	status_code st = OK;
	for (int r = 0, offset = 0; st == OK && r < n_requests; offset += requests[r++].rows)
		st = finish_read(requests[r].owner, &requests[r].x,
						 shard->x_host + (size_t)offset * (size_t)dim, requests[r].rows * dim);
	if (st == OK)
		st = post_devices(shard, requests, n_requests, true);
	if (st == OK)
		st = post_devices(shard, requests, n_requests, false);
	if (st != OK)
		return st;
	memset(shard->sum, 0, (size_t)rows * (size_t)dim * sizeof(float));
	for (int i = 0; st == OK && i < shard->set.n; i++)
		if (device_used(shard, i, requests, n_requests))
			st = collect_device(shard, i, requests, n_requests);
	for (int r = 0, offset = 0; st == OK && r < n_requests; offset += requests[r++].rows) {
		buffer y = requests[r].y;
		st		 = requests[r].owner->buffer_write_f32(requests[r].owner, &y,
													   shard->sum + (size_t)offset * (size_t)dim,
													   requests[r].rows * dim);
	}
	return st;
}
