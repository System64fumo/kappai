#include "recipe/ffn_shard.h"

#include "loader/gguf.h"
#include "recipe/shard.h"

#include <string.h>

typedef enum { STAGE_ACTIVATE, STAGE_DOWN } shard_stage;

typedef struct {
	buffer	 gate, up, down;
	uint32_t gate_type, up_type, down_type, input_q8;
	void	*borrowed[3];
	int		 first, columns, out_first, outputs;
} layer_slice;

typedef struct {
	layer_slice *layers;
	buffer		 x, gate, up, act, packed, full, y;
	int			 max_columns, max_outputs;
} device_slices;

struct ffn_shard {
	model		  *owner;
	shard_set	   set;
	device_slices *devices;
	float		  *x_host, *act_host, *y_host, *received;
	grow_buf	   staging;
	uint32_t	  *act_q8;
	uint64_t	   group;
	int			   max_inter, capacity;
	bool		   direct;
};

int ffn_shard_supported(const model *m) {
	if (m->arch_info->is_moe)
		return 0;
	for (int li = 0; li < m->n_layers; li++) {
		const layer_weights *weights = &m->layers[li];
		if (!weights->gate_w.host_ptr || !weights->up_w.host_ptr || !weights->down_w.host_ptr)
			return 0;
	}
	return 1;
}

static int find_op(const recipe_op *ops, int n_ops, int widx) {
	for (int i = 0; i < n_ops; i++)
		if (ops[i].w_idx == widx)
			return i;
	return -1;
}

static int op_activation(const recipe_op *op) {
	switch (op->kind) {
	case OP_MATMUL_FFN_DOWN:
		return op->u.matmul_ffn_down.activation;
	case OP_FFN_ACTIVATE:
		return op->u.ffn_act.activation;
	case OP_MATMUL_MULTI:
		return op->u.matmul_multi.act_fuse - 1;
	default:
		return -1;
	}
}

static int is_gate_up_op(const recipe_op *op) {
	if (op->kind == OP_FFN_ACTIVATE)
		return 1;
	if (op->w_idx != WIDX_GATE && op->w_idx != WIDX_UP)
		return 0;
	return op->kind == OP_MATMUL || op->kind == OP_MATMUL_MULTI;
}

static int rewrite_ffn(recipe_op *ops, int n_ops) {
	int first = find_op(ops, n_ops, WIDX_GATE);
	int last  = find_op(ops, n_ops, WIDX_DOWN);
	if (first < 0 || last < first)
		return -1;
	recipe_op down		 = ops[last];
	int		  activation = op_activation(&down);
	for (int i = first; i < last; i++) {
		if (!is_gate_up_op(&ops[i]))
			return -1;
		if (activation < 0)
			activation = op_activation(&ops[i]);
	}
	if (activation < 0)
		return -1;
	int residual = down.kind == OP_MATMUL_RESIDUAL;
	if (residual && down.in[1] != down.out)
		return -1;
	int		   dim	 = down.kind == OP_MATMUL_FFN_DOWN ? down.u.matmul_ffn_down.n : down.u.matmul.n;
	int		   inter = down.kind == OP_MATMUL_FFN_DOWN ? down.u.matmul_ffn_down.k : down.u.matmul.k;
	uint8_t	   out	 = residual ? RECIPE_SLOT_XB2 : down.out;
	recipe_op  sharded = mk_matmul_ffn_down(ops[first].in[0], RECIPE_SLOT_NONE, out, WIDX_DOWN, dim,
											inter, activation);
	int		   count   = first;
	int		   tail	   = n_ops - last - 1;
	recipe_op *after   = xnew0(recipe_op, (size_t)tail + 1);
	memcpy(after, ops + last + 1, (size_t)tail * sizeof(*ops));
	ops[count++] = sharded;
	if (residual)
		ops[count++] = mk_add(down.out, RECIPE_SLOT_XB2, STAGE_ADD);
	memcpy(ops + count, after, (size_t)tail * sizeof(*ops));
	xfree(after);
	return count + tail;
}

status_code ffn_shard_rewrite_recipe(model_recipe *recipe, int n_layers) {
	int stride = recipe->layer.n_ops;
	if (!recipe->per_layer_ops) {
		int n_ops = rewrite_ffn(recipe->layer.ops, stride);
		if (n_ops < 0)
			return ERR_UNSUPPORTED;
		recipe->layer.n_ops = n_ops;
		return OK;
	}
	int longest = 0;
	for (int li = 0; li < n_layers; li++) {
		recipe_op *ops	 = recipe->per_layer_ops + (size_t)li * (size_t)stride;
		int		   n_ops = rewrite_ffn(ops, stride);
		if (n_ops < 0)
			return ERR_UNSUPPORTED;
		memset(ops + n_ops, 0, (size_t)(stride - n_ops) * sizeof(*ops));
		longest = MAX(longest, n_ops);
	}
	for (int li = 1; li < n_layers; li++)
		memmove(recipe->per_layer_ops + (size_t)li * (size_t)longest,
				recipe->per_layer_ops + (size_t)li * (size_t)stride,
				(size_t)longest * sizeof(recipe_op));
	recipe->layer.n_ops = longest;
	return OK;
}

static uint32_t weight_type(const layer_weights *weights, int index) {
	const weight_ref *refs[] = {&weights->gate_w, &weights->up_w, &weights->down_w};
	return refs[index]->type;
}

static status_code load_rows(model *m, backend *be, const weight_ref *ref, int k, int first,
							 int count, uint32_t *type, buffer *out, void **borrowed) {
	status_code st = model_ensure_loaded(m, ref->host_ptr);
	if (st != OK)
		return st;
	size_t row_bytes = ggml_row_size(ref->type, (size_t)k);
	size_t size		 = (size_t)count * row_bytes;
	void  *copy		 = xmalloc(size);
	memcpy(copy, (const char *)ref->host_ptr + (size_t)first * row_bytes, size);
	*type = ref->type;
	return shard_upload_copy(m, be, copy, k, count, type, out, borrowed);
}

static uint32_t layer_act_q8(const ffn_shard *shard, uint32_t down_type) {
	uint32_t q8_type = wtype_to_q8type(down_type);
	for (int i = 0; i < shard->set.n; i++) {
		const backend *be = shard->set.devices[i];
		if (!be->quantize_rows || !be->matmul_qonly)
			return 0;
	}
	return backend_has_cap(shard->owner->backend, BCAP_IS_HOST) ? q8_type : 0;
}

static int act_align(uint32_t q8_type) {
	size_t block = 1;
	if (q8_type)
		ggml_type_block_info(q8_type, &block, NULL);
	return MAX(SHARD_ALIGN, (int)block);
}

static size_t act_bytes(uint32_t q8_type, int columns) {
	return q8_type ? ggml_row_size(q8_type, (size_t)columns) : (size_t)columns * sizeof(float);
}

static int floats_for(int rows, size_t row_bytes) {
	return (int)(((size_t)rows * row_bytes + sizeof(float) - 1) / sizeof(float));
}

static status_code load_layer(model *m, ffn_shard *shard, int li, int index) {
	const layer_weights *weights = &m->layers[li];
	backend				*be		 = shard->set.devices[index];
	device_slices		*device	 = &shard->devices[index];
	layer_slice			*slice	 = &device->layers[li];
	int					 inter	 = model_layer_intermediate(m, li);
	shard_bounds(&shard->set, inter, act_align(shard->act_q8[li]), index, &slice->first,
				 &slice->columns);
	shard_bounds(&shard->set, m->dim, SHARD_ALIGN, index, &slice->out_first, &slice->outputs);
	device->max_columns = MAX(device->max_columns, slice->columns);
	device->max_outputs = MAX(device->max_outputs, slice->outputs);
	shard->max_inter	= MAX(shard->max_inter, inter);
	uint32_t gate_q8	= shard_q8_type(m->backend, be, weight_type(weights, 0));
	if (gate_q8 == shard_q8_type(m->backend, be, weight_type(weights, 1)))
		slice->input_q8 = gate_q8;

	status_code st = OK;
	if (slice->columns) {
		st = load_rows(m, be, &weights->gate_w, m->dim, slice->first, slice->columns,
					   &slice->gate_type, &slice->gate, &slice->borrowed[0]);
		if (st == OK)
			st = load_rows(m, be, &weights->up_w, m->dim, slice->first, slice->columns,
						   &slice->up_type, &slice->up, &slice->borrowed[1]);
	}
	if (st == OK && slice->outputs)
		st = load_rows(m, be, &weights->down_w, inter, slice->out_first, slice->outputs,
					   &slice->down_type, &slice->down, &slice->borrowed[2]);
	return st;
}

static status_code post_input(const ffn_shard *shard, const ffn_request *request) {
	backend *owner = request->owner;
	if (!owner->buffer_read_f32_post)
		return OK;
	return owner->buffer_read_f32_post(owner, &request->x, request->rows * shard->owner->dim, NULL,
									   0);
}

static bool can_run_direct(const ffn_shard *shard) {
	if (shard->set.n < 3 || shard->devices[0].max_columns || shard->devices[0].max_outputs)
		return false;
	for (int i = 1; i < shard->set.n; i++) {
		const backend *be = shard->set.devices[i];
		if (!backend_has_cap(be, BCAP_REMOTE) || !be->ffn_publish || !be->quantize_rows)
			return false;
		for (int li = 0; li < shard->owner->n_layers; li++) {
			const layer_slice *slice = &shard->devices[i].layers[li];
			if (!slice->columns || !slice->outputs)
				return false;
		}
	}
	return true;
}

static status_code publish_layer(ffn_shard *shard, int index, int li) {
	ffn_member members[SHARD_MAX_DEVICES];
	for (int i = 1; i < shard->set.n; i++) {
		const layer_slice *other = &shard->devices[i].layers[li];
		members[i - 1]			 = (ffn_member){.index	   = (uint32_t)i,
												.input_q8  = other->input_q8,
												.first	   = other->first,
												.columns   = other->columns,
												.out_first = other->out_first,
												.outputs   = other->outputs,
												.peer	   = shard->set.devices[i]};
	}
	const layer_slice *slice	   = &shard->devices[index].layers[li];
	ffn_publication	   publication = {
		   .group	  = shard->group,
		   .self	  = (uint32_t)index,
		   .act_q8	  = shard->act_q8[li],
		   .types	  = {slice->gate_type, slice->up_type, slice->down_type},
		   .li		  = li,
		   .dim		  = shard->owner->dim,
		   .inter	  = model_layer_intermediate(shard->owner, li),
		   .n_members = shard->set.n - 1,
		   .weights	  = {&slice->gate, &slice->up, &slice->down},
		   .members	  = members};
	backend *be = shard->set.devices[index];
	return be->ffn_publish(be, &publication);
}

static status_code enable_direct(ffn_shard *shard) {
	if (!can_run_direct(shard))
		return OK;
	for (int i = 1; i < shard->set.n; i++) {
		backend	   *be = shard->set.devices[i];
		status_code st = OK;
		for (int li = 0; li < shard->owner->n_layers && st == OK; li++)
			st = publish_layer(shard, i, li);
		if (st != OK)
			return st;
		if (be->synchronize)
			be->synchronize(be);
	}
	shard->direct = true;
	INFO("compute share: workers exchange FFN data directly");
	return OK;
}

static bool runs_direct(const ffn_shard *shard, const ffn_request *request) {
	if (!shard->direct)
		return false;
	for (int i = 1; i < shard->set.n; i++)
		if (shard->set.devices[i] == request->owner)
			return true;
	return false;
}

status_code ffn_shard_start(const ffn_shard *shard, const ffn_request *request, bool *direct) {
	*direct = runs_direct(shard, request);
	if (!*direct)
		return post_input(shard, request);
	return request->owner->ffn_run(request->owner, shard->group, request->li, request->rows,
								   request->activation, &request->x, &request->y);
}

status_code ffn_shard_create(model *m) {
	ffn_shard *shard = xcalloc(1, sizeof(*shard));
	m->ffn_shard	 = shard;
	shard->owner	 = m;
	shard->group	 = (uint64_t)time_us();
	status_code st	 = shard_set_build(m, &shard->set);
	if (st != OK)
		return st;
	shard->devices = xnew0(device_slices, shard->set.n);
	shard->act_q8  = xnew0(uint32_t, m->n_layers);
	for (int li = 0; li < m->n_layers; li++)
		shard->act_q8[li] = layer_act_q8(shard, m->layers[li].down_w.type);
	for (int i = 0; i < shard->set.n; i++) {
		shard->devices[i].layers = xnew0(layer_slice, m->n_layers);
		for (int li = 0; li < m->n_layers && st == OK; li++)
			st = load_layer(m, shard, li, i);
		if (st != OK)
			return st;
		INFO("compute share: %s runs %d FFN columns and %d outputs per layer",
			 shard->set.devices[i]->name, shard->devices[i].layers[0].columns,
			 shard->devices[i].layers[0].outputs);
	}
	return enable_direct(shard);
}

static void release_scratch(device_slices *device) {
	buffer_release(&device->x);
	buffer_release(&device->gate);
	buffer_release(&device->up);
	buffer_release(&device->act);
	buffer_release(&device->packed);
	buffer_release(&device->full);
	buffer_release(&device->y);
}

void ffn_shard_free(model *m) {
	ffn_shard *shard = m->ffn_shard;
	m->ffn_shard	 = NULL;
	if (!shard || shard->owner != m)
		return;
	for (int i = 0; shard->devices && i < shard->set.n; i++) {
		device_slices *device = &shard->devices[i];
		for (int li = 0; device->layers && li < m->n_layers; li++) {
			layer_slice *slice = &device->layers[li];
			buffer_release(&slice->gate);
			buffer_release(&slice->up);
			buffer_release(&slice->down);
			for (int w = 0; w < 3; w++)
				xfree(slice->borrowed[w]);
		}
		release_scratch(device);
		xfree(device->layers);
	}
	xfree(shard->x_host);
	xfree(shard->act_host);
	xfree(shard->y_host);
	xfree(shard->received);
	xfree(shard->staging.p);
	xfree(shard->devices);
	xfree(shard->act_q8);
	xfree(shard);
}

static status_code alloc_floats(backend *be, int rows, int width, buffer *out) {
	return be->buffer_alloc_scratch(be, (size_t)rows * (size_t)width * sizeof(float), out);
}

static status_code ensure_scratch(ffn_shard *shard, int rows) {
	if (rows <= shard->capacity)
		return OK;
	int dim	   = shard->owner->dim;
	int widest = 1;
	for (int i = 0; i < shard->set.n; i++) {
		device_slices *device  = &shard->devices[i];
		backend		  *be	   = shard->set.devices[i];
		int			   columns = MAX(device->max_columns, 1);
		int			   outputs = MAX(device->max_outputs, 1);
		release_scratch(device);
		status_code st = alloc_floats(be, rows, dim, &device->x);
		if (st == OK)
			st = alloc_floats(be, rows, columns, &device->gate);
		if (st == OK)
			st = alloc_floats(be, rows, columns, &device->up);
		if (st == OK)
			st = alloc_floats(be, rows, columns, &device->act);
		if (st == OK)
			st = alloc_floats(be, rows, columns, &device->packed);
		if (st == OK)
			st = alloc_floats(be, rows, shard->max_inter, &device->full);
		if (st == OK)
			st = alloc_floats(be, rows, outputs, &device->y);
		if (st != OK)
			return st;
		widest = MAX(widest, MAX(columns, outputs));
	}
	size_t row_size = (size_t)rows * sizeof(float);
	shard->x_host	= xrealloc(shard->x_host, row_size * (size_t)dim);
	shard->y_host	= xrealloc(shard->y_host, row_size * (size_t)dim);
	shard->act_host = xrealloc(shard->act_host, row_size * (size_t)shard->max_inter);
	shard->received = xrealloc(shard->received, row_size * (size_t)widest);
	shard->capacity = rows;
	return OK;
}

static status_code send_rows(ffn_shard *shard, backend *be, const float *values, int rows, int k,
							 uint32_t q8_type, buffer *to) {
	if (q8_type)
		return shard_send_quantized(shard->owner->backend, values, rows, k, q8_type,
									&shard->staging, be, to);
	return be->buffer_write_f32(be, to, values, rows * k);
}

static status_code weight_matmul(backend *be, const buffer *w, uint32_t w_type, const buffer *input,
								 uint32_t q8_type, buffer *y, int n, int k, int rows) {
	return q8_type ? be->matmul_qonly(be, w, w_type, input, q8_type, y, n, k, rows)
				   : be->matmul_batch(be, w, w_type, input, y, n, k, rows);
}

static status_code run_activate(ffn_shard *shard, int index, const ffn_request *request,
								int x_offset, int out_offset) {
	backend		  *be	  = shard->set.devices[index];
	device_slices *device = &shard->devices[index];
	layer_slice	  *slice  = &device->layers[request->li];
	int			   dim	  = shard->owner->dim;
	int			   rows	  = request->rows;
	size_t		   size	  = (size_t)rows * (size_t)slice->columns * sizeof(float);
	buffer		   x	  = buffer_slice(&device->x, (size_t)x_offset * (size_t)dim * sizeof(float),
										 (size_t)rows * (size_t)dim * sizeof(float));
	buffer		   out	  = buffer_slice(&device->act, (size_t)out_offset * sizeof(float), size);
	const buffer  *input  = be == request->owner ? &request->x : &x;
	uint32_t	   q8	  = be == request->owner ? 0 : slice->input_q8;
	status_code	   st	  = OK;
	if (be != request->owner)
		st =
			send_rows(shard, be, shard->x_host + (size_t)x_offset * (size_t)dim, rows, dim, q8, &x);
	if (st == OK)
		st = weight_matmul(be, &slice->gate, slice->gate_type, input, q8, &device->gate,
						   slice->columns, dim, rows);
	if (st == OK)
		st = weight_matmul(be, &slice->up, slice->up_type, input, q8, &device->up, slice->columns,
						   dim, rows);
	if (st == OK)
		st = be->ffn_activate_batch(be, &device->gate, &device->up, &out, slice->columns,
									request->activation, rows);
	uint32_t act_q8 = shard->act_q8[request->li];
	if (st != OK || !act_q8)
		return st;
	buffer packed =
		buffer_slice(&device->packed, (size_t)out_offset * sizeof(float),
					 (size_t)floats_for(rows, act_bytes(act_q8, slice->columns)) * sizeof(float));
	return be->quantize_rows(be, &out, slice->columns, rows, act_q8, &packed);
}

static int stage_floats(const ffn_shard *shard, int index, shard_stage stage,
						const ffn_request *request) {
	const layer_slice *slice = &shard->devices[index].layers[request->li];
	if (stage == STAGE_DOWN)
		return request->rows * slice->outputs;
	return floats_for(request->rows, act_bytes(shard->act_q8[request->li], slice->columns));
}

static int act_floats(const ffn_shard *shard, const ffn_request *request) {
	int inter = model_layer_intermediate(shard->owner, request->li);
	return floats_for(request->rows, act_bytes(shard->act_q8[request->li], inter));
}

static status_code exchange_act(ffn_shard *shard, int index, const ffn_request *request,
								const float *host_act, int out_offset, buffer *full) {
	backend		  *be	  = shard->set.devices[index];
	device_slices *device = &shard->devices[index];
	layer_slice	  *slice  = &device->layers[request->li];
	uint32_t	   act_q8 = shard->act_q8[request->li];
	int			   inter  = model_layer_intermediate(shard->owner, request->li);
	int			   floats = floats_for(request->rows, act_bytes(act_q8, slice->columns));
	buffer own = buffer_slice(act_q8 ? &device->packed : &device->act,
							  (size_t)out_offset * sizeof(float), (size_t)floats * sizeof(float));
	exchange_member members[EXCHANGE_MAX_MEMBERS];
	int				n_members = 0;
	for (int i = 0; i < shard->set.n; i++) {
		const layer_slice *other = &shard->devices[i].layers[request->li];
		backend			  *peer	 = shard->set.devices[i];
		exchange_kind	   kind	 = i == index		? EXCHANGE_SELF
								   : peer->exchange ? EXCHANGE_PEER
													: EXCHANGE_INLINE;
		if (!other->columns && !(kind == EXCHANGE_PEER && other->outputs))
			continue;
		members[n_members++] = (exchange_member){.index		= (uint32_t)i,
												 .kind		= kind,
												 .first		= act_bytes(act_q8, other->first),
												 .len		= act_bytes(act_q8, other->columns),
												 .peer		= peer,
												 .receives	= other->outputs > 0,
												 .rows_data = host_act};
	}
	exchange_desc desc = {.group	 = shard->group,
						  .self		 = (uint32_t)index,
						  .rows		 = request->rows,
						  .n_members = n_members,
						  .stride	 = act_bytes(act_q8, inter),
						  .own_len	 = act_bytes(act_q8, slice->columns),
						  .own		 = &own,
						  .out		 = slice->outputs ? full : NULL,
						  .members	 = members};
	return be->exchange(be, &desc);
}

static status_code run_down(ffn_shard *shard, int index, const ffn_request *request, int act_offset,
							int columns_offset, int out_offset) {
	backend		  *be	  = shard->set.devices[index];
	device_slices *device = &shard->devices[index];
	layer_slice	  *slice  = &device->layers[request->li];
	uint32_t	   act_q8 = shard->act_q8[request->li];
	int			   inter  = model_layer_intermediate(shard->owner, request->li);
	int			   rows	  = request->rows;
	int			   floats = act_floats(shard, request);
	const float	  *host	  = shard->act_host + act_offset;
	buffer		   act	  = buffer_slice(&device->full, (size_t)act_offset * sizeof(float),
										 (size_t)floats * sizeof(float));
	status_code st = be->exchange ? exchange_act(shard, index, request, host, columns_offset, &act)
					 : slice->outputs ? be->buffer_write_f32(be, &act, host, floats)
									  : OK;
	if (st != OK || !slice->outputs)
		return st;
	buffer out = buffer_slice(&device->y, (size_t)out_offset * sizeof(float),
							  (size_t)rows * (size_t)slice->outputs * sizeof(float));
	return weight_matmul(be, &slice->down, slice->down_type, &act, act_q8, &out, slice->outputs,
						 inter, rows);
}

static const buffer *stage_output(const ffn_shard *shard, int index, shard_stage stage,
								  const ffn_request *requests) {
	const device_slices *device = &shard->devices[index];
	if (stage == STAGE_DOWN)
		return &device->y;
	return shard->act_q8[requests[0].li] ? &device->packed : &device->act;
}

static status_code post_stage(ffn_shard *shard, int index, shard_stage stage,
							  const ffn_request *requests, int n_requests, bool read) {
	backend *be			 = shard->set.devices[index];
	int		 rows_before = 0, act_offset = 0, out_offset = 0, columns_offset = 0;
	for (int r = 0; r < n_requests; r++) {
		const ffn_request *request = &requests[r];
		int				   floats  = stage_floats(shard, index, stage, request);
		int				   columns = stage_floats(shard, index, STAGE_ACTIVATE, request);
		status_code		   st	   = OK;
		if (stage == STAGE_DOWN)
			st = run_down(shard, index, request, act_offset, columns_offset, out_offset);
		else if (floats)
			st = run_activate(shard, index, request, rows_before, out_offset);
		if (st != OK)
			return st;
		rows_before += request->rows;
		act_offset += act_floats(shard, request);
		columns_offset += columns;
		out_offset += floats;
	}
	if (!read || !out_offset || !be->buffer_read_f32_post)
		return OK;
	return be->buffer_read_f32_post(be, stage_output(shard, index, stage, requests), out_offset,
									NULL, 0);
}

static status_code finish_read(backend *be, const buffer *from, float *to, int n) {
	return be->buffer_read_f32_post ? be->buffer_read_f32_wait(be, to, NULL)
									: be->buffer_read_f32(be, from, to, n);
}

static status_code collect_stage(ffn_shard *shard, int index, shard_stage stage,
								 const ffn_request *requests, int n_requests) {
	int total = 0;
	for (int r = 0; r < n_requests; r++)
		total += stage_floats(shard, index, stage, &requests[r]);
	if (!total)
		return OK;
	status_code st =
		finish_read(shard->set.devices[index], stage_output(shard, index, stage, requests),
					shard->received, total);
	if (st != OK)
		return st;
	const float *from = shard->received;
	float		*to	  = stage == STAGE_ACTIVATE ? shard->act_host : shard->y_host;
	for (int r = 0; r < n_requests; r++) {
		const ffn_request *request = &requests[r];
		const layer_slice *slice   = &shard->devices[index].layers[request->li];
		uint32_t		   q8_type = stage == STAGE_ACTIVATE ? shard->act_q8[request->li] : 0;
		int				   first   = stage == STAGE_ACTIVATE ? slice->first : slice->out_first;
		int				   width   = stage == STAGE_ACTIVATE ? slice->columns : slice->outputs;
		size_t			   part	   = act_bytes(q8_type, width);
		size_t full = stage == STAGE_ACTIVATE
						  ? act_bytes(q8_type, model_layer_intermediate(shard->owner, request->li))
						  : (size_t)shard->owner->dim * sizeof(float);
		for (int row = 0; row < request->rows; row++)
			memcpy((char *)to + (size_t)row * full + act_bytes(q8_type, first),
				   (const char *)from + (size_t)row * part, part);
		from += stage_floats(shard, index, stage, request);
		to += stage == STAGE_ACTIVATE ? act_floats(shard, request)
									  : request->rows * shard->owner->dim;
	}
	return OK;
}

static bool host_needs_act(const ffn_shard *shard) {
	for (int i = 0; i < shard->set.n; i++)
		if (!shard->set.devices[i]->exchange && shard->devices[i].max_outputs)
			return true;
	return false;
}

static status_code run_activations(ffn_shard *shard, const ffn_request *requests, int n_requests) {
	bool		needed = host_needs_act(shard);
	status_code st	   = OK;
	for (int i = 0; i < shard->set.n && st == OK; i++)
		if (shard->set.devices[i]->exchange)
			st = post_stage(shard, i, STAGE_ACTIVATE, requests, n_requests, needed);
	for (int i = 0; i < shard->set.n && st == OK; i++) {
		if (shard->set.devices[i]->exchange)
			continue;
		st = post_stage(shard, i, STAGE_ACTIVATE, requests, n_requests, true);
		if (st == OK)
			st = collect_stage(shard, i, STAGE_ACTIVATE, requests, n_requests);
	}
	for (int i = 0; i < shard->set.n && st == OK && needed; i++)
		if (shard->set.devices[i]->exchange)
			st = collect_stage(shard, i, STAGE_ACTIVATE, requests, n_requests);
	return st;
}

static status_code run_downs(ffn_shard *shard, const ffn_request *requests, int n_requests) {
	for (int remote = 1; remote >= 0; remote--)
		for (int i = 0; i < shard->set.n; i++) {
			if ((shard->set.devices[i]->exchange != NULL) != (bool)remote)
				continue;
			status_code st = post_stage(shard, i, STAGE_DOWN, requests, n_requests, true);
			if (st != OK)
				return st;
		}
	for (int i = 0; i < shard->set.n; i++) {
		status_code st = collect_stage(shard, i, STAGE_DOWN, requests, n_requests);
		if (st != OK)
			return st;
	}
	return OK;
}

status_code ffn_shard_forward(ffn_shard *shard, const ffn_request *requests, int n_requests) {
	int dim	 = shard->owner->dim;
	int rows = 0;
	for (int r = 0; r < n_requests; r++)
		rows += requests[r].rows;
	status_code st = ensure_scratch(shard, rows);
	float	   *to = shard->x_host;
	for (int r = 0; r < n_requests && st == OK; r++) {
		st = finish_read(requests[r].owner, &requests[r].x, to, requests[r].rows * dim);
		to += (size_t)requests[r].rows * (size_t)dim;
	}
	if (st == OK)
		st = run_activations(shard, requests, n_requests);
	if (st == OK)
		st = run_downs(shard, requests, n_requests);
	const float *from = shard->y_host;
	for (int r = 0; r < n_requests && st == OK; r++) {
		backend *owner = requests[r].owner;
		buffer	 y	   = requests[r].y;
		st			   = owner->buffer_write_f32(owner, &y, from, requests[r].rows * dim);
		from += (size_t)requests[r].rows * (size_t)dim;
	}
	return st;
}
