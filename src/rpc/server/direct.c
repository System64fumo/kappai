#include "rpc/server/session.h"

#include "loader/gguf.h"
#include "log.h"

#include <pthread.h>
#include <string.h>

typedef struct {
	uint32_t	 index, input_q8;
	int			 first, columns, out_first, outputs;
	rpc_endpoint endpoint;
} direct_member;

typedef struct publication {
	struct publication *next;
	const srv_session  *session;
	backend			   *be;
	uint64_t			group;
	uint32_t			self, li, act_q8, types[3];
	int					dim, inter, n_members, rows;
	direct_member		members[EXCHANGE_MAX_MEMBERS];
	buffer				weights[3];
	buffer				gate, up, act, packed, full, y, input;
} publication;

static publication	  *publications;
static pthread_mutex_t compute_mtx = PTHREAD_MUTEX_INITIALIZER;

void direct_lock(void) {
	pthread_mutex_lock(&compute_mtx);
}

void direct_unlock(void) {
	pthread_mutex_unlock(&compute_mtx);
}

static size_t act_bytes(uint32_t q8_type, int columns) {
	return q8_type ? ggml_row_size(q8_type, (size_t)columns) : (size_t)columns * sizeof(float);
}

static int floats_for(int rows, size_t row_bytes) {
	return (int)(((size_t)rows * row_bytes + sizeof(float) - 1) / sizeof(float));
}

static const direct_member *own_member(const publication *p) {
	for (int i = 0; i < p->n_members; i++)
		if (p->members[i].index == p->self)
			return &p->members[i];
	return NULL;
}

static publication *find_publication(uint64_t group, uint32_t li) {
	direct_lock();
	publication *p = publications;
	while (p && (p->group != group || p->li != li))
		p = p->next;
	direct_unlock();
	return p;
}

static void release_scratch(publication *p) {
	buffer_release(&p->gate);
	buffer_release(&p->up);
	buffer_release(&p->act);
	buffer_release(&p->packed);
	buffer_release(&p->full);
	buffer_release(&p->y);
	buffer_release(&p->input);
	p->rows = 0;
}

static status_code alloc_floats(backend *be, int rows, int width, buffer *out) {
	return be->buffer_alloc_scratch(be, (size_t)rows * (size_t)width * sizeof(float), out);
}

static status_code ensure_scratch(publication *p, int rows) {
	if (rows <= p->rows)
		return OK;
	release_scratch(p);
	const direct_member *own		= own_member(p);
	buffer				*buffers[] = {&p->gate, &p->up, &p->act, &p->packed, &p->full, &p->y, &p->input};
	int					 widths[]  = {own->columns, own->columns, own->columns,
									  own->columns, p->inter,	   own->outputs,
									  p->dim};
	status_code st = OK;
	for (size_t i = 0; st == OK && i < ARRAY_LEN(buffers); i++)
		st = alloc_floats(p->be, rows, widths[i], buffers[i]);
	if (st == OK)
		p->rows = rows;
	return st;
}

status_code direct_publish(srv_session *s, rpc_msg *msg) {
	rpc_rd		*rd = &msg->rd;
	publication *p	= xnew0(publication, 1);
	p->session		= s;
	p->be			= s->be;
	p->group		= rpc_rd_u64(rd);
	p->self			= rpc_rd_u32(rd);
	p->li			= rpc_rd_u32(rd);
	p->dim			= rpc_rd_i32(rd);
	p->inter		= rpc_rd_i32(rd);
	p->act_q8		= rpc_rd_u32(rd);
	bool valid		= backend_has_cap(p->be, BCAP_IS_HOST);
	for (int i = 0; i < 3; i++) {
		p->types[i]			 = rpc_rd_u32(rd);
		const buffer *weight = rpc_msg_buf(msg);
		valid				 = valid && weight;
		if (weight)
			p->weights[i] = *weight;
	}
	p->n_members = (int)rpc_rd_u32(rd);
	valid = valid && p->n_members > 0 && p->n_members <= EXCHANGE_MAX_MEMBERS;
	for (int i = 0; valid && i < p->n_members; i++) {
		direct_member *member = &p->members[i];
		member->index		  = rpc_rd_u32(rd);
		member->input_q8	  = rpc_rd_u32(rd);
		member->first		  = rpc_rd_i32(rd);
		member->columns		  = rpc_rd_i32(rd);
		member->out_first	  = rpc_rd_i32(rd);
		member->outputs		  = rpc_rd_i32(rd);
		rpc_rd_str(rd, member->endpoint.host, sizeof(member->endpoint.host));
		member->endpoint.port = rpc_rd_i32(rd);
		valid = member->index < EXCHANGE_MAX_MEMBERS && member->first + member->columns <= p->inter &&
				member->out_first + member->outputs <= p->dim;
	}
	if (rd->bad || !valid || !own_member(p)) {
		xfree(p);
		return ERR_FORMAT;
	}
	p->next		 = publications;
	publications = p;
	return OK;
}

static buffer host_view(const publication *p, const void *data, size_t size) {
	return (buffer){.handle = (void *)data, .size = size, .owner = p->be};
}

static status_code activate(publication *p, const float *input, uint32_t input_q8, int activation,
							int rows) {
	const direct_member *own = own_member(p);
	backend				*be	 = p->be;
	status_code			 st	 = ensure_scratch(p, rows);
	buffer x = host_view(p, input, (size_t)rows * act_bytes(input_q8, p->dim));
	const buffer *weights[]	 = {&p->weights[0], &p->weights[1]};
	buffer		 *products[] = {&p->gate, &p->up};
	const int	  columns[]	 = {own->columns, own->columns};
	if (st == OK)
		st = input_q8 ? be->matmul_multi_qonly(be, weights, p->types, &x, input_q8, products,
											   columns, p->dim, 2, rows)
					  : be->matmul_multi_batch(be, weights, p->types, &x, products, columns, p->dim,
											   2, rows);
	if (st != OK)
		return st;
	if (p->act_q8)
		return be->ffn_activate_quantize(be, &p->gate, &p->up, &p->act, &p->packed, own->columns,
										 activation, p->act_q8, rows);
	return be->ffn_activate_batch(be, &p->gate, &p->up, &p->act, own->columns, activation, rows);
}

static status_code assemble(srv_session *s, publication *p, const float *own_act, int rows,
							uint8_t *full) {
	const direct_member *own	 = own_member(p);
	size_t				 stride	 = act_bytes(p->act_q8, p->inter);
	size_t				 own_len = act_bytes(p->act_q8, own->columns);
	uint64_t			 group	 = (p->group << 10) | p->li;
	status_code			 st		 = OK;
	for (int i = 0; st == OK && i < p->n_members; i++) {
		const direct_member *member = &p->members[i];
		if (member == own)
			continue;
		rpc_conn *link = peer_connection(&s->links[member->index], &member->endpoint);
		st = link ? send_part(link, part_key(group, p->self, member->index), own_act,
							  (size_t)rows * own_len)
				  : ERR_IO;
	}
	for (int i = 0; st == OK && i < p->n_members; i++) {
		const direct_member *member = &p->members[i];
		size_t				 len	= act_bytes(p->act_q8, member->columns);
		size_t				 first	= act_bytes(p->act_q8, member->first);
		if (member == own) {
			scatter(full, stride, first, (const uint8_t *)own_act, len, rows);
			continue;
		}
		part *received = take_part(part_key(group, member->index, p->self));
		if (received && received->len == (size_t)rows * len)
			scatter(full, stride, first, received->data, len, rows);
		else
			st = ERR_IO;
		part_release(received);
	}
	return st;
}

static status_code run_down(publication *p, int rows) {
	const direct_member *own = own_member(p);
	backend				*be	 = p->be;
	if (p->act_q8)
		return be->matmul_qonly(be, &p->weights[2], p->types[2], &p->full, p->act_q8, &p->y,
								own->outputs, p->inter, rows);
	return be->matmul_batch(be, &p->weights[2], p->types[2], &p->full, &p->y, own->outputs,
							p->inter, rows);
}

static status_code compute_published(srv_session *s, publication *p, const float *input,
									 uint32_t input_q8, int activation, int rows) {
	direct_lock();
	status_code st = activate(p, input, input_q8, activation, rows);
	direct_unlock();
	if (st == OK)
		st = assemble(s, p, buffer_f32(p->act_q8 ? &p->packed : &p->act), rows,
					  (uint8_t *)buffer_f32(&p->full));
	if (st != OK)
		return st;
	direct_lock();
	st = run_down(p, rows);
	direct_unlock();
	return st;
}

static status_code quantize_input(publication *p, const float *input, uint32_t q8_type, int rows,
								  float *out) {
	backend *be		= p->be;
	buffer	 x		= host_view(p, input, (size_t)rows * (size_t)p->dim * sizeof(float));
	buffer	 packed = host_view(p, out, (size_t)rows * act_bytes(q8_type, p->dim));
	direct_lock();
	status_code st = be->quantize_rows(be, &x, p->dim, rows, q8_type, &packed);
	direct_unlock();
	return st;
}

typedef struct {
	uint64_t group;
	uint32_t li;
	int32_t	 rows, activation;
	uint32_t input_q8;
} job_header;

static status_code post_job(srv_session *s, publication *p, const direct_member *member,
							const float *input, uint32_t input_q8, int activation, int rows,
							rpc_conn **posted) {
	rpc_conn *peer = peer_connection(&s->peers[member->index], &member->endpoint);
	if (!peer)
		return ERR_IO;
	job_header	header = {.group	   = p->group,
						  .li		   = p->li,
						  .rows		   = rows,
						  .activation = activation,
						  .input_q8   = input_q8};
	size_t		bytes  = (size_t)floats_for(rows, act_bytes(input_q8, p->dim)) * sizeof(float);
	status_code st =
		rpc_send_split(peer, RPC_CTL_FFN_PART, &header, sizeof(header), input, bytes);
	if (st == OK)
		*posted = peer;
	return st;
}

static void scatter_outputs(float *y, const publication *p, const direct_member *member,
							const float *from, int rows) {
	scatter((uint8_t *)y, (size_t)p->dim * sizeof(float),
			(size_t)member->out_first * sizeof(float), (const uint8_t *)from,
			(size_t)member->outputs * sizeof(float), rows);
}

static status_code collect_job(rpc_conn *peer, const publication *p, const direct_member *member,
							   float *y, int rows) {
	rpc_reply	reply;
	status_code st = rpc_call_end(peer, &reply);
	if (st != OK)
		return st;
	st = reply.status;
	if (st == OK && reply.len != (size_t)rows * (size_t)member->outputs * sizeof(float))
		st = ERR_FORMAT;
	if (st == OK)
		scatter_outputs(y, p, member, (const float *)reply.data, rows);
	rpc_reply_free(&reply);
	return st;
}

static status_code run_members(srv_session *s, publication *p, const float *input, int activation,
							   int rows, float *y) {
	const direct_member *own	= own_member(p);
	rpc_conn			*posted[EXCHANGE_MAX_MEMBERS] = {NULL};
	uint32_t packed_q8 = 0;
	direct_lock();
	status_code st = ensure_scratch(p, rows);
	direct_unlock();
	float *packed = st == OK ? buffer_f32(&p->input) : NULL;
	for (int i = 0; st == OK && i < p->n_members; i++) {
		const direct_member *member = &p->members[i];
		if (member == own)
			continue;
		if (member->input_q8 && member->input_q8 != packed_q8) {
			st		  = quantize_input(p, input, member->input_q8, rows, packed);
			packed_q8 = member->input_q8;
		}
		if (st == OK)
			st = post_job(s, p, member, member->input_q8 ? packed : input, member->input_q8,
						  activation, rows, &posted[i]);
	}
	if (st == OK)
		st = compute_published(s, p, input, 0, activation, rows);
	if (st == OK)
		scatter_outputs(y, p, own, buffer_f32(&p->y), rows);
	for (int i = 0; i < p->n_members; i++) {
		if (!posted[i])
			continue;
		status_code collected = collect_job(posted[i], p, &p->members[i], y, rows);
		if (st == OK)
			st = collected;
	}
	return st;
}

status_code direct_run(srv_session *s, rpc_msg *msg) {
	uint64_t	  group		 = rpc_rd_u64(&msg->rd);
	uint32_t	  li		 = rpc_rd_u32(&msg->rd);
	int			  rows		 = rpc_rd_i32(&msg->rd);
	int			  activation = rpc_rd_i32(&msg->rd);
	const buffer *x			 = rpc_msg_buf(msg);
	const buffer *out		 = rpc_msg_buf(msg);
	if (msg->rd.bad || !x || !out || rows <= 0)
		return ERR_FORMAT;
	publication *p = find_publication(group, li);
	if (!p)
		return ERR_NOT_FOUND;

	return run_members(s, p, buffer_f32(x), activation, rows, buffer_f32(out));
}

status_code direct_part(srv_session *s, rpc_rd *rd) {
	uint64_t	group	   = rpc_rd_u64(rd);
	uint32_t	li		   = rpc_rd_u32(rd);
	int			rows	   = rpc_rd_i32(rd);
	int			activation = rpc_rd_i32(rd);
	uint32_t	input_q8   = rpc_rd_u32(rd);
	size_t		bytes	   = rd->len - rd->pos;
	const void *data	   = rpc_rd_bytes(rd, bytes);
	if (rd->bad || !data || rows <= 0)
		return ERR_FORMAT;
	publication *p = find_publication(group, li);
	if (!p)
		return ERR_NOT_FOUND;
	if (bytes != (size_t)floats_for(rows, act_bytes(input_q8, p->dim)) * sizeof(float))
		return ERR_FORMAT;

	status_code st = compute_published(s, p, data, input_q8, activation, rows);
	if (st != OK)
		return st;
	s->reply_view	  = buffer_f32(&p->y);
	s->reply_view_len = (size_t)rows * (size_t)own_member(p)->outputs * sizeof(float);
	return OK;
}

void direct_session_close(srv_session *s) {
	direct_lock();
	for (publication **link = &publications; *link;) {
		publication *p = *link;
		if (p->session != s) {
			link = &p->next;
			continue;
		}
		*link = p->next;
		release_scratch(p);
		xfree(p);
	}
	direct_unlock();
}
