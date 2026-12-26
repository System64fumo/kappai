#include "rpc/server/session.h"

#include "log.h"
#include "recipe.h"

#include <pthread.h>
#include <string.h>

typedef struct publication {
	struct publication *next;
	const srv_session  *session;
	backend			   *be;
	uint32_t			group, li, types[3];
	int					dim, columns, rows;
	buffer				weights[3];
	buffer				x, gate, up, act, out;
} publication;

static publication	  *publications;
static pthread_mutex_t compute_mtx	= PTHREAD_MUTEX_INITIALIZER;

void direct_lock(void) {
	pthread_mutex_lock(&compute_mtx);
}

void direct_unlock(void) {
	pthread_mutex_unlock(&compute_mtx);
}

static void free_scratch(publication *p) {
	if (!p->rows)
		return;
	backend *be = p->be;
	be->buffer_free(be, &p->x);
	be->buffer_free(be, &p->gate);
	be->buffer_free(be, &p->up);
	be->buffer_free(be, &p->act);
	be->buffer_free(be, &p->out);
	p->rows = 0;
}

static status_code ensure_scratch(publication *p, int rows) {
	if (rows <= p->rows)
		return OK;
	free_scratch(p);
	backend	   *be	 = p->be;
	size_t		dim	 = (size_t)rows * (size_t)p->dim * sizeof(float);
	size_t		cols = (size_t)rows * (size_t)p->columns * sizeof(float);
	status_code st	 = be->buffer_alloc_scratch(be, dim, &p->x);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, cols, &p->gate);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, cols, &p->up);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, cols, &p->act);
	if (st == OK)
		st = be->buffer_alloc_scratch(be, dim, &p->out);
	if (st == OK)
		p->rows = rows;
	return st;
}

status_code direct_publish(srv_session *s, rpc_msg *msg) {
	publication p = {.session = s, .be = s->be};
	p.group		  = rpc_rd_u32(&msg->rd);
	p.li		  = rpc_rd_u32(&msg->rd);
	p.dim		  = rpc_rd_i32(&msg->rd);
	p.columns	  = rpc_rd_i32(&msg->rd);
	for (int i = 0; i < 3; i++)
		p.types[i] = rpc_rd_u32(&msg->rd);
	for (int i = 0; i < 3; i++) {
		const buffer *weight = rpc_msg_buf(msg);
		if (!weight)
			return ERR_FORMAT;
		p.weights[i] = *weight;
	}
	publication *stored = xnew(publication, 1);
	*stored				= p;
	stored->next		= publications;
	publications		= stored;
	return OK;
}

static status_code compute_part(publication *p, const float *input, float *result, int rows) {
	status_code st = ensure_scratch(p, rows);
	if (st != OK)
		return st;
	backend *be = p->be;
	st			= be->buffer_write_f32(be, &p->x, input, rows * p->dim);
	if (st == OK)
		st = be->matmul_batch(be, &p->weights[0], p->types[0], &p->x, &p->gate, p->columns, p->dim,
							  rows);
	if (st == OK)
		st = be->matmul_batch(be, &p->weights[1], p->types[1], &p->x, &p->up, p->columns, p->dim,
							  rows);
	if (st == OK)
		st = be->ffn_activate_batch(be, &p->gate, &p->up, &p->act, p->columns, ACTIVATION_GELU,
									rows);
	if (st == OK)
		st = be->matmul_batch(be, &p->weights[2], p->types[2], &p->act, &p->out, p->dim,
							  p->columns, rows);
	return st == OK ? be->buffer_read_f32(be, &p->out, result, rows * p->dim) : st;
}

static status_code compute_published(uint32_t group, uint32_t li, const float *input,
									 float *result, int rows, int dim) {
	direct_lock();
	publication *p = publications;
	while (p && (p->group != group || p->li != li))
		p = p->next;
	status_code st = p && p->dim == dim ? compute_part(p, input, result, rows) : ERR_NOT_FOUND;
	direct_unlock();
	return st;
}

status_code direct_add_peer(srv_session *s, rpc_rd *rd) {
	uint32_t	 index = rpc_rd_u32(rd);
	rpc_endpoint ep	   = {0};
	rpc_rd_str(rd, ep.host, sizeof(ep.host));
	ep.port = rpc_rd_i32(rd);
	if (rd->bad || index >= RPC_MAX_ENDPOINTS || s->peers[index])
		return ERR_FORMAT;
	rpc_conn   *peer = xnew0(rpc_conn, 1);
	status_code st	 = rpc_connect(peer, &ep, RPC_CONNECT_TIMEOUT_MS);
	if (st != OK) {
		ERROR("rpc: cannot connect to peer %s:%d", ep.host, ep.port);
		xfree(peer);
		return st;
	}
	s->peers[index] = peer;
	return OK;
}

static status_code post_part(rpc_conn *peer, uint32_t group, uint32_t li, const float *input,
							 int rows, int dim) {
	rpc_wr w;
	rpc_wr_init(&w);
	rpc_wr_u32(&w, group);
	rpc_wr_u32(&w, li);
	rpc_wr_i32(&w, rows);
	rpc_wr_bytes(&w, input, (size_t)rows * (size_t)dim * sizeof(float));
	status_code st = w.bad ? ERR_IO : rpc_call_begin(peer, RPC_CTL_FFN_PART, w.p, w.len);
	rpc_wr_free(&w);
	return st;
}

static status_code collect_part(rpc_conn *peer, float *result, int n) {
	rpc_reply	reply;
	status_code st = rpc_call_end(peer, &reply);
	if (st != OK)
		return st;
	st = reply.status;
	if (st == OK && reply.len != (size_t)n * sizeof(float))
		st = ERR_FORMAT;
	if (st == OK)
		memcpy(result, reply.data, reply.len);
	rpc_reply_free(&reply);
	return st;
}

status_code direct_run(srv_session *s, rpc_msg *msg) {
	uint32_t	  li  = rpc_rd_u32(&msg->rd);
	int			  dim  = rpc_rd_i32(&msg->rd);
	int			  rows = rpc_rd_i32(&msg->rd);
	const buffer *x	  = rpc_msg_buf(msg);
	const buffer *out = rpc_msg_buf(msg);
	uint32_t	  n	  = rpc_rd_u32(&msg->rd);
	if (!x || !out || dim <= 0 || rows <= 0 || !n || n > RPC_MAX_ENDPOINTS)
		return ERR_FORMAT;
	uint32_t index[RPC_MAX_ENDPOINTS], group[RPC_MAX_ENDPOINTS];
	for (uint32_t i = 0; i < n; i++) {
		index[i] = rpc_rd_u32(&msg->rd);
		group[i] = rpc_rd_u32(&msg->rd);
		if (index[i] != RPC_FFN_SELF && (index[i] >= RPC_MAX_ENDPOINTS || !s->peers[index[i]]))
			return ERR_FORMAT;
	}
	if (msg->rd.bad)
		return ERR_FORMAT;

	int			length = rows * dim;
	float	   *input  = xnew(float, (size_t)length * 4);
	float	   *part   = input + length;
	float	   *own	   = part + length;
	float	   *sum	   = own + length;
	direct_lock();
	status_code st = s->be->buffer_read_f32(s->be, x, input, length);
	direct_unlock();
	for (uint32_t i = 0; st == OK && i < n; i++)
		if (index[i] != RPC_FFN_SELF)
			st = post_part(s->peers[index[i]], group[i], li, input, rows, dim);
	for (uint32_t i = 0; st == OK && i < n; i++)
		if (index[i] == RPC_FFN_SELF)
			st = compute_published(group[i], li, input, own, rows, dim);
	memset(sum, 0, (size_t)length * sizeof(float));
	for (uint32_t i = 0; st == OK && i < n; i++) {
		const float *from = own;
		if (index[i] != RPC_FFN_SELF) {
			st	 = collect_part(s->peers[index[i]], part, length);
			from = part;
		}
		for (int j = 0; st == OK && j < length; j++)
			sum[j] += from[j];
	}
	if (st == OK) {
		buffer y = *out;
		direct_lock();
		st = s->be->buffer_write_f32(s->be, &y, sum, length);
		direct_unlock();
	}
	xfree(input);
	return st;
}

status_code direct_part(rpc_rd *rd, rpc_wr *reply) {
	uint32_t	group = rpc_rd_u32(rd);
	uint32_t	li	  = rpc_rd_u32(rd);
	int			rows  = rpc_rd_i32(rd);
	size_t		bytes = rd->len - rd->pos;
	const void *data  = rpc_rd_bytes(rd, bytes);
	if (rd->bad || !data || rows <= 0 || !bytes)
		return ERR_FORMAT;
	int	   length = (int)(bytes / sizeof(float));
	float *input  = xnew(float, (size_t)length * 2);
	float *result = input + length;
	memcpy(input, data, bytes);
	status_code st = compute_published(group, li, input, result, rows, length / rows);
	if (st == OK)
		rpc_wr_bytes(reply, result, bytes);
	xfree(input);
	return st;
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
		free_scratch(p);
		xfree(p);
	}
	direct_unlock();
	for (int i = 0; i < RPC_MAX_ENDPOINTS; i++) {
		if (!s->peers[i])
			continue;
		rpc_conn_close(s->peers[i]);
		XFREE(s->peers[i]);
	}
}
