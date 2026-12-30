#include "rpc/server/session.h"

#include "log.h"

#include <errno.h>
#include <pthread.h>
#include <string.h>
#include <time.h>

#define EXCHANGE_TIMEOUT_SEC 30

static part			  *parts;
static pthread_mutex_t parts_mtx	= PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  part_arrived = PTHREAD_COND_INITIALIZER;

uint64_t part_key(uint64_t group, uint32_t from, uint32_t to) {
	return (group << 16) | (from << 8) | to;
}

static size_t round_to_floats(size_t bytes) {
	return (bytes + sizeof(float) - 1) / sizeof(float) * sizeof(float);
}

static part *free_parts;

static part *part_acquire(size_t len) {
	pthread_mutex_lock(&parts_mtx);
	part *p = free_parts;
	if (p)
		free_parts = p->next;
	pthread_mutex_unlock(&parts_mtx);
	if (p && p->capacity >= len)
		return p;
	xfree(p);
	p			= xmalloc(sizeof(*p) + len);
	p->capacity = len;
	return p;
}

void part_release(part *p) {
	if (!p)
		return;
	pthread_mutex_lock(&parts_mtx);
	p->next	   = free_parts;
	free_parts = p;
	pthread_mutex_unlock(&parts_mtx);
}

status_code exchange_deliver(rpc_rd *rd) {
	uint64_t	key	 = rpc_rd_u64(rd);
	size_t		len	 = rd->len - rd->pos;
	const void *data = rpc_rd_bytes(rd, len);
	if (rd->bad || !data)
		return ERR_FORMAT;
	part *arrived = part_acquire(len);
	arrived->next = NULL;
	arrived->key  = key;
	arrived->len  = len;
	memcpy(arrived->data, data, len);
	pthread_mutex_lock(&parts_mtx);
	part **tail = &parts;
	while (*tail)
		tail = &(*tail)->next;
	*tail = arrived;
	pthread_cond_broadcast(&part_arrived);
	pthread_mutex_unlock(&parts_mtx);
	return OK;
}

part *take_part(uint64_t key) {
	struct timespec deadline;
	clock_gettime(CLOCK_REALTIME, &deadline);
	deadline.tv_sec += EXCHANGE_TIMEOUT_SEC;
	part *found = NULL;
	pthread_mutex_lock(&parts_mtx);
	while (!found) {
		for (part **link = &parts; *link; link = &(*link)->next) {
			if ((*link)->key != key)
				continue;
			found = *link;
			*link = found->next;
			break;
		}
		if (!found && pthread_cond_timedwait(&part_arrived, &parts_mtx, &deadline) == ETIMEDOUT)
			break;
	}
	pthread_mutex_unlock(&parts_mtx);
	return found;
}

rpc_conn *peer_connection(rpc_conn **slot, const rpc_endpoint *endpoint) {
	if (*slot)
		return *slot;
	rpc_conn *peer = xnew0(rpc_conn, 1);
	if (rpc_connect(peer, endpoint, RPC_CONNECT_TIMEOUT_MS) != OK) {
		ERROR("rpc: cannot connect to peer %s:%d", endpoint->host, endpoint->port);
		xfree(peer);
		return NULL;
	}
	*slot = peer;
	return peer;
}

status_code send_part(rpc_conn *peer, uint64_t key, const void *data, size_t len) {
	return rpc_send_split(peer, RPC_CTL_PART, &key, sizeof(key), data, len);
}

void scatter(uint8_t *full, size_t stride, size_t first, const uint8_t *from, size_t bytes,
					int rows) {
	for (int row = 0; row < rows; row++)
		memcpy(full + (size_t)row * stride + first, from + (size_t)row * bytes, bytes);
}

status_code exchange_run(srv_session *s, rpc_msg *msg) {
	rpc_rd		 *rd	  = &msg->rd;
	uint64_t	  group	  = rpc_rd_u64(rd);
	uint32_t	  self	  = rpc_rd_u32(rd);
	int			  rows	  = rpc_rd_i32(rd);
	size_t		  stride  = rpc_rd_u64(rd);
	size_t		  own_len = rpc_rd_u64(rd);
	const buffer *own	  = rpc_msg_buf(msg);
	bool		  wants	  = rpc_rd_i32(rd) != 0;
	const buffer *out	  = wants ? rpc_msg_buf(msg) : NULL;
	uint32_t	  n		  = rpc_rd_u32(rd);
	if (rd->bad || !own || (wants && !out) || rows <= 0 || !stride || n > EXCHANGE_MAX_MEMBERS ||
		self >= EXCHANGE_MAX_MEMBERS)
		return ERR_FORMAT;

	size_t		full_size = round_to_floats((size_t)rows * stride);
	size_t		own_size  = round_to_floats((size_t)rows * own_len);
	uint8_t	   *scratch	  = xmalloc(own_size + full_size);
	uint8_t	   *full	  = scratch + own_size;
	status_code st		  = OK;
	if (own_len)
		st = s->be->buffer_read_f32(s->be, own, (float *)scratch, (int)(own_size / sizeof(float)));

	struct {
		uint32_t index, kind;
		size_t	 first, len;
	} members[EXCHANGE_MAX_MEMBERS];
	for (uint32_t i = 0; st == OK && i < n; i++) {
		members[i].index	  = rpc_rd_u32(rd);
		members[i].kind		  = rpc_rd_u32(rd);
		members[i].first	  = rpc_rd_u64(rd);
		members[i].len		  = rpc_rd_u64(rd);
		bool		 receives = rpc_rd_i32(rd) != 0;
		rpc_endpoint endpoint = {0};
		if (members[i].kind == EXCHANGE_PEER) {
			rpc_rd_str(rd, endpoint.host, sizeof(endpoint.host));
			endpoint.port = rpc_rd_i32(rd);
		}
		if (rd->bad || members[i].index >= EXCHANGE_MAX_MEMBERS ||
			members[i].first + members[i].len > stride) {
			st = ERR_FORMAT;
			break;
		}
		if (members[i].kind == EXCHANGE_INLINE) {
			const uint8_t *data = rpc_rd_bytes(rd, (size_t)rows * members[i].len);
			if (!data)
				st = ERR_FORMAT;
			else if (wants)
				scatter(full, stride, members[i].first, data, members[i].len, rows);
		}
		if (st == OK && members[i].kind == EXCHANGE_PEER && receives && own_len) {
			rpc_conn *peer = peer_connection(&s->peers[members[i].index], &endpoint);
			st = peer ? send_part(peer, part_key(group, self, members[i].index), scratch,
								  (size_t)rows * own_len)
					  : ERR_IO;
		}
	}

	for (uint32_t i = 0; st == OK && wants && i < n; i++) {
		if (members[i].kind == EXCHANGE_SELF)
			scatter(full, stride, members[i].first, scratch, members[i].len, rows);
		if (members[i].kind != EXCHANGE_PEER || !members[i].len)
			continue;
		part *received = take_part(part_key(group, members[i].index, self));
		if (received && received->len == (size_t)rows * members[i].len)
			scatter(full, stride, members[i].first, received->data, members[i].len, rows);
		else
			st = ERR_IO;
		part_release(received);
	}

	if (st == OK && wants) {
		buffer to = *out;
		st		  = s->be->buffer_write_f32(s->be, &to, (const float *)full,
											(int)(full_size / sizeof(float)));
	}
	xfree(scratch);
	return st;
}

static void close_connections(rpc_conn **connections) {
	for (int i = 0; i < EXCHANGE_MAX_MEMBERS; i++) {
		if (!connections[i])
			continue;
		rpc_conn_close(connections[i]);
		XFREE(connections[i]);
	}
}

void exchange_session_close(srv_session *s) {
	close_connections(s->peers);
	close_connections(s->links);
}
