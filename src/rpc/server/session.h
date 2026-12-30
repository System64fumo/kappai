#ifndef RPC_SESSION_H
#define RPC_SESSION_H

#include "rpc/rpc.h"

typedef struct {
	buffer buf;
	void  *owned;
	bool   used;
} srv_buf;

typedef struct {
	float *data;
	size_t cap_floats;
} srv_table;

typedef struct {
	int			fd;
	char		device[BACKEND_DEVICE_NAME_MAX];
	backend	   *be;
	bool		emulate_moe;
	srv_buf	   *bufs;
	uint32_t	n_bufs;
	srv_table	tables[RPC_MAX_TABLES * 4];
	uint8_t	   *upload;
	size_t		upload_len;
	size_t		upload_total;
	status_code sticky;
	float_buf	ws;
	float_buf	moe_scratch;
	rpc_msg	   *msg;
	rpc_record	records[RPC_RECORD_SLOTS];
	rpc_conn   *peers[EXCHANGE_MAX_MEMBERS];
	rpc_conn   *links[EXCHANGE_MAX_MEMBERS];
	const void *reply_view;
	size_t		reply_view_len;
} srv_session;

typedef struct part {
	struct part *next;
	uint64_t	 key;
	size_t		 len, capacity;
	uint8_t		 data[];
} part;

uint64_t	part_key(uint64_t group, uint32_t from, uint32_t to);
part	   *take_part(uint64_t key);
void		part_release(part *p);
status_code send_part(rpc_conn *peer, uint64_t key, const void *data, size_t len);
void		scatter(uint8_t *full, size_t stride, size_t first, const uint8_t *from, size_t bytes,
					int rows);
rpc_conn   *peer_connection(rpc_conn **slot, const rpc_endpoint *endpoint);

status_code direct_publish(srv_session *s, rpc_msg *msg);
status_code direct_run(srv_session *s, rpc_msg *msg);
status_code direct_part(srv_session *s, rpc_rd *rd);
void		direct_session_close(srv_session *s);
void		direct_lock(void);
void		direct_unlock(void);

status_code exchange_run(srv_session *s, rpc_msg *msg);
status_code exchange_deliver(rpc_rd *rd);
void		exchange_session_close(srv_session *s);

void session_run(int fd, const char *device);

status_code resident_expert_ffn(srv_session *s, const buffer *x, buffer *out,
								const moe_resident_expert *e, int dim, int inter);
status_code resident_experts_batch(srv_session *s, const buffer *xb, buffer *out, int n_rows,
								   int dim, int inter, int use_gelu, int n_experts,
								   const moe_resident_expert *experts, const int *counts,
								   const int *rows_packed, const float *weights_packed);

#endif
