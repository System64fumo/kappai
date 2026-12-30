#ifndef RPC_H
#define RPC_H

#include "backend/backend.h"

#include <pthread.h>

#define RPC_DEFAULT_PORT 50052
#define RPC_DEFAULT_BIND "0.0.0.0"
#define RPC_MAGIC 0x4b505250u
#define RPC_VERSION 11u
#define RPC_MAX_SPLIT_HEAD 32
#define RPC_MAX_ENDPOINTS 16
#define RPC_HOST_MAX 128
#define RPC_IDENT_MAX 192
#define RPC_MAX_FRAME ((size_t)1 << 30)
#define RPC_FLUSH_BYTES ((size_t)1 << 18)
#define RPC_UPLOAD_CHUNK ((size_t)1 << 24)
#define RPC_MAX_VALS 160
#define RPC_MAX_BUFS 2048
#define RPC_MAX_TABLES 32
#define RPC_TYPE_MAX 128
#define RPC_CONNECT_TIMEOUT_MS 3000
#define RPC_WR_INLINE 1024
#define RPC_KEEPALIVE_IDLE_S 10
#define RPC_KEEPALIVE_INTERVAL_S 5
#define RPC_KEEPALIVE_COUNT 3
#define RPC_MEM_CACHE_US 1000000
#define RPC_PLAN_CACHE 64
#define RPC_RECORD_SLOTS 16
#define RPC_RUN_HEADER (2 * sizeof(uint32_t))

#include "ops.h"

#define RPC_ALL_OPS(F, S) RPC_FIELD_OPS_DETAIL(F) RPC_SPECIAL_OPS(S)

#define RPC_ENUM_ENTRY(name) RPC_OP_##name,
#define RPC_FIELD_ENUM_ENTRY(name, params, vals, dispatch) RPC_OP_##name,

typedef enum {
	RPC_CTL_INFO = 1,
	RPC_CTL_HELLO,
	RPC_CTL_PARAMS,
	RPC_CTL_TABLE,
	RPC_CTL_UPLOAD_BEGIN,
	RPC_CTL_UPLOAD_DATA,
	RPC_CTL_EXCHANGE,
	RPC_CTL_PART,
	RPC_CTL_FFN_PUBLISH,
	RPC_CTL_FFN_RUN,
	RPC_CTL_FFN_PART,
	RPC_CTL_BATCH,
	RPC_ALL_OPS(RPC_FIELD_ENUM_ENTRY, RPC_ENUM_ENTRY) RPC_OP_END,
} rpc_op;

#define RPC_OP_COUNT ((int)RPC_OP_END)

typedef enum {
	RPC_VAL_BUF = 1,
	RPC_VAL_I32,
	RPC_VAL_U32,
	RPC_VAL_F32,
} rpc_val_kind;

typedef enum {
	RPC_F_I32,
	RPC_F_F32,
	RPC_F_CBUF,
	RPC_F_BUF,
	RPC_F_WEIGHT,
} rpc_field_kind;

typedef enum {
	RPC_DESC_GDN,
	RPC_DESC_HC_INIT,
	RPC_DESC_HC_FINAL,
	RPC_DESC_HC_PRE,
	RPC_DESC_HC_POST,
	RPC_DESC_KDA,
	RPC_DESC_MLA_ABSORBED,
	RPC_DESC_DENSE_ATTENTION,
	RPC_DESC_IM2COL,
	RPC_DESC_UPSAMPLE_SHORTCUT,
} rpc_desc_kind;

typedef struct {
	uint8_t *data;
	size_t	 len;
} rpc_record;

typedef struct {
	int				fd;
	pthread_mutex_t mtx;
	uint8_t		   *out;
	size_t			out_len;
	size_t			out_cap;
	bool			dead;
	rpc_record		records[RPC_RECORD_SLOTS];
	uint32_t		next_record;
} rpc_conn;

typedef struct {
	char host[RPC_HOST_MAX];
	int	 port;
} rpc_endpoint;

typedef struct {
	char device[BACKEND_DEVICE_NAME_MAX];
	char identity[RPC_IDENT_MAX];
} rpc_info;

typedef struct {
	int32_t	 status;
	uint8_t *data;
	size_t	 len;
} rpc_reply;

typedef struct {
	uint8_t *p;
	size_t	 len;
	size_t	 cap;
	bool	 bad;
	uint8_t	 inline_buf[RPC_WR_INLINE];
} rpc_wr;

typedef struct {
	const uint8_t *p;
	size_t		   len;
	size_t		   pos;
	bool		   bad;
} rpc_rd;

typedef struct {
	uint8_t kind;
	union {
		const buffer *b;
		int32_t		  i;
		uint32_t	  u;
		float		  f;
	} v;
} rpc_val;

typedef bool (*rpc_resolve_fn)(void *ctx, uint32_t id, uint64_t off, uint64_t size, buffer *out);

typedef struct {
	rpc_rd		   rd;
	rpc_resolve_fn resolve;
	void		  *ctx;
	buffer		   bufs[RPC_MAX_BUFS];
	rpc_val		   vals[RPC_MAX_VALS];
	int			   n_bufs;
	int			   n_vals;
} rpc_msg;

typedef struct {
	size_t		   offset;
	rpc_field_kind kind;
} rpc_field;

typedef struct {
	const rpc_field *fields;
	int				 n_fields;
} rpc_layout;

void rpc_wr_init(rpc_wr *w);
void rpc_wr_free(rpc_wr *w);
void rpc_wr_u8(rpc_wr *w, uint8_t v);
void rpc_wr_u16(rpc_wr *w, uint16_t v);
void rpc_wr_u32(rpc_wr *w, uint32_t v);
void rpc_wr_i32(rpc_wr *w, int32_t v);
void rpc_wr_u64(rpc_wr *w, uint64_t v);
void rpc_wr_f32(rpc_wr *w, float v);
void rpc_wr_bytes(rpc_wr *w, const void *data, size_t n);
void rpc_wr_str(rpc_wr *w, const char *s);
void rpc_wr_buf(rpc_wr *w, const backend *owner, const buffer *b);
void rpc_wr_val(rpc_wr *w, const backend *owner, rpc_val v);
void rpc_wr_desc(rpc_wr *w, const backend *owner, const void *desc, rpc_desc_kind kind);

void		rpc_rd_init(rpc_rd *r, const void *p, size_t len);
uint8_t		rpc_rd_u8(rpc_rd *r);
uint16_t	rpc_rd_u16(rpc_rd *r);
uint32_t	rpc_rd_u32(rpc_rd *r);
int32_t		rpc_rd_i32(rpc_rd *r);
uint64_t	rpc_rd_u64(rpc_rd *r);
float		rpc_rd_f32(rpc_rd *r);
const void *rpc_rd_bytes(rpc_rd *r, size_t n);
void		rpc_rd_str(rpc_rd *r, char *out, size_t cap);

void rpc_msg_init(rpc_msg *m, rpc_resolve_fn resolve, void *ctx, const void *p, size_t len);
const buffer *rpc_msg_buf(rpc_msg *m);
bool		  rpc_msg_vals(rpc_msg *m);
bool		  rpc_msg_desc(rpc_msg *m, void *desc, rpc_desc_kind kind);
void		  rpc_wr_expert(rpc_wr *w, const backend *owner, const moe_resident_expert *e);
bool		  rpc_msg_expert(rpc_msg *m, moe_resident_expert *e);

rpc_val rpc_val_buf(const buffer *b);
rpc_val rpc_val_i32(int32_t v);
rpc_val rpc_val_u32(uint32_t v);
rpc_val rpc_val_f32(float v);

#define RPC_V(x)                                                                                   \
	_Generic((x),                                                                                  \
		const buffer *: rpc_val_buf,                                                               \
		buffer *: rpc_val_buf,                                                                     \
		int: rpc_val_i32,                                                                          \
		unsigned int: rpc_val_u32,                                                                 \
		float: rpc_val_f32)(x)

status_code rpc_connect(rpc_conn *c, const rpc_endpoint *ep, int timeout_ms);
void		rpc_conn_close(rpc_conn *c);
status_code rpc_send(rpc_conn *c, uint32_t op, const void *payload, size_t len);
status_code rpc_flush(rpc_conn *c);
status_code rpc_call(rpc_conn *c, uint32_t op, const void *payload, size_t len, rpc_reply *out);
status_code rpc_call_begin(rpc_conn *c, uint32_t op, const void *payload, size_t len);
status_code rpc_send_split(rpc_conn *c, uint32_t op, const void *head, size_t head_len,
						   const void *body, size_t body_len);
status_code rpc_call_end(rpc_conn *c, rpc_reply *out);
void		rpc_reply_free(rpc_reply *r);

const rpc_record *rpc_record_apply(rpc_record *records, const void *delta, size_t len);
void			  rpc_records_free(rpc_record *records);

int			rpc_listen(const char *host, int port, char *err, size_t errlen);
status_code rpc_read_frame(int fd, uint32_t *op, uint8_t **payload, size_t *len);
status_code rpc_write_reply(int fd, int32_t status, const void *payload, size_t len);

int			rpc_endpoint_parse(const char *text, rpc_endpoint *out, char *err, size_t errlen);
void		rpc_endpoint_format(const rpc_endpoint *ep, char *out, size_t cap);
int			rpc_endpoints_load(rpc_endpoint *out, int max);
int			rpc_endpoints_save(const rpc_endpoint *eps, int n, char *err, size_t errlen);
status_code rpc_probe(const rpc_endpoint *ep, rpc_info *out);

size_t rpc_tensor_bytes(uint32_t type, int n_dims, const uint64_t *dims);

#endif
