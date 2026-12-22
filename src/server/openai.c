#include "openai.h"

#include "common.h"
#include "decision.h"
#include "diffusion/diffusion.h"
#include "engine.h"
#include "json-c/json.h"
#include "json.h"
#include "log.h"
#include "memory.h"
#include "microhttpd.h"
#include "monitor/monitor.h"
#include "sampler.h"
#include "task.h"
#include "toolcall.h"
#include "tts/tts.h"

#include <errno.h>
#include <limits.h>
#include <netdb.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_BODY_BYTES (32 * 1024 * 1024)
#define SSE_POLL_SEC 1
#define TASK_STACK_BYTES ((size_t)16 << 20)
#define SPEECH_INPUT_MAX 8192
#define WAV_HEADER_BYTES 44
#define IMAGE_COUNT_MAX 4
#define IMAGE_DIM_MAX 2048

typedef struct {
	bool	 stream;
	bool	 include_usage;
	bool	 return_progress;
	float	 temperature;
	float	 top_p;
	float	 min_p;
	int		 top_k;
	int		 max_tokens;
	bool	 has_seed;
	uint64_t seed;

	size_t		 n_stop;
	const char **stop_needles;
	size_t		*stop_lens;
	size_t		 stop_max;

	int			enable_thinking;
	const char *reasoning_effort;

	chat_message *messages;
	size_t		  n_messages;

	json_object *tools;
	char		*tool_choice;
	char		*forced_function;

	char *prompt;
} oa_req_params;

typedef struct {
	char  *data;
	size_t len;
} sse_frame;

typedef struct {
	openai_state	  *st;
	_Atomic(context *) sctx;
	oa_req_params	  *params;

	bool		streaming;
	bool		chat_api;
	bool		same_session;
	uint64_t	session_key_at_start;
	atomic_bool generation_done;

	pthread_mutex_t q_mtx;
	pthread_cond_t	q_cv;
	sse_frame	   *queue;
	size_t			q_len;
	size_t			q_cap;
	size_t			q_head;
	size_t			q_off;
	bool			producer_done;
	atomic_bool		client_gone;

	str_builder content;
	str_builder reasoning;

	char  *stop_window;
	size_t stop_window_cap;

	think_filter think;

	bool stopped_by_stop;
	bool sent_any_chunk;
	bool tool_fill_logged;

	toolcall_scanner *tsc;

	int			   generated;
	int			   prompt_tokens;
	int			   prompt_cached;
	uint64_t	   prefill_us;
	unsigned char  u8_pend[2][4];
	int			   u8_len[2];
	unsigned char *u8_scratch[2];
	size_t		   u8_cap[2];
	uint64_t	   t_gen_start_us;
	uint64_t	   t_first_us;
	uint64_t	   t_end_us;
	char		   id[64];
} oa_gen;

typedef struct req_ctx req_ctx;
typedef struct oa_slot oa_slot;
typedef struct oa_job  oa_job;

struct req_ctx {
	openai_state *st;
	atomic_int	  refs;

	str_builder body;
	bool		too_large;

	oa_req_params params;
	json_object	 *body_json;
	oa_gen		  gen;

	decision_request decision;
	json_object		*answers;
	int				 answer_tokens;
	int32_t			*prompt_ids;
	size_t			 n_prompt_ids;
};

struct oa_job {
	oa_job	   *next;
	req_ctx	   *rc;
	bool		chat_api;
	bool		decision;
	uint64_t   *chain;
	size_t		chain_len;
	uint64_t	session_key;
	uint64_t	t_start_us;
	uint64_t	monitor_request;
	const char *mode;
	const char *endpoint;
};

struct oa_slot {
	context	 sess;
	bool	 owns;
	bool	 used;
	bool	 busy;
	uint64_t full_hash;
	size_t	 n_msgs;
	uint64_t last_ns;
};

typedef struct {
	openai_state *st;
	oa_job		 *job;
	oa_slot		 *slot;
	server_task	 *runner;

	bool		decode_pending;
	int32_t		decode_token;
	int			decode_pos;
	float	   *decode_logits;
	status_code decode_status;
} oa_task;

typedef struct {
	compute_scratch scratch;
	oa_task		  **tasks;
	int32_t		   *tokens;
	int			   *positions;
	kvcache		  **caches;
	float		   *logits;
	size_t			logits_cap;
	int				n;
} oa_decode_batch;

struct openai_state {
	context *ctx;

	decision_model *decision;

	tts_model		*tts;
	diffusion_model *diffusion;
	diffusion_params image_defaults;
	pthread_mutex_t	 media_mtx;
	atomic_int		 media_jobs;

	char *model_id;
	char *api_key;

	bool		default_thinking;
	const char *default_effort;

	long		  created_at;
	atomic_ullong req_counter;
	atomic_ullong monitor_req_counter;
	atomic_ullong monitor_session_counter;

	int		 slots_cap;
	int		 n_slots;
	oa_slot *slots;

	pthread_mutex_t sch_mtx;
	pthread_cond_t	sch_cv;

	oa_job *q_head;
	oa_job *q_tail;

	pthread_t worker;

	oa_task		  **tasks;
	int				n_tasks;
	oa_decode_batch decode;

	struct MHD_Daemon *daemon;
	struct sockaddr	  *bind_addr;
	atomic_bool		   shutting_down;
};

static sigset_t g_signal_mask;

typedef enum MHD_Result (*route_fn)(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									const char *url, const char *method);

typedef struct {
	const char *method;
	const char *path;
	route_fn	fn;
} route;

static char *derive_model_id(const char *model_path) {
	const char *base = path_basename(model_path);
	size_t		len	 = strlen(base);
	if (str_has_suffix_ci(base, ".gguf"))
		len -= 5;
	char *id = xmalloc(len + 1);
	memcpy(id, base, len);
	id[len] = '\0';
	return id;
}

static void add_cors(struct MHD_Response *resp) {
	MHD_add_response_header(resp, "Access-Control-Allow-Origin", "*");
}

static struct MHD_Response *json_response(json_object *body) {
	const char			*s = json_object_to_json_string_ext(body, JSON_C_TO_STRING_PLAIN);
	struct MHD_Response *resp =
		MHD_create_response_from_buffer(strlen(s), (void *)s, MHD_RESPMEM_MUST_COPY);
	if (resp) {
		MHD_add_response_header(resp, MHD_HTTP_HEADER_CONTENT_TYPE, "application/json");
		add_cors(resp);
	}
	return resp;
}

static enum MHD_Result respond_json(struct MHD_Connection *conn, unsigned int status,
									json_object *body) {
	struct MHD_Response *resp = json_response(body);
	json_object_put(body);
	enum MHD_Result r = MHD_queue_response(conn, status, resp);
	MHD_destroy_response(resp);
	return r;
}

static json_object *error_body(const char *message, const char *type) {
	json_object *root = json_object_new_object();
	json_object *err  = json_object_new_object();
	json_set_str(err, "message", message);
	json_set_str(err, "type", type);
	json_object_object_add(err, "param", NULL);
	json_object_object_add(err, "code", NULL);
	json_object_object_add(root, "error", err);
	return root;
}

static bool check_auth(openai_state *st, struct MHD_Connection *conn) {
	if (!st->api_key)
		return true;
	const char *auth = MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Authorization");
	return auth && !strncmp(auth, "Bearer ", 7) && !strcmp(auth + 7, st->api_key);
}

static bool shutting_down(openai_state *st) {
	return atomic_load_explicit(&st->shutting_down, memory_order_relaxed);
}

static inline bool gen_dead(const oa_gen *g) {
	return atomic_load_explicit(&g->client_gone, memory_order_acquire) || shutting_down(g->st);
}

static char *extract_message_content(json_object *msg) {
	json_object *c = json_get(msg, "content");
	if (!c || json_object_is_type(c, json_type_null))
		return xstrdup("");
	if (json_object_is_type(c, json_type_string))
		return xstrdup(json_object_get_string(c));
	if (json_object_is_type(c, json_type_array)) {
		str_builder sb;
		sb_init(&sb);
		json_arr_iter it = json_arr_begin(c);
		json_object	 *part;
		while (json_arr_next(&it, &part)) {
			if (!json_object_is_type(part, json_type_object))
				continue;
			const char *ts = json_get_str(part, "type", "");
			if (*ts && strcmp(ts, "text") != 0)
				continue;
			sb_puts(&sb, json_get_str(part, "text", NULL));
		}
		return sb_finish(&sb);
	}
	return xstrdup("");
}

static const char *parse_stop(json_object *root, oa_req_params *p) {
	json_object *stop = json_get(root, "stop");
	if (!stop)
		return NULL;
	if (json_object_is_type(stop, json_type_string)) {
		size_t l = (size_t)json_object_get_string_len(stop);
		if (l == 0)
			return NULL;
		p->stop_needles	   = xmalloc(sizeof(*p->stop_needles));
		p->stop_lens	   = xmalloc(sizeof(*p->stop_lens));
		p->stop_needles[0] = json_object_get_string(stop);
		p->stop_lens[0]	   = l;
		p->stop_max		   = l;
		p->n_stop		   = 1;
		return NULL;
	}
	if (json_object_is_type(stop, json_type_array)) {
		json_arr_iter it = json_arr_begin(stop);
		json_object	 *item;
		size_t		  cap = 0;
		size_t		  n	  = 0;
		while (json_arr_next(&it, &item)) {
			if (!json_object_is_type(item, json_type_string))
				continue;
			size_t l = (size_t)json_object_get_string_len(item);
			if (l == 0)
				continue;
			if (n >= cap) {
				cap				= cap ? cap * 2 : 4;
				p->stop_needles = xrealloc(p->stop_needles, cap * sizeof(*p->stop_needles));
				p->stop_lens	= xrealloc(p->stop_lens, cap * sizeof(*p->stop_lens));
			}
			p->stop_needles[n] = json_object_get_string(item);
			p->stop_lens[n]	   = l;
			if (l > p->stop_max)
				p->stop_max = l;
			n++;
		}
		p->n_stop = n;
		return NULL;
	}
	return "'stop' must be a string or an array of strings";
}

static const char *parse_reasoning_effort(json_object *root) {
	json_object *kw		= json_get_obj(root, "chat_template_kwargs");
	const char	*effort = kw ? json_get_str(kw, "reasoning_effort", NULL) : NULL;
	return effort ? effort : json_get_str(root, "reasoning_effort", NULL);
}

static int parse_enable_thinking(json_object *root, const char *effort) {
	json_object *kw = json_get_obj(root, "chat_template_kwargs");
	if (kw) {
		int v = json_get_bool(kw, "enable_thinking", -1);
		if (v >= 0)
			return v;
	}
	int v = json_get_bool(root, "enable_thinking", -1);
	if (v >= 0)
		return v;
	if (effort)
		return strcmp(effort, "none") != 0 && strcmp(effort, "off") != 0;
	json_object *thinking = json_get_obj(root, "thinking");
	if (thinking) {
		const char *type = json_get_str(thinking, "type", NULL);
		if (type)
			return strcmp(type, "disabled") != 0;
	}
	return -1;
}

static void parse_sampling_params(json_object *root, oa_req_params *p) {
	p->reasoning_effort = parse_reasoning_effort(root);
	p->enable_thinking	= parse_enable_thinking(root, p->reasoning_effort);
	p->stream			= json_get_bool(root, "stream", false);
	p->include_usage	= false;
	p->return_progress	= json_get_bool(root, "return_progress", false);
	json_object *so		= json_get_obj(root, "stream_options");
	if (so)
		p->include_usage = json_get_bool(so, "include_usage", false);

	double d	   = json_get_num(root, "temperature", CONFIG_DEFAULT_TEMPERATURE);
	p->temperature = clampf((float)d, 0.0f, 2.0f);
	d			   = json_get_num(root, "top_p", CONFIG_DEFAULT_TOP_P);
	p->top_p	   = d <= 0 ? 1e-3f : clampf((float)d, 0.0f, 1.0f);
	d			   = json_get_num(root, "min_p", CONFIG_DEFAULT_MIN_P);
	p->min_p	   = clampf((float)d, 0.0f, 1.0f);

	int64_t k = json_get_int(root, "top_k", CONFIG_DEFAULT_TOP_K);
	p->top_k  = clampi(k, 0, INT_MAX);

	int64_t mt = -1;
	mt		   = json_get_int(root, "max_completion_tokens", mt);
	if (mt < 0)
		mt = json_get_int(root, "max_tokens", -1);
	p->max_tokens = clampi(mt, INT_MIN, 100000000);

	p->has_seed = false;
	int64_t s	= json_get_int(root, "seed", -1);
	if (s >= 0) {
		p->has_seed = true;
		p->seed		= (uint64_t)s;
	}

	parse_stop(root, p);
}

static uint64_t oa_message_hash(uint64_t h, const chat_message *m) {
	if (m->hash_src)
		return fnv1a_update_str(h, m->hash_src);
	h = fnv1a_update_str(h, m->role);
	h = fnv1a_update_str(h, "\x1f");
	h = fnv1a_update_str(h, m->content);
	h = fnv1a_update_str(h, m->reasoning_content ? m->reasoning_content : "");
	if (m->tool_calls)
		h = fnv1a_update_str(h, json_object_to_json_string(m->tool_calls));
	h = fnv1a_update_str(h, "\x1f");
	h = fnv1a_update_str(h, m->tool_call_id ? m->tool_call_id : "");
	h = fnv1a_update_str(h, "\x1f");
	h = fnv1a_update_str(h, m->name ? m->name : "");
	h = fnv1a_update_str(h, "\x1e");
	return h;
}

static uint64_t *session_prefix_hash_chain(const oa_req_params *p, size_t *out_len) {
	size_t	  len	= p->n_messages;
	uint64_t *chain = xnew(uint64_t, (len + 1));
	uint64_t  h		= FNV1A_OFFSET_BASIS;
	if (p->tools)
		h = fnv1a_update_str(h, json_object_to_json_string(p->tools));
	h		 = fnv1a_update_str(h, "\x1f");
	h		 = fnv1a_update_str(h, p->tool_choice ? p->tool_choice : "");
	h		 = fnv1a_update_str(h, p->forced_function ? p->forced_function : "");
	h		 = fnv1a_update_str(h, "\x1f");
	h		 = fnv1a_update_str(h, p->reasoning_effort ? p->reasoning_effort : "");
	h		 = fnv1a_update_str(h, p->enable_thinking == 0 ? "off" : "");
	h		 = fnv1a_update_str(h, "\x1e");
	chain[0] = h;
	for (size_t i = 0; i < len; i++)
		chain[i + 1] = oa_message_hash(chain[i], &p->messages[i]);
	*out_len = len;
	return chain;
}

static const char *parse_tools_array(json_object *root, oa_req_params *p) {
	json_object *tools = json_get(root, "tools");
	if (!tools || json_object_is_type(tools, json_type_null))
		return NULL;
	if (!json_object_is_type(tools, json_type_array))
		return "'tools' must be an array";
	json_arr_iter it = json_arr_begin(tools);
	json_object	 *t;
	while (json_arr_next(&it, &t)) {
		json_object *fn = json_get_obj(t, "function");
		const char	*nm = fn ? json_get_str(fn, "name", "") : "";
		if (!json_object_is_type(t, json_type_object) || !fn || !*nm)
			return "'tools[]' must be {type:'function', function:{name:'<non-empty>', ...}}";
	}
	p->tools = tools;
	return NULL;
}

static const char *parse_tool_choice(json_object *root, oa_req_params *p) {
	p->tool_choice	= xstrdup("auto");
	json_object *tc = json_get(root, "tool_choice");
	if (!tc || json_object_is_type(tc, json_type_null))
		return NULL;

	if (json_object_is_type(tc, json_type_string)) {
		const char *s = json_object_get_string(tc);
		if (strcmp(s, "none") && strcmp(s, "auto") && strcmp(s, "required"))
			return "'tool_choice' must be 'none', 'auto', 'required', or an object";
		xfree(p->tool_choice);
		p->tool_choice = xstrdup(s);
		return NULL;
	}

	if (json_object_is_type(tc, json_type_object)) {
		const char	*t2 = json_get_str(tc, "type", "");
		json_object *f2 = json_get_obj(tc, "function");
		const char	*n2 = f2 ? json_get_str(f2, "name", NULL) : NULL;
		if (strcmp(t2, "function") || !f2 || !n2)
			return "'tool_choice' object must be {type:'function', function:{name:...}}";
		xfree(p->tool_choice);
		p->tool_choice	   = xstrdup("required");
		p->forced_function = xstrdup(n2);
		return NULL;
	}

	return "'tool_choice' must be a string or an object";
}

static const char *parse_tools(json_object *root, oa_req_params *p) {
	const char *err = parse_tools_array(root, p);
	if (err)
		return err;
	if (!p->tools)
		return NULL;
	return parse_tool_choice(root, p);
}

static const char *parse_chat_request(json_object *root, oa_req_params *p) {
	parse_sampling_params(root, p);

	const char *terr = parse_tools(root, p);
	if (terr)
		return terr;

	json_object *msgs = json_get_arr(root, "messages");
	if (!msgs)
		return "'messages' must be a non-empty array";
	size_t n = json_object_array_length(msgs);
	if (n == 0)
		return "'messages' must be a non-empty array";

	p->messages = xcalloc(n, sizeof(*p->messages));
	for (size_t i = 0; i < n; i++) {
		json_object *m = json_object_array_get_idx(msgs, i);
		if (!json_object_is_type(m, json_type_object))
			return "every element of 'messages' must be an object";
		p->messages[i].role	   = xstrdup(json_get_str(m, "role", "user"));
		p->messages[i].content = extract_message_content(m);

		const char *rc = json_get_str(m, "reasoning_content", NULL);
		if (rc)
			p->messages[i].reasoning_content = xstrdup(rc);

		json_object *tcs = json_get_arr(m, "tool_calls");
		if (tcs)
			p->messages[i].tool_calls = tcs;

		const char *tcid			= json_get_str(m, "tool_call_id", NULL);
		const char *nm				= json_get_str(m, "name", NULL);
		p->messages[i].tool_call_id = tcid ? xstrdup(tcid) : NULL;
		p->messages[i].name			= nm ? xstrdup(nm) : NULL;
	}
	p->n_messages = n;
	return NULL;
}

static const char *parse_completion_request(json_object *root, oa_req_params *p) {
	parse_sampling_params(root, p);

	json_object *prompt = json_get(root, "prompt");
	if (!prompt)
		return "'prompt' is required";
	if (json_object_is_type(prompt, json_type_string)) {
		p->prompt = xstrdup(json_object_get_string(prompt));
		return NULL;
	}
	if (json_object_is_type(prompt, json_type_array)) {
		size_t n = json_object_array_length(prompt);
		for (size_t i = 0; i < n; i++)
			if (!json_object_is_type(json_object_array_get_idx(prompt, i), json_type_string))
				return "'prompt' array elements must be strings";
		str_builder sb;
		sb_init(&sb);
		for (size_t i = 0; i < n; i++) {
			if (i)
				sb_putc(&sb, '\n');
			sb_puts(&sb, json_object_get_string(json_object_array_get_idx(prompt, i)));
		}
		p->prompt = sb_finish(&sb);
		return NULL;
	}
	return "'prompt' must be a string";
}

static void free_req_params(oa_req_params *p) {
	for (size_t i = 0; i < p->n_messages; i++) {
		xfree(p->messages[i].role);
		xfree(p->messages[i].content);
		xfree(p->messages[i].reasoning_content);
		xfree(p->messages[i].tool_call_id);
		xfree(p->messages[i].name);
	}
	xfree(p->messages);
	xfree(p->prompt);
	xfree(p->tool_choice);
	xfree(p->forced_function);
	xfree(p->stop_needles);
	xfree(p->stop_lens);
	memset(p, 0, sizeof(*p));
}

static void rc_ref(req_ctx *rc) {
	atomic_fetch_add_explicit(&rc->refs, 1, memory_order_relaxed);
}

static void rc_unref(req_ctx *rc) {
	if (!rc || atomic_fetch_sub_explicit(&rc->refs, 1, memory_order_acq_rel) != 1)
		return;
	sb_free(&rc->body);
	json_object_put(rc->body_json);
	for (size_t i = 0; i < rc->gen.q_len; i++)
		xfree(rc->gen.queue[rc->gen.q_head + i].data);
	xfree(rc->gen.queue);
	xfree(rc->gen.u8_scratch[0]);
	xfree(rc->gen.u8_scratch[1]);
	xfree(rc->gen.content.p);
	xfree(rc->gen.reasoning.p);
	xfree(rc->gen.stop_window);
	toolcall_scanner_free(rc->gen.tsc);
	pthread_mutex_destroy(&rc->gen.q_mtx);
	pthread_cond_destroy(&rc->gen.q_cv);
	free_req_params(&rc->params);
	decision_request_free(&rc->decision);
	json_object_put(rc->answers);
	xfree(rc->prompt_ids);
	xfree(rc);
}

static req_ctx *rc_new(openai_state *st) {
	req_ctx *rc = xcalloc(1, sizeof(*rc));
	rc->st		= st;
	atomic_store_explicit(&rc->refs, 1, memory_order_relaxed);
	pthread_mutex_init(&rc->gen.q_mtx, NULL);
	pthread_cond_init(&rc->gen.q_cv, NULL);
	rc->gen.st	   = st;
	rc->gen.params = &rc->params;
	return rc;
}

static void gen_queue_push(oa_gen *g, const char *payload, size_t len) {
	pthread_mutex_lock(&g->q_mtx);
	if (!gen_dead(g)) {
		if (g->q_len == 0)
			g->q_head = 0;
		arr_ensure((void **)&(g->queue), g->q_head + g->q_len + 1, &g->q_cap, sizeof(*(g->queue)));
		char *frame = xmalloc(6 + len + 2);
		memcpy(frame, "data: ", 6);
		memcpy(frame + 6, payload, len);
		frame[6 + len]						= '\n';
		frame[6 + len + 1]					= '\n';
		g->queue[g->q_head + g->q_len].data = frame;
		g->queue[g->q_head + g->q_len].len	= len + 8;
		g->q_len++;
	}
	pthread_cond_broadcast(&g->q_cv);
	pthread_mutex_unlock(&g->q_mtx);
}

static void gen_queue_done(oa_gen *g) {
	pthread_mutex_lock(&g->q_mtx);
	g->producer_done = true;
	pthread_cond_broadcast(&g->q_cv);
	pthread_mutex_unlock(&g->q_mtx);
}

static void gen_mark_client_gone(oa_gen *g) {
	pthread_mutex_lock(&g->q_mtx);
	bool was_in_flight = !g->generation_done;
	atomic_store_explicit(&g->client_gone, true, memory_order_release);
	pthread_cond_broadcast(&g->q_cv);
	pthread_mutex_unlock(&g->q_mtx);
	if (was_in_flight && g->sctx)
		g->sctx->interrupt = 1;
}

static void make_id(oa_gen *g) {
	uint64_t seq = atomic_fetch_add_explicit(&g->st->req_counter, 1, memory_order_relaxed);
	snprintf(g->id, sizeof(g->id), "%s-%llx-%llu", g->chat_api ? "chatcmpl" : "cmpl",
			 (unsigned long long)time(NULL), (unsigned long long)seq);
}

static const char *compute_finish_reason(const oa_gen *g) {
	if (g->stopped_by_stop)
		return "stop";
	if (g->tsc && toolcall_scanner_n_calls(g->tsc) > 0)
		return "tool_calls";
	if (g->params->max_tokens > 0 && g->generated >= g->params->max_tokens)
		return "length";
	return "stop";
}

static json_object *chunk_head(oa_gen *g, const char *object) {
	json_object *chunk = json_object_new_object();
	json_set_str(chunk, "id", g->id);
	json_set_str(chunk, "object", object);
	json_object_object_add(chunk, "created", json_object_new_int64((int64_t)time(NULL)));
	json_set_str(chunk, "model", g->st->model_id);
	return chunk;
}

static void append_timings(json_object *root, const oa_gen *g) {
	if (!g->prefill_us && !g->t_first_us)
		return;
	bool		 decoded	  = g->t_first_us && g->t_end_us >= g->t_first_us;
	int			 processed	  = MAX(g->prompt_tokens - g->prompt_cached, 0);
	double		 prompt_ms	  = (double)g->prefill_us / 1e3;
	double		 predicted_ms = decoded ? (double)(g->t_end_us - g->t_first_us) / 1e3 : 0;
	json_object *t			  = json_object_new_object();
	json_object_object_add(t, "prompt_n", json_object_new_int(processed));
	json_object_object_add(t, "cache_n", json_object_new_int(g->prompt_cached));
	json_object_object_add(t, "prompt_ms", json_object_new_double(prompt_ms));
	json_object_object_add(t, "prompt_per_second",
						   json_object_new_double(prompt_ms > 0 ? processed * 1e3 / prompt_ms : 0));
	json_object_object_add(t, "predicted_n", json_object_new_int(g->generated));
	json_object_object_add(t, "predicted_ms", json_object_new_double(predicted_ms));
	json_object_object_add(t, "predicted_per_second",
						   json_object_new_double(g->generated > 1 && predicted_ms > 0
													  ? (g->generated - 1) * 1e3 / predicted_ms
													  : 0));
	json_object_object_add(root, "timings", t);
}

static void append_usage(json_object *root, const oa_gen *g) {
	json_object *usage	 = json_object_new_object();
	json_object *details = json_object_new_object();
	json_set_int(usage, "prompt_tokens", g->prompt_tokens);
	json_set_int(usage, "completion_tokens", g->generated);
	json_set_int(usage, "total_tokens", g->prompt_tokens + g->generated);
	json_set_int(details, "cached_tokens", g->prompt_cached);
	json_object_object_add(usage, "prompt_tokens_details", details);
	json_object_object_add(root, "usage", usage);
}

static json_object *stream_choice(const char *payload_key, json_object *payload,
								  const char *finish_reason) {
	json_object *choice = json_object_new_object();
	json_set_int(choice, "index", 0);
	json_object_object_add(choice, payload_key, payload ? payload : json_object_new_object());
	json_object_object_add(choice, "logprobs", NULL);
	json_object_object_add(choice, "finish_reason",
						   finish_reason ? json_object_new_string(finish_reason) : NULL);
	return choice;
}

static json_object *chat_choice_delta(json_object *delta, const char *finish_reason) {
	return stream_choice("delta", delta, finish_reason);
}

static json_object *text_choice_delta(const char *piece, size_t n, const char *finish_reason) {
	return stream_choice("text", json_object_new_string_len(piece ? piece : "", (int)n),
						 finish_reason);
}

static json_object *build_completion_body(req_ctx *rc, bool chat_api) {
	oa_gen		 *g	   = &rc->gen;
	openai_state *st   = rc->st;
	json_object	 *root = json_object_new_object();
	json_set_str(root, "id", g->id);
	json_set_str(root, "object", chat_api ? "chat.completion" : "text_completion");
	json_object_object_add(root, "created", json_object_new_int64((int64_t)time(NULL)));
	json_set_str(root, "model", st->model_id);

	json_object *choices = json_object_new_array();
	json_object *choice	 = json_object_new_object();
	json_set_int(choice, "index", 0);
	if (chat_api) {
		json_object *msg = json_object_new_object();
		json_set_str(msg, "role", "assistant");
		json_set_str(msg, "content", g->content.p ? g->content.p : "");
		if (g->reasoning.len > 0)
			json_set_str(msg, "reasoning_content", g->reasoning.p);
		json_object *calls = g->tsc ? toolcall_scanner_calls(g->tsc) : NULL;
		if (calls && json_object_array_length(calls) > 0)
			json_object_object_add(msg, "tool_calls", json_object_get(calls));
		json_object_object_add(choice, "message", msg);
	} else {
		json_set_str(choice, "text", g->content.p ? g->content.p : "");
	}
	json_object_object_add(choice, "logprobs", NULL);
	json_set_str(choice, "finish_reason", compute_finish_reason(g));
	json_object_array_add(choices, choice);
	json_object_object_add(root, "choices", choices);
	append_usage(root, g);
	append_timings(root, g);
	return root;
}

static json_object *health_body(void) {
	json_object *root = json_object_new_object();
	json_set_str(root, "status", "ok");
	return root;
}

static json_object *root_body(openai_state *st) {
	json_object *root = json_object_new_object();
	json_set_str(root, "status", "ok");
	json_set_str(root, "model", st->model_id);
	json_object *eps = json_object_new_array();
	json_object_array_add(eps, json_object_new_string("GET /health"));
	json_object_array_add(eps, json_object_new_string("GET /v1/models"));
	json_object_array_add(eps, json_object_new_string("POST /v1/chat/completions"));
	json_object_array_add(eps, json_object_new_string("POST /v1/completions"));
	if (st->tts)
		json_object_array_add(eps, json_object_new_string("POST /v1/audio/speech"));
	if (st->diffusion)
		json_object_array_add(eps, json_object_new_string("POST /v1/images/generations"));
	if (st->decision)
		json_object_array_add(eps, json_object_new_string("POST /v1/systemone"));
	json_object_object_add(root, "endpoints", eps);
	return root;
}

static json_object *models_body(openai_state *st) {
	json_object *root = json_object_new_object();
	json_set_str(root, "object", "list");
	json_object *list = json_object_new_array();
	json_object *m	  = json_object_new_object();
	json_set_str(m, "id", st->model_id);
	json_set_str(m, "object", "model");
	json_object_object_add(m, "created", json_object_new_int64((int64_t)st->created_at));
	json_set_str(m, "owned_by", "kappai");
	json_object *arch = json_object_new_object();
	json_object *in	  = json_object_new_array();
	json_object *out  = json_object_new_array();
	json_object_array_add(in, json_object_new_string("text"));
	json_object_array_add(out, json_object_new_string(st->decision	  ? "decisions"
													  : st->tts		  ? "audio"
													  : st->diffusion ? "image"
																	  : "text"));
	json_object_object_add(arch, "input_modalities", in);
	json_object_object_add(arch, "output_modalities", out);
	json_object_object_add(m, "architecture", arch);
	json_object_array_add(list, m);
	json_object_object_add(root, "data", list);
	return root;
}

static void sse_push_chunk(oa_gen *g, json_object *chunk) {
	const char *s = json_object_to_json_string_ext(chunk, JSON_C_TO_STRING_PLAIN);
	gen_queue_push(g, s, strlen(s));
	json_object_put(chunk);
}

static void sse_prompt_progress(void *ud, const prefill_report *report) {
	oa_gen *g = (oa_gen *)ud;
	if (gen_dead(g))
		return;
	json_object *chunk = chunk_head(g, g->chat_api ? "chat.completion.chunk" : "text_completion");
	json_object *pp	   = json_object_new_object();
	json_set_int(pp, "total", report->total);
	json_set_int(pp, "cache", report->cache);
	json_set_int(pp, "processed", report->processed);
	json_object_object_add(pp, "time_ms",
						   json_object_new_double((double)(time_us() - g->t_gen_start_us) / 1e3));
	json_object_object_add(chunk, "choices", json_object_new_array());
	json_object_object_add(chunk, "prompt_progress", pp);
	sse_push_chunk(g, chunk);
}

static void sse_chat_delta(oa_gen *g, json_object *delta, const char *finish_reason) {
	json_object *chunk	 = chunk_head(g, "chat.completion.chunk");
	json_object *choices = json_object_new_array();
	json_object_array_add(choices, chat_choice_delta(delta, finish_reason));
	json_object_object_add(chunk, "choices", choices);
	if (g->params->include_usage)
		json_object_object_add(chunk, "usage", NULL);
	sse_push_chunk(g, chunk);
}

static void sse_text_delta(oa_gen *g, const char *piece, size_t n, const char *finish_reason) {
	json_object *chunk	 = chunk_head(g, "text_completion");
	json_object *choices = json_object_new_array();
	json_object_array_add(choices, text_choice_delta(piece, n, finish_reason));
	json_object_object_add(chunk, "choices", choices);
	sse_push_chunk(g, chunk);
}

static void sse_send_role_chunk(oa_gen *g) {
	json_object *delta = json_object_new_object();
	json_set_str(delta, "role", "assistant");
	json_set_str(delta, "content", "");
	sse_chat_delta(g, delta, NULL);
}

static void sse_ensure_preamble(oa_gen *g) {
	if (g->sent_any_chunk)
		return;
	g->sent_any_chunk = true;
	if (g->chat_api)
		sse_send_role_chunk(g);
	else
		sse_text_delta(g, "", 0, NULL);
}

static size_t utf8_safe_len(const unsigned char *s, size_t n) {
	size_t k = 0;
	while (k < n && k < 3 && (s[n - 1 - k] & 0xC0) == 0x80)
		k++;
	if (k == n)
		return n;
	unsigned char lead = s[n - 1 - k];
	size_t		  need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
	return need > k + 1 ? n - 1 - k : n;
}

static void sse_emit_delta(oa_gen *g, bool reasoning, const char *piece, size_t n);

static void sse_send_delta(oa_gen *g, bool reasoning, const char *piece, size_t n) {
	int	   slot	 = reasoning ? 1 : 0;
	int	   plen	 = g->u8_len[slot];
	size_t total = (size_t)plen + n;
	if (g->u8_cap[slot] < total) {
		g->u8_cap[slot]		= total ? total : 1;
		g->u8_scratch[slot] = xrealloc(g->u8_scratch[slot], g->u8_cap[slot]);
	}
	unsigned char *buf = g->u8_scratch[slot];
	memcpy(buf, g->u8_pend[slot], (size_t)plen);
	memcpy(buf + plen, piece, n);
	size_t safe		= utf8_safe_len(buf, total);
	g->u8_len[slot] = (int)(total - safe);
	memcpy(g->u8_pend[slot], buf + safe, total - safe);
	if (safe)
		sse_emit_delta(g, reasoning, (const char *)buf, safe);
}

static void sse_flush_utf8(oa_gen *g) {
	for (int slot = 0; slot < 2; slot++) {
		int plen = g->u8_len[slot];
		if (plen <= 0)
			continue;
		g->u8_len[slot] = 0;
		sse_emit_delta(g, slot == 1, (const char *)g->u8_pend[slot], (size_t)plen);
	}
}

static void sse_emit_delta(oa_gen *g, bool reasoning, const char *piece, size_t n) {
	sse_ensure_preamble(g);
	if (gen_dead(g))
		return;
	if (g->chat_api) {
		json_object *delta = json_object_new_object();
		json_object_object_add(delta, reasoning ? "reasoning_content" : "content",
							   json_object_new_string_len(piece, (int)n));
		sse_chat_delta(g, delta, NULL);
	} else {
		sse_text_delta(g, piece, n, NULL);
	}
}

static void sse_send_tool_call(oa_gen *g, int index, const char *id, const char *name,
							   const char *args_json) {
	sse_ensure_preamble(g);
	if (gen_dead(g))
		return;

	json_object *tcd = json_object_new_object();
	json_set_int(tcd, "index", index);
	json_set_str(tcd, "id", id);
	json_set_str(tcd, "type", "function");
	json_object *fn = json_object_new_object();
	json_set_str(fn, "name", name);
	json_set_str(fn, "arguments", args_json);
	json_object_object_add(tcd, "function", fn);

	json_object *arr = json_object_new_array();
	json_object_array_add(arr, tcd);
	json_object *delta = json_object_new_object();
	json_object_object_add(delta, "tool_calls", arr);
	sse_chat_delta(g, delta, NULL);
}

static void check_stop_sequences(oa_gen *g) {
	if (g->stopped_by_stop || g->params->n_stop == 0)
		return;
	if (!g->content.p && !g->reasoning.p)
		return;

	size_t rlen	 = g->reasoning.len;
	size_t clen	 = g->content.len;
	size_t total = rlen + clen;
	if (total == 0)
		return;

	size_t max_needle = g->params->stop_max;
	if (max_needle == 0 || total < max_needle)
		return;

	size_t window_len	= 2 * max_needle - 1;
	size_t window_start = total > window_len ? total - window_len : 0;
	size_t wlen			= total - window_start;
	arr_ensure((void **)&(g->stop_window), (wlen + 1), &(g->stop_window_cap),
			   sizeof(*(g->stop_window)));
	char *window = g->stop_window;
	if (window_start < rlen) {
		memcpy(window, g->reasoning.p + window_start, rlen - window_start);
		memcpy(window + (rlen - window_start), g->content.p, clen);
	} else {
		memcpy(window, g->content.p + (window_start - rlen), wlen);
	}
	window[wlen] = '\0';

	for (size_t i = 0; i < g->params->n_stop && !g->stopped_by_stop; i++) {
		const char *needle = g->params->stop_needles[i];
		const char *hit	   = strstr(window, needle);
		if (!hit)
			continue;

		g->stopped_by_stop = true;
		size_t cut		   = window_start + (size_t)(hit - window);
		if (cut <= rlen) {
			g->reasoning.len = cut;
			g->content.len	 = 0;
		} else {
			g->content.len = cut - rlen;
		}
		if (g->reasoning.p)
			g->reasoning.p[g->reasoning.len] = '\0';
		if (g->content.p)
			g->content.p[g->content.len] = '\0';
	}
}

static void tool_on_content(void *ud, const char *piece, size_t n) {
	oa_gen *g = (oa_gen *)ud;
	if (g->streaming && !gen_dead(g))
		sse_send_delta(g, false, piece, n);
}

static void tool_on_call(void *ud, int index, const char *id, const char *name,
						 const char *args_json) {
	oa_gen *g = (oa_gen *)ud;
	if (g->streaming)
		sse_send_tool_call(g, index, id, name, args_json);
}

static void gen_on_token(int32_t id, const char *piece, int n, void *ud) {
	oa_gen *g = (oa_gen *)ud;

	if (gen_dead(g)) {
		g->sctx->interrupt = 1;
		return;
	}

	if (!g->t_first_us)
		g->t_first_us = time_us();

	if (!g->chat_api) {
		sb_putb(&g->content, piece, (size_t)n);
		check_stop_sequences(g);
		if (g->stopped_by_stop) {
			g->sctx->interrupt = 1;
			return;
		}
		if (g->streaming)
			sse_send_delta(g, false, piece, (size_t)n);
		return;
	}

	if (g->tsc && toolcall_scanner_suppressed(g->tsc)) {
		g->sctx->interrupt = 1;
		return;
	}

	if (g->tsc && toolcall_scanner_in_capture(g->tsc)) {
		toolcall_scanner_feed_capture(g->tsc, piece, (size_t)n);
		return;
	}

	think_filter_event tev =
		think_filter_feed(&g->think, id, g->sctx->chat.think_start_id, g->sctx->chat.think_end_id,
						  g->sctx->chat.think_open, g->sctx->chat.think_label_line, &piece, &n);
	if (tev != THINK_EMIT)
		return;
	if (n <= 0)
		return;

	str_builder *dst = g->think.in_thinking ? &g->reasoning : &g->content;
	sb_putb(dst, piece, (size_t)n);
	check_stop_sequences(g);
	if (g->stopped_by_stop) {
		g->sctx->interrupt = 1;
		return;
	}

	if (g->tsc && dst == &g->content) {
		toolcall_scanner_feed(g->tsc);
		if (toolcall_scanner_suppressed(g->tsc)) {
			if (!g->tool_fill_logged) {
				g->tool_fill_logged = true;
				DEBUG("tool response marker reached; suppressed the rest of the generation");
			}
			g->sctx->interrupt = 1;
			return;
		}
	} else if (g->streaming) {
		sse_send_delta(g, g->think.in_thinking, piece, (size_t)n);
	}
}

static void sse_finish_stream(oa_gen *g) {
	const char *finish = compute_finish_reason(g);

	if (!gen_dead(g))
		sse_flush_utf8(g);

	if (!gen_dead(g)) {
		if (g->chat_api) {
			sse_ensure_preamble(g);
			sse_chat_delta(g, NULL, finish);
		} else {
			sse_ensure_preamble(g);
			sse_text_delta(g, "", 0, finish);
		}

		if (g->params->include_usage) {
			json_object *chunk =
				chunk_head(g, g->chat_api ? "chat.completion.chunk" : "text_completion");
			json_object_object_add(chunk, "choices", json_object_new_array());
			append_usage(chunk, g);
			append_timings(chunk, g);
			sse_push_chunk(g, chunk);
		}

		gen_queue_push(g, "[DONE]", 6);
	}
	gen_queue_done(g);
}

static void run_generation(req_ctx *rc, oa_slot *slot) {
	oa_gen	*g		  = &rc->gen;
	context *c		  = &slot->sess;
	bool	 chat_api = rc->gen.chat_api;
	g->sctx			  = c;

	if (gen_dead(g)) {
		pthread_mutex_lock(&g->q_mtx);
		g->generation_done = true;
		pthread_cond_broadcast(&g->q_cv);
		pthread_mutex_unlock(&g->q_mtx);
		sse_finish_stream(g);
		return;
	}

	g->streaming = rc->params.stream;
	g->chat_api	 = chat_api;
	make_id(g);

	g->think.in_thinking = false;
	g->think.first_token = true;
	g->think.skip_label	 = false;
	g->stopped_by_stop	 = false;
	g->sent_any_chunk	 = false;
	g->tool_fill_logged	 = false;
	g->generation_done	 = false;
	g->prompt_tokens	 = 0;
	g->prompt_cached	 = 0;
	g->prefill_us		 = 0;
	g->generated		 = 0;
	g->u8_len[0]		 = 0;
	g->u8_len[1]		 = 0;
	g->t_gen_start_us	 = time_us();
	g->t_first_us		 = 0;
	g->t_end_us			 = 0;
	sb_reset(&g->content);
	sb_reset(&g->reasoning);

	sampler_params sp = {.temperature	 = rc->params.temperature,
						 .top_k			 = rc->params.top_k,
						 .top_p			 = rc->params.top_p,
						 .min_p			 = rc->params.min_p,
						 .repeat_penalty = 1.0f,
						 .repeat_last_n	 = 0};

	{
		c->interrupt  = 0;
		c->prefill_cb = g->streaming && rc->params.return_progress ? sse_prompt_progress : NULL;
		c->prefill_ud = g;
		if (rc->params.has_seed) {
			sampler_free(&c->samp);
			sampler_init(&c->samp, rc->params.seed);
			sampler_set_vocab(&c->samp, c->m.vocab_size);
		}
		if (!g->same_session || c->session_poisoned) {
			if (c->session_poisoned || c->kv.hybrid)
				context_reset(c);
			else
				context_reset_session(c);
		}

		if (chat_api) {
			chat_template_set_reasoning(
				&c->chat,
				rc->params.enable_thinking >= 0 ? rc->params.enable_thinking != 0
												: rc->st->default_thinking,
				rc->params.reasoning_effort || rc->params.enable_thinking == 0
					? rc->params.reasoning_effort
					: rc->st->default_effort);
			chat_template_set_tools(&c->chat, rc->params.tools, rc->params.tool_choice);
			if (rc->params.forced_function)
				INFO("tool_choice: function '%s' requested; running in best-effort "
					 "mode (no grammar forcing)",
					 rc->params.forced_function);

			g->tsc = (c->chat.tools && c->chat.tool_fmt)
						 ? toolcall_scanner_new(c->chat.tool_fmt, &g->content, tool_on_content,
												tool_on_call, g)
						 : NULL;

			size_t start = c->chat.n_messages;
			for (size_t i = start; i + 1 < rc->params.n_messages; i++) {
				chat_template_add_message_ex(&c->chat, &rc->params.messages[i]);
			}
			{
				g->generated =
					context_chat_turn_msg(c, &rc->params.messages[rc->params.n_messages - 1], true,
										  rc->params.max_tokens, &sp, gen_on_token, g, "");
			}

			if (g->tsc)
				toolcall_scanner_finish(g->tsc);

			json_object *calls		= g->tsc ? toolcall_scanner_calls(g->tsc) : NULL;
			bool		 suppressed = g->tsc && toolcall_scanner_suppressed(g->tsc);
			if ((calls && json_object_array_length(calls) > 0) || suppressed)
				chat_template_rewrite_last_assistant(&c->chat, g->content.p ? g->content.p : "",
													 g->reasoning.p ? g->reasoning.p : "", calls);
		} else {
			g->generated = rc->prompt_ids
							   ? context_completion_ids(c, rc->prompt_ids, (int)rc->n_prompt_ids,
														rc->params.max_tokens, &sp, gen_on_token, g)
							   : context_completion(c, rc->params.prompt, rc->params.max_tokens,
													&sp, gen_on_token, g);
		}
		c->interrupt	 = 0;
		c->prefill_cb	 = NULL;
		g->t_end_us		 = time_us();
		g->prompt_tokens = c->last_prompt_tokens;
		g->prompt_cached = c->last_prompt_cached;
		g->prefill_us	 = c->last_prefill_us;
		pthread_mutex_lock(&g->q_mtx);
		g->generation_done = true;
		pthread_cond_broadcast(&g->q_cv);
		pthread_mutex_unlock(&g->q_mtx);
	}
	if (g->streaming)
		sse_finish_stream(g);
}

static void run_decision(req_ctx *rc, oa_slot *slot) {
	oa_gen	*g	 = &rc->gen;
	context *c	 = &slot->sess;
	c->interrupt = 0;
	g->sctx		 = c;

	g->generated = -1;
	if (!gen_dead(g) &&
		decision_run(rc->st->decision, c, &rc->decision, &rc->answers, &rc->answer_tokens) == OK)
		g->generated = 0;
	g->prompt_tokens = rc->answer_tokens;
	slot->n_msgs	 = 0;
	slot->full_hash	 = 0;

	pthread_mutex_lock(&g->q_mtx);
	g->generation_done = true;
	pthread_cond_broadcast(&g->q_cv);
	pthread_mutex_unlock(&g->q_mtx);
}

static ssize_t sse_read_cb(void *cls, uint64_t pos, char *buf, size_t max) {
	req_ctx *rc = (req_ctx *)cls;
	oa_gen	*g	= &rc->gen;
	UNUSED(pos);

	pthread_mutex_lock(&g->q_mtx);
	while (g->q_len == 0 && !g->producer_done && !gen_dead(g)) {
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		ts.tv_sec += SSE_POLL_SEC;
		pthread_cond_timedwait(&g->q_cv, &g->q_mtx, &ts);
	}

	ssize_t out;
	if (g->q_len > 0) {
		sse_frame *f	  = &g->queue[g->q_head];
		size_t	   remain = f->len - g->q_off;
		size_t	   n	  = remain < max ? remain : max;
		memcpy(buf, f->data + g->q_off, n);
		g->q_off += n;
		if (g->q_off == f->len) {
			xfree(f->data);
			g->q_head++;
			g->q_len--;
			g->q_off = 0;
			if (g->q_len == 0)
				g->q_head = 0;
		}
		out = (ssize_t)n;
	} else if (g->producer_done) {
		out = MHD_CONTENT_READER_END_OF_STREAM;
	} else {
		out = MHD_CONTENT_READER_END_WITH_ERROR;
	}
	pthread_mutex_unlock(&g->q_mtx);
	return out;
}

static void sse_free_cb(void *cls) {
	rc_unref((req_ctx *)cls);
}

static void request_completed(void *cls, struct MHD_Connection *conn, void **con_cls,
							  enum MHD_RequestTerminationCode toe) {
	UNUSED(cls);
	UNUSED(conn);
	req_ctx *rc = *(req_ctx **)con_cls;
	if (!rc)
		return;
	DEBUG("connection closed (termination_code=%d) for session=%llx interrupt_before=%d", (int)toe,
		  (unsigned long long)rc->gen.session_key_at_start,
		  (int)(rc->gen.sctx ? rc->gen.sctx->interrupt : -1));
	gen_mark_client_gone(&rc->gen);
	DEBUG("connection closed: interrupt_after=%d",
		  (int)(rc->gen.sctx ? rc->gen.sctx->interrupt : -1));
	*(req_ctx **)con_cls = NULL;
	rc_unref(rc);
}

static int32_t slot_token_common(const context *c, const int32_t *ids, int n) {
	int32_t common_max = (int32_t)MIN(c->fed_ids.n, n);
	int32_t reuse	   = 0;
	while (reuse < common_max && c->fed_ids.p[reuse] == ids[reuse])
		reuse++;
	return reuse;
}

static void slot_warm(context *c, bool warmup) {
	engine_prepare_system(c, "", warmup);
	context_reset_session(c);
	if (c->session_poisoned)
		context_reset(c);
}

static void slot_monitor_prepare(context *c, int slot_index) {
	c->monitor_session		= 0;
	c->monitor_request		= 0;
	c->monitor_session_key	= 0;
	c->monitor_slot			= slot_index;
	c->monitor_request_auto = false;
	snprintf(c->monitor_kind, sizeof(c->monitor_kind), "%s", "server");
	snprintf(c->monitor_label, sizeof(c->monitor_label), "slot %d", slot_index);
}

static oa_slot *slot_create(openai_state *st) {
	if (st->n_slots >= st->slots_cap)
		return NULL;

	backend		 *kv_owner = st->ctx->backend->kv_alloc ? st->ctx->backend : backend_host();
	kv_quant_type kv_quant = st->ctx->kv.kv_quant;
	size_t		  kv_bytes = model_kv_cache_bytes_quant(&st->ctx->m, st->ctx->n_ctx, kv_quant,
														backend_has_cap(kv_owner, BCAP_KV_POS_CAP));
	size_t		  avail	   = mem_topology_pool_available(&st->ctx->topo, kv_owner);
	if (!config_get()->disable_failsafes && avail > 0 && kv_bytes > avail) {
		ERROR("session slot KV cache (ctx=%d, %.1f MB) exceeds what is free on backend "
			  "'%s' (%.1f MB); refusing to allocate slot",
			  st->ctx->n_ctx, kv_bytes / (1024.0 * 1024.0), kv_owner->name,
			  avail / (1024.0 * 1024.0));
		return NULL;
	}
	oa_slot *s = &st->slots[st->n_slots];
	memset(s, 0, sizeof(*s));
	s->owns = true;
	if (context_slot_init(&s->sess, st->ctx) != OK) {
		ERROR("server: failed to allocate session slot (KV cache too large?)");
		context_slot_free(&s->sess);
		return NULL;
	}
	slot_monitor_prepare(&s->sess, st->n_slots);
	s->used	   = true;
	s->last_ns = time_us();
	st->n_slots++;
	INFO("server: session slot %d allocated", st->n_slots);
	return s;
}

static oa_slot *slot_pick_chat(openai_state *st, uint64_t *chain, size_t chain_len,
							   bool *matched_out) {
	oa_slot *best		  = NULL;
	oa_slot *volatile lru = NULL;
	bool   best_match	  = false;
	size_t best_reuse	  = 0;
	for (int i = 0; i < st->n_slots; i++) {
		oa_slot *volatile s = &st->slots[i];
		if (s->busy)
			continue;
		if (!lru || s->last_ns < lru->last_ns)
			lru = s;
		bool   matched = s->n_msgs <= chain_len && chain[s->n_msgs] == s->full_hash;
		size_t reuse   = matched ? s->n_msgs : 0;
		if (!best || reuse > best_reuse) {
			best	   = s;
			best_reuse = reuse;
			best_match = matched;
		}
		if (matched)
			break;
	}
	if (best_match) {
		*matched_out = true;
		return best;
	}
	*matched_out			= false;
	oa_slot *volatile fresh = slot_create(st);
	return fresh ? fresh : lru;
}

static oa_slot *slot_pick_text(openai_state *st, const int32_t *ids, int n, bool *matched_out) {
	oa_slot *volatile best = NULL;
	oa_slot *volatile lru  = NULL;
	int32_t best_reuse	   = -1;
	for (int i = 0; i < st->n_slots; i++) {
		oa_slot *volatile s = &st->slots[i];
		if (s->busy)
			continue;
		if (!lru || s->last_ns < lru->last_ns)
			lru = s;
		int32_t reuse = slot_token_common(&s->sess, ids, n);
		if (reuse > best_reuse) {
			best	   = s;
			best_reuse = reuse;
		}
	}
	*matched_out = best_reuse > 0;
	if (best_reuse > 0)
		return best;
	oa_slot *volatile fresh = slot_create(st);
	return fresh ? fresh : lru;
}

static void slot_record_catalog(openai_state *st, oa_slot *s) {
	UNUSED(st);
	s->last_ns = time_ns();
	s->busy	   = false;
}

static void job_free(openai_state *st, oa_job *j) {
	UNUSED(st);
	if (!j)
		return;
	INFO("job_free j=%p chain=%p", (void *)j, (void *)j->chain);
	if (j->chain)
		xfree(j->chain);
	rc_unref(j->rc);
	xfree(j);
}

static void slot_adopt_chat_chain(oa_slot *s, oa_job *j) {
	uint64_t				   h   = j->chain[0];
	const chat_template_state *cts = &s->sess.chat;
	for (size_t i = 0; i < cts->n_messages; i++)
		h = oa_message_hash(h, &cts->messages[i]);
	s->full_hash = h;
	XFREE(j->chain);
	s->n_msgs = cts->n_messages;
}

static void emit_slot_caches(openai_state *st, const char *phase) {
	if (!st || !st->ctx || !monitor_active(st->ctx->monitor))
		return;
	for (int i = 0; i < st->n_slots; i++)
		monitor_emit_cache(st->ctx->monitor, &st->slots[i].sess, phase);
}

static void emit_request_event(openai_state *st, uint64_t session, uint64_t request,
							   const char *phase, const char *mode, const char *endpoint,
							   int stream, int prompt_tokens, int completion_tokens,
							   int prompt_cached, const char *stop_reason, uint64_t total_ms,
							   double ttft_ms) {
	if (!st || !st->ctx || !st->ctx->monitor)
		return;
	monitor_request_event ev = {
		.session		   = session,
		.request		   = request,
		.phase			   = phase,
		.mode			   = mode,
		.endpoint		   = endpoint,
		.stop_reason	   = stop_reason ? stop_reason : "",
		.stream			   = stream,
		.prompt_tokens	   = prompt_tokens,
		.completion_tokens = completion_tokens,
		.prompt_cached	   = prompt_cached,
		.total_ms		   = total_ms,
		.ttft_ms		   = ttft_ms,
	};
	monitor_emit_request(st->ctx->monitor, &ev);
}

static void fail_job(openai_state *st, oa_job *j) {
	oa_gen *g	 = &j->rc->gen;
	g->generated = -1;
	emit_request_event(st, 0, j->monitor_request, "cancelled", j->mode, j->endpoint,
					   j->rc->params.stream, 0, 0, 0, "cancelled",
					   (uint64_t)((time_us() - j->t_start_us) / 1000), 0);
	pthread_mutex_lock(&g->q_mtx);
	g->generation_done = true;
	pthread_cond_broadcast(&g->q_cv);
	pthread_mutex_unlock(&g->q_mtx);
	sse_finish_stream(g);
	job_free(st, j);
}

static oa_slot *job_pick_slot(openai_state *st, oa_job *j, bool *matched) {
	req_ctx *rc = j->rc;
	if (j->decision)
		return slot_pick_text(st, NULL, 0, matched);
	if (j->chat_api)
		return slot_pick_chat(st, j->chain, j->chain_len, matched);

	int		 cap = st->ctx->n_ctx;
	int32_t *ids = xmalloc(sizeof(int32_t) * (size_t)(cap + 2));
	int		 n	 = 0;
	if (st->ctx->tok.add_bos && st->ctx->tok.bos_id >= 0)
		ids[n++] = st->ctx->tok.bos_id;
	uint64_t tok_t0 = 0;
	if (monitor_active(st->ctx->monitor)) {
		monitor_emit_phase(st->ctx->monitor, 0, j->monitor_request, "tokenize", "begin", 0, 0);
		tok_t0 = time_us();
	}
	int r = tokenizer_encode_with_specials(&st->ctx->tok, rc->params.prompt, 0, ids + n, cap - n,
										   &st->ctx->scratch.prof);
	if (r > 0)
		n += r;
	if (monitor_active(st->ctx->monitor))
		monitor_emit_phase(st->ctx->monitor, 0, j->monitor_request, "tokenize", "end",
						   tok_t0 ? (time_us() - tok_t0) / 1000 : 0, n);
	oa_slot *slot	 = slot_pick_text(st, ids, n, matched);
	rc->prompt_ids	 = ids;
	rc->n_prompt_ids = (size_t)n;
	return slot;
}

static void task_yield(void *ud) {
	oa_task *t = ud;
#if SERVER_TASK_THREADED
	context_release_thread(&t->slot->sess);
#endif
	server_task_yield(t->runner);
}

static status_code task_decode_step(void *ud, int32_t token, int pos, float *logits_out) {
	oa_task *t = ud;
	if (gen_dead(&t->job->rc->gen))
		return ERR_INTERRUPTED;
	t->decode_token	  = token;
	t->decode_pos	  = pos;
	t->decode_logits  = logits_out;
	t->decode_pending = true;
	task_yield(t);
	return t->decode_status;
}

static void decode_batch_reserve(openai_state *st) {
	oa_decode_batch *b = &st->decode;
	if (!b->tasks) {
		b->tasks	 = xcalloc((size_t)st->slots_cap, sizeof(*b->tasks));
		b->tokens	 = xcalloc((size_t)st->slots_cap, sizeof(*b->tokens));
		b->positions = xcalloc((size_t)st->slots_cap, sizeof(*b->positions));
		b->caches	 = xcalloc((size_t)st->slots_cap, sizeof(*b->caches));
	}
	size_t need = (size_t)st->slots_cap * (size_t)st->ctx->m.vocab_size;
	if (b->logits_cap < need) {
		b->logits	  = xrealloc(b->logits, need * sizeof(float));
		b->logits_cap = need;
	}
}

static void decode_batch_collect(openai_state *st) {
	oa_decode_batch *b = &st->decode;
	b->n			   = 0;
	for (int i = 0; i < st->n_tasks; i++) {
		oa_task *t = st->tasks[i];
		if (!t->decode_pending)
			continue;
		t->decode_pending = false;
		context *c		  = &t->slot->sess;
		if (c->interrupt) {
			t->decode_status = ERR_INTERRUPTED;
			continue;
		}
		b->tasks[b->n]	   = t;
		b->tokens[b->n]	   = t->decode_token;
		b->positions[b->n] = t->decode_pos;
		b->caches[b->n]	   = &c->kv;
		b->n++;
	}
}

static bool decode_batch_on_device(openai_state *st, const oa_decode_batch *b) {
	const size_t row_bytes = (size_t)st->ctx->m.vocab_size * sizeof(float);
	if (row_bytes % 256 != 0)
		return false;
	for (int i = 0; i < b->n; i++) {
		oa_task *t = b->tasks[i];
		if (t->decode_logits || !context_can_sample_on_device(&t->slot->sess))
			return false;
	}
	return true;
}

static void decode_batch_sample_on_device(openai_state *st, oa_decode_batch *b) {
	const size_t  vocab	 = (size_t)st->ctx->m.vocab_size;
	const buffer *logits = compute_logits_device(&b->scratch);
	for (int i = 0; i < b->n; i++) {
		oa_task *t	 = b->tasks[i];
		context *c	 = &t->slot->sess;
		buffer	 row = *logits;
		row.offset += (size_t)i * vocab * sizeof(float);
		row.size = vocab * sizeof(float);

		c->logits_on_host		  = true;
		int32_t		tok			  = 0;
		status_code sample_status = context_sample_device_row(c, &row, &tok);
		if (sample_status == OK) {
			c->presampled_token = tok;
			c->has_presampled	= true;
			continue;
		}
		t->decode_status =
			row.owner->buffer_read_f32(row.owner, &row, c->scratch.logits_host, (int)vocab);
	}
}

static void run_decode_step(openai_state *st) {
	oa_decode_batch *b = &st->decode;
	decode_batch_reserve(st);
	decode_batch_collect(st);
	if (b->n == 0)
		return;

	const bool	on_device	 = decode_batch_on_device(st, b);
	context	   *lead		 = &st->slots[0].sess;
	status_code batch_status = compute_scratch_ensure(&b->scratch, &lead->m, lead->n_ctx);
	if (batch_status == OK) {
		if (b->n == 1) {
			b->scratch.monitor_session = b->tasks[0]->slot->sess.monitor_session;
			b->scratch.monitor_request = b->tasks[0]->slot->sess.monitor_request;
		} else {
			b->scratch.monitor_session = 0;
			b->scratch.monitor_request = 0;
		}
		compute_scratch_reserve_rows(&lead->m, &b->scratch, st->slots_cap);
		batch_status = compute_forward_decode_batch(&lead->m, b->caches, &b->scratch, b->tokens,
													b->positions, NULL, b->n, lead->flash_attn,
													on_device ? NULL : b->logits);
	}

	for (int i = 0; i < b->n; i++)
		b->tasks[i]->decode_status = batch_status;
	if (batch_status != OK)
		return;
	if (on_device) {
		decode_batch_sample_on_device(st, b);
		return;
	}

	const size_t vocab = (size_t)st->ctx->m.vocab_size;
	for (int i = 0; i < b->n; i++) {
		oa_task *t = b->tasks[i];
		context *c = &t->slot->sess;
		memcpy(t->decode_logits ? t->decode_logits : c->scratch.logits_host,
			   b->logits + (size_t)i * vocab, vocab * sizeof(float));
		c->logits_on_host = true;
	}
}

static void task_main(server_task *runner, void *ud) {
	UNUSED(runner);
	oa_task		 *t	 = ud;
	openai_state *st = t->st;
	oa_job		 *j	 = t->job;
	oa_gen		 *g	 = &j->rc->gen;

	if (j->decision)
		run_decision(j->rc, t->slot);
	else
		run_generation(j->rc, t->slot);
	if (j->chat_api)
		slot_adopt_chat_chain(t->slot, j);
	j->chain = NULL;
	slot_record_catalog(st, t->slot);
	{
		const char *phase	   = "completed";
		const char *stop	   = "stop";
		int			completion = g->generated > 0 ? g->generated : 0;
		double		ttft_ms	   = g->t_first_us && g->t_gen_start_us
									 ? (double)(g->t_first_us - g->t_gen_start_us) / 1000.0
									 : 0.0;
		if (j->decision) {
			if (g->generated < 0) {
				phase = "failed";
				stop  = "error";
			}
		} else if (atomic_load_explicit(&g->client_gone, memory_order_acquire)) {
			phase = "cancelled";
			stop  = "cancelled";
		} else if (g->generated < 0) {
			phase = "failed";
			stop  = "error";
		} else {
			stop = compute_finish_reason(g);
		}
		emit_request_event(st, t->slot->sess.monitor_session, j->monitor_request, phase, j->mode,
						   j->endpoint, j->rc->params.stream, g->prompt_tokens, completion,
						   g->prompt_cached, stop, (uint64_t)((time_us() - j->t_start_us) / 1000),
						   ttft_ms);
		emit_slot_caches(st, "request");
	}
	INFO("gen: %s prompt=%d tokens generated=%d (%.1f s, %s)",
		 j->decision   ? "systemone"
		 : j->chat_api ? "chat"
					   : "completion",
		 g->prompt_tokens, g->generated, (double)(time_us() - j->t_start_us) / 1e6,
		 atomic_load_explicit(&g->client_gone, memory_order_acquire) ? "client disconnected"
																	 : "completed");
	job_free(st, j);
#if SERVER_TASK_THREADED
	context_release_thread(&t->slot->sess);
	moe_stream_thread_cleanup();
#endif
}

static bool task_start(openai_state *st, oa_job *j) {
	bool	 matched = false;
	oa_slot *slot	 = job_pick_slot(st, j, &matched);
	if (!slot) {
		if (st->n_tasks > 0)
			return false;
		ERROR("server: no session slot available");
		fail_job(st, j);
		return true;
	}

	oa_gen *g				= &j->rc->gen;
	g->session_key_at_start = j->session_key;
	g->same_session			= matched;
	context *mctx			= &slot->sess;
	if (!matched || mctx->monitor_session == 0)
		mctx->monitor_session =
			atomic_fetch_add_explicit(&st->monitor_session_counter, 1, memory_order_relaxed) + 1;
	mctx->monitor_request	   = j->monitor_request;
	mctx->monitor_request_auto = false;
	mctx->monitor_slot		   = (int)(slot - st->slots);
	mctx->monitor_session_key  = j->session_key;
	snprintf(mctx->monitor_kind, sizeof(mctx->monitor_kind), "%s",
			 j->decision   ? "systemone"
			 : j->chat_api ? "chat"
						   : "completion");
	snprintf(mctx->monitor_label, sizeof(mctx->monitor_label), "slot %d", mctx->monitor_slot);
	emit_request_event(st, mctx->monitor_session, j->monitor_request, "running", j->mode,
					   j->endpoint, j->rc->params.stream, 0, 0, 0, "", 0, 0);
	emit_slot_caches(st, "running");
	INFO("session=%016llx slot=%d %s; n_messages=%zu", (unsigned long long)j->session_key,
		 (int)(slot - st->slots), matched ? "continuing existing session" : "fresh start",
		 j->rc->params.n_messages);

	oa_task *t = xcalloc(1, sizeof(*t));
	t->st	   = st;
	t->job	   = j;
	t->slot	   = slot;
	int rc	   = server_task_create(&t->runner, TASK_STACK_BYTES, task_main, t);
	if (rc != 0) {
		ERROR("server: failed to start generation task: %s", strerror(rc));
		xfree(t);
		fail_job(st, j);
		return true;
	}

	slot->busy				  = true;
	slot->sess.logits_on_host = true;
	slot->sess.yield		  = task_yield;
	slot->sess.yield_ud		  = t;
	slot->sess.decode_step	  = task_decode_step;
	slot->sess.decode_step_ud = t;
	st->tasks[st->n_tasks++]  = t;
	return true;
}

static void task_finish(openai_state *st, int idx) {
	oa_task *t = st->tasks[idx];
	server_task_join(t->runner);
	t->slot->sess.yield			 = NULL;
	t->slot->sess.yield_ud		 = NULL;
	t->slot->sess.decode_step	 = NULL;
	t->slot->sess.decode_step_ud = NULL;
	xfree(t);
	st->tasks[idx] = st->tasks[--st->n_tasks];
}

static void admit_jobs(openai_state *st) {
	while (st->n_tasks < st->slots_cap && !shutting_down(st)) {
		pthread_mutex_lock(&st->sch_mtx);
		oa_job *j = st->q_head;
		if (j) {
			st->q_head = j->next;
			if (!st->q_head)
				st->q_tail = NULL;
		}
		pthread_mutex_unlock(&st->sch_mtx);
		if (!j)
			return;
		if (task_start(st, j))
			continue;
		pthread_mutex_lock(&st->sch_mtx);
		if (shutting_down(st)) {
			pthread_mutex_unlock(&st->sch_mtx);
			fail_job(st, j);
			return;
		}
		j->next	   = st->q_head;
		st->q_head = j;
		if (!st->q_tail)
			st->q_tail = j;
		pthread_mutex_unlock(&st->sch_mtx);
		return;
	}
}

static void slots_idle_prefill_wait(openai_state *st) {
	for (int i = 0; i < st->n_slots; i++)
		context_idle_prefill_wait(&st->slots[i].sess);
}

static void *worker_main(void *arg) {
	openai_state *st = (openai_state *)arg;
	for (;;) {
		pthread_mutex_lock(&st->sch_mtx);
		while (!st->q_head && st->n_tasks == 0 && !shutting_down(st))
			pthread_cond_wait(&st->sch_cv, &st->sch_mtx);
		pthread_mutex_unlock(&st->sch_mtx);
		if (st->n_tasks == 0 && shutting_down(st))
			break;

		slots_idle_prefill_wait(st);
		admit_jobs(st);

		for (int i = 0; i < st->n_tasks;) {
			oa_task *t = st->tasks[i];
			if (shutting_down(st))
				t->slot->sess.interrupt = 1;
#if SERVER_TASK_THREADED
			context_release_thread(st->ctx);
#endif
			if (server_task_resume(t->runner))
				task_finish(st, i);
			else
				i++;
		}
		run_decode_step(st);
	}
	context_release_thread(st->ctx);
	moe_stream_thread_cleanup();
	return NULL;
}

static bool job_push(openai_state *st, oa_job *j) {
	pthread_mutex_lock(&st->sch_mtx);
	if (shutting_down(st)) {
		pthread_mutex_unlock(&st->sch_mtx);
		return false;
	}
	j->next = NULL;
	if (st->q_tail)
		st->q_tail->next = j;
	else
		st->q_head = j;
	st->q_tail = j;
	pthread_cond_signal(&st->sch_cv);
	pthread_mutex_unlock(&st->sch_mtx);
	return true;
}

static void job_wait_done(req_ctx *rc) {
	pthread_mutex_lock(&rc->gen.q_mtx);
	while (!rc->gen.generation_done &&
		   !atomic_load_explicit(&rc->gen.client_gone, memory_order_acquire))
		pthread_cond_wait(&rc->gen.q_cv, &rc->gen.q_mtx);
	pthread_mutex_unlock(&rc->gen.q_mtx);
}

static void jobs_cancel(openai_state *st) {
	while (st->q_head) {
		oa_job *j  = st->q_head;
		st->q_head = j->next;
		fail_job(st, j);
	}
	st->q_tail = NULL;
}

static enum MHD_Result respond_auth_failure(openai_state *st, struct MHD_Connection *conn) {
	UNUSED(st);
	return respond_json(conn, MHD_HTTP_UNAUTHORIZED,
						error_body("Invalid API key", "authentication_error"));
}

static json_object *parse_body_object(req_ctx *rc, const char **err) {
	json_object *body = json_tokener_parse(rc->body.p ? rc->body.p : "");
	if (!body) {
		*err = "Invalid JSON in request body";
		return NULL;
	}
	if (!json_object_is_type(body, json_type_object)) {
		json_object_put(body);
		*err = "Request body must be a JSON object";
		return NULL;
	}
	return body;
}

static enum MHD_Result respond_decision_only(struct MHD_Connection *conn) {
	return respond_json(conn, MHD_HTTP_NOT_IMPLEMENTED,
						error_body("This model is a decision model without text generation, use "
								   "/v1/systemone",
								   "not_supported_error"));
}

static enum MHD_Result handle_post(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
								   bool chat_api) {
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	if (st->decision)
		return respond_decision_only(conn);
	if (st->tts || st->diffusion)
		return respond_json(conn, MHD_HTTP_NOT_IMPLEMENTED,
							error_body("This model does not generate text", "not_supported_error"));

	DEBUG("request body [%s] (%zu bytes): %.4096s",
		  chat_api ? "/v1/chat/completions" : "/v1/completions", rc->body.len,
		  rc->body.p ? rc->body.p : "(empty)");

	const char	*body_err = NULL;
	json_object *body	  = parse_body_object(rc, &body_err);
	if (!body)
		return respond_json(conn, MHD_HTTP_BAD_REQUEST,
							error_body(body_err, "invalid_request_error"));

	const char *err = chat_api ? parse_chat_request(body, &rc->params)
							   : parse_completion_request(body, &rc->params);
	if (err) {
		json_object_put(body);
		return respond_json(conn, MHD_HTTP_BAD_REQUEST, error_body(err, "invalid_request_error"));
	}
	rc->body_json = body;

	uint64_t *new_chain = NULL;
	size_t	  new_len	= 0;
	uint64_t  key		= 0;
	if (chat_api) {
		new_chain = session_prefix_hash_chain(&rc->params, &new_len);
		key		  = new_chain[new_len];
	}

	rc->gen.streaming		= rc->params.stream;
	rc->gen.chat_api		= chat_api;
	rc->gen.generation_done = false;

	oa_job *j = xmalloc(sizeof(*j));
	*j = (oa_job){.rc		   = rc,
				  .chat_api	   = chat_api,
				  .chain	   = new_chain,
				  .chain_len   = new_len,
				  .session_key = key,
				  .t_start_us  = time_us(),
				  .monitor_request =
					  atomic_fetch_add_explicit(&st->monitor_req_counter, 1, memory_order_relaxed) +
					  1,
				  .mode		= chat_api ? "chat" : "completion",
				  .endpoint = chat_api ? "/v1/chat/completions" : "/v1/completions"};
	rc_ref(rc);
	INFO("push j=%p chain=%p", (void *)j, (void *)j->chain);
	emit_request_event(st, 0, j->monitor_request, "queued", j->mode, j->endpoint, rc->params.stream,
					   0, 0, 0, "", 0, 0);
	if (!job_push(st, j)) {
		fail_job(st, j);
		return respond_json(conn, MHD_HTTP_SERVICE_UNAVAILABLE,
							error_body("Server is shutting down", "server_error"));
	}

	if (rc->gen.streaming) {
		rc_ref(rc);
		struct MHD_Response *resp =
			MHD_create_response_from_callback(MHD_SIZE_UNKNOWN, 4096, sse_read_cb, rc, sse_free_cb);
		if (!resp) {
			gen_mark_client_gone(&rc->gen);
			rc_unref(rc);
			return MHD_NO;
		}
		MHD_add_response_header(resp, MHD_HTTP_HEADER_CONTENT_TYPE, "text/event-stream");
		MHD_add_response_header(resp, "Cache-Control", "no-cache");
		MHD_add_response_header(resp, "X-Accel-Buffering", "no");
		add_cors(resp);
		enum MHD_Result r = MHD_queue_response(conn, MHD_HTTP_OK, resp);
		MHD_destroy_response(resp);
		return r;
	}

	job_wait_done(rc);

	if (rc->gen.generated < 0) {
		INFO("gen: %s failed after %d tokens", chat_api ? "chat" : "completion", rc->gen.generated);
		return respond_json(conn, MHD_HTTP_SERVICE_UNAVAILABLE,
							error_body("generation failed (prompt too long, compute "
									   "error, or out of memory)",
									   "server_error"));
	}

	return respond_json(conn, MHD_HTTP_OK, build_completion_body(rc, chat_api));
}

static json_object *systemone_body(req_ctx *rc) {
	json_object *root  = json_object_new_object();
	json_object *usage = json_object_new_object();
	json_set_str(root, "model", rc->st->model_id);
	json_object_object_add(root, "answers", json_object_get(rc->answers));
	json_set_int(usage, "input_tokens", rc->answer_tokens);
	json_set_int(usage, "output_tokens", 0);
	json_object_object_add(root, "usage", usage);
	return root;
}

static enum MHD_Result handle_systemone(openai_state *st, struct MHD_Connection *conn,
										req_ctx *rc) {
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	if (!st->decision)
		return respond_json(
			conn, MHD_HTTP_NOT_IMPLEMENTED,
			error_body("This model is not a decision model", "not_supported_error"));

	DEBUG("request body [/v1/systemone] (%zu bytes): %.4096s", rc->body.len,
		  rc->body.p ? rc->body.p : "(empty)");

	const char *body_err = NULL;
	rc->body_json		 = parse_body_object(rc, &body_err);
	if (!rc->body_json)
		return respond_json(conn, MHD_HTTP_BAD_REQUEST,
							error_body(body_err, "invalid_request_error"));

	char				  msg[256];
	decision_parse_status ps =
		decision_parse(st->decision, rc->body_json, &rc->decision, msg, sizeof(msg));
	if (ps != DECISION_PARSE_OK)
		return respond_json(
			conn,
			ps == DECISION_PARSE_UNSUPPORTED ? MHD_HTTP_NOT_IMPLEMENTED : MHD_HTTP_BAD_REQUEST,
			error_body(msg, ps == DECISION_PARSE_UNSUPPORTED ? "not_supported_error"
															 : "invalid_request_error"));

	oa_job *j	  = xcalloc(1, sizeof(*j));
	j->rc		  = rc;
	j->decision	  = true;
	j->t_start_us = time_us();
	j->monitor_request =
		atomic_fetch_add_explicit(&st->monitor_req_counter, 1, memory_order_relaxed) + 1;
	j->mode		= "decision";
	j->endpoint = "/v1/systemone";
	rc_ref(rc);
	emit_request_event(st, 0, j->monitor_request, "queued", j->mode, j->endpoint, 0, 0, 0, 0, "", 0,
					   0);
	if (!job_push(st, j)) {
		fail_job(st, j);
		return respond_json(conn, MHD_HTTP_SERVICE_UNAVAILABLE,
							error_body("Server is shutting down", "server_error"));
	}

	job_wait_done(rc);
	if (!rc->answers)
		return respond_json(conn, MHD_HTTP_SERVICE_UNAVAILABLE,
							error_body("decision failed (prompt too long, compute error, or out "
									   "of memory)",
									   "server_error"));
	return respond_json(conn, MHD_HTTP_OK, systemone_body(rc));
}

static enum MHD_Result respond_audio(struct MHD_Connection *conn, const char *data, size_t len,
									 const char *mime) {
	struct MHD_Response *resp =
		MHD_create_response_from_buffer(len, (void *)data, MHD_RESPMEM_MUST_COPY);
	MHD_add_response_header(resp, MHD_HTTP_HEADER_CONTENT_TYPE, mime);
	add_cors(resp);
	enum MHD_Result r = MHD_queue_response(conn, MHD_HTTP_OK, resp);
	MHD_destroy_response(resp);
	return r;
}

static enum MHD_Result synthesize(openai_state *st, struct MHD_Connection *conn, const char *input,
								  bool raw) {
	tts_params params = {.text = input,
						 .seed = config_get()->seed ? config_get()->seed : time_us()};
	float	  *pcm	  = NULL;
	int		   n = 0, rate = 0;
	pthread_mutex_lock(&st->media_mtx);
	status_code s = tts_generate(st->tts, &params, &pcm, &n, &rate);
	pthread_mutex_unlock(&st->media_mtx);
	if (s != OK)
		return respond_json(conn, MHD_HTTP_INTERNAL_SERVER_ERROR,
							error_body("synthesis failed", "server_error"));
	size_t len = 0;
	char  *wav = tts_encode_wav(pcm, n, rate, &len);
	xfree(pcm);
	if (!wav)
		return respond_json(conn, MHD_HTTP_INTERNAL_SERVER_ERROR,
							error_body("out of memory", "server_error"));
	size_t			skip = raw ? WAV_HEADER_BYTES : 0;
	enum MHD_Result r =
		respond_audio(conn, wav + skip, len - skip, raw ? "audio/pcm" : "audio/wav");
	free(wav);
	return r;
}

static enum MHD_Result route_speech(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									const char *url, const char *method) {
	UNUSED(url);
	UNUSED(method);
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	if (!st->tts)
		return respond_json(conn, MHD_HTTP_NOT_IMPLEMENTED,
							error_body("This model is not a TTS model", "not_supported_error"));
	const char	*err  = NULL;
	json_object *body = parse_body_object(rc, &err);
	if (!body)
		return respond_json(conn, MHD_HTTP_BAD_REQUEST, error_body(err, "invalid_request_error"));
	const char	   *input  = json_get_str(body, "input", "");
	const char	   *format = json_get_str(body, "response_format", "wav");
	bool			raw	   = strcmp(format, "pcm") == 0;
	enum MHD_Result r;
	if (!input[0] || strlen(input) >= SPEECH_INPUT_MAX)
		r = respond_json(conn, MHD_HTTP_BAD_REQUEST,
						 error_body("'input' must be 1-8191 bytes", "invalid_request_error"));
	else if (!raw && strcmp(format, "wav") != 0)
		r = respond_json(
			conn, MHD_HTTP_BAD_REQUEST,
			error_body("'response_format' must be 'wav' or 'pcm'", "invalid_request_error"));
	else
		r = synthesize(st, conn, input, raw);
	json_object_put(body);
	return r;
}

static char *base64_encode(const uint8_t *data, size_t len) {
	static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	char			 *out	  = xmalloc((len + 2) / 3 * 4 + 1);
	char			 *w		  = out;
	for (size_t i = 0; i < len; i += 3) {
		size_t	 n = len - i;
		uint32_t v = (uint32_t)data[i] << 16 | (n > 1 ? (uint32_t)data[i + 1] << 8 : 0) |
					 (n > 2 ? data[i + 2] : 0);
		*w++	   = table[v >> 18];
		*w++	   = table[(v >> 12) & 63];
		*w++	   = n > 1 ? table[(v >> 6) & 63] : '=';
		*w++	   = n > 2 ? table[v & 63] : '=';
	}
	*w = '\0';
	return out;
}

static const char *parse_image_request(json_object *body, diffusion_params *p, int *count) {
	p->prompt		   = json_get_str(body, "prompt", "");
	p->negative_prompt = json_get_str(body, "negative_prompt", p->negative_prompt);
	const char	*size  = json_get_str(body, "size", "auto");
	json_object *value = json_get(body, "steps");
	if (value)
		p->steps = json_object_get_int(value);
	if ((value = json_get(body, "cfg_scale")))
		p->cfg_scale = (float)json_object_get_double(value);
	if ((value = json_get(body, "seed")))
		p->seed = (uint64_t)json_object_get_int64(value);
	*count = (value = json_get(body, "n")) ? json_object_get_int(value) : 1;

	if (!p->prompt[0])
		return "'prompt' is required";
	if (strcmp(json_get_str(body, "response_format", "b64_json"), "b64_json") != 0)
		return "only 'b64_json' responses are supported";
	if (*count < 1 || *count > IMAGE_COUNT_MAX)
		return "'n' must be between 1 and 4";
	if (strcmp(size, "auto") != 0 && sscanf(size, "%dx%d", &p->width, &p->height) != 2)
		return "'size' must be WIDTHxHEIGHT";
	if (p->width > IMAGE_DIM_MAX || p->height > IMAGE_DIM_MAX)
		return "'size' is too large";
	return diffusion_params_error(p);
}

static char *encode_image(const diffusion_image *img) {
	size_t len = 0;
	char  *png = diffusion_image_encode_png(img, &len);
	if (!png)
		return NULL;
	char *encoded = base64_encode((const uint8_t *)png, len);
	free(png);
	return encoded;
}

static char *generate_image(openai_state *st, const diffusion_params *p) {
	diffusion_image img = {0};
	pthread_mutex_lock(&st->media_mtx);
	status_code s = diffusion_generate(st->diffusion, p, &img);
	pthread_mutex_unlock(&st->media_mtx);
	if (s != OK)
		return NULL;
	char *encoded = encode_image(&img);
	diffusion_image_free(&img);
	return encoded;
}

static enum MHD_Result generate_images(openai_state *st, struct MHD_Connection *conn,
									   diffusion_params *p, int count) {
	json_object *list = json_object_new_array();
	for (int i = 0; i < count; i++, p->seed++) {
		char *encoded = generate_image(st, p);
		if (!encoded) {
			json_object_put(list);
			return respond_json(conn, MHD_HTTP_INTERNAL_SERVER_ERROR,
								error_body("image generation failed", "server_error"));
		}
		json_object *item = json_object_new_object();
		json_set_str(item, "b64_json", encoded);
		json_object_array_add(list, item);
		xfree(encoded);
	}
	json_object *root = json_object_new_object();
	json_object_object_add(root, "created", json_object_new_int64((int64_t)time(NULL)));
	json_object_object_add(root, "data", list);
	return respond_json(conn, MHD_HTTP_OK, root);
}

typedef struct {
	openai_state		 *st;
	json_object			 *body;
	diffusion_params	  params;
	int					  count, fd, previews;
	volatile sig_atomic_t cancel;
} image_job;

static void send_event(image_job *job, const char *type, json_object *event) {
	json_set_str(event, "type", type);
	str_builder sb	 = {0};
	const char *data = json_object_to_json_string_ext(event, JSON_C_TO_STRING_PLAIN);
	sb_putb(&sb, "data: ", 6);
	sb_putb(&sb, data, strlen(data));
	sb_putb(&sb, "\n\n", 2);
	for (size_t sent = 0; sent < sb.len;) {
		ssize_t n = send(job->fd, sb.p + sent, sb.len - sent, MSG_NOSIGNAL);
		if (n <= 0) {
			job->cancel = 1;
			break;
		}
		sent += (size_t)n;
	}
	xfree(sb.p);
	json_object_put(event);
}

static void send_image_event(image_job *job, const char *type, const char *encoded) {
	json_object *event = json_object_new_object();
	json_set_str(event, "b64_json", encoded);
	send_event(job, type, event);
}

static void on_image_preview(const diffusion_image *img, void *data) {
	image_job *job	   = data;
	char	  *encoded = encode_image(img);
	if (encoded && job->previews)
		send_image_event(job, "image_generation.partial_image", encoded);
	xfree(encoded);
	if (shutting_down(job->st))
		job->cancel = 1;
}

static void *image_stream_main(void *arg) {
	image_job	 *job = arg;
	openai_state *st  = job->st;
	for (int i = 0; i < job->count && !job->cancel; i++, job->params.seed++) {
		char *encoded = generate_image(st, &job->params);
		if (encoded) {
			send_image_event(job, "image_generation.completed", encoded);
			xfree(encoded);
			continue;
		}
		json_object *event = error_body("image generation failed", "server_error");
		send_event(job, "error", event);
		break;
	}
	close(job->fd);
	json_object_put(job->body);
	xfree(job);
	atomic_fetch_sub(&st->media_jobs, 1);
	return NULL;
}

static enum MHD_Result stream_images(openai_state *st, struct MHD_Connection *conn,
									 json_object *body, const diffusion_params *p, int count) {
	int fds[2];
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
		json_object_put(body);
		return respond_json(conn, MHD_HTTP_INTERNAL_SERVER_ERROR,
							error_body("cannot open stream", "server_error"));
	}
	image_job *job = xcalloc(1, sizeof(*job));
	*job		  = (image_job){.st = st, .body = body, .params = *p, .count = count, .fd = fds[1]};
	job->previews = json_object_get_int(json_get(body, "partial_images"));
	job->params.on_preview		 = on_image_preview;
	job->params.preview_data	 = job;
	job->params.preview_interval = 1.0f;
	job->params.interrupt		 = &job->cancel;

	pthread_t thread;
	atomic_fetch_add(&st->media_jobs, 1);
	if (pthread_create(&thread, NULL, image_stream_main, job) != 0) {
		atomic_fetch_sub(&st->media_jobs, 1);
		close(fds[0]);
		close(fds[1]);
		json_object_put(body);
		xfree(job);
		return respond_json(conn, MHD_HTTP_SERVICE_UNAVAILABLE,
							error_body("cannot start generation", "server_error"));
	}
	pthread_detach(thread);
	struct MHD_Response *resp = MHD_create_response_from_pipe(fds[0]);
	MHD_add_response_header(resp, MHD_HTTP_HEADER_CONTENT_TYPE, "text/event-stream");
	add_cors(resp);
	enum MHD_Result r = MHD_queue_response(conn, MHD_HTTP_OK, resp);
	MHD_destroy_response(resp);
	return r;
}

static enum MHD_Result route_images(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									const char *url, const char *method) {
	UNUSED(url);
	UNUSED(method);
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	if (!st->diffusion)
		return respond_json(
			conn, MHD_HTTP_NOT_IMPLEMENTED,
			error_body("This model is not a diffusion model", "not_supported_error"));
	const char	*err  = NULL;
	json_object *body = parse_body_object(rc, &err);
	if (!body)
		return respond_json(conn, MHD_HTTP_BAD_REQUEST, error_body(err, "invalid_request_error"));
	diffusion_params params = st->image_defaults;
	int				 count	= 1;
	err						= parse_image_request(body, &params, &count);
	params.seed				= params.seed ? params.seed : time_us();
	if (!err && json_object_get_boolean(json_get(body, "stream")))
		return stream_images(st, conn, body, &params, count);
	enum MHD_Result r =
		err ? respond_json(conn, MHD_HTTP_BAD_REQUEST, error_body(err, "invalid_request_error"))
			: generate_images(st, conn, &params, count);
	json_object_put(body);
	return r;
}

static enum MHD_Result route_health(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									const char *url, const char *method) {
	UNUSED(st);
	UNUSED(rc);
	UNUSED(url);
	UNUSED(method);
	return respond_json(conn, MHD_HTTP_OK, health_body());
}

static enum MHD_Result route_root(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
								  const char *url, const char *method) {
	UNUSED(rc);
	UNUSED(url);
	UNUSED(method);
	return respond_json(conn, MHD_HTTP_OK, root_body(st));
}

static enum MHD_Result route_completions(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
										 const char *url, const char *method, bool chat_api) {
	if (rc->too_large)
		return respond_json(conn, MHD_HTTP_PAYLOAD_TOO_LARGE,
							error_body("request body too large", "invalid_request_error"));
	uint64_t		t0 = time_us();
	enum MHD_Result r  = handle_post(st, conn, rc, chat_api);
	INFO("%s %s (%.1f ms)", method, url, (double)(time_us() - t0) / 1000.0);
	return r;
}

static enum MHD_Result route_chat_completions(openai_state *st, struct MHD_Connection *conn,
											  req_ctx *rc, const char *url, const char *method) {
	return route_completions(st, conn, rc, url, method, true);
}

static enum MHD_Result route_text_completions(openai_state *st, struct MHD_Connection *conn,
											  req_ctx *rc, const char *url, const char *method) {
	return route_completions(st, conn, rc, url, method, false);
}

static enum MHD_Result route_systemone(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									   const char *url, const char *method) {
	if (rc->too_large)
		return respond_json(conn, MHD_HTTP_PAYLOAD_TOO_LARGE,
							error_body("request body too large", "invalid_request_error"));
	uint64_t		t0 = time_us();
	enum MHD_Result r  = handle_systemone(st, conn, rc);
	INFO("%s %s (%.1f ms)", method, url, (double)(time_us() - t0) / 1000.0);
	return r;
}

static enum MHD_Result route_models(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
									const char *url, const char *method) {
	UNUSED(rc);
	UNUSED(url);
	UNUSED(method);
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	return respond_json(conn, MHD_HTTP_OK, models_body(st));
}

static enum MHD_Result route_props(openai_state *st, struct MHD_Connection *conn, req_ctx *rc,
								   const char *url, const char *method) {
	UNUSED(rc);
	UNUSED(url);
	UNUSED(method);
	if (!check_auth(st, conn))
		return respond_auth_failure(st, conn);
	json_object *root = json_object_new_object();
	if (st->tts || st->diffusion) {
		json_set_str(root, "model_alias", st->model_id);
		json_set_str(root, "build_info", "kappai");
		return respond_json(conn, MHD_HTTP_OK, root);
	}
	json_object *dgs = json_object_new_object();
	json_set_int(dgs, "n_ctx", st->ctx->n_ctx);
	json_object_object_add(root, "default_generation_settings", dgs);
	json_set_str(root, "model_alias", st->model_id);
	json_set_str(root, "build_info", "kappai");
	const char *chat_template = NULL;
	if (gguf_get_str(&st->ctx->m.gctx, "tokenizer.chat_template", &chat_template) == OK)
		json_set_str(root, "chat_template", chat_template);
	return respond_json(conn, MHD_HTTP_OK, root);
}

static const route routes[] = {
	{"GET", "/props", route_props},
	{"GET", "/health", route_health},
	{"GET", "/", route_root},
	{"POST", "/v1/chat/completions", route_chat_completions},
	{"POST", "/v1/completions", route_text_completions},
	{"POST", "/v1/systemone", route_systemone},
	{"GET", "/v1/models", route_models},
	{"POST", "/v1/audio/speech", route_speech},
	{"POST", "/v1/images/generations", route_images},
};

static enum MHD_Result handle_request(void *cls, struct MHD_Connection *conn, const char *url,
									  const char *method, const char *version,
									  const char *upload_data, size_t *upload_data_size,
									  void **con_cls) {
	openai_state *st = (openai_state *)cls;
	UNUSED(version);

	if (*con_cls == NULL) {
		*con_cls = rc_new(st);
		DEBUG("connection opened: %s %s", method, url);
		return MHD_YES;
	}
	req_ctx *rc = *(req_ctx **)con_cls;

	if (*upload_data_size > 0) {
		if (rc->body.len + *upload_data_size > MAX_BODY_BYTES) {
			rc->too_large = true;
		} else {
			sb_putb(&rc->body, upload_data, *upload_data_size);
		}
		*upload_data_size = 0;
		return MHD_YES;
	}

	if (strcmp(method, "OPTIONS") == 0) {
		struct MHD_Response *resp =
			MHD_create_response_from_buffer(0, (void *)"", MHD_RESPMEM_PERSISTENT);
		add_cors(resp);
		MHD_add_response_header(resp, "Access-Control-Allow-Methods", "GET, POST, OPTIONS");
		MHD_add_response_header(resp, "Access-Control-Allow-Headers",
								"Content-Type, Authorization");
		MHD_add_response_header(resp, "Access-Control-Max-Age", "86400");
		enum MHD_Result r = MHD_queue_response(conn, MHD_HTTP_NO_CONTENT, resp);
		MHD_destroy_response(resp);
		return r;
	}

	for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); i++) {
		if (strcmp(method, routes[i].method) != 0)
			continue;
		if (strcmp(url, routes[i].path) != 0)
			continue;
		return routes[i].fn(st, conn, rc, url, method);
	}

	char msgbuf[192];
	snprintf(msgbuf, sizeof(msgbuf), "Unknown endpoint: %s %s", method, url);
	return respond_json(conn, MHD_HTTP_NOT_FOUND, error_body(msgbuf, "invalid_request_error"));
}

openai_state *openai_init(context *ctx, const cli_args *args) {
	openai_state *st = xcalloc(1, sizeof(*st));
	st->ctx			 = ctx;
	if (decision_type_of(&ctx->m.gctx)) {
		char err[256];
		st->decision = decision_open(&ctx->m.gctx, err, sizeof(err));
		if (!st->decision) {
			ERROR("openai: %s", err);
			xfree(st);
			return NULL;
		}
	}
	st->model_id		 = derive_model_id(config_get()->model ? config_get()->model : "unknown");
	st->api_key			 = args->server_api_key ? xstrdup(args->server_api_key) : NULL;
	st->default_thinking = ctx->chat.enable_thinking;
	st->default_effort	 = config_get()->reasoning_effort;
	st->created_at		 = (long)time(NULL);
	atomic_store_explicit(&st->req_counter, 0, memory_order_relaxed);
	atomic_store_explicit(&st->monitor_req_counter, 0, memory_order_relaxed);
	atomic_store_explicit(&st->monitor_session_counter, 0, memory_order_relaxed);
	atomic_store_explicit(&st->shutting_down, false, memory_order_relaxed);
	pthread_mutex_init(&st->sch_mtx, NULL);
	pthread_cond_init(&st->sch_cv, NULL);
	pthread_mutex_init(&st->media_mtx, NULL);

	if (diffusion_probe(config_get()->model)) {
		diffusion_files files = args->diffusion;
		files.diffusion_model = config_get()->model;
		if (!files.device)
			files.device = config_get()->device;
		char err[256] = "diffusion models need both a VAE and an LLM file";
		if (files.vae && files.vae[0] && files.llm && files.llm[0])
			st->diffusion = diffusion_open(&files, err, sizeof(err));
		if (!st->diffusion) {
			ERROR("openai: %s", err);
			xfree(st->model_id);
			xfree(st->api_key);
			xfree(st);
			return NULL;
		}
		st->image_defaults = args->image;
		return st;
	}

	if (tts_probe(config_get()->model)) {
		tts_files files = {
			.model = config_get()->model, .vocoder = args->vocoder, .device = config_get()->device};
		char err[256];
		st->tts = tts_open(&files, err, sizeof(err));
		if (!st->tts) {
			ERROR("openai: %s", err);
			xfree(st->model_id);
			xfree(st->api_key);
			xfree(st);
			return NULL;
		}
		return st;
	}

	st->slots_cap = args->server_slots > 0 ? args->server_slots : 1;
	st->slots	  = xnew0(oa_slot, (size_t)st->slots_cap);
	st->tasks	  = xnew0(oa_task *, (size_t)st->slots_cap);
	st->n_slots	  = 1;
	if (context_slot_init(&st->slots[0].sess, st->ctx) != OK) {
		ERROR("openai: failed to allocate base session slot");
		context_slot_free(&st->slots[0].sess);
		xfree(st->slots);
		xfree(st->tasks);
		xfree(st->model_id);
		xfree(st->api_key);
		decision_close(st->decision);
		pthread_mutex_destroy(&st->sch_mtx);
		pthread_cond_destroy(&st->sch_cv);
		xfree(st);
		return NULL;
	}
	slot_monitor_prepare(&st->slots[0].sess, 0);
	st->slots[0].used	 = true;
	st->slots[0].busy	 = false;
	st->slots[0].owns	 = true;
	st->slots[0].last_ns = time_us();
	if (!st->decision) {
		slot_warm(&st->slots[0].sess, args->warmup);
		if (args->warmup && !st->slots[0].sess.session_poisoned)
			context_idle_prefill_start(&st->slots[0].sess);
	}
	context_release_thread(st->ctx);

	if (pthread_create(&st->worker, NULL, worker_main, st) != 0) {
		ERROR("openai: failed to start scheduler worker");
		context_slot_free(&st->slots[0].sess);
		context_release_thread(st->ctx);
		xfree(st->slots);
		xfree(st->tasks);
		xfree(st->model_id);
		xfree(st->api_key);
		decision_close(st->decision);
		pthread_mutex_destroy(&st->sch_mtx);
		pthread_cond_destroy(&st->sch_cv);
		xfree(st);
		return NULL;
	}
	INFO("openai: model=%s api-key=%s slots=%d tasks=%s", st->model_id,
		 st->api_key ? "set" : "unset", st->slots_cap, SERVER_TASK_BACKEND_NAME);
	return st;
}

bool openai_bind(openai_state *st, const char *host, int port) {
	if (!host || !host[0])
		host = "127.0.0.1";
	char portbuf[16];
	snprintf(portbuf, sizeof(portbuf), "%d", port);

	struct addrinfo hints;
	memset(&hints, 0, sizeof(hints));
	hints.ai_family		= AF_UNSPEC;
	hints.ai_socktype	= SOCK_STREAM;
	hints.ai_flags		= AI_PASSIVE;
	struct addrinfo *ai = NULL;
	int				 gr = getaddrinfo(host, portbuf, &hints, &ai);
	if (gr != 0 || !ai) {
		ERROR("failed to resolve '%s': %s", host, gr ? gai_strerror(gr) : "no results");
		if (ai)
			freeaddrinfo(ai);
		return false;
	}
	st->bind_addr = xmalloc(ai->ai_addrlen);
	memcpy(st->bind_addr, ai->ai_addr, ai->ai_addrlen);
	freeaddrinfo(ai);
	return true;
}

bool openai_serve(openai_state *st, char *errbuf, size_t errbuf_len) {
	unsigned flags =
		MHD_USE_THREAD_PER_CONNECTION | MHD_USE_INTERNAL_POLLING_THREAD | MHD_USE_ERROR_LOG;
	st->daemon =
		MHD_start_daemon(flags, 0, NULL, NULL, handle_request, st, MHD_OPTION_SOCK_ADDR,
						 st->bind_addr, MHD_OPTION_CONNECTION_TIMEOUT, (unsigned int)600,
						 MHD_OPTION_NOTIFY_COMPLETED, request_completed, st, MHD_OPTION_END);
	if (!st->daemon) {
		snprintf(errbuf, errbuf_len, "MHD_start_daemon failed (%s)", strerror(errno));
		return false;
	}
	return true;
}

void openai_install_signals(void) {
	sigemptyset(&g_signal_mask);
	sigaddset(&g_signal_mask, SIGINT);
	sigaddset(&g_signal_mask, SIGTERM);
	pthread_sigmask(SIG_BLOCK, &g_signal_mask, NULL);
}

void openai_wait_for_signal(void) {
	int sig = 0;
	sigwait(&g_signal_mask, &sig);
	INFO("received signal %d; shutting down", sig);
}

void openai_stop(openai_state *st) {
	if (!st)
		return;
	atomic_store_explicit(&st->shutting_down, true, memory_order_relaxed);
	pthread_mutex_lock(&st->sch_mtx);
	jobs_cancel(st);
	pthread_cond_broadcast(&st->sch_cv);
	pthread_mutex_unlock(&st->sch_mtx);
	if (st->daemon)
		MHD_stop_daemon(st->daemon);
	st->daemon = NULL;
}

void openai_free(openai_state *st) {
	if (!st)
		return;
	openai_stop(st);
	if (!st->tts && !st->diffusion)
		pthread_join(st->worker, NULL);
	while (atomic_load(&st->media_jobs))
		usleep(10000);
	tts_close(st->tts);
	diffusion_close(st->diffusion);
	pthread_mutex_destroy(&st->media_mtx);
	compute_scratch_free(&st->decode.scratch);
	for (int i = 0; i < st->n_slots; i++)
		if (st->slots[i].owns)
			context_slot_free(&st->slots[i].sess);
	xfree(st->slots);
	xfree(st->tasks);
	xfree(st->decode.tasks);
	xfree(st->decode.tokens);
	xfree(st->decode.positions);
	xfree(st->decode.caches);
	xfree(st->decode.logits);
	jobs_cancel(st);
	xfree(st->bind_addr);
	xfree(st->model_id);
	xfree(st->api_key);
	decision_close(st->decision);
	pthread_mutex_destroy(&st->sch_mtx);
	pthread_cond_destroy(&st->sch_cv);
	xfree(st);
}
