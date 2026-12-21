#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "monitor.h"
#include "config.h"
#include "context.h"
#include "coop.h"
#include "json.h"
#include "log.h"
#include "memory.h"
#include "mtp.h"
#include "profile.h"
#include "threadpool.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
static int	monitor_maybe_emit(void);
static void monitor_emit(monitor *mon, const char *json_fmt, ...)
	__attribute__((format(printf, 2, 3)));

static int monitor_socket_prepare(int fd) {
#if !defined(__linux__)
	int flags = fcntl(fd, F_GETFL);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
		return -1;
	flags = fcntl(fd, F_GETFD);
	if (flags < 0 || fcntl(fd, F_SETFD, flags | FD_CLOEXEC) < 0)
		return -1;
#else
	UNUSED(fd);
#endif
#if defined(SO_NOSIGPIPE) && !defined(MSG_NOSIGNAL)
	int enabled = 1;
	if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled)) < 0)
		return -1;
#endif
	return 0;
}

static ssize_t monitor_write(int fd, const void *buf, size_t len) {
#ifdef MSG_NOSIGNAL
	return send(fd, buf, len, MSG_NOSIGNAL);
#elif defined(SO_NOSIGPIPE)
	return send(fd, buf, len, 0);
#else
	sigset_t blocked, previous, pending;
	sigemptyset(&blocked);
	sigaddset(&blocked, SIGPIPE);
	int rc = pthread_sigmask(SIG_BLOCK, &blocked, &previous);
	if (rc != 0) {
		errno = rc;
		return -1;
	}
	if (sigpending(&pending) < 0) {
		int saved = errno;
		pthread_sigmask(SIG_SETMASK, &previous, NULL);
		errno = saved;
		return -1;
	}
	int		already_pending = sigismember(&pending, SIGPIPE);
	ssize_t n				= send(fd, buf, len, 0);
	int		saved			= errno;
	if (n < 0 && saved == EPIPE && !already_pending && sigpending(&pending) == 0 &&
		sigismember(&pending, SIGPIPE) == 1) {
		int sig;
		while (sigwait(&blocked, &sig) == EINTR) {
		}
	}
	pthread_sigmask(SIG_SETMASK, &previous, NULL);
	errno = saved;
	return n;
#endif
}

static void monitor_emit(monitor *mon, const char *json_fmt, ...) {
	va_list ap;
	va_start(ap, json_fmt);
	char buf[4096];
	vsnprintf(buf, sizeof(buf), json_fmt, ap);
	va_end(ap);
	monitor_send(mon, "%s", buf);
	monitor_poll(mon);
}

_Atomic(monitor *) g_monitor = NULL;

static _Atomic int	g_monitors_listening;
static _Atomic long g_moe_emit_count;

static int monitor_maybe_emit(void) {
	if (atomic_load_explicit(&g_monitors_listening, memory_order_relaxed) <= 0)
		return 0;
	long n = atomic_fetch_add_explicit(&g_moe_emit_count, 1, memory_order_relaxed);
	if (n > 8192 && (n & 1023) != 0)
		return 0;
	return 1;
}

#define MONITOR_CLIENT_BACKLOG_MAX (MONITOR_HISTORY_MAX + 64 * 1024)

static void monitor_reset(monitor *mon) {
	memset(mon, 0, sizeof(*mon));
	mon->fd = -1;
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++)
		mon->clients[i].fd = -1;
	pthread_mutex_init(&mon->mtx, NULL);
}

static void monitor_history_append(monitor *mon, const char *line, size_t len) {
	if (len > MONITOR_HISTORY_MAX)
		return;
	while (mon->history_len + len > MONITOR_HISTORY_MAX) {
		char *nl = memchr(mon->history, '\n', mon->history_len);
		if (!nl) {
			mon->history_len = 0;
			break;
		}
		size_t drop = (size_t)(nl - mon->history) + 1;
		memmove(mon->history, mon->history + drop, mon->history_len - drop);
		mon->history_len -= drop;
	}
	memcpy(mon->history + mon->history_len, line, len);
	mon->history_len += len;
}

static int client_queue(monitor_client *c, const char *data, size_t len) {
	if (c->fd < 0)
		return -1;
	if (c->out_off == c->out_len)
		c->out_off = c->out_len = 0;
	if (len > c->out_cap || c->out_len + len > c->out_cap)
		return -1;
	memcpy(c->out + c->out_len, data, len);
	c->out_len += len;
	return 0;
}

static bool client_peer_gone(int fd) {
	char	b;
	ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
	if (r == 0)
		return true;
	return r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

static bool client_flush(monitor_client *c) {
	while (c->out_off < c->out_len) {
		ssize_t w = monitor_write(c->fd, c->out + c->out_off, c->out_len - c->out_off);
		if (w > 0) {
			c->out_off += (size_t)w;
			continue;
		}
		if (w < 0 && errno == EINTR)
			continue;
		if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
			return true;
		return false;
	}
	c->out_off = c->out_len = 0;
	return !client_peer_gone(c->fd);
}

static void monitor_drop_client(monitor *mon, int slot) {
	monitor_client *c = &mon->clients[slot];
	if (c->fd < 0)
		return;
	close(c->fd);
	c->fd	   = -1;
	c->out_len = c->out_off = 0;
	int prev				= atomic_fetch_sub_explicit(&mon->n_clients, 1, memory_order_relaxed);
	if (prev == 1)
		backend_busy_set_enabled(0);
}

static void monitor_accept_clients(monitor *mon) {
	while (atomic_load_explicit(&mon->n_clients, memory_order_relaxed) < MONITOR_MAX_CLIENTS) {
#if defined(__linux__)
		int cfd = accept4(mon->fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
#else
		int cfd = accept(mon->fd, NULL, NULL);
#endif
		if (cfd < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (monitor_socket_prepare(cfd) < 0) {
			close(cfd);
			continue;
		}

		int slot = -1;
		for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
			if (mon->clients[i].fd < 0) {
				slot = i;
				break;
			}
		}
		if (slot < 0) {
			close(cfd);
			break;
		}
		monitor_client *c = &mon->clients[slot];
		c->fd			  = cfd;
		c->out_len		  = 0;
		c->out_off		  = 0;
		if (!c->out) {
			c->out	   = xmalloc(MONITOR_CLIENT_BACKLOG_MAX);
			c->out_cap = MONITOR_CLIENT_BACKLOG_MAX;
		}
		int prev = atomic_fetch_add_explicit(&mon->n_clients, 1, memory_order_relaxed);
		if (prev == 0)
			backend_busy_set_enabled(1);

		static const char snap_begin[] = "{\"type\":\"snapshot_begin\"}\n";
		static const char snap_end[]   = "{\"type\":\"snapshot_end\"}\n";
		bool ok = client_queue(c, snap_begin, sizeof(snap_begin) - 1) == 0 &&
				  (!mon->history_len || client_queue(c, mon->history, mon->history_len) == 0) &&
				  client_queue(c, snap_end, sizeof(snap_end) - 1) == 0 && client_flush(c);
		if (!ok)
			monitor_drop_client(mon, slot);
	}
}

static void monitor_flush_clients(monitor *mon) {
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
		if (mon->clients[i].fd < 0)
			continue;
		if (!client_flush(&mon->clients[i]))
			monitor_drop_client(mon, i);
	}
}

static void *monitor_thread_main(void *arg) {
	monitor *mon = arg;
	while (!atomic_load_explicit(&mon->thread_stop, memory_order_relaxed)) {
		struct pollfd pfd = {.fd = mon->fd, .events = POLLIN};
		int			  r	  = poll(&pfd, 1, 100);
		pthread_mutex_lock(&mon->mtx);
		if (r > 0 && (pfd.revents & POLLIN))
			monitor_accept_clients(mon);
		monitor_flush_clients(mon);
		pthread_mutex_unlock(&mon->mtx);
	}
	return NULL;
}

static int monitor_listen(const struct addrinfo *ai) {
#if defined(__linux__)
	int fd = socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
#else
	int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
#endif
	if (fd < 0)
		return -1;
	int enabled = 1;
	if (monitor_socket_prepare(fd) == 0 &&
		setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)) == 0 &&
		bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 4) == 0)
		return fd;
	int saved = errno;
	close(fd);
	errno = saved;
	return -1;
}

status_code monitor_init(monitor *mon, const char *address) {
	monitor_reset(mon);

	const char *requested = (address && address[0]) ? address : MONITOR_DEFAULT_ADDRESS;
	snprintf(mon->address, sizeof(mon->address), "%s", requested);

	struct addrinfo *list;
	int				 rc = monitor_resolve(requested, AI_PASSIVE, &list);
	if (rc != 0) {
		WARN("monitor: invalid address '%s': %s", requested, gai_strerror(rc));
		return ERR_INVALID_ARG;
	}
	for (struct addrinfo *ai = list; ai && mon->fd < 0; ai = ai->ai_next)
		mon->fd = monitor_listen(ai);
	int saved = errno;
	freeaddrinfo(list);
	if (mon->fd < 0) {
		WARN("monitor: cannot listen on %s: %s", mon->address, strerror(saved));
		return ERR_IO;
	}
	if (!mon->history)
		mon->history = xmalloc(MONITOR_HISTORY_MAX);
	mon->history_len = 0;
	atomic_fetch_add_explicit(&g_monitors_listening, 1, memory_order_relaxed);
	atomic_store_explicit(&mon->thread_stop, false, memory_order_relaxed);
	if (pthread_create(&mon->thread, NULL, monitor_thread_main, mon) == 0)
		mon->thread_started = true;
	else
		WARN("monitor: failed to start accept thread; relying on engine polling");
	return OK;
}

void monitor_log_listening(const monitor *mon) {
	if (mon && mon->fd >= 0)
		INFO("monitor: listening on %s", mon->address);
}

void monitor_poll(monitor *mon) {
	if (!mon || mon->fd < 0)
		return;

	pthread_mutex_lock(&mon->mtx);
	monitor_accept_clients(mon);
	monitor_flush_clients(mon);
	pthread_mutex_unlock(&mon->mtx);
}

static void monitor_broadcast(monitor *mon, const char *line, size_t len) {
	pthread_mutex_lock(&mon->mtx);
	monitor_history_append(mon, line, len);
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
		monitor_client *c = &mon->clients[i];
		if (c->fd < 0)
			continue;
		if (client_queue(c, line, len) < 0 || !client_flush(c))
			monitor_drop_client(mon, i);
	}
	pthread_mutex_unlock(&mon->mtx);
}

void monitor_send(monitor *mon, const char *json_fmt, ...) {
	if (!mon || mon->fd < 0)
		return;

	char	buf[16384];
	va_list ap;
	va_start(ap, json_fmt);
	int would_write = vsnprintf(buf, sizeof(buf), json_fmt, ap);
	va_end(ap);
	if (would_write <= 0)
		return;

	int n = would_write < (int)sizeof(buf) ? would_write : (int)sizeof(buf) - 1;
	if (n > 0 && buf[n - 1] != '\n' && n < (int)sizeof(buf) - 1) {
		buf[n++] = '\n';
		buf[n]	 = '\0';
	}
	monitor_broadcast(mon, buf, (size_t)n);
}

void monitor_free(monitor *mon) {
	if (!mon)
		return;
	atomic_store_explicit(&mon->thread_stop, true, memory_order_relaxed);
	if (mon->thread_started) {
		pthread_join(mon->thread, NULL);
		mon->thread_started = false;
	}
	pthread_mutex_lock(&mon->mtx);
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
		monitor_drop_client(mon, i);
		xfree(mon->clients[i].out);
		mon->clients[i].out		= NULL;
		mon->clients[i].out_cap = 0;
	}
	if (mon->fd >= 0) {
		close(mon->fd);
		mon->fd = -1;
		atomic_fetch_sub_explicit(&g_monitors_listening, 1, memory_order_relaxed);
	}
	atomic_store_explicit(&mon->n_clients, 0, memory_order_relaxed);
	backend_busy_set_enabled(0);
	xfree(mon->history);
	mon->history	 = NULL;
	mon->history_len = 0;
	pthread_mutex_unlock(&mon->mtx);
	pthread_mutex_destroy(&mon->mtx);
}

static monitor		   g_instance;
static int			   g_instance_refs;
static pthread_mutex_t g_instance_mtx = PTHREAD_MUTEX_INITIALIZER;

monitor *monitor_acquire(const char *address) {
	pthread_mutex_lock(&g_instance_mtx);
	if (g_instance_refs == 0) {
		if (monitor_init(&g_instance, address) != OK) {
			monitor_free(&g_instance);
			pthread_mutex_unlock(&g_instance_mtx);
			return NULL;
		}
		atomic_store(&g_monitor, &g_instance);
	} else if (address[0] && strcmp(address, g_instance.address) != 0) {
		WARN("monitor: already listening on %s, ignoring %s", g_instance.address, address);
	}
	g_instance_refs++;
	pthread_mutex_unlock(&g_instance_mtx);
	return &g_instance;
}

void monitor_release(monitor *mon) {
	if (!mon)
		return;
	pthread_mutex_lock(&g_instance_mtx);
	if (--g_instance_refs == 0) {
		atomic_store(&g_monitor, NULL);
		monitor_free(&g_instance);
	}
	pthread_mutex_unlock(&g_instance_mtx);
}

static void append_moe_json(char *buf, size_t cap, const moe_stats_summary *moe) {
	buf[0] = '\0';
	if (!moe || !moe->has_moe)
		return;
	snprintf(buf, cap, ",\"moe_hit\":%.1f,\"moe_pin\":%.1f,\"moe_lru\":%.1f,\"moe_miss\":%llu",
			 moe->hit_rate, moe->pin_rate, moe->lru_rate, (unsigned long long)moe->cache_misses);
}

static void append_moe_io_json(char *buf, size_t cap, const moe_stats_summary *moe) {
	buf[0] = '\0';
	if (!moe || !moe->has_moe)
		return;
	snprintf(buf, cap, ",\"moe_direct_ok\":%llu,\"moe_direct_fallback\":%llu",
			 (unsigned long long)moe->direct_io_ok, (unsigned long long)moe->direct_io_fallback);
}

static const char *json_escape_str(const char *s, char *buf, size_t cap) {
	if (!s)
		s = "";
	json_escape_buf(s, strlen(s), buf, cap);
	return buf;
}

static void sb_json_string_len(str_builder *sb, const char *s, size_t len) {
	sb_putc(sb, '"');
	json_escape_append(sb, s ? s : "", s ? len : 0);
	sb_putc(sb, '"');
}

static void sb_json_string(str_builder *sb, const char *s) {
	sb_json_string_len(sb, s ? s : "", s ? strlen(s) : 0);
}

static void sb_json_key(str_builder *sb, bool *first, const char *key) {
	if (!*first)
		sb_putc(sb, ',');
	*first = false;
	sb_json_string(sb, key);
	sb_putc(sb, ':');
}

static void sb_json_kv_str(str_builder *sb, bool *first, const char *key, const char *val) {
	sb_json_key(sb, first, key);
	sb_json_string(sb, val ? val : "");
}

static void sb_json_kv_uint(str_builder *sb, bool *first, const char *key, uint64_t val) {
	char tmp[32];
	sb_json_key(sb, first, key);
	snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)val);
	sb_puts(sb, tmp);
}

static void sb_json_kv_int(str_builder *sb, bool *first, const char *key, int64_t val) {
	char tmp[32];
	sb_json_key(sb, first, key);
	snprintf(tmp, sizeof(tmp), "%lld", (long long)val);
	sb_puts(sb, tmp);
}

static void sb_json_kv_bool(str_builder *sb, bool *first, const char *key, int val) {
	sb_json_key(sb, first, key);
	sb_puts(sb, val ? "true" : "false");
}

static void sb_json_kv_double(str_builder *sb, bool *first, const char *key, double val) {
	char tmp[64];
	sb_json_key(sb, first, key);
	snprintf(tmp, sizeof(tmp), "%.9g", val);
	sb_puts(sb, tmp);
}

static void monitor_emit_builder(monitor *mon, str_builder *sb) {
	if (!mon || mon->fd < 0 || !sb->p) {
		sb_free(sb);
		return;
	}
	if (sb->len == 0 || sb->p[sb->len - 1] != '\n')
		sb_putc(sb, '\n');
	monitor_broadcast(mon, sb->p, sb->len);
	sb_free(sb);
}

static ptrdiff_t gguf_kv_index_local(const gguf_ctx *g, const char *key) {
	for (size_t i = 0; i < g->n_kv; i++)
		if (strcmp(g->kv_keys[i], key) == 0)
			return (ptrdiff_t)i;
	return -1;
}

static bool gguf_kv_string_local(const gguf_ctx *g, const char *key, const char **out,
								 size_t *out_len) {
	ptrdiff_t idx = gguf_kv_index_local(g, key);
	if (idx < 0 || g->kv_types[idx] != GGUF_TYPE_STRING)
		return false;
	*out	 = g->kv_strs[idx].data;
	*out_len = g->kv_strs[idx].len;
	return true;
}

static uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t len) {
	const unsigned char *p = data;
	for (size_t i = 0; i < len; i++) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

static uint64_t fnv_update_str(uint64_t h, const char *s) {
	if (!s)
		return fnv1a_bytes(h, "", 0);
	return fnv1a_bytes(h, s, strlen(s));
}

static void append_model_cap(str_builder *sb, bool *first, const char *name, int enabled) {
	if (!enabled)
		return;
	if (!*first)
		sb_putc(sb, ',');
	*first = false;
	sb_json_string(sb, name);
}

static uint64_t model_identity_hash(const model *m) {
	const gguf_ctx *g = &m->gctx;
	uint64_t		h = 1469598103934665603ull;
	for (size_t i = 0; i < g->n_kv; i++) {
		h = fnv_update_str(h, g->kv_keys[i]);
		h = fnv1a_bytes(h, &g->kv_types[i], sizeof(g->kv_types[i]));
		if (g->kv_types[i] == GGUF_TYPE_STRING)
			h = fnv1a_bytes(h, g->kv_strs[i].data, g->kv_strs[i].len);
		else if (g->kv_types[i] == GGUF_TYPE_ARRAY)
			h = fnv1a_bytes(h, &g->kv_arr_len[i], sizeof(g->kv_arr_len[i]));
		else
			h = fnv1a_bytes(h, &g->kv_vals[i], sizeof(g->kv_vals[i]));
	}
	for (size_t i = 0; i < g->n_tensors; i++) {
		const gguf_tensor *t = &g->tensors[i];
		h					 = fnv_update_str(h, t->name);
		h					 = fnv1a_bytes(h, &t->type, sizeof(t->type));
		h					 = fnv1a_bytes(h, t->dims, sizeof(uint64_t) * t->n_dims);
		h					 = fnv1a_bytes(h, &t->offset, sizeof(t->offset));
	}
	return h;
}

static void emit_metadata_summary(str_builder *sb, const gguf_ctx *g) {
	static const struct {
		const char *key;
		const char *name;
	} entries[] = {
		{"general.name", "name"},
		{"general.architecture", "architecture"},
		{"general.version", "version"},
		{"general.file_type", "file_type"},
		{"general.quantization_version", "quantization_version"},
		{"general.size_label", "size_label"},
		{"general.basename", "basename"},
		{"general.alignment", "alignment"},
		{"general.repo_url", "repo_url"},
		{"tokenizer.ggml.model", "tokenizer_model"},
		{"tokenizer.ggml.pre", "tokenizer_pre"},
	};
	bool first = true;
	sb_putc(sb, '{');
	for (size_t i = 0; i < ARRAY_LEN(entries); i++) {
		ptrdiff_t idx = gguf_kv_index_local(g, entries[i].key);
		if (idx < 0)
			continue;
		uint32_t type = g->kv_types[idx];
		if (type == GGUF_TYPE_STRING) {
			sb_json_key(sb, &first, entries[i].name);
			sb_putc(sb, '"');
			json_escape_append(sb, g->kv_strs[idx].data, g->kv_strs[idx].len);
			sb_putc(sb, '"');
			continue;
		}
		char		num[64];
		const char *sval = num;
		switch (type) {
		case GGUF_TYPE_U8:
		case GGUF_TYPE_U16:
		case GGUF_TYPE_U32:
		case GGUF_TYPE_U64:
			snprintf(num, sizeof(num), "%llu", (unsigned long long)g->kv_vals[idx]);
			break;
		case GGUF_TYPE_I8:
			snprintf(num, sizeof(num), "%d", (int)(int8_t)g->kv_vals[idx]);
			break;
		case GGUF_TYPE_I16:
			snprintf(num, sizeof(num), "%d", (int)(int16_t)g->kv_vals[idx]);
			break;
		case GGUF_TYPE_I32:
			snprintf(num, sizeof(num), "%d", (int)(int32_t)g->kv_vals[idx]);
			break;
		case GGUF_TYPE_I64:
			snprintf(num, sizeof(num), "%lld", (long long)(int64_t)g->kv_vals[idx]);
			break;
		case GGUF_TYPE_F32: {
			float fv;
			memcpy(&fv, &g->kv_vals[idx], sizeof(fv));
			snprintf(num, sizeof(num), "%.9g", (double)fv);
			break;
		}
		case GGUF_TYPE_F64: {
			double dv;
			memcpy(&dv, &g->kv_vals[idx], sizeof(dv));
			snprintf(num, sizeof(num), "%.17g", dv);
			break;
		}
		case GGUF_TYPE_BOOL:
			sval = g->kv_vals[idx] ? "true" : "false";
			break;
		default:
			continue;
		}
		sb_json_key(sb, &first, entries[i].name);
		sb_puts(sb, sval);
	}
	sb_putc(sb, '}');
}

void monitor_emit_model_identity(monitor *mon, const model *m) {
	if (!mon || mon->fd < 0 || !m)
		return;
	const gguf_ctx *g = &m->gctx;
	str_builder		sb;
	sb_init(&sb);
	bool first = true;
	sb_puts(&sb, "{");
	sb_json_kv_str(&sb, &first, "type", "model");

	const char *meta_name	  = NULL;
	size_t		meta_name_len = 0;
	const char *name		  = m->model_path ? path_basename(m->model_path) : "?";
	if (gguf_kv_string_local(g, "general.name", &meta_name, &meta_name_len) && meta_name_len > 0) {
		char   namebuf[256];
		size_t n = MIN(meta_name_len, sizeof(namebuf) - 1);
		memcpy(namebuf, meta_name, n);
		namebuf[n] = '\0';
		sb_json_kv_str(&sb, &first, "name", namebuf);
	} else {
		sb_json_kv_str(&sb, &first, "name", name);
	}
	sb_json_kv_str(&sb, &first, "path", m->model_path ? m->model_path : "");
	sb_json_kv_str(&sb, &first, "arch",
				   m->arch_info && m->arch_info->gguf_name ? m->arch_info->gguf_name : "?");
	bool		is_moe	  = m->arch_info && m->arch_info->is_moe;
	bool		is_hybrid = m->arch_info && m->arch_info->is_hybrid_recurrent;
	const char *mtype	  = is_moe && is_hybrid ? "moe_hybrid"
							: is_moe			? "moe"
							: is_hybrid			? "hybrid"
												: "dense";
	sb_json_kv_str(&sb, &first, "model_type", mtype);
	sb_json_kv_bool(&sb, &first, "is_moe", is_moe);
	sb_json_kv_bool(&sb, &first, "is_hybrid", is_hybrid);
	sb_json_kv_bool(&sb, &first, "is_dense", !is_moe && !is_hybrid);

	uint64_t params = 0, tensor_bytes = 0;
	struct {
		uint32_t type;
		uint64_t elems;
	} quse[32];
	int nq = 0;
	for (size_t i = 0; i < g->n_tensors; i++) {
		const gguf_tensor *t	 = &g->tensors[i];
		uint64_t		   elems = 1;
		for (uint32_t d = 0; d < t->n_dims; d++)
			elems *= t->dims[d];
		params += elems;
		tensor_bytes += t->byte_size;
		int qi = -1;
		for (int q = 0; q < nq; q++)
			if (quse[q].type == t->type) {
				qi = q;
				break;
			}
		if (qi < 0 && nq < (int)ARRAY_LEN(quse)) {
			qi			   = nq++;
			quse[qi].type  = t->type;
			quse[qi].elems = 0;
		}
		if (qi >= 0)
			quse[qi].elems += elems;
	}
	uint32_t top_type  = GGML_TYPE_F32;
	uint64_t top_elems = 0;
	for (int q = 0; q < nq; q++)
		if (quse[q].elems > top_elems) {
			top_elems = quse[q].elems;
			top_type  = quse[q].type;
		}
	sb_json_kv_uint(&sb, &first, "params", params);
	sb_json_kv_str(&sb, &first, "quant", ggml_type_name(top_type));
	sb_json_key(&sb, &first, "quant_types");
	sb_putc(&sb, '[');
	for (int q = 0; q < nq; q++) {
		if (q)
			sb_putc(&sb, ',');
		sb_json_string(&sb, ggml_type_name(quse[q].type));
	}
	sb_putc(&sb, ']');
	sb_json_kv_uint(&sb, &first, "tensor_count", g->n_tensors);
	sb_json_kv_uint(&sb, &first, "tensor_bytes", tensor_bytes);
	sb_json_kv_uint(&sb, &first, "data_bytes", g->data_size);
	sb_json_kv_uint(&sb, &first, "file_size", g->map_size);
	sb_json_kv_uint(&sb, &first, "gguf_version", g->version);
	sb_json_kv_str(&sb, &first, "hash_kind", "metadata");
	char hashbuf[32];
	snprintf(hashbuf, sizeof(hashbuf), "%016llx", (unsigned long long)model_identity_hash(m));
	sb_json_kv_str(&sb, &first, "hash", hashbuf);

	sb_json_kv_int(&sb, &first, "n_layers", m->n_layers);
	sb_json_kv_int(&sb, &first, "n_heads", m->n_heads);
	sb_json_kv_int(&sb, &first, "n_kv_heads", m->n_kv_heads);
	sb_json_kv_int(&sb, &first, "head_dim", m->head_dim);
	sb_json_kv_int(&sb, &first, "dim", m->dim);
	sb_json_kv_int(&sb, &first, "intermediate", m->intermediate);
	sb_json_kv_int(&sb, &first, "vocab", m->vocab_size);
	sb_json_kv_int(&sb, &first, "n_ctx", m->n_ctx);
	sb_json_kv_int(&sb, &first, "rope_dim", m->rope_dim);
	sb_json_kv_double(&sb, &first, "rope_theta", (double)m->rope_theta);
	sb_json_kv_double(&sb, &first, "norm_eps", (double)m->norm_eps);
	sb_json_kv_int(&sb, &first, "sliding_window", m->sliding_window);
	sb_json_kv_bool(&sb, &first, "tie_embeddings", m->tie_embeddings);
	sb_json_kv_bool(&sb, &first, "mtp_head", mtp_probe_gguf(g) >= 0);

	const arch_info *ai = m->arch_info;
	sb_json_key(&sb, &first, "caps");
	sb_putc(&sb, '[');
	bool cap_first = true;
	append_model_cap(&sb, &cap_first, "moe", is_moe);
	append_model_cap(&sb, &cap_first, "hybrid_recurrent", is_hybrid);
	append_model_cap(&sb, &cap_first, "dense", !is_moe && !is_hybrid);
	if (ai) {
		append_model_cap(&sb, &cap_first, "mla", ai->is_mla);
		append_model_cap(&sb, &cap_first, "kda", ai->is_kda);
		append_model_cap(&sb, &cap_first, "gdn", ai->uses_gdn_sigmoid_gate);
		append_model_cap(&sb, &cap_first, "hyper_connections", ai->has_hyper_connections);
		append_model_cap(&sb, &cap_first, "shortconv", ai->hybrid_shortconv);
		append_model_cap(&sb, &cap_first, "qk_norm", ai->has_qk_norm);
		append_model_cap(&sb, &cap_first, "neox_rope", ai->uses_neox_rope);
		append_model_cap(&sb, &cap_first, "attn_output_gate", ai->has_attn_output_gate);
		append_model_cap(&sb, &cap_first, "post_norm_ple", ai->has_post_norm_ple);
		append_model_cap(&sb, &cap_first, "ngram_ple", ai->has_ngram_ple);
		append_model_cap(&sb, &cap_first, "attn_post_norm", ai->has_attn_post_norm);
		append_model_cap(&sb, &cap_first, "ffn_post_norm", ai->has_ffn_post_norm);
		append_model_cap(&sb, &cap_first, "layer_output_scale", ai->has_layer_output_scale);
		append_model_cap(&sb, &cap_first, "variable_layer_dims", ai->has_variable_layer_dims);
		append_model_cap(&sb, &cap_first, "shared_expert", ai->has_shared_expert);
		append_model_cap(&sb, &cap_first, "moe_shared_dense_ffn", ai->uses_moe_shared_dense_ffn);
		append_model_cap(&sb, &cap_first, "moe_softmax_router", ai->uses_moe_softmax_router);
		append_model_cap(&sb, &cap_first, "moe_norm_topk_prob", ai->uses_moe_norm_topk_prob);
		append_model_cap(&sb, &cap_first, "moe_raw_router", ai->uses_moe_raw_router);
		append_model_cap(&sb, &cap_first, "scale_embeddings", ai->has_scale_embeddings);
		append_model_cap(&sb, &cap_first, "norm_v_without_weight", ai->uses_norm_v_without_weight);
		append_model_cap(&sb, &cap_first, "gelu", ai->uses_gelu_activation);
		append_model_cap(&sb, &cap_first, "post_attn_norm_for_ffn",
						 ai->uses_post_attn_norm_for_ffn);
	}
	append_model_cap(&sb, &cap_first, "mtp", mtp_probe_gguf(g) >= 0);
	append_model_cap(&sb, &cap_first, "moe_stream", m->moe_stream_enabled);
	append_model_cap(&sb, &cap_first, "sliding_window", m->sliding_window > 0);
	append_model_cap(&sb, &cap_first, "qsa", m->qsa.n_heads > 0);
	append_model_cap(&sb, &cap_first, "ngram", m->ngram.n_layers > 0);
	append_model_cap(&sb, &cap_first, "tied_embeddings", m->tie_embeddings);
	sb_putc(&sb, ']');

	sb_json_key(&sb, &first, "metadata");
	emit_metadata_summary(&sb, g);
	sb_putc(&sb, '}');
	monitor_emit_builder(mon, &sb);
}

static void config_add_backend(backend **list, int *n, int max, backend *b) {
	if (!b || *n >= max)
		return;
	for (int i = 0; i < *n; i++)
		if (list[i] == b)
			return;
	list[(*n)++] = b;
}

static int context_collect_devices(const context *c, backend **devs, int max) {
	int n = 0;
	config_add_backend(devs, &n, max, c->backend);
	for (int i = 0; i < c->n_extra_backends; i++)
		config_add_backend(devs, &n, max, c->extra_backends[i]);
	for (int i = 0; i < c->m.n_layer_backends; i++)
		config_add_backend(devs, &n, max, c->m.layer_backends[i]);
	for (int i = 0; i < c->m.n_expert_parts; i++)
		config_add_backend(devs, &n, max, c->m.expert_parts[i].be);
	return n;
}

typedef struct {
	const config_hcs_device *hcs;
	const char				*name;
	char					 name_buf[BACKEND_DEVICE_NAME_MAX];
	backend					*be;
	bool					 host;
	bool					 uma;
	unsigned				 tasks;
	int						 layers_held;
	int						 experts_held;
	int						 pool;
	int						 cpu_cluster;
} monitor_logical_device;

static bool monitor_parse_cpu_cluster(const char *spec, int *cluster) {
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 idx = 0;
	if (backend_parse_device(spec, name, sizeof(name), &idx) != 0 || strcmp(name, "cpu") != 0)
		return false;
	if (cluster)
		*cluster = idx;
	return true;
}

static backend *monitor_find_backend(const context *c, const char *spec) {
	char	 name[BACKEND_DEVICE_NAME_MAX];
	int		 idx = 0;
	char	 canonical[BACKEND_DEVICE_NAME_MAX];
	backend *cands[96];
	int		 n = context_collect_devices(c, cands, (int)ARRAY_LEN(cands));
	if (backend_parse_device(spec, name, sizeof(name), &idx) != 0)
		return NULL;
	if (strcmp(name, "cpu") == 0) {
		for (int i = 0; i < n; i++)
			if (backend_has_cap(cands[i], BCAP_IS_HOST))
				return cands[i];
		return c->backend;
	}
	backend_format_device(name, idx, canonical, sizeof(canonical));
	for (int i = 0; i < n; i++) {
		if (!cands[i] || !cands[i]->name)
			continue;
		char s[BACKEND_DEVICE_NAME_MAX];
		backend_format_device(cands[i]->name, cands[i]->device_index, s, sizeof(s));
		if (strcmp(s, canonical) == 0)
			return cands[i];
	}
	return NULL;
}

static int monitor_collect_logical_devices(const context *c, const config *cfg,
										   monitor_logical_device *out, int max) {
	int n = 0;
	if (cfg && cfg->n_hcs_devices > 0) {
		for (int i = 0; i < cfg->n_hcs_devices && n < max; i++) {
			const config_hcs_device *h = &cfg->hcs_devices[i];
			monitor_logical_device	 d = {
				.hcs		  = h,
				.name		  = h->name,
				.tasks		  = h->tasks,
				.layers_held  = h->layers_held,
				.experts_held = h->experts_held,
				.pool		  = h->pool,
				.cpu_cluster  = -1,
			};
			monitor_parse_cpu_cluster(h->name, &d.cpu_cluster);
			d.be = monitor_find_backend(c, h->name);
			if (d.be) {
				d.host = backend_has_cap(d.be, BCAP_IS_HOST);
				d.uma  = backend_has_cap(d.be, BCAP_UNIFIED_MEMORY) || backend_device_uma(h->name);
			} else {
				d.host = d.cpu_cluster >= 0;
			}
			out[n++] = d;
		}
		return n;
	}
	backend *devs[64];
	int		 n_devs = context_collect_devices(c, devs, (int)ARRAY_LEN(devs));
	for (int i = 0; i < n_devs && n < max; i++) {
		backend *be = devs[i];
		if (!be)
			continue;
		char spec[BACKEND_DEVICE_NAME_MAX];
		backend_format_device(be->name ? be->name : "?", be->device_index, spec, sizeof(spec));
		monitor_logical_device d = {
			.be			 = be,
			.name		 = NULL,
			.host		 = backend_has_cap(be, BCAP_IS_HOST),
			.uma		 = backend_has_cap(be, BCAP_UNIFIED_MEMORY),
			.tasks		 = CONFIG_TASKS_ALL,
			.cpu_cluster = -1,
			.pool		 = mem_topology_pool_of(&c->topo, be),
		};
		d.name = be->name ? be->name : "?";
		snprintf(d.name_buf, sizeof(d.name_buf), "%s", spec);
		d.name = d.name_buf;
		for (int li = 0; li < c->m.n_layers; li++)
			if (model_layer_backend(&c->m, li) == be)
				d.layers_held++;
		for (int ep = 0; ep < c->m.n_expert_parts; ep++)
			if (c->m.expert_parts[ep].be == be)
				d.experts_held += c->m.expert_parts[ep].count;
		monitor_parse_cpu_cluster(spec, &d.cpu_cluster);
		out[n]		= d;
		out[n].name = out[n].name_buf;
		n++;
	}
	return n;
}

static void monitor_format_tasks(unsigned tasks, char *out, size_t cap) {
	size_t used = 0;
	out[0]		= '\0';
	if (tasks & CONFIG_TASK_PREFILL)
		used += (size_t)snprintf(out + used, cap - used, "%sprefill", used ? "," : "");
	if (tasks & CONFIG_TASK_DECODE)
		used += (size_t)snprintf(out + used, cap - used, "%sdecode", used ? "," : "");
	if (tasks & CONFIG_TASK_MTP)
		used += (size_t)snprintf(out + used, cap - used, "%smtp", used ? "," : "");
}

static void monitor_device_mem(const context *c, const monitor_logical_device *d, size_t *total,
							   size_t *avail) {
	*total = 0;
	*avail = 0;
	if (!d->be)
		return;
	int pool = mem_topology_pool_of(&c->topo, d->be);
	if (pool >= 0) {
		*total = mem_pool_total(&c->topo.pools[pool]);
		*avail = mem_pool_available(&c->topo.pools[pool]);
		return;
	}
	*total = backend_mem_total(d->be);
	*avail = backend_mem_available(d->be);
}

static void monitor_emit_pools_json(str_builder *sb, const context *c, const config *cfg,
									bool *first) {
	sb_json_key(sb, first, "pools");
	sb_putc(sb, '[');
	if (cfg && cfg->n_hcs_pools > 0) {
		for (int p = 0; p < cfg->n_hcs_pools; p++) {
			if (p)
				sb_putc(sb, ',');
			size_t total = 0, avail = 0;
			bool   have								 = false;
			char   cap_spec[BACKEND_DEVICE_NAME_MAX] = "";
			for (int i = 0; i < cfg->n_hcs_devices; i++) {
				if (cfg->hcs_devices[i].pool != p)
					continue;
				backend *be = monitor_find_backend(c, cfg->hcs_devices[i].name);
				if (!be)
					continue;
				monitor_logical_device ld = {.be = be, .name = cfg->hcs_devices[i].name};
				size_t				   t = 0, a = 0;
				monitor_device_mem(c, &ld, &t, &a);
				if (!have || t > total) {
					total = t;
					avail = a;
					have  = true;
					backend_format_device(be->name ? be->name : "?", be->device_index, cap_spec,
										  sizeof(cap_spec));
				}
			}
			bool pf = true;
			sb_putc(sb, '{');
			sb_json_kv_int(sb, &pf, "id", p);
			sb_json_kv_bool(sb, &pf, "host", cfg->hcs_pool_is_host[p]);
			sb_json_kv_str(sb, &pf, "capacity_source", cap_spec);
			sb_json_kv_uint(sb, &pf, "memory_total", total);
			sb_json_kv_uint(sb, &pf, "memory_available", avail);
			sb_json_kv_uint(sb, &pf, "memory_used", total > avail ? total - avail : 0);
			sb_json_key(sb, &pf, "members");
			sb_putc(sb, '[');
			int mfirst = 1;
			for (int i = 0; i < cfg->n_hcs_devices; i++) {
				if (cfg->hcs_devices[i].pool != p)
					continue;
				if (!mfirst)
					sb_putc(sb, ',');
				mfirst = 0;
				sb_json_string(sb, cfg->hcs_devices[i].name);
			}
			sb_putc(sb, ']');
			sb_putc(sb, '}');
		}
	} else {
		for (int p = 0; p < c->topo.n_pools; p++) {
			const mem_pool *pool = &c->topo.pools[p];
			if (p)
				sb_putc(sb, ',');
			bool pf = true;
			sb_putc(sb, '{');
			sb_json_kv_int(sb, &pf, "id", p);
			sb_json_kv_bool(sb, &pf, "host", pool->is_host);
			char cap_spec[BACKEND_DEVICE_NAME_MAX] = "";
			if (pool->capacity_source)
				backend_format_device(pool->capacity_source->name,
									  pool->capacity_source->device_index, cap_spec,
									  sizeof(cap_spec));
			sb_json_kv_str(sb, &pf, "capacity_source", cap_spec);
			sb_json_kv_uint(sb, &pf, "memory_total", mem_pool_total(pool));
			sb_json_kv_uint(sb, &pf, "memory_available", mem_pool_available(pool));
			sb_json_kv_uint(sb, &pf, "memory_used",
							mem_pool_total(pool) > mem_pool_available(pool)
								? mem_pool_total(pool) - mem_pool_available(pool)
								: 0);
			sb_json_key(sb, &pf, "members");
			sb_putc(sb, '[');
			for (int m = 0; m < pool->n_members; m++) {
				if (m)
					sb_putc(sb, ',');
				char s[BACKEND_DEVICE_NAME_MAX];
				backend_format_device(pool->members[m]->name, pool->members[m]->device_index, s,
									  sizeof(s));
				sb_json_string(sb, s);
			}
			sb_putc(sb, ']');
			sb_putc(sb, '}');
		}
	}
	sb_putc(sb, ']');
}

void monitor_emit_runtime_config(monitor *mon, const context *c, const config *cfg) {
	if (!mon || mon->fd < 0 || !c || !cfg)
		return;
	str_builder sb;
	sb_init(&sb);
	bool first = true;
	sb_puts(&sb, "{");
	sb_json_kv_str(&sb, &first, "type", "config");
	sb_json_kv_int(&sb, &first, "context_size", c->n_ctx);
	sb_json_kv_int(&sb, &first, "requested_context_size", cfg->ctx_size);
	sb_json_kv_int(&sb, &first, "max_context_size", c->m.n_ctx);
	sb_json_kv_int(&sb, &first, "max_batch", c->m.max_batch);
	sb_json_kv_int(&sb, &first, "server_slots", cfg->server_slots);
	sb_json_kv_str(&sb, &first, "kv_quant", c->kv.kv_quant == KV_QUANT_Q8_0 ? "q8_0" : "f16");
	sb_json_kv_bool(&sb, &first, "flash_attn", c->flash_attn);
	sb_json_kv_bool(&sb, &first, "mmap", c->m.use_mmap);
	sb_json_kv_str(&sb, &first, "repack", c->m.repack_config ? c->m.repack_config : "default");
	sb_json_kv_str(&sb, &first, "fuse", c->m.fuse_config ? c->m.fuse_config : "");

	sb_json_key(&sb, &first, "batch");
	bool bfirst = true;
	sb_putc(&sb, '{');
	sb_json_kv_int(&sb, &bfirst, "max_batch", c->m.max_batch);
	sb_json_kv_int(&sb, &bfirst, "server_slots", cfg->server_slots);
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "threads");
	bfirst = true;
	sb_putc(&sb, '{');
	sb_json_kv_int(&sb, &bfirst, "pool", tpool_n_threads(model_get_pool(&c->m)));
	sb_json_kv_int(&sb, &bfirst, "cpus", tpool_default_n_threads());
	sb_json_kv_int(&sb, &bfirst, "tpool_spin_us", cfg->tpool_spin_us);
	sb_json_kv_int(&sb, &bfirst, "tpool_done_spin_us", cfg->tpool_done_spin_us);
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "mtp");
	bfirst = true;
	sb_putc(&sb, '{');
	sb_json_kv_bool(&sb, &bfirst, "enabled", cfg->mtp);
	sb_json_kv_bool(&sb, &bfirst, "loaded", c->mtp != NULL);
	sb_json_kv_bool(&sb, &bfirst, "active", mtp_active(c));
	sb_json_kv_int(&sb, &bfirst, "draft", cfg->mtp_draft);
	sb_json_kv_double(&sb, &bfirst, "min_prob", cfg->mtp_min_prob);
	sb_json_kv_str(&sb, &bfirst, "model",
				   cfg->mtp_model && cfg->mtp_model[0] ? cfg->mtp_model
													   : (cfg->mtp ? cfg->model : ""));
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "guardrails");
	bfirst = true;
	sb_putc(&sb, '{');
	sb_json_kv_bool(&sb, &bfirst, "enabled", !cfg->disable_failsafes);
	sb_json_kv_bool(&sb, &bfirst, "disable_failsafes", cfg->disable_failsafes);
	sb_json_kv_uint(&sb, &bfirst, "memory_total", mem_topology_total(&c->topo));
	sb_json_kv_uint(&sb, &bfirst, "memory_available", mem_topology_available(&c->topo));
	sb_json_kv_uint(&sb, &bfirst, "kv_cache_bytes",
					model_kv_cache_bytes_quant(&c->m, c->n_ctx, c->kv.kv_quant,
											   backend_has_cap(c->backend, BCAP_KV_POS_CAP)));
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "flags");
	bfirst = true;
	sb_putc(&sb, '{');
	sb_json_kv_bool(&sb, &bfirst, "reasoning", cfg->reasoning);
	sb_json_kv_bool(&sb, &bfirst, "raw", cfg->raw);
	sb_json_kv_bool(&sb, &bfirst, "shared_weights", c->m.shares_weights);
	sb_json_kv_bool(&sb, &bfirst, "mixed_backend_mode", c->m.mixed_backend_mode);
	sb_json_kv_bool(&sb, &bfirst, "moe_stream", c->m.moe_stream_enabled);
	sb_json_kv_int(&sb, &bfirst, "moe_cache_cap", cfg->moe_cache_cap);
	sb_json_kv_int(&sb, &bfirst, "moe_pin", cfg->moe_pin);
	sb_json_kv_int(&sb, &bfirst, "ngram_cache_mb", cfg->ngram_cache_mb);
	sb_putc(&sb, '}');

	sb_json_kv_bool(&sb, &first, "hcs_enabled", cfg->hcs_enabled);
	monitor_logical_device ldevs[MONITOR_MAX_DEVICES];
	int n_ldevs = monitor_collect_logical_devices(c, cfg, ldevs, (int)ARRAY_LEN(ldevs));
	sb_json_key(&sb, &first, "devices");
	sb_putc(&sb, '[');
	for (int i = 0; i < n_ldevs; i++) {
		monitor_logical_device *d		   = &ldevs[i];
		backend				   *be		   = d->be;
		char					ident[128] = {0};
		char					desc[64]   = {0};
		char					tasks[48];
		if (be) {
			if (backend_identity(be, ident, sizeof(ident)) != OK)
				ident[0] = '\0';
			if (be->desc)
				snprintf(desc, sizeof(desc), "%s", be->desc);
		}
		monitor_format_tasks(d->tasks, tasks, sizeof(tasks));
		size_t mtotal = 0, mavail = 0;
		monitor_device_mem(c, d, &mtotal, &mavail);
		if (i)
			sb_putc(&sb, ',');
		bool dfirst = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &dfirst, "spec", d->name);
		sb_json_kv_str(&sb, &dfirst, "backend", be && be->name ? be->name : "cpu");
		sb_json_kv_str(&sb, &dfirst, "identity", ident);
		sb_json_kv_str(&sb, &dfirst, "desc", desc);
		sb_json_kv_str(&sb, &dfirst, "tasks", tasks);
		sb_json_kv_uint(&sb, &dfirst, "tasks_mask", d->tasks);
		sb_json_kv_int(&sb, &dfirst, "pool", d->pool);
		sb_json_kv_int(&sb, &dfirst, "layers_held", d->layers_held);
		sb_json_kv_int(&sb, &dfirst, "experts_held", d->experts_held);
		sb_json_kv_bool(&sb, &dfirst, "host", d->host);
		sb_json_kv_bool(&sb, &dfirst, "uma", d->uma);
		if (d->hcs) {
			sb_json_kv_int(&sb, &dfirst, "layers", d->hcs->layers);
			sb_json_kv_int(&sb, &dfirst, "experts", d->hcs->experts);
			if (d->hcs->has_priority)
				sb_json_kv_int(&sb, &dfirst, "priority", d->hcs->priority);
			if (d->hcs->has_pins)
				sb_json_kv_str(&sb, &dfirst, "pins", d->hcs->pins);
		}
		if (be)
			sb_json_kv_uint(&sb, &dfirst, "caps", be->caps);
		sb_json_kv_uint(&sb, &dfirst, "memory_total", mtotal);
		sb_json_kv_uint(&sb, &dfirst, "memory_available", mavail);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');
	monitor_emit_pools_json(&sb, c, cfg, &first);

	sb_json_key(&sb, &first, "placement");
	bfirst = true;
	sb_putc(&sb, '{');
	sb_json_key(&sb, &bfirst, "layers");
	sb_putc(&sb, '[');
	int lfirst = 1;
	for (int i = 0; i < c->m.n_layers;) {
		backend *be = model_layer_backend(&c->m, i);
		int		 j	= i + 1;
		while (j < c->m.n_layers && model_layer_backend(&c->m, j) == be)
			j++;
		if (!lfirst)
			sb_putc(&sb, ',');
		lfirst = 0;
		char spec[BACKEND_DEVICE_NAME_MAX];
		if (be)
			backend_format_device(be->name ? be->name : "?", be->device_index, spec, sizeof(spec));
		else
			snprintf(spec, sizeof(spec), "cpu");
		bool lf = true;
		sb_putc(&sb, '{');
		sb_json_kv_int(&sb, &lf, "begin", i);
		sb_json_kv_int(&sb, &lf, "end", j);
		sb_json_kv_int(&sb, &lf, "count", j - i);
		sb_json_kv_str(&sb, &lf, "backend", spec);
		sb_putc(&sb, '}');
		i = j;
	}
	sb_putc(&sb, ']');

	sb_json_key(&sb, &bfirst, "experts");
	sb_putc(&sb, '[');
	for (int i = 0; i < c->m.n_expert_parts; i++) {
		if (i)
			sb_putc(&sb, ',');
		backend *be = c->m.expert_parts[i].be;
		char	 spec[BACKEND_DEVICE_NAME_MAX];
		if (be)
			backend_format_device(be->name ? be->name : "?", be->device_index, spec, sizeof(spec));
		else
			snprintf(spec, sizeof(spec), "cpu");
		bool ef = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &ef, "backend", spec);
		sb_json_kv_int(&sb, &ef, "count", c->m.expert_parts[i].count);
		sb_json_kv_int(&sb, &ef, "priority", c->m.expert_parts[i].priority);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');

	sb_json_key(&sb, &bfirst, "prefill");
	sb_putc(&sb, '[');
	for (int i = 0; i < cfg->n_prefill_devices; i++) {
		if (i)
			sb_putc(&sb, ',');
		sb_json_string(&sb, cfg->prefill_devices[i]);
	}
	sb_putc(&sb, ']');
	sb_json_kv_bool(&sb, &bfirst, "coop_active", c->coop != NULL);
	sb_putc(&sb, '}');
	sb_putc(&sb, '}');
	monitor_emit_builder(mon, &sb);
}

static uint64_t read_rss_current(void) {
#if defined(__linux__)
	FILE *f = fopen("/proc/self/statm", "r");
	if (f) {
		unsigned long size = 0, resident = 0;
		int			  got = fscanf(f, "%lu %lu", &size, &resident);
		fclose(f);
		long page = sysconf(_SC_PAGESIZE);
		if (got == 2 && page > 0)
			return (uint64_t)resident * (uint64_t)page;
	}
#endif
	return 0;
}

static uint64_t read_rss_peak(void) {
#if defined(__linux__)
	FILE *f = fopen("/proc/self/status", "r");
	if (f) {
		char line[256];
		while (fgets(line, sizeof(line), f)) {
			if (strncmp(line, "VmHWM:", 6) == 0) {
				unsigned long long kb = 0;
				if (sscanf(line + 6, "%llu", &kb) == 1) {
					fclose(f);
					return (uint64_t)kb * 1024;
				}
			}
		}
		fclose(f);
	}
#endif
	struct rusage ru;
	if (getrusage(RUSAGE_SELF, &ru) == 0)
		return (uint64_t)ru.ru_maxrss * 1024;
	return 0;
}

static uint64_t read_mapping_rss(const void *addr) {
#if defined(__linux__)
	if (!addr)
		return 0;
	FILE *f = fopen("/proc/self/smaps", "r");
	if (!f)
		return 0;
	char			   line[512];
	unsigned long long start = 0, end = 0;
	uint64_t		   rss	  = 0;
	bool			   inside = false;
	uintptr_t		   target = (uintptr_t)addr;
	while (fgets(line, sizeof(line), f)) {
		unsigned long long a = 0, b = 0;
		if (sscanf(line, "%llx-%llx", &a, &b) == 2) {
			if (inside)
				break;
			if (target >= a && target < b) {
				inside = true;
				start  = a;
				end	   = b;
			}
			continue;
		}
		if (inside && strncmp(line, "Rss:", 4) == 0) {
			unsigned long long kb = 0;
			if (sscanf(line + 4, "%llu", &kb) == 1)
				rss += (uint64_t)kb * 1024;
		}
	}
	fclose(f);
	UNUSED(start);
	UNUSED(end);
	return rss;
#else
	UNUSED(addr);
	return 0;
#endif
}

static void atomic_max_u64(_Atomic uint64_t *target, uint64_t val) {
	uint64_t cur = atomic_load_explicit(target, memory_order_relaxed);
	while (val > cur && !atomic_compare_exchange_weak_explicit(
							target, &cur, val, memory_order_relaxed, memory_order_relaxed)) {
	}
}

static size_t context_kv_allocated_bytes(const context *c) {
	size_t total = 0;
	int	   n_dev = kvcache_device_count(&c->kv);
	for (int d = 0; d < n_dev; d++)
		total += kvcache_device_bytes(&c->kv, &c->m, d);
	if (total == 0) {
		backend *owner = c->backend ? c->backend : backend_host();
		total		   = model_kv_cache_bytes_quant(&c->m, c->n_ctx, c->kv.kv_quant,
													backend_has_cap(owner, BCAP_KV_POS_CAP));
	}
	return total;
}

static size_t context_kv_used_bytes(const context *c, size_t allocated) {
	if (c->n_ctx <= 0 || allocated == 0)
		return 0;
	int used_pos = MIN(MAX(c->kv.n_pos, 0), c->n_ctx);
	return (size_t)((double)allocated * (double)used_pos / (double)c->n_ctx);
}

static size_t backend_kv_allocated_bytes(const context *c, const backend *be) {
	size_t total = 0;
	int	   n_dev = kvcache_device_count(&c->kv);
	for (int d = 0; d < n_dev; d++) {
		if (kvcache_device_backend(&c->kv, d) == be)
			total += kvcache_device_bytes(&c->kv, &c->m, d);
	}
	if (total == 0) {
		size_t	 all   = context_kv_allocated_bytes(c);
		backend *owner = c->backend ? c->backend : backend_host();
		if (be == owner)
			return all;
	}
	return total;
}

void monitor_emit_memory(monitor *mon, const context *c, const config *cfg, const char *phase) {
	if (!mon || mon->fd < 0 || !c || !cfg)
		return;
	str_builder sb;
	sb_init(&sb);
	bool first = true;
	sb_puts(&sb, "{");
	sb_json_kv_str(&sb, &first, "type", "memory");
	sb_json_kv_str(&sb, &first, "phase", phase ? phase : "snapshot");
	sb_json_kv_uint(&sb, &first, "rss_bytes", read_rss_current());
	sb_json_kv_uint(&sb, &first, "peak_rss_bytes", read_rss_peak());

	monitor_logical_device ldevs[MONITOR_MAX_DEVICES];
	int n_ldevs = monitor_collect_logical_devices(c, cfg, ldevs, (int)ARRAY_LEN(ldevs));

	size_t	 kv_alloc  = context_kv_allocated_bytes(c);
	size_t	 kv_used   = context_kv_used_bytes(c, kv_alloc);
	uint64_t vram_used = 0;
	backend *seen_gpu[32];
	int		 n_seen_gpu = 0;
	for (int i = 0; i < n_ldevs; i++) {
		backend *be = ldevs[i].be;
		if (!be || ldevs[i].host || ldevs[i].uma || backend_has_cap(be, BCAP_IS_HOST) ||
			backend_has_cap(be, BCAP_UNIFIED_MEMORY))
			continue;
		bool dup = false;
		for (int s = 0; s < n_seen_gpu; s++)
			if (seen_gpu[s] == be) {
				dup = true;
				break;
			}
		if (dup)
			continue;
		if (n_seen_gpu < (int)ARRAY_LEN(seen_gpu))
			seen_gpu[n_seen_gpu++] = be;
		size_t total = backend_mem_total(be);
		size_t avail = backend_mem_available(be);
		if (total > avail)
			vram_used += (uint64_t)(total - avail);
	}
	atomic_max_u64(&mon->peak_vram_bytes, vram_used);
	sb_json_kv_bool(&sb, &first, "has_accelerator", n_seen_gpu > 0);
	sb_json_kv_uint(&sb, &first, "vram_bytes", vram_used);
	sb_json_kv_uint(&sb, &first, "peak_vram_bytes",
					atomic_load_explicit(&mon->peak_vram_bytes, memory_order_relaxed));

	sb_json_key(&sb, &first, "weights");
	bool wf = true;
	sb_putc(&sb, '{');
	mem_store_summary store = {0};
	mem_store_summary_get(c->m.mem_store, &store);
	sb_json_kv_uint(&sb, &wf, "accounted_bytes", mem_account_bytes(MEM_ALLOC_WEIGHTS));
	sb_json_kv_uint(&sb, &wf, "non_expert_bytes", c->m.mem_non_expert_bytes);
	sb_json_kv_uint(&sb, &wf, "per_expert_bytes", c->m.mem_per_expert_bytes);
	sb_json_kv_uint(&sb, &wf, "shared_bytes", store.bytes);
	sb_json_kv_int(&sb, &wf, "store_covered", store.covered);
	sb_json_kv_int(&sb, &wf, "store_total", store.total);
	sb_json_kv_bool(&sb, &wf, "mmap", c->m.use_mmap);
	sb_json_kv_uint(&sb, &wf, "mmap_file_bytes", c->m.gctx.map_size);
	sb_json_kv_uint(&sb, &wf, "mmap_resident_bytes", read_mapping_rss(c->m.gctx.map));
	sb_json_kv_uint(&sb, &wf, "page_cache_bytes", read_mapping_rss(c->m.gctx.map));
	sb_json_key(&sb, &wf, "devices");
	sb_putc(&sb, '[');
	for (int i = 0; i < n_ldevs; i++) {
		monitor_logical_device *d  = &ldevs[i];
		backend				   *be = d->be;
		if (i)
			sb_putc(&sb, ',');
		bool df = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &df, "spec", d->name);
		sb_json_kv_int(&sb, &df, "pool", d->pool);
		sb_json_kv_uint(&sb, &df, "bytes", be ? model_device_weight_bytes(&c->m, be) : 0);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "kv_cache");
	bool kf = true;
	sb_putc(&sb, '{');
	sb_json_kv_str(&sb, &kf, "quant", c->kv.kv_quant == KV_QUANT_Q8_0 ? "q8_0" : "f16");
	sb_json_kv_uint(&sb, &kf, "allocated_bytes", kv_alloc);
	sb_json_kv_uint(&sb, &kf, "used_bytes", kv_used);
	sb_json_kv_int(&sb, &kf, "n_pos", c->kv.n_pos);
	sb_json_kv_int(&sb, &kf, "n_ctx", c->n_ctx);
	sb_json_kv_double(&sb, &kf, "fill_pct",
					  c->n_ctx > 0 ? 100.0 * (double)c->kv.n_pos / (double)c->n_ctx : 0.0);
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "scratch");
	bool sf = true;
	sb_putc(&sb, '{');
	size_t lane_w = 0, lane_kv = 0, lane_scratch = 0;
	coop_memory_usage(c->coop, &lane_w, &lane_kv, &lane_scratch);
	size_t primary_scratch = batch_scratch_bytes(c->scratch.bs);
	sb_json_kv_uint(&sb, &sf, "primary_bytes", primary_scratch);
	sb_json_kv_uint(&sb, &sf, "coop_bytes", lane_scratch);
	sb_json_kv_uint(&sb, &sf, "total_bytes", primary_scratch + lane_scratch);
	sb_json_kv_uint(&sb, &sf, "coop_weights_bytes", lane_w);
	sb_json_kv_uint(&sb, &sf, "coop_kv_bytes", lane_kv);
	sb_json_kv_uint(&sb, &sf, "accounted_other_bytes", mem_account_bytes(MEM_ALLOC_OTHER));
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "expert_cache");
	bool ef = true;
	sb_putc(&sb, '{');
	moe_stats_summary ms;
	moe_stream_summarize(&c->m, &ms);
	sb_json_kv_bool(&sb, &ef, "enabled", c->m.moe_stream_enabled);
	sb_json_kv_bool(&sb, &ef, "has_moe", ms.has_moe);
	sb_json_kv_double(&sb, &ef, "hit_rate", ms.hit_rate);
	sb_json_kv_double(&sb, &ef, "pin_rate", ms.pin_rate);
	sb_json_kv_double(&sb, &ef, "lru_rate", ms.lru_rate);
	sb_json_kv_uint(&sb, &ef, "cache_misses", ms.cache_misses);
	sb_json_kv_uint(&sb, &ef, "direct_io_ok", ms.direct_io_ok);
	sb_json_kv_uint(&sb, &ef, "direct_io_fallback", ms.direct_io_fallback);
	sb_json_kv_int(&sb, &ef, "n_experts", c->m.moe.n_experts);
	sb_json_kv_uint(&sb, &ef, "per_expert_bytes", c->m.mem_per_expert_bytes);
	sb_putc(&sb, '}');

	sb_json_key(&sb, &first, "devices");
	sb_putc(&sb, '[');
	for (int i = 0; i < n_ldevs; i++) {
		monitor_logical_device *d	  = &ldevs[i];
		backend				   *be	  = d->be;
		size_t					total = 0, avail = 0;
		monitor_device_mem(c, d, &total, &avail);
		size_t used			= total > avail ? total - avail : 0;
		size_t dev_kv_alloc = be ? backend_kv_allocated_bytes(c, be) : 0;
		size_t dev_kv_used	= context_kv_used_bytes(c, dev_kv_alloc);
		char   tasks[48];
		monitor_format_tasks(d->tasks, tasks, sizeof(tasks));
		if (i)
			sb_putc(&sb, ',');
		bool df = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &df, "spec", d->name);
		sb_json_kv_str(&sb, &df, "backend", be && be->name ? be->name : "cpu");
		sb_json_kv_str(&sb, &df, "tasks", tasks);
		sb_json_kv_int(&sb, &df, "pool", d->pool);
		sb_json_kv_int(&sb, &df, "layers_held", d->layers_held);
		sb_json_kv_int(&sb, &df, "experts_held", d->experts_held);
		sb_json_kv_bool(&sb, &df, "host", d->host);
		sb_json_kv_bool(&sb, &df, "uma", d->uma);
		sb_json_kv_uint(&sb, &df, "memory_total", total);
		sb_json_kv_uint(&sb, &df, "memory_available", avail);
		sb_json_kv_uint(&sb, &df, "memory_used", used);
		sb_json_kv_uint(&sb, &df, "weights_bytes", be ? model_device_weight_bytes(&c->m, be) : 0);
		sb_json_kv_uint(&sb, &df, "kv_allocated_bytes", dev_kv_alloc);
		sb_json_kv_uint(&sb, &df, "kv_used_bytes", dev_kv_used);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');
	monitor_emit_pools_json(&sb, c, cfg, &first);
	sb_putc(&sb, '}');
	monitor_emit_builder(mon, &sb);
}

void monitor_emit_cache(monitor *mon, const context *c, const char *phase) {
	if (!mon || mon->fd < 0 || !c)
		return;
	str_builder sb;
	sb_init(&sb);
	bool first = true;
	sb_puts(&sb, "{");
	sb_json_kv_str(&sb, &first, "type", "cache");
	sb_json_kv_str(&sb, &first, "phase", phase ? phase : "snapshot");
	sb_json_kv_uint(&sb, &first, "session", c->monitor_session);
	sb_json_kv_uint(&sb, &first, "request", c->monitor_request);
	sb_json_kv_int(&sb, &first, "slot", c->monitor_slot);
	sb_json_kv_int(&sb, &first, "n_pos", c->kv.n_pos);
	sb_json_kv_int(&sb, &first, "n_ctx", c->n_ctx);
	double fill = c->n_ctx > 0 ? 100.0 * (double)c->kv.n_pos / (double)c->n_ctx : 0.0;
	sb_json_kv_double(&sb, &first, "fill_pct", fill);
	size_t kv_alloc = context_kv_allocated_bytes(c);
	size_t kv_used	= context_kv_used_bytes(c, kv_alloc);
	sb_json_kv_uint(&sb, &first, "allocated_bytes", kv_alloc);
	sb_json_kv_uint(&sb, &first, "used_bytes", kv_used);
	sb_json_kv_str(&sb, &first, "kv_quant", c->kv.kv_quant == KV_QUANT_Q8_0 ? "q8_0" : "f16");
	sb_json_kv_int(&sb, &first, "prompt_tokens", c->last_prompt_tokens);
	sb_json_kv_int(&sb, &first, "prompt_cached", c->last_prompt_cached);
	sb_json_kv_uint(&sb, &first, "reused_tokens", c->cache_reused_tokens);
	sb_json_kv_uint(&sb, &first, "hits", c->cache_hits);
	sb_json_kv_uint(&sb, &first, "misses", c->cache_misses);
	sb_json_kv_uint(&sb, &first, "evicted_tokens", c->cache_evicted_tokens);
	sb_json_kv_uint(&sb, &first, "rewinds", c->cache_rewinds);
	sb_json_kv_uint(&sb, &first, "shifts", c->cache_shifts);
	sb_json_kv_uint(&sb, &first, "compactions", c->cache_shifts);
	sb_json_kv_uint(&sb, &first, "shift_chunks", c->cache_shift_chunks);
	sb_json_kv_uint(&sb, &first, "shift_tokens", c->cache_shift_tokens);

	backend *devs[64];
	int		 n_devs = context_collect_devices(c, devs, (int)ARRAY_LEN(devs));
	sb_json_key(&sb, &first, "devices");
	sb_putc(&sb, '[');
	for (int i = 0; i < n_devs; i++) {
		backend *be = devs[i];
		char	 spec[BACKEND_DEVICE_NAME_MAX];
		backend_format_device(be->name ? be->name : "?", be->device_index, spec, sizeof(spec));
		size_t dev_alloc = backend_kv_allocated_bytes(c, be);
		size_t dev_used	 = context_kv_used_bytes(c, dev_alloc);
		if (i)
			sb_putc(&sb, ',');
		bool df = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &df, "spec", spec);
		sb_json_kv_uint(&sb, &df, "allocated_bytes", dev_alloc);
		sb_json_kv_uint(&sb, &df, "used_bytes", dev_used);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');
	sb_putc(&sb, '}');
	monitor_emit_builder(mon, &sb);
}

typedef struct {
	char	 spec[MONITOR_DEVICE_NAME_MAX];
	char	 tasks[48];
	char	 ident[128];
	bool	 host;
	bool	 uma;
	int		 pool;
	int		 layers_held;
	int		 experts_held;
	uint64_t total_busy;
	uint64_t total_calls;
	uint64_t window_busy;
	uint64_t window_ns;
	double	 busy_pct;
	size_t	 total_mem;
	size_t	 avail_mem;
} monitor_device_stat_row;

void monitor_emit_device_stats(monitor *mon, const context *c, const char *phase) {
	if (!mon || mon->fd < 0 || !c)
		return;
	const config		  *cfg = config_get();
	monitor_logical_device ldevs[MONITOR_MAX_DEVICES];
	int n_ldevs = monitor_collect_logical_devices(c, cfg, ldevs, (int)ARRAY_LEN(ldevs));
	monitor_device_stat_row rows[MONITOR_MAX_DEVICES];
	uint64_t				now_ns = time_ns();
	pthread_mutex_lock(&mon->mtx);
	for (int i = 0; i < n_ldevs; i++) {
		monitor_logical_device	*d	 = &ldevs[i];
		monitor_device_stat_row *row = &rows[i];
		memset(row, 0, sizeof(*row));
		snprintf(row->spec, sizeof(row->spec), "%s", d->name);
		monitor_format_tasks(d->tasks, row->tasks, sizeof(row->tasks));
		row->host		  = d->host;
		row->uma		  = d->uma;
		row->pool		  = d->pool;
		row->layers_held  = d->layers_held;
		row->experts_held = d->experts_held;
		if (d->be && backend_identity(d->be, row->ident, sizeof(row->ident)) != OK)
			row->ident[0] = '\0';
		uint64_t total_busy = 0, total_calls = 0;
		if (d->cpu_cluster >= 0 && d->be) {
			tpool *pool = backend_get_pool(d->be);
			if (!pool)
				pool = model_get_pool(&c->m);
			uint64_t cluster_busy[CONFIG_MAX_CPU_CLUSTERS]	= {0};
			uint64_t cluster_calls[CONFIG_MAX_CPU_CLUSTERS] = {0};
			tpool_busy_by_cluster(pool, cluster_busy, cluster_calls, CONFIG_MAX_CPU_CLUSTERS);
			if (d->cpu_cluster < CONFIG_MAX_CPU_CLUSTERS) {
				total_busy	= cluster_busy[d->cpu_cluster];
				total_calls = cluster_calls[d->cpu_cluster];
			}
		} else if (d->be) {
			total_busy	= atomic_load_explicit(&d->be->busy_ns, memory_order_relaxed);
			total_calls = atomic_load_explicit(&d->be->busy_calls, memory_order_relaxed);
		}
		row->total_busy			 = total_busy;
		row->total_calls		 = total_calls;
		monitor_device_sample *s = NULL;
		for (int k = 0; k < MONITOR_MAX_DEVICES; k++) {
			if (mon->dev_samples[k].name[0] == '\0') {
				snprintf(mon->dev_samples[k].name, sizeof(mon->dev_samples[k].name), "%s",
						 row->spec);
				s = &mon->dev_samples[k];
				break;
			}
			if (strcmp(mon->dev_samples[k].name, row->spec) == 0) {
				s = &mon->dev_samples[k];
				break;
			}
		}
		uint64_t prev_busy = 0, prev_ns = 0;
		if (s) {
			prev_busy  = s->busy_ns;
			prev_ns	   = s->time_ns;
			s->busy_ns = total_busy;
			s->time_ns = now_ns;
		}
		row->window_ns	 = prev_ns && now_ns > prev_ns ? now_ns - prev_ns : 0;
		row->window_busy = total_busy >= prev_busy ? total_busy - prev_busy : 0;
		row->busy_pct =
			row->window_ns > 0 ? 100.0 * (double)row->window_busy / (double)row->window_ns : 0.0;
		if (row->busy_pct > 100.0)
			row->busy_pct = 100.0;
		monitor_device_mem(c, d, &row->total_mem, &row->avail_mem);
	}
	pthread_mutex_unlock(&mon->mtx);
	str_builder sb;
	sb_init(&sb);
	bool first = true;
	sb_puts(&sb, "{");
	sb_json_kv_str(&sb, &first, "type", "device_stats");
	sb_json_kv_str(&sb, &first, "phase", phase ? phase : "snapshot");
	sb_json_kv_uint(&sb, &first, "ts_ms", time_ms());
	sb_json_key(&sb, &first, "devices");
	sb_putc(&sb, '[');
	for (int i = 0; i < n_ldevs; i++) {
		monitor_device_stat_row *row = &rows[i];
		size_t used_mem = row->total_mem > row->avail_mem ? row->total_mem - row->avail_mem : 0;
		if (i)
			sb_putc(&sb, ',');
		bool df = true;
		sb_putc(&sb, '{');
		sb_json_kv_str(&sb, &df, "spec", row->spec);
		sb_json_kv_str(&sb, &df, "identity", row->ident);
		sb_json_kv_str(&sb, &df, "tasks", row->tasks);
		sb_json_kv_int(&sb, &df, "pool", row->pool);
		sb_json_kv_int(&sb, &df, "layers_held", row->layers_held);
		sb_json_kv_int(&sb, &df, "experts_held", row->experts_held);
		sb_json_kv_bool(&sb, &df, "host", row->host);
		sb_json_kv_bool(&sb, &df, "uma", row->uma);
		sb_json_kv_double(&sb, &df, "busy_pct", row->busy_pct);
		sb_json_kv_uint(&sb, &df, "busy_ms", row->window_busy / 1000000ull);
		sb_json_kv_uint(&sb, &df, "window_ms", row->window_ns / 1000000ull);
		sb_json_kv_uint(&sb, &df, "busy_total_ms", row->total_busy / 1000000ull);
		sb_json_kv_uint(&sb, &df, "calls", row->total_calls);
		sb_json_kv_uint(&sb, &df, "memory_total", row->total_mem);
		sb_json_kv_uint(&sb, &df, "memory_available", row->avail_mem);
		sb_json_kv_uint(&sb, &df, "memory_used", used_mem);
		sb_putc(&sb, '}');
	}
	sb_putc(&sb, ']');
	monitor_emit_pools_json(&sb, c, cfg, &first);
	sb_putc(&sb, '}');
	monitor_emit_builder(mon, &sb);
}

void monitor_emit_load_phase_backend(monitor *mon, const char *backend_name) {
	char esc[256];
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"backend_init\",\"backend\":\"%s\"}",
				 json_escape_str(backend_name ? backend_name : "auto", esc, sizeof(esc)));
}

void monitor_emit_load_phase_model_start(monitor *mon, const char *model_path) {
	char esc[1024];
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"model_load_start\",\"path\":\"%s\"}",
				 json_escape_str(model_path, esc, sizeof(esc)));
}

void monitor_emit_load_phase_model_done(monitor *mon, uint64_t ms, int n_layers, int dim,
										int vocab_size) {
	monitor_emit(mon,
				 "{\"type\":\"load\",\"phase\":\"model_load_done\",\"ms\":%llu,\"layers\":%d,"
				 "\"dim\":%d,\"vocab\":%d}",
				 (unsigned long long)ms, n_layers, dim, vocab_size);
}

void monitor_emit_load_phase_model_failed(monitor *mon, status_code err) {
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"model_load_failed\",\"error\":%d}", err);
}

void monitor_emit_load_readahead_done(monitor *mon, uint64_t ms) {
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"dense_readahead_done\",\"ms\":%llu}",
				 (unsigned long long)ms);
}

void monitor_emit_load_weights_progress(monitor *mon, int layer, int n_layers, double pct) {
	monitor_emit(mon,
				 "{\"type\":\"load\",\"phase\":\"loading_weights\","
				 "\"layer\":%d,\"n_layers\":%d,\"pct\":%.1f}",
				 layer, n_layers, pct);
}

void monitor_emit_load_prefetch_mmap(monitor *mon, const char *path) {
	char esc[1024];
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"prefetch_mmap\",\"path\":\"%s\"}",
				 json_escape_str(path, esc, sizeof(esc)));
}

void monitor_emit_load_prefetch_done(monitor *mon, uint64_t ms) {
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"prefetch_done\",\"ms\":%llu}",
				 (unsigned long long)ms);
}

void monitor_emit_load_upload_start(monitor *mon) {
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"upload_weights_start\"}");
}

void monitor_emit_load_upload_done(monitor *mon, uint64_t ms) {
	monitor_emit(mon, "{\"type\":\"load\",\"phase\":\"upload_weights_done\",\"ms\":%llu}",
				 (unsigned long long)ms);
}

void monitor_emit_load_pin_copy_start(monitor *mon, int n_experts, int n_workers) {
	monitor_emit(mon,
				 "{\"type\":\"load\",\"phase\":\"pin_copy_start\","
				 "\"n_experts\":%d,\"n_workers\":%d}",
				 n_experts, n_workers);
}

void monitor_emit_load_pin_copy_done(monitor *mon, int n_experts, double mb, uint64_t ms) {
	monitor_emit(mon,
				 "{\"type\":\"load\",\"phase\":\"pin_copy_done\","
				 "\"n_experts\":%d,\"mb\":%.1f,\"ms\":%llu}",
				 n_experts, mb, (unsigned long long)ms);
}

void monitor_emit_start(monitor *mon, uint64_t session, uint64_t request, const char *kind,
						const char *label, int slot, uint64_t session_key, const char *arch_name,
						int n_layers, int dim, int n_ctx, int vocab_size, int is_moe, int n_experts,
						int n_experts_used) {
	monitor_poll(mon);
	char esc[256], kesc[32], lesc[96];
	monitor_emit(mon,
				 "{\"type\":\"start\",\"session\":%llu,\"request\":%llu,"
				 "\"kind\":\"%s\",\"label\":\"%s\",\"slot\":%d,"
				 "\"session_key\":\"%016llx\","
				 "\"arch\":\"%s\",\"n_layers\":%d,\"dim\":%d,\"n_ctx\":%d,"
				 "\"vocab\":%d,\"is_moe\":%d,\"n_experts\":%d,\"topk\":%d}",
				 (unsigned long long)session, (unsigned long long)request,
				 json_escape_str(kind ? kind : "unknown", kesc, sizeof(kesc)),
				 json_escape_str(label ? label : "", lesc, sizeof(lesc)), slot,
				 (unsigned long long)session_key,
				 json_escape_str(arch_name ? arch_name : "?", esc, sizeof(esc)), n_layers, dim,
				 n_ctx, vocab_size, is_moe, n_experts, n_experts_used);
}

void monitor_emit_prefill(monitor *mon, uint64_t session, uint64_t request, int n_tokens,
						  uint64_t ms, double tps) {
	monitor_emit(mon,
				 "{\"type\":\"prefill\",\"session\":%llu,\"request\":%llu,"
				 "\"n_tokens\":%d,\"ms\":%llu,\"tps\":%.2f}",
				 (unsigned long long)session, (unsigned long long)request, n_tokens,
				 (unsigned long long)ms, tps);
}

void monitor_begin_phase(monitor_layer_tracker *t, const char *phase, int token_idx,
						 int phase_tokens) {
	int phase_changed = (t->phase == NULL) || (strcmp(t->phase, phase) != 0);
	t->phase		  = phase;
	if (phase_changed) {
		t->phase_cumulative_start_us = time_us();
		t->phase_cumulative_tokens	 = phase_tokens;
	}
	t->token_idx	  = token_idx;
	t->phase_tokens	  = phase_tokens;
	t->phase_start_us = time_us();
}

void monitor_record_layer_event(monitor *mon, uint64_t session, uint64_t request,
								monitor_layer_tracker *t, int layer_idx, int n_layers,
								int tokens_done, const moe_stats_summary *moe) {
	if (!monitor_has_clients(mon))
		return;
	uint64_t now = time_ms();
	if (layer_idx < n_layers && now - t->last_send_ms < 50)
		return;
	t->last_send_ms = now;
	double pct		= n_layers > 0 ? (100.0 * (double)layer_idx / (double)n_layers) : 0.0;
	double live_tps = 0.0;
	if (t->phase_start_us > 0) {
		uint64_t elapsed_us = time_us() - t->phase_start_us;
		if (elapsed_us > 0)
			live_tps = 1.0e6 / (double)elapsed_us;
	}
	double cumulative_tps = 0.0;
	if (t->phase_cumulative_start_us > 0) {
		uint64_t cumulative_us = time_us() - t->phase_cumulative_start_us;
		if (cumulative_us > 0) {
			double effective_tokens = (double)t->phase_cumulative_tokens;
			if (strcmp(t->phase, "decode") == 0) {
				effective_tokens = (double)t->token_idx + ((double)layer_idx / (double)n_layers);
			}
			cumulative_tps = effective_tokens * 1.0e6 / (double)cumulative_us;
		}
	}
	char moe_json[160];
	append_moe_json(moe_json, sizeof(moe_json), moe);
	monitor_send(mon,
				 "{\"type\":\"layer\",\"session\":%llu,\"request\":%llu,"
				 "\"phase\":\"%s\",\"token_idx\":%d,\"n_tokens\":%d,\""
				 "tokens_done\":%d,\"layer\":%d,\"n_layers\":%d,\"pct\":%.1f,\"tps\":%.2f,"
				 "\"cumulative_tps\":%.2f%s}",
				 (unsigned long long)session, (unsigned long long)request, t->phase, t->token_idx,
				 t->phase_tokens, tokens_done, layer_idx, n_layers, pct, live_tps, cumulative_tps,
				 moe_json);
	monitor_poll(mon);
}

void monitor_emit_token(monitor *mon, uint64_t session, uint64_t request, int token_idx,
						int32_t token_id, int pos, const char *piece, int piece_len) {
	char escaped[512];
	json_escape_buf(piece, (size_t)piece_len, escaped, sizeof(escaped));
	monitor_send(mon,
				 "{\"type\":\"token\",\"session\":%llu,\"request\":%llu,"
				 "\"token_idx\":%d,\"token_id\":%d,\"pos\":%d,\"text\":\"%s\"}",
				 (unsigned long long)session, (unsigned long long)request, token_idx, (int)token_id,
				 pos, escaped);
}

void monitor_emit_end(monitor *mon, uint64_t session, uint64_t request, int tokens_generated,
					  double pp_tps, double tg_tps, double ttft_ms, const moe_stats_summary *moe) {
	char moe_json[160];
	char moe_io[96];
	append_moe_json(moe_json, sizeof(moe_json), moe);
	append_moe_io_json(moe_io, sizeof(moe_io), moe);
	monitor_send(mon,
				 "{\"type\":\"end\",\"session\":%llu,\"request\":%llu,"
				 "\"tokens_generated\":%d,\"pp_tps\":%.2f,\"tg_tps\":%.2f,"
				 "\"ttft_ms\":%.2f%s%s}",
				 (unsigned long long)session, (unsigned long long)request, tokens_generated, pp_tps,
				 tg_tps, ttft_ms, moe_json, moe_io);
}

void monitor_emit_moe_experts(monitor *mon, uint64_t session, uint64_t request, int layer,
							  int token_idx, const int32_t *expert_ids, const float *weights,
							  int K) {
	if (!monitor_maybe_emit())
		return;
	if (!monitor_has_clients(mon))
		return;

	char buf[512];
	int	 n = 0;
	n += snprintf(buf + n, sizeof(buf) - n,
				  "{\"type\":\"moe_experts\",\"session\":%llu,\"request\":%llu,"
				  "\"layer\":%d,\"token_idx\":%d,\"experts\":[",
				  (unsigned long long)session, (unsigned long long)request, layer, token_idx);
	for (int k = 0; k < K && n < (int)sizeof(buf) - 64; k++)
		n += snprintf(buf + n, sizeof(buf) - n, "%s%d", k ? "," : "", expert_ids[k]);
	n += snprintf(buf + n, sizeof(buf) - n, "],\"weights\":[");
	for (int k = 0; k < K && n < (int)sizeof(buf) - 64; k++)
		n += snprintf(buf + n, sizeof(buf) - n, "%s%.4f", k ? "," : "", weights[k]);
	snprintf(buf + n, sizeof(buf) - n, "]}\n");
	monitor_send(mon, "%s", buf);
}

void monitor_emit_request(monitor *mon, const monitor_request_event *ev) {
	if (!mon || mon->fd < 0 || !ev)
		return;
	char phase_buf[32], mode_buf[32], endpoint[96], stop[32];
	monitor_send(mon,
				 "{\"type\":\"request\",\"session\":%llu,\"request\":%llu,"
				 "\"phase\":\"%s\",\"mode\":\"%s\",\"endpoint\":\"%s\","
				 "\"stream\":%s,\"stop_reason\":\"%s\","
				 "\"prompt_tokens\":%d,\"completion_tokens\":%d,\"prompt_cached\":%d,"
				 "\"total_ms\":%llu,\"ttft_ms\":%.2f}",
				 (unsigned long long)ev->session, (unsigned long long)ev->request,
				 json_escape_str(ev->phase ? ev->phase : "unknown", phase_buf, sizeof(phase_buf)),
				 json_escape_str(ev->mode ? ev->mode : "unknown", mode_buf, sizeof(mode_buf)),
				 json_escape_str(ev->endpoint ? ev->endpoint : "", endpoint, sizeof(endpoint)),
				 ev->stream ? "true" : "false",
				 json_escape_str(ev->stop_reason ? ev->stop_reason : "", stop, sizeof(stop)),
				 ev->prompt_tokens, ev->completion_tokens, ev->prompt_cached,
				 (unsigned long long)ev->total_ms, ev->ttft_ms);
}

void monitor_emit_phase(monitor *mon, uint64_t session, uint64_t request, const char *phase,
						const char *state, uint64_t ms, int tokens) {
	if (!mon || mon->fd < 0)
		return;
	if (phase && (strcmp(phase, "sampling") == 0 || strcmp(phase, "detokenize") == 0) &&
		!monitor_has_clients(mon))
		return;
	monitor_send(mon,
				 "{\"type\":\"phase\",\"session\":%llu,\"request\":%llu,"
				 "\"phase\":\"%s\",\"state\":\"%s\",\"ms\":%llu,\"tokens\":%d}",
				 (unsigned long long)session, (unsigned long long)request,
				 phase && *phase ? phase : "unknown", state && *state ? state : "unknown",
				 (unsigned long long)ms, tokens);
}

void monitor_emit_metrics(monitor *mon, uint64_t session, uint64_t request, const char *phase,
						  const monitor_metrics *m) {
	if (!mon || mon->fd < 0 || !m)
		return;
	monitor_send(mon,
				 "{\"type\":\"metrics\",\"session\":%llu,\"request\":%llu,"
				 "\"phase\":\"%s\",\"ttft_ms\":%.3f,\"total_ms\":%.3f,"
				 "\"prefill_ms\":%.3f,\"prefill_tps\":%.3f,"
				 "\"decode_ms\":%.3f,\"decode_tps\":%.3f,"
				 "\"itl_p50_ms\":%.3f,\"itl_p95_ms\":%.3f,\"itl_p99_ms\":%.3f,"
				 "\"tokens_per_sec\":%.3f,"
				 "\"prompt_tokens\":%d,\"completion_tokens\":%d,\"prompt_cached\":%d}",
				 (unsigned long long)session, (unsigned long long)request,
				 phase && *phase ? phase : "unknown", m->ttft_ms, m->total_ms, m->prefill_ms,
				 m->prefill_tps, m->decode_ms, m->decode_tps, m->itl_p50_ms, m->itl_p95_ms,
				 m->itl_p99_ms, m->tokens_per_sec, m->prompt_tokens, m->completion_tokens,
				 m->prompt_cached);
}
