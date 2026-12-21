#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "monitor.h"
#include "json.h"
#include "log.h"
#include "profile.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void monitor_reset(monitor *mon) {
	memset(mon, 0, sizeof(*mon));
	mon->fd = -1;
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++)
		mon->clients[i] = -1;
	pthread_mutex_init(&mon->mtx, NULL);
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
	atomic_fetch_add_explicit(&g_monitors_listening, 1, memory_order_relaxed);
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
			if (mon->clients[i] < 0) {
				slot = i;
				break;
			}
		}
		if (slot < 0) {
			close(cfd);
			break;
		}
		mon->clients[slot] = cfd;
		atomic_fetch_add_explicit(&mon->n_clients, 1, memory_order_relaxed);
	}
	pthread_mutex_unlock(&mon->mtx);
}

void monitor_send(monitor *mon, const char *json_fmt, ...) {
	if (!mon || mon->fd < 0 || atomic_load_explicit(&mon->n_clients, memory_order_relaxed) <= 0)
		return;

	char	buf[4096];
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

	pthread_mutex_lock(&mon->mtx);
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
		int fd = mon->clients[i];
		if (fd < 0)
			continue;
		ssize_t w = monitor_write(fd, buf, (size_t)n);
		if (w < 0 && (errno == EPIPE || errno == ECONNRESET || errno == EBADF || errno == EAGAIN ||
					  errno == EWOULDBLOCK)) {
			if (mon->clients[i] == fd) {
				close(mon->clients[i]);
				mon->clients[i] = -1;
				atomic_fetch_sub_explicit(&mon->n_clients, 1, memory_order_relaxed);
			}
		}
	}
	pthread_mutex_unlock(&mon->mtx);
}

void monitor_free(monitor *mon) {
	if (!mon)
		return;
	pthread_mutex_lock(&mon->mtx);
	for (int i = 0; i < MONITOR_MAX_CLIENTS; i++) {
		if (mon->clients[i] >= 0) {
			close(mon->clients[i]);
			mon->clients[i] = -1;
		}
	}
	if (mon->fd >= 0) {
		close(mon->fd);
		mon->fd = -1;
		atomic_fetch_sub_explicit(&g_monitors_listening, 1, memory_order_relaxed);
	}
	atomic_store_explicit(&mon->n_clients, 0, memory_order_relaxed);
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

void monitor_emit_start(monitor *mon, const char *arch_name, int n_layers, int dim, int n_ctx,
						int vocab_size, int is_moe, int n_experts, int n_experts_used) {
	monitor_poll(mon);
	char esc[256];
	monitor_emit(mon,
				 "{\"type\":\"start\",\"arch\":\"%s\",\"n_layers\":%d,\"dim\":%d,\"n_ctx\":%d,"
				 "\"vocab\":%d,\"is_moe\":%d,\"n_experts\":%d,\"topk\":%d}",
				 json_escape_str(arch_name ? arch_name : "?", esc, sizeof(esc)), n_layers, dim,
				 n_ctx, vocab_size, is_moe, n_experts, n_experts_used);
}

void monitor_emit_prefill(monitor *mon, int n_tokens, uint64_t ms, double tps) {
	monitor_emit(mon, "{\"type\":\"prefill\",\"n_tokens\":%d,\"ms\":%llu,\"tps\":%.2f}", n_tokens,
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

void monitor_record_layer_event(monitor *mon, monitor_layer_tracker *t, int layer_idx, int n_layers,
								int tokens_done, const moe_stats_summary *moe) {
	if (!monitor_active(mon))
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
				 "{\"type\":\"layer\",\"phase\":\"%s\",\"token_idx\":%d,\"n_tokens\":%d,\""
				 "tokens_done\":%d,\"layer\":%d,\"n_layers\":%d,\"pct\":%.1f,\"tps\":%.2f,\""
				 "cumulative_tps\":%.2f%s}",
				 t->phase, t->token_idx, t->phase_tokens, tokens_done, layer_idx, n_layers, pct,
				 live_tps, cumulative_tps, moe_json);
	monitor_poll(mon);
}

void monitor_emit_token(monitor *mon, int token_idx, int32_t token_id, int pos, const char *piece,
						int piece_len) {
	char escaped[512];
	json_escape_buf(piece, (size_t)piece_len, escaped, sizeof(escaped));
	monitor_send(mon,
				 "{\"type\":\"token\",\"token_idx\":%d,\"token_id\":%d,\"pos\":%d,"
				 "\"text\":\"%s\"}",
				 token_idx, (int)token_id, pos, escaped);
}

void monitor_emit_end(monitor *mon, int tokens_generated, double pp_tps, double tg_tps,
					  double ttft_ms, const moe_stats_summary *moe) {
	char moe_json[160];
	char moe_io[96];
	append_moe_json(moe_json, sizeof(moe_json), moe);
	append_moe_io_json(moe_io, sizeof(moe_io), moe);
	monitor_send(mon,
				 "{\"type\":\"end\",\"tokens_generated\":%d,\"pp_tps\":%.2f,\"tg_tps\":%.2f,"
				 "\"ttft_ms\":%.2f%s%s}",
				 tokens_generated, pp_tps, tg_tps, ttft_ms, moe_json, moe_io);
}

void monitor_emit_moe_experts(monitor *mon, int layer, int token_idx, const int32_t *expert_ids,
							  const float *weights, int K) {
	if (!monitor_maybe_emit())
		return;
	if (!monitor_active(mon) || atomic_load_explicit(&mon->n_clients, memory_order_relaxed) <= 0)
		return;

	char buf[512];
	int	 n = 0;
	n += snprintf(buf + n, sizeof(buf) - n,
				  "{\"type\":\"moe_experts\",\"layer\":%d,\"token_idx\":%d,\"experts\":[", layer,
				  token_idx);
	for (int k = 0; k < K && n < (int)sizeof(buf) - 64; k++)
		n += snprintf(buf + n, sizeof(buf) - n, "%s%d", k ? "," : "", expert_ids[k]);
	n += snprintf(buf + n, sizeof(buf) - n, "],\"weights\":[");
	for (int k = 0; k < K && n < (int)sizeof(buf) - 64; k++)
		n += snprintf(buf + n, sizeof(buf) - n, "%s%.4f", k ? "," : "", weights[k]);
	snprintf(buf + n, sizeof(buf) - n, "]}\n");
	monitor_send(mon, "%s", buf);
}
