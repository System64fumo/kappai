#include "log.h"
#include "common.h"
#include "profile.h"
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define COLOR_RESET "\x1b[0m"
#define PROGRESS_BAR_WIDTH 30

static log_config	   g_log	 = {.level = LOG_INFO, .color = 1, .stream = NULL};
static pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;

#define PROGRESS_SINK_INTERVAL_MS 100

static int g_progress_on_screen = 0;

static const char *level_name(log_level level) {
	static const char *names[] = {
		[LOG_TRACE] = "TRC", [LOG_DEBUG] = "DBG", [LOG_INFO] = "INF",
		[LOG_WARN] = "WRN",	 [LOG_ERROR] = "ERR",
	};
	if ((int)level < 0 || level >= ARRAY_LEN(names))
		return "?";
	return names[level];
}

static const char *level_color(log_level level) {
	static const char *colors[] = {
		[LOG_TRACE] = "\x1b[90m", [LOG_DEBUG] = "\x1b[36m", [LOG_INFO] = "\x1b[32m",
		[LOG_WARN] = "\x1b[33m",  [LOG_ERROR] = "\x1b[31m",
	};
	if ((int)level < 0 || level >= ARRAY_LEN(colors))
		return "";
	return colors[level];
}

log_config log_default_config(void) {
	log_config cfg = {.level = LOG_INFO, .color = isatty(fileno(stderr)), .stream = stderr};
	return cfg;
}

void log_init(log_config cfg) {
	if (!cfg.stream)
		cfg.stream = stderr;
	pthread_mutex_lock(&g_log_mtx);
	g_log = cfg;
	pthread_mutex_unlock(&g_log_mtx);
}

static _Thread_local int g_log_mute_depth;

void log_mute_push(void) {
	g_log_mute_depth++;
}

void log_mute_pop(void) {
	g_log_mute_depth--;
}

log_level log_get_level(void) {
	return g_log_mute_depth > 0 ? (log_level)(LOG_ERROR + 1) : g_log.level;
}

void log_set_level(log_level level) {
	pthread_mutex_lock(&g_log_mtx);
	g_log.level = level;
	pthread_mutex_unlock(&g_log_mtx);
}

static void log_line_locked(FILE *out, const char *color, const char *tag, const char *fmt,
							va_list ap) {
	if (g_log.color && color && *color)
		fprintf(out, "%s[ %-3s ]" COLOR_RESET " ", color, tag);
	else
		fprintf(out, "[ %-3s ] ", tag);
	vfprintf(out, fmt, ap);
	fputc('\n', out);
}

static void log_locked(log_level level, const char *color, const char *tag, const char *fmt,
					   va_list ap) {
	if (level < log_get_level())
		return;

	FILE *out = g_log.stream ? g_log.stream : stderr;

	pthread_mutex_lock(&g_log_mtx);
	if (g_progress_on_screen && out == g_log.stream) {
		fputs("\n", out);
		g_progress_on_screen = 0;
	}
	log_line_locked(out, color, tag, fmt, ap);
	pthread_mutex_unlock(&g_log_mtx);
}

static void log_msgv(log_level level, const char *fmt, va_list ap) {
	log_locked(level, level_color(level), level_name(level), fmt, ap);
}

void log_msg(log_level level, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	log_msgv(level, fmt, ap);
	va_end(ap);
}

void log_tag(const char *tag, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	log_locked(LOG_INFO, "\x1b[34m", tag, fmt, ap);
	va_end(ap);
}

void log_tag_c(const char *color, const char *tag, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	log_locked(LOG_INFO, color, tag, fmt, ap);
	va_end(ap);
}

bool log_color_enabled(void) {
	return g_log.color;
}

static void progress_render(progress *p) {
	FILE *out = g_log.stream ? g_log.stream : stderr;
	if (!p->active)
		return;

	double pct = p->total > 0 ? (100.0 * (double)p->current / (double)p->total) : 0.0;
	if (pct >= 100.0)
		pct = 99.0;

	int filled = (int)(pct / 100.0 * PROGRESS_BAR_WIDTH + 0.5);

	char bar[PROGRESS_BAR_WIDTH + 1];
	for (int i = 0; i < PROGRESS_BAR_WIDTH; i++)
		bar[i] = i < filled ? '#' : ' ';
	bar[PROGRESS_BAR_WIDTH] = '\0';

	char line[512];
	int	 n;
	if (g_log.color)
		n = snprintf(
			line, sizeof(line),
			"\r\x1b[90m[ %2.0f%% ]\x1b[0m \x1b[90m[\x1b[0m\x1b[37m%s\x1b[0m\x1b[90m]\x1b[0m "
			"(%llu/%llu) %s",
			pct, bar, (unsigned long long)p->current, (unsigned long long)p->total, p->label);
	else
		n = snprintf(line, sizeof(line), "\r[ %2.0f%% ] [%s] (%llu/%llu) %s", pct, bar,
					 (unsigned long long)p->current, (unsigned long long)p->total, p->label);
	if (n < 0)
		return;

	pthread_mutex_lock(&g_log_mtx);
	int pad = p->last_len - n;
	fputs(line, out);
	for (int i = 0; i < pad; i++)
		fputc(' ', out);
	fflush(out);

	p->last_len			 = n;
	g_progress_on_screen = (out == g_log.stream);
	pthread_mutex_unlock(&g_log_mtx);
}

static void progress_init(progress *p, const char *label, uint64_t total, bool active) {
	memset(p, 0, sizeof(*p));
	snprintf(p->label, sizeof(p->label), "%s", label ? label : "");
	p->total  = total;
	p->active = active;
}

void progress_start(progress *p, const char *label, uint64_t total) {
	progress_init(p, label, total, g_log.level <= LOG_INFO);
	progress_render(p);
}

void progress_start_quiet(progress *p, const char *label, uint64_t total) {
	progress_init(p, label, total, false);
}

void progress_set_sink(progress *p, void (*sink)(uint64_t, uint64_t, void *), void *ud) {
	p->sink	   = sink;
	p->sink_ud = ud;
}

static void progress_report(progress *p, uint64_t now) {
	if (p->current < p->total && now - p->last_sink_ms < PROGRESS_SINK_INTERVAL_MS)
		return;
	p->last_sink_ms = now;
	p->sink(p->current, p->total, p->sink_ud);
}

void progress_set_label(progress *p, const char *label) {
	if (!p->active)
		return;
	snprintf(p->label, sizeof(p->label), "%s", label ? label : "");
	progress_render(p);
}

void progress_update(progress *p, uint64_t current) {
	p->current	 = current;
	uint64_t now = time_ms();
	if (p->sink)
		progress_report(p, now);
	if (!p->active)
		return;
	if (current < p->total && now - p->last_draw_ms < 33)
		return;
	p->last_draw_ms = now;

	progress_render(p);
}

void progress_finish(progress *p) {
	if (!p->active)
		return;
	FILE *out = g_log.stream ? g_log.stream : stderr;
	pthread_mutex_lock(&g_log_mtx);
	fputc('\r', out);
	for (int i = 0; i < p->last_len; i++)
		fputc(' ', out);
	fputc('\r', out);
	fflush(out);
	if (out == g_log.stream)
		g_progress_on_screen = 0;
	pthread_mutex_unlock(&g_log_mtx);
	p->active = 0;
}
