#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <locale.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "json.h"
#include "monitor/address.h"
#include "tui/ui.h"

#include <curses.h>
#include <json-c/json.h>

#define MAX_OUTPUT 16384
#define MAX_EXPERTS 512
#define MAX_LAYERS 128
#define MAX_TOPK 64
#define MAX_LOAD_STEPS 24
#define MAX_SESSIONS 32

typedef struct {
	bool	 used;
	uint64_t id;
	uint64_t request;
	uint64_t session_key;
	int		 slot;
	char	 label[80];
	char	 kind[16];
	uint64_t last_event_ms;

	char arch[64];
	int	 n_layers;
	int	 dim;
	int	 n_ctx;
	int	 vocab;
	int	 is_moe;
	int	 n_experts;
	int	 topk;

	char	 phase[16];
	char	 lifecycle[16];
	char	 stop_reason[16];
	int		 decoding;
	int		 token_idx;
	int		 cur_layer;
	double	 pct;
	double	 cumulative_tps;
	double	 ttft_ms;
	double	 total_ms;
	double	 prefill_ms;
	double	 prefill_tps;
	double	 decode_ms;
	double	 decode_tps;
	double	 itl_p50_ms;
	double	 itl_p95_ms;
	double	 itl_p99_ms;
	double	 tokens_per_sec;
	int		 prompt_tokens;
	int		 prompt_cached;
	int		 completion_tokens;
	char	 last_phase[24];
	uint64_t last_phase_ms;
	double	 cache_fill;
	uint64_t kv_allocated_bytes;
	uint64_t kv_used_bytes;
	uint64_t cache_hits;
	uint64_t cache_misses;
	uint64_t cache_reused_tokens;
	uint64_t cache_evicted_tokens;
	uint64_t cache_shifts;
	uint64_t cache_shift_tokens;

	double pp_tps;
	double tg_tps;
	int	   n_prefill;
	int	   n_generated;

	int phase_tokens;
	int tokens_done;

	double			   moe_hit;
	double			   moe_pin;
	double			   moe_lru;
	unsigned long long moe_misses;

	char output[MAX_OUTPUT];
	int	 output_len;

	int expert_hits[MAX_LAYERS][MAX_EXPERTS];

	int cur_experts[MAX_LAYERS][MAX_TOPK];
	int cur_n_experts[MAX_LAYERS];
	int has_current_token;

	int expert_total[MAX_EXPERTS];

	int scroll_x;
	int scroll_y;
} monitor_state;

typedef struct {
	monitor_state sessions[MAX_SESSIONS];
	int			  n_sessions;
	int			  sel;
	int			  tab;

	char	 load_phase[32];
	int		 load_layer;
	int		 load_n_layers;
	double	 load_pct;
	int		 load_done;
	int		 load_error;
	uint64_t load_t0_ms;
	char	 model_path[128];

	int		 has_model;
	char	 model_name[96];
	char	 model_arch[48];
	char	 model_type[24];
	char	 model_quant[64];
	char	 model_caps[384];
	char	 model_hash[32];
	uint64_t model_params;
	uint64_t model_file_size;
	int		 model_n_layers;
	int		 model_n_ctx;
	int		 model_vocab;
	int		 model_tensors;

	int		 has_memory;
	uint64_t rss_bytes;
	uint64_t peak_rss_bytes;
	uint64_t vram_bytes;
	uint64_t peak_vram_bytes;
	uint64_t mem_kv_allocated;
	uint64_t mem_kv_used;
	uint64_t scratch_bytes;
	uint64_t expert_hit_rate;
	int		 has_accelerator;
	int		 has_device_stats;
	char	 dev_stats[512];
	int		 has_config;
	char	 cfg_pools[384];
	int		 cfg_context;
	char	 cfg_kv_quant[16];
	int		 cfg_batch;
	int		 cfg_slots;
	int		 cfg_threads;
	int		 cfg_mtp_active;
	int		 cfg_guardrails;
	char	 cfg_devices[384];
	char	 cfg_layers[384];
	char	 cfg_prefill[192];
	char	 cfg_flags[256];

	char load_steps[MAX_LOAD_STEPS][48];
	int	 n_load_steps;

	char dump_msg[64];
} monitor_app;

typedef struct {
	const char *name;
	char		hotkey;
	void (*draw)(monitor_app *app, int y0, int max_y, int cols);
} monitor_view;

static uint64_t now_ms(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
}

static void append_output(monitor_state *st, const char *text) {
	int n = (int)strlen(text);
	if (st->output_len + n >= MAX_OUTPUT - 1) {
		int half = st->output_len / 2;
		memmove(st->output, st->output + half, (size_t)(st->output_len - half));
		st->output_len -= half;
	}
	memcpy(st->output + st->output_len, text, (size_t)n);
	st->output_len += n;
	st->output[st->output_len] = '\0';
}

static int wrap_text(const char *text, int width, char *lines[], int max_lines) {
	int			count = 0;
	const char *p	  = text;
	while (*p && count < max_lines) {
		while (*p == ' ')
			p++;
		const char *nl	= strchr(p, '\n');
		int			len = nl ? (int)(nl - p) : (int)strlen(p);
		if (len == 0) {
			if (nl) {
				p = nl + 1;
				continue;
			}
			break;
		}
		if (len <= width) {
			char *line = malloc((size_t)len + 1);
			if (!line)
				break;
			memcpy(line, p, (size_t)len);
			line[len]	   = '\0';
			lines[count++] = line;
			p			   = nl ? nl + 1 : p + len;
		} else {
			int ba = width;
			while (ba > 0 && p[ba] != ' ')
				ba--;
			if (ba == 0)
				ba = width;
			char *line = malloc((size_t)ba + 1);
			if (!line)
				break;
			memcpy(line, p, (size_t)ba);
			line[ba]	   = '\0';
			lines[count++] = line;
			p += ba;
			if (*p == ' ')
				p++;
		}
	}
	return count;
}

static void free_lines(char *lines[], int n) {
	for (int i = 0; i < n; i++)
		xfree(lines[i]);
}

static void pretty_phase(char *out, size_t n, const char *p) {
	size_t j   = 0;
	int	   cap = 1;
	for (size_t i = 0; p[i] && j < n - 1; i++) {
		char c = p[i];
		if (c == '_') {
			if (j > 0 && out[j - 1] != ' ')
				out[j++] = ' ';
			cap = 1;
		} else {
			out[j++] = cap ? (char)toupper((unsigned char)c) : c;
			cap		 = 0;
		}
	}
	out[j] = '\0';
}

static void draw_ubar(int y, int x, int w, double pct) {
	if (w <= 0)
		return;
	int filled = (int)(pct / 100.0 * (double)w + 0.5);
	if (filled < 0)
		filled = 0;
	if (filled > w)
		filled = w;
	if (filled > 0) {
		char *fb = malloc((size_t)filled * 3 + 1);
		if (fb) {
			char *q = fb;
			for (int i = 0; i < filled; i++) {
				memcpy(q, "\xe2\x96\x93", 3);
				q += 3;
			}
			*q = '\0';
			ui_putn(y, x, fb, w, ui_attr(UI_OK));
			xfree(fb);
		}
	}
	if (w - filled > 0) {
		char *ub = malloc((size_t)(w - filled) * 3 + 1);
		if (ub) {
			char *q = ub;
			for (int i = filled; i < w; i++) {
				memcpy(q, "\xe2\x96\x91", 3);
				q += 3;
			}
			*q = '\0';
			ui_putn(y, x + filled, ub, w - filled, ui_attr(UI_DIM));
			xfree(ub);
		}
	}
}

static void draw_divider(int y, int cols) {
	if (y < 0 || y >= LINES)
		return;
	chtype attr = ui_attr(UI_DIM);
	ui_putn(y, 0, "", 1, attr);
	move(y, 0);
	attron(attr);
	for (int i = 0; i < cols; i++)
		addch(ACS_HLINE);
	attroff(attr);
}

static void draw_vscrollbar(int y0, int y1, int cols, int pos, int view, int total) {
	int h = y1 - y0 + 1;
	if (h < 2 || view >= total)
		return;
	int x  = cols - 2;
	int th = h * view / total;
	if (th < 1)
		th = 1;
	if (th > h)
		th = h;
	int ts = (h - th) * pos / (total - view);
	if (ts < 0)
		ts = 0;
	for (int i = 0; i < h; i++) {
		int y = y0 + i;
		if (i >= ts && i < ts + th) {
			chtype attr = A_REVERSE;
			move(y, x);
			attron(attr);
			addch(' ');
			attroff(attr);
		} else {
			ui_putn(y, x, "\xe2\x94\x83", 1, ui_attr(UI_DIM));
		}
	}
}

static void draw_hscrollbar(int y, int x0, int x1, int pos, int view, int total) {
	int w = x1 - x0 + 1;
	if (w < 2 || view >= total)
		return;
	int tw = w * view / total;
	if (tw < 1)
		tw = 1;
	if (tw > w)
		tw = w;
	int ts = (w - tw) * pos / (total - view);
	if (ts < 0)
		ts = 0;
	for (int i = 0; i < w; i++) {
		int x = x0 + i;
		if (i >= ts && i < ts + tw) {
			move(y, x);
			attron(A_REVERSE);
			addch(' ');
			attroff(A_REVERSE);
		} else {
			ui_putn(y, x, "\xe2\x94\x81", 1, ui_attr(UI_DIM));
		}
	}
}

static void status_right(int y, int cols, const char *rhs) {
	int x = cols - 1 - ui_disp_width(rhs);
	if (x < 1)
		x = 1;
	ui_putn(y, x, rhs, cols - x - 1, ui_attr(UI_DIM));
}

static void clip_print(int y, int x, int cols, const char *s) {
	int maxw = cols - 1 - x;
	if (maxw <= 0)
		return;
	ui_putn(y, x, s, maxw, 0);
}

static void phase_label(int y, int x, const char *label, int active) {
	ui_putn(y, x, label, 32, active ? (ui_attr(UI_TITLE) | A_BOLD) : ui_attr(UI_DIM));
}

static int session_is_prompt(const monitor_state *st) {
	if (st->n_generated > 0)
		return 0;
	if (strcmp(st->phase, "prefill") == 0 || strcmp(st->phase, "warmup") == 0)
		return 1;
	return st->phase[0] && st->phase_tokens > 0 && st->tokens_done >= 0;
}

static int session_is_decode(const monitor_state *st) {
	return st->decoding || (st->phase[0] && strcmp(st->phase, "decode") == 0);
}

static int session_active(const monitor_state *st) {
	return st->phase[0] != 0 || st->decoding;
}

static monitor_state *session_find(monitor_app *app, uint64_t id) {
	for (int i = 0; i < MAX_SESSIONS; i++)
		if (app->sessions[i].used && app->sessions[i].id == id)
			return &app->sessions[i];
	return NULL;
}

static monitor_state *session_ensure(monitor_app *app, uint64_t id) {
	if (!id)
		return app->n_sessions > 0 ? &app->sessions[app->sel] : NULL;
	monitor_state *s = session_find(app, id);
	if (s)
		return s;
	int slot = -1;
	for (int i = 0; i < MAX_SESSIONS; i++) {
		if (!app->sessions[i].used) {
			slot = i;
			break;
		}
	}
	if (slot < 0) {
		uint64_t oldest = UINT64_MAX;
		for (int i = 0; i < MAX_SESSIONS; i++) {
			if (app->sessions[i].last_event_ms < oldest) {
				oldest = app->sessions[i].last_event_ms;
				slot   = i;
			}
		}
		if (app->sel == slot)
			app->sel = 0;
	} else {
		app->n_sessions++;
	}
	s = &app->sessions[slot];
	memset(s, 0, sizeof(*s));
	s->used = true;
	s->id	= id;
	snprintf(s->label, sizeof(s->label), "session %llu", (unsigned long long)id);
	if (app->n_sessions == 1)
		app->sel = slot;
	return s;
}

static void session_switch(monitor_app *app, int dir) {
	if (app->n_sessions <= 0)
		return;
	int idx = app->sel;
	for (int tries = 0; tries < MAX_SESSIONS; tries++) {
		idx = (idx + dir + MAX_SESSIONS) % MAX_SESSIONS;
		if (app->sessions[idx].used) {
			app->sel = idx;
			return;
		}
	}
}

static monitor_state *session_selected(monitor_app *app) {
	if (app->n_sessions <= 0 || !app->sessions[app->sel].used)
		return NULL;
	return &app->sessions[app->sel];
}

static void app_reset_state(monitor_app *app) {
	int tab = app->tab;
	memset(app, 0, sizeof(*app));
	app->tab = tab;
}

static uint64_t parse_hex_key(const char *s) {
	if (!s)
		return 0;
	return (uint64_t)strtoull(s, NULL, 16);
}

static void update_session_ref(monitor_app *app, monitor_state *st, struct json_object *root) {
	if (!st)
		return;
	int64_t req		  = json_get_int(root, "request", (int64_t)st->request);
	st->request		  = (uint64_t)req;
	st->last_event_ms = now_ms();
	(void)app;
}

static void on_start(monitor_app *app, struct json_object *root) {
	uint64_t	   id = (uint64_t)json_get_int(root, "session", 0);
	monitor_state *st = session_ensure(app, id);
	if (!st)
		return;
	update_session_ref(app, st, root);
	snprintf(st->kind, sizeof(st->kind), "%s", json_get_str(root, "kind", st->kind));
	snprintf(st->label, sizeof(st->label), "%s", json_get_str(root, "label", st->label));
	st->slot		 = (int)json_get_int(root, "slot", st->slot);
	st->session_key	 = parse_hex_key(json_get_str(root, "session_key", NULL));
	const char *arch = json_get_str(root, "arch", NULL);
	if (arch)
		snprintf(st->arch, sizeof(st->arch), "%s", arch);
	st->n_layers  = (int)json_get_int(root, "n_layers", st->n_layers);
	st->dim		  = (int)json_get_int(root, "dim", st->dim);
	st->n_ctx	  = (int)json_get_int(root, "n_ctx", st->n_ctx);
	st->vocab	  = (int)json_get_int(root, "vocab", st->vocab);
	st->is_moe	  = (int)json_get_int(root, "is_moe", st->is_moe);
	st->n_experts = (int)json_get_int(root, "n_experts", st->n_experts);
	st->topk	  = (int)json_get_int(root, "topk", st->topk);

	st->phase[0] = '\0';
	snprintf(st->lifecycle, sizeof(st->lifecycle), "%s", "running");
	st->stop_reason[0]	  = '\0';
	st->decoding		  = 0;
	st->token_idx		  = 0;
	st->cur_layer		  = 0;
	st->pct				  = 0;
	st->cumulative_tps	  = 0;
	st->pp_tps			  = 0;
	st->tg_tps			  = 0;
	st->n_prefill		  = 0;
	st->n_generated		  = 0;
	st->phase_tokens	  = 0;
	st->tokens_done		  = 0;
	st->has_current_token = 0;
	st->ttft_ms			  = 0;
	st->total_ms		  = 0;
	st->prefill_ms		  = 0;
	st->prefill_tps		  = 0;
	st->decode_ms		  = 0;
	st->decode_tps		  = 0;
	st->itl_p50_ms		  = 0;
	st->itl_p95_ms		  = 0;
	st->itl_p99_ms		  = 0;
	st->tokens_per_sec	  = 0;
	st->prompt_tokens	  = 0;
	st->prompt_cached	  = 0;
	st->completion_tokens = 0;
	st->last_phase[0]	  = '\0';
	st->last_phase_ms	  = 0;
	app->load_done		  = 1;
}

static void record_load_step(monitor_app *app, const char *phase) {
	if (app->n_load_steps == 0 || strcmp(app->load_steps[app->n_load_steps - 1], phase) != 0) {
		if (app->n_load_steps < MAX_LOAD_STEPS) {
			snprintf(app->load_steps[app->n_load_steps], sizeof(app->load_steps[0]), "%s", phase);
			app->n_load_steps++;
		}
	}
}

static void on_load(monitor_app *app, struct json_object *root) {
	const char *phase = json_get_str(root, "phase", NULL);
	if (phase)
		snprintf(app->load_phase, sizeof(app->load_phase), "%s", phase);
	const char *path = json_get_str(root, "path", NULL);
	if (path)
		snprintf(app->model_path, sizeof(app->model_path), "%s", path);
	if (!app->load_t0_ms)
		app->load_t0_ms = now_ms();

	record_load_step(app, app->load_phase);

	if (strcmp(app->load_phase, "loading_weights") == 0) {
		app->load_layer	   = (int)json_get_int(root, "layer", app->load_layer);
		app->load_n_layers = (int)json_get_int(root, "n_layers", app->load_n_layers);
		app->load_pct	   = json_get_num(root, "pct", app->load_pct);
	}

	if (strcmp(app->load_phase, "model_load_done") == 0)
		app->load_done = 1;
	else if (strcmp(app->load_phase, "model_load_failed") == 0)
		app->load_error = 1;
}

static void on_prefill(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	st->pp_tps			   = json_get_num(root, "tps", st->pp_tps);
	struct json_object *jn = json_get(root, "n_tokens");
	if (jn) {
		st->n_prefill	 = json_object_get_int(jn);
		st->phase_tokens = st->n_prefill;
		st->tokens_done	 = st->n_prefill;
	}
	st->cumulative_tps = 0;
	snprintf(st->phase, sizeof(st->phase), "prefill");
}

static void on_layer(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	const char *phase = json_get_str(root, "phase", NULL);
	if (phase)
		snprintf(st->phase, sizeof(st->phase), "%s", phase);
	if (strcmp(st->phase, "decode") == 0)
		st->decoding = 1;
	st->token_idx	   = (int)json_get_int(root, "token_idx", st->token_idx);
	st->phase_tokens   = (int)json_get_int(root, "n_tokens", st->phase_tokens);
	st->tokens_done	   = (int)json_get_int(root, "tokens_done", st->tokens_done);
	st->cur_layer	   = (int)json_get_int(root, "layer", st->cur_layer);
	st->n_layers	   = (int)json_get_int(root, "n_layers", st->n_layers);
	st->pct			   = json_get_num(root, "pct", st->pct);
	st->cumulative_tps = json_get_num(root, "cumulative_tps", st->cumulative_tps);
	if (strcmp(st->phase, "decode") == 0) {
		st->decode_tps		  = json_get_num(root, "tps", st->decode_tps);
		st->tokens_per_sec	  = json_get_num(root, "cumulative_tps", st->tokens_per_sec);
		st->completion_tokens = st->token_idx + 1;
	} else if (st->phase[0]) {
		st->prefill_tps	   = json_get_num(root, "tps", st->prefill_tps);
		st->tokens_per_sec = json_get_num(root, "cumulative_tps", st->tokens_per_sec);
	}
	st->moe_hit	   = json_get_num(root, "moe_hit", st->moe_hit);
	st->moe_pin	   = json_get_num(root, "moe_pin", st->moe_pin);
	st->moe_lru	   = json_get_num(root, "moe_lru", st->moe_lru);
	st->moe_misses = (unsigned long long)json_get_int(root, "moe_miss", (int64_t)st->moe_misses);
}

static void on_token(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	const char *text = json_get_str(root, "text", NULL);
	if (text)
		append_output(st, text);
	st->token_idx		  = (int)json_get_int(root, "token_idx", st->token_idx);
	st->n_generated		  = st->token_idx + 1;
	st->decoding		  = 1;
	st->has_current_token = 1;
}

static void on_moe_experts(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	int layer = (int)json_get_int(root, "layer", -1);
	if (layer < 0 || layer >= MAX_LAYERS)
		return;

	st->cur_n_experts[layer] = 0;

	struct json_object *jexperts = json_get_arr(root, "experts");
	if (jexperts) {
		int n = json_object_array_length(jexperts);
		if (n > MAX_TOPK)
			n = MAX_TOPK;
		st->cur_n_experts[layer] = n;
		for (int k = 0; k < n; k++) {
			struct json_object *je	  = json_object_array_get_idx(jexperts, k);
			int					eid	  = json_object_get_int(je);
			st->cur_experts[layer][k] = eid;
			if (eid >= 0 && eid < MAX_EXPERTS) {
				st->expert_hits[layer][eid]++;
				st->expert_total[eid]++;
			}
		}
	}
}

static void on_end(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	st->pp_tps			  = json_get_num(root, "pp_tps", st->pp_tps);
	st->tg_tps			  = json_get_num(root, "tg_tps", st->tg_tps);
	st->n_generated		  = (int)json_get_int(root, "tokens_generated", st->n_generated);
	st->cumulative_tps	  = 0;
	st->phase[0]		  = '\0';
	st->decoding		  = 0;
	st->has_current_token = 0;
	st->moe_hit			  = json_get_num(root, "moe_hit", st->moe_hit);
	st->moe_pin			  = json_get_num(root, "moe_pin", st->moe_pin);
	st->moe_lru			  = json_get_num(root, "moe_lru", st->moe_lru);
	st->moe_misses = (unsigned long long)json_get_int(root, "moe_miss", (int64_t)st->moe_misses);
}

static void append_joined(char *out, size_t cap, size_t *len, const char *sep, const char *s) {
	if (!s || !s[0] || *len + 1 >= cap)
		return;
	int n = snprintf(out + *len, cap - *len, "%s%s", *len ? sep : "", s);
	if (n > 0)
		*len += (size_t)n < cap - *len ? (size_t)n : cap - *len - 1;
}

static void on_request(monitor_app *app, struct json_object *root) {
	uint64_t id = (uint64_t)json_get_int(root, "session", 0);
	if (!id)
		return;
	monitor_state *st = session_ensure(app, id);
	if (!st)
		return;
	update_session_ref(app, st, root);
	const char *phase = json_get_str(root, "phase", "");
	snprintf(st->lifecycle, sizeof(st->lifecycle), "%s", phase[0] ? phase : "unknown");
	const char *stop = json_get_str(root, "stop_reason", "");
	snprintf(st->stop_reason, sizeof(st->stop_reason), "%s", stop);
	st->prompt_tokens	  = (int)json_get_int(root, "prompt_tokens", st->prompt_tokens);
	st->completion_tokens = (int)json_get_int(root, "completion_tokens", st->completion_tokens);
	st->prompt_cached	  = (int)json_get_int(root, "prompt_cached", st->prompt_cached);
	st->total_ms		  = json_get_num(root, "total_ms", st->total_ms);
	st->ttft_ms			  = json_get_num(root, "ttft_ms", st->ttft_ms);
	const char *mode	  = json_get_str(root, "mode", NULL);
	if (mode)
		snprintf(st->kind, sizeof(st->kind), "%s", mode);
}

static void on_phase(monitor_app *app, struct json_object *root) {
	uint64_t id = (uint64_t)json_get_int(root, "session", 0);
	if (!id)
		return;
	monitor_state *st = session_ensure(app, id);
	if (!st)
		return;
	update_session_ref(app, st, root);
	const char *phase = json_get_str(root, "phase", NULL);
	const char *state = json_get_str(root, "state", NULL);
	if (phase)
		snprintf(st->last_phase, sizeof(st->last_phase), "%s", phase);
	if (state && strcmp(state, "end") == 0)
		st->last_phase_ms = (uint64_t)json_get_int(root, "ms", 0);
}

static void on_metrics(monitor_app *app, struct json_object *root) {
	monitor_state *st = session_ensure(app, (uint64_t)json_get_int(root, "session", 0));
	if (!st)
		return;
	update_session_ref(app, st, root);
	const char *phase  = json_get_str(root, "phase", "");
	bool		done   = strcmp(phase, "done") == 0;
	st->total_ms	   = json_get_num(root, "total_ms", st->total_ms);
	st->tokens_per_sec = json_get_num(root, "tokens_per_sec", st->tokens_per_sec);
	if (strcmp(phase, "prefill") == 0) {
		st->prefill_ms	  = json_get_num(root, "prefill_ms", st->prefill_ms);
		st->prefill_tps	  = json_get_num(root, "prefill_tps", st->prefill_tps);
		st->prompt_tokens = (int)json_get_int(root, "prompt_tokens", st->prompt_tokens);
		return;
	}
	st->ttft_ms			  = json_get_num(root, "ttft_ms", st->ttft_ms);
	st->decode_ms		  = json_get_num(root, "decode_ms", st->decode_ms);
	st->decode_tps		  = json_get_num(root, "decode_tps", st->decode_tps);
	st->completion_tokens = (int)json_get_int(root, "completion_tokens", st->completion_tokens);
	if (done) {
		st->prefill_ms	  = json_get_num(root, "prefill_ms", st->prefill_ms);
		st->prefill_tps	  = json_get_num(root, "prefill_tps", st->prefill_tps);
		st->itl_p50_ms	  = json_get_num(root, "itl_p50_ms", st->itl_p50_ms);
		st->itl_p95_ms	  = json_get_num(root, "itl_p95_ms", st->itl_p95_ms);
		st->itl_p99_ms	  = json_get_num(root, "itl_p99_ms", st->itl_p99_ms);
		st->prompt_tokens = (int)json_get_int(root, "prompt_tokens", st->prompt_tokens);
		st->prompt_cached = (int)json_get_int(root, "prompt_cached", st->prompt_cached);
	}
}

static void on_memory(monitor_app *app, struct json_object *root) {
	app->has_memory			  = 1;
	app->has_accelerator	  = 0;
	struct json_object *mdevs = json_get_arr(root, "devices");
	if (mdevs) {
		int mn = json_object_array_length(mdevs);
		for (int i = 0; i < mn; i++) {
			struct json_object *d = json_object_array_get_idx(mdevs, i);
			if (!json_get_bool(d, "host", 1))
				app->has_accelerator = 1;
		}
	}
	app->rss_bytes			= (uint64_t)json_get_int(root, "rss_bytes", 0);
	app->peak_rss_bytes		= (uint64_t)json_get_int(root, "peak_rss_bytes", 0);
	app->vram_bytes			= (uint64_t)json_get_int(root, "vram_bytes", 0);
	app->peak_vram_bytes	= (uint64_t)json_get_int(root, "peak_vram_bytes", 0);
	struct json_object *jkv = json_get_obj(root, "kv_cache");
	if (jkv) {
		app->mem_kv_allocated = (uint64_t)json_get_int(jkv, "allocated_bytes", 0);
		app->mem_kv_used	  = (uint64_t)json_get_int(jkv, "used_bytes", 0);
	}
	struct json_object *jscratch = json_get_obj(root, "scratch");
	if (jscratch)
		app->scratch_bytes = (uint64_t)json_get_int(jscratch, "total_bytes", 0);
	struct json_object *jexp = json_get_obj(root, "expert_cache");
	if (jexp)
		app->expert_hit_rate = (uint64_t)json_get_num(jexp, "hit_rate", 0);
}

static void on_device_stats(monitor_app *app, struct json_object *root) {
	app->has_device_stats	  = 1;
	app->dev_stats[0]		  = '\0';
	struct json_object *jdevs = json_get_arr(root, "devices");
	if (!jdevs)
		return;
	size_t len = 0;
	int	   n   = json_object_array_length(jdevs);
	for (int i = 0; i < n; i++) {
		struct json_object *d  = json_object_array_get_idx(jdevs, i);
		const char		   *ts = json_get_str(d, "tasks", "");
		char				buf[160];
		if (ts[0])
			snprintf(buf, sizeof(buf), "%s[%s] %.0f%% (%llu calls)", json_get_str(d, "spec", "?"),
					 ts, json_get_num(d, "busy_pct", 0),
					 (unsigned long long)json_get_int(d, "calls", 0));
		else
			snprintf(buf, sizeof(buf), "%s %.0f%% (%llu calls)", json_get_str(d, "spec", "?"),
					 json_get_num(d, "busy_pct", 0),
					 (unsigned long long)json_get_int(d, "calls", 0));
		append_joined(app->dev_stats, sizeof(app->dev_stats), &len, ", ", buf);
	}
}

static void on_cache(monitor_app *app, struct json_object *root) {
	uint64_t id = (uint64_t)json_get_int(root, "session", 0);
	if (!id)
		return;
	monitor_state *st = session_ensure(app, id);
	if (!st)
		return;
	update_session_ref(app, st, root);
	st->cache_fill = json_get_num(root, "fill_pct", st->cache_fill);
	st->kv_allocated_bytes =
		(uint64_t)json_get_int(root, "allocated_bytes", (int64_t)st->kv_allocated_bytes);
	st->kv_used_bytes = (uint64_t)json_get_int(root, "used_bytes", (int64_t)st->kv_used_bytes);
	st->cache_hits	  = (uint64_t)json_get_int(root, "hits", (int64_t)st->cache_hits);
	st->cache_misses  = (uint64_t)json_get_int(root, "misses", (int64_t)st->cache_misses);
	st->cache_reused_tokens =
		(uint64_t)json_get_int(root, "reused_tokens", (int64_t)st->cache_reused_tokens);
	st->cache_evicted_tokens =
		(uint64_t)json_get_int(root, "evicted_tokens", (int64_t)st->cache_evicted_tokens);
	st->cache_shifts = (uint64_t)json_get_int(root, "shifts", (int64_t)st->cache_shifts);
	st->cache_shift_tokens =
		(uint64_t)json_get_int(root, "shift_tokens", (int64_t)st->cache_shift_tokens);
}

static void on_model(monitor_app *app, struct json_object *root) {
	app->has_model = 1;
	snprintf(app->model_name, sizeof(app->model_name), "%s", json_get_str(root, "name", "?"));
	snprintf(app->model_path, sizeof(app->model_path), "%s",
			 json_get_str(root, "path", app->model_path));
	snprintf(app->model_arch, sizeof(app->model_arch), "%s", json_get_str(root, "arch", "?"));
	snprintf(app->model_type, sizeof(app->model_type), "%s", json_get_str(root, "model_type", "?"));
	snprintf(app->model_quant, sizeof(app->model_quant), "%s", json_get_str(root, "quant", "?"));
	snprintf(app->model_hash, sizeof(app->model_hash), "%s", json_get_str(root, "hash", ""));
	app->model_params	 = (uint64_t)json_get_int(root, "params", 0);
	app->model_file_size = (uint64_t)json_get_int(root, "file_size", 0);
	app->model_n_layers	 = (int)json_get_int(root, "n_layers", 0);
	app->model_n_ctx	 = (int)json_get_int(root, "n_ctx", 0);
	app->model_vocab	 = (int)json_get_int(root, "vocab", 0);
	app->model_tensors	 = (int)json_get_int(root, "tensor_count", 0);

	app->model_caps[0]		  = '\0';
	struct json_object *jcaps = json_get_arr(root, "caps");
	if (jcaps) {
		size_t len = 0;
		int	   n   = json_object_array_length(jcaps);
		for (int i = 0; i < n; i++)
			append_joined(app->model_caps, sizeof(app->model_caps), &len, " ",
						  json_object_get_string(json_object_array_get_idx(jcaps, i)));
	}
}

static void on_config(monitor_app *app, struct json_object *root) {
	app->has_config	 = 1;
	app->cfg_context = (int)json_get_int(root, "context_size", 0);
	snprintf(app->cfg_kv_quant, sizeof(app->cfg_kv_quant), "%s",
			 json_get_str(root, "kv_quant", "?"));
	app->cfg_batch = (int)json_get_int(root, "max_batch", 0);
	app->cfg_slots = (int)json_get_int(root, "server_slots", 0);

	struct json_object *jthreads = json_get_obj(root, "threads");
	app->cfg_threads			 = jthreads ? (int)json_get_int(jthreads, "pool", 0) : 0;

	struct json_object *jmtp = json_get_obj(root, "mtp");
	app->cfg_mtp_active		 = jmtp ? json_get_bool(jmtp, "active", 0) : 0;

	struct json_object *jguard = json_get_obj(root, "guardrails");
	app->cfg_guardrails		   = jguard ? json_get_bool(jguard, "enabled", 0) : 0;

	app->cfg_devices[0]		  = '\0';
	struct json_object *jdevs = json_get_arr(root, "devices");
	if (jdevs) {
		size_t len = 0;
		int	   n   = json_object_array_length(jdevs);
		for (int i = 0; i < n; i++) {
			struct json_object *d	  = json_object_array_get_idx(jdevs, i);
			const char		   *spec  = json_get_str(d, "spec", "?");
			const char		   *ident = json_get_str(d, "identity", "");
			const char		   *dname = json_get_str(d, "device_name", "");
			const char		   *tasks = json_get_str(d, "tasks", "");
			char				buf[192];
			if (tasks[0])
				snprintf(buf, sizeof(buf), "%s[%s]", spec, tasks);
			else if (ident[0])
				snprintf(buf, sizeof(buf), "%s(%s)", spec, ident);
			else if (dname[0])
				snprintf(buf, sizeof(buf), "%s(%s)", spec, dname);
			else
				snprintf(buf, sizeof(buf), "%s", spec);
			append_joined(app->cfg_devices, sizeof(app->cfg_devices), &len, ", ", buf);
		}
	}
	app->cfg_pools[0]		   = '\0';
	struct json_object *jpools = json_get_arr(root, "pools");
	if (jpools) {
		size_t len = 0;
		int	   n   = json_object_array_length(jpools);
		for (int i = 0; i < n; i++) {
			struct json_object *p = json_object_array_get_idx(jpools, i);
			char				buf[192];
			snprintf(buf, sizeof(buf), "pool%d%s", (int)json_get_int(p, "id", 0),
					 json_get_bool(p, "host", 0) ? "(host)" : "");
			append_joined(app->cfg_pools, sizeof(app->cfg_pools), &len, ", ", buf);
		}
	}

	app->cfg_layers[0]		   = '\0';
	app->cfg_prefill[0]		   = '\0';
	struct json_object *jplace = json_get_obj(root, "placement");
	if (jplace) {
		size_t				len = 0;
		struct json_object *jl	= json_get_arr(jplace, "layers");
		if (jl) {
			int n = json_object_array_length(jl);
			for (int i = 0; i < n; i++) {
				struct json_object *r = json_object_array_get_idx(jl, i);
				char				buf[96];
				snprintf(buf, sizeof(buf), "%d-%d:%s", (int)json_get_int(r, "begin", 0),
						 (int)json_get_int(r, "end", 0) - 1, json_get_str(r, "backend", "?"));
				append_joined(app->cfg_layers, sizeof(app->cfg_layers), &len, ", ", buf);
			}
		}
		len					   = 0;
		struct json_object *jp = json_get_arr(jplace, "prefill");
		if (jp) {
			int n = json_object_array_length(jp);
			for (int i = 0; i < n; i++)
				append_joined(app->cfg_prefill, sizeof(app->cfg_prefill), &len, ", ",
							  json_object_get_string(json_object_array_get_idx(jp, i)));
		}
	}

	app->cfg_flags[0]		   = '\0';
	struct json_object *jflags = json_get_obj(root, "flags");
	if (jflags) {
		size_t len = 0;
		char   buf[64];
		if (json_get_bool(jflags, "mixed_backend_mode", 0))
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", "mixed_backend");
		if (json_get_bool(jflags, "shared_weights", 0))
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", "shared_weights");
		if (json_get_bool(jflags, "moe_stream", 0))
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", "moe_stream");
		if (json_get_bool(root, "flash_attn", 0))
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", "flash_attn");
		if (json_get_bool(root, "mmap", 0))
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", "mmap");
		snprintf(buf, sizeof(buf), "%s", json_get_str(root, "repack", ""));
		if (buf[0] && strcmp(buf, "default") != 0) {
			char rb[80];
			snprintf(rb, sizeof(rb), "repack=%s", buf);
			append_joined(app->cfg_flags, sizeof(app->cfg_flags), &len, ", ", rb);
		}
	}
}

static void on_snapshot_begin(monitor_app *app, struct json_object *root) {
	UNUSED(root);
	app_reset_state(app);
}

static void on_snapshot_end(monitor_app *app, struct json_object *root) {
	UNUSED(app);
	UNUSED(root);
}

typedef void (*event_handler_fn)(monitor_app *app, struct json_object *root);

typedef struct {
	const char		*type;
	event_handler_fn fn;
} event_handler;

static const event_handler k_event_handlers[] = {
	{"start", on_start},
	{"load", on_load},
	{"prefill", on_prefill},
	{"layer", on_layer},
	{"token", on_token},
	{"moe_experts", on_moe_experts},
	{"end", on_end},
	{"request", on_request},
	{"phase", on_phase},
	{"metrics", on_metrics},
	{"memory", on_memory},
	{"cache", on_cache},
	{"device_stats", on_device_stats},
	{"model", on_model},
	{"config", on_config},
	{"snapshot_begin", on_snapshot_begin},
	{"snapshot_end", on_snapshot_end},
};

static void process_event(monitor_app *app, struct json_object *root) {
	const char *type = json_get_str(root, "type", NULL);
	if (!type)
		return;
	for (size_t i = 0; i < sizeof(k_event_handlers) / sizeof(k_event_handlers[0]); i++) {
		if (strcmp(type, k_event_handlers[i].type) == 0) {
			k_event_handlers[i].fn(app, root);
			return;
		}
	}
}

static void expert_sorted_order(const monitor_state *st, int n_experts, int idx[MAX_EXPERTS]) {
	for (int i = 0; i < n_experts; i++)
		idx[i] = i;
	for (int i = 1; i < n_experts; i++) {
		int key		 = idx[i];
		int key_hits = st->expert_total[key];
		int j		 = i - 1;
		while (j >= 0 && st->expert_total[idx[j]] < key_hits) {
			idx[j + 1] = idx[j];
			j--;
		}
		idx[j + 1] = key;
	}
}

static bool dump_experts(const monitor_state *st) {
	if (!st)
		return false;
	int n_experts = st->n_experts;
	if (n_experts > MAX_EXPERTS)
		n_experts = MAX_EXPERTS;
	if (n_experts <= 0)
		return false;

	int idx[MAX_EXPERTS];
	expert_sorted_order(st, n_experts, idx);

	FILE *f = fopen("/tmp/experts.txt", "w");
	if (!f)
		return false;
	for (int i = 0; i < n_experts; i++)
		fprintf(f, "%d %d\n", idx[i], st->expert_total[idx[i]]);
	fclose(f);
	return true;
}

static void render_loading_steps(monitor_app *app, int y0, int max_y, int cols) {
	if (y0 >= max_y)
		return;
	int n	  = app->n_load_steps;
	int show  = max_y - y0;
	int start = n > show ? n - show : 0;

	for (int i = start; i < n && y0 < max_y; i++) {
		char ph[48];
		pretty_phase(ph, sizeof(ph), app->load_steps[i]);
		int is_last = (i == n - 1);

		if (app->load_error && is_last) {
			ui_putn(y0, 1, "[!]", 4, ui_attr(UI_ERR));
			ui_putn(y0, 5, ph, cols - 6, ui_attr(UI_ERR) | A_BOLD);
		} else if (is_last) {
			ui_putn(y0, 1, "[*]", 4, ui_attr(UI_TITLE));
			ui_putn(y0, 5, ph, cols - 6, ui_attr(UI_TITLE) | A_BOLD);
		} else {
			ui_putn(y0, 1, "[+]", 4, ui_attr(UI_OK));
			ui_putn(y0, 5, ph, cols - 6, ui_attr(UI_OK));
		}
		y0++;
	}
}

static void render_output(monitor_app *app, int y0, int max_y, int cols) {
	monitor_state *st = session_selected(app);
	if (y0 >= max_y)
		return;
	if (!st) {
		ui_putn(y0, 1, "(no active session)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	if (st->output_len == 0) {
		ui_putn(y0, 1, "(waiting for output...)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	int uc	  = cols > 2 ? cols - 2 : 1;
	int avail = max_y - y0;

	char *lines[128];
	int	  nl = wrap_text(st->output, uc, lines, 128);
	int	  sl = nl > avail ? nl - avail : 0;
	for (int i = sl; i < nl && y0 < max_y; i++)
		ui_putn(y0++, 1, lines[i], cols - 2, 0);
	free_lines(lines, nl);
}

static void render_sessions(monitor_app *app, int y0, int max_y, int cols) {
	if (y0 >= max_y)
		return;
	if (app->n_sessions <= 0) {
		ui_putn(y0, 1, "(no sessions observed)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	ui_putn(y0++, 1,
			"   ID  Kind       Slot Label      State       Req    Gen    PP/TG        Session Key",
			cols - 2, ui_attr(UI_TITLE));
	if (y0 >= max_y)
		return;
	for (int i = 0; i < MAX_SESSIONS && y0 < max_y; i++) {
		monitor_state *s = &app->sessions[i];
		if (!s->used)
			continue;
		bool   sel	= i == app->sel;
		chtype attr = sel ? (A_REVERSE | A_BOLD) : 0;
		if (sel)
			ui_fill(y0, 0, 1, cols, A_REVERSE);
		char state[16];
		if (session_active(s)) {
			if (session_is_prompt(s))
				snprintf(state, sizeof(state), "prompt");
			else if (session_is_decode(s))
				snprintf(state, sizeof(state), "decode");
			else
				snprintf(state, sizeof(state), "active");
		} else {
			snprintf(state, sizeof(state), "idle");
		}
		char line[256];
		snprintf(line, sizeof(line),
				 "%s %4llu  %-9.9s %4d %-10.10s %-11s %-6llu %-6d %5.2f/%-5.2f %016llx",
				 sel ? ">" : " ", (unsigned long long)s->id, s->kind[0] ? s->kind : "?", s->slot,
				 s->label, state, (unsigned long long)s->request, s->n_generated, s->pp_tps,
				 s->tg_tps, (unsigned long long)s->session_key);
		ui_putn(y0, 1, line, cols - 2, attr);
		y0++;
	}
}

static void render_runtime(monitor_app *app, int y0, int max_y, int cols) {
	if (y0 >= max_y)
		return;
	monitor_state *st = session_selected(app);
	if (!app->load_done) {
		if (app->load_error) {
			ui_putn(y0++, 1, "Model load failed", cols - 2, ui_attr(UI_ERR) | A_BOLD);
		} else {
			char ph[48];
			pretty_phase(ph, sizeof(ph), app->load_phase[0] ? app->load_phase : "starting");
			ui_putn(y0, 1, "Loading", cols - 2, ui_attr(UI_TITLE));
			ui_putn(y0, 12, ph, cols - 14, ui_attr(UI_DIM));
			y0++;
		}
		if (strcmp(app->load_phase, "loading_weights") == 0 && app->load_n_layers > 0 &&
			y0 < max_y) {
			int bw = cols - 36;
			if (bw < 8)
				bw = 8;
			draw_ubar(y0, 1, bw, app->load_pct);
			char tail[64];
			snprintf(tail, sizeof(tail), " %3.0f%% layer %d/%d", app->load_pct, app->load_layer,
					 app->load_n_layers);
			clip_print(y0, bw + 3, cols, tail);
			y0++;
		}
		if (app->model_path[0] && y0 < max_y) {
			ui_putn(y0++, 1, app->model_path, cols - 2, ui_attr(UI_DIM));
		}
		render_loading_steps(app, y0, max_y, cols);
		return;
	}
	if (st) {
		int bw = cols - 36;
		if (bw < 8)
			bw = 8;

		char info[256];
		int n = snprintf(info, sizeof(info), "%s | %dL | %dd | ctx %d | vocab %d",
						 st->arch[0] ? st->arch : "?", st->n_layers, st->dim, st->n_ctx, st->vocab);
		if (st->is_moe)
			snprintf(info + n, sizeof(info) - (size_t)n, " | MoE %de/%d", st->n_experts, st->topk);
		if (y0 < max_y)
			ui_putn(y0++, 1, info, cols - 2, ui_attr(UI_DIM));

		char meta[256];
		snprintf(meta, sizeof(meta), "session %llu  request %llu  kind %s  slot %d  key %016llx",
				 (unsigned long long)st->id, (unsigned long long)st->request,
				 st->kind[0] ? st->kind : "?", st->slot, (unsigned long long)st->session_key);
		if (y0 < max_y)
			ui_putn(y0++, 1, meta, cols - 2, ui_attr(UI_DIM));

		if (y0 < max_y) {
			int	   total = session_is_prompt(st) && st->phase_tokens > 0 ? st->phase_tokens : 0;
			double pct	 = 0.0;
			if (total > 0)
				pct = 100.0 * (double)(st->tokens_done >= 0 ? st->tokens_done : 0) / (double)total;
			if (pct > 100.0)
				pct = 100.0;
			draw_ubar(y0, 1, bw, session_is_prompt(st) ? pct : st->pct);
			char tail[96];
			if (session_is_prompt(st) && total > 0)
				snprintf(tail, sizeof(tail), " %3.0f%% tokens %d/%d", pct,
						 st->tokens_done >= 0 ? st->tokens_done : 0, total);
			else
				snprintf(tail, sizeof(tail), " %3.0f%% layer %d/%d", st->pct, st->cur_layer,
						 st->n_layers);
			clip_print(y0, bw + 3, cols, tail);
			y0++;
		}
		if (st->is_moe && y0 < max_y) {
			char vals[160];
			snprintf(vals, sizeof(vals), "cache hit=%.1f%% pin=%.1f%% lru=%.1f%% miss=%llu",
					 st->moe_hit, st->moe_pin, st->moe_lru, st->moe_misses);
			ui_putn(y0++, 1, vals, cols - 2, ui_attr(UI_DIM));
		}
		if (y0 < max_y) {
			char line[320];
			snprintf(line, sizeof(line),
					 "lifecycle: %s%s%s  phase: %s %llums  tokens: %d/%d (cached %d)",
					 st->lifecycle[0] ? st->lifecycle : "idle", st->stop_reason[0] ? " stop=" : "",
					 st->stop_reason[0] ? st->stop_reason : "",
					 st->last_phase[0] ? st->last_phase : "-",
					 (unsigned long long)st->last_phase_ms, st->prompt_tokens,
					 st->completion_tokens, st->prompt_cached);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (y0 < max_y) {
			char line[320];
			snprintf(line, sizeof(line),
					 "metrics: ttft %.1fms  pp %.1f t/s  tg %.1f t/s  itl %.2f/%.2f/%.2f ms  "
					 "total %.1fms  %.1f tok/s",
					 st->ttft_ms, st->prefill_tps, st->decode_tps, st->itl_p50_ms, st->itl_p95_ms,
					 st->itl_p99_ms, st->total_ms, st->tokens_per_sec);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (y0 < max_y) {
			char line[384];
			snprintf(
				line, sizeof(line),
				"kv: %.1f%%  alloc %llu  used %llu  hits %llu  misses %llu  "
				"reused %llu  evicted %llu  shifts %llu/%llu tok",
				st->cache_fill, (unsigned long long)st->kv_allocated_bytes,
				(unsigned long long)st->kv_used_bytes, (unsigned long long)st->cache_hits,
				(unsigned long long)st->cache_misses, (unsigned long long)st->cache_reused_tokens,
				(unsigned long long)st->cache_evicted_tokens, (unsigned long long)st->cache_shifts,
				(unsigned long long)st->cache_shift_tokens);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
	} else if (y0 < max_y) {
		ui_putn(y0++, 1, "(no active session)", cols - 2, ui_attr(UI_DIM));
	}

	if (app->has_model && y0 < max_y) {
		char line[768];
		snprintf(line, sizeof(line), "model: %s (%s, %s) quant=%s params=%.2fB %dL ctx %d",
				 app->model_name, app->model_arch, app->model_type, app->model_quant,
				 (double)app->model_params / 1e9, app->model_n_layers, app->model_n_ctx);
		ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_TITLE));
		if (app->model_path[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "path: %s  hash=%s", app->model_path, app->model_hash);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (app->model_caps[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "caps: %s", app->model_caps);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
	}
	if (app->has_memory && y0 < max_y) {
		char line[384];
		if (app->has_accelerator)
			snprintf(line, sizeof(line),
					 "mem: rss %lluM peak %lluM  device %lluM peak %lluM  kv %llu/%lluM  "
					 "scratch %lluM",
					 (unsigned long long)(app->rss_bytes >> 20),
					 (unsigned long long)(app->peak_rss_bytes >> 20),
					 (unsigned long long)(app->vram_bytes >> 20),
					 (unsigned long long)(app->peak_vram_bytes >> 20),
					 (unsigned long long)(app->mem_kv_used >> 20),
					 (unsigned long long)(app->mem_kv_allocated >> 20),
					 (unsigned long long)(app->scratch_bytes >> 20));
		else
			snprintf(line, sizeof(line), "mem: rss %lluM peak %lluM  kv %llu/%lluM  scratch %lluM",
					 (unsigned long long)(app->rss_bytes >> 20),
					 (unsigned long long)(app->peak_rss_bytes >> 20),
					 (unsigned long long)(app->mem_kv_used >> 20),
					 (unsigned long long)(app->mem_kv_allocated >> 20),
					 (unsigned long long)(app->scratch_bytes >> 20));
		ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_TITLE));
	}
	if (app->has_device_stats && y0 < max_y) {
		char line[640];
		snprintf(line, sizeof(line), "device busy: %s", app->dev_stats);
		ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
	}
	if (app->has_config && y0 < max_y) {
		char line[768];
		snprintf(line, sizeof(line),
				 "config: ctx %d kv %s batch %d slots %d threads %d mtp %s guardrails %s",
				 app->cfg_context, app->cfg_kv_quant, app->cfg_batch, app->cfg_slots,
				 app->cfg_threads, app->cfg_mtp_active ? "on" : "off",
				 app->cfg_guardrails ? "on" : "off");
		ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_TITLE));
		if (app->cfg_devices[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "devices: %s", app->cfg_devices);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (app->cfg_pools[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "pools: %s", app->cfg_pools);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (app->cfg_layers[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "layers: %s%s%s", app->cfg_layers,
					 app->cfg_prefill[0] ? "  prefill: " : "", app->cfg_prefill);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
		if (app->cfg_flags[0] && y0 < max_y) {
			snprintf(line, sizeof(line), "flags: %s", app->cfg_flags);
			ui_putn(y0++, 1, line, cols - 2, ui_attr(UI_DIM));
		}
	}
}

static void render_sorted(monitor_app *app, int y0, int max_y, int cols) {
	monitor_state *st = session_selected(app);
	if (!st) {
		ui_putn(y0, 1, "(no active session)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	int n_experts = st->n_experts;
	if (n_experts > MAX_EXPERTS)
		n_experts = MAX_EXPERTS;
	if (n_experts <= 0) {
		ui_putn(y0, 1, "(no MoE data)", cols - 2, ui_attr(UI_DIM));
		return;
	}

	int idx[MAX_EXPERTS];
	expert_sorted_order(st, n_experts, idx);

	unsigned long long total_dispatches = 0;
	for (int i = 0; i < n_experts; i++)
		total_dispatches += st->expert_total[i];
	if (total_dispatches == 0)
		total_dispatches = 1;

	int vw = cols - 3;
	if (vw < 20)
		vw = 20;
	int body_rows = max_y - y0 - 1;
	if (body_rows < 1)
		return;

	int max_sy = n_experts - body_rows;
	if (max_sy < 0)
		max_sy = 0;
	if (st->scroll_y > max_sy)
		st->scroll_y = max_sy;
	if (st->scroll_y < 0)
		st->scroll_y = 0;
	int has_v = n_experts > body_rows;
	int top	  = y0;

	ui_putn(y0++, 1, "EID    Hits    Share   Bar", cols - 2, ui_attr(UI_TITLE));

	int max_hits = st->expert_total[idx[0]];
	if (max_hits <= 0)
		max_hits = 1;
	int bar_w = vw - 22;
	if (bar_w < 5)
		bar_w = 5;

	for (int i = 0; i < body_rows; i++) {
		int row = st->scroll_y + i;
		if (row >= n_experts)
			break;
		int	   eid		 = idx[row];
		int	   hits		 = st->expert_total[eid];
		double share_pct = 100.0 * (double)hits / (double)total_dispatches;
		double rel_pct	 = 100.0 * (double)hits / (double)max_hits;
		int	   filled	 = (int)(rel_pct / 100.0 * (double)bar_w);
		if (filled > bar_w)
			filled = bar_w;

		char lead[64];
		snprintf(lead, sizeof(lead), "%-6d %-7d %5.1f%% ", eid, hits, share_pct);
		ui_putn(y0, 1, lead, cols - 2, 0);
		int bx = 1 + ui_disp_width(lead);
		for (int j = 0; j < bar_w && bx + j < cols - 1; j++) {
			if (j < filled)
				ui_putn(y0, bx + j, " ", 1, A_REVERSE);
			else
				ui_putn(y0, bx + j, "-", 1, ui_attr(UI_DIM));
		}
		y0++;
	}

	if (has_v)
		draw_vscrollbar(top, max_y - 1, cols, st->scroll_y, body_rows, n_experts);
}

static void render_heatmap(monitor_app *app, int y0, int max_y, int cols) {
	monitor_state *st = session_selected(app);
	if (!st) {
		ui_putn(y0, 1, "(no active session)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	int n_layers  = st->n_layers;
	int n_experts = st->n_experts;
	if (n_layers <= 0 || n_experts <= 0) {
		ui_putn(y0, 1, "(no MoE data)", cols - 2, ui_attr(UI_DIM));
		return;
	}
	if (n_layers > MAX_LAYERS)
		n_layers = MAX_LAYERS;
	if (n_experts > MAX_EXPERTS)
		n_experts = MAX_EXPERTS;

	const int label_w	= 5;
	int		  view_cols = cols - 8;
	if (view_cols < 1)
		view_cols = 1;

	int has_h	   = n_experts > view_cols;
	int legend_row = has_h ? max_y - 2 : max_y - 1;
	if (legend_row <= y0)
		legend_row = y0;

	int y = y0;

	if (y < legend_row) {
		ui_putn(y, 1, "exp", label_w, ui_attr(UI_DIM));
		for (int j = 0; j < view_cols; j++) {
			int e = st->scroll_x + j;
			if (e >= n_experts)
				break;
			if (e % 8 == 0) {
				int x = 1 + label_w + j;
				if (x < cols - 5) {
					char nb[16];
					snprintf(nb, sizeof(nb), "%d", e);
					ui_putn(y, x, nb, cols - x - 1, ui_attr(UI_DIM));
				}
			}
		}
		y++;
	}

	int body_rows = legend_row - y;
	if (body_rows < 1)
		body_rows = 1;
	if (body_rows > n_layers)
		body_rows = n_layers;

	int max_sy = n_layers - body_rows;
	if (max_sy < 0)
		max_sy = 0;
	if (st->scroll_y > max_sy)
		st->scroll_y = max_sy;
	if (st->scroll_y < 0)
		st->scroll_y = 0;
	int max_sx = n_experts - view_cols;
	if (max_sx < 0)
		max_sx = 0;
	if (st->scroll_x > max_sx)
		st->scroll_x = max_sx;
	if (st->scroll_x < 0)
		st->scroll_x = 0;

	int has_v = n_layers > body_rows;

	int max_hits = 1;
	for (int l = 0; l < n_layers; l++)
		for (int e = 0; e < n_experts; e++)
			if (st->expert_hits[l][e] > max_hits)
				max_hits = st->expert_hits[l][e];

	for (int i = 0; i < body_rows; i++) {
		int l = st->scroll_y + i;
		if (l >= n_layers)
			break;

		char ll[16];
		snprintf(ll, sizeof(ll), "L%3d ", l);
		ui_putn(y, 1, ll, label_w, ui_attr(UI_DIM));

		int is_active = st->has_current_token && l < st->n_layers && st->cur_n_experts[l] > 0;

		for (int j = 0; j < view_cols; j++) {
			int e = st->scroll_x + j;
			if (e >= n_experts)
				break;
			int x = 1 + label_w + j;

			int is_cur = 0;
			if (is_active) {
				for (int k = 0; k < st->cur_n_experts[l]; k++) {
					if (st->cur_experts[l][k] == e) {
						is_cur = 1;
						break;
					}
				}
			}

			if (is_cur) {
				ui_putn(y, x, "#", 1, ui_attr(UI_OK) | A_BOLD);
			} else {
				int hits = st->expert_hits[l][e];
				if (hits <= 0) {
					ui_putn(y, x, ".", 1, ui_attr(UI_DIM));
				} else {
					int lvl = (hits * 3) / max_hits;
					if (lvl > 2)
						lvl = 2;
					ui_putn(y, x, "\xe2\x96\x91\xe2\x96\x92\xe2\x96\x93" + lvl * 3, 1, 0);
				}
			}
		}
		y++;
	}

	if (y <= legend_row && legend_row < max_y) {
		ui_putn(legend_row, 1, ". empty  \xe2\x96\x91\xe2\x96\x92\xe2\x96\x93 intensity  # active",
				cols - 2, ui_attr(UI_DIM));
	}

	if (has_v)
		draw_vscrollbar(y0, max_y - 1, cols, st->scroll_y, body_rows, n_layers);
	if (has_h)
		draw_hscrollbar(max_y - 1, 1, cols - 3, st->scroll_x, view_cols, n_experts);
}

static const monitor_view VIEWS[] = {
	{"Sessions", '1', render_sessions}, {"Output", '2', render_output},
	{"Runtime", '3', render_runtime},	{"Heatmap", '4', render_heatmap},
	{"Sorted", '5', render_sorted},
};
#define VIEW_COUNT ((int)(sizeof(VIEWS) / sizeof(VIEWS[0])))

static void render_header(monitor_app *app, int cols) {
	monitor_state *st	= session_selected(app);
	chtype		   attr = ui_attr(UI_DIM);

	if (!app->load_done) {
		if (app->load_error)
			attr = ui_attr(UI_ERR) | A_BOLD;
		else
			attr = ui_attr(UI_OK) | A_BOLD;
		ui_putn(2, 1, "\xe2\x97\x8f", 1, attr);
		if (app->load_error) {
			phase_label(2, 3, "Load failed", 1);
		} else {
			char ph[48];
			pretty_phase(ph, sizeof(ph), app->load_phase[0] ? app->load_phase : "starting");
			phase_label(2, 3, "Loading", 1);
			ui_putn(2, 13, ph, cols - 14, ui_attr(UI_DIM));
		}
		uint64_t elapsed = app->load_t0_ms ? now_ms() - app->load_t0_ms : 0;
		char	 rhs[64];
		snprintf(rhs, sizeof(rhs), "%llu s", (unsigned long long)(elapsed / 1000));
		status_right(2, cols, rhs);
		int bw = cols - 36;
		if (bw < 8)
			bw = 8;
		if (strcmp(app->load_phase, "loading_weights") == 0 && app->load_n_layers > 0) {
			draw_ubar(3, 1, bw, app->load_pct);
			char tail[64];
			snprintf(tail, sizeof(tail), " %3.0f%% layer %d/%d", app->load_pct, app->load_layer,
					 app->load_n_layers);
			clip_print(3, bw + 3, cols, tail);
		} else {
			ui_putn(3, 1, app->model_path[0] ? app->model_path : "(working...)", cols - 2,
					ui_attr(UI_DIM));
		}
		return;
	}
	if (!st) {
		ui_putn(2, 1, "\xe2\x97\x8f", 1, ui_attr(UI_DIM));
		phase_label(2, 3, "Idle", 0);
		status_right(2, cols, "no sessions");
		ui_putn(3, 1, app->model_path[0] ? app->model_path : "waiting for requests", cols - 2,
				ui_attr(UI_DIM));
		return;
	}

	int	 prompt = session_is_prompt(st);
	int	 decode = session_is_decode(st);
	char rhs[96];

	if (session_active(st)) {
		ui_putn(2, 1, "\xe2\x97\x8f", 1, ui_attr(UI_OK) | A_BOLD);
		if (prompt) {
			double show = st->cumulative_tps > 0 ? st->cumulative_tps : st->pp_tps;
			snprintf(rhs, sizeof(rhs), "%.2f t/s", show);
			phase_label(2, 3, "Prompt", 1);
		} else if (decode) {
			double show = st->cumulative_tps > 0 ? st->cumulative_tps : st->tg_tps;
			snprintf(rhs, sizeof(rhs), "%.2f t/s", show);
			phase_label(2, 3, "Generating", 1);
		} else {
			char lbl[16];
			pretty_phase(lbl, sizeof(lbl), st->phase);
			snprintf(rhs, sizeof(rhs), "%.2f t/s", st->cumulative_tps);
			phase_label(2, 3, lbl, 1);
		}
		char mid[128];
		snprintf(mid, sizeof(mid), "s%llu %s %s slot %d req %llu", (unsigned long long)st->id,
				 st->kind[0] ? st->kind : "?", st->label[0] ? st->label : "", st->slot,
				 (unsigned long long)st->request);
		ui_putn(2, 20, mid, cols - 20 - ui_disp_width(rhs) - 2, ui_attr(UI_DIM));
		status_right(2, cols, rhs);
	} else {
		ui_putn(2, 1, "\xe2\x97\x8f", 1, ui_attr(UI_DIM));
		if (st->pp_tps > 0 || st->tg_tps > 0)
			snprintf(rhs, sizeof(rhs), "PP %.2f / TG %.2f t/s", st->pp_tps, st->tg_tps);
		else
			snprintf(rhs, sizeof(rhs), "--");
		phase_label(2, 3, "Idle", 0);
		char mid[128];
		snprintf(mid, sizeof(mid), "s%llu %s %s slot %d req %llu", (unsigned long long)st->id,
				 st->kind[0] ? st->kind : "?", st->label[0] ? st->label : "", st->slot,
				 (unsigned long long)st->request);
		ui_putn(2, 16, mid, cols - 16 - ui_disp_width(rhs) - 2, ui_attr(UI_DIM));
		status_right(2, cols, rhs);
	}

	int bw = cols - 36;
	if (bw < 8)
		bw = 8;
	if (prompt) {
		int	   total = st->phase_tokens > 0 ? st->phase_tokens : st->n_prefill;
		int	   done	 = st->tokens_done >= 0 ? st->tokens_done : 0;
		double pct	 = total > 0 ? 100.0 * (double)done / (double)total : 0.0;
		if (pct > 100.0)
			pct = 100.0;
		draw_ubar(3, 1, bw, pct);
		char tail[96];
		if (total > 0)
			snprintf(tail, sizeof(tail), " %3.0f%% tokens %d/%d", pct, done, total);
		else
			snprintf(tail, sizeof(tail), " %3.0f%%", pct);
		clip_print(3, bw + 3, cols, tail);
	} else if (decode) {
		draw_ubar(3, 1, bw, st->pct);
		char tail[96];
		snprintf(tail, sizeof(tail), " %3.0f%% layer %d/%d tokens %d", st->pct, st->cur_layer,
				 st->n_layers, st->n_generated);
		clip_print(3, bw + 3, cols, tail);
	} else {
		int	   total = st->n_layers;
		double pct	 = total > 0 ? 100.0 * (double)st->cur_layer / (double)total : 0.0;
		draw_ubar(3, 1, bw, pct);
		char tail[160];
		snprintf(tail, sizeof(tail), " %s", app->model_path[0] ? app->model_path : "");
		clip_print(3, bw + 3, cols, tail);
	}
}

static void render(monitor_app *app) {
	if (LINES < 10 || COLS < 40) {
		erase();
		ui_center(LINES / 2, "kappai monitor (window too small)", ui_attr(UI_DIM));
		refresh();
		return;
	}
	erase();

	int x = 1;
	for (int i = 0; i < VIEW_COUNT; i++) {
		char label[32];
		snprintf(label, sizeof(label), " %d %s ", i + 1, VIEWS[i].name);
		chtype attr = i == app->tab ? (A_REVERSE | A_BOLD) : ui_attr(UI_TITLE);
		ui_putn(0, x, label, COLS - x - 1, attr);
		x += ui_disp_width(label) + 1;
	}
	monitor_state *st = session_selected(app);
	char		   sess[96];
	if (st)
		snprintf(sess, sizeof(sess), "session %llu  slot %d  req %llu", (unsigned long long)st->id,
				 st->slot, (unsigned long long)st->request);
	else
		snprintf(sess, sizeof(sess), "no session");
	status_right(0, COLS, sess);

	draw_divider(1, COLS);
	render_header(app, COLS);
	draw_divider(4, COLS);

	int y0	  = 5;
	int max_y = LINES - 2;
	VIEWS[app->tab].draw(app, y0, max_y, COLS);

	draw_divider(LINES - 2, COLS);
	char hint[256];
	snprintf(hint, sizeof(hint), " 1-%d/Tab: view  [/]: session  d: dump  c: clear  q: quit ",
			 VIEW_COUNT);
	ui_putn(LINES - 1, 1, hint, COLS - 2, ui_attr(UI_DIM));
	if (app->dump_msg[0]) {
		int mw = ui_disp_width(app->dump_msg);
		if (mw < COLS - 60)
			ui_putn(LINES - 1, COLS - mw - 2, app->dump_msg, mw, ui_attr(UI_OK));
	}
	refresh();
}

static void handle_scroll(monitor_app *app, int ch) {
	monitor_state *st = session_selected(app);
	if (!st)
		return;
	if (app->tab == 3 || app->tab == 4) {
		switch (ch) {
		case KEY_UP:
			st->scroll_y--;
			break;
		case KEY_DOWN:
			st->scroll_y++;
			break;
		case KEY_LEFT:
			st->scroll_x--;
			break;
		case KEY_RIGHT:
			st->scroll_x++;
			break;
		case KEY_PPAGE:
			st->scroll_y -= 10;
			break;
		case KEY_NPAGE:
			st->scroll_y += 10;
			break;
		case KEY_HOME:
			st->scroll_x = 0;
			st->scroll_y = 0;
			break;
		case KEY_END:
			st->scroll_x = INT_MAX;
			st->scroll_y = INT_MAX;
			break;
		case KEY_MOUSE: {
			MEVENT me;
			if (getmouse(&me) == OK) {
				if (me.bstate & BUTTON4_PRESSED)
					st->scroll_y--;
				else if (me.bstate & BUTTON5_PRESSED)
					st->scroll_y++;
			}
			break;
		}
		}
	}
}

static void handle_sessions_key(monitor_app *app, int ch) {
	if (app->n_sessions <= 0)
		return;
	if (ch == KEY_UP)
		session_switch(app, -1);
	else if (ch == KEY_DOWN)
		session_switch(app, 1);
	else if (ch == KEY_HOME) {
		for (int i = 0; i < MAX_SESSIONS; i++)
			if (app->sessions[i].used) {
				app->sel = i;
				break;
			}
	} else if (ch == KEY_END) {
		for (int i = MAX_SESSIONS - 1; i >= 0; i--)
			if (app->sessions[i].used) {
				app->sel = i;
				break;
			}
	} else if (ch == '\n' || ch == KEY_ENTER) {
		app->tab = 1;
	}
}

static int try_connect(const struct addrinfo *list) {
	for (const struct addrinfo *ai = list; ai; ai = ai->ai_next) {
		int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (fd < 0)
			continue;
		if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0)
			return fd;
		int saved = errno;
		close(fd);
		errno = saved;
	}
	return -1;
}

static int connect_monitor(const char *address, int retry_ms, int max_wait_ms) {
	struct addrinfo *list;
	int				 rc = monitor_resolve(address, 0, &list);
	if (rc != 0) {
		fprintf(stderr, "Invalid monitor address %s: %s\n", address, gai_strerror(rc));
		return -1;
	}
	int		 fd		= -1;
	uint64_t waited = 0;
	while (!ui_interrupt && (fd = try_connect(list)) < 0) {
		if (max_wait_ms >= 0 && waited >= (uint64_t)max_wait_ms) {
			fprintf(stderr, "Cannot connect to %s: %s\n", address, strerror(errno));
			break;
		}
		if (waited == 0)
			fprintf(stderr, "Waiting for monitor at %s...\n", address);
		usleep((useconds_t)retry_ms * 1000);
		waited += retry_ms;
	}
	freeaddrinfo(list);
	return fd;
}

int main(int argc, char **argv) {
	const char *address = (argc > 1) ? argv[1] : MONITOR_DEFAULT_ADDRESS;
	ui_install_interrupt();

	int fd = connect_monitor(address, 200, 10000);
	if (fd < 0)
		return 1;

	setlocale(LC_ALL, "");
	if (ui_init() < 0) {
		close(fd);
		return 1;
	}
	nodelay(stdscr, TRUE);
	curs_set(0);
	mousemask(ALL_MOUSE_EVENTS, NULL);

	static monitor_app app;
	memset(&app, 0, sizeof(app));

	char linebuf[16384];
	int	 linepos = 0;

	while (!ui_interrupt) {
		fd_set rfds;
		FD_ZERO(&rfds);
		FD_SET(fd, &rfds);
		struct timeval tv = {0, 100000};
		int			   rv = select(fd + 1, &rfds, NULL, NULL, &tv);
		if (rv > 0) {
			char	buf[4096];
			ssize_t n = read(fd, buf, sizeof(buf));
			if (n <= 0)
				break;
			for (ssize_t i = 0; i < n; i++) {
				if (buf[i] == '\n' || linepos >= (int)sizeof(linebuf) - 1) {
					linebuf[linepos] = '\0';
					if (linepos > 0) {
						struct json_object *root = json_tokener_parse(linebuf);
						if (root) {
							process_event(&app, root);
							json_object_put(root);
						}
					}
					linepos = 0;
				} else {
					linebuf[linepos++] = buf[i];
				}
			}
		}

		int ch;
		while (!ui_interrupt && (ch = getch()) != ERR) {
			if (ch == 'q' || ch == 'Q')
				goto done;
			if (ch == KEY_RESIZE)
				continue;
			if (ch >= '1' && ch < '1' + VIEW_COUNT) {
				app.tab = ch - '1';
				continue;
			}
			if (ch == '\t' || ch == ' ') {
				app.tab = (app.tab + 1) % VIEW_COUNT;
				continue;
			}
			if (ch == KEY_BTAB) {
				app.tab = (app.tab + VIEW_COUNT - 1) % VIEW_COUNT;
				continue;
			}
			if (ch == '[' || ch == '{' || ch == 'p' || ch == 'P') {
				session_switch(&app, -1);
				continue;
			}
			if (ch == ']' || ch == '}' || ch == 'n' || ch == 'N') {
				session_switch(&app, 1);
				continue;
			}
			if (ch == 'o' || ch == 'O') {
				app.tab = 1;
				continue;
			}
			if (ch == 'r' || ch == 'R') {
				app.tab = 2;
				continue;
			}
			if (ch == 'h' || ch == 'H') {
				app.tab = 3;
				continue;
			}
			if (ch == 's' || ch == 'S') {
				app.tab = 4;
				continue;
			}
			if (ch == 'c' || ch == 'C') {
				monitor_state *st = session_selected(&app);
				if (st) {
					st->output_len = 0;
					st->output[0]  = '\0';
				}
				continue;
			}
			if (ch == 'd' || ch == 'D') {
				monitor_state *st = session_selected(&app);
				if (dump_experts(st))
					snprintf(app.dump_msg, sizeof(app.dump_msg), "dumped to /tmp/experts.txt");
				else
					snprintf(app.dump_msg, sizeof(app.dump_msg),
							 !st || st->n_experts <= 0 ? "no expert data" : "dump failed");
				continue;
			}
			if (app.tab == 0)
				handle_sessions_key(&app, ch);
			else
				handle_scroll(&app, ch);
		}

		render(&app);
	}

done:
	ui_shutdown();
	close(fd);
	return 0;
}
