#include "menu.h"

#include "common.h"
#include "dialog.h"
#include "diffusion/diffusion.h"
#include "loader/loader.h"
#include "log.h"
#include "settings.h"
#include "settings_page.h"
#include "tts/tts.h"
#include "ui.h"

#include <string.h>

#define MENU_CHROME_ROWS 8
#define MENU_MIN_COL_W 30

static const char *menu_display_name(const char *name, char *out, size_t cap) {
	snprintf(out, cap, "%s", name);
	for (char *p = out; *p; p++)
		if (*p == '_')
			*p = ' ';
	return out;
}

typedef enum {
	KIND_LANGUAGE,
	KIND_TTS,
	KIND_DIFFUSION,
	KIND_COUNT,
} model_kind;

static const char *const KIND_LABELS[KIND_COUNT] = {" Language ", " TTS ", " Diffusion "};

typedef struct {
	sc_entry   entries[SC_MAX_CONFIGS];
	model_kind kinds[SC_MAX_CONFIGS];
	int		   visible[SC_MAX_CONFIGS];
	int		   n_entries;
	int		   n;
	model_kind tab;
	int		   sel;
	int		   vis_top;
	bool	   server_mode;
	int		   col_w;
} menu_state;

static struct {
	char	   name[SC_NAME_MAX];
	bool	   server_mode;
	model_kind tab;
} memory;

static struct {
	char	   path[SC_PATH_MAX];
	model_kind kind;
} kind_cache[SC_MAX_CONFIGS];
static int n_cached_kinds;

void menu_select(const char *name) {
	snprintf(memory.name, sizeof(memory.name), "%s", name);
}

static void menu_measure(menu_state *m) {
	int w = MENU_MIN_COL_W;
	for (int i = 0; i < m->n_entries; i++) {
		char disp[SC_NAME_MAX];
		int	 name_w = ui_disp_width(menu_display_name(m->entries[i].name, disp, sizeof(disp))) + 4;
		if (name_w > w)
			w = name_w;
	}
	m->col_w = w;
}

static model_kind probe_kind(const char *model_path) {
	gguf_ctx  g;
	log_level saved = log_get_level();
	log_set_level((log_level)(LOG_ERROR + 1));
	status_code loaded = loader_load_metadata(&g, model_path);
	log_set_level(saved);
	if (loaded != OK)
		return KIND_LANGUAGE;
	model_kind kind = KIND_LANGUAGE;
	if (diffusion_probe_gguf(&g))
		kind = KIND_DIFFUSION;
	else if (tts_probe_gguf(&g))
		kind = KIND_TTS;
	gguf_free(&g);
	return kind;
}

static model_kind cached_kind(const char *model_path) {
	for (int i = 0; i < n_cached_kinds; i++)
		if (strcmp(kind_cache[i].path, model_path) == 0)
			return kind_cache[i].kind;
	model_kind kind = probe_kind(model_path);
	if (n_cached_kinds < SC_MAX_CONFIGS) {
		snprintf(kind_cache[n_cached_kinds].path, SC_PATH_MAX, "%s", model_path);
		kind_cache[n_cached_kinds++].kind = kind;
	}
	return kind;
}

static model_kind entry_kind(const sc_entry *entry) {
	saved_config *sc = xnew0(saved_config, 1);
	char		  warn[SC_WARN_MAX], err[SC_ERR_MAX];
	model_kind	  kind = KIND_LANGUAGE;
	if (sc_load_lenient(entry->path, sc, warn, sizeof(warn), err, sizeof(err)) >= 0) {
		sc_resolve_model_paths(sc);
		kind = cached_kind(sc->model);
	}
	xfree(sc);
	return kind;
}

static const sc_entry *menu_selected(const menu_state *m) {
	return &m->entries[m->visible[m->sel]];
}

static bool menu_tab_empty(const menu_state *m, model_kind tab) {
	for (int i = 0; i < m->n_entries; i++)
		if (m->kinds[i] == tab)
			return false;
	return true;
}

static void menu_show_tab(menu_state *m, model_kind tab) {
	m->tab = tab;
	m->n   = 0;
	for (int i = 0; i < m->n_entries; i++)
		if (m->kinds[i] == tab)
			m->visible[m->n++] = i;
	m->sel = MIN(m->sel, MAX(m->n - 1, 0));
}

static void menu_switch_tab(menu_state *m, int dir) {
	int tab = (int)m->tab;
	for (int step = 1; step < KIND_COUNT; step++) {
		tab = (tab + dir + KIND_COUNT) % KIND_COUNT;
		if (menu_tab_empty(m, (model_kind)tab))
			continue;
		m->sel	   = 0;
		m->vis_top = 0;
		menu_show_tab(m, (model_kind)tab);
		return;
	}
}

static void menu_reload(menu_state *m) {
	char err[SC_ERR_MAX];
	int	 n = sc_list(m->entries, SC_MAX_CONFIGS, err, sizeof(err));
	if (n < 0) {
		ui_message("Could not list configs", err, true);
		n = 0;
	}
	m->n_entries = n;
	for (int i = 0; i < n; i++)
		m->kinds[i] = entry_kind(&m->entries[i]);
	menu_measure(m);
	menu_show_tab(m, m->tab);
	if (m->n == 0)
		menu_switch_tab(m, 1);
}

static void menu_select_remembered(menu_state *m) {
	for (int i = 0; i < m->n_entries; i++) {
		if (strcmp(m->entries[i].name, memory.name) != 0)
			continue;
		menu_show_tab(m, m->kinds[i]);
		for (int row = 0; row < m->n; row++)
			if (m->visible[row] == i)
				m->sel = row;
		return;
	}
}

static int menu_shown(const menu_state *m) {
	return MIN(m->n, MAX(LINES - MENU_CHROME_ROWS, 1));
}

static void menu_scroll(menu_state *m) {
	if (m->n == 0)
		return;
	int shown = menu_shown(m);
	if (m->sel < m->vis_top)
		m->vis_top = m->sel;
	if (m->sel >= m->vis_top + shown)
		m->vis_top = m->sel - shown + 1;
	m->vis_top = MIN(m->vis_top, m->n - shown);
	m->vis_top = MAX(m->vis_top, 0);
}

static void menu_draw_mode_line(int y, bool server_mode) {
	static const char chat_label[]	 = "[chat]";
	static const char server_label[] = "[server]";
	int				  total			 = (int)strlen(chat_label) + 3 + (int)strlen(server_label);
	int				  x0			 = (COLS - total) / 2;
	if (x0 < 0)
		x0 = 0;
	ui_putn(y, x0, chat_label, (int)strlen(chat_label),
			server_mode ? ui_attr(UI_DIM) : (A_REVERSE | A_BOLD));
	int xs = x0 + (int)strlen(chat_label) + 3;
	ui_putn(y, xs, server_label, (int)strlen(server_label),
			server_mode ? (A_REVERSE | A_BOLD) : ui_attr(UI_DIM));
}

static void menu_draw_tabs(int y, const menu_state *m) {
	int width = -1;
	for (int k = 0; k < KIND_COUNT; k++)
		if (!menu_tab_empty(m, (model_kind)k))
			width += (int)strlen(KIND_LABELS[k]) + 1;
	int x = MAX((COLS - width) / 2, 0);
	for (int k = 0; k < KIND_COUNT; k++) {
		if (menu_tab_empty(m, (model_kind)k))
			continue;
		int len = (int)strlen(KIND_LABELS[k]);
		ui_putn(y, x, KIND_LABELS[k], len,
				k == (int)m->tab ? (A_REVERSE | A_BOLD) : ui_attr(UI_DIM));
		x += len + 1;
	}
}

static void menu_draw(menu_state *m) {
	erase();

	int shown	  = menu_shown(m);
	int list_rows = MAX(shown, 1);
	int total_h	  = MENU_CHROME_ROWS - 2 + list_rows;
	int y		  = MAX((LINES - 1 - total_h) / 2, 0);
	int x		  = MAX((COLS - m->col_w) / 2, 0);

	ui_center(y++, "kappai", ui_attr(UI_TITLE));
	y++;
	menu_draw_mode_line(y++, m->server_mode);
	y++;
	menu_draw_tabs(y++, m);
	y++;

	if (m->n == 0)
		ui_cell(y, x, m->col_w, "(no saved configs)", ui_attr(UI_DIM));
	for (int i = 0; i < shown; i++) {
		int	   idx	= m->vis_top + i;
		chtype attr = (idx == m->sel) ? (A_REVERSE | A_BOLD) : 0;
		char   disp[SC_NAME_MAX];
		ui_cell(y + i, x, m->col_w,
				menu_display_name(m->entries[m->visible[idx]].name, disp, sizeof(disp)), attr);
	}
	if (m->n > shown) {
		char pos[32];
		snprintf(pos, sizeof(pos), "(%d/%d)", m->sel + 1, m->n);
		ui_center(y + list_rows, pos, ui_attr(UI_DIM));
	}
	ui_putn(LINES - 1, 2,
			"Esc: quit   Enter: run   S: settings   N: new   E: edit   X: delete   "
			"Left/Right: mode   Tab: category",
			COLS - 4, ui_attr(UI_DIM));
	refresh();
}

static void menu_help(void) {
	ui_message("Help",
			   "Up/Down, PgUp/PgDn, Home/End: select   Enter: run\nE: edit   N: new   X: delete "
			   "(with confirm)\nS: settings page (models directory, Hugging Face downloads)\n"
			   "Left/Right: switch chat / OpenAI-server run mode\nTab/Shift-Tab: switch "
			   "category\nR: rescan the config directory\n"
			   "H or F1: this help   Esc: quit",
			   false);
}

static void menu_delete(menu_state *m) {
	char disp[SC_NAME_MAX];
	char msg[SC_NAME_MAX + 64];
	snprintf(msg, sizeof(msg), "Are you sure you want to delete '%s'?",
			 menu_display_name(menu_selected(m)->name, disp, sizeof(disp)));
	if (tui_settings_get()->confirm_delete && !ui_confirm("Delete config", msg))
		return;
	char err[SC_ERR_MAX];
	if (sc_delete(menu_selected(m), err, sizeof(err)) < 0) {
		ui_message("Delete failed", err, true);
		return;
	}
	menu_reload(m);
}

static int menu_finish(const menu_state *m, menu_result *out, menu_action action) {
	out->action		 = action;
	out->server_mode = m->server_mode;
	if (m->n > 0) {
		out->entry = *menu_selected(m);
		menu_select(menu_selected(m)->name);
	}
	memory.server_mode = m->server_mode;
	memory.tab		   = m->tab;
	return 0;
}

static bool menu_has_selection(const menu_state *m) {
	return m->n > 0;
}

int menu_run(menu_result *out) {
	menu_state m;
	memset(&m, 0, sizeof(m));
	static bool started;
	if (!started) {
		memory.server_mode = tui_settings_get()->default_server;
		started			   = true;
	}
	m.server_mode = memory.server_mode;
	m.tab		  = memory.tab;
	menu_reload(&m);
	menu_select_remembered(&m);

	for (;;) {
		menu_scroll(&m);
		menu_draw(&m);

		int ch = ui_getch();
		if (ch == KBD_INTERRUPT)
			return menu_finish(&m, out, MENU_QUIT);
		if (ch == KEY_RESIZE)
			continue;

		switch (ch) {
		case KEY_UP:
			if (menu_has_selection(&m))
				m.sel = (m.sel + m.n - 1) % m.n;
			break;
		case KEY_DOWN:
			if (menu_has_selection(&m))
				m.sel = (m.sel + 1) % m.n;
			break;
		case KEY_PPAGE:
			m.sel = MAX(m.sel - menu_shown(&m), 0);
			break;
		case KEY_NPAGE:
			m.sel = MIN(m.sel + menu_shown(&m), MAX(m.n - 1, 0));
			break;
		case KEY_HOME:
			m.sel = 0;
			break;
		case KEY_END:
			m.sel = MAX(m.n - 1, 0);
			break;
		case '\t':
			menu_switch_tab(&m, 1);
			break;
		case KEY_BTAB:
			menu_switch_tab(&m, -1);
			break;
		case KEY_RIGHT:
		case KEY_LEFT:
			m.server_mode = !m.server_mode;
			break;
		case '\n':
		case KEY_ENTER:
			if (!menu_has_selection(&m)) {
				beep();
				break;
			}
			return menu_finish(&m, out, MENU_RUN);
		case 'e':
		case 'E':
			if (!menu_has_selection(&m)) {
				beep();
				break;
			}
			return menu_finish(&m, out, MENU_EDIT);
		case 'x':
		case 'X':
			if (menu_has_selection(&m))
				menu_delete(&m);
			else
				beep();
			break;
		case 'n':
		case 'N':
			return menu_finish(&m, out, MENU_NEW);
		case 's':
		case 'S':
			settings_page_run();
			break;
		case 'r':
		case 'R':
			n_cached_kinds = 0;
			menu_reload(&m);
			break;
		case 'h':
		case 'H':
		case KEY_F(1):
			menu_help();
			break;
		case 27:
			return menu_finish(&m, out, MENU_QUIT);
		default:
			break;
		}
	}
}
