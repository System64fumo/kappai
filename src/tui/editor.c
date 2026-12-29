#include "editor.h"

#include "arch.h"
#include "backend/backend.h"
#include "chat_template.h"
#include "common.h"
#include "dialog.h"
#include "diffusion/diffusion.h"
#include "hcs.h"
#include "loader/loader.h"
#include "log.h"
#include "memory.h"
#include "model.h"
#include "model_picker.h"
#include "mtp.h"
#include "settings.h"
#include "tts/tts.h"
#include "ui.h"

#include <limits.h>
#include <string.h>
#include <sys/stat.h>

#define EDITOR_LABEL_W 18
#define EDITOR_NAME_LABEL "Name"
#define EDITOR_NAME_HINT "config file name, invalid characters are replaced with '_'"
#define EDITOR_DEV_MAX 16
#define EDITOR_HCS_PANEL_W 34
#define EDITOR_HCS_PANEL_MIN_COLS 100

#define EDITOR_MULTI_MAX 32

typedef struct {
	saved_config	  sc;
	char			  orig_name[SC_NAME_MAX];
	int				  tab;
	int				  row;
	int				  scroll;
	bool			  dirty;
	bool			  saved;
	char			  probe_path[SC_PATH_MAX];
	bool			  probed;
	bool			  probe_ok;
	bool			  probe_diffusion;
	bool			  probe_tts;
	bool			  probe_mtp;
	bool			  probe_ngram;
	reasoning_choices reasoning;
	int				  n_layers;
	int				  n_experts;
	int				  n_kv_layers;
	int				  n_kv_heads;
	int				  head_dim;
	int				  max_ctx;
	size_t			  dense_bytes;
	size_t			  table_bytes;
	size_t			  expert_bytes;
	size_t			  mtp_bytes;
	int				  pool_of[HCS_MAX_DEVICES];
	bool			  pool_is_host[HCS_MAX_DEVICES];
	int				  pool_n[HCS_MAX_DEVICES];
	int				  pool_devices[HCS_MAX_DEVICES][HCS_MAX_DEVICES];
	int				  n_pools;
	size_t			  pool_mem[HCS_MAX_DEVICES];
	size_t			  device_mem[HCS_MAX_DEVICES];
	char			  device_mem_name[HCS_MAX_DEVICES][BACKEND_DEVICE_NAME_MAX];
	char			  device_ident[HCS_MAX_DEVICES][64];
	char			  device_ident_name[HCS_MAX_DEVICES][BACKEND_DEVICE_NAME_MAX];
	bool			  ident_got[HCS_MAX_DEVICES];
	char			  status[160];
	int				  status_kind;
} editor_state;

typedef enum {
	HCS_REF_ENABLE,
	HCS_REF_CTX_SIZE,
	HCS_REF_NGRAM_CACHE,
	HCS_REF_SPACER,
	HCS_REF_ADD,
	HCS_REF_DEVICE,
	HCS_REF_TASKS,
	HCS_REF_LAYERS,
	HCS_REF_EXPERTS,
	HCS_REF_PINLIST,
	HCS_REF_COMPUTE_SHARE,
	HCS_REF_SEP,
	HCS_REF_POOL_TITLE,
	HCS_REF_POOL_PRIORITY,
	HCS_REF_POOL_LAYERS,
	HCS_REF_POOL_EXPERTS,
	HCS_REF_POOL_PINS,
	HCS_REF_STREAM,
	HCS_REF_PRELOAD,
	HCS_REF_SECTION_MAIN,
	HCS_REF_SECTION_MTP,
	HCS_REF_MTP_DEVICE,
	HCS_REF_MTP_INFO,
	HCS_REF_SECTION_VAE,
	HCS_REF_VAE_DEVICE,
	HCS_REF_SECTION_TEXT_ENCODER,
	HCS_REF_TEXT_ENCODER_DEVICE,
} hcs_ref_kind;

typedef struct {
	hcs_ref_kind kind;
	int			 device;
} hcs_ref;

static const field_desc HCS_CTX_FIELD = {
	.key	= "ctx_size",
	.label	= "Context size",
	.hint	= "0 = max trained limit",
	.type	= FLD_INT,
	.offset = offsetof(saved_config, ctx_size),
	.lo		= 0,
	.hi		= INT_MAX,
};

static const field_desc HCS_NGRAM_FIELD = {
	.key	= "ngram_cache_mb",
	.label	= "N-gram cache (MB)",
	.hint	= "RAM cap for on-disk n-gram rows, 0 = all in RAM",
	.type	= FLD_INT,
	.offset = offsetof(saved_config, ngram_cache_mb),
	.lo		= 0,
	.hi		= INT_MAX,
};

typedef struct {
	bool			  allow_unset;
	const hcs_config *h;
	int				  self;
	size_t			  field_offset;
	int				  total;
	const char		 *unit;
} count_validate_ud;

static const char EDITOR_HCS_ENABLE_HINT[] =
	"advanced memory, device, and compute routing controls";
static const char EDITOR_MODEL_DEVICE_HINT[] =
	"compute device to run on; with advanced controls enabled it is set in the Advanced tab";

static const char EDITOR_HCS_MOE_LAYERS_HINT[] =
	"non-expert layers held (attention, norms, shared weights), a number or '*' for the "
	"remainder (one '*' per config)";

#define HCS_REF_FIELD_COUNT 5

static const char *const HCS_FIELD_HINTS[HCS_REF_FIELD_COUNT] = {
	"compute device, <backend><n>",
	"phases this device runs; only cpu devices can run a single phase, together they must cover "
	"both",
	"transformer layers held, a number or '*' for the remainder (one '*' per config)",
	"expert cache capacity per layer on this device, including pins; a number, '*' for the "
	"remainder (one '*' per config) or empty for the default",
	"comma-separated expert ids or ranges pinned inside this memory pool's capacity, e.g. 3,17-20",
};

static const char EDITOR_HCS_POOL_HINT[] =
	"rank of this device type's memory pool for expert streaming; the highest pool above the "
	"host's gets the promoted experts; order is automatic when unset";

static bool editor_mtp_available(const editor_state *st);

static int editor_tab_count(void) {
	return SCHEMA_TAB_COUNT + 1;
}

static bool editor_tab_is_hcs(int tab) {
	return tab == SCHEMA_TAB_COUNT;
}

static const char *editor_tab_title(int tab) {
	if (editor_tab_is_hcs(tab))
		return "Advanced";
	const char *name = SCHEMA_TABS[tab].name;
	if (strcmp(name, "main") == 0)
		return "Main";
	if (strcmp(name, "diffusion") == 0)
		return "Diffusion";
	if (strcmp(name, "tts") == 0)
		return "TTS";
	if (strcmp(name, "llm") == 0)
		return "LLM";
	if (strcmp(name, "mtp") == 0)
		return "MTP";
	if (strcmp(name, "moe") == 0)
		return "MoE";
	if (strcmp(name, "ngram") == 0)
		return "N-Gram";
	if (strcmp(name, "sampling") == 0)
		return "Sampling";
	if (strcmp(name, "server") == 0)
		return "Server";
	return name;
}

static const schema_tab *editor_schema_tab(int tab) {
	return &SCHEMA_TABS[tab];
}

static bool editor_model_is_dense(const editor_state *st) {
	return st->probe_ok && st->n_experts == 0;
}

static bool editor_model_is_moe(const editor_state *st) {
	return st->probe_ok && st->n_experts > 0;
}

typedef struct {
	bool tasks;
	bool layers;
	bool experts;
	bool pins;
	bool add_devices;
	bool stream;
	bool preload;
	bool pools;
	bool priority;
} editor_hcs_caps;

static editor_hcs_caps editor_hcs_main_caps(const editor_state *st) {
	bool llm	   = st->probe_ok && !st->probe_diffusion && !st->probe_tts;
	bool moe	   = llm && editor_model_is_moe(st);
	bool diffusion = st->probe_diffusion;
	return (editor_hcs_caps){.tasks		  = llm,
							 .layers	  = llm,
							 .experts	  = moe,
							 .pins		  = moe && st->sc.moe_stream,
							 .add_devices = llm,
							 .stream	  = moe,
							 .preload	  = moe,
							 .pools		  = llm || diffusion,
							 .priority	  = moe};
}

static bool editor_field_visible(const editor_state *st, const schema_tab *tab,
								 const field_desc *f) {
	const char *name = tab->name;
	if (strcmp(name, "llm") == 0) {
		if (strcmp(f->key, "ctx_size") == 0)
			return !st->sc.hcs.enabled && !st->probe_diffusion && !st->probe_tts;
		if (strcmp(f->key, "ngram_cache_mb") == 0)
			return !st->sc.hcs.enabled && st->probe_ok && st->probe_ngram && !st->probe_diffusion &&
				   !st->probe_tts;
		if (strcmp(f->key, "reasoning") == 0 && st->reasoning.n == 0)
			return false;
		return !st->probe_diffusion && !st->probe_tts;
	}
	if (strcmp(name, "main") == 0) {
		if (strcmp(f->key, "model") == 0 || strcmp(f->key, "monitoring") == 0)
			return true;
		if (strcmp(f->key, "vocoder") == 0)
			return st->probe_tts;
		if (strcmp(f->key, "mtp_model") == 0)
			return st->probe_ok && !st->probe_diffusion && !st->probe_tts && !st->probe_mtp;
		if (strcmp(f->key, "vae") == 0 || strcmp(f->key, "llm") == 0)
			return st->probe_diffusion;
		return true;
	}
	if (strcmp(name, "sampling") == 0) {
		bool diffusion_option = strcmp(f->key, "negative_prompt") == 0 ||
								strcmp(f->key, "steps") == 0 || strcmp(f->key, "cfg_scale") == 0;
		if (st->probe_tts)
			return false;
		return st->probe_diffusion ? diffusion_option : !diffusion_option;
	}
	return true;
}

static int editor_visible_fields(const editor_state *st, int tab) {
	const schema_tab *t = editor_schema_tab(tab);
	int				  n = 0;
	for (int i = 0; i < t->n_fields; i++)
		if (editor_field_visible(st, t, &t->fields[i]))
			n++;
	return n;
}

static bool editor_tab_visible(const editor_state *st, int tab) {
	if (editor_tab_is_hcs(tab))
		return true;
	const char *name  = editor_schema_tab(tab)->name;
	bool		known = st->probe_ok || st->probe_diffusion || st->probe_tts;
	if (strcmp(name, "diffusion") == 0)
		return st->probe_diffusion;
	if (strcmp(name, "tts") == 0)
		return st->probe_tts;
	if (strcmp(name, "ngram") == 0)
		return false;
	if (strcmp(name, "mtp") == 0)
		return known && !st->probe_diffusion && !st->probe_tts && editor_mtp_available(st);
	if (strcmp(name, "llm") == 0)
		return known && !st->probe_diffusion && !st->probe_tts;
	if (strcmp(name, "sampling") == 0)
		return known && !st->probe_tts;
	if (strcmp(name, "moe") != 0)
		return true;
	return editor_model_is_moe(st) && !st->sc.hcs.enabled;
}

static int editor_tab_next_visible(const editor_state *st, int from, int dir) {
	int n = editor_tab_count();
	int t = from;
	do {
		t = (t + dir + n) % n;
	} while (!editor_tab_visible(st, t));
	return t;
}

static bool editor_hcs_compact(const editor_state *st) {
	return st->sc.hcs.enabled && COLS < EDITOR_HCS_PANEL_MIN_COLS;
}

static int editor_header_lines(const editor_state *st, int tab) {
	if (!editor_tab_is_hcs(tab) || !editor_hcs_compact(st))
		return 0;
	return editor_hcs_main_caps(st).layers ? (editor_model_is_moe(st) ? 2 : 1) : 0;
}

static int editor_hcs_split_rows(const editor_state *st);

static int editor_hcs_base_fields(const editor_state *st) {
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	if (caps.pools)
		return 1 + caps.tasks;
	return 1 + caps.tasks + caps.layers + caps.experts + caps.pins;
}

static int editor_hcs_fields_per_device(const editor_state *st) {
	return editor_hcs_base_fields(st) + editor_hcs_split_rows(st);
}

static int editor_hcs_stream_rows(const editor_state *st) {
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	return (caps.stream ? 1 : 0) + (caps.preload ? 1 : 0);
}

static int editor_hcs_ngram_rows(const editor_state *st) {
	return editor_hcs_main_caps(st).layers && st->probe_ngram ? 1 : 0;
}

static int editor_hcs_ctx_rows(const editor_state *st) {
	return editor_hcs_main_caps(st).layers ? 1 : 0;
}

static int editor_hcs_split_rows(const editor_state *st) {
	if (!editor_hcs_main_caps(st).layers || st->probe_diffusion || st->sc.hcs.n_devices < 2)
		return 0;
	return 1;
}

static int editor_hcs_pool_rows(const editor_state *st) {
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	return 2 + (caps.priority ? 1 : 0) + (caps.layers ? 1 : 0) + (caps.experts ? 1 : 0) + (caps.pins ? 1 : 0);
}

static bool editor_hcs_can_add(const editor_state *st) {
	return editor_hcs_main_caps(st).add_devices && st->sc.hcs.n_devices < HCS_MAX_DEVICES;
}

static size_t editor_rpc_mem_available(const char *spec) {
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 index = 0;
	if (backend_parse_device(spec, name, sizeof(name), &index) != 0 || strcmp(name, "rpc") != 0)
		return 0;
	log_level saved = log_get_level();
	log_set_level((log_level)(LOG_ERROR + 1));
	backend *be		   = NULL;
	size_t	 available = 0;
	if (backend_create(name, index, &be) == OK) {
		available = backend_mem_available(be);
		backend_destroy(be);
	}
	log_set_level(saved);
	return available;
}

static void editor_pools_read_memory(editor_state *st) {
	for (int p = 0; p < st->n_pools; p++) {
		st->pool_mem[p] = 0;
		if (st->pool_is_host[p])
			continue;
		int			i	 = st->pool_devices[p][0];
		const char *name = st->sc.hcs.devices[i].name;
		if (strcmp(st->device_mem_name[i], name) != 0) {
			st->device_mem[i] = editor_rpc_mem_available(name);
			snprintf(st->device_mem_name[i], sizeof(st->device_mem_name[i]), "%s", name);
		}
		st->pool_mem[p] = st->device_mem[i];
	}
}

static void editor_pools_build(editor_state *st) {
	hcs_config *h = &st->sc.hcs;
	if (hcs_normalize_pools(h))
		st->dirty = true;
	st->n_pools = 0;
	for (int i = 0; i < HCS_MAX_DEVICES; i++) {
		st->pool_of[i]		   = -1;
		st->pool_is_host[i]	   = false;
		st->ident_got[i]	   = false;
		st->device_ident[i][0] = '\0';
	}
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	if (!h->enabled || (!caps.layers && !st->probe_diffusion && !st->probe_tts))
		return;

	int next = 0;
	for (int i = 0; i < h->n_devices; i++) {
		bool shares_host =
			backend_device_is_host(h->devices[i].name) || backend_device_uma(h->devices[i].name);
		if (!shares_host) {
			st->pool_of[i] = next++;
			continue;
		}
		int pool = -1;
		for (int p = 0; p < next; p++)
			if (st->pool_is_host[p])
				pool = p;
		if (pool < 0) {
			pool				   = next++;
			st->pool_is_host[pool] = true;
		}
		st->pool_of[i] = pool;
	}

	if (next > 1) {
		for (int i = 0; i < h->n_devices; i++) {
			st->ident_got[i] =
				h->n_devices > 0 && strcmp(st->device_ident_name[i], h->devices[i].name) == 0;
		}
		for (int i = 0; i < h->n_devices; i++) {
			if (st->pool_of[i] < 0 || st->pool_is_host[st->pool_of[i]] || st->ident_got[i])
				continue;
			st->ident_got[i] = backend_device_identity(h->devices[i].name, st->device_ident[i],
													   sizeof(st->device_ident[i])) == OK;
			if (!st->ident_got[i])
				st->device_ident[i][0] = '\0';
			snprintf(st->device_ident_name[i], sizeof(st->device_ident_name[i]), "%s",
					 h->devices[i].name);
		}
		for (int i = 0; i < h->n_devices; i++) {
			if (st->pool_of[i] < 0 || st->pool_is_host[st->pool_of[i]] || !st->device_ident[i][0])
				continue;
			for (int j = 0; j < i; j++) {
				if (st->pool_of[j] < 0 || st->pool_is_host[st->pool_of[j]] ||
					!st->device_ident[j][0] || strcmp(st->device_ident[i], st->device_ident[j]))
					continue;
				int from = st->pool_of[i];
				int to	 = st->pool_of[j];
				for (int k = 0; k < h->n_devices; k++)
					if (st->pool_of[k] == from)
						st->pool_of[k] = to;
				break;
			}
		}

		int	 reindex[HCS_MAX_DEVICES];
		bool old_is_host[HCS_MAX_DEVICES];
		memcpy(old_is_host, st->pool_is_host, sizeof(old_is_host));
		int n_new = 0;
		int seen[HCS_MAX_DEVICES];
		memset(seen, 0, sizeof(seen));
		for (int i = 0; i < h->n_devices; i++) {
			if (st->pool_of[i] < 0 || seen[st->pool_of[i]])
				continue;
			seen[st->pool_of[i]]	  = 1;
			int old					  = st->pool_of[i];
			reindex[old]			  = n_new;
			st->pool_is_host[n_new++] = old_is_host[old];
		}
		for (int i = 0; i < h->n_devices; i++)
			if (st->pool_of[i] >= 0)
				st->pool_of[i] = reindex[st->pool_of[i]];
		next = n_new;
	}

	for (int p = 0; p < next; p++) {
		st->pool_n[p] = 0;
		for (int i = 0; i < h->n_devices; i++)
			if (st->pool_of[i] == p)
				st->pool_devices[p][st->pool_n[p]++] = i;
	}
	st->n_pools = next;
	if (caps.layers)
		editor_pools_read_memory(st);
}

static bool editor_pools_visible(const editor_state *st) {
	return st->sc.hcs.enabled && editor_hcs_main_caps(st).layers && st->n_pools >= 1;
}

static int editor_hcs_tail_rows(const editor_state *st) {
	return st->probe_diffusion ? 2 : 0;
}

static int editor_hcs_total_rows(const editor_state *st) {
	if (!st->sc.hcs.enabled)
		return 1;
	int stride		= editor_hcs_fields_per_device(st) + 1;
	int streams		= editor_hcs_stream_rows(st);
	int ctx			= editor_hcs_ctx_rows(st);
	int ngram		= editor_hcs_ngram_rows(st);
	int device_rows = st->probe_diffusion ? st->sc.hcs.n_devices : st->sc.hcs.n_devices * stride;
	int rows		= 2 + ctx + ngram + ((ctx || ngram) ? 1 : 0) + streams + device_rows +
					  (editor_hcs_can_add(st) ? 1 : 0);
	if (editor_pools_visible(st))
		rows += st->n_pools * editor_hcs_pool_rows(st) + 1;
	return rows + editor_hcs_tail_rows(st);
}

static hcs_ref editor_hcs_ref(const editor_state *st, int row) {
	if (row == 0)
		return (hcs_ref){HCS_REF_ENABLE, -1};
	int per	   = editor_hcs_fields_per_device(st);
	int stride = per + 1;
	int total  = editor_hcs_total_rows(st);
	int tail   = editor_hcs_tail_rows(st);
	if (tail > 0 && row >= total - tail) {
		int r = row - (total - tail);
		if (r == 0)
			return (hcs_ref){HCS_REF_VAE_DEVICE, -1};
		return (hcs_ref){HCS_REF_TEXT_ENCODER_DEVICE, -1};
	}
	if (row == 1)
		return (hcs_ref){HCS_REF_SPACER, -1};
	int r	  = row - 2;
	int ctx	  = editor_hcs_ctx_rows(st);
	int ngram = editor_hcs_ngram_rows(st);
	if (ctx) {
		if (r == 0)
			return (hcs_ref){HCS_REF_CTX_SIZE, -1};
		r--;
	}
	if (ngram) {
		if (r == 0)
			return (hcs_ref){HCS_REF_NGRAM_CACHE, -1};
		r--;
	}
	if ((ctx || ngram) && r == 0)
		return (hcs_ref){HCS_REF_SPACER, -1};
	if (ctx || ngram)
		r--;
	int streams = editor_hcs_stream_rows(st);
	if (streams) {
		if (r == 0)
			return (hcs_ref){HCS_REF_STREAM, -1};
		if (r == 1)
			return (hcs_ref){HCS_REF_PRELOAD, -1};
		if (r == 2)
			return (hcs_ref){HCS_REF_SPACER, -1};
		r -= 3;
	}
	int device_rows = st->probe_diffusion ? st->sc.hcs.n_devices : st->sc.hcs.n_devices * stride;
	if (r < device_rows) {
		if (st->probe_diffusion)
			return (hcs_ref){HCS_REF_DEVICE, r};
		int k = r % stride;
		if (k == per)
			return (hcs_ref){HCS_REF_SPACER, -1};
		int base = editor_hcs_base_fields(st);
		if (k >= base)
			return (hcs_ref){(hcs_ref_kind)(HCS_REF_COMPUTE_SHARE + k - base), r / stride};
		return (hcs_ref){(hcs_ref_kind)(HCS_REF_DEVICE + k), r / stride};
	}
	r -= device_rows;
	bool has_add = editor_hcs_can_add(st);
	if (has_add && r == 0)
		return (hcs_ref){HCS_REF_ADD, -1};
	if (has_add)
		r--;
	if (!editor_pools_visible(st))
		return (hcs_ref){HCS_REF_SPACER, -1};
	if (r == 0)
		return (hcs_ref){HCS_REF_SPACER, -1};
	r -= 1;
	editor_hcs_caps caps	  = editor_hcs_main_caps(st);
	int				pool_rows = editor_hcs_pool_rows(st);
	for (int p = 0; p < st->n_pools; p++) {
		if (r >= pool_rows) {
			r -= pool_rows;
			continue;
		}
		int k = 0;
		if (r == k++)
			return (hcs_ref){HCS_REF_POOL_TITLE, p};
		if (caps.priority && r == k++)
			return (hcs_ref){HCS_REF_POOL_PRIORITY, p};
		if (caps.layers && r == k++)
			return (hcs_ref){HCS_REF_POOL_LAYERS, p};
		if (caps.experts && r == k++)
			return (hcs_ref){HCS_REF_POOL_EXPERTS, p};
		if (caps.pins && r == k++)
			return (hcs_ref){HCS_REF_POOL_PINS, p};
		return (hcs_ref){HCS_REF_SPACER, -1};
	}
	return (hcs_ref){HCS_REF_SPACER, -1};
}

static int editor_tab_rows(const editor_state *st, int tab) {
	if (editor_tab_is_hcs(tab))
		return st->sc.hcs.enabled ? editor_hcs_total_rows(st) : 1;
	return editor_visible_fields(st, tab) + (tab == 0 ? 1 : 0) +
		   (tab == 0 && !st->sc.hcs.enabled ? 1 : 0);
}

static int editor_last_row(const editor_state *st, int tab) {
	return MAX(editor_tab_rows(st, tab) - 1, 0);
}

static bool editor_is_name_row(int tab, int row) {
	return tab == 0 && row == 0;
}

static bool editor_is_model_device_row(const editor_state *st, int tab, int row) {
	return tab == 0 && !st->sc.hcs.enabled && row == editor_visible_fields(st, 0) + 1;
}

static const field_desc *editor_field_at(const editor_state *st, int tab, int row) {
	const schema_tab *t = editor_schema_tab(tab);
	int				  k = row - (tab == 0 ? 1 : 0);
	for (int i = 0; i < t->n_fields; i++) {
		if (!editor_field_visible(st, t, &t->fields[i]))
			continue;
		if (k == 0)
			return &t->fields[i];
		k--;
	}
	return &t->fields[t->n_fields - 1];
}

static bool editor_row_is_spacer(const editor_state *st, int tab, int row) {
	if (!editor_tab_is_hcs(tab) || !st->sc.hcs.enabled)
		return false;
	hcs_ref_kind kind = editor_hcs_ref(st, row).kind;
	return kind == HCS_REF_SPACER || kind == HCS_REF_SEP || kind == HCS_REF_SECTION_MAIN ||
		   kind == HCS_REF_SECTION_MTP || kind == HCS_REF_SECTION_VAE ||
		   kind == HCS_REF_SECTION_TEXT_ENCODER;
}

static void editor_pools_build(editor_state *st);

static void editor_format_share(const editor_state *st, int share, char *val, size_t val_cap) {
	int total = 0;
	for (int i = 0; i < st->sc.hcs.n_devices; i++)
		total += st->sc.hcs.devices[i].compute_share;
	if (!total)
		snprintf(val, val_cap, "off");
	else
		snprintf(val, val_cap, "%.0f%%", 100.0 * share / total);
}

static void editor_hcs_row_text(const editor_state *st, int row, char *label, size_t label_cap,
								char *val, size_t val_cap) {
	const hcs_config *h	  = &st->sc.hcs;
	hcs_ref			  ref = editor_hcs_ref(st, row);
	label[0]			  = '\0';
	val[0]				  = '\0';
	if (ref.kind == HCS_REF_ENABLE) {
		snprintf(label, label_cap, "Advanced controls");
		snprintf(val, val_cap, "%s", h->enabled ? "on" : "off");
		return;
	}
	if (ref.kind == HCS_REF_CTX_SIZE) {
		snprintf(label, label_cap, "Context size");
		if (st->sc.ctx_size > 0)
			snprintf(val, val_cap, "%d", st->sc.ctx_size);
		else
			snprintf(val, val_cap, "max");
		return;
	}
	if (ref.kind == HCS_REF_NGRAM_CACHE) {
		snprintf(label, label_cap, "N-gram cache");
		if (st->sc.ngram_cache_mb > 0)
			snprintf(val, val_cap, "%d MB", st->sc.ngram_cache_mb);
		else
			snprintf(val, val_cap, "auto");
		return;
	}
	if (ref.kind == HCS_REF_ADD) {
		snprintf(label, label_cap, "+ Add device");
		return;
	}
	if (ref.kind == HCS_REF_SPACER)
		return;
	if (ref.kind == HCS_REF_SEP || ref.kind == HCS_REF_SECTION_MAIN ||
		ref.kind == HCS_REF_SECTION_MTP || ref.kind == HCS_REF_SECTION_VAE ||
		ref.kind == HCS_REF_SECTION_TEXT_ENCODER)
		return;
	if (ref.kind == HCS_REF_MTP_DEVICE) {
		snprintf(label, label_cap, "Device 1");
		const char *name = st->sc.mtp_device[0] ? st->sc.mtp_device : h->devices[0].name;
		backend_device_label(name, val, val_cap);
		return;
	}
	if (ref.kind == HCS_REF_VAE_DEVICE || ref.kind == HCS_REF_TEXT_ENCODER_DEVICE) {
		bool		vae	 = ref.kind == HCS_REF_VAE_DEVICE;
		const char *cur	 = vae ? st->sc.diffusion_vae_device : st->sc.diffusion_llm_device;
		const char *name = cur[0] ? cur : h->devices[0].name;
		snprintf(label, label_cap, "%s", vae ? "VAE device" : "Encoder device");
		backend_device_label(name, val, val_cap);
		return;
	}
	if (ref.kind == HCS_REF_STREAM) {
		snprintf(label, label_cap, "Expert streaming");
		snprintf(val, val_cap, "%s", st->sc.moe_stream ? "on" : "off");
		return;
	}
	if (ref.kind == HCS_REF_PRELOAD) {
		snprintf(label, label_cap, "Preload experts");
		snprintf(val, val_cap, "%s", st->sc.moe_preload ? "on" : "off");
		return;
	}

	const hcs_device *d = &h->devices[ref.device];
	char			  count[16];
	switch (ref.kind) {
	case HCS_REF_DEVICE:
		if (ref.device == 0 && st->probe_diffusion)
			snprintf(label, label_cap, "DiT device");
		else if (ref.device == 0 && st->probe_tts)
			snprintf(label, label_cap, "TTS device");
		else
			snprintf(label, label_cap, "Device %d", ref.device + 1);
		backend_device_label(d->name, val, val_cap);
		break;
	case HCS_REF_TASKS:
		snprintf(label, label_cap, "  Tasks");
		hcs_format_tasks(d->tasks, val, val_cap);
		break;
	case HCS_REF_LAYERS:
		snprintf(label, label_cap, "  Layers");
		snprintf(val, val_cap, "%s",
				 d->layers == HCS_COUNT_UNSET ? "(not set)"
											  : hcs_format_count(d->layers, count, sizeof(count)));
		break;
	case HCS_REF_COMPUTE_SHARE:
		snprintf(label, label_cap, "  Compute share");
		editor_format_share(st, d->compute_share, val, val_cap);
		break;
	case HCS_REF_PINLIST:
		snprintf(label, label_cap, "  Pins");
		snprintf(val, val_cap, "%s", d->pins[0] ? d->pins : "(none)");
		break;
	case HCS_REF_POOL_TITLE: {
		char devices[128];
		hcs_format_devices_subset(h, st->pool_devices[ref.device], st->pool_n[ref.device], devices,
								  sizeof(devices));
		snprintf(label, label_cap, "Memory pool %d", ref.device + 1);
		snprintf(val, val_cap, "%s", devices);
		break;
	}
	case HCS_REF_POOL_PRIORITY: {
		const hcs_device *rep = &st->sc.hcs.devices[st->pool_devices[ref.device][0]];
		snprintf(label, label_cap, "  Priority");
		if (rep->has_priority)
			snprintf(val, val_cap, "%d", rep->priority);
		else
			snprintf(val, val_cap, "auto");
		break;
	}
	case HCS_REF_POOL_LAYERS: {
		const hcs_device *rep = &st->sc.hcs.devices[st->pool_devices[ref.device][0]];
		snprintf(label, label_cap, "  Layers");
		snprintf(val, val_cap, "%s",
				 rep->layers == HCS_COUNT_UNSET
					 ? "(not set)"
					 : hcs_format_count(rep->layers, count, sizeof(count)));
		break;
	}
	case HCS_REF_POOL_EXPERTS: {
		const hcs_device *rep = &st->sc.hcs.devices[st->pool_devices[ref.device][0]];
		snprintf(label, label_cap, "  Experts");
		snprintf(val, val_cap, "%s",
				 rep->experts == HCS_COUNT_UNSET
					 ? "(default)"
					 : hcs_format_count(rep->experts, count, sizeof(count)));
		break;
	}
	case HCS_REF_POOL_PINS: {
		const hcs_device *rep = &st->sc.hcs.devices[st->pool_devices[ref.device][0]];
		snprintf(label, label_cap, "  Pins");
		snprintf(val, val_cap, "%s", rep->pins[0] ? rep->pins : "(none)");
		break;
	}
	default:
		snprintf(label, label_cap, "  Experts");
		snprintf(val, val_cap, "%s",
				 d->experts == HCS_COUNT_UNSET
					 ? "(default)"
					 : hcs_format_count(d->experts, count, sizeof(count)));
		break;
	}
}

static int editor_validate_field(const char *value, char *err, size_t errlen, void *ud) {
	const field_desc *f = ud;
	saved_config	  probe;
	return sc_parse_value(&probe, f, value, err, errlen);
}

static int editor_rows(const editor_state *st, int tab) {
	int rows = LINES - 5 - editor_header_lines(st, tab);
	if (rows < 1)
		rows = 1;
	return rows;
}

typedef struct {
	bool			  valid;
	bool			  probe_ok;
	bool			  diffusion;
	bool			  tts;
	bool			  mtp;
	bool			  ngram;
	reasoning_choices reasoning;
	int				  n_layers;
	int				  n_experts;
	int				  n_kv_layers;
	int				  n_kv_heads;
	int				  head_dim;
	int				  max_ctx;
	size_t			  dense_bytes;
	size_t			  table_bytes;
	size_t			  expert_bytes;
	size_t			  mtp_bytes;
	char			  path[SC_PATH_MAX];
	off_t			  size;
	time_t			  mtime;
} editor_probe_cache;

static editor_probe_cache g_probe_cache;

typedef struct {
	bool   valid;
	char   path[SC_PATH_MAX];
	off_t  size;
	time_t mtime;
	size_t bytes;
} editor_mtp_ext_cache;

static editor_mtp_ext_cache g_mtp_ext_cache;

static size_t editor_mtp_external_bytes(const char *path) {
	if (!path || !*path)
		return 0;
	char resolved[SC_PATH_MAX];
	tui_resolve_path(path, resolved, sizeof(resolved));
	struct stat sb;
	if (stat(resolved, &sb) != 0)
		return 0;
	if (g_mtp_ext_cache.valid && strcmp(g_mtp_ext_cache.path, resolved) == 0 &&
		g_mtp_ext_cache.size == sb.st_size && g_mtp_ext_cache.mtime == sb.st_mtime)
		return g_mtp_ext_cache.bytes;

	size_t	 bytes = 0;
	gguf_ctx g;
	log_mute_push();
	if (loader_load_metadata(&g, resolved) == OK) {
		for (size_t i = 0; i < g.n_tensors; i++) {
			const gguf_tensor *t = &g.tensors[i];
			if (strstr(t->name, ".nextn.") || strncmp(t->name, "mtp.", 4) == 0)
				bytes += t->byte_size;
		}
		gguf_free(&g);
	}
	log_mute_pop();
	g_mtp_ext_cache = (editor_mtp_ext_cache){
		.valid = true, .size = sb.st_size, .mtime = sb.st_mtime, .bytes = bytes};
	snprintf(g_mtp_ext_cache.path, sizeof(g_mtp_ext_cache.path), "%s", resolved);
	return bytes;
}

static bool editor_mtp_available(const editor_state *st) {
	if (st->probe_mtp)
		return true;
	if (!st->sc.mtp_model[0])
		return false;
	if (editor_mtp_external_bytes(st->sc.mtp_model) > 0)
		return true;
	char resolved[SC_PATH_MAX];
	tui_resolve_path(st->sc.mtp_model, resolved, sizeof(resolved));
	struct stat sb;
	return stat(resolved, &sb) == 0 && S_ISREG(sb.st_mode);
}

static void editor_mtp_state_sync(editor_state *st) {
	if (editor_mtp_available(st))
		return;
	if (st->sc.mtp) {
		st->sc.mtp = false;
		st->dirty  = true;
	}
	bool changed = false;
	for (int i = 0; i < st->sc.hcs.n_devices; i++) {
		if (!(st->sc.hcs.devices[i].tasks & HCS_TASK_MTP))
			continue;
		st->sc.hcs.devices[i].tasks &= ~HCS_TASK_MTP;
		changed = true;
	}
	if (st->sc.mtp_device[0]) {
		st->sc.mtp_device[0] = '\0';
		changed				 = true;
	}
	if (changed)
		st->dirty = true;
}

static int editor_reasoning_index(const editor_state *st) {
	for (int i = 0; i < st->reasoning.n; i++)
		if (strcmp(st->reasoning.names[i], st->sc.reasoning) == 0)
			return i;
	return -1;
}

static void editor_reasoning_sync(editor_state *st) {
	if (st->reasoning.n == 0 || editor_reasoning_index(st) >= 0)
		return;
	snprintf(st->sc.reasoning, sizeof(st->sc.reasoning), "default");
	st->dirty = true;
}

static void editor_probe_metadata(editor_state *st, const char *model) {
	gguf_ctx g;
	log_mute_push();
	status_code s		= loader_load_metadata(&g, model);
	st->probe_ok		= false;
	st->probe_diffusion = false;
	st->probe_tts		= false;
	st->probe_mtp		= false;
	st->probe_ngram		= false;
	st->dense_bytes		= 0;
	st->table_bytes		= 0;
	st->expert_bytes	= 0;
	st->mtp_bytes		= 0;
	st->n_kv_heads		= 0;
	st->head_dim		= 0;
	st->max_ctx			= 0;
	st->reasoning.n		= 0;
	if (s == OK) {
		const char *chat_template = NULL;
		if (gguf_get_str(&g, "tokenizer.chat_template", &chat_template) == OK && chat_template)
			st->reasoning = chat_template_reasoning_choices(chat_template);
		st->probe_ok =
			model_probe_shape_gguf(&g, &st->n_layers, &st->n_experts, &st->n_kv_layers) == OK;
		st->probe_diffusion = diffusion_probe_gguf(&g);
		st->probe_tts		= tts_probe_gguf(&g);
		st->probe_mtp		= mtp_probe_gguf(&g) >= 0;
		const arch_info *ai = arch_lookup(arch_detect(&g));
		st->probe_ngram		= !st->probe_diffusion && !st->probe_tts && ai && ai->has_ngram_ple;
		const char *prefix	= NULL;
		int32_t		n_heads = 0, embd = 0;
		char		key[192];
		if (gguf_get_str(&g, "general.architecture", &prefix) == OK && prefix) {
			snprintf(key, sizeof(key), "%s.attention.head_count", prefix);
			gguf_get_i32(&g, key, &n_heads);
			snprintf(key, sizeof(key), "%s.attention.head_count_kv", prefix);
			gguf_get_i32(&g, key, &st->n_kv_heads);
			snprintf(key, sizeof(key), "%s.attention.key_length", prefix);
			gguf_get_i32(&g, key, &st->head_dim);
			if (st->head_dim <= 0) {
				snprintf(key, sizeof(key), "%s.embedding_length", prefix);
				gguf_get_i32(&g, key, &embd);
				if (n_heads > 0)
					st->head_dim = embd / n_heads;
			}
			snprintf(key, sizeof(key), "%s.context_length", prefix);
			gguf_get_i32(&g, key, &st->max_ctx);
		}
		if (st->n_kv_heads <= 0)
			st->n_kv_heads = n_heads;
		for (size_t i = 0; i < g.n_tensors; i++) {
			const gguf_tensor *t = &g.tensors[i];
			if (gguf_tensor_name_is_expert(t->name))
				st->expert_bytes += t->byte_size;
			else
				st->dense_bytes += t->byte_size;
			if (strstr(t->name, ".nextn.") || strncmp(t->name, "mtp.", 4) == 0)
				st->mtp_bytes += t->byte_size;
			else if (strncmp(t->name, "blk.", 4) != 0)
				st->table_bytes += t->byte_size;
		}
		gguf_free(&g);
	}
	log_mute_pop();
}

static void editor_refresh_probe(editor_state *st) {
	char		model[SC_PATH_MAX];
	struct stat sb;
	tui_resolve_path(st->sc.model, model, sizeof(model));
	if (st->probed && strcmp(st->probe_path, model) == 0)
		return;
	snprintf(st->probe_path, sizeof(st->probe_path), "%s", model);
	st->probed = true;

	bool stat_ok = stat(model, &sb) == 0;
	if (stat_ok && g_probe_cache.valid && strcmp(g_probe_cache.path, model) == 0 &&
		g_probe_cache.mtime == sb.st_mtime && g_probe_cache.size == sb.st_size) {
		st->probe_ok		= g_probe_cache.probe_ok;
		st->probe_diffusion = g_probe_cache.diffusion;
		st->probe_tts		= g_probe_cache.tts;
		st->probe_mtp		= g_probe_cache.mtp;
		st->probe_ngram		= g_probe_cache.ngram;
		st->reasoning		= g_probe_cache.reasoning;
		st->n_layers		= g_probe_cache.n_layers;
		st->n_experts		= g_probe_cache.n_experts;
		st->n_kv_layers		= g_probe_cache.n_kv_layers;
		st->n_kv_heads		= g_probe_cache.n_kv_heads;
		st->head_dim		= g_probe_cache.head_dim;
		st->max_ctx			= g_probe_cache.max_ctx;
		st->dense_bytes		= g_probe_cache.dense_bytes;
		st->table_bytes		= g_probe_cache.table_bytes;
		st->expert_bytes	= g_probe_cache.expert_bytes;
		st->mtp_bytes		= g_probe_cache.mtp_bytes;
	} else {
		editor_probe_metadata(st, model);
		if (stat_ok) {
			g_probe_cache = (editor_probe_cache){.valid		   = true,
												 .probe_ok	   = st->probe_ok,
												 .diffusion	   = st->probe_diffusion,
												 .tts		   = st->probe_tts,
												 .mtp		   = st->probe_mtp,
												 .ngram		   = st->probe_ngram,
												 .reasoning	   = st->reasoning,
												 .n_layers	   = st->n_layers,
												 .n_experts	   = st->n_experts,
												 .n_kv_layers  = st->n_kv_layers,
												 .n_kv_heads   = st->n_kv_heads,
												 .head_dim	   = st->head_dim,
												 .max_ctx	   = st->max_ctx,
												 .dense_bytes  = st->dense_bytes,
												 .table_bytes  = st->table_bytes,
												 .expert_bytes = st->expert_bytes,
												 .mtp_bytes	   = st->mtp_bytes,
												 .size		   = sb.st_size,
												 .mtime		   = sb.st_mtime};
			snprintf(g_probe_cache.path, sizeof(g_probe_cache.path), "%s", model);
		}
	}
	editor_reasoning_sync(st);
	editor_pools_build(st);
	if (!editor_model_is_dense(st))
		return;
	for (int i = 0; i < st->sc.hcs.n_devices; i++) {
		hcs_device *d = &st->sc.hcs.devices[i];
		if (d->experts == HCS_COUNT_UNSET || d->experts == 0)
			continue;
		d->experts		= HCS_COUNT_UNSET;
		d->has_priority = false;
		st->dirty		= true;
	}
	for (int i = 0; i < st->sc.hcs.n_devices; i++) {
		if (!st->sc.hcs.devices[i].pins[0])
			continue;
		st->sc.hcs.devices[i].pins[0] = '\0';
		st->dirty					  = true;
	}
}

static void editor_scroll(editor_state *st) {
	int rows = editor_rows(st, st->tab);
	if (st->row < st->scroll)
		st->scroll = st->row;
	if (st->row >= st->scroll + rows)
		st->scroll = st->row - rows + 1;
	if (st->scroll < 0)
		st->scroll = 0;
}

static void editor_move_row(editor_state *st, int target, int dir) {
	int last = editor_last_row(st, st->tab);
	target	 = MIN(MAX(target, 0), last);
	while (target >= 0 && target <= last && editor_row_is_spacer(st, st->tab, target))
		target += dir;
	if (target >= 0 && target <= last)
		st->row = target;
}

static void editor_snap_row(editor_state *st) {
	st->row = MIN(st->row, editor_last_row(st, st->tab));
	if (!editor_row_is_spacer(st, st->tab, st->row))
		return;
	editor_move_row(st, st->row + 1, 1);
	if (editor_row_is_spacer(st, st->tab, st->row))
		editor_move_row(st, st->row - 1, -1);
}

static void editor_switch_tab(editor_state *st, int tab) {
	st->tab		  = tab;
	st->scroll	  = 0;
	st->status[0] = '\0';
	editor_snap_row(st);
}

static void editor_set_status(editor_state *st, int kind, const char *msg) {
	snprintf(st->status, sizeof(st->status), "%.*s", (int)sizeof(st->status) - 1, msg);
	st->status_kind = kind;
}

static void editor_draw_value(int y, int x, int w, const char *val, bool selected) {
	if (w < 8)
		w = 8;
	int vw = w - 4;
	if (selected) {
		ui_putn(y, x, "  ", 2, A_REVERSE);
		ui_putn(y, x + 2, val, vw, A_REVERSE);
		int used = MIN(ui_disp_width(val), vw);
		ui_fill(y, x + 2 + used, 1, vw - used, A_REVERSE);
		ui_putn(y, x + w - 2, "  ", 2, A_REVERSE);
	} else {
		ui_putn(y, x + 2, val, vw, 0);
	}
}

static void editor_draw_tabs(const editor_state *st) {
	int tx = 2;
	for (int t = 0; t < editor_tab_count(); t++) {
		if (!editor_tab_visible(st, t))
			continue;
		char label[48];
		snprintf(label, sizeof(label), " %s ", editor_tab_title(t));
		int	   w	= (int)strlen(label);
		chtype attr = (t == st->tab) ? (A_REVERSE | A_BOLD) : ui_attr(UI_DIM);
		ui_putn(0, tx, label, w, attr);
		tx += w + 2;
	}

	move(1, 1);
	attron(ui_attr(UI_DIM));
	for (int i = 1; i < COLS - 1; i++)
		addch(ACS_HLINE);
	attroff(ui_attr(UI_DIM));
}

static const char *editor_row_hint(const editor_state *st, char *label_buf, size_t label_cap,
								   char *value_buf, size_t value_cap);

static bool editor_hcs_panel_visible(const editor_state *st) {
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	return editor_tab_is_hcs(st->tab) && st->sc.hcs.enabled &&
		   (caps.layers || st->probe_diffusion || st->probe_tts) && !editor_hcs_compact(st);
}

static void editor_draw_rows(const editor_state *st) {
	int value_x	 = 3 + EDITOR_LABEL_W + 2;
	int right	 = editor_hcs_panel_visible(st) ? COLS - EDITOR_HCS_PANEL_W - 3 : COLS - 2;
	int value_w	 = right - value_x;
	int rows	 = editor_rows(st, st->tab);
	int tab_rows = editor_tab_rows(st, st->tab);
	int shown	 = MIN(rows, tab_rows - st->scroll);
	int top		 = 2 + editor_header_lines(st, st->tab);

	for (int i = 0; i < shown; i++) {
		int row = st->scroll + i;
		int y	= top + i;
		if (editor_tab_is_hcs(st->tab) && st->sc.hcs.enabled) {
			hcs_ref_kind kind = editor_hcs_ref(st, row).kind;
			if (kind == HCS_REF_SECTION_MAIN || kind == HCS_REF_SECTION_MTP ||
				kind == HCS_REF_SECTION_VAE || kind == HCS_REF_SECTION_TEXT_ENCODER) {
				char		title[24];
				const char *section = kind == HCS_REF_SECTION_MAIN	? "Main"
									  : kind == HCS_REF_SECTION_MTP ? "MTP"
									  : kind == HCS_REF_SECTION_VAE ? "VAE"
																	: "Text Encoder";
				snprintf(title, sizeof(title), "[ %s ]", section);
				attron(ui_attr(UI_DIM));
				for (int x = 2; x < right; x++)
					mvaddch(y, x, ACS_HLINE);
				attroff(ui_attr(UI_DIM));
				ui_putn(y, 4, title, (int)strlen(title), A_BOLD);
				continue;
			}
		}
		if (editor_row_is_spacer(st, st->tab, row))
			continue;
		bool			  is_name_row = editor_is_name_row(st->tab, row);
		bool			  selected	  = (row == st->row);
		const field_desc *f			  = NULL;
		char			  label[EDITOR_LABEL_W + 8];
		char			  vbuf[SC_SYSTEM_MAX + 16];
		const char		 *val;

		if (editor_tab_is_hcs(st->tab)) {
			editor_hcs_row_text(st, row, label, sizeof(label), vbuf, sizeof(vbuf));
			val = vbuf;
		} else if (is_name_row) {
			snprintf(label, sizeof(label), "%s", EDITOR_NAME_LABEL);
			val = st->sc.name;
		} else if (editor_is_model_device_row(st, st->tab, row)) {
			snprintf(label, sizeof(label), "Device");
			val = st->sc.hcs.devices[0].name;
		} else {
			f = editor_field_at(st, st->tab, row);
			snprintf(label, sizeof(label), "%s", f->label);
			val = sc_format_value(&st->sc, f, vbuf, sizeof(vbuf), true);
		}

		if (selected)
			ui_putn(y, 1, ">", 1, A_BOLD);
		ui_putn(y, 3, label, EDITOR_LABEL_W, selected ? A_BOLD : ui_attr(UI_DIM));
		editor_draw_value(y, value_x, value_w, val, selected);
	}
}

static void editor_hcs_summary(int n, int assigned, bool stream, char *out, size_t cap) {
	if (assigned == n)
		snprintf(out, cap, "all satisfied");
	else if (assigned < n)
		snprintf(out, cap, "%d %s", n - assigned, stream ? "streamed" : "unassigned");
	else
		snprintf(out, cap, "%d over-assigned", assigned - n);
}

static chtype editor_hcs_summary_attr(int assigned, int total, bool streamed) {
	return assigned == total ? ui_attr(UI_OK) : streamed ? ui_attr(UI_WARN) : ui_attr(UI_ERR);
}

static void editor_draw_hcs_compact_line(const editor_state *st, int y, hcs_field field,
										 int total) {
	const char *name = field == HCS_FIELD_EXPERTS ? "experts" : "layers";
	int			held[HCS_MAX_DEVICES];
	int			assigned = hcs_resolve_counts(&st->sc.hcs, field, total, held);
	bool		stream	 = field == HCS_FIELD_EXPERTS && st->sc.moe_stream;
	char		summary[48];
	char		line[128];
	editor_hcs_summary(total, assigned, stream, summary, sizeof(summary));
	snprintf(line, sizeof(line), "%s: %d total, %d assigned, %s", name, total, MIN(assigned, total),
			 summary);
	ui_putn(y, 3, line, COLS - 6, editor_hcs_summary_attr(assigned, total, stream));
}

static void editor_draw_hcs_compact(const editor_state *st) {
	if (!st->probe_ok || st->n_layers <= 0) {
		ui_putn(2, 3, "layers: unknown (model unreadable)", COLS - 6, ui_attr(UI_DIM));
		return;
	}
	editor_draw_hcs_compact_line(st, 2, HCS_FIELD_LAYERS, st->n_layers);
	if (editor_model_is_moe(st))
		editor_draw_hcs_compact_line(st, 3, HCS_FIELD_EXPERTS, st->n_experts);
}

static void editor_format_ctx(int value, char *buf, size_t cap) {
	if (value >= 1024 * 1024)
		snprintf(buf, cap, "%.1fM", (double)value / (1024.0 * 1024.0));
	else if (value >= 1024)
		snprintf(buf, cap, "%.1fK", (double)value / 1024.0);
	else
		snprintf(buf, cap, "%d", value);
}

static void editor_draw_bar(int y, int x, int width, float frac, float fit, chtype fill_attr) {
	if (width < 3)
		return;
	if (frac < 0.0f)
		frac = 0.0f;
	if (frac > 1.0f)
		frac = 1.0f;
	int fill = (int)(frac * (float)width + 0.5f);
	if (fill > width)
		fill = width;
	int fitn = (int)(fit * (float)width + 0.5f);
	if (fitn < 0)
		fitn = 0;
	if (fitn > fill)
		fitn = fill;
	mvaddch(y, x, '[' | ui_attr(UI_DIM));
	for (int i = 0; i < width; i++) {
		chtype attr = ui_attr(UI_DIM);
		char   ch	= ' ';
		if (i < fitn) {
			ch	 = '=';
			attr = fill_attr;
		} else if (i < fill) {
			ch	 = '=';
			attr = ui_attr(UI_ERR);
		}
		mvaddch(y, x + 1 + i, (chtype)ch | attr);
	}
	mvaddch(y, x + 1 + width, ']' | ui_attr(UI_DIM));
}

static void editor_draw_span(int y, int x, int width, int begin, int count, int total,
							 chtype fill_attr) {
	if (width < 3 || total <= 0)
		return;
	int from = MIN(begin, total) * width / total;
	int to	 = MIN(begin + count, total) * width / total;
	mvaddch(y, x, '[' | ui_attr(UI_DIM));
	for (int i = 0; i < width; i++) {
		bool held = i >= from && i < to;
		mvaddch(y, x + 1 + i, held ? (chtype)'=' | fill_attr : (chtype)'.' | ui_attr(UI_DIM));
	}
	mvaddch(y, x + 1 + width, ']' | ui_attr(UI_DIM));
}

static void editor_draw_hcs_metric(int y, int px, int pw, const char *label, const char *value,
								   const char *part1, chtype attr1, const char *part2,
								   chtype attr2) {
	int vw = (int)strlen(value);
	if (vw > pw)
		vw = pw;
	int vx = px + pw - vw;
	ui_putn(y, px, label, pw, ui_attr(UI_DIM));
	ui_putn(y, vx, value, vw, ui_attr(UI_DIM));
	if (part1 && attr1) {
		const char *p = strstr(value, part1);
		if (p)
			ui_putn(y, vx + (int)(p - value), part1, (int)strlen(part1), attr1);
	}
	if (part2 && attr2) {
		const char *p = strstr(value, part2);
		if (p)
			ui_putn(y, vx + (int)(p - value), part2, (int)strlen(part2), attr2);
	}
}

static size_t editor_file_size(const char *path) {
	if (!path || !*path)
		return 0;
	char resolved[SC_PATH_MAX];
	tui_resolve_path(path, resolved, sizeof(resolved));
	struct stat sb;
	return stat(resolved, &sb) == 0 ? (size_t)sb.st_size : 0;
}

typedef struct {
	const char *label;
	size_t		bytes;
} editor_component;

static void editor_draw_component_panel(const editor_state *st, int px, int pw, int last,
										const char *title, const editor_component *components,
										int n_components) {
	bool base_known =
		st->n_pools > 0 ? st->pool_is_host[0] : backend_device_is_host(st->sc.hcs.devices[0].name);
	size_t base		= base_known ? backend_mem_available(backend_host()) : 0;
	size_t assigned = 0;
	for (int i = 0; i < n_components; i++)
		assigned += components[i].bytes;
	bool   over	 = base_known && assigned > base;
	size_t avail = over ? 0 : (base_known ? base - assigned : 0);

	char line[96];
	char sz[32];
	int	 y = 2;
	ui_putn(y++, px, title, pw, A_BOLD);
	snprintf(line, sizeof(line), "%s", base_known ? format_size(avail, sz, sizeof(sz)) : "n/a");
	editor_draw_hcs_metric(y++, px, pw, "Available", line, over ? line : NULL,
						   over ? ui_attr(UI_ERR) : 0, NULL, 0);
	y++;
	for (int i = 0; i < n_components && y <= last; i++) {
		snprintf(line, sizeof(line), "%s", format_size(components[i].bytes, sz, sizeof(sz)));
		editor_draw_hcs_metric(y++, px, pw, components[i].label, line,
							   components[i].bytes == 0 ? line : NULL,
							   components[i].bytes == 0 ? ui_attr(UI_ERR) : 0, NULL, 0);
	}
}

static void editor_draw_diffusion_panel(const editor_state *st, int px, int pw, int last) {
	editor_component comps[3];
	int				 n = 0;
	comps[n++]		   = (editor_component){"DiT", st->dense_bytes};
	if (st->sc.vae[0])
		comps[n++] = (editor_component){"VAE", editor_file_size(st->sc.vae)};
	if (st->sc.llm[0])
		comps[n++] = (editor_component){"Text encoder", editor_file_size(st->sc.llm)};
	editor_draw_component_panel(st, px, pw, last, "Diffusion", comps, n);
}

static void editor_draw_tts_panel(const editor_state *st, int px, int pw, int last) {
	editor_component comps[2];
	int				 n	   = 0;
	size_t			 model = st->dense_bytes;
	if (model == 0)
		model = editor_file_size(st->sc.model);
	comps[n++] = (editor_component){"TTS model", model};
	if (st->sc.vocoder[0])
		comps[n++] = (editor_component){"Vocoder", editor_file_size(st->sc.vocoder)};
	editor_draw_component_panel(st, px, pw, last, "TTS", comps, n);
}

static void editor_draw_hcs_total(const editor_state *st, int y, int px, int pw,
								  const char *label, hcs_field field, int total) {
	int	 held[HCS_MAX_DEVICES];
	int	 assigned = hcs_resolve_counts(&st->sc.hcs, field, total, held);
	bool stream	  = field == HCS_FIELD_EXPERTS && st->sc.moe_stream;
	char value[48];
	if (assigned == total)
		snprintf(value, sizeof(value), "%d/%d assigned", assigned, total);
	else
		editor_hcs_summary(total, assigned, stream, value, sizeof(value));
	editor_draw_hcs_metric(y, px, pw, label, value, value,
						   editor_hcs_summary_attr(assigned, total, stream), NULL, 0);
}

static void editor_draw_hcs_panel(const editor_state *st) {
	int px	 = COLS - EDITOR_HCS_PANEL_W;
	int pw	 = EDITOR_HCS_PANEL_W - 2;
	int last = LINES - 3;

	attron(ui_attr(UI_DIM));
	mvaddch(1, px - 2, ACS_TTEE);
	for (int y = 2; y < LINES; y++)
		mvaddch(y, px - 2, ACS_VLINE);
	attroff(ui_attr(UI_DIM));

	if (st->probe_diffusion) {
		editor_draw_diffusion_panel(st, px, pw, last);
		return;
	}
	if (st->probe_tts) {
		editor_draw_tts_panel(st, px, pw, last);
		return;
	}
	if (!st->probe_ok || st->n_layers <= 0) {
		ui_putn(2, px, "Memory status", pw, A_BOLD);
		ui_putn(4, px, "model unreadable", pw, ui_attr(UI_DIM));
		ui_putn(5, px, "set a valid model path", pw, ui_attr(UI_DIM));
		return;
	}

	int held[HCS_MAX_DEVICES];
	hcs_resolve_counts(&st->sc.hcs, HCS_FIELD_LAYERS, st->n_layers, held);
	int expert_held[HCS_MAX_DEVICES];
	memset(expert_held, 0, sizeof(expert_held));
	if (st->n_experts > 0)
		hcs_resolve_counts(&st->sc.hcs, HCS_FIELD_EXPERTS, st->n_experts, expert_held);

	int ctx = st->sc.ctx_size > 0 ? st->sc.ctx_size : st->max_ctx;
	if (ctx < 0)
		ctx = 0;
	int	   max_ctx = st->max_ctx > 0 ? st->max_ctx : ctx;
	size_t kv_total =
		(size_t)st->n_kv_layers * (size_t)ctx * (size_t)st->n_kv_heads * (size_t)st->head_dim * 4;
	char line[96];
	char sz[32];
	char frac[64];
	char ctx_s[16], max_ctx_s[16];
	editor_format_ctx(ctx, ctx_s, sizeof(ctx_s));
	editor_format_ctx(max_ctx, max_ctx_s, sizeof(max_ctx_s));

	int mtp_dev = -1;
	for (int i = 0; i < st->sc.hcs.n_devices; i++)
		if (st->sc.hcs.devices[i].tasks & HCS_TASK_MTP) {
			mtp_dev = i;
			break;
		}
	if (mtp_dev < 0 && st->sc.mtp_device[0])
		for (int i = 0; i < st->sc.hcs.n_devices; i++)
			if (strcmp(st->sc.hcs.devices[i].name, st->sc.mtp_device) == 0) {
				mtp_dev = i;
				break;
			}
	int	   mtp_pool = mtp_dev >= 0 ? st->pool_of[mtp_dev] : 0;
	size_t mtp_size =
		st->sc.mtp_model[0] ? editor_mtp_external_bytes(st->sc.mtp_model) : st->mtp_bytes;
	bool mtp_error = st->sc.mtp && (mtp_dev < 0 || mtp_size == 0);

	int begin[HCS_MAX_DEVICES] = {0};
	int lead_pool			   = -1;
	for (int device = 0, next = 0; device < st->sc.hcs.n_devices; device++) {
		begin[device] = next;
		next += held[device];
		if (lead_pool < 0 && held[device] > 0)
			lead_pool = st->pool_of[device];
	}
	size_t layer_bytes = st->dense_bytes - st->table_bytes;

	int y = 2;
	editor_draw_hcs_total(st, y++, px, pw, "Total layers", HCS_FIELD_LAYERS, st->n_layers);
	if (st->n_experts > 0)
		editor_draw_hcs_total(st, y++, px, pw, "Total experts", HCS_FIELD_EXPERTS, st->n_experts);
	y++;
	for (int p = 0; p < st->n_pools && y <= last; p++) {
		int rep = st->pool_devices[p][0];
		if (rep < 0 || rep >= st->sc.hcs.n_devices)
			continue;
		int	   layers  = MIN(held[rep], st->n_layers);
		int	   experts = st->n_experts > 0 ? MIN(expert_held[rep], st->n_experts) : 0;
		size_t dense =
			st->n_layers > 0 ? layer_bytes * (size_t)layers / (size_t)st->n_layers : 0;
		size_t tables  = p == lead_pool ? st->table_bytes : 0;
		size_t weights = tables + dense;
		size_t expert_cache =
			st->n_experts > 0 ? st->expert_bytes * (size_t)experts / (size_t)st->n_experts : 0;
		size_t kv_pool	  = st->n_layers > 0 ? kv_total * (size_t)layers / (size_t)st->n_layers : 0;
		size_t assigned	  = weights + expert_cache + kv_pool;
		bool   base_known = st->pool_is_host[p] || st->pool_mem[p] > 0;
		size_t base =
			st->pool_is_host[p] ? backend_mem_available(backend_host()) : st->pool_mem[p];
		bool   over		  = base_known && assigned > base;
		size_t avail	  = over ? 0 : (base_known ? base - assigned : 0);

		char title[128];
		char devices[96];
		hcs_format_devices_subset(&st->sc.hcs, st->pool_devices[p], st->pool_n[p], devices,
								  sizeof(devices));
		snprintf(title, sizeof(title), "Pool %d  %s", p + 1, devices);
		ui_putn(y++, px, title, pw, A_BOLD);

		snprintf(line, sizeof(line), "%s", base_known ? format_size(avail, sz, sizeof(sz)) : "n/a");
		editor_draw_hcs_metric(y++, px, pw, "Available", line, over ? line : NULL,
							   over ? ui_attr(UI_ERR) : 0, NULL, 0);
		if (st->sc.mtp && p == mtp_pool) {
			snprintf(line, sizeof(line), "%s",
					 mtp_error ? "0 B" : format_size(mtp_size, sz, sizeof(sz)));
			editor_draw_hcs_metric(y++, px, pw, "MTP Head", line, mtp_error ? line : NULL,
								   mtp_error ? ui_attr(UI_ERR) : 0, NULL, 0);
		}
		y++;

		bool weights_over = base_known && weights > base;
		if (tables) {
			snprintf(line, sizeof(line), "%s", format_size(tables, sz, sizeof(sz)));
			editor_draw_hcs_metric(y++, px, pw, "Embeddings", line, weights_over ? line : NULL,
								   ui_attr(UI_ERR), NULL, 0);
		}
		if (layers > 0)
			snprintf(line, sizeof(line), "%d-%d (%d) | %s", begin[rep], begin[rep] + layers - 1,
					 layers, format_size(dense, sz, sizeof(sz)));
		else
			snprintf(line, sizeof(line), "none");
		editor_draw_hcs_metric(y++, px, pw, "Layers", line, weights_over && layers ? sz : NULL,
							   ui_attr(UI_ERR), NULL, 0);
		editor_draw_span(y++, px, pw - 2, begin[rep], layers, st->n_layers,
						 weights_over ? ui_attr(UI_ERR) : ui_attr(UI_DIM));
		y++;

		if (st->n_experts > 0) {
			size_t avail_exp = base_known ? (weights < base ? base - weights : 0) : 0;
			bool   over_exp	 = base_known && expert_cache > avail_exp;
			float  exp_fit	 = 1.0f;
			if (over_exp && expert_cache > 0)
				exp_fit = (float)avail_exp / (float)expert_cache;
			snprintf(frac, sizeof(frac), "%d/%d", experts, st->n_experts);
			snprintf(line, sizeof(line), "%s | %s", frac,
					 format_size(expert_cache, sz, sizeof(sz)));
			editor_draw_hcs_metric(y++, px, pw, "Experts", line, NULL, 0, over_exp ? sz : NULL,
								   ui_attr(UI_ERR));
			editor_draw_bar(y++, px, pw - 2, (float)experts / (float)st->n_experts, exp_fit, 0);
			y++;
		}

		size_t avail_kv =
			base_known ? (weights + expert_cache < base ? base - weights - expert_cache : 0) : 0;
		bool  over_kv = base_known && kv_pool > avail_kv;
		float kv_fit  = 1.0f;
		if (over_kv && kv_pool > 0)
			kv_fit = (float)avail_kv / (float)kv_pool;
		snprintf(frac, sizeof(frac), "%s/%s", ctx_s, max_ctx_s);
		snprintf(line, sizeof(line), "%s | %s", frac, format_size(kv_pool, sz, sizeof(sz)));
		bool ctx_bad = max_ctx > 0 && ctx > max_ctx;
		editor_draw_hcs_metric(y++, px, pw, "KV Cache", line, frac, ctx_bad ? ui_attr(UI_ERR) : 0,
							   over_kv ? sz : NULL, ui_attr(UI_ERR));
		float kv_frac = (max_ctx > 0 && ctx > 0) ? (float)ctx / (float)max_ctx : 0.0f;
		editor_draw_bar(y++, px, pw - 2, kv_frac, kv_fit, 0);
		y++;
	}
}

static void editor_draw_hcs_banner(const editor_state *st) {
	editor_hcs_caps caps = editor_hcs_main_caps(st);
	if (!st->sc.hcs.enabled || (!caps.layers && !st->probe_diffusion && !st->probe_tts))
		return;
	if (editor_hcs_panel_visible(st))
		editor_draw_hcs_panel(st);
	else
		editor_draw_hcs_compact(st);
}

static void editor_draw(const editor_state *st) {
	erase();
	editor_draw_tabs(st);

	if (editor_tab_is_hcs(st->tab))
		editor_draw_hcs_banner(st);
	editor_draw_rows(st);

	const char *line = st->status[0] ? st->status : NULL;
	char		hint_label[EDITOR_LABEL_W + 8];
	char		hint_value[SC_SYSTEM_MAX + 16];
	const char *hint = NULL;
	if (!line)
		hint = editor_row_hint(st, hint_label, sizeof(hint_label), hint_value, sizeof(hint_value));

	bool panel		  = editor_hcs_panel_visible(st);
	int	 bottom_right = panel ? COLS - EDITOR_HCS_PANEL_W - 3 : COLS - 2;
	int	 bottom_w	  = bottom_right - 2;
	if (line)
		ui_putn(LINES - 2, 2, line, bottom_w, ui_attr(st->status_kind));
	else if (hint && hint[0])
		ui_putn(LINES - 2, 2, hint, bottom_w, ui_attr(UI_DIM));

	if (st->dirty) {
		static const char dirty[] = "* unsaved changes";
		int				  dx	  = bottom_right - (int)strlen(dirty);
		if (dx < 2)
			dx = 2;
		if (dx >= 2 + ui_disp_width(line ? line : (hint ? hint : "")))
			ui_putn(LINES - 2, dx, dirty, bottom_right - dx, ui_attr(UI_DIM));
	}

	static const char key_bar[]	  = "Enter: edit   Left/Right: section   S: save   Esc: back";
	static const char hcs_bar[]	  = "Enter: edit   A: add device   X: remove device   Left/Right: "
									"section   S: save   Esc: back";
	bool			  use_hcs_bar = editor_tab_is_hcs(st->tab) && st->sc.hcs.enabled;
	ui_putn(LINES - 1, 2, use_hcs_bar ? hcs_bar : key_bar, bottom_w, ui_attr(UI_DIM));
	refresh();
}

static void editor_edit_name(editor_state *st) {
	char buf[SC_NAME_MAX];
	int	 r =
		ui_input("Config name (a-z 0-9 - _ .)", st->sc.name, buf, sizeof(buf), NULL, NULL, NULL);
	if (r <= 0) {
		st->status[0] = '\0';
		return;
	}
	sc_sanitize_name(buf, st->sc.name, sizeof(st->sc.name));
	st->dirty = true;
	editor_set_status(st, UI_OK, "name updated");
}

static int editor_choice_count(const field_desc *f) {
	int count = 0;
	while (f->choices[count])
		count++;
	return count;
}

static void editor_edit_select(editor_state *st, const field_desc *f) {
	int n = editor_choice_count(f);
	if (n <= 0)
		return;
	int *val = (int *)sc_field_ptr(&st->sc, f);
	int	 idx = ui_select(f->label, f->choices, n, *val);
	if (idx < 0) {
		st->status[0] = '\0';
		return;
	}
	if (idx != *val) {
		*val	  = idx;
		st->dirty = true;
	}
	st->status[0] = '\0';
}

static void editor_edit_reasoning(editor_state *st, const field_desc *f) {
	const char *choices[CHAT_CHOICES_MAX];
	for (int i = 0; i < st->reasoning.n; i++)
		choices[i] = st->reasoning.names[i];
	int idx = ui_select(f->label, choices, st->reasoning.n, MAX(editor_reasoning_index(st), 0));
	st->status[0] = '\0';
	if (idx < 0 || strcmp(st->sc.reasoning, choices[idx]) == 0)
		return;
	snprintf(st->sc.reasoning, sizeof(st->sc.reasoning), "%s", choices[idx]);
	st->dirty = true;
}

static void editor_edit_device(editor_state *st, const char *title, char *cur, size_t cap) {
	char		specs[EDITOR_DEV_MAX][BACKEND_DEVICE_NAME_MAX];
	char		labels[EDITOR_DEV_MAX][BACKEND_DEVICE_NAME_MAX + 80];
	const char *choices[EDITOR_DEV_MAX + 2];
	int			n	  = backend_enum_devices(specs, EDITOR_DEV_MAX);
	int			extra = 0;

	for (int i = 0; i < n; i++) {
		backend_device_label(specs[i], labels[i], sizeof(labels[i]));
		choices[i] = labels[i];
	}
	bool found = false;
	for (int i = 0; i < n; i++)
		if (strcmp(specs[i], cur) == 0)
			found = true;
	if (cur[0] && !found)
		choices[n + extra++] = cur;
	int cur_idx = 0;
	for (int i = 0; i < n; i++)
		if (strcmp(specs[i], cur) == 0)
			cur_idx = i;
	if (extra)
		cur_idx = n;
	static const char custom[] = "custom...";
	choices[n + extra]		   = custom;
	int total				   = n + extra + 1;

	int idx		  = ui_select(title, choices, total, cur_idx);
	st->status[0] = '\0';
	if (idx < 0)
		return;

	if (idx == total - 1) {
		char buf[BACKEND_DEVICE_NAME_MAX];
		if (ui_input(title, cur, buf, sizeof(buf), NULL, NULL, NULL) <= 0)
			return;
		snprintf(cur, cap, "%s", buf);
		st->dirty = true;
	} else if (idx < n && strcmp(cur, specs[idx]) != 0) {
		snprintf(cur, cap, "%s", specs[idx]);
		st->dirty = true;
	}
}

static void editor_edit_multi(editor_state *st, const field_desc *f) {
	int n = editor_choice_count(f);
	if (n <= 0 || n > EDITOR_MULTI_MAX)
		return;
	bool  sel[EDITOR_MULTI_MAX];
	char *cur = (char *)sc_field_ptr(&st->sc, f);

	sc_multi_parse(cur, f->choices, n, f->empty_all, sel);
	if (!ui_toggle(f->label, f->choices, n, sel)) {
		st->status[0] = '\0';
		return;
	}
	sc_multi_format(cur, f->max_len, f->choices, n, f->empty_all, sel);
	st->dirty	  = true;
	st->status[0] = '\0';
}

static int editor_read_value(const field_desc *f, const char *initial, char *buf, size_t buflen,
							 ui_validate_fn validate) {
	if (f->uik == UIK_MODEL_PATH && (tui_models_dir()[0] || tui_settings_get()->n_custom > 0))
		return model_picker_run(f->label, f->model_type, initial, buf, buflen) ==
			   MODEL_PICK_SELECTED;
	ui_complete_fn complete = f->uik == UIK_PATH		 ? ui_path_complete
							  : f->uik == UIK_MODEL_PATH ? ui_model_path_complete
														 : NULL;
	return ui_input(f->label, initial, buf, buflen, validate, (void *)f, complete);
}

static void editor_edit_field(editor_state *st, const field_desc *f) {
	switch (f->uik) {
	case UIK_SELECT:
		if (f->type == FLD_STR)
			editor_edit_reasoning(st, f);
		else
			editor_edit_select(st, f);
		return;
	case UIK_MULTI:
		editor_edit_multi(st, f);
		return;
	default:
		break;
	}

	if (f->type == FLD_BOOL) {
		*(bool *)sc_field_ptr(&st->sc, f) = !*(bool *)sc_field_ptr(&st->sc, f);
		st->dirty						  = true;
		st->status[0]					  = '\0';
		return;
	}

	char		buf[SC_SYSTEM_MAX + 16];
	const char *cur = sc_format_value(&st->sc, f, buf, sizeof(buf), true);
	char		initial[SC_SYSTEM_MAX + 16];
	if (f->type == FLD_INT)
		snprintf(initial, sizeof(initial), "%d", *(int *)sc_field_ptr(&st->sc, f));
	else if (f->type == FLD_U64)
		snprintf(initial, sizeof(initial), "%llu",
				 (unsigned long long)*(uint64_t *)sc_field_ptr(&st->sc, f));
	else
		snprintf(initial, sizeof(initial), "%s", cur);

	ui_validate_fn v	  = (f->type == FLD_STR) ? NULL : editor_validate_field;
	size_t		   buflen = (f->type == FLD_STR) ? f->max_len : sizeof(buf);
	int			   r	  = editor_read_value(f, initial, buf, buflen, v);
	if (r <= 0) {
		st->status[0] = '\0';
		return;
	}
	char perr[UI_ERR_MAX];
	if (sc_parse_value(&st->sc, f, buf, perr, sizeof(perr)) < 0) {
		editor_set_status(st, UI_ERR, perr);
		beep();
		return;
	}
	st->dirty	  = true;
	st->status[0] = '\0';
}

static int editor_count_of(const hcs_device *d, size_t field_offset) {
	return *(const int *)((const char *)d + field_offset);
}

static int editor_layers_left(const count_validate_ud *u) {
	int left = u->total;
	for (int i = 0; i < u->h->n_devices; i++) {
		int count = editor_count_of(&u->h->devices[i], u->field_offset);
		if (i != u->self && count > 0)
			left -= count;
	}
	return MAX(left, 0);
}

static int editor_validate_count(const char *value, char *err, size_t errlen, void *ud) {
	const count_validate_ud *u = ud;
	int						 parsed;
	if (!value[0] && u->allow_unset)
		return 0;
	if (hcs_parse_count(value, &parsed) != 0) {
		snprintf(err, errlen, "expected a non-negative integer or '*'%s",
				 u->allow_unset ? ", or empty for the default" : "");
		return -1;
	}
	if (parsed != HCS_COUNT_ALL) {
		int left = editor_layers_left(u);
		if (u->field_offset == offsetof(hcs_device, layers) && u->total > 0 && parsed > left) {
			snprintf(err, errlen, "only %d of %d layers left; lower another pool first", left,
					 u->total);
			return -1;
		}
		if (u->total > 0 && parsed > u->total) {
			snprintf(err, errlen, "%d is over the %d total %s; a device holds at most %d", parsed,
					 u->total, u->unit, u->total);
			return -1;
		}
		return 0;
	}
	for (int i = 0; i < u->h->n_devices; i++) {
		if (i != u->self && editor_count_of(&u->h->devices[i], u->field_offset) == HCS_COUNT_ALL) {
			snprintf(err, errlen, "'*' is already used by %s; set that device to a number first",
					 u->h->devices[i].name);
			return -1;
		}
	}
	return 0;
}

static void editor_edit_count(editor_state *st, const char *title, int device, size_t field_offset,
							  bool allow_unset, int total, const char *unit) {
	int *value = (int *)((char *)&st->sc.hcs.devices[device] + field_offset);
	char count[16];
	char initial[16];
	char buf[16];
	snprintf(initial, sizeof(initial), "%s", hcs_format_count(*value, count, sizeof(count)));

	count_validate_ud ud = {allow_unset, &st->sc.hcs, device, field_offset, total, unit};
	char prompt[64];
	if (field_offset == offsetof(hcs_device, layers) && total > 0)
		snprintf(prompt, sizeof(prompt), "%s (max %d)", title, editor_layers_left(&ud));
	else
		snprintf(prompt, sizeof(prompt), "%s", title);
	int r		  = ui_input(prompt, initial, buf, sizeof(buf), editor_validate_count, &ud, NULL);
	st->status[0] = '\0';
	if (r <= 0)
		return;
	int parsed = HCS_COUNT_UNSET;
	if (buf[0])
		hcs_parse_count(buf, &parsed);
	if (parsed == *value)
		return;
	*value	  = parsed;
	st->dirty = true;
}

static void editor_edit_pins(editor_state *st, hcs_device *d);

static int editor_validate_priority(const char *value, char *err, size_t errlen, void *ud) {
	UNUSED(ud);
	int parsed;
	if (!value[0] || hcs_parse_priority(value, &parsed) == 0)
		return 0;
	snprintf(err, errlen, "expected a non-negative integer, or empty for the default");
	return -1;
}

static void editor_edit_pool_priority(editor_state *st, int pool) {
	hcs_config *h			= &st->sc.hcs;
	int			rep			= st->pool_devices[pool][0];
	char		initial[16] = "";
	char		buf[16];
	if (h->devices[rep].has_priority)
		snprintf(initial, sizeof(initial), "%d", h->devices[rep].priority);
	int r = ui_input("Priority", initial, buf, sizeof(buf), editor_validate_priority, NULL, NULL);
	st->status[0] = '\0';
	if (r <= 0)
		return;
	bool has   = buf[0] != '\0';
	int	 value = 0;
	if (has)
		hcs_parse_priority(buf, &value);
	bool old_has   = h->devices[rep].has_priority;
	int	 old_value = h->devices[rep].priority;
	if (has == old_has && (!has || value == old_value))
		return;
	for (int k = 0; k < st->pool_n[pool]; k++) {
		hcs_device *d	= &h->devices[st->pool_devices[pool][k]];
		d->has_priority = has;
		d->priority		= value;
	}
	editor_pools_build(st);
	st->dirty = true;
}

static void editor_edit_pool_count(editor_state *st, int pool, size_t field_offset,
								   bool allow_unset, int total, const char *unit, const char *title,
								   int peer_value) {
	hcs_config *h	   = &st->sc.hcs;
	int			rep	   = st->pool_devices[pool][0];
	int		   *val	   = (int *)((char *)&h->devices[rep] + field_offset);
	int			before = *val;
	editor_edit_count(st, title, rep, field_offset, allow_unset, total, unit);
	if (*val == before)
		return;
	for (int k = 1; k < st->pool_n[pool]; k++) {
		hcs_device *peer					  = &h->devices[st->pool_devices[pool][k]];
		*(int *)((char *)peer + field_offset) = peer_value;
	}
	hcs_normalize_pools(h);
	editor_pools_build(st);
	st->dirty = true;
}

static void editor_edit_pool_pins(editor_state *st, int pool) {
	hcs_config *h	= &st->sc.hcs;
	int			rep = st->pool_devices[pool][0];
	char		before[HCS_PINLIST_MAX];
	snprintf(before, sizeof(before), "%s", h->devices[rep].pins);
	editor_edit_pins(st, &h->devices[rep]);
	if (strcmp(before, h->devices[rep].pins) == 0)
		return;
	for (int k = 1; k < st->pool_n[pool]; k++)
		h->devices[st->pool_devices[pool][k]].pins[0] = '\0';
	hcs_normalize_pools(h);
	editor_pools_build(st);
	st->dirty = true;
}

static void editor_edit_tasks(editor_state *st, hcs_device *d) {
	bool					 has_mtp   = editor_mtp_available(st);
	static const char *const choices[] = {"prefill", "decode", "mtp"};
	bool sel[]	  = {(d->tasks & HCS_TASK_PREFILL) != 0, (d->tasks & HCS_TASK_DECODE) != 0,
					 has_mtp && (d->tasks & HCS_TASK_MTP) != 0};
	st->status[0] = '\0';
	if (!ui_toggle("Tasks", choices, has_mtp ? 3 : 2, sel))
		return;
	d->tasks  = (sel[0] ? HCS_TASK_PREFILL : 0) | (sel[1] ? HCS_TASK_DECODE : 0) |
				(has_mtp && sel[2] ? HCS_TASK_MTP : 0);
	st->dirty = true;
}

static void editor_toggle_bool(editor_state *st, const char *title, bool *value) {
	*value	  = !*value;
	st->dirty = true;
	char msg[64];
	snprintf(msg, sizeof(msg), "%s: %s", title, *value ? "on" : "off");
	editor_set_status(st, UI_OK, msg);
}

static int editor_validate_pinlist(const char *value, char *err, size_t errlen, void *ud) {
	int	 max_id = *(const int *)ud;
	char canon[HCS_PINLIST_MAX];
	if (hcs_parse_pinlist(value, canon, sizeof(canon)) != 0) {
		snprintf(err, errlen, "expected comma-separated expert ids or ranges, e.g. 3,17-20");
		return -1;
	}
	long  ids[128];
	int	  n	   = 0;
	char *save = NULL;
	for (char *tok = strtok_r(canon, ",", &save); tok && n < 128;
		 tok	   = strtok_r(NULL, ",", &save)) {
		ids[n++] = strtol(tok, NULL, 10);
		long id	 = ids[n - 1];
		if (id < 0) {
			snprintf(err, errlen, "expert ids must be non-negative, got %ld", id);
			return -1;
		}
		if (max_id > 0 && id >= max_id) {
			snprintf(err, errlen,
					 "expert id %ld out of range; the model has %d expert(s) "
					 "per layer",
					 id, max_id);
			return -1;
		}
	}
	for (int i = 0; i < n; i++)
		for (int j = 0; j < i; j++)
			if (ids[i] == ids[j]) {
				snprintf(err, errlen, "expert %ld is listed more than once", ids[i]);
				return -1;
			}
	return 0;
}

static void editor_edit_pins(editor_state *st, hcs_device *d) {
	int	 max_id = st->probe_ok ? st->n_experts : 0;
	char buf[HCS_PINLIST_MAX];
	int	 r = ui_input("Pins", d->pins, buf, sizeof(buf), editor_validate_pinlist, &max_id, NULL);
	st->status[0] = '\0';
	if (r <= 0)
		return;
	char canon[HCS_PINLIST_MAX];
	hcs_parse_pinlist(buf, canon, sizeof(canon));
	if (strcmp(canon, d->pins) == 0)
		return;
	snprintf(d->pins, sizeof(d->pins), "%s", canon);
	st->dirty = true;
}

static void editor_toggle_hcs(editor_state *st) {
	hcs_config *h = &st->sc.hcs;
	st->status[0] = '\0';
	if (!h->enabled &&
		!ui_confirm("Enable advanced controls?",
					"Advanced controls distribute model layers, experts, and memory pools "
					"across compute devices.\n\n"
					"Misconfiguration can prevent the model from loading."))
		return;
	h->enabled = !h->enabled;
	if (!h->enabled || h->n_devices == 0)
		hcs_set_simple(h, h->devices[0].name);
	editor_pools_build(st);
	st->dirty = true;
}

static void editor_add_hcs_device(editor_state *st) {
	hcs_config *h = &st->sc.hcs;
	if (!h->enabled || !editor_hcs_can_add(st))
		return;

	char		avail[16][BACKEND_DEVICE_NAME_MAX];
	int			n	  = backend_enum_devices(avail, 16);
	const char *pick  = "cpu0";
	bool		found = false;
	for (int i = 0; i < n && !found; i++) {
		bool used = false;
		for (int d = 0; d < h->n_devices; d++)
			used |= strcmp(h->devices[d].name, avail[i]) == 0;
		if (!used) {
			pick  = avail[i];
			found = true;
		}
	}
	int prev_priority = 0;
	for (int i = 0; i < h->n_devices; i++)
		prev_priority = MAX(prev_priority, h->devices[i].priority);
	hcs_device *d = &h->devices[h->n_devices++];
	snprintf(d->name, sizeof(d->name), "%.*s", (int)sizeof(d->name) - 1, pick);
	d->tasks		= HCS_TASKS_ALL;
	d->layers		= 0;
	d->experts		= 0;
	d->has_priority = false;
	d->priority		= backend_device_is_host(d->name) ? prev_priority : prev_priority + 1;
	st->dirty		= true;
	st->status[0]	= '\0';
	editor_pools_build(st);
}

static void editor_remove_hcs_device(editor_state *st) {
	hcs_config *h	= &st->sc.hcs;
	hcs_ref		ref = editor_hcs_ref(st, st->row);
	if (!h->enabled || ref.device < 0)
		return;
	if (h->n_devices <= 1) {
		editor_set_status(st, UI_ERR, "at least one device is required");
		return;
	}
	int idx = ref.device;
	if (st->pool_of[idx] >= 0 && st->pool_n[st->pool_of[idx]] > 1 &&
		st->pool_devices[st->pool_of[idx]][0] == idx) {
		int			next  = st->pool_devices[st->pool_of[idx]][1];
		hcs_device *dst	  = &h->devices[next];
		hcs_device *src	  = &h->devices[idx];
		dst->layers		  = src->layers;
		dst->experts	  = src->experts;
		dst->has_priority = src->has_priority;
		dst->priority	  = src->priority;
		memmove(dst->pins, src->pins, sizeof(dst->pins));
	}
	memmove(&h->devices[idx], &h->devices[idx + 1],
			(size_t)(h->n_devices - idx - 1) * sizeof(h->devices[0]));
	h->n_devices--;
	st->row		  = MIN(st->row, editor_last_row(st, st->tab));
	st->dirty	  = true;
	st->status[0] = '\0';
	editor_pools_build(st);
}

static void editor_edit_optional_device(editor_state *st, const char *title, char *buf,
										size_t cap) {
	editor_edit_device(st, title, buf, cap);
}

static void editor_edit_share(editor_state *st, int device) {
	field_desc field = {
		.key	= "compute_share",
		.label	= "Compute share",
		.hint	= "relative to the other devices; all 0 = off",
		.type	= FLD_INT,
		.offset = offsetof(saved_config, hcs) + offsetof(hcs_config, devices) +
				  (size_t)device * sizeof(hcs_device) + offsetof(hcs_device, compute_share),
		.lo = 0,
		.hi = 1000,
	};
	editor_edit_field(st, &field);
}

static void editor_edit_hcs_row(editor_state *st, int row) {
	hcs_ref ref = editor_hcs_ref(st, row);
	switch (ref.kind) {
	case HCS_REF_ENABLE:
		editor_toggle_hcs(st);
		return;
	case HCS_REF_CTX_SIZE:
		editor_edit_field(st, &HCS_CTX_FIELD);
		return;
	case HCS_REF_NGRAM_CACHE:
		editor_edit_field(st, &HCS_NGRAM_FIELD);
		return;
	case HCS_REF_ADD:
		editor_add_hcs_device(st);
		return;
	case HCS_REF_MTP_DEVICE:
		editor_edit_optional_device(st, "MTP device", st->sc.mtp_device, sizeof(st->sc.mtp_device));
		return;
	case HCS_REF_VAE_DEVICE:
		editor_edit_optional_device(st, "VAE device", st->sc.diffusion_vae_device,
									sizeof(st->sc.diffusion_vae_device));
		return;
	case HCS_REF_TEXT_ENCODER_DEVICE:
		editor_edit_optional_device(st, "Text encoder device", st->sc.diffusion_llm_device,
									sizeof(st->sc.diffusion_llm_device));
		return;
	case HCS_REF_DEVICE:
		editor_edit_device(st, "Device", st->sc.hcs.devices[ref.device].name,
						   sizeof(st->sc.hcs.devices[ref.device].name));
		editor_pools_build(st);
		return;
	case HCS_REF_TASKS:
		editor_edit_tasks(st, &st->sc.hcs.devices[ref.device]);
		return;
	case HCS_REF_LAYERS:
		editor_edit_count(st, "Layers", ref.device, offsetof(hcs_device, layers), false,
						  st->n_layers, "layers");
		return;
	case HCS_REF_EXPERTS:
		editor_edit_count(st, "Experts", ref.device, offsetof(hcs_device, experts), true,
						  st->n_experts, "experts");
		editor_pools_build(st);
		return;
	case HCS_REF_PINLIST:
		editor_edit_pins(st, &st->sc.hcs.devices[ref.device]);
		return;
	case HCS_REF_STREAM:
		editor_toggle_bool(st, "Expert streaming", &st->sc.moe_stream);
		return;
	case HCS_REF_PRELOAD:
		editor_toggle_bool(st, "Preload experts", &st->sc.moe_preload);
		return;
	case HCS_REF_POOL_PRIORITY:
		editor_edit_pool_priority(st, ref.device);
		return;
	case HCS_REF_POOL_LAYERS:
		editor_edit_pool_count(st, ref.device, offsetof(hcs_device, layers), false, st->n_layers,
							   "layers", "Layers", 0);
		return;
	case HCS_REF_POOL_EXPERTS:
		editor_edit_pool_count(st, ref.device, offsetof(hcs_device, experts), true, st->n_experts,
							   "experts", "Experts", HCS_COUNT_UNSET);
		return;
	case HCS_REF_POOL_PINS:
		editor_edit_pool_pins(st, ref.device);
		return;
	case HCS_REF_COMPUTE_SHARE:
		editor_edit_share(st, ref.device);
		return;
	default:
		return;
	}
}

static void editor_save(editor_state *st) {
	char hcs_err[HCS_ERR_MAX];
	if (editor_model_is_dense(st))
		for (int i = 0; i < st->sc.hcs.n_devices; i++) {
			st->sc.hcs.devices[i].experts	   = HCS_COUNT_UNSET;
			st->sc.hcs.devices[i].has_priority = false;
		}
	char model[SC_PATH_MAX];
	tui_resolve_path(st->sc.model, model, sizeof(model));
	if (hcs_validate(&st->sc.hcs, model, st->sc.moe_stream, hcs_err, sizeof(hcs_err)) < 0) {
		ui_message("Cannot save: invalid HCS configuration", hcs_err, true);
		editor_set_status(st, UI_ERR, "not saved: HCS validation failed");
		beep();
		return;
	}
	char err[SC_ERR_MAX];
	if (sc_save(&st->sc, st->orig_name, err, sizeof(err)) < 0) {
		editor_set_status(st, UI_ERR, err);
		beep();
		return;
	}
	char stem[SC_NAME_MAX];
	sc_sanitize_name(st->sc.name, stem, sizeof(stem));
	snprintf(st->sc.name, sizeof(st->sc.name), "%s", stem);
	snprintf(st->orig_name, sizeof(st->orig_name), "%s", stem);
	st->dirty = false;
	st->saved = true;
	editor_set_status(st, UI_OK, "saved");
}

static bool editor_confirm_exit(editor_state *st) {
	if (!st->dirty)
		return true;
	return ui_confirm("Discard changes", "leave the editor and discard unsaved changes?");
}

static const char *editor_row_hint(const editor_state *st, char *label_buf, size_t label_cap,
								   char *value_buf, size_t value_cap) {
	if (editor_tab_is_hcs(st->tab)) {
		hcs_ref ref = editor_hcs_ref(st, st->row);
		editor_hcs_row_text(st, st->row, label_buf, label_cap, value_buf, value_cap);
		switch (ref.kind) {
		case HCS_REF_ENABLE:
			return EDITOR_HCS_ENABLE_HINT;
		case HCS_REF_CTX_SIZE:
			return "context size used by the model; 0 = maximum trained limit";
		case HCS_REF_NGRAM_CACHE:
			return "RAM cap for on-disk n-gram rows; 0 = all in RAM";
		case HCS_REF_ADD:
			return "add another device; it starts with no layers";
		case HCS_REF_STREAM:
			return "stream experts between devices instead of holding them all in memory";
		case HCS_REF_PRELOAD:
			return "load all expert weights at startup";
		case HCS_REF_POOL_TITLE:
			return "devices that share this memory pool; memory controls apply to the whole pool";
		case HCS_REF_POOL_PRIORITY:
			return EDITOR_HCS_POOL_HINT;
		case HCS_REF_POOL_LAYERS:
			return "layer count held by this memory pool";
		case HCS_REF_POOL_EXPERTS:
			return "expert cache capacity per layer for this memory pool, including pins";
		case HCS_REF_POOL_PINS:
			return "expert ids hard-pinned inside this memory pool's capacity";
		case HCS_REF_SECTION_MAIN:
			return "main model device layout";
		case HCS_REF_SECTION_MTP:
			return "MTP model placement";
		case HCS_REF_SECTION_VAE:
			return "VAE placement";
		case HCS_REF_SECTION_TEXT_ENCODER:
			return "text encoder placement";
		case HCS_REF_MTP_DEVICE:
			return "device running the one-layer MTP head; unset = the main model's device";
		case HCS_REF_VAE_DEVICE:
			return "device running the VAE; unset = the main model's device";
		case HCS_REF_TEXT_ENCODER_DEVICE:
			return "device running the diffusion text encoder; unset = the main model's device";
		case HCS_REF_LAYERS:
			return editor_model_is_moe(st) ? EDITOR_HCS_MOE_LAYERS_HINT
										   : HCS_FIELD_HINTS[HCS_REF_LAYERS - HCS_REF_DEVICE];
		case HCS_REF_DEVICE:
		case HCS_REF_TASKS:
		case HCS_REF_EXPERTS:
		case HCS_REF_PINLIST:
			return HCS_FIELD_HINTS[ref.kind - HCS_REF_DEVICE];
		case HCS_REF_COMPUTE_SHARE:
			return "relative to the other devices; all 0 = off";
		default:
			return "";
		}
	}
	if (editor_is_model_device_row(st, st->tab, st->row))
		return EDITOR_MODEL_DEVICE_HINT;
	if (editor_is_name_row(st->tab, st->row))
		return EDITOR_NAME_HINT;
	return sc_field_hint(editor_field_at(st, st->tab, st->row));
}

static void editor_loop(editor_state *st) {
	for (;;) {
		editor_refresh_probe(st);
		editor_mtp_state_sync(st);
		if (!editor_tab_visible(st, st->tab))
			editor_switch_tab(st, editor_tab_next_visible(st, st->tab, 1));
		editor_snap_row(st);
		editor_scroll(st);
		editor_draw(st);

		int ch = ui_getch();
		if (ch == KBD_INTERRUPT)
			return;
		if (ch == KEY_RESIZE)
			continue;

		switch (ch) {
		case KEY_UP:
			editor_move_row(st, st->row - 1, -1);
			st->status[0] = '\0';
			break;
		case KEY_DOWN:
			editor_move_row(st, st->row + 1, 1);
			st->status[0] = '\0';
			break;
		case KEY_PPAGE:
			editor_move_row(st, st->row - editor_rows(st, st->tab), 1);
			st->status[0] = '\0';
			break;
		case KEY_NPAGE:
			editor_move_row(st, st->row + editor_rows(st, st->tab), -1);
			st->status[0] = '\0';
			break;
		case KEY_HOME:
			editor_move_row(st, 0, 1);
			st->status[0] = '\0';
			break;
		case KEY_END:
			editor_move_row(st, editor_last_row(st, st->tab), -1);
			st->status[0] = '\0';
			break;
		case KEY_RIGHT:
			editor_switch_tab(st, editor_tab_next_visible(st, st->tab, 1));
			break;
		case KEY_LEFT:
			editor_switch_tab(st, editor_tab_next_visible(st, st->tab, -1));
			break;
		case 'a':
		case 'A':
			if (editor_tab_is_hcs(st->tab))
				editor_add_hcs_device(st);
			break;
		case 'x':
		case 'X':
			if (editor_tab_is_hcs(st->tab))
				editor_remove_hcs_device(st);
			break;
		case '\n':
		case KEY_ENTER:
			if (editor_tab_is_hcs(st->tab))
				editor_edit_hcs_row(st, st->row);
			else if (editor_is_name_row(st->tab, st->row))
				editor_edit_name(st);
			else if (editor_is_model_device_row(st, st->tab, st->row))
				editor_edit_device(st, "Device", st->sc.hcs.devices[0].name,
								   sizeof(st->sc.hcs.devices[0].name));
			else
				editor_edit_field(st, editor_field_at(st, st->tab, st->row));
			break;
		case 's':
		case 'S':
			editor_save(st);
			break;
		case 27:
			if (editor_confirm_exit(st))
				return;
			break;
		default:
			break;
		}
	}
}

int editor_run(const sc_entry *entry, char *saved_name, size_t cap) {
	editor_state st;
	memset(&st, 0, sizeof(st));
	saved_name[0] = '\0';

	char err[SC_ERR_MAX];
	if (entry) {
		char warn[SC_WARN_MAX];
		if (sc_load_lenient(entry->path, &st.sc, warn, sizeof(warn), err, sizeof(err)) < 0) {
			ui_message("Could not load config", err, true);
			return -1;
		}
		if (warn[0]) {
			char msg[SC_WARN_MAX + SC_NAME_MAX + 128];
			snprintf(msg, sizeof(msg),
					 "'%s' has problems:\n%s\nOpen it anyway? Invalid entries are dropped, and "
					 "saving rewrites the file.",
					 entry->name, warn);
			if (!ui_confirm("Config has errors", msg))
				return 0;
			st.dirty = true;
		}
		snprintf(st.orig_name, sizeof(st.orig_name), "%s", entry->name);
	} else {
		sc_defaults(&st.sc);
		sc_default_name(st.sc.name, sizeof(st.sc.name));
		snprintf(st.orig_name, sizeof(st.orig_name), "%s", st.sc.name);
		st.dirty = true;
	}

	editor_loop(&st);
	if (st.saved)
		snprintf(saved_name, cap, "%s", st.orig_name);
	return 0;
}
