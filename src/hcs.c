#include "hcs.h"
#include "tts/tts.h"

#include "backend/backend.h"
#include "common.h"
#include "diffusion/diffusion.h"
#include "log.h"
#include "model.h"

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define HCS_DEVICE_LIST_MAX 32

typedef struct {
	char  *buf;
	size_t cap;
	size_t len;
} violations;

static bool next_token(const char **cursor, char *tok, size_t cap) {
	const char *p = *cursor;
	if (!p)
		return false;
	const char *comma = strchr(p, ',');
	size_t		n	  = comma ? (size_t)(comma - p) : strlen(p);
	str_span	trim  = span_trim(p, n);
	*cursor			  = comma ? comma + 1 : NULL;
	if (trim.len >= cap)
		trim.len = cap - 1;
	memcpy(tok, trim.p, trim.len);
	tok[trim.len] = '\0';
	return true;
}

static int trimmed_copy(const char *text, char *buf, size_t cap) {
	str_span trim = span_trim(text, strlen(text));
	if (trim.len == 0 || trim.len >= cap)
		return -1;
	memcpy(buf, trim.p, trim.len);
	buf[trim.len] = '\0';
	return 0;
}

static int parse_bounded_int(const char *text, int *out) {
	if (!*text)
		return -1;
	char *end = NULL;
	long  v	  = strtol(text, &end, 10);
	if (*end != '\0' || v < 0 || v > INT_MAX)
		return -1;
	*out = (int)v;
	return 0;
}

int hcs_parse_count(const char *text, int *out) {
	char buf[32];
	if (trimmed_copy(text, buf, sizeof(buf)) < 0)
		return -1;
	if (strcmp(buf, "*") == 0) {
		*out = HCS_COUNT_ALL;
		return 0;
	}
	return parse_bounded_int(buf, out);
}

const char *hcs_format_count(int value, char *buf, size_t cap) {
	if (value == HCS_COUNT_UNSET)
		return "";
	if (value == HCS_COUNT_ALL)
		return "*";
	snprintf(buf, cap, "%d", value);
	return buf;
}

int hcs_parse_priority(const char *text, int *out) {
	char buf[32];
	if (trimmed_copy(text, buf, sizeof(buf)) < 0)
		return -1;
	return parse_bounded_int(buf, out);
}

int hcs_parse_pinlist(const char *text, char *out, size_t cap) {
	out[0]			= '\0';
	size_t		len = 0;
	const char *p	= text;
	while (*p == ' ' || *p == '\t')
		p++;
	if (*p == '\0')
		return 0;
	for (;;) {
		while (*p == ' ' || *p == '\t')
			p++;
		char *tail	= NULL;
		long  start = strtol(p, &tail, 10);
		if (tail == p || start < 0)
			return -1;
		p = tail;
		while (*p == ' ' || *p == '\t')
			p++;
		long end = start;
		if (*p == '-') {
			p++;
			while (*p == ' ' || *p == '\t')
				p++;
			end = strtol(p, &tail, 10);
			if (tail == p || end < start)
				return -1;
			p = tail;
			while (*p == ' ' || *p == '\t')
				p++;
		}
		for (long v = start; v <= end; v++) {
			char piece[24];
			snprintf(piece, sizeof(piece), "%s%ld", len ? "," : "", v);
			size_t plen = strlen(piece);
			if (len + plen + 1 > cap)
				return -1;
			memcpy(out + len, piece, plen + 1);
			len += plen;
		}
		if (*p == ',') {
			p++;
			continue;
		}
		if (*p == '\0')
			return 0;
		return -1;
	}
}

int hcs_parse_tasks(const char *text, unsigned *out) {
	unsigned	mask = 0;
	char		tok[HCS_NAME_MAX];
	const char *cursor = text;
	while (next_token(&cursor, tok, sizeof(tok))) {
		if (strcasecmp(tok, "prefill") == 0)
			mask |= HCS_TASK_PREFILL;
		else if (strcasecmp(tok, "decode") == 0)
			mask |= HCS_TASK_DECODE;
		else if (strcasecmp(tok, "mtp") == 0)
			mask |= HCS_TASK_MTP;
		else
			return -1;
	}
	*out = mask;
	return 0;
}

void hcs_format_tasks(unsigned tasks, char *buf, size_t cap) {
	size_t used = 0;
	buf[0]		= '\0';
#define APPEND_TASK(bit, name)                                                                     \
	do {                                                                                           \
		if (!(tasks & (bit)))                                                                      \
			break;                                                                                 \
		int _n = snprintf(buf + used, cap - used, "%s%s", used ? ", " : "", name);                 \
		if (_n < 0 || (size_t)_n >= cap - used)                                                    \
			return;                                                                                \
		used += (size_t)_n;                                                                        \
	} while (0)
	APPEND_TASK(HCS_TASK_PREFILL, "prefill");
	APPEND_TASK(HCS_TASK_DECODE, "decode");
	APPEND_TASK(HCS_TASK_MTP, "mtp");
#undef APPEND_TASK
}

void hcs_format_devices_subset(const hcs_config *h, const int *idx, int n, char *buf, size_t cap) {
	if (!buf || cap == 0)
		return;
	size_t used = 0;
	buf[0]		= '\0';
	for (int k = 0; k < n && used < cap; k++) {
		int device = idx ? idx[k] : k;
		if (device < 0 || device >= h->n_devices)
			continue;
		used += (size_t)snprintf(buf + used, cap - used, "%s%s", used ? ", " : "",
								 h->devices[device].name);
	}
}

void hcs_format_devices(const hcs_config *h, char *buf, size_t cap) {
	hcs_format_devices_subset(h, NULL, h->n_devices, buf, cap);
}

static void device_defaults(hcs_device *d) {
	d->tasks   = 0;
	d->layers  = HCS_COUNT_UNSET;
	d->experts = HCS_COUNT_UNSET;
}

void hcs_set_simple(hcs_config *h, const char *device) {
	char name[HCS_NAME_MAX];
	snprintf(name, sizeof(name), "%s", device);
	memset(h->devices, 0, sizeof(h->devices));
	h->n_devices = 1;
	snprintf(h->devices[0].name, HCS_NAME_MAX, "%s", name);
	h->devices[0].tasks	  = HCS_TASKS_ALL;
	h->devices[0].layers  = HCS_COUNT_ALL;
	h->devices[0].experts = HCS_COUNT_UNSET;
}

void hcs_defaults(hcs_config *h) {
	char best[HCS_NAME_MAX];
	backend_best_device(best, sizeof(best));
	memset(h, 0, sizeof(*h));
	hcs_set_simple(h, best);
}

static hcs_config hcs_effective(const hcs_config *h) {
	if (h->enabled)
		return *h;
	hcs_config simple = {0};
	hcs_set_simple(&simple, h->devices[0].name);
	return simple;
}

typedef struct {
	int	 devices[HCS_MAX_DEVICES];
	int	 n_devices;
	bool host;
} hcs_pool_group;

static int hcs_build_pools(const hcs_config *h, hcs_pool_group *pools) {
	memset(pools, 0, sizeof(*pools) * HCS_MAX_DEVICES);
	int n_pools = 0;
	for (int i = 0; i < h->n_devices; i++) {
		bool shares_host = backend_device_is_host(h->devices[i].name);
		int	 pool		 = -1;
		if (shares_host) {
			for (int p = 0; p < n_pools; p++)
				if (pools[p].host) {
					pool = p;
					break;
				}
		}
		if (pool < 0) {
			if (n_pools >= HCS_MAX_DEVICES)
				break;
			pool			 = n_pools++;
			pools[pool].host = shares_host;
		}
		pools[pool].devices[pools[pool].n_devices++] = i;
	}
	return n_pools;
}

static int int_cmp(const void *a, const void *b) {
	int va = *(const int *)a;
	int vb = *(const int *)b;
	return (va > vb) - (va < vb);
}

static void merge_pins_into(hcs_device *dst, const hcs_device *const *src, int n_src) {
	int ids[128];
	int n_ids = 0;
	for (int i = 0; i < n_src; i++) {
		int tmp[128];
		int n = hcs_pin_list_ids(src[i]->pins, tmp, 128);
		for (int k = 0; k < n; k++) {
			bool seen = false;
			for (int j = 0; j < n_ids; j++)
				if (ids[j] == tmp[k]) {
					seen = true;
					break;
				}
			if (!seen && n_ids < 128)
				ids[n_ids++] = tmp[k];
		}
	}
	qsort(ids, (size_t)n_ids, sizeof(ids[0]), int_cmp);
	dst->pins[0] = '\0';
	size_t used	 = 0;
	for (int i = 0; i < n_ids; i++) {
		int n = snprintf(dst->pins + used, sizeof(dst->pins) - used, "%s%d", i ? "," : "", ids[i]);
		if (n < 0 || (size_t)n >= sizeof(dst->pins) - used)
			break;
		used += (size_t)n;
	}
}

bool hcs_normalize_pools(hcs_config *h) {
	if (!h || h->n_devices <= 0)
		return false;
	hcs_config	   old = *h;
	hcs_pool_group pools[HCS_MAX_DEVICES];
	int			   n_pools = hcs_build_pools(h, pools);
	for (int p = 0; p < n_pools; p++) {
		hcs_pool_group *g = &pools[p];
		if (g->n_devices <= 0)
			continue;
		const hcs_device *members[HCS_MAX_DEVICES];
		for (int i = 0; i < g->n_devices; i++)
			members[i] = &h->devices[g->devices[i]];

		int	 layers		  = HCS_COUNT_UNSET;
		bool layers_all	  = false;
		int	 experts	  = HCS_COUNT_UNSET;
		bool experts_all  = false;
		bool has_priority = false;
		int	 priority	  = 0;
		for (int i = 0; i < g->n_devices; i++) {
			const hcs_device *d = members[i];
			if (d->layers == HCS_COUNT_ALL)
				layers_all = true;
			else if (d->layers >= 0)
				layers = (layers == HCS_COUNT_UNSET ? 0 : layers) + d->layers;
			if (d->experts == HCS_COUNT_ALL)
				experts_all = true;
			else if (d->experts >= 0)
				experts = experts == HCS_COUNT_UNSET ? d->experts : MAX(experts, d->experts);
			if (d->has_priority && !has_priority) {
				has_priority = true;
				priority	 = d->priority;
			}
		}
		hcs_device pin_tmp = {0};
		merge_pins_into(&pin_tmp, members, g->n_devices);
		char merged_pins[HCS_PINLIST_MAX];
		snprintf(merged_pins, sizeof(merged_pins), "%s", pin_tmp.pins);

		for (int i = 0; i < g->n_devices; i++) {
			hcs_device *d	= &h->devices[g->devices[i]];
			d->layers		= 0;
			d->experts		= HCS_COUNT_UNSET;
			d->pins[0]		= '\0';
			d->has_priority = false;
		}
		hcs_device *rep	  = &h->devices[g->devices[0]];
		rep->layers		  = layers_all ? HCS_COUNT_ALL : layers;
		rep->experts	  = experts_all ? HCS_COUNT_ALL : experts;
		rep->has_priority = has_priority;
		rep->priority	  = priority;
		snprintf(rep->pins, sizeof(rep->pins), "%s", merged_pins);
	}
	return memcmp(&old, h, sizeof(old)) != 0;
}

void hcs_loader_init(hcs_loader *l) {
	memset(l, 0, sizeof(*l));
}

int hcs_loader_open_section(hcs_loader *l, const char *device, char *err, size_t errlen) {
	for (int i = 0; i < l->n_sections; i++) {
		if (strcmp(l->sections[i].name, device) == 0) {
			snprintf(err, errlen, "duplicate section [hcs.%s]", device);
			return -1;
		}
	}
	if (l->n_sections >= HCS_MAX_DEVICES || strlen(device) >= HCS_NAME_MAX) {
		snprintf(err, errlen, "too many or too long [hcs.<device>] sections (max %d)",
				 HCS_MAX_DEVICES);
		return -1;
	}
	hcs_section *s = &l->sections[l->n_sections];
	memset(s, 0, sizeof(*s));
	snprintf(s->name, sizeof(s->name), "%s", device);
	device_defaults(&s->dev);
	return l->n_sections++;
}

static int parse_flag(const char *text) {
	static const char *const on[]  = {"on", "yes", "true", "1"};
	static const char *const off[] = {"off", "no", "false", "0"};
	for (size_t i = 0; i < 4; i++) {
		if (strcasecmp(text, on[i]) == 0)
			return 1;
		if (strcasecmp(text, off[i]) == 0)
			return 0;
	}
	return -1;
}

static int set_root_key(hcs_loader *l, const char *key, const char *value, char *err,
						size_t errlen) {
	if (strcasecmp(key, "enabled") == 0) {
		int b = parse_flag(value);
		if (l->has_enabled || b < 0) {
			snprintf(err, errlen,
					 l->has_enabled ? "duplicate key 'enabled' in section [hcs]"
									: "'enabled' expects on/off, got '%s'",
					 value);
			return -1;
		}
		l->enabled	   = b != 0;
		l->has_enabled = true;
		return 0;
	}
	if (strcasecmp(key, "devices") != 0) {
		snprintf(err, errlen, "unknown key '%s' in section [hcs]", key);
		return -1;
	}
	if (l->has_devices) {
		snprintf(err, errlen, "duplicate key 'devices' in section [hcs]");
		return -1;
	}
	if (strlen(value) >= sizeof(l->devices)) {
		snprintf(err, errlen, "'devices' value too long");
		return -1;
	}
	snprintf(l->devices, sizeof(l->devices), "%s", value);
	l->has_devices = true;
	return 0;
}

static int set_section_key(hcs_section *s, const char *key, const char *value, char *err,
						   size_t errlen) {
	enum {
		SEEN_TASKS		   = 1,
		SEEN_LAYERS		   = 2,
		SEEN_EXPERTS	   = 4,
		SEEN_PRIORITY	   = 8,
		SEEN_PINS		   = 16,
		SEEN_COMPUTE_SHARE = 32
	};
	unsigned bit = 0;
	int		 rc	 = 0;
	if (strcasecmp(key, "tasks") == 0) {
		bit = SEEN_TASKS;
		rc	= s->seen & bit ? 0 : hcs_parse_tasks(value, &s->dev.tasks);
	} else if (strcasecmp(key, "layers") == 0) {
		bit = SEEN_LAYERS;
		rc	= s->seen & bit ? 0 : hcs_parse_count(value, &s->dev.layers);
	} else if (strcasecmp(key, "experts") == 0) {
		bit = SEEN_EXPERTS;
		rc	= s->seen & bit ? 0 : hcs_parse_count(value, &s->dev.experts);
	} else if (strcasecmp(key, "compute_share") == 0) {
		bit = SEEN_COMPUTE_SHARE;
		rc	= s->seen & bit ? 0 : hcs_parse_count(value, &s->dev.compute_share);
		if (s->dev.compute_share == HCS_COUNT_ALL)
			rc = -1;
	} else if (strcasecmp(key, "priority") == 0) {
		bit = SEEN_PRIORITY;
		rc	= s->seen & bit ? 0 : hcs_parse_priority(value, &s->dev.priority);
	} else if (strcasecmp(key, "pins") == 0) {
		bit = SEEN_PINS;
		if (s->seen & bit)
			rc = -1;
		else {
			str_span trim = span_trim(value, strlen(value));
			rc = trim.len == 0 ? 0 : hcs_parse_pinlist(value, s->dev.pins, sizeof(s->dev.pins));
		}
	} else {
		snprintf(err, errlen, "unknown key '%s' in section [hcs.%s]", key, s->name);
		return -1;
	}
	if (s->seen & bit) {
		snprintf(err, errlen, "duplicate key '%s' in section [hcs.%s]", key, s->name);
		return -1;
	}
	if (rc < 0) {
		if (bit == SEEN_TASKS)
			snprintf(err, errlen, "'tasks' expects a comma list of prefill, decode, mtp, got '%s'",
					 value);
		else if (bit == SEEN_PRIORITY)
			snprintf(err, errlen, "'priority' expects a non-negative integer, got '%s'", value);
		else if (bit == SEEN_PINS)
			snprintf(err, errlen, "'pins' expects comma-separated expert ids or ranges, got '%s'",
					 value);
		else
			snprintf(err, errlen, "'%s' expects a non-negative integer or '*', got '%s'", key,
					 value);
		return -1;
	}
	s->seen |= bit;
	if (bit == SEEN_PRIORITY)
		s->dev.has_priority = true;
	return 0;
}

int hcs_loader_set(hcs_loader *l, int section, const char *key, const char *value, char *err,
				   size_t errlen) {
	if (section < 0)
		return set_root_key(l, key, value, err, errlen);
	return set_section_key(&l->sections[section], key, value, err, errlen);
}

static int find_section(const hcs_loader *l, const char *name) {
	for (int i = 0; i < l->n_sections; i++)
		if (strcmp(l->sections[i].name, name) == 0)
			return i;
	return -1;
}

static void append_section_device(hcs_config *h, const hcs_section *s, const char *name) {
	hcs_device *d = &h->devices[h->n_devices++];
	*d			  = s->dev;
	snprintf(d->name, HCS_NAME_MAX, "%s", name);
}

int hcs_loader_finish(const hcs_loader *l, hcs_config *out, char *err, size_t errlen) {
	if (!l->has_devices) {
		snprintf(err, errlen, "section [hcs] requires 'devices'");
		return -1;
	}
	bool		used[HCS_MAX_DEVICES] = {false};
	char		tok[HCS_NAME_MAX];
	const char *cursor = l->devices;
	hcs_config	h	   = {0};
	while (next_token(&cursor, tok, sizeof(tok))) {
		if (!tok[0])
			continue;
		if (h.n_devices >= HCS_MAX_DEVICES) {
			snprintf(err, errlen, "'devices' lists more than %d devices", HCS_MAX_DEVICES);
			return -1;
		}
		int found = find_section(l, tok);
		if (found < 0) {
			snprintf(err, errlen, "device '%s' has no [hcs.%s] section", tok, tok);
			return -1;
		}
		used[found] = true;
		append_section_device(&h, &l->sections[found], tok);
	}
	for (int i = 0; i < l->n_sections; i++) {
		if (!used[i]) {
			snprintf(err, errlen, "section [hcs.%s] is not listed in [hcs] devices",
					 l->sections[i].name);
			return -1;
		}
	}
	h.enabled = l->has_enabled ? l->enabled : true;
	if (h.n_devices == 0 && !h.enabled)
		hcs_set_simple(&h, "");
	*out = h;
	return 0;
}

void hcs_loader_finish_lenient(const hcs_loader *l, hcs_config *out) {
	bool		used[HCS_MAX_DEVICES] = {false};
	char		tok[HCS_NAME_MAX];
	const char *cursor = l->has_devices ? l->devices : NULL;
	hcs_config	h	   = {0};
	while (h.n_devices < HCS_MAX_DEVICES && next_token(&cursor, tok, sizeof(tok))) {
		if (!tok[0])
			continue;
		int found = find_section(l, tok);
		if (found >= 0) {
			used[found] = true;
			append_section_device(&h, &l->sections[found], tok);
			continue;
		}
		hcs_device *d = &h.devices[h.n_devices++];
		device_defaults(d);
		snprintf(d->name, HCS_NAME_MAX, "%s", tok);
	}
	for (int i = 0; i < l->n_sections && h.n_devices < HCS_MAX_DEVICES; i++)
		if (!used[i])
			append_section_device(&h, &l->sections[i], l->sections[i].name);
	if (h.n_devices == 0)
		return;
	h.enabled = l->has_enabled ? l->enabled : true;
	*out	  = h;
}

int hcs_migrate_legacy(hcs_config *h, const hcs_legacy *legacy, char *err, size_t errlen) {
	if (legacy->has_device && strcmp(legacy->device, "auto") != 0)
		snprintf(h->devices[0].name, HCS_NAME_MAX, "%s", legacy->device);
	if (legacy->has_ngl && legacy->ngl > 0) {
		snprintf(err, errlen,
				 "[model] ngl: partial offload is not supported by HCS v1; remove the key or "
				 "use kappai-cli --ngl");
		return -1;
	}
	if (legacy->has_ngl && legacy->ngl == 0)
		backend_format_device("cpu", 0, h->devices[0].name, HCS_NAME_MAX);
	if (legacy->has_cache && legacy->cache > 0) {
		h->enabled			  = true;
		h->devices[0].experts = legacy->cache;
	}
	return 0;
}

static void add_violation(violations *v, const char *device, const char *key, const char *fmt, ...)
	__attribute__((format(printf, 4, 5)));

static void add_violation(violations *v, const char *device, const char *key, const char *fmt,
						  ...) {
	char	msg[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(msg, sizeof(msg), fmt, ap);
	va_end(ap);

	char section[HCS_NAME_MAX + 8];
	if (device)
		snprintf(section, sizeof(section), "[hcs.%s]", device);
	else
		snprintf(section, sizeof(section), "[hcs]");
	if (v->len < v->cap)
		v->len += snprintf(v->buf + v->len, v->cap - v->len, "  %s %s: %s\n", section, key, msg);
}

static void check_device_name(violations *v, const hcs_config *h, int idx,
							  char (*available)[BACKEND_DEVICE_NAME_MAX], int n_available) {
	const char *name = h->devices[idx].name;
	char		backend_name[BACKEND_DEVICE_NAME_MAX];
	int			device_index = 0;
	if (backend_parse_device(name, backend_name, sizeof(backend_name), &device_index) != 0) {
		add_violation(v, name, "device", "'%s' is not a valid device name; expected <backend><n>",
					  name);
		return;
	}
	for (int j = 0; j < idx; j++)
		if (strcmp(h->devices[j].name, name) == 0) {
			add_violation(v, name, "device", "listed more than once in 'devices'");
			return;
		}
	if (strcmp(name, "cpu0") == 0)
		return;
	for (int j = 0; j < n_available; j++)
		if (strcmp(available[j], name) == 0)
			return;

	char list[HCS_DEVICE_LIST_MAX * BACKEND_DEVICE_NAME_MAX] = "";
	for (int j = 0; j < n_available; j++) {
		strncat(list, j ? ", " : "", sizeof(list) - strlen(list) - 1);
		strncat(list, available[j], sizeof(list) - strlen(list) - 1);
	}
	add_violation(v, name, "device", "'%s' is not an available device; available: %s", name, list);
}

static void check_device_fields(violations *v, const hcs_config *h, int idx, int *star_owner) {
	const hcs_device *d		  = &h->devices[idx];
	unsigned		  regular = d->tasks & HCS_TASKS_ALL;
	if (!d->tasks)
		add_violation(v, d->name, "tasks",
					  "no tasks listed; use prefill, decode, mtp or a "
					  "combination");
	else if (regular && regular != HCS_TASKS_ALL && !backend_device_is_host(d->name) &&
			 !(regular == HCS_TASK_PREFILL && backend_device_uma(d->name)))
		add_violation(v, d->name, "tasks",
					  "only cpu devices, or a unified-memory device running 'prefill' alone, can "
					  "run a single regular task; this device must run both prefill and decode "
					  "('tasks = prefill, decode')");
	if (d->layers == HCS_COUNT_UNSET)
		add_violation(v, d->name, "layers", "not set; use a layer count or '*'");
	if (d->layers != HCS_COUNT_ALL)
		return;
	if (*star_owner >= 0)
		add_violation(v, d->name, "layers", "'*' already used by [hcs.%s]; at most one '*' per key",
					  h->devices[*star_owner].name);
	else
		*star_owner = idx;
}

static int check_experts_star(violations *v, const hcs_config *h) {
	int owner = -1;
	for (int i = 0; i < h->n_devices; i++) {
		if (h->devices[i].experts != HCS_COUNT_ALL)
			continue;
		if (owner >= 0)
			add_violation(v, h->devices[i].name, "experts",
						  "'*' already used by [hcs.%s]; at most one '*' per key",
						  h->devices[owner].name);
		else
			owner = i;
	}

	return owner;
}

static int device_count(const hcs_device *d, hcs_field field) {
	return field == HCS_FIELD_EXPERTS ? d->experts : d->layers;
}

int hcs_resolve_counts(const hcs_config *h, hcs_field field, int total, int *held) {
	long numeric				= 0;
	int	 star					= -1;
	int	 pin_n[HCS_MAX_DEVICES] = {0};
	for (int i = 0; i < h->n_devices; i++) {
		int count = device_count(&h->devices[i], field);
		held[i]	  = count >= 0 ? count : 0;
		numeric += held[i];
		if (count == HCS_COUNT_ALL && star < 0)
			star = i;
	}
	if (field == HCS_FIELD_EXPERTS) {
		int ids[128];
		for (int i = 0; i < h->n_devices; i++) {
			if (!h->devices[i].pins[0])
				continue;
			pin_n[i] = hcs_pin_list_ids(h->devices[i].pins, ids, 128);
			numeric += pin_n[i];
		}
	}
	if (star >= 0 && numeric < total) {
		held[star] = total - (int)numeric + pin_n[star];
		numeric	   = total;
	} else if (field == HCS_FIELD_EXPERTS) {
		for (int i = 0; i < h->n_devices; i++)
			held[i] += pin_n[i];
	}
	return (int)MIN(numeric, INT_MAX);
}

static bool check_coverage(violations *v, const hcs_config *h, hcs_field field, int total,
						   int star_owner, bool moe_stream, int *held) {
	bool		experts	 = field == HCS_FIELD_EXPERTS;
	const char *key		 = experts ? "experts" : "layers";
	const char *unit	 = experts ? "expert(s)" : "layer(s)";
	const char *scope	 = experts ? " per layer" : "";
	int			assigned = hcs_resolve_counts(h, field, total, held);
	int			report	 = star_owner >= 0 ? star_owner : h->n_devices - 1;
	const char *name	 = h->devices[report].name;

	if (assigned > total) {
		add_violation(v, name, key, "%d %s assigned, model has %d%s; remove %d", assigned, unit,
					  total, scope, assigned - total);
		return false;
	}
	if (star_owner >= 0 && held[star_owner] == 0) {
		add_violation(v, name, key, "'*' has no %s remaining; all %d are already assigned", unit,
					  total);
		return false;
	}
	if (assigned < total) {
		if (experts && moe_stream)
			return true;
		add_violation(v, name, key,
					  "%d %s assigned, model has %d%s; add '%s = *' to a device or assign %d more",
					  assigned, unit, total, scope, key, total - assigned);
		return false;
	}
	return true;
}

static void check_cpu_task_coverage(violations *v, const hcs_config *h) {
	unsigned covered = 0;
	int		 first	 = -1;
	for (int i = 0; i < h->n_devices; i++) {
		if (!backend_device_is_host(h->devices[i].name))
			continue;
		covered |= h->devices[i].tasks;
		first = first < 0 ? i : first;
	}
	if (first < 0)
		return;
	if (!(covered & HCS_TASK_PREFILL))
		add_violation(v, h->devices[first].name, "tasks", "no cpu device runs prefill");
	if (!(covered & HCS_TASK_DECODE))
		add_violation(v, h->devices[first].name, "tasks", "no cpu device runs decode");
}

static int first_set_experts(const hcs_config *h) {
	for (int i = 0; i < h->n_devices; i++)
		if (h->devices[i].experts != HCS_COUNT_UNSET)
			return h->devices[i].experts;
	return HCS_COUNT_UNSET;
}

int hcs_pin_list_ids(const char *pins, int *out, int cap) {
	char canon[HCS_PINLIST_MAX];
	if (!pins[0] || hcs_parse_pinlist(pins, canon, sizeof(canon)) < 0)
		return 0;
	int	  n	   = 0;
	char *save = NULL;
	for (char *tok = strtok_r(canon, ",", &save); tok && n < cap; tok = strtok_r(NULL, ",", &save))
		out[n++] = atoi(tok);
	return n;
}

static void check_pin_rules(violations *v, const hcs_config *h, int n_experts) {
	int list[HCS_MAX_DEVICES][128];
	int len[HCS_MAX_DEVICES];
	for (int i = 0; i < h->n_devices; i++)
		len[i] = hcs_pin_list_ids(h->devices[i].pins, list[i], 128);
	for (int i = 0; i < h->n_devices; i++) {
		if (h->devices[i].experts >= 0 && len[i] > h->devices[i].experts)
			add_violation(v, h->devices[i].name, "pins",
						  "%d pinned expert(s) exceed the experts capacity of %d", len[i],
						  h->devices[i].experts);
		for (int k = 0; k < len[i]; k++) {
			for (int t = 0; t < k; t++)
				if (list[i][t] == list[i][k])
					add_violation(v, h->devices[i].name, "pins",
								  "expert %d is listed more than once", list[i][k]);
			if (n_experts > 0 && list[i][k] >= n_experts) {
				add_violation(v, h->devices[i].name, "pins",
							  "expert id %d out of range; the model has %d expert(s) per layer",
							  list[i][k], n_experts);
				continue;
			}
			for (int j = 0; j < i; j++)
				for (int t = 0; t < len[j]; t++)
					if (list[j][t] == list[i][k])
						add_violation(v, h->devices[i].name, "pins",
									  "expert %d is already pinned on '%s'; an expert can only "
									  "be pinned once",
									  list[i][k], h->devices[j].name);
		}
	}
}

static void check_model_rules(violations *v, const hcs_config *h, int n_layers, int n_experts,
							  int star_owner, int experts_star_owner, bool moe_stream) {
	int held[HCS_MAX_DEVICES];
	check_coverage(v, h, HCS_FIELD_LAYERS, n_layers, star_owner, false, held);
	if (n_experts > 0 && first_set_experts(h) != HCS_COUNT_UNSET) {
		int expert_held[HCS_MAX_DEVICES];
		check_coverage(v, h, HCS_FIELD_EXPERTS, n_experts, experts_star_owner, moe_stream,
					   expert_held);
	}

	if (n_experts > 0)
		check_pin_rules(v, h, n_experts);
	for (int i = 0; i < h->n_devices; i++) {
		const hcs_device *d = &h->devices[i];
		if (n_experts == 0 && d->experts != HCS_COUNT_UNSET)
			add_violation(v, d->name, "experts", "model is not a MoE model; remove this key");
		if (n_experts == 0 && d->has_priority)
			add_violation(v, d->name, "priority", "model is not a MoE model; remove this key");
	}
}

int hcs_probe_model(const char *path, int *n_layers, int *n_experts, int *n_kv_layers) {
	if (!path || !*path)
		return -1;
	log_mute_push();
	status_code s = model_probe_shape(path, n_layers, n_experts, n_kv_layers);
	log_mute_pop();
	return s == OK ? 0 : -1;
}

int hcs_validate(const hcs_config *config, const char *model_path, bool moe_stream, char *err,
				 size_t errlen) {
	hcs_config eff = hcs_effective(config);
	hcs_normalize_pools(&eff);
	const hcs_config *h = &eff;
	violations		  v = {err, errlen, 0};
	err[0]				= '\0';

	char available[HCS_DEVICE_LIST_MAX][BACKEND_DEVICE_NAME_MAX];
	int	 n_available = backend_enum_devices(available, HCS_DEVICE_LIST_MAX);

	if (h->n_devices <= 0) {
		char best[BACKEND_DEVICE_NAME_MAX];
		backend_best_device(best, sizeof(best));
		add_violation(&v, NULL, "devices", "no devices listed; e.g. 'devices = %s'", best);
	}

	int star_owner = -1;
	for (int i = 0; i < h->n_devices; i++) {
		check_device_name(&v, h, i, available, n_available);
		check_device_fields(&v, h, i, &star_owner);
	}
	int experts_star_owner = check_experts_star(&v, h);
	check_cpu_task_coverage(&v, h);

	int n_layers = 0, n_experts = 0, n_kv_layers = 0;
	if (h->n_devices > 0) {
		if (!config->enabled)
			return err[0] ? -1 : 0;
		if (diffusion_probe(model_path)) {
			if (h->n_devices > 1)
				add_violation(&v, NULL, "devices", "diffusion models run on a single device");
			return err[0] ? -1 : 0;
		}
		if (tts_probe(model_path)) {
			if (h->n_devices > 1)
				add_violation(&v, NULL, "devices", "TTS models run on a single device");
			return err[0] ? -1 : 0;
		}
		if (hcs_probe_model(model_path, &n_layers, &n_experts, &n_kv_layers) == 0)
			check_model_rules(&v, h, n_layers, n_experts, star_owner, experts_star_owner,
							  moe_stream);
		else
			v.len += snprintf(err + v.len, v.len < errlen ? errlen - v.len : 0,
							  "  cannot validate HCS: model '%s' unreadable\n",
							  model_path ? model_path : "");
	}
	return err[0] ? -1 : 0;
}

static void materialize_layer_map(const hcs_config *h, const hcs_config *names, int n_layers,
								  config *cfg) {
	int held[HCS_MAX_DEVICES];
	hcs_resolve_counts(h, HCS_FIELD_LAYERS, n_layers, held);
	for (int d = 0; d < h->n_devices && cfg->n_layer_devices < CONFIG_MAX_LAYER_DEVICES; d++) {
		if (held[d] == 0)
			continue;
		cfg->layer_devices[cfg->n_layer_devices] = names->devices[d].name;
		cfg->layer_counts[cfg->n_layer_devices]	 = held[d];
		cfg->n_layer_devices++;
	}
	if (cfg->n_layer_devices > 0)
		cfg->device = cfg->layer_devices[0];
}

static void materialize_expert_parts(const hcs_config *h, const hcs_config *names, int n_experts,
									 config *cfg) {
	bool any_pins = false;
	for (int d = 0; d < h->n_devices; d++)
		any_pins |= h->devices[d].pins[0] != '\0';
	if (!h->enabled || n_experts <= 0 || (first_set_experts(h) == HCS_COUNT_UNSET && !any_pins))
		return;
	int expert_held[HCS_MAX_DEVICES];
	hcs_resolve_counts(h, HCS_FIELD_EXPERTS, n_experts, expert_held);
	for (int d = 0; d < h->n_devices && cfg->n_expert_devices < CONFIG_MAX_LAYER_DEVICES; d++) {
		int	 held	  = expert_held[d];
		bool has_pins = h->devices[d].pins[0] != '\0';
		if (held <= 0 && !has_pins)
			continue;
		int slot				  = cfg->n_expert_devices;
		cfg->expert_devices[slot] = names->devices[d].name;
		cfg->expert_counts[slot]  = held;
		cfg->expert_priorities[slot] =
			h->devices[d].has_priority ? h->devices[d].priority : CONFIG_PRIORITY_UNSET;
		if (has_pins) {
			snprintf(cfg->expert_pin_storage[slot], CONFIG_PIN_LIST_MAX, "%s", h->devices[d].pins);
			cfg->expert_pins[slot] = cfg->expert_pin_storage[slot];
		} else {
			cfg->expert_pins[slot] = NULL;
		}
		cfg->n_expert_devices++;
	}
	for (int d = 0; d < h->n_devices; d++) {
		if ((backend_device_is_host(h->devices[d].name) ||
			 backend_device_uma(h->devices[d].name)) &&
			h->devices[d].has_priority) {
			cfg->host_priority = h->devices[d].priority;
			break;
		}
	}
}

static void materialize_cpu_tasks(const hcs_config *eff, config *cfg) {
	memset(cfg->cpu_cluster_tasks, 0, sizeof(cfg->cpu_cluster_tasks));
	cfg->n_prefill_devices = 0;
	for (int d = 0; d < eff->n_devices; d++)
		if (!backend_device_is_host(eff->devices[d].name) &&
			eff->devices[d].tasks == HCS_TASK_PREFILL &&
			cfg->n_prefill_devices < CONFIG_MAX_LAYER_DEVICES) {
			char *slot = cfg->prefill_devices[cfg->n_prefill_devices++];
			snprintf(slot, sizeof(cfg->prefill_devices[0]), "%s", eff->devices[d].name);
		}
	for (int d = 0; d < eff->n_devices; d++) {
		char name[BACKEND_DEVICE_NAME_MAX];
		int	 cluster = 0;
		if (!backend_device_is_host(eff->devices[d].name) ||
			backend_parse_device(eff->devices[d].name, name, sizeof(name), &cluster) != 0 ||
			cluster >= CONFIG_MAX_CPU_CLUSTERS)
			continue;
		unsigned tasks = eff->devices[d].tasks;
		if (tasks & HCS_TASK_MTP)
			tasks |= HCS_TASKS_ALL;
		cfg->cpu_cluster_tasks[cluster] |= tasks & HCS_TASKS_ALL;
	}
}

static void hcs_materialize_monitor_devices(const hcs_config *raw, const hcs_config *eff,
											config *cfg, bool probed, int n_layers, int n_experts) {
	cfg->hcs_enabled   = raw->enabled;
	cfg->n_hcs_devices = MIN(raw->n_devices, CONFIG_MAX_HCS_DEVICES);
	cfg->n_hcs_pools   = 0;

	hcs_pool_group pools[HCS_MAX_DEVICES];
	int			   n_pools = hcs_build_pools(raw, pools);
	for (int p = 0; p < n_pools; p++) {
		cfg->hcs_pool_is_host[p] = pools[p].host;
		for (int k = 0; k < pools[p].n_devices; k++) {
			int idx = pools[p].devices[k];
			if (idx < cfg->n_hcs_devices)
				cfg->hcs_devices[idx].pool = p;
		}
	}
	cfg->n_hcs_pools = n_pools;

	int held_layers[HCS_MAX_DEVICES]  = {0};
	int held_experts[HCS_MAX_DEVICES] = {0};
	if (probed)
		hcs_resolve_counts(eff, HCS_FIELD_LAYERS, n_layers, held_layers);
	if (n_experts > 0)
		hcs_resolve_counts(eff, HCS_FIELD_EXPERTS, n_experts, held_experts);

	for (int d = 0; d < cfg->n_hcs_devices; d++) {
		const hcs_device  *src = &raw->devices[d];
		config_hcs_device *dst = &cfg->hcs_devices[d];
		memset(dst, 0, sizeof(*dst));
		snprintf(dst->name, sizeof(dst->name), "%s", src->name);
		dst->tasks		   = src->tasks;
		dst->compute_share = cfg->n_hcs_devices > 1 ? MAX(src->compute_share, 0) : 0;
		dst->layers		   = src->layers;
		dst->layers_held   = probed ? held_layers[d] : 0;
		dst->experts	   = src->experts;
		dst->experts_held  = n_experts > 0 ? held_experts[d] : 0;
		dst->has_priority  = src->has_priority;
		dst->priority	   = src->priority;
		dst->has_pins	   = src->pins[0] != '\0';
		snprintf(dst->pins, sizeof(dst->pins), "%s", src->pins);
	}
}

void hcs_materialize(const hcs_config *h, const char *model_path, config *cfg) {
	hcs_config raw = hcs_effective(h);
	hcs_config eff = raw;
	hcs_normalize_pools(&eff);
	cfg->ngl	= -1;
	cfg->device = h->devices[0].name;
	materialize_cpu_tasks(&eff, cfg);
	cfg->mtp_device = NULL;
	for (int d = 0; d < h->n_devices; d++)
		if (h->devices[d].tasks & HCS_TASK_MTP) {
			cfg->mtp_device = h->devices[d].name;
			break;
		}

	int	 n_layers = 0, n_experts = 0, n_kv_layers = 0;
	bool probed = hcs_probe_model(model_path, &n_layers, &n_experts, &n_kv_layers) == 0;
	hcs_materialize_monitor_devices(&raw, &eff, cfg, probed, n_layers, n_experts);
	if (probed && eff.n_devices >= 2)
		materialize_layer_map(&eff, h, n_layers, cfg);
	materialize_expert_parts(&eff, h, n_experts, cfg);

	int expert_held[HCS_MAX_DEVICES];
	hcs_resolve_counts(&eff, HCS_FIELD_EXPERTS, n_experts > 0 ? n_experts : 0, expert_held);
	int cached = 0;
	for (int d = 0; d < eff.n_devices; d++)
		cached += expert_held[d];
	int experts = first_set_experts(&eff);
	if (experts == HCS_COUNT_ALL)
		cfg->moe_cache_cap = INT_MAX;
	else if (experts != HCS_COUNT_UNSET)
		cfg->moe_cache_cap = cached > 0 ? cached : experts;
}
