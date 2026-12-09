#ifndef HCS_H
#define HCS_H

#include "config.h"
#include "threadpool.h"

#include <stdbool.h>
#include <stddef.h>

#define HCS_MAX_DEVICES 8
#define HCS_NAME_MAX 64
#define HCS_ERR_MAX 4096

#define HCS_TASK_PREFILL TPOOL_PHASE_PREFILL
#define HCS_TASK_DECODE TPOOL_PHASE_DECODE
#define HCS_TASK_MTP (1u << 2)
#define HCS_TASKS_ALL TPOOL_PHASES_ALL

#define HCS_COUNT_ALL (-1)
#define HCS_COUNT_UNSET (-2)

#define HCS_PINLIST_MAX CONFIG_PIN_LIST_MAX

typedef enum {
	HCS_FIELD_LAYERS,
	HCS_FIELD_EXPERTS,
} hcs_field;

typedef struct {
	char	 name[HCS_NAME_MAX];
	unsigned tasks;
	int		 layers;
	int		 experts;
	char	 pins[HCS_PINLIST_MAX];
	bool	 has_priority;
	int		 priority;
} hcs_device;

typedef struct {
	bool	   enabled;
	int		   n_devices;
	hcs_device devices[HCS_MAX_DEVICES];
} hcs_config;

typedef struct {
	char	   name[HCS_NAME_MAX];
	hcs_device dev;
	unsigned   seen;
} hcs_section;

typedef struct {
	char		devices[HCS_MAX_DEVICES * (HCS_NAME_MAX + 2)];
	bool		has_devices;
	bool		has_enabled;
	bool		enabled;
	bool		devices_seen;
	hcs_section sections[HCS_MAX_DEVICES];
	int			n_sections;
} hcs_loader;

typedef struct {
	bool has_device;
	bool has_ngl;
	bool has_cache;
	char device[HCS_NAME_MAX];
	int	 ngl;
	int	 cache;
} hcs_legacy;

void hcs_defaults(hcs_config *h);
void hcs_set_simple(hcs_config *h, const char *device);
bool hcs_normalize_pools(hcs_config *h);

int			hcs_parse_count(const char *text, int *out);
const char *hcs_format_count(int value, char *buf, size_t cap);
int			hcs_parse_priority(const char *text, int *out);
int			hcs_parse_pinlist(const char *text, char *out, size_t cap);
int			hcs_pin_list_ids(const char *pins, int *out, int cap);
int			hcs_parse_tasks(const char *text, unsigned *out);
void		hcs_format_tasks(unsigned tasks, char *buf, size_t cap);
void		hcs_format_devices(const hcs_config *h, char *buf, size_t cap);
void hcs_format_devices_subset(const hcs_config *h, const int *idx, int n, char *buf, size_t cap);

void hcs_loader_init(hcs_loader *l);
int	 hcs_loader_open_section(hcs_loader *l, const char *device, char *err, size_t errlen);
int	 hcs_loader_set(hcs_loader *l, int section, const char *key, const char *value, char *err,
					size_t errlen);
int	 hcs_loader_finish(const hcs_loader *l, hcs_config *out, char *err, size_t errlen);
void hcs_loader_finish_lenient(const hcs_loader *l, hcs_config *out);

int hcs_migrate_legacy(hcs_config *h, const hcs_legacy *legacy, char *err, size_t errlen);

int hcs_layout_order(const hcs_config *h, int *order);
int hcs_resolve_counts(const hcs_config *h, hcs_field field, int total, int *held);
int hcs_probe_model(const char *path, int *n_layers, int *n_experts, int *n_kv_layers);

int hcs_validate(const hcs_config *h, const char *model_path, bool moe_stream, char *err,
				 size_t errlen);

void hcs_materialize(const hcs_config *h, const char *model_path, config *cfg);

#endif
