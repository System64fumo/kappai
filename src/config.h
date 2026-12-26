#ifndef CONFIG_H
#define CONFIG_H

#include "diffusion/diffusion.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#define CONFIG_MAX_LAYER_DEVICES 8
#define CONFIG_MAX_CPU_CLUSTERS 8
#define CONFIG_MAX_HCS_DEVICES 16
#define CONFIG_HCS_NAME_MAX 64
#define CONFIG_PIN_LIST_MAX 256
#define CONFIG_PRIORITY_UNSET (-1)

#define CONFIG_TASK_PREFILL (1u << 0)
#define CONFIG_TASK_DECODE (1u << 1)
#define CONFIG_TASK_MTP (1u << 2)
#define CONFIG_TASKS_ALL (CONFIG_TASK_PREFILL | CONFIG_TASK_DECODE)

typedef struct {
	char	 name[CONFIG_HCS_NAME_MAX];
	unsigned tasks;
	int		 layers;
	int		 layers_held;
	int		 experts;
	int		 experts_held;
	bool	 has_priority;
	int		 priority;
	bool	 has_pins;
	char	 pins[CONFIG_PIN_LIST_MAX];
	int		 pool;
	int		 compute_share;
} config_hcs_device;

#define CONFIG_DEFAULT_TEMPERATURE 0.80f
#define CONFIG_DEFAULT_TOP_K 40
#define CONFIG_DEFAULT_TOP_P 0.90f
#define CONFIG_DEFAULT_MIN_P 0.10f
#define CONFIG_DEFAULT_SERVER_SLOTS 4

struct backend;
struct gguf_ctx;

typedef struct config {
	const char		*device;
	struct backend	*shared_backend;
	const char		*model;
	struct gguf_ctx *preparsed_gguf;
	const char		*moe_pin_list;
	const char		*monitor;
	const char		*repack;
	const char		*fuse;
	const char		*mtp_device;
	const char		*mtp_model;
	uint64_t		 seed;

	int			ctx_size;
	int			server_slots;
	int			kv_quant;
	int			moe_cache_cap;
	int			ngram_cache_mb;
	int			moe_pin;
	int			ngl;
	int			mtp_draft;
	float		mtp_min_prob;
	int			n_layer_devices;
	const char *layer_devices[CONFIG_MAX_LAYER_DEVICES];
	int			layer_counts[CONFIG_MAX_LAYER_DEVICES];
	int			n_expert_devices;
	const char *expert_devices[CONFIG_MAX_LAYER_DEVICES];
	int			expert_counts[CONFIG_MAX_LAYER_DEVICES];
	int			expert_priorities[CONFIG_MAX_LAYER_DEVICES];
	const char *expert_pins[CONFIG_MAX_LAYER_DEVICES];
	char		expert_pin_storage[CONFIG_MAX_LAYER_DEVICES][CONFIG_PIN_LIST_MAX];
	int			host_priority;
	int			tpool_spin_us;
	int			tpool_done_spin_us;
	unsigned	cpu_cluster_tasks[CONFIG_MAX_CPU_CLUSTERS];
	int			n_prefill_devices;
	char		prefill_devices[CONFIG_MAX_LAYER_DEVICES][64];

	bool			  debug;
	bool			  use_mmap;
	bool			  hcs_enabled;
	int				  n_hcs_devices;
	int				  n_hcs_pools;
	bool			  hcs_pool_is_host[CONFIG_MAX_HCS_DEVICES];
	config_hcs_device hcs_devices[CONFIG_MAX_HCS_DEVICES];
	bool			  flash_attn;
	bool			  debug_forward;
	bool			  moe_stream;
	bool			  moe_preload;
	bool			  profile_time;
	bool			  reasoning;
	const char		 *reasoning_effort;
	bool			  disable_failsafes;
	bool			  shared_weights;
	bool			  mtp;
	bool			  raw;
} config;

config config_defaults(void);

int parse_bool_token(const char *s);

void config_init(const config *cfg);

const config *config_get(void);

typedef struct {
	const char *prompt;
	const char *system;

	bool interactive;
	bool output_stream;

	int	  n_predict;
	float temperature;
	int	  top_k;
	float top_p;
	float min_p;

	float repeat_penalty;
	int	  repeat_last_n;

	bool		list_devices;
	bool		dump_metadata;
	bool		debug_prompt;
	const char *grep_vocab;
	char		metrics[32];
	bool		warmup;

	const char *server_host;
	int			server_port;
	const char *server_api_key;
	int			server_slots;

	const char		*vocoder;
	diffusion_files	 diffusion;
	diffusion_params image;

	bool is_server;
} cli_args;

void config_usage(FILE *fp, bool is_server);

void cli_args_defaults(cli_args *a);

int parse_args(int argc, char **argv, config *cfg, cli_args *a);

#endif
