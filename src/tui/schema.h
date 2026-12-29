#ifndef TUI_SCHEMA_H
#define TUI_SCHEMA_H

#include "config.h"
#include "diffusion/runner.h"
#include "hcs.h"
#include "tts/tts.h"

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SC_NAME_MAX 128
#define SC_PATH_MAX PATH_MAX
#define SC_TEXT_MAX 64
#define SC_METRICS_MAX 32
#define SC_PINLIST_MAX 256
#define SC_SYSTEM_MAX 4096
#define SC_HOST_MAX 256

#define SC_MAX_CONFIGS 512
#define SC_ERR_MAX 512
#define SC_WARN_MAX 512

typedef struct {
	char name[SC_NAME_MAX];
	char model[SC_PATH_MAX];
	char vae[SC_PATH_MAX];
	char llm[SC_PATH_MAX];
	char vocoder[SC_PATH_MAX];
	char mtp_model[SC_PATH_MAX];
	char mtp_device[SC_TEXT_MAX];
	char diffusion_vae_device[SC_TEXT_MAX];
	char diffusion_llm_device[SC_TEXT_MAX];
	char negative_prompt[SC_SYSTEM_MAX];
	char output_dir[SC_PATH_MAX];
	char preview_path[SC_PATH_MAX];
	char repack[SC_TEXT_MAX];
	char moe_pin_list[SC_PINLIST_MAX];
	char metrics[SC_METRICS_MAX];
	char reasoning[SC_TEXT_MAX];
	char system[SC_SYSTEM_MAX];
	char host[SC_HOST_MAX];
	char api_key[SC_HOST_MAX];

	hcs_config hcs;

	uint64_t seed;

	int ctx_size;
	int ngram_cache_mb;
	int top_k;
	int repeat_last_n;
	int server_port;
	int server_slots;
	int width;
	int height;
	int steps;
	int mtp_draft;

	float temperature;
	float top_p;
	float min_p;
	float repeat_penalty;
	float cfg_scale;
	float mtp_min_prob;
	float preview_interval;

	bool flash_attn;
	bool use_mmap;
	bool moe_stream;
	bool moe_preload;
	bool warmup;
	bool profile_time;
	bool mtp;
	bool monitoring;
} saved_config;

typedef enum {
	FLD_STR,
	FLD_INT,
	FLD_FLOAT,
	FLD_BOOL,
	FLD_ENUM,
	FLD_U64,
} fld_type;

typedef enum {
	UIK_TEXT = 0,
	UIK_PATH,
	UIK_MODEL_PATH,
	UIK_SELECT,
	UIK_MULTI,
} fld_uikind;

typedef struct {
	const char		  *key;
	const char		  *label;
	const char		  *hint;
	size_t			   offset;
	size_t			   max_len;
	double			   lo;
	double			   hi;
	const char *const *choices;
	fld_type		   type;
	fld_uikind		   uik;
	int				   multiple_of;
	bool			   empty_all;
	const char		  *model_type;
} field_desc;

typedef struct {
	const char		 *name;
	const field_desc *fields;
	int				  n_fields;
} schema_tab;

extern const schema_tab SCHEMA_TABS[];
extern const int		SCHEMA_TAB_COUNT;

typedef struct {
	char name[SC_NAME_MAX];
	char path[SC_PATH_MAX];
} sc_entry;

void	   *sc_field_ptr(saved_config *sc, const field_desc *f);
const char *sc_format_value(const saved_config *sc, const field_desc *f, char *buf, size_t buflen,
							bool display);
int			sc_parse_value(saved_config *sc, const field_desc *f, const char *value, char *err,
						   size_t errlen);
const char *sc_field_hint(const field_desc *f);

void		sc_defaults(saved_config *sc);
void		sc_sanitize_name(const char *in, char *out, size_t outlen);
const char *sc_configs_dir(void);
int			sc_list(sc_entry *entries, int max, char *err, size_t errlen);
int			sc_load(const char *path, saved_config *sc, char *err, size_t errlen);
int	 sc_load_lenient(const char *path, saved_config *sc, char *warn, size_t warnlen, char *err,
					 size_t errlen);
void sc_resolve_model_paths(saved_config *sc);
int	 sc_save(const saved_config *sc, const char *orig_name, char *err, size_t errlen);
int	 sc_delete(const sc_entry *entry, char *err, size_t errlen);

void sc_materialize(const saved_config *sc, config *cfg, cli_args *a);
void sc_materialize_diffusion(const saved_config *sc, diffusion_files *files, diffusion_params *p,
							  diffusion_output *out);
void sc_materialize_tts(const saved_config *sc, tts_files *files, tts_params *params,
						const char **out_dir);

void sc_multi_parse(const char *val, const char *const choices[], int n, bool empty_all, bool *sel);
void sc_multi_format(char *out, size_t cap, const char *const choices[], int n, bool empty_all,
					 const bool *sel);
void sc_default_name(char *out, size_t cap);

#endif
