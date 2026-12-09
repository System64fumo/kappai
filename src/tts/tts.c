#include "tts/tts.h"
#include "loader/loader.h"
#include "log.h"

#include <stdio.h>
#include <string.h>

#define TTS_MAX_MODELS 8

static const tts_ops *g_registry[TTS_MAX_MODELS];
static int			  g_registry_count;

void tts_register(const tts_ops *ops) {
	if (g_registry_count < TTS_MAX_MODELS)
		g_registry[g_registry_count++] = ops;
}

static const tts_ops *tts_find_ops(const gguf_ctx *g) {
	for (int i = 0; i < g_registry_count; i++)
		if (g_registry[i]->detect(g))
			return g_registry[i];
	return NULL;
}

bool tts_probe_gguf(const gguf_ctx *g) {
	return g && tts_find_ops(g) != NULL;
}

bool tts_probe(const char *path) {
	if (!path || !*path)
		return false;
	gguf_ctx  g;
	log_level saved = log_get_level();
	log_set_level((log_level)(LOG_ERROR + 1));
	status_code s = loader_load_metadata(&g, path);
	log_set_level(saved);
	if (s != OK)
		return false;
	bool found = tts_find_ops(&g) != NULL;
	gguf_free(&g);
	return found;
}

tts_model *tts_open(const tts_files *files, char *err, size_t err_len) {
	gguf_ctx g;
	if (loader_load_metadata(&g, files->model) != OK) {
		snprintf(err, err_len, "cannot load '%s'", files->model);
		return NULL;
	}
	const tts_ops *ops = tts_find_ops(&g);
	if (!ops) {
		snprintf(err, err_len, "'%s' is not a supported TTS model", files->model);
		gguf_free(&g);
		return NULL;
	}
	tts_model *m = ops->open(files, &g);
	if (!m)
		snprintf(err, err_len, "failed to load %s", ops->name);
	return m;
}

void tts_close(tts_model *m) {
	if (m)
		m->ops->close(m);
}

status_code tts_generate(tts_model *m, const tts_params *p, float **pcm, int *n_samples,
						 int *sample_rate) {
	return m->ops->generate(m, p, pcm, n_samples, sample_rate);
}
