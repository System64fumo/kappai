#ifndef TTS_H
#define TTS_H

#include "common.h"
#include "loader/gguf.h"

typedef struct {
	const char *model;
	const char *vocoder;
	const char *device;
} tts_files;

typedef struct {
	const char *text;
	uint64_t	seed;
} tts_params;

typedef struct tts_model tts_model;
typedef struct tts_ops	 tts_ops;

struct tts_model {
	const tts_ops *ops;
};

struct tts_ops {
	const char *name;
	bool (*detect)(const gguf_ctx *g);
	tts_model *(*open)(const tts_files *files, gguf_ctx *g);
	void (*close)(tts_model *m);
	status_code (*generate)(tts_model *m, const tts_params *p, float **pcm, int *n_samples,
							int *sample_rate);
};

void tts_register(const tts_ops *ops);

#define TTS_REGISTER(id, ops_ptr)                                                                  \
	static void __attribute__((constructor)) tts_autoreg_##id(void) {                              \
		tts_register(ops_ptr);                                                                     \
	}

bool		tts_probe(const char *path);
bool		tts_probe_gguf(const gguf_ctx *g);
tts_model  *tts_open(const tts_files *files, char *err, size_t err_len);
void		tts_close(tts_model *m);
status_code tts_generate(tts_model *m, const tts_params *p, float **pcm, int *n_samples,
						 int *sample_rate);
status_code tts_write_wav(const char *path, const float *pcm, int n_samples, int sample_rate);
char	   *tts_encode_wav(const float *pcm, int n_samples, int sample_rate, size_t *len);
int			tts_run(const tts_files *files, const tts_params *params, const char *out_path,
					const char *out_dir, bool debug);

#endif
