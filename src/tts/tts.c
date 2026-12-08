#include "tts/tts.h"
#include "loader/loader.h"
#include "log.h"
#include "profile.h"

#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define TTS_MAX_MODELS 8
#define TTS_PROMPT_MAX 8192
#define TTS_ERR_MAX 512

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

static void put_u32(FILE *f, uint32_t v) {
	uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
	fwrite(b, 1, 4, f);
}

static void put_u16(FILE *f, uint16_t v) {
	uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
	fwrite(b, 1, 2, f);
}

status_code tts_write_wav(const char *path, const float *pcm, int n_samples, int sample_rate) {
	FILE *f = fopen(path, "wb");
	if (!f)
		return ERR_IO;
	uint32_t data_bytes = (uint32_t)n_samples * 2;
	fwrite("RIFF", 1, 4, f);
	put_u32(f, 36 + data_bytes);
	fwrite("WAVEfmt ", 1, 8, f);
	put_u32(f, 16);
	put_u16(f, 1);
	put_u16(f, 1);
	put_u32(f, (uint32_t)sample_rate);
	put_u32(f, (uint32_t)sample_rate * 2);
	put_u16(f, 2);
	put_u16(f, 16);
	fwrite("data", 1, 4, f);
	put_u32(f, data_bytes);
	for (int i = 0; i < n_samples; i++) {
		float v = pcm[i];
		if (v > 1.0f)
			v = 1.0f;
		if (v < -1.0f)
			v = -1.0f;
		int16_t s = (int16_t)lrintf(v * 32767.0f);
		put_u16(f, (uint16_t)s);
	}
	bool ok = ferror(f) == 0;
	fclose(f);
	return ok ? OK : ERR_IO;
}

static volatile sig_atomic_t g_interrupt;

static void on_sigint(int sig) {
	(void)sig;
	g_interrupt = 1;
}

static void install_sigint_handler(int flags) {
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = on_sigint;
	sa.sa_flags	  = flags;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGINT, &sa, NULL);
}

static bool auto_output_path(const char *dir, uint64_t seed, char *buf, size_t cap) {
	time_t	  now = time(NULL);
	struct tm tm;
	char	  stamp[32];
	localtime_r(&now, &tm);
	strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);
	return snprintf(buf, cap, "%s/tts-%s-%llu.wav", dir, stamp, (unsigned long long)seed) <
		   (int)cap;
}

static status_code generate_wav(tts_model *m, const tts_params *params, const char *out_path,
								const char *out_dir, const char *text) {
	tts_params run = *params;
	run.text	   = text;
	run.seed	   = params->seed ? params->seed : time_us();

	char		auto_path[PATH_MAX];
	const char *path = out_path;
	if (!path) {
		if (!auto_output_path(out_dir, run.seed, auto_path, sizeof(auto_path))) {
			fprintf(stderr, "output path too long\n\n");
			return ERR_INVALID_ARG;
		}
		path = auto_path;
	}

	uint64_t t0 = time_us();
	float	*pcm;
	int		 n = 0, rate = 0;
	g_interrupt = 0;
	install_sigint_handler(SA_RESTART);
	status_code s = tts_generate(m, &run, &pcm, &n, &rate);
	install_sigint_handler(0);
	if (s == ERR_INTERRUPTED) {
		printf("[interrupted]\n\n");
		return s;
	}
	if (s != OK) {
		fprintf(stderr, "synthesis failed: %s\n\n", status_str(s));
		return s;
	}
	s = tts_write_wav(path, pcm, n, rate);
	xfree(pcm);
	if (s != OK) {
		fprintf(stderr, "cannot write '%s': %s\n\n", path, status_str(s));
		return s;
	}
	printf("[saved %s, %.2fs audio in %.1fs]\n\n", path, (double)n / (double)rate,
		   (double)(time_us() - t0) / 1e6);
	return OK;
}

static bool read_prompt(char *line, size_t cap) {
	printf("> ");
	fflush(stdout);
	if (!fgets(line, (int)cap, stdin))
		return false;
	size_t len		= strlen(line);
	bool   complete = len > 0 && line[len - 1] == '\n';
	if (!complete && !feof(stdin)) {
		int ch;
		while ((ch = getchar()) != '\n' && ch != EOF)
			;
		fprintf(stderr, "prompt too long (max %d characters)\n\n", TTS_PROMPT_MAX - 1);
		line[0] = '\0';
		return true;
	}
	while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
		line[--len] = '\0';
	return true;
}

int tts_run(const tts_files *files, const tts_params *params, const char *out_path,
			const char *out_dir, bool debug) {
	if (!files->model || !files->model[0] || !files->vocoder || !files->vocoder[0]) {
		fprintf(stderr, "kappai: TTS needs both a model and a vocoder file\n");
		return 1;
	}
	if (!out_path) {
		char err[TTS_ERR_MAX];
		if (mkdir_p(out_dir, err, sizeof(err)) < 0) {
			fprintf(stderr, "kappai: %s\n", err);
			return 1;
		}
	}

	log_init(log_default_config());
	if (debug)
		log_set_level(LOG_DEBUG);

	char	   err[TTS_ERR_MAX];
	tts_model *m = tts_open(files, err, sizeof(err));
	if (!m) {
		ERROR("%s", err);
		return 1;
	}

	int rc = 0;
	if (params->text)
		rc = generate_wav(m, params, out_path, out_dir, params->text) == OK ? 0 : 1;
	else {
		printf("kappai tts. Each line is synthesized to a wav file. Commands: /exit\n\n");
		install_sigint_handler(0);
		char line[TTS_PROMPT_MAX];
		while (read_prompt(line, sizeof(line))) {
			if (!line[0])
				continue;
			if (!strcmp(line, "/exit") || !strcmp(line, "/quit"))
				break;
			g_interrupt = 0;
			generate_wav(m, params, NULL, out_dir, line);
		}
	}
	signal(SIGINT, SIG_DFL);
	tts_close(m);
	return rc;
}
