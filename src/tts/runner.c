#include "log.h"
#include "profile.h"
#include "tts/tts.h"

#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define TTS_PROMPT_MAX 8192
#define TTS_ERR_MAX 512

static volatile sig_atomic_t g_interrupt;

static void on_sigint(int sig) {
	UNUSED(sig);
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
	if (!files->model || !files->model[0]) {
		fprintf(stderr, "kappai: TTS needs a model file\n");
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
