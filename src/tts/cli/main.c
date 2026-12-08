#include "tts/tts.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>

static void usage(const char *prog) {
	fprintf(stderr,
			"usage: %s --model PATH [--vocoder PATH] [-p TEXT] [options]\n"
			"  without -p an interactive session starts, each line is synthesized to a wav file\n"
			"  -o, --out PATH            exact output file, only with -p\n"
			"      --out-dir DIR         (default ., wav files are named automatically)\n"
			"      --device SPEC         (default cpu0, e.g. vulkan0)\n"
			"      --debug\n",
			prog);
}

enum {
	OPT_MODEL = 256,
	OPT_VOCODER,
	OPT_OUT_DIR,
	OPT_DEVICE,
	OPT_DEBUG,
};

static const struct option long_opts[] = {
	{"model", required_argument, 0, OPT_MODEL},
	{"vocoder", required_argument, 0, OPT_VOCODER},
	{"prompt", required_argument, 0, 'p'},
	{"out", required_argument, 0, 'o'},
	{"out-dir", required_argument, 0, OPT_OUT_DIR},
	{"device", required_argument, 0, OPT_DEVICE},
	{"debug", no_argument, 0, OPT_DEBUG},
	{"help", no_argument, 0, 'h'},
	{0, 0, 0, 0},
};

int main(int argc, char **argv) {
	tts_files	files	= {.device = "cpu0"};
	tts_params	params	= {0};
	const char *out		= NULL;
	const char *out_dir = ".";
	bool		debug	= false;

	int opt;
	while ((opt = getopt_long(argc, argv, "p:o:h", long_opts, NULL)) != -1) {
		switch (opt) {
		case OPT_MODEL:
			files.model = optarg;
			break;
		case OPT_VOCODER:
			files.vocoder = optarg;
			break;
		case 'p':
			params.text = optarg;
			break;
		case 'o':
			out = optarg;
			break;
		case OPT_OUT_DIR:
			out_dir = optarg;
			break;
		case OPT_DEVICE:
			files.device = optarg;
			break;
		case OPT_DEBUG:
			debug = true;
			break;
		default:
			usage(argv[0]);
			return 1;
		}
	}
	if (!files.model) {
		usage(argv[0]);
		return 1;
	}
	return tts_run(&files, &params, out, out_dir, debug);
}
