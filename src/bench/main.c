#include "master.h"
#include "worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK 32

static int usage(const char *prog) {
	fprintf(stderr,
			"usage: %s [--spin US] --listen PORT device\n"
			"       MoE: --experts N --active N, with --ffn per expert\n"
			"       %s [--dim N] [--attention N] [--ffn N] [--layers N] [--vocab N]\n"
			"          [--prompt N] [--chunk N] [--tokens N] [--batch N] [--accept PERCENT]\n"
			"          [--speculate] [--shortlist N] [--busy] [--decode] [--prefill] [--layouts] host:port[@MB]...\n",
			prog, prog);
	return 2;
}

static int serve(const char *device, int port, int spin_us) {
#ifdef BENCH_MASTER_ONLY
	(void)port;
	(void)spin_us;
	fprintf(stderr, "master-only build cannot run worker '%s'\n", device);
	return 1;
#else
	worker_serve(device, port, spin_us);
	return 0;
#endif
}

static bool aligned(int value) {
	return value % BLOCK == 0;
}

int main(int argc, char **argv) {
	options o = {.dim		= 1536,
				 .attention = 2048,
				 .ffn		= 6144,
				 .vocab		= 262144,
				 .layers	= 35,
				 .prompt	= 512,
				 .chunks	= {16, 32, 64},
				 .n_chunks	= MAX_CHUNKS,
				 .tokens	= 32,
				 .batch		= 4,
				 .active	= 8};
	int	  port = 0, spin_us = 5000, chunk = 0, n = 0;
	char *args[MAX_NODES];
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--decode") == 0) {
			o.decode = true;
			continue;
		}
		if (strcmp(argv[i], "--prefill") == 0) {
			o.prefill = true;
			continue;
		}
		if (strcmp(argv[i], "--speculate") == 0) {
			o.speculate = true;
			continue;
		}
		if (strcmp(argv[i], "--busy") == 0) {
			o.busy = true;
			continue;
		}
		if (strcmp(argv[i], "--layouts") == 0) {
			o.layouts = true;
			continue;
		}
		const struct {
			const char *name;
			int		   *value;
		} flags[] = {{"--dim", &o.dim},		  {"--attention", &o.attention}, {"--ffn", &o.ffn},
					 {"--layers", &o.layers}, {"--vocab", &o.vocab},		 {"--prompt", &o.prompt},
					 {"--chunk", &chunk},	  {"--tokens", &o.tokens},		 {"--batch", &o.batch},
					 {"--accept", &o.accept}, {"--experts", &o.experts}, {"--active", &o.active},
					 {"--shortlist", &o.shortlist},
					  {"--listen", &port},			 {"--spin", &spin_us}};
		int *option = NULL;
		for (size_t f = 0; f < sizeof(flags) / sizeof(flags[0]); f++)
			if (strcmp(argv[i], flags[f].name) == 0)
				option = flags[f].value;
		if (option) {
			if (++i >= argc || (*option = atoi(argv[i])) <= 0)
				return usage(argv[0]);
			continue;
		}
		if (argv[i][0] == '-' || n == MAX_NODES)
			return usage(argv[0]);
		args[n++] = argv[i];
	}
	if (port)
		return n == 1 ? serve(args[0], port, spin_us) : usage(argv[0]);
	if (!n || o.layers > MAX_LAYERS || o.layers < n || o.accept > 100 || o.active > MAX_ACTIVE || !aligned(o.dim) ||
		!aligned(o.attention) || !aligned(o.ffn) || !aligned(o.vocab))
		return usage(argv[0]);
	for (int i = 0; i < n; i++) {
		char *budget = strchr(args[i], '@');
		if (!budget)
			continue;
		*budget = '\0';
		if ((o.memory[i] = atoi(budget + 1)) <= 0)
			return usage(argv[0]);
	}
	if (!o.shortlist)
		o.shortlist = o.vocab / 8 / BLOCK * BLOCK;
	if (!aligned(o.shortlist) || o.shortlist < BLOCK || o.shortlist > o.vocab)
		return usage(argv[0]);
	if (chunk) {
		o.chunks[0] = chunk;
		o.n_chunks	= 1;
	}
	if (!o.decode && !o.prefill && !o.layouts)
		o.decode = o.prefill = true;
	master_run(&o, args, n);
	return 0;
}
