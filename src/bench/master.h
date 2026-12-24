#ifndef BENCH_MASTER_H
#define BENCH_MASTER_H

#include "protocol.h"

#include <stdbool.h>

#define MAX_CHUNKS 3

typedef struct {
	int	 dim, attention, ffn, vocab, layers, experts, active, shortlist;
	int	 prompt, chunks[MAX_CHUNKS], n_chunks, tokens, batch, accept;
	int	 memory[MAX_NODES];
	bool decode, prefill, layouts, busy, speculate;
} options;

void master_run(const options *o, char *const *addresses, int n);

#endif
