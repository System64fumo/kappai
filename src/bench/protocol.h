#ifndef BENCH_PROTOCOL_H
#define BENCH_PROTOCOL_H

#include <stdint.h>

#define MAX_NODES 16
#define MAX_LAYERS 64
#define ADDRESS_MAX 136
#define MAX_ACTIVE 32
#define SETUP_MAGIC 0x4b434c53

typedef enum { OP_SYNC, OP_CALIBRATE, OP_RING, OP_RELAY, OP_SHARDED, OP_HUB, OP_SHORTLIST } operation;

typedef struct {
	int32_t magic, self, n, busy;
	char	addresses[MAX_NODES][ADDRESS_MAX];
} setup;

typedef struct {
	int32_t op, k, order[MAX_NODES], layers[MAX_NODES];
	int32_t stage[MAX_NODES];
	float	from[MAX_NODES], to[MAX_NODES];
	float	head_from[MAX_NODES], head_to[MAX_NODES];
	int32_t depth, rows, slots, window, accept, decode;
	int32_t dim, attention, ffn, vocab, experts, active, shortlist;
} command;

typedef struct {
	float seconds, busy, layer_us, head_us, sync_us;
} report;

#endif
