#include "dcomp.h"

#include <string.h>

static const uint8_t dcomp_patterns[8] = {0, 1, 7, 3, 6, 10, 18, 2};
static const uint8_t dcomp_lengths[8]  = {2, 2, 3, 3, 3, 4, 5, 5};

static size_t align64(size_t x) {
	return (x + 63) & ~(size_t)63;
}

static unsigned magnitude(unsigned residual) {
	return residual < 128 ? residual : 255 - residual;
}

static unsigned bit_width(unsigned mag) {
	return mag ? 32u - (unsigned)__builtin_clz(mag) : 0;
}

static void visit_lane(int k, int n, int lane, void (*fn)(void *ctx, size_t index), void *ctx) {
	int parity = lane / 8;
	int quad   = lane % 8;
	for (int nb = 0; nb < n / 32; nb++)
		for (int kb = 0; kb < k / 32; kb++)
			for (int half = 0; half < 2; half++)
				for (int group = 0; group < 8; group++) {
					size_t base = (size_t)(nb * (k / 32) + kb) * 1024 + (size_t)half * 512 +
								  (size_t)(group * 2 + parity) * 32 + (size_t)quad * 4;
					for (int j = 0; j < 4; j++)
						fn(ctx, base + (size_t)j);
				}
}

typedef struct {
	const uint8_t *src;
	uint64_t	   hist[256];
} hist_ctx;

static void hist_one(void *ctx, size_t index) {
	hist_ctx *h = ctx;
	h->hist[h->src[index]]++;
}

typedef struct {
	const uint8_t *src;
	uint8_t		  *dst;
	size_t		   pos;
	uint32_t	   symbol[256];
	uint8_t		   bits[256];
} emit_ctx;

static void put_bits(uint8_t *dst, size_t *pos, unsigned value, unsigned bits) {
	while (bits) {
		unsigned take = bits < 8u - (unsigned)(*pos & 7) ? bits : 8u - (unsigned)(*pos & 7);
		dst[*pos >> 3] |= (uint8_t)((value & ((1u << take) - 1)) << (*pos & 7));
		*pos += take;
		value >>= take;
		bits -= take;
	}
}

static void emit_one(void *ctx, size_t index) {
	emit_ctx *e = ctx;
	uint8_t	  b = e->src[index];
	put_bits(e->dst, &e->pos, e->symbol[b], e->bits[b]);
}

typedef struct {
	unsigned book[8];
	unsigned inverse[8];
} codebook;

static void codebook_build(codebook *cb, const uint64_t hist[256], uint8_t modal) {
	uint64_t whist[8] = {0};
	for (unsigned b = 0; b < 256; b++) {
		unsigned r = (uint8_t)(b - modal);
		whist[bit_width(magnitude(r))] += hist[b];
	}
	for (unsigned i = 0; i < 8; i++)
		cb->book[i] = i;
	for (unsigned i = 0; i < 8; i++)
		for (unsigned j = i + 1; j < 8; j++)
			if (whist[cb->book[j]] > whist[cb->book[i]] ||
				(whist[cb->book[j]] == whist[cb->book[i]] && cb->book[j] < cb->book[i])) {
				unsigned t	= cb->book[i];
				cb->book[i] = cb->book[j];
				cb->book[j] = t;
			}
	for (unsigned i = 0; i < 8; i++)
		cb->inverse[cb->book[i]] = i;
}

static size_t codebook_bits(const uint64_t hist[256], uint8_t modal, const codebook *cb) {
	size_t bits = 128;
	for (unsigned b = 0; b < 256; b++) {
		unsigned r	 = (uint8_t)(b - modal);
		unsigned w	 = bit_width(magnitude(r));
		unsigned idx = cb->inverse[w];
		bits += hist[b] * (size_t)(dcomp_lengths[idx] + 1 + (w > 1 ? w - 1 : 0));
	}
	return bits;
}

static void emit_header(emit_ctx *e, uint8_t modal, const codebook *cb) {
	for (unsigned i = 0; i < 8; i++)
		e->dst[4 + i / 2] |= (uint8_t)(cb->book[i] << ((i & 1) * 4));
	e->dst[1] = modal;
	for (unsigned b = 0; b < 256; b++) {
		unsigned r		= (uint8_t)(b - modal);
		unsigned mag	= magnitude(r);
		unsigned w		= bit_width(mag);
		unsigned idx	= cb->inverse[w];
		unsigned prefix = dcomp_lengths[idx];
		unsigned symbol = dcomp_patterns[idx] | ((r >= 128) << prefix);
		if (w > 1)
			symbol |= (mag & ((1u << (w - 1)) - 1)) << (prefix + 1);
		e->symbol[b] = symbol;
		e->bits[b]	 = (uint8_t)(prefix + 1 + (w > 1 ? w - 1 : 0));
	}
}

size_t rkt_dcomp_bound(int k, int n) {
	if (k <= 0 || n <= 0)
		return 0;
	return (size_t)k * (size_t)n * 2 + 4096;
}

int rkt_dcomp_promising(const uint8_t *native, size_t bytes) {
	if (!native || bytes < 4096)
		return 0;
	size_t	 samples   = 2048;
	size_t	 step	   = bytes / samples;
	uint32_t hist[256] = {0};
	for (size_t i = 0; i < samples; i++)
		hist[native[(i * step) % bytes]]++;
	int		 nonzero = 0;
	uint64_t sumsq	 = 0;
	for (int i = 0; i < 256; i++) {
		if (!hist[i])
			continue;
		nonzero++;
		sumsq += (uint64_t)hist[i] * hist[i];
	}
	return nonzero <= 4 || sumsq * 4 > (uint64_t)samples * samples * 3;
}

int rkt_dcomp_encode(const uint8_t *native, int k, int n, uint8_t *dst, size_t dst_cap,
					 uint32_t amounts[16], size_t *out_bytes) {
	if (!native || !dst || !amounts || !out_bytes || k <= 0 || n <= 0 || k % 32 || n % 32)
		return 0;
	size_t total = 0;
	for (int lane = 0; lane < 16; lane++) {
		hist_ctx h = {.src = native};
		visit_lane(k, n, lane, hist_one, &h);
		unsigned modal = 0;
		for (unsigned b = 1; b < 256; b++)
			if (h.hist[b] > h.hist[modal])
				modal = b;
		codebook cb;
		codebook_build(&cb, h.hist, (uint8_t)modal);
		size_t bits	  = codebook_bits(h.hist, (uint8_t)modal, &cb);
		size_t blocks = (bits + 127) / 128;
		if (blocks < 8)
			blocks = 8;
		size_t lane_bytes = align64(blocks * 16);
		if (lane_bytes > dst_cap - total)
			return 0;
		uint8_t *lane_dst = dst + total;
		memset(lane_dst, 0, lane_bytes);
		amounts[lane] = (uint32_t)(blocks - 1);
		emit_ctx e	  = {.src = native, .dst = lane_dst, .pos = 128};
		emit_header(&e, (uint8_t)modal, &cb);
		visit_lane(k, n, lane, emit_one, &e);
		total += lane_bytes;
	}
	*out_bytes = total;
	return 1;
}
