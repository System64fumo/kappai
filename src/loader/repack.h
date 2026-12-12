#ifndef REPACK_H
#define REPACK_H

#include "backend/backend.h"

typedef status_code (*repack_dequant_blocks_fn)(void *ctx, uint32_t type, const void *src,
												int n_elems, float *dst);

int repack_supported(uint32_t type);
#if defined(__x86_64__)
int repack_rows_per_group(uint32_t type);
#endif
uint32_t	repack_base_type(uint32_t type);
int			repack_block32(const void *data, uint32_t type, int row, int bi, int k, void *out);
status_code repack_row_f32(void *ctx, repack_dequant_blocks_fn dequant, uint32_t type,
						   const void *data, int row, int k, float *dst);

status_code repack_plan(backend *self, uint32_t type, uint64_t d0, uint64_t d1,
						uint32_t *re_type_out);
status_code repack_weight(backend *self, uint32_t type, const void *src, void *dst, int n_rows,
						  int k);

#endif
