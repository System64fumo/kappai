#ifndef QUANT_REPACK_H
#define QUANT_REPACK_H

#include "backend/cpu/quants.h"
#include "common.h"
#include "gguf.h"

typedef status_code (*quant_dequant_blocks_fn)(void *ctx, uint32_t type, const void *src,
											   int n_elems, float *dst);

typedef struct {
	uint32_t rep;
	uint32_t base;
	int		 rows;
	int		 block_elems;
	size_t	 block_bytes;
	size_t	 group_bytes;
} quant_repack_info;

static inline const quant_repack_info *quant_repack_info_for(uint32_t type) {
	static const quant_repack_info info[] = {
		{GGML_TYPE_Q8_0_REPACKED, GGML_TYPE_Q8_0, Q8_0_REPACKED_ROWS, 32, 34,
		 Q8_0_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q4_0_REPACKED, GGML_TYPE_Q4_0, Q4_0_REPACKED_ROWS, 32, 18,
		 Q4_0_REPACKED_GROUP_BYTES},
		{GGML_TYPE_IQ4_NL_REPACKED, GGML_TYPE_IQ4_NL, IQ4_NL_REPACKED_ROWS, 32, 18,
		 (size_t)IQ4_NL_REPACKED_ROWS * 18},
		{GGML_TYPE_Q4_1_REPACKED, GGML_TYPE_Q4_1, Q4_1_REPACKED_ROWS, 32, 20,
		 Q4_1_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q5_0_REPACKED, GGML_TYPE_Q5_0, Q5_0_REPACKED_ROWS, 32, 22,
		 Q5_0_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q5_1_REPACKED, GGML_TYPE_Q5_1, Q5_1_REPACKED_ROWS, 32, 24,
		 Q5_1_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q4_K_REPACKED, GGML_TYPE_Q4_K, Q4_K_REPACKED_ROWS, 256, 144,
		 Q4_K_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q5_K_REPACKED, GGML_TYPE_Q5_K, Q5_K_REPACKED_ROWS, 256, 176,
		 Q5_K_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q6_K_REPACKED, GGML_TYPE_Q6_K, Q6_K_REPACKED_ROWS, 256, 210,
		 Q6_K_REPACKED_GROUP_BYTES},
		{GGML_TYPE_IQ4_XS_REPACKED, GGML_TYPE_IQ4_XS, IQ4_XS_REPACKED_ROWS, 256, 136,
		 IQ4_XS_REPACKED_GROUP_BYTES},
	};
	for (size_t i = 0; i < sizeof(info) / sizeof(info[0]); i++)
		if (info[i].rep == type)
			return &info[i];
	return NULL;
}

static inline int quant_repack_supported(uint32_t type) {
	return quant_repack_info_for(type) != NULL;
}

static inline uint32_t quant_repack_base_type(uint32_t type) {
	const quant_repack_info *info = quant_repack_info_for(type);
	return info ? info->base : type;
}

static inline void quant_repack_k4_scales(const uint8_t *se, uint8_t *sc) {
	memset(sc, 0, 12);
	for (int j = 0; j < 8; j++) {
		uint8_t d = se[j * 2 + 0] & 63;
		uint8_t m = se[j * 2 + 1] & 63;
		if (j < 4) {
			sc[j]	  = (uint8_t)((sc[j] & 0xC0) | d);
			sc[j + 4] = (uint8_t)((sc[j + 4] & 0xC0) | m);
		} else {
			sc[j + 4] = (uint8_t)((d & 0xF) | ((m & 0xF) << 4));
			sc[j - 4] = (uint8_t)((sc[j - 4] & 0x3F) | ((d >> 4) << 6));
			sc[j]	  = (uint8_t)((sc[j] & 0x3F) | ((m >> 4) << 6));
		}
	}
}

static inline int quant_repacked_block32(const void *data, uint32_t type, int row, int bi, int k,
										 void *out) {
	const quant_repack_info *info = quant_repack_info_for(type);
	if (!info || info->block_elems != 32 || k <= 0 || k % 32)
		return 0;
	int			   bpr		 = k / 32;
	int			   r		 = row % info->rows;
	size_t		   group_off = (size_t)(row / info->rows) * (size_t)bpr * info->group_bytes;
	const uint8_t *g		 = (const uint8_t *)data + group_off + (size_t)bi * info->group_bytes;
	uint8_t		  *b		 = out;
	switch (type) {
	case GGML_TYPE_Q8_0_REPACKED:
		memcpy(b, g + (size_t)r * 2, 2);
		memcpy(b + 2, g + (size_t)info->rows * 2 + (size_t)r * 32, 32);
		return 1;
	case GGML_TYPE_Q4_0_REPACKED:
	case GGML_TYPE_IQ4_NL_REPACKED:
		memcpy(b, g + (size_t)r * 2, 2);
		memcpy(b + 2, g + (size_t)info->rows * 2 + (size_t)r * 16, 16);
		return 1;
	case GGML_TYPE_Q4_1_REPACKED:
		memcpy(b, g + (size_t)r * 2, 2);
		memcpy(b + 2, g + 16 + (size_t)r * 2, 2);
		memcpy(b + 4, g + Q4_1_REPACKED_OFF_QS + (size_t)r * 16, 16);
		return 1;
	case GGML_TYPE_Q5_0_REPACKED:
		memcpy(b, g + (size_t)r * 2, 2);
		memcpy(b + 2, g + Q5_0_REPACKED_OFF_QH + (size_t)r * 4, 4);
		memcpy(b + 6, g + Q5_0_REPACKED_OFF_QS + (size_t)r * 16, 16);
		return 1;
	case GGML_TYPE_Q5_1_REPACKED:
		memcpy(b, g + (size_t)r * 2, 2);
		memcpy(b + 2, g + Q5_1_REPACKED_OFF_M + (size_t)r * 2, 2);
		memcpy(b + 4, g + Q5_1_REPACKED_OFF_QH + (size_t)r * 4, 4);
		memcpy(b + 8, g + Q5_1_REPACKED_OFF_QS + (size_t)r * 16, 16);
		return 1;
	default:
		return 0;
	}
}

static inline status_code quant_repacked_row_f32(void *ctx, quant_dequant_blocks_fn dequant,
												 uint32_t type, const void *data, int row, int k,
												 float *dst) {
	const quant_repack_info *info = quant_repack_info_for(type);
	if (!info || !dequant || k <= 0 || k % info->block_elems)
		return ERR_UNSUPPORTED;
	int			   bpr		 = k / info->block_elems;
	int			   r		 = row % info->rows;
	size_t		   group_off = (size_t)(row / info->rows) * (size_t)bpr * info->group_bytes;
	const uint8_t *group	 = (const uint8_t *)data + group_off;
	size_t		   row_bytes = (size_t)bpr * info->block_bytes;
	uint8_t		  *rowbuf	 = xmalloc(row_bytes);
	for (int bi = 0; bi < bpr; bi++) {
		const uint8_t *g = group + (size_t)bi * info->group_bytes;
		uint8_t		  *b = rowbuf + (size_t)bi * info->block_bytes;
		switch (type) {
		case GGML_TYPE_Q8_0_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + (size_t)info->rows * 2 + (size_t)r * 32, 32);
			break;
		case GGML_TYPE_Q4_0_REPACKED:
		case GGML_TYPE_IQ4_NL_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + (size_t)info->rows * 2 + (size_t)r * 16, 16);
			break;
		case GGML_TYPE_Q4_1_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + 16 + (size_t)r * 2, 2);
			memcpy(b + 4, g + Q4_1_REPACKED_OFF_QS + (size_t)r * 16, 16);
			break;
		case GGML_TYPE_Q5_0_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + Q5_0_REPACKED_OFF_QH + (size_t)r * 4, 4);
			memcpy(b + 6, g + Q5_0_REPACKED_OFF_QS + (size_t)r * 16, 16);
			break;
		case GGML_TYPE_Q5_1_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + Q5_1_REPACKED_OFF_M + (size_t)r * 2, 2);
			memcpy(b + 4, g + Q5_1_REPACKED_OFF_QH + (size_t)r * 4, 4);
			memcpy(b + 8, g + Q5_1_REPACKED_OFF_QS + (size_t)r * 16, 16);
			break;
		case GGML_TYPE_Q4_K_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + Q4_K_REPACKED_OFF_DMIN + (size_t)r * 2, 2);
			memcpy(b + 4, g + Q4_K_REPACKED_OFF_SCALES + (size_t)r * 12, 12);
			memcpy(b + 16, g + Q4_K_REPACKED_OFF_QS + (size_t)r * 128, 128);
			break;
		case GGML_TYPE_Q5_K_REPACKED:
			memcpy(b, g + (size_t)r * 2, 2);
			memcpy(b + 2, g + Q5_K_REPACKED_OFF_DMIN + (size_t)r * 2, 2);
			quant_repack_k4_scales(g + Q5_K_REPACKED_OFF_SE + (size_t)r * 16, b + 4);
			memcpy(b + 16, g + Q5_K_REPACKED_OFF_QH + (size_t)r * 32, 32);
			memcpy(b + 48, g + Q5_K_REPACKED_OFF_QS + (size_t)r * 128, 128);
			break;
		case GGML_TYPE_Q6_K_REPACKED:
			memcpy(b, g + Q6_K_REPACKED_OFF_QL + (size_t)r * 128, 128);
			memcpy(b + 128, g + Q6_K_REPACKED_OFF_QH + (size_t)r * 64, 64);
			memcpy(b + 192, g + Q6_K_REPACKED_OFF_SCALES + (size_t)r * 16, 16);
			memcpy(b + 208, g + Q6_K_REPACKED_OFF_D + (size_t)r * 2, 2);
			break;
		case GGML_TYPE_IQ4_XS_REPACKED: {
			memcpy(b, g + (size_t)r * 2, 2);
			const int8_t *sc	 = (const int8_t *)(g + IQ4_XS_REPACKED_OFF_SCALES + (size_t)r * 8);
			uint8_t		  low[4] = {0};
			uint16_t	  high	 = 0;
			for (int ib = 0; ib < 8; ib++) {
				uint8_t v  = (uint8_t)(sc[ib] + 32);
				uint8_t sl = v & 0xF;
				uint8_t sh = (v >> 4) & 3;
				low[ib / 2] |= (uint8_t)(sl << (4 * (ib % 2)));
				high |= (uint16_t)(sh << (2 * ib));
			}
			memcpy(b + 2, &high, 2);
			memcpy(b + 4, low, 4);
			memcpy(b + 8, g + IQ4_XS_REPACKED_OFF_QS + (size_t)r * 128, 128);
			break;
		}
		default:
			xfree(rowbuf);
			return ERR_UNSUPPORTED;
		}
	}
	status_code s = dequant(ctx, info->base, rowbuf, k, dst);
	xfree(rowbuf);
	return s;
}

#endif
