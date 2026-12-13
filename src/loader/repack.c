#include "loader/repack.h"
#include "backend/cpu/quants.h"
#include "threadpool.h"

#include <math.h>

typedef struct {
	uint32_t rep;
	uint32_t base;
	int		 rows;
	int		 block_elems;
	size_t	 block_bytes;
	size_t	 group_bytes;
} repack_info;

static const repack_info *repack_info_for(uint32_t type) {
	static const repack_info info[] = {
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
		{GGML_TYPE_IQ2_XXS_REPACKED, GGML_TYPE_IQ2_XXS, IQ2_XXS_REPACKED_ROWS, 256,
		 sizeof(iq2_xxs_block), IQ2_XXS_REPACKED_GROUP_BYTES},
		{GGML_TYPE_IQ2_S_REPACKED, GGML_TYPE_IQ2_S, IQ2_S_REPACKED_ROWS, 256, sizeof(iq2_s_block),
		 IQ2_S_REPACKED_GROUP_BYTES},
		{GGML_TYPE_IQ3_XXS_REPACKED, GGML_TYPE_IQ3_XXS, IQ3_XXS_REPACKED_ROWS, 256,
		 sizeof(iq3_xxs_block), IQ3_XXS_REPACKED_GROUP_BYTES},
		{GGML_TYPE_IQ3_S_REPACKED, GGML_TYPE_IQ3_S, IQ3_S_REPACKED_ROWS, 256, sizeof(iq3_s_block),
		 IQ3_S_REPACKED_GROUP_BYTES},
		{GGML_TYPE_Q3_K_REPACKED, GGML_TYPE_Q3_K, Q3_K_REPACKED_ROWS, 256, Q3_K_REPACKED_ROW_BYTES,
		 Q3_K_REPACKED_GROUP_BYTES},
	};
	for (size_t i = 0; i < ARRAY_LEN(info); i++)
		if (info[i].rep == type)
			return &info[i];
	return NULL;
}

int repack_supported(uint32_t type) {
	return repack_info_for(type) != NULL;
}

int repack_rows_per_group(uint32_t type) {
	const repack_info *info = repack_info_for(type);
	return info ? info->rows : 0;
}

uint32_t repack_base_type(uint32_t type) {
	if (type == GGML_TYPE_F32_REPACKED)
		return GGML_TYPE_F32;
	if (type == GGML_TYPE_F16_REPACKED)
		return GGML_TYPE_F16;
	if (type == GGML_TYPE_BF16_REPACKED)
		return GGML_TYPE_BF16;
	const repack_info *info = repack_info_for(type);
	return info ? info->base : type;
}

static void repack_k4_scales(const uint8_t *se, uint8_t *sc) {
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

int repack_block32(const void *data, uint32_t type, int row, int bi, int k, void *out) {
	const repack_info *info = repack_info_for(type);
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

static float repack_f16_to_f32(uint16_t h) {
	int	  sign = h & 0x8000;
	int	  exp  = (h >> 10) & 0x1F;
	int	  mant = h & 0x3FF;
	float v;
	if (exp == 0)
		v = ldexpf((float)mant, -24);
	else if (exp == 31)
		v = mant ? NAN : INFINITY;
	else
		v = ldexpf(1.0f + (float)mant / 1024.0f, exp - 15);
	return sign ? -v : v;
}

#define REPACK_IQ3S_OFF_D 0
#define REPACK_IQ3S_OFF_SCALES (IQ3_S_REPACKED_ROWS * sizeof(uint16_t))
#define REPACK_IQ3S_OFF_IDX (REPACK_IQ3S_OFF_SCALES + IQ3_S_REPACKED_ROWS * 4)

static status_code repack_iq_row_f32(uint32_t type, const uint8_t *group, int r, int bpr,
									 size_t group_bytes, float *dst) {
	for (int bi = 0; bi < bpr; bi++) {
		const uint8_t *g = group + (size_t)bi * group_bytes;
		float		  *y = dst + ((size_t)bi * 256);
		uint16_t	   d16;
		memcpy(&d16, g + (size_t)r * sizeof(d16), sizeof(d16));
		float d = repack_f16_to_f32(d16);
		switch (type) {
		case GGML_TYPE_IQ2_XXS_REPACKED: {
			const int8_t  *scales = (const int8_t *)(g + IQ2_XXS_REPACKED_OFF_SCALES) + r * 8;
			const uint8_t *qs	  = g + IQ2_XXS_REPACKED_OFF_QS + (size_t)r * 128;
			for (int ib = 0; ib < 8; ib++) {
				float scale = d * (float)scales[ib] * 0.125f;
				for (int j = 0; j < 16; j++) {
					uint8_t b			= qs[ib * 16 + j];
					y[ib * 32 + j]		= scale * (float)iq2_repacked_decode[b & 0xF];
					y[ib * 32 + 16 + j] = scale * (float)iq2_repacked_decode[b >> 4];
				}
			}
			break;
		}
		case GGML_TYPE_IQ2_S_REPACKED: {
			const int8_t  *scales = (const int8_t *)(g + IQ2_S_REPACKED_OFF_SCALES) + r * 16;
			const uint8_t *qs	  = g + IQ2_S_REPACKED_OFF_QS + (size_t)r * 128;
			for (int ib = 0; ib < 8; ib++) {
				float slo = d * (float)scales[2 * ib + 0] * 0.125f;
				float shi = d * (float)scales[2 * ib + 1] * 0.125f;
				for (int j = 0; j < 16; j++) {
					uint8_t b			= qs[ib * 16 + j];
					y[ib * 32 + j]		= slo * (float)iq2_repacked_decode[b & 0xF];
					y[ib * 32 + 16 + j] = shi * (float)iq2_repacked_decode[b >> 4];
				}
			}
			break;
		}
		case GGML_TYPE_IQ3_XXS_REPACKED: {
			const int8_t  *scales = (const int8_t *)(g + IQ3_XXS_REPACKED_OFF_SCALES) + r * 8;
			const uint8_t *qs	  = g + IQ3_XXS_REPACKED_OFF_QS + (size_t)r * 128;
			for (int ib = 0; ib < 8; ib++) {
				float scale = d * (float)scales[ib] * 0.25f;
				for (int j = 0; j < 16; j++) {
					uint8_t b			= qs[ib * 16 + j];
					y[ib * 32 + j]		= scale * (float)iq3_xxs_repacked_decode[b & 0xF];
					y[ib * 32 + 16 + j] = scale * (float)iq3_xxs_repacked_decode[b >> 4];
				}
			}
			break;
		}
		case GGML_TYPE_IQ3_S_REPACKED: {
			const uint8_t *scales = g + REPACK_IQ3S_OFF_SCALES + (size_t)r * 4;
			const uint8_t *idx	  = g + REPACK_IQ3S_OFF_IDX + (size_t)r * 128;
			for (int ib = 0; ib < 8; ib++) {
				uint8_t		   sbyte = scales[ib / 2];
				int			   sn	 = (ib & 1) != 0 ? (sbyte >> 4) : (sbyte & 0xF);
				float		   scale = d * (float)(1 + 2 * sn);
				const uint8_t *q	 = idx + ib * 16;
				for (int l = 0; l < 4; l++) {
					int byte_off = (l & 1) * 8;
					int shift	 = (l >> 1) * 4;
					for (int gq = 0; gq < 2; gq++) {
						for (int j = 0; j < 4; j++) {
							uint8_t code = (q[byte_off + gq * 4 + j] >> shift) & 0xF;
							int		mag	 = 1 + 2 * (code & 7);
							y[ib * 32 + l * 8 + gq * 4 + j] =
								scale * (float)((code & 8) != 0 ? -mag : mag);
						}
					}
				}
			}
			break;
		}
		default:
			return ERR_UNSUPPORTED;
		}
	}
	return OK;
}

status_code repack_row_f32(void *ctx, repack_dequant_blocks_fn dequant, uint32_t type,
						   const void *data, int row, int k, float *dst) {
	const repack_info *info = repack_info_for(type);
	if (!info || !dequant || k <= 0 || k % info->block_elems)
		return ERR_UNSUPPORTED;
	int			   bpr		 = k / info->block_elems;
	int			   r		 = row % info->rows;
	size_t		   group_off = (size_t)(row / info->rows) * (size_t)bpr * info->group_bytes;
	const uint8_t *group	 = (const uint8_t *)data + group_off;
	if (type == GGML_TYPE_IQ2_XXS_REPACKED || type == GGML_TYPE_IQ2_S_REPACKED ||
		type == GGML_TYPE_IQ3_XXS_REPACKED || type == GGML_TYPE_IQ3_S_REPACKED)
		return repack_iq_row_f32(type, group, r, bpr, info->group_bytes, dst);
	size_t						  row_bytes = (size_t)bpr * info->block_bytes;
	static _Thread_local uint8_t *rowbuf;
	static _Thread_local size_t	  rowbuf_cap;
	if (!rowbuf || rowbuf_cap < row_bytes) {
		rowbuf	   = xrealloc(rowbuf, row_bytes);
		rowbuf_cap = row_bytes;
		tlocal_register((void **)&rowbuf);
	}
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
			repack_k4_scales(g + Q5_K_REPACKED_OFF_SE + (size_t)r * 16, b + 4);
			memcpy(b + 16, g + Q5_K_REPACKED_OFF_QH + (size_t)r * 32, 32);
			memcpy(b + 48, g + Q5_K_REPACKED_OFF_QS + (size_t)r * 128, 128);
			break;
		case GGML_TYPE_Q6_K_REPACKED:
			memcpy(b, g + Q6_K_REPACKED_OFF_QL + (size_t)r * 128, 128);
			memcpy(b + 128, g + Q6_K_REPACKED_OFF_QH + (size_t)r * 64, 64);
			memcpy(b + 192, g + Q6_K_REPACKED_OFF_SCALES + (size_t)r * 16, 16);
			memcpy(b + 208, g + Q6_K_REPACKED_OFF_D + (size_t)r * 2, 2);
			break;
		case GGML_TYPE_Q3_K_REPACKED:
			memcpy(b, g + Q3_K_REPACKED_OFF_HM + (size_t)r * 32, 32);
			memcpy(b + 32, g + Q3_K_REPACKED_OFF_QS + (size_t)r * 64, 64);
			memcpy(b + 96, g + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12, 12);
			memcpy(b + 108, g + Q3_K_REPACKED_OFF_D + (size_t)r * 2, 2);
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
			return ERR_UNSUPPORTED;
		}
	}
	return dequant(ctx, info->base, rowbuf, k, dst);
}

static inline uint8_t iq3s_encode_val(uint8_t magnitude, int sign) {

	uint8_t idx = (magnitude - 1) / 2;
	if (sign)
		idx |= 8;
	return idx;
}

static uint16_t iq3s_enc4[512][16];

static void __attribute__((constructor)) iq3s_enc4_init(void) {
	for (int g = 0; g < 512; g++) {
		const uint8_t *mag = (const uint8_t *)&ggml_iq3s_grid[g];
		for (int sig = 0; sig < 16; sig++) {
			uint16_t v = 0;
			for (int j = 0; j < 4; j++) {
				uint8_t c = iq3s_encode_val(mag[j], (sig >> j) & 1);
				v |= (uint16_t)c << (4 * j);
			}
			iq3s_enc4[g][sig] = v;
		}
	}
}

static inline void iq3s_encode_half(const uint8_t *qs, uint8_t qh, const uint8_t *signs,
									uint8_t *idx_out) {
	const uint16_t *restrict e = &iq3s_enc4[0][0];

	const uint16_t g1c0 = e[(qs[0] | (((qh >> 0) & 1) << 8)) * 16 + (signs[0] & 0xF)];
	const uint16_t g2c0 = e[(qs[1] | (((qh >> 1) & 1) << 8)) * 16 + (signs[0] >> 4)];
	const uint16_t g1c1 = e[(qs[2] | (((qh >> 2) & 1) << 8)) * 16 + (signs[1] & 0xF)];
	const uint16_t g2c1 = e[(qs[3] | (((qh >> 3) & 1) << 8)) * 16 + (signs[1] >> 4)];
	const uint16_t g1c2 = e[(qs[4] | (((qh >> 4) & 1) << 8)) * 16 + (signs[2] & 0xF)];
	const uint16_t g2c2 = e[(qs[5] | (((qh >> 5) & 1) << 8)) * 16 + (signs[2] >> 4)];
	const uint16_t g1c3 = e[(qs[6] | (((qh >> 6) & 1) << 8)) * 16 + (signs[3] & 0xF)];
	const uint16_t g2c3 = e[(qs[7] | (((qh >> 7) & 1) << 8)) * 16 + (signs[3] >> 4)];

	idx_out[0]	= (g1c0 & 0xF) | ((g1c2 & 0xF) << 4);
	idx_out[1]	= ((g1c0 >> 4) & 0xF) | (((g1c2 >> 4) & 0xF) << 4);
	idx_out[2]	= ((g1c0 >> 8) & 0xF) | (((g1c2 >> 8) & 0xF) << 4);
	idx_out[3]	= ((g1c0 >> 12) & 0xF) | (((g1c2 >> 12) & 0xF) << 4);
	idx_out[4]	= (g2c0 & 0xF) | ((g2c2 & 0xF) << 4);
	idx_out[5]	= ((g2c0 >> 4) & 0xF) | (((g2c2 >> 4) & 0xF) << 4);
	idx_out[6]	= ((g2c0 >> 8) & 0xF) | (((g2c2 >> 8) & 0xF) << 4);
	idx_out[7]	= ((g2c0 >> 12) & 0xF) | (((g2c2 >> 12) & 0xF) << 4);
	idx_out[8]	= (g1c1 & 0xF) | ((g1c3 & 0xF) << 4);
	idx_out[9]	= ((g1c1 >> 4) & 0xF) | (((g1c3 >> 4) & 0xF) << 4);
	idx_out[10] = ((g1c1 >> 8) & 0xF) | (((g1c3 >> 8) & 0xF) << 4);
	idx_out[11] = ((g1c1 >> 12) & 0xF) | (((g1c3 >> 12) & 0xF) << 4);
	idx_out[12] = (g2c1 & 0xF) | ((g2c3 & 0xF) << 4);
	idx_out[13] = ((g2c1 >> 4) & 0xF) | (((g2c3 >> 4) & 0xF) << 4);
	idx_out[14] = ((g2c1 >> 8) & 0xF) | (((g2c3 >> 8) & 0xF) << 4);
	idx_out[15] = ((g2c1 >> 12) & 0xF) | (((g2c3 >> 12) & 0xF) << 4);
}

static inline void iq3s_encode_block(const iq3_s_block *b, uint16_t *d_out, uint8_t *scales_out,
									 uint8_t *idx_out) {
	*d_out = b->d;
	memcpy(scales_out, b->scales, 4);

	uint8_t		  *idx_ptr = idx_out;
	const uint8_t *qs	   = b->qs;
	const uint8_t *qh	   = b->qh;
	const uint8_t *signs   = b->signs;

	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		iq3s_encode_half(qs, qh[0], signs, idx_ptr);
		idx_ptr += 16;
		iq3s_encode_half(qs + 8, qh[1], signs + 4, idx_ptr);
		idx_ptr += 16;

		qh += 2;
		qs += 16;
		signs += 8;
	}
}

void repack_iq3_s_to_iq3_s_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k) {
	const int	 blocks_per_row = k / 256;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(iq3_s_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % IQ3_S_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ3_S_REPACKED_ROWS) {
		const iq3_s_block *srow[IQ3_S_REPACKED_ROWS];
		for (int r = 0; r < IQ3_S_REPACKED_ROWS; r++)
			srow[r] = (const iq3_s_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * IQ3_S_REPACKED_BLOCK_BYTES;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;

			uint16_t *dst_d		 = (uint16_t *)dblk;
			uint8_t	 *dst_scales = dblk + IQ3_S_REPACKED_ROWS * sizeof(uint16_t);
			uint8_t	 *dst_idx	 = dst_scales + IQ3_S_REPACKED_ROWS * 4;

			iq3s_encode_block(&srow[0][bi], dst_d + 0, dst_scales + 0, dst_idx + 0);
			iq3s_encode_block(&srow[1][bi], dst_d + 1, dst_scales + 4, dst_idx + 128);
			iq3s_encode_block(&srow[2][bi], dst_d + 2, dst_scales + 8, dst_idx + 256);
			iq3s_encode_block(&srow[3][bi], dst_d + 3, dst_scales + 12, dst_idx + 384);
			iq3s_encode_block(&srow[4][bi], dst_d + 4, dst_scales + 16, dst_idx + 512);
			iq3s_encode_block(&srow[5][bi], dst_d + 5, dst_scales + 20, dst_idx + 640);
			iq3s_encode_block(&srow[6][bi], dst_d + 6, dst_scales + 24, dst_idx + 768);
			iq3s_encode_block(&srow[7][bi], dst_d + 7, dst_scales + 28, dst_idx + 896);
		}
	}
}

void repack_iq4_nl_to_iq4_nl_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										   int k) {
	const int	 blocks_per_row = k / 32;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(iq4_nl_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % IQ4_NL_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ4_NL_REPACKED_ROWS) {
		const iq4_nl_block *srow[IQ4_NL_REPACKED_ROWS];
		for (int r = 0; r < IQ4_NL_REPACKED_ROWS; r++)
			srow[r] = (const iq4_nl_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * sizeof(iq4_nl_block);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * IQ4_NL_REPACKED_ROWS * sizeof(iq4_nl_block);

			uint16_t *dst_d = (uint16_t *)dblk;
			for (int r = 0; r < IQ4_NL_REPACKED_ROWS; r++)
				dst_d[r] = srow[r][bi].d;

			uint8_t *dst_qs = dblk + IQ4_NL_REPACKED_ROWS * sizeof(uint16_t);
			for (int r = 0; r < IQ4_NL_REPACKED_ROWS; r++)
				memcpy(dst_qs + (size_t)r * 16, srow[r][bi].qs, 16);
		}
	}
}

void repack_q8_0_to_q8_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 32;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q8_0_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q8_0_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q8_0_REPACKED_ROWS) {
		const q8_0_block *srow[Q8_0_REPACKED_ROWS];
		for (int r = 0; r < Q8_0_REPACKED_ROWS; r++)
			srow[r] = (const q8_0_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * sizeof(q8_0_block);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q8_0_REPACKED_ROWS * sizeof(q8_0_block);

			uint16_t *dst_d = (uint16_t *)dblk;
			for (int r = 0; r < Q8_0_REPACKED_ROWS; r++)
				dst_d[r] = srow[r][bi].d;

			int8_t *dst_qs = (int8_t *)(dblk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));
			for (int r = 0; r < Q8_0_REPACKED_ROWS; r++)
				memcpy(dst_qs + (size_t)r * 32, srow[r][bi].qs, 32);
		}
	}
}

void repack_q4_0_to_q4_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 32;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q4_0_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q4_0_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q4_0_REPACKED_ROWS) {
		const q4_0_block *srow[Q4_0_REPACKED_ROWS];
		for (int r = 0; r < Q4_0_REPACKED_ROWS; r++)
			srow[r] = (const q4_0_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * sizeof(q4_0_block);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q4_0_REPACKED_ROWS * sizeof(q4_0_block);

			uint16_t *dst_d = (uint16_t *)dblk;
			for (int r = 0; r < Q4_0_REPACKED_ROWS; r++)
				dst_d[r] = srow[r][bi].d;

			uint8_t *dst_qs = dblk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
			for (int r = 0; r < Q4_0_REPACKED_ROWS; r++)
				memcpy(dst_qs + (size_t)r * 16, srow[r][bi].qs, 16);
		}
	}
}

static void q4_k_expand_scales(const uint8_t *restrict sc, uint8_t *restrict se) {
	for (int is = 0; is < 8; is++) {
		uint8_t s, m;
		get_scale_min_k4(is, sc, &s, &m);
		se[is * 2 + 0] = s;
		se[is * 2 + 1] = m;
	}
}

void repack_q4_k_to_q4_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 256;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q4_k_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q4_K_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q4_K_REPACKED_ROWS) {
		const q4_k_block *srow[Q4_K_REPACKED_ROWS];
		for (int r = 0; r < Q4_K_REPACKED_ROWS; r++)
			srow[r] = (const q4_k_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * Q4_K_REPACKED_ROW_BYTES;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q4_K_REPACKED_GROUP_BYTES;

			uint16_t *dst_d	 = (uint16_t *)(dblk + Q4_K_REPACKED_OFF_D);
			uint16_t *dst_m	 = (uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN);
			uint8_t	 *dst_se = dblk + Q4_K_REPACKED_OFF_SE;
			uint8_t	 *dst_q	 = dblk + Q4_K_REPACKED_OFF_QS;
			for (int r = 0; r < Q4_K_REPACKED_ROWS; r++) {
				dst_d[r] = srow[r][bi].d;
				dst_m[r] = srow[r][bi].dmin;
				memcpy(dst_se + (size_t)r * 12, srow[r][bi].scales, 12);
				memcpy(dst_q + (size_t)r * 128, srow[r][bi].qs, 128);
			}
		}
	}
}

void repack_q5_k_to_q5_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 256;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q5_k_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q5_K_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q5_K_REPACKED_ROWS) {
		const q5_k_block *srow[Q5_K_REPACKED_ROWS];
		for (int r = 0; r < Q5_K_REPACKED_ROWS; r++)
			srow[r] = (const q5_k_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * Q5_K_REPACKED_ROW_BYTES;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q5_K_REPACKED_GROUP_BYTES;

			uint16_t *dst_d	 = (uint16_t *)(dblk + Q5_K_REPACKED_OFF_D);
			uint16_t *dst_m	 = (uint16_t *)(dblk + Q5_K_REPACKED_OFF_DMIN);
			uint8_t	 *dst_se = dblk + Q5_K_REPACKED_OFF_SE;
			uint8_t	 *dst_qh = dblk + Q5_K_REPACKED_OFF_QH;
			uint8_t	 *dst_qs = dblk + Q5_K_REPACKED_OFF_QS;
			for (int r = 0; r < Q5_K_REPACKED_ROWS; r++) {
				dst_d[r] = srow[r][bi].d;
				dst_m[r] = srow[r][bi].dmin;
				q4_k_expand_scales(srow[r][bi].scales, dst_se + (size_t)r * 16);
				memcpy(dst_qh + (size_t)r * 32, srow[r][bi].qh, 32);
				memcpy(dst_qs + (size_t)r * 128, srow[r][bi].qs, 128);
			}
		}
	}
}

void repack_q6_k_to_q6_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 256;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q6_k_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q6_K_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q6_K_REPACKED_ROWS) {
		const q6_k_block *srow[Q6_K_REPACKED_ROWS];
		for (int r = 0; r < Q6_K_REPACKED_ROWS; r++)
			srow[r] = (const q6_k_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * sizeof(q6_k_block);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q6_K_REPACKED_GROUP_BYTES;

			uint8_t	 *dst_ql = dblk + Q6_K_REPACKED_OFF_QL;
			uint8_t	 *dst_qh = dblk + Q6_K_REPACKED_OFF_QH;
			int8_t	 *dst_sc = (int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES);
			uint16_t *dst_d	 = (uint16_t *)(dblk + Q6_K_REPACKED_OFF_D);
			for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
				memcpy(dst_ql + (size_t)r * 128, srow[r][bi].ql, 128);
				memcpy(dst_qh + (size_t)r * 64, srow[r][bi].qh, 64);
				memcpy(dst_sc + (size_t)r * 16, srow[r][bi].scales, 16);
				dst_d[r] = srow[r][bi].d;
			}
		}
	}
}

void repack_q3_k_to_q3_k_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	const int	 blocks_per_row = k / 256;
	const size_t src_stride		= (size_t)blocks_per_row * sizeof(q3_k_block);

	const uint8_t *sp = src;
	uint8_t		  *dp = dst;

	int group_begin = row_begin - (row_begin % Q3_K_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += Q3_K_REPACKED_ROWS) {
		const q3_k_block *srow[Q3_K_REPACKED_ROWS];
		for (int r = 0; r < Q3_K_REPACKED_ROWS; r++)
			srow[r] = (const q3_k_block *)(sp + (size_t)(g + r) * src_stride);

		uint8_t *dgroup = dp + (size_t)g * blocks_per_row * Q3_K_REPACKED_ROW_BYTES;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			uint8_t *dblk = dgroup + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;

			uint8_t	 *dst_hm	 = dblk + Q3_K_REPACKED_OFF_HM;
			uint8_t	 *dst_qs	 = dblk + Q3_K_REPACKED_OFF_QS;
			uint8_t	 *dst_scales = dblk + Q3_K_REPACKED_OFF_SCALES;
			uint16_t *dst_d		 = (uint16_t *)(dblk + Q3_K_REPACKED_OFF_D);
			for (int r = 0; r < Q3_K_REPACKED_ROWS; r++) {
				memcpy(dst_hm + (size_t)r * 32, srow[r][bi].hmask, 32);
				memcpy(dst_qs + (size_t)r * 64, srow[r][bi].qs, 64);
				memcpy(dst_scales + (size_t)r * 12, srow[r][bi].scales, 12);
				dst_d[r] = srow[r][bi].d;
			}
		}
	}
}

void repack_q4_1_to_q4_1_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	int			   bpr	   = k / 32;
	size_t		   src_row = (size_t)bpr * sizeof(q4_1_block);
	size_t		   group   = Q4_1_REPACKED_GROUP_BYTES;
	const uint8_t *s	   = src;
	uint8_t		  *d	   = dst;
	int			   g0	   = row_begin - (row_begin % Q4_1_REPACKED_ROWS);
	for (int g = g0; g < row_end; g += Q4_1_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / Q4_1_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *dblk = dgroup + (size_t)bi * group;
			uint16_t *dd   = (uint16_t *)(dblk + Q4_1_REPACKED_OFF_D);
			uint16_t *dm   = (uint16_t *)(dblk + Q4_1_REPACKED_OFF_M);
			uint8_t	 *dq   = dblk + Q4_1_REPACKED_OFF_QS;
			for (int r = 0; r < Q4_1_REPACKED_ROWS; r++) {
				const q4_1_block *b = (const q4_1_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				= b->d;
				dm[r]				= b->m;
				memcpy(dq + (size_t)r * 16, b->qs, 16);
			}
		}
	}
}

void repack_q5_0_to_q5_0_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	int			   bpr	   = k / 32;
	size_t		   src_row = (size_t)bpr * sizeof(q5_0_block);
	size_t		   group   = Q5_0_REPACKED_GROUP_BYTES;
	const uint8_t *s	   = src;
	uint8_t		  *d	   = dst;
	int			   g0	   = row_begin - (row_begin % Q5_0_REPACKED_ROWS);
	for (int g = g0; g < row_end; g += Q5_0_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / Q5_0_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *dblk = dgroup + (size_t)bi * group;
			uint16_t *dd   = (uint16_t *)(dblk + Q5_0_REPACKED_OFF_D);
			uint8_t	 *dqh  = dblk + Q5_0_REPACKED_OFF_QH;
			uint8_t	 *dq   = dblk + Q5_0_REPACKED_OFF_QS;
			for (int r = 0; r < Q5_0_REPACKED_ROWS; r++) {
				const q5_0_block *b = (const q5_0_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				= b->d;
				memcpy(dqh + (size_t)r * 4, b->qh, 4);
				memcpy(dq + (size_t)r * 16, b->qs, 16);
			}
		}
	}
}

void repack_q5_1_to_q5_1_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
									   int k) {
	int			   bpr	   = k / 32;
	size_t		   src_row = (size_t)bpr * sizeof(q5_1_block);
	size_t		   group   = Q5_1_REPACKED_GROUP_BYTES;
	const uint8_t *s	   = src;
	uint8_t		  *d	   = dst;
	int			   g0	   = row_begin - (row_begin % Q5_1_REPACKED_ROWS);
	for (int g = g0; g < row_end; g += Q5_1_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / Q5_1_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *dblk = dgroup + (size_t)bi * group;
			uint16_t *dd   = (uint16_t *)(dblk + Q5_1_REPACKED_OFF_D);
			uint16_t *dm   = (uint16_t *)(dblk + Q5_1_REPACKED_OFF_M);
			uint8_t	 *dqh  = dblk + Q5_1_REPACKED_OFF_QH;
			uint8_t	 *dq   = dblk + Q5_1_REPACKED_OFF_QS;
			for (int r = 0; r < Q5_1_REPACKED_ROWS; r++) {
				const q5_1_block *b = (const q5_1_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				= b->d;
				dm[r]				= b->m;
				memcpy(dqh + (size_t)r * 4, b->qh, 4);
				memcpy(dq + (size_t)r * 16, b->qs, 16);
			}
		}
	}
}

void repack_iq2_s_to_iq2_s_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										 int k) {
	const int	   bpr		   = k / 256;
	const size_t   src_row	   = (size_t)bpr * sizeof(iq2_s_block);
	const size_t   group	   = IQ2_S_REPACKED_GROUP_BYTES;
	const uint8_t *s		   = src;
	uint8_t		  *d		   = dst;
	const int	   group_begin = row_begin - (row_begin % IQ2_S_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ2_S_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / IQ2_S_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *blk	  = dgroup + (size_t)bi * group;
			uint16_t *dd	  = (uint16_t *)(blk + IQ2_S_REPACKED_OFF_D);
			int8_t	 *dscales = (int8_t *)(blk + IQ2_S_REPACKED_OFF_SCALES);
			uint8_t	 *dqs	  = blk + IQ2_S_REPACKED_OFF_QS;
			for (int r = 0; r < IQ2_S_REPACKED_ROWS; r++) {
				const iq2_s_block *b = (const iq2_s_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				 = b->d;
				const uint8_t *qs	 = b->qs;
				const uint8_t *signs = b->qs + 32;
				for (int ib = 0; ib < 8; ib++) {
					uint8_t sc					 = b->scales[ib];
					dscales[r * 16 + 2 * ib + 0] = (int8_t)(1 + 2 * (sc & 0xF));
					dscales[r * 16 + 2 * ib + 1] = (int8_t)(1 + 2 * (sc >> 4));
					uint8_t codes[32];
					for (int l = 0; l < 4; l++) {
						int index			= qs[4 * ib + l] | ((b->qh[ib] << (8 - 2 * l)) & 0x300);
						const uint8_t *grid = (const uint8_t *)&ggml_iq2s_grid[index];
						uint8_t		   sb	= signs[4 * ib + l];
						for (int j = 0; j < 8; j++) {
							int v			 = (sb & kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j];
							codes[l * 8 + j] = iq2_repacked_code(v);
						}
					}
					for (int j = 0; j < 16; j++)
						dqs[r * 128 + ib * 16 + j] = (uint8_t)(codes[j] | (codes[j + 16] << 4));
				}
			}
		}
	}
}

void repack_iq2_xxs_to_iq2_xxs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
											 int k) {
	const int	   bpr		   = k / 256;
	const size_t   src_row	   = (size_t)bpr * sizeof(iq2_xxs_block);
	const size_t   group	   = IQ2_XXS_REPACKED_GROUP_BYTES;
	const uint8_t *s		   = src;
	uint8_t		  *d		   = dst;
	const int	   group_begin = row_begin - (row_begin % IQ2_XXS_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ2_XXS_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / IQ2_XXS_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *blk	  = dgroup + (size_t)bi * group;
			uint16_t *dd	  = (uint16_t *)(blk + IQ2_XXS_REPACKED_OFF_D);
			int8_t	 *dscales = (int8_t *)(blk + IQ2_XXS_REPACKED_OFF_SCALES);
			uint8_t	 *dqs	  = blk + IQ2_XXS_REPACKED_OFF_QS;
			for (int r = 0; r < IQ2_XXS_REPACKED_ROWS; r++) {
				const iq2_xxs_block *b =
					(const iq2_xxs_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				= b->d;
				const uint8_t *auxb = (const uint8_t *)b->qs;
				for (int ib = 0; ib < 8; ib++) {
					uint32_t aux[2];
					memcpy(aux, auxb + (size_t)ib * 8, 8);
					int scale			= (int)(aux[1] >> 28);
					dscales[r * 8 + ib] = (int8_t)(1 + 2 * scale);
					uint8_t codes[32];
					for (int l = 0; l < 4; l++) {
						uint8_t		   signs = ggml_ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
						const uint8_t *grid =
							(const uint8_t *)&ggml_iq2xxs_grid[((const uint8_t *)aux)[l]];
						for (int j = 0; j < 8; j++) {
							int v = (signs & kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j];
							codes[l * 8 + j] = iq2_repacked_code(v);
						}
					}
					for (int j = 0; j < 16; j++)
						dqs[r * 128 + ib * 16 + j] = (uint8_t)(codes[j] | (codes[j + 16] << 4));
				}
			}
		}
	}
}

void repack_iq3_xxs_to_iq3_xxs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
											 int k) {
	const int	   bpr		   = k / 256;
	const size_t   src_row	   = (size_t)bpr * sizeof(iq3_xxs_block);
	const size_t   group	   = IQ3_XXS_REPACKED_GROUP_BYTES;
	const uint8_t *s		   = src;
	uint8_t		  *d		   = dst;
	const int	   group_begin = row_begin - (row_begin % IQ3_XXS_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ3_XXS_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / IQ3_XXS_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *blk	  = dgroup + (size_t)bi * group;
			uint16_t *dd	  = (uint16_t *)(blk + IQ3_XXS_REPACKED_OFF_D);
			int8_t	 *dscales = (int8_t *)(blk + IQ3_XXS_REPACKED_OFF_SCALES);
			uint8_t	 *dqs	  = blk + IQ3_XXS_REPACKED_OFF_QS;
			for (int r = 0; r < IQ3_XXS_REPACKED_ROWS; r++) {
				const iq3_xxs_block *b =
					(const iq3_xxs_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]			  = b->d;
				const uint8_t *qs = b->qs;
				const uint8_t *ss = b->qs + 64;
				for (int ib = 0; ib < 8; ib++) {
					uint32_t aux;
					memcpy(&aux, ss + 4 * ib, 4);
					int scale			= (int)(aux >> 28);
					dscales[r * 8 + ib] = (int8_t)(1 + 2 * scale);
					uint8_t codes[32];
					for (int l = 0; l < 4; l++) {
						uint8_t		   signs = ggml_ksigns_iq2xs[(aux >> (7 * l)) & 127];
						const uint8_t *g1 = (const uint8_t *)&ggml_iq3xxs_grid[qs[8 * ib + 2 * l]];
						const uint8_t *g2 =
							(const uint8_t *)&ggml_iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
						for (int j = 0; j < 4; j++) {
							int v1 = (signs & kmask_iq2xs[j]) ? -(int)g1[j] : (int)g1[j];
							int v2 = (signs & kmask_iq2xs[j + 4]) ? -(int)g2[j] : (int)g2[j];
							codes[l * 8 + j]	 = iq3_xxs_repacked_code(v1);
							codes[l * 8 + 4 + j] = iq3_xxs_repacked_code(v2);
						}
					}
					for (int j = 0; j < 16; j++)
						dqs[r * 128 + ib * 16 + j] = (uint8_t)(codes[j] | (codes[j + 16] << 4));
				}
			}
		}
	}
}

void repack_iq4_xs_to_iq4_xs_repacked_rows(const void *src, void *dst, int row_begin, int row_end,
										   int k) {
	const int	   bpr		   = k / 256;
	const size_t   src_row	   = (size_t)bpr * sizeof(iq4_xs_block);
	const size_t   group	   = IQ4_XS_REPACKED_GROUP_BYTES;
	const uint8_t *s		   = src;
	uint8_t		  *d		   = dst;
	const int	   group_begin = row_begin - (row_begin % IQ4_XS_REPACKED_ROWS);
	for (int g = group_begin; g < row_end; g += IQ4_XS_REPACKED_ROWS) {
		uint8_t *dgroup = d + (size_t)(g / IQ4_XS_REPACKED_ROWS) * bpr * group;
		for (int bi = 0; bi < bpr; bi++) {
			uint8_t	 *blk	  = dgroup + (size_t)bi * group;
			uint16_t *dd	  = (uint16_t *)(blk + IQ4_XS_REPACKED_OFF_D);
			int8_t	 *dscales = (int8_t *)(blk + IQ4_XS_REPACKED_OFF_SCALES);
			uint8_t	 *dqs	  = blk + IQ4_XS_REPACKED_OFF_QS;
			for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
				const iq4_xs_block *b = (const iq4_xs_block *)(s + (size_t)(g + r) * src_row) + bi;
				dd[r]				  = b->d;
				for (int ib = 0; ib < 8; ib++) {
					int sl				= (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
					int sh				= (b->scales_h >> (2 * ib)) & 3;
					dscales[r * 8 + ib] = (int8_t)((sl | (sh << 4)) - 32);
				}
				memcpy(dqs + (size_t)r * 128, b->qs, 128);
			}
		}
	}
}

typedef struct {
	const void *src;
	void	   *dst;
	int			k;
	int			rows_per_group;
	void (*repack_fn)(const void *, void *, int, int, int);
} repack_job;

static void repack_chunk(int begin, int end, int tid, void *ctx) {
	(void)tid;
	repack_job *job		  = ctx;
	int			row_begin = begin * job->rows_per_group;
	int			row_end	  = end * job->rows_per_group;
	job->repack_fn(job->src, job->dst, row_begin, row_end, job->k);
}

status_code repack_plan(backend *self, uint32_t type, uint64_t d0, uint64_t d1,
						uint32_t *re_type_out) {
	(void)self;
	uint32_t re_type = 0;
	if (type == GGML_TYPE_F32) {
		re_type = GGML_TYPE_F32_REPACKED;
	} else if (type == GGML_TYPE_F16) {
		re_type = GGML_TYPE_F16_REPACKED;
	} else if (type == GGML_TYPE_BF16) {
		re_type = GGML_TYPE_BF16_REPACKED;
	} else if (type == GGML_TYPE_IQ3_S && (d0 % 256) == 0 && (d1 % IQ3_S_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_IQ3_S_REPACKED;
	} else if (type == GGML_TYPE_IQ4_NL && (d0 % 32) == 0 && (d1 % IQ4_NL_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_IQ4_NL_REPACKED;
	} else if (type == GGML_TYPE_Q8_0 && (d0 % 32) == 0 && (d1 % Q8_0_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q8_0_REPACKED;
	} else if (type == GGML_TYPE_Q4_0 && (d0 % 32) == 0 && (d1 % Q4_0_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q4_0_REPACKED;
	} else if (type == GGML_TYPE_Q4_1 && (d0 % 32) == 0 && (d1 % Q4_1_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q4_1_REPACKED;
	} else if (type == GGML_TYPE_Q4_K && (d0 % 256) == 0 && (d1 % Q4_K_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q4_K_REPACKED;
	} else if (type == GGML_TYPE_Q5_K && (d0 % 256) == 0 && (d1 % Q5_K_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q5_K_REPACKED;
	} else if (type == GGML_TYPE_Q6_K && (d0 % 256) == 0 && (d1 % Q6_K_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q6_K_REPACKED;
	} else if (type == GGML_TYPE_Q5_0 && (d0 % 32) == 0 && (d1 % Q5_0_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q5_0_REPACKED;
	} else if (type == GGML_TYPE_Q5_1 && (d0 % 32) == 0 && (d1 % 8) == 0) {
		re_type = GGML_TYPE_Q5_1_REPACKED;
	} else if (type == GGML_TYPE_IQ2_XXS && (d0 % 256) == 0 && (d1 % 8) == 0) {
		re_type = GGML_TYPE_IQ2_XXS_REPACKED;
	} else if (type == GGML_TYPE_IQ2_S && (d0 % 256) == 0 && (d1 % 8) == 0) {
		re_type = GGML_TYPE_IQ2_S_REPACKED;
	} else if (type == GGML_TYPE_IQ3_XXS && (d0 % 256) == 0 && (d1 % 8) == 0) {
		re_type = GGML_TYPE_IQ3_XXS_REPACKED;
	} else if (type == GGML_TYPE_IQ4_XS && (d0 % 256) == 0 && (d1 % 8) == 0) {
		re_type = GGML_TYPE_IQ4_XS_REPACKED;
	} else if (type == GGML_TYPE_Q3_K && (d0 % 256) == 0 && (d1 % Q3_K_REPACKED_ROWS) == 0) {
		re_type = GGML_TYPE_Q3_K_REPACKED;
	}
	if (!re_type)
		return ERR_UNSUPPORTED;
	*re_type_out = re_type;
	return OK;
}

status_code repack_weight(backend *self, uint32_t type, const void *src, void *dst, int n_rows,
						  int k) {
	if (!src || !dst || n_rows <= 0 || k <= 0)
		return ERR_INVALID_ARG;
	if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
		size_t elem = type == GGML_TYPE_F32 ? sizeof(float) : sizeof(uint16_t);
		memcpy(dst, src, (size_t)n_rows * (size_t)k * elem);
		return OK;
	}
	repack_job job = {.src = src, .dst = dst, .k = k};
	if (type == GGML_TYPE_Q8_0) {
		job.rows_per_group = Q8_0_REPACKED_ROWS;
		job.repack_fn	   = repack_q8_0_to_q8_0_repacked_rows;
	} else if (type == GGML_TYPE_Q4_0) {
		job.rows_per_group = Q4_0_REPACKED_ROWS;
		job.repack_fn	   = repack_q4_0_to_q4_0_repacked_rows;
	} else if (type == GGML_TYPE_IQ3_S) {
		job.rows_per_group = IQ3_S_REPACKED_ROWS;
		job.repack_fn	   = repack_iq3_s_to_iq3_s_repacked_rows;
	} else if (type == GGML_TYPE_IQ4_NL) {
		job.rows_per_group = IQ4_NL_REPACKED_ROWS;
		job.repack_fn	   = repack_iq4_nl_to_iq4_nl_repacked_rows;
	} else if (type == GGML_TYPE_Q4_K) {
		job.rows_per_group = Q4_K_REPACKED_ROWS;
		job.repack_fn	   = repack_q4_k_to_q4_k_repacked_rows;
	} else if (type == GGML_TYPE_Q5_K) {
		job.rows_per_group = Q5_K_REPACKED_ROWS;
		job.repack_fn	   = repack_q5_k_to_q5_k_repacked_rows;
	} else if (type == GGML_TYPE_Q6_K) {
		job.rows_per_group = Q6_K_REPACKED_ROWS;
		job.repack_fn	   = repack_q6_k_to_q6_k_repacked_rows;
	} else if (type == GGML_TYPE_Q4_1) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_q4_1_to_q4_1_repacked_rows;
	} else if (type == GGML_TYPE_Q5_0) {
		job.rows_per_group = Q5_0_REPACKED_ROWS;
		job.repack_fn	   = repack_q5_0_to_q5_0_repacked_rows;
	} else if (type == GGML_TYPE_Q5_1) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_q5_1_to_q5_1_repacked_rows;
	} else if (type == GGML_TYPE_IQ2_XXS) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_iq2_xxs_to_iq2_xxs_repacked_rows;
	} else if (type == GGML_TYPE_IQ2_S) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_iq2_s_to_iq2_s_repacked_rows;
	} else if (type == GGML_TYPE_IQ3_XXS) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_iq3_xxs_to_iq3_xxs_repacked_rows;
	} else if (type == GGML_TYPE_IQ4_XS) {
		job.rows_per_group = 8;
		job.repack_fn	   = repack_iq4_xs_to_iq4_xs_repacked_rows;
	} else if (type == GGML_TYPE_Q3_K) {
		job.rows_per_group = Q3_K_REPACKED_ROWS;
		job.repack_fn	   = repack_q3_k_to_q3_k_repacked_rows;
	} else {
		return ERR_UNSUPPORTED;
	}
	tpool *pool		= (self && self->get_pool) ? self->get_pool(self) : tpool_fetch_pool();
	int	   n_groups = n_rows / job.rows_per_group;
	tpool_parallel_for(pool, n_groups, 1, repack_chunk, &job);
	return OK;
}
