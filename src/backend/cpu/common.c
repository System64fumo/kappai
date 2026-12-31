#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "backend/cpu/common.h"
#include "backend/backend.h"
#include "hcs.h"
#include "loader/repack.h"
#include "memory.h"
#include "model.h"
#include "moe/moe_stream.h"
#include "threadpool.h"
#include "topology.h"
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/sysinfo.h>
#endif

#define CACHE_DEFAULT_LINE 64
#define CACHE_DEFAULT_L1D (32 * 1024)
#define CACHE_DEFAULT_L2 (512 * 1024)
#define CACHE_MAX_INDEX 8

#define KDA_L2_EPS_CANON 1e-6f

#define CPU_MATMUL_MIN_ROWS_PER_THREAD 32
#define CPU_QUANTIZE_MIN_ROWS_PER_THREAD 8

enum { FFN_ACTQ_TILE = 256 };

typedef void (*qonly_fn)(const void *, const void *, size_t, float *, int, int, int, int);

typedef struct {
	const float *kf_base;
	const float *vf_base;
	uint8_t		*kd_u8;
	uint8_t		*vd_u8;
	uint16_t	*kd_u16;
	uint16_t	*vd_u16;
	size_t		 layer_base;
	size_t		 blk_stride;
	size_t		 kvh_stride;
	size_t		 slot_start;
	int			 in_row_stride;
	int			 head_dim;
	int			 n_active;
	int			 is_q80;
} cpu_kv_put_batch_job;

typedef struct {
	const float *x, *w;
	float		*y;
	int			 n;
	float		 eps;
} cpu_rmsnorm_batch_job;

typedef struct {
	const buffer *x;
	const buffer *w;
	buffer		 *y;
	int			  n_heads, head_dim, row_stride;
	float		  eps;
	int			  noweight;
} cpu_rmsnorm_row_batch_job;

typedef struct {
	float		*conv_out, *conv_state;
	const float *mixed, *conv_w;
	int			 conv_dim, conv_kernel, n_tokens, mixed_stride, history;
} gdn_conv_job;

typedef struct {
	float		*state;
	const float *conv;
	const float *z;
	const float *alpha;
	const float *beta;
	float		*out;
	const float *dt;
	const float *a;
	const float *norm_w;
	float		*scratch;
	int			 n_tokens;
	int			 conv_stride;
	int			 z_stride;
	int			 alpha_stride;
	int			 beta_stride;
	int			 out_stride;
	int			 nkh;
	int			 kd;
	int			 vd;
	int			 key_dim;
	int			 scratch_stride;
	int			 sigmoid_gate;
	float		 eps;
} gdn_job;

static const quant_type_info *matmul_kernel_lookup(uint32_t w_type);
static int					  matmul_kernel_q8_class(const quant_type_info *k);
static void					  cpu_matmul_groups_worker(int begin, int end, int tid, void *ctx);
static size_t				  cpu_matmul_xq_row_stride(int q8_class, int k);
static void cpu_quantize_class(const float *restrict xf, void *restrict dst, int k, int q8_class);
static status_code cpu_matmul_batch_prequant(backend *self, const void *W, uint32_t w_type,
											 const void *xq, size_t xq_row_stride, float *yf, int n,
											 int k, int m);
static status_code cpu_matmul_multi_prequant(backend *self, const void **W, const uint32_t *w_types,
											 const void *xq, size_t xq_row_stride, float **yf,
											 const int *n_list, int k, int n_matmuls, int m);

typedef struct cpu_matmul_job cpu_matmul_job;

typedef void (*cpu_matmul_run_fn)(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								  int n_sub, int begin);

struct cpu_matmul_job {
	const void				 *W;
	const void				 *xq;
	const float				 *xf;
	float					 *y;
	const float				 *bias;
	const float				 *residual;
	const quant_type_info	 *kernel;
	const cpu_matmul_packing *packing;
	const void				 *packed_xq;
	cpu_matmul_run_fn		  run;
	size_t					  row_stride;
	size_t					  xq_row_stride;
	size_t					  xq_row_stride_blocks;
	int						  n, k, m;
	uint16_t				  w_type;
	uint16_t				  group_rows;
};

typedef struct {
	const float *xf;
	size_t		 row_stride;
	uint8_t		*xq;
	void (*quantize)(const float *restrict, void *restrict, int);
	int q8_class;
	int k;
} cpu_quantize_x_rows_job;

typedef struct {
	cpu_matmul_job jobs[CPU_MATMUL_MULTI_MAX];
	int			   row_offset[CPU_MATMUL_MULTI_MAX + 1];
	int			   n_matmuls;
	int			   group_offset[CPU_MATMUL_MULTI_MAX + 1];
	int			   group_rows;
} cpu_matmul_multi_job;

typedef struct {
	const float *g, *u;
	uint8_t		*xq;
	size_t		 stride;
	int			 k, activation, q8_class;
	bool		 fused;
} cpu_ffn_actq_job;

typedef struct {
	const uint64_t	*p;
	int				 streams;
	_Atomic uint64_t sum;
} cpu_bw_job;

#define REPACK_IDENTITY_ROWS(name, type)                                                           \
	static void __attribute__((unused)) name(const void *src, void *dst, int row_begin,            \
											 int row_end, int k) {                                 \
		size_t row = ggml_row_size(type, (size_t)k);                                               \
		memcpy((char *)dst + (size_t)row_begin * row, (const char *)src + (size_t)row_begin * row, \
			   (size_t)(row_end - row_begin) * row);                                               \
	}

static const int8_t q4_0_repacked_values[16] = {-8, -7, -6, -5, -4, -3, -2, -1,
												0,	1,	2,	3,	4,	5,	6,	7};

static int available_cpu_count(void) {
#if defined(__linux__)
	cpu_set_t set;
	CPU_ZERO(&set);
	if (sched_getaffinity(0, sizeof(set), &set) == 0) {
		int n = CPU_COUNT(&set);
		if (n > 0)
			return n;
	}
#endif
#ifdef _SC_NPROCESSORS_ONLN
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	if (n > 0)
		return n > INT_MAX ? INT_MAX : (int)n;
#endif
	return 1;
}

cpu_cache_info g_cpu_cache = {
	.line_bytes = CACHE_DEFAULT_LINE,
	.l1d_bytes	= CACHE_DEFAULT_L1D,
	.l2_bytes	= CACHE_DEFAULT_L2,
};

#if defined(__linux__)
static int cache_read(int cpu, int idx, const char *field, char *buf, size_t cap) {
	char path[160];
	snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/%s", cpu, idx, field);
	FILE *f = fopen(path, "r");
	if (!f)
		return 0;
	char *ok = fgets(buf, (int)cap, f);
	fclose(f);
	if (!ok)
		return 0;
	buf[strcspn(buf, "\r\n")] = '\0';
	return buf[0] != '\0';
}

static size_t cache_parse_size(const char *s) {
	char		 *end;
	unsigned long v = strtoul(s, &end, 10);
	if (*end == 'K' || *end == 'k')
		v <<= 10;
	else if (*end == 'M' || *end == 'm')
		v <<= 20;
	else if (*end == 'G' || *end == 'g')
		v <<= 30;
	return (size_t)v;
}

static int cache_count_cpus(const char *list) {
	int n = 0;
	for (const char *p = list; *p;) {
		char *end;
		long  lo = strtol(p, &end, 10);
		if (end == p)
			break;
		long hi = lo;
		if (*end == '-')
			hi = strtol(end + 1, &end, 10);
		n += (int)(hi - lo + 1);
		p = *end == ',' ? end + 1 : end;
		if (p == end && *p)
			break;
	}
	return n > 0 ? n : 1;
}

static void cache_keep_min(size_t *dst, size_t v) {
	if (v && (!*dst || v < *dst))
		*dst = v;
}

static void cpu_cache_init(void) {
	cpu_set_t set;
	CPU_ZERO(&set);
	if (sched_getaffinity(0, sizeof(set), &set) != 0)
		return;
	size_t l1d = 0, l2 = 0, l3 = 0, line = 0;
	int	   n_cpus = 0;
	for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
		if (!CPU_ISSET(cpu, &set))
			continue;
		n_cpus++;
		for (int idx = 0; idx < CACHE_MAX_INDEX; idx++) {
			char level[16], type[32], size[32], ln[16], shared[128];
			if (!cache_read(cpu, idx, "level", level, sizeof(level)))
				break;
			if (!cache_read(cpu, idx, "type", type, sizeof(type)) ||
				!cache_read(cpu, idx, "size", size, sizeof(size)) || !strcmp(type, "Instruction"))
				continue;
			size_t bytes = cache_parse_size(size);
			if (cache_read(cpu, idx, "coherency_line_size", ln, sizeof(ln)))
				cache_keep_min(&line, (size_t)atoi(ln));
			switch (atoi(level)) {
			case 1:
				cache_keep_min(&l1d, bytes);
				break;
			case 2: {
				int sharers = cache_read(cpu, idx, "shared_cpu_list", shared, sizeof(shared))
								  ? cache_count_cpus(shared)
								  : 1;
				cache_keep_min(&l2, bytes / (size_t)sharers);
				break;
			}
			case 3:
				cache_keep_min(&l3, bytes);
				break;
			}
		}
	}
	g_cpu_cache.n_cpus = n_cpus;
	if (line >= 32 && line <= 256 && (line & (line - 1)) == 0)
		g_cpu_cache.line_bytes = (int)line;
	if (l1d)
		g_cpu_cache.l1d_bytes = l1d;
	if (l2)
		g_cpu_cache.l2_bytes = l2;
	g_cpu_cache.l3_bytes = l3;
	g_cpu_cache.detected = l1d || l2 || l3;
}
#else
static void cpu_cache_init(void) {
	g_cpu_cache.n_cpus = available_cpu_count();
#ifdef _SC_LEVEL1_DCACHE_SIZE
	long l1d = sysconf(_SC_LEVEL1_DCACHE_SIZE);
	if (l1d > 0) {
		g_cpu_cache.l1d_bytes = (size_t)l1d;
		g_cpu_cache.detected  = 1;
	}
#endif
}
#endif

__attribute__((constructor)) static void cpu_cache_ctor(void) {
	cpu_cache_init();
}

static cpu_cache_info cpu_info(void) {
	cpu_cache_info info = g_cpu_cache;
	info.n_cpus			= available_cpu_count();
	return info;
}

void dequant_q1_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q1_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++, dst += 128) {
		float d = f16_to_f32(b[bi].d);
		for (int j = 0; j < 128; j++)
			dst[j] = (b[bi].qs[j / 8] >> (j % 8)) & 1 ? d : -d;
	}
}

void dequant_q2_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q2_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++, dst += 64) {
		float d = f16_to_f32(b[bi].d);
		for (int j = 0; j < 64; j++)
			dst[j] = (float)(((b[bi].qs[j / 4] >> (2 * (j % 4))) & 3) - 1) * d;
	}
}

void dequant_q2_k_row(const void *blocks, size_t n_blocks, float *dst) {
	const q2_k_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d	   = f16_to_f32(b[bi].d);
		float dmin = f16_to_f32(b[bi].dmin);
		for (int group = 0; group < 16; group++, dst += 16) {
			const uint8_t *q	 = b[bi].qs + (32 * (group / 8)) + (16 * (group % 2));
			int			   shift = 2 * ((group % 8) / 2);
			float		   scale = d * (float)(b[bi].scales[group] & 0xF);
			float		   min	 = dmin * (float)(b[bi].scales[group] >> 4);
			for (int l = 0; l < 16; l++)
				dst[l] = (scale * (float)((q[l] >> shift) & 3)) - min;
		}
	}
}

void dequant_iq2_xs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq2_xs_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int group = 0; group < 32; group++, dst += 8) {
			int			   nibble = (b[bi].scales[group / 4] >> (4 * ((group / 2) % 2))) & 0xF;
			float		   scale  = d * (0.5f + (float)nibble) * 0.25f;
			const uint8_t *grid	  = (const uint8_t *)(ggml_iq2xs_grid + (b[bi].qs[group] & 511));
			uint8_t		   signs  = ggml_ksigns_iq2xs[b[bi].qs[group] >> 9];
			for (int j = 0; j < 8; j++)
				dst[j] = scale * (float)grid[j] * ((signs >> j) & 1 ? -1.0f : 1.0f);
		}
	}
}

static void dequant_iq1_group(int index, int negative_delta, float scale, float *dst) {
	const int8_t *grid	= (const int8_t *)(ggml_iq1s_grid + index);
	float		  delta = negative_delta ? -0.125f : 0.125f;
	for (int j = 0; j < 8; j++)
		dst[j] = scale * ((float)grid[j] + delta);
}

void dequant_iq1_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq1_s_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int group = 0; group < 32; group++, dst += 8) {
			uint16_t qh	   = b[bi].qh[group / 4];
			int		 index = b[bi].qs[group] | (((qh >> (3 * (group % 4))) & 7) << 8);
			float	 scale = d * (float)((2 * ((qh >> 12) & 7)) + 1);
			dequant_iq1_group(index, qh & 0x8000, scale, dst);
		}
	}
}

void dequant_iq1_m_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq1_m_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		uint16_t sc[4];
		memcpy(sc, b[bi].scales, sizeof(sc));
		float d = f16_to_f32((uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
										((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)));
		for (int group = 0; group < 32; group++, dst += 8) {
			int	  ib	= group / 4;
			int	  qh	= b[bi].qh[(2 * ib) + ((group % 4) / 2)] >> (4 * (group % 2));
			int	  index = b[bi].qs[group] | ((qh & 7) << 8);
			int	  shift = (6 * (ib % 2)) + (3 * ((group % 4) / 2));
			float scale = d * (float)((2 * ((sc[ib / 2] >> shift) & 7)) + 1);
			dequant_iq1_group(index, qh & 8, scale, dst);
		}
	}
}

static float trit_to_f32(uint8_t packed, int position, float scale) {
	static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
	uint8_t				 shifted = (uint8_t)(packed * pow3[position]);
	return (float)(((shifted * 3) >> 8) - 1) * scale;
}

void dequant_tq1_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const tq1_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		int	  j = 0;
		for (int stage = 32; stage >= 16; j += stage, stage /= 2)
			for (int n = 0; n < 5; n++)
				for (int m = 0; m < stage; m++)
					*dst++ = trit_to_f32(b[bi].qs[j + m], n, d);
		for (int n = 0; n < 4; n++)
			for (int h = 0; h < 4; h++)
				*dst++ = trit_to_f32(b[bi].qh[h], n, d);
	}
}

void dequant_tq2_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const tq2_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int chunk = 0; chunk < 64; chunk += 32)
			for (int shift = 0; shift < 8; shift += 2)
				for (int m = 0; m < 32; m++)
					*dst++ = (float)(((b[bi].qs[chunk + m] >> shift) & 3) - 1) * d;
	}
}

void dequant_q3_k_row(const void *blocks, size_t n_blocks, float *dst) {
	const q3_k_block *b		 = blocks;
	const uint32_t	  kmask1 = 0x03030303;
	const uint32_t	  kmask2 = 0x0f0f0f0f;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float d_all = f16_to_f32(b[bi].d);

		const uint8_t *q  = b[bi].qs;
		const uint8_t *hm = b[bi].hmask;
		uint8_t		   m  = 1;

		uint32_t	  aux[4];
		const int8_t *scales = (const int8_t *)aux;
		memcpy(aux, b[bi].scales, 12);
		uint32_t tmp = aux[2];
		aux[2]		 = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
		aux[3]		 = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
		aux[0]		 = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
		aux[1]		 = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

		float *y  = dst + (bi * 256);
		int	   is = 0;
		float  dl;
		for (int n = 0; n < 256; n += 128) {
			int shift = 0;
			for (int j = 0; j < 4; j++) {
				dl = d_all * (scales[is++] - 32);
				for (int l = 0; l < 16; l++)
					*y++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));

				dl = d_all * (scales[is++] - 32);
				for (int l = 0; l < 16; l++)
					*y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));

				shift += 2;
				m <<= 1;
			}
			q += 32;
		}
	}
}

void dequant_q4_k_row(const void *blocks, size_t n_blocks, float *dst) {
	const q4_k_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float		   d   = f16_to_f32(b[bi].d);
		float		   min = f16_to_f32(b[bi].dmin);
		const uint8_t *q   = b[bi].qs;
		const uint8_t *s   = b[bi].scales;
		float		  *y   = dst + (bi * 256);
		int			   is  = 0;
		uint8_t		   sc;
		uint8_t		   m;
		for (int j = 0; j < 256; j += 64) {
			get_scale_min_k4(is + 0, s, &sc, &m);
			float d1 = d * sc;
			float m1 = min * m;
			get_scale_min_k4(is + 1, s, &sc, &m);
			float d2 = d * sc;
			float m2 = min * m;
			for (int l = 0; l < 32; l++) {
				y[j + l]	  = (d1 * (q[l] & 0xF)) - m1;
				y[j + l + 32] = (d2 * (q[l] >> 4)) - m2;
			}
			q += 32;
			is += 2;
		}
	}
}

void dequant_q5_k_row(const void *blocks, size_t n_blocks, float *dst) {
	const q5_k_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float		   d   = f16_to_f32(b[bi].d);
		float		   min = f16_to_f32(b[bi].dmin);
		const uint8_t *ql  = b[bi].qs;
		const uint8_t *qh  = b[bi].qh;
		const uint8_t *s   = b[bi].scales;
		float		  *y   = dst + (bi * 256);
		int			   is  = 0;
		uint8_t		   sc;
		uint8_t		   m;
		uint8_t		   u1 = 1;
		uint8_t		   u2 = 2;
		for (int j = 0; j < 256; j += 64) {
			get_scale_min_k4(is + 0, s, &sc, &m);
			float d1 = d * sc;
			float m1 = min * m;
			get_scale_min_k4(is + 1, s, &sc, &m);
			float d2 = d * sc;
			float m2 = min * m;
			for (int l = 0; l < 32; l++) {
				y[j + l]	  = (d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0))) - m1;
				y[j + l + 32] = (d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0))) - m2;
			}
			ql += 32;
			is += 2;
			u1 <<= 2;
			u2 <<= 2;
		}
	}
}

void dequant_q6_k_row(const void *blocks, size_t n_blocks, float *dst) {
	const q6_k_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float		   d  = f16_to_f32(b[bi].d);
		const uint8_t *ql = b[bi].ql;
		const uint8_t *qh = b[bi].qh;
		const int8_t  *sc = (const int8_t *)b[bi].scales;
		float		  *y  = dst + (bi * 256);
		for (int n_iter = 0; n_iter < 2; n_iter++) {
			for (int l = 0; l < 32; l++) {
				int	   is = l / 16;
				int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
				int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
				int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
				int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
				y[l]	  = d * sc[is + 0] * q1;
				y[l + 32] = d * sc[is + 2] * q2;
				y[l + 64] = d * sc[is + 4] * q3;
				y[l + 96] = d * sc[is + 6] * q4;
			}
			y += 128;
			ql += 64;
			qh += 32;
			sc += 8;
		}
	}
}

MATMUL_Q8_F32(iq3_s_q8_k, q8_k_block, 256, quantize_q8_k, matmul_iq3_s_q8_k_qonly_f32)

void matmul_iq3_s_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													 float *restrict y, int row_begin, int row_end,
													 int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % IQ3_S_REPACKED_ROWS); g < row_end;
		 g += IQ3_S_REPACKED_ROWS) {
		const uint8_t *dgroup =
			wb + ((size_t)g / IQ3_S_REPACKED_ROWS) * blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
		float sumf[IQ3_S_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk	   = dgroup + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
			const uint16_t *dst_d	   = (const uint16_t *)dblk;
			const uint8_t  *dst_scales = dblk + IQ3_S_REPACKED_ROWS * sizeof(uint16_t);
			const uint8_t  *dst_idx	   = dst_scales + IQ3_S_REPACKED_ROWS * 4;

			const q8_k_block *yb = &xq[bi];
			const int8_t	 *q8 = yb->qs;

			for (int r = 0; r < IQ3_S_REPACKED_ROWS; r++) {
				const uint8_t *scales = dst_scales + (size_t)r * 4;
				const uint8_t *idx	  = dst_idx + (size_t)r * 128;

				int32_t total = 0;
				for (int gr = 0; gr < 8; gr++) {
					uint8_t sb = scales[gr / 2];
					int		sc = (gr & 1) ? (1 + 2 * (sb >> 4)) : (1 + 2 * (sb & 0xf));

					const uint8_t *idx_g	 = idx + gr * 16;
					int32_t		   group_sum = 0;
					for (int j = 0; j < 32; j++) {
						uint8_t code = (j < 16) ? (idx_g[j] & 0xF) : (idx_g[j - 16] >> 4);
						int8_t	val	 = iq3_s_repacked_decode[code];
						group_sum += (int32_t)val * (int32_t)q8[gr * 32 + j];
					}
					total += sc * group_sum;
				}
				sumf[r] = fmaf(f16_to_f32(dst_d[r]) * yb->d, (float)total, sumf[r]);
			}
		}
		for (int r = 0; r < IQ3_S_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

MATMUL_Q8_F32(iq3_s_repacked_q8_k, q8_k_block, 256, quantize_q8_k,
			  matmul_iq3_s_repacked_q8_k_qonly_f32)

void dequant_q8_0_repacked_row(const void *repacked_buf, size_t n_blocks, float *dst) {
	const uint8_t *blk		   = repacked_buf;
	const size_t   group_bytes = (size_t)Q8_0_REPACKED_ROWS * sizeof(q8_0_block);

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const uint8_t  *b	   = blk + bi * group_bytes;
		const uint16_t *d8	   = (const uint16_t *)b;
		const int8_t   *qs_all = (const int8_t *)(b + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

		for (int r = 0; r < Q8_0_REPACKED_ROWS; r++) {
			float d = f16_to_f32(d8[r]);
			for (int j = 0; j < 32; j++)
				dst[(r * 32) + j] = d * (float)qs_all[(size_t)r * 32 + j];
		}
	}
}

static void matmul_4bit_repacked_q8_rows_range(const void *w, const q8_0_block *restrict xq,
											   float *restrict y, int row_begin, int row_end, int k,
											   const int8_t *values, int unfused) {
	const int	   blocks_per_row = k / 32;
	const size_t   group_bytes	  = (size_t)Q4_0_REPACKED_ROWS * sizeof(q4_0_block);
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q4_0_REPACKED_ROWS); g < row_end;
		 g += Q4_0_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + (size_t)g * blocks_per_row * sizeof(q4_0_block);
		float		   sumf[Q4_0_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk	   = dgroup + (size_t)bi * group_bytes;
			const uint16_t *d_w		   = (const uint16_t *)dblk;
			const uint8_t  *qs_w	   = dblk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
			const int8_t *restrict xq8 = xq[bi].qs;
			const float d_xq		   = f16_to_f32(xq[bi].d);

			for (int r = 0; r < Q4_0_REPACKED_ROWS; r++) {
				const uint8_t *row_qs = qs_w + (size_t)r * 16;
				int32_t		   sumi	  = 0;
				for (int j = 0; j < 16; j++) {
					sumi += (int32_t)values[row_qs[j] & 0xF] * (int32_t)xq8[j];
					sumi += (int32_t)values[row_qs[j] >> 4] * (int32_t)xq8[j + 16];
				}
				float d = f16_to_f32(d_w[r]) * d_xq;
				if (unfused) {
					float pr = d * (float)sumi;
					sumf[r]	 = sumf[r] + pr;
				} else {
					sumf[r] = fmaf(d, (float)sumi, sumf[r]);
				}
			}
		}
		for (int r = 0; r < Q4_0_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_iq4_nl_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k) {
	matmul_4bit_repacked_q8_rows_range(w, xq, y, row_begin, row_end, k, kvalues_iq4nl, 1);
}

MATMUL_Q8_F32(iq4_nl_repacked_q8, q8_0_block, 32, quantize_q8_0,
			  matmul_iq4_nl_repacked_q8_qonly_f32)

void matmul_q8_0_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   group_bytes	  = (size_t)Q8_0_REPACKED_ROWS * sizeof(q8_0_block);
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q8_0_REPACKED_ROWS); g < row_end;
		 g += Q8_0_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + (size_t)g * blocks_per_row * sizeof(q8_0_block);
		float		   sumf[Q8_0_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * group_bytes;
			const uint16_t *d_w	 = (const uint16_t *)dblk;
			const int8_t   *qs_w = (const int8_t *)(dblk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));
			const int8_t *restrict xq8 = xq[bi].qs;
			const float d_xq		   = f16_to_f32(xq[bi].d);

			for (int r = 0; r < Q8_0_REPACKED_ROWS; r++) {
				const int8_t *row_qs = qs_w + (size_t)r * 32;
				int32_t		  sumi	 = 0;
				for (int j = 0; j < 32; j++)
					sumi += (int32_t)row_qs[j] * (int32_t)xq8[j];
				sumf[r] = fmaf(f16_to_f32(d_w[r]) * d_xq, (float)sumi, sumf[r]);
			}
		}
		for (int r = 0; r < Q8_0_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

MATMUL_Q8_F32(q8_0_repacked_q8, q8_0_block, 32, quantize_q8_0, matmul_q8_0_repacked_q8_qonly_f32)

void matmul_q4_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q4_K_REPACKED_ROWS); g < row_end;
		 g += Q4_K_REPACKED_ROWS) {
		const uint8_t *dgroup =
			wb + ((size_t)g / Q4_K_REPACKED_ROWS) * blocks_per_row * Q4_K_REPACKED_GROUP_BYTES;
		float sumf[Q4_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * Q4_K_REPACKED_GROUP_BYTES;
			const uint16_t *ds	 = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_D);
			const uint16_t *ms	 = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN);
			const uint8_t  *qss	 = dblk + Q4_K_REPACKED_OFF_QS;

			const q8_k_block *restrict xb = &xq[bi];
			for (int r = 0; r < Q4_K_REPACKED_ROWS; r++) {
				const uint8_t *se	= dblk + Q4_K_REPACKED_OFF_SE + (size_t)r * 12;
				const uint8_t *qb	= qss + (size_t)r * 128;
				float		   d	= xb->d * f16_to_f32(ds[r]);
				float		   dmin = xb->d * f16_to_f32(ms[r]);
				float		   acc	= sumf[r];
				int32_t		   summ = 0;
				int			   is = 0, ib = 0;
				for (int g = 0; g < 4; g++) {
					uint8_t s0, m0, s1, m1;
					get_scale_min_k4(is, se, &s0, &m0);
					get_scale_min_k4(is + 1, se, &s1, &m1);
					const uint8_t *restrict qg = qb + (g * 32);
					int32_t dot0 = 0, dot1 = 0;
					for (int l = 0; l < 32; l++) {
						dot0 += (int32_t)(qg[l] & 0xF) * (int32_t)xb->qs[g * 64 + l];
						dot1 += (int32_t)(qg[l] >> 4) * (int32_t)xb->qs[g * 64 + 32 + l];
					}
					acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
					summ += m0 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
					ib += 2;
					summ += m1 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
					ib += 2;
					is += 2;
				}
				float prod = (float)summ * dmin;
				sumf[r]	   = acc - prod;
			}
		}
		for (int r = 0; r < Q4_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_q5_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q5_K_REPACKED_ROWS); g < row_end;
		 g += Q5_K_REPACKED_ROWS) {
		const uint8_t *dgroup =
			wb + ((size_t)g / Q5_K_REPACKED_ROWS) * blocks_per_row * Q5_K_REPACKED_GROUP_BYTES;
		float sumf[Q5_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * Q5_K_REPACKED_GROUP_BYTES;
			const uint16_t *ds	 = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_D);
			const uint16_t *ms	 = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_DMIN);
			const uint8_t  *qhs	 = dblk + Q5_K_REPACKED_OFF_QH;
			const uint8_t  *qss	 = dblk + Q5_K_REPACKED_OFF_QS;

			const q8_k_block *restrict xb = &xq[bi];
			for (int r = 0; r < Q5_K_REPACKED_ROWS; r++) {
				const uint8_t *se	= dblk + Q5_K_REPACKED_OFF_SE + (size_t)r * 16;
				const uint8_t *qh	= qhs + (size_t)r * 32;
				const uint8_t *qb	= qss + (size_t)r * 128;
				float		   d	= xb->d * f16_to_f32(ds[r]);
				float		   dmin = xb->d * f16_to_f32(ms[r]);
				float		   acc	= sumf[r];
				int32_t		   summ = 0;
				int			   is = 0, ib = 0;
				uint8_t		   u1 = 1, u2 = 2;
				for (int g = 0; g < 4; g++) {
					int s0 = se[is * 2 + 0], m0 = se[is * 2 + 1];
					int s1 = se[is * 2 + 2], m1 = se[is * 2 + 3];
					const uint8_t *restrict qg = qb + (g * 32);
					int32_t dot0 = 0, dot1 = 0;
					for (int l = 0; l < 32; l++) {
						int hi0 = (qh[l] & u1) ? 16 : 0;
						int hi1 = (qh[l] & u2) ? 16 : 0;
						dot0 += (int32_t)((qg[l] & 0xF) + hi0) * (int32_t)xb->qs[g * 64 + l];
						dot1 += (int32_t)((qg[l] >> 4) + hi1) * (int32_t)xb->qs[g * 64 + 32 + l];
					}
					acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
					summ += m0 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
					ib += 2;
					summ += m1 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
					ib += 2;
					is += 2;
					u1 <<= 2;
					u2 <<= 2;
				}
				float prod = (float)summ * dmin;
				sumf[r]	   = acc - prod;
			}
		}
		for (int r = 0; r < Q5_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

static float q6_k_repacked_dot(const uint8_t *ql, const uint8_t *qh, const int8_t *sc,
							   uint16_t d_raw, const int8_t *xq8, float xd, float acc) {
	float  d = f16_to_f32(d_raw) * xd;
	int8_t a[256];
	int8_t *restrict ap = a;
	for (int n_iter = 0; n_iter < 2; n_iter++) {
		for (int l = 0; l < 32; l++) {
			ap[l]	   = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
			ap[l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
			ap[l + 64] = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
			ap[l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
		}
		ap += 128;
		ql += 64;
		qh += 32;
	}

	ap = a;

	int32_t total = 0;
	for (int j = 0; j < 16; j++) {
		int32_t l0 = 0;
		int32_t l1 = 0;
		for (int l = 0; l < 8; l++) {
			l0 += (int)xq8[l] * (int)ap[l];
			l1 += (int)xq8[l + 8] * (int)ap[l + 8];
		}
		total += sc[j] * (l0 + l1);
		xq8 += 16;
		ap += 16;
	}
	return fmaf(d, (float)total, acc);
}

void matmul_q6_k_repacked_q8_k_qonly_f32_rows_range(const void *w, const q8_k_block *restrict xq,
													float *restrict y, int row_begin, int row_end,
													int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *wb			  = w;

	for (int g = row_begin - (row_begin % Q6_K_REPACKED_ROWS); g < row_end;
		 g += Q6_K_REPACKED_ROWS) {
		const uint8_t *dgroup =
			wb + ((size_t)g / Q6_K_REPACKED_ROWS) * blocks_per_row * Q6_K_REPACKED_GROUP_BYTES;
		float sumf[Q6_K_REPACKED_ROWS] = {0};

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t  *dblk = dgroup + (size_t)bi * Q6_K_REPACKED_GROUP_BYTES;
			const uint8_t  *qls	 = dblk + Q6_K_REPACKED_OFF_QL;
			const uint8_t  *qhs	 = dblk + Q6_K_REPACKED_OFF_QH;
			const int8_t   *scs	 = (const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES);
			const uint16_t *ds	 = (const uint16_t *)(dblk + Q6_K_REPACKED_OFF_D);

			const q8_k_block *restrict xb = &xq[bi];
			for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
				sumf[r] = q6_k_repacked_dot(qls + (size_t)r * 128, qhs + (size_t)r * 64,
											scs + (size_t)r * 16, ds[r], xb->qs, xb->d, sumf[r]);
			}
		}
		for (int r = 0; r < Q6_K_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = sumf[r];
		}
	}
}

void matmul_q4_0_repacked_q8_qonly_f32_rows_range(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int row_begin, int row_end,
												  int k) {
	matmul_4bit_repacked_q8_rows_range(w, xq, y, row_begin, row_end, k, q4_0_repacked_values, 0);
}

MATMUL_Q8_F32(q4_0_repacked_q8, q8_0_block, 32, quantize_q8_0, matmul_q4_0_repacked_q8_qonly_f32)

static void dequant_f32_cells(const void *src, size_t n, float *dst) {
	memcpy(dst, src, n * sizeof(float));
}

static void dequant_f16_cells(const void *src, size_t n, float *dst) {
	dequant_f16_row(src, (int)n, dst);
}

static void dequant_bf16_cells(const void *src, size_t n, float *dst) {
	dequant_bf16_row(src, (int)n, dst);
}

static void dequant_zero_cells(const void *src, size_t n, float *dst) {
	UNUSED(src);
	memset(dst, 0, n * sizeof(float));
}

#define QUANT_TYPE_ROW(t, nm, elems, bytes, rep, base, nrows, group, repack, actc, hmin, b32,      \
					   bitsv, deq, qonly, grp)                                                     \
	[t] = {.type		  = t,                                                                     \
		   .name		  = nm,                                                                    \
		   .block_elems	  = elems,                                                                 \
		   .block_bytes	  = bytes,                                                                 \
		   .repacked_type = rep,                                                                   \
		   .base_type	  = base,                                                                  \
		   .rows		  = nrows,                                                                 \
		   .group_bytes	  = group,                                                                 \
		   .repack_fn	  = repack,                                                                \
		   .act_class	  = actc,                                                                  \
		   .has_min		  = hmin,                                                                  \
		   .is_block32	  = b32,                                                                   \
		   .bits		  = bitsv,                                                                 \
		   .dequant_fn	  = (quant_dequant_fn)(deq),                                               \
		   .qonly_fn	  = (quant_qonly_fn)(qonly),                                               \
		   .grouped_fn	  = (quant_grouped_fn)(grp)},
static const quant_type_info cpu_quant_type_table[] = {
#include "quant_types.def"
};
#undef QUANT_TYPE_ROW

static const quant_type_info *cpu_quant_type_info_for(uint32_t type) {
	if (type >= ARRAY_LEN(cpu_quant_type_table))
		return NULL;
	return cpu_quant_type_table[type].name ? &cpu_quant_type_table[type] : NULL;
}

void dequant_row_plan(uint32_t type, dequant_blocks_fn *fn_out, int *divisor_out) {
	const quant_type_info *info = cpu_quant_type_info_for(type);
	*fn_out = info && info->dequant_fn ? (dequant_blocks_fn)info->dequant_fn : dequant_zero_cells;
	*divisor_out = info && info->block_elems <= INT_MAX ? (int)info->block_elems : 1;
}

void dequant_row_dispatch(uint32_t type, const void *src, int n_elems, float *dst) {
	dequant_blocks_fn fn	  = NULL;
	int				  divisor = 1;
	dequant_row_plan(type, &fn, &divisor);
	fn(src, (size_t)(n_elems / divisor), dst);
}

static status_code dequant_dispatch_blocks(void *ctx, uint32_t type, const void *src, int n_elems,
										   float *dst) {
	UNUSED(ctx);
	dequant_row_dispatch(type, src, n_elems, dst);
	return OK;
}

status_code dequant_row_any(uint32_t type, const void *base, int row, int k, float *dst) {
	if (repack_supported(type))
		return repack_row_f32(NULL, dequant_dispatch_blocks, type, base, row, k, dst);
	dequant_row_dispatch(type, (const uint8_t *)base + (size_t)row * ggml_row_size(type, k), k,
						 dst);
	return OK;
}

void quant_scratch_ensure(quant_scratch *qs, size_t need) {
	grow_buf_ensure(&qs->q8_buf, need, 64);
}

MATMUL_Q8_F32(q4_q8, q8_0_block, 32, quantize_q8_0, matmul_q4_q8_qonly_f32)

MATMUL_Q8_F32(q8_0_q8, q8_0_block, 32, quantize_q8_0, matmul_q8_0_q8_qonly_f32)

MATMUL_Q8_F32(iq4_nl_q8, q8_0_block, 32, quantize_q8_0, matmul_iq4_nl_q8_qonly_f32)

MATMUL_Q8_F32(q4_1_q8, q8_1_block, 32, quantize_q8_1, matmul_q4_1_q8_qonly_f32)

MATMUL_Q8_F32(q6_k_q8, q8_k_block, 256, quantize_q8_k, matmul_q6_k_q8_qonly_f32)

MATMUL_Q8_F32(q4_k_q8_k, q8_k_block, 256, quantize_q8_k, matmul_q4_k_q8_k_qonly_f32)

MATMUL_Q8_F32(q5_k_q8_k, q8_k_block, 256, quantize_q8_k, matmul_q5_k_q8_k_qonly_f32)

status_code cpu_probe(void) {
	return OK;
}

size_t cpu_mem_available(backend *self) {
	UNUSED(self);
#if defined(__linux__)
	FILE *f = fopen("/proc/meminfo", "r");
	if (!f) {
		struct sysinfo si;
		if (sysinfo(&si) == 0)
			return (size_t)si.freeram * (size_t)si.mem_unit;
		return 0;
	}
	char   line[256];
	size_t mem_available = 0;
	size_t mem_free		 = 0;
	size_t mem_cached	 = 0;
	size_t mem_buffers	 = 0;
	while (fgets(line, sizeof(line), f)) {
		if (line[0] == 'M' && strncmp(line, "MemAvailable:", 13) == 0) {
			mem_available = strtoull(line + 13, NULL, 10) * 1024;
			break;
		}
		if (strncmp(line, "MemFree:", 8) == 0)
			mem_free = strtoull(line + 8, NULL, 10) * 1024;
		else if (strncmp(line, "Cached:", 7) == 0)
			mem_cached = strtoull(line + 7, NULL, 10) * 1024;
		else if (strncmp(line, "Buffers:", 8) == 0)
			mem_buffers = strtoull(line + 8, NULL, 10) * 1024;
	}
	fclose(f);
	return mem_available > 0 ? mem_available : mem_free + mem_cached + mem_buffers;
#elif defined(__APPLE__)
	return cpu_host_mem_available();
#elif defined(_SC_AVPHYS_PAGES)
	long pages = sysconf(_SC_AVPHYS_PAGES);
	return pages > 0 ? (size_t)pages * (size_t)page_size_cached() : 0;
#else
	return 0;
#endif
}

size_t cpu_mem_total(backend *self) {
	UNUSED(self);
#if defined(__linux__)
	struct sysinfo si;
	if (sysinfo(&si) != 0)
		return 0;
	return (size_t)si.totalram * (size_t)si.mem_unit;
#elif defined(__APPLE__)
	return cpu_host_mem_total();
#elif defined(_SC_PHYS_PAGES)
	long pages = sysconf(_SC_PHYS_PAGES);
	return pages > 0 ? (size_t)pages * (size_t)page_size_cached() : 0;
#else
	return 0;
#endif
}

static void cpu_resolve_cluster_tasks(const cpu_topology *topo, unsigned *tasks) {
	const config *cfg			 = config_get();
	bool		  explicit_tasks = false;
	for (int c = 0; c < topo->n_clusters; c++) {
		tasks[c] = cfg->cpu_cluster_tasks[c];
		explicit_tasks |= tasks[c] != 0;
	}
	if (explicit_tasks)
		return;

	char name[BACKEND_DEVICE_NAME_MAX];
	int	 cluster = -1;
	bool pinned	 = cfg->device &&
				   backend_parse_device(cfg->device, name, sizeof(name), &cluster) == 0 &&
				   strcmp(name, "cpu") == 0 && cluster < topo->n_clusters;
	for (int c = 0; c < topo->n_clusters; c++)
		tasks[c] = !pinned || c == cluster ? HCS_TASKS_ALL : 0;
}

static int cpu_pool_members(const cpu_topology *topo, const unsigned *tasks,
							tpool_member *members) {
	int n = 0;
	for (int c = 0; c < topo->n_clusters; c++) {
		const cpu_cluster *cluster = &topo->clusters[c];
		for (int k = 0; k < cluster->n_cpus && tasks[c] && n < TPOOL_MAX_THREADS; k++)
			members[n++] = (tpool_member){
				.cpu	= topo->n_clusters > 1 ? cluster->cpus[k] : -1,
				.phases = tasks[c],
			};
	}
	return n;
}

static void cpu_format_clusters(const cpu_topology *topo, const unsigned *tasks, char *out,
								size_t cap) {
	size_t used = 0;
	out[0]		= '\0';
	for (int c = 0; c < topo->n_clusters; c++) {
		const cpu_cluster *cluster = &topo->clusters[c];
		if (!tasks[c] || used >= cap)
			continue;
		const char *sep = used ? " + " : "";
		if (cluster->max_mhz > 0)
			used += snprintf(out + used, cap - used, "%s%dx %.1f GHz", sep, cluster->n_cpus,
							 cluster->max_mhz / 1000.0);
		else
			used += snprintf(out + used, cap - used, "%s%dx cores", sep, cluster->n_cpus);
	}
}

status_code cpu_init(backend *self, int device_index) {
	cpu_priv *p = xnew0(cpu_priv, 1);
	self->priv	= p;

	const cpu_topology *topo = cpu_topology_get();
	unsigned			tasks[CONFIG_MAX_CPU_CLUSTERS];
	tpool_member		members[TPOOL_MAX_THREADS];
	cpu_resolve_cluster_tasks(topo, tasks);
	bool explicit_tasks = false;
	for (int c = 0; c < CONFIG_MAX_CPU_CLUSTERS; c++)
		explicit_tasks |= config_get()->cpu_cluster_tasks[c] != 0;
	if (!explicit_tasks && device_index >= 0 && device_index < topo->n_clusters)
		for (int c = 0; c < topo->n_clusters; c++)
			tasks[c] = c == device_index ? HCS_TASKS_ALL : 0;
	int n_threads = cpu_pool_members(topo, tasks, members);
	if (n_threads > 1) {
		p->pool		 = tpool_create(members, n_threads);
		p->n_threads = tpool_n_threads(p->pool);
		tpool_set_worker_cleanup(p->pool, moe_stream_thread_cleanup);

		size_t scratch_bytes = (size_t)p->n_threads * sizeof(cpu_thread_scratch);
		p->thread_scratch	 = xmalloc_aligned(scratch_bytes, 64);
		memset(p->thread_scratch, 0, scratch_bytes);
	}

	char cpu_desc[128] = "";
	detect_features(cpu_desc, sizeof(cpu_desc));
	if (!cpu_desc[0])
		snprintf(cpu_desc, sizeof(cpu_desc), "scalar");
	char layout[96];
	cpu_format_clusters(topo, tasks, layout, sizeof(layout));
	if (!layout[0])
		snprintf(layout, sizeof(layout), "%dx cores", p->n_threads > 0 ? p->n_threads : 1);
	log_tag("CPU", "%s: %s | %s", cpu_arch_name(), layout, cpu_desc);

	host_kernels_register(self->priority, matmul_generic_f32);

	return OK;
}

static int cpu_device_count(void) {
	return cpu_topology_get()->n_clusters;
}

static void cpu_bind_phase(backend *self, unsigned phase) {
	cpu_priv *p = self->priv;
	if (p)
		tpool_bind_phase(p->pool, phase);
}

static void cpu_release_thread(backend *self) {
	UNUSED(self);
	tpool_restore_current_affinity();
}

void feat_add(char *buf, size_t cap, const char *name) {
	size_t used = strlen(buf);
	int	   n	= snprintf(buf + used, cap - used, used ? ", %s" : "%s", name);
	if (n < 0 || (size_t)n >= cap - used)
		buf[used] = '\0';
}

void cpu_free(backend *self) {
	cpu_priv *p = self->priv;
	if (!p)
		return;
	if (p->pool)
		tpool_destroy(p->pool);
	tlocal_free_all();
	if (p->thread_scratch) {
		for (int i = 0; i < p->n_threads; i++) {
			xfree(p->thread_scratch[i].qscratch.q8_buf.p);
			xfree(p->thread_scratch[i].scores.p);
		}
		xfree(p->thread_scratch);
	}
	xfree(p->qscratch.q8_buf.p);
	xfree(p->matmul_packed.p);
	xfree(p->matmul_packed_k.p);
	xfree(p->xq8_buf.p);
	xfree(p->scores.p);

	for (int i = 0; i < CPU_MATMUL_MULTI_MAX; i++)
		xfree(p->matmul_task_scratch[i].q8_buf.p);
	for (int i = 0; i < 4; i++)
		xfree(p->matmul_multi_scratch[i].q8_buf.p);

	xfree(p->mla_krot.buf.p);
	xfree(p->residual_tmp.p);
	xfree(p->bitrev_perm_cache.p);
	xfree(p->rope_cs.cs.p);
	xfree(p->rope_cs.batch_cs.p);
	xfree(p->kv_layer_off);
	xfree(p->kv_pos_cap);
	xfree(p->kv_base_pos);
	xfree(p);
	self->priv = NULL;
}

status_code cpu_buffer_alloc_weight(backend *self, const tensor_desc *desc, buffer *out) {
	out->handle	  = (void *)desc->host_data;
	out->size	  = 0;
	out->offset	  = 0;
	out->host_ptr = desc->host_data;
	out->owner	  = self;
	return OK;
}

static status_code cpu_buffer_alloc_shared(backend *self, size_t size, buffer *out, void **host) {
	void *ptr = xmalloc_huge(size);
	*out	  = (buffer){.handle = ptr, .size = size, .offset = 0, .owner = self};
	*host	  = ptr;
	return OK;
}

static status_code cpu_buffer_view_shared(backend *self, const mem_alloc *a, size_t off,
										  size_t size, buffer *out) {
	*out = (buffer){.handle	  = a->host,
					.size	  = size,
					.host_ptr = (const char *)a->host + off,
					.offset	  = off,
					.owner	  = self,
					.mem	  = (struct mem_alloc *)a};
	return OK;
}

status_code cpu_buffer_alloc_scratch(backend *self, size_t size, buffer *out) {
	out->handle	  = xmalloc_huge(size);
	out->size	  = size;
	out->offset	  = 0;
	out->host_ptr = NULL;
	out->owner	  = self;
	return OK;
}

void cpu_buffer_free(backend *self, buffer *buf) {
	UNUSED(self);

	if (!buf || !buf->handle)
		return;
	if (buf->host_ptr)
		return;
	XFREE(buf->handle);
	buf->size	= 0;
	buf->offset = 0;
}

status_code cpu_buffer_read_f32(backend *self, const buffer *buf, float *host_dst, int n) {
	UNUSED(self);
	memcpy(host_dst, cpu_f32(buf), (size_t)n * sizeof(float));
	return OK;
}

status_code cpu_buffer_write_f32(backend *self, buffer *buf, const float *host_src, int n) {
	UNUSED(self);
	memcpy(cpu_f32(buf), host_src, (size_t)n * sizeof(float));
	return OK;
}

status_code cpu_copy_buffer(backend *self, const buffer *src, buffer *dst, int n) {
	UNUSED(self);

	memcpy(cpu_f32(dst), cpu_f32(src), (size_t)n * sizeof(float));
	return OK;
}

static size_t cpu_kv_layer_bytes(kv_quant_type quant, size_t n_heads, size_t rows,
								 size_t head_dim) {
	if (quant != KV_QUANT_Q8_0)
		return n_heads * rows * head_dim * sizeof(uint16_t);
	size_t n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	return n_heads * rows * n_blocks * KV_Q8_0_BLOCK_BYTES;
}

status_code cpu_kv_alloc(backend *self, const kv_desc *desc, buffer *k_out, buffer *v_out) {
	cpu_priv *p = self->priv;
	p->kv_quant = desc->kv_quant;

	if (k_out->handle) {
		XFREE(k_out->handle);
	}
	if (v_out->handle) {
		XFREE(v_out->handle);
	}
	XFREE(p->kv_layer_off);
	XFREE(p->kv_pos_cap);
	XFREE(p->kv_base_pos);
	int has_layer_dims = desc->layer_head_dim && desc->layer_n_kv_heads && desc->n_kv_layers > 0;
	int n			   = desc->n_kv_layers > 0 ? desc->n_kv_layers : 1;
	p->kv_pos_cap	   = xnew0(size_t, (size_t)n);
	p->kv_base_pos	   = xnew0(size_t, (size_t)n);
	for (int i = 0; i < n; i++)
		p->kv_pos_cap[i] = (desc->layer_pos_cap && desc->layer_pos_cap[i] > 0)
							   ? (size_t)desc->layer_pos_cap[i]
							   : (size_t)desc->n_ctx;
	p->kv_n_layers = n;

	size_t total_bytes = 0;
	if (has_layer_dims) {
		p->kv_layer_off = xnew0(size_t, (size_t)n + 1);
		for (int i = 0; i < n; i++) {
			p->kv_layer_off[i] = total_bytes;
			total_bytes += cpu_kv_layer_bytes(desc->kv_quant, (size_t)desc->layer_n_kv_heads[i],
											  p->kv_pos_cap[i], (size_t)desc->layer_head_dim[i]);
		}
		p->kv_layer_off[n] = total_bytes;
	} else {
		total_bytes = cpu_kv_layer_bytes(desc->kv_quant, (size_t)desc->n_kv_heads,
										 cpu_kv_uniform_rows(p, desc), (size_t)desc->head_dim) *
					  (size_t)n;
	}

	p->kv_k_bytes	= total_bytes;
	k_out->handle	= xmalloc_huge(total_bytes);
	k_out->size		= total_bytes;
	k_out->host_ptr = NULL;
	k_out->owner	= self;
	v_out->handle	= xmalloc_huge(total_bytes);
	v_out->size		= total_bytes;
	v_out->host_ptr = NULL;
	v_out->owner	= self;

	prefault(k_out->handle, total_bytes);
	prefault(v_out->handle, total_bytes);

	p->scores_want = (size_t)desc->n_ctx;

	return OK;
}

static void cpu_kv_put_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_kv_put_batch_job *j = ctx;

	for (int idx = begin; idx < end; idx++) {
		int			 row = idx / j->n_active;
		int			 kvh = idx % j->n_active;
		const float *kf	 = j->kf_base + (size_t)row * j->in_row_stride + (size_t)kvh * j->head_dim;
		const float *vf	 = j->vf_base + (size_t)row * j->in_row_stride + (size_t)kvh * j->head_dim;
		if (j->is_q80) {
			size_t off = j->layer_base + (size_t)kvh * j->kvh_stride +
						 (j->slot_start + (size_t)row) * j->blk_stride;
			cpu_kv_put_q8_0_head(j->kd_u8 + off, j->vd_u8 + off, kf, vf, j->head_dim);
		} else {
			size_t off = j->layer_base + (size_t)kvh * j->kvh_stride +
						 (j->slot_start + (size_t)row) * (size_t)j->head_dim;
			cpu_kv_put_f16_head(j->kd_u16 + off, j->vd_u16 + off, kf, vf, j->head_dim);
		}
	}
}

static cpu_kv_put_batch_job cpu_kv_put_prepare(backend *self, buffer *k, buffer *v, int layer,
											   int pos_start, const buffer *k_in,
											   const buffer *v_in, int in_row_stride,
											   int n_kv_heads, int head_dim, int n_ctx,
											   int n_kv_heads_active, int m) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	int		  is_q80   = (p->kv_quant == KV_QUANT_Q8_0);
	size_t	  rows	   = cpu_kv_layer_rows(p, layer, n_ctx);
	size_t	  blk_stride =
		is_q80 ? (((size_t)head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK * KV_Q8_0_BLOCK_BYTES)
			   : ((size_t)head_dim * sizeof(uint16_t));
	size_t layer_base = cpu_kv_layer_base(
		p, layer, (size_t)n_kv_heads * rows * (is_q80 ? blk_stride : (size_t)head_dim),
		is_q80 ? 1 : sizeof(uint16_t));

	size_t last_slot = cpu_kv_put_slot(
		p, layer, pos_start + m - 1, n_ctx, is_q80 ? (void *)k->handle : (void *)cpu_f32(k),
		is_q80 ? (void *)v->handle : (void *)cpu_f32(v),
		is_q80 ? layer_base : layer_base * sizeof(uint16_t),
		is_q80 ? rows * blk_stride : rows * (size_t)head_dim * sizeof(uint16_t), blk_stride,
		n_active);
	size_t slot_start = last_slot >= (size_t)(m - 1) ? last_slot - (size_t)(m - 1) : 0;

	cpu_kv_put_batch_job job = {.kf_base	= cpu_cf32(k_in),
								.vf_base	= cpu_cf32(v_in),
								.kd_u8		= (uint8_t *)k->handle,
								.vd_u8		= (uint8_t *)v->handle,
								.kd_u16		= (uint16_t *)cpu_bytes(k),
								.vd_u16		= (uint16_t *)cpu_bytes(v),
								.layer_base = layer_base,
								.blk_stride = blk_stride,
								.kvh_stride = is_q80 ? rows * blk_stride : rows * (size_t)head_dim,
								.slot_start = slot_start,
								.in_row_stride = in_row_stride,
								.head_dim	   = head_dim,
								.n_active	   = n_active,
								.is_q80		   = is_q80};

	return job;
}

status_code cpu_kv_put(backend *self, buffer *k, buffer *v, int layer, int pos, const buffer *k_in,
					   const buffer *v_in, int n_kv_heads, int head_dim, int n_ctx,
					   int n_kv_heads_active) {
	cpu_kv_put_batch_job job =
		cpu_kv_put_prepare(self, k, v, layer, pos, k_in, v_in, n_kv_heads * head_dim, n_kv_heads,
						   head_dim, n_ctx, n_kv_heads_active, 1);
	cpu_kv_put_batch_chunk(0, job.n_active, -1, &job);
	return OK;
}

status_code cpu_kv_put_batch(backend *self, buffer *k, buffer *v, int layer, int pos_start,
							 const buffer *k_in, const buffer *v_in, int in_row_stride,
							 int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active,
							 int m) {
	int n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	int total	 = m * n_active;
	if (total <= 0)
		return OK;
	cpu_priv			*p = self->priv;
	cpu_kv_put_batch_job job =
		cpu_kv_put_prepare(self, k, v, layer, pos_start, k_in, v_in, in_row_stride, n_kv_heads,
						   head_dim, n_ctx, n_kv_heads_active, m);
	if (p->pool && total >= 2) {
		tpool_parallel_for(p->pool, total, 1, cpu_kv_put_batch_chunk, &job);
		return OK;
	}
	cpu_kv_put_batch_chunk(0, total, -1, &job);
	return OK;
}

static status_code cpu_kv_range_copy(backend *self, const buffer *k, const buffer *v, int layer,
									 int pos_start, int n_rows, int n_kv_heads, int head_dim,
									 int n_ctx, int n_kv_heads_active, void *k_host, void *v_host,
									 const void *k_src, const void *v_src) {
	cpu_priv *p			= self->priv;
	int		  n_active	= n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	size_t	  rows		= cpu_kv_layer_rows(p, layer, n_ctx);
	bool	  compacted = rows < (size_t)n_ctx;
	if (compacted && !p->kv_base_pos)
		return ERR_UNSUPPORTED;

	size_t row_bytes  = kv_row_bytes(p->kv_quant, head_dim);
	size_t kvh_stride = rows * row_bytes;
	size_t layer_base = cpu_kv_layer_base(p, layer, (size_t)n_kv_heads * kvh_stride, 1);
	size_t span		  = (size_t)n_rows * row_bytes;
	if (compacted && k_src)
		cpu_kv_put_slot(p, layer, pos_start + n_rows - 1, n_ctx, k->handle, v->handle, layer_base,
						kvh_stride, row_bytes, n_active);
	size_t base_pos = compacted ? p->kv_base_pos[layer] : 0;

	for (int kvh = 0; kvh < n_active; kvh++) {
		size_t head_off = layer_base + (size_t)kvh * kvh_stride;
		size_t host_off = (size_t)kvh * span;
		if (!compacted) {
			size_t cache_off = head_off + (size_t)pos_start * row_bytes;
			if (k_src) {
				memcpy((uint8_t *)k->handle + cache_off, (const uint8_t *)k_src + host_off, span);
				memcpy((uint8_t *)v->handle + cache_off, (const uint8_t *)v_src + host_off, span);
				continue;
			}
			memcpy((uint8_t *)k_host + host_off, (const uint8_t *)k->handle + cache_off, span);
			memcpy((uint8_t *)v_host + host_off, (const uint8_t *)v->handle + cache_off, span);
			continue;
		}
		for (int t = 0; t < n_rows; t++) {
			size_t pos		= (size_t)pos_start + (size_t)t;
			size_t row_host = host_off + (size_t)t * row_bytes;
			bool   present	= pos >= base_pos && pos - base_pos < rows;
			size_t row_off	= head_off + (pos - base_pos) * row_bytes;
			if (k_src) {
				if (!present)
					continue;
				memcpy((uint8_t *)k->handle + row_off, (const uint8_t *)k_src + row_host,
					   row_bytes);
				memcpy((uint8_t *)v->handle + row_off, (const uint8_t *)v_src + row_host,
					   row_bytes);
				continue;
			}
			if (!present) {
				memset((uint8_t *)k_host + row_host, 0, row_bytes);
				memset((uint8_t *)v_host + row_host, 0, row_bytes);
				continue;
			}
			memcpy((uint8_t *)k_host + row_host, (const uint8_t *)k->handle + row_off, row_bytes);
			memcpy((uint8_t *)v_host + row_host, (const uint8_t *)v->handle + row_off, row_bytes);
		}
	}
	return OK;
}

status_code cpu_kv_export(backend *self, const buffer *k, const buffer *v, int layer, int pos_start,
						  int n_rows, int n_kv_heads, int head_dim, int n_ctx,
						  int n_kv_heads_active, void *k_dst, void *v_dst) {
	return cpu_kv_range_copy(self, k, v, layer, pos_start, n_rows, n_kv_heads, head_dim, n_ctx,
							 n_kv_heads_active, k_dst, v_dst, NULL, NULL);
}

status_code cpu_kv_import(backend *self, buffer *k, buffer *v, int layer, int pos_start, int n_rows,
						  int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active,
						  const void *k_src, const void *v_src) {
	return cpu_kv_range_copy(self, k, v, layer, pos_start, n_rows, n_kv_heads, head_dim, n_ctx,
							 n_kv_heads_active, NULL, NULL, k_src, v_src);
}

void cpu_synchronize(backend *self) {
	UNUSED(self);
}

status_code cpu_embd_lookup(backend *self, const buffer *tok_embd, uint32_t tok_embd_type,
							int token, int dim, buffer *x_out) {
	UNUSED(self);
	size_t		   row_stride = ggml_row_size(tok_embd_type, dim);
	const uint8_t *embd		  = cpu_bytes(tok_embd) + ((size_t)token * row_stride);
	float		  *dst		  = cpu_f32(x_out);
	if (repack_supported(tok_embd_type))
		return repack_row_f32(NULL, dequant_dispatch_blocks, tok_embd_type, cpu_bytes(tok_embd),
							  token, dim, dst);
	dequant_row_dispatch(tok_embd_type, embd, dim, dst);
	return OK;
}

static void cpu_kv_load_head(const uint8_t *src, int q8, int head_dim, float *dst) {
	if (!q8) {
		const uint16_t *h = (const uint16_t *)src;
		for (int i = 0; i < head_dim; i++)
			dst[i] = f16_to_f32(h[i]);
		return;
	}
	int n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	for (int b = 0; b < n_blocks; b++) {
		const uint8_t *blk = src + (size_t)b * KV_Q8_0_BLOCK_BYTES;
		uint16_t	   d16;
		memcpy(&d16, blk, sizeof(d16));
		float d	   = f16_to_f32(d16);
		int	  base = b * KV_Q8_0_BLOCK;
		int	  n	   = head_dim - base < KV_Q8_0_BLOCK ? head_dim - base : KV_Q8_0_BLOCK;
		for (int j = 0; j < n; j++)
			dst[base + j] = d * (float)(int8_t)blk[2 + j];
	}
}

static void cpu_kv_rotate_head(float *head, int head_dim, int neox, const float *cos_row,
							   const float *sin_row) {
	int half = head_dim / 2;
	for (int j = 0; j < half; j++) {
		int	  i0 = neox ? j : 2 * j;
		int	  i1 = neox ? j + half : 2 * j + 1;
		float a	 = head[i0];
		float b	 = head[i1];
		head[i0] = a * cos_row[j] - b * sin_row[j];
		head[i1] = a * sin_row[j] + b * cos_row[j];
	}
}

status_code cpu_kv_shift(backend *self, buffer *k, buffer *v, int layer,
						 const kv_shift_chunk *chunks, int n_chunks, const float *cos_tbl,
						 const float *sin_tbl, int n_kv_heads, int head_dim, int n_ctx,
						 int n_kv_heads_active) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	int		  half	   = head_dim / 2;
	int		  q8	   = p->kv_quant == KV_QUANT_Q8_0;
	if (n_chunks <= 0 || n_active <= 0 || half <= 0)
		return OK;

	size_t row_bytes =
		q8 ? (((size_t)head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK) * KV_Q8_0_BLOCK_BYTES
		   : (size_t)head_dim * sizeof(uint16_t);
	size_t rows		  = cpu_kv_layer_rows(p, layer, n_ctx);
	size_t kvh_stride = rows * row_bytes;
	size_t layer_base = cpu_kv_layer_base(p, layer, (size_t)n_kv_heads * kvh_stride, 1);
	size_t base0	  = p->kv_base_pos ? p->kv_base_pos[layer] : 0;
	size_t total_rows = 0;
	for (int i = 0; i < n_chunks; i++) {
		if ((size_t)chunks[i].src_pos < base0 && (size_t)chunks[i].dst_pos >= base0)
			return ERR_UNSUPPORTED;
		total_rows += (size_t)chunks[i].n_rows;
	}

	size_t row_floats = (size_t)n_active * (size_t)head_dim;
	float *kt		  = xnew(float, total_rows *row_floats);
	float *vt		  = xnew(float, total_rows *row_floats);
	size_t r		  = 0;
	for (int i = 0; i < n_chunks; i++) {
		for (int t = 0; t < chunks[i].n_rows; t++, r++) {
			size_t src = (size_t)(chunks[i].src_pos + t);
			if (src < base0 || src - base0 >= rows)
				continue;
			size_t pos_off = (src - base0) * row_bytes;
			for (int kvh = 0; kvh < n_active; kvh++) {
				size_t off = layer_base + (size_t)kvh * kvh_stride + pos_off;
				float *kh  = kt + r * row_floats + (size_t)kvh * head_dim;
				float *vh  = vt + r * row_floats + (size_t)kvh * head_dim;
				cpu_kv_load_head((const uint8_t *)k->handle + off, q8, head_dim, kh);
				cpu_kv_load_head((const uint8_t *)v->handle + off, q8, head_dim, vh);
				cpu_kv_rotate_head(kh, head_dim, self->rope_neox, cos_tbl + (size_t)i * half,
								   sin_tbl + (size_t)i * half);
			}
		}
	}

	status_code st = OK;
	r			   = 0;
	for (int i = 0; i < n_chunks && st == OK; i++) {
		for (int t = 0; t < chunks[i].n_rows && st == OK; t++, r++) {
			size_t dst = (size_t)(chunks[i].dst_pos + t);
			if (p->kv_base_pos && dst < p->kv_base_pos[layer])
				continue;
			buffer k_row = buffer_host_view(self, kt + r * row_floats, row_floats * sizeof(float));
			buffer v_row = buffer_host_view(self, vt + r * row_floats, row_floats * sizeof(float));
			st = self->kv_put(self, k, v, layer, (int)dst, &k_row, &v_row, n_kv_heads, head_dim,
							  n_ctx, n_kv_heads_active);
		}
	}
	xfree(kt);
	xfree(vt);
	return st;
}

status_code cpu_kv_alloc_mla(backend *self, int n_layers, int n_ctx, int kv_lora, int qk_rope,
							 buffer *kv_out) {
	cpu_priv *p			= self->priv;
	size_t	  per_layer = (size_t)(kv_lora + qk_rope) * (size_t)n_ctx * sizeof(float);
	size_t	  total		= per_layer * (size_t)n_layers;
	kv_out->handle		= xmalloc_huge(total);
	kv_out->size		= total;
	kv_out->host_ptr	= NULL;
	kv_out->owner		= self;
	prefault(kv_out->handle, total);

	if (p) {
		size_t krot_need = (size_t)n_ctx * (size_t)qk_rope * sizeof(float);
		grow_buf_ensure(&p->mla_krot.buf, krot_need, 1);
	}

	return OK;
}

status_code cpu_kv_put_mla(backend *self, buffer *kv_cache, int layer, int pos,
						   const buffer *kv_a_in, const buffer *kv_a_norm_w, int kv_lora,
						   int qk_rope, int n_ctx, float eps) {
	UNUSED(self);
	int			 total_dim	  = kv_lora + qk_rope;
	const float *kv_a		  = cpu_cf32(kv_a_in);
	const float *norm_w		  = cpu_cf32(kv_a_norm_w);
	float		*cache_base	  = cpu_f32(kv_cache);
	size_t		 layer_stride = (size_t)total_dim * (size_t)n_ctx;
	float		*slot = cache_base + ((size_t)layer * layer_stride) + ((size_t)pos * total_dim);
	float		 ss	  = num_rms_scale(rmsnorm_sum_sq(kv_a, kv_lora), kv_lora, eps);
	for (int i = 0; i < kv_lora; i++)
		slot[i] = kv_a[i] * ss * norm_w[i];
	for (int i = 0; i < qk_rope; i++)
		slot[kv_lora + i] = kv_a[kv_lora + i];
	return OK;
}

tpool *cpu_get_pool(backend *self) {
	cpu_priv *p = self->priv;
	return p ? p->pool : NULL;
}

void cpu_kv_free(backend *self, buffer *k, buffer *v) {
	cpu_buffer_free(self, k);
	cpu_buffer_free(self, v);
}

REPACK_IDENTITY_ROWS(repack_iq2_xxs_identity, GGML_TYPE_IQ2_XXS)
REPACK_IDENTITY_ROWS(repack_iq2_s_identity, GGML_TYPE_IQ2_S)
REPACK_IDENTITY_ROWS(repack_iq3_xxs_identity, GGML_TYPE_IQ3_XXS)
REPACK_IDENTITY_ROWS(repack_iq4_xs_identity, GGML_TYPE_IQ4_XS)

REPACK_IDENTITY_ROWS(repack_q4_1_identity, GGML_TYPE_Q4_1)
REPACK_IDENTITY_ROWS(repack_q5_0_identity, GGML_TYPE_Q5_0)
REPACK_IDENTITY_ROWS(repack_q5_1_identity, GGML_TYPE_Q5_1)

status_code cpu_dequant_row(backend *self, uint32_t type, const void *src, int n_elems,
							float *dst) {
	UNUSED(self);
	dequant_row_dispatch(type, src, n_elems, dst);
	return OK;
}

status_code cpu_moe_activate(backend *self, const buffer *gate, const buffer *up, buffer *out,
							 int n, float gate_scale, float up_scale, int use_gelu) {
	UNUSED(self);
	if (use_gelu)
		moe_activate_gelu(cpu_f32(out), cpu_f32(gate), cpu_f32(up), n, gate_scale, up_scale);
	else
		moe_activate_silu(cpu_f32(out), cpu_f32(gate), cpu_f32(up), n, gate_scale, up_scale);
	return OK;
}

static status_code cpu_hc_init_buf(backend *self, const hc_init_desc *d) {
	hc_init_host_desc h = {d->dim, d->n_hc, buffer_f32(d->x), buffer_f32(d->hc)};
	return cpu_hc_init(self, &h);
}

static status_code cpu_hc_final_buf(backend *self, const hc_final_desc *d) {
	hc_final_host_desc h = {d->dim, d->n_hc, buffer_f32(d->hc), buffer_f32(d->x)};
	return cpu_hc_final(self, &h);
}

static _Thread_local float *cpu_default_ws;
static _Thread_local size_t cpu_default_ws_cap;

static float *cpu_default_ws_get(size_t n) {
	if (!cpu_default_ws || cpu_default_ws_cap < n) {
		cpu_default_ws	   = xrealloc(cpu_default_ws, n * sizeof(float));
		cpu_default_ws_cap = n;
		tlocal_register((void **)&cpu_default_ws);
	}
	return cpu_default_ws;
}

static status_code cpu_hc_pre_buf(backend *self, const hc_pre_desc *d) {
	float			*ws = d->ws ? d->ws : cpu_default_ws_get(hc_pre_ws_floats(d));
	hc_pre_host_desc h	= {.dim			   = d->dim,
						   .n_hc		   = d->n_hc,
						   .sinkhorn_iters = d->sinkhorn_iters,
						   .norm_eps	   = d->norm_eps,
						   .eps			   = d->eps,
						   .stream		   = buffer_f32(d->stream),
						   .fn			   = d->fn,
						   .base		   = buffer_f32(d->base),
						   .scale		   = buffer_f32(d->scale),
						   .x			   = buffer_f32(d->x),
						   .coef		   = buffer_f32(d->coef),
						   .ws			   = ws};
	status_code		 st = cpu_hc_pre(self, &h);
	return st;
}

static status_code cpu_hc_post_buf(backend *self, const hc_post_desc *d) {
	const size_t	  n	   = (size_t)d->n_hc * d->dim;
	float			 *cur  = buffer_f32(d->hc);
	float			 *next = cpu_default_ws_get(n);
	hc_post_host_desc h	   = {d->dim, d->n_hc, buffer_f32(d->sub), buffer_f32(d->coef), cur, next};
	status_code		  st   = cpu_hc_post(self, &h);
	if (st == OK)
		memcpy(cur, next, n * sizeof(float));
	return st;
}

static status_code cpu_kda_buf(backend *self, const kda_desc *d) {
	const size_t D	   = (size_t)d->n_heads * d->head_dim;
	float		*conv  = buffer_f32(d->conv_state);
	float		*state = buffer_f32(d->state);
	if (d->reset) {
		memset(conv, 0, 3 * D * (size_t)(d->conv_kernel - 1) * sizeof(float));
		memset(state, 0, (size_t)d->n_heads * d->head_dim * d->head_dim * sizeof(float));
	}
	float		 *ws = d->ws ? d->ws : cpu_default_ws_get(kda_ws_floats(d));
	kda_host_desc h	 = {.dim			  = d->dim,
						.n_heads		  = d->n_heads,
						.head_dim		  = d->head_dim,
						.conv_kernel	  = d->conv_kernel,
						.gate_lower_bound = d->gate_lower_bound,
						.norm_eps		  = d->norm_eps,
						.x				  = buffer_f32(d->x),
						.wq				  = d->wq,
						.wk				  = d->wk,
						.wv				  = d->wv,
						.wo				  = d->wo,
						.f_a			  = d->f_a,
						.f_b			  = d->f_b,
						.g_a			  = d->g_a,
						.g_b			  = d->g_b,
						.beta			  = d->beta,
						.conv_q			  = buffer_f32(d->conv_q),
						.conv_k			  = buffer_f32(d->conv_k),
						.conv_v			  = buffer_f32(d->conv_v),
						.dt_bias		  = buffer_f32(d->dt_bias),
						.ssm_a			  = buffer_f32(d->ssm_a),
						.out_norm		  = buffer_f32(d->out_norm),
						.conv_state		  = conv,
						.state			  = state,
						.out			  = buffer_f32(d->out),
						.ws				  = ws};
	status_code	  st = cpu_kda(self, &h);
	return st;
}

static status_code cpu_mla_absorbed_buf(backend *self, const mla_absorbed_desc *d) {
	float				  *ws = d->ws ? d->ws : cpu_default_ws_get(mla_absorbed_ws_floats(d));
	mla_absorbed_host_desc h  = {.dim		   = d->dim,
								 .n_heads	   = d->n_heads,
								 .kv_lora	   = d->kv_lora,
								 .qk_head	   = d->qk_head,
								 .v_head	   = d->v_head,
								 .q_lora	   = d->q_lora,
								 .pos		   = d->pos,
								 .n_threads	   = d->n_threads,
								 .norm_eps	   = d->norm_eps,
								 .x			   = buffer_f32(d->x),
								 .q_a		   = d->q_a,
								 .q_b		   = d->q_b,
								 .kv_a		   = d->kv_a,
								 .wo		   = d->wo,
								 .q_a_norm	   = buffer_f32(d->q_a_norm),
								 .kv_a_norm	   = buffer_f32(d->kv_a_norm),
								 .k_b		   = buffer_f32(d->k_b),
								 .v_b		   = buffer_f32(d->v_b),
								 .k_b_type	   = d->k_b_type,
								 .v_b_type	   = d->v_b_type,
								 .latent_cache = buffer_f32(d->latent_cache),
								 .out		   = buffer_f32(d->out),
								 .ws		   = ws};
	status_code			   st = cpu_mla_absorbed(self, &h);
	return st;
}

static void cpu_bw_read_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_bw_job *j	  = ctx;
	int			n	  = end - begin;
	int			s	  = j->streams;
	uint64_t	total = 0;
	if (s <= 1) {
		for (int i = begin; i < end; i++)
			total += j->p[i];
	} else {
		if (s > 8)
			s = 8;
		int		 per	= n / s;
		uint64_t acc[8] = {0};
		for (int i = 0; i < per; i++)
			for (int k = 0; k < s; k++)
				acc[k] += j->p[begin + (size_t)k * (size_t)per + i];
		for (int k = 0; k < s; k++)
			total += acc[k];
		for (int i = begin + per * s; i < end; i++)
			total += j->p[i];
	}
	atomic_fetch_add_explicit(&j->sum, total, memory_order_relaxed);
}

static uint64_t cpu_bw_now_ns(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static double cpu_bw_read_once(backend *self, const void *buf, size_t bytes, int streams) {
	cpu_priv  *p   = self->priv;
	int		   n   = (int)(bytes / sizeof(uint64_t));
	cpu_bw_job job = {.p = buf, .streams = streams, .sum = 0};
	uint64_t   t0  = cpu_bw_now_ns();
	if (p->pool)
		tpool_parallel_for(p->pool, n, 8192, cpu_bw_read_chunk, &job);
	else
		cpu_bw_read_chunk(0, n, 0, &job);
	uint64_t dt = cpu_bw_now_ns() - t0;
	return dt > 0 ? (double)bytes * 1e9 / (double)dt : 0.0;
}

status_code cpu_mem_bandwidth_probe(backend *self, double *bytes_per_sec) {
	if (!bytes_per_sec)
		return ERR_INVALID_ARG;

	size_t bytes = (size_t)64 << 20;
	void  *buf	 = NULL;
	while (bytes >= ((size_t)8 << 20)) {
		buf = xmalloc_aligned(bytes, 64);
		if (buf)
			break;
		bytes /= 2;
	}
	if (!buf)
		return ERR_UNSUPPORTED;

	memset(buf, 0xA5, bytes);
	double			 best		= 0.0;
	static const int patterns[] = {1, 4};
	for (size_t pi = 0; pi < sizeof(patterns) / sizeof(patterns[0]); pi++)
		for (int i = 0; i < 3; i++) {
			double bw = cpu_bw_read_once(self, buf, bytes, patterns[pi]);
			if (bw > best)
				best = bw;
		}
	xfree(buf);
	if (best <= 0.0)
		return ERR_UNSUPPORTED;
	*bytes_per_sec = best;
	return OK;
}

status_code cpu_backend_fill(backend *out, status_code (*init)(backend *, int)) {
	out->mem.access						 = BACKEND_MEM_HOST_PTR;
	out->mem.alloc						 = BACKEND_MEM_HOST_PTR | BACKEND_MEM_NATIVE;
	out->mem.host_map					 = 1;
	out->probe							 = cpu_probe;
	out->init							 = init;
	out->free							 = cpu_free;
	out->buffer_alloc_weight			 = cpu_buffer_alloc_weight;
	out->buffer_alloc_scratch			 = cpu_buffer_alloc_scratch;
	out->buffer_alloc_shared			 = cpu_buffer_alloc_shared;
	out->buffer_view_shared				 = cpu_buffer_view_shared;
	out->buffer_free					 = cpu_buffer_free;
	out->copy_buffer					 = cpu_copy_buffer;
	out->buffer_read_f32				 = cpu_buffer_read_f32;
	out->buffer_write_f32				 = cpu_buffer_write_f32;
	out->kv_alloc						 = cpu_kv_alloc;
	out->kv_put							 = cpu_kv_put;
	out->kv_put_batch					 = cpu_kv_put_batch;
	out->kv_shift						 = cpu_kv_shift;
	out->kv_export						 = cpu_kv_export;
	out->kv_import						 = cpu_kv_import;
	out->embd_lookup					 = cpu_embd_lookup;
	out->rmsnorm						 = cpu_rmsnorm;
	out->matmul							 = cpu_matmul;
	out->matmul_residual				 = cpu_matmul_residual;
	out->matmul_batch					 = cpu_matmul_batch;
	out->matmul_multi					 = cpu_matmul_multi;
	out->matmul_independent				 = cpu_matmul_independent;
	out->matmul_multi_batch				 = cpu_matmul_multi_batch;
	out->matmul_qonly					 = cpu_matmul_qonly;
	out->prequantize_x					 = cpu_prequantize_x;
	out->rope							 = cpu_rope;
	out->rope_qk						 = cpu_rope_qk;
	out->rope_ext						 = cpu_rope_ext;
	out->rope_ext_batch					 = cpu_rope_ext_batch;
	out->attention						 = cpu_attention;
	out->attention_swa					 = cpu_attention_swa;
	out->add_inplace					 = cpu_add_inplace;
	out->ffn_activate					 = cpu_ffn_activate;
	out->ffn_activate_ex				 = cpu_ffn_activate_ex;
	out->rmsnorm_per_head				 = cpu_rmsnorm_per_head;
	out->rmsnorm_per_head_batch			 = cpu_rmsnorm_per_head_batch;
	out->rmsnorm_noweight_batch			 = cpu_rmsnorm_noweight_batch;
	out->rmsnorm_noweight_per_head_batch = cpu_rmsnorm_noweight_per_head_batch;
	out->rmsnorm_noweight				 = cpu_rmsnorm_noweight;
	out->rmsnorm_noweight_per_head		 = cpu_rmsnorm_noweight_per_head;
	out->argmax							 = cpu_argmax;
	out->gated_delta_net				 = cpu_gated_delta_net;
	out->shortconv						 = cpu_shortconv;
	out->repack_plan					 = repack_plan;
	out->repack_weight					 = repack_weight;
	out->dequant_row					 = cpu_dequant_row;
	out->mem_bandwidth_probe			 = cpu_mem_bandwidth_probe;
	out->moe_activate					 = cpu_moe_activate;
	out->synchronize					 = cpu_synchronize;
	out->attention_mla					 = cpu_attention_mla;
	out->kv_alloc_mla					 = cpu_kv_alloc_mla;
	out->kv_put_mla						 = cpu_kv_put_mla;
	out->get_pool						 = cpu_get_pool;
	out->bind_phase						 = cpu_bind_phase;
	out->release_thread					 = cpu_release_thread;
	out->device_count					 = cpu_device_count;
	out->matmul_thread_local			 = cpu_matmul_thread_local;
	out->mem_available					 = cpu_mem_available;
	out->mem_total						 = cpu_mem_total;
	out->cpu_info						 = cpu_info;
	out->rmsnorm_batch					 = cpu_rmsnorm_batch;
	out->rmsnorm_matmul_batch			 = cpu_rmsnorm_matmul_batch;
	out->add_batch						 = cpu_add_batch;
	out->layernorm_modulate				 = cpu_layernorm_modulate;
	out->gated_add						 = cpu_gated_add;
	out->add_bias						 = cpu_add_bias;
	out->activate						 = cpu_activate;
	out->rope_table						 = cpu_rope_table;
	out->attention_dense				 = cpu_attention_dense;
	out->im2col3x3						 = cpu_im2col3x3;
	out->upsample_shortcut_add			 = cpu_upsample_shortcut_add;
	out->ffn_activate_batch				 = cpu_ffn_activate_batch;
	out->ffn_activate_fused_batch		 = cpu_ffn_activate_fused_batch;
	out->rope_batch						 = cpu_rope_batch;
	out->rope_qk_batch					 = cpu_rope_qk_batch;
	out->attention_full_batch			 = cpu_attention_full_batch;
	out->attention_selected_batch		 = cpu_attention_selected_batch;
	out->attention_batch				 = cpu_attention_batch;
	out->attention_swa_batch			 = cpu_attention_swa_batch;
	out->rmsnorm_add					 = cpu_rmsnorm_add;
	out->rmsnorm_add_batch				 = cpu_rmsnorm_add_batch;
	out->rmsnorm_add_norm_batch			 = cpu_rmsnorm_add_norm_batch;
	out->rmsnorm_preadd_batch			 = cpu_rmsnorm_preadd_batch;
	out->scale_inplace					 = cpu_scale_inplace;
	out->softcap						 = cpu_softcap;
	out->split_qgate					 = cpu_split_qgate;
	out->attn_output_gate				 = cpu_attn_output_gate;
	out->partial_rope_qk				 = cpu_partial_rope_qk;
	out->ple_combine					 = cpu_ple_combine;
	out->matmul_ffn_down				 = cpu_matmul_ffn_down;
	out->matmul_ffn_down_batch			 = cpu_matmul_ffn_down_batch;
	out->matmul_ffn_down_fused_batch	 = cpu_matmul_ffn_down_fused_batch;
	out->kv_free						 = cpu_kv_free;
	out->hc_init						 = cpu_hc_init_buf;
	out->hc_pre							 = cpu_hc_pre_buf;
	out->hc_post						 = cpu_hc_post_buf;
	out->hc_final						 = cpu_hc_final_buf;
	out->kda							 = cpu_kda_buf;
	out->mla_absorbed					 = cpu_mla_absorbed_buf;
	return OK;
}

void cpu_mla_head_canonical(const cpu_mla_head_args *a, float *out_h) {
	float q_h[HEAD_DIM_MAX];
	float q_absorbed[HEAD_DIM_MAX];
	float VKQ_latent[HEAD_DIM_MAX];

	memcpy(q_h, a->q_src, (size_t)a->qk_head * sizeof(float));
	int half_rope = a->qk_rope / 2;
	for (int k = 0; k < half_rope; k++) {
		float c						  = a->rope_cos[k];
		float s						  = a->rope_sin[k];
		float x						  = q_h[a->qk_nope + (2 * k)];
		float y						  = q_h[a->qk_nope + (2 * k) + 1];
		q_h[a->qk_nope + (2 * k)]	  = fmaf(x, c, -(y * s));
		q_h[a->qk_nope + (2 * k) + 1] = fmaf(x, s, y * c);
	}

	for (int i = 0; i < a->kv_lora; i++)
		q_absorbed[i] = dot_f32(a->k_b_h + ((size_t)i * a->qk_nope), q_h, a->qk_nope);
	const float *q_rope_part = q_h + a->qk_nope;

	float M = -INFINITY;
	float S = 0.0f;
	memset(VKQ_latent, 0, (size_t)a->kv_lora * sizeof(float));
	for (uint32_t t = 0; t < a->n_pos; t++) {
		const float *latent	  = a->layer_c + ((size_t)t * a->total_dim);
		const float *k_pe_rot = a->k_pe_rot_all + ((size_t)t * a->qk_rope);

		float score =
			(dot_f32(latent, q_absorbed, a->kv_lora) + dot_f32(q_rope_part, k_pe_rot, a->qk_rope)) *
			a->scale;

		float ms = 1.0f;
		float vs = 1.0f;
		if (score > M) {
			float M_old = M;
			M			= score;
			ms			= num_expf(M_old - M);
			for (int i = 0; i < a->kv_lora; i++)
				VKQ_latent[i] *= ms;
		} else {
			vs = num_expf(score - M);
		}
		for (int i = 0; i < a->kv_lora; i++)
			VKQ_latent[i] = fmaf(latent[i], vs, VKQ_latent[i]);
		S = fmaf(S, ms, vs);
	}

	float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
	for (int d = 0; d < a->v_head; d++)
		out_h[d] = dot_f32(a->v_b_h + ((size_t)d * a->kv_lora), VKQ_latent, a->kv_lora) * S_inv;
}

void cpu_l2_normalize_heads(float *x, int n_heads, int head_dim) {
	for (int h = 0; h < n_heads; h++) {
		float *v   = x + (size_t)h * head_dim;
		float  inv = 1.0f / sqrtf(dot_f32(v, v, head_dim) + KDA_L2_EPS_CANON);
		for (int i = 0; i < head_dim; i++)
			v[i] *= inv;
	}
}

void cpu_causal_conv_silu(float *state, const float *w, float *x, int channels, int kernel) {
	const int hist = kernel - 1;
	for (int c = 0; c < channels; c++) {
		float		*h	 = state + (size_t)c * hist;
		const float *wc	 = w + (size_t)c * kernel;
		float		 sum = x[c] * wc[kernel - 1];
		for (int k = 0; k < hist; k++)
			sum = fmaf(h[k], wc[k], sum);
		memmove(h, h + 1, (size_t)(hist - 1) * sizeof(float));
		h[hist - 1] = x[c];
		x[c]		= num_silu(sum);
	}
}

void cpu_kda_gates(float *g, float *beta, const float *dt_bias, const float *ssm_a, int n_heads,
				   int head_dim, float lower_bound) {
	for (int h = 0; h < n_heads; h++) {
		for (int i = 0; i < head_dim; i++) {
			int	  idx = h * head_dim + i;
			float t	  = g[idx] + dt_bias[idx];
			if (lower_bound > -INFINITY) {
				g[idx] = lower_bound * num_sigmoidf(-(t * ssm_a[h]));
			} else {
				float sp = t > 20.0f ? t : log1pf(num_expf(t));
				g[idx]	 = sp * ssm_a[h];
			}
		}
		beta[h] = num_sigmoidf(beta[h]);
	}
}

void cpu_kda_heads_range(float *state, const float *q, const float *k, const float *v,
						 const float *g, const float *beta, float *out, int S, int begin, int end) {
	const float scale = 1.0f / sqrtf((float)S);
	float		delta[512];
	float		decay[512];
	for (int h = begin; h < end; h++) {
		float		*M	= state + (size_t)h * S * S;
		const float *qh = q + (size_t)h * S;
		const float *kh = k + (size_t)h * S;
		const float *vh = v + (size_t)h * S;
		const float *gh = g + (size_t)h * S;
		float		*oh = out + (size_t)h * S;
		float		 b	= beta[h];
		for (int i = 0; i < S; i++)
			decay[i] = num_expf(gh[i]);
		for (int r = 0; r < S; r++) {
			float *row = M + (size_t)r * S;
			for (int i = 0; i < S; i++)
				row[i] *= decay[i];
			delta[r] = (vh[r] - dot_f32(row, kh, S)) * b;
		}
		for (int r = 0; r < S; r++) {
			float *row = M + (size_t)r * S;
			for (int i = 0; i < S; i++)
				row[i] = fmaf(delta[r], kh[i], row[i]);
			oh[r] = dot_f32(row, qh, S) * scale;
		}
	}
}

const float *cpu_mla_head_weight(const void *weights, uint32_t type, int h, int len, int slot) {
	if (type == GGML_TYPE_F32)
		return (const float *)weights + (size_t)h * len;
	static _Thread_local float *rows[2];
	static _Thread_local int	caps[2];
	if (!rows[slot] || caps[slot] < len) {
		float *grown = xrealloc(rows[slot], (size_t)len * sizeof(float));
		if (!rows[slot])
			tlocal_register((void **)&rows[slot]);
		rows[slot] = grown;
		caps[slot] = len;
	}
	dequant_row_dispatch(type, (const uint8_t *)weights + (size_t)h * ggml_row_size(type, len), len,
						 rows[slot]);
	return rows[slot];
}

static void mla_absorb_query(const mla_job *j, int h) {
	const mla_absorbed_host_desc *d = j->d;
	const int					  R = d->kv_lora, qk = d->qk_head;
	const float					 *kb = cpu_mla_head_weight(d->k_b, d->k_b_type, h, R * qk, 0);
	const float					 *qh = j->q + (size_t)h * qk;
	for (int r = 0; r < R; r++)
		j->q_abs[(size_t)h * R + r] = dot_f32(kb + (size_t)r * qk, qh, qk);
}

static void mla_abs_block(const mla_job *j, int h0, int n, float *sc, float *lat) {
	const mla_absorbed_host_desc *d = j->d;
	const int					  R = d->kv_lora, vh = d->v_head;
	const int					  n_pos = d->pos + 1;
	const float					  scale = 1.0f / sqrtf((float)d->qk_head);
	float						  mx[MLA_ABS_HEAD_BLOCK], sum[MLA_ABS_HEAD_BLOCK];
	for (int i = 0; i < n; i++)
		mx[i] = -INFINITY;
	for (int t = 0; t < n_pos; t++) {
		const float *kv = d->latent_cache + (size_t)t * R;
		for (int i = 0; i < n; i++) {
			const float score		  = dot_f32(j->q_abs + (size_t)(h0 + i) * R, kv, R) * scale;
			sc[(size_t)i * n_pos + t] = score;
			mx[i]					  = fmaxf(mx[i], score);
		}
	}
	for (int i = 0; i < n; i++) {
		float *weights = sc + (size_t)i * n_pos;
		sum[i]		   = 0.0f;
		for (int t = 0; t < n_pos; t++) {
			weights[t] = num_expf(weights[t] - mx[i]);
			sum[i] += weights[t];
		}
	}
	memset(lat, 0, (size_t)n * R * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const float *kv = d->latent_cache + (size_t)t * R;
		for (int i = 0; i < n; i++) {
			float	   *head_lat = lat + (size_t)i * R;
			const float p		 = sc[(size_t)i * n_pos + t] / sum[i];
			for (int r = 0; r < R; r++)
				head_lat[r] = fmaf(kv[r], p, head_lat[r]);
		}
	}
	for (int i = 0; i < n; i++) {
		const float *vb = cpu_mla_head_weight(d->v_b, d->v_b_type, h0 + i, vh * R, 1);
		float		*o	= j->out + (size_t)(h0 + i) * vh;
		for (int v = 0; v < vh; v++)
			o[v] = dot_f32(vb + (size_t)v * R, lat + (size_t)i * R, R);
	}
}

double rmsnorm_sum_sq(const float *x, int n) {
	double sum = 0.0;
	for (int i = 0; i < n; i++)
		sum += (double)(x[i] * x[i]);
	return sum;
}

float num_gelu_table[1u << 16];

__attribute__((constructor)) static void num_gelu_table_init(void) {
	for (uint32_t i = 0; i < (1u << 16); i++) {
		float x		= num_f16_to_f32((uint16_t)i);
		float inner = fmaf(0.044715f * x, x, 1.0f);
		float y		= 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * inner));
		num_gelu_table[i] = num_f16_to_f32(num_f32_to_f16(y));
	}
}

status_code cpu_rmsnorm(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
						float eps) {
	return cpu_rmsnorm_batch(self, x, w, y, n, eps, 1);
}

static void cpu_rmsnorm_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_batch_job *j = ctx;
	for (int row = begin; row < end; row++)
		rmsnorm(j->x + ((size_t)row * j->n), j->w, j->y + ((size_t)row * j->n), j->n, j->eps);
}

status_code cpu_rmsnorm_batch(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
							  float eps, int m) {
	cpu_priv			 *p	  = self->priv;
	cpu_rmsnorm_batch_job job = {
		.x = cpu_f32(x), .w = cpu_f32(w), .y = cpu_f32(y), .n = n, .eps = eps};
	cpu_run_batch(p->pool, m, cpu_rmsnorm_batch_chunk, &job);
	return OK;
}

typedef struct {
	const float *x;
	const float *w;
	uint8_t		*xq;
	size_t		 stride;
	int			 k;
	int			 m;
	float		 eps;
	int			 q8_class;
} cpu_rmsnorm_quant_job;

static void cpu_rmsnorm_quant_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_quant_job	   *j = ctx;
	static _Thread_local float *row;
	static _Thread_local size_t row_cap;
	if (!row || row_cap < (size_t)j->k) {
		row = xrealloc(row, (size_t)j->k * sizeof(float));
		tlocal_register((void **)&row);
		row_cap = (size_t)j->k;
	}
	for (int i = begin; i < end; i++) {
		rmsnorm(j->x + (size_t)i * j->k, j->w, row, j->k, j->eps);
		cpu_quantize_class(row, j->xq + (size_t)i * j->stride, j->k, j->q8_class);
	}
}

status_code cpu_rmsnorm_matmul_batch(backend *self, const buffer *x, const buffer *norm_w,
									 buffer *tmp, const buffer **w, const uint32_t *w_types,
									 buffer **y, const int *n_list, int n_matmuls, int n, int k,
									 float eps, int m) {
	UNUSED(tmp);
	cpu_priv *p = self->priv;
	if (m <= 0 || n_matmuls < 1 || n_matmuls > CPU_MATMUL_MULTI_MAX || n != k)
		return ERR_INVALID_ARG;
	int q8_class = 0;
	for (int i = 0; i < n_matmuls; i++) {
		const quant_type_info *entry = matmul_kernel_lookup(w_types[i]);
		int					   c	 = matmul_kernel_q8_class(entry);
		if (!c || (q8_class && c != q8_class))
			return ERR_UNSUPPORTED;
		q8_class = c;
	}
	size_t stride = cpu_matmul_xq_row_stride(q8_class, k);
	quant_scratch_ensure(&p->qscratch, (size_t)m * stride);
	uint8_t				 *xq  = p->qscratch.q8_buf.p;
	cpu_rmsnorm_quant_job job = {.x		   = cpu_f32(x),
								 .w		   = cpu_f32(norm_w),
								 .xq	   = xq,
								 .stride   = stride,
								 .k		   = k,
								 .m		   = m,
								 .eps	   = eps,
								 .q8_class = q8_class};
	if (p->pool && m >= 2 * CPU_QUANTIZE_MIN_ROWS_PER_THREAD)
		tpool_parallel_for(p->pool, m, CPU_QUANTIZE_MIN_ROWS_PER_THREAD, cpu_rmsnorm_quant_chunk,
						   &job);
	else
		cpu_rmsnorm_quant_chunk(0, m, -1, &job);

	const void *w_ptr[CPU_MATMUL_MULTI_MAX];
	float	   *y_ptr[CPU_MATMUL_MULTI_MAX];
	for (int i = 0; i < n_matmuls; i++) {
		w_ptr[i] = cpu_f32(w[i]);
		y_ptr[i] = cpu_f32(y[i]);
	}
	return cpu_matmul_multi_prequant(self, w_ptr, w_types, xq, stride, y_ptr, n_list, k, n_matmuls,
									 m);
}

typedef struct {
	const float *x;
	const float *residual;
	const float *w;
	float		*y;
	int			 n;
	float		 eps;
} cpu_rmsnorm_preadd_job;

static void cpu_rmsnorm_preadd_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_preadd_job	   *j = ctx;
	static _Thread_local float *row;
	static _Thread_local size_t row_cap;
	if (!row || row_cap < (size_t)j->n) {
		row = xrealloc(row, (size_t)j->n * sizeof(float));
		tlocal_register((void **)&row);
		row_cap = (size_t)j->n;
	}
	for (int r = begin; r < end; r++) {
		const float *xr = j->x + (size_t)r * j->n;
		const float *rr = j->residual + (size_t)r * j->n;
		for (int i = 0; i < j->n; i++)
			row[i] = xr[i] + rr[i];
		rmsnorm(row, j->w, j->y + (size_t)r * j->n, j->n, j->eps);
	}
}

status_code cpu_rmsnorm_preadd_batch(backend *self, const buffer *x, const buffer *residual,
									 const buffer *w, buffer *y, int n, float eps, int m) {
	cpu_priv			  *p   = self->priv;
	cpu_rmsnorm_preadd_job job = {.x		= cpu_f32(x),
								  .residual = cpu_f32(residual),
								  .w		= cpu_f32(w),
								  .y		= cpu_f32(y),
								  .n		= n,
								  .eps		= eps};
	cpu_run_batch(p->pool, m, cpu_rmsnorm_preadd_chunk, &job);
	return OK;
}

typedef struct {
	const float *x;
	const float *w_add;
	const float *residual;
	float		*y_add;
	const float *w_norm;
	float		*y_norm;
	int			 n;
	float		 eps;
	float		 out_scale;
} cpu_rmsnorm_add_norm_job;

static void cpu_rmsnorm_add_norm_chunk(int begin, int end, int tid, void *ctx) {
	cpu_rmsnorm_add_norm_job *j = ctx;
	for (int row = begin; row < end; row++) {
		cpu_rmsnorm_add_batch_job add = {.x			= j->x + (size_t)row * j->n,
										 .w			= j->w_add,
										 .residual	= j->residual + (size_t)row * j->n,
										 .y			= j->y_add + (size_t)row * j->n,
										 .n			= j->n,
										 .eps		= j->eps,
										 .out_scale = j->out_scale};
		cpu_rmsnorm_add_batch_chunk(row, row + 1, tid, &add);
		rmsnorm(j->y_add + (size_t)row * j->n, j->w_norm, j->y_norm + (size_t)row * j->n, j->n,
				j->eps);
	}
}

status_code cpu_rmsnorm_add_norm_batch(backend *self, const buffer *x, const buffer *w_add,
									   const buffer *residual, buffer *y_add, const buffer *w_norm,
									   buffer *y_norm, int n, float eps, float out_scale, int m) {
	cpu_priv				*p	 = self->priv;
	cpu_rmsnorm_add_norm_job job = {.x		   = cpu_f32(x),
									.w_add	   = cpu_f32(w_add),
									.residual  = cpu_f32(residual),
									.y_add	   = cpu_f32(y_add),
									.w_norm	   = cpu_f32(w_norm),
									.y_norm	   = cpu_f32(y_norm),
									.n		   = n,
									.eps	   = eps,
									.out_scale = out_scale};
	cpu_run_batch(p->pool, m, cpu_rmsnorm_add_norm_chunk, &job);
	return OK;
}

static void cpu_ffn_activate_fused_chunk(int begin, int end, int tid, void *ctx) {
	cpu_ffn_act_batch_job *j = ctx;
	for (int row = begin; row < end; row++) {
		const float			 *g = j->g + (size_t)row * 2 * j->n;
		cpu_ffn_down_act_args a = {
			.g = g, .u = g + j->n, .o = j->o + (size_t)row * j->n, .activation = j->activation};
		cpu_ffn_down_act_chunk(0, j->n, tid, &a);
	}
}

status_code cpu_ffn_activate_fused_batch(backend *self, const buffer *fused, buffer *out, int n,
										 int activation, int m) {
	if (m == 1) {
		buffer gate = buffer_slice(fused, 0, (size_t)n * sizeof(float));
		buffer up	= buffer_slice(fused, (size_t)n * sizeof(float), (size_t)n * sizeof(float));
		return cpu_ffn_activate_ex(self, &gate, &up, out, n, activation);
	}
	cpu_priv			 *p	  = self->priv;
	cpu_ffn_act_batch_job job = {
		.g = cpu_f32(fused), .o = cpu_f32(out), .n = n, .activation = activation};
	cpu_run_batch(p->pool, m, cpu_ffn_activate_fused_chunk, &job);
	return OK;
}

status_code cpu_rmsnorm_per_head(backend *self, const buffer *x, const buffer *w, buffer *y,
								 int n_heads, int head_dim, float eps) {
	UNUSED(self);
	const float *xf = cpu_f32(x);
	const float *wf = cpu_f32(w);
	float		*yf = cpu_f32(y);
	rmsnorm_per_head(xf, wf, yf, n_heads, head_dim, eps);
	return OK;
}

status_code cpu_rmsnorm_noweight(backend *self, const buffer *x, buffer *y, int n, float eps) {
	UNUSED(self);
	const float *xf = cpu_f32(x);
	float		*yf = cpu_f32(y);
	rmsnorm_noweight(xf, yf, n, eps);
	return OK;
}

status_code cpu_rmsnorm_noweight_per_head(backend *self, const buffer *x, buffer *y, int n_heads,
										  int head_dim, float eps) {
	UNUSED(self);
	const float *xf = cpu_f32(x);
	float		*yf = cpu_f32(y);
	for (int h = 0; h < n_heads; h++) {
		rmsnorm_noweight(xf + ((size_t)h * head_dim), yf + ((size_t)h * head_dim), head_dim, eps);
	}
	return OK;
}

static void cpu_rmsnorm_row_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rmsnorm_row_batch_job *j	  = ctx;
	size_t					   stride = (size_t)j->row_stride;
	for (int r = begin; r < end; r++) {
		const float *xr = cpu_cf32(j->x) + (size_t)r * stride;
		float		*yr = cpu_f32(j->y) + (size_t)r * stride;
		if (j->noweight) {
			if (j->n_heads > 0) {
				for (int h = 0; h < j->n_heads; h++)
					rmsnorm_noweight(xr + ((size_t)h * j->head_dim), yr + ((size_t)h * j->head_dim),
									 j->head_dim, j->eps);
			} else {
				rmsnorm_noweight(xr, yr, j->row_stride, j->eps);
			}
		} else {
			rmsnorm_per_head(xr, cpu_f32(j->w), yr, j->n_heads, j->head_dim, j->eps);
		}
	}
}

static status_code cpu_rmsnorm_row_batch(backend *self, const buffer *x, const buffer *w, buffer *y,
										 int n_heads, int head_dim, int row_stride, float eps,
										 int m, int noweight) {
	cpu_priv				 *p	  = self->priv;
	cpu_rmsnorm_row_batch_job job = {.x			 = x,
									 .w			 = w,
									 .y			 = y,
									 .n_heads	 = n_heads,
									 .head_dim	 = head_dim,
									 .row_stride = row_stride,
									 .eps		 = eps,
									 .noweight	 = noweight};
	cpu_run_batch(p->pool, m, cpu_rmsnorm_row_batch_chunk, &job);
	return OK;
}

status_code cpu_rmsnorm_per_head_batch(backend *self, const buffer *x, const buffer *w, buffer *y,
									   int n_heads, int head_dim, float eps, int m) {
	int row_stride = n_heads * head_dim;
	return cpu_rmsnorm_row_batch(self, x, w, y, n_heads, head_dim, row_stride, eps, m, 0);
}

status_code cpu_rmsnorm_noweight_batch(backend *self, const buffer *x, buffer *y, int n, float eps,
									   int m) {
	return cpu_rmsnorm_row_batch(self, x, NULL, y, 0, 0, n, eps, m, 1);
}

status_code cpu_rmsnorm_noweight_per_head_batch(backend *self, const buffer *x, buffer *y,
												int n_heads, int head_dim, float eps, int m) {
	return cpu_rmsnorm_row_batch(self, x, NULL, y, n_heads, head_dim, n_heads * head_dim, eps, m,
								 1);
}

status_code cpu_rmsnorm_add(backend *self, const buffer *x, const buffer *w, const buffer *residual,
							buffer *y, int n, float eps, float out_scale) {
	return cpu_rmsnorm_add_batch(self, x, w, residual, y, n, eps, out_scale, 1);
}

status_code cpu_scale_inplace(backend *self, buffer *x, float scale, int n) {
	UNUSED(self);
	scale_f32(cpu_f32(x), scale, n);
	return OK;
}

status_code cpu_ple_combine(backend *self, buffer *ple, const buffer *proj, int n,
							float combine_scale) {
	UNUSED(self);
	add_scale_f32(cpu_f32(ple), cpu_f32(proj), combine_scale, n);
	return OK;
}

static void shortconv_centered_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const shortconv_desc *j = ctx;
	for (int t = begin; t < end; t++) {
		const float *b	 = j->mixed + (size_t)t * j->in_stride;
		const float *c	 = b + j->dim;
		const float *x	 = c + j->dim;
		float		*out = j->out + (size_t)t * j->out_stride;
		for (int i = 0; i < j->dim; i++) {
			const float *w	 = j->conv_w + 3 * (size_t)i;
			float		 sum = (b[i] * x[i]) * w[1];
			if (t > 0)
				sum += (b[i - j->in_stride] * x[i - j->in_stride]) * w[0];
			if (t + 1 < j->n_rows)
				sum += (b[i + j->in_stride] * x[i + j->in_stride]) * w[2];
			out[i] = c[i] * sum;
		}
	}
}

static void shortconv_causal_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const shortconv_desc *j		  = ctx;
	const int			  history = j->kernel - 1;
	const int			  K		  = j->kernel;
	for (int c = begin; c < end; c++) {
		const float *w	   = j->conv_w + (size_t)c * K;
		float		*hist  = j->state ? j->state + (size_t)c * history : NULL;
		const float *b_col = j->mixed + c;
		const float *c_col = j->mixed + (size_t)j->dim + c;
		const float *x_col = j->mixed + 2 * (size_t)j->dim + c;
		float		*o_col = j->out + c;

		if (K == 3) {
			float h0 = hist[0], h1 = hist[1];
			for (int t = 0; t < j->n_rows; t++) {
				size_t off						 = (size_t)t * j->in_stride;
				float  bx						 = b_col[off] * x_col[off];
				float  sum						 = h0 * w[0] + h1 * w[1] + bx * w[2];
				h0								 = h1;
				h1								 = bx;
				o_col[(size_t)t * j->out_stride] = c_col[off] * sum;
			}
			hist[0] = h0;
			hist[1] = h1;
		} else {
			for (int t = 0; t < j->n_rows; t++) {
				size_t off = (size_t)t * j->in_stride;
				float  bx  = b_col[off] * x_col[off];
				float  sum = bx * w[K - 1];
				for (int k = 0; k < history; k++)
					sum += hist[k] * w[k];
				memmove(hist, hist + 1, (size_t)(history - 1) * sizeof(float));
				hist[history - 1]				 = bx;
				o_col[(size_t)t * j->out_stride] = c_col[off] * sum;
			}
		}
	}
}

status_code cpu_shortconv(backend *self, const shortconv_desc *d) {
	if (!d || !d->out || !d->mixed || !d->conv_w || d->dim < 1 || d->n_rows < 1 ||
		d->in_stride < 3 * d->dim || d->out_stride < d->dim || d->kernel < 2 ||
		(d->centered ? d->kernel != 3 : !d->state))
		return ERR_INVALID_ARG;
	cpu_priv	  *p	 = self->priv;
	tpool_chunk_fn chunk = shortconv_causal_chunk;
	int			   count = d->dim, grain = 8;
	if (d->centered) {
		chunk =
			p->shortconv_centered_chunk ? p->shortconv_centered_chunk : shortconv_centered_chunk;
		count = d->n_rows;
		grain = 1;
	}
	cpu_run_batch_full(p->pool, count, grain, grain + 1, chunk, (void *)d);
	return OK;
}

static void gdn_conv_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	gdn_conv_job *j		  = ctx;
	int			  history = j->history;
	for (int c = begin; c < end; c++) {
		const float *w	   = j->conv_w + (size_t)c * j->conv_kernel;
		float		*hist  = j->conv_state + (size_t)c * history;
		const float *mix_c = j->mixed + c;
		if (history == 3) {
			float h0 = hist[0], h1 = hist[1], h2 = hist[2];
			for (int t = 0; t < j->n_tokens; t++) {
				float m	  = mix_c[(size_t)t * j->mixed_stride];
				float sum = h0 * w[0] + h1 * w[1] + h2 * w[2] + m * w[3];
				h0		  = h1;
				h1		  = h2;
				h2		  = m;
				j->conv_out[(size_t)t * j->conv_dim + c] = num_silu(sum);
			}
			hist[0] = h0;
			hist[1] = h1;
			hist[2] = h2;
		} else {
			for (int t = 0; t < j->n_tokens; t++) {
				const float *mix = j->mixed + (size_t)t * j->mixed_stride;
				float		*oc	 = j->conv_out + (size_t)t * j->conv_dim;
				float		 sum = mix[c] * w[history];
				if (history > 0) {
					for (int jj = 0; jj < history; jj++)
						sum += hist[jj] * w[jj];
					if (history > 1)
						memmove(hist, hist + 1, (size_t)(history - 1) * sizeof(float));
					hist[history - 1] = mix[c];
				}
				oc[c] = num_silu(sum);
			}
		}
	}
}

static void gdn_conv_tokens(tpool *pool, float *conv_out, float *conv_state, const float *mixed,
							const float *conv_w, int conv_dim, int conv_kernel, int n_tokens,
							int mixed_stride) {
	gdn_conv_job job = {.conv_out	  = conv_out,
						.conv_state	  = conv_state,
						.mixed		  = mixed,
						.conv_w		  = conv_w,
						.conv_dim	  = conv_dim,
						.conv_kernel  = conv_kernel,
						.n_tokens	  = n_tokens,
						.mixed_stride = mixed_stride,
						.history	  = conv_kernel - 1};
	if (pool && conv_dim > 8) {
		tpool_parallel_for(pool, conv_dim, 8, gdn_conv_chunk, &job);
		return;
	}
	gdn_conv_chunk(0, conv_dim, -1, &job);
}

static void gdn_heads(int vh0, int vh1, const gdn_job *j, float *scratch) {
	int	   kd		  = j->kd;
	int	   vd		  = j->vd;
	float  q_scale	  = 1.0f / sqrtf((float)kd);
	float *k_s		  = scratch;
	float *q_s		  = k_s + kd;
	float *mem		  = q_s + kd;
	float *delta	  = mem + vd;
	int	   state_head = kd * vd;

	for (int vh = vh0; vh < vh1; vh++) {
		int	   kh	 = vh % j->nkh;
		float *shead = j->state + (size_t)vh * state_head;
		for (int t = 0; t < j->n_tokens; t++) {
			const float *conv_t	 = j->conv + (size_t)t * j->conv_stride;
			const float *q		 = conv_t + (size_t)kh * kd;
			const float *k		 = conv_t + j->key_dim + (size_t)kh * kd;
			const float *v		 = conv_t + 2 * j->key_dim + (size_t)vh * vd;
			const float *z_t	 = j->z + (size_t)t * j->z_stride + (size_t)vh * vd;
			float		*y		 = j->out + (size_t)t * j->out_stride + (size_t)vh * vd;
			float		 alpha_t = j->alpha[(size_t)t * j->alpha_stride + vh];
			float		 beta_t	 = j->beta[(size_t)t * j->beta_stride + vh];

			float decay = num_expf(j->a[vh] * softplusf(alpha_t + j->dt[vh]));
			float b		= num_sigmoidf(beta_t);

			float qn = q_scale / sqrtf(j->eps + rmsnorm_sum_sq(q, kd));
			float kn = 1.0f / sqrtf(j->eps + rmsnorm_sum_sq(k, kd));
			for (int d = 0; d < kd; d++) {
				q_s[d] = q[d] * qn;
				k_s[d] = k[d] * kn;
			}

			memset(mem, 0, (size_t)vd * sizeof(float));
			for (int d = 0; d < kd; d++)
				gdn_decay_accum_f32(shead + (size_t)d * vd, mem, decay, k_s[d], vd);
			for (int jj = 0; jj < vd; jj++)
				delta[jj] = (v[jj] - mem[jj]) * b;
			memset(y, 0, (size_t)vd * sizeof(float));
			for (int d = 0; d < kd; d++)
				gdn_update_accum_f32(shead + (size_t)d * vd, y, delta, k_s[d], q_s[d], vd);

			float inv_rms = num_rms_scale(rmsnorm_sum_sq(y, vd), vd, j->eps);
			if (j->sigmoid_gate) {
				for (int jj = 0; jj < vd; jj++)
					y[jj] = y[jj] * inv_rms * j->norm_w[jj] * num_sigmoidf(z_t[jj]);
			} else {
				gdn_out_norm_f32(y, j->norm_w, z_t, inv_rms, vd);
			}
		}
	}
}

static void gdn_chunk(int begin, int end, int tid, void *ctx) {
	gdn_job *j = (gdn_job *)ctx;
	gdn_heads(begin, end, j, j->scratch + (size_t)tid * j->scratch_stride);
}

status_code cpu_gated_delta_net(backend *self, const gdn_desc *d) {
	tpool *pool		 = (self && self->get_pool) ? self->get_pool(self) : NULL;
	int	   n_threads = pool ? tpool_n_threads(pool) : 1;
	if (n_threads < 1)
		n_threads = 1;
	int			 scratch_stride = 2 * d->state_size + 2 * d->value_head_dim;
	float		*conv_state		= buffer_f32(d->conv_state);
	float		*state			= buffer_f32(d->state);
	const float *mixed			= buffer_f32(d->mixed);
	const float *z				= buffer_f32(d->z);
	const float *alpha			= buffer_f32(d->alpha);
	const float *beta			= buffer_f32(d->beta);
	const float *conv_w			= buffer_f32(d->conv_w);
	const float *dt				= buffer_f32(d->dt);
	const float *a_vec			= buffer_f32(d->a_vec);
	const float *norm_w			= buffer_f32(d->norm_w);
	float		*out			= buffer_f32(d->out);
	if (!conv_state || !state || !mixed || !z || !alpha || !beta || !conv_w || !dt || !a_vec ||
		!norm_w || !out)
		return ERR_INVALID_ARG;
	if (d->reset) {
		memset(conv_state, 0, (size_t)d->conv_dim * (size_t)(d->conv_kernel - 1) * sizeof(float));
		memset(state, 0,
			   (size_t)d->n_value_heads * (size_t)d->state_size * (size_t)d->value_head_dim *
				   sizeof(float));
	}

	size_t conv_need	= (size_t)d->n_tokens * d->conv_dim;
	size_t scratch_need = (size_t)n_threads * (size_t)scratch_stride;
	float *ws			= d->ws;
	if (!ws)
		ws = cpu_default_ws_get(conv_need + scratch_need);
	float *conv	   = ws;
	float *scratch = ws + conv_need;

	gdn_conv_tokens(pool, conv, conv_state, mixed, conv_w, d->conv_dim, d->conv_kernel, d->n_tokens,
					d->conv_dim);

	gdn_job job = {
		.state			= state,
		.conv			= conv,
		.z				= z,
		.alpha			= alpha,
		.beta			= beta,
		.out			= out,
		.dt				= dt,
		.a				= a_vec,
		.norm_w			= norm_w,
		.scratch		= scratch,
		.n_tokens		= d->n_tokens,
		.conv_stride	= d->conv_dim,
		.z_stride		= d->value_dim,
		.alpha_stride	= d->n_value_heads,
		.beta_stride	= d->n_value_heads,
		.out_stride		= d->value_dim,
		.nkh			= d->n_key_heads,
		.kd				= d->state_size,
		.vd				= d->value_head_dim,
		.key_dim		= d->key_dim,
		.scratch_stride = scratch_stride,
		.sigmoid_gate	= d->sigmoid_gate,
		.eps			= d->eps,
	};
	if (pool && d->n_value_heads > 1)
		tpool_parallel_for(pool, d->n_value_heads, 1, gdn_chunk, &job);
	else
		gdn_heads(0, d->n_value_heads, &job, scratch);
	return OK;
}

status_code cpu_rope_cs_cached(cpu_priv *p, int head_dim, int pos, float theta,
							   const float *freq_factors, float **cs_out) {
	int half = head_dim / 2;

	double theta_scale;
	if (p->rope_cs.theta_cached == theta && p->rope_cs.head_dim_cached == head_dim) {
		theta_scale = p->rope_cs.theta_scale;
	} else {
		theta_scale				   = (double)powf(theta, -2.0f / (float)head_dim);
		p->rope_cs.theta_scale	   = theta_scale;
		p->rope_cs.theta_cached	   = theta;
		p->rope_cs.head_dim_cached = head_dim;
	}

	bool   config_valid = p->rope_cs.cs.p && p->rope_cs.theta_cs_cached == theta &&
						  p->rope_cs.head_dim_cs_cached == head_dim &&
						  p->rope_cs.freq_factors_cached == freq_factors;
	size_t row_elems	= (size_t)half * 2;
	size_t need			= ((size_t)pos + 1) * row_elems * sizeof(float);
	if (!config_valid)
		p->rope_cs.cs_rows = 0;
	if (p->rope_cs.cs.cap < need) {
		size_t new_cap = p->rope_cs.cs.cap ? p->rope_cs.cs.cap * 2 : need;
		if (new_cap < need)
			new_cap = need;
		grow_buf_ensure(&p->rope_cs.cs, new_cap, 0);
	}

	if (!config_valid || p->rope_cs.cs_rows <= (uint32_t)pos) {
		for (int row = config_valid ? p->rope_cs.cs_rows : 0; row <= pos; row++)
			rope_cs_fill((float *)p->rope_cs.cs.p + (size_t)row * row_elems, half, row, theta_scale,
						 freq_factors);
		p->rope_cs.cs_rows			   = pos + 1;
		p->rope_cs.theta_cs_cached	   = theta;
		p->rope_cs.head_dim_cs_cached  = head_dim;
		p->rope_cs.freq_factors_cached = freq_factors;
	}

	*cs_out = (float *)p->rope_cs.cs.p + (size_t)pos * row_elems;
	return OK;
}

status_code cpu_softcap(backend *self, buffer *x, float cap, int n) {
	if (cap <= 0.0f || n <= 0)
		return OK;
	cpu_priv	   *p		= self->priv;
	float		   *xf		= cpu_f32(x);
	float			inv_cap = 1.0f / cap;
	cpu_softcap_job job		= {.x = xf, .inv_cap = inv_cap, .cap = cap};
	tpool		   *pool	= p ? p->pool : NULL;
	int				cur_tid = tpool_current_tid();
	if (pool && tpool_n_threads(pool) > 1 && n >= 2 * CPU_ELEMWISE_MIN_PER_THREAD) {
		tpool_parallel_for(pool, n, CPU_ELEMWISE_MIN_PER_THREAD, cpu_softcap_chunk, &job);
	} else {
		cpu_softcap_chunk(0, n, cur_tid, &job);
	}
	return OK;
}

status_code cpu_split_qgate(backend *self, const buffer *mixed, buffer *q, buffer *gate,
							int n_heads, int head_dim, int n_rows) {
	UNUSED(self);
	if (n_rows <= 0 || n_heads <= 0 || head_dim <= 0)
		return OK;
	const float *src = cpu_f32(mixed);
	float		*qd	 = cpu_f32(q);
	float		*gd	 = cpu_f32(gate);
	float		*tmp = NULL;
	if (src == qd || src == gd) {
		size_t n = (size_t)n_rows * (size_t)n_heads * (size_t)head_dim * 2;
		tmp		 = xnew(float, n);
		memcpy(tmp, src, n * sizeof(float));
		src = tmp;
	}
	cpu_split_qgate_job job = {
		.mixed = src, .q = qd, .gate = gd, .n_heads = n_heads, .head_dim = head_dim};
	cpu_priv *p = self->priv;
	cpu_run_batch(p ? p->pool : NULL, n_rows, cpu_split_qgate_chunk, &job);
	xfree(tmp);
	return OK;
}

status_code cpu_attn_output_gate(backend *self, buffer *out, const buffer *gate, int n,
								 int n_rows) {
	UNUSED(self);
	if (n <= 0 || n_rows <= 0)
		return OK;
	cpu_attn_output_gate_job job = {.out = cpu_f32(out), .gate = cpu_f32(gate), .n = n};
	cpu_priv				*p	 = self->priv;
	cpu_run_batch(p ? p->pool : NULL, n_rows, cpu_attn_output_gate_chunk, &job);
	return OK;
}

status_code cpu_partial_rope_qk(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
								int head_dim, int rope_dim, int pos_start,
								const float *rope_cos_base, const float *rope_sin_base,
								int n_rows) {
	UNUSED(self);
	if (n_rows <= 0 || rope_dim <= 0)
		return OK;
	int						qn	 = n_heads * head_dim;
	int						kn	 = n_kv_heads * head_dim;
	int						half = rope_dim / 2;
	cpu_partial_rope_qk_job job	 = {.q			= cpu_f32(q),
									.k			= cpu_f32(k),
									.cos_base	= rope_cos_base,
									.sin_base	= rope_sin_base,
									.qn			= qn,
									.kn			= kn,
									.half		= half,
									.rope_dim	= rope_dim,
									.n_heads	= n_heads,
									.n_kv_heads = n_kv_heads,
									.head_dim	= head_dim,
									.pos0		= pos_start};
	cpu_priv			   *p	 = self->priv;
	cpu_run_batch(p ? p->pool : NULL, n_rows, cpu_partial_rope_qk_chunk, &job);
	return OK;
}

static inline void cpu_matmul_add_bias_residual(float *restrict y, const float *restrict bias,
												const float *restrict residual, int n) {
	if (bias) {
		if (residual) {
			for (int i = 0; i < n; i++)
				y[i] += bias[i] + residual[i];
		} else {
			for (int i = 0; i < n; i++)
				y[i] += bias[i];
		}
	} else if (residual) {
		for (int i = 0; i < n; i++)
			y[i] += residual[i];
	}
}

static const quant_type_info *matmul_kernel_lookup(uint32_t w_type) {
	const quant_type_info *info = cpu_quant_type_info_for(w_type);
	return info && info->qonly_fn ? info : NULL;
}

static int matmul_kernel_q8_class(const quant_type_info *k) {
	return k ? (int)k->act_class : 0;
}

static const quant_type_info *cpu_q8_info_for(int q8_class) {
	switch (q8_class) {
	case QUANT_ACT_Q8_0:
		return cpu_quant_type_info_for(GGML_TYPE_Q8_0);
	case QUANT_ACT_Q8_1:
		return cpu_quant_type_info_for(GGML_TYPE_Q8_1);
	case QUANT_ACT_Q8_K:
		return cpu_quant_type_info_for(GGML_TYPE_Q8_K);
	default:
		return NULL;
	}
}

static size_t cpu_matmul_q8_block_size(int q8_class) {
	const quant_type_info *info = cpu_q8_info_for(q8_class);
	return info ? info->block_bytes : 0;
}

static void cpu_matmul_job_set_xq(cpu_matmul_job *j, const void *xq, size_t row_stride,
								  int q8_class) {
	j->xq					= xq;
	j->xq_row_stride		= row_stride;
	j->xq_row_stride_blocks = row_stride / cpu_matmul_q8_block_size(q8_class);
}

static void cpu_matmul_run_packing(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								   int n_sub, int begin);
static void cpu_matmul_run_qonly(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								 int n_sub, int begin);
static void cpu_matmul_run_f32(const cpu_matmul_job *j, const void *W_sub, float *y_sub, int n_sub,
							   int begin) {
	UNUSED(begin);
	matmul_f32_f32_batch((const float *)W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k, j->n);
}

static void cpu_matmul_run_f32_repacked(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
										int n_sub, int begin) {
	UNUSED(begin);
	matmul_f32_f32_repacked_batch((const float *)W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k,
								  j->n);
}

static void cpu_matmul_run_f16(const cpu_matmul_job *j, const void *W_sub, float *y_sub, int n_sub,
							   int begin) {
	UNUSED(begin);
	matmul_f16_f32_batch(W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k, j->n);
}

static void cpu_matmul_run_f16_repacked(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
										int n_sub, int begin) {
	UNUSED(begin);
	matmul_f16_f32_repacked_batch(W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k, j->n);
}

static void cpu_matmul_run_bf16(const cpu_matmul_job *j, const void *W_sub, float *y_sub, int n_sub,
								int begin) {
	UNUSED(begin);
	matmul_bf16_f32_batch(W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k, j->n);
}

static void cpu_matmul_run_bf16_repacked(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
										 int n_sub, int begin) {
	UNUSED(begin);
	matmul_bf16_f32_repacked_batch(W_sub, j->xf, y_sub, n_sub, j->k, j->m, j->k, j->n);
}

static void cpu_matmul_run_generic(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								   int n_sub, int begin);

static inline void cpu_matmul_job_prepare_kernel(cpu_matmul_job *j) {
	j->kernel				= matmul_kernel_lookup(j->w_type);
	int q8_class			= matmul_kernel_q8_class(j->kernel);
	j->xq_row_stride_blocks = q8_class ? j->xq_row_stride / cpu_matmul_q8_block_size(q8_class) : 0;
	if (j->kernel)
		j->run = cpu_matmul_run_qonly;
	else
		switch (j->w_type) {
		case GGML_TYPE_F32:
			j->run = cpu_matmul_run_f32;
			break;
		case GGML_TYPE_F32_REPACKED:
			j->run = cpu_matmul_run_f32_repacked;
			break;
		case GGML_TYPE_F16:
			j->run = cpu_matmul_run_f16;
			break;
		case GGML_TYPE_F16_REPACKED:
			j->run = cpu_matmul_run_f16_repacked;
			break;
		case GGML_TYPE_BF16:
			j->run = cpu_matmul_run_bf16;
			break;
		case GGML_TYPE_BF16_REPACKED:
			j->run = cpu_matmul_run_bf16_repacked;
			break;
		default:
			j->run = cpu_matmul_run_generic;
			break;
		}
}

static status_code cpu_matmul_job_pack(cpu_priv *p, cpu_matmul_job *j, const void **packed) {
	const cpu_matmul_packing *plan = p->matmul_packing;
	if (j->packing)
		return OK;
	if (!plan || !cpu_packing_accepts(plan, j->w_type))
		return OK;
	if (j->m < 4 || (j->n & 7))
		return OK;
	grow_buf *buf = cpu_is_qk_repacked(j->w_type) ? &p->matmul_packed_k : &p->matmul_packed;
	if (!*packed) {
		status_code st = plan->prepare(p->pool, j->xq, j->xq_row_stride_blocks, j->k, j->m,
									   j->w_type, &buf->p, &buf->cap);
		if (st != OK) {
			*packed = NULL;
			return st == ERR_UNSUPPORTED ? OK : st;
		}
		*packed = buf->p;
	}
	j->packed_xq = *packed;
	j->packing	 = plan;
	j->run		 = cpu_matmul_run_packing;
	return OK;
}

static status_code cpu_matmul_job_pack_fused(cpu_priv *p, cpu_matmul_job *j) {
	const cpu_matmul_packing *plan = p->matmul_packing;
	if (!plan || !plan->prepare_f32 || !j->xf)
		return OK;
	if (!cpu_packing_accepts(plan, j->w_type))
		return OK;
	if (j->m < 4 || (j->n & 7))
		return OK;
	status_code st = plan->prepare_f32(p->pool, j->xf, j->k, j->m, j->w_type, &p->matmul_packed_k.p,
									   &p->matmul_packed_k.cap);
	if (st == ERR_UNSUPPORTED)
		return OK;
	if (st != OK)
		return st;
	j->packed_xq = p->matmul_packed_k.p;
	j->packing	 = plan;
	j->run		 = cpu_matmul_run_packing;
	return OK;
}

static uint32_t cpu_matmul_q8_expected_type(int q8_class) {
	const quant_type_info *info = cpu_q8_info_for(q8_class);
	return info ? info->type : 0;
}

static void cpu_matmul_generic_block(const cpu_matmul_job *j, const uint8_t *restrict W_sub,
									 float *restrict y_sub, int n_sub) {
	static _Thread_local float *row_buf;
	static _Thread_local size_t row_buf_cap;
	if (!row_buf || row_buf_cap < (size_t)j->k) {
		row_buf = xrealloc(row_buf, (size_t)j->k * sizeof(float));
		tlocal_register((void **)&row_buf);
		row_buf_cap = (size_t)j->k;
	}
	dequant_blocks_fn dequant_fn;
	int				  divisor;
	dequant_row_plan(j->w_type, &dequant_fn, &divisor);
	size_t n_blocks = (size_t)(j->k / divisor);
	for (int r = 0; r < n_sub; r++) {
		if (r + 2 < n_sub)
			__builtin_prefetch(W_sub + ((size_t)(r + 2) * j->row_stride), 0, 3);
		dequant_fn(W_sub + ((size_t)r * j->row_stride), n_blocks, row_buf);
		for (int t = 0; t < j->m; t++)
			y_sub[((size_t)t * j->n) + r] = dot_f32(row_buf, j->xf + ((size_t)t * j->k), j->k);
	}
}

static void cpu_matmul_qonly_cols(const cpu_matmul_job *j, const quant_type_info *entry,
								  const void *W_sub, float *y_sub, int n_sub) {
	const int block = cpu_matmul_col_block(j->xq_row_stride, j->m);
	for (int t = 0; t < j->m; t += block) {
		int cols = j->m - t < block ? j->m - t : block;
		entry->qonly_fn(W_sub, (const uint8_t *)j->xq + ((size_t)t * j->xq_row_stride),
						j->xq_row_stride_blocks, y_sub + ((size_t)t * j->n), j->n, n_sub, j->k,
						cols);
	}
}

static void cpu_matmul_run_packing(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								   int n_sub, int begin) {
	UNUSED(begin);
	const int block = cpu_matmul_col_block(j->xq_row_stride, j->m);
	for (int t = 0; t < j->m; t += block) {
		int cols = j->m - t < block ? j->m - t : block;
		j->packing->matmul(W_sub, j->packed_xq, y_sub + (size_t)t * j->n, j->n, n_sub, j->k, cols,
						   j->w_type, t);
	}
}

static void cpu_matmul_run_qonly(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								 int n_sub, int begin) {
	UNUSED(begin);
	cpu_matmul_qonly_cols(j, j->kernel, W_sub, y_sub, n_sub);
}

static void cpu_matmul_run_generic(const cpu_matmul_job *j, const void *W_sub, float *y_sub,
								   int n_sub, int begin) {
	UNUSED(begin);
	cpu_matmul_generic_block(j, W_sub, y_sub, n_sub);
}

static void cpu_matmul_rows_worker(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_matmul_job *j			  = ctx;
	int				n_sub		  = end - begin;
	const uint8_t *restrict W_sub = (const uint8_t *)j->W + ((size_t)begin * j->row_stride);
	float *restrict y_sub		  = j->y + begin;

	const float *res_ptr = j->residual;
	int			 res_off = begin;

	j->run(j, W_sub, y_sub, n_sub, begin);

	if (j->m == 1)
		cpu_matmul_add_bias_residual(y_sub, j->bias ? j->bias + begin : NULL,
									 j->residual ? res_ptr + res_off : NULL, n_sub);
}

static void cpu_matmul_groups_worker(int begin, int end, int tid, void *ctx) {
	cpu_matmul_job *j		  = ctx;
	int				gr		  = j->group_rows;
	int				row_begin = begin * gr;
	int				row_end	  = end * gr;
	if (row_begin < 0)
		row_begin = 0;
	if (row_end > j->n)
		row_end = j->n;
	if (row_begin >= row_end)
		return;
	cpu_matmul_rows_worker(row_begin, row_end, tid, ctx);
}

static void cpu_matmul_group_pairs_worker(int begin, int end, int tid, void *ctx) {
	cpu_matmul_groups_worker(begin * 2, end * 2, tid, ctx);
}

static int grouped_matmul_rows(uint32_t w_type) {
	const quant_type_info *info = cpu_quant_type_info_for(w_type);
	return info && info->grouped_fn ? (int)info->rows : 0;
}

static void cpu_matmul_dispatch_rows(tpool *pool, uint32_t w_type, int n_rows, void *job,
									 tpool_chunk_fn plain_chunk_fn) {
	int group_rows = grouped_matmul_rows(w_type);
	if (!group_rows) {
		tpool_parallel_for(pool, n_rows, CPU_MATMUL_MIN_ROWS_PER_THREAD, plain_chunk_fn, job);
		return;
	}
	((cpu_matmul_job *)job)->group_rows = group_rows;
	int n_groups						= (n_rows + group_rows - 1) / group_rows;
	int n_items							= (n_groups + 1) / 2;
	tpool_parallel_for(pool, n_items, 1, cpu_matmul_group_pairs_worker, job);
}

static size_t cpu_matmul_w_row_stride(uint32_t w_type, int k) {
	const quant_type_info *info = cpu_quant_type_info_for(w_type);
	if (info && (info->is_block32 || info->block_elems == 1))
		return (size_t)(k / (int)info->block_elems) * info->block_bytes;
	return ggml_row_size(w_type, (size_t)k);
}

static size_t cpu_matmul_xq_row_stride(int q8_class, int k) {
	const quant_type_info *info = cpu_q8_info_for(q8_class);
	return info ? (size_t)(k / (int)info->block_elems) * info->block_bytes : 0;
}

static void cpu_matmul_job_init(cpu_matmul_job *j, const void *W, uint32_t w_type, const float *xf,
								float *y, int n, int k, int m) {
	memset(j, 0, sizeof(*j));
	j->W	  = W;
	j->w_type = w_type;
	j->xf	  = xf;
	j->y	  = y;
	j->n	  = n;
	j->k	  = k;
	j->m	  = m;
	cpu_matmul_job_prepare_kernel(j);
	j->row_stride = cpu_matmul_w_row_stride(w_type, k);
}

static status_code cpu_matmul_job_execute(cpu_priv *p, cpu_matmul_job *j) {
	const void *packed = NULL;
	status_code st	   = cpu_matmul_job_pack(p, j, &packed);
	if (st != OK)
		return st;
	if (!p->pool || !p->thread_scratch ||
		(size_t)j->m * (size_t)j->n < 2 * CPU_MATMUL_MIN_ROWS_PER_THREAD) {
		cpu_matmul_rows_worker(0, j->n, 0, j);
		return OK;
	}
	cpu_matmul_dispatch_rows(p->pool, j->w_type, j->n, j, cpu_matmul_rows_worker);
	return OK;
}

static void (*cpu_quantize_class_fn(int q8_class))(const float *restrict, void *restrict, int);

static void cpu_quantize_class(const float *restrict xf, void *restrict dst, int k, int q8_class) {
	void (*fn)(const float *restrict, void *restrict, int) = cpu_quantize_class_fn(q8_class);
	if (fn)
		fn(xf, dst, k);
}

static void cpu_quantize_class_q8_0(const float *restrict xf, void *restrict dst, int k) {
	quantize_q8_0(xf, dst, k);
}

static void cpu_quantize_class_q8_1(const float *restrict xf, void *restrict dst, int k) {
	quantize_q8_1(xf, dst, k);
}

static void cpu_quantize_class_q8_k(const float *restrict xf, void *restrict dst, int k) {
	quantize_q8_k(xf, dst, k);
}

static void (*cpu_quantize_class_fn(int q8_class))(const float *restrict, void *restrict, int) {
	switch (q8_class) {
	case QUANT_ACT_Q8_0:
		return cpu_quantize_class_q8_0;
	case QUANT_ACT_Q8_1:
		return cpu_quantize_class_q8_1;
	case QUANT_ACT_Q8_K:
		return cpu_quantize_class_q8_k;
	default:
		return NULL;
	}
}

static void cpu_quantize_x_rows_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_quantize_x_rows_job *j = ctx;
	for (int i = begin; i < end; i++) {
		const float *xi	 = j->xf + ((size_t)i * j->k);
		void		*dst = j->xq + ((size_t)i * j->row_stride);
		j->quantize(xi, dst, j->k);
	}
}

static void *cpu_matmul_quantize_x_rows(backend *self, quant_scratch *qs, int q8_class,
										const float *xf, int k, int m, size_t row_stride) {
	quant_scratch_ensure(qs, (size_t)m * row_stride);
	uint8_t *xq = qs->q8_buf.p;

	cpu_priv *p = self->priv;

	void (*quantize)(const float *restrict, void *restrict, int) = cpu_quantize_class_fn(q8_class);
	if (!quantize)
		return xq;

	if (p->pool && m >= 2 * CPU_QUANTIZE_MIN_ROWS_PER_THREAD) {
		cpu_quantize_x_rows_job job = {.q8_class   = q8_class,
									   .xf		   = xf,
									   .k		   = k,
									   .row_stride = row_stride,
									   .xq		   = xq,
									   .quantize   = quantize};
		tpool_parallel_for(p->pool, m, CPU_QUANTIZE_MIN_ROWS_PER_THREAD, cpu_quantize_x_rows_chunk,
						   &job);
		return xq;
	}

	for (int i = 0; i < m; i++)
		quantize(xf + ((size_t)i * k), xq + ((size_t)i * row_stride), k);
	return xq;
}

static void *cpu_matmul_quantize_x(quant_scratch *qs, int q8_class, const float *x, int k) {
	if (q8_class < QUANT_ACT_Q8_0 || q8_class > QUANT_ACT_Q8_K)
		return NULL;
	quant_scratch_ensure(qs, cpu_matmul_xq_row_stride(q8_class, k));
	cpu_quantize_class(x, qs->q8_buf.p, k, q8_class);
	return qs->q8_buf.p;
}

static void cpu_matmul_one(const void *restrict W, uint32_t w_type, const float *restrict x,
						   float *restrict y, int n, int k, quant_scratch *qs) {
	const quant_type_info *entry = matmul_kernel_lookup(w_type);
	if (entry && matmul_kernel_q8_class(entry)) {
		void *xq = cpu_matmul_quantize_x(qs, matmul_kernel_q8_class(entry), x, k);
		if (xq) {
			entry->qonly_fn(W, xq, 0, y, n, n, k, 1);
			return;
		}
	}
	switch (w_type) {
	case GGML_TYPE_F32:
	case GGML_TYPE_F32_REPACKED:
		matmul_f32_f32(W, x, y, n, k);
		break;
	case GGML_TYPE_F16:
	case GGML_TYPE_F16_REPACKED:
		matmul_f16_f32(W, x, y, n, k);
		break;
	case GGML_TYPE_BF16:
	case GGML_TYPE_BF16_REPACKED:
		matmul_bf16_f32(W, x, y, n, k);
		break;
	default:
		matmul_generic_f32(W, w_type, x, y, n, k);
		break;
	}
}

static void cpu_matmul_threaded_bias_residual(backend *self, const void *restrict W,
											  uint32_t w_type, const float *restrict x,
											  float *restrict y, int n, int k,
											  const float *restrict bias,
											  const float *restrict residual) {
	cpu_priv *p = self->priv;

	int cur_tid			 = tpool_current_tid();
	int aliases_residual = (residual != NULL && residual == y);

	if (!p->pool || n < 2 * CPU_MATMUL_MIN_ROWS_PER_THREAD) {
		const float *res = residual;
		if (aliases_residual) {
			grow_buf_ensure(&p->residual_tmp, (size_t)n * sizeof(float), 64);
			memcpy(p->residual_tmp.p, residual, (size_t)n * sizeof(float));
			res = p->residual_tmp.p;
		}
		quant_scratch *qs = cpu_scratch_for_tid(p, cur_tid);
		cpu_matmul_one(W, w_type, x, y, n, k, qs);
		cpu_matmul_add_bias_residual(y, bias, res, n);
		return;
	}

	cpu_matmul_job job;
	cpu_matmul_job_init(&job, W, w_type, x, y, n, k, 1);
	job.bias	 = bias;
	job.residual = residual;

	int q8_class = matmul_kernel_q8_class(job.kernel);
	if (q8_class)
		job.xq = cpu_matmul_quantize_x(&p->qscratch, q8_class, x, k);

	if (aliases_residual && residual) {
		grow_buf_ensure(&p->residual_tmp, (size_t)n * sizeof(float), 64);
		memcpy(p->residual_tmp.p, residual, (size_t)n * sizeof(float));
		job.residual = p->residual_tmp.p;
	}

	cpu_matmul_dispatch_rows(p->pool, w_type, n, &job, cpu_matmul_rows_worker);
}

static void cpu_matmul_multi_worker(int begin, int end, int tid, void *ctx) {
	cpu_matmul_multi_job *mj = ctx;

	for (int i = 0; i < mj->n_matmuls; i++) {
		int lo = mj->row_offset[i];
		int hi = mj->row_offset[i + 1];
		if (end <= lo)
			break;
		int b = begin > lo ? begin : lo;
		int e = end < hi ? end : hi;
		if (b >= e)
			continue;
		cpu_matmul_rows_worker(b - lo, e - lo, tid, &mj->jobs[i]);
	}
}

static void cpu_matmul_multi_groups_worker(int begin, int end, int tid, void *ctx) {
	cpu_matmul_multi_job *mj = ctx;
	int					  gr = mj->group_rows;

	for (int i = 0; i < mj->n_matmuls; i++) {
		int lo = mj->group_offset[i];
		int hi = mj->group_offset[i + 1];
		if (end <= lo)
			break;
		int b = begin > lo ? begin : lo;
		int e = end < hi ? end : hi;
		if (b >= e)
			continue;
		int row_begin = (b - lo) * gr;
		int row_end	  = (e - lo) * gr;
		if (row_end > mj->jobs[i].n)
			row_end = mj->jobs[i].n;
		if (row_begin >= row_end)
			continue;
		cpu_matmul_rows_worker(row_begin, row_end, tid, &mj->jobs[i]);
	}
}

static bool cpu_matmul_multi_grouped(cpu_priv *p, cpu_matmul_multi_job *mj, const uint32_t *w_types,
									 const int *n_list, int n_matmuls) {
	int has_grouped = 0;
	for (int i = 0; i < n_matmuls; i++) {
		if (grouped_matmul_rows(w_types[i])) {
			has_grouped = 1;
			break;
		}
	}
	if (!has_grouped)
		return false;

	int all_grouped = 1;
	int gr			= 0;
	for (int i = 0; i < n_matmuls; i++) {
		int group_rows = grouped_matmul_rows(w_types[i]);
		if (!group_rows) {
			all_grouped = 0;
			break;
		}
		if (gr == 0)
			gr = group_rows;
		else if (group_rows != gr) {
			all_grouped = 0;
			break;
		}
	}

	if (all_grouped && gr > 0) {
		mj->group_rows		= gr;
		mj->group_offset[0] = 0;
		int total_groups	= 0;
		for (int i = 0; i < n_matmuls; i++) {
			int n_groups_i = (n_list[i] + gr - 1) / gr;
			total_groups += n_groups_i;
			mj->group_offset[i + 1] = total_groups;
			mj->jobs[i].group_rows	= gr;
		}
		tpool_parallel_for(p->pool, total_groups, 1, cpu_matmul_multi_groups_worker, mj);
		return true;
	}

	for (int i = 0; i < n_matmuls; i++) {
		cpu_matmul_job *j = &mj->jobs[i];
		if (j->n == 0)
			continue;
		cpu_matmul_dispatch_rows(p->pool, w_types[i], n_list[i], j, cpu_matmul_rows_worker);
	}
	return true;
}

status_code cpu_matmul_multi(backend *self, const buffer **w, const uint32_t *w_types,
							 const buffer *x, buffer **y, const int *n_list, int k, int n_matmuls) {
	cpu_priv	*p	= self->priv;
	const float *xf = cpu_f32(x);

	int total_rows = 0;
	for (int i = 0; i < n_matmuls; i++)
		total_rows += n_list[i];

	int cur_tid = tpool_current_tid();

	if (!p->pool || n_matmuls > CPU_MATMUL_MULTI_MAX ||
		total_rows < 2 * CPU_MATMUL_MIN_ROWS_PER_THREAD) {

		quant_scratch *qs = cpu_scratch_for_tid(p, cur_tid);

		void *xq_by_class[4] = {NULL, NULL, NULL, NULL};

		for (int i = 0; i < n_matmuls; i++) {
			float				  *yf	 = cpu_f32(y[i]);
			int					   n	 = n_list[i];
			const void			  *W	 = cpu_bytes(w[i]);
			uint32_t			   w_t	 = w_types[i];
			const quant_type_info *entry = matmul_kernel_lookup(w_t);
			if (entry) {
				int q8_class = matmul_kernel_q8_class(entry);
				if (!xq_by_class[q8_class])
					xq_by_class[q8_class] = cpu_matmul_quantize_x(qs, q8_class, xf, k);
				entry->qonly_fn(W, xq_by_class[q8_class], 0, yf, n, n, k, 1);
			} else {
				cpu_matmul_one(W, w_t, xf, yf, n, k, qs);
			}
		}
		return OK;
	}

	quant_scratch		*local_scratch	= p->matmul_multi_scratch;
	void				*xq_by_class[4] = {NULL, NULL, NULL, NULL};
	cpu_matmul_multi_job mj				= {.n_matmuls = n_matmuls};
	mj.row_offset[0]					= 0;
	for (int i = 0; i < n_matmuls; i++) {
		mj.row_offset[i + 1] = mj.row_offset[i] + n_list[i];

		cpu_matmul_job *j = &mj.jobs[i];
		cpu_matmul_job_init(j, cpu_bytes(w[i]), w_types[i], xf, cpu_f32(y[i]), n_list[i], k, 1);

		int q8_class = matmul_kernel_q8_class(j->kernel);
		if (q8_class) {
			if (!xq_by_class[q8_class])
				xq_by_class[q8_class] =
					cpu_matmul_quantize_x(&local_scratch[q8_class], q8_class, xf, k);
			j->xq = xq_by_class[q8_class];
		}
	}

	if (cpu_matmul_multi_grouped(p, &mj, w_types, n_list, n_matmuls))
		return OK;

	tpool_parallel_for(p->pool, total_rows, CPU_MATMUL_MIN_ROWS_PER_THREAD, cpu_matmul_multi_worker,
					   &mj);

	return OK;
}

static status_code cpu_matmul_multi_run(backend *self, cpu_matmul_multi_job *mj,
										const uint32_t *w_types, const int *n_list, int n_matmuls) {
	cpu_priv *p			 = self->priv;
	int		  total_rows = mj->row_offset[n_matmuls];
	if (!p->pool ||
		(size_t)mj->jobs[0].m * (size_t)total_rows < 2 * CPU_MATMUL_MIN_ROWS_PER_THREAD) {
		for (int i = 0; i < n_matmuls; i++) {
			cpu_matmul_job *j = &mj->jobs[i];
			if (j->n == 0)
				continue;
			cpu_matmul_rows_worker(0, j->n, -1, j);
		}
		return OK;
	}
	if (cpu_matmul_multi_grouped(p, mj, w_types, n_list, n_matmuls))
		return OK;
	tpool_parallel_for(p->pool, total_rows, CPU_MATMUL_MIN_ROWS_PER_THREAD, cpu_matmul_multi_worker,
					   mj);
	return OK;
}

status_code cpu_matmul_independent(backend *self, const backend_matmul_task *tasks, int n_tasks,
								   int k) {
	cpu_priv *p = self->priv;
	for (int first = 0; first < n_tasks; first += CPU_MATMUL_MULTI_MAX) {
		const int			 count = MIN(CPU_MATMUL_MULTI_MAX, n_tasks - first);
		cpu_matmul_multi_job mj	   = {.n_matmuls = count};
		uint32_t			 w_types[CPU_MATMUL_MULTI_MAX];
		int					 n_list[CPU_MATMUL_MULTI_MAX];
		for (int i = 0; i < count; i++) {
			const backend_matmul_task *task = &tasks[first + i];
			cpu_matmul_job			  *job	= &mj.jobs[i];
			w_types[i]						= task->w_type;
			n_list[i]						= task->n;
			mj.row_offset[i + 1]			= mj.row_offset[i] + task->n;
			cpu_matmul_job_init(job, task->w, task->w_type, task->x, task->y, task->n, k, 1);
			const int q8_class = matmul_kernel_q8_class(job->kernel);
			if (q8_class)
				job->xq = cpu_matmul_quantize_x(&p->matmul_task_scratch[i], q8_class, task->x, k);
		}
		status_code st = cpu_matmul_multi_run(self, &mj, w_types, n_list, count);
		if (st != OK)
			return st;
	}
	return OK;
}

status_code cpu_matmul_multi_batch(backend *self, const buffer **w, const uint32_t *w_types,
								   const buffer *x, buffer **y, const int *n_list, int k,
								   int n_matmuls, int m) {
	if (m <= 1) {
		buffer *y1[CPU_MATMUL_MULTI_MAX];
		for (int i = 0; i < n_matmuls; i++)
			y1[i] = y[i];
		return cpu_matmul_multi(self, w, w_types, x, y1, n_list, k, n_matmuls);
	}

	cpu_priv	*p	= self->priv;
	const float *xf = cpu_f32(x);

	if (n_matmuls > CPU_MATMUL_MULTI_MAX)
		return ERR_INVALID_ARG;

	quant_scratch *local_scratch  = p->matmul_multi_scratch;
	void		  *xq_by_class[4] = {NULL, NULL, NULL, NULL};
	const void	  *packed		  = NULL;
	const void	  *last_xq		  = NULL;

	cpu_matmul_multi_job mj = {.n_matmuls = n_matmuls};
	mj.row_offset[0]		= 0;
	for (int i = 0; i < n_matmuls; i++) {
		cpu_matmul_job *j = &mj.jobs[i];
		cpu_matmul_job_init(j, cpu_bytes(w[i]), w_types[i], xf, cpu_f32(y[i]), n_list[i], k, m);

		int q8_class = matmul_kernel_q8_class(j->kernel);
		if (q8_class) {
			if (!xq_by_class[q8_class]) {
				size_t row_stride	  = cpu_matmul_xq_row_stride(q8_class, k);
				xq_by_class[q8_class] = cpu_matmul_quantize_x_rows(self, &local_scratch[q8_class],
																   q8_class, xf, k, m, row_stride);
			}
			cpu_matmul_job_set_xq(j, xq_by_class[q8_class], cpu_matmul_xq_row_stride(q8_class, k),
								  q8_class);
		}
		if (i > 0 && last_xq != j->xq)
			packed = NULL;
		last_xq				 = j->xq;
		mj.row_offset[i + 1] = mj.row_offset[i] + n_list[i];
		status_code st		 = cpu_matmul_job_pack(p, j, &packed);
		if (st != OK)
			return st;
	}

	return cpu_matmul_multi_run(self, &mj, w_types, n_list, n_matmuls);
}

static status_code cpu_matmul_batch_prequant(backend *self, const void *W, uint32_t w_type,
											 const void *xq, size_t xq_row_stride, float *yf, int n,
											 int k, int m);

status_code cpu_matmul(backend *self, const buffer *w, uint32_t w_type, const buffer *x, buffer *y,
					   int n, int k) {
	return cpu_matmul_batch(self, w, w_type, x, y, n, k, 1);
}
status_code cpu_matmul_residual(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
								const buffer *residual, buffer *y, int n, int k) {
	const void	*W	= cpu_bytes(w);
	const float *xf = cpu_f32(x);
	float		*yf = cpu_f32(y);
	const float *rf = cpu_f32(residual);

	cpu_matmul_threaded_bias_residual(self, W, w_type, xf, yf, n, k, NULL, rf);
	return OK;
}

static status_code cpu_matmul_batch_prequant(backend *self, const void *W, uint32_t w_type,
											 const void *xq, size_t xq_row_stride, float *yf, int n,
											 int k, int m) {
	cpu_priv	  *p = self->priv;
	cpu_matmul_job job;
	cpu_matmul_job_init(&job, W, w_type, NULL, yf, n, k, m);
	int q8_class = matmul_kernel_q8_class(job.kernel);
	if (!q8_class)
		return ERR_UNSUPPORTED;
	cpu_matmul_job_set_xq(&job, xq, xq_row_stride, q8_class);
	return cpu_matmul_job_execute(p, &job);
}

static status_code cpu_matmul_multi_prequant(backend *self, const void **W, const uint32_t *w_types,
											 const void *xq, size_t xq_row_stride, float **yf,
											 const int *n_list, int k, int n_matmuls, int m) {
	if (n_matmuls == 1)
		return cpu_matmul_batch_prequant(self, W[0], w_types[0], xq, xq_row_stride, yf[0],
										 n_list[0], k, m);

	cpu_priv			*p		   = self->priv;
	const void			*packed	   = NULL;
	int					 last_kind = -1;
	cpu_matmul_multi_job mj		   = {.n_matmuls = n_matmuls};
	mj.row_offset[0]			   = 0;
	for (int i = 0; i < n_matmuls; i++) {
		cpu_matmul_job *j = &mj.jobs[i];
		cpu_matmul_job_init(j, W[i], w_types[i], NULL, yf[i], n_list[i], k, m);
		int q8_class = matmul_kernel_q8_class(j->kernel);
		if (!q8_class)
			return ERR_UNSUPPORTED;
		cpu_matmul_job_set_xq(j, xq, xq_row_stride, q8_class);
		int kind = cpu_is_qk_repacked(w_types[i]);
		if (kind != last_kind)
			packed = NULL;
		last_kind			 = kind;
		mj.row_offset[i + 1] = mj.row_offset[i] + n_list[i];
		status_code st		 = cpu_matmul_job_pack(p, j, &packed);
		if (st != OK)
			return st;
	}
	return cpu_matmul_multi_run(self, &mj, w_types, n_list, n_matmuls);
}

status_code cpu_matmul_batch(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
							 buffer *y, int n, int k, int m) {
	cpu_priv	*p	= self->priv;
	const float *xf = cpu_f32(x);
	float		*yf = cpu_f32(y);
	const void	*W	= cpu_bytes(w);

	cpu_matmul_job job;
	cpu_matmul_job_init(&job, W, w_type, xf, yf, n, k, m);
	status_code fst = cpu_matmul_job_pack_fused(p, &job);
	if (fst != OK)
		return fst;

	int q8_class = matmul_kernel_q8_class(job.kernel);
	if (!job.packing && q8_class) {
		size_t stride = cpu_matmul_xq_row_stride(q8_class, k);
		cpu_matmul_job_set_xq(
			&job, cpu_matmul_quantize_x_rows(self, &p->qscratch, q8_class, xf, k, m, stride),
			stride, q8_class);
	}
	return cpu_matmul_job_execute(p, &job);
}

status_code cpu_prequantize_x(backend *self, const buffer *x, int k, uint32_t q8_type,
							  buffer *x_q8_out) {
	cpu_priv *p = self->priv;

	int q8_class;
	switch (q8_type) {
	case GGML_TYPE_Q8_0:
		q8_class = QUANT_ACT_Q8_0;
		break;
	case GGML_TYPE_Q8_1:
		q8_class = QUANT_ACT_Q8_1;
		break;
	case GGML_TYPE_Q8_K:
		q8_class = QUANT_ACT_Q8_K;
		break;
	default:
		return ERR_UNSUPPORTED;
	}

	size_t need = cpu_matmul_xq_row_stride(q8_class, k);
	grow_buf_ensure(&p->xq8_buf, need, 1);
	cpu_quantize_class(cpu_f32(x), p->xq8_buf.p, k, q8_class);
	x_q8_out->handle   = p->xq8_buf.p;
	x_q8_out->size	   = need;
	x_q8_out->host_ptr = NULL;
	x_q8_out->owner	   = NULL;
	return OK;
}

status_code cpu_matmul_qonly(backend *self, const buffer *w, uint32_t w_type, const buffer *x_q8,
							 uint32_t q8_type, buffer *y, int n, int k, int m) {
	UNUSED(self);
	const quant_type_info *entry = matmul_kernel_lookup(w_type);
	if (!entry)
		return ERR_UNSUPPORTED;
	uint32_t want_q8 = cpu_matmul_q8_expected_type(matmul_kernel_q8_class(entry));
	if (!want_q8 || q8_type != want_q8)
		return ERR_INVALID_ARG;
	if (m <= 0)
		m = 1;
	size_t xq_row_stride_blocks = (size_t)(k / 32);
	int	   y_row_stride			= n;
	entry->qonly_fn(cpu_bytes(w), x_q8->handle, xq_row_stride_blocks, cpu_f32(y), y_row_stride, n,
					k, m);
	return OK;
}

status_code cpu_matmul_thread_local(backend *self, const void *W, uint32_t w_type, const float *x,
									float *y, int n, int k, int tid) {
	cpu_priv *p = self->priv;
	if (!p)
		return ERR_INVALID_ARG;
	quant_scratch *qs = cpu_scratch_for_tid(p, tid);
	cpu_matmul_one(W, w_type, x, y, n, k, qs);
	return OK;
}

status_code cpu_matmul_ffn_down(backend *self, const buffer *w, uint32_t w_type, const buffer *gate,
								const buffer *up, buffer *y, int n, int k, int activation) {
	cpu_priv	*p		= self->priv;
	const void	*W		= cpu_bytes(w);
	const float *gate_f = cpu_f32(gate);
	const float *up_f	= cpu_f32(up);
	float		*yf		= cpu_f32(y);

	grow_buf_ensure(&p->residual_tmp, (size_t)k * sizeof(float), 64);
	float *act = p->residual_tmp.p;

	cpu_ffn_down_act_args a		  = {.g = gate_f, .u = up_f, .o = act, .activation = activation};
	int					  cur_tid = tpool_current_tid();
	if (p->pool && k >= 2 * CPU_ELEMWISE_MIN_PER_THREAD) {
		tpool_parallel_for(p->pool, k, CPU_ELEMWISE_MIN_PER_THREAD, cpu_ffn_down_act_chunk, &a);
	} else {
		cpu_ffn_down_act_chunk(0, k, cur_tid, &a);
	}

	cpu_matmul_threaded_bias_residual(self, W, w_type, act, yf, n, k, NULL, NULL);
	return OK;
}

static void ffn_actq_row(const float *g, const float *u, uint8_t *xq, int k, int activation,
						 int q8_class) {
	float tmp[FFN_ACTQ_TILE];
	for (int b = 0; b < k; b += FFN_ACTQ_TILE) {
		int					  n = k - b < FFN_ACTQ_TILE ? k - b : FFN_ACTQ_TILE;
		cpu_ffn_down_act_args a = {.g = g + b, .u = u + b, .o = tmp, .activation = activation};
		cpu_ffn_down_act_chunk(0, n, 0, &a);
		if (q8_class == QUANT_ACT_Q8_K) {
			quantize_q8_k(tmp, (q8_k_block *)(xq + (size_t)(b / 256) * sizeof(q8_k_block)), 256);
			continue;
		}
		size_t esz = (q8_class == QUANT_ACT_Q8_0) ? sizeof(q8_0_block) : sizeof(q8_1_block);
		for (int j = 0; j < n; j += 32) {
			void *dst = xq + (size_t)((b + j) / 32) * esz;
			if (q8_class == QUANT_ACT_Q8_0)
				quantize_q8_0(tmp + j, (q8_0_block *)dst, 32);
			else
				quantize_q8_1(tmp + j, dst, 32);
		}
	}
}

static void cpu_ffn_actq_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_ffn_actq_job *j = ctx;
	for (int i = begin; i < end; i++) {
		const float *g = j->g + (size_t)i * (j->fused ? 2 * j->k : j->k);
		const float *u = j->fused ? g + j->k : j->u + (size_t)i * j->k;
		ffn_actq_row(g, u, j->xq + (size_t)i * j->stride, j->k, j->activation, j->q8_class);
	}
}

static status_code cpu_matmul_ffn_down_impl(backend *self, const buffer *w, uint32_t w_type,
											const buffer *gate, const buffer *up, buffer *y, int n,
											int k, int activation, int m, int fused) {
	cpu_priv *p = self->priv;
	if (m <= 0)
		return ERR_INVALID_ARG;
	const quant_type_info *entry	= matmul_kernel_lookup(w_type);
	int					   q8_class = matmul_kernel_q8_class(entry);
	if (!fused && m == 1 && !q8_class)
		return cpu_matmul_ffn_down(self, w, w_type, gate, up, y, n, k, activation);
	const float *gate_f = cpu_f32(gate);
	const float *up_f	= fused ? NULL : cpu_f32(up);
	const void	*W		= cpu_bytes(w);
	float		*yf		= cpu_f32(y);

	if (q8_class) {
		size_t stride = cpu_matmul_xq_row_stride(q8_class, k);
		quant_scratch_ensure(&p->qscratch, (size_t)m * stride);
		uint8_t *xq = p->qscratch.q8_buf.p;
		if (p->pool && m >= 2 * CPU_QUANTIZE_MIN_ROWS_PER_THREAD) {
			cpu_ffn_actq_job job = {.g			= gate_f,
									.u			= up_f,
									.xq			= xq,
									.k			= k,
									.stride		= stride,
									.activation = activation,
									.q8_class	= q8_class,
									.fused		= fused};
			tpool_parallel_for(p->pool, m, CPU_QUANTIZE_MIN_ROWS_PER_THREAD, cpu_ffn_actq_chunk,
							   &job);
		} else {
			for (int i = 0; i < m; i++) {
				const float *g = gate_f + (size_t)i * (fused ? 2 * k : k);
				const float *u = fused ? g + k : up_f + (size_t)i * k;
				ffn_actq_row(g, u, xq + (size_t)i * stride, k, activation, q8_class);
			}
		}
		return cpu_matmul_batch_prequant(self, W, w_type, xq, stride, yf, n, k, m);
	}

	grow_buf_ensure(&p->residual_tmp, (size_t)m * (size_t)k * sizeof(float), 64);
	float *act	   = p->residual_tmp.p;
	int	   cur_tid = tpool_current_tid();
	if (fused) {
		for (int i = 0; i < m; i++) {
			const float			 *g = gate_f + (size_t)i * 2 * k;
			cpu_ffn_down_act_args a = {
				.g = g, .u = g + k, .o = act + (size_t)i * k, .activation = activation};
			cpu_ffn_down_act_chunk(0, k, cur_tid, &a);
		}
	} else {
		cpu_ffn_down_act_args a		= {.g = gate_f, .u = up_f, .o = act, .activation = activation};
		int					  total = m * k;
		if (p->pool && total >= 2 * CPU_ELEMWISE_MIN_PER_THREAD) {
			tpool_parallel_for(p->pool, total, CPU_ELEMWISE_MIN_PER_THREAD, cpu_ffn_down_act_chunk,
							   &a);
		} else {
			cpu_ffn_down_act_chunk(0, total, cur_tid, &a);
		}
	}

	buffer act_b = {0};
	act_b.handle = act;
	act_b.owner	 = self;
	act_b.size	 = (size_t)m * (size_t)k * sizeof(float);
	return cpu_matmul_batch(self, w, w_type, &act_b, y, n, k, m);
}

status_code cpu_matmul_ffn_down_batch(backend *self, const buffer *w, uint32_t w_type,
									  const buffer *gate, const buffer *up, buffer *y, int n, int k,
									  int activation, int m) {
	return cpu_matmul_ffn_down_impl(self, w, w_type, gate, up, y, n, k, activation, m, 0);
}

status_code cpu_matmul_ffn_down_fused_batch(backend *self, const buffer *w, uint32_t w_type,
											const buffer *gate_up, buffer *y, int n, int k,
											int activation, int m) {
	return cpu_matmul_ffn_down_impl(self, w, w_type, gate_up, NULL, y, n, k, activation, m, 1);
}

#if !defined(__aarch64__) || defined(CPU_SCALAR_GENERIC)
static float attn_flash_dot_f16_f32(const float *q, const uint16_t *k, int n) {
	double sumf = 0.0;
	float  tx[64];
	int	   i = 0;
	for (; i + 64 <= n; i += 64) {
		for (int j = 0; j < 64; j++)
			tx[j] = f16_to_f32(k[i + j]);
		sumf += (double)num_dot_f32(q + i, tx, 64);
	}
	if (i < n) {
		int nr = n - i;
		for (int j = 0; j < nr; j++)
			tx[j] = f16_to_f32(k[i + j]);
		sumf += (double)num_dot_f32(q + i, tx, nr);
	}
	return (float)sumf;
}

void cpu_attention_flash_f16_llama(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
								   const float *qh, float *out_h, int head_dim, int n_pos,
								   float scale) {
	float M = -INFINITY;
	float S = 0.0f;
	float VKQ[HEAD_DIM_MAX];
	memset(VKQ, 0, (size_t)head_dim * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const uint16_t *kt	 = k_slice + ((size_t)t * kv_stride);
		const uint16_t *vt	 = v_slice + ((size_t)t * kv_stride);
		float			s	 = attn_flash_dot_f16_f32(qh, kt, head_dim) * scale;
		float			Mold = M;
		float			ms	 = 1.0f;
		float			vs	 = 1.0f;
		if (s > M) {
			M  = s;
			ms = expf(Mold - M);
			for (int d = 0; d < head_dim; d++)
				VKQ[d] *= ms;
		} else {
			vs = expf(s - M);
		}
		for (int d = 0; d < head_dim; d++)
			VKQ[d] = fmaf(f16_to_f32(vt[d]), vs, VKQ[d]);
		S = fmaf(S, ms, vs);
	}
	float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
	for (int d = 0; d < head_dim; d++)
		out_h[d] = VKQ[d] * S_inv;
}

#endif

void cpu_attention_inner_f32_fallback(const float *k_slice, const float *v_slice, int kv_stride,
									  const int *key_pos, const float *qh, float *out_h,
									  int head_dim, int n_pos, float scale, int flash_attn,
									  float *scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX];
		memset(VKQ, 0, (size_t)head_dim * sizeof(float));
		for (int t = 0; t < n_pos; t++) {
			float ss =
				dot_f32(qh, k_slice + cpu_kv_row_offset(key_pos, t, kv_stride), head_dim) * scale;
			float M_new = fmaxf(ss, M);
			float alpha = (S > 0.0f) ? num_expf(M - M_new) : 1.0f;
			float vs	= num_expf(ss - M_new);
			if (alpha != 1.0f)
				for (int d = 0; d < head_dim; d++)
					VKQ[d] *= alpha;
			const float *vt = v_slice + cpu_kv_row_offset(key_pos, t, kv_stride);
			for (int d = 0; d < head_dim; d++)
				VKQ[d] = fmaf(vs, vt[d], VKQ[d]);
			M = M_new;
			S = fmaf(S, alpha, vs);
		}
		float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
		for (int d = 0; d < head_dim; d++)
			out_h[d] = VKQ[d] * S_inv;
		return;
	}

	for (int t = 0; t < n_pos; t++)
		scores[t] =
			dot_f32(qh, k_slice + cpu_kv_row_offset(key_pos, t, kv_stride), head_dim) * scale;
	float inv = softmax_masked(scores, n_pos);
	memset(out_h, 0, (size_t)head_dim * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const float *vt = v_slice + cpu_kv_row_offset(key_pos, t, kv_stride);
		for (int d = 0; d < head_dim; d++)
			out_h[d] = fmaf(scores[t], vt[d], out_h[d]);
	}
	for (int d = 0; d < head_dim; d++)
		out_h[d] *= inv;
}

cpu_attn_batch_job cpu_full_attn_job(backend *self, const buffer *q, const buffer *k,
									 const buffer *v, buffer *out, int n_heads, int n_kv_heads,
									 int head_dim, int n_rows, int flash_attn, float scale) {
	cpu_priv	*p	= self->priv;
	const float *kf = cpu_f32(k), *vf = cpu_f32(v);
	return (cpu_attn_batch_job){.klf_base	= kf,
								.vlf_base	= vf,
								.qf			= cpu_f32(q),
								.outf		= cpu_f32(out),
								.n_groups	= n_heads / n_kv_heads,
								.head_dim	= head_dim,
								.hd_stride	= n_kv_heads * head_dim,
								.n_heads	= n_heads,
								.m			= n_rows,
								.n_keys		= n_rows,
								.flash_attn = flash_attn,
								.scale		= scale,
								.kvh_stride = head_dim,
								.p			= p,
								.kv_rows	= n_rows,
								.kv_f32		= 1};
}

status_code cpu_attention(backend *self, const buffer *q, const buffer *k_cache,
						  const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
						  int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
						  int n_kv_heads_active) {
	return cpu_attention_impl(self, q, k_cache, v_cache, out, layer, pos, n_heads, n_kv_heads,
							  head_dim, n_ctx, flash_attn, scale, 0, n_kv_heads_active);
}

status_code cpu_attention_swa(backend *self, const buffer *q, const buffer *k_cache,
							  const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							  int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							  int sliding_window, int n_kv_heads_active) {
	return cpu_attention_impl(self, q, k_cache, v_cache, out, layer, pos, n_heads, n_kv_heads,
							  head_dim, n_ctx, flash_attn, scale, sliding_window,
							  n_kv_heads_active);
}

status_code cpu_attention_batch(backend *self, const buffer *q, const buffer *k_cache,
								const buffer *v_cache, buffer *out, int layer, int pos_start,
								int n_heads, int n_kv_heads, int head_dim, int n_ctx,
								int flash_attn, float scale, int n_kv_heads_active, int m) {
	return cpu_attention_batch_impl(self, q, k_cache, v_cache, out, layer, pos_start, n_heads,
									n_kv_heads, head_dim, n_ctx, flash_attn, scale, 0,
									n_kv_heads_active, m);
}

status_code cpu_attention_swa_batch(backend *self, const buffer *q, const buffer *k_cache,
									const buffer *v_cache, buffer *out, int layer, int pos_start,
									int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									int flash_attn, float scale, int sliding_window,
									int n_kv_heads_active, int m) {
	return cpu_attention_batch_impl(self, q, k_cache, v_cache, out, layer, pos_start, n_heads,
									n_kv_heads, head_dim, n_ctx, flash_attn, scale, sliding_window,
									n_kv_heads_active, m);
}

status_code cpu_attention_full_batch(backend *self, const buffer *q, const buffer *k,
									 const buffer *v, buffer *out, int n_heads, int n_kv_heads,
									 int head_dim, int n_rows, int flash_attn, float scale) {
	if (n_rows < 1 || n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0 || head_dim < 1 ||
		head_dim > HEAD_DIM_MAX)
		return ERR_INVALID_ARG;
	cpu_attn_batch_job job	 = cpu_full_attn_job(self, q, k, v, out, n_heads, n_kv_heads, head_dim,
												 n_rows, flash_attn, scale);
	cpu_priv		  *p	 = self->priv;
	int				   total = n_rows * n_heads;
	if (p->pool && p->thread_scratch && tpool_current_tid() < 0 && total >= 2)
		tpool_parallel_for(p->pool, total, 1, cpu_attn_batch_chunk, &job);
	else
		cpu_attn_batch_chunk(0, total, 0, &job);
	return OK;
}

status_code cpu_attention_selected_batch(backend *self, const buffer *q, const buffer *k,
										 const buffer *v, const int *key_pos, buffer *out,
										 int n_heads, int n_kv_heads, int head_dim, int n_keys,
										 int n_q, int flash_attn, float scale) {
	if (n_keys < 1 || n_q < 1 || n_heads < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0 ||
		head_dim < 1 || head_dim > HEAD_DIM_MAX)
		return ERR_INVALID_ARG;
	cpu_priv		  *p  = self->priv;
	const float		  *kf = cpu_f32(k), *vf = cpu_f32(v);
	cpu_attn_batch_job job		   = {.klf_base		= kf,
									  .vlf_base		= vf,
									  .key_pos		= key_pos,
									  .qf			= cpu_f32(q),
									  .outf			= cpu_f32(out),
									  .n_groups		= n_heads / n_kv_heads,
									  .head_dim		= head_dim,
									  .hd_stride	= n_kv_heads * head_dim,
									  .n_heads		= n_heads,
									  .pos_start	= n_keys - 1,
									  .m			= n_q,
									  .flash_attn	= flash_attn,
									  .decode_order = 1,
									  .scale		= scale,
									  .kvh_stride	= head_dim,
									  .p			= p,
									  .kv_f32		= 1};
	int				   total	   = n_q * n_heads;
	int				   cur_tid	   = tpool_current_tid();
	int				   can_recurse = cur_tid < 0;
	if (can_recurse && p->pool && p->thread_scratch && total >= 2)
		tpool_parallel_for(p->pool, total, 1, cpu_attn_batch_chunk, &job);
	else
		cpu_attn_batch_chunk(0, total, 0, &job);
	return OK;
}

status_code cpu_add_batch(backend *self, buffer *x, const buffer *y, int n, int m) {
	cpu_priv		 *p	  = self->priv;
	cpu_add_batch_job job = {.x = cpu_f32(x), .y = cpu_f32(y), .n = n};
	cpu_run_batch(p->pool, m, cpu_add_batch_chunk, &job);
	return OK;
}

status_code cpu_rmsnorm_add_batch(backend *self, const buffer *x, const buffer *w,
								  const buffer *residual, buffer *y, int n, float eps,
								  float out_scale, int m) {
	cpu_priv				 *p	  = self->priv;
	cpu_rmsnorm_add_batch_job job = {.x			= cpu_f32(x),
									 .w			= cpu_f32(w),
									 .residual	= cpu_f32(residual),
									 .y			= cpu_f32(y),
									 .n			= n,
									 .eps		= eps,
									 .out_scale = out_scale};
	cpu_run_batch(p->pool, m, cpu_rmsnorm_add_batch_chunk, &job);
	return OK;
}

status_code cpu_argmax(backend *self, const buffer *logits, int n, int32_t *out_idx) {
	UNUSED(self);
	*out_idx = cpu_argmax_f32(cpu_f32(logits), n);
	return OK;
}

status_code cpu_rope(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
					 const float *rope_cos_base, const float *rope_sin_base) {
	int			 half	  = head_dim / 2;
	const float *rope_cos = rope_cos_base + ((size_t)pos * half);
	const float *rope_sin = rope_sin_base + ((size_t)pos * half);
	cpu_rope_one(cpu_f32(vec), n_heads, head_dim, rope_cos, rope_sin, self->rope_neox);
	return OK;
}

status_code cpu_rope_qk(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
						int head_dim, int pos, const float *rope_cos_base,
						const float *rope_sin_base) {
	int			 half	  = head_dim / 2;
	const float *rope_cos = rope_cos_base + ((size_t)pos * half);
	const float *rope_sin = rope_sin_base + ((size_t)pos * half);
	int			 neox	  = self->rope_neox;
	cpu_rope_one(cpu_f32(q), n_heads, head_dim, rope_cos, rope_sin, neox);
	cpu_rope_one(cpu_f32(k), n_kv_heads, head_dim, rope_cos, rope_sin, neox);
	return OK;
}

void cpu_rope_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rope_batch_job *j	 = ctx;
	int					half = j->head_dim / 2;
	int					neox = j->rope_neox;
	for (int row = begin; row < end; row++) {
		int			 pos = j->pos_start + row;
		const float *rc	 = j->rope_cos_base + ((size_t)pos * half);
		const float *rs	 = j->rope_sin_base + ((size_t)pos * half);
		cpu_rope_one(j->vec + ((size_t)row * j->n_heads * j->head_dim), j->n_heads, j->head_dim, rc,
					 rs, neox);
	}
}

void cpu_rope_qk_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_rope_qk_batch_job *j	= ctx;
	int					   half = j->head_dim / 2;
	int					   neox = j->rope_neox;
	for (int row = begin; row < end; row++) {
		int			 pos = j->pos_start + row;
		const float *rc	 = j->rope_cos_base + ((size_t)pos * half);
		const float *rs	 = j->rope_sin_base + ((size_t)pos * half);
		cpu_rope_one(j->q + ((size_t)row * j->n_heads * j->head_dim), j->n_heads, j->head_dim, rc,
					 rs, neox);
		cpu_rope_one(j->k + ((size_t)row * j->n_kv_heads * j->head_dim), j->n_kv_heads, j->head_dim,
					 rc, rs, neox);
	}
}

status_code cpu_rope_batch(backend *self, buffer *vec, int n_heads, int head_dim, int pos_start,
						   const float *rope_cos_base, const float *rope_sin_base, int m) {
	cpu_priv		  *p   = self->priv;
	cpu_rope_batch_job job = {.vec			 = cpu_f32(vec),
							  .n_heads		 = n_heads,
							  .head_dim		 = head_dim,
							  .pos_start	 = pos_start,
							  .rope_cos_base = rope_cos_base,
							  .rope_sin_base = rope_sin_base,
							  .rope_neox	 = self->rope_neox};
	cpu_run_batch(p->pool, m, cpu_rope_batch_chunk, &job);
	return OK;
}

status_code cpu_rope_qk_batch(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
							  int head_dim, int pos_start, const float *rope_cos_base,
							  const float *rope_sin_base, int m) {
	cpu_priv			 *p	  = self->priv;
	cpu_rope_qk_batch_job job = {.q				= cpu_f32(q),
								 .k				= cpu_f32(k),
								 .n_heads		= n_heads,
								 .n_kv_heads	= n_kv_heads,
								 .head_dim		= head_dim,
								 .pos_start		= pos_start,
								 .rope_cos_base = rope_cos_base,
								 .rope_sin_base = rope_sin_base,
								 .rope_neox		= self->rope_neox};
	cpu_run_batch(p->pool, m, cpu_rope_qk_batch_chunk, &job);
	return OK;
}

status_code cpu_rope_ext_batch(backend *self, buffer *vec, int n_heads, int head_dim, int pos_start,
							   const float *rope_cos_base, const float *rope_sin_base,
							   const float *freq_factors, int m) {
	if (m <= 1)
		return cpu_rope_ext(self, vec, n_heads, head_dim, pos_start, rope_cos_base, rope_sin_base,
							freq_factors);

	cpu_priv	*p		  = self->priv;
	const float *cs_table = NULL;
	if (freq_factors) {
		int	   half		   = head_dim / 2;
		size_t row_elems   = (size_t)half * 2;
		size_t need_elems  = (size_t)m * row_elems;
		bool   cache_valid = p->rope_cs.batch_cs.p && p->rope_cs.batch_head_dim == head_dim &&
							 p->rope_cs.batch_pos_start == (uint32_t)pos_start &&
							 p->rope_cs.batch_rows == (uint32_t)m &&
							 p->rope_cs.batch_theta == self->rope_theta &&
							 p->rope_cs.batch_freq_factors == freq_factors;
		if (p->rope_cs.batch_cs.cap < need_elems * sizeof(float)) {
			grow_buf_ensure(&p->rope_cs.batch_cs, need_elems * sizeof(float), 1);
			cache_valid = 0;
		}
		if (!cache_valid) {
			double theta_scale = (double)powf(self->rope_theta, -2.0f / (float)head_dim);
			for (int r = 0; r < m; r++)
				rope_cs_fill((float *)p->rope_cs.batch_cs.p + (size_t)r * row_elems, half,
							 pos_start + r, theta_scale, freq_factors);
			p->rope_cs.batch_head_dim	  = head_dim;
			p->rope_cs.batch_pos_start	  = pos_start;
			p->rope_cs.batch_rows		  = m;
			p->rope_cs.batch_theta		  = self->rope_theta;
			p->rope_cs.batch_freq_factors = freq_factors;
		}
		cs_table = p->rope_cs.batch_cs.p;
	}
	cpu_rope_ext_batch_job job = {.base			= cpu_f32(vec),
								  .n_heads		= n_heads,
								  .head_dim		= head_dim,
								  .row_stride	= n_heads * head_dim,
								  .pos_start	= pos_start,
								  .theta		= self->rope_theta,
								  .neox			= self->rope_neox,
								  .freq_factors = freq_factors,
								  .cos_base		= rope_cos_base,
								  .sin_base		= rope_sin_base,
								  .cs_table		= cs_table};
	cpu_run_batch(p->pool, m, cpu_rope_ext_batch_chunk, &job);
	return OK;
}

status_code cpu_add_inplace(backend *self, buffer *x, const buffer *y, int n) {
	cpu_priv *p		  = self->priv;
	float	 *args[2] = {cpu_f32(x), cpu_f32(y)};
	cpu_run_batch_full(p->pool, n, CPU_ELEMWISE_MIN_PER_THREAD, 2 * CPU_ELEMWISE_MIN_PER_THREAD,
					   cpu_add_inplace_chunk, args);
	return OK;
}

status_code cpu_matmul_vec(backend *self, const backend_weight *w, const float *x, float *y, int n,
						   int k) {
	buffer xb = buffer_host_view(self, (void *)x, (size_t)k * sizeof(float));
	buffer yb = buffer_host_view(self, y, (size_t)n * sizeof(float));
	return self->matmul(self, w->buf, w->type, &xb, &yb, n, k);
}

status_code cpu_hc_init(backend *self, const hc_init_host_desc *d) {
	UNUSED(self);
	for (int h = 0; h < d->n_hc; h++)
		memcpy(d->hc + (size_t)h * d->dim, d->x, (size_t)d->dim * sizeof(float));
	return OK;
}

static float f16_to_f32_table[65536];

static inline uint32_t f32_to_bits(float f) {
	union {
		float	 v;
		uint32_t b;
	} u = {.v = f};
	return u.b;
}

static inline float f32_from_bits(uint32_t b) {
	union {
		uint32_t b;
		float	 v;
	} u = {.b = b};
	return u.v;
}

static float f16_to_f32_compute(uint16_t h) {
	uint32_t w			  = (uint32_t)h << 16;
	uint32_t sign		  = w & 0x80000000u;
	uint32_t two_w		  = w + w;
	uint32_t exp_offset	  = 0xE0u << 23;
	float	 exp_scale	  = 0x1.0p-112f;
	float	 normalized	  = f32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
	uint32_t magic_mask	  = 126u << 23;
	float	 denormalized = f32_from_bits((two_w >> 17) | magic_mask) - 0.5f;
	uint32_t cutoff		  = 1u << 27;
	uint32_t bits		  = two_w < cutoff ? f32_to_bits(denormalized) : f32_to_bits(normalized);
	return f32_from_bits(sign | bits);
}

__attribute__((constructor)) static void f16_to_f32_table_init(void) {
	for (uint32_t h = 0; h < 65536; h++)
		f16_to_f32_table[h] = f16_to_f32_compute((uint16_t)h);
}

float cpu_generic_f16_to_f32(uint16_t h) {
	return f16_to_f32_table[h];
}

float cpu_generic_bf16_to_f32(uint16_t h) {
	union {
		uint32_t u;
		float	 f;
	} v;
	v.u = ((uint32_t)h) << 16;
	return v.f;
}

void cpu_generic_f32_to_f16_row(const float *src, uint16_t *dst, int n) {
	for (int i = 0; i < n; i++)
		dst[i] = f32_to_f16(src[i]);
}

void cpu_generic_scale_f32(float *x, float s, int n) {
	for (int i = 0; i < n; i++)
		x[i] *= s;
}

void cpu_generic_add_scale_f32(float *x, const float *y, float s, int n) {
	for (int i = 0; i < n; i++)
		x[i] = (x[i] + y[i]) * s;
}

void cpu_generic_gdn_decay_accum_f32(float *restrict row, float *restrict mem, float decay,
									 float ks, int n) {
	for (int i = 0; i < n; i++) {
		row[i] *= decay;
		mem[i] = fmaf(row[i], ks, mem[i]);
	}
}

void cpu_generic_gdn_update_accum_f32(float *restrict row, float *restrict y,
									  const float *restrict delta, float ks, float qs, int n) {
	for (int i = 0; i < n; i++) {
		row[i] = fmaf(ks, delta[i], row[i]);
		y[i]   = fmaf(row[i], qs, y[i]);
	}
}

void cpu_generic_gdn_out_norm_f32(float *restrict y, const float *restrict norm_w,
								  const float *restrict z, float inv_rms, int n) {
	for (int i = 0; i < n; i++)
		y[i] = y[i] * inv_rms * norm_w[i] * num_silu(z[i]);
}

void cpu_generic_dequant_q8_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q8_0_block *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float d = f16_to_f32(b[bi].d);
		for (int j = 0; j < 32; j++)
			dst[(bi * 32) + j] = (float)b[bi].qs[j] * d;
	}
}

void cpu_generic_dequant_iq2_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq2_xxs_block *b = blocks;

	uint32_t	   aux32[2];
	const uint8_t *aux8 = (const uint8_t *)aux32;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float d = f16_to_f32(b[bi].d);
		float	   *y = dst + (bi * 256);

		for (int ib32 = 0; ib32 < 8; ++ib32) {
			memcpy(aux32, b[bi].qs + 4 * ib32, 8);
			const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
			for (int l = 0; l < 4; ++l) {
				const uint8_t *grid	 = (const uint8_t *)&ggml_iq2xxs_grid[aux8[l]];
				const uint8_t  signs = ggml_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
				for (int j = 0; j < 8; ++j)
					y[j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
				y += 8;
			}
		}
	}
}

void cpu_generic_dequant_iq3_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq3_xxs_block *b = blocks;

	uint32_t aux32;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d				= f16_to_f32(b[bi].d);
		const uint8_t *qs				= b[bi].qs;
		const uint8_t *scales_and_signs = qs + 64;
		float		  *y				= dst + (bi * 256);

		for (int ib32 = 0; ib32 < 8; ++ib32) {
			memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
			const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
			for (int l = 0; l < 4; ++l) {
				const uint8_t  signs = ggml_ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
				const uint8_t *grid1 = (const uint8_t *)&ggml_iq3xxs_grid[qs[2 * l + 0]];
				const uint8_t *grid2 = (const uint8_t *)&ggml_iq3xxs_grid[qs[2 * l + 1]];
				for (int j = 0; j < 4; ++j) {
					y[j + 0] = db * (float)grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
					y[j + 4] = db * (float)grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
				}
				y += 8;
			}
			qs += 8;
		}
	}
}

void cpu_generic_dequant_iq2_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq2_s_block *b = blocks;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d	 = f16_to_f32(b[bi].d);
		const uint8_t *qs	 = b[bi].qs;
		const uint8_t *qh	 = b[bi].qh;
		const uint8_t *signs = qs + 32;
		float		  *y	 = dst + (bi * 256);

		float db[2];
		for (int ib32 = 0; ib32 < 8; ++ib32) {
			db[0] = d * (0.5f + (float)(b[bi].scales[ib32] & 0xf)) * 0.25f;
			db[1] = d * (0.5f + (float)(b[bi].scales[ib32] >> 4)) * 0.25f;
			for (int l = 0; l < 4; ++l) {
				const float	   dl = db[l / 2];
				const uint8_t *grid =
					(const uint8_t *)&ggml_iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)];
				for (int j = 0; j < 8; ++j)
					y[j] = dl * (float)grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
				y += 8;
			}
			qs += 4;
			signs += 4;
		}
	}
}

void cpu_generic_dequant_iq4_xs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq4_xs_block *b = blocks;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d  = f16_to_f32(b[bi].d);
		const uint8_t *qs = b[bi].qs;
		float		  *y  = dst + (bi * 256);

		for (int ib = 0; ib < 8; ++ib) {
			const int	sl = (b[bi].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf;
			const int	sh = (b[bi].scales_h >> 2 * ib) & 3;
			const float dl = d * ((sl | (sh << 4)) - 32);
			for (int j = 0; j < 16; ++j) {
				y[j]	  = dl * kvalues_iq4nl[qs[j] & 0xf];
				y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
			}
			y += 32;
			qs += 16;
		}
	}
}

#if !defined(__aarch64__) || defined(CPU_SCALAR_GENERIC)
float f16_to_f32(uint16_t h) {
	return cpu_generic_f16_to_f32(h);
}
float bf16_to_f32(uint16_t h) {
	return cpu_generic_bf16_to_f32(h);
}
void f32_to_f16_row(const float *src, uint16_t *dst, int n) {
	cpu_generic_f32_to_f16_row(src, dst, n);
}
void scale_f32(float *x, float s, int n) {
	cpu_generic_scale_f32(x, s, n);
}
void add_scale_f32(float *x, const float *y, float s, int n) {
	cpu_generic_add_scale_f32(x, y, s, n);
}
void gdn_decay_accum_f32(float *restrict row, float *restrict mem, float decay, float ks, int n) {
	cpu_generic_gdn_decay_accum_f32(row, mem, decay, ks, n);
}
void gdn_update_accum_f32(float *restrict row, float *restrict y, const float *restrict delta,
						  float ks, float qs, int n) {
	cpu_generic_gdn_update_accum_f32(row, y, delta, ks, qs, n);
}
void gdn_out_norm_f32(float *restrict y, const float *restrict norm_w, const float *restrict z,
					  float inv_rms, int n) {
	cpu_generic_gdn_out_norm_f32(y, norm_w, z, inv_rms, n);
}
void dequant_q8_0_row(const void *blocks, size_t n_blocks, float *dst) {
	cpu_generic_dequant_q8_0_row(blocks, n_blocks, dst);
}
void dequant_iq2_s_row(const void *blocks, size_t n_blocks, float *dst) {
	cpu_generic_dequant_iq2_s_row(blocks, n_blocks, dst);
}
void dequant_iq2_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	cpu_generic_dequant_iq2_xxs_row(blocks, n_blocks, dst);
}
void dequant_iq3_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	cpu_generic_dequant_iq3_xxs_row(blocks, n_blocks, dst);
}
void dequant_iq4_xs_row(const void *blocks, size_t n_blocks, float *dst) {
	cpu_generic_dequant_iq4_xs_row(blocks, n_blocks, dst);
}
#endif

void cpu_hc_sinkhorn(float comb[HC_SUPPORTED * HC_SUPPORTED], int iters, float eps) {
	enum { HC = HC_SUPPORTED };
	for (int src = 0; src < HC; src++) {
		float *col = comb + src * HC;
		float  mx  = col[0];
		for (int d = 1; d < HC; d++)
			mx = fmaxf(mx, col[d]);
		for (int d = 0; d < HC; d++)
			col[d] = num_expf(col[d] - mx);
		float sum = (col[0] + col[1]) + (col[2] + col[3]);
		for (int d = 0; d < HC; d++)
			col[d] = col[d] / sum + eps;
	}
	for (int it = 0; it < iters; it++) {
		if (it > 0) {
			for (int src = 0; src < HC; src++) {
				float *r   = comb + src * HC;
				float  sum = eps + ((r[0] + r[1]) + (r[2] + r[3]));
				for (int d = 0; d < HC; d++)
					r[d] /= sum;
			}
		}
		for (int d = 0; d < HC; d++) {
			float sum = eps;
			for (int src = 0; src < HC; src++)
				sum += comb[src * HC + d];
			for (int src = 0; src < HC; src++)
				comb[src * HC + d] /= sum;
		}
	}
}

static void mla_heads_chunk(int begin, int end, int tid, void *arg) {
	const mla_job *j	  = arg;
	const int	   n_pos  = j->d->pos + 1;
	const size_t   stride = (size_t)MLA_ABS_HEAD_BLOCK * (n_pos + j->d->kv_lora);
	float		  *sc	  = j->scratch + (size_t)(tid < 0 ? 0 : tid) * stride;
	float		  *lat	  = sc + (size_t)j->width * n_pos;
	for (int block = begin; block < end; block++) {
		const int h0 = block * j->width;
		const int n	 = MIN(j->width, j->d->n_heads - h0);
		for (int h = h0; h < h0 + n; h++)
			mla_absorb_query(j, h);
		mla_abs_block(j, h0, n, sc, lat);
	}
}

void cpu_mla_absorbed_heads(tpool *pool, const mla_absorbed_host_desc *d, const float *q,
							float *q_abs, float *out, float *scratch) {
	const bool parallel =
		pool && tpool_current_tid() < 0 && tpool_n_threads(pool) <= d->n_threads + 1;
	const int n_threads = parallel ? tpool_n_threads(pool) : 1;
	const int width		= MIN(MLA_ABS_HEAD_BLOCK, (d->n_heads + n_threads - 1) / n_threads);
	const int n_blocks	= (d->n_heads + width - 1) / width;
	mla_job job = {.d = d, .q = q, .q_abs = q_abs, .out = out, .scratch = scratch, .width = width};
	if (parallel)
		tpool_parallel_for(pool, n_blocks, 1, mla_heads_chunk, &job);
	else
		mla_heads_chunk(0, n_blocks, -1, &job);
}

void cpu_attention_mla_head(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_mla_job *j = ctx;
	for (int h = begin; h < end; h++) {
		cpu_mla_head_args args = {
			.q_src		  = j->qf + ((size_t)h * j->qk_head),
			.rope_cos	  = j->rope_cos_base + ((size_t)j->pos * j->half_rope),
			.rope_sin	  = j->rope_sin_base + ((size_t)j->pos * j->half_rope),
			.k_b_h		  = cpu_mla_head_weight(j->k_b, j->k_b_type, h, j->qk_nope * j->kv_lora, 0),
			.v_b_h		  = cpu_mla_head_weight(j->v_b, j->v_b_type, h, j->kv_lora * j->v_head, 1),
			.layer_c	  = j->layer_c,
			.k_pe_rot_all = j->k_pe_rot_all,
			.qk_head	  = j->qk_head,
			.qk_nope	  = j->qk_nope,
			.qk_rope	  = j->qk_rope,
			.kv_lora	  = j->kv_lora,
			.v_head		  = j->v_head,
			.total_dim	  = j->kv_lora + j->qk_rope,
			.n_pos		  = j->n_pos,
			.scale		  = j->scale,
		};
		cpu_mla_head_canonical(&args, j->outf + ((size_t)h * j->v_head));
	}
}

void cpu_add_batch_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_add_batch_job *j = ctx;
	int				   n = j->n;
	for (int row = begin; row < end; row++) {
		float		*xr		 = j->x + ((size_t)row * n);
		const float *yr		 = j->y + ((size_t)row * n);
		float		*args[2] = {xr, (float *)yr};
		cpu_add_inplace_chunk(0, n, 0, args);
	}
}

#define ACT_GELU 1

typedef struct {
	const float *x, *vec, *src;
	float		*y;
	int			 dim, heads, head_dim, activation;
	float		 eps;
} row_job;

typedef struct {
	const dense_attention_desc *d;
	const float				   *q, *k0, *v0, *k1, *v1;
	float					   *out;
} attention_job;

typedef struct {
	const im2col_desc *d;
	const float		  *in;
	float			  *col;
} im2col_job;

typedef struct {
	const upsample_shortcut_desc *d;
	const float					 *in;
	float						 *out;
} shortcut_job;

static float activate_one(int activation, float v) {
	if (activation == ACT_GELU)
		return num_gelu_tanh(v);
	return num_silu(v);
}

static void layernorm_modulate_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const row_job *j = ctx;
	for (int r = begin; r < end; r++) {
		const float *x	 = j->x + (size_t)r * j->dim;
		float		*y	 = j->y + (size_t)r * j->dim;
		double		 sum = 0;
		for (int i = 0; i < j->dim; i++)
			sum += x[i];
		float  mean = (float)(sum / j->dim);
		double sq	= 0;
		for (int i = 0; i < j->dim; i++)
			sq += (double)(x[i] - mean) * (x[i] - mean);
		float inv = 1.0f / sqrtf((float)(sq / j->dim) + j->eps);
		for (int i = 0; i < j->dim; i++)
			y[i] = (x[i] - mean) * inv * (1.0f + j->vec[i]);
	}
}

status_code cpu_layernorm_modulate(backend *self, const buffer *x, const buffer *scale, buffer *y,
								   int rows, int dim, float eps) {
	row_job j = {.x = cpu_f32(x), .vec = cpu_f32(scale), .y = cpu_f32(y), .dim = dim, .eps = eps};
	cpu_run_batch(cpu_get_pool(self), rows, layernorm_modulate_rows, &j);
	return OK;
}

static void gated_add_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const row_job *j = ctx;
	for (int r = begin; r < end; r++)
		for (int i = 0; i < j->dim; i++)
			j->y[(size_t)r * j->dim + i] += j->src[(size_t)r * j->dim + i] * num_tanhf(j->vec[i]);
}

status_code cpu_gated_add(backend *self, buffer *x, const buffer *y, const buffer *gate, int rows,
						  int dim) {
	row_job j = {.y = cpu_f32(x), .src = cpu_f32(y), .vec = cpu_f32(gate), .dim = dim};
	cpu_run_batch(cpu_get_pool(self), rows, gated_add_rows, &j);
	return OK;
}

static void add_bias_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const row_job *j = ctx;
	for (int r = begin; r < end; r++)
		for (int i = 0; i < j->dim; i++)
			j->y[(size_t)r * j->dim + i] += j->vec[i];
}

status_code cpu_add_bias(backend *self, buffer *x, const buffer *bias, int rows, int dim) {
	row_job j = {.y = cpu_f32(x), .vec = cpu_f32(bias), .dim = dim};
	cpu_run_batch(cpu_get_pool(self), rows, add_bias_rows, &j);
	return OK;
}

static void activate_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const row_job *j = ctx;
	for (int i = begin; i < end; i++)
		j->y[i] = activate_one(j->activation, j->y[i]);
}

status_code cpu_activate(backend *self, buffer *x, int n, int activation) {
	row_job j = {.y = cpu_f32(x), .activation = activation};
	cpu_run_batch_full(cpu_get_pool(self), n, 1024, 2048, activate_chunk, &j);
	return OK;
}

static void rope_table_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const row_job *j	= ctx;
	int			   half = j->head_dim / 2;
	for (int r = begin; r < end; r++) {
		const float *cs = j->vec + (size_t)r * half * 2;
		rope_rotate_rows(j->y + (size_t)r * j->heads * j->head_dim, j->heads, j->head_dim, half, cs,
						 0);
	}
}

status_code cpu_rope_table(backend *self, buffer *x, const buffer *table, int rows, int heads,
						   int head_dim) {
	row_job j = {.y = cpu_f32(x), .vec = cpu_f32(table), .heads = heads, .head_dim = head_dim};
	cpu_run_batch(cpu_get_pool(self), rows, rope_table_rows, &j);
	return OK;
}

#define DOT_LANES 8

static float dot(const float *a, const float *b, int n) {
	float lanes[DOT_LANES] = {0};
	int	  i				   = 0;
	for (; i + DOT_LANES <= n; i += DOT_LANES)
		for (int l = 0; l < DOT_LANES; l++)
			lanes[l] += a[i + l] * b[i + l];
	float s = 0;
	for (int l = 0; l < DOT_LANES; l++)
		s += lanes[l];
	for (; i < n; i++)
		s += a[i] * b[i];
	return s;
}

static void attention_items(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const attention_job		   *j	   = ctx;
	const dense_attention_desc *d	   = j->d;
	size_t						stride = (size_t)d->n_heads * d->head_dim;
	int							total  = d->n0 + d->n1;
	float						scale  = 1.0f / sqrtf((float)d->head_dim);
	float					   *scores = xnew(float, (size_t)total);
	for (int it = begin; it < end; it++) {
		int			 h	  = it / d->n_q;
		int			 qi	  = it % d->n_q;
		const float *q	  = j->q + (size_t)qi * stride + (size_t)h * d->head_dim;
		float		*o	  = j->out + (size_t)qi * stride + (size_t)h * d->head_dim;
		int			 vis  = d->causal ? qi + 1 : total;
		float		 maxv = -INFINITY;
		for (int c = 0; c < vis; c++) {
			const float *k =
				(c < d->n0 ? j->k0 + (size_t)c * stride : j->k1 + (size_t)(c - d->n0) * stride) +
				(size_t)h * d->head_dim;
			scores[c] = dot(q, k, d->head_dim) * scale;
			maxv	  = MAX(maxv, scores[c]);
		}
		float sum = 0;
		for (int c = 0; c < vis; c++) {
			scores[c] = num_expf(scores[c] - maxv);
			sum += scores[c];
		}
		float inv_sum = 1.0f / sum;
		memset(o, 0, (size_t)d->head_dim * sizeof(float));
		for (int c = 0; c < vis; c++) {
			const float *v =
				(c < d->n0 ? j->v0 + (size_t)c * stride : j->v1 + (size_t)(c - d->n0) * stride) +
				(size_t)h * d->head_dim;
			float w = scores[c] * inv_sum;
			for (int e = 0; e < d->head_dim; e++)
				o[e] += w * v[e];
		}
	}
	xfree(scores);
}

status_code cpu_attention_dense(backend *self, const dense_attention_desc *d) {
	attention_job j = {.d	= d,
					   .q	= cpu_f32(d->q),
					   .k0	= cpu_f32(d->k0),
					   .v0	= cpu_f32(d->v0),
					   .k1	= d->n1 ? cpu_f32(d->k1) : NULL,
					   .v1	= d->n1 ? cpu_f32(d->v1) : NULL,
					   .out = cpu_f32(d->out)};
	cpu_run_batch(cpu_get_pool(self), d->n_q * d->n_heads, attention_items, &j);
	return OK;
}

static void im2col_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const im2col_job  *j = ctx;
	const im2col_desc *d = j->d;
	for (int r = begin; r < end; r++) {
		int	   pixel = d->first_pixel + r;
		int	   y	 = pixel / d->width;
		int	   x	 = pixel % d->width;
		float *dst	 = j->col + (size_t)r * 9 * d->channels;
		for (int ky = 0; ky < 3; ky++)
			for (int kx = 0; kx < 3; kx++, dst += d->channels) {
				int sy = y + ky - 1, sx = x + kx - 1;
				int iy = sy >> d->shift, ix = sx >> d->shift;
				if (sy < 0 || sx < 0 || iy >= d->in_height || ix >= d->in_width)
					memset(dst, 0, (size_t)d->channels * sizeof(float));
				else
					memcpy(dst, j->in + ((size_t)iy * d->in_width + ix) * d->channels,
						   (size_t)d->channels * sizeof(float));
			}
	}
}

status_code cpu_im2col3x3(backend *self, const im2col_desc *d) {
	im2col_job j = {.d = d, .in = cpu_f32(d->in), .col = cpu_f32(d->col)};
	cpu_run_batch_full(cpu_get_pool(self), d->n_pixels, 64, 2, im2col_rows, &j);
	return OK;
}

static void upsample_shortcut_rows(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const shortcut_job			 *j			= ctx;
	const upsample_shortcut_desc *d			= j->d;
	int							  f			= d->factor;
	int							  out_width = d->width * f;
	for (int r = begin; r < end; r++) {
		int			 Y = r / out_width, X = r % out_width;
		int			 y = Y / f, b = Y % f, x = X / f, e = X % f;
		const float *src = j->in + ((size_t)y * d->width + x) * d->in_channels;
		float		*dst = j->out + (size_t)r * d->out_channels;
		for (int o = 0; o < d->out_channels; o++) {
			int group = ((o * d->frames_up + (d->frames_up - 1)) * f + b) * f + e;
			dst[o] += src[group / d->repeats];
		}
	}
}

status_code cpu_upsample_shortcut_add(backend *self, const upsample_shortcut_desc *d) {
	shortcut_job j = {.d = d, .in = cpu_f32(d->in), .out = cpu_f32(d->out)};
	cpu_run_batch_full(cpu_get_pool(self), d->height * d->factor * d->width * d->factor, 64, 2,
					   upsample_shortcut_rows, &j);
	return OK;
}
