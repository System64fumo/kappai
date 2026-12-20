#include "rocket.h"
#include "backend/cpu/aarch64/numeric_neon.h"
#include "loader/repack.h"

#include <sys/sysinfo.h>

#define RKT_PAR_MIN_ROWS 16

typedef struct {
	int status;
	status_code (*fn)(void *ctx, int lo, int hi);
	void *ctx;
} par_job;

typedef status_code (*row_source_fn)(void *ctx, int row, void *dst, float *tmp);

typedef struct {
	rkt_weight	 *w;
	row_source_fn source;
	void		 *ctx;
	int			  only;
} fill_job;

typedef struct {
	backend		  *host;
	uint32_t	   type;
	const uint8_t *data;
	size_t		   row_bytes;
	int			   k;
	rkt_float_fmt  fmt;
} gguf_rows;

#define RKT_KV_MAGIC 0x524B5456u

typedef struct {
	rkt_weight *k;
	rkt_weight *v;
	int			hd;
	int			kvh;
	int			pos_pad;
	int			hd_pad;
} rkt_kv_slot;

typedef struct {
	uint32_t	 magic;
	int			 n_slots;
	rkt_kv_slot *slots;
} rkt_kv;

typedef struct {
	rkt_priv		  *p;
	const rkt_kv_slot *sl;
	const float		  *qf;
	float			  *outf;
	size_t			   group_floats;
	float			   scale;
	int				   n_active;
	int				   n_heads;
	int				   n_groups;
	int				   m;
	int				   rows;
	int				   span;
	int				   span16;
	int				   pos_start;
	int				   window;
	int				   head_dim;
	int				   q_dim;
	uint16_t		  *q16_base;
	uint16_t		  *scores16_base;
	uint16_t		  *probs16_base;
	uint16_t		  *out16_base;
	float			  *den_base;
	size_t			   q16_group;
	size_t			   scores16_group;
	size_t			   probs16_group;
	size_t			   out16_group;
	int				  *native_ok;
	int				   native_pv;
} attn_job;

typedef struct {
	float	 *q;
	float	 *out;
	float	 *scores;
	float	 *probs;
	uint16_t *q16;
	uint16_t *scores16;
	uint16_t *probs16;
	uint16_t *out16;
	float	 *den;
} attn_head_buf;

typedef struct {
	const attn_job *j;
	float		   *ws;
} attn_sm_job;

static int env_int(const char *name, int fallback, int lo, int hi) {
	const char *e = getenv(name);
	if (!e)
		return fallback;
	int v = atoi(e);
	return v < lo ? lo : (v > hi ? hi : v);
}

static const char *device_path(void) {
	const char *e = getenv("KAPPAI_ROCKET_DEVICE");
	return e && *e ? e : RKT_DEVICE_PATH;
}

int rkt_ensure_capacity(void **buf, size_t *cap, size_t need, size_t elem) {
	if (*cap >= need)
		return 1;
	void *grown = xrealloc(*buf, need * elem);
	if (!grown)
		return 0;
	*buf = grown;
	*cap = need;
	return 1;
}

static int partition_rows(int n, int n_cores, int *start, int *count) {
	int cores = n_cores;
	while (cores > 1 && n / cores < RKT_N_ALIGN)
		cores--;
	int base = ((n / cores) + RKT_N_ALIGN - 1) / RKT_N_ALIGN * RKT_N_ALIGN;
	int used = 0;
	for (int c = 0; c < cores; c++) {
		int s = c * base;
		int e = (c == cores - 1 || s + base > n) ? n : s + base;
		if (s >= n)
			break;
		start[used] = s;
		count[used] = e - s;
		used++;
	}
	return used;
}

int rkt_weight_esz(const rkt_weight *w) {
	return rkt_fmt_bytes(w->fmt);
}

int rkt_max_batch_rows(int k_len, int esz) {
	int weight_banks = (RKT_TILE_ROWS * k_len * esz + CBUF_BANK_BYTES - 1) / CBUF_BANK_BYTES;
	int data_banks	 = CBUF_BANKS - weight_banks;
	if (data_banks > CBUF_BANKS - 1)
		data_banks = CBUF_BANKS - 1;
	if (data_banks < 1)
		data_banks = 1;
	int m = data_banks * CBUF_BANK_BYTES / (k_len * esz);
	m	  = m > RKT_MAX_BLOCK_ROWS ? RKT_MAX_BLOCK_ROWS : m;
	m	  = m / 4 * 4;
	return m < 4 ? 4 : m;
}

static void tile_weight_row_esz(uint8_t *bo, const uint8_t *row, int k_len, int local_row,
								int esz) {
	int cols	= RKT_TILE_COLS * 2 / esz;
	int n_kpg	= k_len / cols;
	int row_off = (local_row % RKT_TILE_ROWS) * cols;
	int group	= local_row / RKT_TILE_ROWS;
	for (int kpg = 0; kpg < n_kpg; kpg++) {
		size_t tile = ((size_t)group * n_kpg + kpg) * (RKT_TILE_ROWS * cols);
		memcpy(bo + (tile + row_off) * esz, row + (size_t)kpg * cols * esz, (size_t)cols * esz);
	}
}

void rkt_tile_weight_row(uint16_t *bo, const uint16_t *row, int k_len, int local_row) {
	tile_weight_row_esz((uint8_t *)bo, (const uint8_t *)row, k_len, local_row, 2);
}

void rkt_tile_input_esz(uint8_t *dst, const uint8_t *src, int m, int k, int esz) {
	int c2 = 16 / esz;
	for (int g = 0; g < k / c2; g++) {
		uint8_t *plane = dst + (size_t)g * m * 16;
		for (int r = 0; r < m; r++)
			memcpy(plane + (size_t)r * 16, src + ((size_t)r * k + (size_t)g * c2) * esz, 16);
	}
}

void rkt_tile_input(uint16_t *dst, const uint16_t *src, int m, int k) {
	rkt_tile_input_esz((uint8_t *)dst, (const uint8_t *)src, m, k, 2);
}

void rkt_pack_ew_operand(uint16_t *dst, const uint16_t *src, int m, int channels) {
	memset(dst, 0,
		   (size_t)(channels / RKT_EW_SURFACE_CHANNELS) * RKT_EW_SURFACE_SLOTS * m *
			   sizeof(uint16_t));
	for (int block = 0; block < channels / 8; block++) {
		uint16_t *base = dst + (size_t)((block + 1) / 2) * 16 * m + (size_t)(block / 2) * 8 * m;
		for (int r = 0; r < m; r++)
			memcpy(base + (size_t)r * 8, src + (size_t)r * channels + (size_t)block * 8,
				   8 * sizeof(uint16_t));
	}
}

void rkt_convert_to_bf16(uint16_t *dst, const float *src, size_t n) {
	const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
	const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);
	const uint32x4_t round	  = vdupq_n_u32(0x7FFFu);
	const uint32x4_t quiet	  = vdupq_n_u32(0x40u);
	const uint32x4_t one	  = vdupq_n_u32(1u);
	size_t			 i		  = 0;
	for (; i + 4 <= n; i += 4) {
		uint32x4_t bits	  = vreinterpretq_u32_f32(vld1q_f32(src + i));
		uint32x4_t high	  = vshrq_n_u32(bits, 16);
		uint32x4_t is_nan = vcgtq_u32(vandq_u32(bits, abs_mask), inf_bits);
		uint32x4_t rounded =
			vshrq_n_u32(vaddq_u32(vaddq_u32(bits, round), vandq_u32(high, one)), 16);
		vst1_u16(dst + i, vmovn_u32(vbslq_u32(is_nan, vorrq_u32(high, quiet), rounded)));
	}
	for (; i < n; i++)
		dst[i] = f32_to_bf16_bits(src[i]);
}

void rkt_convert_from_f16(float *dst, const uint16_t *src, size_t n) {
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
		vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
	for (; i < n; i++)
		dst[i] = f16_bits_to_f32(src[i]);
}

void rkt_convert_to_f16(uint16_t *dst, const float *src, size_t n) {
	size_t i = 0;
	for (; i + 8 <= n; i += 8) {
		float16x8_t h =
			vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)), vcvt_f16_f32(vld1q_f32(src + i + 4)));
		vst1q_u16(dst + i, vreinterpretq_u16_f16(h));
	}
	for (; i < n; i++)
		dst[i] = f32_to_f16_bits(src[i]);
}

void rkt_pack_a_f16_native_k8_m8(uint16_t *dst, const float *src, int m, int k, float scale) {
	float32x4_t sv = vdupq_n_f32(scale);
	for (int kg = 0; kg < k / 8; kg++)
		for (int r = 0; r < m; r++) {
			const float *in = src + (size_t)r * (size_t)k + (size_t)kg * 8;
			float16x8_t	 h	= vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(in), sv)),
										   vcvt_f16_f32(vmulq_f32(vld1q_f32(in + 4), sv)));
			vst1q_u16(dst + ((size_t)kg * (size_t)m + (size_t)r) * 8, vreinterpretq_u16_f16(h));
		}
}

void rkt_convert_to_f16_residual(uint16_t *dst, const uint16_t *hi, const float *src, size_t n) {
	size_t i = 0;
	for (; i + 4 <= n; i += 4) {
		float32x4_t h	   = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hi + i)));
		float32x4_t d	   = vsubq_f32(vld1q_f32(src + i), h);
		uint32x4_t	finite = vcaleq_f32(h, vdupq_n_f32(65504.0f));
		d				   = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(d), finite));
		vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(d)));
	}
	for (; i < n; i++) {
		float h = f16_bits_to_f32(hi[i]);
		dst[i]	= fabsf(h) <= 65504.0f ? f32_to_f16_bits(src[i] - h) : 0;
	}
}

void rkt_register_weight(rkt_priv *p, rkt_weight *w) {
	if (p->n_weights == p->cap_weights) {
		p->cap_weights = p->cap_weights ? p->cap_weights * 2 : 256;
		p->weights	   = xrealloc(p->weights, p->cap_weights * sizeof(*p->weights));
	}
	p->weights[p->n_weights++] = w;
}

static void register_copy(rkt_priv *p, void *copy) {
	pthread_mutex_lock(&p->lock);
	if (p->n_copies == p->cap_copies) {
		p->cap_copies = p->cap_copies ? p->cap_copies * 2 : 64;
		p->copies	  = xrealloc(p->copies, p->cap_copies * sizeof(*p->copies));
	}
	p->copies[p->n_copies++] = copy;
	pthread_mutex_unlock(&p->lock);
}

static void unregister_copy(rkt_priv *p, const void *copy) {
	for (size_t i = 0; i < p->n_copies; i++) {
		if (p->copies[i] != copy)
			continue;
		p->copies[i] = p->copies[--p->n_copies];
		return;
	}
}

static int unregister_weight(rkt_priv *p, const rkt_weight *w) {
	for (size_t i = 0; i < p->n_weights; i++) {
		if (p->weights[i] != w)
			continue;
		p->weights[i] = p->weights[--p->n_weights];
		return 1;
	}
	return 0;
}

static void destroy_weight(rkt_priv *p, rkt_weight *w) {
	rkt_release_npu_state(p, w);
	if (w->host_copy) {
		backend *host = backend_host();
		host->buffer_free(host, w->host_copy);
		xfree(w->host_copy);
	}
	if (w->host_source_owned)
		xfree(w->host_source);
	rkt_quant_free(p, w->quant);
	w->magic = 0;
	xfree(w);
}

static status_code row_to_f32(backend *host, uint32_t type, const void *src, int k, float *tmp) {
	if (type == GGML_TYPE_F32) {
		memcpy(tmp, src, (size_t)k * sizeof(float));
		return OK;
	}
	if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
		for (int i = 0; i < k; i++) {
			uint16_t bits;
			memcpy(&bits, (const uint8_t *)src + (size_t)i * 2, sizeof(bits));
			tmp[i] = type == GGML_TYPE_F16 ? f16_bits_to_f32(bits) : bf16_bits_to_f32(bits);
		}
		return OK;
	}
	if (!host || !host->dequant_row)
		return ERR_UNSUPPORTED;
	return host->dequant_row(host, type, src, k, tmp);
}

static status_code row_to_f16(backend *host, uint32_t type, const void *src, int k, float *tmp,
							  uint16_t *dst) {
	if (type == GGML_TYPE_F16) {
		memcpy(dst, src, (size_t)k * sizeof(uint16_t));
		return OK;
	}
	if (type == GGML_TYPE_F32) {
		rkt_convert_to_f16(dst, src, (size_t)k);
		return OK;
	}
	if (!host || !host->dequant_row)
		return ERR_UNSUPPORTED;
	status_code s = host->dequant_row(host, type, src, k, tmp);
	if (s != OK)
		return s;
	rkt_convert_to_f16(dst, tmp, (size_t)k);
	return OK;
}

static status_code rkt_dequant_blocks(void *ctx, uint32_t type, const void *src, int n_elems,
									  float *dst) {
	backend *host = ctx;
	return host->dequant_row(host, type, src, n_elems, dst);
}

status_code rkt_source_row_f32(backend *host, uint32_t type, const void *data, int row, int k,
							   float *dst) {
	if (repack_supported(type))
		return repack_row_f32(host, rkt_dequant_blocks, type, data, row, k, dst);
	const uint8_t *src = (const uint8_t *)data + (size_t)row * ggml_row_size(type, (size_t)k);
	return row_to_f32(host, type, src, k, dst);
}

static int type_is_repacked(uint32_t type) {
	switch (type) {
	case GGML_TYPE_Q8_0_REPACKED:
	case GGML_TYPE_Q4_0_REPACKED:
	case GGML_TYPE_IQ3_S_REPACKED:
	case GGML_TYPE_IQ4_NL_REPACKED:
	case GGML_TYPE_Q4_K_REPACKED:
	case GGML_TYPE_Q5_K_REPACKED:
	case GGML_TYPE_Q6_K_REPACKED:
	case GGML_TYPE_Q4_1_REPACKED:
	case GGML_TYPE_Q5_0_REPACKED:
	case GGML_TYPE_Q5_1_REPACKED:
	case GGML_TYPE_IQ2_XXS_REPACKED:
	case GGML_TYPE_IQ2_S_REPACKED:
	case GGML_TYPE_IQ3_XXS_REPACKED:
	case GGML_TYPE_IQ4_XS_REPACKED:
		return 1;
	default:
		return 0;
	}
}

static int type_is_group_repacked(uint32_t type) {
	return type_is_repacked(type) && !repack_supported(type);
}

static int weight_shape_supported(const rkt_priv *p, const rkt_weight *w) {
	return w->n > 0 && w->k > 0 && p->dev.n_cores > 0 && !type_is_group_repacked(w->src_type);
}

static int build_layout_impl(rkt_priv *p, rkt_weight *w, int tile_k) {
	int start[RKT_MAX_CORES], count[RKT_MAX_CORES];
	int used = partition_rows(w->n_pad, p->dev.n_cores, start, count);

	int esz			= rkt_weight_esz(w);
	int max_k		= tile_k > 0 ? tile_k : w->fmt == RKT_FMT_TF32 ? RKT_MAX_K_TF32 : RKT_MAX_K;
	int base_chunks = (w->k_pad + max_k - 1) / max_k;
	int lo_chunk	= w->has_lo && base_chunks == 1;
	w->has_lo		= lo_chunk;
	w->n_kchunks	= base_chunks + lo_chunk;
	w->kchunks		= xcalloc((size_t)w->n_kchunks, sizeof(*w->kchunks));
	for (int ci = 0; ci < w->n_kchunks; ci++) {
		rkt_kchunk *kc = &w->kchunks[ci];
		kc->k_off	   = ci < base_chunks ? ci * max_k : 0;
		kc->k_len	   = ci >= base_chunks				? w->k_pad
						 : w->k_pad - kc->k_off < max_k ? w->k_pad - kc->k_off
														: max_k;
		for (int c = 0; c < used; c++) {
			kc->part[c].row_start = start[c];
			kc->part[c].row_count = count[c];
			size_t bytes		  = (size_t)count[c] * kc->k_len * esz;
			if (rkt_bo_create(&p->dev, c, bytes, &kc->part[c].bo) != 0)
				return 0;
		}
	}
	return 1;
}

int rkt_build_layout(rkt_priv *p, rkt_weight *w) {
	return build_layout_impl(p, w, 0);
}

int rkt_build_layout_tiled(rkt_priv *p, rkt_weight *w, int tile_k) {
	return build_layout_impl(p, w, tile_k);
}

const rkt_part *rkt_part_for_row(const rkt_kchunk *kc, int row) {
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		const rkt_part *pt = &kc->part[c];
		if (pt->bo.map && row >= pt->row_start && row < pt->row_start + pt->row_count)
			return pt;
	}
	return NULL;
}

int rkt_flush_weight(rkt_priv *p, rkt_weight *w) {
	for (int ci = 0; ci < w->n_kchunks; ci++)
		for (int c = 0; c < RKT_MAX_CORES; c++)
			if (w->kchunks[ci].part[c].bo.map && rkt_bo_flush(&p->dev, &w->kchunks[ci].part[c].bo))
				return 0;
	return 1;
}

static int rkt_flush_weight_rows(rkt_priv *p, rkt_weight *w, int row_begin, int row_end) {
	for (int ci = 0; ci < w->n_kchunks; ci++)
		for (int c = 0; c < RKT_MAX_CORES; c++) {
			const rkt_part *pt = &w->kchunks[ci].part[c];
			if (!pt->bo.map || pt->row_start >= row_end ||
				pt->row_start + pt->row_count <= row_begin)
				continue;
			if (rkt_bo_flush(&p->dev, &pt->bo))
				return 0;
		}
	return 1;
}

static void par_chunk(int begin, int end, int tid, void *arg) {
	(void)tid;
	par_job *j = arg;
	if (__atomic_load_n(&j->status, __ATOMIC_RELAXED) != OK)
		return;
	status_code s = j->fn(j->ctx, begin, end);
	if (s != OK)
		__atomic_store_n(&j->status, (int)s, __ATOMIC_RELAXED);
}

status_code rkt_parallel_rows(int n, status_code (*fn)(void *ctx, int lo, int hi), void *ctx) {
	par_job job = {.status = OK, .fn = fn, .ctx = ctx};
	tpool_parallel_for(tpool_fetch_pool(), n, RKT_PAR_MIN_ROWS, par_chunk, &job);
	return (status_code)job.status;
}

static status_code fill_rows(void *arg, int lo, int hi) {
	fill_job   *job = arg;
	rkt_weight *w	= job->w;
	int			esz = rkt_weight_esz(w);
	uint8_t	   *row = xcalloc((size_t)w->k_pad, esz);
	float	   *tmp = xmalloc((size_t)w->k * sizeof(float));
	status_code s	= OK;
	for (int r = lo; r < hi && s == OK; r++) {
		if (r < w->n)
			s = job->source(job->ctx, r, row, tmp);
		else
			memset(row, 0, (size_t)w->k_pad * esz);
		for (int ci = 0; ci < w->n_kchunks && s == OK; ci++) {
			if (job->only && job->only != ci + 1)
				continue;
			const rkt_kchunk *kc = &w->kchunks[ci];
			const rkt_part	 *pt = rkt_part_for_row(kc, r);
			if (!pt) {
				s = ERR_INTERNAL;
				break;
			}
			tile_weight_row_esz(pt->bo.map, row + (size_t)kc->k_off * esz, kc->k_len,
								r - pt->row_start, esz);
		}
	}
	xfree(tmp);
	xfree(row);
	return s;
}

static status_code fill_weight(rkt_priv *p, rkt_weight *w, row_source_fn source, void *ctx,
							   int only) {
	fill_job	job = {.w = w, .source = source, .ctx = ctx, .only = only};
	status_code s	= rkt_parallel_rows(w->n_pad, fill_rows, &job);
	if (s == OK && !rkt_flush_weight(p, w))
		s = ERR_IO;
	return s;
}

static status_code gguf_row_source(void *ctx, int row, void *dst, float *tmp) {
	gguf_rows	  *q   = ctx;
	const uint8_t *src = q->data + (size_t)row * q->row_bytes;
	if (repack_supported(q->type)) {
		status_code s = rkt_source_row_f32(q->host, q->type, q->data, row, q->k, tmp);
		if (s != OK)
			return s;
		if (q->fmt == RKT_FMT_F16)
			rkt_convert_to_f16(dst, tmp, (size_t)q->k);
		else if (q->fmt == RKT_FMT_BF16)
			rkt_convert_to_bf16(dst, tmp, (size_t)q->k);
		else
			memcpy(dst, tmp, (size_t)q->k * sizeof(float));
		return OK;
	}
	if (q->fmt == RKT_FMT_F16)
		return row_to_f16(q->host, q->type, src, q->k, tmp, dst);
	if (q->fmt == RKT_FMT_BF16 && q->type == GGML_TYPE_BF16) {
		memcpy(dst, src, (size_t)q->k * sizeof(uint16_t));
		return OK;
	}
	status_code s = row_to_f32(q->host, q->type, src, q->k, tmp);
	if (s != OK)
		return s;
	if (q->fmt == RKT_FMT_BF16)
		rkt_convert_to_bf16(dst, tmp, (size_t)q->k);
	else
		memcpy(dst, tmp, (size_t)q->k * sizeof(float));
	return OK;
}

static status_code gguf_lo_source(void *ctx, int row, void *dst, float *tmp) {
	const gguf_rows *q	  = ctx;
	const uint8_t	*rowp = q->data + (size_t)row * q->row_bytes;
	const float		*src;
	if (repack_supported(q->type)) {
		status_code s = rkt_source_row_f32(q->host, q->type, q->data, row, q->k, tmp);
		if (s != OK)
			return s;
		uint16_t *hi = xmalloc((size_t)q->k * sizeof(uint16_t));
		rkt_convert_to_f16(hi, tmp, (size_t)q->k);
		rkt_convert_to_f16_residual(dst, hi, tmp, (size_t)q->k);
		xfree(hi);
		return OK;
	}
	if (q->type == GGML_TYPE_F32) {
		src			 = (const float *)rowp;
		uint16_t *hi = (uint16_t *)tmp;
		rkt_convert_to_f16(hi, src, (size_t)q->k);
		rkt_convert_to_f16_residual(dst, hi, src, (size_t)q->k);
		return OK;
	}
	status_code s = row_to_f32(q->host, q->type, rowp, q->k, tmp);
	if (s != OK)
		return s;
	src			 = tmp;
	uint16_t *hi = xmalloc((size_t)q->k * sizeof(uint16_t));
	rkt_convert_to_f16(hi, src, (size_t)q->k);
	rkt_convert_to_f16_residual(dst, hi, src, (size_t)q->k);
	xfree(hi);
	return OK;
}

static rkt_float_fmt native_fmt_for_type(const rkt_priv *p, uint32_t type) {
	if (type == GGML_TYPE_BF16 && p->bf16_native)
		return RKT_FMT_BF16;
	if (type == GGML_TYPE_F32)
		return RKT_FMT_TF32;
	return RKT_FMT_F16;
}

static int f32_weights_fit_f16(const float *w, size_t n) {
	float amax = 0.0f;
	for (size_t i = 0; i < n; i++) {
		float v = fabsf(w[i]);
		if (!(v <= RKT_RESIDUAL_MAX))
			return 0;
		amax = v > amax ? v : amax;
	}
	return amax >= 0.015625f;
}

static rkt_weight *new_weight(const tensor_desc *desc) {
	rkt_weight *w	 = xcalloc(1, sizeof(*w));
	w->magic		 = RKT_WEIGHT_MAGIC;
	w->k			 = (int)desc->dims[0];
	w->n			 = (int)desc->dims[1];
	w->n_pad		 = (w->n + RKT_N_ALIGN - 1) / RKT_N_ALIGN * RKT_N_ALIGN;
	w->k_pad		 = (w->k + RKT_K_ALIGN - 1) / RKT_K_ALIGN * RKT_K_ALIGN;
	w->src_type		 = desc->type;
	w->src_row_bytes = ggml_row_size(desc->type, (size_t)w->k);
	return w;
}

static void configure_weight_fmt(const rkt_priv *p, rkt_weight *w, const tensor_desc *desc) {
	w->fmt = native_fmt_for_type(p, desc->type);
	if (w->fmt == RKT_FMT_TF32 &&
		f32_weights_fit_f16(desc->host_data, (size_t)w->k * (size_t)w->n)) {
		w->fmt	  = RKT_FMT_F16;
		w->has_lo = 1;
	}
	if (w->k <= RKT_QUANT_HILO_MAX_K && rkt_quant_type_bits(desc->type) > 0) {
		w->fmt	  = RKT_FMT_F16;
		w->has_lo = 1;
	}
}

static status_code upload_to_npu(rkt_priv *p, rkt_weight *w, const tensor_desc *desc) {
	if (!rkt_build_layout(p, w))
		return ERR_OUT_OF_MEMORY;
	gguf_rows q = {
		.host	   = backend_host(),
		.type	   = desc->type,
		.data	   = desc->host_data,
		.row_bytes = w->src_row_bytes,
		.k		   = w->k,
		.fmt	   = w->fmt,
	};
	if (!w->has_lo)
		return fill_weight(p, w, gguf_row_source, &q, 0);
	status_code s = fill_weight(p, w, gguf_row_source, &q, 1);
	if (s == OK)
		s = fill_weight(p, w, gguf_lo_source, &q, 2);
	return s;
}

static status_code keep_on_host(rkt_weight *w, const tensor_desc *desc) {
	backend *host		 = backend_host();
	size_t	 bytes		 = w->src_row_bytes * (size_t)w->n;
	size_t	 padded_rows = ((size_t)w->n + 7) & ~(size_t)7;
	w->host_source		 = xcalloc(1, w->src_row_bytes * padded_rows + 64);
	w->host_source_owned = 1;
	status_code s		 = tensor_desc_read(desc, 0, w->host_source, bytes);
	if (s != OK) {
		xfree(w->host_source);
		w->host_source		 = NULL;
		w->host_source_owned = 0;
		return s;
	}
	tensor_desc owned		  = *desc;
	owned.host_data			  = w->host_source;
	owned.release_host_source = 0;
	owned.read_fn			  = NULL;
	owned.read_ctx			  = NULL;
	w->host_copy			  = xcalloc(1, sizeof(*w->host_copy));
	s						  = host->buffer_alloc_weight(host, &owned, w->host_copy);
	if (s == OK)
		return OK;
	xfree(w->host_copy);
	xfree(w->host_source);
	w->host_copy   = NULL;
	w->host_source = NULL;
	return s;
}

static status_code attach_lookup_source(rkt_weight *w, const tensor_desc *desc) {
	size_t bytes = w->src_row_bytes * (size_t)w->n;
	if (desc->host_data && desc->release_host_source) {
		w->host_source = (void *)desc->host_data;
		return OK;
	}
	size_t padded_rows = ((size_t)w->n + 7) & ~(size_t)7;
	w->host_source	   = xcalloc(1, w->src_row_bytes * padded_rows + 64);
	status_code s	   = tensor_desc_read(desc, 0, w->host_source, bytes);
	if (s != OK) {
		xfree(w->host_source);
		w->host_source = NULL;
		return s;
	}
	w->host_source_owned = 1;
	return OK;
}

status_code rkt_weight_materialize(rkt_priv *p, rkt_weight *w) {
	if (!w || !w->lookup_only)
		return OK;
	if (!w->host_source)
		return ERR_INVALID_ARG;
	tensor_desc desc = {
		.type	   = w->src_type,
		.n_dims	   = 2,
		.dims	   = {(uint64_t)w->k, (uint64_t)w->n, 0, 0},
		.host_data = w->host_source,
	};
	configure_weight_fmt(p, w, &desc);
	status_code s = rkt_quant_build_best(p, w, &desc);
	if (s != OK)
		s = weight_shape_supported(p, w) ? upload_to_npu(p, w, &desc) : ERR_UNSUPPORTED;
	if (s != OK)
		return s;
	w->lookup_only = 0;
	return OK;
}

void rkt_release_npu_state(rkt_priv *p, rkt_weight *w) {
	for (int ci = 0; ci < w->n_kchunks; ci++) {
		for (int c = 0; c < RKT_MAX_CORES; c++) {
			rkt_bo_destroy(&p->dev, &w->kchunks[ci].part[c].bo);
			rkt_bo_destroy(&p->dev, &w->kchunks[ci].fold_bo[c]);
		}
		w->kchunks[ci].fold_ready = 0;
	}
	xfree(w->kchunks);
	w->kchunks	 = NULL;
	w->n_kchunks = 0;
}

static int rkt_align_up(int v, int a) {
	return (v + a - 1) / a * a;
}

static void zero_weight_bos(rkt_priv *p, rkt_weight *w) {
	for (int ci = 0; ci < w->n_kchunks; ci++)
		for (int c = 0; c < RKT_MAX_CORES; c++) {
			rkt_part *pt = &w->kchunks[ci].part[c];
			if (!pt->bo.map)
				continue;
			memset(pt->bo.map, 0, pt->bo.size);
			rkt_bo_flush(&p->dev, &pt->bo);
		}
}

static rkt_weight *build_f16_weight_fill_ex(rkt_priv *p, int k, int rows, uint16_t fill,
											int has_lo) {
	int			k_pad = rkt_align_up(k, RKT_K_ALIGN);
	rkt_weight *w	  = xcalloc(1, sizeof(*w));
	w->magic		  = RKT_WEIGHT_MAGIC;
	w->n			  = rows;
	w->n_pad		  = rows;
	w->k			  = k;
	w->k_pad		  = k_pad;
	w->src_type		  = GGML_TYPE_F16;
	w->src_row_bytes  = (size_t)k * sizeof(uint16_t);
	w->fmt			  = RKT_FMT_F16;
	w->has_lo		  = has_lo;
	if (!rkt_build_layout(p, w))
		goto fail;
	uint16_t *row = xcalloc((size_t)k_pad, sizeof(uint16_t));
	for (int j = 0; j < k; j++)
		row[j] = fill;
	for (int ci = 0; ci < w->n_kchunks; ci++) {
		const rkt_kchunk *kc = &w->kchunks[ci];
		for (int r = 0; r < w->n; r++) {
			const rkt_part *pt = rkt_part_for_row(kc, r);
			if (!pt) {
				xfree(row);
				goto fail;
			}
			tile_weight_row_esz(pt->bo.map, (const uint8_t *)row + (size_t)kc->k_off * 2, kc->k_len,
								r - pt->row_start, 2);
		}
	}
	xfree(row);
	if (!rkt_flush_weight(p, w))
		goto fail;
	return w;
fail:
	rkt_release_npu_state(p, w);
	xfree(w);
	return NULL;
}

static rkt_weight *build_f16_weight_fill(rkt_priv *p, int k, int rows, uint16_t fill) {
	return build_f16_weight_fill_ex(p, k, rows, fill, 0);
}

static rkt_weight *build_f16_weight(rkt_priv *p, int k, int rows) {
	return build_f16_weight_fill(p, k, rows, 0x3C00u);
}

static void weight_store_row_f16_chunk(rkt_weight *w, int ci, int row, const uint16_t *src) {
	const rkt_kchunk *kc = &w->kchunks[ci];
	const rkt_part	 *pt = rkt_part_for_row(kc, row);
	if (!pt)
		return;
	tile_weight_row_esz(pt->bo.map, (const uint8_t *)src + (size_t)kc->k_off * 2, kc->k_len,
						row - pt->row_start, 2);
}

static void weight_store_row_f16(rkt_weight *w, int row, const uint16_t *src) {
	for (int ci = 0; ci < w->n_kchunks; ci++)
		weight_store_row_f16_chunk(w, ci, row, src);
}

static status_code rms_dyn_sum(rkt_priv *p, const float *hi, const float *lo, int k, int m,
							   float *sums) {
	int rows = rkt_align_up(2 * m, RKT_N_ALIGN);
	if (p->rms_dyn_k != k || p->rms_dyn_rows < rows) {
		if (p->rms_dyn)
			destroy_weight(p, p->rms_dyn);
		p->rms_dyn		= build_f16_weight(p, k, rows);
		p->rms_dyn_k	= p->rms_dyn ? k : 0;
		p->rms_dyn_rows = p->rms_dyn ? rows : 0;
		if (!p->rms_dyn)
			return ERR_OUT_OF_MEMORY;
	}
	int stride = p->rms_dyn->k_pad;
	if (!rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)2 * m * stride,
							 sizeof(uint16_t)))
		return ERR_OUT_OF_MEMORY;
	uint16_t *frows = p->x16;
	for (int r = 0; r < m; r++) {
		uint16_t *hrow = frows + (size_t)r * stride;
		uint16_t *lrow = frows + (size_t)(m + r) * stride;
		rkt_convert_to_f16(hrow, hi + (size_t)r * k, (size_t)k);
		rkt_convert_to_f16(lrow, lo + (size_t)r * k, (size_t)k);
		if (stride > k) {
			memset(hrow + k, 0, (size_t)(stride - k) * sizeof(uint16_t));
			memset(lrow + k, 0, (size_t)(stride - k) * sizeof(uint16_t));
		}
		weight_store_row_f16(p->rms_dyn, r, hrow);
		weight_store_row_f16(p->rms_dyn, m + r, lrow);
	}
	if (!rkt_flush_weight_rows(p, p->rms_dyn, 0, 2 * m))
		return ERR_IO;
	return rkt_dense_matmul_f16_a(p, p->rms_dyn, 0, 2 * m, frows, sums, 2 * m, stride);
}

static rkt_weight *sum_weight_get(rkt_priv *p, int k) {
	for (size_t i = 0; i < p->n_sum_weights; i++)
		if (p->sum_ks[i] == k)
			return p->sum_weights[i];
	if (k > RKT_MAX_K)
		return NULL;
	rkt_weight *w = build_f16_weight(p, k, RKT_N_ALIGN);
	if (!w)
		return NULL;
	if (p->n_sum_weights == p->cap_sum_weights) {
		p->cap_sum_weights = p->cap_sum_weights ? p->cap_sum_weights * 2 : 4;
		p->sum_weights	   = xrealloc(p->sum_weights, p->cap_sum_weights * sizeof(*p->sum_weights));
		p->sum_ks		   = xrealloc(p->sum_ks, p->cap_sum_weights * sizeof(*p->sum_ks));
	}
	p->sum_weights[p->n_sum_weights] = w;
	p->sum_ks[p->n_sum_weights]		 = k;
	p->n_sum_weights++;
	return w;
}

static rkt_weight *kv_weight_build(rkt_priv *p, int n_rows, int k, int k_pad, int tile_k) {
	rkt_weight *w	 = xcalloc(1, sizeof(*w));
	w->magic		 = RKT_WEIGHT_MAGIC;
	w->n			 = n_rows;
	w->n_pad		 = n_rows;
	w->k			 = k;
	w->k_pad		 = k_pad;
	w->src_type		 = GGML_TYPE_F16;
	w->src_row_bytes = (size_t)k * sizeof(uint16_t);
	if (!rkt_build_layout_tiled(p, w, tile_k)) {
		rkt_release_npu_state(p, w);
		xfree(w);
		return NULL;
	}
	zero_weight_bos(p, w);
	return w;
}

static void rkt_kv_destroy(rkt_priv *p, rkt_kv *kv) {
	for (int i = 0; i < kv->n_slots; i++) {
		if (kv->slots[i].k)
			destroy_weight(p, kv->slots[i].k);
		if (kv->slots[i].v)
			destroy_weight(p, kv->slots[i].v);
	}
	xfree(kv->slots);
	kv->magic = 0;
	xfree(kv);
}

static int rkt_desc_is_embd(const tensor_desc *desc) {
	const char *name = desc->name;
	if (!name)
		return 0;
	size_t			  n		   = strlen(name);
	static const char suffix[] = "_embd.weight";
	size_t			  sl	   = sizeof(suffix) - 1;
	return n >= sl && strcmp(name + n - sl, suffix) == 0;
}

static int rkt_desc_lookup_only(const tensor_desc *desc) {
	return desc->name && strcmp(desc->name, "per_layer_token_embd.weight") == 0;
}

static status_code rkt_buffer_alloc_weight(backend *self, const tensor_desc *desc, buffer *out) {
	rkt_priv *p = self->priv;
	size_t	  bytes;

	if (desc->n_dims != 2) {
		bytes = ggml_row_size(desc->type, (size_t)desc->dims[0]);
		for (int d = 1; d < desc->n_dims; d++)
			bytes *= (size_t)desc->dims[d];
		void *copy = xmalloc(bytes);
		memcpy(copy, desc->host_data, bytes);
		register_copy(p, copy);
		*out = (buffer){.handle = copy, .size = bytes, .host_ptr = copy, .owner = self};
		return OK;
	}

	rkt_weight *w = new_weight(desc);
	bytes		  = w->src_row_bytes * (size_t)w->n;

	if (rkt_desc_lookup_only(desc)) {
		status_code es = attach_lookup_source(w, desc);
		if (es != OK) {
			destroy_weight(p, w);
			return es;
		}
		w->lookup_source = 1;
		w->lookup_only	 = 1;
		pthread_mutex_lock(&p->lock);
		rkt_register_weight(p, w);
		pthread_mutex_unlock(&p->lock);
		*out = (buffer){.handle = w, .size = bytes, .owner = self};
		return OK;
	}

	if (!desc->name || rkt_desc_is_embd(desc)) {
		status_code ls = attach_lookup_source(w, desc);
		if (ls == OK)
			w->lookup_source = 1;
	}
	configure_weight_fmt(p, w, desc);
	status_code s = rkt_quant_build_best(p, w, desc);
	if (s != OK && s != ERR_UNSUPPORTED)
		WARN("rocket: quant build for %dx%d (%s) failed: status %d, stays f16", w->k, w->n,
			 ggml_type_name(desc->type), s);
	if (s != OK) {
		status_code f16_s =
			weight_shape_supported(p, w) ? upload_to_npu(p, w, desc) : ERR_UNSUPPORTED;
		if (f16_s != OK)
			rkt_release_npu_state(p, w);
		if (f16_s != OK && f16_s != ERR_UNSUPPORTED)
			WARN("rocket: weight %dx%d (%s) stays on host: status %d", w->k, w->n,
				 ggml_type_name(desc->type), f16_s);
		if (f16_s != OK) {
			status_code host_s = keep_on_host(w, desc);
			if (host_s != OK) {
				destroy_weight(p, w);
				return host_s;
			}
		}
	}

	pthread_mutex_lock(&p->lock);
	rkt_register_weight(p, w);
	pthread_mutex_unlock(&p->lock);

	*out = (buffer){.handle = w, .size = bytes, .owner = self};
	return OK;
}

static status_code rkt_repack_plan(backend *self, uint32_t type, uint64_t d0, uint64_t d1,
								   uint32_t *re_type_out) {
	uint32_t	re_type = 0;
	status_code s		= repack_plan(self, type, d0, d1, &re_type);
	if (s != OK || !repack_supported(re_type))
		return ERR_UNSUPPORTED;
	*re_type_out = re_type;
	return OK;
}

static int rkt_matmul_type_native(backend *self, uint32_t w_type) {
	(void)self;
	if (w_type == GGML_TYPE_F32 || w_type == GGML_TYPE_F16 || w_type == GGML_TYPE_BF16)
		return 1;
	return rkt_quant_type_bits(w_type) > 0;
}

static status_code rkt_buffer_alloc_scratch(backend *self, size_t size, buffer *out) {
	void *mem = xcalloc(1, size ? size : 1);
	*out	  = (buffer){.handle = mem, .size = size, .host_ptr = mem, .owner = self};
	return OK;
}

static void rkt_buffer_free(backend *self, buffer *buf) {
	if (!buf || !buf->handle)
		return;
	rkt_priv *p = self->priv;
	if (((rkt_kv *)buf->handle)->magic == RKT_KV_MAGIC) {
		*buf = (buffer){0};
		return;
	}
	pthread_mutex_lock(&p->lock);
	rkt_weight *w		  = buf->handle;
	int			is_weight = unregister_weight(p, w);
	if (!is_weight)
		unregister_copy(p, buf->handle);
	pthread_mutex_unlock(&p->lock);

	if (is_weight)
		destroy_weight(p, w);
	else
		xfree(buf->handle);
	*buf = (buffer){0};
}

static void rkt_synchronize(backend *self) {
	rkt_priv *p = self->priv;
	rkt_queue_sync(p);
	rkt_native_settle();
}

static status_code rkt_embd_lookup(backend *self, const buffer *tok_embd, uint32_t tok_embd_type,
								   int token, int dim, buffer *x_out) {
	(void)self;
	if (!tok_embd || !tok_embd->handle || !x_out || dim <= 0 || token < 0)
		return ERR_INVALID_ARG;
	rkt_weight *w = tok_embd->handle;
	if (w->magic != RKT_WEIGHT_MAGIC || token >= w->n || dim > w->k)
		return ERR_INVALID_ARG;
	float *dst = rkt_ptr(x_out);
	if (w->lookup_source) {
		if (!w->host_source)
			return ERR_UNSUPPORTED;
		return rkt_source_row_f32(backend_host(), w->src_type, w->host_source, token, dim, dst);
	}
	if (w->src_type != tok_embd_type)
		return ERR_UNSUPPORTED;
	return rkt_weight_row_f32(w, token, dst);
}

static status_code rkt_buffer_read_f32(backend *self, const buffer *buf, float *dst, int n) {
	(void)self;
	memcpy(dst, rkt_ptr(buf), (size_t)n * sizeof(float));
	return OK;
}

static status_code rkt_argmax(backend *self, const buffer *logits, int n, int32_t *out_idx) {
	(void)self;
	if (!logits || !out_idx || n <= 0)
		return ERR_INVALID_ARG;
	const float *x	   = rkt_ptr(logits);
	int32_t		 best  = 0;
	float		 bestv = x[0];
	for (int i = 1; i < n; i++)
		if (x[i] > bestv) {
			bestv = x[i];
			best  = i;
		}
	*out_idx = best;
	return OK;
}

static status_code rkt_buffer_write_f32(backend *self, buffer *buf, const float *src, int n) {
	(void)self;
	memcpy(rkt_ptr(buf), src, (size_t)n * sizeof(float));
	return OK;
}

static status_code rkt_softcap(backend *self, buffer *x, float cap, int n) {
	rkt_priv *p = self->priv;
	if (n <= 0)
		return OK;
	status_code s = ERR_UNSUPPORTED;
	if (cap > 0.0f && !p->npu_failed) {
		pthread_mutex_lock(&p->lock);
		s = rkt_lut_softcap_rows(p, &p->lut, rkt_ptr(x), rkt_ptr(x), n, cap);
		if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
			rkt_npu_record_failure(p);
			WARN("rocket: npu softcap failed (n=%d status=%d, errno=%d)", n, s, errno);
		}
		pthread_mutex_unlock(&p->lock);
	}
	if (s == OK)
		return OK;
	backend *host = backend_host();
	if (!host || !host->softcap)
		return ERR_UNSUPPORTED;
	backend_report_host_fallback(self, "softcap", HFB_OP_NOT_NATIVE, "n=%d", n);
	return host->softcap(host, x, cap, n);
}

static int gate_act_chainable(const rkt_priv *p, const buffer *wbuf, int n, int k,
							  const rkt_weight **dw, int *row0) {
	const rkt_weight *w = wbuf->handle;
	if (p->npu_failed || !w || w->magic != RKT_WEIGHT_MAGIC || w->k != k || w->host_copy)
		return 0;
	if (wbuf->offset % w->src_row_bytes != 0 || (int)(wbuf->offset / w->src_row_bytes) + n > w->n)
		return 0;
	if (w->n_kchunks == 0 || w->fmt != RKT_FMT_F16 || (w->quant && !p->quant_failed))
		return 0;
	*row0 = (int)(wbuf->offset / w->src_row_bytes);
	if (w->fused_parent) {
		*row0 += w->fused_row0;
		w = w->fused_parent;
	}
	*dw = w;
	return 1;
}

static status_code rkt_matmul_gate_act_batch(backend *self, const buffer *w_gate,
											 uint32_t gate_type, const buffer *w_up,
											 uint32_t up_type, const buffer *x, buffer *act_out,
											 buffer *up_out, int n, int k, int activation, int m) {
	(void)gate_type;
	(void)up_type;
	rkt_priv		 *p		= self->priv;
	rkt_lut_kind	  kind	= rkt_lut_kind_for_activation(activation);
	const rkt_weight *gw	= NULL;
	const rkt_weight *uw	= NULL;
	int				  grow0 = 0;
	int				  urow0 = 0;
	if (kind == RKT_LUT_NONE || n <= 0 || m <= 0 ||
		!gate_act_chainable(p, w_gate, n, k, &gw, &grow0) ||
		!gate_act_chainable(p, w_up, n, k, &uw, &urow0) || gw->n_kchunks != 1 || uw->n_kchunks != 1)
		return ERR_UNSUPPORTED;

	float *act = rkt_ptr(act_out);
	float *up  = rkt_ptr(up_out);
	if (rkt_native_gate_act(p, gw, grow0, uw, urow0, rkt_ptr(x), act, n, m, kind) == OK)
		return OK;
	pthread_mutex_lock(&p->lock);
	status_code s = rkt_lut_gate_act_prepare(p, &p->lut, kind);
	if (s == OK) {
		p->epi_kind = (int)kind;
		s			= rkt_dense_matmul_enqueue(p, gw, grow0, n, rkt_ptr(x), act, m);
		p->epi_kind = 0;
		if (s == OK)
			s = rkt_dense_matmul_enqueue(p, uw, urow0, n, rkt_ptr(x), up, m);
		if (s == OK)
			s = rkt_queue_flush(p);
		else
			rkt_queue_abort(p);
	}
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu gate+%s matmul failed (n=%d k=%d m=%d status=%d, errno=%d)",
			 rkt_lut_name(kind), n, k, m, s, errno);
	}
	pthread_mutex_unlock(&p->lock);
	if (s != OK)
		return ERR_UNSUPPORTED;
	size_t total = (size_t)n * (size_t)m;
	size_t i	 = 0;
	for (; i + 8 <= total; i += 8) {
		vst1q_f32(act + i, vmulq_f32(vld1q_f32(act + i), vld1q_f32(up + i)));
		vst1q_f32(act + i + 4, vmulq_f32(vld1q_f32(act + i + 4), vld1q_f32(up + i + 4)));
	}
	for (; i + 4 <= total; i += 4)
		vst1q_f32(act + i, vmulq_f32(vld1q_f32(act + i), vld1q_f32(up + i)));
	for (; i < total; i++)
		act[i] *= up[i];
	return OK;
}

static status_code rkt_add_scaled(backend *self, buffer *x, const buffer *y, int n, int m,
								  float out_scale) {
	rkt_priv *p = self->priv;
	if (n <= 0 || m <= 0)
		return OK;
	status_code s = ERR_UNSUPPORTED;
	if (!p->npu_failed) {
		pthread_mutex_lock(&p->lock);
		s = rkt_lut_add_inplace(p, &p->lut, rkt_ptr(x), rkt_ptr(y), n, m, out_scale);
		if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
			rkt_npu_record_failure(p);
			WARN("rocket: npu add failed (n=%d m=%d status=%d, errno=%d)", n, m, s, errno);
		}
		pthread_mutex_unlock(&p->lock);
	}
	if (s == OK)
		return OK;
	backend *host = backend_host();
	if (!host)
		return ERR_UNSUPPORTED;
	if (out_scale == 1.0f && host->add_batch) {
		backend_report_host_fallback(self, "add", HFB_OP_NOT_NATIVE, "n=%d m=%d", n, m);
		return host->add_batch(host, x, y, n, m);
	}
	if (out_scale != 1.0f && host->ple_combine) {
		backend_report_host_fallback(self, "ple_combine", HFB_OP_NOT_NATIVE, "n=%d", n);
		return host->ple_combine(host, x, y, n * m, out_scale);
	}
	return ERR_UNSUPPORTED;
}

static status_code rkt_add_batch(backend *self, buffer *x, const buffer *y, int n, int m) {
	return rkt_add_scaled(self, x, y, n, m, 1.0f);
}

static status_code rkt_ple_combine(backend *self, buffer *ple, const buffer *proj, int n,
								   float combine_scale) {
	return rkt_add_scaled(self, ple, proj, n, 1, combine_scale);
}

static status_code rkt_add_inplace(backend *self, buffer *x, const buffer *y, int n) {
	return rkt_add_batch(self, x, y, n, 1);
}

static status_code ffn_activate_host(backend *self, const buffer *gate, const buffer *up,
									 buffer *out, int n, int activation, int m, int gate_stride,
									 int up_stride, int fused) {
	if (fused || gate_stride != n || up_stride != n)
		return ERR_UNSUPPORTED;
	backend_report_host_fallback(self, "ffn_activate", HFB_OP_NOT_NATIVE, "shape n=%d m=%d act=%d",
								 n, m, activation);
	ensure_sync(self);
	backend *host = backend_host();
	if (!host || !host->ffn_activate_batch)
		return ERR_UNSUPPORTED;
	return host->ffn_activate_batch(host, gate, up, out, n, activation, m);
}

static status_code rkt_ffn_activate_kind(backend *self, const buffer *gate, const buffer *up,
										 buffer *out, int n, int activation, int m, int gate_stride,
										 int up_stride, int fused) {
	rkt_priv *p = self->priv;
	if (n <= 0 || m <= 0)
		return OK;
	rkt_lut_kind kind = rkt_lut_kind_for_activation(activation);
	if (kind == RKT_LUT_NONE || p->npu_failed)
		return ffn_activate_host(self, gate, up, out, n, activation, m, gate_stride, up_stride,
								 fused);

	const float *gf = rkt_ptr(gate);
	const float *uf = rkt_ptr(up);
	float		*of = rkt_ptr(out);
	if (m > RKT_SPLIT_MAX_ROWS &&
		rkt_native_ffn_activate(p, kind, gf, gate_stride, uf, up_stride, of, n, m) == OK)
		return OK;
	float		*ucopy	  = NULL;
	const float *up_end	  = uf + (size_t)(m - 1) * up_stride + n;
	const float *out_end  = of + (size_t)m * n;
	int			 u_stride = up_stride;
	if (of < up_end && uf < out_end) {
		ucopy = xmalloc((size_t)n * (size_t)m * sizeof(float));
		for (int r = 0; r < m; r++)
			memcpy(ucopy + (size_t)r * n, uf + (size_t)r * up_stride, (size_t)n * sizeof(float));
		uf		 = ucopy;
		u_stride = n;
	}

	pthread_mutex_lock(&p->lock);
	status_code s =
		rkt_lut_activate_rows(p, &p->lut, kind, gf, gate_stride, uf, u_stride, of, n, m);
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu ffn_activate failed (n=%d m=%d status=%d, errno=%d)", n, m, s, errno);
	}
	pthread_mutex_unlock(&p->lock);
	xfree(ucopy);
	if (s != OK)
		return ffn_activate_host(self, gate, up, out, n, activation, m, gate_stride, up_stride,
								 fused);
	return OK;
}

static status_code rkt_ffn_activate(backend *self, const buffer *gate, const buffer *up,
									buffer *out, int n) {
	return rkt_ffn_activate_kind(self, gate, up, out, n, RKT_FFNA_SILU, 1, n, n, 0);
}

static status_code rkt_ffn_activate_ex(backend *self, const buffer *gate, const buffer *up,
									   buffer *out, int n, int activation) {
	return rkt_ffn_activate_kind(self, gate, up, out, n, activation, 1, n, n, 0);
}

static status_code rkt_ffn_activate_batch(backend *self, const buffer *gate, const buffer *up,
										  buffer *out, int n, int activation, int m) {
	return rkt_ffn_activate_kind(self, gate, up, out, n, activation, m, n, n, 0);
}

static status_code rkt_ffn_activate_fused_batch(backend *self, const buffer *fused, buffer *out,
												int n, int activation, int m) {
	rkt_priv *p = self->priv;
	if (n <= 0 || m <= 0)
		return OK;
	rkt_lut_kind kind = rkt_lut_kind_for_activation(activation);
	if (kind == RKT_LUT_NONE || p->npu_failed)
		return ERR_UNSUPPORTED;
	const float *ff = rkt_ptr(fused);
	float		*of = rkt_ptr(out);
	pthread_mutex_lock(&p->lock);
	status_code s = rkt_lut_activate_rows(p, &p->lut, kind, ff, 2 * n, ff + n, 2 * n, of, n, m);
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu fused ffn_activate failed (n=%d m=%d status=%d, errno=%d)", n, m, s,
			 errno);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_matmul_ffn_down_batch(backend *self, const buffer *w, uint32_t w_type,
											 const buffer *gate, const buffer *up, buffer *y, int n,
											 int k, int activation, int m) {
	rkt_priv *p = self->priv;
	if (m <= 0)
		return ERR_INVALID_ARG;
	if (!rkt_ensure_capacity((void **)&p->ffn_act_tmp, &p->ffn_act_tmp_cap, (size_t)m * k,
							 sizeof(float)))
		return ERR_OUT_OF_MEMORY;

	buffer		act_buf = buffer_host_view(self, p->ffn_act_tmp, (size_t)m * k * sizeof(float));
	status_code s = rkt_ffn_activate_kind(self, gate, up, &act_buf, k, activation, m, k, k, 0);
	if (s != OK)
		return s;
	return rkt_matmul_batch(self, w, w_type, &act_buf, y, n, k, m);
}

static status_code rkt_matmul_ffn_down(backend *self, const buffer *w, uint32_t w_type,
									   const buffer *gate, const buffer *up, buffer *y, int n,
									   int k, int activation) {
	return rkt_matmul_ffn_down_batch(self, w, w_type, gate, up, y, n, k, activation, 1);
}

static status_code rope_rotation_prepare(rkt_priv *p, int head_dim, int rope_dim, int pos, int neox,
										 float theta, const float *freq_factors,
										 const float *cos_base, const float *sin_base,
										 rkt_weight **out) {
	for (int i = 0; i < RKT_ROPE_CACHE; i++) {
		rkt_rope_cache_entry *e = &p->rope_cache[i];
		if (e->w && e->head_dim == head_dim && e->rope_dim == rope_dim && e->pos == pos &&
			e->neox == neox && e->theta == theta && e->cos_base == cos_base &&
			e->sin_base == sin_base && e->freq == freq_factors) {
			*out = e->w;
			return OK;
		}
	}
	rkt_weight *w = build_f16_weight_fill_ex(p, head_dim, head_dim, 0, 1);
	if (!w)
		return ERR_OUT_OF_MEMORY;
	int half = rope_dim / 2;
	if (!rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)w->k_pad, sizeof(uint16_t))) {
		destroy_weight(p, w);
		return ERR_OUT_OF_MEMORY;
	}
	uint16_t *row	 = p->x16;
	uint16_t *row_lo = xcalloc((size_t)w->k_pad, sizeof(uint16_t));
	float	  cs_stack[512];
	float	 *cs = NULL;
	if (freq_factors) {
		double theta_scale = pow((double)theta, -2.0 / (double)head_dim);
		cs				   = half > 256 ? xmalloc((size_t)half * 2 * sizeof(float)) : cs_stack;
		rope_cs_fill(cs, half, pos, theta_scale, freq_factors);
	}
	for (int j = 0; j < half; j++) {
		float cc = cs ? cs[2 * j] : cos_base[(size_t)pos * half + j];
		float ss = cs ? cs[2 * j + 1] : sin_base[(size_t)pos * half + j];
		int	  r0, r1, c0, c1;
		if (neox) {
			r0 = j;
			r1 = j + half;
			c0 = j;
			c1 = j + half;
		} else {
			r0 = 2 * j;
			r1 = 2 * j + 1;
			c0 = 2 * j;
			c1 = 2 * j + 1;
		}
		uint16_t cc16 = f32_to_f16_bits(cc), ss16 = f32_to_f16_bits(ss);
		uint16_t nss16 = f32_to_f16_bits(-ss);
		memset(row, 0, (size_t)w->k_pad * sizeof(uint16_t));
		memset(row_lo, 0, (size_t)w->k_pad * sizeof(uint16_t));
		row[c0]	   = cc16;
		row[c1]	   = nss16;
		row_lo[c0] = f32_to_f16_bits(cc - f16_bits_to_f32(cc16));
		row_lo[c1] = f32_to_f16_bits(-ss - f16_bits_to_f32(nss16));
		weight_store_row_f16_chunk(w, 0, r0, row);
		weight_store_row_f16_chunk(w, 1, r0, row_lo);
		memset(row, 0, (size_t)w->k_pad * sizeof(uint16_t));
		memset(row_lo, 0, (size_t)w->k_pad * sizeof(uint16_t));
		row[c0]	   = ss16;
		row[c1]	   = cc16;
		row_lo[c0] = f32_to_f16_bits(ss - f16_bits_to_f32(ss16));
		row_lo[c1] = f32_to_f16_bits(cc - f16_bits_to_f32(cc16));
		weight_store_row_f16_chunk(w, 0, r1, row);
		weight_store_row_f16_chunk(w, 1, r1, row_lo);
	}
	for (int r = rope_dim; r < head_dim; r++) {
		memset(row, 0, (size_t)w->k_pad * sizeof(uint16_t));
		memset(row_lo, 0, (size_t)w->k_pad * sizeof(uint16_t));
		row[r] = f32_to_f16_bits(1.0f);
		weight_store_row_f16_chunk(w, 0, r, row);
		weight_store_row_f16_chunk(w, 1, r, row_lo);
	}
	xfree(row_lo);
	if (cs && cs != cs_stack)
		xfree(cs);
	if (!rkt_flush_weight(p, w)) {
		destroy_weight(p, w);
		return ERR_IO;
	}
	int idx = p->rope_cache_next++ % RKT_ROPE_CACHE;
	if (p->rope_cache[idx].w)
		destroy_weight(p, p->rope_cache[idx].w);
	p->rope_cache[idx] = (rkt_rope_cache_entry){.w		  = w,
												.head_dim = head_dim,
												.rope_dim = rope_dim,
												.pos	  = pos,
												.neox	  = neox,
												.theta	  = theta,
												.cos_base = cos_base,
												.sin_base = sin_base,
												.freq	  = freq_factors};
	*out			   = w;
	return OK;
}

static int rope_table_identity(const float *cos_base, const float *sin_base, int pos_start, int m,
							   int half) {
	if (!cos_base || !sin_base)
		return 0;
	for (int r = 0; r < m; r++)
		for (int j = 0; j < half; j++) {
			size_t idx = (size_t)(pos_start + r) * half + j;
			if (cos_base[idx] != 1.0f || sin_base[idx] != 0.0f)
				return 0;
		}
	return 1;
}

static status_code rkt_rope_rows(rkt_priv *p, float *base, int n_heads, int head_dim, int rope_dim,
								 int pos_start, const float *cos_base, const float *sin_base,
								 const float *freq_factors, int m, int neox, float theta) {
	if (n_heads < 1 || head_dim < 2 || head_dim % 8 != 0)
		return ERR_UNSUPPORTED;
	if (!freq_factors && rope_dim == head_dim &&
		rope_table_identity(cos_base, sin_base, pos_start, m, head_dim / 2))
		return OK;
	if (m > RKT_ROPE_LUT_MIN_M && rope_dim == head_dim) {
		int	   half	 = head_dim / 2;
		size_t total = (size_t)m * (size_t)n_heads * (size_t)head_dim;
		if (!rkt_ensure_capacity((void **)&p->rope_partner, &p->rope_partner_cap, total,
								 sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rope_cos, &p->rope_cos_cap, total, sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rope_sin, &p->rope_sin_cap, total, sizeof(float)))
			return ERR_OUT_OF_MEMORY;
		double theta_scale = 0.0;
		if (freq_factors)
			theta_scale = pow((double)theta, -2.0 / (double)head_dim);
		float  cs_stack[512];
		float *cs = freq_factors && half > 256 ? xmalloc((size_t)half * 2 * sizeof(float)) : NULL;
		for (int r = 0; r < m; r++) {
			int			 pos = pos_start + r;
			const float *c;
			const float *sn;
			float		*cs_row = NULL;
			if (freq_factors) {
				cs_row = cs ? cs : cs_stack;
				rope_cs_fill(cs_row, half, pos, theta_scale, freq_factors);
				c  = NULL;
				sn = NULL;
			} else {
				c  = cos_base + (size_t)pos * half;
				sn = sin_base + (size_t)pos * half;
			}
			for (int h = 0; h < n_heads; h++) {
				size_t		 row = ((size_t)r * n_heads + h) * (size_t)head_dim;
				const float *src = base + row;
				float		*prt = p->rope_partner + row;
				float		*cv	 = p->rope_cos + row;
				float		*sv	 = p->rope_sin + row;
				if (neox) {
					for (int j = 0; j < half; j++) {
						float cc	  = cs_row ? cs_row[2 * j] : c[j];
						float ss	  = cs_row ? cs_row[2 * j + 1] : sn[j];
						prt[j]		  = src[j + half];
						prt[j + half] = src[j];
						cv[j]		  = cc;
						cv[j + half]  = cc;
						sv[j]		  = -ss;
						sv[j + half]  = ss;
					}
				} else {
					for (int j = 0; j < half; j++) {
						float cc	   = cs_row ? cs_row[2 * j] : c[j];
						float ss	   = cs_row ? cs_row[2 * j + 1] : sn[j];
						prt[2 * j]	   = src[2 * j + 1];
						prt[2 * j + 1] = src[2 * j];
						cv[2 * j]	   = cc;
						cv[2 * j + 1]  = cc;
						sv[2 * j]	   = -ss;
						sv[2 * j + 1]  = ss;
					}
				}
			}
		}
		xfree(cs);
		size_t rows = (size_t)m * (size_t)n_heads;
		return rkt_lut_rope_rows(p, &p->lut, base, p->rope_partner, p->rope_cos, p->rope_sin, base,
								 head_dim, (int)rows);
	}
	p->no_split = 0;
	for (int r = 0; r < m; r++) {
		rkt_weight *w;
		status_code s = rope_rotation_prepare(p, head_dim, rope_dim, pos_start + r, neox, theta,
											  freq_factors, cos_base, sin_base, &w);
		if (s != OK) {
			rkt_queue_abort(p);
			return s;
		}
		float *row = base + (size_t)r * n_heads * head_dim;
		s		   = rkt_dense_matmul_enqueue(p, w, 0, head_dim, row, row, n_heads);
		if (s != OK) {
			rkt_queue_abort(p);
			return s;
		}
	}
	return rkt_queue_flush(p);
}

static status_code rkt_rope_run_dim(backend *self, buffer *vec, int n_heads, int head_dim,
									int rope_dim, int pos_start, const float *cos_base,
									const float *sin_base, const float *freq_factors, int m,
									int neox) {
	rkt_priv *p = self->priv;
	if (p->npu_failed || n_heads < 1 || head_dim < 2 || head_dim % 8 != 0 || rope_dim < 0 ||
		rope_dim > head_dim || rope_dim % 8 != 0 || m < 1)
		return ERR_UNSUPPORTED;
	pthread_mutex_lock(&p->lock);
	status_code s = rkt_rope_rows(p, rkt_ptr(vec), n_heads, head_dim, rope_dim, pos_start, cos_base,
								  sin_base, freq_factors, m, neox, self->rope_theta);
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu rope failed (heads=%d dim=%d rope=%d m=%d status=%d, errno=%d)", n_heads,
			 head_dim, rope_dim, m, s, errno);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_rope_run(backend *self, buffer *vec, int n_heads, int head_dim,
								int pos_start, const float *cos_base, const float *sin_base,
								const float *freq_factors, int m) {
	return rkt_rope_run_dim(self, vec, n_heads, head_dim, head_dim, pos_start, cos_base, sin_base,
							freq_factors, m, self->rope_neox);
}

static status_code rkt_rope(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
							const float *cos_base, const float *sin_base) {
	return rkt_rope_run(self, vec, n_heads, head_dim, pos, cos_base, sin_base, NULL, 1);
}

static status_code rkt_rope_batch(backend *self, buffer *vec, int n_heads, int head_dim,
								  int pos_start, const float *cos_base, const float *sin_base,
								  int m) {
	return rkt_rope_run(self, vec, n_heads, head_dim, pos_start, cos_base, sin_base, NULL, m);
}

static status_code rkt_rope_ext(backend *self, buffer *vec, int n_heads, int head_dim, int pos,
								const float *cos_base, const float *sin_base,
								const float *freq_factors) {
	return rkt_rope_run(self, vec, n_heads, head_dim, pos, cos_base, sin_base, freq_factors, 1);
}

static status_code rkt_rope_ext_batch(backend *self, buffer *vec, int n_heads, int head_dim,
									  int pos_start, const float *cos_base, const float *sin_base,
									  const float *freq_factors, int m) {
	return rkt_rope_run(self, vec, n_heads, head_dim, pos_start, cos_base, sin_base, freq_factors,
						m);
}

static status_code rkt_rope_qk_rows(backend *self, buffer *q, buffer *k, int n_heads,
									int n_kv_heads, int head_dim, int rope_dim, int pos_start,
									const float *cos_base, const float *sin_base, int m, int neox) {
	if (m == 1) {
		rkt_priv *p = self->priv;
		if (p->npu_failed || n_heads < 1 || n_kv_heads < 1 || head_dim < 2 || head_dim % 8 != 0 ||
			rope_dim < 0 || rope_dim > head_dim || rope_dim % 8 != 0)
			return ERR_UNSUPPORTED;
		int rows = n_heads + n_kv_heads;
		if (!rkt_ensure_capacity((void **)&p->rope_qk_tmp, &p->rope_qk_tmp_cap,
								 (size_t)rows * head_dim, sizeof(float)))
			return ERR_OUT_OF_MEMORY;
		float *qf = rkt_ptr(q);
		float *kf = rkt_ptr(k);
		memcpy(p->rope_qk_tmp, qf, (size_t)n_heads * head_dim * sizeof(float));
		memcpy(p->rope_qk_tmp + (size_t)n_heads * head_dim, kf,
			   (size_t)n_kv_heads * head_dim * sizeof(float));
		pthread_mutex_lock(&p->lock);
		rkt_weight *w;
		status_code s = rope_rotation_prepare(p, head_dim, rope_dim, pos_start, neox,
											  self->rope_theta, NULL, cos_base, sin_base, &w);
		if (s == OK) {
			p->no_split = 1;
			s			= rkt_dense_matmul(p, w, 0, head_dim, p->rope_qk_tmp, p->rope_qk_tmp, rows);
			p->no_split = 0;
		}
		if (s == OK)
			s = rkt_queue_sync(p);
		if (s == OK) {
			memcpy(qf, p->rope_qk_tmp, (size_t)n_heads * head_dim * sizeof(float));
			memcpy(kf, p->rope_qk_tmp + (size_t)n_heads * head_dim,
				   (size_t)n_kv_heads * head_dim * sizeof(float));
		}
		pthread_mutex_unlock(&p->lock);
		return s;
	}
	status_code s = rkt_rope_run_dim(self, q, n_heads, head_dim, rope_dim, pos_start, cos_base,
									 sin_base, NULL, m, neox);
	if (s == OK)
		s = rkt_rope_run_dim(self, k, n_kv_heads, head_dim, rope_dim, pos_start, cos_base, sin_base,
							 NULL, m, neox);
	return s;
}

static status_code rkt_rope_qk_batch(backend *self, buffer *q, buffer *k, int n_heads,
									 int n_kv_heads, int head_dim, int pos_start,
									 const float *cos_base, const float *sin_base, int m) {
	return rkt_rope_qk_rows(self, q, k, n_heads, n_kv_heads, head_dim, head_dim, pos_start,
							cos_base, sin_base, m, self->rope_neox);
}

static status_code rkt_rope_qk(backend *self, buffer *q, buffer *k, int n_heads, int n_kv_heads,
							   int head_dim, int pos, const float *cos_base,
							   const float *sin_base) {
	return rkt_rope_qk_batch(self, q, k, n_heads, n_kv_heads, head_dim, pos, cos_base, sin_base, 1);
}

static status_code rkt_partial_rope_qk(backend *self, buffer *q, buffer *k, int n_heads,
									   int n_kv_heads, int head_dim, int rope_dim, int pos_start,
									   const float *cos_base, const float *sin_base, int n_rows) {
	return rkt_rope_qk_rows(self, q, k, n_heads, n_kv_heads, head_dim, rope_dim, pos_start,
							cos_base, sin_base, n_rows, 1);
}

static status_code rmsnorm_gamma_f32(rkt_priv *p, const buffer *w, int n, const float **out) {
	if (w->host_ptr) {
		*out = (const float *)w->host_ptr;
		return OK;
	}
	rkt_weight *ww = w->handle;
	if (ww && ww->magic == RKT_WEIGHT_MAGIC && ww->k >= n) {
		if (!rkt_ensure_capacity((void **)&p->rms_weight, &p->rms_weight_cap, (size_t)n,
								 sizeof(float)))
			return ERR_OUT_OF_MEMORY;
		int row0 = ww->src_row_bytes ? (int)(w->offset / ww->src_row_bytes) : 0;
		if (rkt_weight_row_f32(ww, row0, p->rms_weight) != OK)
			return ERR_UNSUPPORTED;
		*out = p->rms_weight;
		return OK;
	}
	if (w->offset + (size_t)n * sizeof(float) <= w->size) {
		*out = (const float *)((const char *)w->handle + w->offset);
		return OK;
	}
	return ERR_UNSUPPORTED;
}

static status_code rmsnorm_inv_locked(rkt_priv *p, const float *xf, int n, float eps, int m,
									  rkt_weight *sum, float *inv, int need_split) {
	size_t elems = (size_t)n * (size_t)m;
	int	   split = need_split || m > RKT_RMS_CPU_MAX;
	if (split) {
		if (!rkt_ensure_capacity((void **)&p->rms_x_hi, &p->rms_x_hi_cap, elems, sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rms_x_lo, &p->rms_x_lo_cap, elems, sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rms_stage, &p->rms_stage_cap, elems * 3,
								 sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rms_prod, &p->rms_prod_cap, elems * 3,
								 sizeof(float)) ||
			!rkt_ensure_capacity((void **)&p->rms_op, &p->rms_op_cap, elems * 3, sizeof(float)))
			return ERR_OUT_OF_MEMORY;
		for (int r = 0; r < m; r++) {
			const float *xr	  = xf + (size_t)r * n;
			float		 amax = 0.0f;
			int			 j	  = 0;
			float32x4_t	 vm	  = vdupq_n_f32(0.0f);
			for (; j + 4 <= n; j += 4)
				vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xr + j)));
			amax = vmaxvq_f32(vm);
			for (; j < n; j++) {
				float v = fabsf(xr[j]);
				if (v > amax)
					amax = v;
			}
			float scale = 1.0f;
			if (amax > 32768.0f) {
				int exp;
				frexpf(amax, &exp);
				scale = ldexpf(1.0f, 14 - exp);
			}
			float32x4_t sv	 = vdupq_n_f32(scale);
			size_t		base = (size_t)r * n;
			size_t		i	 = 0;
			for (; i + 4 <= (size_t)n; i += 4) {
				float32x4_t x = vmulq_f32(vld1q_f32(xr + i), sv);
				float32x4_t h = vcvt_f32_f16(vcvt_f16_f32(x));
				vst1q_f32(p->rms_x_hi + base + i, h);
				vst1q_f32(p->rms_x_lo + base + i, vsubq_f32(x, h));
			}
			for (; i < (size_t)n; i++) {
				float x				  = xr[i] * scale;
				float h				  = f16_bits_to_f32(f32_to_f16_bits(x));
				p->rms_x_hi[base + i] = h;
				p->rms_x_lo[base + i] = x - h;
			}
		}
	}
	if (!need_split && m <= RKT_RMS_CPU_MAX) {
		float inv_n = 1.0f / (float)n;
		for (int r = 0; r < m; r++) {
			const float *x	= xf + (size_t)r * n;
			float32x4_t	 s0 = vdupq_n_f32(0.0f);
			float32x4_t	 s1 = vdupq_n_f32(0.0f);
			float32x4_t	 s2 = vdupq_n_f32(0.0f);
			float32x4_t	 s3 = vdupq_n_f32(0.0f);
			int			 j	= 0;
			for (; j + 16 <= n; j += 16) {
				float32x4_t x0 = vld1q_f32(x + j);
				float32x4_t x1 = vld1q_f32(x + j + 4);
				float32x4_t x2 = vld1q_f32(x + j + 8);
				float32x4_t x3 = vld1q_f32(x + j + 12);
				s0			   = vfmaq_f32(s0, x0, x0);
				s1			   = vfmaq_f32(s1, x1, x1);
				s2			   = vfmaq_f32(s2, x2, x2);
				s3			   = vfmaq_f32(s3, x3, x3);
			}
			float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
			for (; j < n; j++)
				ss = fmaf(x[j], x[j], ss);
			inv[r] = 1.0f / sqrtf(ss * inv_n + eps);
		}
		return OK;
	}
	int	   use_dyn	 = m <= RKT_RMS_DYN_MAX;
	size_t sum_elems = use_dyn ? (size_t)(2 * m) * (size_t)(2 * m) : (size_t)m * RKT_N_ALIGN * 2;
	if (!rkt_ensure_capacity((void **)&p->rms_sums, &p->rms_sums_cap, sum_elems, sizeof(float)))
		return ERR_OUT_OF_MEMORY;
	float	   *sums1 = p->rms_sums;
	float	   *sums2 = p->rms_sums + (size_t)m * RKT_N_ALIGN;
	status_code s;
	if (use_dyn) {
		s = rms_dyn_sum(p, p->rms_x_hi, p->rms_x_lo, n, m, sums1);
	} else if ((n & (RKT_LUT_CHUNK - 1)) == 0 &&
			   rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)2 * m * n,
								   sizeof(uint16_t)) &&
			   rkt_ensure_capacity((void **)&p->y16, &p->y16_cap, (size_t)2 * m * n,
								   sizeof(uint16_t))) {
		uint16_t *px = p->x16;
		uint16_t *py = p->y16;
		for (int r = 0; r < m; r++) {
			size_t	  off = (size_t)r * n;
			uint16_t *hi0 = px + off;
			uint16_t *hi1 = px + (size_t)(m + r) * n;
			uint16_t *py0 = py + off;
			uint16_t *py1 = py + (size_t)(m + r) * n;
			rkt_convert_to_f16(hi0, p->rms_x_hi + off, (size_t)n);
			memcpy(hi1, hi0, (size_t)n * sizeof(uint16_t));
			memcpy(py0, hi0, (size_t)n * sizeof(uint16_t));
			rkt_convert_to_f16(py1, p->rms_x_lo + off, (size_t)n);
		}
		s = rkt_lut_mul_f16_rows(p, &p->lut, px, py, p->rms_prod, n, 2 * m);
		if (s == OK)
			s = rkt_dense_matmul(p, sum, 0, RKT_N_ALIGN, p->rms_prod, p->rms_sums, 2 * m);
	} else {
		for (int r = 0; r < m; r++) {
			size_t off = (size_t)r * n;
			memcpy(p->rms_stage + off, p->rms_x_hi + off, (size_t)n * sizeof(float));
			memcpy(p->rms_stage + (size_t)(m + r) * n, p->rms_x_hi + off,
				   (size_t)n * sizeof(float));
			memcpy(p->rms_op + off, p->rms_x_hi + off, (size_t)n * sizeof(float));
			memcpy(p->rms_op + (size_t)(m + r) * n, p->rms_x_lo + off, (size_t)n * sizeof(float));
		}
		s = rkt_lut_mul_rows(p, &p->lut, p->rms_stage, n, p->rms_op, n, p->rms_prod, n, 2 * m);
		if (s == OK)
			s = rkt_dense_matmul(p, sum, 0, RKT_N_ALIGN, p->rms_prod, p->rms_sums, 2 * m);
	}
	if (s == OK)
		s = rkt_queue_sync(p);
	if (s != OK)
		return s;
	float inv_n = 1.0f / (float)n;
	for (int r = 0; r < m; r++) {
		float ss;
		if (use_dyn) {
			size_t stride = (size_t)2 * m;
			ss = sums1[(size_t)r * stride + r] + 2.0f * sums1[(size_t)r * stride + m + r] +
				 sums1[(size_t)(m + r) * stride + m + r];
		} else {
			ss = sums1[(size_t)r * RKT_N_ALIGN] + 2.0f * sums2[(size_t)r * RKT_N_ALIGN];
		}
		float ms = ss * inv_n + eps;
		inv[r]	 = ms > 0.0f ? 1.0f / sqrtf(ms) : 0.0f;
	}
	return OK;
}

static void rmsnorm_store_rows(float *y, const float *prod, int n, int m, const float *residual,
							   float out_scale) {
	float32x4_t scale_v = vdupq_n_f32(out_scale);
	for (int r = 0; r < m; r++) {
		float		*dst = y + (size_t)r * n;
		const float *g0	 = prod + (size_t)r * n;
		const float *g1	 = prod + (size_t)(m + r) * n;
		const float *g2	 = prod + (size_t)(2 * m + r) * n;
		const float *rr	 = residual ? residual + (size_t)r * n : NULL;
		int			 j	 = 0;
		for (; j + 16 <= n; j += 16) {
			for (int q = 0; q < 16; q += 4) {
				float32x4_t v = vaddq_f32(vaddq_f32(vld1q_f32(g0 + j + q), vld1q_f32(g1 + j + q)),
										  vld1q_f32(g2 + j + q));
				if (rr)
					v = vaddq_f32(v, vld1q_f32(rr + j + q));
				vst1q_f32(dst + j + q, vmulq_f32(v, scale_v));
			}
		}
		for (; j + 4 <= n; j += 4) {
			float32x4_t v =
				vaddq_f32(vaddq_f32(vld1q_f32(g0 + j), vld1q_f32(g1 + j)), vld1q_f32(g2 + j));
			if (rr)
				v = vaddq_f32(v, vld1q_f32(rr + j));
			vst1q_f32(dst + j, vmulq_f32(v, scale_v));
		}
		for (; j < n; j++) {
			float v = g0[j] + g1[j] + g2[j];
			if (rr)
				v += rr[j];
			dst[j] = v * out_scale;
		}
	}
}

static status_code rkt_rmsnorm_core(backend *self, const buffer *x, const buffer *w, buffer *y,
									int n, float eps, int m, int apply_w, const buffer *residual,
									float out_scale) {
	rkt_priv *p = self->priv;
	if (p->npu_failed || n < 1 || m < 1 || n % 8 != 0)
		return ERR_UNSUPPORTED;
	status_code s	= rkt_lut_state_init(p, &p->lut);
	rkt_weight *sum = sum_weight_get(p, n);
	if (s != OK)
		return s;
	if (!sum)
		return ERR_OUT_OF_MEMORY;

	const float *xf = rkt_ptr(x);
	const float *wf = NULL;
	const float *rf = residual ? rkt_ptr(residual) : NULL;
	float		*yf = rkt_ptr(y);
	if (!xf || !yf)
		return ERR_UNSUPPORTED;
	if (apply_w) {
		s = rmsnorm_gamma_f32(p, w, n, &wf);
		if (s != OK)
			return s;
	}
	if (!rkt_ensure_capacity((void **)&p->rms_inv, &p->rms_inv_cap, (size_t)m, sizeof(float)))
		return ERR_OUT_OF_MEMORY;

	pthread_mutex_lock(&p->lock);
	int step = 0;
	s		 = rmsnorm_inv_locked(p, xf, n, eps, m, sum, p->rms_inv, 1);
	if (s == OK) {
		if ((n & (RKT_LUT_CHUNK - 1)) == 0 &&
			rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)3 * m * n,
								sizeof(uint16_t)) &&
			rkt_ensure_capacity((void **)&p->y16, &p->y16_cap, (size_t)3 * m * n,
								sizeof(uint16_t))) {
			uint16_t *px = p->x16;
			uint16_t *py = p->y16;
			for (int r = 0; r < m && s == OK; r++) {
				float	  inv = p->rms_inv[r];
				size_t	  off = (size_t)r * n;
				uint16_t *x0  = px + off;
				uint16_t *x1  = px + (size_t)(m + r) * n;
				uint16_t *x2  = px + (size_t)(2 * m + r) * n;
				uint16_t *y0  = py + off;
				uint16_t *y1  = py + (size_t)(m + r) * n;
				uint16_t *y2  = py + (size_t)(2 * m + r) * n;
				int		  j	  = 0;
				for (; j + 4 <= n; j += 4) {
					float32x4_t g =
						vmulq_n_f32(apply_w ? vld1q_f32(wf + j) : vdupq_n_f32(1.0f), inv);
					float16x4_t gh = vcvt_f16_f32(g);
					float32x4_t hi = vcvt_f32_f16(gh);
					float16x4_t gl = vcvt_f16_f32(vsubq_f32(g, hi));
					float16x4_t xh = vcvt_f16_f32(vld1q_f32(p->rms_x_hi + off + j));
					float16x4_t xl = vcvt_f16_f32(vld1q_f32(p->rms_x_lo + off + j));
					vst1_u16(x0 + j, vreinterpret_u16_f16(xh));
					vst1_u16(x1 + j, vreinterpret_u16_f16(xh));
					vst1_u16(x2 + j, vreinterpret_u16_f16(xl));
					vst1_u16(y0 + j, vreinterpret_u16_f16(gh));
					vst1_u16(y1 + j, vreinterpret_u16_f16(gl));
					vst1_u16(y2 + j, vreinterpret_u16_f16(gh));
				}
				for (; j < n; j++) {
					float	 g	= (apply_w ? wf[j] : 1.0f) * inv;
					uint16_t gh = f32_to_f16_bits(g);
					float	 hi = f16_bits_to_f32(gh);
					x0[j] = x1[j] = f32_to_f16_bits(p->rms_x_hi[off + j]);
					x2[j]		  = f32_to_f16_bits(p->rms_x_lo[off + j]);
					y0[j] = y2[j] = gh;
					y1[j]		  = f32_to_f16_bits(g - hi);
				}
			}
			step = 2;
			if (s == OK)
				s = rkt_lut_mul_f16_rows(p, &p->lut, px, py, p->rms_prod, n, 3 * m);
		} else {
			for (int r = 0; r < m; r++) {
				float		inv = p->rms_inv[r];
				size_t		off = (size_t)r * n;
				float32x4_t iv	= vdupq_n_f32(inv);
				int			j	= 0;
				for (; j + 4 <= n; j += 4) {
					float32x4_t g  = vmulq_f32(apply_w ? vld1q_f32(wf + j) : vdupq_n_f32(1.0f), iv);
					float32x4_t hi = vcvt_f32_f16(vcvt_f16_f32(g));
					float32x4_t xh = vld1q_f32(p->rms_x_hi + off + j);
					vst1q_f32(p->rms_op + off + j, hi);
					vst1q_f32(p->rms_op + (size_t)(m + r) * n + j, vsubq_f32(g, hi));
					vst1q_f32(p->rms_op + (size_t)(2 * m + r) * n + j, hi);
					vst1q_f32(p->rms_stage + off + j, xh);
					vst1q_f32(p->rms_stage + (size_t)(m + r) * n + j, xh);
					vst1q_f32(p->rms_stage + (size_t)(2 * m + r) * n + j,
							  vld1q_f32(p->rms_x_lo + off + j));
				}
				for (; j < n; j++) {
					float g									  = (apply_w ? wf[j] : 1.0f) * inv;
					float hi								  = f16_bits_to_f32(f32_to_f16_bits(g));
					p->rms_op[off + j]						  = hi;
					p->rms_op[(size_t)(m + r) * n + j]		  = g - hi;
					p->rms_op[(size_t)(2 * m + r) * n + j]	  = hi;
					p->rms_stage[off + j]					  = p->rms_x_hi[off + j];
					p->rms_stage[(size_t)(m + r) * n + j]	  = p->rms_x_hi[off + j];
					p->rms_stage[(size_t)(2 * m + r) * n + j] = p->rms_x_lo[off + j];
				}
			}
			step = 2;
			s = rkt_lut_mul_rows(p, &p->lut, p->rms_stage, n, p->rms_op, n, p->rms_prod, n, 3 * m);
		}
	}
	if (s == OK) {
		step = 3;
		rmsnorm_store_rows(yf, p->rms_prod, n, m, rf, out_scale);
	}
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu rmsnorm failed (n=%d m=%d step=%d status=%d, errno=%d)", n, m, step, s,
			 errno);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_rmsnorm_batch(backend *self, const buffer *x, const buffer *w, buffer *y,
									 int n, float eps, int m) {
	return rkt_rmsnorm_core(self, x, w, y, n, eps, m, 1, NULL, 1.0f);
}

static status_code rkt_rmsnorm(backend *self, const buffer *x, const buffer *w, buffer *y, int n,
							   float eps) {
	return rkt_rmsnorm_core(self, x, w, y, n, eps, 1, 1, NULL, 1.0f);
}

static int rmsnorm_matmul_quant_ok(rkt_priv *p, const buffer **w, const int *n_list, int n_matmuls,
								   int k, int m) {
	if (p->quant_failed || p->npu_failed || (m > 1 && p->quant_prefill_failed) || n_matmuls < 1 ||
		n_matmuls > RKT_QUANT_MAX_CHILDREN)
		return 0;
	for (int i = 0; i < n_matmuls; i++) {
		rkt_weight *wi = w[i]->handle;
		if (!wi || wi->magic != RKT_WEIGHT_MAGIC || !wi->quant || wi->host_copy ||
			wi->src_type == GGML_TYPE_Q4_0 || w[i]->offset != 0 || n_list[i] != wi->n || wi->k != k)
			return 0;
	}
	return 1;
}

static status_code rkt_matmul_gate_batch(backend *self, const buffer *w, uint32_t w_type,
										 const buffer *x, const buffer *gate, buffer *y, int n,
										 int k, int m) {
	rkt_priv *p = self->priv;
	if (p->npu_failed || n < 1 || k < 1 || m < 1)
		return ERR_UNSUPPORTED;
	if (!rkt_ensure_capacity((void **)&p->gate_tmp, &p->gate_tmp_cap, (size_t)k * (size_t)m,
							 sizeof(float)))
		return ERR_OUT_OF_MEMORY;
	pthread_mutex_lock(&p->lock);
	status_code s = rkt_lut_activate_rows(p, &p->lut, RKT_LUT_SIGMOID, rkt_ptr(gate), k, rkt_ptr(x),
										  k, p->gate_tmp, k, m);
	pthread_mutex_unlock(&p->lock);
	if (s != OK)
		return s;
	buffer tmp = buffer_host_view(self, p->gate_tmp, (size_t)k * (size_t)m * sizeof(float));
	return rkt_matmul_batch(self, w, w_type, &tmp, y, n, k, m);
}

static status_code rkt_split_qgate(backend *self, const buffer *mixed, buffer *q, buffer *gate,
								   int n_heads, int head_dim, int n_rows) {
	if (n_rows <= 0 || n_heads <= 0 || head_dim <= 0)
		return OK;
	const float *src = rkt_ptr(mixed);
	float		*qd	 = rkt_ptr(q);
	float		*gd	 = rkt_ptr(gate);
	float		*tmp = NULL;
	if (qd == src || gd == src) {
		size_t n = (size_t)n_rows * (size_t)n_heads * (size_t)head_dim * 2;
		tmp		 = xmalloc(n * sizeof(float));
		memcpy(tmp, src, n * sizeof(float));
		src = tmp;
	}
	int q_out		 = n_heads * head_dim;
	int mixed_stride = 2 * q_out;
	for (int row = 0; row < n_rows; row++) {
		const float *s	  = src + (size_t)row * mixed_stride;
		float		*qrow = qd + (size_t)row * q_out;
		float		*grow = gd + (size_t)row * q_out;
		for (int h = 0; h < n_heads; h++) {
			memcpy(qrow + (size_t)h * head_dim, s + (size_t)h * 2 * head_dim,
				   (size_t)head_dim * sizeof(float));
			memcpy(grow + (size_t)h * head_dim, s + (size_t)h * 2 * head_dim + head_dim,
				   (size_t)head_dim * sizeof(float));
		}
	}
	xfree(tmp);
	return OK;
}

static status_code rkt_attn_output_gate(backend *self, buffer *out, const buffer *gate, int n,
										int n_rows) {
	rkt_priv *p = self->priv;
	if (p->npu_failed || n < 1 || n_rows < 1)
		return ERR_UNSUPPORTED;
	pthread_mutex_lock(&p->lock);
	status_code s = rkt_lut_activate_rows(p, &p->lut, RKT_LUT_SIGMOID, rkt_ptr(gate), n,
										  rkt_ptr(out), n, rkt_ptr(out), n, n_rows);
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_rmsnorm_matmul_batch(backend *self, const buffer *x, const buffer *norm_w,
											buffer *tmp, const buffer **w, const uint32_t *w_types,
											buffer **y, const int *n_list, int n_matmuls, int n,
											int k, float eps, int m) {
	rkt_priv *p = self->priv;
	if (n < 1 || k != n || m < 1)
		return ERR_UNSUPPORTED;
	if (rmsnorm_matmul_quant_ok(p, w, n_list, n_matmuls, k, m)) {
		const float *gamma = NULL;
		status_code	 s	   = rkt_lut_state_init(p, &p->lut);
		rkt_weight	*sum   = sum_weight_get(p, n);
		if (s == OK && !sum)
			s = ERR_OUT_OF_MEMORY;
		if (s == OK)
			s = rmsnorm_gamma_f32(p, norm_w, n, &gamma);
		if (s == OK &&
			!rkt_ensure_capacity((void **)&p->rms_inv, &p->rms_inv_cap, (size_t)m, sizeof(float)))
			s = ERR_OUT_OF_MEMORY;
		if (s == OK) {
			pthread_mutex_lock(&p->lock);
			s = rmsnorm_inv_locked(p, rkt_ptr(x), n, eps, m, sum, p->rms_inv, 0);
			pthread_mutex_unlock(&p->lock);
		}
		if (s == OK) {
			rkt_weight *ws[RKT_QUANT_MAX_CHILDREN];
			float	   *ys[RKT_QUANT_MAX_CHILDREN];
			for (int i = 0; i < n_matmuls; i++) {
				ws[i] = w[i]->handle;
				ys[i] = rkt_ptr(y[i]);
			}
			pthread_mutex_lock(&p->lock);
			if (m == 1) {
				s = rkt_quant_run_many_scaled(p, ws, ys, n_matmuls, rkt_ptr(x), 1, gamma,
											  p->rms_inv);
			} else {
				for (int i = 0; i < n_matmuls && s == OK; i++)
					s = rkt_quant_run_many_scaled(p, &ws[i], &ys[i], 1, rkt_ptr(x), m, gamma,
												  p->rms_inv);
			}
			pthread_mutex_unlock(&p->lock);
		}
		if (s == OK)
			return OK;
		if (!p->npu_failed && s != ERR_UNSUPPORTED) {
			if (m == 1)
				rkt_quant_disable(p, s);
			else
				rkt_quant_disable_prefill(p, s);
		}
	}
	status_code s = rkt_rmsnorm_batch(self, x, norm_w, tmp, n, eps, m);
	if (s != OK)
		return s;
	return rkt_matmul_multi_batch(self, w, w_types, tmp, y, n_list, k, n_matmuls, m);
}

static status_code rkt_rmsnorm_add_batch(backend *self, const buffer *x, const buffer *w,
										 const buffer *residual, buffer *y, int n, float eps,
										 float out_scale, int m) {
	return rkt_rmsnorm_core(self, x, w, y, n, eps, m, 1, residual, out_scale);
}

static status_code rkt_rmsnorm_add(backend *self, const buffer *x, const buffer *w,
								   const buffer *residual, buffer *y, int n, float eps,
								   float out_scale) {
	return rkt_rmsnorm_core(self, x, w, y, n, eps, 1, 1, residual, out_scale);
}

static status_code rkt_rmsnorm_per_head_batch(backend *self, const buffer *x, const buffer *w,
											  buffer *y, int n_heads, int head_dim, float eps,
											  int m) {
	return rkt_rmsnorm_core(self, x, w, y, head_dim, eps, n_heads * m, 1, NULL, 1.0f);
}

static status_code rkt_rmsnorm_per_head(backend *self, const buffer *x, const buffer *w, buffer *y,
										int n_heads, int head_dim, float eps) {
	return rkt_rmsnorm_core(self, x, w, y, head_dim, eps, n_heads, 1, NULL, 1.0f);
}

static status_code rkt_rmsnorm_noweight_batch(backend *self, const buffer *x, buffer *y, int n,
											  float eps, int m) {
	return rkt_rmsnorm_core(self, x, NULL, y, n, eps, m, 0, NULL, 1.0f);
}

static status_code rkt_rmsnorm_noweight(backend *self, const buffer *x, buffer *y, int n,
										float eps) {
	return rkt_rmsnorm_core(self, x, NULL, y, n, eps, 1, 0, NULL, 1.0f);
}

static status_code rkt_rmsnorm_noweight_per_head_batch(backend *self, const buffer *x, buffer *y,
													   int n_heads, int head_dim, float eps,
													   int m) {
	return rkt_rmsnorm_core(self, x, NULL, y, head_dim, eps, n_heads * m, 0, NULL, 1.0f);
}

static status_code rkt_rmsnorm_noweight_per_head(backend *self, const buffer *x, buffer *y,
												 int n_heads, int head_dim, float eps) {
	return rkt_rmsnorm_core(self, x, NULL, y, head_dim, eps, n_heads, 0, NULL, 1.0f);
}

static status_code rkt_qk_norm_rope_batch(backend *self, buffer *q, buffer *k, const buffer *q_w,
										  const buffer *k_w, int n_heads, int n_kv_heads,
										  int head_dim, float eps, int pos_start,
										  const float *cos_base, const float *sin_base,
										  const float *freq_factors, int m) {
	rkt_priv *p = self->priv;
	if (p->npu_failed || m <= RKT_ROPE_LUT_MIN_M || !q || !n_heads || n_kv_heads < 0 ||
		(n_kv_heads && !k) || head_dim < 2 || head_dim % 8 != 0)
		return ERR_UNSUPPORTED;
	int			 th	  = n_heads + n_kv_heads;
	int			 rows = m * th;
	const float *gq	  = NULL;
	const float *gk	  = NULL;
	status_code	 s	  = q_w ? rmsnorm_gamma_f32(p, q_w, head_dim, &gq) : OK;
	if (s == OK && n_kv_heads && k_w)
		s = rmsnorm_gamma_f32(p, k_w, head_dim, &gk);
	if (s != OK)
		return s;
	if (!rkt_ensure_capacity((void **)&p->rope_qk_tmp, &p->rope_qk_tmp_cap, (size_t)rows * head_dim,
							 sizeof(float)) ||
		!rkt_ensure_capacity((void **)&p->rms_inv, &p->rms_inv_cap, (size_t)rows, sizeof(float)))
		return ERR_OUT_OF_MEMORY;
	rkt_weight *sum = sum_weight_get(p, head_dim);
	if (!sum)
		return ERR_OUT_OF_MEMORY;
	float *qf  = rkt_ptr(q);
	float *kf  = n_kv_heads ? rkt_ptr(k) : NULL;
	float *tmp = p->rope_qk_tmp;
	pthread_mutex_lock(&p->lock);
	for (int t = 0; t < m; t++) {
		size_t dst = (size_t)t * th * head_dim;
		memcpy(tmp + dst, qf + (size_t)t * n_heads * head_dim,
			   (size_t)n_heads * head_dim * sizeof(float));
		if (n_kv_heads)
			memcpy(tmp + dst + (size_t)n_heads * head_dim, kf + (size_t)t * n_kv_heads * head_dim,
				   (size_t)n_kv_heads * head_dim * sizeof(float));
	}
	s = rmsnorm_inv_locked(p, tmp, head_dim, eps, rows, sum, p->rms_inv, 1);
	if (s == OK) {
		for (int r = 0; r < rows; r++) {
			size_t		 off = (size_t)r * head_dim;
			float		 inv = p->rms_inv[r];
			const float *g	 = (r % th) < n_heads ? gq : gk;
			int			 j	 = 0;
			for (; j + 4 <= head_dim; j += 4) {
				float32x4_t x =
					vaddq_f32(vld1q_f32(p->rms_x_hi + off + j), vld1q_f32(p->rms_x_lo + off + j));
				float32x4_t y = vmulq_n_f32(x, inv);
				if (g)
					y = vmulq_f32(y, vld1q_f32(g + j));
				vst1q_f32(tmp + off + j, y);
			}
			for (; j < head_dim; j++) {
				float x		 = p->rms_x_hi[off + j] + p->rms_x_lo[off + j];
				tmp[off + j] = x * inv * (g ? g[j] : 1.0f);
			}
		}
		int	   chunks	= (head_dim + RKT_LUT_CHUNK - 1) / RKT_LUT_CHUNK;
		size_t row_span = (size_t)chunks * RKT_LUT_CHUNK;
		size_t per		= (size_t)rows * row_span;
		if (!rkt_ensure_capacity((void **)&p->rope16, &p->rope16_cap, per * 4, sizeof(uint16_t)))
			s = ERR_OUT_OF_MEMORY;
		if (s == OK) {
			uint16_t *px		  = p->rope16;
			uint16_t *pp		  = px + per;
			uint16_t *pc		  = pp + per;
			uint16_t *ps		  = pc + per;
			int		  half		  = head_dim / 2;
			double	  theta_scale = 0.0;
			if (freq_factors)
				theta_scale = pow((double)self->rope_theta, -2.0 / (double)head_dim);
			float  cs_stack[512];
			float *cs =
				freq_factors && half > 256 ? xmalloc((size_t)half * 2 * sizeof(float)) : NULL;
			uint16_t cpat[512], spat[512];
			for (int t = 0; t < m && s == OK; t++) {
				int			 pos = pos_start + t;
				const float *c;
				const float *sn;
				float		*cs_row = NULL;
				if (freq_factors) {
					cs_row = cs ? cs : cs_stack;
					rope_cs_fill(cs_row, half, pos, theta_scale, freq_factors);
					c  = NULL;
					sn = NULL;
				} else {
					c  = cos_base + (size_t)pos * half;
					sn = sin_base + (size_t)pos * half;
				}
				if (self->rope_neox) {
					for (int j = 0; j < half; j++) {
						float	 cc	  = cs_row ? cs_row[2 * j] : c[j];
						float	 ss	  = cs_row ? cs_row[2 * j + 1] : sn[j];
						uint16_t cc16 = f32_to_f16_bits(cc);
						cpat[j] = cpat[j + half] = cc16;
						spat[j]					 = f32_to_f16_bits(-ss);
						spat[j + half]			 = f32_to_f16_bits(ss);
					}
				} else {
					for (int j = 0; j < half; j++) {
						float	 cc	  = cs_row ? cs_row[2 * j] : c[j];
						float	 ss	  = cs_row ? cs_row[2 * j + 1] : sn[j];
						uint16_t cc16 = f32_to_f16_bits(cc);
						cpat[2 * j] = cpat[2 * j + 1] = cc16;
						spat[2 * j]					  = f32_to_f16_bits(-ss);
						spat[2 * j + 1]				  = f32_to_f16_bits(ss);
					}
				}
				if (row_span > (size_t)head_dim) {
					memset(cpat + head_dim, 0, (row_span - head_dim) * sizeof(uint16_t));
					memset(spat + head_dim, 0, (row_span - head_dim) * sizeof(uint16_t));
				}
				for (int h = 0; h < th; h++) {
					size_t		 r	 = (size_t)t * th + h;
					const float *src = tmp + r * head_dim;
					uint16_t	*rx	 = px + r * row_span;
					uint16_t	*rp	 = pp + r * row_span;
					rkt_convert_to_f16(rx, src, (size_t)head_dim);
					if (row_span > (size_t)head_dim)
						memset(rx + head_dim, 0, (row_span - head_dim) * sizeof(uint16_t));
					if (self->rope_neox) {
						memcpy(rp, rx + half, (size_t)half * sizeof(uint16_t));
						memcpy(rp + half, rx, (size_t)half * sizeof(uint16_t));
					} else {
						for (int j = 0; j < head_dim; j += 8)
							vst1q_u16(rp + j, vrev32q_u16(vld1q_u16(rx + j)));
					}
					if (row_span > (size_t)head_dim)
						memset(rp + head_dim, 0, (row_span - head_dim) * sizeof(uint16_t));
					memcpy(pc + r * row_span, cpat, row_span * sizeof(uint16_t));
					memcpy(ps + r * row_span, spat, row_span * sizeof(uint16_t));
				}
			}
			xfree(cs);
			if (s == OK)
				s = rkt_lut_rope_f16_rows(p, &p->lut, px, pp, pc, ps, tmp, head_dim, rows);
		}
	}
	pthread_mutex_unlock(&p->lock);
	if (s == OK) {
		for (int t = 0; t < m; t++) {
			size_t src = (size_t)t * th * head_dim;
			memcpy(qf + (size_t)t * n_heads * head_dim, tmp + src,
				   (size_t)n_heads * head_dim * sizeof(float));
			if (n_kv_heads)
				memcpy(kf + (size_t)t * n_kv_heads * head_dim,
					   tmp + src + (size_t)n_heads * head_dim,
					   (size_t)n_kv_heads * head_dim * sizeof(float));
		}
	}
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu qk_norm_rope batch failed (m=%d h=%d kv=%d d=%d status=%d, errno=%d)", m,
			 n_heads, n_kv_heads, head_dim, s, errno);
	}
	return s;
}

static status_code rkt_qk_norm_rope(backend *self, buffer *q, buffer *k, const buffer *q_w,
									const buffer *k_w, int n_heads, int n_kv_heads, int head_dim,
									float eps, int pos_start, const float *cos_base,
									const float *sin_base, const float *freq_factors, int m) {
	if (!q || !n_heads || n_kv_heads < 0 || (n_kv_heads && !k) || m < 1)
		goto unfused;
	if (m != 1) {
		status_code bs =
			rkt_qk_norm_rope_batch(self, q, k, q_w, k_w, n_heads, n_kv_heads, head_dim, eps,
								   pos_start, cos_base, sin_base, freq_factors, m);
		if (bs != ERR_UNSUPPORTED)
			return bs;
		goto unfused;
	}
	rkt_priv *p = self->priv;
	if (p->npu_failed || head_dim < 2 || head_dim % 8 != 0)
		goto unfused;
	int			 total = n_heads + n_kv_heads;
	const float *gq	   = NULL;
	const float *gk	   = NULL;
	status_code	 s	   = q_w ? rmsnorm_gamma_f32(p, q_w, head_dim, &gq) : OK;
	if (s == OK && n_kv_heads && k_w)
		s = rmsnorm_gamma_f32(p, k_w, head_dim, &gk);
	if (s != OK)
		return s;
	if (!rkt_ensure_capacity((void **)&p->rope_qk_tmp, &p->rope_qk_tmp_cap,
							 (size_t)total * head_dim, sizeof(float)) ||
		!rkt_ensure_capacity((void **)&p->rms_inv, &p->rms_inv_cap, (size_t)total, sizeof(float)))
		return ERR_OUT_OF_MEMORY;
	rkt_weight *sum = sum_weight_get(p, head_dim);
	if (!sum)
		return ERR_OUT_OF_MEMORY;
	float *qf  = rkt_ptr(q);
	float *kf  = n_kv_heads ? rkt_ptr(k) : NULL;
	float *tmp = p->rope_qk_tmp;
	pthread_mutex_lock(&p->lock);
	memcpy(tmp, qf, (size_t)n_heads * head_dim * sizeof(float));
	if (n_kv_heads)
		memcpy(tmp + (size_t)n_heads * head_dim, kf, (size_t)n_kv_heads * head_dim * sizeof(float));
	s = rmsnorm_inv_locked(p, tmp, head_dim, eps, total, sum, p->rms_inv, 1);
	if (s == OK) {
		for (int r = 0; r < total; r++) {
			size_t		 off = (size_t)r * head_dim;
			float		 inv = p->rms_inv[r];
			const float *g	 = r < n_heads ? gq : gk;
			int			 j	 = 0;
			for (; j + 4 <= head_dim; j += 4) {
				float32x4_t x =
					vaddq_f32(vld1q_f32(p->rms_x_hi + off + j), vld1q_f32(p->rms_x_lo + off + j));
				float32x4_t y = vmulq_n_f32(x, inv);
				if (g)
					y = vmulq_f32(y, vld1q_f32(g + j));
				vst1q_f32(tmp + off + j, y);
			}
			for (; j < head_dim; j++) {
				float x		 = p->rms_x_hi[off + j] + p->rms_x_lo[off + j];
				tmp[off + j] = x * inv * (g ? g[j] : 1.0f);
			}
		}
		rkt_weight *rot = NULL;
		s = rope_rotation_prepare(p, head_dim, head_dim, pos_start, self->rope_neox,
								  self->rope_theta, freq_factors, cos_base, sin_base, &rot);
		if (s == OK)
			s = rkt_dense_matmul(p, rot, 0, head_dim, tmp, tmp, total);
	}
	if (s == OK)
		s = rkt_queue_sync(p);
	if (s == OK) {
		memcpy(qf, tmp, (size_t)n_heads * head_dim * sizeof(float));
		if (n_kv_heads)
			memcpy(kf, tmp + (size_t)n_heads * head_dim,
				   (size_t)n_kv_heads * head_dim * sizeof(float));
	}
	if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu qk_norm_rope failed (h=%d kv=%d d=%d status=%d, errno=%d)", n_heads,
			 n_kv_heads, head_dim, s, errno);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
unfused:
	{
		status_code s =
			q_w ? rkt_rmsnorm_per_head_batch(self, q, q_w, q, n_heads, head_dim, eps, m) : OK;
		if (s == OK && n_kv_heads)
			s = k_w ? rkt_rmsnorm_per_head_batch(self, k, k_w, k, n_kv_heads, head_dim, eps, m)
					: OK;
		if (s == OK)
			s = rkt_rope_ext_batch(self, q, n_heads, head_dim, pos_start, cos_base, sin_base,
								   freq_factors, m);
		if (s == OK && n_kv_heads)
			s = rkt_rope_ext_batch(self, k, n_kv_heads, head_dim, pos_start, cos_base, sin_base,
								   freq_factors, m);
		return s;
	}
}

static status_code rkt_scale_inplace(backend *self, buffer *x, float scale, int n) {
	rkt_priv *p = self->priv;
	if (n <= 0 || scale == 1.0f)
		return OK;
	status_code s = ERR_UNSUPPORTED;
	if (!p->npu_failed) {
		pthread_mutex_lock(&p->lock);
		s = rkt_lut_scale_inplace(p, &p->lut, rkt_ptr(x), n, scale);
		if (s != OK && s != ERR_UNSUPPORTED && !p->npu_failed) {
			rkt_npu_record_failure(p);
			WARN("rocket: npu scale failed (n=%d status=%d, errno=%d)", n, s, errno);
		}
		pthread_mutex_unlock(&p->lock);
	}
	if (s == OK)
		return OK;
	backend *host = backend_host();
	if (!host || !host->scale_inplace)
		return ERR_UNSUPPORTED;
	backend_report_host_fallback(self, "scale_inplace", HFB_OP_NOT_NATIVE, "n=%d scale=%g", n,
								 (double)scale);
	return host->scale_inplace(host, x, scale, n);
}

static status_code rkt_kv_alloc(backend *self, const kv_desc *desc, buffer *k_out, buffer *v_out) {
	rkt_priv *p = self->priv;
	if (desc->kv_quant != KV_QUANT_F16 || desc->n_layers < 1 || desc->n_ctx < 1)
		return ERR_UNSUPPORTED;
	if (rkt_align_up(desc->n_ctx, RKT_K_ALIGN) > RKT_MAX_K)
		return ERR_UNSUPPORTED;
	int		n_slots = desc->n_kv_layers > 0 ? desc->n_kv_layers : desc->n_layers;
	rkt_kv *kv		= xcalloc(1, sizeof(*kv));
	kv->magic		= RKT_KV_MAGIC;
	kv->n_slots		= n_slots;
	kv->slots		= xcalloc((size_t)n_slots, sizeof(*kv->slots));
	int			pos = rkt_align_up(desc->n_ctx, RKT_K_ALIGN);
	status_code s	= OK;
	for (int i = 0; i < n_slots && s == OK; i++) {
		rkt_kv_slot *sl = &kv->slots[i];
		sl->hd			= desc->layer_head_dim ? desc->layer_head_dim[i] : desc->head_dim;
		sl->kvh			= desc->layer_n_kv_heads ? desc->layer_n_kv_heads[i] : desc->n_kv_heads;
		sl->pos_pad		= pos;
		if (sl->hd < 1 || sl->kvh < 1) {
			sl->hd	   = 0;
			sl->kvh	   = 0;
			sl->hd_pad = 0;
			continue;
		}
		sl->hd_pad = rkt_align_up(sl->hd, RKT_K_ALIGN);
		if (sl->hd_pad > RKT_MAX_K || sl->pos_pad > RKT_MAX_K)
			s = ERR_UNSUPPORTED;
		else {
			sl->k		= kv_weight_build(p, sl->kvh * sl->pos_pad, sl->hd, sl->hd_pad, 0);
			int kv_tile = sl->pos_pad >= 4096	? RKT_ATTN_KV_TILE_MAX
						  : sl->pos_pad >= 2048 ? 512
												: RKT_ATTN_KV_TILE_MIN;
			int v_rows	= sl->kvh * sl->hd_pad;
			sl->v		= kv_weight_build(p, v_rows, sl->pos_pad, sl->pos_pad, kv_tile);
			if (!sl->k || !sl->v)
				s = ERR_OUT_OF_MEMORY;
		}
	}
	if (s != OK) {
		for (int i = 0; i < n_slots; i++) {
			if (kv->slots[i].k)
				destroy_weight(p, kv->slots[i].k);
			if (kv->slots[i].v)
				destroy_weight(p, kv->slots[i].v);
		}
		xfree(kv->slots);
		xfree(kv);
		return s;
	}
	int max_hd = desc->head_dim;
	if (desc->layer_head_dim)
		for (int i = 0; i < n_slots; i++)
			if (desc->layer_head_dim[i] > max_hd)
				max_hd = desc->layer_head_dim[i];
	size_t bytes = (size_t)n_slots * desc->n_kv_heads * pos * rkt_align_up(max_hd, RKT_K_ALIGN) *
				   sizeof(uint16_t) * 2;
	*k_out		 = (buffer){.handle = kv, .size = bytes, .owner = self};
	*v_out		 = *k_out;
	return OK;
}

static void rkt_kv_free(backend *self, buffer *k, buffer *v) {
	(void)v;
	rkt_priv *p	 = self->priv;
	rkt_kv	 *kv = k ? k->handle : NULL;
	if (!kv || kv->magic != RKT_KV_MAGIC)
		return;
	rkt_kv_destroy(p, kv);
	*k = (buffer){0};
	if (v)
		*v = (buffer){0};
}

static const rkt_kv_slot *kv_slot_of(const buffer *cache, int layer) {
	rkt_kv *kv = cache ? cache->handle : NULL;
	if (!kv || kv->magic != RKT_KV_MAGIC || layer < 0 || layer >= kv->n_slots)
		return NULL;
	return &kv->slots[layer];
}

static status_code rkt_kv_put_batch(backend *self, buffer *k, buffer *v, int layer, int pos_start,
									const buffer *k_in, const buffer *v_in, int in_row_stride,
									int n_kv_heads, int head_dim, int n_ctx, int n_kv_heads_active,
									int m) {
	(void)n_ctx;
	(void)n_kv_heads;
	rkt_priv		  *p  = self->priv;
	const rkt_kv_slot *sl = kv_slot_of(k, layer);
	if (!sl || head_dim < 1 || head_dim > sl->hd || !v || v->handle != k->handle) {
		ERROR("rocket: kv_put rejected: slot=%d sl=%p sl.hd=%d head_dim=%d handle_match=%d", layer,
			  (const void *)sl, sl ? sl->hd : -1, head_dim, v && k && v->handle == k->handle);
		return ERR_INVALID_ARG;
	}
	int n_active = n_kv_heads_active > 0 ? n_kv_heads_active : sl->kvh;
	if (n_active > sl->kvh || m < 1 || pos_start < 0 || pos_start + m > sl->pos_pad) {
		ERROR("rocket: kv_put rejected: slot=%d kvh=%d sl.kvh=%d n_active=%d m=%d pos=%d "
			  "pos_pad=%d",
			  layer, n_kv_heads_active, sl->kvh, n_active, m, pos_start, sl->pos_pad);
		return ERR_INVALID_ARG;
	}
	rkt_kchunk *kc = &sl->k->kchunks[0];
	rkt_kchunk *vc = &sl->v->kchunks[0];
	if (kc->k_len > RKT_MAX_K || vc->k_len > RKT_MAX_K)
		return ERR_UNSUPPORTED;
	const float *kf	 = rkt_ptr(k_in);
	const float *vf	 = rkt_ptr(v_in);
	uint16_t	*row = NULL;
	status_code	 s	 = OK;
	pthread_mutex_lock(&p->lock);
	if (!rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)kc->k_len, sizeof(uint16_t)))
		s = ERR_OUT_OF_MEMORY;
	row = (uint16_t *)p->x16;
	for (int r = 0; s == OK && r < m; r++) {
		int pos = pos_start + r;
		for (int h = 0; s == OK && h < n_active; h++) {
			const float *krow = kf + (size_t)r * in_row_stride + (size_t)h * head_dim;
			rkt_convert_to_f16(row, krow, (size_t)head_dim);
			memset(row + head_dim, 0, (size_t)(kc->k_len - head_dim) * sizeof(uint16_t));
			int				k_global = h * sl->pos_pad + pos;
			const rkt_part *pt		 = rkt_part_for_row(kc, k_global);
			if (!pt) {
				s = ERR_INTERNAL;
				break;
			}
			rkt_tile_weight_row(pt->bo.map, row, kc->k_len, k_global - pt->row_start);
		}
	}
	for (int h = 0; s == OK && h < n_active; h++) {
		for (int d = 0; s == OK && d < head_dim; d++) {
			int v_global = h * sl->hd_pad + d;
			int t		 = 0;
			while (t < m) {
				int				  pos	  = pos_start + t;
				const rkt_kchunk *vck	  = &sl->v->kchunks[pos / vc->k_len];
				int				  v_local = pos % vck->k_len;
				int				  v_col	  = v_local / RKT_TILE_COLS;
				int				  v_rem	  = v_local % RKT_TILE_COLS;
				const rkt_part	 *vp	  = rkt_part_for_row(vck, v_global);
				if (!vp) {
					s = ERR_INTERNAL;
					break;
				}
				int		  local = v_global - vp->row_start;
				size_t	  vtile = ((size_t)(local / RKT_TILE_ROWS) * (vck->k_len / RKT_TILE_COLS) +
								   (size_t)v_col) *
								  (RKT_TILE_ROWS * RKT_TILE_COLS);
				uint16_t *cell	= (uint16_t *)vp->bo.map + vtile +
								  (size_t)(local % RKT_TILE_ROWS) * RKT_TILE_COLS + v_rem;
				int		  run	= RKT_TILE_COLS - v_rem;
				if (run > m - t)
					run = m - t;
				if (run > vck->k_len - v_local)
					run = vck->k_len - v_local;
				for (int j = 0; j < run; j++)
					cell[j] = f32_to_f16_bits(
						vf[(size_t)(t + j) * in_row_stride + (size_t)h * head_dim + d]);
				t += run;
			}
		}
	}
	if (s == OK) {
		for (int c = 0; c < RKT_MAX_CORES; c++) {
			if (kc->part[c].bo.map && rkt_bo_flush(&p->dev, &kc->part[c].bo))
				s = ERR_IO;
			for (int ci = 0; ci < sl->v->n_kchunks; ci++)
				if (sl->v->kchunks[ci].part[c].bo.map &&
					rkt_bo_flush(&p->dev, &sl->v->kchunks[ci].part[c].bo))
					s = ERR_IO;
		}
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_kv_put(backend *self, buffer *k, buffer *v, int layer, int pos,
							  const buffer *k_in, const buffer *v_in, int n_kv_heads, int head_dim,
							  int n_ctx, int n_kv_heads_active) {
	return rkt_kv_put_batch(self, k, v, layer, pos, k_in, v_in, n_kv_heads * head_dim, n_kv_heads,
							head_dim, n_ctx, n_kv_heads_active, 1);
}

static status_code rkt_kv_range_copy(backend *self, buffer *k, buffer *v, int layer, int pos_start,
									 int n_rows, int head_dim, int n_kv_heads_active,
									 uint8_t *dst_k, uint8_t *dst_v, const uint8_t *src_k,
									 const uint8_t *src_v) {
	rkt_priv		  *p  = self->priv;
	const rkt_kv_slot *sl = kv_slot_of(k, layer);
	if (!sl || head_dim < 1 || head_dim > sl->hd || !v || v->handle != k->handle)
		return ERR_INVALID_ARG;
	int n_active = n_kv_heads_active > 0 ? n_kv_heads_active : sl->kvh;
	if (n_active > sl->kvh || n_rows < 1 || pos_start < 0 || pos_start + n_rows > sl->pos_pad)
		return ERR_INVALID_ARG;
	bool			  importing = src_k != NULL;
	const rkt_kchunk *kc		= &sl->k->kchunks[0];
	const rkt_kchunk *vc		= &sl->v->kchunks[0];
	const int		  k_groups	= (head_dim + RKT_TILE_COLS - 1) / RKT_TILE_COLS;

	pthread_mutex_lock(&p->lock);
	status_code s = OK;
	for (int h = 0; s == OK && h < n_active; h++)
		for (int t = 0; s == OK && t < n_rows; t++) {
			int				pos		 = pos_start + t;
			size_t			host_off = ((size_t)h * (size_t)n_rows + (size_t)t) * (size_t)head_dim;
			int				k_global = h * sl->pos_pad + pos;
			const rkt_part *kp		 = rkt_part_for_row(kc, k_global);
			if (!kp) {
				s = ERR_INTERNAL;
				break;
			}
			int local = k_global - kp->row_start;
			for (int g = 0; g < k_groups; g++) {
				int	   cols = MIN(RKT_TILE_COLS, head_dim - g * RKT_TILE_COLS);
				size_t tile = ((size_t)(local / RKT_TILE_ROWS) * (kc->k_len / RKT_TILE_COLS) + g) *
								  (RKT_TILE_ROWS * RKT_TILE_COLS) +
							  (size_t)(local % RKT_TILE_ROWS) * RKT_TILE_COLS;
				uint16_t *dev  = (uint16_t *)kp->bo.map + tile;
				size_t	  host = host_off + (size_t)g * RKT_TILE_COLS;
				if (importing)
					memcpy(dev, (const uint16_t *)src_k + host, (size_t)cols * sizeof(uint16_t));
				else
					memcpy((uint16_t *)dst_k + host, dev, (size_t)cols * sizeof(uint16_t));
			}
			const rkt_kchunk *vck	  = &sl->v->kchunks[pos / vc->k_len];
			int				  v_local = pos % vc->k_len;
			int				  v_col = v_local / RKT_TILE_COLS, v_rem = v_local % RKT_TILE_COLS;
			const rkt_part	 *vp = NULL;
			for (int d = 0; d < head_dim; d++) {
				int v_global = h * sl->hd_pad + d;
				if (!vp || v_global < vp->row_start || v_global >= vp->row_start + vp->row_count)
					vp = rkt_part_for_row(vck, v_global);
				if (!vp) {
					s = ERR_INTERNAL;
					break;
				}
				int		  vlocal = v_global - vp->row_start;
				size_t	  vtile = ((size_t)(vlocal / RKT_TILE_ROWS) * (vck->k_len / RKT_TILE_COLS) +
								   (size_t)v_col) *
								  (RKT_TILE_ROWS * RKT_TILE_COLS);
				uint16_t *cell	= (uint16_t *)vp->bo.map + vtile +
								  (size_t)(vlocal % RKT_TILE_ROWS) * RKT_TILE_COLS + v_rem;
				if (importing)
					*cell = ((const uint16_t *)src_v)[host_off + d];
				else
					((uint16_t *)dst_v)[host_off + d] = *cell;
			}
		}
	if (s == OK && importing)
		for (int c = 0; c < RKT_MAX_CORES; c++) {
			if (kc->part[c].bo.map && rkt_bo_flush(&p->dev, &kc->part[c].bo))
				s = ERR_IO;
			for (int ci = 0; ci < sl->v->n_kchunks; ci++)
				if (sl->v->kchunks[ci].part[c].bo.map &&
					rkt_bo_flush(&p->dev, &sl->v->kchunks[ci].part[c].bo))
					s = ERR_IO;
		}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_kv_export(backend *self, const buffer *k, const buffer *v, int layer,
								 int pos_start, int n_rows, int n_kv_heads, int head_dim, int n_ctx,
								 int n_kv_heads_active, void *k_dst, void *v_dst) {
	(void)n_kv_heads;
	(void)n_ctx;
	return rkt_kv_range_copy(self, (buffer *)k, (buffer *)v, layer, pos_start, n_rows, head_dim,
							 n_kv_heads_active, k_dst, v_dst, NULL, NULL);
}

static status_code rkt_kv_import(backend *self, buffer *k, buffer *v, int layer, int pos_start,
								 int n_rows, int n_kv_heads, int head_dim, int n_ctx,
								 int n_kv_heads_active, const void *k_src, const void *v_src) {
	(void)n_kv_heads;
	(void)n_ctx;
	return rkt_kv_range_copy(self, k, v, layer, pos_start, n_rows, head_dim, n_kv_heads_active,
							 NULL, NULL, k_src, v_src);
}

static float softmax_scaled_max(const float *sc, int lo, int hi, float scale) {
	float		mx = -INFINITY;
	int			t  = lo;
	float32x4_t vm = vdupq_n_f32(-INFINITY);
	for (; t + 4 <= hi; t += 4)
		vm = vmaxq_f32(vm, vmulq_n_f32(vld1q_f32(sc + t), scale));
	mx = vmaxvq_f32(vm);
	for (; t < hi; t++) {
		float v = sc[t] * scale;
		if (v > mx)
			mx = v;
	}
	return mx;
}

static double softmax_exp_sum(const float *sc, float *pr, int lo, int hi, float scale, float mx) {
	double		sum = 0.0;
	int			t	= lo;
	float32x4_t vmx = vdupq_n_f32(mx);
	while (t + 4 <= hi) {
		float32x4_t acc = vdupq_n_f32(0.0f);
		int			end = t + 4 * 256 < hi ? t + 4 * 256 : hi;
		for (; t + 4 <= end; t += 4) {
			float32x4_t e = vexpq_f32(vsubq_f32(vmulq_n_f32(vld1q_f32(sc + t), scale), vmx));
			vst1q_f32(pr + t, e);
			acc = vaddq_f32(acc, e);
		}
		sum += (double)vaddvq_f32(acc);
	}
	for (; t < hi; t++) {
		float e = num_expf(sc[t] * scale - mx);
		pr[t]	= e;
		sum += e;
	}
	return sum;
}

static void softmax_normalize(float *pr, int n, float inv) {
	int t = 0;
	for (; t + 4 <= n; t += 4)
		vst1q_f32(pr + t, vmulq_n_f32(vld1q_f32(pr + t), inv));
	for (; t < n; t++)
		pr[t] *= inv;
}

static void attention_softmax(const float *scores, float *probs, int m, int n_i, int span16,
							  int pos_pad, int pos_start, int window, float scale) {
	for (int r = 0; r < m; r++) {
		int lim	 = pos_start + r + 1;
		int t_lo = window > 0 ? pos_start + r + 1 - window : 0;
		if (t_lo < 0)
			t_lo = 0;
		for (int i = 0; i < n_i; i++) {
			const float *sc	 = scores + (size_t)(r * n_i + i) * span16;
			float		*pr	 = probs + (size_t)(r * n_i + i) * pos_pad;
			float		 mx	 = softmax_scaled_max(sc, t_lo, lim, scale);
			double		 sum = softmax_exp_sum(sc, pr, t_lo, lim, scale, mx);
			softmax_normalize(pr, lim, (float)(1.0 / sum));
		}
	}
}

static status_code rkt_attention_batch(backend *self, const buffer *q, const buffer *k_cache,
									   const buffer *v_cache, buffer *out, int layer, int pos_start,
									   int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									   int flash_attn, float scale, int n_kv_heads_active, int m,
									   int window);

static attn_head_buf attn_head(const attn_job *j, float *ws, int i) {
	float *q	  = ws + (size_t)i * j->group_floats;
	float *scores = q + (size_t)2 * j->rows * j->q_dim;
	return (attn_head_buf){
		.q		  = q,
		.out	  = q + (size_t)j->rows * j->q_dim,
		.scores	  = scores,
		.probs	  = scores + (size_t)j->rows * j->span16,
		.q16	  = j->q16_base ? j->q16_base + (size_t)i * j->q16_group : NULL,
		.scores16 = j->scores16_base ? j->scores16_base + (size_t)i * j->scores16_group : NULL,
	};
}

static status_code attn_enqueue_scores(const attn_job *j, float *ws, int g0, int count) {
	for (int i = 0; i < count; i++) {
		int			  g = g0 + i;
		attn_head_buf b = attn_head(j, ws, i);
		for (int row = 0; row < j->rows; row++) {
			int r	 = row / j->n_groups;
			int lim	 = j->pos_start + r + 1;
			int t_lo = j->window > 0 ? lim - j->window : 0;
			if (t_lo < 0)
				t_lo = 0;
			float *pr = b.probs + (size_t)row * j->sl->pos_pad;
			if (t_lo > 0)
				memset(pr, 0, (size_t)t_lo * sizeof(float));
			if (lim < j->span)
				memset(pr + lim, 0, (size_t)(j->span - lim) * sizeof(float));
		}
		for (int r = 0; r < j->m; r++)
			for (int h = 0; h < j->n_groups; h++) {
				float *qrow = b.q + (size_t)(r * j->n_groups + h) * j->q_dim;
				memcpy(qrow,
					   j->qf + ((size_t)r * j->n_heads + (size_t)g * j->n_groups + h) * j->head_dim,
					   (size_t)j->head_dim * sizeof(float));
				memset(qrow + j->head_dim, 0, (size_t)(j->q_dim - j->head_dim) * sizeof(float));
			}
		status_code s;
		if (b.q16 && b.scores16) {
			rkt_pack_a_f16_native_k8_m8(b.q16, b.q, j->rows, j->q_dim, j->scale);
			s = rkt_dense_matmul_native_qk(j->p, j->sl->k, g * j->sl->pos_pad, j->span16, b.q16,
										   b.scores16, j->rows);
			if (s != OK)
				return s;
		} else {
			s = rkt_dense_matmul_enqueue(j->p, j->sl->k, g * j->sl->pos_pad, j->span16, b.q,
										 b.scores, j->rows);
		}
		if (s != OK)
			return s;
	}
	return OK;
}

static void attn_scores_native_to_f32(const uint16_t *src, float *dst, int rows, int span16) {
	for (int r = 0; r < rows; r++)
		for (int t = 0; t < span16; t++)
			dst[(size_t)r * span16 + t] = f16_bits_to_f32(
				src[((size_t)(t / 8) * (size_t)rows + (size_t)r) * 8 + (size_t)(t % 8)]);
}

static void attn_probs_to_native(const float *probs, uint16_t *native, float *den, int rows,
								 int native_span, int m, int n_groups, int pos_start, int window,
								 int pos_pad) {
	for (int row = 0; row < rows; row++) {
		int r	 = row / n_groups;
		int lim	 = pos_start + r + 1;
		int t_lo = window > 0 ? lim - window : 0;
		if (t_lo < 0)
			t_lo = 0;
		float d = 0.0f;
		for (int t = 0; t < native_span; t++) {
			float p = t >= t_lo && t < lim ? probs[(size_t)row * pos_pad + t] : 0.0f;
			native[((size_t)(t / 8) * (size_t)rows + (size_t)row) * 8 + (size_t)(t % 8)] =
				f32_to_f16_bits(p);
			d += p;
		}
		den[row] = d;
	}
}

static void attn_softmax_rows(int lo, int hi, int tid, void *arg) {
	(void)tid;
	const attn_sm_job *job = arg;
	const attn_job	  *j   = job->j;
	for (int i = lo; i < hi; i++) {
		attn_head_buf b		   = attn_head(j, job->ws, i);
		float		  sm_scale = j->scale;
		if (b.scores16) {
			attn_scores_native_to_f32(b.scores16, b.scores, j->rows, j->span16);
			sm_scale = 1.0f;
		}
		attention_softmax(b.scores, b.probs, j->m, j->n_groups, j->span16, j->sl->pos_pad,
						  j->pos_start, j->window, sm_scale);
		if (b.probs16 && b.den)
			attn_probs_to_native(b.probs, b.probs16, b.den, j->rows,
								 rkt_align_up(j->sl->pos_pad, 8), j->m, j->n_groups, j->pos_start,
								 j->window, j->sl->pos_pad);
	}
}

static status_code attn_enqueue_values(const attn_job *j, float *ws, int g0, int count) {
	attn_sm_job job = {.j = j, .ws = ws};
	tpool_parallel_for(tpool_fetch_pool(), count,
					   (size_t)count * j->rows * j->span >= 8192 ? 1 : count + 1, attn_softmax_rows,
					   &job);
	for (int i = 0; i < count; i++) {
		attn_head_buf b = attn_head(j, ws, i);
		status_code	  s = ERR_UNSUPPORTED;
		if (b.probs16 && b.out16) {
			s = rkt_dense_matmul_native_pv(j->p, j->sl->v, (g0 + i) * j->sl->hd_pad, j->head_dim,
										   b.probs16, b.out16, j->rows, j->span);
		} else {
			s = rkt_dense_matmul_enqueue_k(j->p, j->sl->v, (g0 + i) * j->sl->hd_pad, j->head_dim,
										   b.probs, b.out, j->rows, j->span);
		}
		if (s != OK)
			return s;
	}
	return OK;
}

static void attn_copy_out(const attn_job *j, float *ws, int g0, int count) {
	for (int i = 0; i < count; i++) {
		attn_head_buf b = attn_head(j, ws, i);
		if (b.out16 && b.den) {
			for (int r = 0; r < j->m; r++) {
				float *dst = j->outf + ((size_t)r * j->n_heads + (size_t)(g0 + i) * j->n_groups) *
										   j->head_dim;
				for (int h = 0; h < j->n_groups; h++) {
					int	  row = r * j->n_groups + h;
					float inv = b.den[row] > 0.0f ? 1.0f / b.den[row] : 0.0f;
					for (int d = 0; d < j->head_dim; d++)
						dst[(size_t)h * j->head_dim + d] =
							f16_bits_to_f32(
								b.out16[((size_t)(d / 8) * (size_t)j->rows + (size_t)row) * 8 +
										(size_t)(d % 8)]) *
							inv;
				}
			}
		} else {
			for (int r = 0; r < j->m; r++)
				memcpy(j->outf +
						   ((size_t)r * j->n_heads + (size_t)(g0 + i) * j->n_groups) * j->head_dim,
					   b.out + (size_t)r * j->n_groups * j->head_dim,
					   (size_t)j->n_groups * (size_t)j->head_dim * sizeof(float));
		}
	}
}

static int attn_group_count(const attn_job *j, int g0, int batch) {
	return j->n_active - g0 < batch ? j->n_active - g0 : batch;
}

static status_code attn_run_serial(const attn_job *j, float *ws, int batch) {
	for (int g0 = 0; g0 < j->n_active; g0 += batch) {
		int			count = attn_group_count(j, g0, batch);
		status_code s	  = attn_enqueue_scores(j, ws, g0, count);
		if (s == OK)
			s = rkt_queue_flush(j->p);
		if (s == OK)
			s = attn_enqueue_values(j, ws, g0, count);
		if (s == OK)
			s = rkt_queue_flush(j->p);
		if (s != OK)
			return s;
		attn_copy_out(j, ws, g0, count);
	}
	return OK;
}

static status_code attn_run_pipelined(const attn_job *j, int batch) {
	rkt_priv   *p	  = j->p;
	float	   *ws[2] = {p->attn_ws, p->attn_ws + j->group_floats * (size_t)batch};
	status_code s	  = attn_enqueue_scores(j, ws[0], 0, attn_group_count(j, 0, batch));
	if (s == OK)
		s = rkt_queue_flush_async(p);
	for (int g0 = 0, turn = 0; s == OK && g0 < j->n_active; g0 += batch, turn ^= 1) {
		int	   count   = attn_group_count(j, g0, batch);
		int	   next_g0 = g0 + batch;
		float *current = ws[turn];
		if (next_g0 < j->n_active) {
			s = attn_enqueue_scores(j, ws[turn ^ 1], next_g0, attn_group_count(j, next_g0, batch));
			if (s == OK)
				s = rkt_queue_flush_async(p);
		} else {
			s = rkt_queue_sync(p);
		}
		if (s == OK)
			s = attn_enqueue_values(j, current, g0, count);
		if (s == OK)
			s = rkt_queue_flush_async(p);
		if (s == OK)
			s = rkt_queue_sync(p);
		if (s == OK)
			attn_copy_out(j, current, g0, count);
	}
	return s;
}

static status_code rkt_attention_batch_multi(backend *self, const buffer *q, buffer *out,
											 const attn_batch_call *calls, int n_calls, int n_heads,
											 int n_kv_heads, int head_dim, int flash_attn,
											 float scale, int n_kv_heads_active, int window) {
	(void)n_kv_heads;
	(void)flash_attn;
	rkt_priv *p = self->priv;
	if (!calls || n_calls < 1 || !q || !out || head_dim < 1 || n_heads < 1)
		return ERR_INVALID_ARG;
	attn_job	*jobs  = xcalloc((size_t)n_calls, sizeof(*jobs));
	size_t		*bases = xcalloc((size_t)n_calls, sizeof(*bases));
	size_t		 total = 0;
	const float *qf	   = rkt_ptr(q);
	float		*of	   = rkt_ptr(out);
	status_code	 s	   = OK;
	for (int i = 0; i < n_calls && s == OK; i++) {
		const attn_batch_call *c  = &calls[i];
		const rkt_kv_slot	  *sl = kv_slot_of(c->k, c->layer);
		if (!sl || head_dim > sl->hd || !c->v || c->v->handle != c->k->handle || c->rows < 1) {
			s = ERR_UNSUPPORTED;
			break;
		}
		int n_active = n_kv_heads_active > 0 ? n_kv_heads_active : sl->kvh;
		if (n_active > sl->kvh || n_heads < n_active || n_heads % n_active != 0) {
			s = ERR_UNSUPPORTED;
			break;
		}
		int n_groups = n_heads / n_active;
		int span	 = c->pos_start + c->rows;
		if (c->pos_start < 0 || span > sl->pos_pad) {
			s = ERR_UNSUPPORTED;
			break;
		}
		int	   span16		= rkt_align_up(span, RKT_N_ALIGN);
		int	   M			= c->rows * n_groups;
		size_t group_floats = (size_t)M * (2 * sl->hd + span16 + sl->pos_pad);
		jobs[i]				= (attn_job){.p			   = p,
										 .sl		   = sl,
										 .qf		   = qf + (size_t)c->row0 * n_heads * head_dim,
										 .outf		   = of + (size_t)c->row0 * n_heads * head_dim,
										 .group_floats = group_floats,
										 .scale		   = scale,
										 .n_active	   = n_active,
										 .n_heads	   = n_heads,
										 .n_groups	   = n_groups,
										 .m			   = c->rows,
										 .rows		   = M,
										 .span		   = span,
										 .span16	   = span16,
										 .pos_start	   = c->pos_start,
										 .window	   = window,
										 .head_dim	   = head_dim,
										 .q_dim		   = sl->hd};
		bases[i]			= total;
		total += group_floats * (size_t)n_active;
	}
	if (s == OK &&
		!rkt_ensure_capacity((void **)&p->attn_ws, &p->attn_ws_cap, total, sizeof(float)))
		s = ERR_OUT_OF_MEMORY;
	if (s != OK)
		goto done;
	pthread_mutex_lock(&p->lock);
	for (int i = 0; i < n_calls && s == OK; i++)
		s = attn_enqueue_scores(&jobs[i], p->attn_ws + bases[i], 0, jobs[i].n_active);
	if (s == OK)
		s = rkt_queue_flush(p);
	for (int i = 0; i < n_calls && s == OK; i++)
		s = attn_enqueue_values(&jobs[i], p->attn_ws + bases[i], 0, jobs[i].n_active);
	if (s == OK)
		s = rkt_queue_flush(p);
	if (s == OK)
		for (int i = 0; i < n_calls; i++)
			attn_copy_out(&jobs[i], p->attn_ws + bases[i], 0, jobs[i].n_active);
	if (s != OK) {
		rkt_queue_abort(p);
		if (!p->npu_failed) {
			rkt_npu_record_failure(p);
			WARN("rocket: npu multi-attention failed (status %d, errno=%d)", s, errno);
		}
	}
	pthread_mutex_unlock(&p->lock);
done:
	xfree(bases);
	xfree(jobs);
	return s;
}

static status_code rkt_attention_batch_inner(backend *self, const buffer *q, const buffer *k_cache,
											 const buffer *v_cache, buffer *out, int layer,
											 int pos_start, int n_heads, int n_kv_heads,
											 int head_dim, int n_ctx, int flash_attn, float scale,
											 int n_kv_heads_active, int m, int window) {
	(void)flash_attn;
	(void)n_ctx;
	(void)n_kv_heads;
	rkt_priv		  *p  = self->priv;
	const rkt_kv_slot *sl = kv_slot_of(k_cache, layer);
	if (!sl || head_dim < 1 || head_dim > sl->hd || !v_cache || v_cache->handle != k_cache->handle)
		return ERR_INVALID_ARG;
	int n_active = n_kv_heads_active > 0 ? n_kv_heads_active : sl->kvh;
	if (n_active > sl->kvh || n_heads < n_active || n_heads % n_active != 0 || m < 1)
		return ERR_INVALID_ARG;
	int n_groups = n_heads / n_active;
	int span	 = pos_start + m;
	if (pos_start < 0 || span > sl->pos_pad)
		return ERR_INVALID_ARG;
	int	   span16		= rkt_align_up(span, RKT_N_ALIGN);
	int	   M			= m * n_groups;
	size_t group_floats = (size_t)M * (2 * sl->hd + span16 + sl->pos_pad);
	int	   batch		= (int)(RKT_ATTN_BATCH_FLOATS / group_floats);
	batch				= batch < 1 ? 1 : batch > n_active ? n_active : batch;
	int pipelined		= n_active > batch;
	int native			= !pipelined && (M % 4 == 0) && head_dim == 64 && sl->hd == 64;
	if (native) {
		size_t q16_need	  = (size_t)n_active * (size_t)M * (size_t)sl->hd;
		size_t score_span = (size_t)rkt_align_up(span16, 32);
		if (score_span < 32)
			score_span = 32;
		size_t sc16_need   = (size_t)n_active * (size_t)M * score_span;
		size_t native_span = (size_t)rkt_align_up(sl->pos_pad, 8);
		size_t pr16_need   = (size_t)n_active * (size_t)M * native_span;
		size_t out16_need  = (size_t)n_active * (size_t)M * (size_t)rkt_align_up(sl->hd, 32);
		size_t den_need	   = (size_t)n_active * (size_t)M;
		if (!rkt_ensure_capacity((void **)&p->attn_q16, &p->attn_q16_cap, q16_need,
								 sizeof(uint16_t)) ||
			!rkt_ensure_capacity((void **)&p->attn_scores16, &p->attn_scores16_cap, sc16_need,
								 sizeof(uint16_t)) ||
			!rkt_ensure_capacity((void **)&p->attn_probs16, &p->attn_probs16_cap, pr16_need,
								 sizeof(uint16_t)) ||
			!rkt_ensure_capacity((void **)&p->attn_out16, &p->attn_out16_cap, out16_need,
								 sizeof(uint16_t)) ||
			!rkt_ensure_capacity((void **)&p->attn_den, &p->attn_den_cap, den_need, sizeof(float)))
			native = 0;
	}
	if (!rkt_ensure_capacity((void **)&p->attn_ws, &p->attn_ws_cap,
							 group_floats * batch * (pipelined ? 2 : 1), sizeof(float)))
		return ERR_OUT_OF_MEMORY;

	attn_job job = {.p				= p,
					.sl				= sl,
					.qf				= rkt_ptr(q),
					.outf			= rkt_ptr(out),
					.group_floats	= group_floats,
					.scale			= scale,
					.n_active		= n_active,
					.n_heads		= n_heads,
					.n_groups		= n_groups,
					.m				= m,
					.rows			= M,
					.span			= span,
					.span16			= span16,
					.pos_start		= pos_start,
					.window			= window,
					.head_dim		= head_dim,
					.q_dim			= sl->hd,
					.q16_base		= native ? p->attn_q16 : NULL,
					.scores16_base	= native ? p->attn_scores16 : NULL,
					.probs16_base	= native ? p->attn_probs16 : NULL,
					.out16_base		= native ? p->attn_out16 : NULL,
					.den_base		= native ? p->attn_den : NULL,
					.q16_group		= (size_t)M * (size_t)sl->hd,
					.scores16_group = (size_t)M * (size_t)rkt_align_up(span16, 32),
					.probs16_group	= (size_t)M * (size_t)rkt_align_up(sl->pos_pad, 8),
					.out16_group	= (size_t)M * (size_t)rkt_align_up(sl->hd, 32),
					.native_ok		= &native,
					.native_pv =
						native && (sl->v->n_kchunks == 1 || span <= sl->v->kchunks[0].k_len)};

	pthread_mutex_lock(&p->lock);
	status_code s = p->npu_failed ? ERR_COMPUTE_FAIL
					: pipelined	  ? attn_run_pipelined(&job, batch)
								  : attn_run_serial(&job, p->attn_ws, batch);
	if (s != OK && native) {
		rkt_queue_abort(p);
		native			  = 0;
		job.q16_base	  = NULL;
		job.scores16_base = NULL;
		job.probs16_base  = NULL;
		job.out16_base	  = NULL;
		job.den_base	  = NULL;
		s				  = attn_run_serial(&job, p->attn_ws, batch);
	}
	if (s != OK) {
		rkt_queue_abort(p);
		if (!p->npu_failed) {
			rkt_npu_record_failure(p);
			WARN("rocket: npu attention failed (status %d, errno=%d)", s, errno);
		}
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

static status_code rkt_attention_batch(backend *self, const buffer *q, const buffer *k_cache,
									   const buffer *v_cache, buffer *out, int layer, int pos_start,
									   int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									   int flash_attn, float scale, int n_kv_heads_active, int m,
									   int window) {
	const rkt_kv_slot *slot = kv_slot_of(k_cache, layer);
	if ((!slot || slot->kvh < 1 || slot->hd < 1) && k_cache->owner && k_cache->owner != self) {
		backend *host = backend_host();
		if (window > 0 && host && host->attention_swa_batch)
			return host->attention_swa_batch(host, q, k_cache, v_cache, out, layer, pos_start,
											 n_heads, n_kv_heads, head_dim, n_ctx, flash_attn,
											 scale, window, n_kv_heads_active, m);
		if (window <= 0 && host && host->attention_batch)
			return host->attention_batch(host, q, k_cache, v_cache, out, layer, pos_start, n_heads,
										 n_kv_heads, head_dim, n_ctx, flash_attn, scale,
										 n_kv_heads_active, m);
		return ERR_UNSUPPORTED;
	}
	return rkt_attention_batch_inner(self, q, k_cache, v_cache, out, layer, pos_start, n_heads,
									 n_kv_heads, head_dim, n_ctx, flash_attn, scale,
									 n_kv_heads_active, m, window);
}

static status_code rkt_attention(backend *self, const buffer *q, const buffer *k_cache,
								 const buffer *v_cache, buffer *out, int layer, int pos,
								 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
								 int flash_attn, float scale, int n_kv_heads_active) {
	return rkt_attention_batch(self, q, k_cache, v_cache, out, layer, pos, n_heads, n_kv_heads,
							   head_dim, n_ctx, flash_attn, scale, n_kv_heads_active, 1, 0);
}

static status_code rkt_attention_swa(backend *self, const buffer *q, const buffer *k_cache,
									 const buffer *v_cache, buffer *out, int layer, int pos,
									 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									 int flash_attn, float scale, int sliding_window,
									 int n_kv_heads_active) {
	if (sliding_window < 1)
		return ERR_INVALID_ARG;
	return rkt_attention_batch(self, q, k_cache, v_cache, out, layer, pos, n_heads, n_kv_heads,
							   head_dim, n_ctx, flash_attn, scale, n_kv_heads_active, 1,
							   sliding_window);
}

static status_code rkt_attention_swa_batch(backend *self, const buffer *q, const buffer *k_cache,
										   const buffer *v_cache, buffer *out, int layer,
										   int pos_start, int n_heads, int n_kv_heads, int head_dim,
										   int n_ctx, int flash_attn, float scale,
										   int sliding_window, int n_kv_heads_active, int m) {
	if (sliding_window < 1)
		return ERR_INVALID_ARG;
	return rkt_attention_batch(self, q, k_cache, v_cache, out, layer, pos_start, n_heads,
							   n_kv_heads, head_dim, n_ctx, flash_attn, scale, n_kv_heads_active, m,
							   sliding_window);
}

static status_code rkt_attention_batch_fn(backend *self, const buffer *q, const buffer *k_cache,
										  const buffer *v_cache, buffer *out, int layer,
										  int pos_start, int n_heads, int n_kv_heads, int head_dim,
										  int n_ctx, int flash_attn, float scale,
										  int n_kv_heads_active, int m) {
	return rkt_attention_batch(self, q, k_cache, v_cache, out, layer, pos_start, n_heads,
							   n_kv_heads, head_dim, n_ctx, flash_attn, scale, n_kv_heads_active, m,
							   0);
}

static size_t rkt_mem_available(backend *self) {
	(void)self;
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
}

static size_t rkt_mem_total(backend *self) {
	(void)self;
	struct sysinfo si;
	if (sysinfo(&si) == 0)
		return (size_t)si.totalram * (size_t)si.mem_unit;
	return 0;
}

static status_code rkt_mem_bandwidth_probe(backend *self, double *bytes_per_sec) {
	backend *host = backend_host();
	if (!host || host == self || !host->mem_bandwidth_probe)
		return ERR_UNSUPPORTED;
	return host->mem_bandwidth_probe(host, bytes_per_sec);
}

static status_code rkt_probe(void) {
	return access(device_path(), R_OK | W_OK) == 0 ? OK : ERR_UNSUPPORTED;
}

static void free_slots(rkt_priv *p) {
	for (int bank = 0; bank < RKT_QUEUE_BANKS; bank++)
		for (int cls = 0; cls < SLOT_CLASSES; cls++)
			for (int c = 0; c < RKT_MAX_CORES; c++) {
				rkt_bo_destroy(&p->dev, &p->slots[bank][cls][c].in);
				rkt_bo_destroy(&p->dev, &p->slots[bank][cls][c].out);
			}
	for (int c = 0; c < RKT_MAX_CORES; c++)
		rkt_bo_destroy(&p->dev, &p->streams[c].bo);
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		rkt_bo_destroy(&p->dev, &p->quant_pf[c].in);
		rkt_bo_destroy(&p->dev, &p->quant_pf[c].out);
		rkt_bo_destroy(&p->dev, &p->quant_pf[c].out2);
		rkt_bo_destroy(&p->dev, &p->quant_pf[c].reg);
		rkt_bo_destroy(&p->dev, &p->quant_pf[c].reg2);
		xfree(p->quant_pf[c].n_ops);
		xfree(p->quant_pf[c].n_ops2);
	}
}

static const char *weight_pipeline_name(const rkt_weight *w) {
	if (w->quant)
		return w->quant->bits == 4 ? "int4" : "int8";
	if (w->host_copy)
		return "host";
	return rkt_fmt_name(w->fmt);
}

void rkt_log_pipeline_usage(rkt_priv *p) {
	if (p->pipelines_logged)
		return;
	p->pipelines_logged		   = 1;
	static const char *names[] = {"f16", "bf16", "tf32", "int8", "int4", "host"};
	int				   counts[sizeof(names) / sizeof(names[0])] = {0};
	for (size_t i = 0; i < p->n_weights; i++) {
		const char *name = weight_pipeline_name(p->weights[i]);
		for (size_t j = 0; j < sizeof(names) / sizeof(names[0]); j++)
			counts[j] += strcmp(names[j], name) == 0;
	}
	for (size_t j = 0; j < sizeof(names) / sizeof(names[0]); j++)
		if (counts[j])
			DEBUG("rocket: pipeline %s: %d weights", names[j], counts[j]);
}

static void rkt_free(backend *self) {
	rkt_priv *p = self->priv;
	if (!p)
		return;
	rkt_queue_abort(p);
	for (size_t i = 0; i < p->n_weights; i++)
		destroy_weight(p, p->weights[i]);
	if (p->combine_w)
		destroy_weight(p, p->combine_w);
	for (size_t i = 0; i < p->n_copies; i++)
		xfree(p->copies[i]);
	xfree(p->copies);
	if (p->fused_groups)
		log_tag("RKT", "fused %d weights into %d larger job sets", p->fused_weights,
				p->fused_groups);
	rkt_log_pipeline_usage(p);
	free_slots(p);
	rkt_lut_state_reset(p, &p->lut);
	rkt_device_close(&p->dev);
	pthread_mutex_destroy(&p->lock);
	xfree(p->weights);
	rkt_native_free(p);
	xfree(p->x16);
	xfree(p->y16);
	xfree(p->attn_q16);
	xfree(p->attn_scores16);
	xfree(p->attn_probs16);
	xfree(p->attn_out16);
	xfree(p->attn_den);
	xfree(p->res16);
	xfree(p->x_chunk);
	xfree(p->pad_scratch);
	xfree(p->y_tmp);
	xfree(p->quant_pack[0]);
	xfree(p->quant_pack[1]);
	xfree(p->quant_s_act);
	xfree(p->quant_sum);
	xfree(p->ref_act);
	xfree(p->attn_ws);
	xfree(p->ffn_act_tmp);
	xfree(p->gate_tmp);
	xfree(p->rope_partner);
	xfree(p->rope_cos);
	xfree(p->rope_sin);
	xfree(p->rope16);
	for (int i = 0; i < RKT_ROPE_CACHE; i++)
		if (p->rope_cache[i].w)
			destroy_weight(p, p->rope_cache[i].w);
	xfree(p->rope_qk_tmp);
	xfree(p->rms_sums);
	xfree(p->rms_x_hi);
	xfree(p->rms_x_lo);
	xfree(p->rms_stage);
	xfree(p->rms_prod);
	xfree(p->rms_op);
	xfree(p->rms_inv);
	xfree(p->rms_weight);
	for (size_t i = 0; i < p->n_sum_weights; i++)
		destroy_weight(p, p->sum_weights[i]);
	if (p->rms_dyn)
		destroy_weight(p, p->rms_dyn);
	xfree(p->sum_weights);
	xfree(p->sum_ks);
	xfree(p);
	self->priv = NULL;
}

static status_code rkt_init(backend *self, int device_index) {
	(void)device_index;
	rkt_priv *p	   = xcalloc(1, sizeof(*p));
	p->bf16_native = env_int("KAPPAI_ROCKET_BF16", 0, 0, 1);
	rkt_emit_set_bf16_dpu_precision(
		(uint32_t)env_int("KAPPAI_ROCKET_BF16_DPU", PREC_BFLOAT16, 2, 5));
	pthread_mutex_init(&p->lock, NULL);
	self->priv = p;

	int n_cores = env_int("KAPPAI_ROCKET_NCORES", RKT_MAX_CORES, 1, RKT_MAX_CORES);
	int err		= rkt_device_open(&p->dev, device_path(), n_cores, RKT_TIMEOUT_NS);
	if (err) {
		WARN("rocket: cannot open %s: %s", device_path(), strerror(-err));
		rkt_free(self);
		return ERR_UNSUPPORTED;
	}
	log_tag("RKT", "%s: %d core(s)", device_path(), p->dev.n_cores);
	return OK;
}

static status_code rkt_ctor(backend *out) {
	memset(out, 0, sizeof(*out));
	out->name	  = "rocket";
	out->desc	  = "Rockchip RK3588 NPU (rocket)";
	out->priority = RKT_PRIORITY;
	out->caps = BCAP_HOST_VISIBLE_BUFFERS | BCAP_UNIFIED_MEMORY | BCAP_MULTI_MATMUL |
				BCAP_MATMUL_RESIDUAL | BCAP_RMSNORM_ADD | BCAP_RMSNORM_MATMUL | BCAP_ROPE_QK_FUSED |
				BCAP_QK_NORM_ROPE | BCAP_MATMUL_GATE | BCAP_MEM_BANDWIDTH;
	out->probe							 = rkt_probe;
	out->init							 = rkt_init;
	out->free							 = rkt_free;
	out->mem_available					 = rkt_mem_available;
	out->mem_total						 = rkt_mem_total;
	out->mem_bandwidth_probe			 = rkt_mem_bandwidth_probe;
	out->matmul_type_native				 = rkt_matmul_type_native;
	out->repack_plan					 = rkt_repack_plan;
	out->repack_weight					 = repack_weight;
	out->buffer_alloc_weight			 = rkt_buffer_alloc_weight;
	out->buffer_alloc_scratch			 = rkt_buffer_alloc_scratch;
	out->buffer_free					 = rkt_buffer_free;
	out->buffer_read_f32				 = rkt_buffer_read_f32;
	out->buffer_write_f32				 = rkt_buffer_write_f32;
	out->embd_lookup					 = rkt_embd_lookup;
	out->argmax							 = rkt_argmax;
	out->synchronize					 = rkt_synchronize;
	out->matmul							 = rkt_matmul;
	out->matmul_batch					 = rkt_matmul_batch;
	out->matmul_multi					 = rkt_matmul_multi;
	out->matmul_multi_batch				 = rkt_matmul_multi_batch;
	out->matmul_residual				 = rkt_matmul_residual;
	out->ffn_activate					 = rkt_ffn_activate;
	out->scale_inplace					 = rkt_scale_inplace;
	out->add_inplace					 = rkt_add_inplace;
	out->matmul_gate_act_batch			 = rkt_matmul_gate_act_batch;
	out->softcap						 = rkt_softcap;
	out->add_batch						 = rkt_add_batch;
	out->ple_combine					 = rkt_ple_combine;
	out->rope							 = rkt_rope;
	out->rope_batch						 = rkt_rope_batch;
	out->rope_ext						 = rkt_rope_ext;
	out->rope_ext_batch					 = rkt_rope_ext_batch;
	out->rope_qk						 = rkt_rope_qk;
	out->rope_qk_batch					 = rkt_rope_qk_batch;
	out->qk_norm_rope					 = rkt_qk_norm_rope;
	out->partial_rope_qk				 = rkt_partial_rope_qk;
	out->rmsnorm						 = rkt_rmsnorm;
	out->rmsnorm_batch					 = rkt_rmsnorm_batch;
	out->rmsnorm_matmul_batch			 = rkt_rmsnorm_matmul_batch;
	out->matmul_gate_batch				 = rkt_matmul_gate_batch;
	out->split_qgate					 = rkt_split_qgate;
	out->attn_output_gate				 = rkt_attn_output_gate;
	out->rmsnorm_per_head				 = rkt_rmsnorm_per_head;
	out->rmsnorm_per_head_batch			 = rkt_rmsnorm_per_head_batch;
	out->rmsnorm_noweight				 = rkt_rmsnorm_noweight;
	out->rmsnorm_noweight_batch			 = rkt_rmsnorm_noweight_batch;
	out->rmsnorm_noweight_per_head		 = rkt_rmsnorm_noweight_per_head;
	out->rmsnorm_noweight_per_head_batch = rkt_rmsnorm_noweight_per_head_batch;
	out->rmsnorm_add					 = rkt_rmsnorm_add;
	out->rmsnorm_add_batch				 = rkt_rmsnorm_add_batch;
	out->ffn_activate_ex				 = rkt_ffn_activate_ex;
	out->ffn_activate_batch				 = rkt_ffn_activate_batch;
	out->ffn_activate_fused_batch		 = rkt_ffn_activate_fused_batch;
	out->matmul_ffn_down				 = rkt_matmul_ffn_down;
	out->matmul_ffn_down_batch			 = rkt_matmul_ffn_down_batch;
	out->attention						 = rkt_attention;
	out->attention_batch				 = rkt_attention_batch_fn;
	out->attention_batch_multi			 = rkt_attention_batch_multi;
	out->attention_swa					 = rkt_attention_swa;
	out->attention_swa_batch			 = rkt_attention_swa_batch;
	out->kv_alloc						 = rkt_kv_alloc;
	out->kv_free						 = rkt_kv_free;
	out->kv_put							 = rkt_kv_put;
	out->kv_put_batch					 = rkt_kv_put_batch;
	out->kv_export						 = rkt_kv_export;
	out->kv_import						 = rkt_kv_import;
	return OK;
}

BACKEND_REGISTER("rocket", rkt_ctor)
