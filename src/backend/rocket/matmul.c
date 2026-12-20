#include "dcomp.h"
#include "loader/repack.h"
#include "rocket.h"

static rkt_priv *rkt_pending_owner;

typedef struct {
	const rkt_weight  *w;
	rkt_quant		  *q;
	const tensor_desc *desc;
	backend			  *host;
	int				   only_core;
	int				   kt_lo;
	int				   kt_hi;
} quant_job;

typedef enum {
	QUANT_ACT_NONE = 0,
	QUANT_ACT_Q8_0 = 1,
	QUANT_ACT_Q8_1 = 2,
	QUANT_ACT_Q8_K = 3,
} quant_act_class;

typedef struct {
	int group;
	int bits;
	int act_class;
	int has_bias;
} quant_spec;

typedef struct {
	const rkt_bo   *in;
	const rkt_bo   *out;
	const rkt_bo   *reg;
	const uint32_t *n_ops;
} quant_io;

typedef struct {
	const float	   *f32;
	const uint16_t *f16;
} quant_src;

typedef struct {
	const rkt_weight *w;
	const quant_src	 *x;
	float			 *s_act;
	float			 *sums;
	const float		 *gamma;
	const float		 *row_scale;
	uint8_t			 *packed;
	int				  tokens;
	int				  bits;
} quant_pack_job;

typedef struct {
	const rkt_quant *q;
	const uint8_t	*tile;
	const float		*s_act;
	const float		*sum_a;
	float			*y;
	size_t			 tile_stride;
	int				 n;
	int				 m;
	int				 tokens;
	int				 r0;
	int				 col_blocks;
	int				 kt_lo;
	int				 kt_count;
	int				 accumulate;
	int				 chain;
	const float		*residual;
} quant_reduce_job;

typedef struct {
	rkt_priv	*p;
	rkt_weight **ws;
	quant_io (*io)[RKT_MAX_CORES];
	uint8_t	   *packed[2];
	size_t		input_bytes;
	int			count;
	int			core;
	int			submitted;
	status_code status;
} quant_core_submit;

typedef struct {
	float	*s_act;
	float	*sum;
	uint8_t *packed[2];
} quant_act_buf;

typedef struct {
	const rkt_weight *w;
	const float		 *x;
	float			 *y;
	int				  row0;
	int				  n;
	int				  m;
} quant_cpu_job;

#define RKT_NPU_MAX_CONSECUTIVE_FAILURES 3

typedef struct {
	const rkt_priv	  *p;
	const rkt_pending *pd;
	int				   bank;
	int				   status;
} collect_drain;

typedef struct {
	rkt_priv *p;
	int		  bank;
	int		  core;
	int		  err;
} core_submit;

static int quant_ncols(const rkt_quant_core *wc, int nt) {
	int rest = wc->n - nt * RKT_QUANT_NTILE;
	return rest < RKT_QUANT_NTILE ? rest : RKT_QUANT_NTILE;
}

static int quant_ntiles(const rkt_quant_core *wc) {
	return (wc->n + RKT_QUANT_NTILE - 1) / RKT_QUANT_NTILE;
}

static int quant_tile_len(const rkt_weight *w, int group, int kt) {
	int rest = w->k_pad - kt * group;
	return rest < group ? rest : group;
}

static int quant_emit_regs(const rkt_quant *q, const rkt_weight *w, rkt_quant_core *wc,
						   uint8_t *map, uint32_t *n_ops, int m, int tokens, uint32_t in_dma,
						   uint32_t out_dma, int kt_lo, int kt_hi) {
	for (int t = 0; t < wc->n_tasks; t++) {
		int kt = t % q->n_ktiles, nt = t / q->n_ktiles;
		if (kt < kt_lo || kt >= kt_hi || kt < wc->kt_lo || kt >= wc->kt_hi) {
			n_ops[t] = 0;
			continue;
		}
		n_ops[t] = (uint32_t)rkt_emit_quant(
			(uint64_t *)(map + (size_t)t * RKT_REGCMD_BYTES), q->bits, m,
			quant_tile_len(w, q->group, kt), quant_ncols(wc, nt),
			(uint32_t)(in_dma + (size_t)kt * q->group * tokens),
			(uint32_t)(wc->wt.dma_addr + wc->w_off[t]),
			(uint32_t)(out_dma + wc->out_off[t] * tokens),
			wc->w_comp[t] ? wc->w_amounts + (size_t)t * RKT_DCOMP_LANES : NULL);
		if (n_ops[t] > RKT_REGCMD_MAX_OPS)
			return 0;
	}
	return 1;
}

void rkt_quant_free(rkt_priv *p, rkt_quant *q) {
	if (!q)
		return;
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		rkt_bo_destroy(&p->dev, &q->core[c].in);
		rkt_bo_destroy(&p->dev, &q->core[c].out);
		rkt_bo_destroy(&p->dev, &q->core[c].out2);
		rkt_bo_destroy(&p->dev, &q->core[c].wt);
		rkt_bo_destroy(&p->dev, &q->core[c].reg);
		rkt_bo_destroy(&p->dev, &q->core[c].reg2);
		rkt_bo_destroy(&p->dev, &q->core[c].pf_reg);
		xfree(q->core[c].w_off);
		xfree(q->core[c].out_off);
		xfree(q->core[c].n_ops);
		xfree(q->core[c].w_amounts);
		xfree(q->core[c].w_comp);
		xfree(q->core[c].pf_n_ops);
	}
	xfree(q->s_w);
	xfree(q->s_bias);
	xfree(q->corr);
	xfree(q);
}

static void quant_put_nibble(uint8_t *row16, int j, int v) {
	uint8_t nib = (uint8_t)(v & 15);
	if (j & 1)
		row16[j / 2] |= nib;
	else
		row16[j / 2] = (uint8_t)(nib << 4);
}

static int quant_alloc_cores(rkt_priv *p, rkt_weight *w, rkt_quant *q) {
	int blocks = q->n64 / 64;
	int used   = blocks < p->dev.n_cores ? blocks : p->dev.n_cores;
	int split  = blocks < p->dev.n_cores && q->n_ktiles >= 2;
	if (split) {
		used		   = q->n_ktiles < p->dev.n_cores ? q->n_ktiles : p->dev.n_cores;
		q->cross_split = used > 1;
	}
	int base	= split ? 0 : blocks / used;
	int rem		= split ? 0 : blocks % used;
	int n0		= 0;
	int kt_base = q->n_ktiles / used, kt_rem = q->n_ktiles % used, kt_at = 0;
	for (int c = 0; c < used; c++) {
		rkt_quant_core *wc = &q->core[c];
		wc->n0			   = split ? 0 : n0;
		wc->n			   = split ? q->n64 : (base + (c < rem ? 1 : 0)) * 64;
		if (!split)
			n0 += wc->n;
		wc->kt_lo = split ? kt_at : 0;
		kt_at += split ? kt_base + (c < kt_rem ? 1 : 0) : q->n_ktiles;
		wc->kt_hi	  = split ? kt_at : q->n_ktiles;
		int n_ntiles  = quant_ntiles(wc);
		wc->n_tasks	  = n_ntiles * q->n_ktiles;
		wc->w_off	  = xcalloc((size_t)wc->n_tasks, sizeof(size_t));
		wc->out_off	  = xcalloc((size_t)wc->n_tasks, sizeof(size_t));
		wc->n_ops	  = xcalloc((size_t)wc->n_tasks, sizeof(uint32_t));
		wc->w_amounts = xcalloc((size_t)wc->n_tasks, RKT_DCOMP_LANES * sizeof(uint32_t));
		wc->w_comp	  = xcalloc((size_t)wc->n_tasks, sizeof(uint8_t));
		size_t w_acc = 0, o_acc = 0;
		for (int nt = 0; nt < n_ntiles; nt++) {
			int ncols = quant_ncols(wc, nt);
			for (int kt = 0; kt < q->n_ktiles; kt++) {
				int t		   = nt * q->n_ktiles + kt;
				wc->w_off[t]   = w_acc;
				wc->out_off[t] = o_acc;
				w_acc += (size_t)quant_tile_len(w, q->group, kt) * ncols * q->bits / 8;
				o_acc += (size_t)4 * ncols;
			}
		}
		if (rkt_bo_create(&p->dev, c, (size_t)w->k_pad, &wc->in) ||
			rkt_bo_create(&p->dev, c, o_acc, &wc->out) ||
			rkt_bo_create(&p->dev, c, o_acc, &wc->out2) ||
			rkt_bo_create(&p->dev, c, w_acc, &wc->wt) ||
			rkt_bo_create(&p->dev, c, (size_t)wc->n_tasks * RKT_REGCMD_BYTES, &wc->reg) ||
			rkt_bo_create(&p->dev, c, (size_t)wc->n_tasks * RKT_REGCMD_BYTES, &wc->reg2))
			return 0;
		memset(wc->wt.map, 0, wc->wt.size);
	}
	return 1;
}

int rkt_quant_type_bits(uint32_t type) {
	type = repack_base_type(type);
	switch (type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q3_K:
	case GGML_TYPE_Q2_K:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_IQ4_XS:
	case GGML_TYPE_IQ3_S:
	case GGML_TYPE_IQ3_XXS:
	case GGML_TYPE_IQ2_S:
	case GGML_TYPE_IQ2_XXS:
		return 4;
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q5_1:
	case GGML_TYPE_Q5_K:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_Q8_K:
		return 8;
	default:
		return 0;
	}
}

static void quant_put_weight(const rkt_quant *q, uint8_t *base, int col, int kl, int kb, int j,
							 int v) {
	int		 atom_cols = 256 / q->bits;
	uint8_t *row =
		base + (((size_t)(col / atom_cols) * (kl / 32) + kb / 32) * atom_cols + col % atom_cols) *
				   (4 * q->bits);
	if (q->bits == 4)
		quant_put_nibble(row, j, v);
	else
		row[j] = (uint8_t)(int8_t)v;
}

static void quant_pack_nibbles(uint8_t *dst, int8x16_t codes) {
	uint8x16_t u	= vreinterpretq_u8_s8(codes);
	uint8x8_t  even = vget_low_u8(vuzp1q_u8(u, u));
	uint8x8_t  odd	= vget_low_u8(vuzp2q_u8(u, u));
	vst1_u8(dst, vorr_u8(vshl_n_u8(even, 4), vand_u8(odd, vdup_n_u8(15))));
}

static int quant_token_rows(const rkt_quant *q, int tokens) {
	return (q->bits == 4 ? 2 : 1) * tokens;
}

static float quant_refine_scale_i4(const float *x, int n, float scale) {
	const float32x4_t lo = vdupq_n_f32(-8.0f), hi = vdupq_n_f32(7.0f);
	const float32x4_t vinv = vdupq_n_f32(1.0f / scale);
	float32x4_t		  num = vdupq_n_f32(0.0f), den = vdupq_n_f32(0.0f);
	int				  i = 0;
	for (; i + 4 <= n; i += 4) {
		float32x4_t v = vld1q_f32(x + i);
		float32x4_t q = vminq_f32(hi, vmaxq_f32(lo, vrndnq_f32(vmulq_f32(v, vinv))));
		num			  = vfmaq_f32(num, v, q);
		den			  = vfmaq_f32(den, q, q);
	}
	float sum_xq = vaddvq_f32(num), sum_qq = vaddvq_f32(den);
	for (; i < n; i++) {
		float q = fminf(7.0f, fmaxf(-8.0f, rintf(x[i] / scale)));
		sum_xq += x[i] * q;
		sum_qq += q * q;
	}
	return sum_qq > 0.0f && sum_xq > 0.0f ? sum_xq / sum_qq : scale;
}

static float quant_best_scale_i4(const float *x, int n, float amax) {
	float floor_scale = amax / 7.0f;
	float scale		  = quant_refine_scale_i4(x, n, floor_scale);
	scale			  = quant_refine_scale_i4(x, n, scale);
	return scale < floor_scale ? floor_scale : scale;
}

static int source_block32_type(uint32_t type) {
	switch (type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q5_1:
		return 1;
	default:
		return 0;
	}
}

static int source_min_type(uint32_t type) {
	return type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
}

static int source_min_codes(const uint8_t *blk, uint32_t type, float *d_out, float *m_out,
							int *codes) {
	uint16_t d16, m16;
	memcpy(&d16, blk, sizeof(d16));
	memcpy(&m16, blk + 2, sizeof(m16));
	float d = f16_bits_to_f32(d16), m = f16_bits_to_f32(m16);
	if (!(isfinite(d) && isfinite(m)))
		return 0;
	if (type == GGML_TYPE_Q4_1) {
		const uint8_t *qs = blk + 4;
		for (int j = 0; j < 16; j++) {
			codes[j]	  = qs[j] & 15;
			codes[j + 16] = qs[j] >> 4;
		}
	} else {
		uint32_t qh;
		memcpy(&qh, blk + 4, sizeof(qh));
		const uint8_t *qs = blk + 8;
		for (int j = 0; j < 16; j++) {
			codes[j]	  = (qs[j] & 15) | ((int)((qh >> j) & 1) << 4);
			codes[j + 16] = (qs[j] >> 4) | ((int)((qh >> (j + 16)) & 1) << 4);
		}
	}
	*d_out = d;
	*m_out = m;
	return 1;
}

static quant_act_class ref_activation_class(uint32_t type) {
	switch (type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_IQ4_NL:
		return QUANT_ACT_Q8_0;
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q5_1:
		return QUANT_ACT_Q8_1;
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q5_K:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_IQ4_XS:
	case GGML_TYPE_IQ3_S:
	case GGML_TYPE_IQ3_XXS:
	case GGML_TYPE_IQ2_XXS:
	case GGML_TYPE_IQ2_S:
		return QUANT_ACT_Q8_K;
	default:
		return QUANT_ACT_NONE;
	}
}

static int quant_exact_block32(uint32_t type, int k) {
	type = repack_base_type(type);
	if (!source_block32_type(type))
		return 0;
	if (k <= RKT_QUANT_HILO_MAX_K)
		return 1;
	return type != GGML_TYPE_IQ4_NL && k <= 2048;
}

static quant_spec quant_spec_for(uint32_t type, int k) {
	type	  = repack_base_type(type);
	int exact = quant_exact_block32(type, k);
	return (quant_spec){
		.group	   = exact ? 32 : RKT_QUANT_GROUP,
		.bits	   = exact ? 8 : rkt_quant_type_bits(type),
		.act_class = ref_activation_class(type),
		.has_bias  = source_min_type(type),
	};
}

static int source_block32_scale(const uint8_t *row, uint32_t type, size_t block_bytes, int kt,
								float *scale) {
	switch (type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_IQ4_NL: {
		uint16_t d;
		memcpy(&d, row + (size_t)kt * block_bytes, sizeof(d));
		*scale = f16_bits_to_f32(d);
		return isfinite(*scale) && *scale > 0.0f;
	}
	default:
		return 0;
	}
}

static status_code quant_build_rows(void *arg, int lo, int hi) {
	quant_job		  *job		 = arg;
	const rkt_weight  *w		 = job->w;
	rkt_quant		  *q		 = job->q;
	const tensor_desc *desc		 = job->desc;
	backend			  *host		 = job->host;
	int				   bits		 = q->bits;
	int				   atom_cols = 256 / bits;
	int				   repacked	 = repack_supported(desc->type);
	float			  *tmp		 = xmalloc((size_t)w->k * sizeof(float));
	status_code		   s		 = OK;
	for (int r = lo; r < hi && s == OK; r++) {
		const uint8_t *src = (const uint8_t *)desc->host_data + (size_t)r * w->src_row_bytes;
		if (repack_supported(desc->type)) {
			s = rkt_source_row_f32(host, desc->type, desc->host_data, r, w->k, tmp);
		} else if (desc->type == GGML_TYPE_F32) {
			memcpy(tmp, src, (size_t)w->k * sizeof(float));
		} else if (desc->type == GGML_TYPE_F16) {
			for (int i = 0; i < w->k; i++) {
				uint16_t bits;
				memcpy(&bits, src + (size_t)i * 2, sizeof(bits));
				tmp[i] = f16_bits_to_f32(bits);
			}
		} else if (host && host->dequant_row) {
			s = host->dequant_row(host, desc->type, src, w->k, tmp);
		} else {
			s = ERR_UNSUPPORTED;
		}
		if (s != OK)
			break;

		int c, lr;
		if (job->only_core >= 0) {
			c  = job->only_core;
			lr = r;
		} else {
			c = 0;
			while (c + 1 < RKT_MAX_CORES && q->core[c + 1].n > 0 && r >= q->core[c + 1].n0)
				c++;
			lr = r - q->core[c].n0;
		}
		rkt_quant_core *wc	  = &q->core[c];
		int				nt	  = lr / RKT_QUANT_NTILE;
		int				col	  = lr % RKT_QUANT_NTILE;
		int				kt_lo = job->only_core >= 0 ? job->kt_lo : 0;
		int				kt_hi = job->only_core >= 0 ? job->kt_hi : q->n_ktiles;
		for (int kt = kt_lo; kt < kt_hi; kt++) {
			int k0 = kt * q->group, kl = quant_tile_len(w, q->group, kt);
			int valid = kl < w->k - k0 ? kl : w->k - k0;
			if (valid < 0)
				valid = 0;
			float		amax = 0.0f;
			int			i	 = 0;
			float32x4_t vm	 = vdupq_n_f32(0.0f);
			for (; i + 4 <= valid; i += 4)
				vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(tmp + k0 + i)));
			amax = vmaxvq_f32(vm);
			for (; i < valid; i++)
				if (fabsf(tmp[k0 + i]) > amax)
					amax = fabsf(tmp[k0 + i]);
			int		qmax  = (1 << (bits - 1)) - 1;
			int		qmin  = bits == 4 ? -qmax - 1 : -qmax - 1;
			float	scale = bits == 4 && amax > 0.0f ? quant_best_scale_i4(tmp + k0, valid, amax)
													 : amax / (float)qmax;
			float	src_scale;
			size_t	block_bytes = w->src_row_bytes / (size_t)(w->k / 32);
			uint8_t blockbuf[64];
			const uint8_t *exact_src  = NULL;
			uint32_t	   exact_type = desc->type;
			if (repacked && q->group == 32 && bits == 8 && valid == 32 &&
				repack_block32(desc->host_data, desc->type, r, kt, w->k, blockbuf)) {
				exact_src  = blockbuf;
				exact_type = repack_base_type(desc->type);
			}
			const uint8_t *scale_src  = exact_src ? exact_src : src;
			uint32_t	   scale_type = exact_src ? exact_type : desc->type;
			if (q->group == 32 && bits == 8 && valid == 32 &&
				source_block32_scale(scale_src, scale_type, block_bytes, exact_src ? 0 : kt,
									 &src_scale))
				scale = src_scale;
			float	 inv	= scale > 0.0f ? 1.0f / scale : 0.0f;
			uint8_t *base	= (uint8_t *)wc->wt.map + wc->w_off[nt * q->n_ktiles + kt];
			int		 blocks = kl / 32;
			int		 sum	= 0;
			if (q->s_bias && q->group == 32 && valid == 32) {
				float		   d, m;
				int			   codes[32];
				const uint8_t *min_src	= exact_src ? exact_src : src + (size_t)kt * block_bytes;
				uint32_t	   min_type = exact_src ? exact_type : desc->type;
				if (source_min_codes(min_src, min_type, &d, &m, codes)) {
					for (int j = 0; j < 32; j++)
						quant_put_weight(q, base, col, kl, 0, j, codes[j]);
					q->s_w[(size_t)kt * q->n64 + r]	   = d;
					q->s_bias[(size_t)kt * q->n64 + r] = m;
					continue;
				}
			}
			const float32x4_t sv	= vdupq_n_f32(inv);
			const int32x4_t	  sqmax = vdupq_n_s32(qmax), sqmin = vdupq_n_s32(qmin);
			for (int b = 0; b < blocks; b++) {
				int		 kb	 = b * 32;
				uint8_t *row = base + (((size_t)(col / atom_cols) * blocks + b) * atom_cols +
									   col % atom_cols) *
										  (4 * bits);
				if (valid - kb >= 32) {
					const float *xp = tmp + k0 + kb;
					int32x4_t	 a0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp), sv));
					int32x4_t	 a1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 4), sv));
					int32x4_t	 a2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 8), sv));
					int32x4_t	 a3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 12), sv));
					int32x4_t	 a4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 16), sv));
					int32x4_t	 a5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 20), sv));
					int32x4_t	 a6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 24), sv));
					int32x4_t	 a7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 28), sv));
					a0				= vminq_s32(sqmax, vmaxq_s32(sqmin, a0));
					a1				= vminq_s32(sqmax, vmaxq_s32(sqmin, a1));
					a2				= vminq_s32(sqmax, vmaxq_s32(sqmin, a2));
					a3				= vminq_s32(sqmax, vmaxq_s32(sqmin, a3));
					a4				= vminq_s32(sqmax, vmaxq_s32(sqmin, a4));
					a5				= vminq_s32(sqmax, vmaxq_s32(sqmin, a5));
					a6				= vminq_s32(sqmax, vmaxq_s32(sqmin, a6));
					a7				= vminq_s32(sqmax, vmaxq_s32(sqmin, a7));
					sum += vaddvq_s32(vaddq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)),
												vaddq_s32(vaddq_s32(a4, a5), vaddq_s32(a6, a7))));
					int8x16_t c0 =
						vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1))),
									vqmovn_s16(vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3))));
					int8x16_t c1 =
						vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a4), vqmovn_s32(a5))),
									vqmovn_s16(vcombine_s16(vqmovn_s32(a6), vqmovn_s32(a7))));
					if (bits == 4) {
						quant_pack_nibbles(row, c0);
						quant_pack_nibbles(row + 8, c1);
					} else {
						vst1q_s8((int8_t *)row, c0);
						vst1q_s8((int8_t *)row + 16, c1);
					}
					continue;
				}
				for (int j = 0; j < 32; j++) {
					int	  kk = k0 + kb + j;
					float v	 = kk < w->k ? tmp[kk] : 0.0f;
					long  qv = lrintf(v * inv);
					qv		 = qv > qmax ? qmax : qv < qmin ? qmin : qv;
					sum += (int)qv;
					quant_put_weight(q, base, col, kl, kb, j, (int)qv);
				}
			}
			q->s_w[(size_t)kt * q->n64 + r] = scale;
			if (q->corr)
				q->corr[(size_t)kt * q->n64 + r] = (int16_t)(8 * sum);
		}
	}
	xfree(tmp);
	return s;
}

static int quant_compress_core(rkt_priv *p, const rkt_weight *w, rkt_quant *q, rkt_quant_core *wc,
							   int core, int bits) {
	if (w->k < 64 || wc->n_tasks <= 0 || !wc->wt.map)
		return 1;
	if (!rkt_dcomp_promising(wc->wt.map, wc->wt.size))
		return 1;
	size_t	 raw_total	 = wc->wt.size;
	size_t	 cap		 = raw_total + (size_t)wc->n_tasks * 64 + 4096;
	uint8_t *packed		 = xmalloc(cap);
	size_t	*raw_off	 = xmalloc((size_t)wc->n_tasks * sizeof(size_t));
	uint8_t *scratch	 = NULL;
	size_t	 scratch_cap = 0;
	size_t	 used		 = 0;
	int		 any		 = 0;
	memcpy(raw_off, wc->w_off, (size_t)wc->n_tasks * sizeof(size_t));
	for (int t = 0; t < wc->n_tasks; t++) {
		int	   kt		= t % q->n_ktiles;
		int	   nt		= t / q->n_ktiles;
		int	   kl		= quant_tile_len(w, q->group, kt);
		int	   ncols	= quant_ncols(wc, nt);
		size_t raw_size = (t + 1 < wc->n_tasks ? wc->w_off[t + 1] : raw_total) - wc->w_off[t];
		size_t need		= rkt_dcomp_bound(kl, ncols);
		if (need > scratch_cap) {
			scratch_cap = need;
			scratch		= xrealloc(scratch, scratch_cap);
		}
		uint8_t *src	  = wc->wt.map + wc->w_off[t];
		size_t	 enc_size = 0;
		uint32_t amounts[RKT_DCOMP_LANES];
		if (rkt_dcomp_encode(src, kl, bits == 4 ? ncols / 2 : ncols, scratch, scratch_cap, amounts,
							 &enc_size) &&
			enc_size < raw_size) {
			used = (used + 63) & ~(size_t)63;
			memcpy(packed + used, scratch, enc_size);
			wc->w_off[t]  = used;
			wc->w_comp[t] = 1;
			memcpy(wc->w_amounts + (size_t)t * RKT_DCOMP_LANES, amounts, sizeof(amounts));
			used += enc_size;
			any = 1;
		} else {
			used = (used + 63) & ~(size_t)63;
			memcpy(packed + used, src, raw_size);
			wc->w_off[t]  = used;
			wc->w_comp[t] = 0;
			memset(wc->w_amounts + (size_t)t * RKT_DCOMP_LANES, 0,
				   RKT_DCOMP_LANES * sizeof(uint32_t));
			used += raw_size;
		}
	}
	if (!any || used >= raw_total || used * 5 >= raw_total * 2) {
		memcpy(wc->w_off, raw_off, (size_t)wc->n_tasks * sizeof(size_t));
		memset(wc->w_comp, 0, (size_t)wc->n_tasks);
		xfree(raw_off);
		xfree(scratch);
		xfree(packed);
		return 1;
	}
	rkt_bo bo = {0};
	if (rkt_bo_create(&p->dev, core, used, &bo) != 0) {
		memcpy(wc->w_off, raw_off, (size_t)wc->n_tasks * sizeof(size_t));
		memset(wc->w_comp, 0, (size_t)wc->n_tasks);
		xfree(raw_off);
		xfree(scratch);
		xfree(packed);
		return 1;
	}
	memcpy(bo.map, packed, used);
	rkt_bo_flush(&p->dev, &bo);
	rkt_bo_destroy(&p->dev, &wc->wt);
	wc->wt = bo;
	xfree(raw_off);
	xfree(scratch);
	xfree(packed);
	return 1;
}

static status_code quant_build(rkt_priv *p, rkt_weight *w, const tensor_desc *desc,
							   const quant_spec *spec) {
	if (w->n < 1 || w->k < 1 || p->dev.n_cores < 1)
		return ERR_UNSUPPORTED;
	if (w->k_pad % 32 != 0)
		return ERR_UNSUPPORTED;
	rkt_quant *q = xcalloc(1, sizeof(*q));
	q->src_type	 = repack_base_type(w->src_type);
	q->bits		 = spec->bits;
	q->group	 = spec->group;
	q->n_ktiles	 = (w->k_pad + q->group - 1) / q->group;
	q->n64		 = (w->n + 63) / 64 * 64;
	q->s_w		 = xcalloc((size_t)q->n_ktiles * q->n64, sizeof(float));
	q->s_bias	 = spec->has_bias ? xcalloc((size_t)q->n_ktiles * q->n64, sizeof(float)) : NULL;
	q->corr		 = spec->bits == 4 ? xcalloc((size_t)q->n_ktiles * q->n64, sizeof(int16_t)) : NULL;
	if (!quant_alloc_cores(p, w, q)) {
		rkt_quant_free(p, q);
		return ERR_OUT_OF_MEMORY;
	}

	quant_job	job = {.w = w, .q = q, .desc = desc, .host = backend_host(), .only_core = -1};
	status_code s	= OK;
	if (q->cross_split) {
		for (int c = 0; c < RKT_MAX_CORES && s == OK; c++) {
			if (q->core[c].n == 0)
				continue;
			job.only_core = c;
			job.kt_lo	  = q->core[c].kt_lo;
			job.kt_hi	  = q->core[c].kt_hi;
			s			  = rkt_parallel_rows(w->n, quant_build_rows, &job);
		}
	} else {
		s = rkt_parallel_rows(w->n, quant_build_rows, &job);
	}

	for (int c = 0; c < RKT_MAX_CORES && s == OK; c++) {
		rkt_quant_core *wc = &q->core[c];
		if (wc->n == 0)
			continue;
		if (!quant_compress_core(p, w, q, wc, c, q->bits))
			s = ERR_OUT_OF_MEMORY;
		if (s != OK)
			break;
		if (!quant_emit_regs(q, w, wc, wc->reg.map, wc->n_ops, quant_token_rows(q, 1), 1,
							 wc->in.dma_addr, wc->out.dma_addr, wc->kt_lo, wc->kt_hi))
			s = ERR_INTERNAL;
		if (s == OK &&
			!quant_emit_regs(q, w, wc, wc->reg2.map, wc->n_ops, quant_token_rows(q, 1), 1,
							 wc->in.dma_addr, wc->out2.dma_addr, wc->kt_lo, wc->kt_hi))
			s = ERR_INTERNAL;
		if (s == OK && (rkt_bo_flush(&p->dev, &wc->wt) || rkt_bo_flush(&p->dev, &wc->reg) ||
						rkt_bo_flush(&p->dev, &wc->reg2)))
			s = ERR_IO;
	}
	if (s != OK) {
		rkt_quant_free(p, q);
		return s;
	}
	w->quant = q;
	return OK;
}

status_code rkt_quant_build_best(rkt_priv *p, rkt_weight *w, const tensor_desc *desc) {
	uint32_t base_type = repack_base_type(desc->type);
	if (w->k <= RKT_QUANT_HILO_MAX_K && !source_block32_type(base_type))
		return ERR_UNSUPPORTED;
	quant_spec spec = quant_spec_for(desc->type, w->k);
	if (spec.bits == 0)
		return ERR_UNSUPPORTED;
	return quant_build(p, w, desc, &spec);
}

static int quant_pf_valid(const rkt_quant_core *wc, int tokens, const rkt_quant_scratch *sc) {
	return wc->pf_tokens == tokens && wc->pf_in_dma == (uint32_t)sc->in.dma_addr &&
		   wc->pf_out_dma == (uint32_t)sc->out.dma_addr;
}

static int quant_prefill_prepare(rkt_priv *p, const rkt_weight *w, int tokens, quant_io *io) {
	int m = quant_token_rows(w->quant, tokens);
	for (int c = 0; c < p->dev.n_cores; c++) {
		rkt_quant_core	  *wc = &w->quant->core[c];
		rkt_quant_scratch *sc = &p->quant_pf[c];
		if (wc->n == 0)
			continue;
		if (!rkt_ensure_bo(p, c, (size_t)w->k_pad * tokens, &sc->in) ||
			!rkt_ensure_bo(p, c, wc->out.size * tokens, &sc->out) ||
			!rkt_ensure_capacity((void **)&sc->n_ops, &sc->n_ops_cap, (size_t)wc->n_tasks,
								 sizeof(uint32_t)))
			return 0;
		rkt_bo	 *reg	= &sc->reg;
		uint32_t *n_ops = sc->n_ops;
		if (rkt_ensure_capacity((void **)&wc->pf_n_ops, &wc->pf_cap, (size_t)wc->n_tasks,
								sizeof(uint32_t)) &&
			rkt_ensure_bo(p, c, (size_t)wc->n_tasks * RKT_REGCMD_BYTES, &wc->pf_reg)) {
			reg	  = &wc->pf_reg;
			n_ops = wc->pf_n_ops;
		} else if (!rkt_ensure_bo(p, c, (size_t)wc->n_tasks * RKT_REGCMD_BYTES, &sc->reg))
			return 0;
		if (reg != &wc->pf_reg || !quant_pf_valid(wc, tokens, sc)) {
			if (!quant_emit_regs(w->quant, w, wc, reg->map, n_ops, m, tokens,
								 (uint32_t)sc->in.dma_addr, (uint32_t)sc->out.dma_addr, wc->kt_lo,
								 wc->kt_hi))
				return 0;
			if (rkt_bo_flush(&p->dev, reg))
				return 0;
			wc->pf_tokens = 0;
			if (reg == &wc->pf_reg) {
				wc->pf_tokens  = tokens;
				wc->pf_in_dma  = (uint32_t)sc->in.dma_addr;
				wc->pf_out_dma = (uint32_t)sc->out.dma_addr;
			}
		}
		io[c] = (quant_io){&sc->in, &sc->out, reg, n_ops};
	}
	return 1;
}

static int quant_prefill_prepare_waves(rkt_priv *p, const rkt_weight *w, int tokens,
									   quant_io io0[RKT_MAX_CORES], quant_io io1[RKT_MAX_CORES],
									   int *mid_out) {
	int m		 = quant_token_rows(w->quant, tokens);
	int n_ktiles = w->quant->n_ktiles;
	int mid		 = n_ktiles / 2;
	if (mid < 1 || mid >= n_ktiles)
		return 0;
	for (int c = 0; c < p->dev.n_cores; c++) {
		rkt_quant_core	  *wc = &w->quant->core[c];
		rkt_quant_scratch *sc = &p->quant_pf[c];
		if (wc->n == 0)
			continue;
		size_t out_bytes = wc->out.size * (size_t)tokens;
		size_t reg_bytes = (size_t)wc->n_tasks * RKT_REGCMD_BYTES;
		if (!rkt_ensure_bo(p, c, (size_t)w->k_pad * tokens, &sc->in) ||
			!rkt_ensure_bo(p, c, out_bytes, &sc->out) ||
			!rkt_ensure_bo(p, c, out_bytes, &sc->out2) ||
			!rkt_ensure_capacity((void **)&sc->n_ops, &sc->n_ops_cap, (size_t)wc->n_tasks,
								 sizeof(uint32_t)) ||
			!rkt_ensure_capacity((void **)&sc->n_ops2, &sc->n_ops2_cap, (size_t)wc->n_tasks,
								 sizeof(uint32_t)) ||
			!rkt_ensure_bo(p, c, reg_bytes, &sc->reg) || !rkt_ensure_bo(p, c, reg_bytes, &sc->reg2))
			return 0;
		if (!quant_emit_regs(w->quant, w, wc, sc->reg.map, sc->n_ops, m, tokens,
							 (uint32_t)sc->in.dma_addr, (uint32_t)sc->out.dma_addr, 0, mid) ||
			!quant_emit_regs(w->quant, w, wc, sc->reg2.map, sc->n_ops2, m, tokens,
							 (uint32_t)sc->in.dma_addr, (uint32_t)sc->out2.dma_addr, mid,
							 n_ktiles) ||
			rkt_bo_flush(&p->dev, &sc->reg) || rkt_bo_flush(&p->dev, &sc->reg2))
			return 0;
		io0[c] = (quant_io){&sc->in, &sc->out, &sc->reg, sc->n_ops};
		io1[c] = (quant_io){&sc->in, &sc->out2, &sc->reg2, sc->n_ops2};
	}
	*mid_out = mid;
	return 1;
}

static status_code quant_submit_io_range(rkt_priv *p, const rkt_weight *w, int core,
										 const quant_io *io, int kt_lo, int kt_hi) {
	const rkt_quant_core *wc	   = &w->quant->core[core];
	int					  n_ktiles = w->quant->n_ktiles;
	int					  n_tasks  = 0;
	for (int t = 0; t < wc->n_tasks; t++) {
		int kt = t % n_ktiles;
		if (kt >= kt_lo && kt < kt_hi && io->n_ops[t])
			n_tasks++;
	}
	if (n_tasks == 0)
		return OK;
	int *list = xmalloc((size_t)n_tasks * sizeof(*list));
	int	 at	  = 0;
	for (int t = 0; t < wc->n_tasks; t++) {
		int kt = t % n_ktiles;
		if (kt >= kt_lo && kt < kt_hi && io->n_ops[t])
			list[at++] = t;
	}
	status_code s = OK;
	for (int start = 0; start < n_tasks && s == OK; start += RKT_MAX_TASKS) {
		int			  chunk = n_tasks - start < RKT_MAX_TASKS ? n_tasks - start : RKT_MAX_TASKS;
		uint32_t	  dma[RKT_MAX_TASKS], ops[RKT_MAX_TASKS];
		const rkt_bo *in[2]	 = {io->in, io->reg};
		const rkt_bo *out[1] = {io->out};
		for (int j = 0; j < chunk; j++) {
			int t  = list[start + j];
			dma[j] = (uint32_t)(io->reg->dma_addr + (size_t)t * RKT_REGCMD_BYTES);
			ops[j] = io->n_ops[t];
		}
		if (rkt_submit_bos(&p->dev, core, dma, ops, chunk, in, 2, out, 1))
			s = ERR_COMPUTE_FAIL;
	}
	xfree(list);
	return s;
}

static float quant_absmax(const float *x, int n) {
	float		m = 0.0f;
	int			i = 0;
	float32x4_t v = vdupq_n_f32(0.0f);
	for (; i + 4 <= n; i += 4)
		v = vmaxq_f32(v, vabsq_f32(vld1q_f32(x + i)));
	m = vmaxvq_f32(v);
	for (; i < n; i++)
		if (fabsf(x[i]) > m)
			m = fabsf(x[i]);
	return m;
}

static const float *quant_src_tile(const quant_src *src, size_t offset, int n, float *tmp) {
	if (src->f32)
		return src->f32 + offset;
	rkt_convert_from_f16(tmp, src->f16 + offset, (size_t)n);
	return tmp;
}

static const float *quant_src_tile_scaled(const quant_src *src, size_t offset, int n,
										  const float *gamma, float row_scale, float *tmp) {
	const float *tile = quant_src_tile(src, offset, n, tmp);
	if (!gamma && row_scale == 1.0f)
		return tile;
	int j = 0;
	if (!gamma) {
		float32x4_t rs = vdupq_n_f32(row_scale);
		for (; j + 4 <= n; j += 4)
			vst1q_f32(tmp + j, vmulq_f32(vld1q_f32(tile + j), rs));
		for (; j < n; j++)
			tmp[j] = tile[j] * row_scale;
		return tmp;
	}
	if (row_scale == 1.0f) {
		for (; j + 4 <= n; j += 4)
			vst1q_f32(tmp + j, vmulq_f32(vld1q_f32(tile + j), vld1q_f32(gamma + j)));
		for (; j < n; j++)
			tmp[j] = tile[j] * gamma[j];
		return tmp;
	}
	float32x4_t rs = vdupq_n_f32(row_scale);
	for (; j + 4 <= n; j += 4)
		vst1q_f32(tmp + j, vmulq_f32(vmulq_f32(vld1q_f32(tile + j), rs), vld1q_f32(gamma + j)));
	for (; j < n; j++)
		tmp[j] = tile[j] * row_scale * gamma[j];
	return tmp;
}

static int quant_quantize_activation(float v, float inv) {
	long qv = lrintf(v * inv);
	return qv > 127 ? 127 : qv < -127 ? -127 : (int)qv;
}

static void quant_quantize_tile(const float *x, int valid, int kl, float scale, int8_t *q) {
	int			j	= 0;
	float		inv = scale > 0.0f ? 1.0f / scale : 0.0f;
	float32x4_t sv	= vdupq_n_f32(inv);
	for (; j + 8 <= valid; j += 8) {
		int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j), sv));
		int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + j + 4), sv));
		int8x8_t  o = vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
		vst1_s8(q + j, vmax_s8(o, vdup_n_s8(-127)));
	}
	for (; j < valid; j++)
		q[j] = (int8_t)quant_quantize_activation(x[j], inv);
	for (; j < kl; j++)
		q[j] = 0;
}

static void quant_pack_token(const rkt_weight *w, const quant_src *x, int tk, int tokens,
							 float *s_act, float *sums, int bits, uint8_t *packed,
							 const float *gamma, const float *row_scale) {
	int	   group = w->quant->group, n_ktiles = w->quant->n_ktiles, m = tokens * (bits == 4 ? 2 : 1);
	int8_t q[RKT_QUANT_GROUP];
	for (int kt = 0; kt < n_ktiles; kt++) {
		int			 k0 = kt * group, kl = quant_tile_len(w, group, kt);
		int			 valid = kl < w->k - k0 ? kl : w->k - k0;
		float		 tile[RKT_QUANT_GROUP];
		const float *src_tile = quant_src_tile_scaled(
			x, (size_t)tk * w->k + k0, valid > 0 ? valid : 0, gamma ? gamma + k0 : NULL,
			row_scale ? row_scale[tk] : 1.0f, tile);
		float amax				  = quant_absmax(src_tile, valid > 0 ? valid : 0);
		float scale				  = amax > 0.0f ? amax / 127.0f : 1.0f;
		s_act[tk * n_ktiles + kt] = scale;
		quant_quantize_tile(src_tile, valid > 0 ? valid : 0, kl, scale, q);
		if (sums) {
			int sum = 0;
			for (int j = 0; j < valid; j++)
				sum += q[j];
			sums[tk * n_ktiles + kt] = f16_bits_to_f32(f32_to_f16_bits(scale * (float)sum));
		}
		if (bits == 8) {
			for (int plane = 0; plane < kl / 16; plane++)
				memcpy(packed + (size_t)k0 * tokens + ((size_t)plane * tokens + tk) * 16,
					   q + plane * 16, 16);
			continue;
		}
		for (int kb = 0; kb < kl; kb += 32) {
			uint8_t *p0 = packed + (size_t)k0 * tokens + ((size_t)(kb / 32) * m + 2 * tk) * 16;
			const uint8x16_t off = vdupq_n_u8(8), m15 = vdupq_n_u8(15);
			for (int half = 0; half < 2; half++) {
				uint8x16_t c =
					veorq_u8(vld1q_u8((const uint8_t *)q + kb + half * 16), vdupq_n_u8(0x80));
				uint8x16_t hi = vandq_u8(vaddq_u8(vshrq_n_u8(c, 4), off), m15);
				uint8x16_t lo = vandq_u8(vaddq_u8(vandq_u8(c, m15), off), m15);
				quant_pack_nibbles(p0, vreinterpretq_s8_u8(hi));
				quant_pack_nibbles(p0 + 16, vreinterpretq_s8_u8(lo));
				p0 += 8;
			}
		}
	}
}

static void quant_pack_chunk(int begin, int end, int tid, void *arg) {
	(void)tid;
	const quant_pack_job *j = arg;
	for (int tk = begin; tk < end; tk++)
		quant_pack_token(j->w, j->x, tk, j->tokens, j->s_act, j->sums, j->bits, j->packed, j->gamma,
						 j->row_scale);
}

static void quant_pack_activation(const rkt_weight *w, const quant_src *x, int tokens, float *s_act,
								  float *sums, int bits, uint8_t *packed, const float *gamma,
								  const float *row_scale) {
	quant_pack_job job = {w, x, s_act, sums, gamma, row_scale, packed, tokens, bits};
	tpool_parallel_for(tpool_fetch_pool(), tokens, RKT_QUANT_PACK_MIN_TOKENS, quant_pack_chunk,
					   &job);
}

static void quant_reduce_i4_col(const rkt_quant *q, const uint8_t *tile, size_t tile_stride, int m,
								int r0, int col, const float *s_act, int kt_lo, int kt_count,
								int accumulate, int chain, const float *residual, float *y, int n,
								int tk_begin, int tk_end) {
	if (kt_count > RKT_QUANT_MAX_KTILES) {
		for (int tk = tk_begin; tk < tk_end; tk++) {
			float32x4_t y0 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col) : vdupq_n_f32(0.0f);
			float32x4_t y1 =
				chain ? vld1q_f32(y + (size_t)tk * n + r0 + col + 4) : vdupq_n_f32(0.0f);
			const float *sa = s_act + (size_t)tk * q->n_ktiles + kt_lo;
			for (int kt = 0; kt < kt_count; kt++) {
				int			   ka = kt_lo + kt;
				const int16_t *hi =
					(const int16_t *)tile + (size_t)kt * tile_stride + (size_t)col * m + tk * 16;
				int16x8_t h	 = vld1q_s16(hi);
				int16x8_t l	 = vld1q_s16(hi + 8);
				int16x8_t cv = vld1q_s16(q->corr + (size_t)ka * q->n64 + r0 + col);
				int32x4_t a0 =
					vmlal_n_s16(vaddl_s16(vget_low_s16(l), vget_low_s16(cv)), vget_low_s16(h), 16);
				int32x4_t	 a1 = vmlal_n_s16(vaddl_s16(vget_high_s16(l), vget_high_s16(cv)),
											  vget_high_s16(h), 16);
				const float *sw = q->s_w + (size_t)ka * q->n64 + r0 + col;
				y0 = vfmaq_f32(y0, vmulq_n_f32(vld1q_f32(sw), sa[kt]), vcvtq_f32_s32(a0));
				y1 = vfmaq_f32(y1, vmulq_n_f32(vld1q_f32(sw + 4), sa[kt]), vcvtq_f32_s32(a1));
			}
			if (accumulate && !chain) {
				y0 = vaddq_f32(y0, vld1q_f32(y + (size_t)tk * n + r0 + col));
				y1 = vaddq_f32(y1, vld1q_f32(y + (size_t)tk * n + r0 + col + 4));
			}
			vst1q_f32(y + (size_t)tk * n + r0 + col, y0);
			vst1q_f32(y + (size_t)tk * n + r0 + col + 4, y1);
		}
		return;
	}
	float32x4_t sw0[RKT_QUANT_MAX_KTILES], sw1[RKT_QUANT_MAX_KTILES];
	int16x4_t	cv0[RKT_QUANT_MAX_KTILES], cv1[RKT_QUANT_MAX_KTILES];
	for (int kt = 0; kt < kt_count; kt++) {
		int			 ka = kt_lo + kt;
		const float *sw = q->s_w + (size_t)ka * q->n64 + r0 + col;
		int16x8_t	 cv = vld1q_s16(q->corr + (size_t)ka * q->n64 + r0 + col);
		sw0[kt]			= vld1q_f32(sw);
		sw1[kt]			= vld1q_f32(sw + 4);
		cv0[kt]			= vget_low_s16(cv);
		cv1[kt]			= vget_high_s16(cv);
	}
	for (int tk = tk_begin; tk < tk_end; tk++) {
		float32x4_t	 y0 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col) : vdupq_n_f32(0.0f);
		float32x4_t	 y1 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col + 4) : vdupq_n_f32(0.0f);
		const float *sa = s_act + (size_t)tk * q->n_ktiles + kt_lo;
		for (int kt = 0; kt < kt_count; kt++) {
			const int16_t *hi =
				(const int16_t *)tile + (size_t)kt * tile_stride + (size_t)col * m + tk * 16;
			int16x8_t h	 = vld1q_s16(hi);
			int16x8_t l	 = vld1q_s16(hi + 8);
			int32x4_t a0 = vmlal_n_s16(vaddl_s16(vget_low_s16(l), cv0[kt]), vget_low_s16(h), 16);
			int32x4_t a1 = vmlal_n_s16(vaddl_s16(vget_high_s16(l), cv1[kt]), vget_high_s16(h), 16);
			y0			 = vfmaq_f32(y0, vmulq_n_f32(sw0[kt], sa[kt]), vcvtq_f32_s32(a0));
			y1			 = vfmaq_f32(y1, vmulq_n_f32(sw1[kt], sa[kt]), vcvtq_f32_s32(a1));
		}
		if (accumulate && !chain) {
			y0 = vaddq_f32(y0, vld1q_f32(y + (size_t)tk * n + r0 + col));
			y1 = vaddq_f32(y1, vld1q_f32(y + (size_t)tk * n + r0 + col + 4));
		}
		float *dst = y + (size_t)tk * n + r0 + col;
		vst1q_f32(dst, y0);
		vst1q_f32(dst + 4, y1);
		if (residual) {
			const float *res = residual + (size_t)tk * n + r0 + col;
			for (int x = 0; x < 8 && r0 + col + x < n; x++)
				dst[x] += res[x];
		}
	}
}

static void quant_reduce_i8_col(const rkt_quant *q, const uint8_t *tile, size_t tile_stride, int m,
								int r0, int col, const float *s_act, const float *sum_a, int kt_lo,
								int kt_count, int accumulate, int chain, const float *residual,
								float *y, int n, int tk_begin, int tk_end) {
	if (kt_count > RKT_QUANT_MAX_KTILES) {
		for (int tk = tk_begin; tk < tk_end; tk++) {
			float32x4_t y0 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col) : vdupq_n_f32(0.0f);
			float32x4_t y1 =
				chain ? vld1q_f32(y + (size_t)tk * n + r0 + col + 4) : vdupq_n_f32(0.0f);
			const float *sa = s_act + (size_t)tk * q->n_ktiles + kt_lo;
			const float *sm = sum_a ? sum_a + (size_t)tk * q->n_ktiles + kt_lo : NULL;
			for (int kt = 0; kt < kt_count; kt++) {
				int			   ka = kt_lo + kt;
				const int32_t *lo =
					(const int32_t *)tile + (size_t)kt * tile_stride + (size_t)col * m + tk * 4;
				const float *sw	 = q->s_w + (size_t)ka * q->n64 + r0 + col;
				float32x4_t	 pw0 = vmulq_n_f32(vld1q_f32(sw), sa[kt]);
				float32x4_t	 pw1 = vmulq_n_f32(vld1q_f32(sw + 4), sa[kt]);
				float32x4_t	 sv0 = vcvtq_f32_s32(vld1q_s32(lo));
				float32x4_t	 sv1 = vcvtq_f32_s32(vld1q_s32(lo + 4 * m));
				if (q->s_bias && sm) {
					const float *bias = q->s_bias + (size_t)ka * q->n64 + r0 + col;
					y0				  = vfmaq_f32(y0, vld1q_f32(bias), vdupq_n_f32(sm[kt]));
					y1				  = vfmaq_f32(y1, vld1q_f32(bias + 4), vdupq_n_f32(sm[kt]));
				}
				if (q->src_type == GGML_TYPE_IQ4_NL) {
					y0 = vaddq_f32(y0, vmulq_f32(pw0, sv0));
					y1 = vaddq_f32(y1, vmulq_f32(pw1, sv1));
				} else {
					y0 = vfmaq_f32(y0, pw0, sv0);
					y1 = vfmaq_f32(y1, pw1, sv1);
				}
			}
			if (accumulate && !chain) {
				y0 = vaddq_f32(y0, vld1q_f32(y + (size_t)tk * n + r0 + col));
				y1 = vaddq_f32(y1, vld1q_f32(y + (size_t)tk * n + r0 + col + 4));
			}
			vst1q_f32(y + (size_t)tk * n + r0 + col, y0);
			vst1q_f32(y + (size_t)tk * n + r0 + col + 4, y1);
		}
		return;
	}
	float32x4_t sw0[RKT_QUANT_MAX_KTILES], sw1[RKT_QUANT_MAX_KTILES];
	float32x4_t bi0[RKT_QUANT_MAX_KTILES], bi1[RKT_QUANT_MAX_KTILES];
	int			has_bias = q->s_bias && sum_a;
	for (int kt = 0; kt < kt_count; kt++) {
		int			 ka = kt_lo + kt;
		const float *sw = q->s_w + (size_t)ka * q->n64 + r0 + col;
		sw0[kt]			= vld1q_f32(sw);
		sw1[kt]			= vld1q_f32(sw + 4);
		if (has_bias) {
			const float *bias = q->s_bias + (size_t)ka * q->n64 + r0 + col;
			bi0[kt]			  = vld1q_f32(bias);
			bi1[kt]			  = vld1q_f32(bias + 4);
		}
	}
	for (int tk = tk_begin; tk < tk_end; tk++) {
		float32x4_t	 y0 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col) : vdupq_n_f32(0.0f);
		float32x4_t	 y1 = chain ? vld1q_f32(y + (size_t)tk * n + r0 + col + 4) : vdupq_n_f32(0.0f);
		const float *sa = s_act + (size_t)tk * q->n_ktiles + kt_lo;
		const float *sm = sum_a ? sum_a + (size_t)tk * q->n_ktiles + kt_lo : NULL;
		for (int kt = 0; kt < kt_count; kt++) {
			const int32_t *lo =
				(const int32_t *)tile + (size_t)kt * tile_stride + (size_t)col * m + tk * 4;
			float32x4_t pw0 = vmulq_n_f32(sw0[kt], sa[kt]);
			float32x4_t pw1 = vmulq_n_f32(sw1[kt], sa[kt]);
			float32x4_t sv0 = vcvtq_f32_s32(vld1q_s32(lo));
			float32x4_t sv1 = vcvtq_f32_s32(vld1q_s32(lo + 4 * m));
			if (has_bias && sm) {
				y0 = vfmaq_f32(y0, bi0[kt], vdupq_n_f32(sm[kt]));
				y1 = vfmaq_f32(y1, bi1[kt], vdupq_n_f32(sm[kt]));
			}
			if (q->src_type == GGML_TYPE_IQ4_NL) {
				y0 = vaddq_f32(y0, vmulq_f32(pw0, sv0));
				y1 = vaddq_f32(y1, vmulq_f32(pw1, sv1));
			} else {
				y0 = vfmaq_f32(y0, pw0, sv0);
				y1 = vfmaq_f32(y1, pw1, sv1);
			}
		}
		if (accumulate && !chain) {
			y0 = vaddq_f32(y0, vld1q_f32(y + (size_t)tk * n + r0 + col));
			y1 = vaddq_f32(y1, vld1q_f32(y + (size_t)tk * n + r0 + col + 4));
		}
		float *dst = y + (size_t)tk * n + r0 + col;
		vst1q_f32(dst, y0);
		vst1q_f32(dst + 4, y1);
		if (residual) {
			const float *res = residual + (size_t)tk * n + r0 + col;
			for (int x = 0; x < 8 && r0 + col + x < n; x++)
				dst[x] += res[x];
		}
	}
}

static void quant_reduce_chunk(int begin, int end, int tid, void *arg) {
	(void)tid;
	const quant_reduce_job *j = arg;
	for (int blk = begin; blk < end;) {
		int cb	= blk / j->tokens;
		int tk	= blk - cb * j->tokens;
		int col = cb * 8;
		int cnt = end - blk < j->tokens - tk ? end - blk : j->tokens - tk;
		int row = j->r0 + col;
		if (row >= j->n) {
			blk += cnt;
			continue;
		}
		int tail = row + 8 > j->n;
		if (tail) {
			int count = j->n - row;
			for (int t = 0; t < cnt; t++) {
				int	   tki = tk + t;
				float *dst = j->y + (size_t)tki * j->n + row;
				float  tbuf[8];
				if (j->chain) {
					memcpy(tbuf, dst, (size_t)count * sizeof(float));
					memset(tbuf + count, 0, (size_t)(8 - count) * sizeof(float));
				} else {
					memset(tbuf, 0, sizeof(tbuf));
				}
				const float *sa = j->s_act + (size_t)tki * j->q->n_ktiles + j->kt_lo;
				const float *sm =
					j->sum_a ? j->sum_a + (size_t)tki * j->q->n_ktiles + j->kt_lo : NULL;
				float32x4_t y0 = j->chain ? vld1q_f32(tbuf) : vdupq_n_f32(0.0f);
				float32x4_t y1 = j->chain ? vld1q_f32(tbuf + 4) : vdupq_n_f32(0.0f);
				for (int kt = 0; kt < j->kt_count; kt++) {
					int ka = j->kt_lo + kt;
					if (j->q->bits == 4) {
						const int16_t *hi = (const int16_t *)j->tile + (size_t)kt * j->tile_stride +
											(size_t)col * j->m + tki * 16;
						int16x8_t	   h  = vld1q_s16(hi);
						int16x8_t	   l  = vld1q_s16(hi + 8);
						int16x8_t cv = vld1q_s16(j->q->corr + (size_t)ka * j->q->n64 + j->r0 + col);
						int32x4_t a0 = vmlal_n_s16(vaddl_s16(vget_low_s16(l), vget_low_s16(cv)),
												   vget_low_s16(h), 16);
						int32x4_t a1 = vmlal_n_s16(vaddl_s16(vget_high_s16(l), vget_high_s16(cv)),
												   vget_high_s16(h), 16);
						const float *sw = j->q->s_w + (size_t)ka * j->q->n64 + j->r0 + col;
						y0 = vfmaq_f32(y0, vmulq_n_f32(vld1q_f32(sw), sa[kt]), vcvtq_f32_s32(a0));
						y1 = vfmaq_f32(y1, vmulq_n_f32(vld1q_f32(sw + 4), sa[kt]),
									   vcvtq_f32_s32(a1));
					} else {
						const int32_t *lo = (const int32_t *)j->tile + (size_t)kt * j->tile_stride +
											(size_t)col * j->m + tki * 4;
						const float	  *sw = j->q->s_w + (size_t)ka * j->q->n64 + j->r0 + col;
						float32x4_t	   pw0 = vmulq_n_f32(vld1q_f32(sw), sa[kt]);
						float32x4_t	   pw1 = vmulq_n_f32(vld1q_f32(sw + 4), sa[kt]);
						float32x4_t	   sv0 = vcvtq_f32_s32(vld1q_s32(lo));
						float32x4_t	   sv1 = vcvtq_f32_s32(vld1q_s32(lo + 4 * j->m));
						if (j->q->s_bias && sm) {
							const float *bias = j->q->s_bias + (size_t)ka * j->q->n64 + j->r0 + col;
							y0				  = vfmaq_f32(y0, vld1q_f32(bias), vdupq_n_f32(sm[kt]));
							y1 = vfmaq_f32(y1, vld1q_f32(bias + 4), vdupq_n_f32(sm[kt]));
						}
						if (j->q->src_type == GGML_TYPE_IQ4_NL) {
							y0 = vaddq_f32(y0, vmulq_f32(pw0, sv0));
							y1 = vaddq_f32(y1, vmulq_f32(pw1, sv1));
						} else {
							y0 = vfmaq_f32(y0, pw0, sv0);
							y1 = vfmaq_f32(y1, pw1, sv1);
						}
					}
				}
				if (j->accumulate && !j->chain) {
					y0 = vaddq_f32(y0, vld1q_f32(dst));
					y1 = vaddq_f32(y1, vld1q_f32(dst + 4));
				}
				vst1q_f32(tbuf, y0);
				vst1q_f32(tbuf + 4, y1);
				if (j->residual) {
					const float *res = j->residual + (size_t)tki * j->n + row;
					for (int x = 0; x < count; x++)
						tbuf[x] += res[x];
				}
				if (j->accumulate && !j->chain) {
					for (int x = 0; x < count; x++)
						dst[x] += tbuf[x];
				} else {
					memcpy(dst, tbuf, (size_t)count * sizeof(float));
				}
			}
			blk += cnt;
			continue;
		}
		if (j->q->bits == 4)
			quant_reduce_i4_col(j->q, j->tile, j->tile_stride, j->m, j->r0, col, j->s_act, j->kt_lo,
								j->kt_count, j->accumulate, j->chain, j->residual, j->y, j->n, tk,
								tk + cnt);
		else
			quant_reduce_i8_col(j->q, j->tile, j->tile_stride, j->m, j->r0, col, j->s_act, j->sum_a,
								j->kt_lo, j->kt_count, j->accumulate, j->chain, j->residual, j->y,
								j->n, tk, tk + cnt);
		blk += cnt;
	}
}

typedef struct {
	quant_reduce_job *jobs;
	int				 *base;
	int				  n_ntiles;
} quant_reduce_multi_job;

static void quant_reduce_multi_chunk(int begin, int end, int tid, void *arg) {
	const quant_reduce_multi_job *m = arg;
	int							  b = begin;
	while (b < end) {
		int nt = m->n_ntiles - 1;
		for (int i = 0; i < m->n_ntiles; i++)
			if (b < m->base[i + 1]) {
				nt = i;
				break;
			}
		int e = end < m->base[nt + 1] ? end : m->base[nt + 1];
		quant_reduce_chunk(b - m->base[nt], e - m->base[nt], tid, &m->jobs[nt]);
		b = e;
	}
}

static void quant_accumulate_core(const rkt_weight *w, const rkt_bo *out_bo, int core, int tokens,
								  const float *s_act, const float *sum_a, float *y, int kt_lo,
								  int kt_hi, int accumulate, int chain, const float *residual) {
	const rkt_quant		 *q		   = w->quant;
	const rkt_quant_core *wc	   = &q->core[core];
	int					  m		   = quant_token_rows(q, tokens);
	int					  n_ntiles = quant_ntiles(wc);
	tpool				 *pool	   = tpool_fetch_pool();
	if (n_ntiles <= 1 || n_ntiles > RKT_QUANT_MAX_NTILES) {
		for (int nt = 0; nt < n_ntiles; nt++) {
			int				 ncols = quant_ncols(wc, nt);
			quant_reduce_job job   = {
				.q = q,
				.tile =
					(const uint8_t *)out_bo->map + wc->out_off[nt * q->n_ktiles + kt_lo] * tokens,
				.s_act		 = s_act,
				.sum_a		 = sum_a,
				.y			 = y,
				.tile_stride = (size_t)m * ncols,
				.n			 = w->n,
				.m			 = m,
				.tokens		 = tokens,
				.r0			 = wc->n0 + nt * RKT_QUANT_NTILE,
				.col_blocks	 = ncols / 8,
				.kt_lo		 = kt_lo,
				.kt_count	 = kt_hi - kt_lo,
				.accumulate	 = accumulate,
				.chain		 = chain,
				.residual	 = residual,
			};
			tpool_parallel_for(pool, tokens * job.col_blocks, RKT_QUANT_REDUCE_MIN_BLOCKS,
							   quant_reduce_chunk, &job);
		}
		return;
	}
	quant_reduce_job jobs[RKT_QUANT_MAX_NTILES];
	int				 base[RKT_QUANT_MAX_NTILES + 1];
	base[0] = 0;
	for (int nt = 0; nt < n_ntiles; nt++) {
		int ncols = quant_ncols(wc, nt);
		jobs[nt]  = (quant_reduce_job){
			.q	   = q,
			.tile  = (const uint8_t *)out_bo->map + wc->out_off[nt * q->n_ktiles + kt_lo] * tokens,
			.s_act = s_act,
			.sum_a = sum_a,
			.y	   = y,
			.tile_stride = (size_t)m * ncols,
			.n			 = w->n,
			.m			 = m,
			.tokens		 = tokens,
			.r0			 = wc->n0 + nt * RKT_QUANT_NTILE,
			.col_blocks	 = ncols / 8,
			.kt_lo		 = kt_lo,
			.kt_count	 = kt_hi - kt_lo,
			.accumulate	 = accumulate,
			.chain		 = chain,
			.residual	 = residual,
		};
		base[nt + 1] = base[nt] + tokens * jobs[nt].col_blocks;
	}
	quant_reduce_multi_job mj = {.jobs = jobs, .base = base, .n_ntiles = n_ntiles};
	tpool_parallel_for(pool, base[n_ntiles], RKT_QUANT_REDUCE_MIN_BLOCKS, quant_reduce_multi_chunk,
					   &mj);
}

static int quant_core_task_count(rkt_weight **ws, int count, int core) {
	int n_list = 0;
	for (int i = 0; i < count; i++)
		n_list += ws[i]->quant->core[core].n > 0 ? ws[i]->quant->core[core].n_tasks : 0;
	return n_list;
}

static status_code quant_stage_core_input(const quant_core_submit *job) {
	for (int i = 0; i < job->count; i++) {
		if (job->ws[i]->quant->core[job->core].n == 0)
			continue;
		const quant_io *io = &job->io[i][job->core];
		memcpy(io->in->map, job->packed[job->ws[i]->quant->bits == 8], job->input_bytes);
		if (rkt_bo_flush(&job->p->dev, io->in))
			return ERR_IO;
	}
	return OK;
}

static status_code quant_submit_batch(quant_core_submit *job, uint32_t *dma, uint32_t *ops,
									  const rkt_bo **in, int n_in, const rkt_bo **out, int n_out,
									  int n_tasks) {
	if (n_tasks == 0)
		return OK;
	if (rkt_submit_bos(&job->p->dev, job->core, dma, ops, n_tasks, in, n_in, out, n_out))
		return ERR_COMPUTE_FAIL;
	job->submitted = 1;
	return OK;
}

static status_code quant_submit_core_wave(quant_core_submit *job, int kt_lo, int kt_hi,
										  int second) {
	int			  c = job->core;
	uint32_t	  dma[RKT_MAX_TASKS], ops[RKT_MAX_TASKS];
	const rkt_bo *in[RKT_MAX_HANDLES], *out[RKT_MAX_HANDLES];
	int			  n_tasks = 0, n_in = 0, n_out = 0, last_i = -1;
	status_code	  s = OK;
	for (int i = 0; i < job->count && s == OK; i++) {
		const rkt_quant_core *wc = &job->ws[i]->quant->core[c];
		if (wc->n == 0)
			continue;
		for (int t = 0; t < wc->n_tasks; t++) {
			int kt = t % job->ws[i]->quant->n_ktiles;
			if (kt < kt_lo || kt >= kt_hi || !wc->n_ops[t])
				continue;
			dma[n_tasks] = (uint32_t)((second ? wc->reg2.dma_addr : wc->reg.dma_addr) +
									  (size_t)t * RKT_REGCMD_BYTES);
			ops[n_tasks] = wc->n_ops[t];
			if (i != last_i) {
				last_i		 = i;
				in[n_in++]	 = &wc->in;
				in[n_in++]	 = second ? &wc->reg2 : &wc->reg;
				out[n_out++] = second ? &wc->out2 : &wc->out;
			}
			n_tasks++;
			if (n_tasks == RKT_MAX_TASKS) {
				s		= quant_submit_batch(job, dma, ops, in, n_in, out, n_out, n_tasks);
				n_tasks = n_in = n_out = 0;
				last_i				   = -1;
			}
		}
	}
	return s == OK ? quant_submit_batch(job, dma, ops, in, n_in, out, n_out, n_tasks) : s;
}

static status_code quant_submit_core_tasks(quant_core_submit *job) {
	int				c	  = job->core;
	int				cores = job->p->dev.n_cores > 0 ? job->p->dev.n_cores : 1;
	uint32_t		dma[RKT_MAX_TASKS], ops[RKT_MAX_TASKS];
	const rkt_bo   *in[RKT_MAX_HANDLES], *out[RKT_MAX_HANDLES];
	int				n_tasks = 0, n_in = 0, n_out = 0;
	const quant_io *last = NULL;
	status_code		s	 = OK;
	for (int i = 0; i < job->count && s == OK; i++) {
		const rkt_quant_core *wc	 = &job->ws[i]->quant->core[c];
		int					  nk	 = job->ws[i]->quant->n_ktiles;
		int					  ntiles = wc->n > 0 && nk > 0 ? (wc->n_tasks + nk - 1) / nk : 0;
		int					  rot	 = 0;
		if (repack_supported(job->ws[i]->src_type) && nk > 0)
			rot = (c * nk) / cores;
		for (int nt = 0; nt < ntiles; nt++)
			for (int kk = 0; kk < nk; kk++) {
				int t = nt * nk + (kk + rot) % nk;
				if (!wc->n_ops[t])
					continue;
				const quant_io *tio = &job->io[i][c];
				dma[n_tasks]		= (uint32_t)(tio->reg->dma_addr + (size_t)t * RKT_REGCMD_BYTES);
				ops[n_tasks]		= tio->n_ops[t];
				if (tio != last) {
					last		 = tio;
					in[n_in++]	 = tio->in;
					in[n_in++]	 = tio->reg;
					out[n_out++] = tio->out;
				}
				n_tasks++;
				if (n_tasks == RKT_MAX_TASKS) {
					s		= quant_submit_batch(job, dma, ops, in, n_in, out, n_out, n_tasks);
					n_tasks = n_in = n_out = 0;
					last				   = NULL;
				}
			}
	}
	return s == OK ? quant_submit_batch(job, dma, ops, in, n_in, out, n_out, n_tasks) : s;
}

static void quant_core_run(void *arg) {
	quant_core_submit *job = arg;
	job->status			   = quant_stage_core_input(job);
	if (job->status == OK)
		job->status = quant_submit_core_tasks(job);
}

static status_code quant_prepare_activation(rkt_priv *p, rkt_weight **ws, int count, const float *x,
											int tokens, const float *gamma, const float *row_scale,
											quant_act_buf *b) {
	const rkt_weight *w0 = ws[0];
	memset(b, 0, sizeof(*b));
	if (!rkt_ensure_capacity((void **)&p->quant_s_act, &p->quant_s_act_cap,
							 (size_t)tokens * w0->quant->n_ktiles, sizeof(float)))
		return ERR_OUT_OF_MEMORY;
	int need_sum = 0;
	for (int i = 0; i < count; i++)
		need_sum |= ws[i]->quant->s_bias != NULL;
	if (need_sum) {
		if (!rkt_ensure_capacity((void **)&p->quant_sum, &p->quant_sum_cap,
								 (size_t)tokens * w0->quant->n_ktiles, sizeof(float)))
			return ERR_OUT_OF_MEMORY;
		b->sum = p->quant_sum;
	}
	b->s_act	  = p->quant_s_act;
	quant_src src = {.f32 = x, .f16 = x ? NULL : p->quant_x16};
	for (int i = 0; i < count; i++) {
		int bits = ws[i]->quant->bits;
		int slot = bits == 8;
		if (b->packed[slot])
			continue;
		if (!rkt_ensure_capacity((void **)&p->quant_pack[slot], &p->quant_pack_cap[slot],
								 (size_t)w0->k_pad * tokens, 1))
			return ERR_OUT_OF_MEMORY;
		b->packed[slot] = p->quant_pack[slot];
		quant_pack_activation(w0, &src, tokens, b->s_act, b->sum, bits, b->packed[slot], gamma,
							  row_scale);
	}
	if (w0->quant->group == 32 && w0->quant->bits == 8)
		for (int i = 0; i < tokens * w0->quant->n_ktiles; i++)
			b->s_act[i] = f16_bits_to_f32(f32_to_f16_bits(b->s_act[i]));
	return OK;
}

static status_code quant_execute_prepared(rkt_priv *p, rkt_weight **ws, float **ys, int count,
										  int tokens, const quant_act_buf *b,
										  const float *residual) {
	const rkt_weight *w0	= ws[0];
	int				  k_pad = w0->k_pad, group = w0->quant->group;
	if (tokens > 1 && count != 1)
		return ERR_UNSUPPORTED;
	for (int i = 1; i < count; i++)
		if (ws[i]->k_pad != k_pad || ws[i]->quant->group != group)
			return ERR_UNSUPPORTED;

	quant_io io[RKT_QUANT_MAX_CHILDREN][RKT_MAX_CORES] = {0};
	if (tokens > 1) {
		if (w0->quant->n_ktiles >= 2 && !w0->quant->cross_split) {
			quant_io io0[RKT_MAX_CORES] = {0}, io1[RKT_MAX_CORES] = {0};
			int		 mid = 0;
			if (!quant_prefill_prepare_waves(p, w0, tokens, io0, io1, &mid))
				return ERR_OUT_OF_MEMORY;
			uint8_t	   *packed = b->packed[w0->quant->bits == 8];
			status_code s	   = OK;
			for (int c = 0; c < p->dev.n_cores && s == OK; c++) {
				if (w0->quant->core[c].n == 0)
					continue;
				memcpy(io0[c].in->map, packed, (size_t)w0->k_pad * tokens);
				if (rkt_bo_flush(&p->dev, io0[c].in))
					s = ERR_IO;
			}
			for (int c = 0; c < p->dev.n_cores && s == OK; c++)
				if (w0->quant->core[c].n > 0)
					s = quant_submit_io_range(p, w0, c, &io0[c], 0, mid);
			for (int c = 0; c < p->dev.n_cores && s == OK; c++)
				if (w0->quant->core[c].n > 0)
					s = quant_submit_io_range(p, w0, c, &io1[c], mid, w0->quant->n_ktiles);
			for (int c = 0; c < p->dev.n_cores && s == OK; c++) {
				if (w0->quant->core[c].n == 0)
					continue;
				if (rkt_bo_wait(&p->dev, io0[c].out))
					s = ERR_COMPUTE_FAIL;
				else
					quant_accumulate_core(w0, io0[c].out, c, tokens, b->s_act, b->sum, ys[0], 0,
										  mid, 0, 0, NULL);
			}
			for (int c = 0; c < p->dev.n_cores && s == OK; c++) {
				if (w0->quant->core[c].n == 0)
					continue;
				if (rkt_bo_wait(&p->dev, io1[c].out))
					s = ERR_COMPUTE_FAIL;
				else
					quant_accumulate_core(w0, io1[c].out, c, tokens, b->s_act, b->sum, ys[0], mid,
										  w0->quant->n_ktiles, 0, 1, residual);
			}
			return s;
		}
		if (!quant_prefill_prepare(p, w0, tokens, io[0]))
			return ERR_OUT_OF_MEMORY;
	} else {
		for (int i = 0; i < count; i++)
			for (int c = 0; c < RKT_MAX_CORES; c++) {
				const rkt_quant_core *wc = &ws[i]->quant->core[c];
				io[i][c]				 = (quant_io){&wc->in, &wc->out, &wc->reg, wc->n_ops};
			}
	}

	quant_core_submit jobs[RKT_MAX_CORES];
	int				  n_active = 0;
	for (int c = 0; c < p->dev.n_cores; c++) {
		if (quant_core_task_count(ws, count, c) == 0)
			continue;
		jobs[n_active++] = (quant_core_submit){.p			= p,
											   .ws			= ws,
											   .io			= io,
											   .count		= count,
											   .core		= c,
											   .input_bytes = (size_t)k_pad * tokens,
											   .status		= OK};
		memcpy(jobs[n_active - 1].packed, b->packed, sizeof(b->packed));
	}
	int n_ktiles = w0->quant->n_ktiles;
	if (!repack_supported(w0->src_type) && tokens == 1 && n_ktiles >= 4 && w0->n >= 4096 &&
		!w0->quant->cross_split) {
		int			mid = n_ktiles / 2;
		status_code st	= OK;
		for (int i = 0; i < n_active && st == OK; i++)
			st = quant_stage_core_input(&jobs[i]);
		for (int i = 0; i < n_active && st == OK; i++)
			st = quant_submit_core_wave(&jobs[i], 0, mid, 0);
		for (int i = 0; i < n_active && st == OK; i++)
			st = quant_submit_core_wave(&jobs[i], mid, n_ktiles, 1);
		if (st != OK)
			return st;
		for (int i = 0; i < count && st == OK; i++)
			for (int c = 0; c < p->dev.n_cores && st == OK; c++) {
				const rkt_quant_core *wc = &ws[i]->quant->core[c];
				if (wc->n == 0)
					continue;
				if (rkt_bo_wait(&p->dev, (rkt_bo *)&wc->out))
					st = ERR_COMPUTE_FAIL;
				else
					quant_accumulate_core(ws[i], &wc->out, c, 1, b->s_act, b->sum, ys[i], 0, mid, 0,
										  0, residual);
			}
		for (int i = 0; i < count && st == OK; i++)
			for (int c = 0; c < p->dev.n_cores && st == OK; c++) {
				const rkt_quant_core *wc = &ws[i]->quant->core[c];
				if (wc->n == 0)
					continue;
				if (rkt_bo_wait(&p->dev, (rkt_bo *)&wc->out2))
					st = ERR_COMPUTE_FAIL;
				else
					quant_accumulate_core(ws[i], &wc->out2, c, 1, b->s_act, b->sum, ys[i], mid,
										  n_ktiles, 1, 0, NULL);
			}
		return st;
	}

	for (int i = 0; i < n_active; i++)
		quant_core_run(&jobs[i]);

	status_code s							  = OK;
	int			submitted_core[RKT_MAX_CORES] = {0};
	for (int i = 0; i < n_active; i++) {
		const quant_core_submit *job = &jobs[i];
		submitted_core[job->core]	 = job->submitted;
		if (s == OK)
			s = job->status;
	}
	for (int i = 0; i < count; i++) {
		const rkt_quant *q	  = ws[i]->quant;
		int				 last = -1;
		if (q->cross_split)
			for (int c = 0; c < p->dev.n_cores; c++)
				if (submitted_core[c] && q->core[c].n > 0)
					last = c;
		for (int c = 0; c < p->dev.n_cores; c++) {
			if (!submitted_core[c] || q->core[c].n == 0)
				continue;
			if (rkt_bo_wait(&p->dev, io[i][c].out) && s == OK)
				s = ERR_COMPUTE_FAIL;
			if (s != OK)
				continue;
			const rkt_quant_core *wc		 = &q->core[c];
			int					  accumulate = q->cross_split && c > 0;
			int					  chain		 = q->cross_split && c > 0;
			const float			 *res		 = q->cross_split && c != last ? NULL : residual;
			quant_accumulate_core(ws[i], io[i][c].out, c, tokens, b->s_act, b->sum, ys[i],
								  wc->kt_lo, wc->kt_hi, accumulate, chain, res);
		}
	}
	return s;
}

static status_code quant_run_inner(rkt_priv *p, rkt_weight **ws, float **ys, int count,
								   const float *x, int tokens, const float *gamma,
								   const float *row_scale, const float *residual) {
	const rkt_weight *w0	= ws[0];
	int				  k_pad = w0->k_pad, group = w0->quant->group;
	if (tokens > 1 && count != 1)
		return ERR_UNSUPPORTED;
	for (int i = 1; i < count; i++)
		if (ws[i]->k_pad != k_pad || ws[i]->quant->group != group)
			return ERR_UNSUPPORTED;
	quant_act_buf b;
	status_code	  s = quant_prepare_activation(p, ws, count, x, tokens, gamma, row_scale, &b);
	if (s != OK)
		return s;
	return quant_execute_prepared(p, ws, ys, count, tokens, &b, residual);
}

status_code rkt_quant_run_many(rkt_priv *p, rkt_weight **ws, float **ys, int count, const float *x,
							   int tokens) {
	status_code s = quant_run_inner(p, ws, ys, count, x, tokens, NULL, NULL, NULL);
	if (s != OK && p->quant_logged < 24) {
		p->quant_logged++;
		WARN("rocket: quant call k=%d n=%d count=%d status=%d", ws[0]->k, ws[0]->n, count, s);
	}
	return s;
}

status_code rkt_quant_run_many_scaled(rkt_priv *p, rkt_weight **ws, float **ys, int count,
									  const float *x, int tokens, const float *gamma,
									  const float *row_scale) {
	status_code s = quant_run_inner(p, ws, ys, count, x, tokens, gamma, row_scale, NULL);
	if (s != OK && p->quant_logged < 24) {
		p->quant_logged++;
		WARN("rocket: scaled quant call k=%d n=%d count=%d status=%d", ws[0]->k, ws[0]->n, count,
			 s);
	}
	return s;
}

void rkt_quant_disable(rkt_priv *p, status_code s) {
	if (p->quant_failed)
		return;
	p->quant_failed = 1;
	WARN("rocket: quant decode path failed (status %d, errno=%d), back to f16 weights", s, errno);
}

void rkt_quant_disable_prefill(rkt_priv *p, status_code s) {
	if (p->quant_prefill_failed)
		return;
	p->quant_prefill_failed = 1;
	WARN("rocket: quant prefill path failed (status %d, errno=%d), prefill on cpu", s, errno);
}

int rkt_quant_servable(const rkt_priv *p, const rkt_weight *w, int row0, int n, int m) {
	if (!w->quant || p->quant_failed || p->npu_failed || row0 != 0 || n != w->n)
		return 0;
	return m == 1 || !p->quant_prefill_failed;
}

static int quant_prefill_step(const rkt_weight *w) {
	if (w->k <= RKT_QUANT_HILO_MAX_K && w->quant->s_bias)
		return 1;
	int kbytes = w->k_pad * ((w->quant->bits + 7) / 8);
	int max	   = (CBUF_BANKS - 2) * CBUF_BANK_BYTES / kbytes;
	if (max > RKT_QUANT_PREFILL_TOKENS)
		max = RKT_QUANT_PREFILL_TOKENS;
	max &= ~7;
	return max < 8 ? 1 : max;
}

status_code rkt_quant_matmul(rkt_priv *p, rkt_weight *w, const float *x, float *y, int m) {
	rkt_weight *one	 = w;
	status_code s	 = OK;
	int			step = quant_prefill_step(w);
	pthread_mutex_lock(&p->lock);
	for (int t0 = 0; t0 < m && s == OK; t0 += step) {
		int	   tokens = m - t0 < step ? m - t0 : step;
		float *yo	  = y + (size_t)t0 * w->n;
		s			  = rkt_quant_run_many(p, &one, &yo, 1, x + (size_t)t0 * w->k, tokens);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

status_code rkt_quant_matmul_residual(rkt_priv *p, rkt_weight *w, const float *x,
									  const float *residual, float *y, int m) {
	rkt_weight *one	 = w;
	status_code s	 = OK;
	int			step = quant_prefill_step(w);
	pthread_mutex_lock(&p->lock);
	for (int t0 = 0; t0 < m && s == OK; t0 += step) {
		int			 tokens = m - t0 < step ? m - t0 : step;
		float		*yo		= y + (size_t)t0 * w->n;
		const float *res	= residual ? residual + (size_t)t0 * w->n : NULL;
		s = quant_run_inner(p, &one, &yo, 1, x + (size_t)t0 * w->k, tokens, NULL, NULL, res);
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

status_code rkt_quant_matmul_native(rkt_priv *p, rkt_weight *w, float *y, int m) {
	rkt_weight *one	 = w;
	status_code s	 = OK;
	int			step = quant_prefill_step(w);
	pthread_mutex_lock(&p->lock);
	for (int t0 = 0; t0 < m && s == OK; t0 += step) {
		int	   tokens = m - t0 < step ? m - t0 : step;
		float *yo	  = y + (size_t)t0 * w->n;
		p->quant_x16  = p->nat_act + (size_t)t0 * w->k;
		s			  = rkt_quant_run_many(p, &one, &yo, 1, NULL, tokens);
	}
	p->quant_x16 = NULL;
	pthread_mutex_unlock(&p->lock);
	return s;
}

static void quant_dequant_row(const rkt_weight *w, int row, float *dst) {
	const rkt_quant *q = w->quant;
	int				 c = 0;
	if (!q->cross_split) {
		while (c + 1 < RKT_MAX_CORES && q->core[c + 1].n > 0 && row >= q->core[c + 1].n0)
			c++;
	}
	int	   local  = q->cross_split ? row : row - q->core[c].n0;
	int	   nt	  = local / RKT_QUANT_NTILE;
	int	   col	  = local % RKT_QUANT_NTILE;
	int	   atom	  = 256 / q->bits;
	size_t stride = (size_t)4 * q->bits;
	for (int kt = 0; kt < q->n_ktiles; kt++) {
		const rkt_quant_core *wc = &q->core[c];
		if (q->cross_split)
			for (int cc = 0; cc < RKT_MAX_CORES; cc++)
				if (q->core[cc].n > 0 && kt >= q->core[cc].kt_lo && kt < q->core[cc].kt_hi)
					wc = &q->core[cc];
		int			   kl	 = quant_tile_len(w, q->group, kt);
		int			   k0	 = kt * q->group;
		const uint8_t *base	 = (const uint8_t *)wc->wt.map + wc->w_off[nt * q->n_ktiles + kt];
		float		   scale = q->s_w[(size_t)kt * q->n64 + row];
		float		   bias	 = q->s_bias ? q->s_bias[(size_t)kt * q->n64 + row] : 0.0f;
		for (int kb = 0; kb < kl; kb += 32) {
			const uint8_t *atom_row =
				base + (((size_t)(col / atom) * (kl / 32) + kb / 32) * atom + col % atom) * stride;
			for (int j = 0; j < 32 && k0 + kb + j < w->k; j++) {
				int v;
				if (q->bits == 8) {
					v = (int8_t)atom_row[j];
				} else {
					int nib = (j & 1) ? atom_row[j / 2] & 15 : atom_row[j / 2] >> 4;
					v		= nib >= 8 ? nib - 16 : nib;
				}
				dst[k0 + kb + j] = (float)v * scale + bias;
			}
		}
	}
}

static status_code quant_cpu_rows(void *arg, int lo, int hi) {
	const quant_cpu_job *j	 = arg;
	const rkt_weight	*w	 = j->w;
	float				*row = xmalloc((size_t)w->k * sizeof(float));
	for (int r = lo; r < hi; r++) {
		quant_dequant_row(w, j->row0 + r, row);
		for (int t = 0; t < j->m; t++) {
			const float *xt	 = j->x + (size_t)t * w->k;
			float		 acc = 0.0f;
			for (int i = 0; i < w->k; i++)
				acc += row[i] * xt[i];
			j->y[(size_t)t * j->n + r] = acc;
		}
	}
	xfree(row);
	return OK;
}

void rkt_quant_cpu_matmul(const rkt_weight *w, int row0, int n, const float *x, float *y, int m) {
	quant_cpu_job job = {.w = w, .x = x, .y = y, .row0 = row0, .n = n, .m = m};
	rkt_parallel_rows(n, quant_cpu_rows, &job);
}

int rkt_ensure_bo(rkt_priv *p, int core, size_t bytes, rkt_bo *bo) {
	if (bo->map && bo->size >= bytes)
		return 1;
	rkt_bo_destroy(&p->dev, bo);
	return rkt_bo_create(&p->dev, core, bytes, bo) == 0;
}

static int grow_slot_input(rkt_priv *p, slot_class cls, int core, size_t used, size_t bytes) {
	rkt_bo *in = &p->slots[p->bank][cls][core].in;
	if (in->map && in->size >= bytes)
		return 1;
	size_t size = in->size * 2 > bytes ? in->size * 2 : bytes;
	rkt_bo grown;
	if (rkt_bo_create(&p->dev, core, size, &grown))
		return 0;
	if (in->map)
		memcpy(grown.map, in->map, used < in->size ? used : in->size);
	rkt_bo_destroy(&p->dev, in);
	*in = grown;
	return 1;
}

static size_t align_queue(size_t v) {
	return (v + RKT_QUEUE_ALIGN - 1) & ~((size_t)RKT_QUEUE_ALIGN - 1);
}

static const rkt_part *core_part(const rkt_kchunk *kc, int core) {
	const rkt_part *pt = &kc->part[0];
	for (int c = 0; c < RKT_MAX_CORES; c++)
		if (kc->part[c].bo.map && kc->part[c].bo.core == core)
			pt = &kc->part[c];
	return pt;
}

static void reset_queue(rkt_priv *p) {
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		p->queue[c].n_tasks	  = 0;
		p->queue[c].out_bytes = 0;
	}
	p->in_len = 0;
}

static status_code drain_all_pending(rkt_priv *p);

static stream_entry *stream_lookup(rkt_stream_cache *sc, const stream_key *key) {
	const uint32_t *words = (const uint32_t *)key;
	uint32_t		h	  = 2166136261u;
	for (size_t i = 0; i < sizeof(*key) / sizeof(uint32_t); i++)
		h = (h ^ words[i]) * 16777619u;

	uint32_t idx = h & (RKT_STREAM_TABLE_SIZE - 1);
	while (sc->entries[idx].used && memcmp(&sc->entries[idx].key, key, sizeof(*key)))
		idx = (idx + 1) & (RKT_STREAM_TABLE_SIZE - 1);
	return &sc->entries[idx];
}

static status_code stage_streams(rkt_priv *p, int core, rkt_core_queue *q, const rkt_slot *sl) {
	rkt_stream_cache *sc = &p->streams[core];
	if (!sc->bo.map && rkt_bo_create(&p->dev, core, RKT_STREAM_POOL_BYTES, &sc->bo))
		return ERR_OUT_OF_MEMORY;

	size_t worst_bytes = (size_t)q->n_tasks * RKT_REGCMD_BYTES;
	if (sc->bytes_used + worst_bytes > sc->bo.size ||
		sc->n_entries + q->n_tasks > RKT_STREAM_MAX_ENTRIES) {
		status_code drained = drain_all_pending(p);
		if (drained != OK)
			return drained;
		memset(sc->entries, 0, sizeof(sc->entries));
		sc->bytes_used = 0;
		sc->n_entries  = 0;
	}

	for (int i = 0; i < q->n_tasks; i++) {
		rkt_task	   *t	= &q->tasks[i];
		const rkt_part *pt	= core_part(t->ctx.kc, core);
		stream_key		key = {
			.blk	= t->blk,
			.k_len	= t->ctx.kc->k_len,
			.rows	= t->job.rows,
			.in_dma = (uint32_t)(sl->in.dma_addr + t->in_off),
			.w_dma	= (uint32_t)(pt->bo.dma_addr + (size_t)(t->job.row_start - pt->row_start) *
													   t->ctx.kc->k_len * rkt_weight_esz(t->ctx.w)),
			.out_dma  = (uint32_t)(sl->out.dma_addr + t->out_off),
			.epi	  = (uint32_t)t->ctx.epi,
			.out16	  = t->ctx.y16 != NULL,
			.ew_dma	  = t->ctx.ew16 ? (uint32_t)(sl->in.dma_addr + t->ew_off) : 0,
			.native_a = t->ctx.native_a,
			.native_d = t->ctx.native_d,
		};
		if (t->ctx.epi_cap > 0.0f)
			memcpy(&key.epi_cap_bits, &t->ctx.epi_cap, sizeof(key.epi_cap_bits));
		stream_entry *e = stream_lookup(sc, &key);
		if (!e->used) {
			size_t	  offset = align_queue(sc->bytes_used);
			uint64_t *ops	 = (uint64_t *)((uint8_t *)sc->bo.map + offset);
			uint32_t  n_ops;
			if (key.native_d) {
				n_ops = (uint32_t)rkt_emit_matmul_f16_native_out16(
					ops, key.blk, key.k_len, key.rows, key.in_dma, key.w_dma, key.out_dma);
			} else if (key.ew_dma) {
				n_ops = (uint32_t)rkt_emit_matmul_f16_ewadd(ops, key.blk, key.k_len, key.rows,
															key.in_dma, key.w_dma, key.out_dma,
															key.ew_dma);
			} else if (key.out16) {
				n_ops = (uint32_t)rkt_emit_matmul_f16_out16(ops, key.blk, key.k_len, key.rows,
															key.in_dma, key.w_dma, key.out_dma, 2);
			} else if (key.epi) {
				rkt_lut_cfg cfg;
				rkt_lut_configure(&cfg, (rkt_lut_kind)key.epi);
				n_ops = (uint32_t)rkt_emit_matmul_f16_act_lut(
					ops, key.blk, key.k_len, key.rows, key.in_dma, key.w_dma, key.out_dma, &cfg,
					t->ctx.epi_cap > 0.0f ? (float)cfg.S / t->ctx.epi_cap : (float)cfg.S);
			} else {
				n_ops = (uint32_t)rkt_emit_matmul_fmt(ops, t->ctx.w->fmt, key.blk, key.k_len,
													  key.rows, key.in_dma, key.w_dma, key.out_dma);
			}
			if (!n_ops || n_ops > RKT_REGCMD_MAX_OPS)
				return ERR_INTERNAL;
			*e = (stream_entry){.key = key, .offset = (uint32_t)offset, .n_ops = n_ops, .used = 1};
			sc->bytes_used = offset + (size_t)n_ops * sizeof(uint64_t);
			sc->n_entries++;
			sc->dirty = 1;
		}
		t->n_ops	  = e->n_ops;
		t->regcmd_dma = (uint32_t)(sc->bo.dma_addr + e->offset);
	}
	if (!sc->dirty)
		return OK;
	sc->dirty = 0;
	return rkt_bo_flush(&p->dev, &sc->bo) ? ERR_IO : OK;
}

static status_code stage_core_queue(rkt_priv *p, int core) {
	rkt_core_queue *q = &p->queue[core];
	q->cls			  = p->queue_cls;
	rkt_slot *sl	  = &p->slots[p->bank][q->cls][core];
	if (!rkt_ensure_bo(p, core, q->out_bytes, &sl->out))
		return ERR_OUT_OF_MEMORY;
	status_code s = stage_streams(p, core, q, sl);
	if (s != OK)
		return s;
	return rkt_bo_flush(&p->dev, &sl->in) ? ERR_IO : OK;
}

static inline void collect_store(float *dst, float v, int accumulate) {
	if (accumulate)
		*dst += v;
	else
		*dst = v;
}

static inline float collect_at(const float *src_row, size_t group_stride, int nn) {
	return src_row[(size_t)(nn / RKT_OUT_C2_F32) * group_stride + nn % RKT_OUT_C2_F32];
}

static void collect_task_f16(const rkt_task *t, const uint16_t *om, int lo, int hi) {
	const block_ctx *b	   = &t->ctx;
	const job_desc	*j	   = &t->job;
	size_t			 plane = (size_t)t->blk * 8;
	int				 rows  = t->blk < b->m - b->m_done ? t->blk : b->m - b->m_done;
	for (int r = 0; r < rows; r++) {
		uint16_t *dst =
			b->y16 + (size_t)(b->m_done + r) * b->y16_stride + (j->row_start + lo - b->row0);
		int nn = lo;
		for (; nn < hi && nn % 8; nn++)
			dst[nn - lo] = om[(size_t)(nn / 8) * plane + (size_t)r * 8 + nn % 8];
		for (; nn + 8 <= hi; nn += 8)
			memcpy(dst + (nn - lo), om + (size_t)(nn / 8) * plane + (size_t)r * 8,
				   8 * sizeof(uint16_t));
		for (; nn < hi; nn++)
			dst[nn - lo] = om[(size_t)(nn / 8) * plane + (size_t)r * 8 + nn % 8];
	}
}

static void collect_task_native(const rkt_task *t, const uint16_t *om) {
	const block_ctx *b	  = &t->ctx;
	const job_desc	*j	  = &t->job;
	int				 m	  = b->m;
	int				 base = j->row_start - b->row0;
	for (int g = 0; g < j->rows; g += 8) {
		int n = j->rows - g < 8 ? j->rows - g : 8;
		for (int r = 0; r < m; r++)
			memcpy(b->y16 + ((size_t)((base + g) / 8) * (size_t)m + (size_t)r) * 8,
				   om + ((size_t)(g / 8) * (size_t)m + (size_t)r) * 8,
				   (size_t)n * sizeof(uint16_t));
	}
}

static status_code collect_task(const rkt_task *t, const float *om) {
	const block_ctx *b		   = &t->ctx;
	const job_desc	*j		   = &t->job;
	int				 blk	   = t->blk;
	float			 out_scale = 1.0f;
	if (b->epi) {
		rkt_lut_cfg cfg;
		rkt_lut_configure(&cfg, (rkt_lut_kind)b->epi);
		out_scale = (b->epi_cap > 0.0f ? b->epi_cap : 1.0f) / (float)cfg.F;
	}
	int lo = (b->row0 > j->row_start ? b->row0 : j->row_start) - j->row_start;
	int hi = (b->row0 + b->n < j->row_start + j->rows ? b->row0 + b->n : j->row_start + j->rows) -
			 j->row_start;
	if (hi <= lo)
		return OK;
	if (b->native_d) {
		collect_task_native(t, (const uint16_t *)om);
		return OK;
	}
	if (b->y16) {
		collect_task_f16(t, (const uint16_t *)om, lo, hi);
		return OK;
	}
	size_t group_stride = (size_t)blk * RKT_OUT_C2_F32;
	int	   rows			= blk < b->m - b->m_done ? blk : b->m - b->m_done;
	for (int r = 0; r < rows; r++) {
		int orow	   = b->m_done + r;
		int accumulate = b->accumulate;
		if (b->m_out && orow >= b->m_out) {
			orow -= b->m_out;
			accumulate = 1;
		}
		float		*dst	 = &b->y[(size_t)orow * b->n + (j->row_start + lo - b->row0)];
		const float *src_row = om + (size_t)r * RKT_OUT_C2_F32;
		int			 nn		 = lo;
		for (; nn < hi && nn % RKT_OUT_C2_F32; nn++)
			collect_store(dst + (nn - lo), collect_at(src_row, group_stride, nn) * out_scale,
						  accumulate);
		for (; nn + RKT_OUT_C2_F32 <= hi; nn += RKT_OUT_C2_F32) {
			float32x4_t v = vmulq_n_f32(
				vld1q_f32(src_row + (size_t)(nn / RKT_OUT_C2_F32) * group_stride), out_scale);
			float *d = dst + (nn - lo);
			vst1q_f32(d, accumulate ? vaddq_f32(vld1q_f32(d), v) : v);
		}
		for (; nn < hi; nn++)
			collect_store(dst + (nn - lo), collect_at(src_row, group_stride, nn) * out_scale,
						  accumulate);
	}
	return OK;
}

void rkt_npu_record_failure(rkt_priv *p) {
	if (++p->npu_consecutive_failures < RKT_NPU_MAX_CONSECUTIVE_FAILURES)
		return;
	p->npu_failed = 1;
	WARN("rocket: %d consecutive npu failures, npu disabled", p->npu_consecutive_failures);
}

static status_code collect_core(const collect_drain *d, int core) {
	const rkt_core_queue *q	 = &d->pd->queue[core];
	const rkt_slot		 *sl = &d->p->slots[d->bank][q->cls][core];
	for (int t = 0; t < q->n_tasks; t++) {
		status_code s = collect_task(
			&q->tasks[t], (const float *)((const uint8_t *)sl->out.map + q->tasks[t].out_off));
		if (s != OK)
			return s;
	}
	return OK;
}

static void collect_drain_chunk(int begin, int end, int tid, void *arg) {
	(void)tid;
	collect_drain *d = arg;
	for (int i = begin; i < end; i++) {
		status_code s = collect_core(d, d->pd->active[i]);
		if (s != OK)
			__atomic_store_n(&d->status, (int)s, __ATOMIC_RELAXED);
	}
}

static void ranges_add(rkt_pending_range *out, int *n, int cap, uintptr_t lo, size_t bytes) {
	if (!lo || !bytes)
		return;
	uintptr_t hi = lo + bytes;
	int		  merged;
	do {
		merged = 0;
		for (int i = 0; i < *n; i++) {
			rkt_pending_range *r = &out[i];
			if (lo > r->hi || r->lo > hi)
				continue;
			if (r->lo < lo)
				lo = r->lo;
			if (r->hi > hi)
				hi = r->hi;
			out[i] = out[--*n];
			merged = 1;
			break;
		}
	} while (merged);
	if (*n < cap)
		out[(*n)++] = (rkt_pending_range){.lo = lo, .hi = hi};
}

static void ranges_add_task(rkt_pending_range *out, int *n, int cap, const rkt_task *t) {
	const block_ctx *b = &t->ctx;
	if (b->y)
		ranges_add(out, n, cap, (uintptr_t)b->y, (size_t)b->m * (size_t)b->n * sizeof(float));
	if (b->y16)
		ranges_add(out, n, cap, (uintptr_t)b->y16,
				   (size_t)b->m * (size_t)b->y16_stride * sizeof(uint16_t));
}

static void pending_add_task(rkt_pending *pd, const rkt_task *t) {
	ranges_add_task(pd->out, &pd->n_out, (int)ARRAY_LEN(pd->out), t);
}

static int ranges_match(const rkt_pending_range *out, int n, uintptr_t u) {
	for (int i = 0; i < n; i++)
		if (u >= out[i].lo && u < out[i].hi)
			return 1;
	return 0;
}

void rkt_queue_settle_ptr(void *ptr) {
	rkt_priv *p = rkt_pending_owner;
	if (!p || !ptr)
		return;
	uintptr_t u = (uintptr_t)ptr;
	for (int bank = 0; bank < RKT_QUEUE_BANKS; bank++) {
		const rkt_pending *pd = &p->pending[bank];
		if (pd->valid && ranges_match(pd->out, pd->n_out, u)) {
			rkt_queue_sync(p);
			return;
		}
	}
}

static status_code collect_pending(const rkt_priv *p, const rkt_pending *pd, int bank) {
	collect_drain d			  = {.p = p, .pd = pd, .bank = bank, .status = OK};
	size_t		  total_bytes = 0;
	for (int i = 0; i < pd->n_active; i++)
		total_bytes += pd->queue[pd->active[i]].out_bytes;
	int min_items = total_bytes >= RKT_COLLECT_PAR_MIN_BYTES ? 1 : pd->n_active + 1;
	tpool_parallel_for(tpool_fetch_pool(), pd->n_active, min_items, collect_drain_chunk, &d);
	return (status_code)d.status;
}

static status_code drain_bank(rkt_priv *p, int bank) {
	rkt_pending *pd = &p->pending[bank];
	if (!pd->valid)
		return OK;
	pd->valid	  = 0;
	status_code s = OK;
	for (int i = 0; i < pd->n_active; i++) {
		int c	= pd->active[i];
		int err = rkt_bo_wait(&p->dev, &p->slots[bank][pd->queue[c].cls][c].out);
		if (err && s == OK) {
			ERROR("rocket: wait on core %d failed: %s", c, strerror(-err));
			s = ERR_COMPUTE_FAIL;
		}
	}
	if (s != OK)
		return s;
	return collect_pending(p, pd, bank);
}

static status_code drain_all_pending(rkt_priv *p) {
	status_code s = OK;
	for (int bank = 0; bank < RKT_QUEUE_BANKS; bank++) {
		status_code bs = drain_bank(p, (p->bank + 1 + bank) % RKT_QUEUE_BANKS);
		if (s == OK)
			s = bs;
	}
	if (!p->pending[0].valid && !p->pending[1].valid && rkt_pending_owner == p)
		rkt_pending_owner = NULL;
	return s;
}

void rkt_queue_abort(rkt_priv *p) {
	drain_all_pending(p);
	reset_queue(p);
}

static void submit_core_queue(void *arg) {
	core_submit			 *job = arg;
	rkt_priv			 *p	  = job->p;
	const rkt_core_queue *q	  = &p->queue[job->core];
	const rkt_slot		 *sl  = &p->slots[job->bank][q->cls][job->core];
	uint32_t			  n_ops[RKT_MAX_TASKS];
	uint32_t			  regcmd_dma[RKT_MAX_TASKS];
	for (int t = 0; t < q->n_tasks; t++) {
		n_ops[t]	  = q->tasks[t].n_ops;
		regcmd_dma[t] = q->tasks[t].regcmd_dma;
	}
	const rkt_bo *in[2]	 = {&sl->in, &p->streams[job->core].bo};
	const rkt_bo *out[1] = {&sl->out};
	job->err = rkt_submit_bos(&p->dev, job->core, regcmd_dma, n_ops, q->n_tasks, in, 2, out, 1);
	if (job->err)
		ERROR("rocket: submit on core %d failed (%d tasks, cls %d): %s", job->core, q->n_tasks,
			  q->cls, strerror(-job->err));
}

static status_code submit_queue(rkt_priv *p, int overlap) {
	int active[RKT_MAX_CORES] = {0};
	int n_active			  = 0;
	for (int c = 0; c < RKT_MAX_CORES; c++)
		if (p->queue[c].n_tasks)
			active[n_active++] = c;
	if (n_active == 0) {
		status_code s = drain_all_pending(p);
		reset_queue(p);
		return s;
	}

	status_code s = OK;
	for (int i = 0; i < n_active && s == OK; i++)
		s = stage_core_queue(p, active[i]);

	int			 bank = p->bank;
	rkt_pending *pd	  = &p->pending[bank];
	core_submit	 jobs[RKT_MAX_CORES];
	int			 submitted = 0;
	if (s == OK) {
		for (int i = 0; i < n_active; i++)
			jobs[i] = (core_submit){.p = p, .bank = bank, .core = active[i]};
		for (int i = 0; i < n_active; i++)
			submit_core_queue(&jobs[i]);
		for (int i = 0; i < n_active; i++)
			if (jobs[i].err)
				s = ERR_COMPUTE_FAIL;
		submitted = n_active;
	}
	pd->valid	 = submitted > 0;
	pd->bank	 = bank;
	pd->n_active = submitted;
	pd->n_out	 = 0;
	for (int i = 0; i < submitted; i++) {
		int					  c	  = active[i];
		const rkt_core_queue *src = &p->queue[c];
		rkt_core_queue		 *dst = &pd->queue[c];
		pd->active[i]			  = c;
		dst->cls				  = src->cls;
		dst->n_tasks			  = src->n_tasks;
		dst->out_bytes			  = src->out_bytes;
		memcpy(dst->tasks, src->tasks, (size_t)src->n_tasks * sizeof(src->tasks[0]));
		for (int t = 0; t < src->n_tasks; t++)
			pending_add_task(pd, &src->tasks[t]);
	}
	if (submitted > 0)
		rkt_pending_owner = p;
	reset_queue(p);

	status_code older = drain_bank(p, (bank + 1) % RKT_QUEUE_BANKS);
	if (s == OK)
		s = older;
	if (s != OK || !overlap) {
		status_code mine = drain_bank(p, bank);
		if (s == OK)
			s = mine;
	} else {
		p->bank = (bank + 1) % RKT_QUEUE_BANKS;
	}
	return s;
}

static status_code queue_submit(rkt_priv *p, int overlap) {
	status_code s = submit_queue(p, overlap);
	if (s == OK)
		p->npu_consecutive_failures = 0;
	return s;
}

status_code rkt_queue_flush(rkt_priv *p) {
	return queue_submit(p, 0);
}

status_code rkt_queue_flush_async(rkt_priv *p) {
	return queue_submit(p, 1);
}

status_code rkt_queue_sync(rkt_priv *p) {
	for (int c = 0; c < RKT_MAX_CORES; c++)
		if (p->queue[c].n_tasks)
			return rkt_queue_flush(p);
	return drain_all_pending(p);
}

static int job_max_rows(int k_len, int esz) {
	int rows = (int)(RKT_MAX_JOB_WEIGHT_BYTES / ((size_t)k_len * esz));
	rows	 = rows & ~(RKT_N_ALIGN - 1);
	if (rows < RKT_N_ALIGN)
		return RKT_N_ALIGN;
	return rows < RKT_MAX_N_CHUNK ? rows : RKT_MAX_N_CHUNK;
}

static int plan_jobs(const block_ctx *b, int lo, int hi, int round, job_desc *jobs) {
	int n_jobs	 = 0;
	int max_rows = job_max_rows(b->kc->k_len, rkt_weight_esz(b->w));
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		const rkt_part *pt = &b->kc->part[c];
		if (!pt->bo.map)
			continue;
		int a	  = lo > pt->row_start ? lo : pt->row_start;
		int e	  = hi < pt->row_start + pt->row_count ? hi : pt->row_start + pt->row_count;
		int start = a + round * max_rows;
		if (start >= e)
			continue;
		int rows	   = e - start < max_rows ? e - start : max_rows;
		jobs[n_jobs++] = (job_desc){.core = c, .row_start = start, .rows = rows};
	}
	return n_jobs;
}

static status_code stage_ew_operand(rkt_priv *p, slot_class cls, const block_ctx *b, int blk,
									const job_desc *job, size_t *off) {
	if (blk != 1 || job->rows % RKT_EW_SURFACE_CHANNELS || job->rows > RKT_MAX_N_CHUNK)
		return ERR_UNSUPPORTED;
	size_t bytes =
		(size_t)(job->rows / RKT_EW_SURFACE_CHANNELS) * RKT_EW_SURFACE_SLOTS * sizeof(uint16_t);
	size_t at = align_queue(p->in_len);
	if (!grow_slot_input(p, cls, job->core, at, at + bytes))
		return ERR_OUT_OF_MEMORY;
	uint16_t residual[RKT_MAX_N_CHUNK];
	for (int channel = 0; channel < job->rows; channel++) {
		int col			  = job->row_start + channel - b->row0;
		residual[channel] = col >= 0 && col < b->n ? b->ew16[col] : 0;
	}
	rkt_pack_ew_operand((uint16_t *)((uint8_t *)p->slots[p->bank][cls][job->core].in.map + at),
						residual, 1, job->rows);
	p->in_len = at + bytes;
	*off	  = at;
	return OK;
}

static status_code queue_block(rkt_priv *p, const block_ctx *b, int blk, const void *x_block) {
	int lo = b->row0 & ~(RKT_N_ALIGN - 1);
	int hi = (b->row0 + b->n + RKT_N_ALIGN - 1) & ~(RKT_N_ALIGN - 1);
	if (hi > b->w->n_pad)
		hi = b->w->n_pad;

	size_t	   in_bytes = (size_t)blk * b->kc->k_len * (b->native_a ? 2 : rkt_weight_esz(b->w));
	slot_class cls		= blk > 1 ? SLOT_BATCH : SLOT_DECODE;
	size_t	   in_off	= 0;
	int		   staged	= 0;
	uint8_t	   written[RKT_MAX_CORES] = {0};
	job_desc   jobs[RKT_MAX_CORES];
	for (int round = 0;; round++) {
		int n_jobs = plan_jobs(b, lo, hi, round, jobs);
		if (n_jobs == 0)
			return OK;
		for (int i = 0; i < n_jobs; i++) {
			rkt_core_queue *q = &p->queue[jobs[i].core];
			if (q->n_tasks == RKT_MAX_TASKS || (p->in_len && p->queue_cls != cls) ||
				(!staged && p->in_len && p->in_len + in_bytes > RKT_QUEUE_ARENA_CAP)) {
				status_code s = submit_queue(p, 1);
				if (s != OK)
					return s;
				staged = 0;
				memset(written, 0, sizeof(written));
			}
			if (!staged) {
				in_off		 = align_queue(p->in_len);
				p->in_len	 = in_off + in_bytes;
				p->queue_cls = cls;
				staged		 = 1;
			}
			if (!written[jobs[i].core]) {
				if (!grow_slot_input(p, cls, jobs[i].core, in_off, p->in_len))
					return ERR_OUT_OF_MEMORY;
				uint8_t *dst = (uint8_t *)p->slots[p->bank][cls][jobs[i].core].in.map + in_off;
				if (b->native_a)
					memcpy(dst, x_block, (size_t)blk * b->kc->k_len * 2);
				else
					rkt_tile_input_esz(dst, x_block, blk, b->kc->k_len, rkt_weight_esz(b->w));
				written[jobs[i].core] = 1;
			}
			size_t ew_off = 0;
			if (b->ew16) {
				status_code s = stage_ew_operand(p, cls, b, blk, &jobs[i], &ew_off);
				if (s != OK)
					return s;
			}
			q->tasks[q->n_tasks++] = (rkt_task){
				.ctx	 = *b,
				.blk	 = blk,
				.job	 = jobs[i],
				.in_off	 = in_off,
				.out_off = q->out_bytes,
				.ew_off	 = ew_off,
			};
			int out_rows = jobs[i].rows;
			if (b->native_d) {
				out_rows = (out_rows + 31) & ~31;
				if (out_rows < 32)
					out_rows = 32;
			}
			q->out_bytes += align_queue((size_t)blk * out_rows *
										(b->native_d || b->y16 ? sizeof(uint16_t) : sizeof(float)));
		}
	}
}

int rkt_next_block_rows(int remaining, int max_rows) {
	if (remaining < 4)
		return 1;
	int blk = remaining / 4 * 4;
	return blk > max_rows ? max_rows : blk;
}

static const uint8_t *chunk_input(rkt_priv *p, const rkt_kchunk *kc, int k, int m, int esz,
								  int *stride_ok) {
	*stride_ok			= 1;
	const uint8_t *base = (const uint8_t *)(p->x_src ? p->x_src : p->x16);
	if (p->attn_native_a)
		return (const uint8_t *)(p->x_src + (size_t)(kc->k_off / 8) * (size_t)m * 8);
	if (kc->k_len == k)
		return base;
	if (!rkt_ensure_capacity((void **)&p->x_chunk, &p->x_chunk_cap, (size_t)m * kc->k_len * esz / 2,
							 sizeof(uint16_t))) {
		*stride_ok = 0;
		return NULL;
	}
	for (int r = 0; r < m; r++)
		memcpy((uint8_t *)p->x_chunk + (size_t)r * kc->k_len * esz,
			   base + ((size_t)r * k + kc->k_off) * esz, (size_t)kc->k_len * esz);
	return (const uint8_t *)p->x_chunk;
}

static status_code enqueue_kchunks(rkt_priv *p, const rkt_weight *w, int row0, int n, float *y,
								   int m, int k_used) {
	int esz = rkt_weight_esz(w);
	for (int ci = 0; ci < w->n_kchunks; ci++) {
		const rkt_kchunk *kc = &w->kchunks[ci];
		if (kc->k_off >= k_used)
			break;
		int			   ok;
		const uint8_t *xc = chunk_input(p, kc, w->k_pad, m, esz, &ok);
		if (!ok)
			return ERR_OUT_OF_MEMORY;

		block_ctx b		   = {.w		  = w,
							  .kc		  = kc,
							  .row0		  = row0,
							  .n		  = n,
							  .m		  = m,
							  .y		  = y,
							  .accumulate = ci > 0,
							  .epi		  = p->epi_kind,
							  .epi_cap	  = p->epi_cap,
							  .native_a	  = p->attn_native_a,
							  .native_d	  = p->attn_native_d,
							  .y16		  = p->out16_dst,
							  .y16_stride = p->out16_stride,
							  .ew16		  = ci == 0 ? p->ew_res16 : NULL,
							  .m_out	  = p->split_rows};
		int		  max_rows = rkt_max_batch_rows(kc->k_len, esz);
		for (int done = 0; done < m;) {
			int			remaining = m - done;
			int			blk		  = rkt_next_block_rows(remaining, max_rows);
			const void *src		  = xc + (size_t)done * kc->k_len * esz;
			uint8_t	   *padded	  = NULL;
			if (blk == 1 && remaining > 1) {
				size_t row_bytes = (size_t)kc->k_len * esz;
				blk				 = 4;
				if (!rkt_ensure_capacity((void **)&p->pad_scratch, &p->pad_scratch_cap,
										 4 * row_bytes, 1))
					return ERR_OUT_OF_MEMORY;
				padded = p->pad_scratch;
				memset(padded, 0, 4 * row_bytes);
				memcpy(padded, src, (size_t)remaining * row_bytes);
				src = padded;
			}
			b.m_done	  = done;
			status_code s = queue_block(p, &b, blk, src);
			if (s != OK)
				return s;
			done += blk;
		}
	}
	return OK;
}

static status_code enqueue_fold(rkt_priv *p, const rkt_weight *w, const rkt_kchunk *fold_kc,
								int row0, int n, float *y, int m) {
	if (!rkt_ensure_capacity((void **)&p->x_chunk, &p->x_chunk_cap, (size_t)m * RKT_FOLD_K_LEN,
							 sizeof(uint16_t)))
		return ERR_OUT_OF_MEMORY;
	memset(p->x_chunk, 0, (size_t)m * RKT_FOLD_K_LEN * sizeof(uint16_t));
	p->x_chunk[0] = 0x3C00u;
	p->x_chunk[1] = 0x3C00u;

	block_ctx fb = {.w			= w,
					.kc			= fold_kc,
					.row0		= row0,
					.n			= n,
					.m			= m,
					.y			= y,
					.accumulate = 1,
					.m_out		= p->split_rows};
	for (int done = 0; done < m;) {
		int blk		  = rkt_next_block_rows(m - done, RKT_TILE_ROWS);
		fb.m_done	  = done;
		status_code s = queue_block(p, &fb, blk, p->x_chunk + (size_t)done * RKT_FOLD_K_LEN);
		if (s != OK)
			return s;
		done += blk;
	}
	return OK;
}

static status_code dense_matmul_fold(rkt_priv *p, const rkt_weight *w, int row0, int n, float *y,
									 int m) {
	rkt_kchunk fold_kc = {
		.k_off = w->k,
		.k_len = RKT_FOLD_K_LEN,
	};
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		fold_kc.part[c]	   = w->kchunks[0].part[c];
		fold_kc.part[c].bo = w->kchunks[0].fold_bo[c];
	}

	status_code s = enqueue_kchunks(p, w, row0, n, y, m, w->k_pad);
	if (s == OK)
		s = enqueue_fold(p, w, &fold_kc, row0, n, y, m);
	if (s == OK)
		return rkt_queue_flush(p);
	rkt_queue_abort(p);
	return s;
}

static void convert_activation_row(rkt_float_fmt fmt, uint8_t *dst, const float *src, int k) {
	if (fmt == RKT_FMT_F16)
		rkt_convert_to_f16((uint16_t *)dst, src, (size_t)k);
	else if (fmt == RKT_FMT_BF16)
		rkt_convert_to_bf16((uint16_t *)dst, src, (size_t)k);
	else
		memcpy(dst, src, (size_t)k * sizeof(float));
}

static const float *ref_q8k_activation(rkt_priv *p, const rkt_weight *w, const float *x, int m) {
	if (w->quant || !w->has_lo || w->k > RKT_QUANT_HILO_MAX_K ||
		ref_activation_class(w->src_type) != QUANT_ACT_Q8_K)
		return x;
	size_t elems = (size_t)m * (size_t)w->k;
	if (!rkt_ensure_capacity((void **)&p->ref_act, &p->ref_act_cap, elems, sizeof(float)))
		return NULL;
	for (int r = 0; r < m; r++) {
		const float *src = x + (size_t)r * w->k;
		float		*dst = p->ref_act + (size_t)r * w->k;
		for (int b = 0; b < w->k; b += 256) {
			int	  n	   = w->k - b < 256 ? w->k - b : 256;
			float amax = 0.0f, max = 0.0f;
			for (int j = 0; j < n; j++) {
				float v	 = src[b + j];
				float ax = fabsf(v);
				if (ax > amax) {
					amax = ax;
					max	 = v;
				}
			}
			if (amax == 0.0f) {
				memset(dst + b, 0, (size_t)n * sizeof(float));
				continue;
			}
			float iscale = -127.0f / max;
			float d		 = -max / 127.0f;
			for (int j = 0; j < n; j++) {
				int q	   = (int)roundf(iscale * src[b + j]);
				q		   = q > 127 ? 127 : q < -127 ? -127 : q;
				dst[b + j] = (float)q * d;
			}
		}
	}
	return p->ref_act;
}

status_code rkt_dense_matmul_enqueue_k(rkt_priv *p, const rkt_weight *w, int row0, int n,
									   const float *x, float *y, int m, int k_used) {
	x = ref_q8k_activation(p, w, x, m);
	if (!x)
		return ERR_OUT_OF_MEMORY;
	int esz	   = rkt_weight_esz(w);
	int split  = !p->no_split && w->fmt == RKT_FMT_F16 &&
				 (m <= RKT_SPLIT_MAX_ROWS || p->force_split) && !p->out16_dst && !p->epi_kind &&
				 !p->ew_res16 && !p->x_src;
	int m_rows = split ? 2 * m : m;
	if (!rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)m_rows * w->k_pad * esz / 2,
							 sizeof(uint16_t)))
		return ERR_OUT_OF_MEMORY;
	for (int r = 0; r < m; r++) {
		uint8_t *dst = (uint8_t *)p->x16 + (size_t)r * w->k_pad * esz;
		convert_activation_row(w->fmt, dst, x + (size_t)r * w->k, k_used);
		memset(dst + (size_t)k_used * esz, 0, (size_t)(w->k_pad - k_used) * esz);
	}
	if (split)
		for (int r = 0; r < m; r++) {
			const uint16_t *hi = p->x16 + (size_t)r * w->k_pad;
			uint16_t	   *lo = p->x16 + (size_t)(m + r) * w->k_pad;
			rkt_convert_to_f16_residual(lo, hi, x + (size_t)r * w->k, (size_t)k_used);
			memset(lo + k_used, 0, (size_t)(w->k_pad - k_used) * sizeof(uint16_t));
		}
	p->split_rows = split ? m : 0;
	status_code s = enqueue_kchunks(p, w, row0, n, y, m_rows, k_used);
	p->split_rows = 0;
	return s;
}

status_code rkt_dense_matmul_f16_a(rkt_priv *p, const rkt_weight *w, int row0, int n,
								   const uint16_t *a16, float *y, int m, int k_used) {
	p->split_rows = 0;
	p->x_src	  = a16;
	status_code s = enqueue_kchunks(p, w, row0, n, y, m, k_used);
	p->x_src	  = NULL;
	if (s == OK)
		return rkt_queue_flush(p);
	rkt_queue_abort(p);
	return s;
}

status_code rkt_dense_matmul_enqueue(rkt_priv *p, const rkt_weight *w, int row0, int n,
									 const float *x, float *y, int m) {
	return rkt_dense_matmul_enqueue_k(p, w, row0, n, x, y, m, w->k);
}

status_code rkt_dense_matmul_enqueue_f16(rkt_priv *p, const rkt_weight *w, int row0, int n,
										 const float *x, uint16_t *y16, int y16_stride, int m) {
	p->out16_dst	= y16;
	p->out16_stride = y16_stride;
	status_code s	= rkt_dense_matmul_enqueue(p, w, row0, n, x, NULL, m);
	p->out16_dst	= NULL;
	return s;
}

static status_code dense_matmul_native_ab(rkt_priv *p, const rkt_weight *w, int row0, int n,
										  const uint16_t *a16, uint16_t *y16, int m, int k_used,
										  int max_rows) {
	if (!w || m < 4 || (m & 3) || m > max_rows)
		return ERR_UNSUPPORTED;
	p->split_rows	 = 0;
	p->epi_kind		 = 0;
	p->epi_cap		 = 0.0f;
	p->ew_res16		 = NULL;
	p->x_src		 = a16;
	p->out16_dst	 = y16;
	p->attn_native_a = 1;
	p->attn_native_d = 1;
	status_code s	 = enqueue_kchunks(p, w, row0, n, NULL, m, k_used);
	p->x_src		 = NULL;
	p->out16_dst	 = NULL;
	p->attn_native_a = 0;
	p->attn_native_d = 0;
	if (s != OK)
		rkt_queue_abort(p);
	return s;
}

status_code rkt_dense_matmul_native_qk(rkt_priv *p, const rkt_weight *w, int row0, int n,
									   const uint16_t *a16, uint16_t *y16, int m) {
	if (!w || w->n_kchunks != 1 || w->k_pad != w->k)
		return ERR_UNSUPPORTED;
	return dense_matmul_native_ab(p, w, row0, n, a16, y16, m, w->k, rkt_max_batch_rows(w->k, 2));
}

status_code rkt_dense_matmul_native_pv(rkt_priv *p, const rkt_weight *w, int row0, int n,
									   const uint16_t *a16, uint16_t *y16, int m, int k_used) {
	if (!w || w->n_kchunks < 1)
		return ERR_UNSUPPORTED;
	return dense_matmul_native_ab(p, w, row0, n, a16, y16, m, k_used,
								  rkt_max_batch_rows(w->kchunks[0].k_len, 2));
}

status_code rkt_dense_matmul_native(rkt_priv *p, const rkt_weight *w, int row0, int n, float *y,
									int m) {
	if (w->k == w->k_pad) {
		p->x_src = p->nat_act;
	} else {
		if (!rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)m * w->k_pad,
								 sizeof(uint16_t)))
			return ERR_OUT_OF_MEMORY;
		for (int r = 0; r < m; r++) {
			uint16_t *dst = p->x16 + (size_t)r * w->k_pad;
			memcpy(dst, p->nat_act + (size_t)r * w->k, (size_t)w->k * sizeof(uint16_t));
			memset(dst + w->k, 0, (size_t)(w->k_pad - w->k) * sizeof(uint16_t));
		}
	}
	status_code s = enqueue_kchunks(p, w, row0, n, y, m, w->k_pad);
	p->x_src	  = NULL;
	if (s == OK)
		return rkt_queue_flush(p);
	rkt_queue_abort(p);
	return s;
}

status_code rkt_dense_matmul(rkt_priv *p, const rkt_weight *w, int row0, int n, const float *x,
							 float *y, int m) {
	status_code s = rkt_dense_matmul_enqueue(p, w, row0, n, x, y, m);
	if (s == OK)
		return rkt_queue_flush(p);
	rkt_queue_abort(p);
	return s;
}

static float tiled_weight_at(const rkt_weight *w, const rkt_part *pt, int k_len, int row, int col) {
	int	   esz	 = rkt_weight_esz(w);
	int	   cols	 = RKT_TILE_COLS * 2 / esz;
	int	   local = row - pt->row_start;
	size_t tile	 = ((size_t)(local / RKT_TILE_ROWS) * (k_len / cols) + (size_t)(col / cols)) *
				   (RKT_TILE_ROWS * cols);
	size_t index = tile + (size_t)(local % RKT_TILE_ROWS) * cols + (size_t)(col % cols);
	if (esz == 4) {
		float v;
		memcpy(&v, (const uint8_t *)pt->bo.map + index * sizeof(float), sizeof(v));
		return v;
	}
	uint16_t bits = ((const uint16_t *)pt->bo.map)[index];
	return w->fmt == RKT_FMT_BF16 ? bf16_bits_to_f32(bits) : f16_bits_to_f32(bits);
}

static float round_activation(rkt_float_fmt fmt, float v) {
	if (fmt == RKT_FMT_F16)
		return f16_bits_to_f32(f32_to_f16_bits(v));
	if (fmt == RKT_FMT_BF16)
		return bf16_bits_to_f32(f32_to_bf16_bits(v));
	return v;
}

status_code rkt_weight_row_f32(const rkt_weight *w, int row, float *dst) {
	if (!w || w->magic != RKT_WEIGHT_MAGIC || row < 0 || row >= w->n)
		return ERR_INVALID_ARG;
	if (w->lookup_source) {
		if (!w->host_source)
			return ERR_UNSUPPORTED;
		return rkt_source_row_f32(backend_host(), w->src_type, w->host_source, row, w->k, dst);
	}
	if (w->quant) {
		quant_dequant_row(w, row, dst);
		return OK;
	}
	if (w->host_copy) {
		backend		  *host = backend_host();
		const uint8_t *src	= (const uint8_t *)w->host_source + (size_t)row * w->src_row_bytes;
		if (!host || !host->dequant_row)
			return ERR_UNSUPPORTED;
		return host->dequant_row(host, w->src_type, src, w->k, dst);
	}
	memset(dst, 0, (size_t)w->k * sizeof(float));
	for (int ci = 0; ci < w->n_kchunks; ci++) {
		const rkt_kchunk *kc = &w->kchunks[ci];
		const rkt_part	 *pt = rkt_part_for_row(kc, row);
		if (!pt)
			return ERR_INTERNAL;
		int col = kc->k_off;
		int end = kc->k_off + kc->k_len;
		if (end > w->k)
			end = w->k;
		for (; col < end; col++)
			dst[col] += tiled_weight_at(w, pt, kc->k_len, row, col - kc->k_off);
	}
	return OK;
}

static void tiled_matmul_cpu(const rkt_weight *w, int row0, int n, const float *x, float *y,
							 int m) {
	for (int r = 0; r < m; r++) {
		for (int j = 0; j < n; j++) {
			float acc = 0.0f;
			for (int ci = 0; ci < w->n_kchunks; ci++) {
				const rkt_kchunk *kc = &w->kchunks[ci];
				const rkt_part	 *pt = rkt_part_for_row(kc, row0 + j);
				for (int c = 0; c < kc->k_len; c++) {
					int col = kc->k_off + c;
					if (col >= w->k)
						break;
					acc += tiled_weight_at(w, pt, kc->k_len, row0 + j, c) *
						   round_activation(w->fmt, x[(size_t)r * w->k + col]);
				}
			}
			y[(size_t)r * n + j] = acc;
		}
	}
}

static status_code host_matmul(const rkt_weight *w, int row0, int n, const buffer *x, buffer *y,
							   int m) {
	backend *host = backend_host();
	size_t	 off  = (size_t)row0 * w->src_row_bytes;
	buffer	 wv	  = *w->host_copy;
	wv.offset += off;
	buffer xv = buffer_host_view(host, rkt_ptr(x), (size_t)m * w->k * sizeof(float));
	buffer yv = buffer_host_view(host, rkt_ptr(y), (size_t)m * n * sizeof(float));
	return host->matmul_batch(host, &wv, w->src_type, &xv, &yv, n, w->k, m);
}

static status_code host_scratch_matmul(const buffer *wbuf, uint32_t w_type, const buffer *x,
									   buffer *y, int n, int k, int m) {
	backend *host = backend_host();
	if (!host || !host->matmul_batch)
		return ERR_UNSUPPORTED;
	size_t row_bytes = ggml_row_size(w_type, (size_t)k);
	buffer wv		 = buffer_host_view(host, rkt_ptr_raw(wbuf), (size_t)n * row_bytes);
	buffer xv		 = buffer_host_view(host, rkt_ptr(x), (size_t)m * k * sizeof(float));
	buffer yv		 = buffer_host_view(host, rkt_ptr(y), (size_t)m * n * sizeof(float));
	return host->matmul_batch(host, &wv, w_type, &xv, &yv, n, k, m);
}

status_code rkt_matmul_batch(backend *self, const buffer *wbuf, uint32_t w_type, const buffer *x,
							 buffer *y, int n, int k, int m) {
	rkt_priv *p = self->priv;
	rkt_log_pipeline_usage(p);
	if (wbuf->host_ptr) {
		ensure_sync(self);
		return host_scratch_matmul(wbuf, w_type, x, y, n, k, m);
	}
	rkt_weight *w = wbuf->handle;
	if (!w || w->magic != RKT_WEIGHT_MAGIC) {
		ERROR("rocket: matmul weight is not a rocket weight (owner=%s)",
			  wbuf->owner ? wbuf->owner->name : "none");
		return ERR_INVALID_ARG;
	}
	if (w->lookup_only) {
		status_code ms = rkt_weight_materialize(p, w);
		if (ms != OK)
			return ms;
	}
	if (w->k != k || wbuf->offset % w->src_row_bytes != 0) {
		ERROR("rocket: matmul shape mismatch (k=%d weight k=%d offset=%zu row_bytes=%zu)", k, w->k,
			  (size_t)wbuf->offset, (size_t)w->src_row_bytes);
		return ERR_INVALID_ARG;
	}
	int row0 = (int)(wbuf->offset / w->src_row_bytes);
	if (row0 + n > w->n) {
		ERROR("rocket: matmul rows out of range (row0=%d n=%d weight n=%d)", row0, n, w->n);
		return ERR_INVALID_ARG;
	}
	if (rkt_quant_servable(p, w, row0, n, m)) {
		if (rkt_native_pending(p, x, k, m)) {
			status_code ns = rkt_quant_matmul_native(p, w, rkt_ptr(y), m);
			if (ns == OK) {
				rkt_native_release(p);
				return OK;
			}
			rkt_native_settle();
		}
		status_code s4 = rkt_quant_matmul(p, w, rkt_ptr(x), rkt_ptr(y), m);
		if (s4 == OK)
			return OK;
		if (m == 1)
			rkt_quant_disable(p, s4);
		else
			rkt_quant_disable_prefill(p, s4);
	}
	if (!w->n_kchunks && w->quant) {
		rkt_quant_cpu_matmul(w, row0, n, rkt_ptr(x), rkt_ptr(y), m);
		return OK;
	}
	if (w->fused_parent) {
		row0 += w->fused_row0;
		w = w->fused_parent;
	}

	if (rkt_native_matches(p, x, w, k, m)) {
		pthread_mutex_lock(&p->lock);
		status_code ns = rkt_dense_matmul_native(p, w, row0, n, rkt_ptr(y), m);
		pthread_mutex_unlock(&p->lock);
		if (ns == OK) {
			rkt_native_release(p);
			return OK;
		}
		rkt_native_settle();
	}

	const float *xf = rkt_ptr(x);
	float		*yf = rkt_ptr(y);
	if (w->host_copy) {
		ensure_sync(self);
		return host_matmul(w, row0, n, x, y, m);
	}

	pthread_mutex_lock(&p->lock);
	status_code s = p->npu_failed ? ERR_COMPUTE_FAIL : rkt_dense_matmul(p, w, row0, n, xf, yf, m);
	if (s != OK && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu matmul failed (n=%d k=%d m=%d status=%d, errno=%d), using "
			 "cpu on "
			 "tiled weights",
			 n, k, m, s, errno);
	}
	if (s != OK) {
		tiled_matmul_cpu(w, row0, n, xf, yf, m);
		s = OK;
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

status_code rkt_matmul(backend *self, const buffer *w, uint32_t w_type, const buffer *x, buffer *y,
					   int n, int k) {
	return rkt_matmul_batch(self, w, w_type, x, y, n, k, 1);
}

static void copy_weight_row(const rkt_part *sp, int s_row, const rkt_part *dp, int d_row,
							int k_len) {
	int				n_kpg	= k_len / RKT_TILE_COLS;
	int				s_local = s_row - sp->row_start;
	int				d_local = d_row - dp->row_start;
	const uint16_t *src		= sp->bo.map;
	uint16_t	   *dst		= dp->bo.map;
	for (int kpg = 0; kpg < n_kpg; kpg++) {
		size_t s_tile =
			((size_t)(s_local / RKT_TILE_ROWS) * n_kpg + kpg) * (RKT_TILE_ROWS * RKT_TILE_COLS) +
			(size_t)(s_local % RKT_TILE_ROWS) * RKT_TILE_COLS;
		size_t d_tile =
			((size_t)(d_local / RKT_TILE_ROWS) * n_kpg + kpg) * (RKT_TILE_ROWS * RKT_TILE_COLS) +
			(size_t)(d_local % RKT_TILE_ROWS) * RKT_TILE_COLS;
		memcpy(dst + d_tile, src + s_tile, RKT_TILE_COLS * sizeof(uint16_t));
	}
}

static rkt_weight *fuse_weights(rkt_priv *p, rkt_weight **ws, int count) {
	int total = 0;
	for (int i = 0; i < count; i++) {
		const rkt_weight *w = ws[i];
		if (!w || w->magic != RKT_WEIGHT_MAGIC || w->host_copy || w->fused_parent ||
			w->fmt != RKT_FMT_F16 || w->has_lo || w->n_kchunks == 0 || w->k != ws[0]->k ||
			w->k_pad != ws[0]->k_pad || w->n_kchunks != ws[0]->n_kchunks)
			return NULL;
		for (int j = 0; j < i; j++)
			if (ws[j] == w)
				return NULL;
		total += w->n_pad;
	}

	rkt_weight *f	 = xcalloc(1, sizeof(*f));
	f->magic		 = RKT_WEIGHT_MAGIC;
	f->n			 = total;
	f->n_pad		 = total;
	f->k			 = ws[0]->k;
	f->k_pad		 = ws[0]->k_pad;
	f->src_type		 = ws[0]->src_type;
	f->src_row_bytes = ws[0]->src_row_bytes;
	if (!rkt_build_layout(p, f)) {
		rkt_release_npu_state(p, f);
		xfree(f);
		return NULL;
	}

	int ok = 1;
	for (int ci = 0; ci < f->n_kchunks && ok; ci++) {
		const rkt_kchunk *fk  = &f->kchunks[ci];
		int				  off = 0;
		for (int i = 0; i < count && ok; i++) {
			const rkt_kchunk *sk = &ws[i]->kchunks[ci];
			for (int r = 0; r < ws[i]->n_pad; r++) {
				const rkt_part *sp = rkt_part_for_row(sk, r);
				const rkt_part *dp = rkt_part_for_row(fk, off + r);
				if (!sp || !dp) {
					ok = 0;
					break;
				}
				copy_weight_row(sp, r, dp, off + r, fk->k_len);
			}
			off += ws[i]->n_pad;
		}
	}
	if (!ok || !rkt_flush_weight(p, f)) {
		rkt_release_npu_state(p, f);
		xfree(f);
		return NULL;
	}

	rkt_register_weight(p, f);
	int off = 0;
	for (int i = 0; i < count; i++) {
		rkt_release_npu_state(p, ws[i]);
		ws[i]->fused_parent = f;
		ws[i]->fused_row0	= off;
		off += ws[i]->n_pad;
	}
	p->fused_groups++;
	p->fused_weights += count;
	return f;
}

static status_code run_npu_or_cpu(rkt_priv *p, const rkt_weight *w, int row0, int n,
								  const float *xf, float *yf, int m) {
	status_code s = p->npu_failed ? ERR_COMPUTE_FAIL : rkt_dense_matmul(p, w, row0, n, xf, yf, m);
	if (s != OK && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu matmul failed (n=%d k=%d m=%d status=%d, errno=%d), using "
			 "cpu on tiled weights",
			 n, w->k, m, s, errno);
	}
	if (s != OK) {
		tiled_matmul_cpu(w, row0, n, xf, yf, m);
		s = OK;
	}
	return s;
}

static status_code multi_fused(backend *self, const buffer **w, const buffer *x, buffer **y,
							   const int *n_list, int k, int n_matmuls, int m) {
	rkt_priv   *p = self->priv;
	rkt_weight *ws[RKT_MAX_FUSE];
	int			row_in[RKT_MAX_FUSE];
	if (n_matmuls > RKT_MAX_FUSE)
		return ERR_UNSUPPORTED;
	for (int i = 0; i < n_matmuls; i++) {
		ws[i] = w[i]->handle;
		if (!ws[i] || ws[i]->magic != RKT_WEIGHT_MAGIC || ws[i]->k != k ||
			w[i]->offset % ws[i]->src_row_bytes != 0)
			return ERR_UNSUPPORTED;
		row_in[i] = (int)(w[i]->offset / ws[i]->src_row_bytes);
		if (row_in[i] + n_list[i] > ws[i]->n)
			return ERR_INVALID_ARG;
	}

	pthread_mutex_lock(&p->lock);
	rkt_weight *parent = ws[0]->fused_parent;
	if (!parent && !p->npu_failed && !ws[0]->fuse_tried) {
		for (int i = 0; i < n_matmuls; i++)
			ws[i]->fuse_tried = 1;
		parent = fuse_weights(p, ws, n_matmuls);
	}
	int fusable = parent && !p->npu_failed;
	for (int i = 0; i < n_matmuls && fusable; i++)
		fusable = ws[i]->fused_parent == parent;
	if (!fusable) {
		pthread_mutex_unlock(&p->lock);
		return ERR_UNSUPPORTED;
	}

	int row0 = INT32_MAX, hi = 0;
	for (int i = 0; i < n_matmuls; i++) {
		int r0 = ws[i]->fused_row0 + row_in[i];
		if (r0 < row0)
			row0 = r0;
		if (r0 + n_list[i] > hi)
			hi = r0 + n_list[i];
	}
	int span = hi - row0;
	if (!rkt_ensure_capacity((void **)&p->y_tmp, &p->y_tmp_cap, (size_t)m * span, sizeof(float))) {
		pthread_mutex_unlock(&p->lock);
		return ERR_OUT_OF_MEMORY;
	}

	status_code s = run_npu_or_cpu(p, parent, row0, span, rkt_ptr(x), p->y_tmp, m);
	if (s == OK)
		s = rkt_queue_sync(p);
	if (s == OK) {
		for (int i = 0; i < n_matmuls; i++) {
			float *dst = rkt_ptr(y[i]);
			int	   off = ws[i]->fused_row0 + row_in[i] - row0;
			for (int r = 0; r < m; r++)
				memcpy(dst + (size_t)r * n_list[i], p->y_tmp + (size_t)r * span + off,
					   (size_t)n_list[i] * sizeof(float));
		}
	}
	pthread_mutex_unlock(&p->lock);
	return s;
}

status_code rkt_matmul_multi_batch(backend *self, const buffer **w, const uint32_t *w_types,
								   const buffer *x, buffer **y, const int *n_list, int k,
								   int n_matmuls, int m) {
	rkt_priv *p = self->priv;
	if (m == 1 && !p->quant_failed && !p->npu_failed && n_matmuls <= RKT_QUANT_MAX_CHILDREN) {
		rkt_weight *ws[RKT_QUANT_MAX_CHILDREN];
		float	   *ys[RKT_QUANT_MAX_CHILDREN];
		uint8_t		is_quant[RKT_QUANT_MAX_CHILDREN] = {0};
		int			count							 = 0;
		for (int i = 0; i < n_matmuls; i++) {
			rkt_weight *wi = w[i]->handle;
			is_quant[i] = wi && wi->magic == RKT_WEIGHT_MAGIC && wi->quant && w[i]->offset == 0 &&
						  n_list[i] == wi->n && wi->k == k;
			if (is_quant[i]) {
				ws[count] = wi;
				ys[count] = rkt_ptr(y[i]);
				count++;
			}
		}
		if (count > 0) {
			pthread_mutex_lock(&p->lock);
			status_code s4 = rkt_quant_run_many(p, ws, ys, count, rkt_ptr(x), 1);
			pthread_mutex_unlock(&p->lock);
			if (s4 == OK) {
				for (int i = 0; i < n_matmuls; i++) {
					if (is_quant[i])
						continue;
					status_code s =
						rkt_matmul_batch(self, w[i], w_types[i], x, y[i], n_list[i], k, m);
					if (s != OK)
						return s;
				}
				return OK;
			}
			rkt_quant_disable(p, s4);
		}
	}
	int fusable = n_matmuls >= 2;
	for (int i = 0; i < n_matmuls && fusable; i++) {
		rkt_weight *wi = w[i]->handle;
		fusable		   = wi && wi->magic == RKT_WEIGHT_MAGIC;
	}
	if (fusable) {
		status_code s = multi_fused(self, w, x, y, n_list, k, n_matmuls, m);
		if (s != ERR_UNSUPPORTED)
			return s;
	}
	if (m > 1 && !p->quant_failed && !p->npu_failed && n_matmuls <= RKT_QUANT_MAX_CHILDREN) {
		rkt_weight *ws[RKT_QUANT_MAX_CHILDREN];
		float	   *ys[RKT_QUANT_MAX_CHILDREN];
		uint8_t		is_quant[RKT_QUANT_MAX_CHILDREN] = {0};
		int			count							 = 0;
		for (int i = 0; i < n_matmuls; i++) {
			rkt_weight *wi = w[i]->handle;
			is_quant[i] = wi && wi->magic == RKT_WEIGHT_MAGIC && wi->quant && w[i]->offset == 0 &&
						  n_list[i] == wi->n && wi->k == k;
			if (is_quant[i]) {
				ws[count] = wi;
				ys[count] = rkt_ptr(y[i]);
				count++;
			}
		}
		int shared = count > 0;
		for (int i = 1; i < count && shared; i++)
			shared = ws[i]->k_pad == ws[0]->k_pad && ws[i]->quant->group == ws[0]->quant->group &&
					 ws[i]->quant->bits == ws[0]->quant->bits;
		if (shared) {
			quant_act_buf b;
			status_code	  s4 = OK;
			pthread_mutex_lock(&p->lock);
			s4 = quant_prepare_activation(p, ws, count, rkt_ptr(x), m, NULL, NULL, &b);
			for (int i = 0; i < count && s4 == OK; i++)
				s4 = quant_execute_prepared(p, &ws[i], &ys[i], 1, m, &b, NULL);
			pthread_mutex_unlock(&p->lock);
			if (s4 == OK) {
				for (int i = 0; i < n_matmuls; i++) {
					if (is_quant[i])
						continue;
					status_code s =
						rkt_matmul_batch(self, w[i], w_types[i], x, y[i], n_list[i], k, m);
					if (s != OK)
						return s;
				}
				return OK;
			}
			rkt_quant_disable_prefill(p, s4);
		}
	}
	for (int i = 0; i < n_matmuls; i++) {
		status_code s = rkt_matmul_batch(self, w[i], w_types[i], x, y[i], n_list[i], k, m);
		if (s != OK)
			return s;
	}
	return OK;
}

status_code rkt_matmul_multi(backend *self, const buffer **w, const uint32_t *w_types,
							 const buffer *x, buffer **y, const int *n_list, int k, int n_matmuls) {
	return rkt_matmul_multi_batch(self, w, w_types, x, y, n_list, k, n_matmuls, 1);
}

static int ensure_fold_bos(rkt_priv *p, rkt_kchunk *kc) {
	if (kc->fold_ready)
		return 1;
	for (int c = 0; c < RKT_MAX_CORES; c++) {
		if (!kc->part[c].bo.map || kc->part[c].row_count <= 0)
			continue;
		size_t bytes = (size_t)kc->part[c].row_count * RKT_FOLD_K_LEN * sizeof(uint16_t);
		if (rkt_bo_create(&p->dev, kc->part[c].bo.core, bytes, &kc->fold_bo[c]))
			return 0;
		memset(kc->fold_bo[c].map, 0, kc->fold_bo[c].size);
	}
	kc->fold_ready = 1;
	return 1;
}

static int residual_in_range(const float *r, int n) {
	for (int i = 0; i < n; i++)
		if (!(fabsf(r[i]) <= RKT_RESIDUAL_MAX))
			return 0;
	return 1;
}

static int residual_ew_eligible(const rkt_priv *p, const rkt_weight *w, int use_quant) {
	return !p->ew_residual_failed && !p->npu_failed && !use_quant && !w->host_copy &&
		   w->fmt == RKT_FMT_F16 && w->n_kchunks > 0;
}

static status_code residual_to_f16(rkt_priv *p, const float *r, int n) {
	if (!rkt_ensure_capacity((void **)&p->res16, &p->res16_cap, (size_t)n, sizeof(uint16_t)))
		return ERR_OUT_OF_MEMORY;
	for (int i = 0; i < n; i++) {
		if (!(fabsf(r[i]) <= RKT_RESIDUAL_MAX))
			return ERR_UNSUPPORTED;
		p->res16[i] = f32_to_f16_bits(r[i]);
	}
	return OK;
}

static status_code residual_ew_matmul(rkt_priv *p, rkt_weight *wt, int row0, int n, int k,
									  const buffer *x, const buffer *residual, buffer *y) {
	int			 native = rkt_native_matches(p, x, wt, k, 1);
	const float *xf		= native ? NULL : rkt_ptr(x);
	float		*yf		= rkt_ptr(y);
	const float *r		= rkt_ptr(residual);
	float		*rcopy	= NULL;
	if (r == yf) {
		rcopy = xmalloc((size_t)n * sizeof(float));
		memcpy(rcopy, r, (size_t)n * sizeof(float));
		r = rcopy;
	}

	pthread_mutex_lock(&p->lock);
	status_code s = residual_to_f16(p, r, n);
	if (s == OK) {
		p->ew_res16 = p->res16;
		s			= native ? rkt_dense_matmul_native(p, wt, row0, n, yf, 1)
							 : rkt_dense_matmul(p, wt, row0, n, xf, yf, 1);
		p->ew_res16 = NULL;
		if (s != OK) {
			WARN("rocket: npu ew residual add failed (n=%d k=%d status=%d), using fold path", n, k,
				 s);
			p->ew_residual_failed = 1;
		}
	}
	if (s == OK && native)
		rkt_native_release(p);
	if (s != OK) {
		if (rcopy)
			memcpy(yf, rcopy, (size_t)n * sizeof(float));
		if (native)
			rkt_native_settle();
	}
	pthread_mutex_unlock(&p->lock);
	xfree(rcopy);
	return s;
}

status_code rkt_matmul_residual(backend *self, const buffer *w, uint32_t w_type, const buffer *x,
								const buffer *residual, buffer *y, int n, int k) {
	(void)w_type;
	rkt_priv   *p  = self->priv;
	rkt_weight *wt = w->handle;
	if (!wt || wt->magic != RKT_WEIGHT_MAGIC || wt->k != k)
		return ERR_INVALID_ARG;
	if (w->offset % wt->src_row_bytes != 0)
		return ERR_INVALID_ARG;
	int row0 = (int)(w->offset / wt->src_row_bytes);
	if (row0 + n > wt->n)
		return ERR_INVALID_ARG;
	int use_quant = !p->quant_failed && !p->npu_failed && wt->quant && row0 == 0 && n == wt->n;
	if (wt->fused_parent) {
		row0 += wt->fused_row0;
		wt = wt->fused_parent;
	}
	if (use_quant) {
		const float *rr = rkt_ptr(residual);
		if (rr && rr == rkt_ptr(y)) {
			if (!rkt_ensure_capacity((void **)&p->y_tmp, &p->y_tmp_cap, (size_t)n, sizeof(float)))
				return ERR_OUT_OF_MEMORY;
			memcpy(p->y_tmp, rr, (size_t)n * sizeof(float));
			rr = p->y_tmp;
		}
		status_code qs = rkt_quant_matmul_residual(p, wt, rkt_ptr(x), rr, rkt_ptr(y), 1);
		if (qs == OK)
			return OK;
		if (qs != ERR_UNSUPPORTED)
			rkt_quant_disable(p, qs);
		use_quant = 0;
	}
	int fold_ok = !(use_quant || wt->host_copy || wt->fmt != RKT_FMT_F16 || wt->n_kchunks != 1 ||
					wt->kchunks[0].k_len + RKT_FOLD_K_LEN > RKT_MAX_K || wt->k_pad != wt->k ||
					rkt_ptr(residual) == NULL);
	if (fold_ok && k <= 4 * RKT_FOLD_K_LEN && residual_ew_eligible(p, wt, use_quant) &&
		residual_ew_matmul(p, wt, row0, n, k, x, residual, y) == OK)
		return OK;
	if (!fold_ok && residual_ew_eligible(p, wt, use_quant) && rkt_ptr(residual) != NULL &&
		residual_ew_matmul(p, wt, row0, n, k, x, residual, y) == OK)
		return OK;
	if (!fold_ok || !residual_in_range(rkt_ptr(residual), n)) {
		const float *rr = rkt_ptr(residual);
		float		*rc = NULL;
		if (rr && rr == rkt_ptr(y)) {
			rc = xmalloc((size_t)n * sizeof(float));
			memcpy(rc, rr, (size_t)n * sizeof(float));
			rr = rc;
		}
		status_code s2 = rkt_matmul(self, w, w_type, x, y, n, k);
		if (s2 == OK && rr) {
			float *y2 = rkt_ptr(y);
			for (int i = 0; i < n; i++)
				y2[i] += rr[i];
		}
		xfree(rc);
		return s2;
	}

	int			 native = rkt_native_matches(p, x, wt, k, 1);
	const float *xf		= native ? NULL : rkt_ptr(x);
	float		*yf		= rkt_ptr(y);
	const float *r		= rkt_ptr(residual);
	float		*rcopy	= NULL;
	if (r == yf) {
		rcopy = xmalloc((size_t)n * sizeof(float));
		memcpy(rcopy, r, (size_t)n * sizeof(float));
		r = rcopy;
	}

	pthread_mutex_lock(&p->lock);
	status_code s = ERR_COMPUTE_FAIL;
	if (!p->npu_failed) {
		rkt_kchunk *kc = &wt->kchunks[0];
		if (ensure_fold_bos(p, kc)) {
			for (int c = 0; c < RKT_MAX_CORES; c++) {
				if (!kc->fold_bo[c].map)
					continue;
				uint16_t *fold = kc->fold_bo[c].map;
				for (int rr = 0; rr < kc->part[c].row_count; rr++) {
					int		 global	   = kc->part[c].row_start + rr;
					int		 tile_slot = (rr / RKT_TILE_ROWS) * (RKT_TILE_ROWS * RKT_TILE_COLS) +
										 (rr % RKT_TILE_ROWS) * RKT_TILE_COLS;
					int		 live	   = global >= row0 && global < row0 + n;
					uint16_t hi		   = live ? f32_to_f16_bits(r[global - row0]) : 0;
					fold[tile_slot]	   = hi;
					fold[tile_slot + 1] =
						live ? f32_to_f16_bits(r[global - row0] - f16_bits_to_f32(hi)) : 0;
				}
				if (rkt_bo_flush(&p->dev, &kc->fold_bo[c]))
					s = ERR_IO;
			}
			if (s == OK) {
				int fold_rows = native ? 1 : 2;
				if (rkt_ensure_capacity((void **)&p->x16, &p->x16_cap, (size_t)fold_rows * wt->k,
										sizeof(uint16_t))) {
					if (native) {
						memcpy(p->x16, p->nat_act, (size_t)k * sizeof(uint16_t));
					} else {
						rkt_convert_to_f16(p->x16, xf, (size_t)k);
						rkt_convert_to_f16_residual(p->x16 + k, p->x16, xf, (size_t)k);
					}
					p->split_rows = native ? 0 : 1;
					s			  = dense_matmul_fold(p, wt, row0, n, yf, fold_rows);
					p->split_rows = 0;
				} else {
					s = ERR_OUT_OF_MEMORY;
				}
			}
		}
	}
	if (s != OK && !p->npu_failed) {
		rkt_npu_record_failure(p);
		WARN("rocket: npu residual-fold matmul failed (n=%d k=%d status=%d, errno=%d), "
			 "using cpu",
			 n, k, s, errno);
	}
	if (s == OK && native)
		rkt_native_release(p);
	if (s != OK && native) {
		rkt_native_settle();
		xf = rkt_ptr_raw(x);
	}
	pthread_mutex_unlock(&p->lock);

	if (s != OK && residual_ew_eligible(p, wt, use_quant) && rkt_ptr(residual) != NULL) {
		status_code ew = residual_ew_matmul(p, wt, row0, n, k, x, residual, y);
		if (ew == OK) {
			xfree(rcopy);
			return OK;
		}
	}
	if (s != OK) {
		tiled_matmul_cpu(wt, row0, n, xf, yf, 1);
		float *y2 = rkt_ptr(y);
		for (int i = 0; i < n; i++)
			y2[i] += r[i];
		s = OK;
	}
	xfree(rcopy);
	return s;
}
