#include "config.h"
#include "context.h"
#include "loader/loader.h"
#include "log.h"
#include "threadpool.h"
#include "tts/tts.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define SOPRANO_STOP_TOKEN 3
#define SOPRANO_TEXT_TOKEN 1
#define SOPRANO_START_TOKEN 2
#define SOPRANO_CTX 1024

typedef struct soprano_vocoder soprano_vocoder;

typedef struct {
	tts_model		 base;
	context			 ctx;
	soprano_vocoder *vocoder;
	bool			 context_ready;
} soprano;

#define SOPRANO_SAMPLE_RATE 32000
#define SOPRANO_HOP 512
#define SOPRANO_UPSCALE 4

typedef struct {
	int	   n_in, n_out;
	float *w, *b;
} soprano_linear;

typedef struct {
	float		  *gamma;
	soprano_linear dw, pw1, pw2;
	float		  *norm_w, *norm_b;
} soprano_block;

typedef struct {
	int			   n_input, n_hidden, n_out, n_fft, n_bins, n_blocks;
	float		   eps;
	soprano_linear input, output;
	float		  *norm_w, *norm_b, *out_norm_w, *out_norm_b;
	soprano_block *blocks;
} soprano_vocos;

struct soprano_vocoder {
	gguf_ctx	  g;
	soprano_vocos v;
};

static float half_to_float(uint16_t h) {
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1fu;
	uint32_t mant = h & 0x3ffu;
	uint32_t bits;
	if (exp == 0) {
		if (mant == 0) {
			bits = sign;
		} else {
			exp = 127 - 15 + 1;
			while ((mant & 0x400u) == 0) {
				mant <<= 1;
				exp--;
			}
			mant &= 0x3ffu;
			bits = sign | (exp << 23) | (mant << 13);
		}
	} else if (exp == 31) {
		bits = sign | 0x7f800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static float *tensor_to_f32(const gguf_tensor *t) {
	size_t n = 1;
	for (uint32_t i = 0; i < t->n_dims; i++)
		n *= (size_t)t->dims[i];
	float *out = xmalloc(n * sizeof(float));
	if (t->type == GGML_TYPE_F32) {
		memcpy(out, t->data, n * sizeof(float));
	} else if (t->type == GGML_TYPE_F16) {
		const uint16_t *src = t->data;
		for (size_t i = 0; i < n; i++)
			out[i] = half_to_float(src[i]);
	} else {
		ERROR("soprano: unsupported vocoder tensor type %s", ggml_type_name(t->type));
		xfree(out);
		return NULL;
	}
	return out;
}

static float *load_vector(const gguf_ctx *g, const char *name, int *n) {
	const gguf_tensor *t = gguf_require_tensor(g, name);
	if (!t || t->n_dims != 1)
		return NULL;
	*n = (int)t->dims[0];
	return tensor_to_f32(t);
}

static bool load_linear(const gguf_ctx *g, const char *prefix, soprano_linear *l) {
	char name[192];
	snprintf(name, sizeof(name), "%s.weight", prefix);
	const gguf_tensor *w = gguf_require_tensor(g, name);
	snprintf(name, sizeof(name), "%s.bias", prefix);
	const gguf_tensor *b = gguf_require_tensor(g, name);
	if (!w || !b || w->n_dims != 2)
		return false;
	l->n_in	 = (int)w->dims[0];
	l->n_out = (int)w->dims[1];
	l->w	 = tensor_to_f32(w);
	l->b	 = tensor_to_f32(b);
	return l->w && l->b;
}

static bool load_vocos(soprano_vocoder *s, const char *path) {
	if (loader_load(&s->g, path) != OK) {
		ERROR("soprano: cannot load vocoder '%s'", path);
		return false;
	}
	gguf_ctx *g = &s->g;

	int32_t blocks = 0;
	if (gguf_get_i32(g, "clip.gen.audio.block_count", &blocks) != OK || blocks <= 0) {
		ERROR("soprano: vocoder metadata missing block count");
		return false;
	}
	soprano_vocos *v = &s->v;
	v->n_blocks		 = blocks;
	v->eps			 = 1e-6f;
	float eps		 = 0.0f;
	if (gguf_get_f32(g, "clip.gen.audio.attention.layer_norm_epsilon", &eps) == OK)
		v->eps = eps;

	if (!load_linear(g, "a.gen.wav.input", &v->input) ||
		!load_linear(g, "a.gen.wav.output", &v->output))
		return false;
	v->n_input	= v->input.n_in;
	v->n_hidden = v->input.n_out;
	v->n_out	= v->output.n_out;
	v->n_fft	= v->n_out - 2;
	v->n_bins	= v->n_fft / 2 + 1;
	if (v->output.n_in != v->n_hidden || v->n_fft <= 0 || v->n_bins * 2 != v->n_out) {
		ERROR("soprano: unsupported vocoder head shape");
		return false;
	}
	v->norm_w	  = load_vector(g, "a.gen.wav.norm.weight", &v->n_hidden);
	v->norm_b	  = load_vector(g, "a.gen.wav.norm.bias", &v->n_hidden);
	int hn		  = 0;
	v->out_norm_w = load_vector(g, "a.gen.wav.output_norm.weight", &hn);
	v->out_norm_b = load_vector(g, "a.gen.wav.output_norm.bias", &hn);
	if (!v->norm_w || !v->norm_b || !v->out_norm_w || !v->out_norm_b || hn != v->n_hidden)
		return false;

	v->blocks = xcalloc((size_t)v->n_blocks, sizeof(*v->blocks));
	for (int i = 0; i < v->n_blocks; i++) {
		char		   prefix[160];
		soprano_block *b = &v->blocks[i];
		snprintf(prefix, sizeof(prefix), "a.gen.wav.up.blk.%d", i);
		char name[192];
		snprintf(name, sizeof(name), "%s.gamma", prefix);
		b->gamma = load_vector(g, name, &hn);
		if (!b->gamma || hn != v->n_hidden)
			return false;
		snprintf(name, sizeof(name), "a.gen.wav.up.blk.%d.dwconv.weight", i);
		const gguf_tensor *dw = gguf_require_tensor(g, name);
		if (!dw)
			return false;
		snprintf(name, sizeof(name), "a.gen.wav.up.blk.%d.dwconv.bias", i);
		const gguf_tensor *dwb = gguf_require_tensor(g, name);
		if (!dwb || dw->n_dims != 3 || dw->dims[0] != 3 || dw->dims[1] != 1 ||
			(int)dw->dims[2] != v->n_hidden)
			return false;
		b->dw.n_in	= 3;
		b->dw.n_out = v->n_hidden;
		b->dw.w		= tensor_to_f32(dw);
		b->dw.b		= tensor_to_f32(dwb);
		if (!b->dw.w || !b->dw.b)
			return false;
		snprintf(name, sizeof(name), "a.gen.wav.up.blk.%d.norm.weight", i);
		b->norm_w = load_vector(g, name, &hn);
		if (!b->norm_w || hn != v->n_hidden)
			return false;
		snprintf(name, sizeof(name), "a.gen.wav.up.blk.%d.norm.bias", i);
		b->norm_b = load_vector(g, name, &hn);
		if (!b->norm_b || hn != v->n_hidden)
			return false;
		snprintf(prefix, sizeof(prefix), "a.gen.wav.up.blk.%d.pw1", i);
		if (!load_linear(g, prefix, &b->pw1) || b->pw1.n_in != v->n_hidden)
			return false;
		snprintf(prefix, sizeof(prefix), "a.gen.wav.up.blk.%d.pw2", i);
		if (!load_linear(g, prefix, &b->pw2) || b->pw2.n_in != b->pw1.n_out ||
			b->pw2.n_out != v->n_hidden)
			return false;
	}
	INFO("soprano: vocoder %d Hz, %d blocks, %d bins", SOPRANO_SAMPLE_RATE, v->n_blocks, v->n_bins);
	return true;
}

static void free_linear(soprano_linear *l) {
	xfree(l->w);
	xfree(l->b);
	memset(l, 0, sizeof(*l));
}

static void free_vocos(soprano_vocos *v) {
	free_linear(&v->input);
	free_linear(&v->output);
	xfree(v->norm_w);
	xfree(v->norm_b);
	xfree(v->out_norm_w);
	xfree(v->out_norm_b);
	for (int i = 0; i < v->n_blocks; i++) {
		soprano_block *b = &v->blocks[i];
		xfree(b->gamma);
		free_linear(&b->dw);
		free_linear(&b->pw1);
		free_linear(&b->pw2);
		xfree(b->norm_w);
		xfree(b->norm_b);
	}
	xfree(v->blocks);
	memset(v, 0, sizeof(*v));
}

typedef struct {
	float		*x;
	const float *g, *b;
	int			 c, t;
	float		 eps;
} soprano_norm_job;

static void layernorm_frames(int begin, int end, int tid, void *ctx) {
	soprano_norm_job *j = ctx;
	(void)tid;
	for (int i = begin; i < end; i++) {
		float mean = 0.0f;
		for (int k = 0; k < j->c; k++)
			mean += j->x[(size_t)k * j->t + i];
		mean /= (float)j->c;
		float var = 0.0f;
		for (int k = 0; k < j->c; k++) {
			float d = j->x[(size_t)k * j->t + i] - mean;
			var += d * d;
		}
		var /= (float)j->c;
		float inv = 1.0f / sqrtf(var + j->eps);
		for (int k = 0; k < j->c; k++)
			j->x[(size_t)k * j->t + i] =
				(j->x[(size_t)k * j->t + i] - mean) * inv * j->g[k] + j->b[k];
	}
}

static void layernorm(tpool *pool, float *x, const float *g, const float *b, int c, int t,
					  float eps) {
	soprano_norm_job job = {.x = x, .g = g, .b = b, .c = c, .t = t, .eps = eps};
	tpool_parallel_for(pool, t, 8, layernorm_frames, &job);
}

typedef struct {
	float				 *out;
	const float			 *in;
	const soprano_linear *l;
	int					  t;
} soprano_linear_job;

static void linear_rows(int begin, int end, int tid, void *ctx) {
	soprano_linear_job *j = ctx;
	(void)tid;
	for (int o = begin; o < end; o++) {
		float *dst = j->out + (size_t)o * j->t;
		float  bv  = j->l->b[o];
		for (int i = 0; i < j->t; i++)
			dst[i] = bv;
		const float *w = j->l->w + (size_t)o * j->l->n_in;
		for (int i = 0; i < j->l->n_in; i++) {
			float		 wv	 = w[i];
			const float *src = j->in + (size_t)i * j->t;
			for (int k = 0; k < j->t; k++)
				dst[k] += wv * src[k];
		}
	}
}

static void linear(tpool *pool, float *out, const float *in, const soprano_linear *l, int t) {
	soprano_linear_job job = {.out = out, .in = in, .l = l, .t = t};
	tpool_parallel_for(pool, l->n_out, 8, linear_rows, &job);
}

typedef struct {
	float				 *out;
	const float			 *in;
	const soprano_linear *l;
	int					  t;
} soprano_dw_job;

static void depthwise3_channels(int begin, int end, int tid, void *ctx) {
	soprano_dw_job *j = ctx;
	(void)tid;
	for (int c = begin; c < end; c++) {
		const float *w	 = j->l->w + (size_t)c * 3;
		float		 bv	 = j->l->b[c];
		const float *src = j->in + (size_t)c * j->t;
		float		*dst = j->out + (size_t)c * j->t;
		for (int i = 0; i < j->t; i++) {
			float v = bv;
			if (i > 0)
				v += w[0] * src[i - 1];
			v += w[1] * src[i];
			if (i + 1 < j->t)
				v += w[2] * src[i + 1];
			dst[i] = v;
		}
	}
}

static void depthwise3(tpool *pool, float *out, const float *in, const soprano_linear *l, int t) {
	soprano_dw_job job = {.out = out, .in = in, .l = l, .t = t};
	tpool_parallel_for(pool, l->n_out, 8, depthwise3_channels, &job);
}

static void gelu_chunk(int begin, int end, int tid, void *ctx) {
	float *x = ctx;
	(void)tid;
	for (int i = begin; i < end; i++) {
		float z = x[i];
		x[i]	= 0.5f * z * (1.0f + erff(z * 0.7071067811865476f));
	}
}

typedef struct {
	float		*dst;
	const float *res, *gamma;
	int			 c, t;
} soprano_gamma_job;

static void gamma_add_channels(int begin, int end, int tid, void *ctx) {
	soprano_gamma_job *j = ctx;
	(void)tid;
	for (int ch = begin; ch < end; ch++) {
		float g = j->gamma[ch];
		for (int i = 0; i < j->t; i++) {
			size_t idx	= (size_t)ch * j->t + i;
			j->dst[idx] = j->res[idx] + j->dst[idx] * g;
		}
	}
}

static void gamma_add(tpool *pool, float *dst, const float *res, const float *gamma, int c, int t) {
	soprano_gamma_job job = {.dst = dst, .res = res, .gamma = gamma, .c = c, .t = t};
	tpool_parallel_for(pool, c, 8, gamma_add_channels, &job);
}

static void fft_radix2(float *re, float *im, int n, int inverse) {
	for (int i = 1, j = 0; i < n; i++) {
		int bit = n >> 1;
		for (; j & bit; bit >>= 1)
			j ^= bit;
		j ^= bit;
		if (i < j) {
			float tr = re[i];
			re[i]	 = re[j];
			re[j]	 = tr;
			float ti = im[i];
			im[i]	 = im[j];
			im[j]	 = ti;
		}
	}
	for (int len = 2; len <= n; len <<= 1) {
		double ang = 2.0 * M_PI / (double)len * (inverse ? 1.0 : -1.0);
		float  wr = (float)cos(ang), wi = (float)sin(ang);
		for (int i = 0; i < n; i += len) {
			float cr = 1.0f, ci = 0.0f;
			for (int j = 0; j < len / 2; j++) {
				int	  a = i + j, b = a + len / 2;
				float xr = re[b] * cr - im[b] * ci;
				float xi = re[b] * ci + im[b] * cr;
				re[b]	 = re[a] - xr;
				im[b]	 = im[a] - xi;
				re[a] += xr;
				im[a] += xi;
				float nr = cr * wr - ci * wi;
				ci		 = cr * wi + ci * wr;
				cr		 = nr;
			}
		}
	}
	if (inverse) {
		float inv = 1.0f / (float)n;
		for (int i = 0; i < n; i++) {
			re[i] *= inv;
			im[i] *= inv;
		}
	}
}

typedef struct {
	const float *features;
	float		*x;
	int			 n_frames, n_up, c;
} soprano_upsample_job;

static void upsample_frames(int begin, int end, int tid, void *ctx) {
	soprano_upsample_job *j = ctx;
	(void)tid;
	for (int o = begin; o < end; o++) {
		float p	 = (float)o * (float)(j->n_frames - 1) / (float)(j->n_up - 1);
		int	  i0 = (int)p;
		int	  i1 = i0 + 1 < j->n_frames ? i0 + 1 : i0;
		float f	 = p - (float)i0;
		for (int k = 0; k < j->c; k++) {
			float a						  = j->features[(size_t)i0 * j->c + k];
			float b						  = j->features[(size_t)i1 * j->c + k];
			j->x[(size_t)k * j->n_up + o] = a + (b - a) * f;
		}
	}
}

static status_code vocos_decode(tpool *pool, const soprano_vocos *v, const float *features,
								int n_frames, float **pcm, int *n_samples) {
	if (n_frames < 2)
		return ERR_INVALID_ARG;
	int n_up = SOPRANO_UPSCALE * (n_frames - 1) + 1;
	int c	 = v->n_input;

	float				*x	= xmalloc((size_t)c * n_up * sizeof(float));
	soprano_upsample_job up = {
		.features = features, .x = x, .n_frames = n_frames, .n_up = n_up, .c = c};
	tpool_parallel_for(pool, n_up, 8, upsample_frames, &up);

	float *h   = xmalloc((size_t)v->n_hidden * n_up * sizeof(float));
	float *tmp = xmalloc((size_t)v->blocks[0].pw1.n_out * n_up * sizeof(float));
	float *res = xmalloc((size_t)v->n_hidden * n_up * sizeof(float));

	linear(pool, h, x, &v->input, n_up);
	layernorm(pool, h, v->norm_w, v->norm_b, v->n_hidden, n_up, v->eps);

	for (int i = 0; i < v->n_blocks; i++) {
		const soprano_block *b = &v->blocks[i];
		memcpy(res, h, (size_t)v->n_hidden * n_up * sizeof(float));
		depthwise3(pool, tmp, h, &b->dw, n_up);
		layernorm(pool, tmp, b->norm_w, b->norm_b, v->n_hidden, n_up, v->eps);
		float *pw = xmalloc((size_t)b->pw1.n_out * n_up * sizeof(float));
		linear(pool, pw, tmp, &b->pw1, n_up);
		tpool_parallel_for(pool, (int)((size_t)b->pw1.n_out * n_up), 4096, gelu_chunk, pw);
		linear(pool, h, pw, &b->pw2, n_up);
		xfree(pw);
		gamma_add(pool, h, res, b->gamma, v->n_hidden, n_up);
	}

	layernorm(pool, h, v->out_norm_w, v->out_norm_b, v->n_hidden, n_up, v->eps);
	float *spec = xmalloc((size_t)v->n_out * n_up * sizeof(float));
	linear(pool, spec, h, &v->output, n_up);

	int	   n_fft = v->n_fft;
	int	   hop	 = SOPRANO_HOP;
	int	   total = hop * (n_up - 1) + n_fft;
	float *acc	 = xcalloc((size_t)total, sizeof(float));
	float *env	 = xcalloc((size_t)total, sizeof(float));
	float *win	 = xmalloc((size_t)n_fft * sizeof(float));
	float *re	 = xmalloc((size_t)n_fft * sizeof(float));
	float *im	 = xmalloc((size_t)n_fft * sizeof(float));
	for (int i = 0; i < n_fft; i++)
		win[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)n_fft);

	for (int t = 0; t < n_up; t++) {
		for (int k = 0; k < v->n_bins; k++) {
			float mag = expf(spec[(size_t)k * n_up + t]);
			if (mag > 100.0f)
				mag = 100.0f;
			float ph = spec[(size_t)(v->n_bins + k) * n_up + t];
			re[k]	 = mag * cosf(ph);
			im[k]	 = mag * sinf(ph);
		}
		for (int k = v->n_bins; k < n_fft; k++) {
			re[k] = re[n_fft - k];
			im[k] = -im[n_fft - k];
		}
		fft_radix2(re, im, n_fft, 1);
		size_t off = (size_t)t * hop;
		for (int i = 0; i < n_fft; i++) {
			float w = win[i];
			acc[off + i] += re[i] * w;
			env[off + i] += w * w;
		}
	}

	int	   out_len = (n_up - 1) * hop;
	int	   start   = n_fft / 2;
	float *out	   = xmalloc((size_t)out_len * sizeof(float));
	for (int i = 0; i < out_len; i++) {
		size_t idx = (size_t)start + i;
		float  e   = env[idx];
		out[i]	   = e > 1e-8f ? acc[idx] / e : 0.0f;
	}

	xfree(x);
	xfree(h);
	xfree(tmp);
	xfree(res);
	xfree(spec);
	xfree(acc);
	xfree(env);
	xfree(win);
	xfree(re);
	xfree(im);
	*pcm	   = out;
	*n_samples = out_len;
	return OK;
}

static void soprano_vocoder_close(soprano_vocoder *v) {
	if (!v)
		return;
	free_vocos(&v->v);
	gguf_free(&v->g);
	xfree(v);
}

static soprano_vocoder *soprano_vocoder_open(const char *path) {
	soprano_vocoder *v = xcalloc(1, sizeof(*v));
	if (!load_vocos(v, path)) {
		soprano_vocoder_close(v);
		return NULL;
	}
	return v;
}

static int soprano_vocoder_input_dim(const soprano_vocoder *v) {
	return v ? v->v.n_input : 0;
}

static status_code soprano_vocoder_decode(soprano_vocoder *v, tpool *pool, const float *features,
										  int n_frames, float **pcm, int *n_samples) {
	return vocos_decode(pool, &v->v, features, n_frames, pcm, n_samples);
}

static bool soprano_detect(const gguf_ctx *g) {
	const char *arch = NULL;
	const char *pre	 = NULL;
	if (gguf_get_str(g, "general.architecture", &arch) != OK || !arch || strcmp(arch, "qwen3") != 0)
		return false;
	if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) != OK || !pre)
		return false;
	return strcmp(pre, "soprano") == 0;
}

static void soprano_close(tts_model *base) {
	soprano *s = (soprano *)base;
	if (s->context_ready)
		context_free(&s->ctx);
	soprano_vocoder_close(s->vocoder);
	xfree(s);
}

static void read_vector(backend *be, const weight_ref *w, float *out, int n) {
	if (w->host_ptr) {
		memcpy(out, w->host_ptr, (size_t)n * sizeof(float));
		return;
	}
	if (buffer_is_host_resident(&w->buf)) {
		memcpy(out, buffer_f32(&w->buf), (size_t)n * sizeof(float));
		return;
	}
	be->buffer_read_f32(be, &w->buf, out, n);
}

static int argmax(const float *x, int n) {
	int best = 0;
	for (int i = 1; i < n; i++)
		if (x[i] > x[best])
			best = i;
	return best;
}

static tpool *soprano_vocoder_pool(soprano *s) {
	tpool *pool = model_get_pool(&s->ctx.m);
	if (pool && backend_has_cap(s->ctx.backend, BCAP_IS_HOST))
		tpool_bind_phase(pool, TPOOL_PHASE_DECODE);
	return pool;
}

static status_code soprano_generate(tts_model *base, const tts_params *p, float **pcm,
									int *n_samples, int *sample_rate) {
	soprano *s = (soprano *)base;
	if (!p->text || !p->text[0])
		return ERR_INVALID_ARG;
	backend_host_use(s->ctx.backend);
	context_reset(&s->ctx);

	int		 max_ids = SOPRANO_CTX;
	int32_t *ids	 = xmalloc((size_t)max_ids * sizeof(int32_t));
	int		 n_body =
		tokenizer_encode_with_specials(&s->ctx.tok, p->text, 0, ids + 2, max_ids - 3, NULL);
	if (n_body < 0) {
		xfree(ids);
		ERROR("soprano: text does not tokenize");
		return ERR_INVALID_ARG;
	}
	int n_prompt	  = n_body + 3;
	ids[0]			  = SOPRANO_STOP_TOKEN;
	ids[1]			  = SOPRANO_TEXT_TOKEN;
	ids[n_prompt - 1] = SOPRANO_START_TOKEN;
	if (log_get_level() <= LOG_DEBUG) {
		char buf[512];
		int	 off = 0;
		for (int i = 0; i < n_prompt && off < (int)sizeof(buf) - 16; i++)
			off += snprintf(buf + off, sizeof(buf) - (size_t)off, "%s%d", i ? " " : "", ids[i]);
		DEBUG("soprano: prompt tokens [%s]", buf);
	}
	if (n_prompt + 8 >= SOPRANO_CTX) {
		xfree(ids);
		ERROR("soprano: text is too long for the %d token context", SOPRANO_CTX);
		return ERR_INVALID_ARG;
	}

	int			dim		 = s->ctx.m.dim;
	int			out_size = model_output_size(&s->ctx.m);
	float	   *logits	 = xmalloc((size_t)out_size * sizeof(float));
	float	   *hidden	 = xmalloc((size_t)n_prompt * dim * sizeof(float));
	status_code st = compute_forward_batch_ex(&s->ctx.m, &s->ctx.kv, &s->ctx.scratch, ids, n_prompt,
											  0, s->ctx.flash_attn, NULL, false, logits, hidden);
	if (st != OK) {
		xfree(ids);
		xfree(logits);
		xfree(hidden);
		return st;
	}

	int			 max_gen  = SOPRANO_CTX - n_prompt - 1;
	float		*features = xmalloc((size_t)max_gen * dim * sizeof(float));
	int			 n_feat	  = 0;
	int			 pos	  = n_prompt;
	const float *h_state  = hidden + (size_t)(n_prompt - 1) * dim;
	int			 tok	  = argmax(logits, out_size);
	while (tok != SOPRANO_STOP_TOKEN && n_feat < max_gen) {
		memcpy(features + (size_t)n_feat * dim, h_state, (size_t)dim * sizeof(float));
		n_feat++;
		int32_t t32 = (int32_t)tok;
		st = compute_forward_batch_ex(&s->ctx.m, &s->ctx.kv, &s->ctx.scratch, &t32, 1, pos++,
									  s->ctx.flash_attn, NULL, false, logits, hidden);
		if (st != OK)
			break;
		h_state = hidden;
		tok		= argmax(logits, out_size);
	}
	xfree(ids);
	xfree(logits);
	xfree(hidden);
	if (st != OK) {
		xfree(features);
		return st;
	}
	if (n_feat < 2) {
		xfree(features);
		ERROR("soprano: model produced no audio");
		return ERR_INTERNAL;
	}

	float *norm = xmalloc((size_t)dim * sizeof(float));
	read_vector(s->ctx.backend, &s->ctx.m.output_norm_w, norm, dim);
	for (int r = 0; r < n_feat; r++) {
		float *row = features + (size_t)r * dim;
		float  ss  = 0.0f;
		for (int i = 0; i < dim; i++)
			ss += row[i] * row[i];
		float inv = 1.0f / sqrtf(ss / (float)dim + s->ctx.m.norm_eps);
		for (int i = 0; i < dim; i++)
			row[i] *= inv * norm[i];
	}
	xfree(norm);

	st = soprano_vocoder_decode(s->vocoder, soprano_vocoder_pool(s), features, n_feat, pcm,
								n_samples);
	xfree(features);
	if (st == OK)
		*sample_rate = SOPRANO_SAMPLE_RATE;
	return st;
}

static const tts_ops soprano_ops;

static tts_model *soprano_open(const tts_files *files, gguf_ctx *g) {
	soprano *s	= xcalloc(1, sizeof(*s));
	s->base.ops = &soprano_ops;
	gguf_free(g);

	if (!files->vocoder || !files->vocoder[0]) {
		ERROR("soprano: requires a vocoder file (--vocoder)");
		soprano_close(&s->base);
		return NULL;
	}
	s->vocoder = soprano_vocoder_open(files->vocoder);
	if (!s->vocoder) {
		soprano_close(&s->base);
		return NULL;
	}

	config cfg	 = config_defaults();
	cfg.model	 = files->model;
	cfg.device	 = files->device && files->device[0] ? files->device : "cpu0";
	cfg.ctx_size = SOPRANO_CTX;
	cfg.raw		 = true;
	cfg.debug	 = log_get_level() <= LOG_DEBUG;
	config_init(&cfg);
	status_code st = context_init(&s->ctx, &cfg);
	if (st != OK) {
		soprano_close(&s->base);
		return NULL;
	}
	s->context_ready = true;
	int voc_in		 = soprano_vocoder_input_dim(s->vocoder);
	if (voc_in != s->ctx.m.dim) {
		ERROR("soprano: vocoder expects %d inputs, backbone provides %d", voc_in, s->ctx.m.dim);
		soprano_close(&s->base);
		return NULL;
	}
	INFO("soprano: %d layers, hidden %d, vocab %d", s->ctx.m.n_layers, s->ctx.m.dim,
		 s->ctx.m.vocab_size);
	return &s->base;
}

static const tts_ops soprano_ops = {
	.name	  = "soprano",
	.detect	  = soprano_detect,
	.open	  = soprano_open,
	.close	  = soprano_close,
	.generate = soprano_generate,
};

TTS_REGISTER(soprano, &soprano_ops)
