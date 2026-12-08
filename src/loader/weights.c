#include "loader/weights.h"
#include "log.h"
#include "model.h"

#if defined(__F16C__) && defined(__AVX__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#define WEIGHT_ALIGN 64

static size_t tensor_rows(const gguf_tensor *t) {
	size_t rows = 1;
	for (uint32_t d = 1; d < t->n_dims; d++)
		rows *= t->dims[d];
	return rows;
}

static size_t tensor_elems(const gguf_tensor *t) {
	return (size_t)t->dims[0] * tensor_rows(t);
}

status_code weight_upload(backend *be, uint32_t type, size_t k, size_t rows, const void *data,
						  weight *out) {
	memset(out, 0, sizeof(*out));
	uint32_t re_type = 0;
	if (backend_has_cap(be, BCAP_IS_HOST) && model_should_repack(type, NULL) && be->repack_plan)
		be->repack_plan(be, type, k, rows, &re_type);

	void *host = NULL;
	if (re_type) {
		host		  = xmalloc_huge(ggml_row_size(re_type, k) * rows);
		status_code s = be->repack_weight(be, type, data, host, (int)rows, (int)k);
		if (s != OK) {
			xfree(host);
			return s;
		}
		type = re_type;
	} else if ((uintptr_t)data % WEIGHT_ALIGN) {
		size_t bytes = ggml_row_size(type, k) * rows;
		host		 = xmalloc_huge(bytes);
		memcpy(host, data, bytes);
	}

	tensor_desc desc = {
		.type	   = type,
		.n_dims	   = 2,
		.dims	   = {k, rows, 0, 0},
		.host_data = host ? host : data,
	};
	status_code s = be->buffer_alloc_weight(be, &desc, &out->buf);
	if (s != OK) {
		xfree(host);
		return s;
	}
	out->type  = type;
	out->owned = host;
	return OK;
}

status_code weight_load_rows(backend *be, const gguf_tensor *t, size_t row_begin, size_t rows,
							 weight *out) {
	const char *data = (const char *)t->data + row_begin * ggml_row_size(t->type, t->dims[0]);
	return weight_upload(be, t->type, t->dims[0], rows, data, out);
}

status_code weight_load(backend *be, const gguf_tensor *t, weight *out) {
	return weight_load_rows(be, t, 0, tensor_rows(t), out);
}

void weight_free(weight *w) {
	buffer_release(&w->buf);
	xfree(w->owned);
	memset(w, 0, sizeof(*w));
}

static float f16_bits_to_f32(uint16_t h) {
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1fu;
	uint32_t man  = h & 0x3ffu;
	uint32_t bits;
	if (exp == 31) {
		bits = sign | 0x7f800000u | (man << 13);
	} else if (exp) {
		bits = sign | ((exp + 112u) << 23) | (man << 13);
	} else if (man) {
		int e = 1;
		while (!(man & 0x400u)) {
			man <<= 1;
			e--;
		}
		bits = sign | ((uint32_t)(e + 112) << 23) | ((man & 0x3ffu) << 13);
	} else {
		bits = sign;
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static void f16_array_to_f32(const uint16_t *src, float *dst, size_t n) {
	size_t i = 0;
#if defined(__F16C__) && defined(__AVX__)
	for (; i + 8 <= n; i += 8)
		_mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
#elif defined(__ARM_NEON) && defined(__aarch64__)
	for (; i + 4 <= n; i += 4)
		vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
#endif
	for (; i < n; i++)
		dst[i] = f16_bits_to_f32(src[i]);
}

static bool convert_plain_to_f32(const gguf_tensor *t, size_t n, float *dst) {
	const uint16_t *half = t->data;
	switch (t->type) {
	case GGML_TYPE_F32:
		memcpy(dst, t->data, n * sizeof(float));
		return true;
	case GGML_TYPE_F16:
		f16_array_to_f32(half, dst, n);
		return true;
	case GGML_TYPE_BF16:
		for (size_t i = 0; i < n; i++) {
			uint32_t bits = (uint32_t)half[i] << 16;
			memcpy(&dst[i], &bits, sizeof(float));
		}
		return true;
	default:
		return false;
	}
}

float *tensor_to_f32(backend *be, const gguf_tensor *t) {
	size_t n   = tensor_elems(t);
	float *dst = xmalloc(n * sizeof(float));
	if (convert_plain_to_f32(t, n, dst))
		return dst;
	if (!backend_has_cap(be, BCAP_IS_HOST))
		be = backend_host();
	if (be->dequant_row(be, t->type, t->data, (int)n, dst) != OK) {
		xfree(dst);
		return NULL;
	}
	return dst;
}

status_code tensor_upload_f32(backend *be, const gguf_tensor *t, size_t first, size_t count,
							  float offset, buffer *out) {
	size_t n = tensor_elems(t);
	if (first > n)
		return ERR_INVALID_ARG;
	if (!count)
		count = n - first;
	if (count > n - first)
		return ERR_INVALID_ARG;

	if (t->type == GGML_TYPE_F32 && offset == 0.0f)
		return buffer_upload_f32(be, (const float *)t->data + first, count, out);

	size_t block_elems = 0;
	size_t block_bytes = 0;
	if (!ggml_type_block_info(t->type, &block_elems, &block_bytes) || block_elems == 0)
		return ERR_FORMAT;

	size_t begin = (first / block_elems) * block_elems;
	size_t end	 = ((first + count + block_elems - 1) / block_elems) * block_elems;
	if (end > n)
		end = n;
	size_t		n_deq = end - begin;
	const char *src	  = (const char *)t->data + (begin / block_elems) * block_bytes;
	backend	   *host  = backend_has_cap(be, BCAP_IS_HOST) ? be : backend_host();
	if (!host)
		return ERR_FORMAT;

	float *tmp = xmalloc(n_deq * sizeof(float));
	if (host->dequant_row(host, t->type, src, (int)n_deq, tmp) != OK) {
		xfree(tmp);
		return ERR_FORMAT;
	}
	size_t off = first - begin;
	for (size_t i = 0; i < count; i++)
		tmp[off + i] += offset;
	status_code s = buffer_upload_f32(be, tmp + off, count, out);
	xfree(tmp);
	return s;
}
