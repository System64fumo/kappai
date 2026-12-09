#include "sampler.h"
#include "backend/cpu/scalar/numeric.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLER_TOP_FILTER_CAP 1024

static inline uint64_t rotl64(uint64_t x, int k) {
	return (x << k) | (x >> (64 - k));
}

static void rng_seed(rng *r, uint64_t seed) {
	if (seed == 0)
		seed = 0xDEADBEEFCAFEBABEULL;
	uint64_t z = seed;
	for (int i = 0; i < 4; i++)
		r->s[i] = splitmix64(&z);
}

static float rng_uniform(rng *r) {
	uint64_t *s		 = r->s;
	uint64_t  result = rotl64(s[0] + s[3], 23) + s[0];
	uint64_t  t		 = s[1] << 17;
	s[2] ^= s[0];
	s[3] ^= s[1];
	s[1] ^= s[2];
	s[0] ^= s[3];
	s[2] ^= t;
	s[3] = rotl64(s[3], 45);
	return (result >> 40) * 0x1.0p-24f;
}

void sampler_init(sampler *s, uint64_t seed) {
	memset(s, 0, sizeof(*s));
	if (seed == 0) {
		FILE *f = fopen("/dev/urandom", "rb");
		if (f) {
			if (fread(&seed, sizeof(seed), 1, f) != 1)
				seed = 0;
			fclose(f);
		}
	}
	rng_seed(&s->rng, seed);
	s->temperature	   = 1.0f;
	s->top_p		   = 1.0f;
	s->repeat_penalty  = 1.0f;
	s->recent_capacity = 256;
	s->recent		   = xmalloc(s->recent_capacity * sizeof(int32_t));
}

void sampler_clone(sampler *dst, const sampler *src) {
	if (!src || !src->recent)
		return;
	sampler tmp	   = *src;
	size_t	nb	   = (size_t)src->recent_capacity * sizeof(int32_t);
	tmp.recent	   = xmalloc(nb);
	tmp.pen_saved  = NULL;
	tmp.pen_tokens = NULL;
	tmp.pen_cap	   = 0;
	memcpy(tmp.recent, src->recent, nb);
	if (src->buf_vocab > 0) {
		size_t sz	   = (size_t)src->buf_vocab * sizeof(float);
		tmp.logits_buf = xmalloc(sz);
		memcpy(tmp.logits_buf, src->logits_buf, sz);
	}
	if (src->cand_vocab > 0) {
		size_t sz	 = (size_t)src->cand_vocab * sizeof(sampler_top_k_entry);
		tmp.cand_buf = xmalloc(sz);
		memcpy(tmp.cand_buf, src->cand_buf, sz);
	}
	if (src->heap_cap > 0) {
		size_t sz		= (size_t)src->heap_cap * sizeof(float);
		tmp.heap_scores = xmalloc(sz);
		memcpy(tmp.heap_scores, src->heap_scores, sz);
		sz			 = (size_t)src->heap_cap * sizeof(int32_t);
		tmp.heap_idx = xmalloc(sz);
		memcpy(tmp.heap_idx, src->heap_idx, sz);
	}
	*dst = tmp;
}

void sampler_free(sampler *s) {
	xfree(s->recent);
	xfree(s->logits_buf);
	xfree(s->pen_saved);
	xfree(s->pen_tokens);
	xfree(s->cand_buf);
	xfree(s->heap_scores);
	xfree(s->heap_idx);
	memset(s, 0, sizeof(*s));
}

void sampler_set_vocab(sampler *s, int vocab_size) {
	arr_ensure((void **)&(s->logits_buf), (vocab_size), &(s->buf_vocab), sizeof(*(s->logits_buf)));
}

void sampler_set_params(sampler *s, float temp, int top_k, float top_p, float min_p,
						float repeat_penalty, int repeat_last_n) {
	s->temperature	  = temp;
	s->top_k		  = top_k;
	s->top_p		  = top_p;
	s->min_p		  = min_p;
	s->repeat_penalty = repeat_penalty;
	if (repeat_last_n > 0) {
		s->repeat_last_n = repeat_last_n;
		if (repeat_last_n > s->recent_capacity) {
			int32_t *grown = xmalloc((size_t)repeat_last_n * sizeof(int32_t));
			for (int i = 0; i < s->recent_count; i++)
				grown[i] = s->recent[(s->recent_head + i) % s->recent_capacity];
			xfree(s->recent);
			s->recent		   = grown;
			s->recent_head	   = 0;
			s->recent_capacity = repeat_last_n;
		}
	}
}

void sampler_observe(sampler *s, int32_t token) {
	s->observed++;
	if (s->recent_count >= s->recent_capacity) {
		s->recent[s->recent_head] = token;
		s->recent_head			  = (s->recent_head + 1) % s->recent_capacity;
	} else {
		s->recent[(s->recent_head + s->recent_count) % s->recent_capacity] = token;
		s->recent_count++;
	}
}

static int32_t sampler_argmax_f32(const float *logits, int vocab) {
	if (vocab <= 0)
		return 0;
	int32_t best  = 0;
	float	bestv = logits[0];
	for (int i = 1; i < vocab; i++)
		if (logits[i] > bestv) {
			bestv = logits[i];
			best  = i;
		}
	return best;
}

int32_t sampler_argmax(const float *logits, int vocab) {
	return sampler_argmax_f32(logits, vocab);
}

static int top_k_heap(sampler *s, const float *logits, int vocab, int k, sampler_top_k_entry *out) {
	float						**hs_p;
	int32_t						**hi_p;
	int							 *cap_p;
	static _Thread_local float	 *tls_h;
	static _Thread_local int32_t *tls_i;
	static _Thread_local int	  tls_cap;
	if (s) {
		hs_p  = &s->heap_scores;
		hi_p  = &s->heap_idx;
		cap_p = &s->heap_cap;
	} else {
		hs_p  = &tls_h;
		hi_p  = &tls_i;
		cap_p = &tls_cap;
	}
	if (*cap_p < k) {
		*hs_p  = xrealloc(*hs_p, (size_t)k * sizeof(float));
		*hi_p  = xrealloc(*hi_p, (size_t)k * sizeof(int32_t));
		*cap_p = k;
	}

	float	*hs = *hs_p;
	int32_t *hi = *hi_p;

	if (k > vocab)
		k = vocab;
	if (k <= 0)
		return 0;
	int hn = topk_heap_select(logits, vocab, k, hs, hi);
	for (int i = 0; i < hn; i++) {
		out[i].v = hs[i];
		out[i].i = hi[i];
	}
	return hn;
}

static int cmp_desc(const void *a, const void *b) {
	float va = ((const sampler_top_k_entry *)a)->v;
	float vb = ((const sampler_top_k_entry *)b)->v;
	return va < vb ? 1 : va > vb ? -1 : 0;
}

static int top_k_sorted(sampler *s, const float *logits, int vocab, int k,
						sampler_top_k_entry *out) {
	int kept = top_k_heap(s, logits, vocab, k, out);
	qsort(out, kept, sizeof(sampler_top_k_entry), cmp_desc);
	return kept;
}

int sampler_top_k(const float *logits, int vocab, int k, sampler_top_k_entry *out) {
	return top_k_sorted(NULL, logits, vocab, k, out);
}

static int top_all_desc(sampler *s, const float *logits, int vocab, sampler_top_k_entry *out,
						int max_keep) {
	if (max_keep > vocab)
		max_keep = vocab;
	if (max_keep <= 0)
		return 0;
	return top_k_sorted(s, logits, vocab, max_keep, out);
}

static void sampler_pen_ensure(sampler *s, int need) {
	if (need <= s->pen_cap)
		return;
	s->pen_saved  = xrealloc(s->pen_saved, (size_t)need * sizeof(float));
	s->pen_tokens = xrealloc(s->pen_tokens, (size_t)need * sizeof(int32_t));
	s->pen_cap	  = need;
}

static int apply_repeat_penalty(sampler *s, float *mut, int vocab) {
	int n = MIN(s->repeat_last_n, s->recent_count);
	if (n <= 0)
		return 0;
	sampler_pen_ensure(s, n);
	int touched = 0;
	for (int i = s->recent_count - n; i < s->recent_count; i++) {
		int32_t tok = s->recent[(s->recent_head + i) % s->recent_capacity];
		if (tok < 0 || tok >= vocab)
			continue;
		s->pen_tokens[touched] = tok;
		s->pen_saved[touched]  = mut[tok];
		if (mut[tok] > 0)
			mut[tok] /= s->repeat_penalty;
		else
			mut[tok] *= s->repeat_penalty;
		touched++;
	}
	return touched;
}

static int collect_candidates(sampler *s, const float *logits, int vocab,
							  sampler_top_k_entry *arr) {
	int kept;
	if (s->top_k > 0 && s->top_k < vocab) {
		kept = top_k_sorted(s, logits, vocab, s->top_k, arr);
	} else {
		int cap;
		if (s->top_p < 1.0f || s->min_p > 0.0f)
			cap = MIN(vocab, SAMPLER_TOP_FILTER_CAP);
		else
			cap = vocab;
		kept = top_all_desc(s, logits, vocab, arr, cap);
	}
	return kept;
}

static int32_t sample_full_vocab(sampler *s, const float *logits, int vocab) {
	float inv_temp = 1.0f / s->temperature;
	float mx	   = logits[0] * inv_temp;
	for (int i = 1; i < vocab; i++)
		if (logits[i] * inv_temp > mx)
			mx = logits[i] * inv_temp;

	arr_ensure((void **)&(s->logits_buf), (vocab), &(s->buf_vocab), sizeof(*(s->logits_buf)));
	float *exp = s->logits_buf;
	double sum = 0.0;
	for (int i = 0; i < vocab; i++) {
		float e = num_expf(logits[i] * inv_temp - mx);
		exp[i]	= e;
		sum += e;
	}

	double rnd = (double)rng_uniform(&s->rng) * sum;
	double acc = 0.0;
	for (int i = 0; i < vocab; i++) {
		acc += exp[i];
		if (rnd < acc)
			return (int32_t)i;
	}
	return (int32_t)(vocab - 1);
}

static float apply_temperature_softmax(sampler_top_k_entry *arr, int kept, float temperature) {
	float inv_temp = 1.0f / temperature;
	float mx	   = arr[0].v * inv_temp;
	float sum	   = 0.0f;
	for (int i = 0; i < kept; i++) {
		arr[i].v = num_expf((arr[i].v * inv_temp) - mx);
		sum += arr[i].v;
	}
	return sum;
}

static int apply_top_p(sampler_top_k_entry *arr, int kept, float top_p, float sum) {
	if (top_p >= 1.0f)
		return kept;
	float cumulative = 0.0f;
	for (int i = 0; i < kept; i++) {
		cumulative += arr[i].v / sum;
		if (cumulative > top_p)
			return i + 1;
	}
	return kept;
}

static int apply_min_p(sampler_top_k_entry *arr, int kept, float min_p, float sum) {
	if (min_p <= 0.0f)
		return kept;
	float min_prob = min_p * (arr[0].v / sum);
	int	  n		   = 0;
	while (n < kept && (arr[n].v / sum) >= min_prob)
		n++;
	return n > 0 ? n : 1;
}

static int32_t sample_from_candidates(sampler_top_k_entry *arr, int kept, rng *r) {
	if (kept <= 0)
		kept = 1;
	float psum = 0.0f;
	for (int i = 0; i < kept; i++)
		psum += arr[i].v;
	float rnd	   = rng_uniform(r) * psum;
	float acc	   = 0.0f;
	int	  picked_i = kept - 1;
	for (int i = 0; i < kept; i++) {
		acc += arr[i].v;
		if (rnd < acc) {
			picked_i = i;
			break;
		}
	}
	return arr[picked_i].i;
}

static int32_t sample_greedy(const float *logits, int vocab) {
	return sampler_argmax(logits, vocab);
}

static int32_t sample_filtered(sampler *s, const float *logits, int vocab) {
	int need_cands = (s->top_k > 0 && s->top_k < vocab) ? s->top_k : vocab;
	arr_ensure((void **)&(s->cand_buf), (need_cands), &(s->cand_vocab), sizeof(*(s->cand_buf)));
	sampler_top_k_entry *arr  = s->cand_buf;
	int					 kept = collect_candidates(s, logits, vocab, arr);
	if (kept <= 0)
		return -1;

	float sum = apply_temperature_softmax(arr, kept, s->temperature);

	kept = apply_top_p(arr, kept, s->top_p, sum);
	kept = apply_min_p(arr, kept, s->min_p, sum);
	if (kept <= 0)
		kept = 1;

	return sample_from_candidates(arr, kept, &s->rng);
}

int32_t sampler_sample(sampler *s, float *logits, int vocab) {
	int penalized = s->repeat_penalty != 1.0f && s->recent_count > 0;
	int touched	  = penalized ? apply_repeat_penalty(s, logits, vocab) : 0;

	int32_t result;
	if (s->temperature <= 0.0f || s->top_k == 1)
		result = sample_greedy(logits, vocab);
	else if ((s->top_k <= 0 || s->top_k >= vocab) && s->top_p >= 1.0f && s->min_p <= 0.0f)
		result = sample_full_vocab(s, logits, vocab);
	else
		result = sample_filtered(s, logits, vocab);

	for (int i = touched - 1; i >= 0; i--)
		logits[s->pen_tokens[i]] = s->pen_saved[i];
	return result;
}

static bool sampler_is_greedy(const sampler *s) {
	return s->temperature <= 0.0f || s->top_k == 1;
}

bool sampler_device_eligible(const sampler *s, const backend *b, int vocab) {
	if (sampler_is_greedy(s) && s->repeat_penalty == 1.0f)
		return false;
	if (s->repeat_penalty != 1.0f && s->repeat_last_n > DEVICE_SAMPLE_HIST_CAP)
		return false;
	if (sampler_is_greedy(s))
		return backend_can_device_sample(b, vocab, 1, 1.0f, 0.0f);
	return backend_can_device_sample(b, vocab, s->top_k, s->top_p, s->min_p);
}

int sampler_recent_window(const sampler *s, int32_t *out, int cap) {
	int n = MIN(MIN(s->repeat_last_n, s->recent_count), cap);
	for (int i = 0; i < n; i++)
		out[i] = s->recent[(s->recent_head + s->recent_count - n + i) % s->recent_capacity];
	return n;
}

void sampler_device_params(sampler *s, int vocab, int history_slot, device_sample_params *out) {
	bool greedy = sampler_is_greedy(s);
	int	 k_eff	= 0;
	int	 path	= greedy ? DEVICE_SAMPLE_SMALL
						 : device_sample_plan(s->top_k, s->top_p, s->min_p, vocab, &k_eff);
	*out		= (device_sample_params){.path			 = path,
										 .top_k			 = greedy ? 1 : k_eff,
										 .inv_temp		 = greedy ? 1.0f : 1.0f / s->temperature,
										 .top_p			 = greedy ? 1.0f : s->top_p,
										 .min_p			 = greedy ? 0.0f : s->min_p,
										 .uniform_sample = greedy ? 0.0f : rng_uniform(&s->rng),
										 .repeat_penalty = s->repeat_penalty,
										 .repeat_last_n	 = s->repeat_last_n,
										 .history_slot	 = history_slot};
}
