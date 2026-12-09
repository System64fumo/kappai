#ifndef SAMPLER_H
#define SAMPLER_H

#include "backend/backend.h"
#include "common.h"

typedef struct {
	uint64_t s[4];
} rng;

typedef struct {
	float v;
	int	  i;
} sampler_top_k_entry;

typedef struct {
	float				 temperature;
	int					 top_k;
	float				 top_p;
	float				 min_p;
	float				 repeat_penalty;
	int					 repeat_last_n;
	rng					 rng;
	int32_t				*recent;
	int					 recent_count;
	uint64_t			 observed;
	int					 recent_capacity;
	int					 recent_head;
	float				*logits_buf;
	float				*pen_saved;
	int32_t				*pen_tokens;
	int					 pen_cap;
	sampler_top_k_entry *cand_buf;
	int					 buf_vocab;
	int					 cand_vocab;
	float				*heap_scores;
	int32_t				*heap_idx;
	int					 heap_cap;
} sampler;

void	sampler_init(sampler *s, uint64_t seed);
void	sampler_clone(sampler *dst, const sampler *src);
void	sampler_free(sampler *s);
void	sampler_set_params(sampler *s, float temp, int top_k, float top_p, float min_p,
						   float repeat_penalty, int repeat_last_n);
void	sampler_set_vocab(sampler *s, int vocab_size);
void	sampler_observe(sampler *s, int32_t token);
int32_t sampler_sample(sampler *s, float *logits, int vocab);
int32_t sampler_argmax(const float *logits, int vocab);
bool	sampler_device_eligible(const sampler *s, const backend *b, int vocab);
void	sampler_device_params(sampler *s, int vocab, int history_slot, device_sample_params *out);
int		sampler_recent_window(const sampler *s, int32_t *out, int cap);

int sampler_top_k(const float *logits, int vocab, int k, sampler_top_k_entry *out);

#endif
