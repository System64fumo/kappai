#ifndef CPU_ATTENTION_DECODE_H
#define CPU_ATTENTION_DECODE_H

static inline int attn_dec_split_groups(int pairs) {
	return pairs > ATTN_DEC_WG / 2 ? 1 : ATTN_DEC_WG / pairs;
}

static inline int attn_dec_n_splits(int n_pos, int n_heads) {
	int chunk = (256 + n_heads - 1) / n_heads;
	if (chunk > 64)
		chunk = 64;
	int n_splits = (n_pos + 16 - 1) / 16;
	if (n_splits > chunk)
		n_splits = chunk;
	return n_splits < 1 ? 1 : n_splits;
}

static inline float attn_dec_tile_max(const float *scor) {
	float mp[ATTN_DEC_WG / 4];
	for (int b = 0; b < ATTN_DEC_WG / 4; b++)
		mp[b] =
			fmaxf(fmaxf(scor[b * 4 + 0], scor[b * 4 + 1]), fmaxf(scor[b * 4 + 2], scor[b * 4 + 3]));
	float m_tile = mp[0];
	for (int b = 1; b < ATTN_DEC_WG / 4; b++)
		m_tile = fmaxf(m_tile, mp[b]);
	return m_tile;
}

static inline void attn_dec_collapse_groups(const float *o_g, const float *l_g, int pairs,
											int split_groups, float *o_split, float *l_split) {
	for (int p = 0; p < pairs; p++) {
		float o0 = o_g[p * 2];
		float o1 = o_g[p * 2 + 1];
		for (int g = 1; g < split_groups; g++) {
			o0 += o_g[((size_t)g * pairs + p) * 2];
			o1 += o_g[((size_t)g * pairs + p) * 2 + 1];
		}
		o_split[p * 2]	   = o0;
		o_split[p * 2 + 1] = o1;
	}
	float l = l_g[0];
	for (int g = 1; g < split_groups; g++)
		l += l_g[(size_t)g * pairs];
	*l_split = l;
}

static inline void attn_dec_merge_splits(const float *o_s, const float *l_s, const float *m_s,
										 float *red, int n_splits, int pairs, float *out_h) {
	if (n_splits == 1) {
		float inv = l_s[0] > 0.0f ? 1.0f / l_s[0] : 0.0f;
		for (int p = 0; p < pairs; p++) {
			out_h[2 * p]	 = o_s[p * 2] * inv;
			out_h[2 * p + 1] = o_s[p * 2 + 1] * inv;
		}
		return;
	}
	for (int i = 0; i < ATTN_DEC_WG; i++)
		red[i] = i < n_splits ? m_s[i] : -INFINITY;
	for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
		for (int i = 0; i < r; i++)
			red[i] = fmaxf(red[i], red[i + r]);
	float m_max = red[0];
	float w[64];
	for (int i = 0; i < ATTN_DEC_WG; i++)
		w[i] = (i < n_splits && m_s[i] != -INFINITY && m_max != -INFINITY)
				   ? num_expf(m_s[i] - m_max)
				   : 0.0f;
	for (int i = 0; i < ATTN_DEC_WG; i++)
		red[i] = i < n_splits ? w[i] * l_s[i] : 0.0f;
	for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
		for (int i = 0; i < r; i++)
			red[i] += red[i + r];
	float l		= red[0];
	float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
	for (int p = 0; p < pairs; p++) {
		float o0 = 0.0f;
		float o1 = 0.0f;
		for (int s = 0; s < n_splits; s++) {
			o0 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2], o0);
			o1 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2 + 1], o1);
		}
		out_h[2 * p]	 = o0 * inv_l;
		out_h[2 * p + 1] = o1 * inv_l;
	}
}

#endif
