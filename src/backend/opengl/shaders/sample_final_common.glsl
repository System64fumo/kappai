#ifndef SAMPLE_FINAL_COMMON_GLSL
#define SAMPLE_FINAL_COMMON_GLSL

void sample_final_pick(float weights[SAMPLE_K_MAX], uint toks[SAMPLE_K_MAX], int k, int slot,
					   float top_p, float min_p, float uniform_sample, int hist_base) {
	float sum = 0.0;
	for (int i = 0; i < k; i++)
		sum += weights[i];

	int kept = k;
	if (top_p < 1.0) {
		float cumulative = 0.0;
		for (int i = 0; i < k; i++) {
			cumulative += weights[i] / sum;
			if (cumulative > top_p) {
				kept = i + 1;
				break;
			}
		}
	}
	if (min_p > 0.0) {
		float min_prob = min_p * (weights[0] / sum);
		int	  n_keep   = 0;
		while (n_keep < kept && (weights[n_keep] / sum) >= min_prob)
			n_keep++;
		kept = n_keep > 0 ? n_keep : 1;
	}

	float psum = 0.0;
	for (int i = 0; i < kept; i++)
		psum += weights[i];
	float target = uniform_sample * psum;
	float acc	 = 0.0;
	int	  picked = kept - 1;
	for (int i = 0; i < kept; i++) {
		acc += weights[i];
		if (target < acc) {
			picked = i;
			break;
		}
	}

	uint tok		   = toks[picked];
	reg_idx[slot]	   = tok;
	readback_idx[slot] = tok;

	uint base			   = uint(hist_base);
	uint head			   = hist[base + 1u];
	hist[base + 2u + head] = tok;
	hist[base + 1u]		   = (head + 1u) % 1024u;
}

#endif
