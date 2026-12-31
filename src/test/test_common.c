#include "test_core.h"
#include "test_synth_gguf.h"

#include <stdarg.h>
#include <unistd.h>

static op_stat g_stats[OPFAM_COUNT];
static int	   g_use_color = 1;

const char *verdict_str(verdict v) {
	static const char *names[] = {
		[V_PASS] = "PASS",
		[V_FAIL] = "FAIL",
		[V_SKIP] = "SKIP",
	};
	if (v >= V_COUNT)
		return "?";
	return names[v];
}

void color_init(void) {
	g_use_color = isatty(STDOUT_FILENO) ? 1 : 0;
}

const char *verdict_color(verdict v) {
	if (!g_use_color)
		return "";
	static const char *colors[] = {
		[V_PASS] = "\033[32m",
		[V_FAIL] = "\033[31m",
		[V_SKIP] = "\033[90m",
	};
	if (v >= V_COUNT)
		return "";
	return colors[v];
}

const char *color_reset(void) {
	return g_use_color ? "\033[0m" : "";
}

const char *color_dim(void) {
	return g_use_color ? "\033[2m" : "";
}

const char *color_bold(void) {
	return g_use_color ? "\033[1m" : "";
}

const char *color_gray(void) {
	return g_use_color ? "\033[90m" : "";
}

const char *color_white(void) {
	return g_use_color ? "\033[97m" : "";
}

const char *color_efficiency(double eff) {
	if (!g_use_color)
		return "";
	if (eff < 15.0)
		return "\033[90m";
	if (eff < 25.0)
		return "\033[31m";
	if (eff < 80.0)
		return "\033[38;5;208m";
	if (eff < 105.0)
		return "\033[32m";
	return "\033[94m";
}

const char *op_family_name(op_family f) {
	static const char *names[] = {
		[OPFAM_MATMUL]			 = "matmul",
		[OPFAM_EMBD_LOOKUP]		 = "embd_lookup",
		[OPFAM_RMSNORM]			 = "rmsnorm",
		[OPFAM_RMSNORM_PER_HEAD] = "rmsnorm_per_head",
		[OPFAM_RMSNORM_NOWEIGHT] = "rmsnorm_noweight",
		[OPFAM_ROPE]			 = "rope",
		[OPFAM_ROPE_EXT]		 = "rope_ext",
		[OPFAM_ADD_INPLACE]		 = "add_inplace",
		[OPFAM_FFN_ACTIVATE]	 = "ffn_activate",
		[OPFAM_FFN_ACTIVATE_EX]	 = "ffn_activate_ex",
		[OPFAM_ATTENTION]		 = "attention",
		[OPFAM_ATTENTION_SWA]	 = "attention_swa",
		[OPFAM_ATTENTION_MLA]	 = "attention_mla",
		[OPFAM_KV_PUT]			 = "kv_put",
		[OPFAM_ARGMAX]			 = "argmax",
		[OPFAM_ARCH_LAYER]		 = "arch.single_layer",
		[OPFAM_ARCH_PIPELINE]	 = "arch.pipeline",
		[OPFAM_QUANT]			 = "quant",
		[OPFAM_DEQUANT_WEIGHT]	 = "dequant_weight",
		[OPFAM_DEQUANT_PARITY]	 = "dequant_parity",
		[OPFAM_ARCH_DECODE]		 = "arch.decode_chain",
		[OPFAM_ARCH_COMPOUND]	 = "arch.error_compound",
		[OPFAM_ARCH_GENERATE]	 = "arch.generate",
		[OPFAM_MATMUL_RESIDUAL]	 = "matmul_residual",
		[OPFAM_MATMUL_FFN_DOWN]	 = "matmul_ffn_down",
		[OPFAM_ROPE_QK]			 = "rope_qk",
		[OPFAM_BATCH_PARITY]	 = "batch_parity",
		[OPFAM_EDGE_CASE]		 = "edge_case",
		[OPFAM_REPACK_PARITY]	 = "repack_parity",
		[OPFAM_KV_QUANT_PARITY]	 = "kv_quant_parity",
		[OPFAM_RMSNORM_ADD]		 = "rmsnorm_add",
		[OPFAM_PLE_COMBINE]		 = "ple_combine",
		[OPFAM_SAMPLER]			 = "sampler",
		[OPFAM_TOKENIZER]		 = "tokenizer",
		[OPFAM_HYBRID_STATE]	 = "hybrid_state",
		[OPFAM_ORCHESTRATION]	 = "orchestration",
		[OPFAM_MOE_STREAM]		 = "moe_stream",
		[OPFAM_TOOLCALL]		 = "toolcall",
		[OPFAM_REAL_SHAPE]		 = "real_shape",
		[OPFAM_HCS]				 = "hcs",
		[OPFAM_MEMPOOL]			 = "mempool",
		[OPFAM_MOE_TIER]		 = "moe_tier",
		[OPFAM_PLAN]			 = "plan",
		[OPFAM_HC_INIT]			 = "hc_init",
		[OPFAM_HC_PRE]			 = "hc_pre",
		[OPFAM_HC_POST]			 = "hc_post",
		[OPFAM_HC_FINAL]		 = "hc_final",
		[OPFAM_KDA]				 = "kda",
		[OPFAM_MLA_ABSORBED]	 = "mla_absorbed",
		[OPFAM_GDN]				 = "gdn",
	};
	if (f >= OPFAM_COUNT)
		return "?";
	return names[f];
}

static result_entry g_results[OPFAM_COUNT][MAX_RESULTS_PER_FAMILY];
static int			g_results_count[OPFAM_COUNT];

int g_pass = 0, g_fail = 0, g_skip = 0;

static char g_debug_buf[512];

void stats_reset(void) {
	memset(g_stats, 0, sizeof(g_stats));
	memset(g_results_count, 0, sizeof(g_results_count));
	g_pass = g_fail = g_skip = 0;
	g_debug_buf[0]			 = '\0';
}

void compute_debug(const float *y_ref, const float *y_got, int n) {
	g_debug_buf[0] = '\0';
	if (!y_ref || !y_got || n <= 0)
		return;

	float  r_min	= 0;
	float  r_max	= 0;
	float  r_maxabs = 0;
	double r_sum	= 0;
	int	   r_nf		= 0;
	int	   r_valid	= 0;
	for (int i = 0; i < n; i++) {
		float v = y_ref[i];
		if (!isfinite(v)) {
			r_nf++;
			continue;
		}
		if (!r_valid) {
			r_min = r_max = v;
			r_maxabs	  = fabsf(v);
			r_valid		  = 1;
		} else {
			if (v < r_min)
				r_min = v;
			if (v > r_max)
				r_max = v;
			if (fabsf(v) > r_maxabs)
				r_maxabs = fabsf(v);
		}
		r_sum += (double)v;
	}
	float r_mean = r_valid ? (float)(r_sum / n) : 0.0f;

	float  g_min	= 0;
	float  g_max	= 0;
	float  g_maxabs = 0;
	double g_sum	= 0;
	int	   g_nf		= 0;
	int	   g_valid	= 0;
	for (int i = 0; i < n; i++) {
		float v = y_got[i];
		if (!isfinite(v)) {
			g_nf++;
			continue;
		}
		if (!g_valid) {
			g_min = g_max = v;
			g_maxabs	  = fabsf(v);
			g_valid		  = 1;
		} else {
			if (v < g_min)
				g_min = v;
			if (v > g_max)
				g_max = v;
			if (fabsf(v) > g_maxabs)
				g_maxabs = fabsf(v);
		}
		g_sum += (double)v;
	}
	float g_mean = g_valid ? (float)(g_sum / n) : 0.0f;

	int	   n_valid_diff = 0;
	float *diffs		= xnew(float, (size_t)n);
	for (int i = 0; i < n; i++) {
		if (!isfinite(y_ref[i]) || !isfinite(y_got[i]))
			continue;
		diffs[n_valid_diff++] = fabsf(y_ref[i] - y_got[i]);
	}
	for (int i = 1; i < n_valid_diff; i++) {
		float key = diffs[i];
		int	  j	  = i - 1;
		while (j >= 0 && diffs[j] > key) {
			diffs[j + 1] = diffs[j];
			j--;
		}
		diffs[j + 1] = key;
	}
	float p50  = n_valid_diff > 0 ? diffs[n_valid_diff / 2] : 0;
	float p90  = n_valid_diff > 0 ? diffs[(n_valid_diff * 90) / 100] : 0;
	float p99  = n_valid_diff > 0 ? diffs[(n_valid_diff * 99) / 100] : 0;
	float pmax = n_valid_diff > 0 ? diffs[n_valid_diff - 1] : 0;
	xfree(diffs);

	const int dbg_cap = (int)sizeof(g_debug_buf);

	int off = snprintf(g_debug_buf, sizeof(g_debug_buf),
					   "REF:  min=%+.4e  max=%+.4e  mean=%+.4e  |max|=%.4e  nf=%d/%d\n"
					   "TGT:  min=%+.4e  max=%+.4e  mean=%+.4e  |max|=%.4e  nf=%d/%d\n"
					   "err:  p50=%.3e  p90=%.3e  p99=%.3e  max=%.3e  (%d valid)",
					   r_min, r_max, r_mean, r_maxabs, r_nf, n, g_min, g_max, g_mean, g_maxabs,
					   g_nf, n, p50, p90, p99, pmax, n_valid_diff);
	if (off < 0)
		off = 0;
	if (off > dbg_cap)
		off = dbg_cap;

	if (g_nf > 0) {
		for (int i = 0; i < n; i++) {
			if (!isfinite(y_got[i])) {
				int rem = dbg_cap - off;
				if (rem > 0)
					off += snprintf(g_debug_buf + off, (size_t)rem,
									"\nfirst NaN/Inf: TGT[%d]=%f (REF=%f)", i, y_got[i],
									i < n ? y_ref[i] : 0.0f);
				if (off > dbg_cap)
					off = dbg_cap;
				break;
			}
		}
	}

	int shown = 0;
	for (int i = 0; i < n && shown < 3; i++) {
		if (!isfinite(y_got[i]) || !isfinite(y_ref[i]))
			continue;
		float diff	= fabsf(y_ref[i] - y_got[i]);
		float scale = fmaxf(fabsf(y_ref[i]), fabsf(y_got[i]));
		if (scale > 1e-8f && diff / scale > 0.01f) {
			int rem = dbg_cap - off;
			if (rem > 0)
				off += snprintf(g_debug_buf + off, (size_t)rem, "%s[%d] REF=%+.6f TGT=%+.6f",
								shown == 0 ? "\nmismatch: " : ", ", i, y_ref[i], y_got[i]);
			if (off > dbg_cap)
				off = dbg_cap;
			shown++;
		}
	}

	if (n <= 16 && n > 0) {
		int rem = dbg_cap - off;
		if (rem > 0)
			off += snprintf(g_debug_buf + off, (size_t)rem, "\nelement dump:");
		if (off > dbg_cap)
			off = dbg_cap;
		for (int i = 0; i < n; i++) {
			int rem2 = dbg_cap - off;
			if (rem2 <= 0)
				break;
			off += snprintf(g_debug_buf + off, (size_t)rem2,
							"\n  [%2d] REF=%+.6e  TGT=%+.6e  diff=%.3e", i, y_ref[i], y_got[i],
							isfinite(y_ref[i]) && isfinite(y_got[i]) ? fabsf(y_ref[i] - y_got[i])
																	 : (float)INFINITY);
			if (off > dbg_cap)
				off = dbg_cap;
		}
	}
}

void record_result(op_family fam, const char *label, verdict v, const char *detail) {
	int idx = g_results_count[fam];
	if (idx < MAX_RESULTS_PER_FAMILY) {
		result_entry *e = &g_results[fam][idx];
		snprintf(e->label, sizeof(e->label), "%s", label);
		e->v = v;
		snprintf(e->detail, sizeof(e->detail), "%s", detail ? detail : "");
		snprintf(e->debug, sizeof(e->debug), "%s", g_debug_buf);
		g_results_count[fam]++;
		g_debug_buf[0] = '\0';
	}

	g_stats[fam].calls++;
	g_stats[fam].cnt[v]++;
	switch (v) {
	case V_PASS:
		g_pass++;
		break;
	case V_FAIL:
		g_fail++;
		break;
	case V_SKIP:
		g_skip++;
		break;
	default:
		break;
	}
}

void record_resultf(op_family fam, const char *label, int ok, const char *fmt, ...) {
	char	detail[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(detail, sizeof(detail), fmt, ap);
	va_end(ap);
	record_result(fam, label, ok ? V_PASS : V_FAIL, detail);
}

void flush_family(op_family fam) {
	int n = g_results_count[fam];
	if (n == 0)
		return;

	int pass = g_stats[fam].cnt[V_PASS];
	int fail = g_stats[fam].cnt[V_FAIL];
	int skip = g_stats[fam].cnt[V_SKIP];

	printf("\n%s:\n", op_family_name(fam));

	for (int i = 0; i < n; i++) {
		result_entry *e = &g_results[fam][i];
		if (e->v == V_PASS)
			continue;
		printf("  %s[%-5s]%s %-44s\n", verdict_color(e->v), verdict_str(e->v), color_reset(),
			   e->label);
		if (e->detail[0])
			printf("  %s       %s%s\n", color_dim(), e->detail, color_reset());
		if (e->debug[0]) {
			char *line = e->debug;
			char *nl;
			while ((nl = strchr(line, '\n')) != NULL) {
				*nl = '\0';
				printf("  %s       %s%s\n", color_dim(), line, color_reset());
				*nl	 = '\n';
				line = nl + 1;
			}
			if (*line)
				printf("  %s       %s%s\n", color_dim(), line, color_reset());
		}
	}
	printf("  %s-- %d tests:%s ", color_bold(), n, color_reset());
	if (fail == 0 && skip == 0) {
		printf("%sall PASS%s", verdict_color(V_PASS), color_reset());
	} else {
		printf("%s%d PASS%s", verdict_color(V_PASS), pass, color_reset());
		if (fail)
			printf(", %s%d FAIL%s", verdict_color(V_FAIL), fail, color_reset());
		if (skip)
			printf(", %s%d SKIP%s", verdict_color(V_SKIP), skip, color_reset());
	}
	printf("%s\n", color_reset());

	g_results_count[fam] = 0;
}

float max_abs_diff_at(const float *a, const float *b, int n, int *at) {
	float mx = 0.0f;
	int	  mi = -1;
	for (int i = 0; i < n; i++) {
		float d = fabsf(a[i] - b[i]);
		if (d > mx) {
			mx = d;
			mi = i;
		}
	}
	if (at)
		*at = mi;
	return mx;
}

float max_abs_val(const float *a, int n) {
	float mx = 0.0f;
	for (int i = 0; i < n; i++) {
		float v = fabsf(a[i]);
		if (v > mx)
			mx = v;
	}
	return mx;
}

int count_nonfinite(const float *a, int n) {
	int c = 0;
	for (int i = 0; i < n; i++)
		if (!isfinite(a[i]))
			c++;
	return c;
}

void describe_nonfinite(const float *a, int n, int stride_hint, char *out, size_t out_sz) {
	int	   shown = 0;
	size_t off	 = 0;
	off += (size_t)snprintf(out + off, out_sz - off, "non-finite at idx");
	for (int i = 0; i < n && shown < 8; i++) {
		if (isfinite(a[i]))
			continue;
		if (stride_hint > 0)
			off += (size_t)snprintf(out + off, out_sz - off, " %d(head %d,d %d)", i,
									i / stride_hint, i % stride_hint);
		else
			off += (size_t)snprintf(out + off, out_sz - off, " %d", i);
		if (off + 16 >= out_sz)
			break;
		shown++;
	}
	int total = count_nonfinite(a, n);
	if (total > shown)
		snprintf(out + off, out_sz - off, " ... (+%d)", total - shown);
}

float max_combined_ratio_at(const float *a, const float *b, int n, float atol, float rtol,
							int *at) {
	float mx = 0.0f;
	int	  mi = -1;
	for (int i = 0; i < n; i++) {
		float diff	= fabsf(a[i] - b[i]);
		float scale = fmaxf(fabsf(a[i]), fabsf(b[i]));
		float denom = atol + (rtol * scale);
		float ratio = denom > 0.0f ? diff / denom : (diff > 0.0f ? INFINITY : 0.0f);
		if (ratio > mx) {
			mx = ratio;
			mi = i;
		}
	}
	if (at)
		*at = mi;
	return mx;
}

verdict classify_output(const char *tol_kind, const float *y_ref, const float *y_got, int n,
						status_code tgt_status, char *detail, size_t detail_sz) {
	if (tgt_status == ERR_UNSUPPORTED) {
		snprintf(detail, detail_sz, "missing native implementation");
		return V_SKIP;
	}
	if (tgt_status != OK) {
		snprintf(detail, detail_sz, "op status=%d (returned error)", tgt_status);
		return V_FAIL;
	}

	int nf = count_nonfinite(y_got, n);
	if (nf > 0) {
		char where[192];
		describe_nonfinite(y_got, n, 0, where, sizeof(where));
		snprintf(detail, detail_sz, "%d/%d non-finite (NaN/Inf) values in output;%s", nf, n, where);
		return V_FAIL;
	}

	float ref_mag = max_abs_val(y_ref, n);
	float got_mag = max_abs_val(y_got, n);
	if (got_mag < NULL_MAGNITUDE && ref_mag > REF_MAGNITUDE_MIN) {
		snprintf(detail, detail_sz, "output is all-zeros/null (got_mag=%g, ref_mag=%g)", got_mag,
				 ref_mag);
		return V_FAIL;
	}

	if (!tol_kind || strcmp(tol_kind, "kv_quant") != 0) {
		int ndiff = 0;
		int first = -1;
		for (int i = 0; i < n; i++) {
			uint32_t a, b;
			memcpy(&a, &y_ref[i], sizeof(a));
			memcpy(&b, &y_got[i], sizeof(b));
			if (a != b) {
				if (first < 0)
					first = i;
				ndiff++;
			}
		}
		if (ndiff == 0) {
			snprintf(detail, detail_sz, "bit-identical (%d values)", n);
			return V_PASS;
		}
		snprintf(detail, detail_sz,
				 "%d/%d values differ in low bits (not bit-identical); first@%d ref=%.9g got=%.9g",
				 ndiff, n, first, first >= 0 ? y_ref[first] : 0.0f,
				 first >= 0 ? y_got[first] : 0.0f);
		return V_FAIL;
	}

	float atol;
	float rtol;
	int	  is_exact_band = (tol_kind && tol_kind[0] == 'e');
	int	  is_kv_quant	= (tol_kind && strcmp(tol_kind, "kv_quant") == 0);
	if (is_exact_band) {
		atol = EPS_EXACT;
		rtol = 0.0f;
	} else if (is_kv_quant) {
		atol = ATOL_KV_QUANT;
		rtol = RTOL_KV_QUANT;
	} else {
		atol = ATOL_LOOSE + (RTOL_NORM_LOOSE * ref_mag);
		rtol = RTOL_LOOSE;
	}

	int	  at	  = -1;
	float ratio	  = max_combined_ratio_at(y_ref, y_got, n, atol, rtol, &at);
	float abs_err = max_abs_diff_at(y_ref, y_got, n, NULL);

	if (is_kv_quant) {
		if (ratio <= 1.0f) {
			snprintf(detail, detail_sz,
					 "max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f "
					 "(within quantized-cache band, expected quantization loss)",
					 abs_err, at, at >= 0 ? y_ref[at] : 0.0f, at >= 0 ? y_got[at] : 0.0f, ratio);
			return V_PASS;
		}
		snprintf(detail, detail_sz,
				 "max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f "
				 "(exceeds quantized-cache tolerance)",
				 abs_err, at, at >= 0 ? y_ref[at] : 0.0f, at >= 0 ? y_got[at] : 0.0f, ratio);
		return V_FAIL;
	}

	float exact_atol;
	float exact_rtol;
	if (is_exact_band) {
		exact_atol = EPS_EXACT;
		exact_rtol = 0.0f;
	} else {
		exact_atol = ATOL_EXACT;
		exact_rtol = RTOL_EXACT;
	}
	float ratio_exact = max_combined_ratio_at(y_ref, y_got, n, exact_atol, exact_rtol, NULL);
	if (ratio_exact <= 1.0f) {
		snprintf(detail, detail_sz, "max_abs=%.3e@%d ref=%+.6f got=%+.6f (exact match)", abs_err,
				 at, at >= 0 ? y_ref[at] : 0.0f, at >= 0 ? y_got[at] : 0.0f);
		return V_PASS;
	}

	if (ratio <= 1.0f) {
		snprintf(detail, detail_sz,
				 "max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f "
				 "(within tolerance)",
				 abs_err, at, at >= 0 ? y_ref[at] : 0.0f, at >= 0 ? y_got[at] : 0.0f, ratio);
		return V_PASS;
	}

	snprintf(detail, detail_sz,
			 "max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f "
			 "(exceeds loose band, too lossy)",
			 abs_err, at, at >= 0 ? y_ref[at] : 0.0f, at >= 0 ? y_got[at] : 0.0f, ratio);
	return V_FAIL;
}

verdict classify_batch_numeric(const float *a, const float *b, int n, char *detail,
							   size_t detail_sz) {
	int nf = count_nonfinite(b, n);
	if (nf > 0) {
		char where[192];
		describe_nonfinite(b, n, 0, where, sizeof(where));
		snprintf(detail, detail_sz, "%d/%d non-finite values;%s", nf, n, where);
		return V_FAIL;
	}
	if (max_abs_val(b, n) < NULL_MAGNITUDE && max_abs_val(a, n) > REF_MAGNITUDE_MIN) {
		snprintf(detail, detail_sz, "output is all-zeros/null");
		return V_FAIL;
	}
	int	  at	= -1;
	float diff	= max_abs_diff_at(a, b, n, &at);
	float ratio = max_combined_ratio_at(a, b, n, ATOL_BATCH, RTOL_BATCH, &at);
	if (ratio <= 1.0f) {
		snprintf(
			detail, detail_sz,
			"batch-independent within tolerance max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f",
			diff, at, at >= 0 ? a[at] : 0.0f, at >= 0 ? b[at] : 0.0f, ratio);
		return V_PASS;
	}
	snprintf(detail, detail_sz,
			 "differs beyond batch tolerance max_abs=%.3e@%d ref=%+.6f got=%+.6f tol_ratio=%.3f",
			 diff, at, at >= 0 ? a[at] : 0.0f, at >= 0 ? b[at] : 0.0f, ratio);
	return V_FAIL;
}

static uint64_t g_seed;
uint32_t		next_u32(void) {
	g_seed ^= g_seed << 13;
	g_seed ^= g_seed >> 7;
	g_seed ^= g_seed << 17;
	return (uint32_t)(g_seed >> 16);
}
void seed_test_rng(uint64_t s) {
	g_seed = s ? s : 0x9E3779B97F4A7C15ULL;
}

static inline uint32_t test_f32_to_bits(float f) {
	uint32_t b;
	memcpy(&b, &f, sizeof(b));
	return b;
}

static inline float test_f32_from_bits(uint32_t b) {
	float f;
	memcpy(&f, &b, sizeof(f));
	return f;
}

float test_f16_to_f32(uint16_t h) {
	uint32_t w			  = (uint32_t)h << 16;
	uint32_t sign		  = w & 0x80000000u;
	uint32_t two_w		  = w + w;
	uint32_t exp_offset	  = 0xE0u << 23;
	float	 exp_scale	  = 0x1.0p-112f;
	float	 normalized	  = test_f32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
	uint32_t magic_mask	  = 126u << 23;
	float	 denormalized = test_f32_from_bits((two_w >> 17) | magic_mask) - 0.5f;
	uint32_t cutoff		  = 1u << 27;
	uint32_t bits = two_w < cutoff ? test_f32_to_bits(denormalized) : test_f32_to_bits(normalized);
	return test_f32_from_bits(sign | bits);
}

uint16_t test_f32_to_f16(float f) {
	float	 base	= (fabsf(f) * 0x1.0p+112f) * 0x1.0p-110f;
	uint32_t w		= test_f32_to_bits(f);
	uint32_t shl1_w = w + w;
	uint32_t sign	= w & 0x80000000u;
	uint32_t bias	= shl1_w & 0xFF000000u;
	if (bias < 0x71000000u)
		bias = 0x71000000u;
	base			   = test_f32_from_bits((bias >> 1) + 0x07800000u) + base;
	uint32_t bits	   = test_f32_to_bits(base);
	uint32_t exp_bits  = (bits >> 13) & 0x7C00u;
	uint32_t mant_bits = bits & 0x0FFFu;
	uint32_t nonsign   = exp_bits + mant_bits;
	return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

void fill_random_blocks(void *blocks, int n_blocks, size_t block_bytes, uint32_t type) {
	uint8_t *bp = blocks;
	for (int i = 0; i < n_blocks; i++) {
		for (size_t j = 0; j < block_bytes; j++)
			bp[j] = (uint8_t)(next_u32() & 0xFF);

		if (type == GGML_TYPE_Q8_0)
			for (size_t j = 2; j < block_bytes; j++)
				if ((int8_t)bp[j] == (int8_t)0x80)
					bp[j] = (uint8_t)0x81;

		float	 d_val = 0.0005f + (0.02f * ((next_u32() % 997) / 997.0f));
		uint16_t d16   = test_f32_to_f16(d_val);
		if (type == GGML_TYPE_Q2_K) {
			memcpy(bp + 80, &d16, 2);
			memcpy(bp + 82, &d16, 2);
		} else if (type == GGML_TYPE_TQ1_0) {
			memcpy(bp + 52, &d16, 2);
		} else if (type == GGML_TYPE_TQ2_0) {
			memcpy(bp + 64, &d16, 2);
		} else if (type == GGML_TYPE_IQ1_M) {
			for (int j = 0; j < 4; j++)
				bp[49 + (2 * j)] =
					(uint8_t)((bp[49 + (2 * j)] & 0x0F) | (((d16 >> (4 * j)) & 0xF) << 4));
		} else if (type == GGML_TYPE_Q6_K) {
			memcpy(bp + 208, &d16, 2);
		} else if (type == GGML_TYPE_Q3_K) {
			memcpy(bp + 108, &d16, 2);
		} else {
			memcpy(bp, &d16, 2);
			if (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1) {
				float	 m_val = -0.01f + (0.02f * ((next_u32() % 997) / 997.0f));
				uint16_t m16   = test_f32_to_f16(m_val);
				memcpy(bp + 2, &m16, 2);
			} else if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
				float	 dmin_val = 0.0002f + (0.005f * ((next_u32() % 997) / 997.0f));
				uint16_t dmin16	  = test_f32_to_f16(dmin_val);
				memcpy(bp + 2, &dmin16, 2);
			}
		}
		bp += block_bytes;
	}
}

void fill_random_f32(float *x, int n, float scale) {
	for (int i = 0; i < n; i++) {
		int32_t r = (int32_t)(next_u32() % 2001) - 1000;
		x[i]	  = (float)r * (scale / 1000.0f);
	}
}

void fill_random_f16(uint16_t *x, int n) {
	for (int i = 0; i < n; i++) {
		int32_t r = (int32_t)(next_u32() % 2001) - 1000;
		x[i]	  = test_f32_to_f16((float)r / 1000.0f);
	}
}

void fill_random_bf16(uint16_t *x, int n) {
	for (int i = 0; i < n; i++) {
		int32_t	 r = (int32_t)(next_u32() % 2001) - 1000;
		float	 f = (float)r / 1000.0f;
		uint32_t bits;
		memcpy(&bits, &f, sizeof(bits));
		x[i] = (uint16_t)(bits >> 16);
	}
}

status_code test_repack(backend *b, uint32_t src_type, const void *src, void *dst, int n_rows,
						int k) {
	if (!b || !b->repack_weight)
		return ERR_UNSUPPORTED;
	return b->repack_weight(b, src_type, src, dst, n_rows, k);
}

typedef struct {
	uint32_t repacked;
	uint32_t base;
} test_repack_type;

static const test_repack_type TEST_REPACK_TYPES[] = {
	{GGML_TYPE_Q4_0_REPACKED, GGML_TYPE_Q4_0},		 {GGML_TYPE_Q8_0_REPACKED, GGML_TYPE_Q8_0},
	{GGML_TYPE_IQ4_NL_REPACKED, GGML_TYPE_IQ4_NL},	 {GGML_TYPE_IQ3_S_REPACKED, GGML_TYPE_IQ3_S},
	{GGML_TYPE_Q4_K_REPACKED, GGML_TYPE_Q4_K},		 {GGML_TYPE_Q5_K_REPACKED, GGML_TYPE_Q5_K},
	{GGML_TYPE_Q6_K_REPACKED, GGML_TYPE_Q6_K},		 {GGML_TYPE_Q4_1_REPACKED, GGML_TYPE_Q4_1},
	{GGML_TYPE_Q5_0_REPACKED, GGML_TYPE_Q5_0},		 {GGML_TYPE_Q5_1_REPACKED, GGML_TYPE_Q5_1},
	{GGML_TYPE_IQ2_XXS_REPACKED, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_S_REPACKED, GGML_TYPE_IQ2_S},
	{GGML_TYPE_IQ3_XXS_REPACKED, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ4_XS_REPACKED, GGML_TYPE_IQ4_XS},
	{GGML_TYPE_Q3_K_REPACKED, GGML_TYPE_Q3_K},		 {GGML_TYPE_Q2_K_REPACKED, GGML_TYPE_Q2_K},
	{GGML_TYPE_IQ2_XS_REPACKED, GGML_TYPE_IQ2_XS},	 {GGML_TYPE_IQ1_S_REPACKED, GGML_TYPE_IQ1_S},
	{GGML_TYPE_IQ1_M_REPACKED, GGML_TYPE_IQ1_M},	 {GGML_TYPE_TQ1_0_REPACKED, GGML_TYPE_TQ1_0},
	{GGML_TYPE_TQ2_0_REPACKED, GGML_TYPE_TQ2_0},	 {GGML_TYPE_Q1_0_REPACKED, GGML_TYPE_Q1_0},
	{GGML_TYPE_Q2_0_REPACKED, GGML_TYPE_Q2_0},
};

static const test_repack_type *test_repack_type_for(uint32_t type) {
	for (size_t i = 0; i < ARRAY_LEN(TEST_REPACK_TYPES); i++)
		if (TEST_REPACK_TYPES[i].repacked == type)
			return &TEST_REPACK_TYPES[i];
	return NULL;
}

int test_repack_base_type(uint32_t type, uint32_t *base_type_out) {
	const test_repack_type *info = test_repack_type_for(type);
	*base_type_out				 = info ? info->base : type;
	return info != NULL;
}

int test_repack_n_align(uint32_t type) {
	return test_repack_type_for(type) ? 8 : 1;
}

static void *test_make_weight_impl(backend *b, const qtype_info *qt, int n_rows, int k,
								   size_t *out_bytes, void **base_out) {
	int bpr = k / qt->block;

	uint32_t base_type;
	if (base_out)
		*base_out = NULL;
	if (test_repack_base_type(qt->type, &base_type)) {
		int	   n_pad	  = (n_rows + 7) & ~7;
		size_t base_bytes = ggml_row_size(base_type, (size_t)k) / (size_t)bpr;
		int	   n_base	  = n_pad * bpr;
		void  *base		  = xcalloc((size_t)n_base, base_bytes);
		fill_random_blocks(base, n_base, base_bytes, base_type);

		size_t bytes = (size_t)n_pad * ggml_row_size(qt->type, (size_t)k);
		void  *buf	 = xmalloc(bytes);
		if (test_repack(b, base_type, base, buf, n_pad, k) != OK) {
			xfree(base);
			xfree(buf);
			if (out_bytes)
				*out_bytes = 0;
			return NULL;
		}
		if (base_out)
			*base_out = base;
		else
			xfree(base);
		if (out_bytes)
			*out_bytes = bytes;
		return buf;
	}

	if (qt->type == GGML_TYPE_F32 || qt->type == GGML_TYPE_F32_REPACKED) {
		size_t bytes = (size_t)n_rows * (size_t)k * sizeof(float);
		float *buf	 = xmalloc(bytes);
		fill_random_f32(buf, n_rows * k, 1.0f);
		if (out_bytes)
			*out_bytes = bytes;
		return buf;
	}
	if (qt->type == GGML_TYPE_F16 || qt->type == GGML_TYPE_F16_REPACKED) {
		size_t	  bytes = (size_t)n_rows * (size_t)k * sizeof(uint16_t);
		uint16_t *buf	= xmalloc(bytes);
		fill_random_f16(buf, n_rows * k);
		if (out_bytes)
			*out_bytes = bytes;
		return buf;
	}
	if (qt->type == GGML_TYPE_BF16 || qt->type == GGML_TYPE_BF16_REPACKED) {
		size_t	  bytes = (size_t)n_rows * (size_t)k * sizeof(uint16_t);
		uint16_t *buf	= xmalloc(bytes);
		fill_random_bf16(buf, n_rows * k);
		if (out_bytes)
			*out_bytes = bytes;
		return buf;
	}

	int	   n_blocks = n_rows * bpr;
	size_t bytes	= (size_t)n_blocks * qt->bytes;
	void  *buf		= xcalloc((size_t)n_blocks, qt->bytes);
	fill_random_blocks(buf, n_blocks, qt->bytes, qt->type);
	if (out_bytes)
		*out_bytes = bytes;
	return buf;
}

void *test_make_weight(backend *b, const qtype_info *qt, int n_rows, int k, size_t *out_bytes) {
	return test_make_weight_impl(b, qt, n_rows, k, out_bytes, NULL);
}

void *test_make_weight_base(backend *b, const qtype_info *qt, int n_rows, int k, size_t *out_bytes,
							void **base_out) {
	return test_make_weight_impl(b, qt, n_rows, k, out_bytes, base_out);
}

const qtype_info QTYPES[] = {
	{"q4_0", GGML_TYPE_Q4_0, 32, 18},
	{"q4_0_repacked", GGML_TYPE_Q4_0_REPACKED, 32, 18},
	{"q4_1", GGML_TYPE_Q4_1, 32, 20},
	{"q4_1_repacked", GGML_TYPE_Q4_1_REPACKED, 32, 20},
	{"q5_0", GGML_TYPE_Q5_0, 32, 22},
	{"q5_0_repacked", GGML_TYPE_Q5_0_REPACKED, 32, 22},
	{"q5_1", GGML_TYPE_Q5_1, 32, 24},
	{"q5_1_repacked", GGML_TYPE_Q5_1_REPACKED, 32, 24},
	{"q8_0", GGML_TYPE_Q8_0, 32, 34},
	{"q8_0_repacked", GGML_TYPE_Q8_0_REPACKED, 32, 34},
	{"q4_K", GGML_TYPE_Q4_K, 256, 144},
	{"q4_k_repacked", GGML_TYPE_Q4_K_REPACKED, 256, 144},
	{"q5_K", GGML_TYPE_Q5_K, 256, 176},
	{"q5_k_repacked", GGML_TYPE_Q5_K_REPACKED, 256, 180},
	{"q6_K", GGML_TYPE_Q6_K, 256, 210},
	{"q6_k_repacked", GGML_TYPE_Q6_K_REPACKED, 256, 210},
	{"q3_K", GGML_TYPE_Q3_K, 256, 110},
	{"q3_k_repacked", GGML_TYPE_Q3_K_REPACKED, 256, 110},
	{"iq2_xxs", GGML_TYPE_IQ2_XXS, 256, 66},
	{"iq2_xxs_repacked", GGML_TYPE_IQ2_XXS_REPACKED, 256, 138},
	{"iq2_s", GGML_TYPE_IQ2_S, 256, 82},
	{"iq2_s_repacked", GGML_TYPE_IQ2_S_REPACKED, 256, 146},
	{"iq3_xxs", GGML_TYPE_IQ3_XXS, 256, 98},
	{"iq3_xxs_repacked", GGML_TYPE_IQ3_XXS_REPACKED, 256, 138},
	{"iq3_s", GGML_TYPE_IQ3_S, 256, 110},
	{"iq3_s_repacked", GGML_TYPE_IQ3_S_REPACKED, 256, 134},
	{"iq4_xs", GGML_TYPE_IQ4_XS, 256, 136},
	{"iq4_xs_repacked", GGML_TYPE_IQ4_XS_REPACKED, 256, 138},
	{"iq4_nl", GGML_TYPE_IQ4_NL, 32, 18},
	{"iq4_nl_repacked", GGML_TYPE_IQ4_NL_REPACKED, 32, 18},
	{"q2_k", GGML_TYPE_Q2_K, 256, 84},
	{"q2_k_repacked", GGML_TYPE_Q2_K_REPACKED, 256, 84},
	{"iq2_xs", GGML_TYPE_IQ2_XS, 256, 74},
	{"iq2_xs_repacked", GGML_TYPE_IQ2_XS_REPACKED, 256, 74},
	{"iq1_s", GGML_TYPE_IQ1_S, 256, 50},
	{"iq1_s_repacked", GGML_TYPE_IQ1_S_REPACKED, 256, 50},
	{"iq1_m", GGML_TYPE_IQ1_M, 256, 56},
	{"iq1_m_repacked", GGML_TYPE_IQ1_M_REPACKED, 256, 56},
	{"tq1_0", GGML_TYPE_TQ1_0, 256, 54},
	{"tq1_0_repacked", GGML_TYPE_TQ1_0_REPACKED, 256, 54},
	{"tq2_0", GGML_TYPE_TQ2_0, 256, 66},
	{"tq2_0_repacked", GGML_TYPE_TQ2_0_REPACKED, 256, 66},
	{"q1_0", GGML_TYPE_Q1_0, 128, 18},
	{"q1_0_repacked", GGML_TYPE_Q1_0_REPACKED, 128, 18},
	{"q2_0", GGML_TYPE_Q2_0, 64, 18},
	{"q2_0_repacked", GGML_TYPE_Q2_0_REPACKED, 64, 18},
	{"f32", GGML_TYPE_F32, 1, sizeof(float)},
	{"f32_repacked", GGML_TYPE_F32_REPACKED, 1, sizeof(float)},
	{"f16", GGML_TYPE_F16, 1, sizeof(uint16_t)},
	{"f16_repacked", GGML_TYPE_F16_REPACKED, 1, sizeof(uint16_t)},
	{"bf16", GGML_TYPE_BF16, 1, sizeof(uint16_t)},
	{"bf16_repacked", GGML_TYPE_BF16_REPACKED, 1, sizeof(uint16_t)},
};
const int QTYPES_N = (int)(sizeof(QTYPES) / sizeof(QTYPES[0]));
#define QTYPES_N ((int)(sizeof(QTYPES) / sizeof(QTYPES[0])))

int qtype_name_width(void) {
	int width = 0;
	for (int i = 0; i < QTYPES_N; i++) {
		int len = (int)strlen(QTYPES[i].name);
		if (len > width)
			width = len;
	}
	return width;
}

void test_parity_compare(op_family fam, const char *label, const float *y_ref, const float *y_got,
						 int n, const char *tol_kind) {
	char	detail[256];
	verdict v = classify_output(tol_kind, y_ref, y_got, n, OK, detail, sizeof(detail));
	if (v != V_PASS && v != V_SKIP)
		compute_debug(y_ref, y_got, n);
	record_result(fam, label, v, detail);
}

void test_batch_consistency_compare(op_family fam, const char *label, const float *a,
									const float *b, int n) {
	char	detail[256];
	verdict v = classify_batch_numeric(a, b, n, detail, sizeof(detail));
	if (v != V_PASS && v != V_SKIP)
		compute_debug(a, b, n);
	record_result(fam, label, v, detail);
}

void test_parity_compare_status(op_family fam, const char *label, const float *y_ref,
								const float *y_got, int n, status_code s_tgt) {
	char detail[256];
	if (s_tgt != OK) {
		verdict v = (s_tgt == ERR_UNSUPPORTED) ? V_SKIP : V_FAIL;
		if (v == V_SKIP)
			snprintf(detail, sizeof(detail), "missing native implementation");
		else
			snprintf(detail, sizeof(detail), "op status=%d (returned error)", s_tgt);
		record_result(fam, label, v, detail);
		return;
	}
	test_parity_compare(fam, label, y_ref, y_got, n, "exact");
}

void print_summary_table(void) {
	int total_pass = 0;
	int total_fail = 0;
	int total_skip = 0;
	for (int i = 0; i < OPFAM_COUNT; i++) {
		total_pass += g_stats[i].cnt[V_PASS];
		total_fail += g_stats[i].cnt[V_FAIL];
		total_skip += g_stats[i].cnt[V_SKIP];
	}

	printf("\n  %-20s  %4s %4s %4s  %5s \n", "op", "pass", "fail", "skip", "rate");
	printf("  %-20s  %4s %4s %4s  %5s \n", "----", "----", "----", "----", "----");
	for (int i = 0; i < OPFAM_COUNT; i++) {
		if (g_stats[i].calls == 0)
			continue;
		int	   pass	 = g_stats[i].cnt[V_PASS];
		int	   fail	 = g_stats[i].cnt[V_FAIL];
		int	   skip	 = g_stats[i].cnt[V_SKIP];
		int	   total = g_stats[i].calls;
		double rate	 = total > 0 ? 100.0 * pass / total : 0.0;

		const char *op_color;
		if (fail > 0)
			op_color = verdict_color(V_FAIL);
		else if (skip > 0)
			op_color = verdict_color(V_SKIP);
		else
			op_color = verdict_color(V_PASS);

		printf("  %s%-20s%s  %s%4d%s %s%4d%s %s%4d%s  %5.1f%%\n", op_color,
			   op_family_name((op_family)i), color_reset(), pass ? verdict_color(V_PASS) : "", pass,
			   color_reset(), fail ? verdict_color(V_FAIL) : "", fail, color_reset(),
			   skip ? verdict_color(V_SKIP) : "", skip, color_reset(), rate);
	}

	int	   total_tests = total_pass + total_fail + total_skip;
	double total_rate  = total_tests > 0 ? 100.0 * total_pass / total_tests : 0.0;
	printf("  %-20s  %s%4d%s %s%4d%s %s%4d%s  %5.1f%%\n", "TOTAL", verdict_color(V_PASS),
		   total_pass, color_reset(), verdict_color(V_FAIL), total_fail, color_reset(),
		   verdict_color(V_SKIP), total_skip, color_reset(), total_rate);
}

void print_final_results(void) {
	print_summary_table();
}

int matches_name(int argc, char **argv, const char *name) {
	for (int ai = 1; ai < argc; ai++)
		if (argv[ai][0] != '-' && strcmp(argv[ai], name) == 0)
			return 1;
	return 0;
}

int wants_all(int argc, char **argv) {
	for (int ai = 1; ai < argc; ai++)
		if (strcmp(argv[ai], "--all") == 0)
			return 1;
	return 0;
}

int test_enum_devices(test_device *out, int max) {
	char specs[TEST_MAX_DEVICES][BACKEND_DEVICE_NAME_MAX];
	int	 n	  = backend_enum_devices(specs, MIN(max, TEST_MAX_DEVICES));
	int	 kept = 0;
	for (int i = 0; i < n; i++) {
		test_device *d = &out[kept];
		if (backend_parse_device(specs[i], d->backend, sizeof(d->backend), &d->index) != 0)
			continue;
		snprintf(d->spec, sizeof(d->spec), "%.*s", (int)sizeof(d->spec) - 1, specs[i]);
		kept++;
	}
	return kept;
}

const test_device *test_find_device(const test_device *devs, int n, const char *spec) {
	for (int i = 0; i < n; i++)
		if (strcmp(devs[i].spec, spec) == 0)
			return &devs[i];
	return NULL;
}

status_code test_device_create(const test_device *d, backend **out) {
	return backend_create(d->backend, d->index, out);
}

backend *test_reference_create(const test_device *devs, int n_devs) {
	const test_device *d   = test_find_device(devs, n_devs, TEST_REFERENCE_DEVICE);
	backend			  *ref = NULL;
	if (!d || test_device_create(d, &ref) != OK)
		return NULL;
	return ref;
}

void usage(const char *prog) {
	fprintf(
		stderr,
		"Usage:\n"
		"  %s [--all | <device>...]        per-op validation: device(s) vs cpu_scalar0\n"
		"  %s --bench [matmul|attn|dequant|tok|e2e|all] [--all | <device>]   benchmarks\n"
		"  %s --archs [--all | <device>...]  all-architecture and all-quant cross-device sweep\n"
		"\n"
		"Modes:\n"
		"  (default)    per-op correctness (each op vs cpu_scalar0) plus combined-op tests\n"
		"               (single layer, multi-layer prefill, decode chains, and a full\n"
		"               prompt-processing + %d-token generation sweep across "
		"architectures) --\n"
		"               catches compounding errors across op chains; reference errors or\n"
		"               NaN/Inf at any step are always reported as a failure\n"
		"  --bench      matmul GFLOPS | attention latency | dequant throughput |\n"
		"               tokenizer throughput | end-to-end tok/s | memory bandwidth\n"
		"               (pick: matmul attn dequant tok e2e mem all)\n"
		"               matmul defaults to repacked quants; KAPPAI_BENCH_ALL_QUANTS=1\n"
		"               includes base quants\n"
		"  --archs      fabricate a GGUF for every architecture and quant, run prefill +\n"
		"               decode against cpu_scalar0, and print a final sweep table\n"
		"\n"
		"Options:\n"
		"  --all              run against every available device except cpu_scalar0\n"
		"  --n-prefill N      override prefill token count (archs mode, e2e bench)\n"
		"  --n-decode  N      override decode token count (archs mode, e2e bench)\n"
		"  --perf-out-dir DIR write per-quant/M hardware-counter reports (matmul bench)\n"
		"  --arch NAME        restrict --archs to one architecture (repeatable)\n"
		"  --quant TYPE       restrict --archs to one quant (repeatable; default: all)\n"
		"                     choose from: %s\n"
		"  --no-flash         disable flash attention in --archs mode\n"
		"  --trace            print first diverging op trace in --archs mode\n"
		"  --verbose          print per-layer and per-step details in --archs mode\n"
		"  -h, --help         this message\n"
		"\n"
		"Available devices: ",
		prog, prog, prog, ARCH_GENERATE_N_DECODE, tsg_quant_names());
	test_device devs[TEST_MAX_DEVICES];
	int			n = test_enum_devices(devs, TEST_MAX_DEVICES);
	for (int i = 0; i < n; i++)
		fprintf(stderr, "%s%s", i ? ", " : "", devs[i].spec);
	fprintf(stderr, "\n");
}
