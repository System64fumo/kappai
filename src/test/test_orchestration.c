#include "loader/loader.h"
#include "test_core.h"
#include "test_synth_gguf.h"

#include "config.h"
#include "context.h"
#include "engine.h"
#include "memory.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

char synth_fixture_dir[256];
char synth_chat_model_path[512];
char synth_lfm2_model_path[512];
char synth_dsa_model_path[512];
char synth_tied_model_path[512];
char synth_tied_twin_path[512];

void synth_apply_config(void) {
	config cfg				  = config_defaults();
	cfg.device				  = "cpu0";
	cfg.model				  = synth_chat_model_path;
	cfg.use_mmap			  = false;
	cfg.flash_attn			  = false;
	cfg.moe_stream			  = true;
	cfg.moe_cache_cap		  = 2;
	cfg.seed				  = 7;
	*((config *)config_get()) = cfg;
}

void synth_suite_env_init(void) {
	static int done = 0;
	if (done)
		return;
	done = 1;

	synth_apply_config();

	const char *tmpdir = getenv("TMPDIR");
	snprintf(synth_fixture_dir, sizeof(synth_fixture_dir), "%s/kappai_test_fixtures",
			 tmpdir && *tmpdir ? tmpdir : "/tmp");
}

void synth_suite_common_init(void) {
	static int done = 0;
	if (done)
		return;
	done = 1;

	synth_suite_env_init();

	tsg_llama_spec ls = {.dim		   = 64,
						 .n_heads	   = 4,
						 .n_kv_heads   = 2,
						 .head_dim	   = 16,
						 .n_layers	   = 2,
						 .intermediate = 96,
						 .ctx		   = 1200,
						 .seed		   = 0xCA7BULL};
	snprintf(synth_chat_model_path, sizeof(synth_chat_model_path), "%s/chat_llama.gguf",
			 synth_fixture_dir);
	tsg_build_chat_llama(synth_chat_model_path, &ls);

	static const uint8_t conv_pattern[6] = {1, 1, 0, 1, 0, 1};
	tsg_lfm2_spec		 fs				 = {.dim		  = 64,
											.n_heads	  = 4,
											.n_kv_heads	  = 2,
											.head_dim	  = 16,
											.n_layers	  = 6,
											.intermediate = 96,
											.conv_kernel  = 4,
											.ctx		  = 512,
											.vocab		  = 64,
											.seed		  = 0x1DF02ULL,
											.is_conv	  = conv_pattern};
	snprintf(synth_lfm2_model_path, sizeof(synth_lfm2_model_path), "%s/lfm2_hybrid.gguf",
			 synth_fixture_dir);
	tsg_build_lfm2(synth_lfm2_model_path, &fs);

	tsg_dsa_spec ds = {.dim			   = 64,
					   .n_heads		   = 4,
					   .head_dim	   = 16,
					   .n_layers	   = 4,
					   .dense_layers   = 2,
					   .intermediate   = 64,
					   .moe_inter	   = 32,
					   .n_experts	   = 6,
					   .n_experts_used = 4,
					   .q_lora		   = 32,
					   .kv_lora		   = 16,
					   .qk_rope		   = 8,
					   .qk_nope		   = 8,
					   .qk_head		   = 16,
					   .v_head		   = 16,
					   .ctx			   = 128,
					   .vocab		   = 64,
					   .seed		   = 0xD5AULL};
	snprintf(synth_dsa_model_path, sizeof(synth_dsa_model_path), "%s/glm_dsa_moe.gguf",
			 synth_fixture_dir);
	tsg_build_glm_dsa(synth_dsa_model_path, &ds);

	tsg_llama_spec ts = ls;
	ts.tied			  = 1;
	snprintf(synth_tied_model_path, sizeof(synth_tied_model_path), "%s/chat_llama_tied.gguf",
			 synth_fixture_dir);
	tsg_build_chat_llama(synth_tied_model_path, &ts);
	tsg_llama_spec tw	  = ls;
	tw.output_copies_embd = 1;
	snprintf(synth_tied_twin_path, sizeof(synth_tied_twin_path), "%s/chat_llama_tied_twin.gguf",
			 synth_fixture_dir);
	tsg_build_chat_llama(synth_tied_twin_path, &tw);
}

static void make_prompt(char *buf, int n) {
	static const char alpha[] = "the quick brown fox jumps over 42 lazy dogs.\n";
	size_t			  alen	  = strlen(alpha);
	for (int i = 0; i < n; i++)
		buf[i] = alpha[(size_t)i % alen];
	buf[n] = '\0';
}

typedef struct {
	int32_t	 ids[128];
	uint64_t logit_hash[128];
	int		 n;
	char	 text[512];
	context *c;
	int		 stop_after;
} gen_capture;

static uint64_t logits_hash(const float *logits, int n) {
	uint64_t h = 1469598103934665603ULL;
	for (int i = 0; i < n; i++) {
		uint32_t bits;
		memcpy(&bits, &logits[i], sizeof(bits));
		h ^= bits;
		h *= 1099511628211ULL;
	}
	return h;
}

static void gen_capture_cb(int32_t id, const char *piece, int pn, void *ud) {
	gen_capture *cap = (gen_capture *)ud;
	if (cap->n < (int)ARRAY_LEN(cap->ids)) {
		if (cap->c) {
			const float *logits		= compute_logits_host_view(&cap->c->scratch);
			cap->logit_hash[cap->n] = logits ? logits_hash(logits, cap->c->m.vocab_size) : 0;
		}
		cap->ids[cap->n++] = id;
	}
	if (pn > 0) {
		size_t len = strlen(cap->text);
		if (len + (size_t)pn < sizeof(cap->text)) {
			memcpy(cap->text + len, piece, (size_t)pn);
			cap->text[len + (size_t)pn] = '\0';
		}
	}
	if (cap->stop_after > 0 && cap->c && cap->n >= cap->stop_after)
		cap->c->interrupt = 1;
}

static void greedy_params(sampler_params *sp) {
	sp->temperature	   = 0.0f;
	sp->top_k		   = 1;
	sp->top_p		   = 1.0f;
	sp->min_p		   = 0.0f;
	sp->repeat_penalty = 1.0f;
	sp->repeat_last_n  = 64;
}

static log_level g_saved_log_level;
static void		 silence_logging(void) {
	g_saved_log_level = log_get_level();
	log_set_level((log_level)(LOG_ERROR + 1));
}
static void restore_logging(void) {
	log_set_level(g_saved_log_level);
}

static int ctx_init_for(context *c, int ctx_size) {
	config cfg	   = config_defaults();
	cfg.device	   = "cpu0";
	cfg.model	   = synth_chat_model_path;
	cfg.use_mmap   = false;
	cfg.flash_attn = false;
	cfg.ctx_size   = ctx_size;
	cfg.seed	   = 7;
	return context_init(c, &cfg) == OK;
}

static int orch_chunk_size(const context *c) {
	size_t head_row;
	if (c->kv.kv_quant == KV_QUANT_Q8_0) {
		head_row = ((size_t)c->kv.head_dim_max + 31) / 32 * 34;
	} else {
		head_row = (size_t)c->kv.head_dim_max * sizeof(uint16_t);
	}
	size_t		 kv_per_tok = 2 * (size_t)c->kv.n_kv_heads_max * head_row *
							  (size_t)(c->kv.n_kv_layers > 0 ? c->kv.n_kv_layers : 1);
	int			 chunk		= (int)((8ull << 20) / (kv_per_tok > 0 ? kv_per_tok : 1));
	const model *m			= &c->m;
	size_t		 floats		= 4 * (size_t)m->dim + (size_t)m->n_heads * m->head_dim +
							  2 * (size_t)m->n_kv_heads * m->head_dim + 2 * (size_t)m->intermediate;
	floats += m->intermediate > m->dim ? m->intermediate : m->dim;
	int by_slots = (int)((8ull << 20) / (floats * sizeof(float)));
	if (by_slots < chunk)
		chunk = by_slots;
	if (chunk < 32)
		chunk = 32;
	if (chunk > 512)
		chunk = 512;
	return chunk;
}

static int32_t orch_expected_delta_full(context *c, const char *role, const char *content,
										int add_gen, int32_t *out_full) {
	char  errbuf[256];
	char *full = NULL;
	if (chat_template_preview_next_turn(&c->chat, role, content, add_gen, &full, errbuf,
										sizeof(errbuf)) != OK ||
		!full)
		return -1;
	int32_t res = -1;
	int32_t full_ids[2048];
	int		n_full = tokenizer_encode_with_specials(&c->tok, full, 0, full_ids, 2048, NULL);
	if (out_full)
		*out_full = n_full;
	if (n_full >= 0) {
		int32_t common = c->fed_ids.n < n_full ? c->fed_ids.n : n_full;
		int32_t reuse  = 0;
		while (reuse < common && c->fed_ids.p[reuse] == full_ids[reuse])
			reuse++;
		res = (int32_t)n_full - reuse;
	}
	xfree(full);
	return res;
}

static int32_t orch_expected_delta(context *c, const char *role, const char *content, int add_gen) {
	return orch_expected_delta_full(c, role, content, add_gen, NULL);
}

static float g_prefix_fworst;

typedef struct {
	model			m;
	kvcache			kv;
	compute_scratch s;
	backend		   *be;
	int				ok;
	float		   *logits;
	int				vocab;
} ref_eng;

static void ref_load(ref_eng *r, const char *path, int n_ctx) {
	memset(r, 0, sizeof(*r));
	if (backend_create("cpu", 0, &r->be) != OK)
		abort();
	if (model_load_backend_ex_repack(&r->m, path, r->be, 0, NULL) != OK)
		abort();
	r->vocab  = r->m.vocab_size;
	r->logits = xmalloc((size_t)r->vocab * sizeof(float));
	if (kvcache_init(&r->kv, &r->m, n_ctx, KV_QUANT_F16) != OK)
		abort();
	compute_scratch_init(&r->s);
	if (compute_scratch_ensure(&r->s, &r->m, n_ctx) != OK)
		abort();
	r->ok = 1;
}

static void ref_free(ref_eng *r) {
	if (!r->ok)
		return;
	compute_scratch_free(&r->s);
	kvcache_free(&r->kv);
	xfree(r->logits);
	model_free(&r->m);
	backend_destroy(r->be);
	r->ok = 0;
}

static status_code ref_generate(ref_eng *r, const int32_t *toks, int n_prefill, int n_gen,
								int32_t *out_chain) {
	status_code st = compute_forward_batch(&r->m, &r->kv, &r->s, toks, n_prefill, 0, 0, r->logits);
	r->kv.n_pos += n_prefill;
	if (st != OK)
		return st;
	for (int i = 0; i < n_gen; i++) {
		int32_t tok = sampler_argmax(r->logits, r->vocab);
		if (out_chain)
			out_chain[i] = tok;
		st = compute_forward(&r->m, &r->kv, &r->s, tok, r->kv.n_pos, 0, r->logits);
		r->kv.n_pos++;
		if (st != OK)
			return st;
	}
	return OK;
}

static void t_chunked_vs_unchunked(void) {
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 1200)) {
		record_result(OPFAM_ORCHESTRATION, "chunked.setup", V_FAIL, "context_init failed");
		return;
	}

	char prompt[1001];
	make_prompt(prompt, 900);
	char  errbuf[256];
	char *render = NULL;
	if (chat_template_preview_next_turn(&c.chat, "user", prompt, 1, &render, errbuf,
										sizeof(errbuf)) != OK ||
		!render) {
		record_result(OPFAM_ORCHESTRATION, "chunked.setup", V_FAIL, "preview failed");
		context_free(&c);
		return;
	}
	int32_t *ids = xmalloc((strlen(render) + 16) * sizeof(int32_t));
	int n = tokenizer_encode_with_specials(&c.tok, render, 0, ids, (int)strlen(render) + 8, NULL);

	int ck	  = orch_chunk_size(&c);
	int multi = (ck <= 512 && n > ck);
	xfree(render);

	prefill_result pf	   = context_prefill_tokens(&c, ids, n, "prefill", true);
	float		  *lg_orch = xmalloc((size_t)c.m.vocab_size * sizeof(float));
	memcpy(lg_orch, compute_logits_host_view(&c.scratch), (size_t)c.m.vocab_size * sizeof(float));

	ref_eng r;
	ref_load(&r, synth_chat_model_path, 1200);
	status_code rst = compute_forward_batch(&r.m, &r.kv, &r.s, ids, n, 0, 0, r.logits);
	r.kv.n_pos += n;

	float maxdiff = 0;
	for (int i = 0; i < c.m.vocab_size; i++) {
		float d = fabsf(lg_orch[i] - r.logits[i]);
		if (d > maxdiff)
			maxdiff = d;
	}
	int logits_ok = multi && pf.rc == n && rst == OK && maxdiff <= 2e-3f &&
					count_nonfinite(lg_orch, c.m.vocab_size) == 0;
	snprintf(detail, sizeof(detail),
			 "len=%d computed-chunk=%d (multi-chunk=%d): final-pos max|d|=%.3e vs unchunked "
			 "(pf.rc=%d n_pos=%d)",
			 n, ck, multi, maxdiff, pf.rc, c.kv.n_pos);
	record_result(OPFAM_ORCHESTRATION, "chunked_prefill_final_logits_equal_unchunked",
				  logits_ok ? V_PASS : V_FAIL, detail);

	int32_t chain_orch[8], chain_ref[8];
	int32_t tok	  = sampler_argmax(lg_orch, c.m.vocab_size);
	chain_orch[0] = tok;
	for (int i = 1; i < 8; i++) {
		if (compute_forward(&c.m, &c.kv, &c.scratch, tok, c.kv.n_pos, 0, c.scratch.logits_host) !=
			OK)
			break;
		c.kv.n_pos++;
		tok			  = sampler_argmax(compute_logits_host_view(&c.scratch), c.m.vocab_size);
		chain_orch[i] = tok;
	}
	ref_eng r3;
	ref_load(&r3, synth_chat_model_path, 1200);
	ref_generate(&r3, ids, n, 8, chain_ref);

	int chain_eq = memcmp(chain_orch, chain_ref, sizeof(chain_orch)) == 0;
	snprintf(detail, sizeof(detail), "greedy chain[0..7]: %s", chain_eq ? "identical" : "DIVERGED");
	record_result(OPFAM_ORCHESTRATION, "chunked_greedy_chain_identical", chain_eq ? V_PASS : V_FAIL,
				  detail);

	xfree(ids);
	xfree(lg_orch);
	ref_free(&r3);
	ref_free(&r);
	context_free(&c);
}

static void t_full_turn_greedy_matches_reference(void) {
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 400)) {
		record_result(OPFAM_ORCHESTRATION, "full_turn.setup", V_FAIL, "context_init failed");
		return;
	}
	char prompt[65];
	make_prompt(prompt, 40);

	char  errbuf[256];
	char *render = NULL;
	chat_template_preview_next_turn(&c.chat, "user", prompt, 1, &render, errbuf, sizeof(errbuf));
	int32_t ids[256];
	int		n = tokenizer_encode_with_specials(&c.tok, render ? render : "", 0, ids, 256, NULL);

	gen_capture cap;
	memset(&cap, 0, sizeof(cap));
	sampler_params sp;
	greedy_params(&sp);
	int gen = context_chat_turn(&c, "user", prompt, true, 6, &sp, gen_capture_cb, &cap, "");
	xfree(render);

	ref_eng r;
	ref_load(&r, synth_chat_model_path, 400);
	int32_t		chain[6];
	status_code rst = ref_generate(&r, ids, n, 6, chain);

	int ok = gen == 6 && cap.n == 6 && rst == OK && memcmp(cap.ids, chain, sizeof(chain)) == 0;
	snprintf(detail, sizeof(detail), "generated=%d ids=[%d,%d,%d,%d,%d,%d] ref=[%d,%d,%d,%d,%d,%d]",
			 gen, cap.ids[0], cap.ids[1], cap.ids[2], cap.ids[3], cap.ids[4], cap.ids[5], chain[0],
			 chain[1], chain[2], chain[3], chain[4], chain[5]);
	record_result(OPFAM_ORCHESTRATION, "full_turn_greedy_equals_single_shot_reference",
				  ok ? V_PASS : V_FAIL, detail);
	ref_free(&r);
	context_free(&c);
}

static void t_batch_boundary_lengths(void) {
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 1200)) {
		record_result(OPFAM_ORCHESTRATION, "boundary.setup", V_FAIL, "context_init failed");
		return;
	}
	int ck = orch_chunk_size(&c);

	{
		int		L = ck + 300;
		context t;
		int		ok		= ctx_init_for(&t, 1200);
		float	maxdiff = 9e9;
		if (ok) {
			char *prompt = xmalloc((size_t)L + 1);
			make_prompt(prompt, L);
			char  errbuf[256];
			char *render = NULL;
			ok = chat_template_preview_next_turn(&t.chat, "user", prompt, 1, &render, errbuf,
												 sizeof(errbuf)) == OK &&
				 render;
			int32_t *ids = NULL;
			int		 n	 = 0;
			if (ok) {
				ids = xmalloc((strlen(render) + 16) * sizeof(int32_t));
				n = tokenizer_encode_with_specials(&t.tok, render, 0, ids, (int)strlen(render) + 8,
												   NULL);
				prefill_result pf = context_prefill_tokens(&t, ids, n, "prefill", true);
				ref_eng		   r;
				ref_load(&r, synth_chat_model_path, 1200);
				status_code rst = compute_forward_batch(&r.m, &r.kv, &r.s, ids, n, 0, 0, r.logits);
				r.kv.n_pos += n;
				maxdiff = 0;
				for (int i = 0; i < t.m.vocab_size; i++) {
					float d = fabsf(compute_logits_host_view(&t.scratch)[i] - r.logits[i]);
					if (d > maxdiff)
						maxdiff = d;
				}
				ok = pf.rc == n && rst == OK && maxdiff <= 2e-3f;
				ref_free(&r);
				xfree(ids);
				xfree(render);
			}
			xfree(prompt);
			context_free(&t);
		}
		snprintf(detail, sizeof(detail),
				 "crossing with wide tail (len=%d -> chunks %d+%d): final-pos logits "
				 "max|d|=%.3e",
				 L + 16, ck, ck + 16 - ck + 300, maxdiff);
		record_result(OPFAM_ORCHESTRATION, "batch_boundary_wide_tail_equal", ok ? V_PASS : V_FAIL,
					  detail);
	}

	{
		const int lens[3] = {ck - 1, ck, ck + 1};
		int		  all_ok  = 1;
		float	  worst	  = 0;
		for (int li = 0; li < 3; li++) {
			int		L = lens[li];
			context t;
			if (L < 1 || !ctx_init_for(&t, 1200)) {
				all_ok = 0;
				continue;
			}
			char *prompt = xmalloc((size_t)L + 1);
			make_prompt(prompt, L);
			char  errbuf[256];
			char *render = NULL;
			if (chat_template_preview_next_turn(&t.chat, "user", prompt, 1, &render, errbuf,
												sizeof(errbuf)) != OK ||
				!render) {
				xfree(prompt);
				context_free(&t);
				all_ok = 0;
				continue;
			}
			int32_t *ids = xmalloc((strlen(render) + 16) * sizeof(int32_t));
			int n = tokenizer_encode_with_specials(&t.tok, render, 0, ids, (int)strlen(render) + 8,
												   NULL);
			xfree(render);

			prefill_result pf = context_prefill_tokens(&t, ids, n, "prefill", true);
			ref_eng		   r;
			ref_load(&r, synth_chat_model_path, 1200);
			status_code rst = compute_forward_batch(&r.m, &r.kv, &r.s, ids, n, 0, 0, r.logits);
			r.kv.n_pos += n;
			float maxdiff = 0;
			for (int i = 0; i < t.m.vocab_size; i++) {
				float d = fabsf(compute_logits_host_view(&t.scratch)[i] - r.logits[i]);
				if (d > maxdiff)
					maxdiff = d;
			}
			if (pf.rc != n || rst != OK || maxdiff > 2e-3f ||
				count_nonfinite(compute_logits_host_view(&t.scratch), t.m.vocab_size) > 0) {
				all_ok = 0;
				if (maxdiff > worst)
					worst = maxdiff;
			}
			ref_free(&r);
			xfree(ids);
			xfree(prompt);
			context_free(&t);
		}
		if (all_ok) {
			record_result(OPFAM_ORCHESTRATION, "batch_boundary_exact_lengths", V_PASS,
						  "tiny-tail boundary lengths match unchunked reference");
		} else {
			snprintf(detail, sizeof(detail),
					 "boundary lengths {%d,%d,%d}: divergence max|dlogits|=%.3e", lens[0], lens[1],
					 lens[2], worst);
			record_result(OPFAM_ORCHESTRATION, "batch_boundary_exact_lengths", V_FAIL, detail);
		}
	}
	context_free(&c);
}

static void t_prefix_reuse_accounting(void) {
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 1200)) {
		record_result(OPFAM_ORCHESTRATION, "prefix.setup", V_FAIL, "context_init failed");
		return;
	}
	int			   ok		  = 0;
	int			   ids_match  = 0;
	int			   text_match = 0;
	gen_capture	   cap1, cap2;
	sampler_params sp;
	greedy_params(&sp);
	int			g1 = 0, g2 = 0;
	const char *content1 = "please remember this exact phrase";
	const char *content2 = "and now continue the phrase with more words";
	g_prefix_fworst		 = -1.0f;

	do {
		memset(&cap1, 0, sizeof(cap1));
		int32_t want1 = orch_expected_delta(&c, "user", content1, 1);
		if (want1 < 0)
			break;
		g1 = context_chat_turn(&c, "user", content1, true, 4, &sp, gen_capture_cb, &cap1, "");
		if (!(g1 == 4 && c.kv.n_pos == (int32_t)want1 + g1)) {
			snprintf(detail, sizeof(detail), "turn1 accounting: n_pos=%d want %d+%d", c.kv.n_pos,
					 want1, g1);
			ok = 0;
			break;
		}

		int32_t n_full2 = -1;
		int32_t delta2	= orch_expected_delta_full(&c, "user", content2, 1, &n_full2);
		if (delta2 < 0 || n_full2 < 0)
			break;
		memset(&cap2, 0, sizeof(cap2));
		g2 = context_chat_turn(&c, "user", content2, true, 5, &sp, gen_capture_cb, &cap2, "");
		int acct_ok = (g2 == 5 && c.kv.n_pos == n_full2 + g2);

		ref_eng r;
		ref_load(&r, synth_chat_model_path, 1200);
		int cont_ok = 1;
		{
			char full[1024];
			snprintf(full, sizeof(full), "%s", c.chat.last_render);
			int32_t all[1024];
			int		na = tokenizer_encode_with_specials(&c.tok, full, 0, all, 1024, NULL);
			{
				int ncmp  = na < (int)c.kv.n_pos ? na : (int)c.kv.n_pos;
				int ndiff = 0;
				for (int i = 0; i < ncmp; i++)
					if (all[i] != c.fed_ids.p[i])
						ndiff++;
				ids_match = (ndiff == 0);
				if (!ids_match) {
					char tx_fed[1024], tx_rep[1024];
					tokenizer_decode(&c.tok, c.fed_ids.p, ncmp, tx_fed, sizeof(tx_fed), NULL);
					tokenizer_decode(&c.tok, all, ncmp, tx_rep, sizeof(tx_rep), NULL);
					text_match = (strcmp(tx_fed, tx_rep) == 0);
				} else {
					text_match = 1;
				}
			}
			if (!(na == (int)c.kv.n_pos ||
				  (na == (int)c.kv.n_pos + 1 && full[strlen(full) - 1] == '\n'))) {
				cont_ok = 0;
			} else {
				float *lg	  = xmalloc((size_t)r.vocab * sizeof(float));
				int	   cached = (int)c.kv.n_pos;
				for (int i = 0; i < cached; i++) {
					status_code st = compute_forward(&r.m, &r.kv, &r.s, all[i], i, 0,
													 (i == cached - 1) ? lg : NULL);
					if (st != OK)
						break;
					r.kv.n_pos++;
				}

				if (cont_ok == 1) {
					const int KF = 8;
					float	  eng_lg[512];
					buffer	 *lslot = compute_logits_device(&c.scratch);
					if (c.backend && c.backend->synchronize)
						c.backend->synchronize(c.backend);
					backend *owner = lslot->owner ? lslot->owner : c.backend;
					int		 have  = 0;
					if (owner && owner->buffer_read_f32)
						have = owner->buffer_read_f32(owner, lslot, eng_lg, c.m.vocab_size) == OK;
					if (!have)
						memcpy(eng_lg, compute_logits_host_view(&c.scratch),
							   (size_t)c.m.vocab_size * sizeof(float));
					float fworst = 0;
					for (int k = 0; k < KF; k++) {
						for (int q = 0; q < c.m.vocab_size; q++) {
							float d = fabsf(eng_lg[q] - lg[q]);
							if (d > fworst)
								fworst = d;
						}
						int32_t tok = sampler_argmax(eng_lg, c.m.vocab_size);
						compute_forward(&c.m, &c.kv, &c.scratch, tok, c.kv.n_pos, 0, eng_lg);
						c.kv.n_pos++;
						compute_forward(&r.m, &r.kv, &r.s, tok, r.kv.n_pos, 0, lg);
						r.kv.n_pos++;
					}
					g_prefix_fworst = fworst;
				}
				xfree(lg);
			}
		}
		ref_free(&r);

		ok = acct_ok && cont_ok;
		if (ok && !ids_match && !text_match) {
			snprintf(detail, sizeof(detail),
					 "turn2: LCP-delta %d tok + gen %d -> n_pos %d; fed ids diverge from "
					 "fresh-render encoding AND decode to different text",
					 delta2, g2, c.kv.n_pos);
			ok = 0;
		} else {
			snprintf(detail, sizeof(detail),
					 "turn2: full %d tok + gen %d -> n_pos %d; "
					 "cache-equivalence vs fresh replay: worst|d|=%.3e%s",
					 n_full2, g2, c.kv.n_pos, g_prefix_fworst,
					 !ids_match
						 ? " (re-encode seam: ids differ, decoded text identical -- expected)"
						 : "");
		}
	} while (0);

	int final_verdict;
	if (!ok)
		final_verdict = V_FAIL;
	else if (!ids_match)
		final_verdict = text_match ? V_PASS : V_FAIL;
	else if (g_prefix_fworst > 2e-3f)
		final_verdict = V_FAIL;
	else
		final_verdict = V_PASS;

	record_result(OPFAM_ORCHESTRATION, "prefix_reuse_prefill_equals_lcp_delta", final_verdict,
				  detail);
	context_free(&c);
}

typedef struct {
	prefill_report reports[64];
	int			   n;
} progress_capture;

static void progress_capture_cb(void *ud, const prefill_report *report) {
	progress_capture *pc = (progress_capture *)ud;
	if (pc->n < (int)(sizeof(pc->reports) / sizeof(pc->reports[0])))
		pc->reports[pc->n++] = *report;
}

static bool progress_reports_consistent(const progress_capture *pc, int total, int cache) {
	if (pc->n < 2 || pc->reports[0].processed != cache)
		return false;
	for (int i = 0; i < pc->n; i++) {
		const prefill_report *r = &pc->reports[i];
		if (r->total != total || r->cache != cache)
			return false;
		if (i > 0 && r->processed < pc->reports[i - 1].processed)
			return false;
	}
	return pc->reports[pc->n - 1].processed == total;
}

static void t_prefill_progress_reporting(void) {
	context c;
	if (!ctx_init_for(&c, 1200)) {
		record_result(OPFAM_ORCHESTRATION, "progress.setup", V_FAIL, "context_init failed");
		return;
	}
	sampler_params sp;
	greedy_params(&sp);
	char prompt[400];
	make_prompt(prompt, 399);
	progress_capture pc = {0};
	c.prefill_cb		= progress_capture_cb;
	c.prefill_ud		= &pc;

	context_chat_turn(&c, "user", prompt, true, 4, &sp, NULL, NULL, "");
	int total1 = c.last_prompt_tokens;
	int first_ok =
		total1 > 0 && c.last_prompt_cached == 0 && progress_reports_consistent(&pc, total1, 0);

	memset(&pc, 0, sizeof(pc));
	context_chat_turn(&c, "user", "and then some more words to continue", true, 4, &sp, NULL, NULL,
					  "");
	int total2 = c.last_prompt_tokens;
	int cache2 = c.last_prompt_cached;
	int second_ok =
		total2 > total1 && cache2 > 0 && progress_reports_consistent(&pc, total2, cache2);

	char detail[256];
	snprintf(detail, sizeof(detail),
			 "turn1 total=%d cache=0 ok=%d; turn2 total=%d cache=%d reports=%d ok=%d", total1,
			 first_ok, total2, cache2, pc.n, second_ok);
	record_result(OPFAM_ORCHESTRATION, "prefill_progress_reports_prompt_and_cache",
				  first_ok && second_ok ? V_PASS : V_FAIL, detail);
	context_free(&c);
}

static void t_interrupt_prefill_poisons(void) {
	silence_logging();
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 300)) {
		restore_logging();
		record_result(OPFAM_ORCHESTRATION, "intr.setup", V_FAIL, "context_init failed");
		return;
	}
	char prompt[65];
	make_prompt(prompt, 40);
	sampler_params sp;
	greedy_params(&sp);
	gen_capture cap;
	memset(&cap, 0, sizeof(cap));

	c.interrupt	   = 1;
	int r1		   = context_chat_turn(&c, "user", prompt, true, 4, &sp, gen_capture_cb, &cap, "");
	int poisoned   = c.session_poisoned;
	int refused	   = context_chat_turn(&c, "user", "second", true, 4, &sp, NULL, NULL, "");
	int n_pos_kept = c.kv.n_pos;

	context_reset(&c);
	int recovered = context_chat_turn(&c, "user", "fresh start", true, 4, &sp, NULL, NULL, "");
	int healthy	  = !c.session_poisoned && recovered == 4 && c.kv.n_pos > 0;
	restore_logging();

	int ok = (r1 == 0) && poisoned && (refused == ERR_INTERNAL) && (n_pos_kept == 0) && healthy;
	snprintf(detail, sizeof(detail),
			 "interrupted prefill: turn=%d poisoned=%d next-turn-rc=%d n_pos=%d; "
			 "after reset turn=%d healthy=%d",
			 r1, poisoned, refused, n_pos_kept, recovered, healthy);
	record_result(OPFAM_ORCHESTRATION, "interrupt_poisons_until_reset", ok ? V_PASS : V_FAIL,
				  detail);
	context_free(&c);
}

static void t_interrupt_mid_decode_continues(void) {
	char	detail[512];
	context c;
	if (!ctx_init_for(&c, 300)) {
		record_result(OPFAM_ORCHESTRATION, "intrdec.setup", V_FAIL, "context_init failed");
		return;
	}
	char prompt[33];
	make_prompt(prompt, 12);
	sampler_params sp;
	greedy_params(&sp);

	gen_capture cap;
	memset(&cap, 0, sizeof(cap));
	cap.stop_after = 2;
	cap.c		   = &c;
	int32_t delta1 = orch_expected_delta(&c, "user", prompt, 1);
	if (delta1 < 0)
		delta1 = -1;
	int g1 = context_chat_turn(&c, "user", prompt, true, 10, &sp, gen_capture_cb, &cap, "");

	int clean	= !c.session_poisoned;
	c.interrupt = 0;

	int32_t n_after_t1 = c.kv.n_pos;
	int		fed		   = (int)n_after_t1 - (int)delta1;

	int fed_plausible = (fed == g1 || fed == g1 - 1) && fed >= 0;

	char fed_text[64];
	int	 fed_bytes = 0;
	if (fed > 0)
		fed_bytes = tokenizer_decode(&c.tok, cap.ids, fed, fed_text, (int)sizeof(fed_text), NULL);
	size_t lr_len = strlen(c.chat.last_render);
	if (lr_len > 0 && c.chat.last_render[lr_len - 1] == '\n')
		lr_len--;
	int consistent =
		fed == 0
			? 1
			: (fed_bytes > 0 && lr_len >= (size_t)fed_bytes &&
			   memcmp(c.chat.last_render + lr_len - fed_bytes, fed_text, (size_t)fed_bytes) == 0);

	if (!clean || !fed_plausible || !consistent) {
		snprintf(detail, sizeof(detail),
				 "turn1: generated=%d poisoned=%d fed=%d (emitted %d) consistent=%d n_pos=%d", g1,
				 clean ? 0 : 1, fed, cap.n, consistent, n_after_t1);
		record_result(OPFAM_ORCHESTRATION, "interrupt_mid_decode_next_turn_clean", V_FAIL, detail);
		context_free(&c);
		return;
	}

	int32_t ids2[512];
	(void)ids2;
	int32_t full2  = -1;
	int32_t delta2 = orch_expected_delta_full(&c, "user", "next question", 1, &full2);
	memset(&cap, 0, sizeof(cap));
	int g2 = context_chat_turn(&c, "user", "next question", true, 4, &sp, gen_capture_cb, &cap, "");
	int acct = delta2 >= 0 && full2 >= 0 && g2 == 4 && c.kv.n_pos == full2 + 4;
	int ok	 = acct && !c.session_poisoned;
	snprintf(detail, sizeof(detail),
			 "Ctrl+C mid-decode: emitted=%d fed=%d poisoned=0; next turn generated=%d "
			 "n_pos=%d (full %d+4)",
			 g1, fed, g2, c.kv.n_pos, full2);
	record_result(OPFAM_ORCHESTRATION, "interrupt_mid_decode_next_turn_clean", ok ? V_PASS : V_FAIL,
				  detail);
	context_free(&c);
}

static void t_context_full_unit(void) {
	silence_logging();
	char detail[512];
	{
		context c;
		if (!ctx_init_for(&c, 48)) {
			restore_logging();
			record_result(OPFAM_ORCHESTRATION, "ctxfull.setup", V_FAIL, "context_init failed");
			return;
		}
		char c1[16], c2[64];
		make_prompt(c1, 6);
		make_prompt(c2, 30);
		sampler_params sp;
		greedy_params(&sp);

		gen_capture cap;
		memset(&cap, 0, sizeof(cap));
		int		g1	  = context_chat_turn(&c, "user", c1, true, 4, &sp, gen_capture_cb, &cap, "");
		int32_t npos1 = c.kv.n_pos;
		char   *render_snapshot = xstrdup(c.chat.last_render);

		int g2				= context_chat_turn(&c, "user", c2, true, 4, &sp, NULL, NULL, "");
		int not_poisoned	= !c.session_poisoned;
		int render_restored = strcmp(c.chat.last_render, render_snapshot) == 0;
		int npos_unchanged	= c.kv.n_pos == npos1;

		context_reset(&c);
		gen_capture cap3;
		memset(&cap3, 0, sizeof(cap3));
		int g3 = context_chat_turn(&c, "user", "hi", true, 2, &sp, gen_capture_cb, &cap3, "");
		int recovered_ok = (g3 == 2 && !c.session_poisoned);

		int ok = (g1 == 4) && (g2 == ERR_INVALID_ARG) && not_poisoned && render_restored &&
				 npos_unchanged && recovered_ok;
		snprintf(detail, sizeof(detail),
				 "overflow: turn1=%d n_pos=%d; oversized turn2=%d poisoned=%d "
				 "render_restored=%d n_pos_unchanged=%d; after reset turn=%d",
				 g1, (int)npos1, g2, !not_poisoned, render_restored, npos_unchanged, g3);
		record_result(OPFAM_ORCHESTRATION, "context_full_refusal_clean", ok ? V_PASS : V_FAIL,
					  detail);
		xfree(render_snapshot);
		context_free(&c);
	}

	{
		context c;
		if (!ctx_init_for(&c, 40)) {
			restore_logging();
			record_result(OPFAM_ORCHESTRATION, "ctxfull2.setup", V_FAIL, "context_init failed");
			return;
		}
		char p[17];
		make_prompt(p, 10);
		sampler_params sp;
		greedy_params(&sp);
		gen_capture cap;
		memset(&cap, 0, sizeof(cap));
		int g		= context_chat_turn(&c, "user", p, true, -1, &sp, gen_capture_cb, &cap, "");
		int hit		= c.context_limit_hit;
		int no_wrap = c.kv.n_pos <= 40;
		int ok		= (g > 0) && hit && no_wrap && !c.session_poisoned;
		snprintf(detail, sizeof(detail),
				 "unlimited decode into full ctx: generated=%d limit_hit=%d n_pos=%d (<=40)", g,
				 hit, c.kv.n_pos);
		record_result(OPFAM_ORCHESTRATION, "decode_context_limit_flag_no_wraparound",
					  ok ? V_PASS : V_FAIL, detail);
		context_free(&c);
	}
	restore_logging();
}

static void orch_push(char (*argv_buf)[512], char **argv, int *ai, const char *arg) {
	snprintf(argv_buf[*ai], sizeof(argv_buf[*ai]), "%s", arg);
	argv[*ai] = argv_buf[*ai];
	(*ai)++;
}

static void t_engine_exit_code_context_full(void) {
	silence_logging();
	char detail[512];
	char prompt[17];
	make_prompt(prompt, 10);
	char nbuf[16];
	snprintf(nbuf, sizeof(nbuf), "%d", -1);
	char  argv_buf[18][512];
	char *argv[18];
	int	  ai = 0;
	orch_push(argv_buf, argv, &ai, "kappai-test");
	orch_push(argv_buf, argv, &ai, "-m");
	orch_push(argv_buf, argv, &ai, synth_chat_model_path);
	orch_push(argv_buf, argv, &ai, "--device");
	orch_push(argv_buf, argv, &ai, "cpu0");
	orch_push(argv_buf, argv, &ai, "-c");
	orch_push(argv_buf, argv, &ai, "40");
	orch_push(argv_buf, argv, &ai, "-p");
	orch_push(argv_buf, argv, &ai, prompt);
	orch_push(argv_buf, argv, &ai, "-n");
	orch_push(argv_buf, argv, &ai, nbuf);
	orch_push(argv_buf, argv, &ai, "-t");
	orch_push(argv_buf, argv, &ai, "0");
	orch_push(argv_buf, argv, &ai, "--seed");
	orch_push(argv_buf, argv, &ai, "7");
	orch_push(argv_buf, argv, &ai, "--stream");
	orch_push(argv_buf, argv, &ai, "off");

	cli_args a;
	context	 ctx;
	config	*gcfg	   = (config *)config_get();
	int		 saved_ctx = gcfg->ctx_size;
	gcfg->ctx_size	   = 40;
	status_code si	   = engine_init(&ctx, &a, ai, argv);
	if (si != OK) {
		gcfg->ctx_size = saved_ctx;
		restore_logging();
		snprintf(detail, sizeof(detail), "engine_init failed status=%d", (int)si);
		record_result(OPFAM_ORCHESTRATION, "engine_exit_code.setup", V_FAIL, detail);
		return;
	}
	int rc		= engine_run(&ctx, &a);
	int no_wrap = ctx.kv.n_pos <= 40;
	int ok		= (rc == ENGINE_EXIT_CONTEXT_FULL) && no_wrap && (ctx.n_ctx == 40);
	snprintf(detail, sizeof(detail),
			 "one-shot overflow: engine_run rc=%d (want %d=ENGINE_EXIT_CONTEXT_FULL), "
			 "n_ctx=%d n_pos=%d (no wraparound)",
			 rc, ENGINE_EXIT_CONTEXT_FULL, ctx.n_ctx, ctx.kv.n_pos);
	record_result(OPFAM_ORCHESTRATION, "engine_one_shot_context_full_exit_code",
				  ok ? V_PASS : V_FAIL, detail);
	engine_shutdown(&ctx);
	gcfg->ctx_size = saved_ctx;
	restore_logging();
}

static void t_tied_embedding_flow(void) {
	char				 detail[512];
	static const int32_t prompt_ids[8] = {11, 92, 43, 14, 205, 76, 137, 58};

	ref_eng rt;
	ref_load(&rt, synth_tied_model_path, 400);
	ref_eng ru;
	ref_load(&ru, synth_tied_twin_path, 400);
	if (rt.m.vocab_size == 0 || ru.m.vocab_size == 0) {
		record_result(OPFAM_ORCHESTRATION, "tied_embedding.setup", V_FAIL,
					  "failed to load tied/twin synth models");
		return;
	}

	int32_t		chain_tied[6]  = {0};
	int32_t		chain_twin[6]  = {0};
	int32_t		chain_again[6] = {0};
	status_code st			   = ref_generate(&rt, prompt_ids, 8, 6, chain_tied);
	status_code su			   = ref_generate(&ru, prompt_ids, 8, 6, chain_twin);
	kvcache_reset(&rt.kv);
	status_code sv = ref_generate(&rt, prompt_ids, 8, 6, chain_again);

	int finite = 1;
	for (int i = 0; i < 6; i++)
		if (chain_tied[i] < 0 || chain_tied[i] >= rt.m.vocab_size)
			finite = 0;
	int ok = (st == OK && su == OK && sv == OK) && finite &&
			 memcmp(chain_tied, chain_twin, sizeof(chain_tied)) == 0 &&
			 memcmp(chain_tied, chain_again, sizeof(chain_again)) == 0;
	snprintf(detail, sizeof(detail),
			 "tied=[%d,%d,%d,%d,%d,%d] twin=[%d,%d,%d,%d,%d,%d] repeat0=%d st=%d/%d/%d "
			 "finite=%d vocab=%d",
			 chain_tied[0], chain_tied[1], chain_tied[2], chain_tied[3], chain_tied[4],
			 chain_tied[5], chain_twin[0], chain_twin[1], chain_twin[2], chain_twin[3],
			 chain_twin[4], chain_twin[5],
			 memcmp(chain_tied, chain_again, sizeof(chain_again)) == 0, (int)st, (int)su, (int)sv,
			 finite, rt.m.vocab_size);
	record_result(OPFAM_ORCHESTRATION, "tied_embeddings_llama32_flow", ok ? V_PASS : V_FAIL,
				  detail);
	ref_free(&rt);
	ref_free(&ru);
}

static int range_read_matches(const gguf_ctx *ctx, const gguf_tensor *t, const gguf_tensor *ref,
							  size_t off, size_t len) {
	uint8_t			  *buf = xmalloc(len + 1);
	gguf_tensor_source src = {(gguf_ctx *)ctx, t};
	int				   ok  = gguf_tensor_read(&src, off, buf + 1, len) == OK &&
							 memcmp(buf + 1, (const uint8_t *)ref->data + off, len) == 0;
	xfree(buf);
	return ok;
}

static void t_no_mmap_tensor_range_reads(void) {
	backend *be = NULL;
	model	 m;
	gguf_ctx ref;
	memset(&m, 0, sizeof(m));
	if (backend_create("cpu", 0, &be) != OK ||
		model_load_backend_ex_repack(&m, synth_chat_model_path, be, 0, NULL) != OK ||
		loader_load(&ref, synth_chat_model_path) != OK) {
		record_result(OPFAM_ORCHESTRATION, "no_mmap_tensor_range_reads", V_FAIL, "load failed");
		return;
	}

	int checked = 0;
	int ok		= 1;
	for (size_t i = 0; i < m.gctx.n_tensors; i++) {
		const gguf_tensor *t  = &m.gctx.tensors[i];
		const gguf_tensor *rt = gguf_find_tensor(&ref, t->name);
		if (!rt || t->byte_size < 16)
			continue;
		size_t partial = t->byte_size - 7 < 33 ? t->byte_size - 7 : 33;
		ok			   = ok && range_read_matches(&m.gctx, t, rt, 0, t->byte_size) &&
						 range_read_matches(&m.gctx, t, rt, 7, partial);
		checked++;
	}

	char detail[96];
	snprintf(detail, sizeof(detail), "%d tensors read by range match mmap data", checked);
	record_result(OPFAM_ORCHESTRATION, "no_mmap_tensor_range_reads",
				  ok && checked > 0 ? V_PASS : V_FAIL, detail);

	gguf_free(&ref);
	model_free(&m);
	backend_destroy(be);
}

static void t_mmap_off_two_turn_matches_mmap_on(void) {
	config base		 = config_defaults();
	base.device		 = "cpu0";
	base.model		 = synth_chat_model_path;
	base.repack		 = "all";
	base.flash_attn	 = true;
	base.ctx_size	 = 400;
	base.seed		 = 7;
	config cfg_off	 = base;
	cfg_off.use_mmap = false;
	config cfg_on	 = base;
	cfg_on.use_mmap	 = true;

	gguf_ctx preparsed;
	int		 have_preparsed = loader_load_metadata(&preparsed, synth_chat_model_path) == OK;
	if (have_preparsed)
		cfg_off.preparsed_gguf = &preparsed;
	context off = {0}, on = {0};
	int		ok =
		have_preparsed && context_init(&off, &cfg_off) == OK && context_init(&on, &cfg_on) == OK;
	if (have_preparsed)
		gguf_free(&preparsed);
	if (ok) {
		context_reset(&off);
		context_reset(&on);
		off.debug_forward = true;
		on.debug_forward  = true;
		ok				  = engine_prepare_system(&off, NULL, true) == OK &&
							engine_prepare_system(&on, NULL, true) == OK;
	}
	if (ok) {
		context_idle_prefill_start(&off);
		context_idle_prefill_start(&on);
	}
	gen_capture	   cap_off = {0}, cap_on = {0};
	sampler_params sp;
	greedy_params(&sp);
	int			first_tok_diff	 = -1;
	int			first_logit_diff = -1;
	uint64_t	diff_hash_off = 0, diff_hash_on = 0;
	int			gen_off = 0, gen_on = 0;
	const char *prompts[2] = {"hello there", "tell me something interesting"};
	for (int turn = 0; ok && turn < 2; turn++) {
		context_idle_prefill_wait(&off);
		context_idle_prefill_wait(&on);
		memset(&cap_off, 0, sizeof(cap_off));
		memset(&cap_on, 0, sizeof(cap_on));
		cap_off.c = &off;
		cap_on.c  = &on;
		gen_off	  = context_chat_turn(&off, "user", prompts[turn], true, 6, &sp, gen_capture_cb,
									  &cap_off, "");
		gen_on	  = context_chat_turn(&on, "user", prompts[turn], true, 6, &sp, gen_capture_cb,
									  &cap_on, "");
		if (gen_off != 6 || gen_on != 6 || cap_off.n != cap_on.n)
			ok = 0;
		for (int i = 0; i < cap_off.n && i < cap_on.n; i++) {
			if (cap_off.ids[i] != cap_on.ids[i] && first_tok_diff < 0)
				first_tok_diff = turn * 6 + i;
			if (cap_off.logit_hash[i] != cap_on.logit_hash[i] && first_logit_diff < 0) {
				first_logit_diff = turn * 6 + i;
				diff_hash_off	 = cap_off.logit_hash[i];
				diff_hash_on	 = cap_on.logit_hash[i];
			}
		}
		if (turn == 0) {
			context_idle_prefill_start(&off);
			context_idle_prefill_start(&on);
		}
	}
	ok = ok && first_tok_diff < 0 && first_logit_diff < 0;
	char detail[192];
	snprintf(detail, sizeof(detail),
			 "off=%d on=%d first_tok_diff=%d first_logit_diff=%d hash_off=%016llx hash_on=%016llx",
			 gen_off, gen_on, first_tok_diff, first_logit_diff, (unsigned long long)diff_hash_off,
			 (unsigned long long)diff_hash_on);
	record_result(OPFAM_ORCHESTRATION, "mmap_off_two_turn_matches_mmap_on", ok ? V_PASS : V_FAIL,
				  detail);
	context_free(&off);
	context_free(&on);
}

static void t_shared_memory_roundtrip(void) {
	backend	  *host = NULL, *dev = NULL;
	backend	  *members[2];
	mem_store *store = NULL;
	int ok = backend_create("cpu", 0, &host) == OK && backend_create("vulkan", 0, &dev) == OK;
	if (!ok) {
		record_result(OPFAM_ORCHESTRATION, "shared_memory_roundtrip", V_SKIP,
					  "cpu/vulkan unavailable");
		if (host)
			backend_destroy(host);
		if (dev)
			backend_destroy(dev);
		return;
	}
	members[0]	   = host;
	members[1]	   = dev;
	status_code ms = mem_store_open(&store, members, 2);
	if (ms != OK) {
		record_result(OPFAM_ORCHESTRATION, "shared_memory_roundtrip", V_FAIL,
					  "shared store open failed");
		backend_destroy(dev);
		backend_destroy(host);
		return;
	}
	if (!store) {
		record_result(OPFAM_ORCHESTRATION, "shared_memory_roundtrip", V_SKIP,
					  "no shared memory provider");
		backend_destroy(dev);
		backend_destroy(host);
		return;
	}

	int	  n = 32, k = 64;
	float diff = 9e9f;
	if (ok) {
		mem_alloc *a	 = NULL;
		void	  *base	 = NULL;
		size_t	   bytes = (size_t)n * k * sizeof(float);
		ok				 = mem_store_alloc(store, bytes, &a, &base) == OK;
		float *w		 = base;
		for (int i = 0; i < n * k; i++)
			w[i] = (float)((i * 37) % 101 - 50) * 0.001f;
		ok = ok && mem_store_flush(store) == OK;

		buffer w_host, w_dev, x_host, x_dev, y_host, y_dev;
		memset(&w_host, 0, sizeof(w_host));
		memset(&w_dev, 0, sizeof(w_dev));
		ok = ok && mem_store_view(store, a, 0, bytes, host, &w_host) == OK &&
			 mem_store_view(store, a, 0, bytes, dev, &w_dev) == OK;
		mem_store_summary summary;
		mem_store_summary_get(store, &summary);
		ok = ok && summary.provider && summary.bytes == bytes && summary.total == 2 &&
			 summary.covered == 2 && mem_store_role_of(store, host) == MEM_ROLE_SHARED &&
			 mem_store_role_of(store, dev) == MEM_ROLE_SHARED;

		float *x = xmalloc((size_t)k * sizeof(float));
		for (int i = 0; i < k; i++)
			x[i] = (float)((i * 13) % 29 - 14) * 0.01f;
		buffer_alloc_f32(host, k, &x_host);
		buffer_alloc_f32(dev, k, &x_dev);
		buffer_alloc_f32(host, n, &y_host);
		buffer_alloc_f32(dev, n, &y_dev);
		host->buffer_write_f32(host, &x_host, x, k);
		dev->buffer_write_f32(dev, &x_dev, x, k);

		float *yh = xmalloc((size_t)n * sizeof(float));
		float *yd = xmalloc((size_t)n * sizeof(float));
		ok = ok && host->matmul(host, &w_host, GGML_TYPE_F32, &x_host, &y_host, n, k) == OK &&
			 dev->matmul(dev, &w_dev, GGML_TYPE_F32, &x_dev, &y_dev, n, k) == OK &&
			 host->buffer_read_f32(host, &y_host, yh, n) == OK &&
			 dev->buffer_read_f32(dev, &y_dev, yd, n) == OK;
		if (ok) {
			diff = 0;
			for (int i = 0; i < n; i++) {
				float d = fabsf(yh[i] - yd[i]);
				if (d > diff)
					diff = d;
			}
			ok = diff <= 2e-4f;
		}
		xfree(x);
		xfree(yh);
		xfree(yd);
		buffer_release(&x_host);
		buffer_release(&x_dev);
		buffer_release(&y_host);
		buffer_release(&y_dev);
		buffer_release(&w_host);
		buffer_release(&w_dev);
	}
	char detail[128];
	snprintf(detail, sizeof(detail), "store=%d max|d|=%.3e", store != NULL, diff);
	record_result(OPFAM_ORCHESTRATION, "shared_memory_roundtrip", ok ? V_PASS : V_FAIL, detail);
	mem_store_free(store);
	backend_destroy(dev);
	backend_destroy(host);
}

static void t_shared_store_cpu_prefill(void) {
	if (!backend_device_uma("vulkan0")) {
		record_result(OPFAM_ORCHESTRATION, "shared_store_cpu_prefill", V_SKIP,
					  "vulkan0 is not a unified-memory device");
		return;
	}

	config base				 = config_defaults();
	base.device				 = "cpu0";
	base.model				 = synth_chat_model_path;
	base.use_mmap			 = false;
	base.flash_attn			 = true;
	base.ctx_size			 = 1200;
	base.seed				 = 7;
	config shared			 = base;
	shared.n_prefill_devices = 1;
	snprintf(shared.prefill_devices[0], sizeof(shared.prefill_devices[0]), "vulkan0");

	context one, two;
	memset(&one, 0, sizeof(one));
	memset(&two, 0, sizeof(two));
	int		n = 32;
	int32_t ids[32];
	float	diff = 9e9f;
	int		rc1 = 0, rc2 = 0;
	int		ok = context_init(&one, &base) == OK && context_init(&two, &shared) == OK;
	if (ok) {
		for (int i = 0; i < n; i++)
			ids[i] = (int32_t)(i % one.m.vocab_size);
		prefill_result r1 = context_prefill_tokens(&one, ids, n, "prefill", true);
		prefill_result r2 = context_prefill_tokens(&two, ids, n, "prefill", true);
		rc1				  = r1.rc;
		rc2				  = r2.rc;
		diff			  = 0;
		for (int i = 0; i < one.m.vocab_size; i++) {
			float d = fabsf(compute_logits_host_view(&one.scratch)[i] -
							compute_logits_host_view(&two.scratch)[i]);
			if (d > diff)
				diff = d;
		}
	}
	ok = ok && rc1 == n && rc2 == n && two.mem_store != NULL && diff <= 2e-3f;
	char detail[160];
	snprintf(detail, sizeof(detail), "store=%d max|d|=%.3e rc=%d/%d", two.mem_store != NULL, diff,
			 rc1, rc2);
	record_result(OPFAM_ORCHESTRATION, "shared_store_cpu_prefill", ok ? V_PASS : V_FAIL, detail);
	context_free(&one);
	context_free(&two);
}

typedef struct {
	context *c;
	int32_t	 ids[16];
	int		 n;
} host_step_capture;

static status_code host_logits_step(void *ud, int32_t token, int pos, float *logits_out) {
	(void)token;
	host_step_capture *cap = ud;
	context			  *c   = cap->c;
	float			  *dst = logits_out ? logits_out : c->scratch.logits_host;
	memset(dst, 0, (size_t)c->m.vocab_size * sizeof(float));
	dst[40 + (pos % 20)] = 50.0f;
	return OK;
}

static void host_step_token(int32_t id, const char *piece, int pn, void *ud) {
	(void)piece;
	(void)pn;
	host_step_capture *cap = ud;
	if (cap->n < (int)ARRAY_LEN(cap->ids))
		cap->ids[cap->n++] = id;
}

static void t_decode_step_host_logits(void) {
	char	detail[256];
	context c;
	if (!ctx_init_for(&c, 300)) {
		record_result(OPFAM_ORCHESTRATION, "decode_step_host_logits", V_FAIL,
					  "context_init failed");
		return;
	}
	int32_t	  ids[4] = {10, 11, 12, 13};
	const int n		 = 4;
	const int want	 = 4;

	host_step_capture cap;
	memset(&cap, 0, sizeof(cap));
	cap.c			 = &c;
	c.logits_on_host = true;
	c.decode_step	 = host_logits_step;
	c.decode_step_ud = &cap;

	sampler_params sp;
	greedy_params(&sp);
	int rc = context_completion_ids(&c, ids, n, want, &sp, host_step_token, &cap);

	int ok = rc == want && cap.n == want;
	for (int i = 1; i < cap.n && i < want; i++)
		if (cap.ids[i] != 40 + ((n + i - 1) % 20))
			ok = 0;
	snprintf(detail, sizeof(detail),
			 "rc=%d generated=%d ids=[%d,%d,%d,%d] expected_tail=[%d,%d,%d]", rc, cap.n, cap.ids[0],
			 cap.ids[1], cap.ids[2], cap.ids[3], 40 + ((n + 0) % 20), 40 + ((n + 1) % 20),
			 40 + ((n + 2) % 20));
	record_result(OPFAM_ORCHESTRATION, "decode_step_host_logits", ok ? V_PASS : V_FAIL, detail);
	context_free(&c);
}

void run_orchestration_tests(void) {
	synth_suite_common_init();
	t_full_turn_greedy_matches_reference();
	t_chunked_vs_unchunked();
	t_batch_boundary_lengths();
	t_prefix_reuse_accounting();
	t_prefill_progress_reporting();
	t_interrupt_prefill_poisons();
	t_interrupt_mid_decode_continues();
	t_context_full_unit();
	t_engine_exit_code_context_full();
	t_tied_embedding_flow();
	t_no_mmap_tensor_range_reads();
	t_mmap_off_two_turn_matches_mmap_on();
	t_shared_memory_roundtrip();
	t_shared_store_cpu_prefill();
	t_decode_step_host_logits();
}
