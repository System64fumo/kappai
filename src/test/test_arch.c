#include "recipe/graph.h"
#include "recipe/internal.h"
#include "test_core.h"

typedef struct {
	FILE *f;
} gen_trace;

static status_code gen_trace_after(void *ud, const exec_ctx *ctx, int op_index, size_t out_elems) {
	gen_trace *t = ud;
	if (!t->f || ctx->li < 0 || ctx->op->out == RECIPE_SLOT_NONE)
		return OK;
	buffer *b = batch_slot(ctx->bs, ctx->op->out);
	if (!b || !b->size)
		return OK;
	int n = (int)(b->size / sizeof(float));
	if (ctx->m->n_ctx > 0 && ctx->rows.n_rows < ctx->m->n_ctx && n % ctx->m->n_ctx == 0)
		n = n / ctx->m->n_ctx * ctx->rows.n_rows;
	if (out_elems > 0 && out_elems < (size_t)n)
		n = (int)out_elems;
	if (n <= 0)
		return OK;
	backend *be = b->owner ? b->owner : ctx->layer_be;
	if (!be || !be->buffer_read_f32)
		return OK;
	if (be->synchronize)
		be->synchronize(be);
	float *data = xmalloc((size_t)n * sizeof(float));
	if (be->buffer_read_f32(be, b, data, n) != OK) {
		xfree(data);
		return OK;
	}
	double sum = 0, ss = 0;
	for (int i = 0; i < n; i++) {
		sum += data[i];
		ss += (double)data[i] * data[i];
	}
	double isum = 0, iss = 0;
	int	   in_n = 0;
	if (ctx->op->in[0] != RECIPE_SLOT_NONE) {
		buffer *ib = batch_slot(ctx->bs, ctx->op->in[0]);
		if (ib && ib->size) {
			in_n = (int)(ib->size / sizeof(float));
			if (ctx->m->n_ctx > 0 && ctx->rows.n_rows < ctx->m->n_ctx && in_n % ctx->m->n_ctx == 0)
				in_n = in_n / ctx->m->n_ctx * ctx->rows.n_rows;
			backend *ibe = ib->owner ? ib->owner : ctx->layer_be;
			if (ibe && ibe->buffer_read_f32) {
				float *ind = xmalloc((size_t)in_n * sizeof(float));
				if ((!ibe->synchronize || (ibe->synchronize(ibe), 1)) &&
					ibe->buffer_read_f32(ibe, ib, ind, in_n) == OK) {
					for (int i = 0; i < in_n; i++) {
						isum += ind[i];
						iss += (double)ind[i] * ind[i];
					}
				}
				xfree(ind);
			}
		}
	}
	fprintf(t->f,
			"li=%d op=%d kind=%s slot=%u n=%d sum=%.9e rms=%.9e "
			"in_n=%d in_sum=%.9e in_rms=%.9e\n",
			ctx->li, op_index, recipe_op_name(ctx->op->kind), ctx->op->out, n, sum, sqrt(ss / n),
			in_n, isum, in_n ? sqrt(iss / in_n) : 0.0);
	xfree(data);
	return OK;
}

typedef struct {
	model m;
	void *tok_embd_raw;
	void *output_norm_raw;
	void *output_w_raw;
	int	  n_layers;
	int	  n_ctx;
} synth_model;

typedef struct {
	const char *name;
	int			n_layers, dim, n_heads, n_kv_heads, head_dim, intermediate, vocab;
	int			n_experts;
	int			n_experts_used;
	int			n_shared_experts;
	int			moe_intermediate;
	int			n_group;
	int			topk_group;
	float		routed_scale;
	int			norm_topk_prob;
	int			first_dense_layer;
	int			n_layer_kv_from_start;
	int			q_lora;
	int			kv_lora;
	int			qk_head;
	int			qk_rope;
	int			qk_nope;
	int			v_head;
} synth_cfg;

static void weight_alloc(backend *a, weight_class wc, const tensor_desc *desc, buffer *out) {
	backend *home = backend_weight_home(a, wc);
	home->buffer_alloc_weight(home, desc, out);
}

static void synth_weight_free(buffer *buf) {
	if (buf->owner)
		buf->owner->buffer_free(buf->owner, buf);
}

static void *alloc_q4_k_weights(int rows, int cols) {
	if (cols % 256 != 0) {
		fprintf(stderr, "alloc_q4_k_weights: cols=%d not multiple of 256\n", cols);
		exit(2);
	}
	size_t blocks_per_row = (size_t)cols / 256;
	size_t n_blocks		  = (size_t)rows * blocks_per_row;
	void  *p			  = xcalloc(n_blocks, 144);
	seed_test_rng(0x1234ULL + ((uint64_t)rows * 31) + ((uint64_t)cols * 7));
	fill_random_blocks(p, (int)n_blocks, 144, GGML_TYPE_Q4_K);
	return p;
}

static void *alloc_f32_weights(int n, float bias) {
	float *p = xmalloc((size_t)n * sizeof(float));
	seed_test_rng(0xABCDULL + (uint64_t)n);
	fill_random_f32(p, n, 1.0f);
	for (int i = 0; i < n; i++)
		p[i] += bias;
	return p;
}

static const synth_cfg ARCH_CFG_SMALL = {
	.name		  = "small",
	.n_layers	  = 2,
	.dim		  = 512,
	.n_heads	  = 8,
	.n_kv_heads	  = 4,
	.head_dim	  = 64,
	.intermediate = 1024,
	.vocab		  = 512,
};

static const synth_cfg ARCH_CFG_DEEPER = {
	.name		  = "deeper",
	.n_layers	  = 4,
	.dim		  = 512,
	.n_heads	  = 8,
	.n_kv_heads	  = 4,
	.head_dim	  = 64,
	.intermediate = 1024,
	.vocab		  = 512,
};

static const synth_cfg ARCH_CFG_KV_SHARED = {
	.name				   = "kv_shared",
	.n_layers			   = 10,
	.dim				   = 512,
	.n_heads			   = 8,
	.n_kv_heads			   = 4,
	.head_dim			   = 64,
	.intermediate		   = 1024,
	.vocab				   = 512,
	.n_layer_kv_from_start = 5,
};

static const synth_cfg ARCH_CFG_MLA = {
	.name			   = "mla",
	.n_layers		   = 2,
	.dim			   = 512,
	.n_heads		   = 8,
	.n_kv_heads		   = 8,
	.head_dim		   = 64,
	.intermediate	   = 1024,
	.vocab			   = 512,
	.n_experts		   = 16,
	.n_experts_used	   = 4,
	.n_shared_experts  = 1,
	.moe_intermediate  = 512,
	.routed_scale	   = 1.0f,
	.norm_topk_prob	   = 1,
	.first_dense_layer = 0,
	.q_lora			   = 256,
	.kv_lora		   = 128,
	.qk_head		   = 64,
	.qk_rope		   = 32,
	.qk_nope		   = 32,
	.v_head			   = 64,
};

static const synth_cfg ARCH_CFG_MLA_DENSE_FIRST = {
	.name			   = "mla_dense_first",
	.n_layers		   = 4,
	.dim			   = 512,
	.n_heads		   = 8,
	.n_kv_heads		   = 8,
	.head_dim		   = 64,
	.intermediate	   = 1024,
	.vocab			   = 512,
	.n_experts		   = 16,
	.n_experts_used	   = 4,
	.n_shared_experts  = 1,
	.moe_intermediate  = 512,
	.routed_scale	   = 1.0f,
	.norm_topk_prob	   = 1,
	.first_dense_layer = 2,
	.q_lora			   = 256,
	.kv_lora		   = 128,
	.qk_head		   = 64,
	.qk_rope		   = 32,
	.qk_nope		   = 32,
	.v_head			   = 64,
};

static const synth_cfg ARCH_CFG_MLA_WIDE = {
	.name			   = "mla_wide",
	.n_layers		   = 2,
	.dim			   = 512,
	.n_heads		   = 8,
	.n_kv_heads		   = 8,
	.head_dim		   = 96,
	.intermediate	   = 1024,
	.vocab			   = 512,
	.n_experts		   = 16,
	.n_experts_used	   = 4,
	.n_shared_experts  = 1,
	.moe_intermediate  = 512,
	.routed_scale	   = 1.0f,
	.norm_topk_prob	   = 1,
	.first_dense_layer = 0,
	.q_lora			   = 256,
	.kv_lora		   = 128,
	.qk_head		   = 96,
	.qk_rope		   = 32,
	.qk_nope		   = 64,
	.v_head			   = 96,
};

static const synth_cfg ARCH_CFG_GLM5 = {
	.name			   = "glm5",
	.n_layers		   = 4,
	.dim			   = 256,
	.n_heads		   = 8,
	.n_kv_heads		   = 8,
	.head_dim		   = 32,
	.intermediate	   = 256,
	.vocab			   = 512,
	.n_experts		   = 8,
	.n_experts_used	   = 2,
	.n_shared_experts  = 1,
	.moe_intermediate  = 128,
	.routed_scale	   = 1.0f,
	.norm_topk_prob	   = 1,
	.first_dense_layer = 2,
	.q_lora			   = 64,
	.kv_lora		   = 32,
	.qk_head		   = 32,
	.qk_rope		   = 0,
	.qk_nope		   = 32,
	.v_head			   = 32,
};

static const synth_cfg *g_synth_build_cfg = NULL;

static size_t synth_q4_k_buf_size(int rows, int cols) {
	size_t blocks_per_row = (size_t)cols / 256;
	return (size_t)rows * blocks_per_row * 144;
}

static void *synth_alloc_q4_k(int rows, int cols) {
	return xcalloc(1, synth_q4_k_buf_size(rows, cols));
}

static float *synth_alloc_f32(int n) {
	return xmalloc((size_t)n * sizeof(float));
}

static void synth_fill_q4_k(void *p, int rows, int cols) {
	size_t blocks_per_row = (size_t)cols / 256;
	size_t n_blocks		  = (size_t)rows * blocks_per_row;
	seed_test_rng(0x1234ULL + ((uint64_t)rows * 31) + ((uint64_t)cols * 7));
	fill_random_blocks(p, (int)n_blocks, 144, GGML_TYPE_Q4_K);
}

static void synth_fill_f32_scaled(float *p, int n, float scale, float bias) {
	seed_test_rng(0xABCDULL + (uint64_t)n);
	fill_random_f32(p, n, scale);
	for (int i = 0; i < n; i++)
		p[i] += bias;
}

static void synth_fill_f32(float *p, int n, float bias) {
	synth_fill_f32_scaled(p, n, 1.0f, bias);
}

static void synth_alloc_layer(layer_weights *L, int li, const synth_cfg *cfg, model *m) {
	if (m->arch_info->has_variable_layer_dims) {
		L->is_global_layer = m->layer_dims.is_global_layer[li];
		L->head_dim =
			L->is_global_layer ? m->layer_dims.head_dim_global : m->layer_dims.head_dim_swa;
		L->intermediate = m->layer_dims.ffn_lengths[li];
		L->n_kv_heads	= m->layer_dims.n_kv_heads_per_layer[li];
	} else {
		L->head_dim		   = cfg->head_dim;
		L->intermediate	   = cfg->intermediate;
		L->is_global_layer = 0;
		L->n_kv_heads	   = cfg->n_kv_heads;
	}
	L->has_own_v = 1;
	if (m->arch_info->is_kda && m->hybrid.recurrent_layers)
		L->is_recurrent = m->hybrid.recurrent_layers[li];

	int				 q_out		  = cfg->n_heads * L->head_dim;
	int				 kv_out		  = L->n_kv_heads * L->head_dim;
	const arch_info *ai			  = m->arch_info;
	int				 is_moe_layer = cfg->n_experts > 0 && li >= cfg->first_dense_layer;
	L->is_moe_layer				  = is_moe_layer;

	L->attn_norm_w.host_ptr = synth_alloc_f32(cfg->dim);
	L->wq.host_ptr			= synth_alloc_q4_k(q_out, cfg->dim);
	L->wk.host_ptr			= synth_alloc_q4_k(kv_out, cfg->dim);
	L->wv.host_ptr			= synth_alloc_q4_k(kv_out, cfg->dim);
	L->wo.host_ptr			= synth_alloc_q4_k(cfg->dim, q_out);
	L->ffn_norm_w.host_ptr	= synth_alloc_f32(cfg->dim);
	L->gate_w.host_ptr		= synth_alloc_q4_k(cfg->intermediate, cfg->dim);
	L->up_w.host_ptr		= synth_alloc_q4_k(cfg->intermediate, cfg->dim);
	L->down_w.host_ptr		= synth_alloc_q4_k(cfg->dim, cfg->intermediate);

	if (ai->has_qk_norm) {
		int hd					  = L->head_dim;
		L->attn_q_norm_w.host_ptr = synth_alloc_f32(hd);
		L->attn_k_norm_w.host_ptr = synth_alloc_f32(hd);
	}
	if (ai->has_attn_post_norm) {
		L->post_attn_norm_w.host_ptr = synth_alloc_f32(cfg->dim);
	}
	if (ai->has_ffn_post_norm) {
		L->post_ffn_norm_w.host_ptr = synth_alloc_f32(cfg->dim);
	}

	if (is_moe_layer) {
		int E = cfg->n_experts;

		L->router_w.host_ptr = synth_alloc_f32(cfg->dim * E);
		if (ai->uses_moe_softmax_router) {
			L->router_scale_w.host_ptr = synth_alloc_f32(cfg->dim);
		}
		L->ffn_pre_norm_2_w.host_ptr  = synth_alloc_f32(cfg->dim);
		L->ffn_post_norm_1_w.host_ptr = synth_alloc_f32(cfg->dim);
		L->ffn_post_norm_2_w.host_ptr = synth_alloc_f32(cfg->dim);

		int expert_block = cfg->dim * cfg->moe_intermediate;
		L->experts		 = xcalloc((size_t)E, sizeof(struct expert_desc));
		float *exp_gate	 = xmalloc((size_t)E * expert_block * sizeof(float));
		float *exp_up	 = xmalloc((size_t)E * expert_block * sizeof(float));
		float *exp_down	 = xmalloc((size_t)E * expert_block * sizeof(float));
		for (int e = 0; e < E; e++) {
			float *base					= exp_gate + ((size_t)e * expert_block);
			L->experts[e].gate_w		= base;
			L->experts[e].gate_type		= GGML_TYPE_F32;
			L->experts[e].gate_scale	= 1.0f;
			base						= exp_up + ((size_t)e * expert_block);
			L->experts[e].up_w			= base;
			L->experts[e].up_type		= GGML_TYPE_F32;
			L->experts[e].up_scale		= 1.0f;
			base						= exp_down + ((size_t)e * expert_block);
			L->experts[e].down_w		= base;
			L->experts[e].down_type		= GGML_TYPE_F32;
			L->experts[e].down_scale	= 1.0f;
			L->experts[e].gate_up_fused = 0;
		}

		if (cfg->n_shared_experts > 0) {
			int sh_inter			 = cfg->moe_intermediate * cfg->n_shared_experts;
			int sh_block			 = cfg->dim * sh_inter;
			L->shexp_gate_w.host_ptr = synth_alloc_f32(sh_block);
			L->shexp_gate_w.type	 = GGML_TYPE_F32;
			L->shexp_up_w.host_ptr	 = synth_alloc_f32(sh_block);
			L->shexp_up_w.type		 = GGML_TYPE_F32;
			L->shexp_down_w.host_ptr = synth_alloc_f32(sh_inter * cfg->dim);
			L->shexp_down_w.type	 = GGML_TYPE_F32;
		}
	}

	if (m->arch_info->is_mla && m->mla.q_lora > 0) {
		int q_lora	  = m->mla.q_lora;
		int kv_lora	  = m->mla.kv_lora;
		int qk_rope	  = m->mla.qk_rope;
		int kv_a_rows = kv_lora + qk_rope;
		int q_b_rows  = m->n_heads * m->mla.qk_head;
		int v_head	  = m->mla.v_head;
		int wo_in	  = m->n_heads * v_head;
		int dim		  = m->dim;

		L->q_a_w.host_ptr		= synth_alloc_f32(dim * q_lora);
		L->kv_a_w.host_ptr		= synth_alloc_f32(dim * kv_a_rows);
		L->q_a_norm_w.host_ptr	= synth_alloc_f32(q_lora);
		L->q_b_w.host_ptr		= synth_alloc_f32(q_lora * q_b_rows);
		L->kv_a_norm_w.host_ptr = synth_alloc_f32(kv_lora);
		L->k_b_w.host_ptr		= synth_alloc_f32(kv_lora * wo_in);
		L->v_b_w.host_ptr		= synth_alloc_f32(kv_lora * wo_in);
	}

	if (ai->is_kda) {
		const int	 hc		 = m->kda.hc_count;
		const size_t hc_dim	 = (size_t)hc * m->dim;
		const size_t hc_mix	 = (size_t)(2 + hc) * hc;
		const int	 S		 = m->kda.head_dim;
		const int	 d_inner = m->hybrid.value_dim;
		const int	 K		 = m->hybrid.conv_kernel;
		const int	 H		 = m->n_heads;

		L->hc_attn_fn_w.host_ptr	= synth_alloc_f32((int)(hc_dim * hc_mix));
		L->hc_ffn_fn_w.host_ptr		= synth_alloc_f32((int)(hc_dim * hc_mix));
		L->hc_attn_base_w.host_ptr	= synth_alloc_f32((int)hc_mix);
		L->hc_ffn_base_w.host_ptr	= synth_alloc_f32((int)hc_mix);
		L->hc_attn_scale_w.host_ptr = synth_alloc_f32(3);
		L->hc_ffn_scale_w.host_ptr	= synth_alloc_f32(3);

		L->kda_f_a_w.host_ptr	 = synth_alloc_f32(m->dim * S);
		L->kda_f_b_w.host_ptr	 = synth_alloc_f32(S * d_inner);
		L->kda_g_a_w.host_ptr	 = synth_alloc_f32(m->dim * S);
		L->kda_g_b_w.host_ptr	 = synth_alloc_f32(S * d_inner);
		L->ssm_beta_w.host_ptr	 = synth_alloc_f32(m->dim * H);
		L->ssm_a.host_ptr		 = synth_alloc_f32(H);
		L->ssm_dt_b.host_ptr	 = synth_alloc_f32(d_inner);
		L->ssm_norm_w.host_ptr	 = synth_alloc_f32(S);
		L->kda_conv_q_w.host_ptr = synth_alloc_f32(K * d_inner);
		L->kda_conv_k_w.host_ptr = synth_alloc_f32(K * d_inner);
		L->kda_conv_v_w.host_ptr = synth_alloc_f32(K * d_inner);
	}
}

static void synth_fill_layer_rng(layer_weights *L, int li, uint64_t *seed) {
	const synth_cfg *cfg	= g_synth_build_cfg;
	int				 q_out	= cfg->n_heads * cfg->head_dim;
	int				 kv_out = cfg->n_kv_heads * cfg->head_dim;

	synth_fill_f32((float *)L->attn_norm_w.host_ptr, cfg->dim, 1.0f);
	synth_fill_q4_k((void *)L->wq.host_ptr, q_out, cfg->dim);
	synth_fill_q4_k((void *)L->wk.host_ptr, kv_out, cfg->dim);
	synth_fill_q4_k((void *)L->wv.host_ptr, kv_out, cfg->dim);
	synth_fill_q4_k((void *)L->wo.host_ptr, cfg->dim, q_out);
	synth_fill_f32((float *)L->ffn_norm_w.host_ptr, cfg->dim, 1.0f);
	synth_fill_q4_k((void *)L->gate_w.host_ptr, cfg->intermediate, cfg->dim);
	synth_fill_q4_k((void *)L->up_w.host_ptr, cfg->intermediate, cfg->dim);
	synth_fill_q4_k((void *)L->down_w.host_ptr, cfg->dim, cfg->intermediate);

	if (L->attn_q_norm_w.host_ptr) {
		int hd = cfg->head_dim;
		synth_fill_f32((float *)L->attn_q_norm_w.host_ptr, hd, 1.0f);
		synth_fill_f32((float *)L->attn_k_norm_w.host_ptr, hd, 1.0f);
	}
	if (L->post_attn_norm_w.host_ptr) {
		synth_fill_f32((float *)L->post_attn_norm_w.host_ptr, cfg->dim, 1.0f);
	}
	if (L->post_ffn_norm_w.host_ptr) {
		synth_fill_f32((float *)L->post_ffn_norm_w.host_ptr, cfg->dim, 1.0f);
	}

	if (L->is_moe_layer) {
		int E = cfg->n_experts;
		synth_fill_f32((float *)L->router_w.host_ptr, cfg->dim * E, 0.0f);
		for (int i = 0; i < cfg->dim * E; i++)
			((float *)L->router_w.host_ptr)[i] *= 2.0f / (float)cfg->dim;
		if (L->router_scale_w.host_ptr) {
			synth_fill_f32((float *)L->router_scale_w.host_ptr, cfg->dim, 1.0f);
		}
		synth_fill_f32((float *)L->ffn_pre_norm_2_w.host_ptr, cfg->dim, 1.0f);
		synth_fill_f32((float *)L->ffn_post_norm_1_w.host_ptr, cfg->dim, 1.0f);
		synth_fill_f32((float *)L->ffn_post_norm_2_w.host_ptr, cfg->dim, 1.0f);

		int expert_block = cfg->dim * cfg->moe_intermediate;
		seed_test_rng(*seed + ((uint64_t)li * 1000));
		fill_random_f32((float *)L->experts[0].gate_w, E * expert_block, 1.0f);
		fill_random_f32((float *)L->experts[0].up_w, E * expert_block, 1.0f);
		fill_random_f32((float *)L->experts[0].down_w, E * expert_block, 1.0f);

		if (L->shexp_gate_w.host_ptr) {
			int sh_inter = cfg->moe_intermediate * cfg->n_shared_experts;
			int sh_block = cfg->dim * sh_inter;
			synth_fill_f32((float *)L->shexp_gate_w.host_ptr, sh_block, 0.0f);
			synth_fill_f32((float *)L->shexp_up_w.host_ptr, sh_block, 0.0f);
			synth_fill_f32((float *)L->shexp_down_w.host_ptr, sh_inter * cfg->dim, 0.0f);
		}
	}

	if (L->q_a_w.host_ptr) {
		int q_lora	  = cfg->q_lora;
		int kv_lora	  = cfg->kv_lora;
		int qk_rope	  = cfg->qk_rope;
		int kv_a_rows = kv_lora + qk_rope;
		int q_b_rows  = cfg->n_heads * cfg->qk_head;
		int v_head	  = cfg->v_head;
		int wo_in	  = cfg->n_heads * v_head;
		int dim		  = cfg->dim;

		synth_fill_f32_scaled((float *)L->q_a_w.host_ptr, dim * q_lora, 0.05f, 0.0f);
		synth_fill_f32_scaled((float *)L->kv_a_w.host_ptr, dim * kv_a_rows, 0.05f, 0.0f);
		synth_fill_f32((float *)L->q_a_norm_w.host_ptr, q_lora, 1.0f);
		synth_fill_f32_scaled((float *)L->q_b_w.host_ptr, q_lora * q_b_rows, 0.05f, 0.0f);
		synth_fill_f32((float *)L->kv_a_norm_w.host_ptr, kv_lora, 1.0f);
		synth_fill_f32_scaled((float *)L->k_b_w.host_ptr, kv_lora * wo_in, 0.05f, 0.0f);
		synth_fill_f32_scaled((float *)L->v_b_w.host_ptr, kv_lora * wo_in, 0.05f, 0.0f);
	}

	if (L->hc_attn_fn_w.host_ptr) {
		const int	 hc		 = 4;
		const size_t hc_mix	 = (size_t)(2 + hc) * hc;
		const size_t hc_dim	 = (size_t)hc * cfg->dim;
		const int	 S		 = cfg->head_dim;
		const int	 d_inner = cfg->n_heads * S;
		const int	 K		 = 4;
		const int	 H		 = cfg->n_heads;

		synth_fill_f32((float *)L->hc_attn_fn_w.host_ptr, (int)(hc_dim * hc_mix), 0.0f);
		synth_fill_f32((float *)L->hc_ffn_fn_w.host_ptr, (int)(hc_dim * hc_mix), 0.0f);
		synth_fill_f32((float *)L->hc_attn_base_w.host_ptr, (int)hc_mix, 0.0f);
		synth_fill_f32((float *)L->hc_ffn_base_w.host_ptr, (int)hc_mix, 0.0f);
		synth_fill_f32((float *)L->hc_attn_scale_w.host_ptr, 3, 1.0f);
		synth_fill_f32((float *)L->hc_ffn_scale_w.host_ptr, 3, 1.0f);

		synth_fill_f32((float *)L->kda_f_a_w.host_ptr, cfg->dim * S, 0.0f);
		synth_fill_f32((float *)L->kda_f_b_w.host_ptr, S * d_inner, 0.0f);
		synth_fill_f32((float *)L->kda_g_a_w.host_ptr, cfg->dim * S, 0.0f);
		synth_fill_f32((float *)L->kda_g_b_w.host_ptr, S * d_inner, 0.0f);
		synth_fill_f32((float *)L->ssm_beta_w.host_ptr, cfg->dim * H, 0.0f);
		{
			float *a_p = (float *)L->ssm_a.host_ptr;
			synth_fill_f32(a_p, H, 0.0f);
			for (int h = 0; h < H; h++)
				a_p[h] = -fabsf(a_p[h]) - 0.5f;
		}
		synth_fill_f32((float *)L->ssm_dt_b.host_ptr, d_inner, 0.0f);
		synth_fill_f32((float *)L->ssm_norm_w.host_ptr, S, 1.0f);
		synth_fill_f32((float *)L->kda_conv_q_w.host_ptr, K * d_inner, 0.0f);
		synth_fill_f32((float *)L->kda_conv_k_w.host_ptr, K * d_inner, 0.0f);
		synth_fill_f32((float *)L->kda_conv_v_w.host_ptr, K * d_inner, 0.0f);
	}
}

static void synth_upload_layer(model *m, int li) {
	backend			*a		= m->backend;
	layer_weights	*L		= &m->layers[li];
	const synth_cfg *cfg	= g_synth_build_cfg;
	int				 q_out	= cfg->n_heads * cfg->head_dim;
	int				 kv_out = cfg->n_kv_heads * cfg->head_dim;
	const arch_info *ai		= m->arch_info;
	char			 tname[64];

	snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", li);
	tensor_desc d_an = {.host_data = L->attn_norm_w.host_ptr,
						.type	   = GGML_TYPE_F32,
						.n_dims	   = 1,
						.dims	   = {cfg->dim},
						.name	   = tname};
	weight_alloc(a, WCLASS_NORM, &d_an, &L->attn_norm_w.buf);

	snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", li);
	tensor_desc dq = {.host_data = L->wq.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->dim, q_out},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &dq, &L->wq.buf);
	L->wq.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", li);
	tensor_desc dk = {.host_data = L->wk.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->dim, kv_out},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &dk, &L->wk.buf);
	L->wk.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", li);
	tensor_desc dv = {.host_data = L->wv.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->dim, kv_out},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &dv, &L->wv.buf);
	L->wv.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.attn_o.weight", li);
	tensor_desc dwo = {.host_data = L->wo.host_ptr,
					   .type	  = GGML_TYPE_Q4_K,
					   .n_dims	  = 2,
					   .dims	  = {q_out, cfg->dim},
					   .name	  = tname};
	weight_alloc(a, WCLASS_MATMUL, &dwo, &L->wo.buf);
	L->wo.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", li);
	tensor_desc dfn = {.host_data = L->ffn_norm_w.host_ptr,
					   .type	  = GGML_TYPE_F32,
					   .n_dims	  = 1,
					   .dims	  = {cfg->dim},
					   .name	  = tname};
	weight_alloc(a, WCLASS_NORM, &dfn, &L->ffn_norm_w.buf);

	snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", li);
	tensor_desc dg = {.host_data = L->gate_w.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->dim, cfg->intermediate},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &dg, &L->gate_w.buf);
	L->gate_w.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", li);
	tensor_desc du = {.host_data = L->up_w.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->dim, cfg->intermediate},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &du, &L->up_w.buf);
	L->up_w.type = GGML_TYPE_Q4_K;

	snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", li);
	tensor_desc dd = {.host_data = L->down_w.host_ptr,
					  .type		 = GGML_TYPE_Q4_K,
					  .n_dims	 = 2,
					  .dims		 = {cfg->intermediate, cfg->dim},
					  .name		 = tname};
	weight_alloc(a, WCLASS_MATMUL, &dd, &L->down_w.buf);
	L->down_w.type = GGML_TYPE_Q4_K;

	if (ai->has_qk_norm) {
		int hd = cfg->head_dim;
		snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", li);
		tensor_desc d = {.host_data = L->attn_q_norm_w.host_ptr,
						 .type		= GGML_TYPE_F32,
						 .n_dims	= 1,
						 .dims		= {hd},
						 .name		= tname};
		weight_alloc(a, WCLASS_NORM, &d, &L->attn_q_norm_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", li);
		tensor_desc d2 = {.host_data = L->attn_k_norm_w.host_ptr,
						  .type		 = GGML_TYPE_F32,
						  .n_dims	 = 1,
						  .dims		 = {hd},
						  .name		 = tname};
		weight_alloc(a, WCLASS_NORM, &d2, &L->attn_k_norm_w.buf);
	}
	if (ai->has_attn_post_norm) {
		snprintf(tname, sizeof(tname), "blk.%d.post_attn_norm.weight", li);
		tensor_desc d = {.host_data = L->post_attn_norm_w.host_ptr,
						 .type		= GGML_TYPE_F32,
						 .n_dims	= 1,
						 .dims		= {cfg->dim},
						 .name		= tname};
		weight_alloc(a, WCLASS_NORM, &d, &L->post_attn_norm_w.buf);
	}
	if (ai->has_ffn_post_norm) {
		snprintf(tname, sizeof(tname), "blk.%d.post_ffn_norm.weight", li);
		tensor_desc d = {.host_data = L->post_ffn_norm_w.host_ptr,
						 .type		= GGML_TYPE_F32,
						 .n_dims	= 1,
						 .dims		= {cfg->dim},
						 .name		= tname};
		weight_alloc(a, WCLASS_NORM, &d, &L->post_ffn_norm_w.buf);
	}

	if (L->is_moe_layer) {
		int E = cfg->n_experts;

		snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.weight", li);
		tensor_desc dr = {.host_data = L->router_w.host_ptr,
						  .type		 = GGML_TYPE_F32,
						  .n_dims	 = 2,
						  .dims		 = {cfg->dim, E},
						  .name		 = tname};
		weight_alloc(a, WCLASS_MATMUL, &dr, &L->router_w.buf);

		if (ai->uses_moe_softmax_router) {
			snprintf(tname, sizeof(tname), "blk.%d.ffn_gate_inp.scale", li);
			tensor_desc drs = {.host_data = L->router_scale_w.host_ptr,
							   .type	  = GGML_TYPE_F32,
							   .n_dims	  = 1,
							   .dims	  = {cfg->dim},
							   .name	  = tname};
			weight_alloc(a, WCLASS_MISC, &drs, &L->router_scale_w.buf);
		}

		snprintf(tname, sizeof(tname), "blk.%d.ffn_pre_norm_2.weight", li);
		tensor_desc dpn2 = {.host_data = L->ffn_pre_norm_2_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {cfg->dim},
							.name	   = tname};
		weight_alloc(a, WCLASS_NORM, &dpn2, &L->ffn_pre_norm_2_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ffn_post_norm_1.weight", li);
		tensor_desc dpn1 = {.host_data = L->ffn_post_norm_1_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {cfg->dim},
							.name	   = tname};
		weight_alloc(a, WCLASS_NORM, &dpn1, &L->ffn_post_norm_1_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ffn_post_norm_2.weight", li);
		tensor_desc dpn22 = {.host_data = L->ffn_post_norm_2_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {cfg->dim},
							 .name		= tname};
		weight_alloc(a, WCLASS_NORM, &dpn22, &L->ffn_post_norm_2_w.buf);

		if (L->shexp_gate_w.host_ptr) {
			int sh_inter = cfg->moe_intermediate * cfg->n_shared_experts;

			snprintf(tname, sizeof(tname), "blk.%d.shexp_gate.weight", li);
			tensor_desc d_sg = {.host_data = L->shexp_gate_w.host_ptr,
								.type	   = GGML_TYPE_F32,
								.n_dims	   = 2,
								.dims	   = {cfg->dim, sh_inter},
								.name	   = tname};
			weight_alloc(a, WCLASS_MATMUL, &d_sg, &L->shexp_gate_w.buf);

			snprintf(tname, sizeof(tname), "blk.%d.shexp_up.weight", li);
			tensor_desc d_su = {.host_data = L->shexp_up_w.host_ptr,
								.type	   = GGML_TYPE_F32,
								.n_dims	   = 2,
								.dims	   = {cfg->dim, sh_inter},
								.name	   = tname};
			weight_alloc(a, WCLASS_MATMUL, &d_su, &L->shexp_up_w.buf);

			snprintf(tname, sizeof(tname), "blk.%d.shexp_down.weight", li);
			tensor_desc d_sd = {.host_data = L->shexp_down_w.host_ptr,
								.type	   = GGML_TYPE_F32,
								.n_dims	   = 2,
								.dims	   = {sh_inter, cfg->dim},
								.name	   = tname};
			weight_alloc(a, WCLASS_MATMUL, &d_sd, &L->shexp_down_w.buf);

			L->shexp_up_w.buf.offset   = 0;
			L->shexp_down_w.buf.offset = 0;
		}
	}

	if (m->arch_info->is_mla && m->mla.q_lora > 0) {
		int q_lora	  = m->mla.q_lora;
		int kv_lora	  = m->mla.kv_lora;
		int qk_rope	  = m->mla.qk_rope;
		int kv_a_rows = kv_lora + qk_rope;
		int q_b_rows  = m->n_heads * m->mla.qk_head;
		int v_head	  = m->mla.v_head;
		int wo_in	  = m->n_heads * v_head;
		int dim		  = m->dim;

		snprintf(tname, sizeof(tname), "blk.%d.q_a.weight", li);
		tensor_desc dqa = {.host_data = L->q_a_w.host_ptr,
						   .type	  = GGML_TYPE_F32,
						   .n_dims	  = 2,
						   .dims	  = {dim, q_lora},
						   .name	  = tname};
		weight_alloc(a, WCLASS_MATMUL, &dqa, &L->q_a_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.kv_a.weight", li);
		tensor_desc dkva = {.host_data = L->kv_a_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {dim, kv_a_rows},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &dkva, &L->kv_a_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.q_a_norm.weight", li);
		tensor_desc dqan = {.host_data = L->q_a_norm_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {q_lora},
							.name	   = tname};
		weight_alloc(a, WCLASS_NORM, &dqan, &L->q_a_norm_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.q_b.weight", li);
		tensor_desc dqb = {.host_data = L->q_b_w.host_ptr,
						   .type	  = GGML_TYPE_F32,
						   .n_dims	  = 2,
						   .dims	  = {q_lora, q_b_rows},
						   .name	  = tname};
		weight_alloc(a, WCLASS_MATMUL, &dqb, &L->q_b_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.kv_a_norm.weight", li);
		tensor_desc dkvan = {.host_data = L->kv_a_norm_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {kv_lora},
							 .name		= tname};
		weight_alloc(a, WCLASS_NORM, &dkvan, &L->kv_a_norm_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.k_b.weight", li);
		tensor_desc dkb = {.host_data = L->k_b_w.host_ptr,
						   .type	  = GGML_TYPE_F32,
						   .n_dims	  = 2,
						   .dims	  = {kv_lora, wo_in},
						   .name	  = tname};
		weight_alloc(a, WCLASS_MATMUL, &dkb, &L->k_b_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.v_b.weight", li);
		tensor_desc dvb = {.host_data = L->v_b_w.host_ptr,
						   .type	  = GGML_TYPE_F32,
						   .n_dims	  = 2,
						   .dims	  = {kv_lora, wo_in},
						   .name	  = tname};
		weight_alloc(a, WCLASS_MATMUL, &dvb, &L->v_b_w.buf);
	}

	if (ai->is_kda) {
		const int	   hc	   = m->kda.hc_count;
		const uint64_t hc_dim  = (uint64_t)hc * m->dim;
		const uint64_t hc_mix  = (uint64_t)(2 + hc) * hc;
		const int	   S	   = m->kda.head_dim;
		const int	   d_inner = m->hybrid.value_dim;
		const int	   K	   = m->hybrid.conv_kernel;
		const int	   H	   = m->n_heads;

		snprintf(tname, sizeof(tname), "blk.%d.hc_attn_fn.weight", li);
		tensor_desc d_haf = {.host_data = L->hc_attn_fn_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 2,
							 .dims		= {hc_dim, hc_mix},
							 .name		= tname};
		weight_alloc(a, WCLASS_MATMUL, &d_haf, &L->hc_attn_fn_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_fn.weight", li);
		tensor_desc d_hff = {.host_data = L->hc_ffn_fn_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 2,
							 .dims		= {hc_dim, hc_mix},
							 .name		= tname};
		weight_alloc(a, WCLASS_MATMUL, &d_hff, &L->hc_ffn_fn_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.hc_attn_base.weight", li);
		tensor_desc d_hab = {.host_data = L->hc_attn_base_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {hc_mix},
							 .name		= tname};
		weight_alloc(a, WCLASS_MISC, &d_hab, &L->hc_attn_base_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_base.weight", li);
		tensor_desc d_hfb = {.host_data = L->hc_ffn_base_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {hc_mix},
							 .name		= tname};
		weight_alloc(a, WCLASS_MISC, &d_hfb, &L->hc_ffn_base_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.hc_attn_scale.weight", li);
		tensor_desc d_has = {.host_data = L->hc_attn_scale_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {3},
							 .name		= tname};
		weight_alloc(a, WCLASS_MISC, &d_has, &L->hc_attn_scale_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.hc_ffn_scale.weight", li);
		tensor_desc d_hfs = {.host_data = L->hc_ffn_scale_w.host_ptr,
							 .type		= GGML_TYPE_F32,
							 .n_dims	= 1,
							 .dims		= {3},
							 .name		= tname};
		weight_alloc(a, WCLASS_MISC, &d_hfs, &L->hc_ffn_scale_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_f_a.weight", li);
		tensor_desc d_fa = {.host_data = L->kda_f_a_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)m->dim, (uint64_t)S},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &d_fa, &L->kda_f_a_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_f_b.weight", li);
		tensor_desc d_fb = {.host_data = L->kda_f_b_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)S, (uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &d_fb, &L->kda_f_b_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_g_a.weight", li);
		tensor_desc d_ga = {.host_data = L->kda_g_a_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)m->dim, (uint64_t)S},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &d_ga, &L->kda_g_a_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_g_b.weight", li);
		tensor_desc d_gb = {.host_data = L->kda_g_b_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)S, (uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &d_gb, &L->kda_g_b_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_beta.weight", li);
		tensor_desc d_sb = {.host_data = L->ssm_beta_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)m->dim, (uint64_t)H},
							.name	   = tname};
		weight_alloc(a, WCLASS_MATMUL, &d_sb, &L->ssm_beta_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_a", li);
		tensor_desc d_sa = {.host_data = L->ssm_a.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {(uint64_t)H},
							.name	   = tname};
		weight_alloc(a, WCLASS_MISC, &d_sa, &L->ssm_a.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_dt.bias", li);
		tensor_desc d_dt = {.host_data = L->ssm_dt_b.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {(uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MISC, &d_dt, &L->ssm_dt_b.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_norm.weight", li);
		tensor_desc d_sn = {.host_data = L->ssm_norm_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 1,
							.dims	   = {(uint64_t)S},
							.name	   = tname};
		weight_alloc(a, WCLASS_NORM, &d_sn, &L->ssm_norm_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d_q.weight", li);
		tensor_desc d_cq = {.host_data = L->kda_conv_q_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)K, (uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MISC, &d_cq, &L->kda_conv_q_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d_k.weight", li);
		tensor_desc d_ck = {.host_data = L->kda_conv_k_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)K, (uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MISC, &d_ck, &L->kda_conv_k_w.buf);

		snprintf(tname, sizeof(tname), "blk.%d.ssm_conv1d_v.weight", li);
		tensor_desc d_cv = {.host_data = L->kda_conv_v_w.host_ptr,
							.type	   = GGML_TYPE_F32,
							.n_dims	   = 2,
							.dims	   = {(uint64_t)K, (uint64_t)d_inner},
							.name	   = tname};
		weight_alloc(a, WCLASS_MISC, &d_cv, &L->kda_conv_v_w.buf);
	}
}

static synth_model *synth_model_build(backend *a, model_arch arch, const synth_cfg *cfg,
									  int n_ctx) {
	synth_model *sm = xcalloc(1, sizeof(synth_model));
	model		*m	= &sm->m;
	sm->n_layers	= cfg->n_layers;
	sm->n_ctx		= n_ctx;

	m->backend		  = a;
	m->arch			  = arch;
	m->arch_info	  = arch_lookup(arch);
	m->n_layers		  = cfg->n_layers;
	m->dim			  = cfg->dim;
	m->n_heads		  = cfg->n_heads;
	m->n_kv_heads	  = cfg->n_kv_heads;
	m->head_dim		  = cfg->head_dim;
	m->intermediate	  = cfg->intermediate;
	m->vocab_size	  = cfg->vocab;
	m->n_ctx		  = n_ctx;
	m->rope_dim		  = cfg->n_heads * cfg->head_dim / 2;
	m->rope_theta	  = 10000.0f;
	m->norm_eps		  = 1e-5f;
	m->tie_embeddings = 0;
	m->owns_backend	  = 0;

	m->moe.n_experts		 = cfg->n_experts;
	m->moe.n_experts_used	 = cfg->n_experts_used;
	m->moe.n_shared_experts	 = cfg->n_shared_experts;
	m->moe.moe_intermediate	 = cfg->moe_intermediate;
	m->moe.n_group			 = cfg->n_group;
	m->moe.topk_group		 = cfg->topk_group;
	m->moe.routed_scale		 = cfg->routed_scale;
	m->moe.norm_topk_prob	 = cfg->norm_topk_prob;
	m->moe.first_dense_layer = cfg->first_dense_layer;
	m->moe.router_dim_scale	 = 1.0f / sqrtf((float)cfg->dim);

	m->mla.q_lora  = cfg->q_lora;
	m->mla.kv_lora = cfg->kv_lora;
	m->mla.qk_head = cfg->qk_head;
	m->mla.qk_rope = cfg->qk_rope;
	m->mla.qk_nope = cfg->qk_nope;
	m->mla.v_head  = cfg->v_head;
	if (m->arch_info->is_mla) {
		m->head_dim = m->mla.qk_head;
		m->rope_dim = m->mla.qk_rope;
	}

	if (m->arch_info->is_kda) {
		const int S						  = cfg->head_dim;
		const int d_inner				  = m->n_heads * S;
		m->kda.head_dim					  = S;
		m->kda.hc_count					  = 4;
		m->kda.hc_sinkhorn_iters		  = 3;
		m->kda.hc_eps					  = 1e-3f;
		m->kda.gate_lower_bound			  = 0.01f;
		m->hybrid.conv_kernel			  = 4;
		m->hybrid.conv_dim				  = 3 * d_inner;
		m->hybrid.conv_channels			  = 3 * d_inner;
		m->hybrid.state_size			  = S;
		m->hybrid.value_head_dim		  = S;
		m->hybrid.value_dim				  = d_inner;
		m->hybrid.key_dim				  = d_inner;
		m->hybrid.inner_size			  = d_inner;
		m->hybrid.n_key_heads			  = m->n_heads;
		m->hybrid.n_value_heads			  = m->n_heads;
		m->hybrid.full_attention_interval = 4;
		m->hybrid.recurrent_layers		  = xmalloc((size_t)cfg->n_layers);
		for (int li = 0; li < cfg->n_layers; li++)
			m->hybrid.recurrent_layers[li] = ((li + 1) % 4) != 0;
	}

	if (m->arch_info->has_variable_layer_dims) {
		int hd_swa						   = cfg->head_dim;
		int hd_global					   = cfg->head_dim * 2;
		m->layer_dims.head_dim_swa		   = hd_swa;
		m->layer_dims.head_dim_global	   = hd_global;
		m->layer_dims.rope_dim_swa		   = cfg->n_heads * hd_swa / 2;
		m->layer_dims.rope_dim_global	   = cfg->n_heads * hd_global / 2;
		m->layer_dims.rope_theta_swa	   = 10000.0f;
		m->layer_dims.rope_theta_global	   = 1000000.0f;
		m->head_dim						   = hd_global;
		m->rope_dim						   = cfg->n_heads * hd_global / 2;
		m->sliding_window				   = m->arch_info->sliding_window_period > 0 ? hd_swa : 0;
		m->layer_dims.is_global_layer	   = xcalloc((size_t)cfg->n_layers, sizeof(uint8_t));
		m->layer_dims.ffn_lengths		   = xcalloc((size_t)cfg->n_layers, sizeof(int32_t));
		m->layer_dims.n_kv_heads_per_layer = xcalloc((size_t)cfg->n_layers, sizeof(int32_t));
		for (int li = 0; li < cfg->n_layers; li++) {
			int period							   = m->arch_info->sliding_window_period;
			m->layer_dims.is_global_layer[li]	   = period > 0 && (li % period) == (period - 1);
			m->layer_dims.ffn_lengths[li]		   = cfg->intermediate;
			m->layer_dims.n_kv_heads_per_layer[li] = cfg->n_kv_heads;
		}

		m->layer_dims.n_layer_kv_from_start =
			cfg->n_layer_kv_from_start > 0 ? cfg->n_layer_kv_from_start : cfg->n_layers;
		m->layer_dims.kv_layer_swa	  = -1;
		m->layer_dims.kv_layer_global = -1;
		for (int li = 0; li < m->layer_dims.n_layer_kv_from_start && li < cfg->n_layers; li++) {
			if (m->layer_dims.is_global_layer[li])
				m->layer_dims.kv_layer_global = li;
			else
				m->layer_dims.kv_layer_swa = li;
		}
	}

	sm->tok_embd_raw  = alloc_q4_k_weights(cfg->vocab, cfg->dim);
	tensor_desc d_tok = {
		.host_data = sm->tok_embd_raw,
		.type	   = GGML_TYPE_Q4_K,
		.n_dims	   = 2,
		.dims	   = {cfg->dim, cfg->vocab},
		.name	   = "token_embd.weight",
	};
	weight_alloc(a, WCLASS_EMBEDDING, &d_tok, &m->tok_embd.buf);
	m->tok_embd.type = GGML_TYPE_Q4_K;

	sm->output_norm_raw = alloc_f32_weights(cfg->dim, 1.0f);
	tensor_desc d_onorm = {
		.host_data = sm->output_norm_raw,
		.type	   = GGML_TYPE_F32,
		.n_dims	   = 1,
		.dims	   = {cfg->dim},
		.name	   = "output_norm.weight",
	};
	weight_alloc(a, WCLASS_NORM, &d_onorm, &m->output_norm_w.buf);

	sm->output_w_raw  = alloc_q4_k_weights(cfg->vocab, cfg->dim);
	tensor_desc d_out = {
		.host_data = sm->output_w_raw,
		.type	   = GGML_TYPE_Q4_K,
		.n_dims	   = 2,
		.dims	   = {cfg->dim, cfg->vocab},
		.name	   = "output.weight",
	};
	weight_alloc(a, WCLASS_MATMUL, &d_out, &m->output_w.buf);
	m->output_w.type = GGML_TYPE_Q4_K;

	m->layers = xcalloc((size_t)cfg->n_layers, sizeof(layer_weights));

	g_synth_build_cfg	= cfg;
	uint64_t layer_seed = 0xFEEDULL;
	for (int li = 0; li < cfg->n_layers; li++) {
		layer_weights *L = &m->layers[li];
		synth_alloc_layer(L, li, cfg, m);
		synth_fill_layer_rng(L, li, &layer_seed);
		synth_upload_layer(m, li);
	}
	g_synth_build_cfg = NULL;

	model_build_weight_refs(&sm->m);
	m->recipe			  = recipe_build(m);
	m->moe_stream_enabled = 0;
	return sm;
}

static void synth_free_layer(layer_weights *L, int li) {
	(void)li;
	backend *a = L->attn_norm_w.buf.owner;
	if (a) {
		synth_weight_free(&L->attn_norm_w.buf);
		synth_weight_free(&L->wq.buf);
		synth_weight_free(&L->wk.buf);
		synth_weight_free(&L->wv.buf);
		synth_weight_free(&L->wo.buf);
		synth_weight_free(&L->ffn_norm_w.buf);
		synth_weight_free(&L->gate_w.buf);
		synth_weight_free(&L->up_w.buf);
		synth_weight_free(&L->down_w.buf);
		synth_weight_free(&L->attn_q_norm_w.buf);
		synth_weight_free(&L->attn_k_norm_w.buf);
		synth_weight_free(&L->post_attn_norm_w.buf);
		synth_weight_free(&L->post_ffn_norm_w.buf);
		synth_weight_free(&L->router_w.buf);
		synth_weight_free(&L->router_scale_w.buf);
		synth_weight_free(&L->ffn_pre_norm_2_w.buf);
		synth_weight_free(&L->ffn_post_norm_1_w.buf);
		synth_weight_free(&L->ffn_post_norm_2_w.buf);
		synth_weight_free(&L->shexp_gate_w.buf);
		synth_weight_free(&L->shexp_up_w.buf);
		synth_weight_free(&L->shexp_down_w.buf);
		if (L->q_a_w.host_ptr) {
			synth_weight_free(&L->q_a_w.buf);
			synth_weight_free(&L->kv_a_w.buf);
			synth_weight_free(&L->q_a_norm_w.buf);
			synth_weight_free(&L->q_b_w.buf);
			synth_weight_free(&L->kv_a_norm_w.buf);
			synth_weight_free(&L->k_b_w.buf);
			synth_weight_free(&L->v_b_w.buf);
		}
		if (L->hc_attn_fn_w.host_ptr) {
			synth_weight_free(&L->hc_attn_fn_w.buf);
			synth_weight_free(&L->hc_ffn_fn_w.buf);
			synth_weight_free(&L->hc_attn_base_w.buf);
			synth_weight_free(&L->hc_ffn_base_w.buf);
			synth_weight_free(&L->hc_attn_scale_w.buf);
			synth_weight_free(&L->hc_ffn_scale_w.buf);
			synth_weight_free(&L->kda_f_a_w.buf);
			synth_weight_free(&L->kda_f_b_w.buf);
			synth_weight_free(&L->kda_g_a_w.buf);
			synth_weight_free(&L->kda_g_b_w.buf);
			synth_weight_free(&L->ssm_beta_w.buf);
			synth_weight_free(&L->ssm_a.buf);
			synth_weight_free(&L->ssm_dt_b.buf);
			synth_weight_free(&L->ssm_norm_w.buf);
			synth_weight_free(&L->kda_conv_q_w.buf);
			synth_weight_free(&L->kda_conv_k_w.buf);
			synth_weight_free(&L->kda_conv_v_w.buf);
		}
	}

	xfree((void *)L->attn_norm_w.host_ptr);
	xfree((void *)L->wq.host_ptr);
	xfree((void *)L->wk.host_ptr);
	xfree((void *)L->wv.host_ptr);
	xfree((void *)L->wo.host_ptr);
	xfree((void *)L->ffn_norm_w.host_ptr);
	xfree((void *)L->gate_w.host_ptr);
	xfree((void *)L->up_w.host_ptr);
	xfree((void *)L->down_w.host_ptr);
	xfree((void *)L->attn_q_norm_w.host_ptr);
	xfree((void *)L->attn_k_norm_w.host_ptr);
	xfree((void *)L->post_attn_norm_w.host_ptr);
	xfree((void *)L->post_ffn_norm_w.host_ptr);
	xfree((void *)L->router_w.host_ptr);
	xfree((void *)L->router_scale_w.host_ptr);
	xfree((void *)L->ffn_pre_norm_2_w.host_ptr);
	xfree((void *)L->ffn_post_norm_1_w.host_ptr);
	xfree((void *)L->ffn_post_norm_2_w.host_ptr);
	xfree((void *)L->shexp_gate_w.host_ptr);
	xfree((void *)L->shexp_up_w.host_ptr);
	xfree((void *)L->shexp_down_w.host_ptr);

	if (L->experts) {
		xfree((void *)L->experts[0].gate_w);
		xfree((void *)L->experts[0].up_w);
		xfree((void *)L->experts[0].down_w);
		xfree(L->experts);
	}

	if (L->q_a_w.host_ptr) {
		xfree((void *)L->q_a_w.host_ptr);
		xfree((void *)L->kv_a_w.host_ptr);
		xfree((void *)L->q_a_norm_w.host_ptr);
		xfree((void *)L->q_b_w.host_ptr);
		xfree((void *)L->kv_a_norm_w.host_ptr);
		xfree((void *)L->k_b_w.host_ptr);
		xfree((void *)L->v_b_w.host_ptr);
	}

	if (L->hc_attn_fn_w.host_ptr) {
		xfree((void *)L->hc_attn_fn_w.host_ptr);
		xfree((void *)L->hc_ffn_fn_w.host_ptr);
		xfree((void *)L->hc_attn_base_w.host_ptr);
		xfree((void *)L->hc_ffn_base_w.host_ptr);
		xfree((void *)L->hc_attn_scale_w.host_ptr);
		xfree((void *)L->hc_ffn_scale_w.host_ptr);
		xfree((void *)L->kda_f_a_w.host_ptr);
		xfree((void *)L->kda_f_b_w.host_ptr);
		xfree((void *)L->kda_g_a_w.host_ptr);
		xfree((void *)L->kda_g_b_w.host_ptr);
		xfree((void *)L->ssm_beta_w.host_ptr);
		xfree((void *)L->ssm_a.host_ptr);
		xfree((void *)L->ssm_dt_b.host_ptr);
		xfree((void *)L->ssm_norm_w.host_ptr);
		xfree((void *)L->kda_conv_q_w.host_ptr);
		xfree((void *)L->kda_conv_k_w.host_ptr);
		xfree((void *)L->kda_conv_v_w.host_ptr);
	}
}

static void synth_model_free(synth_model *sm) {
	if (!sm)
		return;
	synth_weight_free(&sm->m.tok_embd.buf);
	synth_weight_free(&sm->m.output_norm_w.buf);
	synth_weight_free(&sm->m.output_w.buf);
	for (int li = 0; li < sm->n_layers; li++)
		synth_free_layer(&sm->m.layers[li], li);
	xfree(sm->tok_embd_raw);
	xfree(sm->output_norm_raw);
	xfree(sm->output_w_raw);
	xfree(sm->m.layers);
	xfree(sm->m.layer_backends);
	sm->m.layer_backends = NULL;
	xfree(sm->m.wrefs_by_layer);
	sm->m.wrefs_by_layer = NULL;
	xfree(sm->m.layer_dims.is_global_layer);
	xfree(sm->m.layer_dims.ffn_lengths);
	xfree(sm->m.layer_dims.n_kv_heads_per_layer);
	xfree(sm->m.hybrid.recurrent_layers);
	if (sm->m.recipe)
		recipe_free(sm->m.recipe);
	if (sm->m.moe_cache)
		moe_stream_cache_free(sm->m.moe_cache);
	xfree(sm);
}

static void test_arch_pipeline(backend *ref, backend *tgt, const synth_cfg *cfg, int n_prefill,
							   int flash_attn) {
	int n_ctx = n_prefill + 16;

	synth_model *sm_ref = synth_model_build(ref, ARCH_LLAMA, cfg, n_ctx);
	synth_model *sm_tgt = synth_model_build(tgt, ARCH_LLAMA, cfg, n_ctx);

	int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
	seed_test_rng(0xBEEFULL);
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	float *logits_ref = xmalloc((size_t)cfg->vocab * sizeof(float));
	float *logits_tgt = xmalloc((size_t)cfg->vocab * sizeof(float));

	{
		kvcache kv;
		kvcache_init(&kv, &sm_ref->m, n_ctx, KV_QUANT_F16);
		compute_scratch s;
		compute_scratch_init(&s);
		(void)compute_scratch_ensure(&s, &sm_ref->m, n_ctx);
		for (int i = 0; i < n_prefill; i++) {
			float *out = (i == n_prefill - 1) ? logits_ref : NULL;
			compute_forward(&sm_ref->m, &kv, &s, prompt[i], i, flash_attn, out);
			kv.n_pos++;
		}
		if (ref->synchronize)
			ref->synchronize(ref);
		compute_scratch_free(&s);
		kvcache_free(&kv);
	}
	{
		kvcache kv;
		kvcache_init(&kv, &sm_tgt->m, n_ctx, KV_QUANT_F16);
		compute_scratch s;
		compute_scratch_init(&s);
		(void)compute_scratch_ensure(&s, &sm_tgt->m, n_ctx);
		for (int i = 0; i < n_prefill; i++) {
			float *out = (i == n_prefill - 1) ? logits_tgt : NULL;
			compute_forward(&sm_tgt->m, &kv, &s, prompt[i], i, flash_attn, out);
			kv.n_pos++;
		}
		if (tgt->synchronize)
			tgt->synchronize(tgt);
		compute_scratch_free(&s);
		kvcache_free(&kv);
	}

	int32_t am_ref = sampler_argmax(logits_ref, cfg->vocab);
	int32_t am_tgt = sampler_argmax(logits_tgt, cfg->vocab);

	char label[160];
	char detail[320];
	snprintf(label, sizeof(label), "arch.pipeline %d-layer prefill(%d) flash=%d", cfg->n_layers,
			 n_prefill, flash_attn);
	verdict v =
		classify_output("loose", logits_ref, logits_tgt, cfg->vocab, OK, detail, sizeof(detail));
	int dl = (int)strlen(detail);
	snprintf(detail + dl, sizeof(detail) - dl, " | argmax ref=%d tgt=%d %s", am_ref, am_tgt,
			 am_ref == am_tgt ? "(agree)" : "(DIVERGE)");
	if (v != V_PASS && v != V_SKIP)
		compute_debug(logits_ref, logits_tgt, cfg->vocab);
	record_result(OPFAM_ARCH_PIPELINE, label, v, detail);

	xfree(logits_ref);
	xfree(logits_tgt);
	xfree(prompt);
	synth_model_free(sm_ref);
	synth_model_free(sm_tgt);
}

static void test_arch_single_layer(backend *ref, backend *tgt, const synth_cfg *cfg,
								   int flash_attn) {
	synth_cfg one = *cfg;
	one.n_layers  = 1;
	int n_ctx	  = 16;

	synth_model *sm_ref = synth_model_build(ref, ARCH_LLAMA, &one, n_ctx);
	synth_model *sm_tgt = synth_model_build(tgt, ARCH_LLAMA, &one, n_ctx);

	int32_t tok		   = 7;
	float  *logits_ref = xmalloc((size_t)one.vocab * sizeof(float));
	float  *logits_tgt = xmalloc((size_t)one.vocab * sizeof(float));

	{
		kvcache kv;
		kvcache_init(&kv, &sm_ref->m, n_ctx, KV_QUANT_F16);
		compute_scratch s;
		compute_scratch_init(&s);
		(void)compute_scratch_ensure(&s, &sm_ref->m, n_ctx);
		compute_forward(&sm_ref->m, &kv, &s, tok, 0, flash_attn, logits_ref);
		if (ref->synchronize)
			ref->synchronize(ref);
		compute_scratch_free(&s);
		kvcache_free(&kv);
	}
	{
		kvcache kv;
		kvcache_init(&kv, &sm_tgt->m, n_ctx, KV_QUANT_F16);
		compute_scratch s;
		compute_scratch_init(&s);
		(void)compute_scratch_ensure(&s, &sm_tgt->m, n_ctx);
		compute_forward(&sm_tgt->m, &kv, &s, tok, 0, flash_attn, logits_tgt);
		if (tgt->synchronize)
			tgt->synchronize(tgt);
		compute_scratch_free(&s);
		kvcache_free(&kv);
	}

	char label[160];
	char detail[320];
	snprintf(label, sizeof(label), "arch.single_layer flash=%d", flash_attn);
	verdict v =
		classify_output("loose", logits_ref, logits_tgt, one.vocab, OK, detail, sizeof(detail));
	if (v != V_PASS && v != V_SKIP)
		compute_debug(logits_ref, logits_tgt, one.vocab);
	record_result(OPFAM_ARCH_LAYER, label, v, detail);

	xfree(logits_ref);
	xfree(logits_tgt);
	synth_model_free(sm_ref);
	synth_model_free(sm_tgt);
}

static void test_arch_decode_chain(backend *ref, backend *tgt, const synth_cfg *cfg, int n_prefill,
								   int n_decode, int flash_attn) {
	int n_ctx = n_prefill + n_decode + 16;

	synth_model *sm_ref = synth_model_build(ref, ARCH_LLAMA, cfg, n_ctx);
	synth_model *sm_tgt = synth_model_build(tgt, ARCH_LLAMA, cfg, n_ctx);

	int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
	seed_test_rng(0xDEC01ULL);
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	float *logits_ref = xmalloc((size_t)cfg->vocab * sizeof(float));
	float *logits_tgt = xmalloc((size_t)cfg->vocab * sizeof(float));

	kvcache kv_ref;
	kvcache_init(&kv_ref, &sm_ref->m, n_ctx, KV_QUANT_F16);
	compute_scratch s_ref;
	compute_scratch_init(&s_ref);
	(void)compute_scratch_ensure(&s_ref, &sm_ref->m, n_ctx);
	for (int i = 0; i < n_prefill; i++) {
		float *out = (i == n_prefill - 1) ? logits_ref : NULL;
		compute_forward(&sm_ref->m, &kv_ref, &s_ref, prompt[i], i, flash_attn, out);
		kv_ref.n_pos++;
	}
	if (ref->synchronize)
		ref->synchronize(ref);

	kvcache kv_tgt;
	kvcache_init(&kv_tgt, &sm_tgt->m, n_ctx, KV_QUANT_F16);
	compute_scratch s_tgt;
	compute_scratch_init(&s_tgt);
	(void)compute_scratch_ensure(&s_tgt, &sm_tgt->m, n_ctx);
	for (int i = 0; i < n_prefill; i++) {
		float *out = (i == n_prefill - 1) ? logits_tgt : NULL;
		compute_forward(&sm_tgt->m, &kv_tgt, &s_tgt, prompt[i], i, flash_attn, out);
		kv_tgt.n_pos++;
	}
	if (tgt->synchronize)
		tgt->synchronize(tgt);

	int	  n_agree		  = 0;
	float max_abs_overall = 0;
	for (int step = 0; step < n_decode; step++) {
		int		pos = n_prefill + step;
		int32_t tok = (int32_t)(next_u32() % (uint32_t)cfg->vocab);
		compute_forward(&sm_ref->m, &kv_ref, &s_ref, tok, pos, flash_attn, logits_ref);
		if (ref->synchronize)
			ref->synchronize(ref);
		compute_forward(&sm_tgt->m, &kv_tgt, &s_tgt, tok, pos, flash_attn, logits_tgt);
		if (tgt->synchronize)
			tgt->synchronize(tgt);
		int32_t am_ref = sampler_argmax(logits_ref, cfg->vocab);
		int32_t am_tgt = sampler_argmax(logits_tgt, cfg->vocab);
		if (am_ref == am_tgt)
			n_agree++;

		float step_max = max_abs_diff_at(logits_ref, logits_tgt, cfg->vocab, NULL);
		if (step_max > max_abs_overall)
			max_abs_overall = step_max;
	}

	char label[160];
	char detail[320];
	snprintf(label, sizeof(label), "arch.decode_chain %d-layer prefill=%d decode=%d flash=%d",
			 cfg->n_layers, n_prefill, n_decode, flash_attn);
	verdict v =
		classify_output("loose", logits_ref, logits_tgt, cfg->vocab, OK, detail, sizeof(detail));
	if (v != V_PASS && v != V_SKIP)
		compute_debug(logits_ref, logits_tgt, cfg->vocab);
	int dl = (int)strlen(detail);
	snprintf(detail + dl, sizeof(detail) - dl, " | argmax agree %d/%d  max_abs_overall=%.4e",
			 n_agree, n_decode, max_abs_overall);
	record_result(OPFAM_ARCH_DECODE, label, v, detail);

	compute_scratch_free(&s_ref);
	compute_scratch_free(&s_tgt);
	kvcache_free(&kv_ref);
	kvcache_free(&kv_tgt);
	xfree(logits_ref);
	xfree(logits_tgt);
	xfree(prompt);
	synth_model_free(sm_ref);
	synth_model_free(sm_tgt);
}

static void test_arch_batch_vs_single(backend *ref, model_arch arch, const synth_cfg *cfg,
									  int n_prefill, int flash_attn) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	int			n_ctx	  = n_prefill + 16;

	synth_model *sm_batch  = synth_model_build(ref, arch, cfg, n_ctx);
	synth_model *sm_single = synth_model_build(ref, arch, cfg, n_ctx);

	int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
	seed_test_rng(0xBA7C9B9ULL + (uint64_t)arch);
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	float *logits_batch	 = xmalloc((size_t)cfg->vocab * sizeof(float));
	float *logits_single = xmalloc((size_t)cfg->vocab * sizeof(float));

	kvcache kv_batch, kv_single;
	kvcache_init(&kv_batch, &sm_batch->m, n_ctx, KV_QUANT_F16);
	kvcache_init(&kv_single, &sm_single->m, n_ctx, KV_QUANT_F16);
	compute_scratch s_batch, s_single;
	compute_scratch_init(&s_batch);
	compute_scratch_init(&s_single);
	(void)compute_scratch_ensure(&s_batch, &sm_batch->m, n_ctx);
	(void)compute_scratch_ensure(&s_single, &sm_single->m, n_ctx);

	status_code st_batch = compute_forward_batch(&sm_batch->m, &kv_batch, &s_batch, prompt,
												 n_prefill, 0, flash_attn, logits_batch);
	kv_batch.n_pos += n_prefill;

	status_code st_single = OK;
	for (int i = 0; i < n_prefill; i++) {
		st_single = compute_forward(&sm_single->m, &kv_single, &s_single, prompt[i], 0 + i,
									flash_attn, (i == n_prefill - 1) ? logits_single : NULL);
		kv_single.n_pos++;
		if (st_single != OK)
			break;
	}

	char label[160];
	char detail[320];
	if (st_batch != OK || st_single != OK) {
		snprintf(label, sizeof(label), "batch_vs_single[%s] status", arch_name);
		snprintf(detail, sizeof(detail), "batch_st=%d single_st=%d", st_batch, st_single);
		fprintf(stderr, "  [FAIL] batch_vs_single[%s]: %s\n", arch_name, detail);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else {
		int nf_batch  = count_nonfinite(logits_batch, cfg->vocab);
		int nf_single = count_nonfinite(logits_single, cfg->vocab);
		if (nf_batch > 0 || nf_single > 0) {
			snprintf(label, sizeof(label), "batch_vs_single[%s] nonfinite", arch_name);
			snprintf(detail, sizeof(detail), "batch_nf=%d single_nf=%d", nf_batch, nf_single);
			record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
		} else {
			float max_diff = 0;
			int	  max_idx  = 0;
			for (int i = 0; i < cfg->vocab; i++) {
				float d = fabsf(logits_batch[i] - logits_single[i]);
				if (d > max_diff) {
					max_diff = d;
					max_idx	 = i;
				}
			}
			snprintf(label, sizeof(label), "batch_vs_single[%s] logits", arch_name);
			if (max_diff > 0.1f) {
				snprintf(detail, sizeof(detail), "max_diff=%.4f at idx=%d (batch=%.4f single=%.4f)",
						 max_diff, max_idx, logits_batch[max_idx], logits_single[max_idx]);
				record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
			} else {
				snprintf(detail, sizeof(detail), "max_diff=%.6f", max_diff);
				record_result(OPFAM_ARCH_GENERATE, label, V_PASS, detail);
			}
		}
	}

	compute_scratch_free(&s_batch);
	compute_scratch_free(&s_single);
	kvcache_free(&kv_batch);
	kvcache_free(&kv_single);
	xfree(logits_batch);
	xfree(logits_single);
	xfree(prompt);
	synth_model_free(sm_batch);
	synth_model_free(sm_single);
}

static status_code prefill_in_chunks(synth_model *sm, const int32_t *prompt, int n_prefill,
									 int chunk, int n_ctx, float *logits) {
	kvcache			kv;
	status_code		st = kvcache_init(&kv, &sm->m, n_ctx, KV_QUANT_F16);
	compute_scratch s;
	compute_scratch_init(&s);
	if (st == OK)
		st = compute_scratch_ensure(&s, &sm->m, n_ctx);
	for (int pos = 0; pos < n_prefill && st == OK; pos += chunk) {
		int n = n_prefill - pos < chunk ? n_prefill - pos : chunk;
		st	  = compute_forward_batch(&sm->m, &kv, &s, prompt + pos, n, pos, 1, logits);
		kv.n_pos += n;
	}
	compute_scratch_free(&s);
	kvcache_free(&kv);
	return st;
}

static void test_arch_chunked_prefill(backend *ref, model_arch arch, const synth_cfg *cfg,
									  int n_prefill, int chunk) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	const int	n_ctx	  = n_prefill + 16;
	char		label[160];
	char		detail[320];
	snprintf(label, sizeof(label), "chunked_prefill[%s %d/%d]", arch_name, n_prefill, chunk);

	synth_model *sm_whole	= synth_model_build(ref, arch, cfg, n_ctx);
	synth_model *sm_chunked = synth_model_build(ref, arch, cfg, n_ctx);
	int32_t		*prompt		= xmalloc((size_t)n_prefill * sizeof(int32_t));
	seed_test_rng(0xC4A9CULL + (uint64_t)arch);
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);
	float *logits_whole	  = xcalloc((size_t)cfg->vocab, sizeof(float));
	float *logits_chunked = xcalloc((size_t)cfg->vocab, sizeof(float));

	status_code st = prefill_in_chunks(sm_whole, prompt, n_prefill, n_prefill, n_ctx, logits_whole);
	if (st == OK)
		st = prefill_in_chunks(sm_chunked, prompt, n_prefill, chunk, n_ctx, logits_chunked);

	if (st != OK) {
		snprintf(detail, sizeof(detail), "status=%s", status_str(st));
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else {
		float max_diff = 0;
		for (int i = 0; i < cfg->vocab; i++) {
			float d = fabsf(logits_whole[i] - logits_chunked[i]);
			if (!(d <= max_diff))
				max_diff = d;
		}
		snprintf(detail, sizeof(detail), "max_diff=%.6f", max_diff);
		record_result(OPFAM_ARCH_GENERATE, label, max_diff > 0.1f ? V_FAIL : V_PASS, detail);
	}

	xfree(logits_whole);
	xfree(logits_chunked);
	xfree(prompt);
	synth_model_free(sm_whole);
	synth_model_free(sm_chunked);
}

static void test_arch_batchable(backend *ref, model_arch arch, const synth_cfg *cfg) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	char		label[160];
	snprintf(label, sizeof(label), "batchable[%s]", arch_name);
	synth_model *sm = synth_model_build(ref, arch, cfg, 32);
	int			 ok = recipe_is_decode_batchable(&sm->m);
	record_result(OPFAM_ARCH_GENERATE, label, ok ? V_PASS : V_FAIL,
				  ok ? "prefill and decode batchable" : "not batchable");
	synth_model_free(sm);
}

static float max_row_diff(const float *a, const float *b, int n_rows, int vocab, int *worst_row,
						  float *row_diffs) {
	float max_diff = 0;
	for (int row = 0; row < n_rows; row++) {
		row_diffs[row] = 0;
		for (int i = 0; i < vocab; i++) {
			float d = fabsf(a[(size_t)row * vocab + i] - b[(size_t)row * vocab + i]);
			if (d > row_diffs[row])
				row_diffs[row] = d;
		}
		if (row_diffs[row] > max_diff) {
			max_diff   = row_diffs[row];
			*worst_row = row;
		}
	}
	return max_diff;
}

static void format_row_diffs(char *detail, size_t cap, float max_diff, int worst_row,
							 const float *row_diffs, int n_rows) {
	int len = snprintf(detail, cap, "max_diff=%.6f row=%d rows=[", max_diff, worst_row);
	for (int row = 0; row < n_rows && len < (int)cap; row++)
		len += snprintf(detail + len, cap - (size_t)len, row ? " %.4f" : "%.4f", row_diffs[row]);
	if (len < (int)cap)
		snprintf(detail + len, cap - (size_t)len, "]");
}

static void test_arch_decode_batch_vs_single(backend *ref, model_arch arch, const synth_cfg *cfg,
											 int n_seqs, int flash_attn) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	const int	n_ctx	  = 32;
	const int	vocab	  = cfg->vocab;
	char		label[160];
	char		detail[320];
	snprintf(label, sizeof(label), "decode_batch_vs_single[%s rows=%d]", arch_name, n_seqs);

	synth_model *sm_batch  = synth_model_build(ref, arch, cfg, n_ctx);
	synth_model *sm_single = synth_model_build(ref, arch, cfg, n_ctx);

	kvcache	 *kv_batch		= xcalloc((size_t)n_seqs, sizeof(kvcache));
	kvcache	 *kv_single		= xcalloc((size_t)n_seqs, sizeof(kvcache));
	kvcache **kv_ptrs		= xcalloc((size_t)n_seqs, sizeof(kvcache *));
	int32_t	 *tokens		= xmalloc((size_t)n_seqs * sizeof(int32_t));
	int		 *positions		= xmalloc((size_t)n_seqs * sizeof(int));
	float	 *logits_batch	= xcalloc((size_t)n_seqs * vocab, sizeof(float));
	float	 *logits_single = xcalloc((size_t)n_seqs * vocab, sizeof(float));

	compute_scratch s_batch, s_single;
	compute_scratch_init(&s_batch);
	compute_scratch_init(&s_single);
	(void)compute_scratch_ensure(&s_batch, &sm_batch->m, n_ctx);
	(void)compute_scratch_ensure(&s_single, &sm_single->m, n_ctx);

	seed_test_rng(0xDEC0DEULL + (uint64_t)arch * 131 + (uint64_t)n_seqs);
	status_code st = OK;
	for (int i = 0; i < n_seqs && st == OK; i++) {
		kvcache_init(&kv_batch[i], &sm_batch->m, n_ctx, KV_QUANT_F16);
		kvcache_init(&kv_single[i], &sm_single->m, n_ctx, KV_QUANT_F16);
		kv_ptrs[i]			 = &kv_batch[i];
		const int prompt_len = 2 + i;
		for (int pos = 0; pos < prompt_len && st == OK; pos++) {
			int32_t token = (int32_t)(next_u32() % (uint32_t)vocab);
			st =
				compute_forward(&sm_batch->m, &kv_batch[i], &s_batch, token, pos, flash_attn, NULL);
			kv_batch[i].n_pos++;
			if (st != OK)
				break;
			st = compute_forward(&sm_single->m, &kv_single[i], &s_single, token, pos, flash_attn,
								 NULL);
			kv_single[i].n_pos++;
		}
		positions[i] = prompt_len;
		tokens[i]	 = (int32_t)(next_u32() % (uint32_t)vocab);
	}
	if (st == OK)
		st = compute_forward_decode_batch(&sm_batch->m, kv_ptrs, &s_batch, tokens, positions, NULL,
										  n_seqs, flash_attn, logits_batch);
	for (int i = 0; i < n_seqs && st == OK; i++)
		st = compute_forward(&sm_single->m, &kv_single[i], &s_single, tokens[i], positions[i],
							 flash_attn, logits_single + (size_t)i * vocab);

	int worst_row = 0;
	if (st != OK) {
		snprintf(detail, sizeof(detail), "status=%s", status_str(st));
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else if (count_nonfinite(logits_batch, n_seqs * vocab) > 0 ||
			   count_nonfinite(logits_single, n_seqs * vocab) > 0) {
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, "nonfinite logits");
	} else {
		float row_diffs[16];
		float max_diff =
			max_row_diff(logits_batch, logits_single, n_seqs, vocab, &worst_row, row_diffs);
		format_row_diffs(detail, sizeof(detail), max_diff, worst_row, row_diffs, n_seqs);
		float logit_scale = 0.0f;
		for (int i = 0; i < n_seqs * vocab; i++)
			logit_scale = fmaxf(logit_scale, fabsf(logits_single[i]));
		float tol = fmaxf(0.1f, 1e-2f * logit_scale);
		record_result(OPFAM_ARCH_GENERATE, label, max_diff > tol ? V_FAIL : V_PASS, detail);
	}

	for (int i = 0; i < n_seqs; i++) {
		kvcache_free(&kv_batch[i]);
		kvcache_free(&kv_single[i]);
	}
	compute_scratch_free(&s_batch);
	compute_scratch_free(&s_single);
	xfree(kv_batch);
	xfree(kv_single);
	xfree(kv_ptrs);
	xfree(tokens);
	xfree(positions);
	xfree(logits_batch);
	xfree(logits_single);
	synth_model_free(sm_batch);
	synth_model_free(sm_single);
}

static void test_arch_decode_needs_logits(backend *ref, model_arch arch, const synth_cfg *cfg) {
	static const uint8_t flags[7]  = {1, 0, 1, 1, 0, 0, 1};
	const int			 n_seqs	   = 7;
	const int			 n_ctx	   = 32;
	const int			 vocab	   = cfg->vocab;
	const char			*arch_name = arch_lookup(arch)->gguf_name;
	char				 label[160];
	char				 detail[320];
	snprintf(label, sizeof(label), "decode_needs_logits[%s]", arch_name);

	synth_model *sm = synth_model_build(ref, arch, cfg, n_ctx);

	kvcache	 *kv	  = xcalloc((size_t)n_seqs, sizeof(kvcache));
	kvcache **kv_ptrs = xcalloc((size_t)n_seqs, sizeof(kvcache *));
	int32_t	 *tokens  = xmalloc((size_t)n_seqs * sizeof(int32_t));
	int		 *pos	  = xmalloc((size_t)n_seqs * sizeof(int));
	float	 *full	  = xcalloc((size_t)n_seqs * vocab, sizeof(float));
	float	 *subset  = xcalloc((size_t)n_seqs * vocab, sizeof(float));

	compute_scratch s;
	compute_scratch_init(&s);
	(void)compute_scratch_ensure(&s, &sm->m, n_ctx);

	seed_test_rng(0x4E11ULL + (uint64_t)arch);
	status_code st = OK;
	for (int i = 0; i < n_seqs && st == OK; i++) {
		kvcache_init(&kv[i], &sm->m, n_ctx, KV_QUANT_F16);
		kv_ptrs[i] = &kv[i];
		for (int p = 0; p < 2 + i && st == OK; p++) {
			st = compute_forward(&sm->m, &kv[i], &s, (int32_t)(next_u32() % (uint32_t)vocab), p, 1,
								 NULL);
			kv[i].n_pos++;
		}
		pos[i]	  = 2 + i;
		tokens[i] = (int32_t)(next_u32() % (uint32_t)vocab);
	}
	if (st == OK)
		st = compute_forward_decode_batch(&sm->m, kv_ptrs, &s, tokens, pos, NULL, n_seqs, 1, full);
	if (st == OK)
		st = compute_forward_decode_batch(&sm->m, kv_ptrs, &s, tokens, pos, flags, n_seqs, 1,
										  subset);

	float max_diff = 0;
	int	  k		   = 0;
	for (int i = 0; i < n_seqs && st == OK; i++) {
		if (!flags[i])
			continue;
		for (int v = 0; v < vocab; v++) {
			float d = fabsf(subset[(size_t)k * vocab + v] - full[(size_t)i * vocab + v]);
			if (d > max_diff)
				max_diff = d;
		}
		k++;
	}
	if (st != OK) {
		snprintf(detail, sizeof(detail), "status=%s", status_str(st));
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else {
		snprintf(detail, sizeof(detail), "max_diff=%.6f over %d flagged rows", max_diff, k);
		record_result(OPFAM_ARCH_GENERATE, label, max_diff > 1e-3f ? V_FAIL : V_PASS, detail);
	}

	for (int i = 0; i < n_seqs; i++)
		kvcache_free(&kv[i]);
	compute_scratch_free(&s);
	xfree(kv);
	xfree(kv_ptrs);
	xfree(tokens);
	xfree(pos);
	xfree(full);
	xfree(subset);
	synth_model_free(sm);
}

static status_code run_decode_steps(synth_model *sm, const int32_t *tokens, int n_prefill,
									int n_decode, int n_ctx, int vocab, float *logits_per_step) {
	kvcache		kv;
	status_code st = kvcache_init(&kv, &sm->m, n_ctx, KV_QUANT_F16);
	if (st == OK && sm->m.mixed_backend_mode)
		st = kvcache_alloc_mirrors(&kv, &sm->m);
	compute_scratch s;
	compute_scratch_init(&s);
	if (st == OK)
		st = compute_scratch_ensure(&s, &sm->m, n_ctx);
	if (st == OK) {
		st = compute_forward_batch(&sm->m, &kv, &s, tokens, n_prefill, 0, 1, logits_per_step);
		kv.n_pos += n_prefill;
	}
	for (int step = 1; st == OK && step <= n_decode; step++) {
		int pos = n_prefill + step - 1;
		st		= compute_forward(&sm->m, &kv, &s, tokens[pos], pos, 1,
								  logits_per_step + (size_t)step * (size_t)vocab);
		kv.n_pos++;
	}
	compute_scratch_free(&s);
	kvcache_free(&kv);
	return st;
}

static void test_arch_mixed_split(backend *ref, model_arch arch, const synth_cfg *cfg,
								  int split_begin, bool host_leads, int n_prefill, int n_decode) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	char		label[160];
	char		detail[320];
	snprintf(label, sizeof(label), "mixed_split[%s %s split=%d]", arch_name,
			 host_leads ? "host_first" : "host_last", split_begin);

	if (backend_host() == ref) {
		record_result(OPFAM_ARCH_GENERATE, label, V_SKIP, "host backend is the reference backend");
		return;
	}

	int			 n_ctx = n_prefill + n_decode + 8;
	synth_model *sm	   = synth_model_build(ref, arch, cfg, n_ctx);

	int32_t *tokens = xmalloc((size_t)(n_prefill + n_decode) * sizeof(int32_t));
	seed_test_rng(0x5A117ULL + (uint64_t)arch);
	for (int i = 0; i < n_prefill + n_decode; i++)
		tokens[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	size_t per_run	  = (size_t)(n_decode + 1) * (size_t)cfg->vocab;
	float *logits_ref = xcalloc(per_run, sizeof(float));
	float *logits_mix = xcalloc(per_run, sizeof(float));

	status_code st =
		run_decode_steps(sm, tokens, n_prefill, n_decode, n_ctx, cfg->vocab, logits_ref);
	if (st == OK)
		st = host_leads ? model_set_layer_backend_range(&sm->m, 0, split_begin, backend_host())
						: model_set_layer_backend_range(&sm->m, split_begin, cfg->n_layers,
														backend_host());
	if (st == OK) {
		recipe_free(sm->m.recipe);
		sm->m.recipe = NULL;
		st			 = model_build_recipe(&sm->m);
	}
	if (st == OK)
		st = run_decode_steps(sm, tokens, n_prefill, n_decode, n_ctx, cfg->vocab, logits_mix);

	float ref_max = 0, worst = 0;
	int	  worst_step = -1;
	for (size_t i = 0; st == OK && i < per_run; i++) {
		ref_max = fmaxf(ref_max, fabsf(logits_ref[i]));
		float d = fabsf(logits_ref[i] - logits_mix[i]);
		if (isnan(d) || d > worst) {
			worst	   = isnan(d) ? INFINITY : d;
			worst_step = (int)(i / (size_t)cfg->vocab);
		}
	}

	if (st != OK) {
		snprintf(detail, sizeof(detail), "status=%d", st);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else if (ref_max == 0.0f || worst > 0.02f * ref_max) {
		snprintf(detail, sizeof(detail), "max_diff=%.4f ref_max=%.4f first_bad_step=%d", worst,
				 ref_max, worst_step);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else {
		snprintf(detail, sizeof(detail), "max_diff=%.6f ref_max=%.2f", worst, ref_max);
		record_result(OPFAM_ARCH_GENERATE, label, V_PASS, detail);
	}

	xfree(logits_ref);
	xfree(logits_mix);
	xfree(tokens);
	synth_model_free(sm);
}

static void test_arch_multi_device(backend *ref, model_arch arch, const synth_cfg *cfg,
								   int n_prefill, int n_decode) {
	char label[160];
	char detail[320];
	snprintf(label, sizeof(label), "multi_device[%s 3 devices]", arch_lookup(arch)->gguf_name);

	backend *extra_a = NULL;
	backend *extra_b = NULL;
	if (backend_create(ref->name, 0, &extra_a) != OK ||
		backend_create(ref->name, 0, &extra_b) != OK) {
		backend_destroy(extra_a);
		record_result(OPFAM_ARCH_GENERATE, label, V_SKIP, "cannot create extra backend instances");
		return;
	}

	int			 n_ctx = n_prefill + n_decode + 8;
	synth_model *sm	   = synth_model_build(ref, arch, cfg, n_ctx);

	int32_t *tokens = xmalloc((size_t)(n_prefill + n_decode) * sizeof(int32_t));
	seed_test_rng(0x5A117ULL + (uint64_t)arch);
	for (int i = 0; i < n_prefill + n_decode; i++)
		tokens[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	size_t per_run	  = (size_t)(n_decode + 1) * (size_t)cfg->vocab;
	float *logits_ref = xcalloc(per_run, sizeof(float));
	float *logits_mix = xcalloc(per_run, sizeof(float));

	status_code st =
		run_decode_steps(sm, tokens, n_prefill, n_decode, n_ctx, cfg->vocab, logits_ref);
	backend *assign[] = {ref, extra_a, extra_b, extra_a};
	for (int l = 1; st == OK && l < cfg->n_layers; l++)
		st = model_set_layer_backend_range(&sm->m, l, l + 1, assign[l % 4]);
	if (st == OK) {
		recipe_free(sm->m.recipe);
		sm->m.recipe = NULL;
		st			 = model_build_recipe(&sm->m);
	}
	if (st == OK)
		st = run_decode_steps(sm, tokens, n_prefill, n_decode, n_ctx, cfg->vocab, logits_mix);

	float ref_max = 0, worst = 0;
	int	  worst_step = -1;
	for (size_t i = 0; st == OK && i < per_run; i++) {
		ref_max = fmaxf(ref_max, fabsf(logits_ref[i]));
		float d = fabsf(logits_ref[i] - logits_mix[i]);
		if (isnan(d) || d > worst) {
			worst	   = isnan(d) ? INFINITY : d;
			worst_step = (int)(i / (size_t)cfg->vocab);
		}
	}

	if (st != OK) {
		snprintf(detail, sizeof(detail), "status=%d", st);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else if (ref_max == 0.0f || worst > 0.02f * ref_max) {
		snprintf(detail, sizeof(detail), "max_diff=%.4f ref_max=%.4f first_bad_step=%d", worst,
				 ref_max, worst_step);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else {
		snprintf(detail, sizeof(detail), "max_diff=%.6f ref_max=%.2f", worst, ref_max);
		record_result(OPFAM_ARCH_GENERATE, label, V_PASS, detail);
	}

	xfree(logits_ref);
	xfree(logits_mix);
	xfree(tokens);
	synth_model_free(sm);
	backend_destroy(extra_a);
	backend_destroy(extra_b);
}

static void test_arch_error_compounding(backend *ref, backend *tgt, const synth_cfg *base_cfg,
										int n_prefill, int flash_attn) {
	int layer_counts[] = {1, 2, 4, 8};
	int n_configs	   = (int)(sizeof(layer_counts) / sizeof(layer_counts[0]));
	int header_shown   = 0;

	for (int ci = 0; ci < n_configs; ci++) {
		int		  n_layers = layer_counts[ci];
		synth_cfg cfg	   = *base_cfg;
		cfg.n_layers	   = n_layers;
		int n_ctx		   = n_prefill + 16;

		synth_model *sm_ref = synth_model_build(ref, ARCH_LLAMA, &cfg, n_ctx);
		synth_model *sm_tgt = synth_model_build(tgt, ARCH_LLAMA, &cfg, n_ctx);

		int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
		seed_test_rng(0xC0B01ULL);
		for (int i = 0; i < n_prefill; i++)
			prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg.vocab);

		float *logits_ref = xmalloc((size_t)cfg.vocab * sizeof(float));
		float *logits_tgt = xmalloc((size_t)cfg.vocab * sizeof(float));

		{
			kvcache kv;
			kvcache_init(&kv, &sm_ref->m, n_ctx, KV_QUANT_F16);
			compute_scratch s;
			compute_scratch_init(&s);
			(void)compute_scratch_ensure(&s, &sm_ref->m, n_ctx);
			for (int i = 0; i < n_prefill; i++) {
				float *out = (i == n_prefill - 1) ? logits_ref : NULL;
				compute_forward(&sm_ref->m, &kv, &s, prompt[i], i, flash_attn, out);
				kv.n_pos++;
			}
			if (ref->synchronize)
				ref->synchronize(ref);
			compute_scratch_free(&s);
			kvcache_free(&kv);
		}
		{
			kvcache kv;
			kvcache_init(&kv, &sm_tgt->m, n_ctx, KV_QUANT_F16);
			compute_scratch s;
			compute_scratch_init(&s);
			(void)compute_scratch_ensure(&s, &sm_tgt->m, n_ctx);
			for (int i = 0; i < n_prefill; i++) {
				float *out = (i == n_prefill - 1) ? logits_tgt : NULL;
				compute_forward(&sm_tgt->m, &kv, &s, prompt[i], i, flash_attn, out);
				kv.n_pos++;
			}
			if (tgt->synchronize)
				tgt->synchronize(tgt);
			compute_scratch_free(&s);
			kvcache_free(&kv);
		}

		int32_t am_ref = sampler_argmax(logits_ref, cfg.vocab);
		int32_t am_tgt = sampler_argmax(logits_tgt, cfg.vocab);

		int		at;
		float	max_abs = max_abs_diff_at(logits_ref, logits_tgt, cfg.vocab, &at);
		float	ratio = max_combined_ratio_at(logits_ref, logits_tgt, cfg.vocab, ATOL_LOOSE * 10.0f,
											  RTOL_LOOSE, NULL);
		verdict v	  = (ratio <= 1.0f) ? V_PASS : V_FAIL;

		if (v != V_PASS) {
			if (!header_shown) {
				printf("    layers  max_abs      tol_ratio  argmax  verdict\n");
				printf("    ------  -----------  ---------  ------  -------\n");
				header_shown = 1;
			}
			printf("    %6d  %11.4e  %9.3f  %3s    %s\n", n_layers, max_abs, ratio,
				   am_ref == am_tgt ? "yes" : "NO", "FAIL");
		}

		char label[160];
		char detail[320];
		snprintf(label, sizeof(label), "arch.error_compound %d layers prefill=%d", n_layers,
				 n_prefill);
		snprintf(detail, sizeof(detail), "max_abs=%.4e@%d tol_ratio=%.3f argmax ref=%d tgt=%d %s",
				 max_abs, at, ratio, am_ref, am_tgt, am_ref == am_tgt ? "(agree)" : "(DIVERGE)");
		if (v != V_PASS)
			compute_debug(logits_ref, logits_tgt, cfg.vocab);
		record_result(OPFAM_ARCH_COMPOUND, label, v, detail);

		xfree(logits_ref);
		xfree(logits_tgt);
		xfree(prompt);
		synth_model_free(sm_ref);
		synth_model_free(sm_tgt);
	}
}

static void missing_native_ops(const backend *b, const arch_info *ai, char *out, size_t cap) {
	const struct {
		const char *name;
		bool		has;
	} ops[] = {
		{"hc_init", b->hc_init != NULL}, {"hc_pre", b->hc_pre != NULL},
		{"hc_post", b->hc_post != NULL}, {"hc_final", b->hc_final != NULL},
		{"kda", b->kda != NULL},		 {"mla_absorbed", b->mla_absorbed != NULL},
	};
	out[0] = '\0';
	if (!ai->is_kda)
		return;
	for (size_t i = 0; i < ARRAY_LEN(ops); i++) {
		if (ops[i].has)
			continue;
		size_t len = strlen(out);
		snprintf(out + len, cap - len, "%s%s", len ? ", " : "", ops[i].name);
	}
}

static void missing_base_ops(const backend *b, char *out, size_t cap) {
	const struct {
		const char *name;
		bool		has;
	} ops[] = {
		{"rmsnorm", b->rmsnorm != NULL},
		{"rope", b->rope != NULL},
		{"embd_lookup", b->embd_lookup != NULL},
	};
	out[0] = '\0';
	for (size_t i = 0; i < ARRAY_LEN(ops); i++) {
		if (ops[i].has)
			continue;
		size_t len = strlen(out);
		snprintf(out + len, cap - len, "%s%s", len ? ", " : "", ops[i].name);
	}
}

static void test_arch_generate(backend *ref, backend *tgt, model_arch arch, const synth_cfg *cfg,
							   int n_prefill, int n_decode, int flash_attn) {
	const char *arch_name = arch_lookup(arch)->gguf_name;
	int			n_ctx	  = n_prefill + n_decode + 16;

	char missing[128] = "";
	if (tgt)
		missing_native_ops(tgt, arch_lookup(arch), missing, sizeof(missing));
	if (missing[0]) {
		char skip_label[160];
		char skip_detail[256];
		snprintf(skip_label, sizeof(skip_label), "arch.generate[%s] (%s)", arch_name, tgt->name);
		snprintf(skip_detail, sizeof(skip_detail), "missing native implementation: %s", missing);
		record_result(OPFAM_ARCH_GENERATE, skip_label, V_SKIP, skip_detail);
		tgt = NULL;
	}

	synth_model *sm_ref = synth_model_build(ref, arch, cfg, n_ctx);
	synth_model *sm_tgt = tgt ? synth_model_build(tgt, arch, cfg, n_ctx) : NULL;

	int32_t *prompt = xmalloc((size_t)n_prefill * sizeof(int32_t));
	seed_test_rng(0x9E3779B9ULL + (uint64_t)arch);
	for (int i = 0; i < n_prefill; i++)
		prompt[i] = (int32_t)(next_u32() % (uint32_t)cfg->vocab);

	float *logits_ref = xmalloc((size_t)cfg->vocab * sizeof(float));
	float *logits_tgt = tgt ? xmalloc((size_t)cfg->vocab * sizeof(float)) : NULL;

	kvcache			kv_ref;
	status_code		kv_ref_status = kvcache_init(&kv_ref, &sm_ref->m, n_ctx, KV_QUANT_F16);
	compute_scratch s_ref;
	compute_scratch_init(&s_ref);
	(void)compute_scratch_ensure(&s_ref, &sm_ref->m, n_ctx);

	kvcache			kv_tgt;
	compute_scratch s_tgt;
	status_code		kv_tgt_status = OK;
	if (sm_tgt) {
		kv_tgt_status = kvcache_init(&kv_tgt, &sm_tgt->m, n_ctx, KV_QUANT_F16);
		if (kv_tgt_status != OK) {
			synth_model_free(sm_tgt);
			sm_tgt = NULL;
		} else {
			compute_scratch_init(&s_tgt);
			(void)compute_scratch_ensure(&s_tgt, &sm_tgt->m, n_ctx);
		}
	}

	if (kv_ref_status != OK) {
		char label[160];
		char detail[320];
		snprintf(label, sizeof(label), "arch.generate[%s/%s] prefill (%d tokens)", arch_name,
				 cfg->name, n_prefill);
		snprintf(detail, sizeof(detail), "kvcache_init failed: status=%d", kv_ref_status);
		record_result(OPFAM_ARCH_GENERATE, label, V_SKIP, detail);
		xfree(logits_ref);
		xfree(logits_tgt);
		xfree(prompt);
		compute_scratch_free(&s_ref);
		if (sm_tgt) {
			compute_scratch_free(&s_tgt);
			kvcache_free(&kv_tgt);
		}
		synth_model_free(sm_ref);
		if (sm_tgt)
			synth_model_free(sm_tgt);
		return;
	}

	int n_agree		   = 0;
	int n_steps		   = 0;
	int self_test_fail = 0;

	char label[160];
	char detail[320];

	gen_trace trace_ref = {0}, trace_tgt = {0};
	int		  trace_on =
		getenv("KAPPAI_GEN_TRACE") != NULL && arch == ARCH_GLM_DSA && cfg->first_dense_layer > 0;
	recipe_op_gate gate_ref = {.after = gen_trace_after, .ud = &trace_ref};
	recipe_op_gate gate_tgt = {.after = gen_trace_after, .ud = &trace_tgt};
	if (trace_on) {
		trace_ref.f = fopen("/tmp/kappai-ref.trace", "w");
		trace_tgt.f = fopen("/tmp/kappai-tgt.trace", "w");
	}
	status_code s_ref_status =
		trace_on
			? compute_forward_batch_traced_recipe(&sm_ref->m, &kv_ref, &s_ref, prompt, n_prefill, 0,
												  flash_attn, &gate_ref, logits_ref)
			: compute_forward_batch(&sm_ref->m, &kv_ref, &s_ref, prompt, n_prefill, 0, flash_attn,
									logits_ref);
	kv_ref.n_pos += n_prefill;
	if (ref->synchronize)
		ref->synchronize(ref);
	status_code s_tgt_status = OK;
	if (sm_tgt) {
		s_tgt_status = trace_on
						   ? compute_forward_batch_traced_recipe(&sm_tgt->m, &kv_tgt, &s_tgt,
																 prompt, n_prefill, 0, flash_attn,
																 &gate_tgt, logits_tgt)
						   : compute_forward_batch(&sm_tgt->m, &kv_tgt, &s_tgt, prompt, n_prefill,
												   0, flash_attn, logits_tgt);
		kv_tgt.n_pos += n_prefill;
		if (tgt->synchronize)
			tgt->synchronize(tgt);
	}

	if (trace_ref.f)
		fclose(trace_ref.f);
	if (trace_tgt.f)
		fclose(trace_tgt.f);

	if (s_ref_status != OK) {
		self_test_fail = 1;
	} else {
		int nf = count_nonfinite(logits_ref, cfg->vocab);
		if (nf > 0)
			self_test_fail = 1;
	}

	snprintf(label, sizeof(label), "arch.generate[%s/%s] prefill (%d tokens)", arch_name, cfg->name,
			 n_prefill);
	if (self_test_fail) {
		snprintf(detail, sizeof(detail), "REF self-test failure: status=%d nonfinite=%d/%d",
				 s_ref_status, s_ref_status == OK ? count_nonfinite(logits_ref, cfg->vocab) : -1,
				 cfg->vocab);
		record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
	} else if (sm_tgt) {
		verdict v = classify_output("loose", logits_ref, logits_tgt, cfg->vocab, s_tgt_status,
									detail, sizeof(detail));
		if (v != V_PASS && v != V_SKIP)
			compute_debug(logits_ref, logits_tgt, cfg->vocab);
		record_result(OPFAM_ARCH_GENERATE, label, v, detail);
		if (v != V_FAIL) {
			int32_t am_ref = sampler_argmax(logits_ref, cfg->vocab);
			int32_t am_tgt = sampler_argmax(logits_tgt, cfg->vocab);
			n_agree += (am_ref == am_tgt);
			n_steps++;
		}
	} else {
		snprintf(detail, sizeof(detail), "prefill produced finite output (REF self-test only)");
		record_result(OPFAM_ARCH_GENERATE, label, V_PASS, detail);
	}

	int32_t tok_ref = sampler_argmax(logits_ref, cfg->vocab);
	int32_t tok_tgt = sm_tgt ? sampler_argmax(logits_tgt, cfg->vocab) : tok_ref;

	for (int step = 0; step < n_decode && !self_test_fail; step++) {
		int pos = n_prefill + step;

		s_ref_status =
			compute_forward(&sm_ref->m, &kv_ref, &s_ref, tok_ref, pos, flash_attn, logits_ref);
		kv_ref.n_pos++;
		if (ref->synchronize)
			ref->synchronize(ref);
		if (s_ref_status != OK || count_nonfinite(logits_ref, cfg->vocab) > 0) {
			snprintf(label, sizeof(label), "arch.generate[%s/%s] decode step %d", arch_name,
					 cfg->name, step);
			snprintf(detail, sizeof(detail), "REF self-test failure: status=%d nonfinite=%d/%d",
					 s_ref_status,
					 s_ref_status == OK ? count_nonfinite(logits_ref, cfg->vocab) : -1, cfg->vocab);
			record_result(OPFAM_ARCH_GENERATE, label, V_FAIL, detail);
			break;
		}

		if (sm_tgt) {
			s_tgt_status =
				compute_forward(&sm_tgt->m, &kv_tgt, &s_tgt, tok_tgt, pos, flash_attn, logits_tgt);
			kv_tgt.n_pos++;
			if (tgt->synchronize)
				tgt->synchronize(tgt);
			snprintf(label, sizeof(label), "arch.generate[%s/%s] decode step %d", arch_name,
					 cfg->name, step);
			verdict v = classify_output("loose", logits_ref, logits_tgt, cfg->vocab, s_tgt_status,
										detail, sizeof(detail));
			if (v != V_PASS && v != V_SKIP)
				compute_debug(logits_ref, logits_tgt, cfg->vocab);
			record_result(OPFAM_ARCH_GENERATE, label, v, detail);

			int32_t am_ref = sampler_argmax(logits_ref, cfg->vocab);
			int32_t am_tgt = sampler_argmax(logits_tgt, cfg->vocab);
			n_agree += (am_ref == am_tgt);
			n_steps++;
			tok_ref = am_ref;
			tok_tgt = am_tgt;
		} else {
			snprintf(label, sizeof(label), "arch.generate[%s/%s] decode step %d", arch_name,
					 cfg->name, step);
			snprintf(detail, sizeof(detail), "finite output (REF self-test only)");
			record_result(OPFAM_ARCH_GENERATE, label, V_PASS, detail);
			tok_ref = sampler_argmax(logits_ref, cfg->vocab);
		}
	}

	if (sm_tgt && n_steps > 0 && n_agree < n_steps) {
		printf("    [%s] prefill=%d decode=%d  argmax agreement: %d/%d\n", arch_name, n_prefill,
			   n_decode, n_agree, n_steps);
	}

	xfree(logits_ref);
	xfree(logits_tgt);
	xfree(prompt);
	compute_scratch_free(&s_ref);
	kvcache_free(&kv_ref);
	if (sm_tgt) {
		compute_scratch_free(&s_tgt);
		kvcache_free(&kv_tgt);
	}
	synth_model_free(sm_ref);
	if (sm_tgt)
		synth_model_free(sm_tgt);
}

static void test_arch_output_scale_fold(backend *ref) {
	synth_model *sm			 = synth_model_build(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL, 64);
	int			 scale_nodes = 0;
	int			 ok			 = sm && sm->m.recipe && sm->m.recipe->graphs;
	if (ok) {
		const model_recipe *r  = sm->m.recipe;
		const cg_set	   *gs = r->graphs;
		for (int li = 0; li < sm->m.n_layers; li++) {
			const recipe_op *ops = graph_set_layer_ops(gs, li);
			for (int i = 0; i < gs->n_layer_ops; i++)
				scale_nodes += ops[i].kind == OP_SCALE;
		}
		ok = scale_nodes == 0;
	}
	char detail[64];
	snprintf(detail, sizeof(detail), "remaining_scales=%d", scale_nodes);
	record_result(OPFAM_ARCH_GENERATE, "arch.gemma4_output_scale_folded", ok ? V_PASS : V_FAIL,
				  detail);
	synth_model_free(sm);
}

void run_arch_tests(backend *ref, backend *tgt) {
	char missing[128] = "";
	if (tgt)
		missing_base_ops(tgt, missing, sizeof(missing));
	if (missing[0]) {
		char label[160];
		char detail[256];
		snprintf(label, sizeof(label), "arch.* (%s)", tgt->name);
		snprintf(detail, sizeof(detail), "missing native implementation: %s", missing);
		record_result(OPFAM_ARCH_LAYER, label, V_SKIP, detail);
		tgt = NULL;
	}
	if (tgt) {
		test_arch_single_layer(ref, tgt, &ARCH_CFG_SMALL, 0);
		test_arch_single_layer(ref, tgt, &ARCH_CFG_SMALL, 1);
		flush_family(OPFAM_ARCH_LAYER);

		test_arch_pipeline(ref, tgt, &ARCH_CFG_SMALL, 8, 0);
		test_arch_pipeline(ref, tgt, &ARCH_CFG_SMALL, 8, 1);
		test_arch_pipeline(ref, tgt, &ARCH_CFG_SMALL, 16, 1);
		test_arch_pipeline(ref, tgt, &ARCH_CFG_DEEPER, 16, 1);
		test_arch_pipeline(ref, tgt, &ARCH_CFG_DEEPER, 32, 1);
		flush_family(OPFAM_ARCH_PIPELINE);

		test_arch_decode_chain(ref, tgt, &ARCH_CFG_SMALL, 8, 8, 1);
		test_arch_decode_chain(ref, tgt, &ARCH_CFG_DEEPER, 16, 8, 1);
		flush_family(OPFAM_ARCH_DECODE);

		test_arch_error_compounding(ref, tgt, &ARCH_CFG_SMALL, 16, 1);
		flush_family(OPFAM_ARCH_COMPOUND);
	}

	test_arch_output_scale_fold(ref);

	static const model_arch generate_archs[] = {
		ARCH_LLAMA,
		ARCH_GEMMA4,
	};
	for (size_t gi = 0; gi < ARRAY_LEN(generate_archs); gi++) {
		test_arch_generate(ref, tgt, generate_archs[gi], &ARCH_CFG_SMALL, 16,
						   ARCH_GENERATE_N_DECODE, 1);
	}
	test_arch_generate(ref, tgt, ARCH_GEMMA4, &ARCH_CFG_KV_SHARED, 16, ARCH_GENERATE_N_DECODE, 1);
	test_arch_generate(ref, tgt, ARCH_GLM_DSA, &ARCH_CFG_MLA, 16, ARCH_GENERATE_N_DECODE, 1);
	test_arch_generate(ref, tgt, ARCH_GLM_DSA, &ARCH_CFG_MLA_WIDE, 16, ARCH_GENERATE_N_DECODE, 1);
	test_arch_generate(ref, tgt, ARCH_GLM_DSA, &ARCH_CFG_MLA_DENSE_FIRST, 16,
					   ARCH_GENERATE_N_DECODE, 1);
	test_arch_generate(ref, tgt, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 16, ARCH_GENERATE_N_DECODE, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA, 8, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA_DENSE_FIRST, 8, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA_WIDE, 8, 1);
	test_arch_batch_vs_single(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL, 8, 1);
	test_arch_batch_vs_single(ref, ARCH_GEMMA4, &ARCH_CFG_KV_SHARED, 8, 1);
	test_arch_batch_vs_single(ref, ARCH_GEMMA4, &ARCH_CFG_KV_SHARED, 16, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 2, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 7, 1);
	test_arch_batch_vs_single(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 8, 1);
	test_arch_batchable(ref, ARCH_LLAMA, &ARCH_CFG_SMALL);
	test_arch_batchable(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL);
	test_arch_batchable(ref, ARCH_GEMMA4, &ARCH_CFG_KV_SHARED);
	test_arch_batchable(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA);
	test_arch_batchable(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5);
	test_arch_chunked_prefill(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, 7, 3);
	test_arch_chunked_prefill(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL, 7, 3);
	test_arch_chunked_prefill(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA, 7, 3);
	test_arch_chunked_prefill(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 7, 3);
	test_arch_chunked_prefill(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, 7, 1);
	test_arch_chunked_prefill(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA, 7, 1);
	test_arch_chunked_prefill(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 7, 1);
	static const int decode_rows[] = {1, 2, 7};
	for (size_t ri = 0; ri < ARRAY_LEN(decode_rows); ri++) {
		test_arch_decode_batch_vs_single(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, decode_rows[ri], 1);
		test_arch_decode_batch_vs_single(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL, decode_rows[ri], 1);
		test_arch_decode_batch_vs_single(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA, decode_rows[ri], 1);
		test_arch_decode_batch_vs_single(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, decode_rows[ri], 1);
	}
	test_arch_decode_needs_logits(ref, ARCH_LLAMA, &ARCH_CFG_SMALL);
	test_arch_decode_needs_logits(ref, ARCH_GEMMA4, &ARCH_CFG_SMALL);
	test_arch_decode_needs_logits(ref, ARCH_GLM_DSA, &ARCH_CFG_MLA);
	test_arch_mixed_split(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, 1, false, 8, 4);
	test_arch_mixed_split(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, 0, false, 8, 4);
	test_arch_mixed_split(ref, ARCH_LLAMA, &ARCH_CFG_SMALL, 1, true, 8, 4);
	test_arch_mixed_split(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 1, false, 8, 4);
	test_arch_mixed_split(ref, ARCH_GLM5_NEXT, &ARCH_CFG_GLM5, 2, true, 8, 4);
	test_arch_multi_device(ref, ARCH_LLAMA, &ARCH_CFG_DEEPER, 8, 4);
	flush_family(OPFAM_ARCH_GENERATE);
}
