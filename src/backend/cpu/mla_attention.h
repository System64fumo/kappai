#ifndef CPU_MLA_ATTENTION_H
#define CPU_MLA_ATTENTION_H

void cpu_mla_krot_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_mla_krot_job *j = ctx;
	for (int t = begin; t < end; t++)
		cpu_mla_krot_one(j, t);
}

static void cpu_mla_precompute_k_pe_rot(cpu_priv *p, const float *layer_c, float *k_pe_rot_all,
										const float *rope_cos_base, const float *rope_sin_base,
										int total_dim, int kv_lora, int qk_rope, int half_rope,
										int n_pos, int layer) {
	cpu_mla_krot_job job = {.layer_c	   = layer_c,
							.k_pe_rot_all  = k_pe_rot_all,
							.rope_cos_base = rope_cos_base,
							.rope_sin_base = rope_sin_base,
							.total_dim	   = total_dim,
							.kv_lora	   = kv_lora,
							.qk_rope	   = qk_rope,
							.half_rope	   = half_rope};

	int cached_n_pos = p->mla_krot.n_pos_cached;
	int can_incr =
		(cached_n_pos == n_pos - 1) && (p->mla_krot.layer_cached == layer) &&
		(p->mla_krot.layer_c_cached == layer_c) && (p->mla_krot.total_dim_cached == total_dim) &&
		(p->mla_krot.kv_lora_cached == kv_lora) && (p->mla_krot.qk_rope_cached == qk_rope) &&
		(p->mla_krot.half_rope_cached == half_rope);
	if (can_incr && n_pos >= 1) {
		cpu_mla_krot_one(&job, n_pos - 1);
		p->mla_krot.n_pos_cached = n_pos;
		return;
	}

	if (p->pool && n_pos >= MLA_KROT_PARALLEL_MIN_POS) {
		tpool_parallel_for(p->pool, n_pos, 1, cpu_mla_krot_chunk, &job);
	} else {
		cpu_mla_krot_chunk(0, n_pos, 0, &job);
	}
	p->mla_krot.layer_c_cached	 = layer_c;
	p->mla_krot.layer_cached	 = layer;
	p->mla_krot.total_dim_cached = total_dim;
	p->mla_krot.kv_lora_cached	 = kv_lora;
	p->mla_krot.qk_rope_cached	 = qk_rope;
	p->mla_krot.half_rope_cached = half_rope;
	p->mla_krot.n_pos_cached	 = n_pos;
}

status_code cpu_attention_mla(backend *self, const buffer *q, const buffer *kv_cache,
							  const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
							  int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
							  int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
							  const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
							  float scale) {
	UNUSED(k_b_type);
	UNUSED(v_b_type);
	cpu_priv	*p			  = self->priv;
	int			 total_dim	  = kv_lora + qk_rope;
	const float *qf			  = cpu_cf32(q);
	float		*outf		  = cpu_f32(out);
	const float *cache		  = cpu_cf32(kv_cache);
	const float *k_b		  = cpu_cf32(k_b_w);
	const float *v_b		  = cpu_cf32(v_b_w);
	size_t		 layer_stride = (size_t)total_dim * (size_t)n_ctx;
	const float *layer_c	  = cache + ((size_t)layer * layer_stride);

	int n_pos	  = pos + 1;
	int half_rope = qk_rope / 2;

	size_t krot_need = (size_t)n_pos * qk_rope * sizeof(float);
	grow_buf_ensure(&p->mla_krot.buf, krot_need, 1);
	float *k_pe_rot_all = p->mla_krot.buf.p;
	cpu_mla_precompute_k_pe_rot(p, layer_c, k_pe_rot_all, rope_cos_base, rope_sin_base, total_dim,
								kv_lora, qk_rope, half_rope, n_pos, layer);

	for (int i = 0; i < n_heads * v_head; i++)
		outf[i] = 0.0f;

	cpu_mla_job job = {.qf			  = qf,
					   .outf		  = outf,
					   .layer_c		  = layer_c,
					   .k_b			  = k_b,
					   .v_b			  = v_b,
					   .k_pe_rot_all  = k_pe_rot_all,
					   .rope_cos_base = rope_cos_base,
					   .rope_sin_base = rope_sin_base,
					   .qk_head		  = qk_head,
					   .qk_rope		  = qk_rope,
					   .qk_nope		  = qk_nope,
					   .v_head		  = v_head,
					   .kv_lora		  = kv_lora,
					   .n_pos		  = n_pos,
					   .half_rope	  = half_rope,
					   .pos			  = pos,
					   .scale		  = scale};

	if (p->pool && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)(qk_head + v_head) >= ATTN_POOL_MIN_WORK) {
		tpool_parallel_for(p->pool, n_heads, 1, cpu_attention_mla_head, &job);
	} else {
		cpu_attention_mla_head(0, n_heads, 0, &job);
	}

	return OK;
}

#endif
