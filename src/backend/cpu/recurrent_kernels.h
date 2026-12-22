#ifndef CPU_RECURRENT_KERNELS_H
#define CPU_RECURRENT_KERNELS_H

static void kda_heads(int begin, int end, int tid, void *arg) {
	UNUSED(tid);
	kda_job *j = arg;
	cpu_kda_heads_range(j->state, j->q, j->k, j->v, j->g, j->beta, j->out, j->head_dim, begin, end);
}

status_code cpu_kda(backend *self, const kda_host_desc *d) {
	const int dim = d->dim, H = d->n_heads, S = d->head_dim, D = H * S;
	const int K = d->conv_kernel, hist = K - 1;

	float *q	= d->ws;
	float *k	= q + D;
	float *v	= k + D;
	float *g	= v + D;
	float *o	= g + D;
	float *g2	= o + D;
	float *tmp	= g2 + D;
	float *beta = tmp + S;

	status_code st = cpu_matmul_vec(self, &d->wq, d->x, q, D, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->wk, d->x, k, D, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->wv, d->x, v, D, dim);
	if (st != OK)
		return st;
	cpu_causal_conv_silu(d->conv_state, d->conv_q, q, D, K);
	cpu_causal_conv_silu(d->conv_state + (size_t)D * hist, d->conv_k, k, D, K);
	cpu_causal_conv_silu(d->conv_state + (size_t)2 * D * hist, d->conv_v, v, D, K);
	cpu_l2_normalize_heads(q, H, S);
	cpu_l2_normalize_heads(k, H, S);

	st = cpu_matmul_vec(self, &d->f_a, d->x, tmp, S, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->f_b, tmp, g, D, S);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->beta, d->x, beta, H, dim);
	if (st != OK)
		return st;
	cpu_kda_gates(g, beta, d->dt_bias, d->ssm_a, H, S, d->gate_lower_bound);

	kda_job job	 = {d->state, q, k, v, g, beta, o, S};
	tpool  *pool = self->get_pool ? self->get_pool(self) : NULL;
	if (pool && tpool_current_tid() < 0)
		tpool_parallel_for(pool, H, 1, kda_heads, &job);
	else
		kda_heads(0, H, -1, &job);

	st = cpu_matmul_vec(self, &d->g_a, d->x, tmp, S, dim);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->g_b, tmp, g2, D, S);
	if (st != OK)
		return st;
	for (int h = 0; h < H; h++) {
		float *oh = o + (size_t)h * S;
		rmsnorm_inplace(oh, d->out_norm, S, d->norm_eps);
		for (int i = 0; i < S; i++)
			oh[i] *= num_sigmoidf(g2[h * S + i]);
	}
	return cpu_matmul_vec(self, &d->wo, o, d->out, dim, D);
}

status_code cpu_mla_absorbed(backend *self, const mla_absorbed_host_desc *d) {
	const int dim = d->dim, H = d->n_heads, R = d->kv_lora;
	const int qk = d->qk_head, vh = d->v_head, ql = d->q_lora;
	const int n_pos			 = d->pos + 1;
	const int scratch_stride = n_pos + R;

	float *qa	 = d->ws;
	float *q	 = qa + ql;
	float *q_abs = q + (size_t)H * qk;
	float *kv	 = q_abs + (size_t)H * R;
	float *ho	 = kv + R;
	float *scr	 = ho + (size_t)H * vh;

	status_code st = cpu_matmul_vec(self, &d->q_a, d->x, qa, ql, dim);
	if (st != OK)
		return st;
	rmsnorm_inplace(qa, d->q_a_norm, ql, d->norm_eps);
	st = cpu_matmul_vec(self, &d->q_b, qa, q, H * qk, ql);
	if (st == OK)
		st = cpu_matmul_vec(self, &d->kv_a, d->x, kv, R, dim);
	if (st != OK)
		return st;
	rmsnorm_inplace(kv, d->kv_a_norm, R, d->norm_eps);
	memcpy(d->latent_cache + (size_t)d->pos * R, kv, (size_t)R * sizeof(float));

	for (int h = 0; h < H; h++) {
		const float *qh = q + (size_t)h * qk;
		const float *kh = d->k_b + (size_t)h * R * qk;
		for (int r = 0; r < R; r++)
			q_abs[(size_t)h * R + r] = dot_f32(kh + (size_t)r * qk, qh, qk);
	}

	mla_job job	 = {q_abs,			d->latent_cache,		d->v_b, ho, scr, n_pos, R, vh,
					scratch_stride, 1.0f / sqrtf((float)qk)};
	tpool  *pool = self->get_pool ? self->get_pool(self) : NULL;
	if (pool && tpool_current_tid() < 0 && tpool_n_threads(pool) <= d->n_threads + 1)
		tpool_parallel_for(pool, H, 1, cpu_mla_heads_chunk, &job);
	else
		cpu_mla_heads_chunk(0, H, -1, &job);

	return cpu_matmul_vec(self, &d->wo, ho, d->out, dim, H * vh);
}

status_code cpu_ffn_activate_batch(backend *self, const buffer *gate, const buffer *up, buffer *out,
								   int n, int activation, int m) {
	cpu_priv			 *p	  = self->priv;
	cpu_ffn_act_batch_job job = {
		.g = cpu_f32(gate), .u = cpu_f32(up), .o = cpu_f32(out), .n = n, .activation = activation};
	cpu_run_batch(p->pool, m, cpu_ffn_act_batch_chunk, &job);
	return OK;
}

#endif
