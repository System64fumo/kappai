#include "backend/backend.h"
#include "common.h"
#include "config.h"
#include "mesh.h"
#include "ping.h"
#include "profile.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DIM 1536
#define MAX_LAYERS 64
#define STAGES 2
#define WEIGHTS (MAX_LAYERS * STAGES * 2 + 1)
#define JOB_MAGIC 0x4b424e43
#define ADDRESS_MAX (RPC_HOST_MAX + 8)
#define Q8_SCALE_F16 0x1400

static const int STAGE_HIDDEN[STAGES] = {2048, 6144};

typedef enum { SHARDED, PIPELINE, PING } split_mode;

typedef struct {
	int	   magic, n, rows, tokens, vocab, mode, width, depth, generate, head_node, inflight;
	int	   layers[MESH_MAX_NODES];
	double from[MESH_MAX_NODES + 1];
	char   workers[MESH_MAX_NODES][ADDRESS_MAX];
} job;

typedef struct {
	double	 rate;
	uint64_t compute_us, exchange_us, head_us;
	int		 ffn, layers;
} result;

typedef _Float16 wire_float;

typedef struct {
	const char *spec;
	backend	   *be;
	mesh		net;
	int			rows, mode, chunks, layers, dim, generate, head_node, inflight;
	buffer		up[MAX_LAYERS][STAGES], down[MAX_LAYERS][STAGES], mid[STAGES], head;
	buffer		x, out, incoming, logits;
	int			hidden[STAGES], vocab;
	float	   *partial;
	wire_float *wire_out;
	void	   *wire_in[MESH_MAX_NODES];
	uint8_t	   *borrowed[WEIGHTS];
	int			n_borrowed;
	uint64_t	compute_us, exchange_us, head_us;
} node;

static void must(status_code st, const node *l, const char *what) {
	if (st == OK)
		return;
	fprintf(stderr, "%s: %s failed: %s\n", l->spec, what, status_str(st));
	exit(1);
}

static void open_device(node *l) {
	char name[BACKEND_DEVICE_NAME_MAX];
	int	 index = 0;
	if (backend_parse_device(l->spec, name, sizeof(name), &index) != 0)
		must(ERR_INVALID_ARG, l, "parsing device");
	bool is_cpu = strcmp(name, "cpu") == 0;
	if (is_cpu)
		backend_host_request();
	must(backend_create(name, index, &l->be), l, "opening device");
	if (!is_cpu)
		backend_host_use(l->be);
	if (!l->be->matmul || !l->be->matmul_batch || !l->be->argmax)
		must(ERR_UNSUPPORTED, l, "matmul/argmax support");
}

static void alloc_weight(node *l, int n, int k, buffer *out) {
	size_t	 blocks = (size_t)n * (size_t)(k / KV_Q8_0_BLOCK);
	uint8_t *data	= xmalloc(blocks * KV_Q8_0_BLOCK_BYTES);
	for (size_t i = 0; i < blocks * KV_Q8_0_BLOCK_BYTES; i++)
		data[i] = (uint8_t)(i * 2654435761u >> 24);
	const uint16_t scale = Q8_SCALE_F16;
	for (size_t i = 0; i < blocks; i++)
		memcpy(data + i * KV_Q8_0_BLOCK_BYTES, &scale, sizeof(scale));
	tensor_desc desc = {
		.host_data = data, .type = GGML_TYPE_Q8_0, .n_dims = 2, .dims = {k, n}};
	must(l->be->buffer_alloc_weight(l->be, &desc, out), l, "uploading weights");
	if (out->host_ptr == data || out->handle == data)
		l->borrowed[l->n_borrowed++] = data;
	else
		xfree(data);
}

static void alloc_floats(node *l, size_t n, buffer *out) {
	must(l->be->buffer_alloc_scratch(l->be, n * sizeof(float), out), l, "allocating buffer");
}

static int slice(int total, double from, double to) {
	int blocks = total / KV_Q8_0_BLOCK;
	return ((int)(blocks * to + 0.5) - (int)(blocks * from + 0.5)) * KV_Q8_0_BLOCK;
}

static void node_load(node *l, const job *j) {
	double from	  = j->from[l->net.self];
	double to	  = j->from[l->net.self + 1];
	l->dim		  = DIM * j->width;
	size_t floats = (size_t)j->rows * l->dim;
	l->rows		  = j->rows;
	l->mode		  = j->mode;
	l->chunks	  = j->tokens;
	l->layers	  = j->mode == PIPELINE ? j->layers[l->net.self] : j->depth;
	l->inflight   = j->inflight * j->n;
	if (!l->layers)
		must(ERR_INVALID_ARG, l, "device too slow to hold a layer");
	bool whole = j->mode == PIPELINE;
	for (int s = 0; s < STAGES; s++) {
		l->hidden[s] = slice(STAGE_HIDDEN[s] * j->width, whole ? 0 : from, whole ? 1 : to);
		if (!l->hidden[s])
			must(ERR_INVALID_ARG, l, "device too slow to hold a shard");
		for (int layer = 0; layer < l->layers; layer++) {
			alloc_weight(l, l->hidden[s], l->dim, &l->up[layer][s]);
			alloc_weight(l, l->dim, l->hidden[s], &l->down[layer][s]);
		}
		alloc_floats(l, (size_t)j->rows * l->hidden[s], &l->mid[s]);
	}
	bool whole_head = j->mode == PIPELINE && l->net.self == j->head_node;
	int	 head_rows	= j->generate ? j->rows : 1;
	l->vocab		= slice(j->vocab, whole_head ? 0 : from, whole_head ? 1 : to);
	if (!l->vocab)
		must(ERR_INVALID_ARG, l, "device too slow to hold a shard");
	alloc_weight(l, l->vocab, l->dim, &l->head);
	alloc_floats(l, floats, &l->x);
	alloc_floats(l, floats, &l->out);
	alloc_floats(l, floats, &l->incoming);
	alloc_floats(l, (size_t)head_rows * l->vocab, &l->logits);

	l->partial = xmalloc(floats * sizeof(float));
	for (size_t i = 0; i < floats; i++)
		l->partial[i] = (float)(i % 17) / 8.0f - 1.0f;
	must(l->be->buffer_write_f32(l->be, &l->x, l->partial, (int)floats), l, "writing input");
	l->wire_out = xmalloc(floats * sizeof(wire_float));
	for (int i = 0; i < l->net.n; i++)
		l->wire_in[i] = xmalloc(floats * sizeof(wire_float));
}

static void node_unload(node *l) {
	for (int s = 0; s < STAGES; s++) {
		for (int layer = 0; layer < l->layers; layer++) {
			buffer_release(&l->up[layer][s]);
			buffer_release(&l->down[layer][s]);
		}
		buffer_release(&l->mid[s]);
	}
	buffer_release(&l->head);
	buffer_release(&l->x);
	buffer_release(&l->out);
	buffer_release(&l->incoming);
	buffer_release(&l->logits);
	xfree(l->partial);
	xfree(l->wire_out);
	for (int i = 0; i < l->net.n; i++)
		xfree(l->wire_in[i]);
	for (int i = 0; i < l->n_borrowed; i++)
		xfree(l->borrowed[i]);
	l->n_borrowed = 0;
}

static void matmul(node *l, const buffer *w, const buffer *x, buffer *y, int n, int k, int rows) {
	status_code st = rows == 1
						 ? l->be->matmul(l->be, w, GGML_TYPE_Q8_0, x, y, n, k)
						 : l->be->matmul_batch(l->be, w, GGML_TYPE_Q8_0, x, y, n, k, rows);
	must(st, l, "matmul");
}

static void all_reduce(node *l, float *values, int n) {
	if (l->net.n == 1)
		return;
	for (int i = 0; i < n; i++)
		l->wire_out[i] = (wire_float)values[i];
	mesh_exchange(&l->net, l->wire_out, l->wire_in, (size_t)n * sizeof(wire_float));
	for (int p = 0; p < l->net.n; p++) {
		if (p == l->net.self)
			continue;
		const wire_float *peer = l->wire_in[p];
		for (int i = 0; i < n; i++)
			values[i] += (float)peer[i];
	}
}

static void run_stage(node *l, int layer, int s) {
	uint64_t t0 = time_us();
	matmul(l, &l->up[layer][s], &l->x, &l->mid[s], l->hidden[s], l->dim, l->rows);
	matmul(l, &l->down[layer][s], &l->mid[s], &l->out, l->dim, l->hidden[s], l->rows);
	if (l->net.n == 1 || l->mode != SHARDED) {
		l->compute_us += time_us() - t0;
		return;
	}
	int n = l->rows * l->dim;
	must(l->be->buffer_read_f32(l->be, &l->out, l->partial, n), l, "reading partial");
	uint64_t t1 = time_us();
	l->compute_us += t1 - t0;
	all_reduce(l, l->partial, n);
	l->exchange_us += time_us() - t1;
	must(l->be->buffer_write_f32(l->be, &l->incoming, l->partial, n), l, "writing sum");
}

static void synchronize_nodes(node *l) {
	float token = 0;
	all_reduce(l, &token, 1);
}

static void run_layers(node *l, int layers) {
	for (int layer = 0; layer < layers; layer++)
		for (int s = 0; s < STAGES; s++)
			run_stage(l, layer, s);
}

static void run_head(node *l) {
	uint64_t t0 = time_us();
	int32_t	 token;
	matmul(l, &l->head, &l->x, &l->logits, l->vocab, l->dim, l->generate ? l->rows : 1);
	must(l->be->argmax(l->be, &l->logits, l->vocab, &token), l, "argmax");
	uint64_t elapsed = time_us() - t0;
	l->compute_us += elapsed;
	l->head_us += elapsed;
}

static void receive_hidden(node *l, int from, int n) {
	uint64_t t0 = time_us();
	if (!mesh_recv(l->net.fds[from], l->wire_out, (size_t)n * sizeof(wire_float)))
		must(ERR_IO, l, "receiving hidden state");
	for (int i = 0; i < n; i++)
		l->partial[i] = (float)l->wire_out[i];
	must(l->be->buffer_write_f32(l->be, &l->incoming, l->partial, n), l, "writing hidden state");
	l->exchange_us += time_us() - t0;
}

static void send_hidden(node *l, int to, int n) {
	uint64_t t0 = time_us();
	must(l->be->buffer_read_f32(l->be, &l->out, l->partial, n), l, "reading hidden state");
	uint64_t t1 = time_us();
	l->compute_us += t1 - t0;
	for (int i = 0; i < n; i++)
		l->wire_out[i] = (wire_float)l->partial[i];
	mesh_send(l->net.fds[to], l->wire_out, (size_t)n * sizeof(wire_float));
	l->exchange_us += time_us() - t1;
}

static void exchange_tokens(node *l, int peer, bool sending) {
	uint64_t t0 = time_us();
	int32_t *tokens = (int32_t *)l->wire_out;
	size_t	 size	= (size_t)l->rows * sizeof(*tokens) / 2;
	if (sending)
		mesh_send(l->net.fds[peer], tokens, size);
	else if (!mesh_recv(l->net.fds[peer], tokens, size))
		must(ERR_IO, l, "receiving tokens");
	l->exchange_us += time_us() - t0;
}

static int batch_count(const node *l) {
	return l->generate ? l->chunks * l->inflight : l->chunks;
}

static void run_pipeline(node *l) {
	int	 n		 = l->rows * l->dim;
	int	 first	 = (l->head_node + 1) % l->net.n;
	int	 next	 = (l->net.self + 1) % l->net.n;
	int	 previous = (l->net.self + l->net.n - 1) % l->net.n;
	bool alone	 = l->net.n == 1;
	bool is_first = l->net.self == first;
	bool is_head  = l->net.self == l->head_node;
	int	 batches  = batch_count(l);
	for (int batch = 0; batch < batches; batch++) {
		if (!alone && !is_first)
			receive_hidden(l, previous, n);
		if (!alone && is_first && l->generate && batch >= l->inflight)
			exchange_tokens(l, previous, false);
		run_layers(l, l->layers);
		if (is_head && l->generate)
			run_head(l);
		if (!alone && !is_head)
			send_hidden(l, next, n);
		if (!alone && is_head && l->generate)
			exchange_tokens(l, next, true);
	}
	for (int left = 0; !alone && is_first && l->generate && left < l->inflight; left++)
		exchange_tokens(l, previous, false);
	if (is_head && !l->generate)
		run_head(l);
}

static void run_step(node *l) {
	if (l->mode == PIPELINE) {
		run_pipeline(l);
	} else {
		run_layers(l, l->layers);
		run_head(l);
	}
	synchronize_nodes(l);
}

static result run_job(node *l, const job *j) {
	node_load(l, j);
	run_step(l);
	synchronize_nodes(l);
	l->compute_us = l->exchange_us = l->head_us = 0;
	int		 steps = j->mode == PIPELINE ? 1 : j->tokens;
	uint64_t start = time_us();
	for (int t = 0; t < steps; t++)
		run_step(l);
	double seconds = (double)(time_us() - start) / 1e6;
	int	   done	   = j->mode == PIPELINE ? batch_count(l) : j->tokens;
	result r	   = {.rate		   = (double)done * j->rows / seconds,
					  .compute_us  = l->compute_us / (uint64_t)steps,
					  .exchange_us = l->exchange_us / (uint64_t)steps,
					  .head_us	   = l->head_us / (uint64_t)steps,
					  .ffn		   = l->hidden[1],
					  .layers	   = l->layers};
	node_unload(l);
	return r;
}

static void serve(node *l, int port) {
	char err[128];
	int	 listener = rpc_listen(RPC_DEFAULT_BIND, port, err, sizeof(err));
	if (listener < 0) {
		fprintf(stderr, "%s\n", err);
		exit(1);
	}
	printf("worker '%s' on port %d\n", l->spec, port);
	fflush(stdout);
	for (;;) {
		int sender;
		int root = mesh_accept(listener, &sender);
		job j;
		int self;
		if (sender != 0 || !mesh_recv(root, &self, sizeof(self)) || !mesh_recv(root, &j, sizeof(j)) ||
			j.magic != JOB_MAGIC || j.n < 1 || j.n > MESH_MAX_NODES || self < 1 ||
			(j.n > 1 && self >= j.n)) {
			close(root);
			continue;
		}
		l->net = (mesh){.self = j.n == 1 ? 0 : self, .n = j.n};
		if (j.n > 1)
			l->net.fds[0] = root;
		for (int i = 1; i < l->net.self; i++)
			l->net.fds[i] = mesh_dial(j.workers[i], self);
		for (int i = l->net.self + 1; i < j.n; i++) {
			int peer;
			int fd = mesh_accept(listener, &peer);
			if (peer <= self || peer >= j.n)
				exit(1);
			l->net.fds[peer] = fd;
		}
		if (j.mode == PING) {
			ping_echo(root, port);
		} else {
			result r = run_job(l, &j);
			mesh_send(root, &r, sizeof(r));
		}
		mesh_close(&l->net);
		if (j.n == 1)
			close(root);
	}
}

static int dial_job(const char *address, int self, const job *j) {
	int fd = mesh_dial(address, 0);
	mesh_send(fd, &self, sizeof(self));
	mesh_send(fd, j, sizeof(*j));
	return fd;
}

static result receive_result(int fd, const char *address) {
	result r;
	if (!mesh_recv(fd, &r, sizeof(r))) {
		fprintf(stderr, "worker %s disconnected\n", address);
		exit(1);
	}
	return r;
}

static double solo_worker(const char *address, job j) {
	j.n		  = 1;
	j.from[0] = 0;
	j.from[1] = 1;
	int	   fd = dial_job(address, 1, &j);
	double rate = receive_result(fd, address).rate;
	close(fd);
	return rate;
}

static const char *const MODE_NAMES[] = {"sharded", "pipeline"};

static void split_layers(job *j, int n, const double *layer_cost, const double *head_cost) {
	for (int i = 0; i < n; i++)
		j->layers[i] = 1;
	for (int given = n; given < j->depth; given++) {
		int next = 0;
		for (int i = 1; i < n; i++)
			if ((j->layers[i] + 1) * layer_cost[i] + head_cost[i] <
				(j->layers[next] + 1) * layer_cost[next] + head_cost[next])
				next = i;
		j->layers[next]++;
	}
}

static double run_cluster(node *root, job j, char *const *addresses, const double *rates, int n,
						  result *results) {
	double total = 0;
	for (int i = 0; i < n; i++)
		total += rates[i];
	j.n		  = n;
	j.from[0] = 0;
	for (int i = 0; i < n; i++) {
		j.from[i + 1] = i == n - 1 ? 1.0 : j.from[i] + rates[i] / total;
		if (i)
			snprintf(j.workers[i], ADDRESS_MAX, "%s", addresses[i]);
	}
	root->net = (mesh){.n = n};
	for (int i = 1; i < n; i++)
		root->net.fds[i] = dial_job(addresses[i], i, &j);
	results[0] = run_job(root, &j);
	for (int i = 1; i < n; i++)
		results[i] = receive_result(root->net.fds[i], addresses[i]);
	mesh_close(&root->net);
	printf("  %d nodes %s %8.2f tok/s\n", n, MODE_NAMES[j.mode], results[0].rate);
	for (int i = 0; i < n; i++)
		printf("    %-22s layers %2d  ffn %4d  compute %7.2f ms  exchange %7.2f ms\n",
			   i ? addresses[i] : root->spec, results[i].layers, results[i].ffn,
			   results[i].compute_us / 1e3,
			   results[i].exchange_us / 1e3);
	return results[0].rate;
}

static void ping_worker(const char *address, job j) {
	j.n	   = 2;
	j.mode = PING;
	int fd = dial_job(address, 1, &j);
	ping_measure(fd, address);
	close(fd);
}

static void bench_pipeline(job j, node *root, char *const *addresses, const double *rates,
						   int n) {
	j.mode = PIPELINE;
	if (j.generate)
		printf("pipelined generation (batch %d, %d batches in flight per board)\n", j.rows,
			   j.inflight);
	else
		printf("prompt (%d tokens in chunks of %d)\n", j.tokens * j.rows, j.rows);
	for (int k = 1; k <= n; k++) {
		j.head_node = 0;
		for (int i = 1; j.generate && i < k; i++)
			if (rates[i] > rates[j.head_node])
				j.head_node = i;
		double cost[MESH_MAX_NODES], head[MESH_MAX_NODES] = {0};
		result results[MESH_MAX_NODES];
		for (int i = 0; i < k; i++)
			cost[i] = 1.0 / rates[i];
		split_layers(&j, k, cost, head);
		run_cluster(root, j, addresses, rates, k, results);
		if (k == 1)
			continue;
		int batches = j.generate ? j.tokens * j.inflight * k : j.tokens;
		for (int i = 0; i < k; i++) {
			head[i] = (double)results[i].head_us / batches;
			cost[i] = ((double)results[i].compute_us / batches - head[i]) / results[i].layers;
		}
		split_layers(&j, k, cost, head);
		printf("  balanced:\n");
		run_cluster(root, j, addresses, rates, k, results);
	}
}

static void bench(const char *label, job j, node *root, char *const *args, int n,
				  bool sharded) {
	printf("%s (rows=%d)\n", label, j.rows);
	double rates[MESH_MAX_NODES];
	char  *addresses[MESH_MAX_NODES] = {NULL};
	job	   alone					 = j;
	alone.n							 = 1;
	alone.from[1]					 = 1;
	root->net						 = (mesh){.n = 1};
	rates[0]						 = run_job(root, &alone).rate;
	printf("  %-22s solo %8.2f tok/s\n", root->spec, rates[0]);
	double best_solo = rates[0];
	for (int i = 1; i < n; i++) {
		double rate = solo_worker(args[i], j);
		printf("  %-22s solo %8.2f tok/s\n", args[i], rate);
		best_solo = MAX(best_solo, rate);
		int at	  = i;
		for (; at > 1 && rates[at - 1] < rate; at--) {
			rates[at]	  = rates[at - 1];
			addresses[at] = addresses[at - 1];
		}
		rates[at]	  = rate;
		addresses[at] = args[i];
	}
	double best		  = best_solo;
	int	   best_nodes = 1;
	for (int k = 2; sharded && k <= n; k++) {
		result results[MESH_MAX_NODES];
		double rate = run_cluster(root, j, addresses, rates, k, results);
		if (rate <= best)
			continue;
		best	   = rate;
		best_nodes = k;
	}
	if (sharded && best_nodes == 1)
		printf("  best: fastest board alone, %.2f tok/s\n", best);
	else if (sharded)
		printf("  best: %d nodes, %.2f tok/s (%.2fx fastest board)\n", best_nodes, best,
			   best / best_solo);
	if (n > 1)
		bench_pipeline(j, root, addresses, rates, n);
}

static int usage(const char *prog) {
	fprintf(stderr,
			"usage: %s [--spin US] --listen PORT device\n"
			"       %s [--tokens N] [--rows N] [--vocab N] [--width N] [--layers N] [--batch N] [--inflight N] [--spin US] [--decode] [--pipeline] [--ping] device [host:port...]\n",
			prog, prog);
	return 2;
}

int main(int argc, char **argv) {
	job	  j		  = {.magic = JOB_MAGIC, .tokens = 16, .vocab = 262144, .width = 1, .depth = 35, .inflight = 2};
	int	  batch = 1, prefill = 64, port = 0, spin_us = 5000;
	bool  decode_only = false, pipeline_only = false, ping = false;
	char *args[MESH_MAX_NODES];
	int	  n = 0;
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--decode") == 0) {
			decode_only = true;
			continue;
		}
		if (strcmp(argv[i], "--pipeline") == 0) {
			pipeline_only = true;
			continue;
		}
		if (strcmp(argv[i], "--ping") == 0) {
			ping = true;
			continue;
		}
		int *option = strcmp(argv[i], "--tokens") == 0	 ? &j.tokens
					  : strcmp(argv[i], "--rows") == 0	 ? &prefill
					  : strcmp(argv[i], "--vocab") == 0	 ? &j.vocab
					  : strcmp(argv[i], "--listen") == 0 ? &port
					  : strcmp(argv[i], "--spin") == 0	 ? &spin_us
					  : strcmp(argv[i], "--width") == 0	 ? &j.width
					  : strcmp(argv[i], "--layers") == 0 ? &j.depth
					  : strcmp(argv[i], "--batch") == 0	 ? &batch
					  : strcmp(argv[i], "--inflight") == 0 ? &j.inflight
														 : NULL;
		if (option) {
			if (++i >= argc || (*option = atoi(argv[i])) <= 0)
				return usage(argv[0]);
			continue;
		}
		if (argv[i][0] == '-' || n == MESH_MAX_NODES)
			return usage(argv[0]);
		args[n++] = argv[i];
	}
	if (!n || (port && n > 1) || j.depth > MAX_LAYERS)
		return usage(argv[0]);
	config cfg			   = config_defaults();
	cfg.tpool_spin_us	   = spin_us;
	cfg.tpool_done_spin_us = spin_us;
	config_init(&cfg);
	node local = {.spec = args[0]};
	open_device(&local);
	if (port)
		serve(&local, port);

	for (int i = 1; ping && i < n; i++)
		ping_worker(args[i], j);
	if (ping)
		return 0;

	j.rows	   = batch;
	j.generate = 1;
	bench("decode", j, &local, args, n, !pipeline_only);
	if (!decode_only) {
		j.rows	   = prefill;
		j.generate = 0;
		bench("prefill", j, &local, args, n, !pipeline_only);
	}
	backend_destroy(local.be);
	return 0;
}
