#ifndef BENCH_MASTER_ONLY
#include "backend/backend.h"
#include "common.h"
#include "config.h"
#include "net.h"
#include "profile.h"
#include "protocol.h"
#include "worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define STAGES 2
#define UNITS (STAGES + MAX_ACTIVE)
#define WEIGHTS (MAX_LAYERS * UNITS * 2 + 1)
#define Q8_SCALE_F16 0x1400
#define SYNC_ROUNDS 200
#define SYNC_FLOATS 1536
#define CALIBRATION_US 500000

typedef _Float16 wire_float;

typedef enum { SLOT_HEAD = 1, SLOT_STOP = 2 } slot_flag;

typedef struct {
	int32_t epoch, flags;
} slot;

typedef struct {
	const char	  *spec;
	backend		  *be;
	int			   fds[MAX_NODES];
	int			   self, n;
	bool		   busy;
	const command *cmd;
	int			   group_first, group_size;
	int			   position, layers, hidden[STAGES], vocab, head_rows;
	bool		   has_head;
	buffer		   up[MAX_LAYERS][UNITS], down[MAX_LAYERS][UNITS], mid[STAGES], head;
	buffer		   x, out, incoming, logits;
	float		  *partial;
	wire_float	  *wire_out;
	void		  *wire_in[MAX_NODES];
	uint8_t		  *borrowed[WEIGHTS];
	int			   n_borrowed;
	uint64_t	   compute_us, finished;
	uint32_t	   step;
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

static int hidden_floats(const node *l) {
	return l->cmd->rows * l->cmd->dim;
}

static int stage_start(const command *c, int position) {
	while (position > 0 && c->stage[position - 1] == c->stage[position])
		position--;
	return position;
}

static bool shares_layers(const node *l) {
	int op = l->cmd->op;
	return op != OP_RELAY && op != OP_HUB && op != OP_SHORTLIST && l->group_size > 1;
}

static bool in_last_stage(const node *l) {
	return l->cmd->stage[l->position] == l->cmd->stage[l->cmd->k - 1];
}

static int stage_units(const command *c, int s) {
	return s && c->experts ? c->active + 1 : 1;
}

static int held_units(const node *l, int s) {
	bool remote_attention = l->cmd->op == OP_HUB && !s && l->position;
	return remote_attention ? 0 : stage_units(l->cmd, s);
}

static void node_load(node *l) {
	const command *c	   = l->cmd;
	bool		   sharded = shares_layers(l);
	bool		   own_head	  = c->op == OP_HUB || c->op == OP_SHORTLIST;
	bool		   split_head = sharded || own_head || c->op == OP_RELAY;
	double		   from		  = c->from[l->position];
	double		   to		  = c->to[l->position];
	size_t		   floats	  = (size_t)hidden_floats(l);
	const int	   full[STAGES] = {c->attention, c->ffn};
	l->layers	 = c->layers[l->position];
	l->head_rows = c->decode ? c->rows : 1;
	l->has_head	 = own_head || c->op == OP_RELAY || c->op == OP_SHARDED || in_last_stage(l);
	for (int s = 0; s < STAGES; s++) {
		int	 units	 = stage_units(c, s);
		bool sliced	 = sharded && units == 1;
		l->hidden[s] = sliced ? slice(full[s], from, to) : full[s] / units;
		if (!l->hidden[s])
			must(ERR_INVALID_ARG, l, "holding a shard on this slow device");
		for (int layer = 0; layer < l->layers; layer++) {
			for (int unit = s; unit < s + held_units(l, s); unit++) {
				alloc_weight(l, l->hidden[s], c->dim, &l->up[layer][unit]);
				alloc_weight(l, c->dim, l->hidden[s], &l->down[layer][unit]);
			}
		}
		alloc_floats(l, (size_t)c->rows * l->hidden[s], &l->mid[s]);
	}
	if (l->has_head) {
		double head_from = own_head ? c->head_from[l->position] : from;
		double head_to	 = own_head ? c->head_to[l->position] : to;
		l->vocab		 = split_head ? slice(c->vocab, head_from, head_to) : c->vocab;
		if (c->op == OP_SHORTLIST && !l->position)
			l->vocab = c->shortlist;
		if (!l->vocab)
			must(ERR_INVALID_ARG, l, "holding a shard on this slow device");
		alloc_weight(l, l->vocab, c->dim, &l->head);
		alloc_floats(l, (size_t)l->head_rows * l->vocab, &l->logits);
	}
	alloc_floats(l, floats, &l->x);
	alloc_floats(l, floats, &l->out);
	alloc_floats(l, floats, &l->incoming);

	l->partial = xmalloc(floats * sizeof(float));
	for (size_t i = 0; i < floats; i++)
		l->partial[i] = (float)(i % 17) / 8.0f - 1.0f;
	must(l->be->buffer_write_f32(l->be, &l->x, l->partial, (int)floats), l, "writing input");
	l->wire_out = xmalloc(floats * sizeof(wire_float));
	for (int i = 0; i < c->k; i++)
		l->wire_in[i] = xmalloc(floats * sizeof(wire_float));
}

static void node_unload(node *l) {
	for (int s = 0; s < STAGES; s++) {
		for (int layer = 0; layer < l->layers; layer++) {
			for (int unit = s; unit < s + held_units(l, s); unit++) {
				buffer_release(&l->up[layer][unit]);
				buffer_release(&l->down[layer][unit]);
			}
		}
		buffer_release(&l->mid[s]);
	}
	if (l->has_head) {
		buffer_release(&l->head);
		buffer_release(&l->logits);
	}
	buffer_release(&l->x);
	buffer_release(&l->out);
	buffer_release(&l->incoming);
	xfree(l->partial);
	xfree(l->wire_out);
	for (int i = 0; i < l->cmd->k; i++)
		xfree(l->wire_in[i]);
	for (int i = 0; i < l->n_borrowed; i++)
		xfree(l->borrowed[i]);
	l->n_borrowed = 0;
}

static int peer_fd(const node *l, int position) {
	return l->fds[l->cmd->order[position]];
}

static void peer_send(const node *l, int position, const void *data, size_t size) {
	if (!net_send(peer_fd(l, position), data, size))
		must(ERR_IO, l, "sending to peer");
}

static void peer_recv(const node *l, int position, void *data, size_t size) {
	bool (*receive)(int, void *, size_t) = l->busy ? net_recv_spin : net_recv;
	if (!receive(peer_fd(l, position), data, size))
		must(ERR_IO, l, "receiving from peer");
}

static void exchange_peers(node *l, int first, int members, const void *out, size_t size) {
	int fds[MAX_NODES];
	int count = 0;
	for (int p = first; p < first + members; p++)
		if (p != l->position)
			fds[count++] = peer_fd(l, p);
	if (!net_exchange(fds, count, out, l->wire_in, size))
		must(ERR_IO, l, "exchanging with peers");
}

static void all_reduce(node *l, int first, int members, float *values, int n) {
	if (members == 1)
		return;
	for (int i = 0; i < n; i++)
		l->wire_out[i] = (wire_float)values[i];
	exchange_peers(l, first, members, l->wire_out, (size_t)n * sizeof(wire_float));
	for (int p = 0; p < members - 1; p++) {
		const wire_float *peer = l->wire_in[p];
		for (int i = 0; i < n; i++)
			values[i] += (float)peer[i];
	}
}

static void matmul(node *l, const buffer *w, const buffer *x, buffer *y, int n, int k, int rows) {
	status_code st = rows == 1
						 ? l->be->matmul(l->be, w, GGML_TYPE_Q8_0, x, y, n, k)
						 : l->be->matmul_batch(l->be, w, GGML_TYPE_Q8_0, x, y, n, k, rows);
	must(st, l, "matmul");
}

static int owned_units(const node *l, int layer) {
	const command *c	 = l->cmd;
	int			   units = c->active + 1;
	if (!shares_layers(l) && c->op != OP_HUB)
		return units;
	int owned = 0;
	for (int unit = 0; unit < units; unit++) {
		uint32_t mixed = (l->step * 2654435761u) ^ ((uint32_t)(layer * MAX_ACTIVE + unit) * 2246822519u);
		mixed ^= mixed >> 15;
		mixed *= 2654435761u;
		double point = ((mixed >> 8) % (uint32_t)c->experts + 0.5) / c->experts;
		owned += point >= c->from[l->position] && point < c->to[l->position];
	}
	return owned;
}

static void run_stage(node *l, int layer, int s) {
	const command *c	  = l->cmd;
	bool		   reduce = shares_layers(l);
	int			   n	  = hidden_floats(l);
	uint64_t	   start  = time_us();
	int			   times  = stage_units(c, s) > 1 ? owned_units(l, layer) : 1;
	for (int unit = s; unit < s + times; unit++) {
		matmul(l, &l->up[layer][unit], &l->x, &l->mid[s], l->hidden[s], c->dim, c->rows);
		matmul(l, &l->down[layer][unit], &l->mid[s], &l->out, c->dim, l->hidden[s], c->rows);
	}
	if (reduce)
		must(l->be->buffer_read_f32(l->be, &l->out, l->partial, n), l, "reading partial");
	l->compute_us += time_us() - start;
	if (!reduce)
		return;
	all_reduce(l, l->group_first, l->group_size, l->partial, n);
	must(l->be->buffer_write_f32(l->be, &l->incoming, l->partial, n), l, "writing sum");
}

static void run_layers(node *l) {
	l->step++;
	for (int layer = 0; layer < l->layers; layer++)
		for (int s = 0; s < STAGES; s++)
			run_stage(l, layer, s);
}

static void run_head(node *l) {
	const command *c	 = l->cmd;
	uint64_t	   start = time_us();
	int32_t		   token;
	matmul(l, &l->head, &l->x, &l->logits, l->vocab, c->dim, l->head_rows);
	must(l->be->argmax(l->be, &l->logits, l->vocab, &token), l, "argmax");
	l->compute_us += time_us() - start;
	float candidate[2] = {(float)token, 0};
	all_reduce(l, l->group_first, l->group_size, candidate, 2);
}

static void send_hidden(node *l, int position) {
	int		 n	   = hidden_floats(l);
	uint64_t start = time_us();
	must(l->be->buffer_read_f32(l->be, &l->out, l->partial, n), l, "reading hidden state");
	l->compute_us += time_us() - start;
	for (int i = 0; i < n; i++)
		l->wire_out[i] = (wire_float)l->partial[i];
	peer_send(l, position, l->wire_out, (size_t)n * sizeof(wire_float));
}

static void receive_hidden(node *l, int position) {
	int n = hidden_floats(l);
	peer_recv(l, position, l->wire_out, (size_t)n * sizeof(wire_float));
	for (int i = 0; i < n; i++)
		l->partial[i] = (float)l->wire_out[i];
	must(l->be->buffer_write_f32(l->be, &l->incoming, l->partial, n), l, "writing hidden state");
}

static void run_local(node *l) {
	for (int i = 0; i < l->cmd->slots; i++) {
		run_layers(l);
		if (l->cmd->decode || i == l->cmd->slots - 1)
			run_head(l);
	}
	l->finished = time_us();
}

static void run_relay(node *l) {
	int last = l->cmd->k - 1;
	for (int i = 0; i < l->cmd->slots; i++) {
		if (l->position > 0 && l->layers && l->cmd->layers[l->position - 1])
			receive_hidden(l, l->position - 1);
		run_layers(l);
		if (l->position < last) {
			if (l->layers && l->cmd->layers[l->position + 1])
				send_hidden(l, l->position + 1);
			receive_hidden(l, last);
		}
		for (int p = 0; l->position == last && p < last; p++)
			send_hidden(l, p);
		run_head(l);
	}
	l->finished = time_us();
}

static bool guess_hit(int token, int accept) {
	return (int)((((uint32_t)token * 2654435761u) >> 16) % 100) < accept;
}

static void share_with_group(const node *l, const void *data, size_t size) {
	for (int p = l->group_first + 1; p < l->group_first + l->group_size; p++)
		peer_send(l, p, data, size);
}

static void assist_ring(node *l) {
	for (;;) {
		slot current;
		peer_recv(l, l->group_first, &current, sizeof(current));
		if (current.flags & SLOT_STOP)
			break;
		if (l->cmd->stage[l->position] > 0)
			receive_hidden(l, l->group_first);
		run_layers(l);
		if (in_last_stage(l) && (current.flags & SLOT_HEAD))
			run_head(l);
	}
	l->finished = time_us();
}

static void lead_ring(node *l) {
	const command *c	= l->cmd;
	int			   last = stage_start(c, c->k - 1);
	int			   next_stage = l->group_size;
	int			   done = 0, pending = 0, flying = 0, epoch = 0;
	while (done < c->slots) {
		while (flying < c->window && done + pending < c->slots &&
			   !(pending && net_readable(peer_fd(l, last)))) {
			bool wants_head = c->decode || done + pending == c->slots - 1;
			slot next		= {.epoch = epoch, .flags = wants_head ? SLOT_HEAD : 0};
			share_with_group(l, &next, sizeof(next));
			run_layers(l);
			peer_send(l, next_stage, &next, sizeof(next));
			send_hidden(l, next_stage);
			pending++;
			flying++;
		}
		slot verdict;
		peer_recv(l, last, &verdict, sizeof(verdict));
		flying--;
		if (verdict.epoch != epoch)
			continue;
		pending--;
		done++;
		if (guess_hit(done, c->accept))
			continue;
		epoch++;
		pending = 0;
	}
	l->finished = time_us();
	slot stop = {.flags = SLOT_STOP};
	share_with_group(l, &stop, sizeof(stop));
	peer_send(l, next_stage, &stop, sizeof(stop));
	do
		peer_recv(l, last, &stop, sizeof(stop));
	while (!(stop.flags & SLOT_STOP));
}

static void follow_ring(node *l) {
	int	 previous = stage_start(l->cmd, l->position - 1);
	int	 next	  = (l->position + l->group_size) % l->cmd->k;
	bool is_last  = in_last_stage(l);
	for (;;) {
		slot current;
		peer_recv(l, previous, &current, sizeof(current));
		share_with_group(l, &current, sizeof(current));
		if (current.flags & SLOT_STOP) {
			peer_send(l, next, &current, sizeof(current));
			break;
		}
		receive_hidden(l, previous);
		share_with_group(l, l->wire_out, (size_t)hidden_floats(l) * sizeof(wire_float));
		run_layers(l);
		if (is_last && (current.flags & SLOT_HEAD))
			run_head(l);
		peer_send(l, next, &current, sizeof(current));
		if (!is_last)
			send_hidden(l, next);
	}
	l->finished = time_us();
}

static void lead_shortlist(node *l) {
	const command *c	   = l->cmd;
	int			   done	   = 0;
	bool		   pending = false;
	slot		   message = {0};
	while (done < c->slots) {
		run_layers(l);
		run_head(l);
		if (pending) {
			for (int p = 1; p < c->k; p++)
				peer_recv(l, p, &message, sizeof(message));
			pending = false;
			done++;
			if (done == c->slots || !guess_hit(done, c->accept))
				continue;
		}
		for (int p = 1; p < c->k; p++) {
			peer_send(l, p, &message, sizeof(message));
			send_hidden(l, p);
		}
		pending = true;
	}
	l->finished	  = time_us();
	message.flags = SLOT_STOP;
	for (int p = 1; p < c->k; p++)
		peer_send(l, p, &message, sizeof(message));
}

static void verify_shortlist(node *l) {
	for (;;) {
		slot message;
		peer_recv(l, 0, &message, sizeof(message));
		if (message.flags & SLOT_STOP)
			break;
		receive_hidden(l, 0);
		run_head(l);
		peer_send(l, 0, &message, sizeof(message));
	}
	l->finished = time_us();
}

static void broadcast_hidden(node *l) {
	if (l->position) {
		receive_hidden(l, 0);
		return;
	}
	for (int p = 1; p < l->cmd->k; p++)
		send_hidden(l, p);
}

static void gather_hidden(node *l) {
	if (l->position) {
		send_hidden(l, 0);
		return;
	}
	for (int p = 1; p < l->cmd->k; p++)
		receive_hidden(l, p);
}

static void run_hub(node *l) {
	for (int i = 0; i < l->cmd->slots; i++) {
		for (int layer = 0; layer < l->layers; layer++) {
			l->step++;
			if (!l->position)
				run_stage(l, layer, 0);
			broadcast_hidden(l);
			run_stage(l, layer, 1);
			gather_hidden(l);
		}
		broadcast_hidden(l);
		run_head(l);
	}
	l->finished = time_us();
}

static void run_strategy(node *l) {
	if (l->cmd->op == OP_HUB)
		run_hub(l);
	else if (l->cmd->op == OP_SHORTLIST && !l->position)
		lead_shortlist(l);
	else if (l->cmd->op == OP_SHORTLIST)
		verify_shortlist(l);
	else if (l->cmd->k == 1 || l->cmd->op == OP_SHARDED)
		run_local(l);
	else if (l->cmd->op == OP_RELAY)
		run_relay(l);
	else if (l->position != l->group_first)
		assist_ring(l);
	else if (l->position == 0)
		lead_ring(l);
	else
		follow_ring(l);
}

static report measure_sync(node *l) {
	float values[SYNC_FLOATS] = {0};
	l->wire_out				  = xmalloc(sizeof(values));
	for (int i = 0; i < l->cmd->k; i++)
		l->wire_in[i] = xmalloc(sizeof(values));
	all_reduce(l, 0, l->cmd->k, values, SYNC_FLOATS);
	uint64_t start = time_us();
	for (int i = 0; i < SYNC_ROUNDS; i++)
		all_reduce(l, 0, l->cmd->k, values, SYNC_FLOATS);
	report r = {.sync_us = (float)(time_us() - start) / SYNC_ROUNDS};
	xfree(l->wire_out);
	for (int i = 0; i < l->cmd->k; i++)
		xfree(l->wire_in[i]);
	return r;
}

static float average_us(node *l, void (*work)(node *)) {
	work(l);
	uint64_t start = time_us(), elapsed = 0;
	int		 rounds = 0;
	while (elapsed < CALIBRATION_US) {
		work(l);
		rounds++;
		elapsed = time_us() - start;
	}
	return (float)elapsed / rounds;
}

static report calibrate(node *l) {
	return (report){.layer_us = average_us(l, run_layers) / l->layers,
					.head_us  = average_us(l, run_head)};
}

static report measure_run(node *l) {
	if (l->cmd->op != OP_HUB)
		run_layers(l);
	if (l->has_head)
		run_head(l);
	float token = 0;
	all_reduce(l, 0, l->cmd->k, &token, 1);
	l->compute_us  = 0;
	uint64_t start = time_us();
	run_strategy(l);
	double elapsed = (double)(l->finished - start);
	return (report){.seconds = (float)(elapsed / 1e6),
					.busy	 = (float)((double)l->compute_us / elapsed)};
}

static report execute(node *l, const command *c) {
	l->cmd	= c;
	l->step = 0;
	for (int p = 0; p < c->k; p++)
		if (c->order[p] == l->self)
			l->position = p;
	bool ring	   = c->op == OP_RING;
	l->group_first = ring ? stage_start(c, l->position) : 0;
	l->group_size  = ring ? 0 : c->k;
	for (int p = l->group_first; ring && p < c->k && c->stage[p] == c->stage[l->position]; p++)
		l->group_size++;
	if (c->op == OP_SHORTLIST) {
		l->group_first = l->position ? 1 : 0;
		l->group_size  = l->position ? c->k - 1 : 1;
	}
	if (c->op == OP_SYNC)
		return measure_sync(l);
	node_load(l);
	report r = c->op == OP_CALIBRATE ? calibrate(l) : measure_run(l);
	node_unload(l);
	return r;
}

static void join_mesh(node *l, const setup *s, int listener) {
	l->self = s->self;
	l->n	= s->n;
	l->busy = s->busy;
	for (int i = 0; i < l->self; i++) {
		l->fds[i]	 = net_dial(s->addresses[i]);
		int32_t self = l->self;
		if (!net_send(l->fds[i], &self, sizeof(self)))
			must(ERR_IO, l, "greeting peer");
	}
	for (int i = l->self + 1; i < l->n; i++) {
		int		fd = net_accept(listener);
		int32_t peer;
		if (!net_recv(fd, &peer, sizeof(peer)) || peer <= l->self || peer >= l->n)
			must(ERR_IO, l, "accepting peer");
		l->fds[peer] = fd;
	}
}

static void leave_mesh(node *l) {
	for (int i = 0; i < l->n; i++)
		if (i != l->self)
			close(l->fds[i]);
}

void worker_serve(const char *device, int port, int spin_us) {
	config cfg			   = config_defaults();
	cfg.tpool_spin_us	   = spin_us;
	cfg.tpool_done_spin_us = spin_us;
	config_init(&cfg);
	static node local;
	static setup s;
	local.spec = device;
	open_device(&local);
	int listener = net_listen(port);
	printf("worker '%s' on port %d\n", device, port);
	fflush(stdout);
	for (;;) {
		int control = net_accept(listener);
		if (!net_recv(control, &s, sizeof(s)) || s.magic != SETUP_MAGIC || s.n < 1 ||
			s.n > MAX_NODES || s.self < 0 || s.self >= s.n) {
			close(control);
			continue;
		}
		join_mesh(&local, &s, listener);
		command c;
		while (net_recv(control, &c, sizeof(c))) {
			report r = execute(&local, &c);
			if (!net_send(control, &r, sizeof(r)))
				break;
		}
		leave_mesh(&local);
		close(control);
	}
}
#endif
