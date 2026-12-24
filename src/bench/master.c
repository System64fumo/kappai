#include "master.h"
#include "net.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CALIBRATION_LAYERS 4
#define REBALANCE_STEPS 4

static const int ACCEPT_SWEEP[] = {50, 75, 90};
#define ACCEPT_COUNT (int)(sizeof(ACCEPT_SWEEP) / sizeof(ACCEPT_SWEEP[0]))

static const int HIT_SWEEP[] = {75, 90, 98};
#define HIT_COUNT (int)(sizeof(HIT_SWEEP) / sizeof(HIT_SWEEP[0]))

typedef struct {
	const options *o;
	char *const	  *addresses;
	int			   fds[MAX_NODES];
	int			   n;
} cluster;

typedef struct {
	double layer[MAX_NODES], head[MAX_NODES];
} costs;

typedef struct {
	int rows, decode, slots;
} workload;

typedef struct {
	double rate, busy[MAX_NODES];
} outcome;

static command base_command(const cluster *cl, operation op, int k, workload w) {
	const options *o = cl->o;
	command		   c = {.op		   = op,
						.k		   = k,
						.depth	   = o->layers,
						.rows	   = w.rows,
						.slots	   = w.slots,
						.window	   = 1,
						.accept	   = 100,
						.decode	   = w.decode,
						.dim	   = o->dim,
						.attention = o->attention,
						.ffn	   = o->experts ? o->ffn * (o->active + 1) : o->ffn,
						.active	   = o->active,
						.vocab	   = o->vocab};
	for (int i = 0; i < k; i++) {
		c.order[i]	= i;
		c.stage[i]	= i;
		c.layers[i] = o->layers;
		c.from[i]	= (float)i / (float)k;
		c.to[i]		= (float)(i + 1) / (float)k;
	}
	return c;
}

static void dispatch(const cluster *cl, const command *c, report *reports) {
	for (int p = 0; p < c->k; p++)
		if (!net_send(cl->fds[c->order[p]], c, sizeof(*c))) {
			fprintf(stderr, "lost worker %s\n", cl->addresses[c->order[p]]);
			exit(1);
		}
	for (int p = 0; p < c->k; p++)
		if (!net_recv(cl->fds[c->order[p]], &reports[p], sizeof(reports[p]))) {
			fprintf(stderr, "lost worker %s\n", cl->addresses[c->order[p]]);
			exit(1);
		}
}

static outcome measure(const cluster *cl, const command *c) {
	report reports[MAX_NODES];
	dispatch(cl, c, reports);
	outcome result = {.rate = (double)c->slots * c->rows / reports[0].seconds};
	for (int p = 0; p < c->k; p++)
		result.busy[p] = reports[p].busy;
	return result;
}

static int layers_to_move(const command *c, const outcome *result, int *from, int *to) {
	*from = *to = 0;
	for (int p = 1; p < c->k; p++) {
		*from = result->busy[p] > result->busy[*from] ? p : *from;
		*to	  = result->busy[p] < result->busy[*to] ? p : *to;
	}
	if (*from == *to || c->layers[*from] == 1)
		return 0;
	double gap	= 1 - result->busy[*to] / result->busy[*from];
	int	   move = (int)(c->layers[*from] * gap / 2 + 0.5);
	return move < c->layers[*from] ? move : c->layers[*from] - 1;
}

static outcome measure_balanced(const cluster *cl, command *c) {
	outcome best = measure(cl, c);
	int		from, to;
	int		move = layers_to_move(c, &best, &from, &to);
	for (int step = 0; step < REBALANCE_STEPS && move; step++) {
		command next = *c;
		next.layers[from] -= move;
		next.layers[to] += move;
		outcome trial = measure(cl, &next);
		if (trial.rate <= best.rate) {
			move /= 2;
			continue;
		}
		*c	 = next;
		best = trial;
		move = layers_to_move(c, &best, &from, &to);
	}
	return best;
}

static costs calibrate(const cluster *cl, workload w) {
	costs result;
	for (int i = 0; i < cl->n; i++) {
		command c	= base_command(cl, OP_CALIBRATE, 1, w);
		c.order[0]	= i;
		c.layers[0] = cl->o->layers < CALIBRATION_LAYERS ? cl->o->layers : CALIBRATION_LAYERS;
		report r;
		dispatch(cl, &c, &r);
		result.layer[i] = r.layer_us;
		result.head[i]	= r.head_us;
		printf("  %-22s rows %3d  layer %7.2f ms  head %7.2f ms\n", cl->addresses[i], w.rows,
			   r.layer_us / 1e3, r.head_us / 1e3);
	}
	return result;
}

static double solo(const cluster *cl, int node, workload w) {
	command c  = base_command(cl, OP_RING, 1, w);
	c.order[0] = node;
	return measure(cl, &c).rate;
}

static void rank_fastest(const costs *cost, int n, int *ranked) {
	for (int i = 0; i < n; i++) {
		int at = i;
		for (; at > 0 && cost->layer[ranked[at - 1]] > cost->layer[i]; at--)
			ranked[at] = ranked[at - 1];
		ranked[at] = i;
	}
}

static double stage_cost(const command *c, const costs *cost, int position, int layers) {
	int	   node = c->order[position];
	double head = c->op == OP_RING && c->decode && position == c->k - 1 ? cost->head[node] : 0;
	return layers * cost->layer[node] + head;
}

static void split_layers(command *c, const costs *cost) {
	for (int p = 0; p < c->k; p++)
		c->layers[p] = 1;
	for (int given = c->k; given < c->depth; given++) {
		int next = 0;
		for (int p = 1; p < c->k; p++)
			if (stage_cost(c, cost, p, c->layers[p] + 1) <
				stage_cost(c, cost, next, c->layers[next] + 1))
				next = p;
		c->layers[next]++;
	}
}

static void share_by_speed(command *c, const double *node_cost) {
	double total = 0;
	for (int p = 0; p < c->k; p++)
		total += 1 / node_cost[c->order[p]];
	for (int p = 0; p < c->k; p++) {
		double share = 1 / node_cost[c->order[p]] / total;
		c->from[p]	 = p ? c->to[p - 1] : 0;
		c->to[p]	 = p == c->k - 1 ? 1.0f : (float)(c->from[p] + share);
	}
}

static command plan(const cluster *cl, operation op, int k, const int *ranked, const costs *cost,
					workload w) {
	command c = base_command(cl, op, k, w);
	for (int p = 0; p < k; p++)
		c.order[p] = ranked[k - 1 - p];
	share_by_speed(&c, cost->layer);
	if (op != OP_SHARDED)
		split_layers(&c, cost);
	return c;
}

static command plan_head_assist(const cluster *cl, int k, const int *ranked, const costs *cost,
								workload w) {
	command c = plan(cl, OP_RELAY, k, ranked, cost, w);
	for (int p = 0; p < k; p++)
		c.layers[p] = p == k - 1 ? c.depth : 0;
	share_by_speed(&c, cost->head);
	return c;
}

static command plan_shortlist(const cluster *cl, int k, const int *ranked, const costs *cost,
							  workload w) {
	command c	= base_command(cl, OP_SHORTLIST, k, w);
	c.shortlist = cl->o->shortlist;
	double total = 0;
	for (int p = 1; p < k; p++)
		total += 1 / cost->head[ranked[p]];
	for (int p = 0; p < k; p++) {
		c.order[p]	   = ranked[p];
		c.layers[p]	   = p ? 0 : c.depth;
		c.head_from[p] = p > 1 ? c.head_to[p - 1] : 0;
		c.head_to[p]   = p ? (float)(c.head_from[p] + 1 / cost->head[ranked[p]] / total) : 0;
	}
	c.head_to[k - 1] = 1.0f;
	return c;
}

static double aggregate(const double *rates, const int *ranked, int k) {
	double total = 0;
	for (int i = 0; i < k; i++)
		total += rates[ranked[i]];
	return total;
}

static double fastest(const double *rates, int n) {
	double best = 0;
	for (int i = 0; i < n; i++)
		best = rates[i] > best ? rates[i] : best;
	return best;
}

static void print_outcome(const char *name, const command *c, outcome result, double best,
						  double total) {
	printf("  %-20s %2d nodes %9.2f tok/s  %5.2fx fastest  %4.0f%% of aggregate  busy%%", name,
		   c->k, result.rate, result.rate / best, 100 * result.rate / total);
	for (int p = 0; p < c->k; p++)
		printf("%c%.0f", p ? '/' : ' ', 100 * result.busy[p]);
	printf("  layers");
	for (int p = 0; p < c->k; p++)
		printf("%c%d", p ? '/' : ' ', c->layers[p]);
	printf("\n");
	fflush(stdout);
}

static void report_solo(const cluster *cl, const char *label, const double *rates) {
	for (int i = 0; i < cl->n; i++)
		printf("  %-22s %-14s %9.2f tok/s\n", cl->addresses[i], label, rates[i]);
}

static void bench_decode(const cluster *cl) {
	const options *o	  = cl->o;
	workload	   single = {.rows = 1, .decode = 1, .slots = o->tokens};
	workload	   batch  = {.rows = o->batch, .decode = 1, .slots = o->tokens};
	printf("\ndecode\n");
	costs  single_cost = calibrate(cl, single);
	costs  batch_cost  = calibrate(cl, batch);
	double single_rates[MAX_NODES], batch_rates[MAX_NODES];
	int	   ranked[MAX_NODES];
	for (int i = 0; i < cl->n; i++) {
		single_rates[i] = solo(cl, i, single);
		batch_rates[i]	= solo(cl, i, batch);
	}
	report_solo(cl, "solo", single_rates);
	report_solo(cl, "solo batched", batch_rates);
	rank_fastest(&single_cost, cl->n, ranked);
	for (int k = 2; k <= cl->n; k++) {
		double best	 = fastest(single_rates, cl->n);
		double total = aggregate(single_rates, ranked, k);

		command relay = plan(cl, OP_RELAY, k, ranked, &single_cost, single);
		print_outcome("relay", &relay, measure(cl, &relay), best, total);

		command assist = plan_head_assist(cl, k, ranked, &single_cost, single);
		print_outcome("head assist", &assist, measure(cl, &assist), best, total);

		command sharded = plan(cl, OP_SHARDED, k, ranked, &single_cost, single);
		print_outcome("sharded", &sharded, measure(cl, &sharded), best, total);

		for (int i = 0; o->speculate && i < HIT_COUNT; i++) {
			command shortlist = plan_shortlist(cl, k, ranked, &single_cost, single);
			shortlist.accept  = o->accept ? o->accept : HIT_SWEEP[i];
			char name[32];
			snprintf(name, sizeof(name), "shortlist %d%%", shortlist.accept);
			print_outcome(name, &shortlist, measure(cl, &shortlist), best, total);
			if (o->accept)
				break;
		}

		for (int i = 0; o->speculate && i < ACCEPT_COUNT; i++) {
			command speculative = plan(cl, OP_RING, k, ranked, &single_cost, single);
			speculative.window	= k;
			speculative.accept	= o->accept ? o->accept : ACCEPT_SWEEP[i];
			char name[32];
			snprintf(name, sizeof(name), "speculative %d%%", speculative.accept);
			outcome result = measure_balanced(cl, &speculative);
			print_outcome(name, &speculative, result, best, total);
			if (o->accept)
				break;
		}

		command batched = plan(cl, OP_RING, k, ranked, &batch_cost, batch);
		batched.window	= 2 * k;
		char name[32];
		snprintf(name, sizeof(name), "%d streams ring", o->batch * batched.window);
		outcome result = measure_balanced(cl, &batched);
		print_outcome(name, &batched, result, fastest(batch_rates, cl->n),
					  aggregate(batch_rates, ranked, k));
	}
}

static workload prefill_workload(const options *o, int chunk) {
	return (workload){.rows = chunk, .slots = (o->prompt + chunk - 1) / chunk};
}

static void bench_prefill(const cluster *cl) {
	const options *o = cl->o;
	costs		   cost[MAX_CHUNKS];
	double		   rates[MAX_NODES] = {0};
	int			   ranked[MAX_NODES];
	printf("\nprefill (%d tokens)\n", o->prompt);
	for (int j = 0; j < o->n_chunks; j++) {
		workload w = prefill_workload(o, o->chunks[j]);
		cost[j]	   = calibrate(cl, w);
		for (int i = 0; i < cl->n; i++) {
			double rate = solo(cl, i, w);
			rates[i]	= rate > rates[i] ? rate : rates[i];
		}
	}
	report_solo(cl, "solo", rates);
	rank_fastest(&cost[0], cl->n, ranked);
	double best = fastest(rates, cl->n);
	for (int k = 2; k <= cl->n; k++) {
		double total = aggregate(rates, ranked, k);
		for (int j = 0; j < o->n_chunks; j++) {
			workload w = prefill_workload(o, o->chunks[j]);
			char	 name[32];

			command ring = plan(cl, OP_RING, k, ranked, &cost[j], w);
			ring.window	 = 2 * k;
			snprintf(name, sizeof(name), "ring chunk %d", w.rows);
			outcome result = measure_balanced(cl, &ring);
			print_outcome(name, &ring, result, best, total);

			command sharded = plan(cl, OP_SHARDED, k, ranked, &cost[j], w);
			snprintf(name, sizeof(name), "sharded chunk %d", w.rows);
			print_outcome(name, &sharded, measure(cl, &sharded), best, total);
		}
	}
}

typedef struct {
	int	   first, size, layers, capacity;
	double layer_us, head_us;
} group;

static double q8_megabytes(double values) {
	return values * 34 / 32 / (1024 * 1024);
}

static group make_group(const costs *cost, const int *nodes, int first, int size,
						double sync_us) {
	double layer_speed = 0, head_speed = 0;
	for (int i = first; i < first + size; i++) {
		layer_speed += 1 / cost->layer[nodes[i]];
		head_speed += 1 / cost->head[nodes[i]];
	}
	double sync = size > 1 ? sync_us : 0;
	return (group){.first	 = first,
				   .size	 = size,
				   .layer_us = 1 / layer_speed + 2 * sync,
				   .head_us	 = 1 / head_speed + sync};
}

static double layer_megabytes(const options *o) {
	double ffn = o->experts ? (double)o->ffn * (o->experts + 1) : o->ffn;
	return q8_megabytes(2.0 * o->dim * (o->attention + ffn));
}

static double head_megabytes(const options *o, bool holds_head) {
	return holds_head ? q8_megabytes((double)o->vocab * o->dim) : 0;
}

static int group_capacity(const cluster *cl, const int *nodes, const group *g, bool holds_head) {
	const options *o	  = cl->o;
	double		   pooled = 0;
	for (int i = g->first; i < g->first + g->size; i++) {
		if (!o->memory[nodes[i]])
			return o->layers;
		pooled += o->memory[nodes[i]];
	}
	double room = pooled - head_megabytes(o, holds_head);
	if (room < 0)
		return 0;
	int fits = (int)(room / layer_megabytes(o));
	return fits < o->layers ? fits : o->layers;
}

static void fill_shares(int n, const double *weight, const double *cap, double *shares) {
	bool capped[MAX_NODES] = {false};
	for (bool changed = true; changed;) {
		double unassigned = 1, total = 0;
		for (int i = 0; i < n; i++) {
			if (capped[i])
				unassigned -= shares[i];
			else
				total += weight[i];
		}
		changed = false;
		for (int i = 0; i < n; i++) {
			if (capped[i])
				continue;
			shares[i] = unassigned * weight[i] / total;
			if (shares[i] <= cap[i])
				continue;
			shares[i] = cap[i];
			capped[i] = true;
			changed	  = true;
		}
	}
}

static void group_shares(const cluster *cl, const costs *cost, const int *nodes, const group *g,
						 bool holds_head, double *shares) {
	const options *o	= cl->o;
	double		   need = g->layers * layer_megabytes(o) + head_megabytes(o, holds_head);
	double		   weight[MAX_NODES], cap[MAX_NODES];
	for (int m = 0; m < g->size; m++) {
		int node  = nodes[g->first + m];
		weight[m] = 1 / cost->layer[node];
		cap[m]	  = o->memory[node] ? o->memory[node] / need : 1;
	}
	fill_shares(g->size, weight, cap, shares);
}

static double group_time(const group *g, bool holds_head, int layers) {
	return layers * g->layer_us + (holds_head ? g->head_us : 0);
}

static bool allocate_layers(group *groups, int count, int depth, bool fill) {
	for (int i = 0; i < count; i++) {
		groups[i].layers = 1;
		if (groups[i].capacity < 1)
			return false;
	}
	for (int given = count; given < depth; given++) {
		int next = -1;
		for (int i = 0; i < count; i++) {
			if (groups[i].layers >= groups[i].capacity)
				continue;
			if (next < 0 || fill ||
				group_time(&groups[i], i == count - 1, groups[i].layers + 1) <
					group_time(&groups[next], next == count - 1, groups[next].layers + 1))
				next = i;
		}
		if (next < 0)
			return false;
		groups[next].layers++;
	}
	return count <= depth;
}

static int split_groups(const costs *cost, const int *nodes, int k, int cuts, double sync_us,
						group *groups) {
	int count = 0;
	for (int first = 0, i = 0; i < k; i++) {
		if (i < k - 1 && !(cuts & (1 << i)))
			continue;
		group made = make_group(cost, nodes, first, i - first + 1, sync_us);
		int	  at   = count++;
		for (; at > 0 && groups[at - 1].layer_us < made.layer_us; at--)
			groups[at] = groups[at - 1];
		groups[at] = made;
		first	   = i + 1;
	}
	return count;
}

static command layout_command(const cluster *cl, const costs *cost, const int *nodes, int k,
							  const group *groups, int count, workload w) {
	command c = base_command(cl, count > 1 ? OP_RING : OP_SHARDED, k, w);
	for (int i = 0, p = 0; i < count; i++) {
		double shares[MAX_NODES];
		double from = 0;
		group_shares(cl, cost, nodes, &groups[i], i == count - 1, shares);
		for (int m = 0; m < groups[i].size; m++, p++) {
			c.order[p]	= nodes[groups[i].first + m];
			c.stage[p]	= i;
			c.layers[p] = groups[i].layers;
			c.from[p]	= (float)from;
			from += shares[m];
			c.to[p] = m == groups[i].size - 1 ? 1.0f : (float)from;
		}
	}
	return c;
}

typedef struct {
	double fastest, rate;
	char   name[128];
} leader;

static void try_layout(const cluster *cl, const command *c, const char *name, double total,
					   leader *best) {
	outcome result = measure(cl, c);
	print_outcome(name, c, result, best->fastest, total);
	if (result.rate <= best->rate)
		return;
	best->rate = result.rate;
	snprintf(best->name, sizeof(best->name), "%s on %d nodes, %.2f tok/s", name, c->k,
			 result.rate);
}

static bool plan_hub(const cluster *cl, const costs *cost, const int *ranked, int k, bool fill,
					 workload w, command *c) {
	const options *o			= cl->o;
	double		   attention_mb = o->layers * q8_megabytes(2.0 * o->dim * o->attention);
	double		   experts_mb =
		o->layers * q8_megabytes(2.0 * o->dim * o->ffn * (o->experts + 1));
	*c		   = base_command(cl, OP_HUB, k, w);
	c->experts = o->experts;
	for (int p = 0; p < k; p++)
		c->order[p] = ranked[p];
	share_by_speed(c, cost->head);
	double weight[MAX_NODES], cap[MAX_NODES], shares[MAX_NODES], room_left = 0;
	for (int p = 0; p < k; p++) {
		int node		= ranked[p];
		c->head_from[p] = c->from[p];
		c->head_to[p]	= c->to[p];
		double used		= head_megabytes(o, true) * (c->to[p] - c->from[p]) + (p ? 0 : attention_mb);
		double room		= o->memory[node] ? (o->memory[node] - used) / experts_mb : 1;
		if (room < 0)
			return false;
		weight[p] = 1 / cost->layer[node];
		cap[p]	  = room;
		room_left += room;
	}
	if (room_left < 1)
		return false;
	if (!fill)
		fill_shares(k, weight, cap, shares);
	double from = 0;
	for (int p = 0; p < k; p++) {
		if (fill)
			shares[p] = cap[p] < 1 - from ? cap[p] : 1 - from;
		c->from[p] = (float)from;
		from += shares[p];
		c->to[p] = p == k - 1 ? 1.0f : (float)from;
	}
	return true;
}

static void search_hubs(const cluster *cl, const costs *cost, const int *ranked,
						const double *rates, workload w, leader *best) {
	for (int k = 1; k <= cl->n; k++)
		for (int fill = 0; fill < 2; fill++) {
			command c;
			if (!plan_hub(cl, cost, ranked, k, fill, w, &c))
				continue;
			try_layout(cl, &c, fill ? "hub fill" : "hub speed", aggregate(rates, ranked, k), best);
			printf("    experts%%");
			for (int p = 0; p < k; p++)
				printf(" %.0f", 100 * (c.to[p] - c.from[p]));
			printf("\n");
		}
}

static void search_layouts(const cluster *cl, workload w, bool fill, double sync_us) {
	costs cost = calibrate(cl, w);
	int	  ranked[MAX_NODES];
	rank_fastest(&cost, cl->n, ranked);
	double rates[MAX_NODES];
	for (int i = 0; i < cl->n; i++) {
		group alone = make_group(&cost, ranked, i, 1, 0);
		int	  node	= ranked[i];
		rates[node] = group_capacity(cl, ranked, &alone, true) >= cl->o->layers
						  ? solo(cl, node, w)
						  : 1e6 * w.rows / (cl->o->layers * cost.layer[node] + cost.head[node]);
	}
	report_solo(cl, "solo or estimate", rates);
	leader best = {.fastest = fastest(rates, cl->n), .name = "nothing fits"};
	for (int k = 1; k <= cl->n; k++)
		for (int cuts = 0; cuts < 1 << (k - 1); cuts++) {
			group groups[MAX_NODES];
			int	  count = split_groups(&cost, ranked, k, cuts, sync_us, groups);
			for (int i = 0; i < count; i++)
				groups[i].capacity = group_capacity(cl, ranked, &groups[i], i == count - 1);
			if (!allocate_layers(groups, count, cl->o->layers, fill))
				continue;
			command c = layout_command(cl, &cost, ranked, k, groups, count, w);
			c.window  = fill ? 1 : 2 * count;
			char   name[64];
			size_t used = (size_t)snprintf(name, sizeof(name), "groups");
			for (int i = 0; i < count && used < sizeof(name); i++)
				used += (size_t)snprintf(name + used, sizeof(name) - used, "%c%d",
										 i ? '+' : ' ', groups[i].size);
			double total = aggregate(rates, ranked, k);
			try_layout(cl, &c, name, total, &best);
			if (!cl->o->experts || !fill || count == k)
				continue;
			c.experts = cl->o->experts;
			snprintf(name + used, sizeof(name) - used, " experts");
			try_layout(cl, &c, name, total, &best);
		}
	if (cl->o->experts && fill)
		search_hubs(cl, &cost, ranked, rates, w, &best);
	printf("  best: %s\n", best.name);
}

static void bench_layouts(const cluster *cl, double sync_us) {
	const options *o = cl->o;
	printf("\nlayouts, 1 stream\n");
	search_layouts(cl, (workload){.rows = 1, .decode = 1, .slots = o->tokens}, true, sync_us);
	printf("\nlayouts, %d streams per slot\n", o->batch);
	search_layouts(cl, (workload){.rows = o->batch, .decode = 1, .slots = o->tokens}, false,
				   sync_us);
}

static void connect_cluster(cluster *cl) {
	static setup s;
	s = (setup){.magic = SETUP_MAGIC, .n = cl->n, .busy = cl->o->busy};
	for (int i = 0; i < cl->n; i++)
		snprintf(s.addresses[i], ADDRESS_MAX, "%s", cl->addresses[i]);
	for (int i = 0; i < cl->n; i++) {
		cl->fds[i] = net_dial(cl->addresses[i]);
		s.self	   = i;
		if (!net_send(cl->fds[i], &s, sizeof(s))) {
			fprintf(stderr, "lost worker %s\n", cl->addresses[i]);
			exit(1);
		}
	}
}

static double report_latency(const cluster *cl) {
	if (cl->n == 1)
		return 0;
	workload none = {.rows = 1};
	command	 c	  = base_command(cl, OP_SYNC, cl->n, none);
	report	 reports[MAX_NODES];
	dispatch(cl, &c, reports);
	printf("all-reduce of 3 KB across %d nodes: %.0f us\n", cl->n, reports[0].sync_us);
	return reports[0].sync_us;
}

void master_run(const options *o, char *const *addresses, int n) {
	cluster cl = {.o = o, .addresses = addresses, .n = n};
	connect_cluster(&cl);
	double sync_us = report_latency(&cl);
	if (o->layouts)
		bench_layouts(&cl, sync_us);
	if (o->decode)
		bench_decode(&cl);
	if (o->prefill)
		bench_prefill(&cl);
}
