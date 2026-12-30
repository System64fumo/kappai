#ifndef STAGE_TIMER_H
#define STAGE_TIMER_H

#include "common.h"
#include "log.h"
#include "profile.h"

#include <stdio.h>
#include <string.h>

#define STAGE_TIMER_MAX 10
#define STAGE_TIMER_REPORT_LAYERS 512
#define STAGE_TIMER_MAX_IDLE_US 1000000

typedef struct {
	uint64_t window[STAGE_TIMER_MAX], total[2][STAGE_TIMER_MAX];
	int		 layers[2];
} stage_timer;

static inline void stage_timer_lap(stage_timer *t, int stage, uint64_t *since) {
	uint64_t now = (uint64_t)time_us();
	t->window[stage] += now - *since;
	*since = now;
}

static inline void stage_timer_commit(stage_timer *t, int rows, const char *const *names, int n) {
	int prefill = rows > 1;
	for (int i = 0; i < n; i++)
		t->total[prefill][i] += t->window[i];
	memset(t->window, 0, sizeof(t->window));
	if (++t->layers[prefill] < STAGE_TIMER_REPORT_LAYERS)
		return;
	char   line[256];
	size_t used = 0;
	for (int i = 0; i < n && used < sizeof(line); i++)
		used += (size_t)snprintf(line + used, sizeof(line) - used, " %s=%.2f", names[i],
								 (double)t->total[prefill][i] / 1000.0 / t->layers[prefill]);
	INFO("timing %s ms/layer:%s", prefill ? "PP" : "TG", line);
	memset(t->total[prefill], 0, sizeof(t->total[prefill]));
	t->layers[prefill] = 0;
}

#endif
