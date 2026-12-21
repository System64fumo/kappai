#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "threadpool.h"
#include "backend/cpu/common.h"
#include "backend/cpu/topology.h"
#include "common.h"
#include "config.h"
#include "log.h"
#include "profile.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <errno.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#define TPOOL_WAIT_EPOCH_SPIN_BUDGET_NS 20000
#define TPOOL_COMPLETION_SPIN_NS 20000
#define TPOOL_SPIN_CHECK_EVERY 128
#define TPOOL_MIN_CHUNKS_PER_THREAD 32
#define TPOOL_GUIDED_DIVISOR 4
#define TPOOL_ROSTERS 3
#define TPOOL_ROSTER_ANY 0

typedef struct tlocal_slot {
	void			  **ptr;
	struct tlocal_slot *next;
} tlocal_slot;

typedef struct {
	_Alignas(64) _Atomic uint64_t total_items;
	_Atomic uint64_t total_busy_ns;
	_Atomic uint64_t total_wait_ns;
	_Atomic uint64_t total_parked_ns;
	_Atomic uint32_t wake_seq;
	_Atomic int64_t	 executed_ep;
	_Atomic int		 parked;
	char			 _pad[56];
} tpool_slot;

typedef struct {
	tpool *pool;
	long   tid;
} tpool_thread_arg;

typedef struct {
	int rank[TPOOL_MAX_THREADS];
	int n_active;
	int caller_slot;
} tpool_roster;

typedef struct {
	_Alignas(64) _Atomic tpool_chunk_fn job_fn;
	_Atomic uintptr_t job_ctx;
	_Atomic int		  job_roster;
	_Atomic int		  job_end;
	_Atomic int		  chunk_size;
	_Atomic int		  n_workers;
	_Atomic int		  end_claimed;
	_Atomic int		  done_epoch;

	_Atomic int64_t cursor_ep;
	_Atomic int		job_epoch;
} tpool_job_block;

typedef struct {
	_Alignas(64) _Atomic int epoch;
	_Atomic int		 parked_workers;
	_Atomic int		 shutdown;
	_Atomic int		 pub_busy;
	_Atomic int		 in_job;
	_Atomic int		 done_waiting;
	_Atomic uint32_t done_seq;
} tpool_sync_block;

struct tpool {
	tpool_job_block			job;
	tpool_sync_block		sync;
	tpool_slot			   *slot;
	tpool_worker_cleanup_fn worker_cleanup;
#if !defined(__linux__)
	pthread_mutex_t wake_mtx;
	pthread_cond_t	wake_cv;
#endif
	pthread_mutex_t done_mtx;
	pthread_cond_t	done_cv;
	pthread_t		threads[TPOOL_MAX_THREADS];
	tpool_roster	roster[TPOOL_ROSTERS];
	int				member_cpu[TPOOL_MAX_THREADS];
	int				n_threads;
	int				stats_enabled;
	int				spin_budget_ns;
	int				done_spin_ns;
};

static _Thread_local int tpool_cur_tid	  = -1;
static _Thread_local int tpool_cur_roster = TPOOL_ROSTER_ANY;
static _Thread_local int tpool_cur_cpu	  = -1;
static pthread_once_t	 tlocal_once	  = PTHREAD_ONCE_INIT;
static pthread_key_t	 tlocal_key;

#if defined(__linux__)
static cpu_set_t			   tpool_base_affinity;
static bool					   tpool_base_affinity_valid;
static _Thread_local cpu_set_t tpool_saved_affinity;
static _Thread_local bool	   tpool_saved_affinity_valid;

__attribute__((constructor)) static void tpool_capture_base_affinity(void) {
	tpool_base_affinity_valid =
		sched_getaffinity(0, sizeof(tpool_base_affinity), &tpool_base_affinity) == 0;
}
#endif

static void tlocal_cleanup(void *v) {
	tlocal_slot *s = v;
	while (s) {
		if (s->ptr && *s->ptr) {
			XFREE(*s->ptr);
		}
		tlocal_slot *n = s->next;
		xfree(s);
		s = n;
	}
}

static void tlocal_key_make(void) {
	pthread_key_create(&tlocal_key, tlocal_cleanup);
}

void tlocal_register(void **tls_ptr) {
	pthread_once(&tlocal_once, tlocal_key_make);
	for (tlocal_slot *s = pthread_getspecific(tlocal_key); s; s = s->next)
		if (s->ptr == tls_ptr)
			return;
	tlocal_slot *s = xmalloc(sizeof(*s));
	s->ptr		   = tls_ptr;
	s->next		   = pthread_getspecific(tlocal_key);
	pthread_setspecific(tlocal_key, s);
}

void tlocal_free_all(void) {
	pthread_once(&tlocal_once, tlocal_key_make);
	tlocal_cleanup(pthread_getspecific(tlocal_key));
	pthread_setspecific(tlocal_key, NULL);
}

static bool tpool_pin_current(int cpu) {
#if defined(__linux__)
	if (!tpool_saved_affinity_valid) {
		if (sched_getaffinity(0, sizeof(tpool_saved_affinity), &tpool_saved_affinity) != 0)
			return false;
		tpool_saved_affinity_valid = true;
	}
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(cpu, &set);
	return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
	UNUSED(cpu);
	return false;
#endif
}

void tpool_restore_current_affinity(void) {
#if defined(__linux__)
	if (!tpool_saved_affinity_valid)
		return;
	sched_setaffinity(0, sizeof(tpool_saved_affinity), &tpool_saved_affinity);
	tpool_saved_affinity_valid = false;
	tpool_cur_cpu			   = -1;
#endif
}

static void tpool_worker_affinity(void) {
#if defined(__linux__)
	if (tpool_base_affinity_valid)
		sched_setaffinity(0, sizeof(tpool_base_affinity), &tpool_base_affinity);
#endif
}

static int tpool_roster_index(unsigned phase) {
	if (phase == TPOOL_PHASE_PREFILL)
		return 1;
	if (phase == TPOOL_PHASE_DECODE)
		return 2;
	return TPOOL_ROSTER_ANY;
}

static bool tpool_member_serves(const tpool_member *member, unsigned phase) {
	return !phase || (member->phases & phase) != 0;
}

static void tpool_build_roster(tpool_roster *roster, const tpool_member *members, int n,
							   unsigned phase) {
	int active = 0;
	for (int i = 0; i < n; i++)
		active += tpool_member_serves(&members[i], phase);
	if (active == 0) {
		phase  = 0;
		active = n;
	}
	memset(roster, 0, sizeof(*roster));
	roster->n_active	= active;
	roster->caller_slot = -1;
	int next			= 1;
	for (int i = 0; i < n; i++) {
		if (!tpool_member_serves(&members[i], phase))
			continue;
		if (roster->caller_slot < 0)
			roster->caller_slot = i;
		else
			roster->rank[i] = next++;
	}
}

static inline void tpool_run_timed(tpool_slot *slot, tpool_chunk_fn fn, int begin, int end, int tid,
								   void *ctx, int stats_enabled) {
	int n = end - begin;
	if (n <= 0)
		return;
	if (!stats_enabled && !backend_busy_enabled()) {
		fn(begin, end, tid, ctx);
		return;
	}
	long long t0 = time_ns();
	fn(begin, end, tid, ctx);
	long long t1 = time_ns();
	atomic_fetch_add_explicit(&slot->total_items, (uint64_t)n, memory_order_relaxed);
	atomic_fetch_add_explicit(&slot->total_busy_ns, (uint64_t)(t1 - t0), memory_order_relaxed);
}

int tpool_current_tid(void) {
	return tpool_cur_tid;
}

bool tpool_phase_is_prefill(void) {
	return tpool_cur_roster == tpool_roster_index(TPOOL_PHASE_PREFILL);
}

static void tpool_pub_lock(tpool *pool) {
	for (;;) {
		if (!atomic_load_explicit(&pool->sync.pub_busy, memory_order_relaxed) &&
			!atomic_exchange_explicit(&pool->sync.pub_busy, 1, memory_order_acquire))
			return;
		cpu_relax();
	}
}

static void tpool_pub_unlock(tpool *pool) {
	atomic_store_explicit(&pool->sync.pub_busy, 0, memory_order_release);
}

static void tpool_wake_workers(tpool *pool, uint32_t seq) {
#if defined(__linux__)
	for (int i = 1; i < pool->n_threads; i++) {
		atomic_store_explicit(&pool->slot[i].wake_seq, seq, memory_order_release);
		if (atomic_load_explicit(&pool->slot[i].parked, memory_order_acquire))
			syscall(SYS_futex, &pool->slot[i].wake_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
	}
#else
	atomic_store_explicit(&pool->sync.epoch, (int)seq, memory_order_release);
	pthread_mutex_lock(&pool->wake_mtx);
	pthread_cond_broadcast(&pool->wake_cv);
	pthread_mutex_unlock(&pool->wake_mtx);
#endif
}

static uint32_t tpool_wait_wake(tpool *pool, uint32_t last_seen, int tid) {
	uint64_t t_wait_start = time_ns();
	uint64_t t_spin_start = t_wait_start;
	int		 spins		  = 0;
	int		 budget_ns =
		pool->spin_budget_ns > 0 ? pool->spin_budget_ns : TPOOL_WAIT_EPOCH_SPIN_BUDGET_NS;
#if defined(__linux__)
	_Atomic uint32_t *word = &pool->slot[tid].wake_seq;
	for (;;) {
		uint32_t seq = atomic_load_explicit(word, memory_order_acquire);
		if (seq != last_seen) {
			atomic_fetch_add_explicit(&pool->slot[tid].total_wait_ns, (time_ns() - t_wait_start),
									  memory_order_relaxed);
			return seq;
		}
		if (atomic_load_explicit(&pool->sync.shutdown, memory_order_acquire))
			return last_seen;

		spins++;
		if (spins % TPOOL_SPIN_CHECK_EVERY == 0 && time_ns() - t_spin_start > (uint64_t)budget_ns)
			break;

		cpu_relax();
	}

	uint64_t t_park_start = time_ns();
	atomic_fetch_add_explicit(&pool->sync.parked_workers, 1, memory_order_relaxed);
	atomic_store_explicit(&pool->slot[tid].parked, 1, memory_order_release);
	for (;;) {
		uint32_t seq = atomic_load_explicit(word, memory_order_acquire);
		if (seq != last_seen)
			break;
		if (atomic_load_explicit(&pool->sync.shutdown, memory_order_acquire))
			break;
		long rc = syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, last_seen, NULL, NULL, 0);
		if (rc != 0 && errno != EINTR && errno != EAGAIN)
			sched_yield();
	}
	atomic_store_explicit(&pool->slot[tid].parked, 0, memory_order_release);
	atomic_fetch_sub_explicit(&pool->sync.parked_workers, 1, memory_order_relaxed);

	uint64_t now = time_ns();
	atomic_fetch_add_explicit(&pool->slot[tid].total_wait_ns, (now - t_wait_start),
							  memory_order_relaxed);
	atomic_fetch_add_explicit(&pool->slot[tid].total_parked_ns, (now - t_park_start),
							  memory_order_relaxed);
	return atomic_load_explicit(word, memory_order_acquire);
#else
	for (;;) {
		int e = atomic_load_explicit(&pool->sync.epoch, memory_order_acquire);
		if ((uint32_t)e != last_seen) {
			atomic_fetch_add_explicit(&pool->slot[tid].total_wait_ns, (time_ns() - t_wait_start),
									  memory_order_relaxed);
			return (uint32_t)e;
		}
		if (atomic_load_explicit(&pool->sync.shutdown, memory_order_acquire))
			return last_seen;

		spins++;
		if (spins % TPOOL_SPIN_CHECK_EVERY == 0 && time_ns() - t_spin_start > (uint64_t)budget_ns)
			break;

		cpu_relax();
	}

	uint64_t t_park_start = time_ns();
	pthread_mutex_lock(&pool->wake_mtx);
	atomic_fetch_add_explicit(&pool->sync.parked_workers, 1, memory_order_relaxed);
	int e;
	for (;;) {
		e = atomic_load_explicit(&pool->sync.epoch, memory_order_acquire);
		if ((uint32_t)e != last_seen)
			break;
		if (atomic_load_explicit(&pool->sync.shutdown, memory_order_acquire))
			break;

		pthread_cond_wait(&pool->wake_cv, &pool->wake_mtx);
	}
	atomic_fetch_sub_explicit(&pool->sync.parked_workers, 1, memory_order_relaxed);
	pthread_mutex_unlock(&pool->wake_mtx);

	uint64_t now = time_ns();
	atomic_fetch_add_explicit(&pool->slot[tid].total_wait_ns, (now - t_wait_start),
							  memory_order_relaxed);
	atomic_fetch_add_explicit(&pool->slot[tid].total_parked_ns, (now - t_park_start),
							  memory_order_relaxed);
	return (uint32_t)e;
#endif
}

static void tpool_signal_done(tpool *pool) {
	if (!atomic_load_explicit(&pool->sync.done_waiting, memory_order_acquire))
		return;
#if defined(__linux__)
	atomic_fetch_add_explicit(&pool->sync.done_seq, 1, memory_order_release);
	syscall(SYS_futex, &pool->sync.done_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
#else
	pthread_mutex_lock(&pool->done_mtx);
	pthread_cond_broadcast(&pool->done_cv);
	pthread_mutex_unlock(&pool->done_mtx);
#endif
}

static bool tpool_slot_participates(const tpool *pool, int tid, int roster_idx, int n_workers) {
	if (tid == 0)
		return true;
	int rank = pool->roster[roster_idx].rank[tid];
	return rank >= 1 && rank <= n_workers;
}

static int tpool_executed_count(const tpool_slot *slot, int epoch) {
	int64_t v = atomic_load_explicit(&slot->executed_ep, memory_order_acquire);
	return (int)(v >> 32) == epoch ? (int)(v & 0xffffffffll) : 0;
}

static void tpool_executed_add(tpool_slot *slot, int epoch, int count) {
	int64_t cur = atomic_load_explicit(&slot->executed_ep, memory_order_acquire);
	for (;;) {
		if ((int)(cur >> 32) != epoch)
			return;
		int64_t next = cur + count;
		if (atomic_compare_exchange_weak_explicit(&slot->executed_ep, &cur, next,
												  memory_order_release, memory_order_relaxed))
			return;
	}
}

static int tpool_executed_total(const tpool *pool, int roster_idx, int n_workers, int epoch) {
	int total = tpool_executed_count(&pool->slot[0], epoch);
	for (int i = 1; i < pool->n_threads; i++)
		if (tpool_slot_participates(pool, i, roster_idx, n_workers))
			total += tpool_executed_count(&pool->slot[i], epoch);
	return total;
}

static void tpool_wait_done(tpool *pool, int n_items, int roster_idx, int n_workers, int epoch) {
	uint64_t  t_start = time_ns();
	const int spin_ns = pool->done_spin_ns > 0 ? pool->done_spin_ns : TPOOL_COMPLETION_SPIN_NS;
#if defined(__linux__)
	for (;;) {
		if (atomic_load_explicit(&pool->job.done_epoch, memory_order_acquire) == epoch)
			return;
		if (tpool_executed_total(pool, roster_idx, n_workers, epoch) >= n_items)
			return;
		if (time_ns() - t_start < (uint64_t)spin_ns) {
			cpu_relax();
			continue;
		}
		atomic_store_explicit(&pool->sync.done_waiting, 1, memory_order_seq_cst);
		uint32_t seen = atomic_load_explicit(&pool->sync.done_seq, memory_order_acquire);
		if (tpool_executed_total(pool, roster_idx, n_workers, epoch) >= n_items) {
			atomic_store_explicit(&pool->sync.done_waiting, 0, memory_order_relaxed);
			return;
		}
		long rc = syscall(SYS_futex, &pool->sync.done_seq, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
		if (rc != 0 && errno != EINTR && errno != EAGAIN)
			sched_yield();
		atomic_store_explicit(&pool->sync.done_waiting, 0, memory_order_relaxed);
	}
#else
	unsigned spins = 0;
	for (;;) {
		if (atomic_load_explicit(&pool->job.done_epoch, memory_order_acquire) == epoch)
			return;
		if (tpool_executed_total(pool, roster_idx, n_workers, epoch) >= n_items)
			return;
		if (++spins % TPOOL_SPIN_CHECK_EVERY != 0) {
			cpu_relax();
			continue;
		}
		if (time_ns() - t_start < (uint64_t)spin_ns) {
			cpu_relax();
			continue;
		}
		atomic_store_explicit(&pool->sync.done_waiting, 1, memory_order_seq_cst);
		pthread_mutex_lock(&pool->done_mtx);
		while (tpool_executed_total(pool, roster_idx, n_workers, epoch) < n_items)
			pthread_cond_wait(&pool->done_cv, &pool->done_mtx);
		pthread_mutex_unlock(&pool->done_mtx);
		atomic_store_explicit(&pool->sync.done_waiting, 0, memory_order_relaxed);
		return;
	}
#endif
}

static void tpool_drain_work(tpool *pool, int tid, int expected_epoch) {
	if (atomic_load_explicit(&pool->job.job_epoch, memory_order_acquire) != expected_epoch)
		return;

	tpool_chunk_fn fn = atomic_load_explicit(&pool->job.job_fn, memory_order_acquire);
	if (!fn)
		return;
	void *ctx		 = (void *)atomic_load_explicit(&pool->job.job_ctx, memory_order_acquire);
	int	  end		 = atomic_load_explicit(&pool->job.job_end, memory_order_acquire);
	int	  min_chunk	 = atomic_load_explicit(&pool->job.chunk_size, memory_order_acquire);
	int	  n_workers	 = atomic_load_explicit(&pool->job.n_workers, memory_order_relaxed);
	int	  n_active	 = n_workers + 1;
	int	  roster_idx = atomic_load_explicit(&pool->job.job_roster, memory_order_relaxed);

	tpool_slot *s = &pool->slot[tid];
	for (;;) {
		int64_t snap = atomic_load_explicit(&pool->job.cursor_ep, memory_order_acquire);
		if ((int)(snap >> 32) != expected_epoch)
			return;
		int cur = (int)(snap & 0xffffffffll);
		if (cur >= end)
			return;

		int chunk = (end - cur) / (TPOOL_GUIDED_DIVISOR * n_active);
		if (chunk < min_chunk)
			chunk = min_chunk;
		int next = cur + chunk;
		if (next > end)
			next = end;

		int64_t claimed = ((int64_t)expected_epoch << 32) | (int64_t)next;
		if (!atomic_compare_exchange_weak_explicit(&pool->job.cursor_ep, &snap, claimed,
												   memory_order_acq_rel, memory_order_relaxed))
			continue;
		if (next == end)
			atomic_store_explicit(&pool->job.end_claimed, 1, memory_order_release);
		tpool_run_timed(s, fn, cur, next, tid, ctx, pool->stats_enabled);
		tpool_executed_add(s, expected_epoch, next - cur);
		if (atomic_load_explicit(&pool->job.end_claimed, memory_order_acquire) &&
			tpool_executed_total(pool, roster_idx, n_workers, expected_epoch) >= end) {
			atomic_store_explicit(&pool->job.done_epoch, expected_epoch, memory_order_release);
			tpool_signal_done(pool);
		}
	}
}

static void *tpool_worker_main(void *arg) {
	tpool_thread_arg *a	   = (tpool_thread_arg *)arg;
	tpool			 *pool = a->pool;
	int				  tid  = (int)a->tid;
	xfree(a);

	tpool_worker_affinity();

	uint32_t last_seen = 0;
	for (;;) {
		uint32_t new_epoch = tpool_wait_wake(pool, last_seen, tid);
		if (atomic_load_explicit(&pool->sync.shutdown, memory_order_acquire)) {
			if (pool->worker_cleanup)
				pool->worker_cleanup();
			return NULL;
		}
		if (new_epoch == last_seen)
			continue;
		last_seen = new_epoch;

		int job_epoch_now = atomic_load_explicit(&pool->job.job_epoch, memory_order_acquire);
		int n_workers_now = atomic_load_explicit(&pool->job.n_workers, memory_order_relaxed);
		int job_roster	  = atomic_load_explicit(&pool->job.job_roster, memory_order_relaxed);
		int rank		  = pool->roster[job_roster].rank[tid];

		if (job_epoch_now == (int)new_epoch && rank >= 1 && rank <= n_workers_now) {
			tpool_cur_tid = tid;
			tpool_drain_work(pool, tid, (int)new_epoch);
			tpool_cur_tid = -1;
		}
	}
}

int tpool_default_n_threads(void) {
	int n = backend_host_cpu_info().n_cpus;
	if (n > TPOOL_MAX_THREADS)
		n = TPOOL_MAX_THREADS;
	return n;
}

static void tpool_build_rosters(tpool *pool, const tpool_member *members) {
	static const unsigned phases[TPOOL_ROSTERS] = {0, TPOOL_PHASE_PREFILL, TPOOL_PHASE_DECODE};
	for (int r = 0; r < TPOOL_ROSTERS; r++)
		tpool_build_roster(&pool->roster[r], members, pool->n_threads, phases[r]);
}

tpool *tpool_create(const tpool_member *members, int n_threads) {
	if (n_threads < 1)
		n_threads = 1;
	if (n_threads > TPOOL_MAX_THREADS)
		n_threads = TPOOL_MAX_THREADS;

	tpool_member default_members[TPOOL_MAX_THREADS];
	if (!members) {
		for (int i = 0; i < n_threads; i++)
			default_members[i] = (tpool_member){.cpu = -1, .phases = TPOOL_PHASES_ALL};
		members = default_members;
	}

	tpool *pool = xmalloc_aligned(sizeof(*pool), 64);
	memset(pool, 0, sizeof(*pool));
	pool->n_threads = n_threads;
	for (int i = 0; i < n_threads; i++)
		pool->member_cpu[i] = members[i].cpu;
	tpool_build_rosters(pool, members);
	pool->slot = xmalloc_aligned((size_t)n_threads * sizeof(tpool_slot), _Alignof(tpool_slot));
	memset(pool->slot, 0, (size_t)n_threads * sizeof(tpool_slot));
#if !defined(__linux__)
	pthread_mutex_init(&pool->wake_mtx, NULL);
	pthread_cond_init(&pool->wake_cv, NULL);
#endif
	pthread_mutex_init(&pool->done_mtx, NULL);
	pthread_cond_init(&pool->done_cv, NULL);

	atomic_store_explicit(&pool->sync.epoch, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.shutdown, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.parked_workers, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.pub_busy, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.in_job, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.done_waiting, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->sync.done_seq, 0, memory_order_relaxed);
	pool->job.chunk_size = 1;
	pool->job.job_fn	 = NULL;
	pool->job.job_ctx	 = 0;
	atomic_store_explicit(&pool->job.cursor_ep, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->job.end_claimed, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->job.done_epoch, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_epoch, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->job.n_workers, 0, memory_order_relaxed);
	const config *cfg	 = config_get();
	pool->spin_budget_ns = (cfg->tpool_spin_us > 0 ? cfg->tpool_spin_us : 20) * 1000;
	pool->done_spin_ns	 = (cfg->tpool_done_spin_us > 0 ? cfg->tpool_done_spin_us : 20) * 1000;
	pool->stats_enabled	 = getenv("TPOOL_STATS") != NULL;

	int started = 1;
	for (int i = 1; i < n_threads; i++) {
		tpool_thread_arg *arg = xmalloc(sizeof(*arg));
		arg->pool			  = pool;
		arg->tid			  = i;
		int rc				  = pthread_create(&pool->threads[i], NULL, tpool_worker_main, arg);
		if (rc != 0) {
			xfree(arg);
			atomic_store_explicit(&pool->sync.shutdown, 1, memory_order_release);
			tpool_wake_workers(
				pool,
				(uint32_t)(atomic_load_explicit(&pool->sync.epoch, memory_order_relaxed) + 1));
			for (int j = 1; j < i; j++)
				pthread_join(pool->threads[j], NULL);
			pool->n_threads = started;
			tpool_build_rosters(pool, members);
			atomic_store_explicit(&pool->sync.shutdown, 0, memory_order_relaxed);
			return pool;
		}
		started++;
	}

	return pool;
}

static void tpool_dump_stats(const tpool *pool) {
	if (!pool->stats_enabled)
		return;
	str_builder sb;
	sb_init(&sb);
	char head[96];
	snprintf(head, sizeof(head), "\n[tpool] per-thread stats (%d threads):\n", pool->n_threads);
	sb_puts(&sb, head);
	sb_puts(&sb, "tid     items      busy_ms      wait_ms    parked_ms\n");
	for (int i = 0; i < pool->n_threads; i++) {
		const tpool_slot *s		  = &pool->slot[i];
		uint64_t		  items	  = atomic_load_explicit(&s->total_items, memory_order_relaxed);
		uint64_t		  busy_ns = atomic_load_explicit(&s->total_busy_ns, memory_order_relaxed);
		uint64_t		  wait_ns = atomic_load_explicit(&s->total_wait_ns, memory_order_relaxed);
		uint64_t parked_ns		  = atomic_load_explicit(&s->total_parked_ns, memory_order_relaxed);
		char	 row[128];
		snprintf(row, sizeof(row), "%-4d %12llu %12.2f %12.2f %12.2f\n", i,
				 (unsigned long long)items, (double)busy_ns / 1.0e6, (double)wait_ns / 1.0e6,
				 (double)parked_ns / 1.0e6);
		sb_puts(&sb, row);
	}
	INFO("%s", sb.p);
	sb_free(&sb);
}

static tpool *g_fetch_pool;

static void tpool_fetch_pool_init(void) {
	int n		 = tpool_default_n_threads();
	g_fetch_pool = n > 1 ? tpool_create(NULL, n) : NULL;
}

tpool *tpool_fetch_pool(void) {
	static pthread_once_t once = PTHREAD_ONCE_INIT;
	pthread_once(&once, tpool_fetch_pool_init);
	return g_fetch_pool;
}

void tpool_destroy(tpool *pool) {

	if (!pool)
		return;
	tpool_dump_stats(pool);
	atomic_store_explicit(&pool->sync.shutdown, 1, memory_order_release);
	tpool_wake_workers(
		pool, (uint32_t)(atomic_load_explicit(&pool->sync.epoch, memory_order_relaxed) + 1));
	for (int i = 1; i < pool->n_threads; i++)
		pthread_join(pool->threads[i], NULL);
#if !defined(__linux__)
	pthread_mutex_destroy(&pool->wake_mtx);
	pthread_cond_destroy(&pool->wake_cv);
#endif
	pthread_mutex_destroy(&pool->done_mtx);
	pthread_cond_destroy(&pool->done_cv);
	xfree(pool->slot);
	xfree(pool);
}

int tpool_n_threads(const tpool *pool) {
	return pool ? pool->n_threads : 1;
}

void tpool_busy_by_cluster(const tpool *pool, uint64_t *busy_ns, uint64_t *calls,
						   int max_clusters) {
	if (!pool || !busy_ns || max_clusters <= 0)
		return;
	const cpu_topology *topo = cpu_topology_get();
	for (int i = 0; i < pool->n_threads; i++) {
		uint64_t b = atomic_load_explicit(&pool->slot[i].total_busy_ns, memory_order_relaxed);
		uint64_t c = atomic_load_explicit(&pool->slot[i].total_items, memory_order_relaxed);
		if (!b && !c)
			continue;
		int cpu		= pool->member_cpu[i];
		int cluster = 0;
		if (cpu >= 0) {
			bool found = false;
			for (int k = 0; k < topo->n_clusters && !found; k++)
				for (int j = 0; j < topo->clusters[k].n_cpus; j++)
					if (topo->clusters[k].cpus[j] == cpu) {
						cluster = k;
						found	= true;
						break;
					}
		}
		if (cluster < max_clusters) {
			busy_ns[cluster] += b;
			if (calls)
				calls[cluster] += c;
		}
	}
}

void tpool_set_worker_cleanup(tpool *pool, tpool_worker_cleanup_fn fn) {
	if (pool)
		pool->worker_cleanup = fn;
}

void tpool_bind_phase(tpool *pool, unsigned phase) {
	tpool_cur_roster = tpool_roster_index(phase);
	if (!pool || tpool_cur_tid >= 0)
		return;
	int cpu = pool->member_cpu[pool->roster[tpool_cur_roster].caller_slot];
	if (cpu < 0 || cpu == tpool_cur_cpu)
		return;
	if (tpool_pin_current(cpu))
		tpool_cur_cpu = cpu;
}

void tpool_parallel_for(tpool *pool, int n_items, int min_items_per_thread, tpool_chunk_fn fn,
						void *ctx) {
	if (n_items <= 0)
		return;

	const tpool_roster *roster	  = pool ? &pool->roster[tpool_cur_roster] : NULL;
	int					n_threads = roster ? roster->n_active : 1;
	if (min_items_per_thread < 1)
		min_items_per_thread = 1;

	int usable = n_items / min_items_per_thread;
	if (usable < 1)
		usable = 1;
	if (usable > n_threads)
		usable = n_threads;

	if (pool && atomic_load_explicit(&pool->sync.in_job, memory_order_relaxed)) {
		fn(0, n_items, 0, ctx);
		return;
	}

	if (usable <= 1 || !pool) {
		fn(0, n_items, 0, ctx);
		return;
	}

	tpool_pub_lock(pool);

	int chunk_size = n_items / (usable * TPOOL_MIN_CHUNKS_PER_THREAD);
	if (chunk_size < 1)
		chunk_size = 1;

	int new_epoch = atomic_load_explicit(&pool->sync.epoch, memory_order_relaxed) + 1;
#if defined(__linux__)
	atomic_store_explicit(&pool->sync.epoch, new_epoch, memory_order_relaxed);
#endif

	atomic_store_explicit(&pool->sync.in_job, 1, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_roster, tpool_cur_roster, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_end, n_items, memory_order_relaxed);
	atomic_store_explicit(&pool->job.chunk_size, chunk_size, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_fn, fn, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_ctx, (uintptr_t)ctx, memory_order_relaxed);
	atomic_store_explicit(&pool->job.cursor_ep, (int64_t)new_epoch << 32, memory_order_relaxed);
	atomic_store_explicit(&pool->job.end_claimed, 0, memory_order_relaxed);
	atomic_store_explicit(&pool->job.done_epoch, 0, memory_order_relaxed);
	int n_workers = usable - 1;
	for (int i = 0; i < pool->n_threads; i++)
		atomic_store_explicit(&pool->slot[i].executed_ep, (int64_t)new_epoch << 32,
							  memory_order_relaxed);
	atomic_store_explicit(&pool->job.n_workers, n_workers, memory_order_relaxed);
	atomic_store_explicit(&pool->job.job_epoch, new_epoch, memory_order_release);

	tpool_wake_workers(pool, (uint32_t)new_epoch);

	tpool_drain_work(pool, 0, new_epoch);
	tpool_wait_done(pool, n_items, tpool_cur_roster, n_workers, new_epoch);

	atomic_store_explicit(&pool->sync.in_job, 0, memory_order_relaxed);

	tpool_pub_unlock(pool);
}
