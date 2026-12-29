#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#include "common.h"
#include "log.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#if defined(__GLIBC__) || defined(__APPLE__)
#include <execinfo.h>
#endif
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#if HAVE_MALLOC
#include <malloc.h>
#endif

typedef struct {
	void   *ptr;
	size_t	size;
	uint8_t cls;
	uint8_t state;
	bool	mapped;
} mem_entry;

enum {
	MEM_ENTRY_EMPTY = 0,
	MEM_ENTRY_USED,
	MEM_ENTRY_TOMB,
};

#define MEM_SHARDS 16
#define MEM_TRACK_MIN_BYTES 256
#define MEM_SHARD_KEEP_CAP 4096

typedef struct {
	mem_entry	   *entries;
	size_t			cap;
	size_t			used;
	size_t			tombs;
	pthread_mutex_t mtx;
} mem_shard;

typedef struct {
	_Alignas(64) _Atomic size_t bytes;
} mem_class_counter;

static mem_shard		 g_mem_shards[MEM_SHARDS];
static mem_class_counter g_mem_class_bytes[3];
static _Atomic int		 g_mem_class = MEM_ALLOC_OTHER;

__attribute__((constructor)) static void mem_shards_init(void) {
	for (int i = 0; i < MEM_SHARDS; i++)
		pthread_mutex_init(&g_mem_shards[i].mtx, NULL);
}

int mkdir_p(const char *path, char *err, size_t errlen) {
	char tmp[PATH_MAX];
	if (snprintf(tmp, sizeof(tmp), "%s", path) >= (int)sizeof(tmp)) {
		snprintf(err, errlen, "directory path too long");
		return -1;
	}
	for (char *p = tmp + 1; *p; p++) {
		if (*p != '/')
			continue;
		*p = '\0';
		if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
			snprintf(err, errlen, "cannot create directory '%s': %s", tmp, strerror(errno));
			return -1;
		}
		*p = '/';
	}
	if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
		snprintf(err, errlen, "cannot create directory '%s': %s", tmp, strerror(errno));
		return -1;
	}
	return 0;
}

const char *status_str(status_code s) {
	switch (s) {
	case OK:
		return "ok";
	case ERR_IO:
		return "io error";
	case ERR_FORMAT:
		return "bad format";
	case ERR_NOT_FOUND:
		return "not found";
	case ERR_UNSUPPORTED:
		return "unsupported";
	case ERR_OUT_OF_MEMORY:
		return "out of memory";
	case ERR_INVALID_ARG:
		return "invalid argument";
	case ERR_INTERNAL:
		return "internal error";
	case ERR_INTERRUPTED:
		return "interrupted";
	case ERR_FALLBACK:
		return "fallback";
	case ERR_COMPUTE_FAIL:
		return "compute failed";
	case ERR_BUSY:
		return "busy";
	default:
		return "unknown";
	}
}

void oom_abort(size_t bytes) {
	fprintf(stderr, "fatal: out of memory (%zu bytes)\n", bytes);
#if defined(__GLIBC__) || defined(__APPLE__)
	void *frames[32];
	int	  n = backtrace(frames, 32);
	backtrace_symbols_fd(frames, n, 2);
#endif
	abort();
}

static size_t mem_alloc_size(void *p, size_t requested) {
#if HAVE_MALLOC
	size_t size = malloc_usable_size(p);
	if (size > 0)
		return size;
#endif
	return requested;
}

static bool mem_should_track(size_t bytes) {
	return bytes >= MEM_TRACK_MIN_BYTES;
}

static bool mem_is_small(void *p) {
#if HAVE_MALLOC
	if (!p)
		return false;
	uintptr_t page = (uintptr_t)page_size_cached();
	if (page > 1 && ((uintptr_t)p & (page - 1)) == 0)
		return false;
	return malloc_usable_size(p) < MEM_TRACK_MIN_BYTES;
#else
	UNUSED(p);
	return false;
#endif
}

static size_t mem_hash(void *p, size_t cap) {
	uint64_t x = (uint64_t)(uintptr_t)p;
	x ^= x >> 33;
	x *= 0xff51afd7ed558ccdULL;
	x ^= x >> 33;
	return (size_t)x & (cap - 1);
}

static mem_entry *mem_lookup_locked(mem_shard *shard, void *p) {
	if (!shard->cap)
		return NULL;
	size_t idx = mem_hash(p, shard->cap);
	for (size_t n = 0; n < shard->cap; n++) {
		mem_entry *e = &shard->entries[idx];
		if (e->state == MEM_ENTRY_EMPTY)
			return NULL;
		if (e->state == MEM_ENTRY_USED && e->ptr == p)
			return e;
		idx = (idx + 1) & (shard->cap - 1);
	}
	return NULL;
}

static void mem_rehash_insert(mem_entry *entries, size_t cap, const mem_entry *src) {
	size_t idx = mem_hash(src->ptr, cap);
	while (entries[idx].state == MEM_ENTRY_USED)
		idx = (idx + 1) & (cap - 1);
	entries[idx] = *src;
}

static void mem_reserve_locked(mem_shard *shard) {
	if (shard->cap && (shard->used + shard->tombs + 1) * 10 <= shard->cap * 7)
		return;
	size_t	   cap	= shard->cap ? shard->cap * 2 : 256;
	mem_entry *next = calloc(cap, sizeof(*next));
	if (!next)
		oom_abort(cap * sizeof(*next));
	for (size_t i = 0; i < shard->cap; i++)
		if (shard->entries[i].state == MEM_ENTRY_USED)
			mem_rehash_insert(next, cap, &shard->entries[i]);
	free(shard->entries);
	shard->entries = next;
	shard->cap	   = cap;
	shard->tombs   = 0;
}

static void mem_insert_locked(mem_shard *shard, void *p, size_t size, uint8_t cls, bool mapped) {
	mem_reserve_locked(shard);
	size_t idx	= mem_hash(p, shard->cap);
	size_t tomb = SIZE_MAX;
	for (;;) {
		mem_entry *e = &shard->entries[idx];
		if (e->state == MEM_ENTRY_EMPTY) {
			if (tomb != SIZE_MAX) {
				e = &shard->entries[tomb];
				shard->tombs--;
			}
			e->ptr	  = p;
			e->size	  = size;
			e->cls	  = cls;
			e->mapped = mapped;
			e->state  = MEM_ENTRY_USED;
			shard->used++;
			return;
		}
		if (e->state == MEM_ENTRY_TOMB) {
			if (tomb == SIZE_MAX)
				tomb = idx;
		} else if (e->ptr == p) {
			atomic_fetch_sub_explicit(&g_mem_class_bytes[e->cls].bytes, e->size,
									  memory_order_relaxed);
			e->size	  = size;
			e->cls	  = cls;
			e->mapped = mapped;
			atomic_fetch_add_explicit(&g_mem_class_bytes[cls].bytes, size, memory_order_relaxed);
			return;
		}
		idx = (idx + 1) & (shard->cap - 1);
	}
}

static mem_shard *mem_shard_for(void *p) {
	return &g_mem_shards[mem_hash(p, MEM_SHARDS)];
}

static void mem_track_alloc_class(void *p, size_t requested, int cls) {
	if (!p)
		return;
	size_t	   size	 = mem_alloc_size(p, requested);
	mem_shard *shard = mem_shard_for(p);
	pthread_mutex_lock(&shard->mtx);
	mem_insert_locked(shard, p, size, (uint8_t)cls, false);
	pthread_mutex_unlock(&shard->mtx);
	atomic_fetch_add_explicit(&g_mem_class_bytes[cls].bytes, size, memory_order_relaxed);
}

static void mem_track_mmap(void *p, size_t size, int cls) {
	mem_shard *shard = mem_shard_for(p);
	pthread_mutex_lock(&shard->mtx);
	mem_insert_locked(shard, p, size, (uint8_t)cls, true);
	pthread_mutex_unlock(&shard->mtx);
	atomic_fetch_add_explicit(&g_mem_class_bytes[cls].bytes, size, memory_order_relaxed);
}

static void mem_track_alloc(void *p, size_t requested) {
	int cls = atomic_load_explicit(&g_mem_class, memory_order_relaxed);
	mem_track_alloc_class(p, requested, cls);
}

static bool mem_track_remove(void *p, uint8_t *cls, size_t *size, bool *mapped) {
	if (!p)
		return false;
	mem_shard *shard = mem_shard_for(p);
	bool	   found = false;
	pthread_mutex_lock(&shard->mtx);
	mem_entry *e = mem_lookup_locked(shard, p);
	if (e) {
		*cls	 = e->cls;
		*size	 = e->size;
		*mapped	 = e->mapped;
		e->state = MEM_ENTRY_TOMB;
		shard->used--;
		shard->tombs++;
		atomic_fetch_sub_explicit(&g_mem_class_bytes[e->cls].bytes, e->size, memory_order_relaxed);
		if (shard->used == 0) {
			if (shard->cap > MEM_SHARD_KEEP_CAP) {
				free(shard->entries);
				shard->entries = NULL;
				shard->cap	   = 0;
				shard->tombs   = 0;
			} else {
				memset(shard->entries, 0, shard->cap * sizeof(*shard->entries));
				shard->tombs = 0;
			}
		}
		found = true;
	}
	pthread_mutex_unlock(&shard->mtx);
	return found;
}

mem_alloc_class mem_account_set_class(mem_alloc_class cls) {
	return (mem_alloc_class)atomic_exchange_explicit(&g_mem_class, (int)cls, memory_order_relaxed);
}

size_t mem_account_bytes(mem_alloc_class cls) {
	if (cls < MEM_ALLOC_OTHER || cls > MEM_ALLOC_KV)
		return 0;
	return atomic_load_explicit(&g_mem_class_bytes[cls].bytes, memory_order_relaxed);
}

void *xmalloc_array(size_t n, size_t elem) {
	if (elem && n > SIZE_MAX / elem)
		oom_abort(SIZE_MAX);
	return xmalloc(n * elem);
}

void *xmalloc(size_t n) {
	if (n == 0)
		n = 1;
	void *p = malloc(n);
	if (!p)
		oom_abort(n);
	if (mem_should_track(n))
		mem_track_alloc(p, n);
	return p;
}

void *xmalloc_aligned(size_t n, size_t align) {
	if (align < sizeof(void *))
		align = sizeof(void *);
	void *p = NULL;
	if (posix_memalign(&p, align, n) != 0)
		oom_abort(n);
	if (mem_should_track(n))
		mem_track_alloc(p, n);
	return p;
}

void madvise_hugepage(void *ptr, size_t bytes) {
#ifdef MADV_HUGEPAGE
	if (!ptr || bytes == 0)
		return;
	uintptr_t page	= (uintptr_t)page_size_cached();
	uintptr_t start = ((uintptr_t)ptr + page - 1) & ~(page - 1);
	uintptr_t end	= ((uintptr_t)ptr + bytes) & ~(page - 1);
	if (end <= start)
		return;
	if (madvise((void *)start, end - start, MADV_HUGEPAGE) != 0)
		DEBUG("madvise(MADV_HUGEPAGE) on %zu bytes failed: %s", bytes, strerror(errno));
#endif
}

void *xmalloc_huge(size_t n) {
	if (n < HUGE_PAGE_BYTES)
		return xmalloc_aligned(n, 64);
	size_t len = ALIGN_UP(n, (size_t)page_size_cached());
	void  *p   = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED) {
		p = xmalloc_aligned(n, 64);
		madvise_hugepage(p, n);
		return p;
	}
	madvise_hugepage(p, len);
	int cls = atomic_load_explicit(&g_mem_class, memory_order_relaxed);
	mem_track_mmap(p, len, cls);
	return p;
}

void *xcalloc(size_t n, size_t sz) {
	if (n == 0 || sz == 0)
		return NULL;
	if (n > SIZE_MAX / sz)
		oom_abort(n * sz);
	void *p = calloc(n, sz);
	if (!p)
		oom_abort(n * sz);
	if (mem_should_track(n * sz))
		mem_track_alloc(p, n * sz);
	return p;
}

void *xrealloc(void *p, size_t n) {
	if (n == 0) {
		xfree(p);
		return NULL;
	}
	uint8_t cls = (uint8_t)atomic_load_explicit(&g_mem_class, memory_order_relaxed);
	if (p && mem_is_small(p)) {
		void *q = realloc(p, n);
		if (!q)
			oom_abort(n);
		if (mem_should_track(n))
			mem_track_alloc_class(q, n, cls);
		return q;
	}
	size_t old	  = 0;
	bool   mapped = false;
	if (p)
		mem_track_remove(p, &cls, &old, &mapped);
	if (mapped) {
		mem_alloc_class prev = mem_account_set_class((mem_alloc_class)cls);
		void		   *q	 = xmalloc_huge(n);
		mem_account_set_class(prev);
		memcpy(q, p, MIN(old, n));
		munmap(p, old);
		return q;
	}
	void *q = realloc(p, n);
	if (!q)
		oom_abort(n);
	if (mem_should_track(n))
		mem_track_alloc_class(q, n, cls);
	return q;
}

void xfree(void *p) {
	if (!p)
		return;
	if (mem_is_small(p)) {
		free(p);
		return;
	}
	uint8_t cls	   = MEM_ALLOC_OTHER;
	size_t	size   = 0;
	bool	mapped = false;
	if (mem_track_remove(p, &cls, &size, &mapped) && mapped) {
		munmap(p, size);
		return;
	}
	free(p);
}

char *xstrdup(const char *s) {
	size_t n = strlen(s) + 1;
	char  *p = xmalloc(n);
	memcpy(p, s, n);
	return p;
}

char *xstrndup(const char *s, size_t n) {
	char *p = xmalloc(n + 1);
	memcpy(p, s, n);
	p[n] = '\0';
	return p;
}

void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
	__asm__ __volatile__("yield" ::: "memory");
#else
	sched_yield();
#endif
}

void spin_wait_relax(spin_until_fn pred, void *ud) {
	unsigned spins = 0;
	while (!pred(ud)) {
		if (++spins % 1024 == 0)
			sched_yield();
		else
			cpu_relax();
	}
}

void file_advise(int fd, off_t offset, off_t length, file_advice advice) {
	if (fd < 0 || offset < 0 || length < 0)
		return;
#if defined(POSIX_FADV_RANDOM) && defined(POSIX_FADV_DONTNEED)
	int native_advice;
	switch (advice) {
	case FILE_ADVICE_RANDOM:
		native_advice = POSIX_FADV_RANDOM;
		break;
	case FILE_ADVICE_RELEASE:
		native_advice = POSIX_FADV_DONTNEED;
		break;
	default:
		return;
	}
	posix_fadvise(fd, offset, length, native_advice);
#else
	UNUSED(advice);
#endif
}

const char *str_find_n(const char *s, size_t len, const char *needle, size_t needle_len) {
	if (needle_len == 0)
		return s;
	if (needle_len > len)
		return NULL;
#if defined(__GLIBC__) || defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) ||    \
	defined(__NetBSD__) || defined(__DragonFly__)
	return memmem(s, len, needle, needle_len);
#else
	size_t remaining = len - needle_len + 1;
	while (remaining > 0) {
		const char *p = memchr(s, (unsigned char)needle[0], remaining);
		if (!p)
			return NULL;
		if (memcmp(p, needle, needle_len) == 0)
			return p;
		remaining -= (size_t)(p - s) + 1;
		s = p + 1;
	}
	return NULL;
#endif
}

size_t str_lcp_len(const char *a, const char *b) {
	size_t i = 0;
	while (a[i] && b[i] && a[i] == b[i])
		i++;
	return i;
}

const char *path_basename(const char *path) {
	if (!path)
		return "";
	const char *slash = strrchr(path, '/');
	return slash ? slash + 1 : path;
}

bool str_has_suffix(const char *s, const char *suffix) {
	if (!s || !suffix)
		return false;
	size_t ls = strlen(s);
	size_t lx = strlen(suffix);
	return ls >= lx && memcmp(s + ls - lx, suffix, lx) == 0;
}

bool str_has_suffix_ci(const char *s, const char *suffix) {
	if (!s || !suffix)
		return false;
	size_t ls = strlen(s);
	size_t lx = strlen(suffix);
	return ls >= lx && strcasecmp(s + ls - lx, suffix) == 0;
}

str_span span_trim(const char *s, size_t len) {
	while (len > 0 && isspace((unsigned char)*s)) {
		s++;
		len--;
	}
	while (len > 0 && isspace((unsigned char)s[len - 1]))
		len--;
	str_span sp = {s, len};
	return sp;
}

bool kv_line_parse(const char *line, str_span *key, str_span *val) {
	str_span sp = span_trim(line, strlen(line));
	if (sp.len == 0 || sp.p[0] == '#' || sp.p[0] == ';' || sp.p[0] == '[')
		return false;
	const char *eq = memchr(sp.p, '=', sp.len);
	if (!eq)
		return false;
	*key = span_trim(sp.p, (size_t)(eq - sp.p));
	*val = span_trim(eq + 1, sp.len - (size_t)(eq - sp.p) - 1);
	return true;
}

size_t marker_tail_len(const char *s, size_t len, const char *marker) {
	if (!marker)
		return 0;
	size_t mlen = strlen(marker);
	if (mlen <= 1)
		return 0;
	size_t max = len < mlen - 1 ? len : mlen - 1;
	for (size_t k = max; k > 0; k--)
		if (memcmp(s + len - k, marker, k) == 0)
			return k;
	return 0;
}

void *grow_buf_ensure(grow_buf *b, size_t bytes, size_t align) {
	if (b->cap >= bytes)
		return b->p;
	if (align > 1 && bytes >= (2u << 20))
		align = align < 4096 ? 4096 : align;
	void *np;
	if (align > 1) {
		np = xmalloc_aligned(bytes, align);
		if (bytes >= (2u << 20))
			madvise_hugepage(np, bytes);
		if (b->p && b->cap)
			memcpy(np, b->p, b->cap < bytes ? b->cap : bytes);
		xfree(b->p);
	} else {
		np = xrealloc(b->p, bytes);
	}
	b->p   = np;
	b->cap = bytes;
	return np;
}

float *float_buf_ensure(float_buf *b, size_t need) {
	grow_buf g = {.p = b->p, .cap = b->cap * sizeof(float)};
	grow_buf_ensure(&g, need * sizeof(float), 64);
	b->p   = g.p;
	b->cap = g.cap / sizeof(float);
	return b->p;
}

float *float_buf_ensure_nocopy(float_buf *b, size_t need, size_t align) {
	if (need > b->cap) {
		grow_buf g = {.p = b->p};
		b->p	   = grow_buf_ensure(&g, need * sizeof(float), align);
		b->cap	   = need;
	}
	return b->p;
}

void sb_reserve(str_builder *b, size_t extra) {
	size_t need = b->len + extra + 1;
	if (need <= b->cap)
		return;
	size_t cap = b->cap ? b->cap : 128;
	while (cap < need)
		cap *= 2;
	b->p   = xrealloc(b->p, cap);
	b->cap = cap;
	if (b->len == 0)
		b->p[0] = '\0';
}

void sb_init(str_builder *b) {
	b->len	= 0;
	b->cap	= 128;
	b->p	= xmalloc(b->cap);
	b->p[0] = '\0';
}

void sb_putb(str_builder *b, const char *s, size_t n) {
	if (!b || !s || n == 0)
		return;
	sb_reserve(b, n);
	memcpy(b->p + b->len, s, n);
	b->len += n;
	b->p[b->len] = '\0';
}

void sb_puts(str_builder *b, const char *s) {
	if (s)
		sb_putb(b, s, strlen(s));
}

void sb_putc(str_builder *b, char c) {
	sb_reserve(b, 1);
	b->p[b->len++] = c;
	b->p[b->len]   = '\0';
}

void sb_reset(str_builder *b) {
	if (!b)
		return;
	b->len = 0;
	if (b->p)
		b->p[0] = '\0';
}

char *sb_finish(str_builder *b) {
	sb_reserve(b, 0);
	char *p = b->p ? b->p : xstrdup("");
	memset(b, 0, sizeof(*b));
	return p;
}

void sb_free(str_builder *b) {
	xfree(b->p);
	memset(b, 0, sizeof(*b));
}

void str_replace_all(str_builder *out, const char *s, const char *from, const char *to) {
	size_t flen = strlen(from);
	if (flen == 0) {
		sb_puts(out, s);
		return;
	}
	const char *cur;
	while ((cur = strstr(s, from)) != NULL) {
		sb_putb(out, s, (size_t)(cur - s));
		sb_puts(out, to);
		s = cur + flen;
	}
	sb_puts(out, s);
}

void str_arena_init(str_arena *a) {
	memset(a, 0, sizeof(*a));
	a->next_size = 1u << 16;
}

static void str_arena_add_chunk(str_arena *a, size_t sz) {
	a->chunks			   = (char **)xrealloc(a->chunks, (a->n_chunks + 1) * sizeof(char *));
	a->chunk_sizes		   = (size_t *)xrealloc(a->chunk_sizes, (a->n_chunks + 1) * sizeof(size_t));
	a->chunks[a->n_chunks] = (char *)xmalloc(sz);
	a->chunk_sizes[a->n_chunks] = sz;
	a->n_chunks++;
	a->next_chunk = a->n_chunks;
	a->cur		  = a->chunks[a->n_chunks - 1];
	a->end		  = a->cur + sz;
	a->next_size  = sz < (1u << 24) ? sz * 2 : sz;
}

char *str_arena_alloc(str_arena *a, size_t n) {
	if (n == 0)
		n = 1;
	if (!a->cur || (size_t)(a->end - a->cur) < n) {
		if (a->next_chunk < a->n_chunks && a->chunk_sizes[a->next_chunk] >= n) {
			size_t idx	 = a->next_chunk++;
			size_t sz	 = a->chunk_sizes[idx];
			a->cur		 = a->chunks[idx];
			a->end		 = a->cur + sz;
			a->next_size = sz < (1u << 24) ? sz * 2 : sz;
		} else {
			size_t sz = a->next_size;
			if (sz < n)
				sz = (n + 63u) & ~(size_t)63u;
			str_arena_add_chunk(a, sz);
		}
	}
	char *p = a->cur;
	a->cur += n;
	return p;
}

void str_arena_reserve(str_arena *a, size_t n) {
	if (n == 0)
		return;
	if (a->cur && (size_t)(a->end - a->cur) >= n)
		return;
	a->next_size = n < (1u << 24) ? n * 2 : n;
	str_arena_add_chunk(a, n);
}

char *str_arena_dup(str_arena *a, const char *s, size_t len) {
	char *p = str_arena_alloc(a, len + 1);
	memcpy(p, s, len);
	p[len] = '\0';
	return p;
}

void str_arena_reset(str_arena *a) {
	a->next_chunk = 0;
	a->cur		  = NULL;
	a->end		  = NULL;
	a->next_size  = 1u << 16;
}

void str_arena_free(str_arena *a) {
	for (size_t i = 0; i < a->n_chunks; i++)
		xfree(a->chunks[i]);
	xfree(a->chunks);
	xfree(a->chunk_sizes);
	memset(a, 0, sizeof(*a));
}

static void advise_source(const void *ptr, size_t bytes, int advice) {
	page_span r = page_span_for(ptr, bytes, (size_t)page_size_cached());
	if (r.len > 0)
		madvise((void *)r.start, r.len, advice);
}

void weight_source_prefetch(const void *ptr, size_t bytes) {
	advise_source(ptr, bytes, MADV_WILLNEED);
}

void weight_source_release(const void *ptr, size_t bytes) {
	advise_source(ptr, bytes, MADV_DONTNEED);
}

void copy_weight_chunked(void *dst, const void *src, size_t bytes, int release_src) {
	if (!release_src) {
		memcpy(dst, src, bytes);
		return;
	}
	weight_source_prefetch(src, MIN(bytes, WEIGHT_COPY_CHUNK_BYTES));
	for (size_t off = 0; off < bytes; off += WEIGHT_COPY_CHUNK_BYTES) {
		size_t len	= MIN(bytes - off, WEIGHT_COPY_CHUNK_BYTES);
		size_t next = off + len;
		if (next < bytes)
			weight_source_prefetch((const char *)src + next,
								   MIN(bytes - next, WEIGHT_COPY_CHUNK_BYTES));
		memcpy((char *)dst + off, (const char *)src + off, len);
		weight_source_release((const char *)src + off, len);
	}
}

double rope_freq_factor(const float *freq_factors, int j) {
	if (!freq_factors)
		return 1.0;
	float fv = freq_factors[j];
	return (fv >= 1e10f || fv == 0.0f) ? 0.0 : (double)fv;
}

void rope_cs_row(float *cos_out, float *sin_out, int stride, int half, double pos,
				 double theta_scale, const float *freq_factors) {
	const float theta_step = (float)theta_scale;
	float		theta	   = (float)pos;
	for (int j = 0; j < half; j++, theta *= theta_step) {
		float ff = freq_factors ? freq_factors[j] : 1.0f;
		if (ff == 0.0f || ff >= 1e10f) {
			cos_out[(size_t)j * stride] = 1.0f;
			sin_out[(size_t)j * stride] = 0.0f;
			continue;
		}
		float angle					= theta / ff;
		cos_out[(size_t)j * stride] = cosf(angle);
		sin_out[(size_t)j * stride] = sinf(angle);
	}
}

void rope_cs_fill(float *cs, int half, int pos, double theta_scale, const float *freq_factors) {
	rope_cs_row(cs, cs + 1, 2, half, (double)pos, theta_scale, freq_factors);
}
