#include "backend/cpu/common.h"
#include "monitor/monitor.h"
#include "test_core.h"
#include "threadpool.h"

#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>

typedef struct {
	atomic_int completed;
} portability_job;

static void portability_chunk(int begin, int end, int tid, void *ud) {
	UNUSED(tid);
	portability_job *job = ud;
	atomic_fetch_add(&job->completed, end - begin);
}

typedef struct {
	atomic_uint tids;
} roster_job;

static void roster_chunk(int begin, int end, int tid, void *ud) {
	UNUSED(begin);
	UNUSED(end);
	roster_job *job = ud;
	atomic_fetch_or(&job->tids, 1u << tid);
}

static void test_threadpool_phase_rosters(void) {
	tpool_member members[] = {
		{.cpu = -1, .phases = TPOOL_PHASES_ALL},
		{.cpu = -1, .phases = TPOOL_PHASES_ALL},
		{.cpu = -1, .phases = TPOOL_PHASE_PREFILL},
		{.cpu = -1, .phases = TPOOL_PHASE_PREFILL},
	};
	tpool	  *pool		  = tpool_create(members, 4);
	roster_job decode_job = {0};
	tpool_bind_phase(pool, TPOOL_PHASE_DECODE);
	for (int i = 0; i < 64; i++)
		tpool_parallel_for(pool, 4096, 1, roster_chunk, &decode_job);

	portability_job prefill_job = {0};
	tpool_bind_phase(pool, TPOOL_PHASE_PREFILL);
	for (int i = 0; i < 64; i++)
		tpool_parallel_for(pool, 4096, 1, portability_chunk, &prefill_job);
	tpool_bind_phase(pool, 0);
	tpool_destroy(pool);

	unsigned decode_tids = atomic_load(&decode_job.tids);
	record_resultf(OPFAM_EDGE_CASE, "threadpool.decode_roster_excludes_prefill_members",
				   (decode_tids & ~3u) == 0, "tids=0x%x", decode_tids);
	record_resultf(OPFAM_EDGE_CASE, "threadpool.prefill_roster_completes",
				   atomic_load(&prefill_job.completed) == 64 * 4096, "completed=%d",
				   atomic_load(&prefill_job.completed));
}

static void test_posix_file_io(void) {
	char path[512];
	snprintf(path, sizeof(path), "%s/posix-io-XXXXXX", synth_fixture_dir);
	int fd = mkstemp(path);
	if (fd < 0) {
		record_resultf(OPFAM_EDGE_CASE, "posix.file_fixture", 0, "mkstemp: %s", strerror(errno));
		return;
	}
	const char data[] = "0123456789";
	int		   ready  = write(fd, data, sizeof(data)) == (ssize_t)sizeof(data);
	record_resultf(OPFAM_EDGE_CASE, "posix.file_fixture", ready, "write fixture");
	if (ready) {
		file_advise(fd, 0, 0, FILE_ADVICE_RANDOM);
		file_advise(fd, 0, sizeof(data), FILE_ADVICE_RELEASE);
		char buf[32] = {0};
		lseek(fd, 3, SEEK_SET);
		ssize_t n  = gguf_pread_full(fd, buf, 5, 2);
		int		ok = n == 5 && memcmp(buf, "23456", 5) == 0 && lseek(fd, 0, SEEK_CUR) == 3;
		record_resultf(OPFAM_EDGE_CASE, "posix.positioned_read", ok, "read=%zd", n);
		n = gguf_pread_full(fd, buf, sizeof(buf), 8);
		record_resultf(OPFAM_EDGE_CASE, "posix.read_eof", n == 3 && memcmp(buf, "89", 3) == 0,
					   "read=%zd", n);
		n = gguf_pread_full(-1, buf, 1, 0);
		record_resultf(OPFAM_EDGE_CASE, "posix.read_error", n == -1 && errno == EBADF,
					   "read=%zd errno=%d", n, errno);
		n = gguf_pread_full(fd, buf, 1, UINT64_MAX);
		record_resultf(OPFAM_EDGE_CASE, "posix.read_offset_overflow", n == -1 && errno == EOVERFLOW,
					   "read=%zd errno=%d", n, errno);

		int direct_fd = open(path, O_RDONLY);
		if (direct_fd >= 0) {
			size_t		align = 0;
			status_code s	  = direct_io_probe_fd(direct_fd, "test", 0, 1, &align);
			ok				  = s == OK ? align >= sizeof(void *) && (align & (align - 1)) == 0
										: fcntl(direct_fd, F_GETFD) < 0 && errno == EBADF;
			record_resultf(OPFAM_EDGE_CASE, "posix.optional_direct_io", ok, "status=%d align=%zu",
						   s, align);
			if (s == OK)
				close(direct_fd);
		} else {
			record_resultf(OPFAM_EDGE_CASE, "posix.optional_direct_io", 0, "open failed");
		}
	}
	close(fd);
	unlink(path);
}

static void test_posix_monitor(void) {
	monitor		mon;
	status_code s = monitor_init(&mon, "127.0.0.1:0");
	record_resultf(OPFAM_EDGE_CASE, "posix.monitor_init", s == OK, "status=%d", s);
	if (s != OK) {
		monitor_free(&mon);
		return;
	}
	int flags	= fcntl(mon.fd, F_GETFL);
	int fdflags = fcntl(mon.fd, F_GETFD);
	int ok		= flags >= 0 && fdflags >= 0 && (flags & O_NONBLOCK) && (fdflags & FD_CLOEXEC);
	record_resultf(OPFAM_EDGE_CASE, "posix.monitor_listener_flags", ok, "nonblock and cloexec");
	int fd = socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0) {
		record_resultf(OPFAM_EDGE_CASE, "posix.monitor_connect", 0, "socket failed");
		monitor_free(&mon);
		return;
	}
	struct sockaddr_in addr		= {0};
	socklen_t		   addr_len = sizeof(addr);
	ok							= getsockname(mon.fd, (struct sockaddr *)&addr, &addr_len) == 0 &&
								  connect(fd, (struct sockaddr *)&addr, addr_len) == 0;
	record_resultf(OPFAM_EDGE_CASE, "posix.monitor_connect", ok, "connect");
	if (ok) {
		monitor_poll(&mon);
		int client = mon.clients[0].fd;
		flags	   = fcntl(client, F_GETFL);
		fdflags	   = fcntl(client, F_GETFD);
		ok		   = client >= 0 && flags >= 0 && fdflags >= 0 && (flags & O_NONBLOCK) &&
					 (fdflags & FD_CLOEXEC);
		record_resultf(OPFAM_EDGE_CASE, "posix.monitor_client_flags", ok, "nonblock and cloexec");
		char   snap[256] = {0};
		size_t slen		 = 0;
		while (slen + 1 < sizeof(snap) && !strstr(snap, "snapshot_end")) {
			struct pollfd pfd = {.fd = fd, .events = POLLIN};
			if (poll(&pfd, 1, 1000) <= 0)
				break;
			ssize_t r = read(fd, snap + slen, sizeof(snap) - 1 - slen);
			if (r <= 0)
				break;
			slen += (size_t)r;
			snap[slen] = '\0';
		}
		record_resultf(OPFAM_EDGE_CASE, "posix.monitor_snapshot",
					   strstr(snap, "snapshot_begin") && strstr(snap, "snapshot_end"),
					   "snapshot lines");
		monitor_send(&mon, "%s", "{\"test\":true}");
		struct pollfd pfd		 = {.fd = fd, .events = POLLIN};
		char		  buf[64]	 = {0};
		ssize_t		  n			 = poll(&pfd, 1, 1000) > 0 ? read(fd, buf, sizeof(buf)) : -1;
		const char	  expected[] = "{\"test\":true}\n";
		ok						 = n == (ssize_t)(sizeof(expected) - 1) &&
								   memcmp(buf, expected, sizeof(expected) - 1) == 0;
		record_resultf(OPFAM_EDGE_CASE, "posix.monitor_send", ok, "read=%zd", n);
		close(fd);
		fd = -1;
		monitor_send(&mon, "%s", "disconnected");
		record_resultf(OPFAM_EDGE_CASE, "posix.monitor_disconnect",
					   atomic_load(&mon.n_clients) == 0, "clients=%d", atomic_load(&mon.n_clients));
	}
	if (fd >= 0)
		close(fd);
	monitor_free(&mon);
	record_resultf(OPFAM_EDGE_CASE, "posix.monitor_cleanup", mon.fd < 0, "listener closed");
}

void run_portability_tests(void) {
#if defined(__APPLE__)
	run_host_memory_tests();
#endif
	test_posix_file_io();
	test_posix_monitor();
	void *local = xmalloc(16);
	tlocal_register(&local);
	tlocal_free_all();
	record_resultf(OPFAM_EDGE_CASE, "posix.thread_local_cleanup", local == NULL,
				   "registered allocation freed");
	const char data[] = {'a', '\0', 'b', 'a', 'b', 'a', 'b'};
	static const struct {
		const char *needle;
		size_t		len;
		size_t		needle_len;
		int			offset;
	} cases[] = {
		{"", 0, 0, 0},
		{"a", 0, 1, -1},
		{"ab", sizeof(data), 2, 3},
		{"ab", 4, 2, -1},
		{"ab", 2, 2, -1},
		{"\0b", sizeof(data), 2, 1},
		{"bab", sizeof(data), 3, 2},
		{"abab", sizeof(data), 4, 3},
		{"abababab", sizeof(data), 8, -1},
	};
	for (size_t i = 0; i < ARRAY_LEN(cases); i++) {
		const char *hit	   = str_find_n(data, cases[i].len, cases[i].needle, cases[i].needle_len);
		int			offset = hit ? (int)(hit - data) : -1;
		record_resultf(OPFAM_EDGE_CASE, "common.bounded_search", offset == cases[i].offset,
					   "case=%zu offset=%d", i, offset);
	}
	int n = backend_host_cpu_info().n_cpus;
	record_resultf(OPFAM_EDGE_CASE, "common.cpu_count", n >= 1, "cpus=%d", n);
#if defined(__linux__) || defined(__APPLE__)
	size_t total	 = backend_mem_total(backend_host());
	size_t available = backend_mem_available(backend_host());
	record_resultf(OPFAM_EDGE_CASE, "memory.total", total > 0, "bytes=%zu", total);
	record_resultf(OPFAM_EDGE_CASE, "memory.available", available > 0 && available <= total,
				   "available=%zu total=%zu", available, total);
#endif

	test_threadpool_phase_rosters();
	portability_job job	 = {0};
	tpool		   *pool = tpool_create(NULL, 2);
	for (int i = 0; i < 32; i++)
		tpool_parallel_for(pool, 127, 1, portability_chunk, &job);
	tpool_destroy(pool);
	record_resultf(OPFAM_EDGE_CASE, "threadpool.repeated_dispatch",
				   atomic_load(&job.completed) == 32 * 127, "completed=%d",
				   atomic_load(&job.completed));
}
