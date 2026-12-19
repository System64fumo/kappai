#include "config.h"
#include "context.h"
#include "loader/gguf.h"
#include "loader/loader.h"
#include "sampler.h"
#include "test_core.h"
#include "tokenizer.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#if defined(__linux__)
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

typedef int (*bench_backend_fn)(backend *b, const char *name, void *ud);

static int bench_for_each_backend(int argc, char **argv, test_device *devs, int n_devs,
								  bench_backend_fn fn, void *ud) {
	int do_all	   = wants_all(argc, argv);
	int has_filter = do_all;
	for (int ai = 1; !has_filter && ai < argc; ai++) {
		if (argv[ai][0] == '-')
			continue;
		if (test_find_device(devs, n_devs, argv[ai]))
			has_filter = 1;
	}
	int n_run = 0;
	for (int di = 0; di < n_devs; di++) {
		int want = do_all || matches_name(argc, argv, devs[di].spec) ||
				   (!has_filter && backend_device_is_host(devs[di].spec));
		if (!want)
			continue;
		backend *b = NULL;
		if (test_device_create(&devs[di], &b) != OK) {
			printf("\n=== %s: SKIPPED (failed to init) ===\n", devs[di].spec);
			continue;
		}
		n_run += fn(b, devs[di].spec, ud) == 0;
		backend_destroy(b);
	}
	return n_run;
}

#define BENCH_PERF_PROFILE_TARGET_US 50000.0
#define BENCH_PERF_SAMPLE_FREQ "10000"

enum {
	BENCH_PERF_MODE_UNSET = 0,
	BENCH_PERF_MODE_HW_FULL,
	BENCH_PERF_MODE_HW_MIN,
	BENCH_PERF_MODE_SW,
	BENCH_PERF_MODE_NONE,
};

static const char *const bench_perf_record_events[] = {
	NULL,
	"cycles:u,instructions:u,branches:u,branch-misses:u,cache-references:u,cache-misses:u,"
	"stalled-cycles-frontend:u,stalled-cycles-backend:u",
	"cycles:u",
	"cpu-clock:u",
	NULL,
};

static const char *const bench_perf_stat_events[] = {
	NULL,
	"cycles:u,instructions:u,branches:u,branch-misses:u,cache-references:u,cache-misses:u,"
	"stalled-cycles-frontend:u,stalled-cycles-backend:u",
	"cycles:u,instructions:u",
	"task-clock,context-switches,cpu-migrations,page-faults",
	NULL,
};

static const char *const bench_perf_mode_names[] = {
	"unset", "hardware-full", "hardware-minimal", "software", "unavailable",
};

static int g_bench_perf_mode		= BENCH_PERF_MODE_UNSET;
static int g_bench_perf_record_mode = BENCH_PERF_MODE_UNSET;

typedef struct {
	pid_t pid;
	int	  ctl_w;
	int	  ack_r;
	bool  active;
} bench_perf_proc;

static void bench_perf_sanitize(const char *src, char *dst, size_t dst_size) {
	size_t di = 0;
	for (size_t si = 0; src[si] && di + 1 < dst_size; si++) {
		const unsigned char c = (unsigned char)src[si];
		dst[di++] = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
							c == '.' || c == '_' || c == '-'
						? (char)c
						: '_';
	}
	dst[di] = '\0';
	if (di == 0 && dst_size > 1) {
		dst[0] = '_';
		dst[1] = '\0';
	}
}

static bool bench_perf_write_all(int fd, const char *data, size_t len) {
	struct sigaction ign;
	struct sigaction old;
	memset(&ign, 0, sizeof(ign));
	ign.sa_handler = SIG_IGN;
	sigemptyset(&ign.sa_mask);
	sigaction(SIGPIPE, &ign, &old);
	size_t off = 0;
	bool   ok  = true;
	while (off < len) {
		const ssize_t n = write(fd, data + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			ok = false;
			break;
		}
		off += (size_t)n;
	}
	sigaction(SIGPIPE, &old, NULL);
	return ok;
}

static bool bench_perf_read_ack(int fd) {
	char   buf[64];
	size_t n = 0;
	while (n + 1 < sizeof(buf)) {
		const ssize_t r = read(fd, &buf[n], 1);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return false;
		if (buf[n++] == '\n')
			return true;
	}
	return false;
}

#if defined(__linux__)
static bool bench_perf_proc_cmd(bench_perf_proc *p, const char *cmd) {
	if (!p || !p->active)
		return false;
	char line[64];
	int	 n = snprintf(line, sizeof(line), "%s\n", cmd);
	if (n <= 0 || (size_t)n >= sizeof(line))
		return false;
	if (!bench_perf_write_all(p->ctl_w, line, (size_t)n))
		return false;
	return bench_perf_read_ack(p->ack_r);
}

static void bench_perf_proc_finish(bench_perf_proc *p, bool graceful) {
	if (!p || !p->active)
		return;
	if (graceful)
		bench_perf_proc_cmd(p, "disable");
	kill(p->pid, SIGINT);
	if (p->ctl_w >= 0)
		close(p->ctl_w);
	if (p->ack_r >= 0)
		close(p->ack_r);
	p->ctl_w = -1;
	p->ack_r = -1;
	int status;
	while (waitpid(p->pid, &status, 0) < 0 && errno == EINTR) {
	}
	p->active = false;
}

static bool bench_perf_rec_start(bench_perf_proc *p, const char *events, const char *raw_path) {
	memset(p, 0, sizeof(*p));
	p->ctl_w = -1;
	p->ack_r = -1;
	int ctl[2], ack[2];
	if (pipe(ctl) != 0)
		return false;
	if (pipe(ack) != 0) {
		close(ctl[0]);
		close(ctl[1]);
		return false;
	}
	const pid_t target = getpid();
	const pid_t pid	   = fork();
	if (pid < 0) {
		close(ctl[0]);
		close(ctl[1]);
		close(ack[0]);
		close(ack[1]);
		return false;
	}
	if (pid == 0) {
		close(ctl[1]);
		close(ack[0]);
		char ctrl[64], tgt[32];
		snprintf(ctrl, sizeof(ctrl), "fd:%d,%d", ctl[0], ack[1]);
		snprintf(tgt, sizeof(tgt), "%d", (int)target);
		execlp("perf", "perf", "record", "-q", "-e", events, "-F", BENCH_PERF_SAMPLE_FREQ, "-D",
			   "-1", "--control", ctrl, "-p", tgt, "-o", raw_path, (char *)NULL);
		_exit(127);
	}
	close(ctl[0]);
	close(ack[1]);
	p->pid	  = pid;
	p->ctl_w  = ctl[1];
	p->ack_r  = ack[0];
	p->active = true;
	if (!bench_perf_proc_cmd(p, "enable")) {
		bench_perf_proc_finish(p, false);
		return false;
	}
	return true;
}

static bool bench_perf_stat_start(bench_perf_proc *p, const char *events, FILE **capture) {
	memset(p, 0, sizeof(*p));
	*capture  = NULL;
	p->ctl_w  = -1;
	p->ack_r  = -1;
	FILE *cap = tmpfile();
	if (!cap)
		return false;
	int ctl[2], ack[2];
	if (pipe(ctl) != 0) {
		fclose(cap);
		return false;
	}
	if (pipe(ack) != 0) {
		fclose(cap);
		close(ctl[0]);
		close(ctl[1]);
		return false;
	}
	const pid_t target = getpid();
	const pid_t pid	   = fork();
	if (pid < 0) {
		fclose(cap);
		close(ctl[0]);
		close(ctl[1]);
		close(ack[0]);
		close(ack[1]);
		return false;
	}
	if (pid == 0) {
		close(ctl[1]);
		close(ack[0]);
		const int fd = fileno(cap);
		dup2(fd, STDOUT_FILENO);
		dup2(fd, STDERR_FILENO);
		char ctrl[64], tgt[32];
		snprintf(ctrl, sizeof(ctrl), "fd:%d,%d", ctl[0], ack[1]);
		snprintf(tgt, sizeof(tgt), "%d", (int)target);
		execlp("perf", "perf", "stat", "-x,", "-e", events, "-D", "-1", "--control", ctrl, "-p",
			   tgt, (char *)NULL);
		_exit(127);
	}
	close(ctl[0]);
	close(ack[1]);
	p->pid	  = pid;
	p->ctl_w  = ctl[1];
	p->ack_r  = ack[0];
	p->active = true;
	if (!bench_perf_proc_cmd(p, "enable")) {
		bench_perf_proc_finish(p, false);
		fclose(cap);
		return false;
	}
	*capture = cap;
	return true;
}

static char *bench_perf_read_capture(FILE *capture, size_t *len_out) {
	if (len_out)
		*len_out = 0;
	if (!capture)
		return NULL;
	fflush(capture);
	fseek(capture, 0, SEEK_END);
	const long size = ftell(capture);
	if (size < 0)
		return NULL;
	fseek(capture, 0, SEEK_SET);
	char		*buf = xmalloc((size_t)size + 1);
	const size_t got = size > 0 ? fread(buf, 1, (size_t)size, capture) : 0;
	buf[got]		 = '\0';
	if (len_out)
		*len_out = got;
	return buf;
}

static bool bench_perf_stat_has_event(const char *buf, size_t len, const char *needle) {
	if (!buf || !needle)
		return false;
	const char *p	= buf;
	const char *end = buf + len;
	while (p < end) {
		const char *line_end = memchr(p, '\n', (size_t)(end - p));
		if (!line_end)
			line_end = end;
		const char *hit = NULL;
		for (const char *q = p; q < line_end; q++) {
			if (q + strlen(needle) <= line_end && memcmp(q, needle, strlen(needle)) == 0) {
				hit = q;
				break;
			}
		}
		if (hit) {
			char					*num_end = NULL;
			const unsigned long long val	 = strtoull(p, &num_end, 10);
			if (num_end != p && val > 0)
				return true;
		}
		p = line_end < end ? line_end + 1 : end;
	}
	return false;
}

static int bench_perf_probe_mode(void) {
	if (g_bench_perf_mode != BENCH_PERF_MODE_UNSET)
		return g_bench_perf_mode;
	for (int mode = BENCH_PERF_MODE_HW_FULL; mode <= BENCH_PERF_MODE_SW; mode++) {
		bench_perf_proc proc;
		FILE		   *capture = NULL;
		if (!bench_perf_stat_start(&proc, bench_perf_stat_events[mode], &capture))
			continue;
		volatile unsigned long x = 0;
		for (unsigned long i = 0; i < 2000000; i++)
			x += i;
		bench_perf_proc_finish(&proc, true);
		size_t len = 0;
		char  *buf = bench_perf_read_capture(capture, &len);
		fclose(capture);
		const char *needle = mode == BENCH_PERF_MODE_SW ? "task-clock" : "cycles";
		const bool	ok	   = bench_perf_stat_has_event(buf, len, needle);
		xfree(buf);
		if (ok) {
			g_bench_perf_mode = mode;
			return mode;
		}
	}
	g_bench_perf_mode = BENCH_PERF_MODE_NONE;
	return g_bench_perf_mode;
}

static bool bench_perf_file_has_data(const char *path) {
	struct stat st;
	return stat(path, &st) == 0 && st.st_size > 0;
}

static bool bench_perf_report_to_file(const char *raw_path, FILE *fp) {
	const int out_fd = fileno(fp);
	fflush(fp);
	const pid_t pid = fork();
	if (pid < 0)
		return false;
	if (pid == 0) {
		dup2(out_fd, STDOUT_FILENO);
		dup2(out_fd, STDERR_FILENO);
		execlp("perf", "perf", "report", "--stdio", "--input", raw_path, "--percent-limit", "0.1",
			   (char *)NULL);
		_exit(127);
	}
	int status;
	while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
	}
	return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
#endif

static int bench_perf_profile_calls(double best_us) {
	if (best_us <= 0)
		return 1;
	double calls = BENCH_PERF_PROFILE_TARGET_US / best_us;
	if (calls > 10000.0)
		calls = 10000.0;
	if (calls < 1.0)
		calls = 1.0;
	return (int)ceil(calls);
}

static void bench_perf_profile(const char *out_dir, const char *device, const qtype_info *qt, int n,
							   int k, int m, int iters, int reps, double best_us, int best_iter,
							   const double *times, backend *b, const buffer *w, uint32_t w_type,
							   const buffer *xb, buffer *yb) {
	char dev_dir[PATH_MAX], raw_path[PATH_MAX], txt_path[PATH_MAX], err[256], dev_name[96],
		quant_name[96];
	bench_perf_sanitize(device, dev_name, sizeof(dev_name));
	bench_perf_sanitize(qt->name, quant_name, sizeof(quant_name));
	if (mkdir_p(out_dir, err, sizeof(err)) < 0) {
		fprintf(stderr, "perf log: %s\n", err);
		return;
	}
	snprintf(dev_dir, sizeof(dev_dir), "%s/%s", out_dir, dev_name);
	if (mkdir_p(dev_dir, err, sizeof(err)) < 0) {
		fprintf(stderr, "perf log: %s\n", err);
		return;
	}
	snprintf(raw_path, sizeof(raw_path), "%s/%s_m%d.perf.data", dev_dir, quant_name, m);
	snprintf(txt_path, sizeof(txt_path), "%s/%s_m%d.txt", dev_dir, quant_name, m);

	int profile_calls = bench_perf_profile_calls(best_us);

	bool			started_rec	 = false;
	bool			started_stat = false;
	uint64_t		profile_us	 = 0;
	const char	   *rec_events	 = NULL;
	const char	   *stat_events	 = NULL;
	FILE		   *stat_capture = NULL;
	bench_perf_proc rec_proc;
	bench_perf_proc stat_proc;
	memset(&rec_proc, 0, sizeof(rec_proc));
	memset(&stat_proc, 0, sizeof(stat_proc));
	rec_proc.ctl_w = rec_proc.ack_r = -1;
	stat_proc.ctl_w = stat_proc.ack_r = -1;
#if defined(__linux__)
	unlink(raw_path);
	const int mode = bench_perf_probe_mode();
	if (mode != BENCH_PERF_MODE_NONE) {
		stat_events	 = bench_perf_stat_events[mode];
		started_stat = bench_perf_stat_start(&stat_proc, stat_events, &stat_capture);
		if (g_bench_perf_record_mode == BENCH_PERF_MODE_UNSET)
			g_bench_perf_record_mode = mode;
		for (int rm = g_bench_perf_record_mode; rm <= BENCH_PERF_MODE_SW; rm++) {
			rec_events = bench_perf_record_events[rm];
			if (!rec_events)
				break;
			started_rec = bench_perf_rec_start(&rec_proc, rec_events, raw_path);
			if (started_rec) {
				g_bench_perf_record_mode = rm;
				break;
			}
		}
	}
	if (started_rec || started_stat) {
		const uint64_t p0 = time_us();
		for (int call = 0; call < profile_calls; call++)
			b->matmul_batch(b, w, w_type, xb, yb, n, k, m);
		if (b->synchronize)
			b->synchronize(b);
		profile_us = time_us() - p0;
		if (started_rec)
			bench_perf_proc_finish(&rec_proc, true);
		if (started_stat)
			bench_perf_proc_finish(&stat_proc, true);
	}
#endif

	char  *stat_buf = NULL;
	size_t stat_len = 0;
#if defined(__linux__)
	if (started_stat) {
		stat_buf = bench_perf_read_capture(stat_capture, &stat_len);
		fclose(stat_capture);
		stat_capture = NULL;
	}
#endif

	FILE *fp = fopen(txt_path, "w");
	if (!fp) {
		fprintf(stderr, "perf log: cannot write '%s': %s\n", txt_path, strerror(errno));
		xfree(stat_buf);
		return;
	}
	const double flops		  = 2.0 * (double)n * (double)k * (double)m;
	const double gflops		  = best_us > 0 ? flops / best_us * 1e-3 : 0.0;
	const double bpw		  = (double)qt->bytes / (double)qt->block;
	const double weight_bytes = (double)n * (double)k * bpw;
	const double bw_gbs		  = best_us > 0 ? weight_bytes / (double)best_us / 1e3 : 0.0;
	fprintf(fp, "[bench]\n");
	fprintf(fp, "backend=matmul\n");
	fprintf(fp, "mode=perf_record\n");
	fprintf(fp, "device=%s\n", device);
	fprintf(fp, "quant=%s\n", qt->name);
	fprintf(fp, "type=%u\n", qt->type);
	fprintf(fp, "m=%d\n", m);
	fprintf(fp, "n=%d\n", n);
	fprintf(fp, "k=%d\n", k);
	fprintf(fp, "iters=%d\n", iters);
	fprintf(fp, "reps_per_iteration=%d\n", reps);
	fprintf(fp, "best_iteration=%d\n", best_iter);
	fprintf(fp, "best_us=%.6f\n", best_us);
	fprintf(fp, "best_batch_us=%.6f\n", best_us * reps);
	fprintf(fp, "gflops=%.6f\n", gflops);
	fprintf(fp, "weights=%.0f\n", (double)n * (double)k);
	fprintf(fp, "weight_bytes=%.0f\n", weight_bytes);
	fprintf(fp, "weight_bytes_per_element=%.9f\n", bpw);
	fprintf(fp, "effective_bandwidth_gbs=%.6f\n", bw_gbs);
	fprintf(fp, "profile_mode=%s\n",
			bench_perf_mode_names[g_bench_perf_mode % (int)ARRAY_LEN(bench_perf_mode_names)]);
	fprintf(fp, "profile_frequency=%s\n", BENCH_PERF_SAMPLE_FREQ);
	fprintf(fp, "profile_target_us=%.0f\n", BENCH_PERF_PROFILE_TARGET_US);
	fprintf(fp, "profile_calls=%d\n", profile_calls);
	fprintf(fp, "profile_measured_us=%llu\n", (unsigned long long)profile_us);
	fprintf(fp, "perf_record_events=%s\n", rec_events ? rec_events : "");
	fprintf(fp, "perf_stat_events=%s\n", stat_events ? stat_events : "");
	fprintf(fp, "perf_data_file=%s\n", raw_path);
	fprintf(fp, "perf_record_ok=%d\n", started_rec ? 1 : 0);
	fprintf(fp, "perf_stat_ok=%d\n", started_stat ? 1 : 0);

	fprintf(fp, "\n[iterations]\n");
	fprintf(fp, "iteration\tcall_us\tbatch_us\n");
	for (int it = 0; it < iters; it++)
		fprintf(fp, "%d\t%.6f\t%.6f\n", it, times[it], times[it] * reps);

	fprintf(fp, "\n[perf_stat]\n");
#if defined(__linux__)
	if (stat_buf && stat_len > 0)
		fwrite(stat_buf, 1, stat_len, fp);
	else
		fprintf(fp, "perf_stat_error=no perf stat data\n");
#else
	fprintf(fp, "perf_stat_error=perf is only supported on Linux\n");
#endif

	fprintf(fp, "\n[perf_report]\n");
#if defined(__linux__)
	if (started_rec && bench_perf_file_has_data(raw_path)) {
		if (!bench_perf_report_to_file(raw_path, fp))
			fprintf(fp, "perf_report_error=perf report failed\n");
	} else {
		fprintf(fp, "perf_error=perf record failed to produce %s\n", raw_path);
	}
#else
	fprintf(fp, "perf_error=perf record is only supported on Linux\n");
#endif
	fclose(fp);
	xfree(stat_buf);
	if (!started_rec)
		fprintf(stderr, "perf log: perf record failed for %s M=%d\n", qt->name, m);
}

typedef struct {
	int			n, k, iters;
	int			ms[8], n_ms;
	const char *perf_out_dir;
} matmul_bench_ud;

static double bench_mul_batch_once(backend *b, const buffer *w, uint32_t w_type, const buffer *xb,
								   buffer *yb, int n, int k, int m, int reps) {
	const uint64_t t0 = time_us();
	for (int r = 0; r < reps; r++) {
		b->matmul_batch(b, w, w_type, xb, yb, n, k, m);
	}
	if (b->synchronize)
		b->synchronize(b);
	return (double)(time_us() - t0) / reps;
}

static int bench_mul_gflops(backend *b, const qtype_info *qt, int n, int k, int m, int iters,
							double *out, const char *device, const char *perf_out_dir) {
	seed_test_rng((0xBEEFULL * (qt->type + 1) * 1000003ULL) + (uint64_t)n);

	size_t weight_bytes = 0;
	void  *weight_buf	= test_make_weight(b, qt, n, k, &weight_bytes);
	if (!weight_buf)
		return 0;

	float *x = xmalloc((size_t)k * (size_t)m * sizeof(float));
	for (int t = 0; t < m; t++)
		fill_random_f32(x + (size_t)t * k, k, 1.0f);

	tensor_desc wd = {.host_data = weight_buf, .type = qt->type, .n_dims = 2, .dims = {k, n}};
	buffer		w = {0}, xb = {0}, yb = {0};
	if (b->buffer_alloc_weight(b, &wd, &w) != OK ||
		b->buffer_alloc_scratch(b, (size_t)k * (size_t)m * sizeof(float), &xb) != OK ||
		b->buffer_alloc_scratch(b, (size_t)n * (size_t)m * sizeof(float), &yb) != OK ||
		b->buffer_write_f32(b, &xb, x, k * m) != OK) {
		if (w.owner)
			b->buffer_free(b, &w);
		if (xb.owner)
			b->buffer_free(b, &xb);
		if (yb.owner)
			b->buffer_free(b, &yb);
		xfree(x);
		xfree(weight_buf);
		return 0;
	}

	const double flops = 2.0 * (double)n * (double)k * (double)m;
	const int	 reps  = flops >= 1e9 ? 1 : flops <= 1e8 ? 10 : (int)(1e9 / flops);

	for (int i = 0; i < 2; i++)
		bench_mul_batch_once(b, &w, qt->type, &xb, &yb, n, k, m, reps);

	double *times	= perf_out_dir ? xmalloc((size_t)iters * sizeof(double)) : NULL;
	double	best_us = 1e300;
	int		best_i	= 0;
	for (int i = 0; i < iters; i++) {
		double us = bench_mul_batch_once(b, &w, qt->type, &xb, &yb, n, k, m, reps);
		if (times)
			times[i] = us;
		if (us < best_us) {
			best_us = us;
			best_i	= i;
		}
	}
	if (perf_out_dir)
		bench_perf_profile(perf_out_dir, device, qt, n, k, m, iters, reps, best_us, best_i, times,
						   b, &w, qt->type, &xb, &yb);
	xfree(times);

	b->buffer_free(b, &w);
	b->buffer_free(b, &xb);
	b->buffer_free(b, &yb);
	xfree(x);
	xfree(weight_buf);

	*out = (2.0 * (double)n * (double)k * (double)m) / best_us * 1e-3;
	return 1;
}

static int bench_include_base_quants(void) {
	const char *v = getenv("KAPPAI_BENCH_ALL_QUANTS");
	return v && *v && strcmp(v, "0") != 0;
}

static int bench_is_repacked(uint32_t type, uint32_t *base_type_out) {
	if (test_repack_base_type(type, base_type_out))
		return 1;
	switch (type) {
	case GGML_TYPE_F32_REPACKED:
		*base_type_out = GGML_TYPE_F32;
		return 1;
	case GGML_TYPE_F16_REPACKED:
		*base_type_out = GGML_TYPE_F16;
		return 1;
	case GGML_TYPE_BF16_REPACKED:
		*base_type_out = GGML_TYPE_BF16;
		return 1;
	default:
		return 0;
	}
}

static void bench_print_chars(char c, int count) {
	while (count-- > 0)
		putchar(c);
}

static void bench_print_table_separator(int kernel_width, int n_ms, int cell_width) {
	fputs(color_gray(), stdout);
	bench_print_chars('-', kernel_width + 1);
	for (int mi = 0; mi < n_ms; mi++) {
		putchar('+');
		bench_print_chars('-', cell_width);
	}
	putchar('\n');
	fputs(color_reset(), stdout);
}

static void bench_print_column_pipe(void) {
	fputs(color_gray(), stdout);
	putchar('|');
	fputs(color_reset(), stdout);
}

static void bench_kernel_label(const qtype_info *qt, bool show_repacked, char *out,
							   size_t out_size) {
	const size_t	  len	   = strlen(qt->name);
	static const char suffix[] = "_repacked";
	const size_t	  slen	   = sizeof(suffix) - 1;
	if (!show_repacked && len > slen && strcmp(qt->name + len - slen, suffix) == 0) {
		snprintf(out, out_size, "%.*s", (int)(len - slen), qt->name);
		return;
	}
	snprintf(out, out_size, "%s", qt->name);
}

static int bench_kernel_width(bool show_repacked) {
	int	 width = (int)strlen("kernel");
	char label[96];
	for (int qi = 0; qi < QTYPES_N; qi++) {
		uint32_t base;
		if (!show_repacked && !bench_is_repacked(QTYPES[qi].type, &base))
			continue;
		bench_kernel_label(&QTYPES[qi], show_repacked, label, sizeof(label));
		width = MAX(width, (int)strlen(label));
	}
	return width;
}

static int bench_matmul_one(backend *b, const char *name, void *ud) {
	matmul_bench_ud *u = ud;
	printf("\nDevice: %s\n", name);
	printf("Bench: N=%d K=%d best-of-%d\n", u->n, u->k, u->iters);
	if (!b->matmul_batch) {
		printf("  SKIPPED: backend has no matmul_batch\n");
		return 0;
	}
	double peak_bps = 0.0;
	int	   has_bw	= b->mem_bandwidth_probe && backend_has_cap(b, BCAP_MEM_BANDWIDTH) &&
					  b->mem_bandwidth_probe(b, &peak_bps) == OK && peak_bps > 0.0;
	if (has_bw)
		printf("Bandwidth: %.2f GB/s\n", peak_bps / 1e9);
	else
		printf("Bandwidth: unavailable\n");
	putchar('\n');

	const bool show_repacked = bench_include_base_quants();
	const int  kernel_width	 = bench_kernel_width(show_repacked);
	const int  cell_width	 = has_bw ? 21 : 12;

	fputs(color_gray(), stdout);
	printf("%-*s |", kernel_width, "kernel");
	for (int mi = 0; mi < u->n_ms; mi++) {
		char label[16];
		snprintf(label, sizeof(label), "M=%d", u->ms[mi]);
		const int len  = (int)strlen(label);
		const int left = (cell_width - len) / 2;
		bench_print_chars(' ', left);
		fputs(label, stdout);
		bench_print_chars(' ', cell_width - len - left);
		if (mi + 1 < u->n_ms)
			putchar('|');
	}
	putchar('\n');
	fputs(color_reset(), stdout);
	bench_print_table_separator(kernel_width, u->n_ms, cell_width);

	double best_gflops[8] = {0};
	for (int qi = 0; qi < QTYPES_N; qi++) {
		if (u->k % QTYPES[qi].block != 0)
			continue;
		if (b->matmul_type_native && !b->matmul_type_native(b, QTYPES[qi].type))
			continue;
		uint32_t repack_base;
		int		 is_repacked = bench_is_repacked(QTYPES[qi].type, &repack_base);
		if (!is_repacked && !bench_include_base_quants())
			continue;
		if (is_repacked && u->n % 8 != 0)
			continue;
		double vals[8];
		int	   ok = 1;
		for (int mi = 0; mi < u->n_ms; mi++) {
			ok = bench_mul_gflops(b, &QTYPES[qi], u->n, u->k, u->ms[mi], u->iters, &vals[mi], name,
								  u->perf_out_dir);
			if (!ok)
				break;
		}
		char kernel_name[96];
		bench_kernel_label(&QTYPES[qi], show_repacked, kernel_name, sizeof(kernel_name));
		if (!ok) {
			const int merged_width = u->n_ms * cell_width + (u->n_ms - 1);
			printf("%s%-*s%s ", color_white(), kernel_width, kernel_name, color_reset());
			bench_print_column_pipe();
			printf(" %-*s\n", MAX(0, merged_width - 1), "SKIP (unsupported)");
			fflush(stdout);
			continue;
		}
		for (int mi = 0; mi < u->n_ms; mi++)
			if (vals[mi] > best_gflops[mi])
				best_gflops[mi] = vals[mi];
		printf("%s%-*s%s ", color_white(), kernel_width, kernel_name, color_reset());
		bench_print_column_pipe();
		const double bpw = (double)QTYPES[qi].bytes / (double)QTYPES[qi].block;
		for (int mi = 0; mi < u->n_ms; mi++) {
			double g = vals[mi];
			if (has_bw) {
				double bw_ps = g * 1e9 * bpw / (2.0 * (double)u->ms[mi]);
				double eff	 = g > 0.0 ? 100.0 * bw_ps / peak_bps : 0.0;
				double score = eff;
				if (u->ms[mi] > 1 && best_gflops[mi] > 0.0 && g > 0.0)
					score = 100.0 * g / best_gflops[mi];
				if (g > 0.0)
					printf("   %6.1f   %s%5.1f%%%s   ", g, color_efficiency(score), eff,
						   color_reset());
				else
					printf("   %6s   %6s   ", "-", "-");
			} else {
				if (g > 0.0)
					printf("   %6.1f   ", g);
				else
					printf("   %6s   ", "-");
			}
			if (mi + 1 < u->n_ms)
				bench_print_column_pipe();
			fflush(stdout);
		}
		printf("\n");
		fflush(stdout);
	}
	return 0;
}

static int bench_mem_one(backend *b, const char *name, void *ud) {
	(void)ud;
	if (!b->mem_bandwidth_probe || !backend_has_cap(b, BCAP_MEM_BANDWIDTH)) {
		printf("\n[%s]  memory bandwidth: not supported by backend\n", name);
		return 0;
	}
	double bw = 0.0;
	if (b->mem_bandwidth_probe(b, &bw) != OK || bw <= 0.0) {
		printf("\n[%s]  memory bandwidth: probe failed\n", name);
		return 0;
	}
	printf("\n[%s]  peak read bandwidth: %.2f GB/s (%.2f GiB/s, measured)\n", name, bw / 1e9,
		   bw / (1024.0 * 1024.0 * 1024.0));
	return 0;
}

typedef struct {
	int			  heads, kv_heads, head_dim, n_ctx, pos, flash;
	kv_quant_type kv_quant;
} attn_bench_cfg;

static double bench_attn_once(backend *b, const buffer *q, const buffer *kc, const buffer *vc,
							  buffer *out, const attn_bench_cfg *c);

static void bench_attn_profile(const char *out_dir, const char *device, backend *b,
							   const attn_bench_cfg *c, int iters, double best_us,
							   const double *times, const buffer *qb, const buffer *kc,
							   const buffer *vc, buffer *ob) {
	char dev_dir[PATH_MAX], raw_path[PATH_MAX], txt_path[PATH_MAX], err[256], dev_name[96],
		case_name[128];
	bench_perf_sanitize(device, dev_name, sizeof(dev_name));
	const char *qn = c->kv_quant == KV_QUANT_Q8_0 ? "q8_0" : "f16";
	snprintf(case_name, sizeof(case_name), "attn_%s_h%d_kv%d_d%d_pos%d_fl%d", qn, c->heads,
			 c->kv_heads, c->head_dim, c->pos, c->flash);
	if (mkdir_p(out_dir, err, sizeof(err)) < 0) {
		fprintf(stderr, "perf log: %s\n", err);
		return;
	}
	snprintf(dev_dir, sizeof(dev_dir), "%s/%s", out_dir, dev_name);
	if (mkdir_p(dev_dir, err, sizeof(err)) < 0) {
		fprintf(stderr, "perf log: %s\n", err);
		return;
	}
	snprintf(raw_path, sizeof(raw_path), "%s/%s.perf.data", dev_dir, case_name);
	snprintf(txt_path, sizeof(txt_path), "%s/%s.txt", dev_dir, case_name);

	const int profile_calls = bench_perf_profile_calls(best_us);
	bool	  started_rec	 = false;
	bool	  started_stat	 = false;
	uint64_t  profile_us	 = 0;
	const char *rec_events	 = NULL;
	const char *stat_events	 = NULL;
	FILE *stat_capture		 = NULL;
	bench_perf_proc rec_proc;
	bench_perf_proc stat_proc;
	memset(&rec_proc, 0, sizeof(rec_proc));
	memset(&stat_proc, 0, sizeof(stat_proc));
	rec_proc.ctl_w = rec_proc.ack_r = -1;
	stat_proc.ctl_w = stat_proc.ack_r = -1;
#if defined(__linux__)
	unlink(raw_path);
	const int mode = bench_perf_probe_mode();
	if (mode != BENCH_PERF_MODE_NONE) {
		stat_events	 = bench_perf_stat_events[mode];
		started_stat = bench_perf_stat_start(&stat_proc, stat_events, &stat_capture);
		if (g_bench_perf_record_mode == BENCH_PERF_MODE_UNSET)
			g_bench_perf_record_mode = mode;
		for (int rm = g_bench_perf_record_mode; rm <= BENCH_PERF_MODE_SW; rm++) {
			rec_events = bench_perf_record_events[rm];
			if (!rec_events)
				break;
			started_rec = bench_perf_rec_start(&rec_proc, rec_events, raw_path);
			if (started_rec) {
				g_bench_perf_record_mode = rm;
				break;
			}
		}
	}
	if (started_rec || started_stat) {
		const uint64_t p0 = time_us();
		for (int call = 0; call < profile_calls; call++)
			bench_attn_once(b, qb, kc, vc, ob, c);
		if (b->synchronize)
			b->synchronize(b);
		profile_us = time_us() - p0;
		if (started_rec)
			bench_perf_proc_finish(&rec_proc, true);
		if (started_stat)
			bench_perf_proc_finish(&stat_proc, true);
	}
#endif
	char  *stat_buf = NULL;
	size_t stat_len = 0;
#if defined(__linux__)
	if (started_stat) {
		stat_buf = bench_perf_read_capture(stat_capture, &stat_len);
		fclose(stat_capture);
		stat_capture = NULL;
	}
#endif
	FILE *fp = fopen(txt_path, "w");
	if (!fp) {
		fprintf(stderr, "perf log: cannot write '%s': %s\n", txt_path, strerror(errno));
		xfree(stat_buf);
		return;
	}
	const int	  nt	 = c->pos + 1;
	const double  flops	 = 4.0 * (double)c->heads * (double)nt * (double)c->head_dim;
	const double  gflops = best_us > 0 ? flops / best_us / 1e3 : 0.0;
	fprintf(fp, "[bench]\n");
	fprintf(fp, "backend=attention\n");
	fprintf(fp, "mode=perf_record\n");
	fprintf(fp, "device=%s\n", device);
	fprintf(fp, "quant=%s\n", qn);
	fprintf(fp, "kv_quant=%s\n", qn);
	fprintf(fp, "heads=%d\n", c->heads);
	fprintf(fp, "kv_heads=%d\n", c->kv_heads);
	fprintf(fp, "head_dim=%d\n", c->head_dim);
	fprintf(fp, "pos=%d\n", c->pos);
	fprintf(fp, "n_pos=%d\n", nt);
	fprintf(fp, "n_ctx=%d\n", c->n_ctx);
	fprintf(fp, "flash=%d\n", c->flash);
	fprintf(fp, "iters=%d\n", iters);
	fprintf(fp, "best_us=%.6f\n", best_us);
	fprintf(fp, "gflops=%.6f\n", gflops);
	fprintf(fp, "profile_mode=%s\n",
			bench_perf_mode_names[g_bench_perf_mode % (int)ARRAY_LEN(bench_perf_mode_names)]);
	fprintf(fp, "profile_frequency=%s\n", BENCH_PERF_SAMPLE_FREQ);
	fprintf(fp, "profile_target_us=%.0f\n", BENCH_PERF_PROFILE_TARGET_US);
	fprintf(fp, "profile_calls=%d\n", profile_calls);
	fprintf(fp, "profile_measured_us=%llu\n", (unsigned long long)profile_us);
	fprintf(fp, "perf_record_events=%s\n", rec_events ? rec_events : "");
	fprintf(fp, "perf_stat_events=%s\n", stat_events ? stat_events : "");
	fprintf(fp, "perf_data_file=%s\n", raw_path);
	fprintf(fp, "perf_record_ok=%d\n", started_rec ? 1 : 0);
	fprintf(fp, "perf_stat_ok=%d\n", started_stat ? 1 : 0);
	fprintf(fp, "\n[iterations]\n");
	fprintf(fp, "iteration\tcall_us\n");
	for (int it = 0; it < iters; it++)
		fprintf(fp, "%d\t%.6f\n", it, times[it]);
	fprintf(fp, "\n[perf_stat]\n");
#if defined(__linux__)
	if (stat_buf && stat_len > 0)
		fwrite(stat_buf, 1, stat_len, fp);
	else
		fprintf(fp, "perf_stat_error=no perf stat data\n");
#else
	fprintf(fp, "perf_stat_error=perf is only supported on Linux\n");
#endif
	fprintf(fp, "\n[perf_report]\n");
#if defined(__linux__)
	if (started_rec && bench_perf_file_has_data(raw_path)) {
		if (!bench_perf_report_to_file(raw_path, fp))
			fprintf(fp, "perf_report_error=perf report failed\n");
	} else {
		fprintf(fp, "perf_error=perf record failed to produce %s\n", raw_path);
	}
#else
	fprintf(fp, "perf_error=perf record is only supported on Linux\n");
#endif
	fclose(fp);
	xfree(stat_buf);
}

static double bench_attn_once(backend *b, const buffer *q, const buffer *kc, const buffer *vc,
							  buffer *out, const attn_bench_cfg *c) {
	uint64_t	t0	  = time_us();
	float		scale = 1.0f / sqrtf((float)c->head_dim);
	status_code s = b->attention(b, q, kc, vc, out, 0, c->pos, c->heads, c->kv_heads, c->head_dim,
								 c->n_ctx, c->flash, scale, c->kv_heads);
	if (b->synchronize)
		b->synchronize(b);
	(void)s;
	return (double)(time_us() - t0);
}

typedef struct {
	int			iters;
	const char *perf_out_dir;
} attn_bench_ud;

static int bench_attn_one(backend *b, const char *name, void *ud) {
	const attn_bench_ud *au = ud;
	int					 iters	 = au->iters;
	static const attn_bench_cfg shapes[] = {
		{8, 4, 64, 256, 127, 0, KV_QUANT_F16},	   {32, 8, 128, 2048, 511, 0, KV_QUANT_F16},
		{8, 1, 256, 4096, 2047, 0, KV_QUANT_F16},  {16, 4, 64, 1024, 255, 0, KV_QUANT_F16},
		{32, 8, 128, 2048, 1023, 0, KV_QUANT_F16},
	};
	static const kv_quant_type quants[] = {KV_QUANT_F16, KV_QUANT_Q8_0};
	printf("\n[%s]  attention latency  best-of-%d  (lower us/call is faster)\n", name, iters);
	if (!b->attention || !b->kv_alloc || !b->kv_put) {
		printf("  SKIPPED: backend has no attention/kv ops\n");
		return 0;
	}
	double peak_bps = 0.0;
	int	   has_bw	= b->mem_bandwidth_probe && backend_has_cap(b, BCAP_MEM_BANDWIDTH) &&
					  b->mem_bandwidth_probe(b, &peak_bps) == OK && peak_bps > 0.0;
	if (has_bw)
		printf("  peak read bandwidth: %.2f GB/s (measured)\n", peak_bps / 1e9);
	printf("  %-39s %12s %12s", "config", "us/call", "GFLOP/s");
	if (has_bw)
		printf(" %7s", "eff%");
	printf("\n");
	for (unsigned qi = 0; qi < sizeof(quants) / sizeof(quants[0]); qi++)
		for (unsigned si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
			for (int fl = 0; fl < 2; fl++) {
				attn_bench_cfg c = shapes[si];
				c.flash			 = fl;
				c.kv_quant		 = quants[qi];
				const char *qn	 = c.kv_quant == KV_QUANT_Q8_0 ? "q8_0" : "f16";
				if (c.kv_quant == KV_QUANT_Q8_0 && !backend_has_cap(b, BCAP_KV_QUANT_Q8_0))
					continue;
				int n	= c.heads * c.head_dim;
				int nkv = c.kv_heads * c.head_dim;
				int nt	= c.pos + 1;

				seed_test_rng(0xA77EULL + ((uint64_t)c.heads * 131) + ((uint64_t)c.head_dim * 17) +
							  ((uint64_t)c.kv_heads * 7) + (uint64_t)c.pos);
				float *q = xmalloc((size_t)n * sizeof(float));
				fill_random_f32(q, n, 1.0f);

				kv_desc kvd = {.n_ctx		= c.n_ctx,
							   .n_kv_heads	= c.kv_heads,
							   .head_dim	= c.head_dim,
							   .n_layers	= 1,
							   .n_kv_layers = 1,
							   .kv_quant	= c.kv_quant};
				buffer	kc = {0}, vc = {0}, ki = {0}, vi = {0}, qb = {0}, ob = {0};
				if (b->kv_alloc(b, &kvd, &kc, &vc) != OK ||
					b->buffer_alloc_scratch(b, (size_t)nkv * sizeof(float), &ki) != OK ||
					b->buffer_alloc_scratch(b, (size_t)nkv * sizeof(float), &vi) != OK ||
					b->buffer_alloc_scratch(b, (size_t)n * sizeof(float), &qb) != OK ||
					b->buffer_alloc_scratch(b, (size_t)n * sizeof(float), &ob) != OK) {
					printf("  h=%d kv=%d d=%d pos=%d %s fl=%d  SETUP-FAIL\n", c.heads, c.kv_heads,
						   c.head_dim, c.pos, qn, c.flash);
					xfree(q);
					continue;
				}
				float *kv_one = xmalloc((size_t)nkv * sizeof(float));
				for (int t = 0; t < nt; t++) {
					fill_random_f32(kv_one, nkv, 1.0f);
					b->buffer_write_f32(b, &ki, kv_one, nkv);
					fill_random_f32(kv_one, nkv, 1.0f);
					b->buffer_write_f32(b, &vi, kv_one, nkv);
					b->kv_put(b, &kc, &vc, 0, t, &ki, &vi, c.kv_heads, c.head_dim, c.n_ctx,
							  c.kv_heads);
				}
				xfree(kv_one);
				b->buffer_write_f32(b, &qb, q, n);
				xfree(q);

				for (int i = 0; i < 2; i++)
					bench_attn_once(b, &qb, &kc, &vc, &ob, &c);
				double *times = au->perf_out_dir ? xmalloc((size_t)iters * sizeof(double)) : NULL;
				double  best_us = 1e300;
				for (int i = 0; i < iters; i++) {
					double us = bench_attn_once(b, &qb, &kc, &vc, &ob, &c);
					if (times)
						times[i] = us;
					if (us < best_us)
						best_us = us;
				}
				double flops  = 4.0 * (double)c.heads * (double)nt * (double)c.head_dim;
				double gflops = best_us > 0 ? flops / best_us / 1e3 : 0.0;
				printf("  h=%-3d kv=%-2d d=%-4d pos=%-5d %-4s fl=%d %12.1f %12.2f", c.heads,
					   c.kv_heads, c.head_dim, c.pos, qn, c.flash, best_us, gflops);
				if (has_bw) {
					double kv_bytes = (double)c.kv_heads * (double)nt *
									  (double)kv_row_bytes(c.kv_quant, c.head_dim) * 2.0;
					double bw		= best_us > 0 ? kv_bytes * 1e6 / best_us : 0.0;
					double eff		= 100.0 * bw / peak_bps;
					printf(" %6.1f%%", eff);
				}
				printf("\n");
				fflush(stdout);
				if (au->perf_out_dir)
					bench_attn_profile(au->perf_out_dir, name, b, &c, iters, best_us, times, &qb, &kc,
									   &vc, &ob);
				xfree(times);

				b->buffer_free(b, &kc);
				b->buffer_free(b, &vc);
				b->buffer_free(b, &ki);
				b->buffer_free(b, &vi);
				b->buffer_free(b, &qb);
				b->buffer_free(b, &ob);
			}
	return 0;
}

static int bench_dequant_one(backend *b, const char *name, void *ud) {
	int iters = *(int *)ud;
	printf("\n[%s]  dequant throughput  best-of-%d\n", name, iters);
	if (!b->dequant_row) {
		printf("  SKIPPED: backend has no dequant_row\n");
		return 0;
	}
	int name_width = qtype_name_width();
	printf("  %-*s %10s %10s\n", name_width, "quant", "GB/s", "Gelem/s");
	for (int qi = 0; qi < QTYPES_N; qi++) {
		const qtype_info *qt = &QTYPES[qi];
		if (qt->type == GGML_TYPE_F32 || qt->type == GGML_TYPE_F16 || qt->type == GGML_TYPE_BF16)
			continue;
		int	   n_elems	= qt->block * 1024;
		int	   n_blocks = n_elems / qt->block;
		void  *blocks	= xcalloc((size_t)n_blocks, qt->bytes);
		float *dst		= xmalloc((size_t)n_elems * sizeof(float));
		seed_test_rng(0xDE9ULL + qt->type);
		fill_random_blocks(blocks, n_blocks, qt->bytes, qt->type);
		if (b->dequant_row(b, qt->type, blocks, n_elems, dst) != OK) {
			printf("  %-*s  SKIPPED (no native dequant)\n", name_width, qt->name);
			xfree(blocks);
			xfree(dst);
			continue;
		}
		for (int i = 0; i < 2; i++)
			b->dequant_row(b, qt->type, blocks, n_elems, dst);
		if (b->synchronize)
			b->synchronize(b);
		uint64_t best_us = UINT64_MAX;
		for (int i = 0; i < iters; i++) {
			uint64_t t0 = time_us();
			b->dequant_row(b, qt->type, blocks, n_elems, dst);
			if (b->synchronize)
				b->synchronize(b);
			uint64_t dt = time_us() - t0;
			if (dt < best_us)
				best_us = dt;
		}
		size_t in_bytes = (size_t)n_blocks * qt->bytes;
		double gbs		= best_us > 0 ? (double)in_bytes / (double)best_us / 1e3 : 0.0;
		double gels		= best_us > 0 ? (double)n_elems / (double)best_us / 1e3 : 0.0;
		printf("  %-*s %10.1f %10.1f\n", name_width, qt->name, gbs, gels);
		fflush(stdout);
		xfree(blocks);
		xfree(dst);
	}
	return 0;
}

static size_t tok_corpus_repetitive(char *out, size_t need) {
	static const char *words[] = {
		"The quick brown fox jumps over the lazy dog. ",
		"Please remember this exact phrase and continue with more words. ",
		"0123456789 !@#$ Oxcafe\xc3\xa9 \xe6\xb5\xaa\xe6\xbc\xab ",
		"Implementation details matter when measuring throughput. ",
		"\xe6\xa8\xa1\xe5\x9e\x8b\xe6\x8e\xa8\xe7\x90\x86 benchmark suite. ",
	};
	size_t	 at = 0;
	unsigned wi = 0;
	while (at < need) {
		const char *wseg = words[wi++ % ARRAY_LEN(words)];
		size_t		wl	 = strlen(wseg);
		if (at + wl > need)
			break;
		memcpy(out + at, wseg, wl);
		at += wl;
	}
	out[at] = '\0';
	return at;
}

static size_t tok_corpus_high_entropy(char *out, size_t need) {
	static const char alpha[] =
		"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,'-\n";
	const size_t na = sizeof(alpha) - 1;
	uint64_t	 st = 0x9E3779B97F4A7C15ULL;
	size_t		 at = 0;
	while (at < need) {
		st ^= st << 13;
		st ^= st >> 7;
		st ^= st << 17;
		out[at++] = alpha[st % na];
	}
	out[at] = '\0';
	return at;
}

static int bench_tok_corpus(tokenizer *tok, const char *label, const char *corpus, size_t at,
							int iters) {
	int32_t *ids = xmalloc((at * 2 + 16) * sizeof(int32_t));
	int		 n	 = tokenizer_encode_with_specials(tok, corpus, 0, ids, (int)(at * 2 + 16), NULL);
	if (n <= 0) {
		fprintf(stderr, "tokenizer bench: encode failed\n");
		xfree(ids);
		return 1;
	}
	uint64_t enc_best = UINT64_MAX;
	for (int i = 0; i < 2 + iters; i++) {
		uint64_t t0 = time_us();
		n			= tokenizer_encode_with_specials(tok, corpus, 0, ids, (int)(at * 2 + 16), NULL);
		uint64_t dt = time_us() - t0;
		if (i >= 2 && dt < enc_best)
			enc_best = dt;
	}
	char	*rt		  = xmalloc(at + 64);
	int		 dl		  = -1;
	uint64_t dec_best = UINT64_MAX;
	for (int i = 0; i < 2 + iters; i++) {
		uint64_t t0 = time_us();
		dl			= tokenizer_decode(tok, ids, n, rt, (int)(at + 64), NULL);
		uint64_t dt = time_us() - t0;
		if (i >= 2 && dt < dec_best)
			dec_best = dt;
	}
	printf(
		"  %-12s %5.0f KiB -> %7d ids   encode %8.1f us %7.1f MB/s %8.0f ids/s   decode %7.1f us "
		"%6.1f MB/s  (roundtrip %s)\n",
		label, (double)at / 1024.0, n, (double)enc_best, (double)at / (double)enc_best,
		(double)n / (double)enc_best * 1e6, (double)dec_best, (double)at / (double)dec_best,
		(dl == (int)at && memcmp(rt, corpus, at) == 0) ? "exact" : "MISMATCH");
	xfree(ids);
	xfree(rt);
	return 0;
}

static int bench_tokenizer(int iters) {
	synth_suite_common_init();

	gguf_ctx  g;
	tokenizer tok;
	memset(&g, 0, sizeof(g));
	memset(&tok, 0, sizeof(tok));
	if (loader_load(&g, synth_chat_model_path) != OK || tokenizer_init(&tok, &g) != OK) {
		fprintf(stderr, "tokenizer bench: failed to load %s\n", synth_chat_model_path);
		return 1;
	}

	size_t need	  = 256 * 1024;
	char  *corpus = xmalloc(need + 1);
	int	   rc	  = 0;

	printf("\n[tokenizer] best-of-%d\n", iters);
	rc |= bench_tok_corpus(&tok, "repetitive", corpus, tok_corpus_repetitive(corpus, need), iters);
	rc |= bench_tok_corpus(&tok, "high-entropy", corpus, tok_corpus_high_entropy(corpus, need),
						   iters);

	xfree(corpus);
	tokenizer_free(&tok);
	gguf_free(&g);
	return rc;
}

static void bench_noop_token(int32_t id, const char *piece, int pn, void *ud) {
	(void)id;
	(void)piece;
	(void)pn;
	(void)ud;
}

typedef struct {
	int n_prefill, n_decode;
} e2e_bench_ud;

static int bench_e2e_one(backend *b, const char *name, void *ud) {
	e2e_bench_ud *u = ud;
	(void)b;
	synth_suite_common_init();

	char device[64];
	backend_format_device(name, 0, device, sizeof(device));

	config cfg	   = config_defaults();
	cfg.device	   = device;
	cfg.model	   = synth_chat_model_path;
	cfg.use_mmap   = false;
	cfg.flash_attn = false;
	cfg.ctx_size   = u->n_prefill + u->n_decode + 64;
	cfg.seed	   = 7;

	context c;
	memset(&c, 0, sizeof(c));
	if (context_init(&c, &cfg) != OK) {
		printf("\n[%s] e2e: context_init failed\n", name);
		return 1;
	}

	char prompt[2048];
	snprintf(prompt, sizeof(prompt), "user: please remember this exact phrase %d\nassistant:", 42);
	int32_t ids[2048];
	int		n = tokenizer_encode_with_specials(&c.tok, prompt, 0, ids, 2048, NULL);
	if (n <= 0)
		n = 64;
	if (n > u->n_prefill)
		n = u->n_prefill;

	sampler_params sp;
	sp.temperature	  = 0.0f;
	sp.top_k		  = 1;
	sp.top_p		  = 1.0f;
	sp.min_p		  = 0.0f;
	sp.repeat_penalty = 1.0f;
	sp.repeat_last_n  = 64;

	prefill_result pf		   = context_prefill_tokens(&c, ids, n, "prefill", true);
	double		   prefill_tps = pf.rc >= 0 ? pf.tps : 0.0;

	context_reset(&c);
	uint64_t t0		 = time_us();
	int		 gen	 = context_completion(&c, prompt, u->n_decode, &sp, bench_noop_token, NULL);
	uint64_t turn_us = time_us() - t0;

	double turn_tps = (gen > 0 && turn_us > 0) ? (double)gen / (double)turn_us * 1e6 : 0.0;
	printf("\n[%s] e2e prefill=%d gen=%d\n", name, n, gen);
	printf("  prefill: %8.1f tok/s\n", prefill_tps);
	printf("  turn:    %8.1f tok/s (prefill+%d gen)\n", turn_tps, gen >= 0 ? gen : 0);

	context_free(&c);
	return 0;
}

int run_bench_mode(int argc, char **argv, test_device *devs, int n_devs) {
	int		  n = 4096, k = 4096, iters = 5;
	int		  attn_iters = 200;
	int		  ms[8], n_ms = 0;
	const int def_ms[] = {1, 32, 128};
	for (unsigned i = 0; i < sizeof(def_ms) / sizeof(def_ms[0]); i++)
		ms[n_ms++] = def_ms[i];
	int			n_prefill = 128, n_decode = 32;
	const char *perf_out_dir = NULL;

	const char *which = "matmul";
	for (int ai = 1; ai < argc; ai++) {
		if (strcmp(argv[ai], "--bench") == 0 || strcmp(argv[ai], "--all") == 0)
			continue;
		if (strcmp(argv[ai], "--n") == 0 && ai + 1 < argc) {
			n = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--k") == 0 && ai + 1 < argc) {
			k = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--iters") == 0 && ai + 1 < argc) {
			iters = attn_iters = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--n-prefill") == 0 && ai + 1 < argc) {
			n_prefill = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--n-decode") == 0 && ai + 1 < argc) {
			n_decode = atoi(argv[++ai]);
		} else if (strcmp(argv[ai], "--perf-out-dir") == 0 && ai + 1 < argc) {
			perf_out_dir = argv[++ai];
		} else if (strcmp(argv[ai], "--m") == 0) {
			n_ms = 0;
			while (ai + 1 < argc && argv[ai + 1][0] != '-') {
				if (n_ms < 8)
					ms[n_ms++] = atoi(argv[++ai]);
				else
					ai++;
			}
		} else if (strcmp(argv[ai], "matmul") == 0 || strcmp(argv[ai], "attn") == 0 ||
				   strcmp(argv[ai], "tok") == 0 || strcmp(argv[ai], "tokenize") == 0 ||
				   strcmp(argv[ai], "dequant") == 0 || strcmp(argv[ai], "e2e") == 0 ||
				   strcmp(argv[ai], "mem") == 0 || strcmp(argv[ai], "bw") == 0 ||
				   strcmp(argv[ai], "bandwidth") == 0 || strcmp(argv[ai], "all") == 0) {
			if (strcmp(argv[ai], "tokenize") == 0)
				which = "tok";
			else if (strcmp(argv[ai], "bw") == 0 || strcmp(argv[ai], "bandwidth") == 0)
				which = "mem";
			else
				which = argv[ai];
		} else if (argv[ai][0] == '-' && strcmp(argv[ai], "--bench") != 0 &&
				   strcmp(argv[ai], "--all") != 0) {
			fprintf(stderr, "unknown bench option: %s\n", argv[ai]);
			usage(argv[0]);
			return 1;
		} else if (argv[ai][0] != '-') {
			if (!test_find_device(devs, n_devs, argv[ai])) {
				fprintf(stderr, "unknown bench target '%s'\n", argv[ai]);
				usage(argv[0]);
				return 1;
			}
		}
	}

	if (strcmp(which, "tok") == 0)
		return bench_tokenizer(iters);

	if (strcmp(which, "all") == 0) {
		int rc = bench_tokenizer(iters);
		if (rc != 0)
			return rc;
	}

	matmul_bench_ud mu = {
		.n = n, .k = k, .ms = {0}, .n_ms = n_ms, .iters = iters, .perf_out_dir = perf_out_dir};
	for (int i = 0; i < n_ms; i++)
		mu.ms[i] = ms[i];
	if (strcmp(which, "matmul") == 0 || strcmp(which, "all") == 0)
		bench_for_each_backend(argc, argv, devs, n_devs, bench_matmul_one, &mu);
	attn_bench_ud ab = {.iters = attn_iters, .perf_out_dir = perf_out_dir};
	if (strcmp(which, "attn") == 0 || strcmp(which, "all") == 0)
		bench_for_each_backend(argc, argv, devs, n_devs, bench_attn_one, &ab);
	if (strcmp(which, "mem") == 0 || strcmp(which, "all") == 0)
		bench_for_each_backend(argc, argv, devs, n_devs, bench_mem_one, NULL);
	if (strcmp(which, "dequant") == 0 || strcmp(which, "all") == 0)
		bench_for_each_backend(argc, argv, devs, n_devs, bench_dequant_one, &iters);
	if (strcmp(which, "e2e") == 0 || strcmp(which, "all") == 0) {
		e2e_bench_ud eu = {.n_prefill = n_prefill, .n_decode = n_decode};
		bench_for_each_backend(argc, argv, devs, n_devs, bench_e2e_one, &eu);
	}
	return 0;
}
