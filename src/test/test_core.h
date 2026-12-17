#ifndef TEST_CORE_H
#define TEST_CORE_H

#include "backend/backend.h"
#include "common.h"
#include "compute.h"
#include "kvcache.h"
#include "log.h"
#include "model.h"
#include "moe/moe_stream.h"
#include "profile.h"
#include "recipe.h"
#include "sampler.h"
#include "tokenizer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS_EXACT 1e-5f

#define RTOL_EXACT 1e-3f
#define RTOL_LOOSE 4e-3f
#define ATOL_EXACT 1e-4f
#define ATOL_LOOSE 4e-4f
#define RTOL_NORM_LOOSE 1e-6f

#define ATOL_KV_QUANT 6e-3f
#define RTOL_KV_QUANT 3e-2f
#define ATOL_BATCH 5e-4f
#define RTOL_BATCH 1e-5f

#define NULL_MAGNITUDE 1e-30f
#define REF_MAGNITUDE_MIN 1e-6f
#define ARCH_GENERATE_N_DECODE 3

#define MAX_RESULTS_PER_FAMILY 512
#define V_COUNT 3

#define TEST_MAX_DEVICES (BACKEND_MAX * 8)

typedef struct {
	char spec[BACKEND_DEVICE_NAME_MAX];
	char backend[BACKEND_DEVICE_NAME_MAX];
	int	 index;
} test_device;

typedef enum {
	V_PASS = 0,
	V_FAIL = 1,
	V_SKIP = 2,
} verdict;

typedef enum {
	OPFAM_MATMUL = 0,
	OPFAM_EMBD_LOOKUP,
	OPFAM_RMSNORM,
	OPFAM_RMSNORM_PER_HEAD,
	OPFAM_RMSNORM_NOWEIGHT,
	OPFAM_ROPE,
	OPFAM_ROPE_EXT,
	OPFAM_ADD_INPLACE,
	OPFAM_FFN_ACTIVATE,
	OPFAM_FFN_ACTIVATE_EX,
	OPFAM_ATTENTION,
	OPFAM_ATTENTION_SWA,
	OPFAM_ATTENTION_MLA,
	OPFAM_KV_PUT,
	OPFAM_ARGMAX,
	OPFAM_ARCH_LAYER,
	OPFAM_ARCH_PIPELINE,
	OPFAM_QUANT,
	OPFAM_DEQUANT_PARITY,
	OPFAM_DEQUANT_WEIGHT,
	OPFAM_ARCH_DECODE,
	OPFAM_ARCH_COMPOUND,
	OPFAM_ARCH_GENERATE,
	OPFAM_MATMUL_RESIDUAL,
	OPFAM_MATMUL_FFN_DOWN,
	OPFAM_ROPE_QK,
	OPFAM_BATCH_PARITY,
	OPFAM_EDGE_CASE,
	OPFAM_REPACK_PARITY,
	OPFAM_KV_QUANT_PARITY,
	OPFAM_RMSNORM_ADD,
	OPFAM_PLE_COMBINE,
	OPFAM_SAMPLER,
	OPFAM_TOKENIZER,
	OPFAM_HYBRID_STATE,
	OPFAM_ORCHESTRATION,
	OPFAM_MOE_STREAM,
	OPFAM_TOOLCALL,
	OPFAM_REAL_SHAPE,
	OPFAM_HCS,
	OPFAM_MEMPOOL,
	OPFAM_MOE_TIER,
	OPFAM_PLAN,
	OPFAM_HC_INIT,
	OPFAM_HC_PRE,
	OPFAM_HC_POST,
	OPFAM_HC_FINAL,
	OPFAM_KDA,
	OPFAM_MLA_ABSORBED,
	OPFAM_GDN,
	OPFAM_COUNT
} op_family;

typedef struct {
	int calls;
	int cnt[V_COUNT];

} op_stat;

typedef struct {
	char	label[160];
	verdict v;
	char	detail[256];

	char debug[512];
} result_entry;

typedef struct {
	const char *name;
	uint32_t	type;
	int			block;
	size_t		bytes;
} qtype_info;

extern int g_pass, g_fail, g_skip;

extern const qtype_info QTYPES[];
extern const int		QTYPES_N;
int						qtype_name_width(void);

void		color_init(void);
const char *verdict_str(verdict v);
const char *verdict_color(verdict v);
const char *color_reset(void);
const char *color_dim(void);
const char *color_bold(void);
const char *color_gray(void);
const char *color_white(void);
const char *color_efficiency(double eff);
const char *op_family_name(op_family f);
void		stats_reset(void);
void		compute_debug(const float *y_ref, const float *y_got, int n);
void		record_result(op_family fam, const char *label, verdict v, const char *detail);
void		record_resultf(op_family fam, const char *label, int ok, const char *fmt, ...);
void		flush_family(op_family fam);
float		max_abs_diff_at(const float *a, const float *b, int n, int *at);
float		max_abs_val(const float *a, int n);
int			count_nonfinite(const float *a, int n);
void		describe_nonfinite(const float *a, int n, int stride_hint, char *out, size_t out_sz);
float max_combined_ratio_at(const float *a, const float *b, int n, float atol, float rtol, int *at);
verdict		classify_output(const char *tol_kind, const float *y_ref, const float *y_got, int n,
							status_code tgt_status, char *detail, size_t detail_sz);
verdict		classify_batch_numeric(const float *a, const float *b, int n, char *detail,
								   size_t detail_sz);
uint32_t	next_u32(void);
void		seed_test_rng(uint64_t s);
void		fill_random_blocks(void *blocks, int n_blocks, size_t block_bytes, uint32_t type);
void		fill_random_f32(float *x, int n, float scale);
void		fill_random_f16(uint16_t *x, int n);
void		fill_random_bf16(uint16_t *x, int n);
float		test_f16_to_f32(uint16_t h);
uint16_t	test_f32_to_f16(float f);
status_code test_repack(backend *b, uint32_t src_type, const void *src, void *dst, int n_rows,
						int k);
int			test_repack_base_type(uint32_t type, uint32_t *base_type_out);
int			test_repack_n_align(uint32_t type);
void *test_make_weight(backend *b, const qtype_info *qt, int n_rows, int k, size_t *out_bytes);
void *test_make_weight_base(backend *b, const qtype_info *qt, int n_rows, int k, size_t *out_bytes,
							void **base_out);

void test_parity_compare(op_family fam, const char *label, const float *y_ref, const float *y_got,
						 int n, const char *tol_kind);
void test_batch_consistency_compare(op_family fam, const char *label, const float *a,
									const float *b, int n);
void test_parity_compare_status(op_family fam, const char *label, const float *y_ref,
								const float *y_got, int n, status_code s_tgt);
void print_summary_table(void);
void print_final_results(void);
int	 matches_name(int argc, char **argv, const char *name);
int	 wants_all(int argc, char **argv);
void usage(const char *prog);

#define TEST_REFERENCE_DEVICE "cpu_scalar0"

typedef struct {
	const char *targets[TEST_MAX_DEVICES];
	int			n_targets;
} device_selection;

int test_parse_device_selection(int argc, char **argv, const test_device *devs, int n_devs,
								device_selection *sel);
int test_enum_devices(test_device *out, int max);
const test_device *test_find_device(const test_device *devs, int n, const char *spec);

status_code test_device_create(const test_device *d, backend **out);
backend	   *test_reference_create(const test_device *devs, int n_devs);

int	 run_per_op_mode(int argc, char **argv, test_device *devs, int n_devs);
void run_per_op_tests(backend *ref, backend *tgt);
void run_arch_tests(backend *ref, backend *tgt);

void		synth_suite_env_init(void);
void		synth_suite_common_init(void);
void		synth_apply_config(void);
extern char synth_fixture_dir[256];
extern char synth_chat_model_path[512];
extern char synth_lfm2_model_path[512];
extern char synth_dsa_model_path[512];
void		run_sampler_tests(void);
void		run_tokenizer_tests(void);
void		run_jinja_tests(void);
void		run_hybrid_state_tests(backend *ref);
void		run_orchestration_tests(void);
void		run_moe_stream_tests(void);
void		run_toolcall_tests(void);
void		run_hcs_tests(void);
void		run_mempool_tests(void);
void		run_moe_tier_tests(void);
void		run_plan_tests(void);
void		run_gguf_tests(void);
void		run_portability_tests(void);
#if defined(__APPLE__)
void run_host_memory_tests(void);
#endif
void run_model_lifecycle_tests(void);
void run_decision_tests(void);
void run_server_task_tests(void);
void test_quant_determinism(backend *ref, const qtype_info *qt);
void test_quant_finiteness(backend *ref, const qtype_info *qt);
void test_quant_q8_0_roundtrip(backend *ref);
void run_repack_parity_tests(backend *ref, backend *tgt);
void test_dequant_parity_cross(backend *ref, backend *tgt, const qtype_info *qt, int dim, int n);
void test_dequant_weight_parity(backend *ref, backend *tgt, const qtype_info *qt, int k,
								int n_rows);
int	 run_bench_mode(int argc, char **argv, test_device *devs, int n_devs);
int	 run_arch_cross_mode(int argc, char **argv, test_device *devs, int n_devs);

#endif
