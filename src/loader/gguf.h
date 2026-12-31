#ifndef GGUF_H
#define GGUF_H

#include <stdio.h>
#include <sys/types.h>

#include "common.h"

#define GGUF_MAGIC 0x46554747u
#define GGUF_VERSION 3u
#define GGUF_LAYER_EAGER (-1)
#define GGUF_LAYER_GLOBAL (-2)
#define GGUF_EAGER_F32_MAX_BYTES ((size_t)(16 << 20))

typedef enum {
	GGUF_TYPE_U8 = 0,
	GGUF_TYPE_I8,
	GGUF_TYPE_U16,
	GGUF_TYPE_I16,
	GGUF_TYPE_U32,
	GGUF_TYPE_I32,
	GGUF_TYPE_F32,
	GGUF_TYPE_BOOL,
	GGUF_TYPE_STRING,
	GGUF_TYPE_ARRAY,
	GGUF_TYPE_U64,
	GGUF_TYPE_I64,
	GGUF_TYPE_F64,
} gguf_type;

typedef enum {
	GGML_TYPE_F32	  = 0,
	GGML_TYPE_F16	  = 1,
	GGML_TYPE_Q4_0	  = 2,
	GGML_TYPE_Q4_1	  = 3,
	GGML_TYPE_Q4_2	  = 4,
	GGML_TYPE_Q4_3	  = 5,
	GGML_TYPE_Q5_0	  = 6,
	GGML_TYPE_Q5_1	  = 7,
	GGML_TYPE_Q8_0	  = 8,
	GGML_TYPE_Q8_1	  = 9,
	GGML_TYPE_Q2_K	  = 10,
	GGML_TYPE_Q3_K	  = 11,
	GGML_TYPE_Q4_K	  = 12,
	GGML_TYPE_Q5_K	  = 13,
	GGML_TYPE_Q6_K	  = 14,
	GGML_TYPE_Q8_K	  = 15,
	GGML_TYPE_IQ2_XXS = 16,
	GGML_TYPE_IQ2_XS  = 17,
	GGML_TYPE_IQ3_XXS = 18,
	GGML_TYPE_IQ1_S	  = 19,
	GGML_TYPE_IQ4_NL  = 20,
	GGML_TYPE_IQ3_S	  = 21,
	GGML_TYPE_IQ2_S	  = 22,
	GGML_TYPE_IQ4_XS  = 23,
	GGML_TYPE_IQ1_M	  = 29,
	GGML_TYPE_BF16	  = 30,
	GGML_TYPE_TQ1_0	  = 34,
	GGML_TYPE_TQ2_0	  = 35,
	GGML_TYPE_Q1_0	  = 41,
	GGML_TYPE_Q2_0	  = 42,

	GGML_TYPE_Q8_0_REPACKED	   = 0x43,
	GGML_TYPE_Q4_0_REPACKED	   = 0x44,
	GGML_TYPE_IQ3_S_REPACKED   = 0x45,
	GGML_TYPE_IQ4_NL_REPACKED  = 0x46,
	GGML_TYPE_Q4_K_REPACKED	   = 0x47,
	GGML_TYPE_Q5_K_REPACKED	   = 0x48,
	GGML_TYPE_Q6_K_REPACKED	   = 0x49,
	GGML_TYPE_Q4_1_REPACKED	   = 0x4A,
	GGML_TYPE_Q5_0_REPACKED	   = 0x4B,
	GGML_TYPE_Q5_1_REPACKED	   = 0x4C,
	GGML_TYPE_IQ2_XXS_REPACKED = 0x4D,
	GGML_TYPE_IQ2_S_REPACKED   = 0x4E,
	GGML_TYPE_IQ3_XXS_REPACKED = 0x4F,
	GGML_TYPE_IQ4_XS_REPACKED  = 0x50,
	GGML_TYPE_Q3_K_REPACKED	   = 0x51,
	GGML_TYPE_F32_REPACKED	   = 0x52,
	GGML_TYPE_F16_REPACKED	   = 0x53,
	GGML_TYPE_BF16_REPACKED	   = 0x54,
	GGML_TYPE_Q2_K_REPACKED	   = 0x55,
	GGML_TYPE_IQ2_XS_REPACKED  = 0x56,
	GGML_TYPE_IQ1_S_REPACKED   = 0x57,
	GGML_TYPE_IQ1_M_REPACKED   = 0x58,
	GGML_TYPE_TQ1_0_REPACKED   = 0x59,
	GGML_TYPE_TQ2_0_REPACKED   = 0x5A,
	GGML_TYPE_Q1_0_REPACKED	   = 0x5B,
	GGML_TYPE_Q2_0_REPACKED	   = 0x5C,

} ggml_type;

typedef enum {
	QUANT_ACT_NONE = 0,
	QUANT_ACT_Q8_0 = 1,
	QUANT_ACT_Q8_1 = 2,
	QUANT_ACT_Q8_K = 3,
} quant_act_class;

typedef void (*quant_repack_fn)(const void *, void *, int, int, int);
typedef void (*quant_dequant_fn)(const void *, size_t, float *);
typedef void (*quant_qonly_fn)(const void *, const void *, size_t, float *, int, int, int, int);
typedef void (*quant_grouped_fn)(int, int, int, void *);

typedef struct {
	uint32_t		 type;
	const char		*name;
	size_t			 block_elems;
	size_t			 block_bytes;
	uint32_t		 repacked_type;
	uint32_t		 base_type;
	size_t			 rows;
	size_t			 group_bytes;
	quant_repack_fn	 repack_fn;
	quant_act_class	 act_class;
	uint8_t			 has_min;
	uint8_t			 is_block32;
	uint8_t			 bits;
	quant_dequant_fn dequant_fn;
	quant_qonly_fn	 qonly_fn;
	quant_grouped_fn grouped_fn;
} quant_type_info;

const quant_type_info *quant_type_info_for(uint32_t type);

typedef struct {
	uint64_t	len;
	const char *data;
} gguf_str;

typedef struct {
	char		name[128];
	uint32_t	n_dims;
	uint64_t	dims[4];
	uint32_t	type;
	uint64_t	offset;
	const void *data;
	void	   *data_alloc;
	size_t		byte_size;
	uint8_t		loaded;
} gguf_tensor;

typedef struct {
	const char *key;
	size_t		idx;
	int			used;
} gguf_strtab_entry;

typedef struct gguf_ctx {
	int				   fd;
	void			  *map;
	size_t			   map_size;
	int				   map_is_heap;
	int				   owns_tensor_data;
	int				   valid;
	char			 **kv_keys;
	uint32_t		  *kv_types;
	uint64_t		  *kv_vals;
	gguf_str		  *kv_strs;
	uint32_t		  *kv_arr_type;
	uint64_t		  *kv_arr_len;
	void			 **kv_arr_data;
	size_t			   n_kv;
	gguf_tensor		  *tensors;
	size_t			   n_tensors;
	const void		  *data_start;
	size_t			   data_size;
	uint64_t		   data_file_offset;
	uint32_t		   version;
	gguf_strtab_entry *tensor_hash;
	size_t			   tensor_hash_cap;
	gguf_strtab_entry *kv_hash;
	size_t			   kv_hash_cap;
	str_arena		   strs;
	int				   sparse_fd;
	int				   sparse_direct_fd;
	size_t			   sparse_align;
	int				  *layer_bucket_offsets;
	int				  *layer_bucket_indices;
	int				   max_layer_bucket;
	int				   layer_buckets_built;
} gguf_ctx;

const char *ggml_type_name(uint32_t t);
bool		ggml_type_loadable(uint32_t t);
size_t		ggml_row_size(uint32_t type, size_t n);
int			ggml_type_block_info(uint32_t type, size_t *block_elems, size_t *block_bytes);

extern const uint32_t ggml_iq3s_grid[512];
extern const uint64_t ggml_iq2xxs_grid[256];
extern const uint64_t ggml_iq2s_grid[1024];
extern const uint32_t ggml_iq3xxs_grid[256];
extern const uint64_t ggml_iq2xs_grid[512];
extern const uint64_t ggml_iq1s_grid[2048];
extern const uint8_t  ggml_ksigns_iq2xs[128];

static inline uint32_t wtype_to_q8type(uint32_t w_type) {
	switch (w_type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_Q8_0:
		return GGML_TYPE_Q8_0;
	case GGML_TYPE_Q4_1:
		return GGML_TYPE_Q8_1;
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q5_K:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_IQ3_S:
		return GGML_TYPE_Q8_K;
	default:
		return 0;
	}
}

void		gguf_ctx_init(gguf_ctx *ctx);
void		gguf_ctx_build_index(gguf_ctx *ctx);
status_code gguf_parse(gguf_ctx *ctx, void *data, size_t fsize, int fd, void *map_ptr,
					   int header_only);
void		gguf_move(gguf_ctx *dst, gguf_ctx *src);

ssize_t gguf_pread_full(int fd, void *dst, size_t len, uint64_t file_off);

status_code gguf_sparse_alloc_tensors(gguf_ctx *ctx, const char *path);

status_code gguf_sparse_read_tensors(gguf_ctx *ctx, int layer);

status_code gguf_sparse_read_tensor(gguf_ctx *ctx, gguf_tensor *t);
status_code gguf_sparse_load_tensor(gguf_ctx *ctx, gguf_tensor *t);

status_code gguf_layer_tensor_list(gguf_ctx *ctx, int layer, const int **indices, size_t *count);

int gguf_tensor_is_eager(const gguf_tensor *t);

typedef struct {
	gguf_ctx		  *ctx;
	const gguf_tensor *t;
} gguf_tensor_source;

status_code gguf_tensor_read(void *source, size_t off, void *dst, size_t len);

int gguf_tensor_layer_index(const char *name);

status_code direct_io_probe_fd(int fd, const char *tag, size_t max_align, int advise_random,
							   size_t *out_align);

void gguf_free(gguf_ctx *ctx);

int gguf_tensor_byte_size(const gguf_tensor *t, size_t *out_size);

status_code gguf_get_i32(const gguf_ctx *c, const char *key, int32_t *out);
status_code gguf_get_f32(const gguf_ctx *c, const char *key, float *out);
status_code gguf_get_bool(const gguf_ctx *c, const char *key, int *out);
status_code gguf_get_str(const gguf_ctx *c, const char *key, const char **out);

status_code gguf_get_arr_i32(const gguf_ctx *c, const char *key, const int32_t **out,
							 size_t *out_count);
status_code gguf_get_arr_f32(const gguf_ctx *c, const char *key, const float **out,
							 size_t *out_count);
status_code gguf_get_arr_str(const gguf_ctx *c, const char *key, const char *const **out,
							 size_t *out_count);
status_code gguf_get_arr_bool(const gguf_ctx *c, const char *key, const uint8_t **out,
							  size_t *out_count);
status_code gguf_get_arr_u64(const gguf_ctx *c, const char *key, const uint64_t **out,
							 size_t *out_count);
status_code gguf_tensor_read_rows(const gguf_ctx *c, const gguf_tensor *t, uint64_t row,
								  size_t row_bytes, int n_rows, void *dst);

status_code gguf_set_i32(gguf_ctx *c, const char *key, int32_t value);
status_code gguf_rename_tensors(gguf_ctx *c,
								const char *(*rename)(const char *name, char *buf, size_t cap,
													  void *ud),
								void *ud);

const gguf_tensor *gguf_find_tensor(const gguf_ctx *c, const char *name);
gguf_tensor		  *gguf_find_tensor_mut(gguf_ctx *c, const char *name);
const gguf_tensor *gguf_require_tensor(const gguf_ctx *c, const char *name);

int gguf_tensor_name_is_expert(const char *name);

void gguf_dump(const gguf_ctx *c, FILE *fp);

#endif
