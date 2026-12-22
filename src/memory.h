#ifndef MEMORY_H
#define MEMORY_H

#include "backend/backend.h"
#include "common.h"

typedef struct model  model;
typedef struct config config;

typedef struct mem_store mem_store;
typedef struct mem_alloc mem_alloc;

typedef enum {
	MEM_ROLE_NONE = 0,
	MEM_ROLE_SHARED,
	MEM_ROLE_STAGED,
	MEM_ROLE_PRIVATE,
} mem_role;

typedef struct {
	const char *provider;
	size_t		bytes;
	int			covered;
	int			total;
} mem_store_summary;

struct mem_alloc {
	mem_store *store;
	backend	  *provider;
	buffer	   base;
	void	  *host;
	size_t	   size;
};

status_code mem_store_open(mem_store **out, backend *const *members, int n_members);
mem_role	mem_store_role_of(const mem_store *s, const backend *be);
const char *mem_role_label(mem_role role);
void		mem_store_summary_get(const mem_store *s, mem_store_summary *out);
status_code mem_store_alloc(mem_store *s, size_t size, mem_alloc **out, void **host);
status_code mem_store_view(mem_store *s, const mem_alloc *a, size_t off, size_t size, backend *be,
						   buffer *out);
size_t		mem_store_bytes(const mem_store *s);
status_code mem_store_flush(mem_store *s);
void		mem_store_release_alloc(mem_store *s, mem_alloc *a);
void		mem_store_free(mem_store *s);

typedef struct {
	backend *members[BACKEND_MAX];
	int		 n_members;
	backend *capacity_source;
	bool	 is_host;
} mem_pool;

typedef struct {
	mem_pool pools[BACKEND_MAX];
	int		 n_pools;
} mem_topology;

void   mem_topology_build(mem_topology *t, backend *const *backends, int n);
int	   mem_topology_pool_of(const mem_topology *t, const backend *b);
size_t mem_pool_available(const mem_pool *p);
size_t mem_pool_total(const mem_pool *p);
size_t mem_topology_host_available(const mem_topology *t);
size_t mem_topology_pool_available(const mem_topology *t, const backend *b);
size_t mem_topology_available(const mem_topology *t);
size_t mem_topology_total(const mem_topology *t);

int	   model_kv_layer_pos_cap(const model *m, int n_ctx, int kv_layer);
size_t model_kv_cache_bytes_quant(const model *m, int n_ctx, kv_quant_type kv_quant, int compacted);
size_t model_kv_slot_bytes(const model *m, int n_ctx, kv_quant_type kv_quant, int compacted,
						   int slot);
size_t model_device_weight_bytes(const model *m, const backend *b);
size_t model_pending_weight_bytes(const model *m, const config *cfg);
uint32_t	model_ngram_cache_cap(const model *m, const config *cfg);
size_t		model_ngram_cache_bytes(const model *m, const config *cfg);
status_code model_ngram_cache_init(model *m);

void model_mem_estimates_ensure(model *m);

typedef struct {
	size_t			  lane_weights;
	size_t			  kv_cache;
	size_t			  scratch;
	mem_store_summary store;
} memory_usage;

const char *format_size(size_t bytes, char *buf, size_t cap);

void report_memory(const model *m, const mem_topology *t, backend *kv_backend, int n_ctx,
				   kv_quant_type kv_quant, const memory_usage *usage);

#endif
