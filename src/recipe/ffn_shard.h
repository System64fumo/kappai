#ifndef RECIPE_FFN_SHARD_H
#define RECIPE_FFN_SHARD_H

#include "model.h"

status_code ffn_shard_create(model *m);
void		ffn_shard_free(model *m);
typedef struct {
	int		 li, rows;
	backend *owner;
	buffer	 x, y;
} ffn_request;

status_code ffn_shard_start(const ffn_shard *shard, const ffn_request *request, bool *direct);
status_code ffn_shard_post_input(const ffn_shard *shard, const ffn_request *request);
status_code ffn_shard_forward(ffn_shard *shard, const ffn_request *requests, int n_requests);

#endif
