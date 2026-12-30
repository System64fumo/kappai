#ifndef RECIPE_FFN_SHARD_H
#define RECIPE_FFN_SHARD_H

#include "model.h"
#include "recipe.h"

typedef struct {
	int		 li, rows, activation;
	backend *owner;
	buffer	 x, y;
} ffn_request;

int			ffn_shard_supported(const model *m);
status_code ffn_shard_rewrite_recipe(model_recipe *recipe, int n_layers);
status_code ffn_shard_create(model *m);
void		ffn_shard_free(model *m);
status_code ffn_shard_start(const ffn_shard *shard, const ffn_request *request, bool *direct);
status_code ffn_shard_forward(ffn_shard *shard, const ffn_request *requests, int n_requests);

#endif
