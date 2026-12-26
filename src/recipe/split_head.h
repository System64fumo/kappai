#ifndef RECIPE_SPLIT_HEAD_H
#define RECIPE_SPLIT_HEAD_H

#include "model.h"

status_code split_head_create(model *m);
void		split_head_free(split_head *head);
status_code split_head_matmul(split_head *head, const buffer *x, buffer *y, int rows);

#endif
