#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include "loader/gguf.h"

bool		safetensors_detect(const void *data, size_t fsize);
status_code safetensors_parse(gguf_ctx *ctx, void *data, size_t fsize, int fd, void *map_ptr,
							  int header_only);

#endif
