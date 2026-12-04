#define _GNU_SOURCE
#include "loader/loader.h"
#include "loader/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int loader_open_ro(const char *path, size_t *fsize) {
	int fd = open(path, O_RDONLY);
	if (fd < 0)
		return -1;
	struct stat st;
	if (fstat(fd, &st) < 0) {
		close(fd);
		return -1;
	}
	*fsize = (size_t)st.st_size;
	return fd;
}

static status_code loader_parse(gguf_ctx *ctx, void *data, size_t fsize, int fd, void *map_ptr,
								int header_only) {
	if (safetensors_detect(data, fsize))
		return safetensors_parse(ctx, data, fsize, fd, map_ptr, header_only);
	return gguf_parse(ctx, data, fsize, fd, map_ptr, header_only);
}

status_code loader_load(gguf_ctx *ctx, const char *path) {
	gguf_ctx_init(ctx);

	size_t fsize;
	int	   fd = loader_open_ro(path, &fsize);
	if (fd < 0)
		return ERR_IO;

	void *map = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (map == MAP_FAILED) {
		close(fd);
		return ERR_IO;
	}
#ifdef MADV_DONTDUMP
	madvise(map, fsize, MADV_DONTDUMP);
#endif
	madvise_hugepage(map, fsize);
	return loader_parse(ctx, map, fsize, fd, map, 0);
}

status_code loader_load_metadata(gguf_ctx *ctx, const char *path) {
	gguf_ctx_init(ctx);

	size_t fsize;
	int	   fd = loader_open_ro(path, &fsize);
	if (fd < 0)
		return ERR_IO;
	if (fsize == 0) {
		close(fd);
		return ERR_IO;
	}

	void *map = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
	if (map == MAP_FAILED) {
		close(fd);
		return ERR_IO;
	}

	status_code s = loader_parse(ctx, map, fsize, -1, NULL, 1);
	munmap(map, fsize);
	if (s == OK)
		file_advise(fd, 0, (off_t)ctx->data_file_offset, FILE_ADVICE_RELEASE);
	close(fd);
	if (s != OK)
		return s;

	ctx->data_start = NULL;
	return OK;
}
