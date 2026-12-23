#ifndef BENCH_MESH_H
#define BENCH_MESH_H

#include "rpc/rpc.h"

#include <stdbool.h>
#include <stddef.h>

#define MESH_MAX_NODES 16

typedef struct {
	int fds[MESH_MAX_NODES];
	int self, n;
} mesh;

int	 mesh_dial(const char *address, int self);
int	 mesh_accept(int listener, int *sender);
void mesh_send(int fd, const void *data, size_t size);
bool mesh_recv(int fd, void *data, size_t size);
void mesh_exchange(const mesh *m, const void *out, void *const *in, size_t size);
void mesh_close(mesh *m);

#endif
