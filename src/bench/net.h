#ifndef BENCH_NET_H
#define BENCH_NET_H

#include <stdbool.h>
#include <stddef.h>

int	 net_listen(int port);
int	 net_accept(int listener);
int	 net_dial(const char *address);
bool net_send(int fd, const void *data, size_t size);
bool net_recv(int fd, void *data, size_t size);
bool net_recv_spin(int fd, void *data, size_t size);
bool net_readable(int fd);
bool net_exchange(const int *fds, int n, const void *out, void *const *in, size_t size);

#endif
