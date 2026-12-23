#include "mesh.h"

#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

static void lost(const char *what) {
	perror(what);
	exit(1);
}

void mesh_send(int fd, const void *data, size_t size) {
	for (size_t done = 0; done < size;) {
		ssize_t n = send(fd, (const char *)data + done, size - done, MSG_NOSIGNAL);
		if (n <= 0)
			lost("send");
		done += (size_t)n;
	}
}

bool mesh_recv(int fd, void *data, size_t size) {
	return recv(fd, data, size, MSG_WAITALL) == (ssize_t)size;
}

int mesh_dial(const char *address, int self) {
	rpc_endpoint ep;
	rpc_conn	 conn;
	char		 err[128];
	if (rpc_endpoint_parse(address, &ep, err, sizeof(err)) < 0 ||
		rpc_connect(&conn, &ep, RPC_CONNECT_TIMEOUT_MS) != OK) {
		fprintf(stderr, "cannot connect to %s\n", address);
		exit(1);
	}
	mesh_send(conn.fd, &self, sizeof(self));
	return conn.fd;
}

int mesh_accept(int listener, int *sender) {
	int fd = accept(listener, NULL, NULL);
	if (fd < 0)
		lost("accept");
	int one = 1;
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	if (!mesh_recv(fd, sender, sizeof(*sender)))
		lost("hello");
	return fd;
}

static void transfer(int fd, char *data, size_t size, size_t *done, bool sending) {
	ssize_t n = sending ? send(fd, data + *done, size - *done, MSG_DONTWAIT | MSG_NOSIGNAL)
						: recv(fd, data + *done, size - *done, MSG_DONTWAIT);
	if (n > 0)
		*done += (size_t)n;
	else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK))
		lost("peer connection");
}

void mesh_exchange(const mesh *m, const void *out, void *const *in, size_t size) {
	size_t sent[MESH_MAX_NODES] = {0}, got[MESH_MAX_NODES] = {0};
	for (;;) {
		struct pollfd polls[MESH_MAX_NODES];
		int			  peers[MESH_MAX_NODES];
		int			  n = 0;
		for (int i = 0; i < m->n; i++) {
			short events = (short)((sent[i] < size ? POLLOUT : 0) | (got[i] < size ? POLLIN : 0));
			if (i == m->self || !events)
				continue;
			polls[n]   = (struct pollfd){.fd = m->fds[i], .events = events};
			peers[n++] = i;
		}
		if (!n)
			return;
		if (poll(polls, (nfds_t)n, 0) < 0)
			lost("poll");
		for (int p = 0; p < n; p++) {
			int i = peers[p];
			if (sent[i] < size && (polls[p].revents & POLLOUT))
				transfer(polls[p].fd, (char *)out, size, &sent[i], true);
			if (got[i] < size && (polls[p].revents & (POLLIN | POLLHUP | POLLERR)))
				transfer(polls[p].fd, in[i], size, &got[i], false);
		}
	}
}

void mesh_close(mesh *m) {
	for (int i = 0; i < m->n; i++)
		if (i != m->self)
			close(m->fds[i]);
}
