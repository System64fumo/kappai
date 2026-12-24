#include "net.h"
#include "protocol.h"

#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
			   "the wire format requires a little-endian machine");

static void disable_nagle(int fd) {
	int one = 1;
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

int net_listen(int port) {
	int fd	= socket(AF_INET, SOCK_STREAM, 0);
	int one = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
	if (fd < 0 || bind(fd, (struct sockaddr *)&address, sizeof(address)) != 0 ||
		listen(fd, MAX_NODES * 2) != 0) {
		perror("listen");
		exit(1);
	}
	return fd;
}

int net_accept(int listener) {
	int fd = accept(listener, NULL, NULL);
	if (fd < 0) {
		perror("accept");
		exit(1);
	}
	disable_nagle(fd);
	return fd;
}

int net_dial(const char *address) {
	char		host[ADDRESS_MAX];
	const char *colon = strrchr(address, ':');
	if (!colon || (size_t)(colon - address) >= sizeof(host)) {
		fprintf(stderr, "expected host:port, got %s\n", address);
		exit(1);
	}
	snprintf(host, sizeof(host), "%.*s", (int)(colon - address), address);
	struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM};
	struct addrinfo *info;
	if (getaddrinfo(host, colon + 1, &hints, &info) != 0) {
		fprintf(stderr, "cannot resolve %s\n", address);
		exit(1);
	}
	int fd = socket(info->ai_family, info->ai_socktype, info->ai_protocol);
	if (fd < 0 || connect(fd, info->ai_addr, info->ai_addrlen) != 0) {
		fprintf(stderr, "cannot connect to %s: %s\n", address, strerror(errno));
		exit(1);
	}
	freeaddrinfo(info);
	disable_nagle(fd);
	return fd;
}

bool net_send(int fd, const void *data, size_t size) {
	for (size_t done = 0; done < size;) {
		ssize_t n = send(fd, (const char *)data + done, size - done, MSG_NOSIGNAL);
		if (n <= 0)
			return false;
		done += (size_t)n;
	}
	return true;
}

bool net_recv(int fd, void *data, size_t size) {
	for (size_t done = 0; done < size;) {
		ssize_t n = recv(fd, (char *)data + done, size - done, MSG_WAITALL);
		if (n == 0 || (n < 0 && errno != EINTR))
			return false;
		if (n > 0)
			done += (size_t)n;
	}
	return true;
}

bool net_readable(int fd) {
	struct pollfd request = {.fd = fd, .events = POLLIN};
	return poll(&request, 1, 0) > 0;
}

bool net_recv_spin(int fd, void *data, size_t size) {
	for (size_t done = 0; done < size;) {
		ssize_t n = recv(fd, (char *)data + done, size - done, MSG_DONTWAIT);
		if (n > 0)
			done += (size_t)n;
		else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
			return false;
	}
	return true;
}

static bool transfer(int fd, char *data, size_t size, size_t *done, bool sending) {
	ssize_t n = sending ? send(fd, data + *done, size - *done, MSG_DONTWAIT | MSG_NOSIGNAL)
						: recv(fd, data + *done, size - *done, MSG_DONTWAIT);
	if (n > 0) {
		*done += (size_t)n;
		return true;
	}
	return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
}

bool net_exchange(const int *fds, int n, const void *out, void *const *in, size_t size) {
	size_t sent[MAX_NODES] = {0}, got[MAX_NODES] = {0};
	for (bool pending = true; pending;) {
		pending = false;
		for (int i = 0; i < n; i++) {
			if (sent[i] < size && !transfer(fds[i], (char *)out, size, &sent[i], true))
				return false;
			if (got[i] < size && !transfer(fds[i], in[i], size, &got[i], false))
				return false;
			pending |= sent[i] < size || got[i] < size;
		}
	}
	return true;
}
