#include "ping.h"

#include "common.h"
#include "mesh.h"
#include "profile.h"

#include <netdb.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define ROUNDS 500
#define MAX_PAYLOAD 6144

typedef enum { TCP_BLOCKING, TCP_SPINNING, UDP_SPINNING, TRANSPORTS } transport;

static const char *const NAMES[TRANSPORTS]	= {"tcp blocking", "tcp spinning", "udp spinning"};
static const size_t		 SIZES[]			= {16, 3072, MAX_PAYLOAD};
#define SIZE_COUNT (sizeof(SIZES) / sizeof(SIZES[0]))

static bool receive(int fd, char *data, size_t size, transport t) {
	uint64_t deadline = time_us() + 1000000;
	for (size_t done = 0; done < size;) {
		ssize_t n = recv(fd, data + done, size - done, t == TCP_BLOCKING ? 0 : MSG_DONTWAIT);
		if (n > 0)
			done += (size_t)n;
		else if (n == 0 || time_us() > deadline)
			return false;
	}
	return true;
}

static int udp_socket(const char *host, int port) {
	char service[8];
	snprintf(service, sizeof(service), "%d", port);
	struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_DGRAM,
							 .ai_flags = host ? 0 : AI_PASSIVE};
	struct addrinfo *info;
	if (getaddrinfo(host, service, &hints, &info) != 0)
		return -1;
	int fd = socket(info->ai_family, info->ai_socktype, 0);
	int rc = host ? connect(fd, info->ai_addr, info->ai_addrlen)
				  : bind(fd, info->ai_addr, info->ai_addrlen);
	freeaddrinfo(info);
	if (rc == 0)
		return fd;
	close(fd);
	return -1;
}

static int compare(const void *a, const void *b) {
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return (x > y) - (x < y);
}

static bool round_trips(int fd, size_t size, transport t, uint64_t *median) {
	char	 data[MAX_PAYLOAD] = {0};
	uint64_t times[ROUNDS];
	for (int i = 0; i < ROUNDS; i++) {
		uint64_t start = time_us();
		if (send(fd, data, size, MSG_NOSIGNAL) != (ssize_t)size || !receive(fd, data, size, t))
			return false;
		times[i] = time_us() - start;
	}
	qsort(times, ROUNDS, sizeof(times[0]), compare);
	*median = times[ROUNDS / 2];
	return true;
}

void ping_measure(int tcp, const char *address) {
	char host[256];
	int	 port;
	char ready;
	if (sscanf(address, "%255[^:]:%d", host, &port) != 2 || !mesh_recv(tcp, &ready, 1))
		return;
	int udp = udp_socket(host, port);
	printf("ping %s (median round trip, us)\n", address);
	for (transport t = 0; t < TRANSPORTS; t++) {
		printf("  %-14s", NAMES[t]);
		for (size_t s = 0; s < SIZE_COUNT; s++) {
			uint64_t median;
			if (!round_trips(t == UDP_SPINNING ? udp : tcp, SIZES[s], t, &median)) {
				printf("  lost packet\n");
				close(udp);
				return;
			}
			printf("  %5zu B %6llu", SIZES[s], (unsigned long long)median);
		}
		printf("\n");
	}
	close(udp);
}

static bool echo_tcp(int fd, size_t size, transport t) {
	char data[MAX_PAYLOAD];
	for (int i = 0; i < ROUNDS; i++) {
		if (!receive(fd, data, size, t))
			return false;
		mesh_send(fd, data, size);
	}
	return true;
}

static bool echo_udp(int fd, size_t size) {
	char data[MAX_PAYLOAD];
	for (int i = 0; i < ROUNDS; i++) {
		struct sockaddr_storage from;
		socklen_t				length	 = sizeof(from);
		uint64_t				deadline = time_us() + 1000000;
		ssize_t					n;
		do
			n = recvfrom(fd, data, size, MSG_DONTWAIT, (struct sockaddr *)&from, &length);
		while (n < 0 && time_us() < deadline);
		if (n < 0 || sendto(fd, data, (size_t)n, 0, (struct sockaddr *)&from, length) != n)
			return false;
	}
	return true;
}

void ping_echo(int tcp, int port) {
	int udp = udp_socket(NULL, port);
	mesh_send(tcp, "", 1);
	for (transport t = 0; t < TRANSPORTS; t++)
		for (size_t s = 0; s < SIZE_COUNT; s++)
			if (!(t == UDP_SPINNING ? echo_udp(udp, SIZES[s]) : echo_tcp(tcp, SIZES[s], t))) {
				close(udp);
				return;
			}
	close(udp);
}
