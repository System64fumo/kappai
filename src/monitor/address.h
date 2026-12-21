#ifndef MONITOR_ADDRESS_H
#define MONITOR_ADDRESS_H

#include <netdb.h>
#include <string.h>
#include <sys/socket.h>

#define MONITOR_DEFAULT_ADDRESS "127.0.0.1:8765"
#define MONITOR_ADDRESS_MAX 256

static inline int monitor_resolve(const char *address, int flags, struct addrinfo **out) {
	char		host[MONITOR_ADDRESS_MAX];
	const char *colon = strrchr(address, ':');
	if (!colon || !colon[1] || strlen(address) >= sizeof(host))
		return EAI_NONAME;
	const char *start = address;
	size_t		len	  = (size_t)(colon - address);
	if (len >= 2 && start[0] == '[' && start[len - 1] == ']') {
		start++;
		len -= 2;
	}
	memcpy(host, start, len);
	host[len]			  = '\0';
	struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = flags};
	return getaddrinfo(len ? host : NULL, colon + 1, &hints, out);
}

#endif
