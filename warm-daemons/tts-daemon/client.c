// Thin client for the warm daemons. This is the binary behind the vocom-asr /
// vocom-tts CLI-compatible shims.
//
//   warm-client asr SOCKET WAV_PATH
//   warm-client tts SOCKET VOICE OUTPUT.wav      (UTF-8 text on stdin)
//
// Protocol responses are written to stdout; timing is written to stderr so
// existing callers see exactly what the cold CLIs produced.

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static long long now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int connect_unix(const char* path) {
  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  if (strlen(path) >= sizeof(addr.sun_path)) {
    close(fd);
    return -1;
  }
  strcpy(addr.sun_path, path);
  if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
    close(fd);
    return -1;
  }
  return fd;
}

static int write_all(int fd, const char* buf, size_t n) {
  size_t off = 0;
  while (off < n) {
    ssize_t w = write(fd, buf + off, n - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    off += (size_t)w;
  }
  return 0;
}

// Read one response line with a timeout (seconds).
static int read_line_timeout(int fd, char* buf, size_t cap, int timeout_s) {
  size_t got = 0;
  while (got + 1 < cap) {
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd, &fds);
    struct timeval tv = {timeout_s, 0};
    int rc = select(fd + 1, &fds, NULL, NULL, &tv);
    if (rc <= 0) return -1;
    ssize_t r = read(fd, buf + got, 1);
    if (r == 0) break;
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (buf[got] == '\n') break;
    ++got;
  }
  buf[got] = '\0';
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: warm-client asr SOCKET WAV\n"
                    "       warm-client tts SOCKET VOICE OUTPUT.wav\n");
    return 2;
  }
  const char* mode = argv[1];
  const char* sock = argv[2];
  int is_asr = strcmp(mode, "asr") == 0;
  if (!is_asr && strcmp(mode, "tts") != 0) {
    fprintf(stderr, "unknown mode: %s\n", mode);
    return 2;
  }

  char text[8192];
  size_t text_len = 0;
  if (!is_asr) {
    if (argc != 5) {
      fprintf(stderr, "usage: warm-client tts SOCKET VOICE OUTPUT.wav\n");
      return 2;
    }
    for (;;) {
      if (text_len + 1 >= sizeof(text)) break;
      size_t r = fread(text + text_len, 1, 1, stdin);
      if (r == 0) break;
      ++text_len;
    }
    text[text_len] = '\0';
    if (text_len == 0) {
      fprintf(stderr, "expected text on stdin\n");
      return 2;
    }
  } else if (argc != 4) {
    fprintf(stderr, "usage: warm-client asr SOCKET WAV\n");
    return 2;
  }

  long long started = now_ms();
  int fd = connect_unix(sock);
  if (fd < 0) {
    fprintf(stderr, "cannot connect to %s: %s\n", sock, strerror(errno));
    return 1;
  }

  int rc;
  if (is_asr) {
    char req[4096];
    int n = snprintf(req, sizeof(req), "%s\n", argv[3]);
    rc = write_all(fd, req, (size_t)n);
  } else {
    char header[8192];
    int n = snprintf(header, sizeof(header), "%s\t%s\t%zu\n", argv[3], argv[4], text_len);
    rc = write_all(fd, header, (size_t)n);
    if (rc == 0) rc = write_all(fd, text, text_len);
  }
  if (rc != 0) {
    fprintf(stderr, "failed sending request: %s\n", strerror(errno));
    close(fd);
    return 1;
  }
  shutdown(fd, SHUT_WR);

  char response[8192];
  rc = read_line_timeout(fd, response, sizeof(response), is_asr ? 90 : 180);
  long long wall = now_ms() - started;
  close(fd);

  if (rc != 0) {
    fprintf(stderr, "[client] wall=%lldms error: response timeout\n", wall);
    return 1;
  }
  fprintf(stderr, "[client] wall=%lldms\n", wall);
  if (is_asr) {
    if (strncmp(response, "ERROR ", 6) == 0) {
      fprintf(stderr, "%s", response + 5);
      return 1;
    }
    printf("%s\n", response);
  } else {
    if (strncmp(response, "OK", 2) != 0) {
      fprintf(stderr, "%s\n", response);
      return 1;
    }
  }
  return 0;
}
