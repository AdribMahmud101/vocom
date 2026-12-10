// Warm TTS daemon: constructs the Supertonic/MNN engine ONCE at startup and
// serves synthesis requests over a Unix socket. Speaker can change per request
// via SetSpeakerId (no model reload).
//
// Usage: warm-tts-daemon SOCKET_PATH MODEL_DIR [INITIAL_VOICE]
// Request: header line "VOICE\tOUTPUT_WAV\tTEXT_LEN\n" followed by TEXT_LEN
//          raw UTF-8 bytes.
// Response: "OK <synth_ms> <total_ms>\n" or "ERROR <message>\n".

#include "supertonic/mnn_supertonic_tts_impl.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static void write16(std::ostream& out, uint16_t n) {
  out.put(n & 255);
  out.put((n >> 8) & 255);
}
static void write32(std::ostream& out, uint32_t n) {
  write16(out, n & 65535);
  write16(out, n >> 16);
}

static bool read_exact(int fd, char* buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::read(fd, buf + got, n - got);
    if (r == 0) return false;
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}

static bool read_line(int fd, std::string& out) {
  out.clear();
  char c;
  for (;;) {
    if (!read_exact(fd, &c, 1)) return false;
    if (c == '\n') return true;
    out.push_back(c);
    if (out.size() > 8192) return false;
  }
}

static void send_line(int fd, const std::string& s) {
  std::string line = s + "\n";
  size_t off = 0;
  while (off < line.size()) {
    ssize_t w = ::write(fd, line.data() + off, line.size() - off);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      break;
    }
    off += static_cast<size_t>(w);
  }
}

static bool write_wav(const char* path, int rate, const std::vector<int16_t>& audio) {
  if (rate <= 0 || audio.empty() ||
      audio.size() > (std::numeric_limits<uint32_t>::max() - 36) / 2) {
    return false;
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  uint32_t bytes = static_cast<uint32_t>(audio.size() * 2);
  out.write("RIFF", 4);
  write32(out, 36 + bytes);
  out.write("WAVEfmt ", 8);
  write32(out, 16);
  write16(out, 1);
  write16(out, 1);
  write32(out, rate);
  write32(out, rate * 2);
  write16(out, 2);
  write16(out, 16);
  out.write("data", 4);
  write32(out, bytes);
  for (int16_t sample : audio) write16(out, static_cast<uint16_t>(sample));
  return static_cast<bool>(out);
}

static std::vector<std::string> split_tabs(const std::string& line) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (;;) {
    size_t tab = line.find('\t', start);
    if (tab == std::string::npos) {
      parts.push_back(line.substr(start));
      break;
    }
    parts.push_back(line.substr(start, tab - start));
    start = tab + 1;
  }
  return parts;
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "usage: warm-tts-daemon SOCKET_PATH MODEL_DIR [INITIAL_VOICE]\n";
    return 2;
  }
  const std::string socket_path = argv[1];
  const std::string model_dir = argv[2];
  const std::string initial_voice = argc == 4 ? argv[3] : "F1";

  ::signal(SIGPIPE, SIG_IGN);

  auto boot = std::chrono::steady_clock::now();
  std::cerr << "[tts] loading MNN Supertonic models once from " << model_dir << "\n";
  MNNSupertonicTTSImpl tts(model_dir, {{"speaker_id", initial_voice}});
  auto boot_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - boot)
                     .count();
  std::cerr << "[tts] models resident in " << boot_ms << " ms; listening on "
            << socket_path << "\n";

  ::unlink(socket_path.c_str());
  int server = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (server < 0) {
    std::perror("[tts] socket");
    return 1;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (socket_path.size() >= sizeof(addr.sun_path)) {
    std::cerr << "[tts] socket path too long\n";
    return 1;
  }
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(server, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("[tts] bind");
    return 1;
  }
  if (::listen(server, 16) < 0) {
    std::perror("[tts] listen");
    return 1;
  }
  // Callers run as the shell user while the daemon runs as root.
  ::chmod(socket_path.c_str(), 0777);

  uint64_t seq = 0;
  for (;;) {
    int conn = ::accept(server, nullptr, nullptr);
    if (conn < 0) {
      if (errno == EINTR) continue;
      std::perror("[tts] accept");
      continue;
    }
    ++seq;
    auto request_start = std::chrono::steady_clock::now();
    try {
      std::string header;
      if (!read_line(conn, header)) throw std::runtime_error("bad request header");
      auto parts = split_tabs(header);
      if (parts.size() != 3) throw std::runtime_error("expected VOICE\\tWAV\\tLEN");
      const std::string& voice = parts[0];
      const std::string& out_path = parts[1];
      size_t text_len = static_cast<size_t>(std::stoul(parts[2]));
      if (text_len == 0 || text_len > 4096) throw std::runtime_error("bad text length");
      std::string text(text_len, '\0');
      if (!read_exact(conn, text.data(), text_len)) {
        throw std::runtime_error("short text body");
      }

      tts.SetSpeakerId(voice);
      auto synth_start = std::chrono::steady_clock::now();
      auto [rate, audio] = tts.Process(text);
      auto synth_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - synth_start)
                          .count();
      if (!write_wav(out_path.c_str(), rate, audio)) {
        throw std::runtime_error("failed writing output WAV");
      }
      auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - request_start)
                          .count();
      std::cerr << "[tts] seq=" << seq << " voice=" << voice
                << " chars=" << text_len << " samples=" << audio.size()
                << " synth=" << synth_ms << "ms wall=" << total_ms << "ms\n";
      send_line(conn, "OK " + std::to_string(synth_ms) + " " + std::to_string(total_ms));
    } catch (const std::exception& e) {
      std::cerr << "[tts] seq=" << seq << " error: " << e.what() << "\n";
      send_line(conn, std::string("ERROR ") + e.what());
    }
    ::close(conn);
  }
}
