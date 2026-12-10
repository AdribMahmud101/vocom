#include "supertonic/mnn_supertonic_tts_impl.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

static void write16(std::ostream& out, uint16_t n) {
  out.put(n & 255); out.put((n >> 8) & 255);
}
static void write32(std::ostream& out, uint32_t n) {
  write16(out, n & 65535); write16(out, n >> 16);
}

// stdin is UTF-8 text; stdout is reserved for the calling process.
int main(int argc, char** argv) {
  if (argc != 4) { std::cerr << "usage: vocom-tts MODEL_DIR VOICE OUTPUT.wav\n"; return 2; }
  std::string text((std::istreambuf_iterator<char>(std::cin)), {});
  if (text.empty() || text.size() > 4096) { std::cerr << "expected 1..4096 bytes of text on stdin\n"; return 2; }
  try {
    MNNSupertonicTTSImpl tts(argv[1], {{"speaker_id", argv[2]}});
    auto [rate, audio] = tts.Process(text);
    if (rate <= 0 || audio.empty() || audio.size() > (std::numeric_limits<uint32_t>::max() - 36) / 2) {
      std::cerr << "synthesis produced no audio\n"; return 1;
    }
    std::ofstream out(argv[3], std::ios::binary);
    if (!out) { std::cerr << "cannot open output\n"; return 1; }
    uint32_t bytes = static_cast<uint32_t>(audio.size() * 2);
    out.write("RIFF", 4); write32(out, 36 + bytes); out.write("WAVEfmt ", 8);
    write32(out, 16); write16(out, 1); write16(out, 1); write32(out, rate);
    write32(out, rate * 2); write16(out, 2); write16(out, 16);
    out.write("data", 4); write32(out, bytes);
    for (int16_t sample : audio) write16(out, static_cast<uint16_t>(sample));
    if (!out) { std::cerr << "failed writing output\n"; return 1; }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
