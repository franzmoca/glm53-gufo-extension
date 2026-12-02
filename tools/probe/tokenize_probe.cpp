// Tokenizes a file or verifies docs/artifacts/oracle_baseline.json against
// the GLM-5.3 Flash GGUF tokenizer.
//
//   glm53_tokenize_probe MODEL.gguf --oracle ORACLE.json
//   glm53_tokenize_probe MODEL.gguf FILE [--specials]
//   glm53_tokenize_probe MODEL.gguf --decode ID,ID,...

#include <cstdio>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "runtime/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(
        stderr,
        "usage: %s MODEL.gguf [--oracle ORACLE.json | FILE [--specials] | "
        "--decode ID,ID,...]\n",
        argv[0]);
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::fprintf(stderr, "open failed: %s\n", error.c_str());
    return 1;
  }
  auto tok = gufo::models::glm53::Tokenizer::Load(*reader, &error);
  if (!tok) {
    std::fprintf(stderr, "tokenizer failed: %s\n", error.c_str());
    return 1;
  }

  const std::string mode = argv[2];
  if (mode == "--oracle" && argc > 3) {
    std::ifstream in(argv[3], std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    if (raw.empty()) {
      std::fprintf(stderr, "failed to read %s\n", argv[3]);
      return 1;
    }
    const auto doc = gufo::json::parse(raw);
    int failures = 0;
    int total = 0;
    for (const auto& c : doc.find("tokenize")->items()) {
      ++total;
      const std::string name = c.member_str("name");
      const std::string text = c.member_str("text");
      const bool specials = c.find("parse_special")->as_bool();
      std::vector<std::int32_t> want;
      for (const auto& id : c.find("tokens")->items()) {
        want.push_back(static_cast<std::int32_t>(id.as_size()));
      }
      const auto got =
          specials ? tok->EncodeWithSpecials(text) : tok->Encode(text);
      const std::string round = tok->Decode(got);
      if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL %s: got %zu tokens, want %zu tokens\n",
                     name.c_str(), got.size(), want.size());
        std::fprintf(stderr, "  got: ");
        for (auto id : got)
          std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n  want:");
        for (auto id : want)
          std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
      } else if (round != text) {
        ++failures;
        std::fprintf(stderr, "FAIL %s: round-trip mismatch\n", name.c_str());
      } else {
        std::printf("PASS %s (%zu tokens, exact)\n", name.c_str(), got.size());
      }
    }
    std::printf("glm53 tokenizer oracle: %d/%d passed\n", total - failures,
                total);
    return failures == 0 ? 0 : 1;
  }

  if (mode == "--decode" && argc > 3) {
    std::string ids = argv[3];
    for (auto& c : ids)
      c = c == ',' ? ' ' : c;
    std::istringstream in(ids);
    int id = 0;
    std::string text;
    while (in >> id)
      text += tok->Decode(id);
    std::printf("%s\n", text.c_str());
    return 0;
  }

  std::ifstream f(argv[2], std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  const bool specials = argc > 3 && std::string(argv[3]) == "--specials";
  const auto ids = specials ? tok->EncodeWithSpecials(text) : tok->Encode(text);
  const std::string round = tok->Decode(ids);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::printf(i ? ",%d" : "%d", ids[i]);
  }
  std::printf("\n");
  std::fprintf(stderr, "%zu tokens, round trip %s\n", ids.size(),
               round == text ? "exact" : "DIFFERS");
  return 0;
}
