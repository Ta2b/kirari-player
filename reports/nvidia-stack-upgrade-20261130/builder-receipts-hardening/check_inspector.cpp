#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "prepare/inspector_report.h"

int main(int argc, char** argv) {
  int passed = 0;
  for (int i = 1; i < argc; ++i) {
    std::ifstream input(argv[i], std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (!input || !kirari::prepare::complete_inspector_report(bytes)) {
      std::cerr << "REFUS " << argv[i] << '\n';
      return 1;
    }
    if (bytes.size() < 2 || kirari::prepare::complete_inspector_report(bytes.substr(0, bytes.size() / 2))) {
      std::cerr << "Troncature admise " << argv[i] << '\n';
      return 2;
    }
    std::cout << "PASS " << argv[i] << '\n';
    ++passed;
  }
  std::cout << "Corpus : " << passed << '/' << argc - 1 << " valides, troncatures refusées\n";
  return 0;
}
