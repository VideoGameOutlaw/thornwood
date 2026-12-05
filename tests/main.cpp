#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "harness.hpp"

namespace twt {
std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}
int failures = 0;
}  // namespace twt

// Usage: thornwood-tests [substring]  runs the tests whose name contains the substring.
int main(int argc, char** argv) {
  int run = 0, failed = 0;
  for (const twt::Case& c : twt::registry()) {
    if (argc > 1 && !std::strstr(c.name, argv[1])) continue;
    int before = twt::failures;
    c.fn();
    ++run;
    if (twt::failures != before) {
      ++failed;
      std::printf("FAIL %s\n", c.name);
    } else {
      std::printf("ok   %s\n", c.name);
    }
  }
  std::printf("%d tests, %d failed\n", run, failed);
  return failed == 0 && run > 0 ? 0 : 1;
}
