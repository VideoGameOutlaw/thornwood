#pragma once
// A minimal test harness: TEST(name) registers a test; CHECK and CHECK_NEAR record failures.
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace twt {

struct Case {
  const char* name;
  std::function<void()> fn;
};

std::vector<Case>& registry();
extern int failures;

struct Reg {
  Reg(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};

inline void fail(const char* file, int line, const std::string& what) {
  ++failures;
  std::fprintf(stderr, "  %s:%d: %s\n", file, line, what.c_str());
}

}  // namespace twt

#define TW_CAT2(a, b) a##b
#define TW_CAT(a, b) TW_CAT2(a, b)
#define TEST(name)                                         \
  static void name();                                      \
  static twt::Reg TW_CAT(reg_, name)(#name, name);         \
  static void name()
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) twt::fail(__FILE__, __LINE__, "CHECK(" #cond ")");    \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                          \
  do {                                                                                                 \
    double tw_a = (a), tw_b = (b);                                                                     \
    if (!(std::fabs(tw_a - tw_b) <= (tol))) {                                                          \
      char tw_buf[256];                                                                                \
      std::snprintf(tw_buf, sizeof tw_buf, "%s = %.17g, %s = %.17g, tol %g", #a, tw_a, #b, tw_b, (double)(tol)); \
      twt::fail(__FILE__, __LINE__, tw_buf);                                                           \
    }                                                                                                  \
  } while (0)
