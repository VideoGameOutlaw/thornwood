#include "thornwood/plants.hpp"

#ifdef THORNWOOD_PLANTS
#include <cstdlib>

namespace tw {

bool planted(Plant p) {
  static const int which = [] {
    const char* s = std::getenv("THORNWOOD_PLANT");
    return s ? std::atoi(s) : 0;
  }();
  return which == static_cast<int>(p);
}

}  // namespace tw
#endif
