#include "thornwood/pool.hpp"

#include <functional>
#include <mutex>
#include <thread>

namespace tw {

ThreadPool::ThreadPool(int threads) {
  for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  start_.notify_all();
  for (auto& t : workers_) t.join();
}

void ThreadPool::run(size_t count, const std::function<void(size_t)>& fn) {
  if (count == 0) return;
  if (workers_.empty() || count == 1) {
    for (size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  std::unique_lock<std::mutex> lk(mu_);
  fn_ = &fn;
  count_ = count;
  next_ = 0;
  finished_ = 0;
  ++generation_;
  start_.notify_all();
  // The caller works too.
  while (next_ < count_) {
    size_t i = next_++;
    lk.unlock();
    fn(i);
    lk.lock();
    ++finished_;
  }
  done_.wait(lk, [&] { return finished_ == count_; });
  fn_ = nullptr;
}

void ThreadPool::work() {
  unsigned long seen = 0;
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    start_.wait(lk, [&] { return stop_ || (generation_ != seen && fn_ && next_ < count_); });
    if (stop_) return;
    seen = generation_;
    while (fn_ && next_ < count_) {
      size_t i = next_++;
      const std::function<void(size_t)>* f = fn_;
      lk.unlock();
      (*f)(i);
      lk.lock();
      if (++finished_ == count_) done_.notify_all();
    }
  }
}

}  // namespace tw
