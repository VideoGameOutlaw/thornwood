// thornwood: command-line trainer. Arguments are key=value pairs.
//   thornwood train data=train.csv model=out.txt [valid=v.csv] [label=0] [any training parameter]
//   thornwood predict model=m.txt data=x.csv [label=-1] [raw=1]   one row of predictions per line
//   thornwood explain model=m.txt data=x.csv [label=-1]           SHAP values then bias, per class
//   thornwood dump model=m.txt                                    trees as indented text
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "thornwood/data.hpp"
#include "thornwood/loss.hpp"
#include "thornwood/model.hpp"
#include "thornwood/shap.hpp"

using namespace tw;

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: thornwood train data=F model=F [valid=F] [label=0] [param=value ...]\n"
               "       thornwood predict model=F data=F [label=-1] [raw=1]\n"
               "       thornwood explain model=F data=F [label=-1]\n"
               "       thornwood dump model=F\n"
               "CSV input; label= is the label column (-1 for none). Parameters: objective, num_class,\n"
               "quantile_alpha, rounds, eta, lambda, alpha, gamma, min_child_weight, max_delta_step,\n"
               "max_depth, max_leaves, growth, method, max_bin, subsample, colsample, seed, threads,\n"
               "early_stopping, monotone, base_score.\n");
  return 2;
}

Model load_model(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  return Model::load(in);
}

std::string take(std::map<std::string, std::string>& kv, const std::string& key, const std::string& def = "") {
  auto it = kv.find(key);
  if (it == kv.end()) {
    if (def.empty()) throw std::runtime_error("missing " + key + "=");
    return def;
  }
  std::string v = it->second;
  kv.erase(it);
  return v;
}

void print_row(const double* v, size_t n) {
  for (size_t j = 0; j < n; ++j) std::printf(j ? ",%.10g" : "%.10g", v[j]);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  std::string cmd = argv[1];
  std::map<std::string, std::string> kv;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    size_t eq = a.find('=');
    if (eq == std::string::npos) return usage();
    kv[a.substr(0, eq)] = a.substr(eq + 1);
  }
  try {
    if (cmd == "train") {
      std::string data = take(kv, "data"), out = take(kv, "model"), valid = take(kv, "valid", "-");
      int label = std::atoi(take(kv, "label", "0").c_str());
      Params p;
      for (auto& [k, v] : kv) {
        std::string err = p.set(k, v);
        if (!err.empty()) throw std::runtime_error(err);
      }
      Matrix x, vx;
      std::vector<double> y, vy;
      read_csv(data, label, x, y);
      if (valid != "-") read_csv(valid, label, vx, vy);
      TrainLog log;
      auto t0 = std::chrono::steady_clock::now();
      Model m = train(p, x, y, valid != "-" ? &vx : nullptr, valid != "-" ? &vy : nullptr, &log);
      double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::ofstream o(out);
      m.save(o);
      if (!o) throw std::runtime_error("cannot write " + out);
      std::fprintf(stderr, "trained %d rounds (%zu trees) on %zu rows x %zu features in %.3f s\n", m.rounds(),
                   m.trees.size(), x.rows, x.cols, secs);
      if (!log.train_metric.empty())
        std::fprintf(stderr, "train %s %.6g\n", metric_name(p).c_str(), log.train_metric[m.rounds() - 1]);
      if (!log.valid_metric.empty())
        std::fprintf(stderr, "valid %s %.6g (best round %d)\n", metric_name(p).c_str(),
                     log.valid_metric[m.rounds() - 1], log.best_round + 1);
      return 0;
    }
    if (cmd == "predict" || cmd == "explain") {
      Model m = load_model(take(kv, "model"));
      int label = std::atoi(take(kv, "label", "-1").c_str());
      bool raw = take(kv, "raw", "0") == "1";
      std::string data = take(kv, "data");
      if (!kv.empty()) throw std::runtime_error("unknown argument " + kv.begin()->first);
      Matrix x;
      std::vector<double> y;
      read_csv(data, label, x, y);
      if (static_cast<int>(x.cols) != m.num_feature)
        throw std::runtime_error("data has " + std::to_string(x.cols) + " features, model " + std::to_string(m.num_feature));
      if (cmd == "predict") {
        std::vector<double> pr = m.predict(x, raw);
        for (size_t i = 0; i < x.rows; ++i) print_row(&pr[i * m.classes()], m.classes());
      } else {
        for (size_t i = 0; i < x.rows; ++i) {
          std::vector<double> sv = shap_values(m, x.row(i));
          print_row(sv.data(), sv.size());
        }
      }
      return 0;
    }
    if (cmd == "dump") {
      Model m = load_model(take(kv, "model"));
      if (!kv.empty()) throw std::runtime_error("unknown argument " + kv.begin()->first);
      for (size_t t = 0; t < m.trees.size(); ++t) {
        std::printf("tree %zu (class %zu)\n", t, t % m.classes());
        std::fputs(m.trees[t].dump().c_str(), stdout);
      }
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "thornwood: %s\n", e.what());
    return 1;
  }
  return usage();
}
