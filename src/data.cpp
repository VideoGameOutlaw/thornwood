#include "thornwood/data.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tw {

namespace {

bool parse_field(const std::string& raw, double& out) {
  size_t a = 0, b = raw.size();
  while (a < b && (raw[a] == ' ' || raw[a] == '\t')) ++a;
  while (b > a && (raw[b - 1] == ' ' || raw[b - 1] == '\t' || raw[b - 1] == '\r')) --b;
  std::string s = raw.substr(a, b - a);
  if (s.empty() || s == "NA" || s == "nan" || s == "NaN" || s == "?") {
    out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return end && *end == '\0';
}

// Splits one line at commas. A field may be wrapped in double quotes (RFC 4180): commas
// inside are kept and "" stands for one quote. Returns false on an unterminated quote.
bool split_fields(const std::string& line, std::vector<std::string>& out) {
  out.clear();
  std::string cur;
  size_t i = 0;
  for (;;) {
    cur.clear();
    size_t a = i;
    while (a < line.size() && (line[a] == ' ' || line[a] == '\t')) ++a;
    if (a < line.size() && line[a] == '"') {
      size_t j = a + 1;
      for (;;) {
        if (j >= line.size()) return false;
        if (line[j] == '"') {
          if (j + 1 < line.size() && line[j + 1] == '"') {
            cur += '"';
            j += 2;
            continue;
          }
          ++j;
          break;
        }
        cur += line[j++];
      }
      while (j < line.size() && line[j] != ',') {  // only blanks may follow the closing quote
        if (line[j] != ' ' && line[j] != '\t' && line[j] != '\r') return false;
        ++j;
      }
      out.push_back(cur);
      if (j >= line.size()) return true;
      i = j + 1;
    } else {
      size_t comma = line.find(',', i);
      out.push_back(line.substr(i, comma == std::string::npos ? std::string::npos : comma - i));
      if (comma == std::string::npos) return true;
      i = comma + 1;
    }
  }
}

}  // namespace

void read_csv(const std::string& path, int label_col, Matrix& x, std::vector<double>& y) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  size_t lineno = 0, cols = 0;
  bool first = true;
  std::vector<double> vals, row;
  std::vector<std::string> fields;
  x = Matrix();
  y.clear();
  while (std::getline(in, line)) {
    ++lineno;
    if (lineno == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);  // UTF-8 byte order mark
    if (line.empty() || line == "\r") continue;
    row.clear();
    bool ok = split_fields(line, fields);
    if (!ok && !first) throw std::runtime_error(path + ":" + std::to_string(lineno) + ": unterminated quote");
    for (const std::string& field : fields) {
      double d = 0;
      if (!parse_field(field, d)) ok = false;
      row.push_back(d);
    }
    if (!ok) {
      if (first) {
        first = false;
        continue;  // header
      }
      throw std::runtime_error(path + ":" + std::to_string(lineno) + ": not a number");
    }
    first = false;
    if (cols == 0) {
      cols = row.size();
      if (label_col >= static_cast<int>(cols)) throw std::runtime_error(path + ": label column out of range");
    } else if (row.size() != cols) {
      throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected " + std::to_string(cols) + " fields");
    }
    for (size_t j = 0; j < row.size(); ++j) {
      if (static_cast<int>(j) == label_col) {
        if (std::isnan(row[j])) throw std::runtime_error(path + ":" + std::to_string(lineno) + ": missing label");
        y.push_back(row[j]);
      } else {
        vals.push_back(row[j]);
      }
    }
    ++x.rows;
  }
  x.cols = cols - (label_col >= 0 ? 1 : 0);
  x.v = std::move(vals);
  if (x.rows == 0) throw std::runtime_error(path + ": no rows");
}

}  // namespace tw
