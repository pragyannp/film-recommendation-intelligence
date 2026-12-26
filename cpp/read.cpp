// Reads the 100 million ratings of the Netflix Prize from their text files into compact arrays:
// once in the order of the films (as in the files) and once in the order of the members, by date.
// A rating takes seven and five bytes. The arrays are files on disk, so that little memory is needed.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr size_t BLOCK = 1 << 22;
constexpr int IDS = 1 << 22;  // customer numbers end at 2,649,429

// Hands over a text file line by line, without its line ends.
class Lines {
 public:
  explicit Lines(const char* path) : file_(std::fopen(path, "rb"), &std::fclose), text_(BLOCK) {}
  bool open() const { return file_ != nullptr; }
  bool next(const char*& from, const char*& to) {
    for (;;) {
      const char* start = text_.data() + at_;
      const char* end = text_.data() + have_;
      const char* stop = static_cast<const char*>(std::memchr(start, '\n', end - start));
      if (stop == nullptr && last_) {
        if (start == end) return false;
        stop = end;
      }
      if (stop != nullptr) {
        from = start;
        to = stop > start && stop[-1] == '\r' ? stop - 1 : stop;
        at_ = std::min<size_t>(stop - text_.data() + 1, have_);
        return true;
      }
      std::memmove(text_.data(), start, end - start);
      have_ = end - start;
      at_ = 0;
      const size_t more = std::fread(text_.data() + have_, 1, text_.size() - have_, file_.get());
      have_ += more;
      last_ = more == 0;
    }
  }

 private:
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file_;
  std::vector<char> text_;
  size_t at_ = 0, have_ = 0;
  bool last_ = false;
};

int number(const char*& p, const char* end) {
  int n = 0;
  while (p < end && *p >= '0' && *p <= '9') n = 10 * n + (*p++ - '0');
  return n;
}

// Days since 1 January 1970, by Howard Hinnant's rule.
int days(int y, int m, int d) {
  y -= m <= 2;
  const int era = y / 400, yoe = y - era * 400;
  const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
}

}  // namespace

extern "C" {

// First look: how many ratings every film has, and which customer numbers exist. Returns the ratings, or -1.
int64_t count(const char* path, int64_t* per_film, int films, uint8_t* seen) {
  Lines lines(path);
  if (!lines.open()) return -1;
  const char *p, *end;
  int film = 0;
  int64_t all = 0;
  while (lines.next(p, end)) {
    if (p == end) continue;
    const int id = number(p, end);
    if (p < end && *p == ':') {
      film = id;
      if (film < 1 || film > films) return -2;
    } else {
      if (film == 0 || id >= IDS) return -3;
      ++per_film[film - 1];
      seen[id] = 1;
      ++all;
    }
  }
  return all;
}

// Second look: writes who rated a film, how, and when, in the order of the files.
int64_t fill(const char* path, const int64_t* start, const int32_t* member_of, int day_zero, int32_t* member,
             uint8_t* mark, int16_t* day) {
  Lines lines(path);
  if (!lines.open()) return -1;
  const char *p, *end;
  int64_t at = -1, all = 0;
  while (lines.next(p, end)) {
    if (p == end) continue;
    const int id = number(p, end);
    if (p < end && *p == ':') {
      at = start[id - 1];
      continue;
    }
    ++p;
    const int stars = number(p, end);
    ++p;
    const int y = number(p, end);
    ++p;
    const int m = number(p, end);
    ++p;
    const int d = number(p, end);
    if (stars < 1 || stars > 5 || m < 1 || m > 12 || d < 1 || d > 31) return -4;
    member[at] = member_of[id];
    mark[at] = static_cast<uint8_t>(stars);
    day[at] = static_cast<int16_t>(days(y, m, d) - day_zero);
    ++at;
    ++all;
  }
  return all;
}

// The contest's own exam (probe.txt) names ratings by film and customer. They get a fourth bit in their mark.
int64_t mark_exam(const char* path, const int64_t* start, const int32_t* member_of, int members, const int32_t* member,
                  uint8_t* mark) {
  Lines lines(path);
  if (!lines.open()) return -1;
  std::vector<int32_t> asked(members, -1);
  const char *p, *end;
  int film = -1;
  int64_t found = 0;
  auto close = [&] {
    if (film < 0) return;
    for (int64_t k = start[film]; k < start[film + 1]; ++k)
      if (asked[member[k]] == film) mark[k] |= 8, ++found;
  };
  while (lines.next(p, end)) {
    if (p == end) continue;
    const int id = number(p, end);
    if (p < end && *p == ':') {
      close();
      film = id - 1;
    } else if (id < IDS && member_of[id] >= 0) {
      asked[member_of[id]] = film;
    }
  }
  close();
  return found;
}

// Turns the order of the films into the order of the members, each member's ratings from the oldest to the newest.
void by_member(int films, int members, const int64_t* start, const int32_t* member, const uint8_t* mark,
               const int16_t* day, const int64_t* member_start, int16_t* out_film, uint8_t* out_mark,
               int16_t* out_day) {
  std::vector<int64_t> at(member_start, member_start + members);
  for (int f = 0; f < films; ++f)
    for (int64_t k = start[f]; k < start[f + 1]; ++k) {
      const int64_t to = at[member[k]]++;
      out_film[to] = static_cast<int16_t>(f);
      out_mark[to] = mark[k];
      out_day[to] = day[k];
    }
#pragma omp parallel
  {
    std::vector<uint64_t> keys;
#pragma omp for schedule(dynamic, 1024)
    for (int u = 0; u < members; ++u) {
      const int64_t from = member_start[u], to = member_start[u + 1];
      keys.clear();
      for (int64_t k = from; k < to; ++k)
        keys.push_back(static_cast<uint64_t>(static_cast<uint16_t>(out_day[k])) << 32 |
                       static_cast<uint64_t>(static_cast<uint16_t>(out_film[k])) << 8 | out_mark[k]);
      std::sort(keys.begin(), keys.end());
      for (int64_t k = from; k < to; ++k) {
        const uint64_t key = keys[k - from];
        out_day[k] = static_cast<int16_t>(key >> 32);
        out_film[k] = static_cast<int16_t>(key >> 8 & 0xffff);
        out_mark[k] = static_cast<uint8_t>(key & 0xff);
      }
    }
  }
}

// For every member, the place in the arrays ordered by member where the ratings before a day end.
void cut(int members, const int64_t* start, const int16_t* day, int until, int64_t* end) {
#pragma omp parallel for schedule(static)
  for (int u = 0; u < members; ++u)
    end[u] = std::lower_bound(day + start[u], day + start[u + 1], static_cast<int16_t>(until)) - day;
}
}
