// Counts for every pair of films how many members loved both: the matrix B'B of the first version, on all members.

#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" {

// place[film] is the row of a film in the table, or -1 if it is left out. The table is k * k and symmetric.
void pairs(int members, const int64_t* start, const int64_t* end, const int16_t* film, const uint8_t* mark, int loved,
           const int32_t* place, int k, int32_t* table, int32_t* basket) {
  // Members are read in blocks. Within a block each thread owns some rows of the table, so nobody waits.
  constexpr int BLOCK = 20000;
  std::vector<int32_t> items;
  std::vector<int64_t> from(BLOCK + 1);
  for (int a = 0; a < members; a += BLOCK) {
    const int b = std::min(members, a + BLOCK);
    items.clear();
    for (int u = a; u < b; ++u) {
      from[u - a] = static_cast<int64_t>(items.size());
      for (int64_t i = start[u]; i < end[u]; ++i)
        if ((mark[i] & 7) >= loved && place[film[i]] >= 0) items.push_back(place[film[i]]);
      std::sort(items.begin() + from[u - a], items.end());
      basket[u] = static_cast<int32_t>(items.size() - from[u - a]);
    }
    from[b - a] = static_cast<int64_t>(items.size());
    // rows are popular first, so a round robin of small stripes shares the work fairly
#pragma omp parallel for schedule(dynamic, 1)
    for (int stripe = 0; stripe < 64; ++stripe)
      for (int u = 0; u < b - a; ++u) {
        const int32_t *first = items.data() + from[u], *last = items.data() + from[u + 1];
        for (const int32_t* x = first; x < last; ++x) {
          if (*x % 64 != stripe) continue;
          int32_t* row = table + static_cast<int64_t>(*x) * k;
          for (const int32_t* y = x; y < last; ++y) ++row[*y];
        }
      }
  }
#pragma omp parallel for schedule(dynamic, 16)
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < i; ++j) table[static_cast<int64_t>(i) * k + j] = table[static_cast<int64_t>(j) * k + i];
}
}
