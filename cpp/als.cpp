// Alternating Least Squares on all ratings.
//
// Each member u and each film i has a vector. With the films held still, the best vector of a member is the
// solution of a small linear system, and the other way round, so that every step is exact and needs no
// learning rate. Two readings of the same method are offered:
//
//   stars    r_ui = mu + b_u + b_i + p_u'q_i, learnt from the films a member rated (how will they rate it?)
//   choices  1 = p_u'q_i for a loved film, and a small pull towards 0 for all films (will they reach for it?)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

// Adds x x' for up to four rows at a time to the upper triangle of A.
void add_rows(float* __restrict A, const float* const* x, const float* w, int rows, int d) {
  const float *a = x[0], *b = x[rows > 1 ? 1 : 0], *c = x[rows > 2 ? 2 : 0], *e = x[rows > 3 ? 3 : 0];
  const float wa = w[0], wb = rows > 1 ? w[1] : 0, wc = rows > 2 ? w[2] : 0, we = rows > 3 ? w[3] : 0;
  for (int i = 0; i < d; ++i) {
    const float fa = wa * a[i], fb = wb * b[i], fc = wc * c[i], fe = we * e[i];
    float* __restrict row = A + i * d;
#pragma omp simd
    for (int j = i; j < d; ++j) row[j] += fa * a[j] + fb * b[j] + fc * c[j] + fe * e[j];
  }
}

// Solves A x = b for a symmetric positive A of which only the upper triangle is given. A and b are used up.
void solve(float* __restrict A, float* __restrict b, int d) {
  for (int i = 0; i < d; ++i) {
    float* __restrict ri = A + i * d;
    const float root = 1.0f / std::sqrt(std::max(ri[i], 1e-9f));
    for (int j = i; j < d; ++j) ri[j] *= root;
    for (int k = i + 1; k < d; ++k) {
      const float f = ri[k];
      float* __restrict rk = A + k * d;
#pragma omp simd
      for (int j = k; j < d; ++j) rk[j] -= f * ri[j];
    }
  }
  for (int i = 0; i < d; ++i) {  // R'y = b
    b[i] /= A[i * d + i];
    const float f = b[i];
    for (int j = i + 1; j < d; ++j) b[j] -= f * A[i * d + j];
  }
  for (int i = d - 1; i >= 0; --i) {  // R x = y
    float s = b[i];
    for (int j = i + 1; j < d; ++j) s -= A[i * d + j] * b[j];
    b[i] = s / A[i * d + i];
  }
}

}  // namespace

extern "C" {

// Exact vectors for one side with the other side held still.
//
// start, other, mark, day: the ratings of this side. Ratings on or after `until` are never looked at, and those
// of the contest's own exam only if `exam` is 1.
// X is n * d and Y is m * d. With stars, the last number of a vector is its bias and Y's bias enters the target.
// weight_all is the pull towards 0 for every film (0 = stars), half_life in days lets old choices fade (0 = never).
void side(int64_t n, int64_t m, int d, const int64_t* start, const void* other, int wide, const uint8_t* mark,
          const int16_t* day, int until, int exam, int loved, float mu, float lambda, float weight_all,
          float half_life, const float* Y, float* X) {
  const int32_t* wide_other = static_cast<const int32_t*>(other);
  const int16_t* short_other = static_cast<const int16_t*>(other);
  const bool stars = weight_all <= 0;
  std::vector<float> gram(static_cast<size_t>(d) * d, 0.0f), fade;
  if (half_life > 0) {
    fade.resize(until + 1);
    for (int k = 0; k <= until; ++k) fade[k] = std::exp2(-static_cast<float>(until - k) / half_life);
  }
  if (!stars) {
#pragma omp parallel
    {
      std::vector<float> mine(gram.size(), 0.0f);
      const float one[4] = {1, 1, 1, 1};
#pragma omp for schedule(static)
      for (int64_t j = 0; j < m; j += 4) {
        const float* rows[4];
        const int k = static_cast<int>(std::min<int64_t>(4, m - j));
        for (int r = 0; r < k; ++r) rows[r] = Y + (j + r) * d;
        add_rows(mine.data(), rows, one, k, d);
      }
#pragma omp critical
      for (size_t k = 0; k < gram.size(); ++k) gram[k] += mine[k];
    }
    for (float& g : gram) g *= weight_all;
  }
#pragma omp parallel
  {
    std::vector<float> A(gram.size()), b(d), kept(4 * static_cast<size_t>(d));
#pragma omp for schedule(dynamic, 64)
    for (int64_t u = 0; u < n; ++u) {
      std::copy(gram.begin(), gram.end(), A.begin());
      std::fill(b.begin(), b.end(), 0.0f);
      const float* rows[4];
      float w[4];
      int have = 0;
      float seen = 0;
      for (int64_t k = start[u]; k < start[u + 1]; ++k) {
        if (day[k] >= until || (!exam && (mark[k] & 8))) continue;
        const int r = mark[k] & 7;
        if (!stars && r < loved) continue;
        const float* y = Y + static_cast<int64_t>(wide ? wide_other[k] : short_other[k]) * d;
        const float now = fade.empty() ? 1.0f : fade[day[k]];
        float goal = 1.0f;
        if (stars) {
          float* copy = kept.data() + have * d;  // the bias of this side has the constant 1 as its partner
          std::copy(y, y + d - 1, copy);
          copy[d - 1] = 1.0f;
          goal = r - mu - y[d - 1];
          y = copy;
        }
        for (int j = 0; j < d; ++j) b[j] += now * goal * y[j];
        rows[have] = y;
        w[have++] = now;
        seen += now;
        if (have == 4) add_rows(A.data(), rows, w, 4, d), have = 0;
      }
      if (have > 0) add_rows(A.data(), rows, w, have, d);
      float* x = X + u * d;
      if (seen == 0) {
        std::fill(x, x + d, 0.0f);
        continue;
      }
      const float ridge = lambda * (seen + weight_all * m);
      for (int j = 0; j < d; ++j) A[j * d + j] += ridge;
      solve(A.data(), b.data(), d);
      std::copy(b.begin(), b.end(), x);
    }
  }
}

// The error of the stars model: in stars, on the exam ratings (exam = 1) or on all ratings of a period.
void error(int64_t n, int d, const int64_t* start, const int16_t* film, const uint8_t* mark, const int16_t* day, int from,
           int until, int exam, float mu, const float* P, const float* Q, double* out) {
  double square = 0, plain = 0;
  int64_t count = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : square, plain, count)
  for (int64_t u = 0; u < n; ++u)
    for (int64_t k = start[u]; k < start[u + 1]; ++k) {
      if (day[k] < from || day[k] >= until || (exam && !(mark[k] & 8))) continue;
      const float *p = P + u * d, *q = Q + static_cast<int64_t>(film[k]) * d;
      float guess = mu + p[d - 1] + q[d - 1];
      for (int j = 0; j < d - 1; ++j) guess += p[j] * q[j];
      const double miss = (mark[k] & 7) - std::min(5.0f, std::max(1.0f, guess));
      square += miss * miss;
      plain += std::fabs(miss);
      ++count;
    }
  out[0] = std::sqrt(square / std::max<int64_t>(count, 1));
  out[1] = plain / std::max<int64_t>(count, 1);
  out[2] = static_cast<double>(count);
}
}
