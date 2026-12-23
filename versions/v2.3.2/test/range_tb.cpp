// Dynamic-range check for block floating point: max error relative to max |C|.
#include <cmath>
#include <cstdio>
#include <vector>
extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N);
static unsigned st = 7;
static double urand() { st = st * 1664525u + 1013904223u; return (st >> 8) * (1.0 / 16777216.0); }
static float val(int mode) {
    double x = urand() * 2 - 1;
    switch (mode) {
    case 0: return (float)x;                                   // [-1, 1]
    case 1: return (float)(x * 1000.0);                        // large
    case 2: return (float)(x * 0.001);                         // small
    case 3: return (float)(x * std::pow(10.0, urand() * 8 - 4)); // mixed 1e-4 .. 1e4 per element
    case 4: return urand() < 0.5 ? 0.0f : (float)x;            // half zeros
    default: return (float)(x * 1e-30);                        // tiny
    }
}
int main() {
    struct { int M, K, N, ma, mb; const char *name; } cs[] = {
        {64, 288, 32, 0, 0, "[-1,1] x [-1,1]"}, {64, 288, 32, 1, 2, "1e3 x 1e-3"},
        {64, 288, 32, 3, 3, "mixed 1e-4..1e4"}, {64, 288, 32, 4, 4, "half zeros"},
        {64, 768, 1, 3, 0, "mixed x [-1,1], N=1"}, {32, 288, 64, 5, 1, "1e-30 x 1e3"},
        {768, 768, 768, 0, 0, "square [-1,1]"}};
    int fails = 0;
    for (auto &c : cs) {
        std::vector<float> A((size_t)c.M * c.K), B((size_t)c.K * c.N), C((size_t)c.M * c.N);
        for (auto &x : A) x = val(c.ma);
        for (auto &x : B) x = val(c.mb);
        gemm(A.data(), B.data(), C.data(), c.M, c.K, c.N);
        double maxerr = 0, maxref = 0, maxrel_row = 0;
        for (int i = 0; i < c.M; i++) for (int j = 0; j < c.N; j++) {
            double r = 0, scale = 0;
            for (int k = 0; k < c.K; k++) {
                double p = (double)A[(size_t)i * c.K + k] * B[(size_t)k * c.N + j];
                r += p; scale += std::fabs(p);
            }
            double e = std::fabs(r - C[(size_t)i * c.N + j]);
            maxerr = std::fmax(maxerr, e); maxref = std::fmax(maxref, std::fabs(r));
            if (scale > 0) maxrel_row = std::fmax(maxrel_row, e / scale);   // error vs sum|a*b|
        }
        bool ok = maxrel_row < 1e-4;
        fails += !ok;
        std::printf("  %-22s M=%-3d K=%-3d N=%-3d max|err|=%.2e  max|C|=%.2e  err/sum|ab|=%.2e %s\n",
                    c.name, c.M, c.K, c.N, maxerr, maxref, maxrel_row, ok ? "ok" : "BAD");
    }
    std::printf("%s\n", fails ? "SOME BAD" : "ALL OK");
    return fails;
}
