#include <cmath>
#include <cstdio>
#include <vector>
extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N);
static float frand(unsigned &st) { st = st * 1664525u + 1013904223u; return (float)((st >> 8) * (1.0 / 16777216.0) * 2.0 - 1.0); }
int main() {
    int shapes[][3] = {{40,288,1},{17,288,1},{1,768,1},{33,288,17},{20,288,65},{20,768,80},{50,288,16},{16,16,1},{5,100,3},{24,288,48},{40,768,96},{8,288,33}};
    int fails = 0;
    for (auto &s : shapes) {
        int M = s[0], K = s[1], N = s[2]; unsigned st = 99 + M + K + N;
        std::vector<float> A((size_t)M*K), B((size_t)K*N), C((size_t)M*N, 12345.f);
        for (auto &x : A) x = frand(st); for (auto &x : B) x = frand(st);
        gemm(A.data(), B.data(), C.data(), M, K, N);
        double maxerr = 0;
        for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
            double acc = 0; for (int k = 0; k < K; k++) acc += (double)A[(size_t)i*K+k] * B[(size_t)k*N+j];
            maxerr = std::fmax(maxerr, std::fabs(acc - C[(size_t)i*N+j]));
        }
        bool ok = maxerr <= 1e-2; fails += !ok;
        std::printf("  M=%-3d K=%-3d N=%-3d %s max|err|=%.2e\n", M, K, N, ok ? "PASS" : "FAIL", maxerr);
    }
    std::printf("%s\n", fails ? "SOME FAIL" : "ALL PASS"); return fails;
}
