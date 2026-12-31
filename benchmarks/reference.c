#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double evsi(const double *d, const double *w, size_t n, size_t outcomes) {
    double total = 0, prior = 0;
    for (size_t j = 0; j < outcomes; ++j, w += n) {
        double acc[8] = {0};
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            for (size_t k = 0; k < 8; ++k)
                acc[k] = fma(d[i+k], w[i+k], acc[k]);
        double sum = 0;
        for (size_t k = 0; k < 8; ++k) sum += acc[k];
        for (; i < n; ++i) sum += d[i] * w[i];
        total += fmax(sum, 0);
    }
    for (size_t i = 0; i < n; ++i) prior += d[i];
    return (total - fmax(prior, 0)) / n;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    size_t n = strtoul(argv[2], NULL, 10);
    FILE *fp = fopen(argv[1], "rb");
    if (!fp || !n || fseek(fp, 0, SEEK_END)) return 1;
    long size = ftell(fp);
    if (size <= 0 || size % sizeof(double)) return 1;
    size_t count = size / sizeof(double);
    if (count % n || count / n < 2) return 1;
    rewind(fp);
    double *data = malloc(size);
    if (!data || fread(data, sizeof(double), count, fp) != count) return 1;
    fclose(fp);
    for (int i = 0; i < 13; ++i) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        double v = 0;
        for (int repeat = 0; repeat < 32; ++repeat) {
            __asm__ volatile("" ::: "memory");
            v = evsi(data, data+n, n, count/n-1);
            __asm__ volatile("" : : "g"(v));
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        if (i >= 2) printf("%lld %.17e\n", ((long long)(b.tv_sec-a.tv_sec)*1000000000+b.tv_nsec-a.tv_nsec)/32, v);
    }
    free(data);
}
