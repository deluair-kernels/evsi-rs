#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
  size_t len;
  double *q, *odds, *delta;
} Group;
static inline double power(double x, int n) {
  double a = 1;
  while (n) {
    if (n & 1)
      a *= x;
    n >>= 1;
    x *= x;
  }
  return a;
}
typedef struct {
  const Group *groups;
  int n, worker, workers;
  double gain[513];
} Job;

static void *integrate(void *arg) {
  Job *job = arg;
  int n = job->n;
  double *gain = job->gain, choose[513] = {1};
  for (int k = 0; k < n; k++)
    choose[k + 1] = choose[k] * ((double)(n - k) / (k + 1));
  for (int s = 0; s < 2; s++) {
    Group g = job->groups[s];
    size_t begin = g.len * job->worker / job->workers;
    size_t end = g.len * (job->worker + 1) / job->workers;
    double sums[513][16] = {0};
    for (size_t j = begin; j < end; j += 16) {
      double w[16] = {0}, o[16] = {0};
      for (size_t i = 0; i < 16 && j + i < end; i++) {
        o[i] = g.odds[j + i];
        w[i] = power(g.q[j + i], n) * g.delta[j + i];
        sums[0][i] += w[i];
      }
      for (int k = 1; k <= n; k++) {
        for (int i = 0; i < 16; i++) {
          w[i] *= o[i];
          sums[k][i] += w[i];
        }
      }
    }
    for (int k = 0; k <= n; k++) {
      double a = 0;
      for (int i = 0; i < 16; i++)
        a += sums[k][i];
      gain[s ? n - k : k] += choose[k] * a;
    }
  }
  return NULL;
}

static double evsi(const Group *groups, double prior, int n, int workers) {
  Job jobs[4];
  pthread_t handles[4];
  for (int i = 0; i < workers; i++)
    jobs[i] = (Job){groups, n, i, workers, {0}};
  for (int i = 1; i < workers; i++)
    if (pthread_create(&handles[i], NULL, integrate, &jobs[i]))
      abort();
  integrate(&jobs[0]);
  double *gain = jobs[0].gain;
  for (int i = 1; i < workers; i++) {
    if (pthread_join(handles[i], NULL))
      abort();
    for (int k = 0; k <= n; k++)
      gain[k] += jobs[i].gain[k];
  }
  double total = 0;
  for (int k = 0; k <= n; k++)
    total += fmax(0, gain[k]);
  return fmax(0, total - fmax(0, prior)) / (groups[0].len + groups[1].len);
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  int n = atoi(argv[2]), workers = atoi(argv[3]);
  if (workers < 1 || workers > 4)
    return 1;
  FILE *fp = fopen(argv[1], "rb");
  if (!fp || n < 1 || n > 512 || fseek(fp, 0, SEEK_END))
    return 1;
  long bytes = ftell(fp);
  if (bytes <= 0 || bytes % 16)
    return 1;
  size_t len = bytes / 16;
  rewind(fp);
  double *data = malloc(bytes);
  if (!data || fread(data, 16, len, fp) != len)
    return 1;
  fclose(fp);
  Group groups[2] = {0};
  for (int s = 0; s < 2; s++) {
    groups[s].q = malloc(3 * len * sizeof(double));
    if (!groups[s].q)
      return 1;
    groups[s].odds = groups[s].q + len;
    groups[s].delta = groups[s].odds + len;
  }
  double prior = 0;
  for (size_t i = 0; i < len; i++) {
    double p = data[i];
    Group *g = &groups[p > 0.5];
    size_t t = g->len++;
    g->q[t] = fmax(p, 1 - p);
    g->odds[t] = fmin(p, 1 - p) / g->q[t];
    g->delta[t] = data[i + len];
    prior += data[i + len];
  }
  for (int i = 0; i < 11; i++) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    double v = 0;
    for (int repeat = 0; repeat < 8; repeat++) {
      __asm__ volatile("" ::: "memory");
      v = evsi(groups, prior, n, workers);
      __asm__ volatile("" : : "g"(v));
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (i >= 2)
      printf("%lld %.17e\n",
             ((long long)(b.tv_sec - a.tv_sec) * 1000000000 + b.tv_nsec -
              a.tv_nsec) /
                 8,
             v);
  }
  free(data);
  for (int i = 0; i < 2; i++)
    free(groups[i].q);
}
