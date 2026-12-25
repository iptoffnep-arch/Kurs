/* metrics.c - метрики качества регрессионной модели. */
#include "metrics.h"

#include <math.h>

double mse(const double *y, const double *pred, size_t n)
{
    double s = 0.0;
    size_t i;
    if (n == 0) return 0.0;
    for (i = 0; i < n; ++i) {
        double d = y[i] - pred[i];
        s += d * d;
    }
    return s / (double)n;
}

double rmse(const double *y, const double *pred, size_t n)
{
    return sqrt(mse(y, pred, n));
}

double mae(const double *y, const double *pred, size_t n)
{
    double s = 0.0;
    size_t i;
    if (n == 0) return 0.0;
    for (i = 0; i < n; ++i) s += fabs(y[i] - pred[i]);
    return s / (double)n;
}

double r2(const double *y, const double *pred, size_t n)
{
    double mean = 0.0, num = 0.0, den = 0.0;
    size_t i;
    if (n == 0) return 0.0;
    for (i = 0; i < n; ++i) mean += y[i];
    mean /= (double)n;
    for (i = 0; i < n; ++i) {
        double e = y[i] - pred[i];
        double d = y[i] - mean;
        num += e * e;
        den += d * d;
    }
    return (den > 0.0) ? 1.0 - num / den : 0.0;
}
