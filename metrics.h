/* metrics.h - метрики качества регрессионной модели. */
#ifndef CART_METRICS_H
#define CART_METRICS_H

#include <stddef.h>

double mse(const double *y, const double *pred, size_t n);
double rmse(const double *y, const double *pred, size_t n);
double mae(const double *y, const double *pred, size_t n);
double r2(const double *y, const double *pred, size_t n);

#endif /* CART_METRICS_H */
