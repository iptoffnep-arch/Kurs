/*
 * csv.c - загрузка таблицы числовых данных из CSV-файла.
 *
 * Поддерживаются разделители ';' и ',' (определяется по первой строке),
 * десятичный разделитель - точка. Строки с числом полей, отличным от
 * ожидаемого, пропускаются.
 */
#include "csv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CART_LINE_MAX 8192

/* Разбор строки: записывает значения в out, возвращает их число. */
static int parse_fields(char *s, char sep, double *out, int max_fields)
{
    int n = 0;
    char *p = s;
    for (;;) {
        char *end;
        double v;
        if (n >= max_fields) break;
        v = strtod(p, &end);
        if (end == p) break;              /* нечисловое поле */
        out[n++] = v;
        if (*end != sep) break;
        p = end + 1;
    }
    return n;
}

int csv_load(const char *path, Dataset *ds)
{
    FILE *f;
    char line[CART_LINE_MAX];
    char sep;
    size_t cap = 0, n = 0;
    int nf = 0;
    double *X = NULL, *y = NULL;
    double *buf = NULL;

    if (!ds) return -1;
    memset(ds, 0, sizeof(*ds));

    f = fopen(path, "r");
    if (!f) return -1;

    if (!fgets(line, sizeof(line), f)) {   /* строка заголовков */
        fclose(f);
        return -1;
    }
    sep = (strchr(line, ';') != NULL) ? ';' : ',';

    buf = (double *)malloc(1024 * sizeof(double));
    if (!buf) { fclose(f); return -1; }

    while (fgets(line, sizeof(line), f)) {
        int cnt = parse_fields(line, sep, buf, 1024);
        size_t i;

        if (cnt < 2) continue;             /* пустая или битая строка */
        if (nf == 0) {
            nf = cnt;
        } else if (cnt != nf) {
            continue;
        }

        if (n == cap) {
            size_t new_cap = (cap == 0) ? 256 : cap * 2;
            size_t m = (size_t)(nf - 1);
            double *newX = (double *)realloc(X, new_cap * m * sizeof(double));
            double *newY = (double *)realloc(y, new_cap * sizeof(double));
            if (!newX || !newY) {
                free(newX ? newX : X);
                free(newY ? newY : y);
                free(buf);
                fclose(f);
                return -1;
            }
            X = newX;
            y = newY;
            cap = new_cap;
        }

        for (i = 0; i + 1 < (size_t)nf; ++i)
            X[n * (size_t)(nf - 1) + i] = buf[i];
        y[n] = buf[nf - 1];
        ++n;
    }

    free(buf);
    fclose(f);

    ds->X = X;
    ds->y = y;
    ds->n = n;
    ds->n_features = nf - 1;
    return (n > 0 && nf > 1) ? 0 : -1;
}

void csv_free(Dataset *ds)
{
    if (!ds) return;
    free(ds->X);
    free(ds->y);
    memset(ds, 0, sizeof(*ds));
}
