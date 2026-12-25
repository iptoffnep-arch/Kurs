/*
 * csv.h - загрузка таблицы числовых данных из CSV-файла.
 * Первая строка файла считается строкой заголовков и пропускается.
 * Последний столбец - целевая переменная, остальные - признаки.
 */
#ifndef CART_CSV_H
#define CART_CSV_H

#include <stddef.h>

typedef struct {
    double *X;          // матрица признаков : n строк x n_features* /
    double *y;          /* целевая переменная: n значений          */
    size_t  n;          /* число объектов                          */
    int     n_features; /* число признаков                         */
} Dataset;

/* Загрузка файла. Возвращает 0 при успехе, -1 при ошибке. */
int csv_load(const char *path, Dataset *ds);

/* Освобождение памяти, занятой набором данных. */
void csv_free(Dataset *ds);

#endif /* CART_CSV_H */
