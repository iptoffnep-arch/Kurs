/*
 * main.c - демонстрационная программа: дерево решений для регрессии.
 *
 * Сценарий: загрузка CSV -> разбиение на обучающую и тестовую выборки ->
 * обучение дерева CART -> оценка качества -> печать характеристик дерева.
 *
 * Пример: cart_tree data/housing.csv -d 6 -l 5 -t 0.3
 */
#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "csv.h"
#include "metrics.h"
#include "tree.h"

/* Генератор псевдослучайных чисел (xorshift32). */
static unsigned rng_next(unsigned *state)
{
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void usage(const char *prog)
{
    printf("Использование: %s <файл.csv> [параметры]\n", prog);
    printf("  -d <int>    максимальная глубина дерева   (по умолчанию 8)\n");
    printf("  -s <int>    min_samples_split              (по умолчанию 10)\n");
    printf("  -l <int>    min_samples_leaf               (по умолчанию 5)\n");
    printf("  -g <real>   min_impurity_decrease          (по умолчанию 0)\n");
    printf("  -f <int>    max_features, 0 - все признаки (по умолчанию 0)\n");
    printf("  -a <real>   ccp_alpha, параметр обрезки    (по умолчанию 0)\n");
    printf("  -t <real>   доля тестовой выборки          (по умолчанию 0.3)\n");
    printf("  -S <int>    зерно генератора               (по умолчанию 1)\n");
    printf("  -p <int>    печать дерева до уровня (0 - целиком)\n");
    printf("  -q          краткий вывод (одна строка)\n");
}

int main(int argc, char *argv[])
{
    const char *path;
    TreeParams p;
    double test_share = 0.3;
    int print_level = -1;
    int quiet = 0;
    Dataset ds;
    size_t n, n_test, n_train, i;
    size_t *perm = NULL;
    double *X_train = NULL, *y_train = NULL, *X_test = NULL, *y_test = NULL;
    double *pred_train = NULL, *pred_test = NULL;
    Node *root = NULL;
    unsigned rng;
    int arg;

#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    if (argc < 2) { usage(argv[0]); return 1; }
    path = argv[1];

    tree_params_default(&p);
    p.max_depth = 8;
    p.min_samples_split = 10;
    p.min_samples_leaf = 5;

    for (arg = 2; arg < argc; ++arg) {
        const char *a = argv[arg];
        if (!strcmp(a, "-d") && arg + 1 < argc) p.max_depth = atoi(argv[++arg]);
        else if (!strcmp(a, "-s") && arg + 1 < argc) p.min_samples_split = (size_t)atol(argv[++arg]);
        else if (!strcmp(a, "-l") && arg + 1 < argc) p.min_samples_leaf = (size_t)atol(argv[++arg]);
        else if (!strcmp(a, "-g") && arg + 1 < argc) p.min_impurity_decrease = atof(argv[++arg]);
        else if (!strcmp(a, "-f") && arg + 1 < argc) p.max_features = atoi(argv[++arg]);
        else if (!strcmp(a, "-a") && arg + 1 < argc) p.ccp_alpha = atof(argv[++arg]);
        else if (!strcmp(a, "-t") && arg + 1 < argc) test_share = atof(argv[++arg]);
        else if (!strcmp(a, "-S") && arg + 1 < argc) p.seed = (unsigned)atoi(argv[++arg]);
        else if (!strcmp(a, "-p") && arg + 1 < argc) print_level = atoi(argv[++arg]);
        else if (!strcmp(a, "-q")) quiet = 1;
        else { usage(argv[0]); return 1; }
    }

    if (csv_load(path, &ds) != 0) {
        fprintf(stderr, "Ошибка: не удалось загрузить файл %s\n", path);
        return 1;
    }

    n = ds.n;
    if (test_share < 0.0) test_share = 0.0;
    if (test_share > 0.9) test_share = 0.9;
    n_test = (size_t)(test_share * (double)n);
    n_train = n - n_test;

    perm = (size_t *)malloc(n * sizeof(size_t));
    X_train = (double *)malloc(n_train * (size_t)ds.n_features * sizeof(double));
    y_train = (double *)malloc(n_train * sizeof(double));
    X_test = (double *)malloc((n_test ? n_test : 1) * (size_t)ds.n_features * sizeof(double));
    y_test = (double *)malloc((n_test ? n_test : 1) * sizeof(double));
    pred_train = (double *)malloc(n_train * sizeof(double));
    pred_test = (double *)malloc((n_test ? n_test : 1) * sizeof(double));
    if (!perm || !X_train || !y_train || !X_test || !y_test || !pred_train || !pred_test) {
        fprintf(stderr, "Ошибка: недостаточно памяти\n");
        return 1;
    }

    /* Случайная перестановка индексов (Фишер - Йетс). */
    for (i = 0; i < n; ++i) perm[i] = i;
    rng = (p.seed != 0u) ? p.seed : 1u;
    for (i = n; i > 1; --i) {
        size_t j = (size_t)(rng_next(&rng) % (unsigned)i);
        size_t tmp = perm[i - 1];
        perm[i - 1] = perm[j];
        perm[j] = tmp;
    }

    for (i = 0; i < n_train; ++i) {
        size_t k = perm[i];
        memcpy(&X_train[i * (size_t)ds.n_features],
               &ds.X[k * (size_t)ds.n_features],
               (size_t)ds.n_features * sizeof(double));
        y_train[i] = ds.y[k];
    }
    for (i = 0; i < n_test; ++i) {
        size_t k = perm[n_train + i];
        memcpy(&X_test[i * (size_t)ds.n_features],
               &ds.X[k * (size_t)ds.n_features],
               (size_t)ds.n_features * sizeof(double));
        y_test[i] = ds.y[k];
    }

    root = tree_build(X_train, y_train, n_train, ds.n_features, &p);
    if (!root) {
        fprintf(stderr, "Ошибка: не удалось построить дерево\n");
        return 1;
    }

    for (i = 0; i < n_train; ++i) {
        const double *row = &X_train[i * (size_t)ds.n_features];
        pred_train[i] = tree_predict(root, row);
    }
    for (i = 0; i < n_test; ++i) {
        const double *row = &X_test[i * (size_t)ds.n_features];
        pred_test[i] = tree_predict(root, row);
    }

    if (quiet) {
        printf("d=%d leaves=%zu train_rmse=%.4f test_rmse=%.4f test_mae=%.4f "
               "train_r2=%.4f test_r2=%.4f\n",
               p.max_depth, tree_n_leaves(root),
               rmse(y_train, pred_train, n_train),
               n_test ? rmse(y_test, pred_test, n_test) : 0.0,
               n_test ? mae(y_test, pred_test, n_test) : 0.0,
               r2(y_train, pred_train, n_train),
               n_test ? r2(y_test, pred_test, n_test) : 0.0);
    } else {
        printf("Набор данных: %zu объектов, %d признаков\n", ds.n, ds.n_features);
        printf("Выборки: обучающая %zu, тестовая %zu\n", n_train, n_test);
        printf("Параметры: max_depth=%d, min_samples_split=%zu, "
               "min_samples_leaf=%zu,\n           "
               "min_impurity_decrease=%.6f, max_features=%d, ccp_alpha=%.6f\n",
               p.max_depth, p.min_samples_split, p.min_samples_leaf,
               p.min_impurity_decrease, p.max_features, p.ccp_alpha);
        printf("Дерево: глубина %zu, листьев %zu, узлов %zu\n",
               tree_depth(root), tree_n_leaves(root), tree_nodes(root));
        printf("Обучение: RMSE=%.4f  MAE=%.4f  R2=%.4f\n",
               rmse(y_train, pred_train, n_train),
               mae(y_train, pred_train, n_train),
               r2(y_train, pred_train, n_train));
        if (n_test > 0)
            printf("Тест:     RMSE=%.4f  MAE=%.4f  R2=%.4f\n",
                   rmse(y_test, pred_test, n_test),
                   mae(y_test, pred_test, n_test),
                   r2(y_test, pred_test, n_test));
        if (print_level >= 0) tree_print(root, print_level);
    }

    tree_free(root);
    free(pred_train);
    free(pred_test);
    free(X_train);
    free(y_train);
    free(X_test);
    free(y_test);
    free(perm);
    csv_free(&ds);
    return 0;
}
