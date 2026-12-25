
#ifndef CART_TREE_H
#define CART_TREE_H

#include <stddef.h>

typedef struct Node {
    int          feature;    /* индекс признака; -1, если это лист */
    double       threshold;  /* порог: x[feature] <= threshold     */
    double       prediction; /* прогноз: среднее отклика в узле    */
    double       sse;        /* сумма квадратов ошибок в узле      */
    size_t       n_samples;  /* число объектов в узле              */
    struct Node *left;       /* левый потомок (NULL у листа)       */
    struct Node *right;      /* правый потомок (NULL у листа)      */
} Node;

typedef struct {
    int    max_depth;             /* 0 - глубина не ограничена   */
    size_t min_samples_split;     /* минимум объектов для узла   */
    size_t min_samples_leaf;      /* минимум объектов в листе    */
    double min_impurity_decrease; /* минимальное уменьшение SSE  */
    int    max_features;          /* 0 - все признаки            */
    double ccp_alpha;             /* параметр обрезки            */
    unsigned seed;                /* начальное состояние ГПСЧ    */
} TreeParams;

/* Значения параметров по умолчанию. */
void tree_params_default(TreeParams *p);

/* Построение дерева; при ошибке памяти возвращается NULL. */
Node *tree_build(const double *X, const double *y, size_t n, int n_features,
                 const TreeParams *p);

/* Прогноз для одного объекта x (массив из n_features значений). */
double tree_predict(const Node *root, const double *x);

/* Стоимостно-сложностная обрезка: ветви с alpha_eff <= alpha
 * стягиваются в лист. Дерево изменяется на месте. */
void tree_prune(Node *root, double alpha);

/* Характеристики дерева. */
size_t tree_n_leaves(const Node *root);
size_t tree_depth(const Node *root);
size_t tree_nodes(const Node *root);

/* Печать дерева. max_level <= 0 - печатать полностью. */
void tree_print(const Node *root, int max_level);

/* Освобождение памяти, занятой деревом (обход снизу вверх). */
void tree_free(Node *root);

#endif /* CART_TREE_H */
