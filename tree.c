/*
 * tree.c - регрессионное дерево решений (алгоритм CART).
 *
 * Критерий разбиения - минимизация суммы сумм квадратов ошибок
 * дочерних узлов (эквивалентно максимизации уменьшения SSE).
 * Поиск лучшего порога для признака выполняется после сортировки
 * его значений за один линейный проход.
 */
#include "tree.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Пара "значение признака - индекс объекта" для сортировки. */
typedef struct {
    double value;
    size_t index;
} SortItem;

/* Контекст построения: общие буферы для всех рекурсивных вызовов. */
typedef struct {
    const double *X;        /* матрица признаков (n x n_features) */
    const double *y;        /* вектор отклика                     */
    int           n_features;
    TreeParams    p;        /* параметры обучения                 */
    unsigned      rng;      /* состояние генератора               */
    SortItem     *sort_buf; /* рабочий буфер размером n           */
    int          *feat_buf; /* буфер индексов признаков           */
} BuildCtx;

/* ---------- генератор псевдослучайных чисел (xorshift32) ---------- */

static unsigned rng_next(unsigned *state)
{
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* ---------- вспомогательные функции ---------- */

/* Сумма квадратов отклонений отклика от среднего по узлу. */
static double sse_idx(const double *y, const size_t *idx, size_t n)
{
    double sum = 0.0, sq = 0.0;
    size_t i;
    for (i = 0; i < n; ++i) {
        double v = y[idx[i]];
        sum += v;
        sq  += v * v;
    }
    return sq - sum * sum / (double)n;
}

static int cmp_items(const void *a, const void *b)
{
    const SortItem *x = (const SortItem *)a;
    const SortItem *y = (const SortItem *)b;
    if (x->value < y->value) return -1;
    if (x->value > y->value) return 1;
    if (x->index < y->index) return -1;
    if (x->index > y->index) return 1;
    return 0;
}

/*
 * Поиск лучшего разбиения узла.
 * Возвращает 1 и записывает признак и порог, если разбиение найдено,
 * и 0, если разбиение не найдено или выигрыш слишком мал.
 */
static int find_best_split(BuildCtx *c, const size_t *idx, size_t n,
                           int *out_feature, double *out_threshold)
{
    const size_t nf = (size_t)c->n_features;
    const size_t min_leaf = c->p.min_samples_leaf;
    double parent_sse = sse_idx(c->y, idx, n);
    double best_gain = 0.0;
    int    best_feature = -1;
    double best_threshold = 0.0;
    int    n_used = c->n_features;
    int    i;

    for (i = 0; i < n_used; ++i) c->feat_buf[i] = i;

    /* Случайное подмножество признаков (частичная перестановка
       Фишера - Йетса); используется для случайного леса. */
    if (c->p.max_features > 0 && c->p.max_features < n_used) {
        int k = c->p.max_features;
        for (i = 0; i < k; ++i) {
            int j = i + (int)(rng_next(&c->rng) % (unsigned)(n_used - i));
            int tmp = c->feat_buf[i];
            c->feat_buf[i] = c->feat_buf[j];
            c->feat_buf[j] = tmp;
        }
        n_used = k;
    }

    for (i = 0; i < n_used; ++i) {
        const int f = c->feat_buf[i];
        size_t j;
        double sum_left = 0.0, sq_left = 0.0;
        double sum_right = 0.0, sq_right = 0.0;
        SortItem *items = c->sort_buf;

        for (j = 0; j < n; ++j) {
            items[j].value = c->X[idx[j] * nf + (size_t)f];
            items[j].index = idx[j];
        }
        qsort(items, n, sizeof(SortItem), cmp_items);

        for (j = 0; j < n; ++j) {
            double v = c->y[items[j].index];
            sum_right += v;
            sq_right  += v * v;
        }

        for (j = 0; j + 1 < n; ++j) {
            double v = c->y[items[j].index];
            double sse_l, sse_r, gain;
            size_t nl, nr;

            sum_left  += v;
            sq_left   += v * v;
            sum_right -= v;
            sq_right  -= v * v;

            /* Порог осмыслен только между разными значениями. */
            if (items[j].value == items[j + 1].value) continue;

            nl = j + 1;
            nr = n - nl;
            if (nl < min_leaf || nr < min_leaf) continue;

            sse_l = sq_left  - sum_left  * sum_left  / (double)nl;
            sse_r = sq_right - sum_right * sum_right / (double)nr;
            if (sse_l < 0.0) sse_l = 0.0;
            if (sse_r < 0.0) sse_r = 0.0;

            gain = parent_sse - sse_l - sse_r;
            if (gain > best_gain) {
                best_gain = gain;
                best_feature = f;
                best_threshold = 0.5 * (items[j].value + items[j + 1].value);
            }
        }
    }

    if (best_feature < 0 || best_gain <= c->p.min_impurity_decrease)
        return 0;

    *out_feature = best_feature;
    *out_threshold = best_threshold;
    return 1;
}

static Node *build_node(BuildCtx *c, const size_t *idx, size_t n, int depth)
{
    Node *nd = (Node *)calloc(1, sizeof(Node));
    size_t *left_idx = NULL, *right_idx = NULL;
    size_t nl = 0, nr = 0, j;
    int feature;
    double threshold;
    Node *left, *right;

    if (!nd) return NULL;

    nd->feature = -1;
    nd->n_samples = n;
    nd->prediction = 0.0;
    for (j = 0; j < n; ++j) nd->prediction += c->y[idx[j]];
    nd->prediction /= (double)n;
    nd->sse = sse_idx(c->y, idx, n);

    /* Проверка ограничений: узел становится листом. */
    if (c->p.max_depth > 0 && depth >= c->p.max_depth) return nd;
    if (n < c->p.min_samples_split) return nd;
    if (n < 2 * c->p.min_samples_leaf) return nd;

    if (!find_best_split(c, idx, n, &feature, &threshold)) return nd;

    left_idx  = (size_t *)malloc(n * sizeof(size_t));
    right_idx = (size_t *)malloc(n * sizeof(size_t));
    if (!left_idx || !right_idx) {
        free(left_idx);
        free(right_idx);
        return nd;
    }

    for (j = 0; j < n; ++j) {
        size_t k = idx[j];
        if (c->X[k * (size_t)c->n_features + (size_t)feature] <= threshold)
            left_idx[nl++] = k;
        else
            right_idx[nr++] = k;
    }

    if (nl < c->p.min_samples_leaf || nr < c->p.min_samples_leaf) {
        free(left_idx);
        free(right_idx);
        return nd;
    }

    left  = build_node(c, left_idx,  nl, depth + 1);
    right = build_node(c, right_idx, nr, depth + 1);
    free(left_idx);
    free(right_idx);

    if (!left || !right) {           /* нехватка памяти */
        tree_free(left);
        tree_free(right);
        return nd;
    }

    nd->feature = feature;
    nd->threshold = threshold;
    nd->left = left;
    nd->right = right;
    return nd;
}

/* ---------- открытые функции ---------- */

void tree_params_default(TreeParams *p)
{
    p->max_depth = 0;
    p->min_samples_split = 2;
    p->min_samples_leaf = 1;
    p->min_impurity_decrease = 0.0;
    p->max_features = 0;
    p->ccp_alpha = 0.0;
    p->seed = 12345u;
}

Node *tree_build(const double *X, const double *y, size_t n, int n_features,
                 const TreeParams *p)
{
    BuildCtx c;
    size_t *idx = NULL;
    size_t i;
    Node *root;

    if (!X || !y || !p || n == 0 || n_features <= 0) return NULL;

    memset(&c, 0, sizeof(c));
    c.X = X;
    c.y = y;
    c.n_features = n_features;
    c.p = *p;
    c.rng = (p->seed != 0u) ? p->seed : 1u;
    if (c.p.min_samples_leaf < 1) c.p.min_samples_leaf = 1;
    if (c.p.min_samples_split < 2) c.p.min_samples_split = 2;

    c.sort_buf = (SortItem *)malloc(n * sizeof(SortItem));
    c.feat_buf = (int *)malloc((size_t)n_features * sizeof(int));
    idx = (size_t *)malloc(n * sizeof(size_t));
    if (!c.sort_buf || !c.feat_buf || !idx) {
        free(c.sort_buf);
        free(c.feat_buf);
        free(idx);
        return NULL;
    }
    for (i = 0; i < n; ++i) idx[i] = i;

    root = build_node(&c, idx, n, 0);
    if (root && p->ccp_alpha > 0.0) tree_prune(root, p->ccp_alpha);

    free(c.sort_buf);
    free(c.feat_buf);
    free(idx);
    return root;
}

double tree_predict(const Node *root, const double *x)
{
    const Node *nd = root;
    if (!nd) return 0.0;
    while (nd->feature >= 0 && nd->left && nd->right) {
        nd = (x[nd->feature] <= nd->threshold) ? nd->left : nd->right;
    }
    return nd->prediction;
}

/* ---------- обрезка дерева ---------- */
//Обрезка(функция tree_prune) выполняет рекурсивный восходящий обход :
//сначала обрабатываются потомки, затем для узла вычисляются R(t) (поле sse), R(T_t) (сумма sse листьев поддерева) и число листьев;
//если α_eff≤α, потомки освобождаются, а узел превращается в лист.Значение прогноза при этом сохраняется : оно равно среднему отклика всех объектов узла, 
//поэтому прогнозы после обрезки остаются корректными.
static double subtree_sse(const Node *nd)
{
    if (!nd) return 0.0;
    if (nd->feature < 0) return nd->sse;
    return subtree_sse(nd->left) + subtree_sse(nd->right);
}

static size_t subtree_leaves(const Node *nd)
{
    if (!nd) return 0;
    if (nd->feature < 0) return 1;
    return subtree_leaves(nd->left) + subtree_leaves(nd->right);
}

static void prune_rec(Node *nd, double alpha)
{
    double r_leaf, r_sub, alpha_eff;
    size_t leaves;

    if (!nd || nd->feature < 0) return;

    prune_rec(nd->left, alpha);
    prune_rec(nd->right, alpha);
    if (nd->feature < 0) return;

    r_leaf = nd->sse;            /* R(t)   - узел стал листом      */
    r_sub  = subtree_sse(nd);    /* R(T_t) - ошибка поддерева      */
    leaves = subtree_leaves(nd); /* число листьев в поддереве      */
    if (leaves <= 1) return;

    alpha_eff = (r_leaf - r_sub) / (double)(leaves - 1);
    if (alpha_eff <= alpha) {     /* ветвь слабее штрафа - стягиваем */
        tree_free(nd->left);
        tree_free(nd->right);
        nd->left = NULL;
        nd->right = NULL;
        nd->feature = -1;
        nd->threshold = 0.0;
    }
}

void tree_prune(Node *root, double alpha)
{
    if (alpha > 0.0) prune_rec(root, alpha);
}

/* ---------- характеристики дерева и печать ---------- */

size_t tree_n_leaves(const Node *nd)
{
    if (!nd) return 0;
    if (nd->feature < 0) return 1;
    return tree_n_leaves(nd->left) + tree_n_leaves(nd->right);
}

size_t tree_depth(const Node *nd)
{
    size_t l, r;
    if (!nd || nd->feature < 0) return 0;
    l = tree_depth(nd->left);
    r = tree_depth(nd->right);
    return 1 + (l > r ? l : r);
}

size_t tree_nodes(const Node *nd)
{
    if (!nd) return 0;
    return 1 + tree_nodes(nd->left) + tree_nodes(nd->right);
}

static void print_rec(const Node *nd, int depth, int max_level)
{
    int i;
    if (!nd) return;
    if (max_level > 0 && depth >= max_level) return;

    for (i = 0; i < depth; ++i) printf("    ");
    if (nd->feature < 0) {
        printf("y = %8.2f  (n = %zu)\n", nd->prediction, nd->n_samples);
    } else {
        printf("x[%d] <= %8.2f  (n = %zu, sse = %.1f)\n",
               nd->feature, nd->threshold, nd->n_samples, nd->sse);
    }
    print_rec(nd->left,  depth + 1, max_level);
    print_rec(nd->right, depth + 1, max_level);
}

void tree_print(const Node *root, int max_level)
{
    if (!root) { printf("(пустое дерево)\n"); return; }
    print_rec(root, 0, max_level);
}

void tree_free(Node *root)
{
    if (!root) return;
    tree_free(root->left);
    tree_free(root->right);
    free(root);
}
