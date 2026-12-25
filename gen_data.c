/*
 * gen_data.c - генератор демонстрационного набора данных.
 *
 * Формирует таблицу "квартиры": площадь, число комнат, расстояние до
 * метро, этаж, возраст дома и цена.
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned rng_state = 20260214u;

static unsigned rng_next(void)
{
    unsigned x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}


static double rnd(void)
{
    return (double)(rng_next() >> 8) / 16777216.0;
}


static double gauss(void)
{
    double u1 = rnd(), u2 = rnd();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int main(int argc, char *argv[])
{
    long n = 600;
    const char *path = "housing.csv";
    FILE *f;
    long i;

    if (argc > 1) n = atol(argv[1]);
    if (argc > 2) path = argv[2];

    f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "Не удалось открыть %s\n", path);
        return 1;
    }

    fprintf(f, "area;rooms;distance;floor;age;price\n");

    for (i = 0; i < n; ++i) {
        double area = 28.0 + 84.0 * rnd();
        double dist = 0.2 + 3.8 * rnd() * rnd();
        double age = 45.0 * rnd();
        int floor = 1 + (int)(rng_next() % 17u);
        double rooms_d = 1.0 + area / 34.0 + 0.35 * gauss();
        int rooms = (int)(rooms_d + 0.5);
        double price;

        if (rooms < 1) rooms = 1;
        if (rooms > 4) rooms = 4;

        price = area * (1.90 - 0.35 * log(1.0 + dist) - 0.012 * age)
              + 6.0 * rooms + 0.4 * floor + 8.0 * gauss();

        fprintf(f, "%.1f;%d;%.2f;%d;%.1f;%.2f\n",
                area, rooms, dist, floor, age, price);
    }

    fclose(f);
    printf("Сформировано %ld строк: %s\n", n, path);
    return 0;
}
