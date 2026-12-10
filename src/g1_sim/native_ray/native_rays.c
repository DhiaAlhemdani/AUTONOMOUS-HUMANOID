#include <mujoco/mujoco.h>
#include <stdint.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "Expected double-precision MuJoCo");
_Static_assert(sizeof(int) == sizeof(int32_t), "Expected 32-bit int");

void cast_rays(
    const mjModel* model,
    const mjData* data,
    const double* origin,
    const double* directions,
    const unsigned char* groups,
    int count,
    int* geom_ids,
    double* distances
) {
    for (int i = 0; i < count; ++i) {
        distances[i] = mj_ray(
            model, data, origin, directions + 3 * i,
            groups, 1, -1, geom_ids + i
        );
    }
}
