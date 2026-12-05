"""Collect Warp buffer-capacity checks into one synchronized device read."""


def make_capacity_kernel(wp):
    # Keep Warp optional for CPU-only Python environments. The counter arrays
    # are int32 vectors in the pinned MuJoCo Warp version. Run after EACH step;
    # never allow another step after a capacity limit has been reached.
    @wp.kernel
    def capacity_kernel(collision: wp.array(dtype=wp.int32),
                        contacts: wp.array(dtype=wp.int32),
                        constraints: wp.array(dtype=wp.int32),
                        result: wp.array(dtype=wp.int32),
                        contact_limit: int, constraint_limit: int):
        result[0] = int(collision[0] >= contact_limit or contacts[0] >= contact_limit
                        or constraints[0] >= constraint_limit)
    return capacity_kernel


class CapacityProbe:
    def __init__(self, wp, device, contact_limit, constraint_limit):
        self.wp = wp
        self.device = device
        self.contact_limit = contact_limit
        self.constraint_limit = constraint_limit
        self.kernel = make_capacity_kernel(wp)
        self.result = wp.zeros(1, dtype=wp.int32, device=device)

    def reached(self, data):
        self.wp.launch(self.kernel, dim=1,
                       inputs=[data.ncollision, data.nacon, data.nefc, self.result,
                               self.contact_limit, self.constraint_limit], device=self.device)
        return bool(self.result.numpy()[0])
