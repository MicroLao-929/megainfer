// CPU-only check of the sizes used by build/launch of the static queue.
#include "launch_plan/launch_plan.h"
#include <cstdio>

int main() {
    std::printf("{\"header\":%zu,\"op_ctx\":%zu,\"io\":%zu,\"limit\":%lu,"
                "\"io_slots\":%zu,\"max_out\":%d,\"max_self\":%d}\n",
                offsetof(AicCtx,opCtx)+8, sizeof(OpCtx), sizeof(mk::OpHandle::io),
                MEGA_MAX_AIC_CTX_SIZE, mk::OpHandle::kIoCapacity,
                COUNTER_DEP_MAX_NUM, MY_COUNTER_MAX_NUM);
}
