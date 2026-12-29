// Minimal CPython-independent owner for a local eight-rank symmetric arena.
#include <cstdio>
#include <cstring>
#include <acl/acl.h>
#include "host/data_plane/shmem_host_cc.h"
#include "host/shmem_host_def.h"
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"

extern "C" int glm54_open(int rank, int port, size_t bytes, void **output) {
    if (!output || rank < 0 || rank >= 8 || port < 1024 || port > 65535 ||
        !bytes || bytes > (512UL<<20)) return -1;
    shmem_init_attr_t attr{};
    attr.my_pe=rank;
    attr.n_pes=8;
    std::snprintf(attr.ip_port, sizeof(attr.ip_port), "tcp://127.0.0.1:%d", port);
    attr.local_mem_size=1UL<<30;
    int version=(1<<16)+sizeof(aclshmemx_init_attr_t);
    attr.option_attr={version, ACLSHMEM_DATA_OP_MTE, 120000, 120000, 120000};
    int rc=aclshmemx_set_conf_store_tls(false,"",0);
    if (rc) return rc;
    rc=aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT,&attr);
    if (rc!=ACLSHMEM_SUCCESS) return rc;
    *output=aclshmem_malloc(bytes);
    if (!*output) return -2;
    rc=aclrtMemset(*output,bytes,0,bytes);
    if (rc!=ACL_ERROR_NONE) return rc;
    aclshmem_barrier_all();
    return 0;
}

extern "C" int glm54_close(void *p) {
    if (!p) return -1;
    int rc=aclrtSynchronizeDevice();
    if (rc!=ACL_ERROR_NONE) return rc;
    aclshmem_barrier_all();
    aclshmem_free(p);
    return aclshmem_finalize();
}
