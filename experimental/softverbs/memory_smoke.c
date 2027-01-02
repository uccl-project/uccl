#define _DEFAULT_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <infiniband/verbs.h>

enum {
    PD_LIMIT = 3,
    MR_LIMIT = 16,
    REGION_LIMIT = 1U << 30,
    BUFFER_SIZE = 64,
    REUSE_CYCLES = 96,
    CONTEXT_CYCLES = 16,
    WRITE_ACCESS = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE,
};

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "memory check failed at line %d (%s)\n",           \
                    __LINE__, #condition);                                     \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CHECK_REG_ERROR(call, error)                                           \
    do {                                                                       \
        errno = 0;                                                             \
        CHECK((call) == NULL && errno == (error));                              \
    } while (0)

static volatile unsigned int runtime_access = WRITE_ACCESS;

/* Keep individual calls visible for inspection of the header-selected ABI. */
__attribute__((noinline))
static struct ibv_mr *register_constant(struct ibv_pd *pd, void *addr, size_t size)
{
    return ibv_reg_mr(pd, addr, size, WRITE_ACCESS);
}

__attribute__((noinline))
static struct ibv_mr *register_runtime(struct ibv_pd *pd, void *addr, size_t size)
{
    return ibv_reg_mr(pd, addr, size, runtime_access);
}

__attribute__((noinline))
static struct ibv_mr *register_relaxed(struct ibv_pd *pd, void *addr, size_t size)
{
    return ibv_reg_mr(pd, addr, size, WRITE_ACCESS | IBV_ACCESS_RELAXED_ORDERING);
}

struct key_history {
    uint32_t keys[2 * (REUSE_CYCLES + CONTEXT_CYCLES + MR_LIMIT + 8)];
    size_t count;
};

static void record_mr(struct key_history *history, const struct ibv_mr *mr,
                      struct ibv_pd *pd, const void *addr, size_t size)
{
    CHECK(mr != NULL && mr->context == pd->context && mr->pd == pd);
    CHECK(mr->addr == addr && mr->length == size && mr->handle != 0);
    CHECK(mr->lkey != 0 && mr->rkey != 0 && mr->lkey != mr->rkey);
    for (size_t i = 0; i < history->count; ++i)
        CHECK(history->keys[i] != mr->lkey && history->keys[i] != mr->rkey);
    CHECK(history->count + 2 <= sizeof(history->keys) / sizeof(history->keys[0]));
    history->keys[history->count++] = mr->lkey;
    history->keys[history->count++] = mr->rkey;
}

static struct ibv_context *open_softverbs(void)
{
    int count = 0;
    struct ibv_device **devices = ibv_get_device_list(&count);
    CHECK(devices != NULL);
    struct ibv_context *context = NULL;
    for (int i = 0; i < count; ++i) {
        if (strcmp(devices[i]->name, "softverbs0") == 0) {
            context = ibv_open_device(devices[i]);
            break;
        }
    }
    ibv_free_device_list(devices);
    CHECK(context != NULL);
    return context;
}

static void check_busy_context(struct ibv_context *context)
{
    errno = 0;
    CHECK(ibv_close_device(context) == -1 && errno == EBUSY);
    struct ibv_device_attr attr;
    CHECK(ibv_query_device(context, &attr) == 0);
    CHECK(attr.max_pd == PD_LIMIT && attr.max_mr == MR_LIMIT && attr.max_mr_size == REGION_LIMIT);
}

static void check_overlapping_registrations(struct key_history *history, struct ibv_pd **pds,
                                             unsigned char *buffer)
{
    void *addr = buffer + 1;
    size_t size = BUFFER_SIZE - 1;
    struct ibv_mr *first = register_constant(pds[0], addr, size);
    struct ibv_mr *second = register_runtime(pds[1], addr, size);
    struct ibv_mr *third = register_relaxed(pds[2], addr, size);
    record_mr(history, first, pds[0], addr, size);
    record_mr(history, second, pds[1], addr, size);
    record_mr(history, third, pds[2], addr, size);
    uint32_t second_lkey = second->lkey;
    uint32_t second_rkey = second->rkey;
    uint32_t third_lkey = third->lkey;
    uint32_t third_rkey = third->rkey;

    CHECK(ibv_dealloc_pd(pds[0]) == EBUSY);
    check_busy_context(pds[0]->context);
    struct ibv_mr impostor = *second;
    impostor.pd = pds[0];
    CHECK(ibv_dereg_mr(&impostor) == EINVAL);
    struct ibv_mr exact_copy = *second;
    CHECK(ibv_dereg_mr(&exact_copy) == EINVAL);
    CHECK(ibv_dealloc_pd(pds[1]) == EBUSY);
    CHECK(ibv_dereg_mr(first) == 0);

    struct ibv_mr *replacement = ibv_reg_mr_iova2(pds[0], addr, size, (uintptr_t)addr, WRITE_ACCESS);
    record_mr(history, replacement, pds[0], addr, size);
    CHECK(second->pd == pds[1] && second->addr == addr && second->length == size);
    CHECK(second->lkey == second_lkey && second->rkey == second_rkey);
    CHECK(third->lkey == third_lkey && third->rkey == third_rkey);
    CHECK(ibv_dereg_mr(replacement) == 0);
    CHECK(ibv_dereg_mr(second) == 0);
    CHECK(ibv_dereg_mr(third) == 0);
}

static void check_invalid_registrations(struct ibv_pd *pd, void *buffer)
{
    uintptr_t base = (uintptr_t)buffer;
    void *wrapping_addr = (void *)(UINTPTR_MAX - 7);
    CHECK_REG_ERROR(ibv_reg_mr(pd, NULL, BUFFER_SIZE, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, 0, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, (size_t)REGION_LIMIT + 1, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, SIZE_MAX, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr(pd, wrapping_addr, 8, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, wrapping_addr, 8, (uintptr_t)wrapping_addr, 0), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, buffer, BUFFER_SIZE, base + 1, 0), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, buffer, BUFFER_SIZE, 0, 0), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_ZERO_BASED), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_REMOTE_READ), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_LOCAL_WRITE |
                              IBV_ACCESS_REMOTE_ATOMIC), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_ON_DEMAND), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, buffer, BUFFER_SIZE, base, 1U << 31), EOPNOTSUPP);
    CHECK_REG_ERROR(ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_REMOTE_WRITE), EINVAL);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, buffer, BUFFER_SIZE, base, IBV_ACCESS_REMOTE_WRITE |
                                    IBV_ACCESS_RELAXED_ORDERING), EINVAL);
}

static void check_capacity(struct key_history *history, struct ibv_pd **pds, void *buffer)
{
    struct ibv_mr *regions[MR_LIMIT];
    for (size_t i = 0; i < MR_LIMIT - 1; ++i) {
        struct ibv_pd *pd = pds[i % PD_LIMIT];
        regions[i] = ibv_reg_mr(pd, buffer, BUFFER_SIZE, 0);
        record_mr(history, regions[i], pd, buffer, BUFFER_SIZE);
    }

    /* Leave exactly one slot free while every validation error is attempted. */
    struct ibv_pd *pd = pds[2];
    check_invalid_registrations(pd, buffer);
    regions[MR_LIMIT - 1] = ibv_reg_mr(pd, buffer, BUFFER_SIZE, IBV_ACCESS_LOCAL_WRITE);
    record_mr(history, regions[MR_LIMIT - 1], pd, buffer, BUFFER_SIZE);
    CHECK_REG_ERROR(ibv_reg_mr(pds[0], buffer, BUFFER_SIZE, 0), ENOMEM);
    CHECK_REG_ERROR(ibv_reg_mr_iova2(pd, buffer, BUFFER_SIZE, (uintptr_t)buffer, 0), ENOMEM);
    CHECK(ibv_dealloc_pd(pd) == EBUSY);
    CHECK(ibv_dereg_mr(regions[0]) == 0);
    regions[0] = ibv_reg_mr(pd, buffer, BUFFER_SIZE, 0);
    record_mr(history, regions[0], pd, buffer, BUFFER_SIZE);

    for (size_t i = 0; i < MR_LIMIT; ++i)
        CHECK(ibv_dereg_mr(regions[i]) == 0);
}

static void check_max_region_size(struct key_history *history, struct ibv_pd *pd)
{
    unsigned char *addr = mmap(NULL, REGION_LIMIT, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(addr != MAP_FAILED);
    addr[0] = 0x14;
    addr[REGION_LIMIT - 1] = 0xc2;
    struct ibv_mr *mr = ibv_reg_mr(pd, addr, REGION_LIMIT, IBV_ACCESS_LOCAL_WRITE);
    record_mr(history, mr, pd, addr, REGION_LIMIT);
    CHECK(ibv_dereg_mr(mr) == 0);
    CHECK(addr[0] == 0x14 && addr[REGION_LIMIT - 1] == 0xc2);
    CHECK(munmap(addr, REGION_LIMIT) == 0);
}

int main(void)
{
    struct key_history history = {0};
    unsigned char *buffer = malloc(BUFFER_SIZE);
    CHECK(buffer != NULL);
    memset(buffer, 0x5a, BUFFER_SIZE);

    struct ibv_context *first = open_softverbs();
    struct ibv_context *second = open_softverbs();
    struct ibv_pd *pds[PD_LIMIT];
    for (size_t i = 0; i < PD_LIMIT; ++i) {
        pds[i] = ibv_alloc_pd(first);
        CHECK(pds[i] != NULL && pds[i]->context == first && pds[i]->handle != 0);
        for (size_t j = 0; j < i; ++j)
            CHECK(pds[i] != pds[j] && pds[i]->handle != pds[j]->handle);
    }
    check_busy_context(first);
    errno = 0;
    CHECK(ibv_alloc_pd(first) == NULL && errno == ENOMEM);
    errno = 0;
    CHECK(ibv_alloc_pd(second) == NULL && errno == ENOMEM);

    check_overlapping_registrations(&history, pds, buffer);
    CHECK(ibv_dealloc_pd(pds[2]) == 0);
    pds[2] = ibv_alloc_pd(second);
    CHECK(pds[2] != NULL && pds[2]->context == second);
    check_busy_context(second);
    check_capacity(&history, pds, buffer);
    check_max_region_size(&history, pds[2]);

    for (size_t i = 0; i < REUSE_CYCLES; ++i) {
        struct ibv_pd *pd = pds[i % PD_LIMIT];
        struct ibv_mr *mr = ibv_reg_mr(pd, buffer, BUFFER_SIZE, 0);
        record_mr(&history, mr, pd, buffer, BUFFER_SIZE);
        CHECK(ibv_dereg_mr(mr) == 0);
    }
    for (size_t i = 0; i < PD_LIMIT; ++i)
        CHECK(ibv_dealloc_pd(pds[i]) == 0);
    CHECK(ibv_close_device(second) == 0);
    CHECK(ibv_close_device(first) == 0);

    for (size_t i = 0; i < CONTEXT_CYCLES; ++i) {
        struct ibv_context *context = open_softverbs();
        struct ibv_pd *pd = ibv_alloc_pd(context);
        CHECK(pd != NULL);
        struct ibv_mr *mr = ibv_reg_mr(pd, buffer, BUFFER_SIZE, 0);
        record_mr(&history, mr, pd, buffer, BUFFER_SIZE);
        CHECK(ibv_dereg_mr(mr) == 0);
        CHECK(ibv_dealloc_pd(pd) == 0);
        CHECK(ibv_close_device(context) == 0);
    }
    for (size_t i = 0; i < BUFFER_SIZE; ++i)
        CHECK(buffer[i] == 0x5a);
    free(buffer);
    puts("softverbs0 protection domain and memory registration checks passed");
    return EXIT_SUCCESS;
}
