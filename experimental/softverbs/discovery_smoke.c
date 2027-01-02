#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infiniband/verbs.h>

enum {
    NATIVE_DEVICE_ABSENT = 77,
    NATIVE_KERNEL_UNAVAILABLE = 78,
    LEGACY_PORT_SIZE = 48,
    REOPEN_CYCLES = 32,
};

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "discovery check failed at line %d (%s)\n",        \
                    __LINE__, #condition);                                     \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

static int all_bytes_are(const void *buffer, size_t size, unsigned char value)
{
    const unsigned char *bytes = buffer;
    for (size_t i = 0; i < size; ++i) {
        if (bytes[i] != value)
            return 0;
    }
    return 1;
}

static void check_port_layout(struct ibv_context *context)
{
    struct {
        unsigned char before[8];
        struct ibv_port_attr attr;
        unsigned char after[8];
    } modern;
    struct {
        _Alignas(struct ibv_port_attr) unsigned char attr[LEGACY_PORT_SIZE];
        unsigned char after[8];
    } legacy;

    memset(&modern, 0xa5, sizeof(modern));
    CHECK(ibv_query_port(context, 1, &modern.attr) == 0);
    CHECK(modern.attr.state == IBV_PORT_ACTIVE);
    CHECK(modern.attr.link_layer == IBV_LINK_LAYER_INFINIBAND);
    CHECK(modern.attr.active_mtu == IBV_MTU_4096);
    CHECK(modern.attr.max_mtu == IBV_MTU_4096);
    CHECK(modern.attr.lid == 1);
    CHECK(modern.attr.gid_tbl_len == 1);
    CHECK(modern.attr.pkey_tbl_len == 1);
    CHECK(modern.attr.max_msg_sz == (1U << 30));
    CHECK(modern.attr.flags == 0);
    CHECK(all_bytes_are(modern.before, sizeof(modern.before), 0xa5));
    CHECK(all_bytes_are(modern.after, sizeof(modern.after), 0xa5));
    CHECK(all_bytes_are((const unsigned char *)&modern.attr + LEGACY_PORT_SIZE,
                        sizeof(modern.attr) - LEGACY_PORT_SIZE, 0));

    memset(&legacy, 0xa5, sizeof(legacy));
    /* Parentheses select the exported legacy function without macro expansion. */
    CHECK((ibv_query_port)(context, 1, (struct _compat_ibv_port_attr *)legacy.attr) == 0);
    CHECK(memcmp(legacy.attr, &modern.attr, sizeof(legacy.attr)) == 0);
    CHECK(all_bytes_are(legacy.after, sizeof(legacy.after), 0xa5));

    CHECK((ibv_query_port)(context, 1, NULL) == EINVAL);
    memset(&legacy, 0xa5, sizeof(legacy));
    CHECK((ibv_query_port)(context, 2, (struct _compat_ibv_port_attr *)legacy.attr) == EINVAL);
    CHECK(all_bytes_are(&legacy, sizeof(legacy), 0xa5));
    CHECK(ibv_query_port(context, 0, &modern.attr) == EINVAL);
    CHECK(ibv_query_port(context, 2, &modern.attr) == EINVAL);
}

static void check_queries(struct ibv_context *context)
{
    static const unsigned char expected_gid[16] = {0xfe, 0x80, [15] = 1};
    struct ibv_device_attr attr;
    union ibv_gid gid;

    CHECK(context->device != NULL);
    CHECK(strcmp(context->device->name, "softverbs0") == 0);
    CHECK(context->cmd_fd == -1 && context->async_fd == -1);
    CHECK(context->num_comp_vectors == 1);
    CHECK(context->abi_compat == NULL);
    CHECK(ibv_query_device(context, &attr) == 0);
    CHECK(attr.phys_port_cnt == 1 && attr.max_pkeys == 1);
    CHECK(attr.max_qp == 2 && attr.max_qp_wr == 64 && attr.max_sge == 1);
    CHECK(attr.max_cq == 4 && attr.max_cqe == 128 && attr.max_pd == 3);
    CHECK(attr.max_mr == 16 && attr.max_mr_size == (1ULL << 30));
    CHECK(attr.atomic_cap == IBV_ATOMIC_NONE && attr.device_cap_flags == 0);
    CHECK(attr.max_qp_rd_atom == 0 && attr.max_qp_init_rd_atom == 0);
    CHECK(ibv_query_device(context, NULL) == EINVAL);

    check_port_layout(context);

    memset(&gid, 0xa5, sizeof(gid));
    errno = 0;
    CHECK(ibv_query_gid(context, 2, 0, &gid) == -1 && errno == EINVAL);
    errno = 0;
    CHECK(ibv_query_gid(context, 1, -1, &gid) == -1 && errno == EINVAL);
    errno = 0;
    CHECK(ibv_query_gid(context, 1, 1, &gid) == -1 && errno == EINVAL);
    errno = 0;
    CHECK(ibv_query_gid(context, 1, INT_MIN, &gid) == -1 && errno == EINVAL);
    errno = 0;
    CHECK(ibv_query_gid(context, 1, INT_MAX, &gid) == -1 && errno == EINVAL);
    errno = 0;
    CHECK(ibv_query_gid(context, 1, 0, NULL) == -1 && errno == EINVAL);
    CHECK(all_bytes_are(&gid, sizeof(gid), 0xa5));
    CHECK(ibv_query_gid(context, 1, 0, &gid) == 0);
    CHECK(memcmp(gid.raw, expected_gid, sizeof(expected_gid)) == 0);
    CHECK(memcmp(&attr.node_guid, gid.raw + 8, sizeof(attr.node_guid)) == 0);
    CHECK(attr.sys_image_guid == attr.node_guid);
}

static void check_lifetimes(struct ibv_device **counted, int count)
{
    CHECK(count == 1 && counted[0] != NULL && counted[1] == NULL);
    CHECK(strcmp(counted[0]->name, "softverbs0") == 0);
    CHECK(counted[0]->node_type == IBV_NODE_CA);
    CHECK(counted[0]->transport_type == IBV_TRANSPORT_IB);

    struct ibv_device **uncounted = ibv_get_device_list(NULL);
    CHECK(uncounted != NULL && uncounted != counted);
    CHECK(uncounted[0] == counted[0] && uncounted[1] == NULL);

    struct ibv_context *first = ibv_open_device(counted[0]);
    CHECK(first != NULL);
    ibv_free_device_list(counted);
    struct ibv_context *second = ibv_open_device(uncounted[0]);
    CHECK(second != NULL && second != first);
    ibv_free_device_list(uncounted);

    check_queries(first);
    CHECK(ibv_close_device(first) == 0);
    check_queries(second);
    CHECK(ibv_close_device(second) == 0);
}

int main(void)
{
    int count = -1;
    errno = 0;
    struct ibv_device **list = ibv_get_device_list(&count);
    if (list == NULL) {
        if (errno == ENOSYS) {
            puts("RDMA kernel support unavailable (ENOSYS)");
            return NATIVE_KERNEL_UNAVAILABLE;
        }
        perror("ibv_get_device_list");
        return EXIT_FAILURE;
    }

    CHECK(count >= 0 && list[count] == NULL);
    int found = 0;
    for (int i = 0; i < count; ++i) {
        CHECK(list[i] != NULL);
        if (strcmp(list[i]->name, "softverbs0") == 0)
            found = 1;
    }
    if (!found) {
        ibv_free_device_list(list);
        printf("softverbs0 absent (%d RDMA devices)\n", count);
        return NATIVE_DEVICE_ABSENT;
    }

    check_lifetimes(list, count);
    for (int i = 1; i < REOPEN_CYCLES; ++i) {
        list = ibv_get_device_list(&count);
        CHECK(list != NULL);
        check_lifetimes(list, count);
    }

    puts("softverbs0 port 1 active (discovery checks passed)");
    return EXIT_SUCCESS;
}
