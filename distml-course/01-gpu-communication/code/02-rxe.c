// Chapter 2: one RDMA write followed by an atomic fetch-add on the same RC QP.
// Build with cc -O2 -Wall -Wextra 02-rxe.c -libverbs -o 02-rxe
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(expr)                                             \
  do {                                                          \
    if (!(expr)) {                                              \
      fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
      exit(EXIT_FAILURE);                                       \
    }                                                           \
  } while (0)

struct Buffer {
  uint64_t payload;
  uint64_t counter;
};

struct Peer {
  union ibv_gid gid;
  uint32_t qpn;
  uint32_t rkey;
  uint64_t address;
};

// The sender and receiver have different QP numbers but the same local address.
static int find_gid(struct ibv_context* ctx, union ibv_gid* gid) {
  struct ibv_port_attr port;
  CHECK(ibv_query_port(ctx, 1, &port) == 0);
  for (int i = 0; i < port.gid_tbl_len; ++i) {
    struct ibv_gid_entry entry;
    if (ibv_query_gid_ex(ctx, 1, i, &entry, 0)) continue;
    struct in6_addr addr;
    memcpy(&addr, entry.gid.raw, sizeof(addr));
    if (entry.gid_type == IBV_GID_TYPE_ROCE_V2 && IN6_IS_ADDR_V4MAPPED(&addr)) {
      *gid = entry.gid;
      return i;
    }
  }
  fprintf(stderr,
          "No IPv4 RoCE v2 GID on rxe0. Check the interface IPv4 address.\n");
  exit(EXIT_FAILURE);
}

static void connect_qp(struct ibv_qp* qp, int gid_index, struct Peer dst) {
  struct ibv_qp_attr attr = {
      .qp_state = IBV_QPS_INIT,
      .port_num = 1,
      .qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC};
  CHECK(ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX |
                          IBV_QP_ACCESS_FLAGS) == 0);

  // Ready to receive. Both ends start at packet sequence number zero.
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = IBV_MTU_1024;
  attr.dest_qp_num = dst.qpn;
  attr.max_dest_rd_atomic = 1;
  attr.min_rnr_timer = 12;
  attr.ah_attr.port_num = 1;
  attr.ah_attr.is_global = 1;
  attr.ah_attr.grh.dgid = dst.gid;
  attr.ah_attr.grh.sgid_index = gid_index;
  attr.ah_attr.grh.hop_limit = 1;
  CHECK(ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) ==
        0);

  // Ready to send, with one outstanding atomic allowed.
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 7;
  attr.rnr_retry = 7;
  attr.max_rd_atomic = 1;
  CHECK(ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC) == 0);
}

static void write_then_add(struct ibv_qp* qp, struct ibv_mr* mr,
                           struct Peer dst) {
  struct Buffer* buf = mr->addr;
  buf->payload = 123;
  buf->counter =
      UINT64_MAX;  // The atomic must overwrite this with the old value.
  struct ibv_sge payload = {(uintptr_t)&buf->payload, sizeof(buf->payload),
                            mr->lkey};
  struct ibv_sge old_counter = {(uintptr_t)&buf->counter, sizeof(buf->counter),
                                mr->lkey};

  struct ibv_send_wr write = {0}, add = {0};
  write.opcode = IBV_WR_RDMA_WRITE;
  write.sg_list = &payload;
  write.num_sge = 1;
  write.wr.rdma.remote_addr = dst.address;
  write.wr.rdma.rkey = dst.rkey;
  write.next = &add;

  add.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  add.sg_list = &old_counter;
  add.num_sge = 1;
  add.wr.atomic.remote_addr = dst.address + offsetof(struct Buffer, counter);
  add.wr.atomic.rkey = dst.rkey;
  add.wr.atomic.compare_add = 1;
  add.send_flags = IBV_SEND_SIGNALED;
  add.wr_id = 42;

  struct ibv_send_wr* bad = NULL;
  CHECK(ibv_post_send(qp, &write, &bad) == 0);
  struct ibv_wc wc;
  int n;
  do {
    n = ibv_poll_cq(qp->send_cq, 1, &wc);
  } while (n == 0);
  CHECK(n == 1);
  if (wc.status != IBV_WC_SUCCESS) {
    fprintf(stderr, "Completion failed: %s\n", ibv_wc_status_str(wc.status));
    exit(EXIT_FAILURE);
  }
  printf("sender: wr_id=%" PRIu64 " old_counter=%" PRIu64 "\n", wc.wr_id,
         buf->counter);
  CHECK(wc.opcode == IBV_WC_FETCH_ADD && wc.wr_id == 42 && buf->counter == 0);
}

static void endpoint(int fd, int sender) {
  alarm(15);  // Bound the wait if the peer or the completion never arrives.
  struct ibv_device** list = ibv_get_device_list(NULL);
  if (!list) {
    fprintf(stderr,
            "Cannot enumerate RDMA devices. Check rdma link show and "
            "ibv_devices.\n");
    exit(EXIT_FAILURE);
  }
  int i = 0;
  while (list[i] && strcmp(ibv_get_device_name(list[i]), "rxe0")) ++i;
  if (!list[i]) {
    fprintf(stderr,
            "Cannot find rxe0. Check rdma link show and ibv_devices.\n");
    exit(EXIT_FAILURE);
  }
  struct ibv_context* ctx = ibv_open_device(list[i]);
  CHECK(ctx);
  ibv_free_device_list(list);
  struct ibv_device_attr dev;
  CHECK(ibv_query_device(ctx, &dev) == 0 && dev.atomic_cap != IBV_ATOMIC_NONE);
  struct ibv_pd* pd = ibv_alloc_pd(ctx);
  CHECK(pd);
  struct Buffer buf = {0};
  struct ibv_mr* mr =
      ibv_reg_mr(pd, &buf, sizeof(buf),
                 IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                     IBV_ACCESS_REMOTE_ATOMIC);
  CHECK(mr);
  struct ibv_cq* cq = ibv_create_cq(ctx, 8, NULL, NULL, 0);
  CHECK(cq);
  struct ibv_qp_init_attr init = {.qp_type = IBV_QPT_RC,
                                  .send_cq = cq,
                                  .recv_cq = cq,
                                  .sq_sig_all = 0,
                                  .cap = {.max_send_wr = 2,
                                          .max_recv_wr = 1,
                                          .max_send_sge = 1,
                                          .max_recv_sge = 1}};
  struct ibv_qp* qp = ibv_create_qp(pd, &init);
  CHECK(qp);

  // Only connection metadata and the ready/done signals travel over the socket.
  struct Peer me = {.qpn = qp->qp_num,
                    .rkey = mr->rkey,
                    .address = (uintptr_t)&buf},
              dst;
  int gid_index = find_gid(ctx, &me.gid);
  CHECK(send(fd, &me, sizeof me, 0) == sizeof me);
  CHECK(recv(fd, &dst, sizeof dst, 0) == sizeof dst);
  connect_qp(qp, gid_index, dst);

  char signal;
  if (sender) {
    CHECK(recv(fd, &signal, 1, 0) == 1 && signal == 'R');
    write_then_add(qp, mr, dst);
    CHECK(send(fd, "D", 1, 0) == 1);
  } else {
    CHECK(send(fd, "R", 1, 0) == 1);
    CHECK(recv(fd, &signal, 1, 0) == 1 && signal == 'D');
    printf("receiver: payload=%" PRIu64 " counter=%" PRIu64 "\n", buf.payload,
           buf.counter);
    CHECK(buf.payload == 123 && buf.counter == 1);
  }
  CHECK(ibv_destroy_qp(qp) == 0);
  CHECK(ibv_destroy_cq(cq) == 0);
  CHECK(ibv_dereg_mr(mr) == 0);
  CHECK(ibv_dealloc_pd(pd) == 0);
  CHECK(ibv_close_device(ctx) == 0);
  close(fd);
}

int main(void) {
  setbuf(stdout, NULL);
  int sockets[2], status;
  CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets) == 0);
  // Fork before opening rxe0 so each process registers its own memory.
  pid_t pid = fork();
  CHECK(pid >= 0);
  if (!pid) {
    close(sockets[0]);
    endpoint(sockets[1], 0);
    return 0;
  }
  close(sockets[1]);
  endpoint(sockets[0], 1);
  CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
        WEXITSTATUS(status) == 0);
  puts("PASS");
}
