#pragma once

#include "common.h"
#include <string>
#include <vector>
#include <stddef.h>
#include <stdint.h>

#define MSG_SIZE 256
#define FIFO_SIZE 64
#define IPC_INFO_SIZE 128
// Handle for the UCCL engine instance
typedef struct uccl_engine uccl_engine_t;

// Handle for a connection
typedef struct uccl_conn uccl_conn_t;

// Handle for a memory region
typedef uint64_t uccl_mr_t;

// Fixed-size notification. Existing NIXL plugin code strncpy/memcpy/memset
// these fields and uses sizeof(notify_msg_t::msg) as a capacity. Payloads
// larger than MSG_SIZE must use notify_msg_v_t / the _v entry points.
typedef struct notify_msg {
  char name[MSG_SIZE];
  char msg[MSG_SIZE];
} notify_msg_t;

// Variable-length notification. The on-wire format is always variable-length;
// this is the public type that does not truncate at MSG_SIZE.
typedef struct notify_msg_v {
  std::string name;
  std::string msg;
} notify_msg_v_t;

typedef struct md {
  notify_msg_t notify_data;
} md_t;

/**
 * Create and initialize an engine instance.
 * @param num_cpus      Reserved for API compatibility. Currently unused.
 * @param in_python     Whether the engine is being created in Python.
 * @return              Pointer to the engine instance, or NULL on failure.
 */
uccl_engine_t* uccl_engine_create(int num_cpus, bool in_python);

/**
 * Destroy the engine instance and discard its unread notifications.
 * @param engine        The engine instance to destroy.
 */
void uccl_engine_destroy(uccl_engine_t* engine);

/**
 * Connect to a remote peer.
 * @param engine        The engine instance.
 * @param ip_addr       The IP address of the remote server.
 * @param remote_gpu    The GPU identity of the remote server (PCI BDF string
 *                      such as "0000:4a:00.0", or a CUDA device index string
 *                      such as "0").
 * @param remote_port   The port of the remote server.
 * @return              Connection handle, or NULL on failure.
 */
uccl_conn_t* uccl_engine_connect(uccl_engine_t* engine, char const* ip_addr,
                                 char const* remote_gpu, int remote_port,
                                 bool same_process = false);
/**
 * Start the listener thread for the connection.
 * @param conn          Connection handle.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_start_listener(uccl_conn_t* conn);
/**
 * Accept an incoming connection (blocking).
 * @param engine        The engine instance.
 * @param ip_addr_buf   Buffer to store the IP address of the remote server.
 * @param ip_addr_buf_len Length of the buffer.
 * @param remote_gpu_idx Pointer to store the GPU index of the remote server.
 * @return              Connection handle, or NULL on failure.
 */
uccl_conn_t* uccl_engine_accept(uccl_engine_t* engine, char* ip_addr_buf,
                                size_t ip_addr_buf_len, int* remote_gpu_idx);

/**
 * Register a memory region for RDMA.
 * @param engine        The engine instance.
 * @param data          Pointer to the data to register.
 * @param size          Size of the data.
 * @param mr_id         Pointer to store the memory region handle.
 * @return              Memory region handle, or NULL on failure.
 */
int uccl_engine_reg(uccl_engine_t* engine, uintptr_t data, size_t size,
                    uccl_mr_t& mr_id);

/**
 * Read data (Non blocking).
 * @param conn          Connection handle.
 * @param mr            Memory region handle.
 * @param data          Pointer to the data to send.
 * @param size          Size of the data.
 * @param fifo_item     Fifo item for RDMA read.
 * @param transfer_id   Pointer to store the transfer ID.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_read(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                     size_t size, FifoItem fifo_item, uint64_t* transfer_id);

/**
 * Read a vector of data chunks (Non blocking).
 * Unified API: dispatches to RDMA, same-process IPC, or cross-process IPC
 * based on connection type and whether ipc_bufs is provided.
 * @param conn          Connection handle.
 * @param mr_ids        Vector of memory region handles.
 * @param dst_v         Vector of pointers to the data to receive.
 * @param size_v        Vector of sizes of the data to receive.
 * @param fifo_items    Vector of FifoItem structs for RDMA operations.
 * @param num_iovs      Number of IO vectors.
 * @param transfer_id   Pointer to store the transfer ID.
 * @param ipc_bufs      Optional: serialized IPC info for cross-process local.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_read_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                            std::vector<void*> dst_v,
                            std::vector<size_t> size_v,
                            std::vector<FifoItem> fifo_items, int num_iovs,
                            uint64_t* transfer_id,
                            std::vector<char*> ipc_bufs = {});
/**
 * Send data (Non blocking). Deprecated: two-sided send/recv path is disabled.
 * @param conn          Connection handle.
 * @param mr            Memory region handle.
 * @param data          Pointer to the data to send.
 * @param size          Size of the data.
 * @param transfer_id   Pointer to store the transfer ID.
 * @return              Always -1.
 */
int uccl_engine_send(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                     size_t size, uint64_t* transfer_id);

/**
 * Send a vector of data chunks (Non blocking). Deprecated: two-sided send/recv
 * path is disabled.
 * @param conn          Connection handle.
 * @param mr_ids        Vector of memory region handles.
 * @param src_v         Vector of pointers to the data to write.
 * @param size_v        Vector of sizes of the data to write.
 * @param num_iovs      Number of IO vectors.
 * @param transfer_id   Pointer to store the transfer ID.
 * @return              Always -1.
 */
int uccl_engine_send_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                            std::vector<void const*> src_v,
                            std::vector<size_t> size_v, int num_iovs,
                            uint64_t* transfer_id);
/**
 * Send data with RC mode (Non blocking).
 * @param conn          Connection handle.
 * @param mr            Memory region handle.
 * @param data          Pointer to the data to send.
 * @param size          Size of the data.
 * @param fifo_item     Fifo item.
 * @param transfer_id   Pointer to store the transfer ID.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_write(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                      size_t size, FifoItem fifo_item, uint64_t* transfer_id);
/**
 * Send a vector of data chunks with RC mode (Non blocking).
 * Unified API: dispatches to RDMA, same-process IPC, or cross-process IPC
 * based on connection type and whether ipc_bufs is provided.
 * @param conn          Connection handle.
 * @param mr_ids        Vector of memory region handles.
 * @param dst_v         Vector of pointers to the data to write.
 * @param size_v        Vector of sizes of the data to write.
 * @param fifo_items    Vector of FifoItem structs for RDMA operations.
 * @param num_iovs      Number of IO vectors.
 * @param transfer_id   Pointer to store the transfer ID.
 * @param ipc_bufs      Optional: serialized IPC info for cross-process local.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_write_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                             std::vector<void*> dst_v,
                             std::vector<size_t> size_v,
                             std::vector<FifoItem> fifo_items, int num_iovs,
                             uint64_t* transfer_id,
                             std::vector<char*> ipc_bufs = {});
/**
 * Receive data (blocking). Deprecated: two-sided send/recv path is disabled.
 * @param conn          Connection handle.
 * @param mr            Memory region handle.
 * @param data          Pointer to the buffer to receive data.
 * @param max_size      Maximum size of the buffer.
 * @return              Always -1.
 */
int uccl_engine_recv(uccl_conn_t* conn, uccl_mr_t mr, void* data,
                     size_t max_size);
/**
 * Check whether a transfer is done.
 * @param conn          Connection handle.
 * @param transfer_id   Transfer ID.
 * @return              True once the transfer is done, which releases the ID:
 *                      do not poll it again. That includes failures, which are
 *                      logged. The following failures keep the ID pending
 *                      until uccl_engine_xfer_poll reports the failure:
 *                      CQ errors, failed NCCL events, missing write ACKs
 *                      after control closure, and rejected QP or NCCL
 *                      control posts on queued transfers.
 */
bool uccl_engine_xfer_status(uccl_conn_t* conn, uint64_t transfer_id);

typedef enum uccl_xfer_state {
  UCCL_XFER_FAILED = -1,
  UCCL_XFER_PENDING = 0,
  UCCL_XFER_DONE = 1,
} uccl_xfer_state_t;

/**
 * Check the status of a transfer, including failure.
 * @param conn          Connection handle.
 * @param transfer_id   Transfer ID.
 * @return              UCCL_XFER_PENDING, UCCL_XFER_DONE or UCCL_XFER_FAILED.
 *                      DONE and FAILED release the ID: do not poll it again.
 *
 * To replace a loop on uccl_engine_xfer_status, call this from the first poll:
 *
 *   uccl_xfer_state_t state;
 *   while ((state = uccl_engine_xfer_poll(conn, id)) == UCCL_XFER_PENDING) {
 *   }
 *   // id is released here, after UCCL_XFER_DONE and UCCL_XFER_FAILED alike.
 */
uccl_xfer_state_t uccl_engine_xfer_poll(uccl_conn_t* conn,
                                        uint64_t transfer_id);
/**
 * Cleanup connection. Its network resources are released once the transfers in
 * flight on it have finished. Small uccl_engine_read() and uccl_engine_write()
 * transfers use this handle for progress. Call uccl_engine_xfer_poll()
 * until it reports success or failure before destroying the connection.
 * @param conn          Connection handle to destroy.
 */
void uccl_engine_conn_destroy(uccl_conn_t* conn);

/**
 * Deregister memory region.
 * @param engine        The engine instance.
 * @param mr            Memory region handle to destroy.
 */
void uccl_engine_mr_destroy(uccl_engine_t* engine, uccl_mr_t mr);

/**
 * Get endpoint metadata for connection establishment.
 * @param engine        The engine instance.
 * @param metadata      Pointer to store the metadata in string.
 * @return              0 on success, non-zero on failure.
 */
int uccl_engine_get_metadata(uccl_engine_t* engine, char** metadata_str);

/**
 * Get all notification messages and clear the list.
 * Truncates name/msg to MSG_SIZE for NIXL compatibility. Use
 * uccl_engine_get_notifs_v for the full payload.
 * @return              Vector of fixed-size notification messages.
 */
std::vector<notify_msg_t> uccl_engine_get_notifs();

/**
 * Get all notification messages and clear the list, without truncation.
 * @return              Vector of variable-length notification messages.
 */
std::vector<notify_msg_v_t> uccl_engine_get_notifs_v();

/**
 * Send a fixed-size notification message.
 * @param conn          Connection handle.
 * @param notify_msg    Notification message (name is a C string; msg is a
 *                      MSG_SIZE-byte binary blob).
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_send_notif(uccl_conn_t* conn, notify_msg_t* notify_msg);

/**
 * Send a variable-length notification message.
 * @param conn          Connection handle.
 * @param notify_msg    Notification message.
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_send_notif_v(uccl_conn_t* conn,
                             notify_msg_v_t const* notify_msg);

/**
 * Prepare FifoItem metadata for a registered memory region (same as advertise).
 * Can be called at registration time to pre-compute fifo_item for one-sided
 * RDMA.
 * @param engine        The engine instance.
 * @param mr            Memory region handle.
 * @param data          Pointer to the data buffer.
 * @param size          Size of the data.
 * @param fifo_buf      Output buffer to store the serialized FifoItem (64
 * bytes).
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_prepare_fifo(uccl_engine_t* engine, uccl_mr_t mr,
                             void const* data, size_t size, char* fifo_buf);

/**
 * Update the address and size in a FIFO item.
 * @param fifo_buf      Pointer to the FIFO item buffer (64 bytes).
 * @param remote_addr   New remote address to set.
 * @param size          New size to set.
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_update_fifo(FifoItem& fifo_item, uint64_t remote_addr,
                            uint32_t size);

/**
 * Check if a connection is to a peer on the same node (IPC-eligible).
 * @param conn          Connection handle.
 * @return              True if the connection is intra-node.
 */
bool uccl_engine_conn_is_local(uccl_conn_t* conn);

/**
 * Get serialized IPC info for a registered buffer address.
 * @param engine        The engine instance.
 * @param addr          Base address of the registered buffer.
 * @param ipc_buf       Output buffer (IPC_INFO_SIZE bytes).
 * @param has_ipc       Set to true if the buffer has valid IPC info (GPU mem).
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_get_ipc_info(uccl_engine_t* engine, uintptr_t addr,
                             char* ipc_buf, bool* has_ipc);

/**
 * Update the offset and size in a serialized IPC info buffer to point at a
 * sub-range of the registered buffer.
 * @param ipc_buf       IPC info buffer (IPC_INFO_SIZE bytes).
 * @param addr          Target address within the registered region.
 * @param base_addr     Base address of the registered region.
 * @param size          Size of the sub-range.
 * @return              0 on success, -1 on failure.
 */
int uccl_engine_update_ipc_info(char* ipc_buf, uintptr_t addr,
                                uintptr_t base_addr, size_t size);

/**
 * Stop the accept thread for the engine.
 * @param engine        The engine instance.
 */
void uccl_engine_stop_accept(uccl_engine_t* engine);
