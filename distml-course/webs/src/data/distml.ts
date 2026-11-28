export const COURSE_TITLE = "Distributed ML Systems";
export const COURSE_AUTHOR = "Yang Zhou and the UCCL community";
export const COURSE_DESCRIPTION =
  "A bottom-up course on GPU communication, collective communication, ML parallelism, kernel fusion, and accelerator interconnect.";

export const COURSE_PARTS = [
  {
    number: 1,
    id: "gpu-communication",
    title: "GPU Communication",
    description:
      "NVLink, RDMA, IBGDA, and large-scale RDMA network topology, congestion control, and observability.",
  },
  {
    number: 2,
    id: "collective-communication",
    title: "Collective Communication",
    description:
      "Collective primitives and algorithms, NCCL, DeepEP, and fault tolerance.",
  },
  {
    number: 3,
    id: "ml-parallelism",
    title: "ML Parallelism",
    description:
      "Data, tensor, expert, context, and pipeline parallelism.",
  },
  {
    number: 4,
    id: "kernel-fusion",
    title: "Kernel Fusion",
    description:
      "Two-batch overlapping, tile-level overlapping, signaling, buffer management, and SM scheduling.",
  },
  {
    number: 5,
    id: "accelerator-interconnect",
    title: "Accelerator Interconnect",
    description: "Interconnects for TPU, Trainium, MTIA, and MAIA.",
  },
] as const;
