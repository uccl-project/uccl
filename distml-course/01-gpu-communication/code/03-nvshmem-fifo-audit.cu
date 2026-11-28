// Audit the synthetic NVSHMEM-style FIFO independently of network throughput.
// modes: light = original consumer; fenced = add upstream's three ARM fences;
// decode = upstream-style byte-tag polling, field decoding, and ARM fences.
#include "03-queues.cuh"
#include <chrono>
#include <string>

__global__ void audit_produce(QueueView q, int iterations) {
  if (threadIdx.x) return;
  uint64_t head=0, cache=0;
  for(int i=0;i<iterations;++i) enqueue<Nvshmem>(q,blockIdx.x,i,head,cache);
  drain<Nvshmem>(q,head);
}

int main(int argc,char** argv) {
  if(argc!=5) { fprintf(stderr,"Usage: nvshmem-fifo-audit light|fenced|decode warps iterations consumer_delay_ms\n"); return 1; }
  std::string mode=argv[1]; int warps=atoi(argv[2]),iterations=atoi(argv[3]),delay=atoi(argv[4]);
  if((mode!="light" && mode!="fenced" && mode!="decode") || warps<1 || warps>256 || iterations<1 || delay<0) return 1;
  uint64_t goal=uint64_t(warps)*iterations;
  // The original protocol publishes credits in groups of 32 commands.
  if(goal%32) { fprintf(stderr,"Total commands must be divisible by 32\n"); return 1; }
  pin(0); check(cudaSetDevice(0)); Queue q(Nvshmem);
  std::vector<uint32_t> expected(warps,0);
  std::atomic<bool> ready{false},go{false}; uint64_t received=0;
  using Clock=std::chrono::steady_clock;
  Clock::time_point consumed_at;
  std::thread consumer([&] {
    pin(1); ready=true;
    while(!go.load(std::memory_order_acquire)) std::this_thread::yield();
    if(delay) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    auto deadline=Clock::now()+std::chrono::seconds(30);
    uint64_t polls=0;
    while(received<goal) {
      uint32_t producer,sequence;
      auto* slot=q.view.nv+4*(received&(capacity-1));
      if(mode=="decode") {
        uint8_t flag=((received>>10)&1)^1;
        bool valid=((*reinterpret_cast<volatile uint8_t*>(slot))&1)==flag;
        __sync_synchronize(); // progress_channels: after the base flag
        if(!valid) continue;
        for(int j=1;j<4;++j)
          while(*reinterpret_cast<volatile uint8_t*>(slot+j)!=flag) {}
        __sync_synchronize(); // process_channel_dma: before decoding
        auto* words=reinterpret_cast<volatile uint64_t*>(slot);
        uint64_t base=words[0],a=words[1],b=words[2],c=words[3];
        uint64_t address=(a&~uint64_t(255))|((b>>8)&255);
        producer=address>>32; sequence=uint32_t(address);
        if((base>>8)!=257 || (b>>16)!=8 || (c>>8)!=0) {
          fprintf(stderr,"Descriptor field mismatch\n"); std::exit(2);
        }
      } else {
        if(mode=="fenced") __sync_synchronize();
        // Preserve the original lightweight consumer for the ablation even
        // after 03-queues.cuh was corrected to include the upstream ARM fences.
        uint64_t words[4]; bool valid=true;
        for(int j=0;j<4;++j) {
          words[j]=__atomic_load_n(slot+j,__ATOMIC_ACQUIRE);
          if((words[j]&1)!=(((received>>10)&1)^1)) { valid=false;break; }
        }
        if(!valid) continue;
        uint64_t address=(words[1]&~uint64_t(255))|((words[2]>>8)&255);
        producer=address>>32;sequence=uint32_t(address);
        if(mode=="fenced") __sync_synchronize();
      }
      if(producer>=unsigned(warps) || sequence!=expected[producer]++) {
        fprintf(stderr,"Sequence mismatch at %llu\n",(unsigned long long)received); std::exit(2);
      }
      if(mode!="light") __sync_synchronize(); // before publishing processed bytes
      ++received;
      if(!(received&31)) __atomic_store_n(q.view.tail,received*32,__ATOMIC_RELEASE);
      if(!(++polls&65535) && Clock::now()>deadline) std::exit(3);
    }
    consumed_at=Clock::now();
  });
  while(!ready.load()) std::this_thread::yield();
  cudaEvent_t a,b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
  check(cudaDeviceSynchronize());
  auto start=Clock::now(); go.store(true,std::memory_order_release);
  check(cudaEventRecord(a)); audit_produce<<<warps,32>>>(q.view,iterations);
  check(cudaGetLastError()); check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
  auto end=Clock::now(); consumer.join();
  float gpu_ms;check(cudaEventElapsedTime(&gpu_ms,a,b));
  uint64_t issued;check(cudaMemcpy(&issued,q.view.m.head,8,cudaMemcpyDeviceToHost));
  uint64_t credits=__atomic_load_n(q.view.tail,__ATOMIC_ACQUIRE);
  for(auto n:expected) if(n!=unsigned(iterations)) return 4;
  if(received!=goal || issued!=goal*32 || credits!=goal*32) return 5;
  double wall_ms=std::chrono::duration<double,std::milli>(end-start).count();
  double consume_ms=std::chrono::duration<double,std::milli>(consumed_at-start).count();
  printf("%s,%d,%d,%d,%llu,%llu,%llu,%.6f,%.6f,%.6f,%.6f,verified\n",
    mode.c_str(),warps,iterations,delay,(unsigned long long)received,
    (unsigned long long)issued,(unsigned long long)credits,gpu_ms,wall_ms,consume_ms,goal/gpu_ms/1000.0);
  cudaEventDestroy(a);cudaEventDestroy(b);
}
