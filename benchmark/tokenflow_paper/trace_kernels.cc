// SPDX-License-Identifier: Apache-2.0
// CUDA 12.8 CUPTI activity records. Start before the first CUDA context.
#include <cupti.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {
FILE* trace_file;
size_t dropped_records = 0;
std::mutex output_mutex;

void CUPTIAPI allocate_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
  *size = 8 << 20;
  *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
  *max_records = 0;
}

void CUPTIAPI consume_buffer(CUcontext context, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
  std::lock_guard<std::mutex> guard(output_mutex);
  CUpti_Activity* record = nullptr;
  while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
      const auto* copy = reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
      if (copy->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH || copy->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD) {
        std::fprintf(trace_file, "%llu\t%llu\t%u\tmemcpy.%s.%llu\n", static_cast<unsigned long long>(copy->start),
                     static_cast<unsigned long long>(copy->end), copy->streamId,
                     copy->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? "D2H" : "H2D",
                     static_cast<unsigned long long>(copy->bytes));
      }
      continue;
    }
    if (record->kind != CUPTI_ACTIVITY_KIND_KERNEL && record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
    const auto* kernel = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
    std::fprintf(trace_file, "%llu\t%llu\t%u\t%s\n", static_cast<unsigned long long>(kernel->start),
                 static_cast<unsigned long long>(kernel->end), kernel->streamId, kernel->name);
  }
  size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) == CUPTI_SUCCESS) dropped_records += dropped;
  std::fflush(trace_file);
  std::free(buffer);
}
}  // namespace

extern "C" int register_kernel_trace(const char* path) {
  trace_file = std::fopen(path, "w");
  if (!trace_file) return -1;
  return cuptiActivityRegisterCallbacks(allocate_buffer, consume_buffer);
}

extern "C" int start_kernel_trace() {
  auto status = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  return status == CUPTI_SUCCESS ? cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY) : status;
}

extern "C" int stop_kernel_trace() {
  auto status = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  if (status != CUPTI_SUCCESS) return status;
  status = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY);
  if (status != CUPTI_SUCCESS) return status;
  status = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  return dropped_records ? -2 : status;
}
