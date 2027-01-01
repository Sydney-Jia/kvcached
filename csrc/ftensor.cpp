// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <vector>

#include <stdexcept>
#include <string>

#include <torch/csrc/stable/ops.h>

#include "constants.hpp"
#include "ftensor.hpp"
#include "gpu_utils.hpp"
#include "page.hpp"
#include "retire_stats.hpp"
#include "torch_utils.hpp"
#include "transaction_error.hpp"

namespace kvcached {

#if defined(KVCACHED_USE_ASCEND)
AtenTensorHandle ascend_from_blob(void *data, int64_t count, int dtype,
                                 int device_index);
#endif

namespace {

template <typename Status>
void throw_on_gpu_error(Status status, const char *operation) {
  if (!gpu_vmm::is_success(status)) {
    throw std::runtime_error(std::string(operation) + " failed in " +
                             gpu_vmm::backend_name() + ": " +
                             gpu_vmm::error_string(status));
  }
}

[[noreturn]] void throw_rollback_error(const char *operation,
                                       const std::string &original_error,
                                       const std::string &rollback_error) {
  throw StateConsistencyError(std::string("state_inconsistency: ") + operation +
                              " failed: " + original_error +
                              "; rollback failed: " + rollback_error);
}

// When disabled, a retired page is left unmapped instead of being re-mapped
// to the shared zero page. Callers must guarantee that free pages are never
// accessed; the saving is one VMM call per page on retire and per restore.
bool zero_backfill_enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("KVCACHED_ZERO_BACKFILL");
    if (value == nullptr || *value == '\0') {
      return true;
    }
    return !(value[0] == '0' || value[0] == 'f' || value[0] == 'F' ||
             value[0] == 'n' || value[0] == 'N');
  }();
  return enabled;
}

} // namespace

static std::atomic<size_t> g_vaddr_allocated_offset = 0;

static inline int resolve_device_index(const torch::stable::Device &dev) {
  if (dev.index() >= 0) {
    return dev.index();
  }
  return gpu_vmm::current_device();
}

static inline generic_ptr_t alloc_virtual_mem(const torch::stable::Device &dev,
                                              size_t size) {
  size_t alignment_2mb = 2 * 1024 * 1024;
  ASSERT(size % alignment_2mb == 0,
         "alloc size not aligned."); // Ensure alignment.

  generic_ptr_t vaddr;
  size_t offset = g_vaddr_allocated_offset.fetch_add(size);
  // Use the accelerator selected when building this extension.
  if (is_accelerator_device(dev)) {
    CHECK_GPU(gpu_vmm::address_reserve(
        reinterpret_cast<void **>(&vaddr), size, alignment_2mb,
        reinterpret_cast<void *>(kStartAddr + offset)));
  } else {
    vaddr = mmap(reinterpret_cast<void *>(kStartAddr + offset), size,
                 PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT(vaddr != MAP_FAILED, "mmap failed.");
  }
  // LOGE("Allocated virtual memory at %p", vaddr);
  return vaddr;
}

static inline std::unique_ptr<Page>
make_unique_page(const torch::stable::Device &dev, page_id_t page_id,
                 size_t page_size = 0) {
  if (is_accelerator_device(dev)) {
    return std::make_unique<GPUPage>(page_id, resolve_device_index(dev),
                                     page_size);
  } else if (dev.is_cpu()) {
    return std::make_unique<CPUPage>(page_id, page_size);
  }
  ASSERT(false, "Unsupported device type.");
  return nullptr;
}

FTensor::FTensor(const std::string &name, size_t size,
                 torch::headeronly::ScalarType dtype, torch::stable::Device dev,
                 std::shared_ptr<Page> zero_page, size_t page_size)
    : name_(name), vaddr_(nullptr), size_(size),
      page_size_(page_size > 0 ? page_size : kPageSize), dtype_(dtype),
      dev_(dev), zero_page_(zero_page) {
  vaddr_ = alloc_virtual_mem(dev_, size_);
  if (is_accelerator_device(dev_) && !zero_backfill_enabled()) {
    // Leave the whole range unmapped. The Python integration keeps null /
    // padding pages in its required set, so nothing reads a free VA.
    for (size_t offset = 0; offset < size_; offset += page_size_) {
      unmapped_pages_.insert(offset / page_size_);
    }
  } else {
    init_with_zero_();
  }

  auto num_elems = static_cast<int64_t>(size / element_size(dtype_));
  std::vector<int64_t> sizes = {num_elems};
  std::vector<int64_t> strides = {1};
#if defined(KVCACHED_USE_ASCEND)
  if (is_accelerator_device(dev_)) {
    tensor_ = torch::stable::Tensor(ascend_from_blob(
        reinterpret_cast<void *>(vaddr_), num_elems, static_cast<int>(dtype_),
        dev_.index()));
  } else
#endif
  {
    tensor_ = torch::stable::from_blob(reinterpret_cast<void *>(vaddr_), sizes,
                                      strides, dev_, dtype_);
  }
}

FTensor::~FTensor() {
  if (vaddr_) {
    if (is_accelerator_device(dev_)) {
      // Tolerate stale VMM mappings during teardown: log, do not abort.
#if defined(KVCACHED_USE_ASCEND)
      // CANN unmaps one original mapping at a time, unlike CUDA/HIP ranges.
      // Pages retired without a zero-page backfill have no mapping of their
      // own, and region pages are released with the region, so both are
      // skipped here.
      gpu_vmm::status_t res{};
      for (size_t offset = 0; offset < size_; offset += page_size_) {
        const page_id_t page_id = offset / page_size_;
        if (unmapped_pages_.count(page_id) > 0 ||
            is_external_region(static_cast<offset_t>(offset))) {
          continue;
        }
        auto status = gpu_vmm::mem_unmap(
            reinterpret_cast<char *>(vaddr_) + offset, page_size_);
        if (!gpu_vmm::is_success(status))
          res = status;
      }
#else
      auto res = gpu_vmm::mem_unmap(vaddr_, size_);
#endif
      if (!gpu_vmm::is_success(res)) {
        LOGGER(ERROR, "mem_unmap during FTensor cleanup failed: %s",
               gpu_vmm::error_string(res));
      }
      if (gpu_vmm::is_success(res)) {
        for (auto &entry : mapping_)
          entry.second->record_unmap();
        for (auto &page : failed_pages_)
          page->record_unmap();
      }
      res = gpu_vmm::address_free(vaddr_, size_);
      if (!gpu_vmm::is_success(res)) {
        LOGGER(ERROR, "address_free during FTensor cleanup failed: %s",
               gpu_vmm::error_string(res));
      }
    } else if (dev_.is_cpu()) {
      ASSERT(munmap(vaddr_, size_) == 0, "munmap failed.");
    }
  }
  mapping_.clear(); // Free physical page handles after their mappings are gone.
  zero_page_.reset();
}

bool FTensor::map(offset_t offset) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.

  page_id_t page_id = offset / page_size_;
  if (is_mapped_(offset)) {
    LOGGER(ERROR, "Page %ld is already mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  bool was_unmapped = false;
  if (is_accelerator_device(dev_)) {
    // Pages retired with backfill disabled, or released by a region detach,
    // are already unmapped; skip the zero-page unmap for them.
    was_unmapped = unmapped_pages_.erase(page_id) > 0;
    if (!was_unmapped) {
      ScopedStat zero_unmap(retire_stats().zero_unmap_ns,
                            &retire_stats().zero_unmap_ops);
      throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                         "zero page unmap");
    }
  }

  bool physical_page_mapped = false;
  std::unique_ptr<Page> page;
  try {
    page = make_unique_page(dev_, page_id, page_size_);
    bool page_mapped = false;
    {
      ScopedStat phys_map(retire_stats().phys_map_ns,
                          &retire_stats().phys_map_ops);
      page_mapped = page->map(vaddr);
    }
    if (!page_mapped) {
      throw std::runtime_error("physical page map returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(page));
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    if (dynamic_cast<const StateConsistencyError *>(&error)) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw;
    }
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        if (page) {
          failed_pages_.push_back(std::move(page));
        }
        throw_rollback_error("physical page map", original_error,
                             gpu_vmm::error_string(status));
      }
      page->record_unmap();
    }
    try {
      if (!restore_free_state_(page_id, offset, was_unmapped)) {
        throw std::runtime_error("free state restore returned false");
      }
      if (page) {
        page->release();
      }
    } catch (const std::exception &rollback_error) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw_rollback_error("physical page map", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page map failed: " + original_error);
  }
  return true;
}

bool FTensor::is_mapped(offset_t offset) const { return is_mapped_(offset); }

std::unique_ptr<Page> FTensor::reserve_page(offset_t offset) const {
  validate_offset_(offset);
  assert(offset % page_size_ == 0);
  if (is_mapped_(offset)) {
    throw std::runtime_error("page is already mapped");
  }
  return make_unique_page(dev_, offset / page_size_, page_size_);
}

bool FTensor::map_reserved(offset_t offset, std::unique_ptr<Page> &page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0);
  const page_id_t page_id = offset / page_size_;
  if (!page) {
    throw std::invalid_argument("reserved page must not be null");
  }
  if (is_mapped_(offset)) {
    LOGGER(ERROR, "Page %ld is already mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  bool was_unmapped = false;
  if (is_accelerator_device(dev_)) {
    // Pages retired with backfill disabled, or released by a region detach,
    // are already unmapped; skip the zero-page unmap for them.
    was_unmapped = unmapped_pages_.erase(page_id) > 0;
    if (!was_unmapped) {
      ScopedStat zero_unmap(retire_stats().zero_unmap_ns,
                            &retire_stats().zero_unmap_ops);
      throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                         "zero page unmap");
    }
  }

  bool physical_page_mapped = false;
  try {
    bool page_mapped = false;
    {
      ScopedStat phys_map(retire_stats().phys_map_ns,
                          &retire_stats().phys_map_ops);
      page_mapped = page->map(vaddr);
    }
    if (!page_mapped) {
      throw std::runtime_error("physical page map returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(page));
  } catch (const std::exception &error) {
    const std::string original_error = error.what();
    if (dynamic_cast<const StateConsistencyError *>(&error)) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw;
    }
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      const auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        if (page) {
          failed_pages_.push_back(std::move(page));
        }
        throw_rollback_error("reserved physical page map", original_error,
                             gpu_vmm::error_string(status));
      }
      page->record_unmap();
    }
    try {
      if (!restore_free_state_(page_id, offset, was_unmapped)) {
        throw std::runtime_error("free state restore returned false");
      }
      if (page) {
        page->release();
      }
    } catch (const std::exception &rollback_error) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw_rollback_error("reserved physical page map", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("reserved physical page map failed: " +
                             original_error);
  }
  return true;
}

bool FTensor::unmap(offset_t offset) {
  std::unique_ptr<Page> retained_page;
  if (!unmap_retain_(offset, retained_page)) {
    return false;
  }
  try {
    retained_page->release();
  } catch (...) {
    failed_pages_.push_back(std::move(retained_page));
    throw;
  }
  return true;
}

bool FTensor::is_mapped_(offset_t offset) const {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  if (mapping_.find(offset / page_size_) != mapping_.end())
    return true;
  // A page inside an external region is backed by that region's mapping.
  auto it = regions_.upper_bound(offset);
  if (it == regions_.begin())
    return false;
  --it;
  return offset >= it->first && offset < it->first + it->second;
}

bool FTensor::is_external_region(offset_t offset) const {
  auto it = regions_.upper_bound(offset);
  if (it == regions_.begin())
    return false;
  --it;
  return offset >= it->first && offset < it->first + it->second;
}

bool FTensor::attach_external_region(offset_t offset, size_t size,
                                     gpu_vmm::allocation_handle_t handle) {
  validate_offset_(offset);
  if (size == 0 || size % page_size_ != 0)
    throw std::invalid_argument("external region size must be page aligned");
  if (size > size_ - offset)
    throw std::invalid_argument("external region exceeds the KV tensor");
  // The region must not overlap a per-page mapping or another region.
  const page_id_t first = offset / page_size_;
  const page_id_t last = (offset + size) / page_size_;
  for (page_id_t page = first; page < last; ++page) {
    if (mapping_.find(page) != mapping_.end())
      throw std::invalid_argument("external region overlaps a mapped page");
  }
  for (const auto &[start, length] : regions_) {
    if (offset < start + length && start < offset + size)
      throw std::invalid_argument("external regions overlap");
  }
  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    // The tensor's address range is pre-mapped with the shared zero page and
    // that path does not touch mapping_; those mappings must go before one
    // contiguous region mapping can take the range. This is a one-time cost
    // per region establishment, not per borrow cycle.
    for (size_t cursor = 0; cursor < size; cursor += page_size_) {
      const page_id_t region_page =
          (offset + static_cast<offset_t>(cursor)) / page_size_;
      if (unmapped_pages_.erase(region_page) > 0) {
        continue; // released by an earlier detach; nothing to unmap
      }
      auto page_vaddr = reinterpret_cast<generic_ptr_t>(
          reinterpret_cast<uintptr_t>(vaddr_) + offset + cursor);
      gpu_vmm::mem_unmap(page_vaddr, page_size_);
    }
    auto status = gpu_vmm::mem_map(vaddr, size, 0, handle);
    if (!gpu_vmm::is_success(status))
      return false;
    // These pages are region-backed now; a later detach leaves them unmapped.
    for (page_id_t page = first; page < last; ++page) {
      unmapped_pages_.erase(page);
    }
  }
  regions_.emplace(offset, size);
  return true;
}

bool FTensor::detach_external_region(offset_t offset) {
  auto found = regions_.find(offset);
  if (found == regions_.end())
    return false;
  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    auto status = gpu_vmm::mem_unmap(vaddr, found->second);
    if (!gpu_vmm::is_success(status))
      throw StateConsistencyError(
          "external region unmap failed in the VMM backend");
    // The region's VAs have no per-page mapping after this. Track them so a
    // later attach or map() does not try to release a zero page.
    const page_id_t first = offset / page_size_;
    const page_id_t last = (offset + found->second) / page_size_;
    for (page_id_t page = first; page < last; ++page) {
      unmapped_pages_.insert(page);
    }
  }
  regions_.erase(found);
  return true;
}

bool FTensor::unmap_retain_(offset_t offset,
                            std::unique_ptr<Page> &retained_page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  retained_page.reset();

  page_id_t page_id = offset / page_size_;
  auto mapping = mapping_.find(page_id);
  if (mapping == mapping_.end()) {
    LOGGER(ERROR, "Page %ld is not mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    ScopedStat page_unmap(retire_stats().page_unmap_ns,
                          &retire_stats().page_unmap_ops);
    throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                       "physical page unmap");
    mapping->second->record_unmap();
  }

  if (is_accelerator_device(dev_) && !zero_backfill_enabled()) {
    // Leave the VA unmapped. restore_free_state_ knows this page is free.
    unmapped_pages_.insert(page_id);
    retained_page = std::move(mapping->second);
    mapping_.erase(mapping);
    return true;
  }

  try {
    bool zero_mapped = false;
    {
      ScopedStat zero_map(retire_stats().zero_map_ns,
                          &retire_stats().zero_map_ops);
      zero_mapped = map_(zero_page_.get(), offset);
    }
    if (!zero_mapped) {
      throw std::runtime_error("zero page map returned false");
    }
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    try {
      if (!mapping->second->map(vaddr)) {
        throw std::runtime_error("physical page restore returned false");
      }
    } catch (const std::exception &rollback_error) {
      throw_rollback_error("physical page unmap", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page unmap failed: " + original_error);
  }

  retained_page = std::move(mapping->second);
  mapping_.erase(mapping);
  return true;
}

bool FTensor::restore_mapping_(offset_t offset,
                               std::unique_ptr<Page> &retained_page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  if (!retained_page) {
    return true;
  }

  page_id_t page_id = offset / page_size_;
  if (mapping_.find(page_id) != mapping_.end()) {
    throw std::runtime_error(
        "state_inconsistency: cannot restore an already-mapped page");
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  bool was_unmapped = false;
  if (is_accelerator_device(dev_)) {
    // Pages retired with backfill disabled, or released by a region detach,
    // are already unmapped; skip the zero-page unmap for them.
    was_unmapped = unmapped_pages_.erase(page_id) > 0;
    if (!was_unmapped) {
      throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                         "rollback zero page unmap");
    }
  }

  bool physical_page_mapped = false;
  try {
    if (!retained_page->map(vaddr)) {
      throw std::runtime_error("physical page restore returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(retained_page));
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        throw_rollback_error("physical page restore", original_error,
                             gpu_vmm::error_string(status));
      }
      retained_page->record_unmap();
    }
    try {
      if (!restore_free_state_(page_id, offset, was_unmapped)) {
        throw std::runtime_error("free state restore returned false");
      }
    } catch (const std::exception &rollback_error) {
      throw_rollback_error("physical page restore", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page restore failed: " + original_error);
  }
  return true;
}

bool FTensor::restore_free_state_(page_id_t page_id, offset_t offset,
                                  bool was_unmapped) {
  if (was_unmapped) {
    // The page was left unmapped on retirement; keep that state so a later
    // map() does not try to unmap a non-existent zero-page mapping.
    unmapped_pages_.insert(page_id);
    return true;
  }
  return map_(zero_page_.get(), offset);
}

bool FTensor::map_(Page *page, offset_t offset, bool set_access) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  assert(page);
  auto vaddr =
      reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(vaddr_) + offset);
  return page->map(vaddr, set_access);
}

void FTensor::validate_offset_(offset_t offset) const {
  if (offset < 0 || static_cast<size_t>(offset) >= size_ ||
      page_size_ > size_ - static_cast<size_t>(offset)) {
    throw std::runtime_error(
        "KV tensor page offset is outside the reserved virtual address range");
  }
  if (static_cast<size_t>(offset) % page_size_ != 0) {
    throw std::runtime_error("KV tensor page offset is not page aligned");
  }
}

bool FTensor::set_access_(generic_ptr_t addr, size_t size) {
  if (!is_accelerator_device(dev_)) {
    return true;
  }
  auto access_desc =
      gpu_vmm::make_device_rw_access_desc(resolve_device_index(dev_));
  CHECK_GPU(gpu_vmm::set_access(addr, size, &access_desc, 1));
  return true;
}

bool FTensor::init_with_zero_() {
  assert(reinterpret_cast<uintptr_t>(vaddr_) % page_size_ ==
         0);                       // Ensure alignment.
  assert(size_ % page_size_ == 0); // Ensure alignment.

  bool succ = true;
  for (size_t offset = 0; offset < size_; offset += page_size_) {
    if (!map_(zero_page_.get(), offset, /* set_access = */ true)) {
      succ = false;
      break;
    }
  }
  // if (succ)
  //   set_access_(vaddr_, size_);

  return succ;
}

} // namespace kvcached
