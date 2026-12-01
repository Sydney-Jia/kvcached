// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "constants.hpp"
#include "page.hpp"
#include "torch_utils.hpp"

namespace kvcached {

/* NOTE: FTensorAllocator is thread-safe but FTensor is not. */
class KVCACHED_HIDDEN FTensor {
public:
  FTensor(const std::string &name, size_t size,
          torch::headeronly::ScalarType dtype, torch::stable::Device dev,
          std::shared_ptr<Page> zero_page, size_t page_size = 0);
  ~FTensor();
  bool map(offset_t offset);
  bool is_mapped(offset_t offset) const;
  std::unique_ptr<Page> reserve_page(offset_t offset) const;
  bool map_reserved(offset_t offset, std::unique_ptr<Page> &page);
  bool unmap(offset_t offset);

  // External regions back a contiguous byte range with one shared physical
  // allocation (imported from another process). CANN can only map a whole
  // allocation at offset 0, so a region is never split into pages: it is
  // mapped and unmapped as one unit and excluded from per-page transitions.
  bool attach_external_region(offset_t offset, size_t size,
                              gpu_vmm::allocation_handle_t handle);
  bool detach_external_region(offset_t offset);
  bool is_external_region(offset_t offset) const;

  inline torch::stable::Tensor get_tensor() noexcept { return tensor_; }

private:
  friend class FTensorAllocator;

  bool is_mapped_(offset_t offset) const;
  bool unmap_retain_(offset_t offset, std::unique_ptr<Page> &retained_page);
  bool restore_mapping_(offset_t offset, std::unique_ptr<Page> &retained_page);
  bool map_(Page *page, offset_t offset, bool set_access = true);
  // Return a page to its free state: zero-page backed by default, or left
  // unmapped when KVCACHED_ZERO_BACKFILL=0.
  bool restore_free_state_(page_id_t page_id, offset_t offset,
                           bool was_unmapped);
  void validate_offset_(offset_t offset) const;
  bool set_access_(generic_ptr_t addr, size_t size);
  bool init_with_zero_();

  std::string name_;
  generic_ptr_t vaddr_;
  size_t size_;
  size_t page_size_;
  torch::headeronly::ScalarType dtype_;
  torch::stable::Device dev_;
  std::shared_ptr<Page> zero_page_;

  torch::stable::Tensor tensor_;
  std::unordered_map<page_id_t, std::unique_ptr<Page>> mapping_;
  // Region start offset -> byte size. Region pages are not in mapping_.
  std::map<offset_t, size_t> regions_;
  // Pages retired without a zero-page backfill (KVCACHED_ZERO_BACKFILL=0).
  std::unordered_set<page_id_t> unmapped_pages_;
  std::vector<std::unique_ptr<Page>> failed_pages_;
};

} // namespace kvcached
