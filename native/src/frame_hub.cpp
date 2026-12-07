#include "frame_hub.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace yolobase {

NativeFrameHub::NativeFrameHub(int max_streams, int height, int width, int channels)
    : max_streams_(max_streams),
      height_(height),
      width_(width),
      channels_(channels),
      frame_bytes_(static_cast<size_t>(height) * static_cast<size_t>(width) * static_cast<size_t>(channels)) {
    if (max_streams <= 0 || height <= 0 || width <= 0 || channels <= 0) {
        throw std::invalid_argument("NativeFrameHub dimensions must be positive");
    }
    slots_.reserve(static_cast<size_t>(max_streams));
    for (int i = 0; i < max_streams; ++i) {
        auto s = std::make_unique<Slot>();
        s->buf[0].resize(frame_bytes_, 0);
        s->buf[1].resize(frame_bytes_, 0);
        slots_.push_back(std::move(s));
    }
}

void NativeFrameHub::push_frame_raw(int slot_idx, const uint8_t* src, size_t nbytes,
                                    int64_t frame_id, double timestamp) {
    if (slot_idx < 0 || slot_idx >= max_streams_) {
        throw std::out_of_range("slot_idx out of range");
    }
    if (nbytes != frame_bytes_) {
        throw std::invalid_argument("frame byte size mismatch");
    }
    Slot& s = *slots_[slot_idx];
    // Write to back buffer while holding per-slot lock briefly?
    // Even better: single-producer per slot means back = 1 - front is safe,
    // and we lock to guard concurrent reader swap. Copying 921KB takes ~40us.
    std::lock_guard<std::mutex> lk(s.mtx);
    int back = 1 - s.front;
    const uint64_t prev_ver = s.version.load(std::memory_order_relaxed);
    if (prev_ver > 0) {
        // Reducto-style microsecond sparse-grid (32x18) mean abs diff against previous frame
        const uint8_t* prev = s.buf[s.front].data();
        const int step_y = std::max(1, height_ / 18);
        const int step_x = std::max(1, width_ / 32);
        const size_t row_bytes = static_cast<size_t>(width_) * static_cast<size_t>(channels_);
        uint64_t diff_sum = 0;
        uint32_t sample_cnt = 0;
        for (int y = step_y / 2; y < height_; y += step_y) {
            const size_t row_off = static_cast<size_t>(y) * row_bytes;
            for (int x = step_x / 2; x < width_; x += step_x) {
                const size_t off = row_off + static_cast<size_t>(x) * static_cast<size_t>(channels_);
                for (int c = 0; c < channels_; ++c) {
                    int d = static_cast<int>(src[off + c]) - static_cast<int>(prev[off + c]);
                    diff_sum += static_cast<uint64_t>(d < 0 ? -d : d);
                }
                sample_cnt += static_cast<uint32_t>(channels_);
            }
        }
        float motion = sample_cnt > 0 ? static_cast<float>(diff_sum) / static_cast<float>(sample_cnt) : 255.0f;
        // Exponentially smooth slightly so 1 static duplicate frame doesn't immediately drop motion to 0
        float old_m = s.motion_score.load(std::memory_order_relaxed);
        float smoothed = (prev_ver == 1) ? motion : (old_m * 0.45f + motion * 0.55f);
        s.motion_score.store(smoothed, std::memory_order_relaxed);
    } else {
        s.motion_score.store(255.0f, std::memory_order_relaxed);
    }
    std::memcpy(s.buf[back].data(), src, frame_bytes_);
    s.front = back;
    s.frame_id = frame_id;
    s.timestamp = timestamp;
    s.version.fetch_add(1, std::memory_order_release);
}

std::vector<float> NativeFrameHub::get_motion_scores() const {
    std::vector<float> out(static_cast<size_t>(max_streams_), 255.0f);
    for (int i = 0; i < max_streams_; ++i) {
        out[static_cast<size_t>(i)] = slots_[static_cast<size_t>(i)]->motion_score.load(std::memory_order_relaxed);
    }
    return out;
}

int NativeFrameHub::ready_count() const {
    int count = 0;
    for (int i = 0; i < max_streams_; ++i) {
        const Slot& s = *slots_[i];
        if (s.version.load(std::memory_order_acquire) > s.consumed_version.load(std::memory_order_relaxed)) {
            ++count;
        }
    }
    return count;
}

std::vector<BatchSlotMeta> NativeFrameHub::pack_batch_raw(uint8_t* dst, int max_batch, bool only_updated) {
    std::vector<BatchSlotMeta> meta;
    if (max_batch <= 0) return meta;
    int limit = std::min(max_batch, max_streams_);
    meta.reserve(static_cast<size_t>(limit));

    // Round-robin start cursor guarantees fairness when max_batch < max_streams_
    int start = scan_cursor_;
    int packed = 0;
    for (int offset = 0; offset < max_streams_ && packed < limit; ++offset) {
        int idx = (start + offset) % max_streams_;
        Slot& s = *slots_[idx];
        uint64_t ver = s.version.load(std::memory_order_acquire);
        if (ver == 0) continue;
        if (only_updated && ver <= s.consumed_version.load(std::memory_order_relaxed)) {
            continue;
        }
        int64_t fid = -1;
        double ts = 0.0;
        {
            std::lock_guard<std::mutex> lk(s.mtx);
            ver = s.version.load(std::memory_order_relaxed);
            std::memcpy(dst + static_cast<size_t>(packed) * frame_bytes_,
                        s.buf[s.front].data(), frame_bytes_);
            fid = s.frame_id;
            ts = s.timestamp;
        }
        s.consumed_version.store(ver, std::memory_order_release);
        meta.push_back({idx, fid, ts});
        ++packed;
        scan_cursor_ = (idx + 1) % max_streams_;
    }
    return meta;
}

std::vector<BatchSlotMeta> NativeFrameHub::pack_batch_selected_raw(
    uint8_t* dst,
    int max_batch,
    int max_copy,
    const uint8_t* copy_mask_by_slot,
    bool only_updated,
    std::vector<uint8_t>& out_copied_flags,
    int& out_copied_count) {
    std::vector<BatchSlotMeta> meta;
    out_copied_flags.clear();
    out_copied_count = 0;
    if (max_batch <= 0) return meta;
    int limit = std::min(max_batch, max_streams_);
    meta.reserve(static_cast<size_t>(limit));
    out_copied_flags.reserve(static_cast<size_t>(limit));

    int start = scan_cursor_;
    int packed = 0;
    for (int offset = 0; offset < max_streams_ && packed < limit; ++offset) {
        int idx = (start + offset) % max_streams_;
        Slot& s = *slots_[idx];
        uint64_t ver = s.version.load(std::memory_order_acquire);
        if (ver == 0) continue;
        if (only_updated && ver <= s.consumed_version.load(std::memory_order_relaxed)) {
            continue;
        }
        const bool want_copy = (copy_mask_by_slot != nullptr && copy_mask_by_slot[idx] != 0);
        if (want_copy && out_copied_count >= max_copy) {
            // Destination detect buffer is full; leave this detect slot for the next cycle
            continue;
        }
        int64_t fid = -1;
        double ts = 0.0;
        {
            std::lock_guard<std::mutex> lk(s.mtx);
            ver = s.version.load(std::memory_order_relaxed);
            if (want_copy) {
                std::memcpy(dst + static_cast<size_t>(out_copied_count) * frame_bytes_,
                            s.buf[s.front].data(), frame_bytes_);
            }
            fid = s.frame_id;
            ts = s.timestamp;
        }
        s.consumed_version.store(ver, std::memory_order_release);
        meta.push_back({idx, fid, ts});
        out_copied_flags.push_back(want_copy ? 1 : 0);
        if (want_copy) {
            ++out_copied_count;
        }
        ++packed;
        scan_cursor_ = (idx + 1) % max_streams_;
    }
    return meta;
}

int64_t NativeFrameHub::read_latest_raw(int slot_idx, uint8_t* dst, size_t nbytes, double* out_ts) const {
    if (slot_idx < 0 || slot_idx >= max_streams_) return -1;
    if (nbytes != frame_bytes_) return -1;
    const Slot& s = *slots_[slot_idx];
    if (s.version.load(std::memory_order_acquire) == 0) return -1;
    std::lock_guard<std::mutex> lk(s.mtx);
    std::memcpy(dst, s.buf[s.front].data(), frame_bytes_);
    if (out_ts) *out_ts = s.timestamp;
    return s.frame_id;
}

void NativeFrameHub::reset_slot(int slot_idx) {
    if (slot_idx < 0 || slot_idx >= max_streams_) return;
    Slot& s = *slots_[slot_idx];
    std::lock_guard<std::mutex> lk(s.mtx);
    s.frame_id = -1;
    s.timestamp = 0.0;
    s.version.store(0, std::memory_order_release);
    s.consumed_version.store(0, std::memory_order_release);
}

void NativeFrameHub::reset_all() {
    for (int i = 0; i < max_streams_; ++i) {
        reset_slot(i);
    }
    scan_cursor_ = 0;
}

} // namespace yolobase
