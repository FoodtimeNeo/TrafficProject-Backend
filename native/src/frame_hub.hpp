#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace yolobase {

struct BatchSlotMeta {
    int slot_index;
    int64_t frame_id;
    double timestamp;
};

/**
 * Lock-minimal latest-frame hub for N concurrent video streams.
 * Each stream owns an independent double-buffered slot with its own mutex so
 * 30+ decoder threads never contend on a global lock or Python dict/GIL.
 */
class NativeFrameHub {
public:
    NativeFrameHub(int max_streams, int height, int width, int channels = 3);
    ~NativeFrameHub() = default;

    // Non-copyable
    NativeFrameHub(const NativeFrameHub&) = delete;
    NativeFrameHub& operator=(const NativeFrameHub&) = delete;

    // Push a contiguous BGR uint8 frame (H*W*C bytes) into slot_idx.
    // Caller must have already validated size and released GIL.
    void push_frame_raw(int slot_idx, const uint8_t* src, size_t nbytes,
                        int64_t frame_id, double timestamp);

    // Pack up to max_batch frames into pre-allocated contiguous buffer dst
    // of shape (max_batch, H, W, C).
    // If only_updated is true, only slots whose version > last_consumed_version are packed.
    std::vector<BatchSlotMeta> pack_batch_raw(uint8_t* dst, int max_batch, bool only_updated);

    // Zero-copy strided packing: consumes up to max_batch updated slots, but ONLY copies
    // pixels into dst (capacity max_copy frames) for slots where copy_mask_by_slot[slot] != 0.
    // Predict-only slots read only (frame_id, timestamp) metadata with zero pixel memcpy!
    std::vector<BatchSlotMeta> pack_batch_selected_raw(
        uint8_t* dst,
        int max_batch,
        int max_copy,
        const uint8_t* copy_mask_by_slot,
        bool only_updated,
        std::vector<uint8_t>& out_copied_flags,
        int& out_copied_count);

    // Copy latest frame from slot_idx into dst (H*W*C bytes). Returns frame_id or -1 if empty.
    int64_t read_latest_raw(int slot_idx, uint8_t* dst, size_t nbytes, double* out_ts) const;

    // Count how many slots have fresh unconsumed frames right now (lock-free atomic scan).
    int ready_count() const;

    // Sparse-grid per-slot motion score (0..255 mean abs diff vs previous frame, ~2us/push)
    // for Reducto-style adaptive motion-gated detection stride.
    std::vector<float> get_motion_scores() const;

    int max_streams() const { return max_streams_; }
    int height() const { return height_; }
    int width() const { return width_; }
    int channels() const { return channels_; }
    size_t frame_bytes() const { return frame_bytes_; }

    void reset_slot(int slot_idx);
    void reset_all();

private:
    struct Slot {
        mutable std::mutex mtx;
        std::vector<uint8_t> buf[2];
        int front{0};
        int64_t frame_id{-1};
        double timestamp{0.0};
        std::atomic<uint64_t> version{0};
        std::atomic<uint64_t> consumed_version{0};
        std::atomic<float> motion_score{255.0f};
    };

    int max_streams_;
    int height_;
    int width_;
    int channels_;
    size_t frame_bytes_;
    std::vector<std::unique_ptr<Slot>> slots_;
    int scan_cursor_{0};
};

} // namespace yolobase
