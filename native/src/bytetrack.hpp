#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace yolobase {

struct DetBox {
    float x1, y1, x2, y2;
    float score;
    int32_t class_id;
};

struct TrackOutput {
    int32_t track_id;
    float x1, y1, x2, y2;
    float score;
    int32_t class_id;
};

/**
 * 8-state Constant Velocity Kalman Filter for bounding boxes in (cx, cy, a, h) space.
 * Zero heap allocation: all matrices live on the stack.
 */
class BoxKalmanFilter {
public:
    using Vec8 = std::array<float, 8>;
    using Vec4 = std::array<float, 4>;
    using Mat8 = std::array<std::array<float, 8>, 8>;

    BoxKalmanFilter();

    void initiate(const Vec4& meas, Vec8& mean, Mat8& cov) const;
    void predict(Vec8& mean, Mat8& cov) const;
    void update(Vec8& mean, Mat8& cov, const Vec4& meas) const;

private:
    float std_weight_pos_{1.0f / 20.0f};
    float std_weight_vel_{1.0f / 160.0f};
};

/**
 * Full C++20 ByteTrack implementation:
 *  - 8-state Kalman Filter prediction & update
 *  - Exact Hungarian/Jonker-Volgenant optimal linear assignment
 *  - Two-stage association (high-conf detections -> active tracks, low-conf -> remaining tracks)
 *  - Lost track buffer recovery so brief occlusions never fragment track_id
 */
class NativeByteTracker {
public:
    NativeByteTracker(float track_high_thresh = 0.45f,
                      float track_low_thresh = 0.15f,
                      float new_track_thresh = 0.50f,
                      int track_buffer = 30,
                      float match_thresh = 0.80f);

    std::vector<TrackOutput> update(const DetBox* dets, int n_dets);
    // Advance Kalman filter by 1 frame without new detections (for detect-every-K-frames interleaving).
    std::vector<TrackOutput> predict_only();
    void reset();

    int frame_id() const { return frame_id_; }
    int active_track_count() const { return static_cast<int>(tracked_stracks_.size()); }
    int total_ids_issued() const { return next_id_ - 1; }

private:
    enum class TrackState { New = 0, Tracked = 1, Lost = 2, Removed = 3 };

    struct STrack {
        int32_t track_id{0};
        TrackState state{TrackState::New};
        bool is_activated{false};
        float score{0.0f};
        int32_t class_id{0};
        int frame_id{0};
        int start_frame{0};
        int tracklet_len{0};

        BoxKalmanFilter::Vec8 mean{};
        BoxKalmanFilter::Mat8 cov{};
        std::array<float, 4> tlwh{}; // x, y, w, h

        // Confidence-squared EMA class evidence + hysteresis lock to prevent class-label flickering
        static constexpr int kMaxVotedClasses = 16;
        std::array<float, kMaxVotedClasses> class_votes{};
        void init_class(int32_t det_cls, float det_score);
        void update_class(int32_t det_cls, float det_score, float weight_scale = 1.0f);

        std::array<float, 4> current_tlbr() const;
        static BoxKalmanFilter::Vec4 tlwh_to_xyah(const std::array<float, 4>& tlwh);
        static std::array<float, 4> tlbr_to_tlwh(float x1, float y1, float x2, float y2);
    };

    static float compute_iou(const std::array<float, 4>& a, const std::array<float, 4>& b);
    static void linear_assignment(
        const std::vector<std::vector<float>>& cost_matrix,
        int n_rows,
        int n_cols,
        float thresh,
        std::vector<std::pair<int, int>>& matches,
        std::vector<int>& unmatched_a,
        std::vector<int>& unmatched_b);

    float track_high_thresh_;
    float track_low_thresh_;
    float new_track_thresh_;
    int max_time_lost_;
    float match_thresh_;

    int frame_id_{0};
    int32_t next_id_{1};
    BoxKalmanFilter kf_;

    std::vector<STrack> tracked_stracks_;
    std::vector<STrack> lost_stracks_;
};

} // namespace yolobase
