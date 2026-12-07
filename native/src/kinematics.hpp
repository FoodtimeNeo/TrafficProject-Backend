#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

#include "bytetrack.hpp"

namespace yolobase {

struct KinematicItem {
    int32_t track_id;
    int32_t class_id;
    int32_t section_id;
    int32_t preceding_id;
    float x1, y1, x2, y2;
    float score;
    float speed_kmh;
    float velocity_mps;
    float acceleration_mps2;
    float space_headway_m;
};

struct TrafficSummary {
    int32_t vehicle_count{0};
    int32_t entry_count{0};
    int32_t exit_count{0};
    float flow_per_min{0.0f};
    float avg_speed_kmh{0.0f};
    float max_speed_kmh{0.0f};
};

struct KinematicsConfig {
    int frame_w{640};
    int frame_h{480};
    float pixel_to_meter{0.05f};
    float cold_start_kmh{0.0f};
    float static_speed_threshold_kmh{2.0f};
    float static_timeout_seconds{2.0f};
    float zone_margin{0.15f};
    // Ground-contact vertical bbox anchor ratio: y = y1 + anchor_y_ratio * (y2 - y1)
    float anchor_y_ratio{0.98f};
    // Range-adaptive BEV sliding-window bounds (seconds)
    float min_window_s{0.70f};
    float max_window_s{2.20f};
    // Pixel jitter scale (px) & Huber IRLS threshold (in normalized sigma units)
    float pixel_noise_px{1.5f};
    float huber_delta{2.0f};
    // Uncalibrated fallback physical vehicle size prior (meters)
    float uncalib_ref_vehicle_m{4.6f};
};

/**
 * Per-stream C++20 kinematics & traffic analytics engine:
 *  - Calibrated mode (BEV homography): ground-contact anchor + exact homography Jacobian
 *    range-adaptive sliding-window Huber-IRLS velocity estimation + dual-condition static gate
 *  - Uncalibrated fallback: VP-scaled or bbox-physical-size-prior WLS velocity estimation
 *  - Real smoothed acceleration (m/s^2) for downstream LSTM risk model
 *  - BEV-aware ground-plane or corridor-gated preceding vehicle & space headway (meters)
 *  - Debounced 60s zone entry/exit flow counter
 */
class NativeKinematics {
public:
    explicit NativeKinematics(const KinematicsConfig& cfg = KinematicsConfig{});

    void set_frame_size(int w, int h);
    void set_bev_matrix(const float mat3x3[9]);
    void clear_bev_matrix();
    void set_vp_y(float vp_y);
    void set_anchor_y_ratio(float ratio);
    void reset();

    TrafficSummary update(const std::vector<TrackOutput>& tracks,
                          double timestamp_s,
                          std::vector<KinematicItem>& out_items);

    TrafficSummary current_flow(double now_s);

private:
    struct TrajPt {
        float gx;     // ground X (meters) when has_bev_, else pixel anchor X
        float gz;     // ground Z (meters) when has_bev_, else pixel anchor Y
        float px;     // pixel anchor X
        float py;     // pixel anchor Y
        float sig_m;  // local BEV ground std (meters) from homography Jacobian
        double t;     // monotonic timestamp (seconds)
    };

    struct TrackState {
        std::deque<TrajPt> traj;
        float speed_kmh{0.0f};
        float vx_mps{0.0f};
        float vz_mps{0.0f};
        float prev_vel_mps{0.0f};
        float accel_mps2{0.0f};
        float sz_ema_px{40.0f};
        double prev_vel_t{0.0};
        double last_moved_t{0.0};
        double last_seen_t{0.0};
        float prev_cx{0.0f};
        bool inside_zone{false};
        bool has_valid_speed{false};
        bool has_prev_vel{false};
    };

    void to_ground_and_sigma(float px, float py, float& gx, float& gz, float& sig_m) const;
    float perspective_scale(float cy) const;
    float adaptive_window_s(float sig_m) const;
    void prune_events(double now_s);
    void prune_stale_tracks(double now_s);

    KinematicsConfig cfg_;
    float zx1_{0}, zy1_{0}, zx2_{0}, zy2_{0};
    bool has_bev_{false};
    std::array<float, 9> bev_{};
    bool has_vp_{false};
    float vp_y_{0.0f};
    int frame_count_{0};

    std::unordered_map<int32_t, TrackState> states_;
    std::deque<std::pair<double, int32_t>> entry_events_;
    std::deque<std::pair<double, int32_t>> exit_events_;
    // Reusable scratch weights for zero-allocation Huber IRLS
    std::vector<double> w_base_buf_;
    std::vector<double> w_cur_buf_;
};

} // namespace yolobase
