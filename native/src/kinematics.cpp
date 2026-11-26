#include "kinematics.hpp"

#include <algorithm>
#include <cmath>

namespace yolobase {

NativeKinematics::NativeKinematics(const KinematicsConfig& cfg) : cfg_(cfg) {
    set_frame_size(cfg_.frame_w, cfg_.frame_h);
}

void NativeKinematics::set_frame_size(int w, int h) {
    cfg_.frame_w = std::max(1, w);
    cfg_.frame_h = std::max(1, h);
    zx1_ = cfg_.frame_w * cfg_.zone_margin;
    zy1_ = cfg_.frame_h * cfg_.zone_margin;
    zx2_ = cfg_.frame_w - zx1_;
    zy2_ = cfg_.frame_h - zy1_;
}

void NativeKinematics::set_bev_matrix(const float mat3x3[9]) {
    for (int i = 0; i < 9; ++i) bev_[i] = mat3x3[i];
    has_bev_ = true;
}

void NativeKinematics::set_vp_y(float vp_y) {
    vp_y_ = vp_y;
    has_vp_ = true;
}

void NativeKinematics::reset() {
    states_.clear();
    entry_events_.clear();
    exit_events_.clear();
    frame_count_ = 0;
}

std::pair<float, float> NativeKinematics::to_ground(float px, float py) const {
    float w = bev_[6] * px + bev_[7] * py + bev_[8];
    if (std::fabs(w) < 1e-6f) w = 1e-6f;
    float gx = (bev_[0] * px + bev_[1] * py + bev_[2]) / w;
    float gy = (bev_[3] * px + bev_[4] * py + bev_[5]) / w;
    return {gx, gy};
}

float NativeKinematics::perspective_scale(float cy) const {
    if (has_vp_ && cy > vp_y_ + 5.0f) {
        float denom = std::max(cy - vp_y_, 10.0f);
        float s = 1.4f * (static_cast<float>(cfg_.frame_h) - vp_y_) / denom;
        return std::clamp(s, 0.5f, 8.0f);
    }
    float ratio = cy / static_cast<float>(cfg_.frame_h);
    return 0.6f + ratio * 0.8f;
}

void NativeKinematics::prune_events(double now_s) {
    const double cutoff = now_s - 60.0;
    while (!entry_events_.empty() && entry_events_.front().first < cutoff) {
        entry_events_.pop_front();
    }
    while (!exit_events_.empty() && exit_events_.front().first < cutoff) {
        exit_events_.pop_front();
    }
}

void NativeKinematics::prune_stale_tracks(double now_s) {
    const double stale_cutoff = now_s - 10.0;
    for (auto it = states_.begin(); it != states_.end();) {
        if (it->second.last_seen_t < stale_cutoff) {
            it = states_.erase(it);
        } else {
            ++it;
        }
    }
}

TrafficSummary NativeKinematics::current_flow(double now_s) {
    prune_events(now_s);
    TrafficSummary s;
    s.entry_count = static_cast<int32_t>(entry_events_.size());
    s.exit_count = static_cast<int32_t>(exit_events_.size());
    s.flow_per_min = static_cast<float>(std::max(s.entry_count, s.exit_count));
    return s;
}

TrafficSummary NativeKinematics::update(const std::vector<TrackOutput>& tracks,
                                        double timestamp_s,
                                        std::vector<KinematicItem>& out_items) {
    ++frame_count_;
    out_items.clear();
    out_items.reserve(tracks.size());

    float speed_sum = 0.0f;
    float speed_max = 0.0f;
    int moving_or_all = 0;

    // 1. Update per-track speed, acceleration, and zone crossing
    for (const auto& t : tracks) {
        float cx = (t.x1 + t.x2) * 0.5f;
        float cy = (t.y1 + t.y2) * 0.5f;
        auto [it, inserted] = states_.try_emplace(t.track_id);
        TrackState& st = it->second;

        if (inserted) {
            st.speed_kmh = cfg_.cold_start_kmh;
            st.prev_vel_mps = cfg_.cold_start_kmh / 3.6f;
            st.prev_vel_t = timestamp_s;
            st.last_moved_t = timestamp_s;
            st.prev_cx = cx;
            st.inside_zone = (cx > zx1_ && cx < zx2_ && cy > zy1_ && cy < zy2_);
        }

        int32_t section_id = (cx < st.prev_cx) ? 1 : 0;
        st.prev_cx = cx;
        st.last_seen_t = timestamp_s;

        st.traj.push_back({cx, cy, timestamp_s});
        const double traj_cutoff = timestamp_s - 2.0;
        while (st.traj.size() > 2 && st.traj.front().t < traj_cutoff) {
            st.traj.pop_front();
        }

        float vel_kmh = st.speed_kmh;
        if (st.traj.size() >= 2) {
            const auto& first = st.traj.front();
            const auto& last = st.traj.back();
            double dt = std::max(last.t - first.t, 0.01);

            float dist_m = 0.0f;
            if (has_bev_) {
                auto g0 = to_ground(first.x, first.y);
                auto g1 = to_ground(last.x, last.y);
                float dx = g1.first - g0.first;
                float dy = g1.second - g0.second;
                dist_m = std::sqrt(dx * dx + dy * dy);
            } else {
                float dx = last.x - first.x;
                float dy = last.y - first.y;
                float dist_px = std::sqrt(dx * dx + dy * dy);
                float avg_cy = (first.y + last.y) * 0.5f;
                dist_m = dist_px * cfg_.pixel_to_meter * perspective_scale(avg_cy);
            }

            float raw_kmh = std::clamp(static_cast<float>(dist_m / dt) * 3.6f, 0.0f, 180.0f);
            if (raw_kmh >= cfg_.static_speed_threshold_kmh) {
                st.last_moved_t = timestamp_s;
            }
            bool is_static = (timestamp_s - st.last_moved_t) > cfg_.static_timeout_seconds;
            if (is_static) {
                vel_kmh = 0.0f;
            } else if (st.speed_kmh > 0.0f && std::fabs(raw_kmh - st.speed_kmh) < 35.0f) {
                vel_kmh = st.speed_kmh * 0.6f + raw_kmh * 0.4f;
            } else {
                vel_kmh = raw_kmh;
            }
        }

        // True smoothed acceleration (m/s^2)
        float vel_mps = vel_kmh / 3.6f;
        double acc_dt = timestamp_s - st.prev_vel_t;
        if (st.has_prev_vel && acc_dt >= 0.05) {
            float raw_acc = static_cast<float>((vel_mps - st.prev_vel_mps) / acc_dt);
            raw_acc = std::clamp(raw_acc, -12.0f, 8.0f);
            st.accel_mps2 = st.accel_mps2 * 0.7f + raw_acc * 0.3f;
            st.prev_vel_mps = vel_mps;
            st.prev_vel_t = timestamp_s;
        } else if (!st.has_prev_vel) {
            st.prev_vel_mps = vel_mps;
            st.prev_vel_t = timestamp_s;
            st.has_prev_vel = true;
        }
        st.speed_kmh = vel_kmh;

        // Zone entry / exit with 60s track_id dedup
        bool is_in = (cx > zx1_ && cx < zx2_ && cy > zy1_ && cy < zy2_);
        if (!st.inside_zone && is_in) {
            bool dup = false;
            for (const auto& e : entry_events_) {
                if (e.second == t.track_id) { dup = true; break; }
            }
            if (!dup) entry_events_.emplace_back(timestamp_s, t.track_id);
        } else if (st.inside_zone && !is_in) {
            bool dup = false;
            for (const auto& e : exit_events_) {
                if (e.second == t.track_id) { dup = true; break; }
            }
            if (!dup) exit_events_.emplace_back(timestamp_s, t.track_id);
        }
        st.inside_zone = is_in;

        KinematicItem item{};
        item.track_id = t.track_id;
        item.class_id = t.class_id;
        item.section_id = section_id;
        item.preceding_id = -1;
        item.x1 = t.x1;
        item.y1 = t.y1;
        item.x2 = t.x2;
        item.y2 = t.y2;
        item.score = t.score;
        item.speed_kmh = vel_kmh;
        item.velocity_mps = vel_mps;
        item.acceleration_mps2 = st.accel_mps2;
        item.space_headway_m = 0.0f;
        out_items.push_back(item);

        speed_sum += vel_kmh;
        speed_max = std::max(speed_max, vel_kmh);
        ++moving_or_all;
    }

    // 2. Lane-corridor-gated preceding vehicle & space headway
    const size_t n = out_items.size();
    for (size_t i = 0; i < n; ++i) {
        float cxi = (out_items[i].x1 + out_items[i].x2) * 0.5f;
        float cyi = (out_items[i].y1 + out_items[i].y2) * 0.5f;
        float wi = std::max(out_items[i].x2 - out_items[i].x1, 20.0f);
        float best_dy = 1e9f;
        int32_t prec_id = -1;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            float cxj = (out_items[j].x1 + out_items[j].x2) * 0.5f;
            float cyj = (out_items[j].y1 + out_items[j].y2) * 0.5f;
            // Same lateral corridor gate (within 1.2x vehicle width)
            if (std::fabs(cxj - cxi) > wi * 1.2f) continue;
            float dy = cyi - cyj; // vehicle ahead has smaller y (further up road)
            if (dy > 0.0f && dy < best_dy) {
                best_dy = dy;
                prec_id = out_items[j].track_id;
            }
        }
        if (prec_id != -1) {
            out_items[i].preceding_id = prec_id;
            out_items[i].space_headway_m = best_dy * cfg_.pixel_to_meter * perspective_scale(cyi);
        }
    }

    prune_events(timestamp_s);
    if ((frame_count_ & 63) == 0) {
        prune_stale_tracks(timestamp_s);
    }

    TrafficSummary summary;
    summary.vehicle_count = static_cast<int32_t>(n);
    summary.entry_count = static_cast<int32_t>(entry_events_.size());
    summary.exit_count = static_cast<int32_t>(exit_events_.size());
    summary.flow_per_min = static_cast<float>(std::max(summary.entry_count, summary.exit_count));
    summary.avg_speed_kmh = (moving_or_all > 0) ? (speed_sum / static_cast<float>(moving_or_all)) : 0.0f;
    summary.max_speed_kmh = speed_max;
    return summary;
}

} // namespace yolobase
