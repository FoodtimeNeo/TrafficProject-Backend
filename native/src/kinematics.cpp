#include "kinematics.hpp"

#include <algorithm>
#include <cmath>

namespace yolobase {

namespace {
constexpr float kMaxSpeedKmh = 200.0f;
constexpr float kSigRefM = 0.12f;
constexpr float kTauMult = 1.2f;
constexpr float kStaticPxThresh = 2.5f;
constexpr float kStaticPxMaxKmh = 8.0f;
constexpr float kUncalibVertBoost = 2.2f;
constexpr int kHuberIters = 2;
} // namespace

NativeKinematics::NativeKinematics(const KinematicsConfig& cfg) : cfg_(cfg) {
    set_frame_size(cfg_.frame_w, cfg_.frame_h);
    w_base_buf_.reserve(128);
    w_cur_buf_.reserve(128);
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

void NativeKinematics::clear_bev_matrix() {
    has_bev_ = false;
}

void NativeKinematics::set_vp_y(float vp_y) {
    vp_y_ = vp_y;
    has_vp_ = true;
}

void NativeKinematics::set_anchor_y_ratio(float ratio) {
    cfg_.anchor_y_ratio = std::clamp(ratio, 0.0f, 1.0f);
}

void NativeKinematics::reset() {
    states_.clear();
    entry_events_.clear();
    exit_events_.clear();
    frame_count_ = 0;
}

void NativeKinematics::to_ground_and_sigma(float px, float py, float& gx, float& gz, float& sig_m) const {
    const double h00 = bev_[0], h01 = bev_[1], h02 = bev_[2];
    const double h10 = bev_[3], h11 = bev_[4], h12 = bev_[5];
    const double h20 = bev_[6], h21 = bev_[7], h22 = bev_[8];

    const double nx = h00 * px + h01 * py + h02;
    const double nz = h10 * px + h11 * py + h12;
    double w = h20 * px + h21 * py + h22;
    if (std::fabs(w) < 1e-6) {
        w = (w >= 0.0) ? 1e-6 : -1e-6;
    }
    const double inv_w = 1.0 / w;
    const double x = nx * inv_w;
    const double z = nz * inv_w;

    // Exact 2x2 Jacobian J = d(X, Z) / d(px, py)
    const double j00 = (h00 - x * h20) * inv_w;
    const double j01 = (h01 - x * h21) * inv_w;
    const double j10 = (h10 - z * h20) * inv_w;
    const double j11 = (h11 - z * h21) * inv_w;
    const double frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;

    gx = static_cast<float>(x);
    gz = static_cast<float>(z);
    sig_m = std::max(0.02f, cfg_.pixel_noise_px * static_cast<float>(std::sqrt(0.5 * frob2)));
}

float NativeKinematics::perspective_scale(float cy) const {
    if (has_vp_ && cy > vp_y_ + 5.0f) {
        float denom = std::max(cy - vp_y_, 10.0f);
        float s = 1.4f * (static_cast<float>(cfg_.frame_h) - vp_y_) / denom;
        return std::clamp(s, 0.5f, 8.0f);
    }
    // Physically valid uncalibrated fallback: smaller cy (farther) -> larger meter/pixel
    float ratio = cy / static_cast<float>(cfg_.frame_h);
    return std::clamp(0.55f / std::max(ratio - 0.12f, 0.08f), 0.35f, 6.0f);
}

float NativeKinematics::adaptive_window_s(float sig_m) const {
    float ratio = std::max(sig_m / kSigRefM, 0.1f);
    float w = cfg_.min_window_s * std::pow(ratio, 0.45f);
    return std::clamp(w, cfg_.min_window_s, cfg_.max_window_s);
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

    // Cache ground positions & velocity vectors for BEV headway computation
    std::vector<std::array<float, 4>> item_ground; // {gx, gz, vx_mps, vz_mps}
    if (has_bev_) {
        item_ground.reserve(tracks.size());
    }

    const double max_hist_s = static_cast<double>(cfg_.max_window_s) + 0.15;

    // 1. Update per-track speed, acceleration, and zone crossing
    for (const auto& t : tracks) {
        const float cx = (t.x1 + t.x2) * 0.5f;
        const float cy_mid = (t.y1 + t.y2) * 0.5f;
        const float bw = std::max(t.x2 - t.x1, 6.0f);
        const float bh = std::max(t.y2 - t.y1, 6.0f);
        const float anchor_y = t.y1 + cfg_.anchor_y_ratio * bh;
        const float sz_px = std::sqrt(bw * bh);

        float gx = cx;
        float gz = anchor_y;
        float sig_m = 0.10f;
        if (has_bev_) {
            to_ground_and_sigma(cx, anchor_y, gx, gz, sig_m);
        }

        auto [it, inserted] = states_.try_emplace(t.track_id);
        TrackState& st = it->second;

        if (inserted) {
            st.speed_kmh = cfg_.cold_start_kmh;
            st.prev_vel_mps = cfg_.cold_start_kmh / 3.6f;
            st.prev_vel_t = timestamp_s;
            st.last_moved_t = timestamp_s;
            st.prev_cx = cx;
            st.sz_ema_px = sz_px;
            st.inside_zone = (cx > zx1_ && cx < zx2_ && cy_mid > zy1_ && cy_mid < zy2_);
        } else {
            st.sz_ema_px = st.sz_ema_px * 0.85f + sz_px * 0.15f;
        }

        int32_t section_id = (cx < st.prev_cx) ? 1 : 0;
        st.prev_cx = cx;
        st.last_seen_t = timestamp_s;

        st.traj.push_back({gx, gz, cx, anchor_y, sig_m, timestamp_s});
        const double traj_cutoff = timestamp_s - max_hist_s;
        while (st.traj.size() > 3 && st.traj.front().t < traj_cutoff) {
            st.traj.pop_front();
        }

        float vel_kmh = st.speed_kmh;
        if (st.traj.size() >= 2) {
            if (has_bev_) {
                // Range-adaptive sliding-window Huber-IRLS regression in BEV ground meters
                const float w_adapt = adaptive_window_s(sig_m);
                const double win_cutoff = timestamp_s - static_cast<double>(w_adapt);

                size_t start_idx = 0;
                const size_t total_n = st.traj.size();
                while (start_idx + 2 < total_n && st.traj[start_idx].t < win_cutoff) {
                    ++start_idx;
                }
                const size_t n = total_n - start_idx;
                const double t_last = st.traj.back().t;
                const double dt_span = t_last - st.traj[start_idx].t;

                if (n >= 2 && dt_span >= 0.08) {
                    w_base_buf_.resize(n);
                    w_cur_buf_.resize(n);
                    const double inv_tau = 1.0 / std::max(static_cast<double>(w_adapt * kTauMult), 0.1);
                    for (size_t k = 0; k < n; ++k) {
                        double w_t = std::exp(-(t_last - st.traj[start_idx + k].t) * inv_tau);
                        w_base_buf_[k] = w_t;
                        w_cur_buf_[k] = w_t;
                    }

                    double vx = 0.0;
                    double vz = 0.0;
                    const int iters = (n >= 4) ? (1 + kHuberIters) : 1;
                    for (int iter = 0; iter < iters; ++iter) {
                        double w_sum = 0.0;
                        double t_bar = 0.0;
                        double x_bar = 0.0;
                        double z_bar = 0.0;
                        for (size_t k = 0; k < n; ++k) {
                            const auto& p = st.traj[start_idx + k];
                            const double wk = w_cur_buf_[k];
                            w_sum += wk;
                            t_bar += wk * p.t;
                            x_bar += wk * static_cast<double>(p.gx);
                            z_bar += wk * static_cast<double>(p.gz);
                        }
                        if (w_sum <= 1e-12) break;
                        t_bar /= w_sum;
                        x_bar /= w_sum;
                        z_bar /= w_sum;

                        double denom = 0.0;
                        double num_x = 0.0;
                        double num_z = 0.0;
                        for (size_t k = 0; k < n; ++k) {
                            const auto& p = st.traj[start_idx + k];
                            const double wk = w_cur_buf_[k];
                            const double dt = p.t - t_bar;
                            denom += wk * dt * dt;
                            num_x += wk * dt * (static_cast<double>(p.gx) - x_bar);
                            num_z += wk * dt * (static_cast<double>(p.gz) - z_bar);
                        }
                        if (denom <= 1e-8) break;
                        vx = num_x / denom;
                        vz = num_z / denom;

                        if (iter + 1 < iters) {
                            const double h_delta = static_cast<double>(cfg_.huber_delta);
                            for (size_t k = 0; k < n; ++k) {
                                const auto& p = st.traj[start_idx + k];
                                const double dt = p.t - t_bar;
                                const double rx = static_cast<double>(p.gx) - (x_bar + vx * dt);
                                const double rz = static_cast<double>(p.gz) - (z_bar + vz * dt);
                                const double sig = std::max(static_cast<double>(p.sig_m), 0.05);
                                const double r_norm = std::hypot(rx, rz) / sig;
                                const double h_scale = (r_norm > h_delta) ? (h_delta / r_norm) : 1.0;
                                w_cur_buf_[k] = w_base_buf_[k] * h_scale;
                            }
                        }
                    }

                    float raw_kmh = std::clamp(static_cast<float>(std::hypot(vx, vz) * 3.6), 0.0f, kMaxSpeedKmh);
                    const auto& p0 = st.traj[start_idx];
                    const auto& p1 = st.traj.back();
                    const float dpx_net = std::hypot(p1.px - p0.px, p1.py - p0.py);

                    if (raw_kmh < cfg_.static_speed_threshold_kmh ||
                        (dt_span >= 0.45 && dpx_net < kStaticPxThresh && raw_kmh < kStaticPxMaxKmh)) {
                        raw_kmh = 0.0f;
                        vx = 0.0;
                        vz = 0.0;
                    } else {
                        st.last_moved_t = timestamp_s;
                    }

                    if ((timestamp_s - st.last_moved_t) > static_cast<double>(cfg_.static_timeout_seconds) &&
                        raw_kmh < cfg_.static_speed_threshold_kmh) {
                        vel_kmh = 0.0f;
                        vx = 0.0;
                        vz = 0.0;
                    } else if (!st.has_valid_speed) {
                        vel_kmh = raw_kmh;
                        st.has_valid_speed = true;
                    } else {
                        const float alpha_ema = (std::fabs(raw_kmh - st.speed_kmh) < 25.0f) ? 0.80f : 0.90f;
                        vel_kmh = st.speed_kmh * (1.0f - alpha_ema) + raw_kmh * alpha_ema;
                    }
                    st.vx_mps = static_cast<float>(vx);
                    st.vz_mps = static_cast<float>(vz);
                }
            } else {
                // Uncalibrated fallback: sliding WLS over 1.0s window with VP or bbox-size physical prior
                const double win_cutoff = timestamp_s - 1.0;
                size_t start_idx = 0;
                const size_t total_n = st.traj.size();
                while (start_idx + 2 < total_n && st.traj[start_idx].t < win_cutoff) {
                    ++start_idx;
                }
                const size_t n = total_n - start_idx;
                const double dt_span = st.traj.back().t - st.traj[start_idx].t;

                if (n >= 2 && dt_span >= 0.08) {
                    double t_bar = 0.0, x_bar = 0.0, y_bar = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        const auto& p = st.traj[start_idx + k];
                        t_bar += p.t;
                        x_bar += static_cast<double>(p.px);
                        y_bar += static_cast<double>(p.py);
                    }
                    const double inv_n = 1.0 / static_cast<double>(n);
                    t_bar *= inv_n;
                    x_bar *= inv_n;
                    y_bar *= inv_n;

                    double denom = 0.0, num_x = 0.0, num_y = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        const auto& p = st.traj[start_idx + k];
                        const double dt = p.t - t_bar;
                        denom += dt * dt;
                        num_x += dt * (static_cast<double>(p.px) - x_bar);
                        num_y += dt * (static_cast<double>(p.py) - y_bar);
                    }

                    if (denom > 1e-8) {
                        const double vx_px = num_x / denom;
                        const double vy_px = num_y / denom;
                        double raw_mps = 0.0;
                        if (has_vp_) {
                            const float avg_y = static_cast<float>(y_bar);
                            raw_mps = std::hypot(vx_px, vy_px) * static_cast<double>(cfg_.pixel_to_meter) *
                                      static_cast<double>(perspective_scale(avg_y));
                        } else {
                            // BBox physical-size self-scale prior (invariant to camera resolution & zoom!)
                            const double v_px = std::hypot(vx_px, vy_px * static_cast<double>(kUncalibVertBoost));
                            const double m_per_px =
                                static_cast<double>(cfg_.uncalib_ref_vehicle_m) / std::max(static_cast<double>(st.sz_ema_px), 8.0);
                            raw_mps = v_px * m_per_px;
                        }

                        float raw_kmh = std::clamp(static_cast<float>(raw_mps * 3.6), 0.0f, kMaxSpeedKmh);
                        const auto& p0 = st.traj[start_idx];
                        const auto& p1 = st.traj.back();
                        const float dpx_net = std::hypot(p1.px - p0.px, p1.py - p0.py);

                        if (raw_kmh < cfg_.static_speed_threshold_kmh ||
                            (dt_span >= 0.45 && dpx_net < kStaticPxThresh && raw_kmh < kStaticPxMaxKmh)) {
                            raw_kmh = 0.0f;
                        } else {
                            st.last_moved_t = timestamp_s;
                        }

                        if (!st.has_valid_speed) {
                            vel_kmh = raw_kmh;
                            st.has_valid_speed = true;
                        } else {
                            vel_kmh = st.speed_kmh * 0.45f + raw_kmh * 0.55f;
                        }
                    }
                }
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
        bool is_in = (cx > zx1_ && cx < zx2_ && cy_mid > zy1_ && cy_mid < zy2_);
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

        if (has_bev_) {
            item_ground.push_back({gx, gz, st.vx_mps, st.vz_mps});
        }

        speed_sum += vel_kmh;
        speed_max = std::max(speed_max, vel_kmh);
        ++moving_or_all;
    }

    // 2. Preceding vehicle & space headway (meters)
    const size_t n = out_items.size();
    for (size_t i = 0; i < n; ++i) {
        if (has_bev_) {
            const float gxi = item_ground[i][0];
            const float gzi = item_ground[i][1];
            const float vxi = item_ground[i][2];
            const float vzi = item_ground[i][3];
            const float vmag = std::hypot(vxi, vzi);
            if (vmag >= 0.8f) {
                // Ground-plane heading-aligned lane corridor (works for any camera orientation!)
                const float ux = vxi / vmag;
                const float uz = vzi / vmag;
                float best_lon = 1e9f;
                int32_t prec_id = -1;
                for (size_t j = 0; j < n; ++j) {
                    if (i == j) continue;
                    const float dx = item_ground[j][0] - gxi;
                    const float dz = item_ground[j][1] - gzi;
                    const float lon = dx * ux + dz * uz;
                    if (lon <= 1.0f || lon >= best_lon) continue;
                    const float lat = std::fabs(-dx * uz + dz * ux);
                    if (lat > 2.2f) continue;
                    // Reject oncoming traffic (allow same-direction or stopped preceding vehicle)
                    const float vxj = item_ground[j][2];
                    const float vzj = item_ground[j][3];
                    const float vmag_j = std::hypot(vxj, vzj);
                    if (vmag_j >= 1.5f && (vxj * ux + vzj * uz) < 0.0f) continue;
                    best_lon = lon;
                    prec_id = out_items[j].track_id;
                }
                if (prec_id != -1) {
                    out_items[i].preceding_id = prec_id;
                    out_items[i].space_headway_m = best_lon;
                }
                continue;
            }
        }

        // Image-space lane-corridor fallback (uncalibrated or stationary vehicle)
        float cxi = (out_items[i].x1 + out_items[i].x2) * 0.5f;
        float cyi = (out_items[i].y1 + out_items[i].y2) * 0.5f;
        float wi = std::max(out_items[i].x2 - out_items[i].x1, 20.0f);
        float best_dy = 1e9f;
        int32_t prec_id = -1;
        size_t prec_idx = n;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            float cxj = (out_items[j].x1 + out_items[j].x2) * 0.5f;
            float cyj = (out_items[j].y1 + out_items[j].y2) * 0.5f;
            if (std::fabs(cxj - cxi) > wi * 1.2f) continue;
            float dy = cyi - cyj;
            if (dy > 0.0f && dy < best_dy) {
                best_dy = dy;
                prec_id = out_items[j].track_id;
                prec_idx = j;
            }
        }
        if (prec_id != -1) {
            out_items[i].preceding_id = prec_id;
            if (has_bev_ && prec_idx < n) {
                out_items[i].space_headway_m = std::hypot(
                    item_ground[prec_idx][0] - item_ground[i][0],
                    item_ground[prec_idx][1] - item_ground[i][1]);
            } else {
                out_items[i].space_headway_m = best_dy * cfg_.pixel_to_meter * perspective_scale(cyi);
            }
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
