#include "bytetrack.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace yolobase {

// ---------------------------------------------------------------------------
// 4x4 matrix inversion (Gauss-Jordan with partial pivoting) for Kalman gain
// ---------------------------------------------------------------------------
static bool invert_4x4(const float A[4][4], float inv[4][4]) {
    float aug[4][8];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            aug[i][j] = A[i][j];
            aug[i][j + 4] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        float max_val = std::fabs(aug[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            float v = std::fabs(aug[row][col]);
            if (v > max_val) {
                max_val = v;
                pivot = row;
            }
        }
        if (max_val < 1e-10f) return false;
        if (pivot != col) {
            for (int j = 0; j < 8; ++j) std::swap(aug[col][j], aug[pivot][j]);
        }
        float diag = aug[col][col];
        for (int j = 0; j < 8; ++j) aug[col][j] /= diag;
        for (int row = 0; row < 4; ++row) {
            if (row == col) continue;
            float factor = aug[row][col];
            for (int j = 0; j < 8; ++j) aug[row][j] -= factor * aug[col][j];
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            inv[i][j] = aug[i][j + 4];
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// BoxKalmanFilter
// ---------------------------------------------------------------------------
BoxKalmanFilter::BoxKalmanFilter() = default;

void BoxKalmanFilter::initiate(const Vec4& meas, Vec8& mean, Mat8& cov) const {
    mean = {meas[0], meas[1], meas[2], meas[3], 0.0f, 0.0f, 0.0f, 0.0f};
    float h = std::max(meas[3], 1.0f);
    std::array<float, 8> std_dev = {
        2.0f * std_weight_pos_ * h,
        2.0f * std_weight_pos_ * h,
        1e-2f,
        2.0f * std_weight_pos_ * h,
        10.0f * std_weight_vel_ * h,
        10.0f * std_weight_vel_ * h,
        1e-5f,
        10.0f * std_weight_vel_ * h,
    };
    for (int i = 0; i < 8; ++i) {
        cov[i].fill(0.0f);
        cov[i][i] = std_dev[i] * std_dev[i];
    }
}

void BoxKalmanFilter::predict(Vec8& mean, Mat8& cov) const {
    // Motion model: x' = x + vx, y' = y + vy, a' = a + va, h' = h + vh
    for (int i = 0; i < 4; ++i) {
        mean[i] += mean[i + 4];
    }
    if (mean[3] < 1.0f) mean[3] = 1.0f;
    if (mean[2] < 0.05f) mean[2] = 0.05f;

    // F * P * F^T where F = [I, I; 0, I]
    // Block expansion:
    //   P00' = P00 + P01 + P10 + P11
    //   P01' = P01 + P11
    //   P10' = P10 + P11
    //   P11' = P11
    Mat8 next_cov{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            next_cov[i][j] = cov[i][j] + cov[i][j + 4] + cov[i + 4][j] + cov[i + 4][j + 4];
            next_cov[i][j + 4] = cov[i][j + 4] + cov[i + 4][j + 4];
            next_cov[i + 4][j] = cov[i + 4][j] + cov[i + 4][j + 4];
            next_cov[i + 4][j + 4] = cov[i + 4][j + 4];
        }
    }

    float h = std::max(mean[3], 1.0f);
    std::array<float, 8> q_std = {
        std_weight_pos_ * h,
        std_weight_pos_ * h,
        1e-2f,
        std_weight_pos_ * h,
        std_weight_vel_ * h,
        std_weight_vel_ * h,
        1e-5f,
        std_weight_vel_ * h,
    };
    for (int i = 0; i < 8; ++i) {
        next_cov[i][i] += q_std[i] * q_std[i];
    }
    cov = next_cov;
}

void BoxKalmanFilter::update(Vec8& mean, Mat8& cov, const Vec4& meas) const {
    // Observation matrix H = [I_4, 0_4]
    float h = std::max(mean[3], 1.0f);
    std::array<float, 4> r_std = {
        std_weight_pos_ * h,
        std_weight_pos_ * h,
        1e-1f,
        std_weight_pos_ * h,
    };

    // S = H * P * H^T + R = P00 + R
    float S[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            S[i][j] = cov[i][j];
        }
        S[i][i] += r_std[i] * r_std[i];
    }

    float S_inv[4][4];
    if (!invert_4x4(S, S_inv)) {
        // Fallback: direct measurement snap
        for (int i = 0; i < 4; ++i) mean[i] = meas[i];
        return;
    }

    // Kalman gain K = P * H^T * S^-1  (8 x 4)
    float K[8][4];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += cov[i][k] * S_inv[k][j];
            }
            K[i][j] = sum;
        }
    }

    // Innovation y = meas - H * mean
    float innov[4];
    for (int i = 0; i < 4; ++i) innov[i] = meas[i] - mean[i];

    for (int i = 0; i < 8; ++i) {
        float delta = 0.0f;
        for (int j = 0; j < 4; ++j) delta += K[i][j] * innov[j];
        mean[i] += delta;
    }
    if (mean[3] < 1.0f) mean[3] = 1.0f;
    if (mean[2] < 0.05f) mean[2] = 0.05f;

    // P' = P - K * S * K^T = P - K * (H * P)
    Mat8 next_cov = cov;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float sub = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sub += K[i][k] * cov[k][j];
            }
            next_cov[i][j] -= sub;
        }
    }
    cov = next_cov;
}

// ---------------------------------------------------------------------------
// STrack helpers
// ---------------------------------------------------------------------------
std::array<float, 4> NativeByteTracker::STrack::tlbr_to_tlwh(float x1, float y1, float x2, float y2) {
    return {x1, y1, std::max(1.0f, x2 - x1), std::max(1.0f, y2 - y1)};
}

BoxKalmanFilter::Vec4 NativeByteTracker::STrack::tlwh_to_xyah(const std::array<float, 4>& tlwh) {
    float cx = tlwh[0] + tlwh[2] * 0.5f;
    float cy = tlwh[1] + tlwh[3] * 0.5f;
    float h = std::max(tlwh[3], 1.0f);
    float a = std::max(tlwh[2], 1.0f) / h;
    return {cx, cy, a, h};
}

std::array<float, 4> NativeByteTracker::STrack::current_tlbr() const {
    if (is_activated || state == TrackState::Tracked || state == TrackState::Lost) {
        float h = std::max(mean[3], 1.0f);
        float w = std::max(mean[2] * h, 1.0f);
        float x1 = mean[0] - w * 0.5f;
        float y1 = mean[1] - h * 0.5f;
        return {x1, y1, x1 + w, y1 + h};
    }
    return {tlwh[0], tlwh[1], tlwh[0] + tlwh[2], tlwh[1] + tlwh[3]};
}

void NativeByteTracker::STrack::init_class(int32_t det_cls, float det_score) {
    class_votes.fill(0.0f);
    class_id = det_cls;
    if (det_cls >= 0 && det_cls < kMaxVotedClasses) {
        float s = std::clamp(det_score, 0.05f, 1.0f);
        class_votes[static_cast<size_t>(det_cls)] = s * s;
    }
}

void NativeByteTracker::STrack::update_class(int32_t det_cls, float det_score, float weight_scale) {
    if (det_cls < 0 || det_cls >= kMaxVotedClasses) {
        if (weight_scale >= 1.0f && det_score >= 0.65f) {
            class_id = det_cls;
        }
        return;
    }
    // Gentle exponential decay (~25-frame effective horizon) so genuine close-up views can correct
    // early far-field mistakes while single/brief noisy detections can never flip a locked track.
    for (float& v : class_votes) {
        v *= 0.96f;
    }
    float s = std::clamp(det_score, 0.05f, 1.0f);
    class_votes[static_cast<size_t>(det_cls)] += (s * s) * weight_scale;

    int32_t best_cls = class_id;
    float best_vote = -1.0f;
    for (int i = 0; i < kMaxVotedClasses; ++i) {
        if (class_votes[static_cast<size_t>(i)] > best_vote) {
            best_vote = class_votes[static_cast<size_t>(i)];
            best_cls = i;
        }
    }
    if (class_id < 0 || class_id >= kMaxVotedClasses) {
        class_id = best_cls;
        return;
    }
    float cur_vote = class_votes[static_cast<size_t>(class_id)];
    // Hysteresis margin: require 35% lead + 0.25 evidence advantage before switching class!
    if (best_cls != class_id && best_vote > cur_vote * 1.35f + 0.25f) {
        class_id = best_cls;
    }
}

float NativeByteTracker::compute_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    float ix1 = std::max(a[0], b[0]);
    float iy1 = std::max(a[1], b[1]);
    float ix2 = std::min(a[2], b[2]);
    float iy2 = std::min(a[3], b[3]);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    return inter / (area_a + area_b - inter + 1e-6f);
}

// ---------------------------------------------------------------------------
// Exact Hungarian Algorithm (O(N^3)) for rectangular cost matrices
// ---------------------------------------------------------------------------
void NativeByteTracker::linear_assignment(
    const std::vector<std::vector<float>>& cost_matrix,
    int n_rows,
    int n_cols,
    float thresh,
    std::vector<std::pair<int, int>>& matches,
    std::vector<int>& unmatched_a,
    std::vector<int>& unmatched_b) {

    matches.clear();
    unmatched_a.clear();
    unmatched_b.clear();

    if (n_rows == 0 || n_cols == 0) {
        for (int i = 0; i < n_rows; ++i) unmatched_a.push_back(i);
        for (int j = 0; j < n_cols; ++j) unmatched_b.push_back(j);
        return;
    }

    // Pad to square matrix (n x n) with dummy cost = thresh + 1.0
    const int n = std::max(n_rows, n_cols);
    const double BIG = 1e6;
    const double pad_cost = static_cast<double>(thresh) + 1.0;

    std::vector<std::vector<double>> a(n + 1, std::vector<double>(n + 1, pad_cost));
    for (int i = 0; i < n_rows; ++i) {
        for (int j = 0; j < n_cols; ++j) {
            a[i + 1][j + 1] = static_cast<double>(cost_matrix[i][j]);
        }
    }

    // Standard 1-indexed Hungarian algorithm (Jonker/Kuhn-Munkres potential form)
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, BIG);
        std::vector<bool> used(n + 1, false);
        do {
            used[j0] = true;
            int i0 = p[j0];
            double delta = BIG;
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (!used[j]) {
                    double cur = a[i0][j] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    // Extract assignments row -> col
    std::vector<int> row_match(n_rows, -1);
    std::vector<bool> col_matched(n_cols, false);
    for (int j = 1; j <= n; ++j) {
        int i = p[j] - 1;
        int col = j - 1;
        if (i >= 0 && i < n_rows && col >= 0 && col < n_cols) {
            if (cost_matrix[i][col] <= thresh) {
                row_match[i] = col;
                col_matched[col] = true;
                matches.emplace_back(i, col);
            }
        }
    }
    for (int i = 0; i < n_rows; ++i) {
        if (row_match[i] == -1) unmatched_a.push_back(i);
    }
    for (int j = 0; j < n_cols; ++j) {
        if (!col_matched[j]) unmatched_b.push_back(j);
    }
}

// ---------------------------------------------------------------------------
// NativeByteTracker
// ---------------------------------------------------------------------------
NativeByteTracker::NativeByteTracker(float track_high_thresh,
                                     float track_low_thresh,
                                     float new_track_thresh,
                                     int track_buffer,
                                     float match_thresh)
    : track_high_thresh_(track_high_thresh),
      track_low_thresh_(track_low_thresh),
      new_track_thresh_(new_track_thresh),
      max_time_lost_(std::max(1, track_buffer)),
      match_thresh_(match_thresh) {}

void NativeByteTracker::reset() {
    frame_id_ = 0;
    next_id_ = 1;
    tracked_stracks_.clear();
    lost_stracks_.clear();
}

std::vector<TrackOutput> NativeByteTracker::update(const DetBox* dets, int n_dets) {
    ++frame_id_;

    // 1. Split detections into high-score and low-score pools
    std::vector<DetBox> high_dets;
    std::vector<DetBox> low_dets;
    high_dets.reserve(static_cast<size_t>(n_dets));
    for (int i = 0; i < n_dets; ++i) {
        const auto& d = dets[i];
        if (d.score >= track_high_thresh_) {
            high_dets.push_back(d);
        } else if (d.score >= track_low_thresh_) {
            low_dets.push_back(d);
        }
    }

    // 2. Partition existing tracked_stracks_ into confirmed and unconfirmed
    std::vector<STrack> unconfirmed;
    std::vector<STrack> confirmed;
    for (auto& t : tracked_stracks_) {
        if (!t.is_activated) unconfirmed.push_back(std::move(t));
        else confirmed.push_back(std::move(t));
    }
    tracked_stracks_.clear();

    // Combine confirmed + lost as the Stage-1 matching pool
    std::vector<STrack> strack_pool;
    strack_pool.reserve(confirmed.size() + lost_stracks_.size());
    std::unordered_set<int32_t> seen_ids;
    for (auto& t : confirmed) {
        seen_ids.insert(t.track_id);
        strack_pool.push_back(std::move(t));
    }
    for (auto& t : lost_stracks_) {
        if (!seen_ids.count(t.track_id)) {
            strack_pool.push_back(std::move(t));
        }
    }
    lost_stracks_.clear();

    // Kalman predict all pool tracks + unconfirmed tracks
    for (auto& t : strack_pool) {
        if (t.state != TrackState::Tracked) {
            t.mean[7] = 0.0f; // damp height velocity for lost tracks (ByteTrack standard)
        }
        kf_.predict(t.mean, t.cov);
    }
    for (auto& t : unconfirmed) {
        kf_.predict(t.mean, t.cov);
    }

    auto build_iou_cost = [](const std::vector<STrack>& tracks, const std::vector<DetBox>& boxes, bool fuse_score) {
        std::vector<std::vector<float>> cost(tracks.size(), std::vector<float>(boxes.size(), 1.0f));
        for (size_t i = 0; i < tracks.size(); ++i) {
            auto tb = tracks[i].current_tlbr();
            for (size_t j = 0; j < boxes.size(); ++j) {
                std::array<float, 4> db = {boxes[j].x1, boxes[j].y1, boxes[j].x2, boxes[j].y2};
                float iou = compute_iou(tb, db);
                if (fuse_score) iou *= boxes[j].score;
                cost[i][j] = 1.0f - iou;
            }
        }
        return cost;
    };

    // 3. Stage 1: Match strack_pool with high_dets
    std::vector<std::pair<int, int>> matches;
    std::vector<int> u_track, u_det;
    auto cost1 = build_iou_cost(strack_pool, high_dets, true);
    linear_assignment(cost1, static_cast<int>(strack_pool.size()), static_cast<int>(high_dets.size()),
                      match_thresh_, matches, u_track, u_det);

    std::vector<STrack> activated;
    std::vector<STrack> refind;
    std::vector<STrack> lost;

    for (auto& [ti, di] : matches) {
        STrack& trk = strack_pool[ti];
        const DetBox& det = high_dets[di];
        auto tlwh = STrack::tlbr_to_tlwh(det.x1, det.y1, det.x2, det.y2);
        kf_.update(trk.mean, trk.cov, STrack::tlwh_to_xyah(tlwh));
        trk.tlwh = tlwh;
        trk.score = det.score;
        trk.update_class(det.class_id, det.score, 1.0f);
        trk.frame_id = frame_id_;
        trk.is_activated = true;
        if (trk.state == TrackState::Tracked) {
            trk.tracklet_len += 1;
            activated.push_back(std::move(trk));
        } else {
            trk.state = TrackState::Tracked;
            trk.tracklet_len = 0;
            refind.push_back(std::move(trk));
        }
    }

    // 4. Stage 2: Match remaining *currently tracked* tracks with low_dets (ByteTrack core!)
    std::vector<STrack> r_tracked;
    for (int ti : u_track) {
        if (strack_pool[ti].state == TrackState::Tracked) {
            r_tracked.push_back(std::move(strack_pool[ti]));
        } else {
            // Still lost
            lost.push_back(std::move(strack_pool[ti]));
        }
    }

    std::vector<std::pair<int, int>> matches2;
    std::vector<int> u_track2, u_det_low;
    auto cost2 = build_iou_cost(r_tracked, low_dets, false);
    linear_assignment(cost2, static_cast<int>(r_tracked.size()), static_cast<int>(low_dets.size()),
                      0.5f, matches2, u_track2, u_det_low);

    for (auto& [ti, di] : matches2) {
        STrack& trk = r_tracked[ti];
        const DetBox& det = low_dets[di];
        auto tlwh = STrack::tlbr_to_tlwh(det.x1, det.y1, det.x2, det.y2);
        kf_.update(trk.mean, trk.cov, STrack::tlwh_to_xyah(tlwh));
        trk.tlwh = tlwh;
        trk.score = det.score;
        // Stage-2 low-confidence recovery boxes carry 0.25x class weight so occlusions never flip labels
        trk.update_class(det.class_id, det.score, 0.25f);
        trk.frame_id = frame_id_;
        trk.is_activated = true;
        trk.state = TrackState::Tracked;
        trk.tracklet_len += 1;
        activated.push_back(std::move(trk));
    }

    for (int ti : u_track2) {
        STrack& trk = r_tracked[ti];
        trk.state = TrackState::Lost;
        lost.push_back(std::move(trk));
    }

    // 5. Stage 3: Match remaining high_dets with unconfirmed tracks
    std::vector<DetBox> rem_high;
    rem_high.reserve(u_det.size());
    for (int di : u_det) rem_high.push_back(high_dets[di]);

    std::vector<std::pair<int, int>> matches3;
    std::vector<int> u_unconf, u_rem_high;
    auto cost3 = build_iou_cost(unconfirmed, rem_high, true);
    linear_assignment(cost3, static_cast<int>(unconfirmed.size()), static_cast<int>(rem_high.size()),
                      0.7f, matches3, u_unconf, u_rem_high);

    for (auto& [ti, di] : matches3) {
        STrack& trk = unconfirmed[ti];
        const DetBox& det = rem_high[di];
        auto tlwh = STrack::tlbr_to_tlwh(det.x1, det.y1, det.x2, det.y2);
        kf_.update(trk.mean, trk.cov, STrack::tlwh_to_xyah(tlwh));
        trk.tlwh = tlwh;
        trk.score = det.score;
        trk.update_class(det.class_id, det.score, 1.0f);
        trk.frame_id = frame_id_;
        trk.is_activated = true;
        trk.state = TrackState::Tracked;
        trk.tracklet_len += 1;
        activated.push_back(std::move(trk));
    }

    // 6. Initialize new tracks for remaining high-confidence detections
    for (int di : u_rem_high) {
        const DetBox& det = rem_high[di];
        if (det.score < new_track_thresh_) continue;
        STrack trk;
        trk.track_id = next_id_++;
        trk.tlwh = STrack::tlbr_to_tlwh(det.x1, det.y1, det.x2, det.y2);
        kf_.initiate(STrack::tlwh_to_xyah(trk.tlwh), trk.mean, trk.cov);
        trk.score = det.score;
        trk.init_class(det.class_id, det.score);
        trk.frame_id = frame_id_;
        trk.start_frame = frame_id_;
        trk.tracklet_len = 0;
        trk.state = TrackState::Tracked;
        // Activate immediately on frame 1 or after 1 confirmation frame
        trk.is_activated = (frame_id_ == 1);
        activated.push_back(std::move(trk));
    }

    // 7. Prune expired lost tracks
    for (auto& t : lost) {
        if (frame_id_ - t.frame_id <= max_time_lost_) {
            lost_stracks_.push_back(std::move(t));
        }
    }

    // Rebuild tracked_stracks_
    tracked_stracks_.reserve(activated.size() + refind.size());
    for (auto& t : activated) tracked_stracks_.push_back(std::move(t));
    for (auto& t : refind) tracked_stracks_.push_back(std::move(t));

    // Output all active confirmed tracks (plus frame-1 initialized tracks)
    std::vector<TrackOutput> outputs;
    outputs.reserve(tracked_stracks_.size());
    for (const auto& t : tracked_stracks_) {
        if (!t.is_activated) continue;
        auto b = t.current_tlbr();
        outputs.push_back({t.track_id, b[0], b[1], b[2], b[3], t.score, t.class_id});
    }
    return outputs;
}

std::vector<TrackOutput> NativeByteTracker::predict_only() {
    ++frame_id_;
    std::vector<TrackOutput> outputs;
    outputs.reserve(tracked_stracks_.size());
    for (auto& t : tracked_stracks_) {
        kf_.predict(t.mean, t.cov);
        t.frame_id = frame_id_;
        if (!t.is_activated) continue;
        auto b = t.current_tlbr();
        outputs.push_back({t.track_id, b[0], b[1], b[2], b[3], t.score, t.class_id});
    }
    for (auto& t : lost_stracks_) {
        t.mean[7] = 0.0f;
        kf_.predict(t.mean, t.cov);
    }
    return outputs;
}

} // namespace yolobase
