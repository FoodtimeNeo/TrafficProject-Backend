#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "bytetrack.hpp"
#include "frame_hub.hpp"
#include "kinematics.hpp"

namespace py = pybind11;
using namespace yolobase;

namespace {

/**
 * Multi-stream batch post-processor:
 * Owns per-stream NativeByteTracker + NativeKinematics in C++ and processes an
 * entire GPU batch in ONE GIL release, returning compact NumPy arrays (zero
 * per-box Python dict allocation overhead!).
 */
class NativeStreamEngine {
public:
    NativeStreamEngine(int max_streams, int frame_w, int frame_h,
                       float high_thresh, float low_thresh, float new_thresh,
                       int track_buffer, float match_thresh,
                       float pixel_to_meter, float cold_start_kmh,
                       float static_thresh_kmh, float static_timeout_s,
                       float zone_margin, float anchor_y_ratio = 0.98f)
        : max_streams_(max_streams) {
        KinematicsConfig kcfg;
        kcfg.frame_w = frame_w;
        kcfg.frame_h = frame_h;
        kcfg.pixel_to_meter = pixel_to_meter;
        kcfg.cold_start_kmh = cold_start_kmh;
        kcfg.static_speed_threshold_kmh = static_thresh_kmh;
        kcfg.static_timeout_seconds = static_timeout_s;
        kcfg.zone_margin = zone_margin;
        kcfg.anchor_y_ratio = anchor_y_ratio;

        trackers_.reserve(static_cast<size_t>(max_streams));
        kinematics_.reserve(static_cast<size_t>(max_streams));
        for (int i = 0; i < max_streams; ++i) {
            trackers_.emplace_back(high_thresh, low_thresh, new_thresh, track_buffer, match_thresh);
            kinematics_.emplace_back(kcfg);
        }
    }

    void reset_stream(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= max_streams_) return;
        trackers_[slot_idx].reset();
        kinematics_[slot_idx].reset();
    }

    void reset_all() {
        for (int i = 0; i < max_streams_; ++i) {
            trackers_[i].reset();
            kinematics_[i].reset();
        }
    }

    void set_bev_matrix(int slot_idx, py::array_t<float, py::array::c_style | py::array::forcecast> mat) {
        if (slot_idx < 0 || slot_idx >= max_streams_) return;
        auto buf = mat.request();
        if (buf.size != 9) throw std::invalid_argument("BEV matrix must have 9 float elements");
        kinematics_[slot_idx].set_bev_matrix(static_cast<const float*>(buf.ptr));
    }

    void clear_bev_matrix(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= max_streams_) return;
        kinematics_[slot_idx].clear_bev_matrix();
    }

    void set_vp_y(int slot_idx, float vp_y) {
        if (slot_idx < 0 || slot_idx >= max_streams_) return;
        kinematics_[slot_idx].set_vp_y(vp_y);
    }

    void set_anchor_y_ratio(int slot_idx, float ratio) {
        if (slot_idx < 0 || slot_idx >= max_streams_) return;
        kinematics_[slot_idx].set_anchor_y_ratio(ratio);
    }

    /**
     * Process an entire batch of detections in ONE GIL-released C++ call.
     *
     * Inputs:
     *   slot_indices: int32 (B,)
     *   timestamps:   float64 (B,)
     *   det_offsets:  int32 (B+1,) CSR offsets into flat_dets
     *   flat_dets:    float32 (TotalDets, 6) = [x1, y1, x2, y2, score, class_id]
     *
     * Returns tuple:
     *   out_offsets:  int32 (B+1,) CSR offsets into items_f32 / items_i32
     *   items_f32:    float32 (TotalTracks, 9) = [x1, y1, x2, y2, score, speed_kmh, vel_mps, accel_mps2, headway_m]
     *   items_i32:    int32 (TotalTracks, 4)   = [track_id, class_id, section_id, preceding_id]
     *   summaries:    float32 (B, 6)           = [vehicle_count, entry_count, exit_count, flow_per_min, avg_speed, max_speed]
     */
    py::tuple process_batch(
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> slot_indices,
        py::array_t<double, py::array::c_style | py::array::forcecast> timestamps,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> det_offsets,
        py::array_t<float, py::array::c_style | py::array::forcecast> flat_dets) {
        py::array_t<uint8_t> empty_flags(0);
        return process_batch_with_flags(slot_indices, timestamps, det_offsets, flat_dets, empty_flags);
    }

    py::tuple process_batch_with_flags(
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> slot_indices,
        py::array_t<double, py::array::c_style | py::array::forcecast> timestamps,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> det_offsets,
        py::array_t<float, py::array::c_style | py::array::forcecast> flat_dets,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> predict_only_flags) {

        // Acquire all raw pointers BEFORE releasing GIL!
        auto slots_buf = slot_indices.request();
        auto ts_buf = timestamps.request();
        auto off_buf = det_offsets.request();
        auto det_buf = flat_dets.request();
        auto flg_buf = predict_only_flags.request();

        const int B = static_cast<int>(slots_buf.shape[0]);
        if (ts_buf.shape[0] != B || off_buf.shape[0] != B + 1) {
            throw std::invalid_argument("Batch array lengths mismatch");
        }
        if (det_buf.ndim != 2 || det_buf.shape[1] != 6) {
            throw std::invalid_argument("flat_dets must have shape (N, 6)");
        }
        const bool has_flags = (flg_buf.size == B);
        const uint8_t* flg_ptr = has_flags ? static_cast<const uint8_t*>(flg_buf.ptr) : nullptr;

        const int32_t* slots_ptr = static_cast<const int32_t*>(slots_buf.ptr);
        const double* ts_ptr = static_cast<const double*>(ts_buf.ptr);
        const int32_t* off_ptr = static_cast<const int32_t*>(off_buf.ptr);
        const float* det_ptr = static_cast<const float*>(det_buf.ptr);
        const int total_in = static_cast<int>(det_buf.shape[0]);

        std::vector<int32_t> out_offsets(static_cast<size_t>(B) + 1, 0);
        std::vector<KinematicItem> all_items;
        all_items.reserve(static_cast<size_t>(total_in) + static_cast<size_t>(B) * 8);
        std::vector<TrafficSummary> summaries(static_cast<size_t>(B));

        {
            py::gil_scoped_release release;

            std::vector<DetBox> det_boxes;
            std::vector<KinematicItem> cam_items;
            for (int b = 0; b < B; ++b) {
                int slot = slots_ptr[b];
                if (slot < 0 || slot >= max_streams_) {
                    out_offsets[b + 1] = static_cast<int32_t>(all_items.size());
                    continue;
                }
                std::vector<TrackOutput> tracked;
                if (has_flags && flg_ptr[b] != 0) {
                    tracked = trackers_[slot].predict_only();
                } else {
                    int start = std::clamp(off_ptr[b], 0, total_in);
                    int end = std::clamp(off_ptr[b + 1], start, total_in);
                    int cnt = end - start;

                    det_boxes.resize(static_cast<size_t>(cnt));
                    for (int i = 0; i < cnt; ++i) {
                        const float* row = det_ptr + static_cast<size_t>(start + i) * 6;
                        det_boxes[i] = {row[0], row[1], row[2], row[3], row[4], static_cast<int32_t>(row[5])};
                    }
                    tracked = trackers_[slot].update(det_boxes.data(), cnt);
                }

                summaries[b] = kinematics_[slot].update(tracked, ts_ptr[b], cam_items);
                all_items.insert(all_items.end(), cam_items.begin(), cam_items.end());
                out_offsets[b + 1] = static_cast<int32_t>(all_items.size());
            }
        }

        // Pack into compact NumPy arrays (GIL is held again)
        const py::ssize_t M = static_cast<py::ssize_t>(all_items.size());

        py::array_t<int32_t> py_offsets(static_cast<py::ssize_t>(B + 1));
        std::memcpy(py_offsets.mutable_data(), out_offsets.data(),
                    static_cast<size_t>(B + 1) * sizeof(int32_t));

        py::array_t<float> py_f32({M, static_cast<py::ssize_t>(9)});
        py::array_t<int32_t> py_i32({M, static_cast<py::ssize_t>(4)});
        float* f_dst = py_f32.mutable_data();
        int32_t* i_dst = py_i32.mutable_data();
        for (py::ssize_t k = 0; k < M; ++k) {
            const auto& it = all_items[static_cast<size_t>(k)];
            f_dst[k * 9 + 0] = it.x1;
            f_dst[k * 9 + 1] = it.y1;
            f_dst[k * 9 + 2] = it.x2;
            f_dst[k * 9 + 3] = it.y2;
            f_dst[k * 9 + 4] = it.score;
            f_dst[k * 9 + 5] = it.speed_kmh;
            f_dst[k * 9 + 6] = it.velocity_mps;
            f_dst[k * 9 + 7] = it.acceleration_mps2;
            f_dst[k * 9 + 8] = it.space_headway_m;

            i_dst[k * 4 + 0] = it.track_id;
            i_dst[k * 4 + 1] = it.class_id;
            i_dst[k * 4 + 2] = it.section_id;
            i_dst[k * 4 + 3] = it.preceding_id;
        }

        py::array_t<float> py_sum({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(6)});
        float* s_dst = py_sum.mutable_data();
        for (int b = 0; b < B; ++b) {
            s_dst[b * 6 + 0] = static_cast<float>(summaries[b].vehicle_count);
            s_dst[b * 6 + 1] = static_cast<float>(summaries[b].entry_count);
            s_dst[b * 6 + 2] = static_cast<float>(summaries[b].exit_count);
            s_dst[b * 6 + 3] = summaries[b].flow_per_min;
            s_dst[b * 6 + 4] = summaries[b].avg_speed_kmh;
            s_dst[b * 6 + 5] = summaries[b].max_speed_kmh;
        }

        return py::make_tuple(py_offsets, py_f32, py_i32, py_sum);
    }

    int total_ids_issued(int slot_idx) const {
        if (slot_idx < 0 || slot_idx >= max_streams_) return 0;
        return trackers_[slot_idx].total_ids_issued();
    }

private:
    int max_streams_;
    std::vector<NativeByteTracker> trackers_;
    std::vector<NativeKinematics> kinematics_;
};

} // namespace

PYBIND11_MODULE(yolobase_native, m) {
    m.doc() = "MSVC-compiled C++20 native acceleration core for YoLoEx";
    m.attr("__version__") = "1.0.0";
#ifdef _MSC_VER
    m.attr("COMPILER") = "MSVC";
    m.attr("MSVC_VER") = _MSC_VER;
#else
    m.attr("COMPILER") = "OTHER";
#endif

    // 1. NativeFrameHub
    py::class_<NativeFrameHub>(m, "NativeFrameHub")
        .def(py::init<int, int, int, int>(),
             py::arg("max_streams"), py::arg("height"), py::arg("width"), py::arg("channels") = 3)
        .def("push_frame",
             [](NativeFrameHub& self, int slot_idx,
                py::array_t<uint8_t, py::array::c_style | py::array::forcecast> frame,
                int64_t frame_id, double timestamp) {
                 auto buf = frame.request();
                 const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
                 size_t nbytes = static_cast<size_t>(buf.size);
                 py::gil_scoped_release release;
                 self.push_frame_raw(slot_idx, ptr, nbytes, frame_id, timestamp);
             },
             py::arg("slot_idx"), py::arg("frame"), py::arg("frame_id"), py::arg("timestamp"))
        .def("pack_batch",
             [](NativeFrameHub& self,
                py::array_t<uint8_t, py::array::c_style> dst_batch,
                int max_batch, bool only_updated) {
                 auto buf = dst_batch.request(true);
                 uint8_t* dst = static_cast<uint8_t*>(buf.ptr);
                 size_t required = static_cast<size_t>(max_batch) * self.frame_bytes();
                 if (static_cast<size_t>(buf.size) < required) {
                     throw std::invalid_argument("dst_batch buffer too small for max_batch");
                 }
                 std::vector<BatchSlotMeta> meta;
                 {
                     py::gil_scoped_release release;
                     meta = self.pack_batch_raw(dst, max_batch, only_updated);
                 }
                 py::ssize_t n = static_cast<py::ssize_t>(meta.size());
                 py::array_t<int32_t> slots(n);
                 py::array_t<int64_t> fids(n);
                 py::array_t<double> ts(n);
                 for (py::ssize_t i = 0; i < n; ++i) {
                     slots.mutable_at(i) = meta[i].slot_index;
                     fids.mutable_at(i) = meta[i].frame_id;
                     ts.mutable_at(i) = meta[i].timestamp;
                 }
                 return py::make_tuple(static_cast<int>(n), slots, fids, ts);
             },
             py::arg("dst_batch"), py::arg("max_batch"), py::arg("only_updated") = true)
        .def("pack_batch_selected",
             [](NativeFrameHub& self,
                py::array_t<uint8_t, py::array::c_style> dst_batch,
                int max_batch,
                py::array_t<uint8_t, py::array::c_style | py::array::forcecast> copy_mask,
                bool only_updated) {
                 auto buf = dst_batch.request(true);
                 auto mask_buf = copy_mask.request();
                 if (static_cast<int>(mask_buf.size) < self.max_streams()) {
                     throw std::invalid_argument("copy_mask length must be >= max_streams");
                 }
                 int max_copy = static_cast<int>(static_cast<size_t>(buf.size) / self.frame_bytes());
                 uint8_t* dst = static_cast<uint8_t*>(buf.ptr);
                 const uint8_t* mask_ptr = static_cast<const uint8_t*>(mask_buf.ptr);
                 std::vector<BatchSlotMeta> meta;
                 std::vector<uint8_t> copied_flags;
                 int copied_count = 0;
                 {
                     py::gil_scoped_release release;
                     meta = self.pack_batch_selected_raw(
                         dst, max_batch, max_copy, mask_ptr, only_updated, copied_flags, copied_count);
                 }
                 py::ssize_t n = static_cast<py::ssize_t>(meta.size());
                 py::array_t<int32_t> slots(n);
                 py::array_t<int64_t> fids(n);
                 py::array_t<double> ts(n);
                 py::array_t<uint8_t> cflags(n);
                 for (py::ssize_t i = 0; i < n; ++i) {
                     slots.mutable_at(i) = meta[i].slot_index;
                     fids.mutable_at(i) = meta[i].frame_id;
                     ts.mutable_at(i) = meta[i].timestamp;
                     cflags.mutable_at(i) = copied_flags[static_cast<size_t>(i)];
                 }
                 return py::make_tuple(static_cast<int>(n), copied_count, slots, fids, ts, cflags);
             },
             py::arg("dst_batch"), py::arg("max_batch"), py::arg("copy_mask"), py::arg("only_updated") = true)
        .def("read_latest",
             [](const NativeFrameHub& self, int slot_idx) -> py::tuple {
                 py::array_t<uint8_t> out({self.height(), self.width(), self.channels()});
                 auto buf = out.request(true);
                 uint8_t* dst = static_cast<uint8_t*>(buf.ptr);
                 double ts = 0.0;
                 int64_t fid = -1;
                 {
                     py::gil_scoped_release release;
                     fid = self.read_latest_raw(slot_idx, dst, self.frame_bytes(), &ts);
                 }
                 if (fid < 0) return py::make_tuple(py::none(), static_cast<int64_t>(-1), 0.0);
                 return py::make_tuple(out, fid, ts);
             },
             py::arg("slot_idx"))
        .def("ready_count", &NativeFrameHub::ready_count)
        .def("get_motion_scores",
             [](const NativeFrameHub& self) {
                 auto vec = self.get_motion_scores();
                 py::array_t<float> out(static_cast<py::ssize_t>(vec.size()));
                 if (!vec.empty()) {
                     std::memcpy(out.mutable_data(), vec.data(), vec.size() * sizeof(float));
                 }
                 return out;
             })
        .def("reset_slot", &NativeFrameHub::reset_slot)
        .def("reset_all", &NativeFrameHub::reset_all)
        .def_property_readonly("max_streams", &NativeFrameHub::max_streams)
        .def_property_readonly("height", &NativeFrameHub::height)
        .def_property_readonly("width", &NativeFrameHub::width);

    // 2. Standalone NativeByteTracker (for direct unit tests / single-stream use)
    py::class_<NativeByteTracker>(m, "NativeByteTracker")
        .def(py::init<float, float, float, int, float>(),
             py::arg("track_high_thresh") = 0.45f,
             py::arg("track_low_thresh") = 0.15f,
             py::arg("new_track_thresh") = 0.50f,
             py::arg("track_buffer") = 30,
             py::arg("match_thresh") = 0.80f)
        .def("update",
             [](NativeByteTracker& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> dets) {
                 auto buf = dets.request();
                 if (buf.ndim != 2 || buf.shape[1] != 6) {
                     throw std::invalid_argument("dets must have shape (N, 6)");
                 }
                 const int n = static_cast<int>(buf.shape[0]);
                 const float* ptr = static_cast<const float*>(buf.ptr);
                 std::vector<TrackOutput> out;
                 {
                     py::gil_scoped_release release;
                     std::vector<DetBox> boxes(static_cast<size_t>(n));
                     for (int i = 0; i < n; ++i) {
                         boxes[i] = {ptr[i * 6 + 0], ptr[i * 6 + 1], ptr[i * 6 + 2], ptr[i * 6 + 3],
                                     ptr[i * 6 + 4], static_cast<int32_t>(ptr[i * 6 + 5])};
                     }
                     out = self.update(boxes.data(), n);
                 }
                 py::ssize_t k = static_cast<py::ssize_t>(out.size());
                 py::array_t<float> res({k, static_cast<py::ssize_t>(7)});
                 float* dst = res.mutable_data();
                 for (py::ssize_t i = 0; i < k; ++i) {
                     dst[i * 7 + 0] = static_cast<float>(out[i].track_id);
                     dst[i * 7 + 1] = out[i].x1;
                     dst[i * 7 + 2] = out[i].y1;
                     dst[i * 7 + 3] = out[i].x2;
                     dst[i * 7 + 4] = out[i].y2;
                     dst[i * 7 + 5] = out[i].score;
                     dst[i * 7 + 6] = static_cast<float>(out[i].class_id);
                 }
                 return res;
             },
             py::arg("dets"))
        .def("predict_only",
             [](NativeByteTracker& self) {
                 std::vector<TrackOutput> out;
                 {
                     py::gil_scoped_release release;
                     out = self.predict_only();
                 }
                 py::ssize_t k = static_cast<py::ssize_t>(out.size());
                 py::array_t<float> res({k, static_cast<py::ssize_t>(7)});
                 float* dst = res.mutable_data();
                 for (py::ssize_t i = 0; i < k; ++i) {
                     dst[i * 7 + 0] = static_cast<float>(out[i].track_id);
                     dst[i * 7 + 1] = out[i].x1;
                     dst[i * 7 + 2] = out[i].y1;
                     dst[i * 7 + 3] = out[i].x2;
                     dst[i * 7 + 4] = out[i].y2;
                     dst[i * 7 + 5] = out[i].score;
                     dst[i * 7 + 6] = static_cast<float>(out[i].class_id);
                 }
                 return res;
             })
        .def("reset", &NativeByteTracker::reset)
        .def_property_readonly("frame_id", &NativeByteTracker::frame_id)
        .def_property_readonly("total_ids_issued", &NativeByteTracker::total_ids_issued);

    // 3. Multi-stream Batch Engine (ByteTrack + Kinematics in one GIL release)
    py::class_<NativeStreamEngine>(m, "NativeStreamEngine")
        .def(py::init<int, int, int, float, float, float, int, float, float, float, float, float, float, float>(),
             py::arg("max_streams"),
             py::arg("frame_w") = 640,
             py::arg("frame_h") = 480,
             py::arg("high_thresh") = 0.45f,
             py::arg("low_thresh") = 0.15f,
             py::arg("new_thresh") = 0.50f,
             py::arg("track_buffer") = 30,
             py::arg("match_thresh") = 0.80f,
             py::arg("pixel_to_meter") = 0.05f,
             py::arg("cold_start_kmh") = 0.0f,
             py::arg("static_thresh_kmh") = 2.0f,
             py::arg("static_timeout_s") = 2.0f,
             py::arg("zone_margin") = 0.15f,
             py::arg("anchor_y_ratio") = 0.98f)
        .def("process_batch", &NativeStreamEngine::process_batch,
             py::arg("slot_indices"), py::arg("timestamps"),
             py::arg("det_offsets"), py::arg("flat_dets"))
        .def("process_batch_with_flags", &NativeStreamEngine::process_batch_with_flags,
             py::arg("slot_indices"), py::arg("timestamps"),
             py::arg("det_offsets"), py::arg("flat_dets"),
             py::arg("predict_only_flags"))
        .def("set_bev_matrix", &NativeStreamEngine::set_bev_matrix)
        .def("clear_bev_matrix", &NativeStreamEngine::clear_bev_matrix)
        .def("set_vp_y", &NativeStreamEngine::set_vp_y)
        .def("set_anchor_y_ratio", &NativeStreamEngine::set_anchor_y_ratio)
        .def("reset_stream", &NativeStreamEngine::reset_stream)
        .def("reset_all", &NativeStreamEngine::reset_all)
        .def("total_ids_issued", &NativeStreamEngine::total_ids_issued);
}
