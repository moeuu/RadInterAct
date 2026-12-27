#include <embree4/rtcore.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "photon_transport.hpp"

#include <algorithm>
#include <exception>
#include <mutex>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

thread_local std::string last_embree_error;

void embree_error(void *, RTCError code, const char *message) noexcept {
  if (code != RTC_ERROR_NONE) {
    last_embree_error = message == nullptr ? "unknown" : message;
  }
}

void throw_device_error(RTCDevice device, const char *operation) {
  const RTCError code = rtcGetDeviceError(device);
  if (code != RTC_ERROR_NONE) {
    throw std::runtime_error(
        std::string(operation) + " failed with Embree error " +
        std::to_string(static_cast<int>(code)) + ": " + last_embree_error);
  }
}

void require_shape(const py::buffer_info &info, py::ssize_t columns,
                   const char *name) {
  if (info.ndim != 2 || info.shape[1] != columns) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, " +
                                std::to_string(columns) + ")");
  }
}

enum class GeometryMode { Solid, ThinSheet };

struct GeometryRecord {
  std::uint32_t material_index = 0;
  GeometryMode mode = GeometryMode::Solid;
  double thickness_m = 0.0;
  double grazing_cosine_floor = 0.05;
  RTCScene object_scene = nullptr;
  // Embree returns Ng in object space even for an instanced hit. Radiation
  // entry/exit and sheet incidence must use a world-space normal instead.
  std::array<double, 9> normal_to_world{1.0, 0.0, 0.0, 0.0, 1.0,
                                      0.0, 0.0, 0.0, 1.0};
  RTCBounds local_bounds{};
  photon::Vec translation{};
  photon::Edit world_bounds{};
  photon::NarrowPart::Axis face_bounds{};

  // A CAD exporter can bake the rotation into the vertices. In that case
  // the local AABB of a thin plate can be wide along every coordinate.
  // Store a fourth enclosing slab along its largest triangle's normal.
  void find_face_bounds(const float *points, std::size_t count, const std::uint32_t *tri,
                        std::size_t faces) {
    auto point = [&](std::size_t i) {
      return photon::Vec{points[3*i], points[3*i+1], points[3*i+2]};
    };
    double best = 0;
    photon::Vec normal{};
    for (std::size_t f = 0; f < faces; ++f) {
      const auto a = point(tri[3*f]);
      const auto n = (point(tri[3*f+1]) - a).cross(point(tri[3*f+2]) - a);
      const double area2 = n.dot(n);
      if (area2 > best) {
        best = area2;
        normal = n;
      }
    }
    if (best == 0)
      return;
    normal = normal * (1 / std::sqrt(best));
    if (std::max({std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)}) >= 1 - 1e-14)
      return; // already an axis of the box
    double low = point(0).dot(normal), high = low;
    for (std::size_t i = 1; i < count; ++i) {
      const double v = point(i).dot(normal);
      low = std::min(low, v);
      high = std::max(high, v);
    }
    face_bounds = {normal, low, high};
  }

  void update_world_bounds(const double *matrix) {
    const auto &b = local_bounds;
    auto bound = [&](int row, bool upper) {
      const auto *m = matrix + 4 * row;
      return m[3] + m[0] * ((m[0] > 0) == upper ? b.upper_x : b.lower_x) +
             m[1] * ((m[1] > 0) == upper ? b.upper_y : b.lower_y) +
             m[2] * ((m[2] > 0) == upper ? b.upper_z : b.lower_z);
    };
    world_bounds = {{bound(0, false), bound(1, false), bound(2, false)},
                    {bound(0, true), bound(1, true), bound(2, true)}};
  }

  // Rows of the inverse map are the local coordinate plane normals.
  // Normalize them to measure a world-space width even under affine scale.
  void collect_narrow(double radius, std::vector<photon::NarrowPart> &out) const {
    const auto &m = normal_to_world;
    const std::array<double, 3> lo{local_bounds.lower_x, local_bounds.lower_y, local_bounds.lower_z};
    const std::array<double, 3> hi{local_bounds.upper_x, local_bounds.upper_y, local_bounds.upper_z};
    photon::NarrowPart part;
    bool thin = false;
    auto plane = [&](int i, photon::Vec n, double a, double b) {
      const double scale = 1 / n.norm();
      n = n * scale;
      const double shift = translation.dot(n);
      part.axes[i] = {n, shift + a * scale, shift + b * scale};
      thin |= (b - a) * scale < 0.5 * radius;
    };
    for (int i = 0; i < 3; ++i)
      plane(i, {m[i], m[i+3], m[i+6]}, lo[i], hi[i]);
    const auto n = face_bounds.normal;
    if (n.dot(n) > 0) {
      auto project = [&](int i) { return m[i]*n.x + m[i+1]*n.y + m[i+2]*n.z; };
      plane(3, {project(0), project(3), project(6)}, face_bounds.lower, face_bounds.upper);
      part.axis_count = 4;
    }
    if (thin) {
      part.world_bounds = world_bounds;
      out.push_back(part);
    }
  }

  // Inverse-transform the origin with the transpose of the normal matrix.
  // A distant unmatched exit (e.g. at an open CAD seam) cannot establish
  // occupancy for an origin outside this instance.
  bool may_contain(photon::Vec origin) const {
    const auto p = origin - translation;
    const auto &m = normal_to_world;
    auto within = [&](unsigned i, float lo, float hi) {
      const double a = p.x * m[i], b = p.y * m[i + 3], c = p.z * m[i + 6];
      const double tol = 8 * std::numeric_limits<float>::epsilon() *
                         std::max(1., std::abs(a) + std::abs(b) + std::abs(c));
      return a + b + c >= lo - tol && a + b + c <= hi + tol;
    };
    return within(0, local_bounds.lower_x, local_bounds.upper_x) &&
           within(1, local_bounds.lower_y, local_bounds.upper_y) &&
           within(2, local_bounds.lower_z, local_bounds.upper_z);
  }
};

template <typename Function>
void parallel_for(std::size_t count, Function &&function, unsigned limit = 0) {
  const unsigned int available = std::max(1U, std::thread::hardware_concurrency());
  // A packet contains eight rays. Creating one thread per small packet batch
  // dominated live acquisition latency; retain substantial work per worker.
  const std::size_t worker_count =
      limit ? std::min<std::size_t>({limit, count, available})
            : std::max<std::size_t>(1, std::min<std::size_t>({available, std::size_t{16},
                                                              count / std::size_t{1024}}));
  if (worker_count == 1) {
    for (std::size_t index = 0; index < count; ++index) {
      function(index);
    }
    return;
  }
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  std::vector<std::exception_ptr> errors(worker_count);
  auto run = [&](std::size_t worker) {
    try {
      for (;;) {
        const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= count)
          break;
        function(index);
      }
    } catch (...) {
      errors[worker] = std::current_exception();
      next.store(count, std::memory_order_relaxed);
    }
  };
  // Count the caller as one worker and join any threads if creation fails.
  try {
    for (std::size_t i = 1; i < worker_count; ++i)
      workers.emplace_back(run, i);
  } catch (...) {
    next.store(count, std::memory_order_relaxed);
    for (auto &worker : workers)
      worker.join();
    throw;
  }
  run(0);
  for (auto &worker : workers) {
    worker.join();
  }
  for (auto &error : errors)
    if (error)
      std::rethrow_exception(error);
}

class EmbreeScene {
public:
  EmbreeScene() : device_(rtcNewDevice(nullptr)), scene_(nullptr) {
    if (device_ == nullptr) {
      throw std::runtime_error("failed to create Embree device");
    }
    rtcSetDeviceErrorFunction(device_, embree_error, nullptr);
    scene_ = rtcNewScene(device_);
    if (scene_ == nullptr) {
      rtcReleaseDevice(device_);
      device_ = nullptr;
      throw std::runtime_error("failed to create Embree scene");
    }
    rtcSetSceneBuildQuality(scene_, RTC_BUILD_QUALITY_MEDIUM);
    rtcSetSceneFlags(scene_, static_cast<RTCSceneFlags>(
        RTC_SCENE_FLAG_DYNAMIC | RTC_SCENE_FLAG_ROBUST |
        RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS));
  }

  ~EmbreeScene() {
    if (scene_ != nullptr) {
      rtcReleaseScene(scene_);
    }
    for (const auto &[geometry_id, record] : geometry_records_) {
      static_cast<void>(geometry_id);
      if (record.object_scene != nullptr) {
        rtcReleaseScene(record.object_scene);
      }
    }
    if (device_ != nullptr) {
      rtcReleaseDevice(device_);
    }
  }

  EmbreeScene(const EmbreeScene &) = delete;
  EmbreeScene &operator=(const EmbreeScene &) = delete;

  std::uint32_t add_triangle_mesh(
      const py::array_t<float, py::array::c_style | py::array::forcecast>
          &vertices_m,
      const py::array_t<std::uint32_t,
                        py::array::c_style | py::array::forcecast> &triangles,
      std::uint32_t material_index,
      const std::string &geometry_mode = "solid", double thickness_m = 0.0,
      double grazing_cosine_floor = 0.05) {
    const auto vertex_info = vertices_m.request();
    const auto triangle_info = triangles.request();
    require_shape(vertex_info, 3, "vertices_m");
    require_shape(triangle_info, 3, "triangles");
    if (vertex_info.shape[0] == 0 || triangle_info.shape[0] == 0) {
      throw std::invalid_argument("triangle meshes must not be empty");
    }
    GeometryMode mode;
    if (geometry_mode == "solid") {
      mode = GeometryMode::Solid;
    } else if (geometry_mode == "thin_sheet") {
      mode = GeometryMode::ThinSheet;
      if (!(thickness_m > 0.0) || !std::isfinite(thickness_m)) {
        throw std::invalid_argument(
            "thin-sheet geometry requires positive finite thickness_m");
      }
      if (!(grazing_cosine_floor > 0.0 && grazing_cosine_floor <= 1.0)) {
        throw std::invalid_argument(
            "grazing_cosine_floor must be in the interval (0, 1]");
      }
    } else {
      throw std::invalid_argument("geometry_mode must be solid or thin_sheet");
    }
    const auto *input_indices =
        static_cast<const std::uint32_t *>(triangle_info.ptr);
    for (py::ssize_t index = 0; index < triangle_info.size; ++index) {
      if (input_indices[index] >=
          static_cast<std::uint32_t>(vertex_info.shape[0])) {
        throw std::invalid_argument("triangle index is outside vertices_m");
      }
    }

    std::unique_lock lock(mutex_);
    RTCScene object_scene = rtcNewScene(device_);
    if (object_scene == nullptr) {
      throw std::runtime_error("failed to create Embree object scene");
    }
    rtcSetSceneBuildQuality(object_scene, RTC_BUILD_QUALITY_MEDIUM);
    rtcSetSceneFlags(object_scene, static_cast<RTCSceneFlags>(
        RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS));
    RTCGeometry geometry = rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_TRIANGLE);
    if (geometry == nullptr) {
      rtcReleaseScene(object_scene);
      throw std::runtime_error("failed to create Embree geometry");
    }
    rtcSetGeometryBuildQuality(geometry, RTC_BUILD_QUALITY_REFIT);
    auto *vertex_buffer = static_cast<float *>(rtcSetNewGeometryBuffer(
        geometry, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
        3 * sizeof(float), static_cast<std::size_t>(vertex_info.shape[0])));
    auto *index_buffer = static_cast<std::uint32_t *>(rtcSetNewGeometryBuffer(
        geometry, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
        3 * sizeof(std::uint32_t),
        static_cast<std::size_t>(triangle_info.shape[0])));
    if (vertex_buffer == nullptr || index_buffer == nullptr) {
      rtcReleaseGeometry(geometry);
      rtcReleaseScene(object_scene);
      throw std::runtime_error("failed to allocate Embree geometry buffers");
    }
    std::memcpy(vertex_buffer, vertex_info.ptr,
                static_cast<std::size_t>(vertex_info.size) * sizeof(float));
    std::memcpy(index_buffer, triangle_info.ptr,
                static_cast<std::size_t>(triangle_info.size) *
                    sizeof(std::uint32_t));
    rtcCommitGeometry(geometry);
    throw_device_error(device_, "rtcCommitGeometry");
    const std::uint32_t object_geometry_id =
        rtcAttachGeometry(object_scene, geometry);
    rtcReleaseGeometry(geometry);
    if (object_geometry_id == RTC_INVALID_GEOMETRY_ID) {
      rtcReleaseScene(object_scene);
      throw std::runtime_error("failed to attach Embree object geometry");
    }
    rtcCommitScene(object_scene);
    throw_device_error(device_, "rtcCommitScene(object)");

    RTCGeometry instance = rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_INSTANCE);
    if (instance == nullptr) {
      rtcReleaseScene(object_scene);
      throw std::runtime_error("failed to create Embree instance geometry");
    }
    rtcSetGeometryBuildQuality(instance, RTC_BUILD_QUALITY_REFIT);
    rtcSetGeometryInstancedScene(instance, object_scene);
    constexpr std::array<float, 16> identity = {
        1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    rtcSetGeometryTransform(instance, 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR,
                            identity.data());
    rtcCommitGeometry(instance);
    throw_device_error(device_, "rtcCommitGeometry(instance)");
    const std::uint32_t geometry_id = rtcAttachGeometry(scene_, instance);
    rtcReleaseGeometry(instance);
    if (geometry_id == RTC_INVALID_GEOMETRY_ID) {
      rtcReleaseScene(object_scene);
      throw std::runtime_error("failed to attach Embree instance");
    }
    GeometryRecord record;
    record.material_index = material_index;
    record.mode = mode;
    record.thickness_m = thickness_m;
    record.grazing_cosine_floor = grazing_cosine_floor;
    record.object_scene = object_scene;
    rtcGetSceneBounds(object_scene, &record.local_bounds);
    const auto &bounds = record.local_bounds;
    record.world_bounds = {{bounds.lower_x, bounds.lower_y, bounds.lower_z},
                           {bounds.upper_x, bounds.upper_y, bounds.upper_z}};
    if (mode == GeometryMode::Solid)
      record.find_face_bounds(static_cast<const float *>(vertex_info.ptr), vertex_info.shape[0],
                              input_indices, triangle_info.shape[0]);
    geometry_records_.emplace(geometry_id, std::move(record));
    material_count_ = std::max<std::size_t>(
        material_count_, static_cast<std::size_t>(material_index) + 1);
    committed_ = false;
    return geometry_id;
  }

  void update_instance_transform(
      std::uint32_t geometry_id,
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &transform) {
    const auto transform_info = transform.request();
    if (transform_info.ndim != 2 || transform_info.shape[0] != 4 ||
        transform_info.shape[1] != 4) {
      throw std::invalid_argument("transform must have shape (4, 4)");
    }
    const auto *matrix = static_cast<const double *>(transform_info.ptr);
    for (py::ssize_t index = 0; index < transform_info.size; ++index) {
      if (!std::isfinite(matrix[index])) {
        throw std::invalid_argument("transform must contain finite values");
      }
    }
    if (std::abs(matrix[12]) > 1.0e-12 || std::abs(matrix[13]) > 1.0e-12 ||
        std::abs(matrix[14]) > 1.0e-12 || std::abs(matrix[15] - 1.0) > 1.0e-12) {
      throw std::invalid_argument("instance transform must be affine");
    }
    const double a = matrix[0], b = matrix[1], c = matrix[2];
    const double d = matrix[4], e = matrix[5], f = matrix[6];
    const double g = matrix[8], h = matrix[9], i = matrix[10];
    std::array<double, 9> normal_to_world{
        e * i - f * h, f * g - d * i, d * h - e * g,
        c * h - b * i, a * i - c * g, b * g - a * h,
        b * f - c * e, c * d - a * f, a * e - b * d};
    const double determinant = a * normal_to_world[0] +
                               b * normal_to_world[1] +
                               c * normal_to_world[2];
    if (std::abs(determinant) <= 1.0e-18) {
      throw std::invalid_argument("instance transform must be nonsingular");
    }
    for (double &entry : normal_to_world) {
      entry /= determinant;
    }
    std::unique_lock lock(mutex_);
    auto record_iterator = geometry_records_.find(geometry_id);
    if (record_iterator == geometry_records_.end()) {
      throw std::out_of_range("unknown Embree geometry ID");
    }
    RTCGeometry geometry = rtcGetGeometry(scene_, geometry_id);
    if (geometry == nullptr) {
      throw std::runtime_error("Embree geometry is detached");
    }
    std::array<float, 16> column_major{};
    for (std::size_t row = 0; row < 4; ++row) {
      for (std::size_t column = 0; column < 4; ++column) {
        column_major[column * 4 + row] =
            static_cast<float>(matrix[row * 4 + column]);
      }
    }
    rtcSetGeometryTransform(geometry, 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR,
                            column_major.data());
    rtcCommitGeometry(geometry);
    throw_device_error(device_, "update_instance_transform");
    record_iterator->second.normal_to_world = normal_to_world;
    record_iterator->second.translation = {matrix[3], matrix[7], matrix[11]};
    record_iterator->second.update_world_bounds(matrix);
    committed_ = false;
  }

  void remove_geometry(std::uint32_t geometry_id) {
    std::unique_lock lock(mutex_);
    auto record = geometry_records_.find(geometry_id);
    if (record == geometry_records_.end()) {
      throw std::out_of_range("unknown Embree geometry ID");
    }
    rtcDetachGeometry(scene_, geometry_id);
    throw_device_error(device_, "rtcDetachGeometry");
    if (record->second.object_scene != nullptr) {
      rtcReleaseScene(record->second.object_scene);
    }
    geometry_records_.erase(record);
    committed_ = false;
  }

  void commit() {
    std::unique_lock lock(mutex_);
    rtcCommitScene(scene_);
    throw_device_error(device_, "rtcCommitScene");
    rtcGetSceneBounds(scene_, &scene_bounds_);
    committed_ = true;
    ++revision_;
  }

  [[nodiscard]] std::uint64_t revision() const {
    std::shared_lock lock(mutex_);
    return revision_;
  }

  [[nodiscard]] std::size_t geometry_count() const {
    std::shared_lock lock(mutex_);
    return geometry_records_.size();
  }

  [[nodiscard]] std::size_t material_count() const {
    std::shared_lock lock(mutex_);
    return material_count_;
  }

  py::array_t<double> trace_path_lengths(
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &origins_m,
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &targets_m) const {
    const auto input = validate_segments(origins_m, targets_m);
    std::shared_lock lock(mutex_);
    require_committed();
    const std::size_t material_count = material_count_;
    py::array_t<double> result(
        {static_cast<py::ssize_t>(input.ray_count),
         static_cast<py::ssize_t>(material_count)});
    auto result_info = result.request();
    auto *output = static_cast<double *>(result_info.ptr);
    {
      py::gil_scoped_release release;
      const std::size_t packet_count =
          (input.ray_count + packet_width_ - 1) / packet_width_;
      parallel_for(packet_count, [&](std::size_t packet_index) {
        const std::size_t first_ray = packet_index * packet_width_;
        trace_packet8(input.origins, input.targets,
                      first_ray, input.ray_count,
                      output + first_ray * material_count);
      });
      throw_device_error(device_, "rtcIntersect8");
    }
    return result;
  }

  py::array_t<double> trace_transmission(
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &origins_m,
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &targets_m,
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &attenuation_per_m) const {
    const auto input = validate_segments(origins_m, targets_m);
    std::shared_lock lock(mutex_);
    require_committed();
    const std::size_t material_count = material_count_;
    const auto attenuation_info = attenuation_per_m.request();
    if (attenuation_info.ndim != 2 || attenuation_info.shape[1] == 0 ||
        attenuation_info.shape[0] < static_cast<py::ssize_t>(material_count)) {
      throw std::invalid_argument(
          "attenuation_per_m must have shape (material, energy_bin)");
    }
    const auto energy_count =
        static_cast<std::size_t>(attenuation_info.shape[1]);
    const auto *attenuation =
        static_cast<const double *>(attenuation_info.ptr);
    py::array_t<double> result(
        {static_cast<py::ssize_t>(input.ray_count),
         static_cast<py::ssize_t>(energy_count)});
    auto result_info = result.request();
    auto *output = static_cast<double *>(result_info.ptr);
    {
      py::gil_scoped_release release;
      const std::size_t packet_count =
          (input.ray_count + packet_width_ - 1) / packet_width_;
      parallel_for(packet_count, [&](std::size_t packet_index) {
        const std::size_t first_ray = packet_index * packet_width_;
        std::vector<double> path_lengths(packet_width_ * material_count, 0.0);
        trace_packet8(input.origins, input.targets, first_ray,
                      input.ray_count, path_lengths.data(), material_count);
        const std::size_t lanes =
            std::min(packet_width_, input.ray_count - first_ray);
        for (std::size_t lane = 0; lane < lanes; ++lane) {
          for (std::size_t energy = 0; energy < energy_count; ++energy) {
            double optical_depth = 0.0;
            for (std::size_t material = 0; material < material_count;
                 ++material) {
              optical_depth +=
                  path_lengths[lane * material_count + material] *
                  attenuation[material * energy_count + energy];
            }
            output[(first_ray + lane) * energy_count + energy] =
                std::exp(-std::min(optical_depth, 700.0));
          }
        }
      });
      throw_device_error(device_, "rtcIntersect8");
    }
    return result;
  }

private:
  struct SegmentInput {
    const double *origins;
    const double *targets;
    std::size_t ray_count;
  };

  SegmentInput validate_segments(
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &origins_m,
      const py::array_t<double, py::array::c_style | py::array::forcecast>
          &targets_m) const {
    const auto origin_info = origins_m.request();
    const auto target_info = targets_m.request();
    require_shape(origin_info, 3, "origins_m");
    require_shape(target_info, 3, "targets_m");
    if (origin_info.shape[0] != target_info.shape[0]) {
      throw std::invalid_argument(
          "origins_m and targets_m must have equal rows");
    }
    return {static_cast<const double *>(origin_info.ptr),
            static_cast<const double *>(target_info.ptr),
            static_cast<std::size_t>(origin_info.shape[0])};
  }

  void require_committed() const {
    if (!committed_) {
      throw std::logic_error("commit() must be called before tracing");
    }
  }

  struct BoundaryHit {
    std::uint32_t geometry_id;
    float distance;
    float nx, ny, nz;
  };

  struct BoundaryQueryContext {
    RTCRayQueryContext context;
    std::array<std::vector<BoundaryHit>, 8> *hits;
  };

  static void collect_boundaries(const RTCFilterFunctionNArguments *args) {
    auto *query = reinterpret_cast<BoundaryQueryContext *>(args->context);
    for (unsigned int lane = 0; lane < args->N; ++lane) {
      if (args->valid[lane] == 0) {
        continue;
      }
      const unsigned int ray_id = RTCRayN_id(args->ray, args->N, lane);
      unsigned int geometry_id = RTCHitN_instID(args->hit, args->N, lane, 0);
      if (geometry_id == RTC_INVALID_GEOMETRY_ID) {
        geometry_id = args->context->instID[0];
      }
      if (geometry_id == RTC_INVALID_GEOMETRY_ID) {
        geometry_id = RTCHitN_geomID(args->hit, args->N, lane);
      }
      if (ray_id < query->hits->size()) {
        (*query->hits)[ray_id].push_back({
            geometry_id, RTCRayN_tfar(args->ray, args->N, lane),
            RTCHitN_Ng_x(args->hit, args->N, lane),
            RTCHitN_Ng_y(args->hit, args->N, lane),
            RTCHitN_Ng_z(args->hit, args->N, lane)});
      }
      // Rejecting each hit makes Embree visit every boundary. In particular,
      // a Pb exit and Fe entry at the same distance must both be retained.
      args->valid[lane] = 0;
    }
  }

  // The same instance-aware interval reconstruction drives attenuation
  // and the positions of collisions. Only sheet mode uses an equivalent
  // path length without a physical in-medium interval.
  template <class Visit>
  void intervals(std::vector<BoundaryHit> &events, photon::Vec origin, float dx, float dy,
                 float dz, float length, float epsilon, Visit visit) const {
    std::sort(events.begin(), events.end(), [](const BoundaryHit &a, const BoundaryHit &b) {
      return a.geometry_id != b.geometry_id ? a.geometry_id < b.geometry_id
                                            : a.distance < b.distance;
    });
    std::size_t cursor = 0;
    while (cursor < events.size()) {
      const unsigned int geometry_id = events[cursor].geometry_id;
      const auto record_iterator = geometry_records_.find(geometry_id);
      if (record_iterator == geometry_records_.end()) {
        throw std::runtime_error("intersection has no registered material instance");
      }
      const GeometryRecord &record = record_iterator->second;
      const auto &normal = record.normal_to_world;
      bool entered = false, first_crossing = true;
      float entry_distance = 0.0F;
      while (cursor < events.size() && events[cursor].geometry_id == geometry_id) {
        const float distance = events[cursor].distance;
        // Coalesce duplicate triangles at one boundary within floating-point
        // precision, independently for each instance. Distinct materials at
        // coincident interfaces are never coalesced with one another.
        const float tolerance =
            4.0F * std::numeric_limits<float>::epsilon() * std::max(1.0F, std::abs(distance));
        bool has_entry = false, has_exit = false;
        double maximum_incidence = 0.0;
        while (cursor < events.size() && events[cursor].geometry_id == geometry_id &&
               events[cursor].distance - distance <= tolerance) {
          const BoundaryHit &hit = events[cursor++];
          const double nx = normal[0] * hit.nx + normal[1] * hit.ny + normal[2] * hit.nz;
          const double ny = normal[3] * hit.nx + normal[4] * hit.ny + normal[5] * hit.nz;
          const double nz = normal[6] * hit.nx + normal[7] * hit.ny + normal[8] * hit.nz;
          const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
          const double cosine = norm == 0.0 ? 0.0 : (dx * nx + dy * ny + dz * nz) / norm;
          maximum_incidence = std::max(maximum_incidence, std::abs(cosine));
          has_entry = has_entry || cosine < -1.0e-12;
          has_exit = has_exit || cosine > 1.0e-12;
        }
        if (record.mode == GeometryMode::ThinSheet) {
          if (distance <= length - epsilon) {
            visit(record.material_index, 0.0,
                  record.thickness_m /
                      std::max(maximum_incidence, record.grazing_cosine_floor));
          }
        } else if (has_entry != has_exit) {
          if (has_entry && !entered) {
            entry_distance = distance;
            entered = true;
          } else if (has_exit && (entered || (first_crossing && record.may_contain(origin)))) {
            visit(record.material_index, entered ? entry_distance : 0.0F,
                  std::min(distance, length));
            entered = false;
          }
          first_crossing = false;
        }
      }
      if (entered) {
        visit(record.material_index, entry_distance, length);
      }
    }
  }

  struct Tracer {
    const EmbreeScene &scene;
    const std::vector<unsigned> &mapping;
    std::array<std::vector<BoundaryHit>, 8> hits;
    photon::Path path;

    Tracer(const EmbreeScene &owner, const std::vector<unsigned> &ids)
        : scene(owner), mapping(ids) {}

    // A last leg ending wholly in air cannot be internal to a solid.
    // Test the center once and conservatively keep full queries for any
    // sphere near a surface. The point query uses the existing instance BVH.
    bool may_contain_material(photon::Vec p, double radius) {
      if (scene.geometry_records_.empty())
        return false;
      const double epsilon = 8 * std::numeric_limits<float>::epsilon() * std::max(1., p.norm());
      RTCPointQuery query{float(p.x), float(p.y), float(p.z), 0, float(radius + epsilon)};
      RTCPointQueryContext context;
      rtcInitPointQueryContext(&context);
      bool nearby = false;
      rtcPointQuery(
          scene.scene_, &query, &context,
          [](RTCPointQueryFunctionArguments *args) {
            *static_cast<bool *>(args->userPtr) = true;
            return false;
          },
          &nearby);
      if (nearby)
        return true;
      const photon::Vec d{0.419, 0.741, 0.523};
      return !(*this)(p, d * (1 / d.norm()), epsilon).layers.empty();
    }

    // Reconstruct identical medium intervals for individual and packet rays.
    void finish_ray(unsigned lane, photon::Vec p, float dx, float dy, float dz, double length) {
      path.layers.clear();
      scene.intervals(hits[lane], p, dx, dy, dz, static_cast<float>(length), 0,
                      [&](unsigned index, double a, double b) {
                        b = std::min(b, length);
                        if (b > a && mapping[index] != 0)
                          path.layers.push_back({a, b, mapping[index]});
                      });
      path.finish(length);
    }

    // The aperture rays share an origin and a small cone. Keep all eight
    // independent boundary lists, including coincident material transitions.
    std::array<double, 8> aperture(photon::Vec p, const std::array<photon::Vec, 8> &directions,
                                    const std::array<double, 8> &lengths, bool check_beyond,
                                    const photon::Tables &tables, photon::Tables::Energy e) {
      alignas(32) RTCRayHit8 packet{};
      alignas(32) int valid[8];
      for (unsigned i = 0; i < 8; ++i) {
        valid[i] = lengths[i] > 0 ? -1 : 0;
        hits[i].clear();
        auto &ray = packet.ray;
        ray.org_x[i] = p.x;
        ray.org_y[i] = p.y;
        ray.org_z[i] = p.z;
        ray.dir_x[i] = directions[i].x;
        ray.dir_y[i] = directions[i].y;
        ray.dir_z[i] = directions[i].z;
        ray.tfar[i] = check_beyond ? std::numeric_limits<float>::infinity() : float(lengths[i]);
        ray.mask[i] = 0xffffffffU;
        ray.id[i] = i;
        packet.hit.geomID[i] = RTC_INVALID_GEOMETRY_ID;
      }
      BoundaryQueryContext q{};
      rtcInitRayQueryContext(&q.context);
      q.hits = &hits;
      RTCIntersectArguments args;
      rtcInitIntersectArguments(&args);
      args.context = &q.context;
      args.filter = collect_boundaries;
      args.flags = static_cast<RTCRayQueryFlags>(RTC_RAY_QUERY_FLAG_COHERENT |
                                                 RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
      rtcIntersect8(valid, scene.scene_, &packet, &args);
      std::array<double, 8> result;
      for (unsigned i = 0; i < 8; ++i) {
        finish_ray(i, p, packet.ray.dir_x[i], packet.ray.dir_y[i], packet.ray.dir_z[i], lengths[i]);
        result[i] = lengths[i] > 0 ? path.transmission(tables, e) : 1.;
      }
      return result;
    }

    const photon::Path &operator()(photon::Vec p, photon::Vec d, double length,
                                   bool check_beyond = true) {
      hits[0].clear();
      if (length > 0 && !scene.geometry_records_.empty()) {
        RTCRayHit ray{};
        ray.ray.org_x = p.x;
        ray.ray.org_y = p.y;
        ray.ray.org_z = p.z;
        ray.ray.dir_x = d.x;
        ray.ray.dir_y = d.y;
        ray.ray.dir_z = d.z;
        ray.ray.tnear = 0;
        ray.ray.tfar =
            check_beyond ? std::numeric_limits<float>::infinity() : static_cast<float>(length);
        ray.ray.mask = 0xffffffffU;
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        BoundaryQueryContext q{};
        rtcInitRayQueryContext(&q.context);
        q.hits = &hits;
        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.context = &q.context;
        args.filter = collect_boundaries;
        args.flags = static_cast<RTCRayQueryFlags>(RTC_RAY_QUERY_FLAG_INCOHERENT |
                                                   RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
        rtcIntersect1(scene.scene_, &ray, &args);
      }
      finish_ray(0, p, d.x, d.y, d.z, length);
      return path;
    }
  };

  void trace_packet8(const double *origin, const double *target,
                     std::size_t first_ray, std::size_t ray_count,
                     double *material_path_m,
                     std::size_t output_stride = 0) const {
    output_stride = output_stride == 0 ? material_count_ : output_stride;
    alignas(32) RTCRayHit8 ray_hit{};
    std::array<int, packet_width_> valid{};
    std::array<float, packet_width_> endpoint_epsilon{};
    std::array<float, packet_width_> segment_end{};
    std::array<std::vector<BoundaryHit>, packet_width_> hits;
    bool any_active = false;
    for (std::size_t lane = 0; lane < packet_width_; ++lane) {
      const std::size_t ray_index = first_ray + lane;
      if (ray_index >= ray_count) {
        continue;
      }
      double *paths = material_path_m + lane * output_stride;
      std::fill(paths, paths + material_count_, 0.0);
      const double dx = target[3 * ray_index] - origin[3 * ray_index];
      const double dy = target[3 * ray_index + 1] - origin[3 * ray_index + 1];
      const double dz = target[3 * ray_index + 2] - origin[3 * ray_index + 2];
      const double length = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (!(length > 0.0)) {
        continue;
      }
      endpoint_epsilon[lane] = static_cast<float>(std::max(1.0e-6, length * 1.0e-6));
      segment_end[lane] = static_cast<float>(length);
      if (segment_end[lane] <= 2.0F * endpoint_epsilon[lane]) {
        continue;
      }
      valid[lane] = -1;
      any_active = true;
      hits[lane].reserve(16);
      ray_hit.ray.org_x[lane] = static_cast<float>(origin[3 * ray_index]);
      ray_hit.ray.org_y[lane] = static_cast<float>(origin[3 * ray_index + 1]);
      ray_hit.ray.org_z[lane] = static_cast<float>(origin[3 * ray_index + 2]);
      ray_hit.ray.dir_x[lane] = static_cast<float>(dx / length);
      ray_hit.ray.dir_y[lane] = static_cast<float>(dy / length);
      ray_hit.ray.dir_z[lane] = static_cast<float>(dz / length);
      ray_hit.ray.tnear[lane] = endpoint_epsilon[lane];
      ray_hit.ray.tfar[lane] = segment_end[lane] - endpoint_epsilon[lane];
      // A segment wholly inside a solid has no boundary before its endpoint.
      // If the endpoint is within the scene bounds, continue the *query* past
      // the bounds so its first exit identifies this initial occupancy. Keep
      // the original origin/direction (and their intersection precision), and
      // clip every accumulated solid interval to the original finite segment.
      // Thin-sheet hits beyond that segment are discarded below.
      if (!geometry_records_.empty()) {
        const std::array<float, 3> lower{
            scene_bounds_.lower_x, scene_bounds_.lower_y, scene_bounds_.lower_z};
        const std::array<float, 3> upper{
            scene_bounds_.upper_x, scene_bounds_.upper_y, scene_bounds_.upper_z};
        const std::array<float, 3> ray_origin{
            ray_hit.ray.org_x[lane], ray_hit.ray.org_y[lane], ray_hit.ray.org_z[lane]};
        const std::array<float, 3> direction{
            ray_hit.ray.dir_x[lane], ray_hit.ray.dir_y[lane], ray_hit.ray.dir_z[lane]};
        bool endpoint_in_bounds = true;
        double exit_distance = std::numeric_limits<double>::infinity();
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const double coordinate = target[3 * ray_index + axis];
          const double margin = 8.0 * std::numeric_limits<float>::epsilon() *
                                std::max({1.0, std::abs(static_cast<double>(lower[axis])),
                                          std::abs(static_cast<double>(upper[axis]))});
          endpoint_in_bounds = endpoint_in_bounds &&
              coordinate >= lower[axis] - margin && coordinate <= upper[axis] + margin;
          if (direction[axis] > 0.0F) {
            exit_distance = std::min(exit_distance,
                (static_cast<double>(upper[axis]) - ray_origin[axis]) / direction[axis]);
          } else if (direction[axis] < 0.0F) {
            exit_distance = std::min(exit_distance,
                (static_cast<double>(lower[axis]) - ray_origin[axis]) / direction[axis]);
          }
        }
        if (endpoint_in_bounds && std::isfinite(exit_distance)) {
          const double margin = std::max(1.0e-5, std::abs(exit_distance) * 1.0e-6);
          ray_hit.ray.tfar[lane] = std::max(ray_hit.ray.tfar[lane],
                                          static_cast<float>(exit_distance + margin));
        }
      }
      ray_hit.ray.time[lane] = 0.0F;
      ray_hit.ray.mask[lane] = 0xFFFFFFFFU;
      ray_hit.ray.id[lane] = static_cast<unsigned int>(lane);
      ray_hit.ray.flags[lane] = 0U;
      ray_hit.hit.geomID[lane] = RTC_INVALID_GEOMETRY_ID;
      ray_hit.hit.primID[lane] = RTC_INVALID_GEOMETRY_ID;
      for (unsigned int level = 0; level < RTC_MAX_INSTANCE_LEVEL_COUNT; ++level) {
        ray_hit.hit.instID[level][lane] = RTC_INVALID_GEOMETRY_ID;
      }
    }
    if (!any_active) {
      return;
    }
    BoundaryQueryContext context{};
    rtcInitRayQueryContext(&context.context);
    context.hits = &hits;
    RTCIntersectArguments arguments;
    rtcInitIntersectArguments(&arguments);
    arguments.context = &context.context;
    arguments.filter = collect_boundaries;
    arguments.flags = static_cast<RTCRayQueryFlags>(
        RTC_RAY_QUERY_FLAG_INCOHERENT | RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
    rtcIntersect8(valid.data(), scene_, &ray_hit, &arguments);

    const std::size_t active_lanes = std::min(packet_width_, ray_count - first_ray);
    for (std::size_t lane = 0; lane < active_lanes; ++lane) {
      auto &events = hits[lane];
      double *paths = material_path_m + lane * output_stride;
      const auto *p = origin + 3 * (first_ray + lane);
      intervals(events, {p[0], p[1], p[2]}, ray_hit.ray.dir_x[lane], ray_hit.ray.dir_y[lane],
                ray_hit.ray.dir_z[lane], segment_end[lane], endpoint_epsilon[lane],
                [&](unsigned material, auto begin, auto end) {
                  paths[material] += std::max(0.0, static_cast<double>(end - begin));
                });
    }
  }

  static constexpr std::size_t packet_width_ = 8;

  RTCDevice device_;
  RTCScene scene_;
  RTCBounds scene_bounds_{};
  std::unordered_map<std::uint32_t, GeometryRecord> geometry_records_;
  std::size_t material_count_ = 0;
  bool committed_ = false;
  std::uint64_t revision_ = 0;
  mutable std::shared_mutex mutex_;

public:
  std::pair<std::uint64_t, std::vector<std::array<double, 3>>> scatter_state() const {
    std::shared_lock lock(mutex_);
    require_committed();
    if (geometry_records_.empty())
      return {revision_, {}};
    return {revision_,
            {{scene_bounds_.lower_x, scene_bounds_.lower_y, scene_bounds_.lower_z},
             {scene_bounds_.upper_x, scene_bounds_.upper_y, scene_bounds_.upper_z}}};
  }

  std::shared_ptr<photon::Cloud> launch_photons(std::shared_ptr<photon::Tables> physics,
                                                const std::vector<unsigned> &mapping,
                                                const photon::Array &origins,
                                                const photon::Array &bounds, double energy,
                                                std::size_t histories, std::uint64_t seed,
                                                unsigned workers, double minimum_energy,
                                                double first_flight_bias,
                                                bool trace_collisions, bool record_flights,
                                                std::shared_ptr<photon::Cloud> prior,
                                                py::object edits, py::object importance_cone) const {
    if (!(first_flight_bias >= 0 && first_flight_bias < 1))
      throw std::invalid_argument("invalid first-flight mixture fraction");
    if (!std::isfinite(minimum_energy) || minimum_energy <= 0 || minimum_energy > energy)
      throw std::invalid_argument("detector does not cover emission energy");
    if (!physics || !histories || !workers)
      throw std::invalid_argument("photon tables, histories and workers are required");
    auto world = photon::positions(bounds);
    if (world.size() != 2)
      throw std::invalid_argument("world requires two bounds");
    auto cloud = std::make_shared<photon::Cloud>();
    cloud->world = {world[0], world[1]};
    cloud->origins = photon::positions(origins);
    for (auto p : cloud->origins)
      cloud->world.check(p);
    physics->bracket(energy);
    cloud->physics = std::move(physics);
    cloud->energy = energy;
    cloud->first_flight_bias = first_flight_bias;
    if (!importance_cone.is_none()) {
      const auto cone = importance_cone.cast<std::array<double, 5>>();
      const photon::Vec axis{cone[0], cone[1], cone[2]};
      const double norm = std::hypot(axis.x, axis.y, axis.z);
      if (!trace_collisions || !(norm > 0 && std::isfinite(norm)) ||
          !(cone[3] > 0 && cone[3] < 180) || !(cone[4] > 0 && cone[4] < 1))
        throw std::invalid_argument("invalid photon importance cone");
      cloud->cone_axis = {axis.x / norm, axis.y / norm, axis.z / norm};
      const double f = 0.5 * (1 - std::cos(cone[3] * photon::pi / 180.0));
      const double q = cone[4] + (1 - cone[4]) * f;
      if (!(f > 0 && f < q && q < 1))
        throw std::invalid_argument("degenerate photon importance cone");
      cloud->cone_fraction = f;
      cloud->cone_probability = q;
    }
    cloud->cutoff = std::max(cloud->physics->energies.front(), minimum_energy);
    cloud->mapping = mapping;
    cloud->seed = seed;
    cloud->owner = this;
    // Optical bias depends on the full first chord. Local electron escape
    // also depends on additional rays. Restrict flight reuse to analog photons.
    cloud->record_flights = trace_collisions && record_flights && first_flight_bias == 0 &&
                            cloud->physics->stopping.empty();
    if (prior && cloud->record_flights && !edits.is_none()) {
      auto bounds = edits.cast<photon::Array>();
      if (bounds.ndim() != 3 || bounds.shape(1) != 2 || bounds.shape(2) != 3)
        throw std::invalid_argument("expected edited bounds (N,2,3)");
      const double pad = 16 * std::numeric_limits<float>::epsilon() *
                         std::max({1., world[0].norm(), world[1].norm()});
      for (py::ssize_t i = 0; i < bounds.shape(0); ++i) {
        auto a = bounds.data(i, 0, 0), b = bounds.data(i, 1, 0);
        for (unsigned j = 0; j < 3; ++j)
          if (!(std::isfinite(a[j]) && std::isfinite(b[j]) && a[j] <= b[j]))
            throw std::invalid_argument("invalid edited bounds");
        cloud->edits.push_back({{a[0]-pad, a[1]-pad, a[2]-pad},
                                {b[0]+pad, b[1]+pad, b[2]+pad}});
      }
    }
    // Each sample has its own response independent of its current activity.
    // Fixed shards make a parallel result independent of scheduling.
    // The uncollided control uses the same geometry, coefficients and
    // aperture quadrature. Keep one empty scoring block per source.
    cloud->samples = trace_collisions ? 1 + (histories - 1) / cloud->origins.size() : 0;
    cloud->blocks_per_source =
        trace_collisions ? std::min<std::size_t>(128, 1 + (cloud->samples - 1) / 32) : 1;
    cloud->blocks.resize(cloud->origins.size() * cloud->blocks_per_source);
    {
      py::gil_scoped_release release;
      std::shared_lock lock(mutex_);
      require_committed();
      if (mapping.size() < material_count_)
        throw std::invalid_argument("missing scatter material");
      for (const auto &item : geometry_records_) {
        const auto &geometry = item.second;
        if (mapping[geometry.material_index] >= cloud->physics->lines.size())
          throw std::invalid_argument("no collision data for a material used by the scene");
        if (geometry.mode != GeometryMode::Solid)
          throw std::invalid_argument(
              "multiple scattering needs closed solid meshes, not thin_sheet");
      }
      cloud->revision = revision_;
      if (!trace_collisions)
        return cloud;
      const bool reusable = prior && cloud->can_reuse(*prior);
      parallel_for(
          cloud->blocks.size(),
          [&](std::size_t b) {
            if (reusable && cloud->retain(b, prior->blocks[b]))
              return;
            Tracer trace(*this, mapping);
            cloud->launch(b, trace);
          },
          workers);
      throw_device_error(device_, "photon flight");
    }
    return cloud;
  }

  py::array_t<double> score_photons(const photon::Cloud &cloud, const photon::Array &targets,
                                    const photon::Array &knots,
                                    const photon::Array &effective_area,
                                    double minimum_distance, double radius,
                                    unsigned workers, py::object reuse_direct,
                                    py::object block_scores, bool previous_scores,
                                    py::object fronts, unsigned rayleigh_samples,
                                    bool paired_aperture, py::object rescore_counts) const {
    if (!workers)
      throw std::invalid_argument("a positive worker count is required");
    auto probes = photon::positions(targets);
    for (auto p : probes)
      cloud.world.check(p, radius);
    std::vector<photon::Vec> axes;
    if (!fronts.is_none()) {
      axes = photon::positions(fronts.cast<photon::Array>());
      if (axes.size() != probes.size())
        throw std::invalid_argument("each receiver needs a front direction");
    }
    photon::Response response(knots, effective_area, minimum_distance, radius, cloud.energy,
                              std::move(axes));
    if (response.grid[0] < cloud.cutoff && cloud.cutoff > cloud.physics->energies.front())
      throw std::invalid_argument("receiver requires a lower-energy collision history");
    const auto sources = cloud.origins.size();
    py::array_t<bool, py::array::c_style> mask;
    const bool *reuse = nullptr;
    if (!reuse_direct.is_none()) {
      mask = reuse_direct.cast<decltype(mask)>();
      if (mask.ndim() != 2 || mask.shape(0) != static_cast<py::ssize_t>(sources) ||
          mask.shape(1) != static_cast<py::ssize_t>(probes.size()))
        throw std::invalid_argument("direct reuse mask must be source by receiver");
      reuse = mask.data();
    }
    const auto row = probes.size() * response.width();
    // Optional diagnostics for the component study. One slot per block,
    // written by its owning worker, with no cross-thread reduction here.
    std::size_t *rescored = nullptr;
    if (!rescore_counts.is_none()) {
      using Counts = py::array_t<std::size_t, py::array::c_style>;
      if (!Counts::check_(rescore_counts))
        throw std::invalid_argument("expected contiguous uintp rescore counts");
      auto counts = py::reinterpret_borrow<Counts>(rescore_counts);
      if (counts.ndim() != 1 || !counts.writeable() ||
          counts.shape(0) != static_cast<py::ssize_t>(cloud.blocks.size()))
        throw std::invalid_argument("expected one rescore count per block");
      rescored = counts.mutable_data();
    }
    double *workspace = nullptr;
    if (!block_scores.is_none()) {
      using Buffer = py::array_t<double, py::array::c_style>;
      if (!Buffer::check_(block_scores))
        throw std::invalid_argument("expected a contiguous double score buffer");
      auto buffer = py::reinterpret_borrow<Buffer>(block_scores);
      if (!cloud.record_flights || !buffer.writeable() || buffer.ndim() != 3 ||
          buffer.shape(0) != static_cast<py::ssize_t>(cloud.blocks.size()) ||
          buffer.shape(1) != static_cast<py::ssize_t>(probes.size()) ||
          buffer.shape(2) != static_cast<py::ssize_t>(response.width()))
        throw std::invalid_argument("invalid per-block score buffer");
      workspace = buffer.mutable_data();
    } else if (previous_scores) {
      throw std::invalid_argument("missing per-block score buffer");
    }
    py::array_t<double> result({py::ssize_t(2), static_cast<py::ssize_t>(sources),
                                static_cast<py::ssize_t>(probes.size()),
                                static_cast<py::ssize_t>(response.width())});
    double *output = result.mutable_data();
    {
      py::gil_scoped_release release;
      std::shared_lock lock(mutex_);
      require_committed();
      if (cloud.owner != this || cloud.revision != revision_)
        throw std::invalid_argument("photon paths belong to a different scene or revision");
      std::fill_n(output, 2 * sources * row, 0.0);
      std::vector<double> partial;
      if (workspace && !previous_scores)
        std::fill_n(workspace, cloud.blocks.size() * row, 0.);
      if (!workspace && cloud.blocks_per_source > 1) {
        partial.resize(cloud.blocks.size() * row, 0.);
        workspace = partial.data();
      }
      double *scattered = output + sources * row;
      std::vector<bool> check_beyond;
      std::vector<photon::NarrowPart> narrow;
      if (radius > 0) {
        // Reject distant equipment once per direct batch instead of once
        // per emitting face and receiver. Scattered paths still see the
        // entire scene. Keep the envelope inclusive at grazing incidence.
        auto low = probes.front(), high = low;
        auto include = [&](photon::Vec p) {
          low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
          high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        };
        for (const auto p : cloud.origins)
          include(p);
        for (const auto p : probes)
          include(p);
        const double pad = radius + 16 * std::numeric_limits<double>::epsilon() *
                                        std::max({1., low.norm(), high.norm()});
        for (const auto &item : geometry_records_) {
          const auto &b = item.second.world_bounds;
          if (b.hi.x < low.x - pad || b.lo.x > high.x + pad ||
              b.hi.y < low.y - pad || b.lo.y > high.y + pad ||
              b.hi.z < low.z - pad || b.lo.z > high.z + pad)
            continue;
          if (cloud.mapping[item.second.material_index])
            item.second.collect_narrow(radius, narrow);
        }
      }
      Tracer occupancy(*this, cloud.mapping);
      for (const auto &p : probes)
        check_beyond.push_back(occupancy.may_contain_material(p, radius));
      parallel_for(
          cloud.blocks.size(),
          [&](std::size_t b) {
            Tracer trace(*this, cloud.mapping);
            if (b % cloud.blocks_per_source == 0) {
              const auto source = b / cloud.blocks_per_source;
              photon::score_direct(cloud, response, probes, check_beyond, narrow, source, trace,
                                   output + source * row, reuse);
            }
            if (cloud.samples)
              photon::score_collisions(cloud, response, probes, check_beyond, b, trace,
                                       (workspace ? workspace : scattered) + b * row,
                                       previous_scores, rayleigh_samples, paired_aperture,
                                       rescored ? rescored + b : nullptr);
          },
          workers);
      if (workspace) {
        for (std::size_t b = 0; b < cloud.blocks.size(); ++b) {
          double *dst = scattered + (b / cloud.blocks_per_source) * row;
          for (std::size_t col = 0; col < row; ++col)
            dst[col] += workspace[b * row + col];
        }
      }
      throw_device_error(device_, "next-event scoring");
    }
    if (response.defer_folding()) {
      return py::module_::import("numpy").attr("matmul")(
                 result, effective_area.attr("reshape")(-1, response.bins))
          .cast<py::array_t<double>>();
    }
    return result;
  }
};

} // namespace

PYBIND11_MODULE(_radcounter_embree, module) {
  module.doc() = "Embree 4 dynamic segment attenuation backend for RadInterAct";
  module.def("embree_version", []() { return RTC_VERSION_STRING; });
  py::class_<photon::Tables, std::shared_ptr<photon::Tables>>(module, "InteractionTables")
      .def(py::init<const photon::Array &, const photon::Array &, const photon::Array &,
                    const photon::Array &>())
      .def(py::init<const photon::Array &, const photon::Array &, const photon::Array &,
                    const photon::Array &, const photon::Array &>());
  py::class_<photon::Cloud, std::shared_ptr<photon::Cloud>>(module, "CollisionCloud")
      .def_property_readonly("nbytes", &photon::Cloud::bytes)
      .def_property_readonly("collisions", &photon::Cloud::collisions)
      .def_property_readonly("block_count",
                             [](const photon::Cloud &c) { return c.blocks.size(); })
      .def_property_readonly("reused_blocks", [](const photon::Cloud &c) {
        return std::count_if(c.blocks.begin(), c.blocks.end(),
                             [](const photon::Block &b) { return b.reused; });
      })
      .def_property_readonly("relaunched_histories", [](const photon::Cloud &c) {
        std::size_t total = 0;
        for (std::size_t b = 0; b < c.blocks.size(); ++b)
          if (!c.blocks[b].reused) {
            const auto j = b % c.blocks_per_source;
            total += c.samples * (j + 1) / c.blocks_per_source - c.samples * j / c.blocks_per_source;
          }
        return total;
      })
      .def_property_readonly(
          "histories", [](const photon::Cloud &c) { return c.samples * c.origins.size(); });
  py::class_<EmbreeScene>(module, "Scene")
      .def(py::init<>())
      .def("add_triangle_mesh", &EmbreeScene::add_triangle_mesh, py::arg("vertices_m"),
           py::arg("triangles"), py::arg("material_index"), py::arg("geometry_mode") = "solid",
           py::arg("thickness_m") = 0.0, py::arg("grazing_cosine_floor") = 0.05)
      .def("update_instance_transform", &EmbreeScene::update_instance_transform,
           py::arg("geometry_id"), py::arg("transform"))
      .def("remove_geometry", &EmbreeScene::remove_geometry, py::arg("geometry_id"))
      .def("commit", &EmbreeScene::commit)
      .def_property_readonly("scatter_state", &EmbreeScene::scatter_state)
      .def("launch_photons", &EmbreeScene::launch_photons, py::keep_alive<0, 1>(),
           py::arg("physics"), py::arg("mapping"), py::arg("origins"), py::arg("bounds"),
           py::arg("energy"), py::arg("histories"), py::arg("seed"), py::arg("workers"),
           py::arg("minimum_energy"), py::arg("first_flight_bias"),
           py::arg("trace_collisions") = true, py::arg("record_flights") = false,
           py::arg("prior") = nullptr, py::arg("edits") = py::none(),
           py::arg("importance_cone") = py::none())
      .def("score_photons", &EmbreeScene::score_photons, py::arg("cloud"), py::arg("targets"),
           py::arg("knots"), py::arg("effective_area"), py::arg("minimum_distance"),
           py::arg("radius"), py::arg("workers"), py::arg("reuse_direct") = py::none(),
           py::arg("block_scores") = py::none(), py::arg("previous_scores") = false,
           py::arg("fronts") = py::none(), py::arg("rayleigh_samples") = 0,
           py::arg("paired_aperture") = false, py::arg("rescore_counts") = py::none())
      .def_property_readonly("revision", &EmbreeScene::revision)
      .def_property_readonly("geometry_count", &EmbreeScene::geometry_count)
      .def_property_readonly("material_count", &EmbreeScene::material_count)
      .def_property_readonly("packet_width", [](const EmbreeScene &) { return 8; })
      .def("trace_path_lengths", &EmbreeScene::trace_path_lengths, py::arg("origins_m"),
           py::arg("targets_m"))
      .def("trace_transmission", &EmbreeScene::trace_transmission, py::arg("origins_m"),
           py::arg("targets_m"), py::arg("attenuation_per_m"));
  module.attr("EmbreeTransportScene") = module.attr("Scene");
}
