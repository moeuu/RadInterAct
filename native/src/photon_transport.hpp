// Photon transport with survival biasing and next-event estimation.
// Energies in keV, path lengths in metres. No Geant4 runtime dependency.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace photon {
namespace py = pybind11;

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr double pi = 3.14159265358979323846;
constexpr double electron_mass_keV = 510.99895;

struct Vec {
  double x, y, z;
  Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec operator*(double w) const { return {x * w, y * w, z * w}; }
  double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
  Vec cross(Vec b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
  double norm() const { return std::sqrt(dot(*this)); }
};

inline std::vector<Vec> positions(const Array &array) {
  if (array.ndim() != 2 || array.shape(0) < 1 || array.shape(1) != 3)
    throw std::invalid_argument("expected nonempty positions (N,3)");
  std::vector<Vec> result;
  for (int i = 0; i < array.shape(0); ++i) {
    const auto *p = array.data(i, 0);
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
      throw std::invalid_argument("nonfinite photon coordinates");
    result.push_back({p[0], p[1], p[2]});
  }
  return result;
}

// A separate deterministic stream per history. Scoring another detector
// never advances the path stream, even with a different worker count.
class Random {
  std::uint64_t state;

public:
  explicit Random(std::uint64_t seed) : state(seed) {}
  static std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() {
    state += 0x9e3779b97f4a7c15ULL;
    return (static_cast<double>(mix(state) >> 12) + 0.5) * 0x1p-52;
  }
  double exponential() { return -std::log(uniform()); }
};

inline Vec tangent_to(Vec axis) {
  const Vec perp = std::abs(axis.z) < 0.8 ? Vec{-axis.y, axis.x, 0} : Vec{0, -axis.z, axis.y};
  return perp * (1.0 / perp.norm());
}

inline Vec around(Vec axis, double cosine, double azimuth) {
  const Vec tangent = tangent_to(axis);
  const auto sine = std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
  return axis * cosine +
         (tangent * std::cos(azimuth) + axis.cross(tangent) * std::sin(azimuth)) * sine;
}

struct World {
  Vec lo, hi;
  void check(Vec p, double radius = 0) const {
    if (!(p.x - radius > lo.x && p.x + radius < hi.x && p.y - radius > lo.y &&
          p.y + radius < hi.y && p.z - radius > lo.z && p.z + radius < hi.z))
      throw std::invalid_argument("source or probe outside photon world bounds");
  }
  double exit(Vec p, Vec d) const {
    const auto hit = [](double a, double b, double x, double dx) {
      return dx == 0.0 ? std::numeric_limits<double>::infinity() : ((dx > 0 ? b : a) - x) / dx;
    };
    return std::min(
        {hit(lo.x, hi.x, p.x, d.x), hit(lo.y, hi.y, p.y, d.y), hit(lo.z, hi.z, p.z, d.z)});
  }
};

inline double fourth(double x) { return (x * x) * (x * x); }
inline double compton(double energy, double cosine) {
  return energy / (1.0 + energy * (1.0 - cosine) / electron_mass_keV);
}

class Tables {
public:
  struct Energy {
    std::size_t lo;
    double fraction;
  };
  using Rates = std::array<double, 6>; // total, Compton, coherent, K-alpha, K-beta, pair
  std::vector<double> energies;
  std::vector<Rates> coefficients;
  std::vector<std::array<double, 2>> lines;
  std::vector<float> density;
  std::vector<double> cdf;
  struct Stopping {
    double kinetic, range, yield;
  };
  std::vector<std::vector<Stopping>> stopping;
  std::size_t bins;

  Tables(const Array &grid, const Array &rates, const Array &fluorescence,
         const Array &probabilities) {
    if (grid.ndim() != 1 || grid.size() < 2 || rates.ndim() != 3 || rates.shape(0) < 1 ||
        rates.shape(1) != grid.size() || rates.shape(2) != 6 || fluorescence.ndim() != 2 ||
        fluorescence.shape(0) != rates.shape(0) || fluorescence.shape(1) != 2 ||
        probabilities.ndim() != 4 || probabilities.shape(0) != rates.shape(0) ||
        probabilities.shape(1) != grid.size() || probabilities.shape(2) != 2 ||
        probabilities.shape(3) < 2)
      throw std::invalid_argument("incompatible photon interaction tables");
    energies.assign(grid.data(), grid.data() + grid.size());
    double last = 0;
    for (double e : energies) {
      if (!std::isfinite(e) || e <= last)
        throw std::invalid_argument("invalid energy grid");
      last = e;
    }
    bins = probabilities.shape(3);
    for (int m = 0; m < rates.shape(0); ++m) {
      const auto *lines_in = fluorescence.data(m, 0);
      lines.push_back({lines_in[0], lines_in[1]});
      for (int i = 0; i < grid.size(); ++i) {
        Rates xs;
        std::copy_n(rates.data(m, i, 0), xs.size(), xs.begin());
        for (double value : xs)
          if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("invalid photon coefficients");
        if (xs[0] <= 0 || xs[1] + xs[2] + xs[3] + xs[4] + xs[5] > xs[0] * (1 + 1e-12) ||
            (xs[5] > 0 && energies[i] < 2 * electron_mass_keV))
          throw std::invalid_argument("invalid photon albedo");
        for (int k = 0; k < 2; ++k) {
          if (xs[3 + k] > 0 && !(lines_in[k] >= energies.front() && lines_in[k] < energies[i]))
            throw std::invalid_argument("invalid fluorescent energy");
          const double *row = probabilities.data(m, i, k, 0);
          double sum = 0;
          for (std::size_t a = 0; a < bins; ++a) {
            if (!(row[a] >= 0))
              throw std::invalid_argument("invalid scattering probability");
            sum += row[a];
          }
          if (std::abs(sum - 1) > 1e-5)
            throw std::invalid_argument("unnormalized scattering phase");
          double cumulative = 0;
          for (std::size_t a = 0; a < bins; ++a) {
            const double width = fourth(double(a + 1) / bins) - fourth(double(a) / bins);
            cumulative += row[a] / sum;
            cdf.push_back(cumulative);
            // Density relative to the isotropic 1/(4 pi) distribution.
            density.push_back(static_cast<float>(row[a] / sum / width));
          }
          cdf.back() = 1;
        }
        coefficients.push_back(xs);
      }
    }
  }

  Tables(const Array &grid, const Array &rates, const Array &fluorescence,
         const Array &probabilities, const Array &electrons)
      : Tables(grid, rates, fluorescence, probabilities) {
    if (electrons.ndim() != 3 || electrons.shape(0) != rates.shape(0) ||
        electrons.shape(1) < 2 || electrons.shape(2) != 3)
      throw std::invalid_argument("invalid electron stopping table");
    stopping.resize(electrons.shape(0));
    for (int m = 0; m < electrons.shape(0); ++m) {
      auto &rows = stopping[m];
      for (int j = 0; j < electrons.shape(1); ++j) {
        const auto *r = electrons.data(m, j, 0);
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !(r[2] >= 0 && r[2] < 1) ||
            (j == 0 ? (r[0] != 0 || r[1] != 0 || r[2] != 0)
                    : (r[0] <= rows.back().kinetic || r[1] <= rows.back().range ||
                       r[2] < rows.back().yield)))
          throw std::invalid_argument("invalid electron stopping data");
        rows.push_back({r[0], r[1], r[2]});
      }
      if (rows.back().kinetic < energies.back())
        throw std::invalid_argument("electron stopping data do not cover photon energies");
    }
  }

  // Piecewise-linear interpolation in electron kinetic energy, or inverse
  // interpolation in remaining CSDA range for a track leaving the material.
  Stopping electron(unsigned material, double x, double Stopping::*field) const {
    const auto &rows = stopping[material];
    auto upper = std::lower_bound(rows.begin() + 1, rows.end() - 1, x,
                                  [field](const Stopping &s, double y) { return s.*field < y; });
    const auto &a = *(upper - 1), &b = *upper;
    const double t = (x - a.*field) / (b.*field - a.*field);
    return {a.kinetic + t * (b.kinetic - a.kinetic), a.range + t * (b.range - a.range),
            a.yield + t * (b.yield - a.yield)};
  }

  Energy bracket(double keV) const {
    if (!(keV >= energies.front() && keV <= energies.back()))
      throw std::invalid_argument("photon energy outside interaction tables");
    auto upper = std::upper_bound(energies.begin(), energies.end() - 1, keV);
    const std::size_t index = upper - energies.begin() - 1;
    return {index, (keV - energies[index]) / (energies[index + 1] - energies[index])};
  }
  double rate(unsigned material, Energy energy, int process = 0) const {
    std::size_t row = material * energies.size() + energy.lo;
    double a = coefficients[row][process], b = coefficients[row + 1][process];
    return a + energy.fraction * (b - a);
  }
  std::size_t phase_index(double cosine) const {
    double t = std::sqrt(std::sqrt(std::max(0.0, 0.5 * (1.0 - cosine))));
    return std::min(static_cast<std::size_t>(bins * t), bins - 1);
  }
  double phase(unsigned material, Energy e, int channel, std::size_t k) const {
    std::size_t base = ((material * energies.size() + e.lo) * 2 + channel) * bins + k;
    return density[base] * (1 - e.fraction) + density[base + 2 * bins] * e.fraction;
  }
  double sample_cosine(unsigned material, Energy e, int channel, Random &rng) const {
    const auto row = material * energies.size() + e.lo + (rng.uniform() < e.fraction);
    const auto *cum = cdf.data() + (row * 2 + channel) * bins;
    const auto a = std::lower_bound(cum, cum + bins, rng.uniform()) - cum;
    const double lo = fourth(double(a) / bins), hi = fourth(double(a + 1) / bins);
    return 1.0 - 2.0 * (lo + (hi - lo) * rng.uniform());
  }
};

struct Layer {
  double begin, end;
  unsigned material;
};

// Resolve the same medium for both free flights and next-event transmission.
// Coincident CAD parts form a union. Denser material takes precedence where
// solids overlap (the interaction table is ordered by increasing density).
struct Path {
  struct Edge {
    double t;
    unsigned material;
    int change;
  };
  std::vector<Layer> layers;
  std::vector<Edge> edges;
  std::vector<int> active;
  double air = 0;

  void partition() {
    edges.clear();
    unsigned top = 0;
    for (const auto &l : layers) {
      edges.push_back({l.begin, l.material, 1});
      edges.push_back({l.end, l.material, -1});
      top = std::max(top, l.material);
    }
    std::sort(edges.begin(), edges.end(),
              [](const Edge &a, const Edge &b) { return a.t < b.t; });
    active.assign(top + 1, 0);
    layers.clear();
    double start = 0;
    unsigned owner = 0;
    for (const auto &edge : edges) {
      if (owner && edge.t > start) {
        if (!layers.empty() && layers.back().material == owner && layers.back().end == start)
          layers.back().end = edge.t;
        else
          layers.push_back({start, edge.t, owner});
      }
      active[edge.material] += edge.change;
      owner = std::max(owner, edge.material);
      while (owner && !active[owner])
        --owner;
      start = edge.t;
    }
  }
  void finish(double length) {
    std::sort(layers.begin(), layers.end(), [](const Layer &a, const Layer &b) {
      return a.begin != b.begin ? a.begin < b.begin : a.material < b.material;
    });
    double reached = 0;
    air = 0;
    bool overlap = false;
    for (const auto &l : layers) {
      overlap |= l.begin < reached;
      air += std::max(0., l.begin - reached);
      reached = std::max(reached, l.end);
    }
    air += std::max(0., length - reached);
    if (overlap)
      partition();
  }
  double transmission(const Tables &tables, Tables::Energy e) const {
    double tau = tables.rate(0, e) * air;
    for (const auto &l : layers)
      tau += tables.rate(l.material, e) * (l.end - l.begin);
    return std::exp(-tau);
  }

  // One optical free path per flight, irrespective of the number of
  // boundaries crossed. Splitting a homogeneous region cannot change the RNG.
  bool collide(const Tables &tables, Tables::Energy e, Random &rng, double length, double &best,
               unsigned &material, double fraction, double &weight) const {
    double tau = rng.exponential();
    // Sample the full optical coordinate, including air, before locating the
    // collision. Mix a uniform component into the first flight only. The
    // likelihood ratio reweights both branches and includes the analog tail.
    if (fraction > 0 && !layers.empty()) {
      double depth = tables.rate(0, e) * air;
      for (const auto &l : layers)
        depth += tables.rate(l.material, e) * (l.end - l.begin);
      if (depth > 2.5) {
        const double span = std::min(12., depth);
        if (rng.uniform() < fraction)
          tau = rng.uniform() * span;
        weight /= (1 - fraction) + (tau < span ? fraction * std::exp(tau) / span : 0);
      }
    }
    auto advance = [&](double a, double b, unsigned m) {
      if (a >= b)
        return false;
      const double mu = tables.rate(m, e);
      const double depth = mu * (b - a);
      if (tau < depth) {
        best = a + tau / mu;
        material = m;
        return true;
      }
      tau -= depth;
      return false;
    };
    double reached = 0;
    for (const auto &l : layers) {
      if (advance(reached, l.begin, 0) || advance(l.begin, l.end, l.material))
        return true;
      reached = l.end;
    }
    return advance(reached, length, 0);
  }
};

struct Vertex {
  Vec position, incoming;
  double energy, weight;
  unsigned material;
  // Local emission index, in the padding after material on 64-bit builds.
  // It does not change when another history in the block terminates early.
  std::uint32_t history;
};

struct Secondary {
  double energy = 0, rate = 0;
};

struct Block {
  std::vector<Vertex> vertices;
  std::vector<Secondary> secondary;
  // Keep misses as well as collisions. An inserted part can turn a
  // previously escaping photon into a new contribution to the detector.
  std::vector<std::array<Vec, 2>> flights;
  bool reused = false;
};

struct Edit {
  Vec lo, hi;

  bool overlaps(Vec a, Vec b, double margin) const {
    // Clip the finite segment against the expanded box. Closed intervals
    // also reject tangent rays, zero-length paths and endpoints inside it.
    double near = 0, far = 1;
    auto axis = [&](double u, double v, double lower, double upper) {
      lower -= margin;
      upper += margin;
      if (u == v)
        return lower <= u && u <= upper;
      const double t = (lower - u) / (v - u), s = (upper - u) / (v - u);
      near = std::max(near, std::min(t, s));
      far = std::min(far, std::max(t, s));
      return near <= far;
    };
    return axis(a.x, b.x, lo.x, hi.x) && axis(a.y, b.y, lo.y, hi.y) &&
           axis(a.z, b.z, lo.z, hi.z);
  }
};

struct Cloud {
  std::shared_ptr<const Tables> physics;
  const void *owner;
  std::uint64_t revision, seed;
  World world;
  std::vector<Vec> origins;
  std::vector<unsigned> mapping;
  double energy, cutoff, first_flight_bias;
  Vec cone_axis{};
  double cone_fraction = 0., cone_probability = 0.;
  std::size_t samples, blocks_per_source;
  std::vector<Block> blocks;
  bool record_flights = false;
  std::vector<Edit> edits;

  bool clear(Vec a, Vec b, double radius = 0) const {
    for (const auto &box : edits)
      if (box.overlaps(a, b, radius))
        return false;
    return true;
  }

  bool can_reuse(const Cloud &prior) const {
    auto equal = [](Vec a, Vec b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    return record_flights && prior.record_flights && !edits.empty() &&
           owner == prior.owner && revision == prior.revision + 1 &&
           physics == prior.physics && seed == prior.seed && energy == prior.energy &&
           equal(cone_axis, prior.cone_axis) && cone_fraction == prior.cone_fraction &&
           cone_probability == prior.cone_probability &&
           cutoff == prior.cutoff && samples == prior.samples && mapping == prior.mapping &&
           equal(world.lo, prior.world.lo) && equal(world.hi, prior.world.hi) &&
           std::equal(origins.begin(), origins.end(), prior.origins.begin(), prior.origins.end(),
                      equal);
  }

  bool retain(std::size_t b, const Block &prior) {
    for (const auto &ray : prior.flights)
      if (!clear(ray[0], ray[1]))
        return false;
    blocks[b] = prior;
    blocks[b].reused = true;
    return true;
  }

  std::size_t bytes() const {
    std::size_t size =
        sizeof(*this) + origins.capacity() * sizeof(Vec) + blocks.capacity() * sizeof(Block);
    for (const auto &b : blocks)
      size += b.vertices.capacity() * sizeof(Vertex) + b.secondary.capacity() * sizeof(Secondary)
              + b.flights.capacity() * sizeof(std::array<Vec, 2>);
    return size + edits.capacity() * sizeof(Edit);
  }
  std::size_t collisions() const {
    std::size_t n = 0;
    for (const auto &b : blocks)
      n += b.vertices.size();
    return n;
  }

  // Optional local bremsstrahlung approximation. Draw one charged-particle
  // source from the interaction probabilities, independently of the outgoing
  // photon sampled below. This is a linear intensity score, not a coincidence
  // or charged-particle transport model.
  template <class Trace>
  Secondary bremsstrahlung(Vec p, Vec incoming, double energy, unsigned m, Tables::Energy e,
                           double total, double compt, double rayl, double fluorescent_energy_rate,
                           double pair, Trace &trace, Random &rng) const {
    // A local model is inappropriate in air, where electron ranges can be metres.
    if (!m || energy <= cutoff)
      return {};
    const double reaction = total * rng.uniform();
    if (reaction < rayl)
      return {};
    double kinetic, multiplicity = 1;
    Vec direction = incoming;
    if (reaction < rayl + compt) {
      const double cosine = physics->sample_cosine(m, e, 0, rng);
      const double scattered = compton(energy, cosine);
      kinetic = energy - scattered;
      if (kinetic <= cutoff)
        return {};
      const auto momentum = incoming * energy - around(incoming, cosine, 2 * pi * rng.uniform()) * scattered;
      direction = momentum * (1 / momentum.norm());
    } else if (reaction < rayl + compt + pair) {
      // Equal energy sharing, using the electron yield for both charges.
      kinetic = 0.5 * energy - electron_mass_keV;
      multiplicity = 2;
    } else {
      const double photo = total - rayl - compt - pair;
      if (photo <= 0)
        return {};
      kinetic = energy - fluorescent_energy_rate / photo;
    }
    if (!(kinetic > cutoff))
      return {};
    const auto start = physics->electron(m, kinetic, &Tables::Stopping::kinetic);
    const auto &layers = trace(p, direction, std::min(start.range, world.exit(p, direction))).layers;
    if (layers.empty() || layers.front().material != m || layers.front().begin > 1e-8)
      return {};
    // Energy-normalized Kramers continuum 2 Y(T) (1 - k/T) / k.
    // A logarithmic draw cancels the 1/k factor. For a thin layer subtract
    // the continuum the escaping electron would still produce at rest.
    const double span = std::log(kinetic / cutoff);
    const double k = cutoff * std::exp(span * rng.uniform());
    double spectrum = start.yield * (1 - k / kinetic);
    // A CAD partition is not an escape surface. Path::finish coalesces
    // overlapping solids, but leaves exactly abutting pieces separate.
    double end = layers.front().end;
    for (std::size_t i = 1; i < layers.size(); ++i) {
      if (layers[i].material != m || layers[i].begin > end)
        break;
      end = layers[i].end;
    }
    const double residual = start.range - end;
    if (residual > 0) {
      const auto out = physics->electron(m, residual, &Tables::Stopping::range);
      if (k < out.kinetic)
        spectrum -= out.yield * (1 - k / out.kinetic);
    }
    return {k, total * multiplicity * 2 * span * std::max(0., spectrum)};
  }

  template <class Trace> void launch(std::size_t b, Trace &trace) {
    auto &vertices = blocks[b].vertices;
    const auto source = b / blocks_per_source, shard = b % blocks_per_source;
    const auto first = samples * shard / blocks_per_source;
    const auto end = samples * (shard + 1) / blocks_per_source;
    if (end - first > std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("photon block exceeds history index range");
    const auto &tables = *physics;
    const auto source_seed = Random::mix(seed + source);
    const double rotation = Random(source_seed).uniform();
    vertices.reserve((end - first) * 2);
    for (std::size_t n = first; n < end; ++n) {
      const auto history_seed = Random::mix(source_seed ^ Random::mix(n + 1));
      Random rng(history_seed);
      Random secondary_rng(history_seed ^ 0xe289f12a62317c4bULL);
      Vec p = origins[source];
      // Stratified polar cosine, with an independent random azimuthal
      // rotation of a golden-angle lattice for each source element.
      const double u = (n + rng.uniform()) / samples;
      const double phi = 2 * pi * std::fmod(rotation + 0.6180339887498949 * n, 1.0);
      double e = energy;
      double weight = 1;
      Vec dir;
      if (cone_probability > 0) {
        // Invert the two-piece CDF of the isotropic / cone mixture.
        // The Jacobian is the importance weight. Even the complementary
        // solid angle stays sampled, including paths back into the room.
        const bool inside = u < cone_probability;
        weight = inside ? cone_fraction / cone_probability
                        : (1 - cone_fraction) / (1 - cone_probability);
        const double polar = inside ? u * weight
                                    : cone_fraction + (u - cone_probability) * weight;
        dir = around(cone_axis, 1 - 2 * polar, phi);
      } else {
        const double cosine = 1 - 2 * u;
        const double sine = std::sqrt(std::max(0.0, 1 - cosine * cosine));
        dir = {sine * std::cos(phi), sine * std::sin(phi), cosine};
      }
      bool first = true;
      // Compton recoil, Rayleigh and fluorescence cannot upscatter.
      // Once the receiver is blind, no later collision can contribute.
      while (e >= cutoff) {
        const auto bracket = tables.bracket(e);
        const double length = world.exit(p, dir);
        if (!(length > 0))
          break;
        double flight;
        unsigned material = 0;
        const bool hit = trace(p, dir, length).collide(
            tables, bracket, rng, length, flight, material, first ? first_flight_bias : 0., weight);
        if (record_flights)
          blocks[b].flights.push_back({p, p + dir * (hit ? flight : length)});
        if (!hit)
          break;
        first = false;
        p = p + dir * flight;
        const double total = tables.rate(material, bracket);
        const double compt = tables.rate(material, bracket, 1),
                     rayl = tables.rate(material, bracket, 2);
        const double alpha = tables.rate(material, bracket, 3),
                     beta = tables.rate(material, bracket, 4);
        // Track the expected number of outgoing photons. Each produced
        // positron annihilates at rest at this vertex. For linear scores a
        // single isotropic representative carries the weight of both photons.
        const double annihilation = 2 * tables.rate(material, bracket, 5);
        Secondary extra;
        if (!tables.stopping.empty()) {
          const auto &lines = tables.lines[material];
          extra = bremsstrahlung(p, dir, e, material, bracket, total, compt, rayl,
                                 alpha * lines[0] + beta * lines[1], 0.5 * annihilation, trace,
                                 secondary_rng);
        }
        const double base = compt + rayl + alpha + beta + annihilation;
        const double scatter = base + extra.rate;
        if (scatter <= 0)
          break;
        if (!tables.stopping.empty())
          blocks[b].secondary.push_back(extra);
        vertices.push_back({p, dir, e, weight / total, material,
                            static_cast<std::uint32_t>(n - first)});
        weight *= scatter / total;
        // Russian roulette avoids a truncation bias in long low-weight paths.
        if (weight < 0.1) {
          if (rng.uniform() >= weight / 0.1)
            break;
          weight = 0.1;
        }
        const double choice = rng.uniform() * scatter;
        if (choice < compt + rayl) {
          const int channel = choice < compt ? 0 : 1;
          const double u = tables.sample_cosine(material, bracket, channel, rng);
          if (channel == 0)
            e = compton(e, u);
          dir = around(dir, u, 2 * pi * rng.uniform());
        } else if (choice >= base && extra.rate > 0) {
          e = extra.energy;
          dir = around({0, 0, 1}, 1 - 2 * rng.uniform(), 2 * pi * rng.uniform());
        } else {
          e = choice < compt + rayl + alpha + beta
                  ? tables.lines[material][choice < compt + rayl + alpha ? 0 : 1]
                  : electron_mass_keV;
          dir = around({0, 0, 1}, 1 - 2 * rng.uniform(), 2 * pi * rng.uniform());
        }
      }
    }
  }
};

struct Response {
  const double *grid;
  const double *area;
  std::size_t energies, bins, angles = 1;
  std::vector<Vec> fronts;
  double minimum_distance, radius;

  Response(const Array &knots, const Array &values, double minimum, double r, double emitted,
           std::vector<Vec> axes)
      : grid(knots.data()), area(values.data()), fronts(std::move(axes)),
        minimum_distance(minimum), radius(r) {
    const int axis = fronts.empty() ? 0 : 1;
    if (knots.ndim() != 1 || knots.size() < 2 || values.ndim() != 2 + axis ||
        values.shape(axis) != knots.size() || values.shape(axis + 1) < 1 || !std::isfinite(minimum) ||
        minimum <= 0 || !std::isfinite(r) || r < 0)
      throw std::invalid_argument("invalid detector response in scatter calculation");
    energies = knots.size();
    bins = values.shape(axis + 1);
    if (axis) {
      if (values.shape(0) < 2)
        throw std::invalid_argument("at least two incidence angles are required");
      angles = values.shape(0);
      for (auto &front : fronts) {
        const auto length = std::hypot(front.x, front.y, front.z);
        if (!(length > 0 && std::isfinite(length)))
          throw std::invalid_argument("invalid receiver front direction");
        front = {front.x / length, front.y / length, front.z / length};
      }
    }
    for (std::size_t i = 0; i < energies; ++i)
      if (!std::isfinite(grid[i]) || grid[i] <= 0 || (i && grid[i] <= grid[i - 1]))
        throw std::invalid_argument("invalid response energy grid");
    if (emitted < grid[0] || emitted > grid[energies - 1])
      throw std::invalid_argument("detector does not cover emission energy");
    for (std::size_t i = 0; i < angles * energies * bins; ++i)
      if (!std::isfinite(area[i]) || area[i] < 0)
        throw std::invalid_argument("invalid effective area");
  }

  // Linear interpolation commutes with summation. For a high-channel
  // spectrometer, accumulate at two adjacent incident-energy knots per
  // deposit and fold the pulse-height response just once after reduction.
  bool defer_folding() const { return bins > 2 * angles * energies; }
  std::size_t width() const { return defer_folding() ? angles * energies : bins; }

  // On a clear path the aperture integral is exact for a response affine
  // in the incidence cosine. A narrow angular peak can lie between all
  // pilot rays even when transmission is perfectly uniform. Bound its
  // departure from that affine case at the intervening table knots.
  int angular_pairs(double energy, Vec diff, double distance, std::size_t probe) const {
    if (angles <= 2)
      return 0;
    const double c = std::clamp(-diff.dot(fronts[probe]) / distance, -1., 1.);
    const double r = radius / distance;
    const double edge = std::sqrt(std::max(0., 1 - r*r));
    const double extent = r * std::sqrt(std::max(0., 1 - c*c));
    const double scale = (angles - 1) * 0.5;
    const double lo = c <= -edge ? 0. : scale * std::max(0., 1 + c*edge - extent);
    const double hi = c >= edge ? 2 * scale : scale * std::min(2., 1 + c*edge + extent);
    const auto first = static_cast<std::size_t>(lo) + 1;
    if (first >= hi)
      return 0;
    const auto upper = std::upper_bound(grid, grid + energies - 1, energy) - grid;
    const double f = (energy - grid[upper - 1]) / (grid[upper] - grid[upper - 1]);
    int pairs = 0;
    for (std::size_t b = 0; b < bins; ++b) {
      auto knot = [&](std::size_t i) {
        const auto k = (i * energies + upper) * bins + b;
        return (1 - f) * area[k - bins] + f * area[k];
      };
      auto sample = [&](double x) {
        const auto i = std::min(static_cast<std::size_t>(x), angles - 2);
        return (1 - (x - i)) * knot(i) + (x - i) * knot(i + 1);
      };
      const double left = sample(lo), right = sample(hi);
      double peak = std::max(left, right), bend = 0.;
      for (auto i = first; i < hi; ++i) {
        const double v = knot(i);
        const double linear = left + (right - left) * ((i - lo) / (hi - lo));
        peak = std::max(peak, v);
        bend = std::max(bend, std::abs(v - linear));
      }
      if (bend > 0.2 * peak)
        return 2048;
      if (bend > 0.01 * peak)
        pairs = 512;
    }
    return pairs;
  }

  void deposit(double energy, double fluence, double *out, Vec incoming, std::size_t probe) const {
    // Below the first response knot the detector is explicitly blind.
    if (energy < grid[0] || fluence == 0)
      return;
    const auto hi = std::upper_bound(grid, grid + energies - 1, energy) - grid;
    const double f = (energy - grid[hi - 1]) / (grid[hi] - grid[hi - 1]);
    auto add = [&](std::size_t k, double w) {
      if (defer_folding()) {
        out[k - 1] += w * (1 - f);
        out[k] += w * f;
        return;
      }
      for (std::size_t b = 0; b < bins; ++b)
        out[b] += w * ((1 - f) * area[(k - 1) * bins + b] + f * area[k * bins + b]);
    };
    if (fronts.empty()) {
      add(hi, fluence);
      return;
    }
    // The detector front points outwards; a head-on ray travels against it.
    // Each angular slice is an effective area, including projection.
    const double cosine = std::clamp(-incoming.dot(fronts[probe]), -1., 1.);
    const double position = (1 + cosine) * 0.5 * (angles - 1);
    const auto lower = std::min(static_cast<std::size_t>(position), angles - 2);
    const double fraction = position - lower;
    add(lower * energies + hi, fluence * (1 - fraction));
    add((lower + 1) * energies + hi, fluence * fraction);
  }

  // Divide the probe solid-angle fraction by its projected area. In the
  // point limit this is the usual inverse-square kernel. A finite probe is
  // transparent. Score the path only to its first intersection.
  double ray(Vec displacement, double distance, double u, double v, Vec &dir,
             double &length) const {
    dir = distance > 0 ? displacement * (1.0 / distance) : Vec{0, 0, 1};
    if (radius == 0) {
      length = distance;
      const double r = std::max(minimum_distance, distance);
      return 1.0 / (4 * pi * r * r);
    }
    if (distance <= radius) {
      length = 0;
      return 0;
    }
    const double ratio = radius / distance;
    const double divisor = 1 + std::sqrt(std::max(0.0, 1 - ratio * ratio));
    const double dcos = u * ratio * ratio / divisor;
    dir = around(dir, 1 - dcos, 2 * pi * v);
    length =
        distance * (1 - dcos) -
        std::sqrt(std::max(0.0, radius * radius - distance * distance * dcos * (2 - dcos)));
    return 1.0 / (2 * pi * distance * distance * divisor);
  }
};

// A thin plate viewed edge-on can miss every pilot ray. Test the convex
// hull of the source and receiver ball against the instance's three pairs
// of bounding planes before accepting an apparently uniform aperture.
struct NarrowPart {
  struct Axis {
    Vec normal;
    double lower, upper;
  };
  std::array<Axis, 4> axes{};
  int axis_count = 3;
  Edit world_bounds;

  int grazing_pairs(Vec origin, Vec diff, double distance, double radius) const {
    // The expanded local planes can admit a corner further than one
    // radius from the center segment, especially after rotation. Respect
    // the world-space envelope used to invalidate cached direct scores.
    if (!world_bounds.overlaps(origin, origin + diff, radius))
      return 0;
    double near = 0, far = 1;
    auto clip = [&](double a, double b) {
      // Clip to a nonnegative signed distance, linear along the center ray.
      if (a < 0 && b < 0)
        return false;
      if (a < 0)
        near = std::max(near, a / (a - b));
      else if (b < 0)
        far = std::min(far, a / (a - b));
      return near <= far;
    };
    double thickness = radius;
    for (int i = 0; i < axis_count; ++i) {
      const auto &axis = axes[i];
      const double a = origin.dot(axis.normal), d = diff.dot(axis.normal);
      // At fractional distance t, every ray is at most t*radius from the axis.
      if (!clip(a - axis.lower, a + d + radius - axis.lower) ||
          !clip(axis.upper - a, axis.upper - a - d + radius))
        return 0;
      if (std::abs(d) <= 0.3 * distance + radius)
        thickness = std::min(thickness, axis.upper - axis.lower);
    }
    // Reserve the denser lattice for widths below one tenth of the
    // projected radius. Broader frame parts use the regular shadow rule.
    if (thickness < 0.1 * radius * far)
      return 2048;
    return thickness < 0.5 * radius * far ? 512 : 0;
  }
};

template <class Trace>
void score_direct(const Cloud &cloud, const Response &response, const std::vector<Vec> &targets,
                  const std::vector<bool> &check_beyond, const std::vector<NarrowPart> &narrow,
                  std::size_t source, Trace &trace,
                  double *out, const bool *reuse) {
  const auto e = cloud.physics->bracket(cloud.energy);
  const Vec origin = cloud.origins[source];
  for (std::size_t j = 0; j < targets.size(); ++j) {
    // The deterministic aperture mask covers only this direct term.
    // Collision blocks require their own flight and cone checks.
    if (reuse && reuse[source * targets.size() + j]) {
      out += response.width();
      continue;
    }
    const Vec diff = targets[j] - origin;
    const double d = diff.norm();
    if (response.radius > 0 && d <= response.radius)
      throw std::invalid_argument("source inside finite detector probe");
    if (d == 0 && !response.fronts.empty())
      throw std::invalid_argument("incidence is undefined at a point source");
    double low = 1, high = 0, geometric = 0;
    auto transmission = [&](double u, double angle, double weight) {
      Vec dir;
      double length;
      geometric = response.ray(diff, d, u, angle, dir, length);
      const double t = length > 0
                           ? trace(origin, dir, length, check_beyond[j]).transmission(*cloud.physics, e)
                           : 1.0;
      if (!response.fronts.empty())
        response.deposit(cloud.energy, geometric * t * weight, out, dir, j);
      return t;
    };
    if (response.radius == 0) {
      const double t = transmission(0, 0, 1);
      if (response.fronts.empty())
        response.deposit(cloud.energy, geometric * t, out, {}, j);
    } else {
      // Gauss-Radau in normalized solid angle, including the outer rim.
      // Opposite azimuths give equal weight to both halves of the cone.
      const double rotation = std::fmod(0.4142135623730951 * (source + 0.5), 1.0);
      auto ring = [&](double u, int n, double phase, double weight) {
        const double fraction = weight / (36 * n);
        double sum = 0;
        auto record = [&](double t) {
          low = std::min(low, t);
          high = std::max(high, t);
          sum += t;
        };
        // Keep the four-ray inner rule scalar. The next two rings have
        // eight and sixteen rays and can use complete Embree packets.
        int first = 0;
        for (; first + 8 <= n; first += 8) {
          std::array<Vec, 8> dirs;
          std::array<double, 8> lengths;
          for (int k = 0; k < 8; ++k) {
            const double v = rotation + phase + double(first + k) / n;
            geometric = response.ray(diff, d, u, v, dirs[k], lengths[k]);
          }
          const auto t = trace.aperture(origin, dirs, lengths, check_beyond[j], *cloud.physics, e);
          for (int k = 0; k < 8; ++k) {
            record(t[k]);
            if (!response.fronts.empty())
              response.deposit(cloud.energy, geometric * t[k] * fraction, out, dirs[k], j);
          }
        }
        for (int i = first; i < n; ++i)
          record(transmission(u, rotation + phase + double(i) / n, fraction));
        return sum / n;
      };
      const double inner = ring((4 - std::sqrt(6.)) / 10, 4, 0., 16 - std::sqrt(6.));
      const double mid = ring((4 + std::sqrt(6.)) / 10, 8, 1. / 32, 16 + std::sqrt(6.));
      const double rim = ring(1., 16, 1. / 64, 4.);
      double mean = ((16 - std::sqrt(6.)) * inner + (16 + std::sqrt(6.)) * mid + 4 * rim) / 36;
      // Treat partial shadows and rapid angular changes independently.
      int pairs = high - low > 0.025 * high + 0.0002 ? 512 : 0;
      pairs = std::max(pairs, response.angular_pairs(cloud.energy, diff, d, j));
      for (const auto &part : narrow)
        pairs = std::max(pairs, part.grazing_pairs(origin, diff, d, response.radius));
      if (pairs) {
        // Replace all pilot contributions, including their incident directions.
        if (!response.fronts.empty())
          std::fill_n(out, response.width(), 0.);
        double sum = 0;
        // Four opposite pairs per packet. Use the original radial samples,
        // azimuths and reduction order. Opposite rays share radius and
        // length and only need one trigonometric evaluation per pair.
        const auto axis = diff * (1.0 / d);
        const auto tangent = tangent_to(axis);
        const auto bitangent = axis.cross(tangent);
        const auto r = response.radius;
        const double ratio = r / d;
        const double span = ratio * ratio / (1 + std::sqrt(std::max(0., 1 - ratio * ratio)));
        for (int first = 0; first < pairs; first += 4) {
          std::array<Vec, 8> dirs;
          std::array<double, 8> lengths;
          for (int k = 0; k < 8; k += 2) {
            const int i = first + k / 2;
            const double dc = ((i + 0.5) / pairs) * span;
            const double phi = 2 * pi * (rotation + 0.30901699437494745 * i);
            const double c = 1 - dc;
            const auto lateral = (tangent * std::cos(phi) + bitangent * std::sin(phi)) *
                                 std::sqrt(std::max(0., 1 - c * c));
            dirs[k] = axis * c + lateral;
            dirs[k + 1] = axis * c - lateral;
            lengths[k] = lengths[k + 1] =
                d * c - std::sqrt(std::max(0., r * r - d * d * dc * (2 - dc)));
          }
          const auto t = trace.aperture(origin, dirs, lengths, check_beyond[j], *cloud.physics, e);
          for (int k = 0; k < 8; ++k) {
            sum += t[k];
            if (!response.fronts.empty())
              response.deposit(cloud.energy, geometric * t[k] * (0.5 / pairs), out, dirs[k], j);
          }
        }
        mean = sum / (2 * pairs);
      }
      if (response.fronts.empty())
        response.deposit(cloud.energy, geometric * mean, out, {}, j);
    }
    out += response.width();
  }
}

template <class Trace>
void score_collisions(const Cloud &cloud, const Response &response,
                      const std::vector<Vec> &targets, const std::vector<bool> &check_beyond,
                      std::size_t block, Trace &trace, double *out, bool previous_scores,
                      unsigned rayleigh_samples, bool paired_aperture,
                      std::size_t *rescored = nullptr) {
  const auto &tables = *cloud.physics;
  constexpr std::uint64_t aperture_domain = 0xf9f816cab41637aaULL;
  constexpr std::uint64_t phase_domain = 0x2eedbe4e2419beabULL;
  Random rng(Random::mix(block + cloud.seed + aperture_domain));
  std::uint64_t phase_seed = Random::mix(block + cloud.seed + phase_domain);
  std::uint64_t source_key = 0;
  std::size_t first = 0;
  if (paired_aperture) {
    // Mix seed and source separately. Adding a block index to the run seed
    // can give identical scores' random streams in nearby runs.
    const auto source = block / cloud.blocks_per_source;
    first = cloud.samples * (block % cloud.blocks_per_source) / cloud.blocks_per_source;
    source_key = Random::mix(Random::mix(cloud.seed ^ aperture_domain) ^ source);
  }
  std::size_t start = 0;
  const auto &shard = cloud.blocks[block];
  if (rescored)
    *rescored = targets.size();
  std::vector<unsigned char> skip;
  if (previous_scores && shard.reused) {
    // The random aperture sample belongs to a vertex, not to a particular
    // receiver. Recompute all contributions to any possibly affected probe.
    skip.resize(targets.size(), 1);
    bool changed = false;
    for (std::size_t j = 0; j < targets.size(); ++j)
      for (const auto &vertex : shard.vertices)
        if (!cloud.clear(vertex.position, targets[j], response.radius)) {
          skip[j] = 0;
          changed = true;
          std::fill_n(out + j * response.width(), response.width(), 0.);
          break;
        }
    if (rescored)
      *rescored = std::count(skip.begin(), skip.end(), 0);
    if (!changed)
      return;
  } else if (previous_scores) {
    std::fill_n(out, targets.size() * response.width(), 0.);
  }
  for (std::size_t i = 0; i < shard.vertices.size(); ++i) {
    const auto &v = shard.vertices[i];
    if (paired_aperture && (!i || shard.vertices[i - 1].history != v.history)) {
      // Couple equal histories across poses and response cutoffs. A change
      // of path length must not shift the aperture samples of later photons.
      start = i;
      const auto seed = Random::mix(source_key ^ (first + v.history));
      rng = Random(seed);
      if (rayleigh_samples)
        phase_seed = Random::mix(seed ^ phase_domain);
    }
    // All tracked reactions conserve or reduce the photon energy.
    if (v.energy < response.grid[0])
      continue;
    const auto e = tables.bracket(v.energy);
    const auto m = v.material;
    const double compt = tables.rate(m, e, 1), rayl = tables.rate(m, e, 2);
    double u = 0, phi = 0;
    if (response.radius > 0) {
      u = rng.uniform();
      phi = rng.uniform();
    }
    for (std::size_t j = 0; j < targets.size(); ++j) {
      if (!skip.empty() && skip[j])
        continue;
      Vec dir;
      double length;
      const Vec diff = targets[j] - v.position;
      double geom = response.ray(diff, diff.norm(), u, phi, dir, length);
      if (geom == 0)
        continue;
      const Path &path = trace(v.position, dir, length, v.material != 0 && check_beyond[j]);
      const double cosine = std::clamp(v.incoming.dot(dir), -1., 1.);
      const auto k = tables.phase_index(cosine);
      // Marginalize all possible outgoing reactions at this collision.
      // The continuation process sampled by launch() is independent of
      // this conditional, uncollided last flight to a probe.
      const double weight = v.weight * geom / cloud.samples;
      auto contribute = [&](double energy, double rate) {
        if (energy < response.grid[0] || energy < tables.energies.front() || rate <= 0)
          return;
        const auto new_energy = energy == v.energy ? e : tables.bracket(energy);
        const double attenuation = path.transmission(tables, new_energy);
        response.deposit(energy, weight * rate * attenuation, out + j * response.width(), dir, j);
      };
      contribute(compton(v.energy, cosine), compt * tables.phase(m, e, 0, k));
      // Within two probe radii of the incident ray, a uniform direction
      // over the aperture can miss the very narrow forward Rayleigh peak.
      // Mix the aperture proposal with samples from the full angular law.
      // For either sample, the ratio q_phase/q_aperture on the cap is
      // the phase relative to isotropic times the solid angle fraction.
      const double phase = tables.phase(m, e, 1, k);
      const double axial = diff.dot(v.incoming);
      const double h2 = response.radius * response.radius;
      const bool split = rayleigh_samples && h2 > 0 && rayl > 0 && axial > 0 &&
                         diff.dot(diff) - axial * axial < 4 * h2;
      const double density = split ? rayleigh_samples * geom * pi * h2 : 0.;
      contribute(v.energy, rayl * phase / (1 + density * phase));
      for (int line = 0; line < 2; ++line)
        contribute(tables.lines[m][line], tables.rate(m, e, 3 + line));
      if (v.energy >= 2 * electron_mass_keV)
        contribute(electron_mass_keV, 2 * tables.rate(m, e, 5));
      if (!shard.secondary.empty())
        contribute(shard.secondary[i].energy, shard.secondary[i].rate);
      // Sample after all other channels. Tracing a proposal reuses the
      // scratch space containing the uniform-aperture path.
      if (split) {
        Random extra(phase_seed ^ Random::mix(i - start));
        for (unsigned n = 0; n < rayleigh_samples; ++n) {
          const double c = tables.sample_cosine(m, e, 1, extra);
          const Vec next = around(v.incoming, c, 2 * pi * extra.uniform());
          const double t = diff.dot(next);
          const double disc = t * t - (diff.dot(diff) - h2);
          if (t <= 0 || disc < 0)
            continue;
          const double l = t - std::sqrt(disc);
          const auto &leg = trace(v.position, next, l, v.material != 0 && check_beyond[j]);
          const double p = tables.phase(m, e, 1, tables.phase_index(c));
          const double score = weight * rayl * p / (1 + density * p);
          response.deposit(v.energy, score * leg.transmission(tables, e), out + j * response.width(),
                           next, j);
        }
      }
    }
  }
}

} // namespace photon
