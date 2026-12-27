# Native Embree backend

The `_radcounter_embree` module traces finite source-to-detector segments
through closed triangle meshes. It accumulates distance by material and evaluates
`exp(-sum(mu * distance))` independently for each energy. It also exposes the
collision-history and detector scoring operations of the
[multiple-scattering model](radiation_model.md).

The public model owns its collision and scoring caches. If calling
`Scene.score_photons` directly, set `previous_scores=True` only for the
same score buffer, probe order and poses, aperture radius, response,
Rayleigh setting and `paired_aperture` scheme on a valid retained cloud.
The native array stores scores without the sampling configuration.
Use a fresh buffer after a change to those inputs.

Rebuild the extension and use the matching packaged interaction table when
updating photon transport. The sixth coefficient is the pair-conversion
rate. A photon cloud records the first-flight sampling choice. A moving
detector can rescore that cloud. After a small edit, the runtime checks
individual photon flights and detector cones against the edited bounds
before keeping a contribution. It also checks revision continuity and the
transport inputs. See [reuse and uncertainty](radiation_model.md#reuse-and-uncertainty).
The `uncollided` control traces only direct rays with the same cross sections,
probe aperture and material resolution as the collision solver.
Optional local bremsstrahlung loads `electron_stopping.npz` on demand.

For more than twice as many pulse channels as incident energy knots, the
native scorer accumulates linear interpolation weights on the incident grid.
One matrix multiplication per source and receiver then replaces a full
channel loop at every collision. The four-bin counter keeps its direct
accumulation. The two paths are compared in the scattering tests.

## Prerequisite

Install Embree 4 with its CMake package visible through `CMAKE_PREFIX_PATH` or
`embree_DIR`. Python build tooling is acquired through `uv`; do not install it with
`pip`.

```bash
export RADCOUNTER_HOST_ENV_NO_ROS=1
source scripts/host_env.sh
./scripts/build_native.sh
export PYTHONPATH="$PWD/build/native/python${PYTHONPATH:+:$PYTHONPATH}"
uv run python -c 'from radcounter.core.radiation.embree_native import native_embree_available; print(native_embree_available())'
```

Meshes are copied into native buffers. Call `commit()` after any geometry change.
The scene revision advances on each commit and can be included in transfer-cache
keys. Closed solids support segments beginning, ending or lying entirely inside
them, including overlapping materials and hollow shells with consistently wound
inner surfaces. The query may continue past its finite endpoint to identify an
exit; only material distance within the requested segment contributes attenuation.
This avoids treating a fully internal source/detector segment as empty space.

The live USD adapter reuses validated local meshes and material parameters.
USD notices invalidate the affected inputs on topology, material or composition
edits. Tessellated USD meshes use their float32 coordinates and Embree's
32-bit indices in the local cache. Polygon triangulation and topology validation
also support authored non-triangular faces. The adapter still reads transforms
at every synchronization so articulated motion can update the native instances.
In a fully resident scene, geometry edits record affected bounds and refresh
an old ray batch when requested. The adapter retraces the whole batch if its
change history has expired.

Selective refresh rejects segments whose endpoints lie outside the same box
face, then clips the remaining finite segments against the box. The adapter
pads changed bounds for the single-precision native rays and geometry. This
also refreshes a parallel ray whose double-precision coordinates put it just
outside a surface when the native coordinates round onto that surface.

The live ray-path cache keeps the most recently used batches within 128 MiB of
ray coordinates and path-length arrays and a maximum of 4,096 entries. Larger
individual batches are traced on demand. `ray_cache_payload_bytes` and
`ray_cache_entries` report the live cache allocation. Renderer, asset,
Embree scene and temporary ray-query memory are measured separately.

## Affine placements and adjacent materials

Geometric hit normals returned by Embree are in object coordinates, including
instanced hits ([Embree 4.3 ray-intersection contract](https://raw.githubusercontent.com/RenderKit/embree/v4.3.0/doc/src/api/rtcIntersect1.md)).
The backend stores each placement's inverse-transpose normal matrix and uses
world-space normals for solid entry/exit and thin-sheet incidence. Local closed
meshes must be outward wound; reflection does not require reversing their local
indices. Non-affine and singular placements are rejected before mutation.

An argument filter collects all boundary intersections, including coincident
interfaces between distinct material instances. Advancing the next ray origin
past one hit can incorrectly skip the second material at a shared interface.
Hits are ordered per instance, and duplicate triangle hits at one boundary are
coalesced at float intersection precision; different instances are never merged.
This follows the supported [Embree argument-filter API](https://raw.githubusercontent.com/RenderKit/embree/v4.3.0/doc/src/api/rtcInitIntersectArguments.md).

If the target lies within the scene bounds, boundary collection continues until
the ray has left those bounds. The ray origin and direction are unchanged, so
the extension does not reduce intersection precision on the original segment.
A first outward crossing identifies an origin inside a solid only if the
inverse-transformed origin also lies within that instance's local bounds.
This prevents an unmatched exit beyond the target in a distant CAD part from
adding a full segment of material. Later exits require a matching entry.
Both attenuation and photon collisions use this rule. Solid intervals are
clipped to the original length. The rule cannot close an open mesh. Supply
closed, outward-wound solids for scattering. The primary calculation also
supports explicit thin sheets and ignores sheet hits beyond the target.
Endpoint intersections within the query epsilon are suppressed to avoid
self-hits. Segments shorter than twice that epsilon (at least 2 micrometres)
are treated as zero length.

`tests/unit/test_native_instance_normals.py` checks rotated, scaled, sheared and
reflected placements, sheet incidence, adjacent materials, nested shells,
fully internal segments, reciprocity and 2,000 independent analytic box chords.
The dual-octant verification additionally tests all 64 Fe/Pb pairs against exact
radial shell lengths. Its USD geometry is supplied by the rotating-shield runtime;
it is explicitly kinematic component evidence, not articulated motor validation.
