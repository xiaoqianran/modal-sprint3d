# Landscape geometry: upstream-first implementation

Background preservation, model sampling, coarse occupancy and mesh export are
independent. The existing fast object path remains the default. No speculative
KDTree stitching, topology rejection thresholds or forced component joining.

## References and adaptation

- Pixal3D: https://github.com/TencentARC/Pixal3D/blob/28efad66fdcbd8174a8538d9baf71fe34fe4b6d2/inference.py
- TRELLIS.2: https://github.com/microsoft/TRELLIS.2/blob/main/o-voxel/o_voxel/postprocess.py
- CuMesh: https://github.com/JeffreyXiang/CuMesh/tree/12289e1062f0603f2f0d0771b02e1395d247f26f
- ComfyUI-Trellis2: https://github.com/visualbruno/ComfyUI-Trellis2/blob/main/nodes.py
- Hunyuan3D-2.1: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/hy3dshape/hy3dshape/postprocessors.py

The reference route calls the existing installed o_voxel postprocessor.
The clean route follows the native cleanup sequence from the locked TRELLIS.2
postprocessor, using the existing accelerated simplifier, UV atlas and bake.
Its two cleanup passes record per-operation timings and export a double-sided
material; it is an opt-in non-remesh route. The sparse-fill candidate adapts
the standard SciPy morphology idea used by ComfyUI-Trellis2 but retains every
original occupied voxel; no largest-component-only filtering or shell erosion.
PyMeshLab topology-constrained decimation (Hunyuan3D) is a later optional
comparison: not installed or added to the GPU image in this change. Voxel-to-mesh
from texture occupancy and multi-view reconstruction also remain separate
experiments, not silent replacements of the Pixal3D shape decoder.

## API and independent choices

```python
geometry = {
    "mode": "landscape",
    "mesh_route": "auto",
    "sparse_fill": "none",
    "face_budget": 1_000_000,
    "remesh_band": 1,
    "diagnostics": False,
}
model.generate.remote(image_bytes, job_id, 0, "volume", "preserve", geometry)
```

- object/auto: old adaptive remesh.
- landscape/auto: full native decoder resolution, existing accelerated bake.
- landscape/reference: installed o_voxel, remesh=True (Pixal3D-style export).
- landscape/clean: accelerated native CuMesh cleanup without remesh, based on TRELLIS.2.
- sparse_fill=none (default), fill_holes (enclosed voids), closing (one local
  morphological closing on the 32^3 support before coarse-shape conditioning).
  All are experimental; closing can still invent geometry in legitimate gaps.
- diagnostics=True: opt-in edge-connected surface metrics, not a production
  rejection gate. The optimized path measures individual stages; the opaque
  upstream postprocessor is measured before and after, not internally.
  UV seams are position-welded for measurement only. Large diagnostics use
  CPU memory; intermediate meshes above 8 million faces are explicitly marked
  skipped before transferring to CPU. Final GLB audit remains strict (20 million
  face hard limit); no invented topology metric is substituted.

Model quality is selected at **container load**, not by changing request-time
flags after LoRA folding. Model variants: student (default),
structure_teacher, shape_teacher (both coarse and fine teacher), teacher
(all four original teacher samplers). These reuse the existing Teacher
implementations and base weights; they are not a claim of bitwise official
Pixal3D inference (Sprint3D still has scheduling, seeds and export choices).

```python
teacher = modal.Cls.from_name(app_name, "Sprint3DModel")(model_quality="teacher")
teacher.generate.remote(image_bytes, job_id, 0, "volume", "preserve", geometry)
```

Non-default geometry and model quality are included in immutable request
identity; use fresh job IDs. No extra production App or dependency is necessary
for the implemented paths. Direct o_voxel compatibility with the locked wheel
and Teacher memory usage require GPU acceptance.

## Cloud acceptance and recovery

1. Run `python -m modal run scripts/cloud_acceptance.py` from the repo.
   The ephemeral CPU function reuses the production dependency image; locally
   only Git and Modal SDK are required. `--selection geometry` runs focused
   regression. The legacy training precision failures are reproducible at
   d60d262; do not weaken their assertions to pass inference acceptance.
2. Deploy a candidate to an isolated trial App for quality comparison; don't
   replace the production default until tested.
3. Plan default 27 jobs (9 variants Ã— t016/t014/t009):
   `python scripts/benchmark_landscape_geometry.py --images "D:\Users\yuminghui\Downloads\pic" --output outputs/landscape-upstream-001 --delivery huggingface`.
   Select fewer variants with `--variants object full_1m reference clean`;
   `full_2m` is optional. For model-only comparisons select `full_1m structure_teacher shape_teacher teacher`.
4. Submit the saved plan once:
   `python scripts/benchmark_landscape_geometry.py --output outputs/landscape-upstream-001 --submit`.
   Resume known calls with `--collect-only --poll-seconds 120`; never replay a
   partial batch. Committed Volume receipts are read before polling call IDs.
   Pending and uncertain submissions remain distinct from completed results.
5. Compare decoded and final topology and rendered results in Ego Lite
   (PBR, white model, wireframe, multiple angles; check backface culling).
   Compare image digest, seed, background policy and actual model quality.
   Inspect texture fidelity, latency, memory, delivery receipts and surface
   area, not simply component counts. Use a separate plan with
   `--background-mode preserve` to isolate background choice.

The implementation is intentionally not a large-terrain completion model.
Single-image occlusion and scene priors may still cause missing geometry.

## Acceptance evidence (RTX PRO 6000, 2026-11-29)

Full CPU regression: 279 passed, 2 skipped, 1 GPU test deselected, and the
same two training numerical-reference failures reproduced on d60d262.
Focused CPU regression including bounded collection: 91 passed.

On t016 the old stock Clean path took 653.35 s; the accelerated native
Clean path took 15.39 s. On t014 it took 9.64 s; on t009 it took 9.00 s.
These are pipeline wall times with diagnostics, not cold-start or upload
latency. Clean creates open boundaries and remains opt-in. Coarse fill/closing
are executable but do not reliably improve connected surface area: t014
largest-component area fell from 0.90 (full) to 0.60 (fill) and 0.54 (closing).
Do not enable either by default. On the first t016 comparison, shape_teacher
increased largest-component area from 0.78 to 0.94 and reduced components
from 8833 to 76. Ego Lite white-model screenshots show fewer fragments, but
some occluded surfaces remain missing. Treat it as a quality-priority option,
not a guarantee of complete scene geometry.

### Reproduce the shape comparison without confusing it with input coverage

The November t016 comparison used `auto` preprocessing (390¡Á390). The full-grid
student and shape-teacher arms both actually used resolution 1536. The student
already decoded 22,351 connected components before remeshing; the shape teacher
decoded 159. Their final GLBs had 8,833 vs 76 components. These measurements are
not a blind quality score. In a separate student object comparison on the same
input, `preserve` yielded a 1126¡Á1126 frame and 31,441 fine tokens vs 17,273
with `auto`; both used 1536. That pair does not measure teacher benefit.

For a held-out comparison put the new JPGs in a single directory, then plan
without starting any cloud jobs:

```sh
python scripts/benchmark_landscape_geometry.py --images INPUTS --output PLAN --samples courtyard-01 rail-02 --variants full_1m shape_teacher --background-mode preserve
```

Hold input, seed, preprocessing, mesh route and export settings fixed. Compare
white models at the same angles first, then PBR and depth/silhouette where
references exist. Use a flat PBR render and a camera move separately if the
complaint is a screen-space trail. The summary records input and preprocessing
identity, actual resolution, raw/selected token counts and export settings.
New receipts also carry the requested grid, token cap and whether it was
satisfied at the floor. Old receipts leave this record null rather than
inferring a runtime budget from today's configuration.
