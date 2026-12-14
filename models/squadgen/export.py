# /// script
# requires-python = ">=3.14"
# dependencies = ["mlx==0.32.5", "numpy>=2", "pyyaml>=6.0.4"]
# ///
"""Regenerate `artifacts/`: the three networks as one function, and the authors' quad extraction program.

`mesh2quads.mlx` holds four traces, selected by their arguments:

* points and normals (1, 4096, 3), then (1, 16384, 3) of each -> per-block conditioning (28, 4096, 1152)
* latent (1, 4096, 32), time (1,), conditioning -> velocity
* latent -> decoder features (1, 4096, 512)
* features, query points (1, 25000, 3) -> fields (25000, 8)

`mesh2quads.extraction` is the extraction program of the authors' QuadTools with `EDITS`. Its build needs
`brew install cmake ninja libomp`.

The check compares the velocity and the fields with PyTorch's from `reference.py`, within 3%.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned
from standalone.checks import reference_run, require, run_export
from standalone.exported import imported, relative_error, tracing

import native

FUNCTION = HERE / "artifacts" / "mesh2quads.mlx"
EXTRACTION = FUNCTION.with_suffix(".extraction")
POINTS = 4096
QUERIES = 25000
# Apple's compiler ships without OpenMP.
OPENMP = "/opt/homebrew/opt/libomp"
CONSTRUCTOR = (
    "EdgeCollapseInfo(PolyMesh &polymesh = PolyMesh(), PolyMesh",
    "EdgeCollapseInfo() : EdgeCollapseInfo(*std::make_unique<PolyMesh>()) {} "
    "// Only Microsoft's compiler accepts the default.\n        EdgeCollapseInfo(PolyMesh &polymesh, PolyMesh",
)
EDITS = {
    "CMakeLists.txt": (("QuadTools SHARED", "QuadTools STATIC"),),
    "driver/quadextraction_main.cpp": (
        ('if (GetFileExtension(featurefile) != "npz")', "if (false) // The app writes a folder of npy files."),
    ),
    "src/meshlib/Mesh3D.cpp": (
        (
            ("HE_vert<Real> *hvtmp = vedges[0];", "vedges[1] = hvtmp;"),
            "if (vedges.size() > 1) // Not where a border touches itself and the rest of it is in a list already.\n"
            "\t\t\t\t\tstd::swap(vedges[0], vedges[1]);",
        ),
    ),
    "src/quadlib/quadextraction/cdfdcdf2quadmesh.h": (
        ("m_verbose = true;", "m_verbose = true, check_unlabeled_faces = false;"),
        (
            "    std::vector<ptrdiff_t> cluster_center_face_ids;\n",
            """\
    std::vector<ptrdiff_t> cluster_center_face_ids;
    std::set<ptrdiff_t> middle_vertices; // Of borders that join the same two corners as another border
""",
        ),
    ),
    "src/quadlib/quadextraction/cdfdcdf2quadmesh.cpp": (
        ("#include <set>\n", "#include <map>\n#include <set>\n"),
        ("npy::inpzstream input(featurefile);", 'std::ifstream input(featurefile + "/cdf.npy");'),
        ('input.read<float>("', 'npy::tensor<float>(featurefile + "/', 5),
        (
            "            if (!corrected)\n",
            """\
            // As in the steps before, a cluster must not meet itself at a vertex: its polygon would repeat the corner.
            if (corrected && check_unlabeled_faces && has_nonmanifold_vertex(i))
            {
                face_cluster_ids[i] = 0;
                corrected = false;
            }
            if (!corrected)
""",
        ),
        (
            "                face_cluster_ids[i] = face_cluster_ids[he->pair->face->id];\n                break;\n",
            """\
                face_cluster_ids[i] = face_cluster_ids[he->pair->face->id];
                if (!check_unlabeled_faces || !has_nonmanifold_vertex(i))
                    break;
                face_cluster_ids[i] = 0;
""",
        ),
        (
            "(is_boundary_vertex && vertex_feature_tag[i]))\n",
            "(is_boundary_vertex && vertex_feature_tag[i]) || middle_vertices.count(i))\n",
        ),
        (
            "    std::vector<size_t> poly_vertex_ids;\n",
            """\
    std::vector<size_t> poly_vertex_ids;
    std::map<std::pair<size_t, size_t>, ptrdiff_t> middles; // From corner to corner; -1 where they share a mesh edge
    const size_t middle_count = middle_vertices.size();
""",
        ),
        (
            "                poly_vertex_ids.clear();\n",
            """\
                poly_vertex_ids.clear();
                struct Corner
                {
                    size_t id;
                    bool alone;                  // No cluster is across up to the next corner.
                    std::vector<ptrdiff_t> side; // The vertices up to the next corner
                };
                std::vector<Corner> corners;
""",
        ),
        ("poly_vertex_ids.push_back(static_cast<size_t>(", "corners.push_back({static_cast<size_t>("),
        ("vertex_new_ids[edge->pair->vert->id]));\n", "vertex_new_ids[edge->pair->vert->id]), true, {}});\n"),
        (
            "                    edge->tag = true;\n                    auto next_edge",
            """\
                    if (edge->pair->face && face_cluster_ids[edge->pair->face->id] >= 0)
                        corners.back().alone = false;
                    if (vertex_new_ids[edge->pair->vert->id] < 0)
                        corners.back().side.push_back(edge->pair->vert->id);
                    edge->tag = true;
                    auto next_edge""",
        ),
        (
            "                if (poly_vertex_ids.size() >= 3)\n",
            """\
                // Where the border leaves a corner and returns to it past only holes and faces without a cluster, cut
                // that loop: no other polygon has its edges. If the whole border is such, which loop is a hole is
                // unknown, so cut only a loop without other corners.
                const auto meeting = [](const auto &corner) { return !corner.alone; };
                const bool meets = std::any_of(corners.begin(), corners.end(), meeting);
                for (size_t i = 0, k = 1; i < corners.size();)
                {
                    const size_t count = corners.size(), j = (i + k) % count;
                    if (k == (meets ? count : std::min<size_t>(count, 2)) || !corners[(i + k - 1) % count].alone)
                        ++i, k = 1;
                    else if (corners[i].id != corners[j].id)
                        ++k;
                    else
                    {
                        corners.erase(corners.begin() + i, i < j ? corners.begin() + j : corners.end());
                        if (j < i)
                            corners.erase(corners.begin(), corners.begin() + j);
                        i = 0, k = 1;
                    }
                }
                for (const auto &corner : corners)
                    poly_vertex_ids.push_back(corner.id);
                for (size_t i = 0; corners.size() >= 3 && i < corners.size(); i++)
                {
                    const auto &side = corners[i].side;
                    const ptrdiff_t middle = side.empty() ? -1 : side[side.size() / 2];
                    const auto ends = std::pair(corners[i].id, corners[(i + 1) % corners.size()].id);
                    const auto [other, added] = middles.emplace(ends, middle);
                    if (!added)
                        middle_vertices.insert(std::max(middle, other->second));
                }
                if (poly_vertex_ids.size() >= 3)
""",
        ),
        (
            "        return;\n    }\n\n    // collaspe short edges",
            """\
        // Try again with what a valid layout does without: first clusters that do not meet themselves at a vertex,
        // then a corner in the middle of a border that joins the same two corners as another.
        if (!std::exchange(check_unlabeled_faces, true))
            middle_vertices.clear();
        else if (middle_vertices.size() == middle_count)
            std::exit(1); // Writing the coarse polygons would look like a result.
        return quad_extraction();
    }

    // collaspe short edges""",
        ),
        CONSTRUCTOR,
        (
            "        auto he = m_pmesh->get_face(i)->edge;\n",
            """\
        if (cid < 0) // A face without a cluster
            continue;
        auto he = m_pmesh->get_face(i)->edge;
""",
        ),
        (
            "    auto mesh = create_mesh(quad_vertices, quad_faces, true);\n",
            """\
    auto mesh = create_mesh(quad_vertices, quad_faces, true);
    if (!mesh)
        return;
""",
        ),
        (
            "// #pragma omp parallel for schedule(dynamic)\n    for (ptrdiff_t i = 0; i < mesh->",
            """\
// The slowest loop. With every loop parallel, the quads vary from run to run.
#pragma omp parallel for schedule(dynamic)
    for (ptrdiff_t i = 0; i < mesh->""",
        ),
        (
            "                ptrdiff_t face_ID;\n",
            """\
                if (cid < 0 || !cluster_trees[cid])
                    continue;
                ptrdiff_t face_ID;
""",
        ),
    ),
    "src/quadlib/quadextraction/qcdf2quadmesh.cpp": (CONSTRUCTOR,),
}


def networks(w: dict):
    settings = yaml.safe_load((HERE / "weights" / "ckpts" / "sqdiffuse.yaml").read_text())["model"]["params"]
    mean, deviation = mx.array(settings["target_mu"]), mx.array(settings["target_std"])

    def run(first, second=None, third=None, fourth=None):
        if fourth is not None:
            return native.surface(w, first, second, third, fourth)
        if third is not None:
            return native.velocity(w, first, second, third)
        if second is not None:
            return native.fields(w, first, second)
        # The decoder reads denormalized latents.
        return native.trunk(w, first * deviation + mean)

    return run


def export() -> None:
    points, many = mx.zeros((1, POINTS, 3)), mx.zeros((1, 4 * POINTS, 3))
    latent = mx.zeros((1, POINTS, 32))
    w = native.load()
    with tracing(FUNCTION, networks(w), w) as trace:
        trace(points, points, many, many)
        trace(latent)
        trace(latent, mx.zeros((1,)), mx.zeros((native.BLOCKS, POINTS, 1152)))
        trace(mx.zeros((1, POINTS, 512)), mx.zeros((1, QUERIES, 3)))
    build_extraction()


def build_extraction() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        tools = Path(scratch) / "tools"
        shutil.copytree(pinned.unpacked(HERE, "QuadTools4SquadGen", "weights/quadtools"), tools)
        for source in tools.rglob("*"):
            if source.suffix in (".cpp", ".h", ".inl"):
                source.write_bytes(source.read_bytes().replace(b"#pragma omp", b"// #pragma omp"))
        pinned.edit(tools, EDITS)
        options = {
            # The tools include OpenMP's header and call its functions outside the loops too.
            "CMAKE_CXX_FLAGS": f"-Xpreprocessor -fopenmp -I{OPENMP}/include",
            "CMAKE_EXE_LINKER_FLAGS": f"-L{OPENMP}/lib -lomp",
        }
        shutil.copy2(pinned.build(tools, "QuadExtraction", options) / "QuadExtraction", EXTRACTION)


def check() -> None:
    seen = reference_run(HERE)
    given = {name: mx.array(value) for name, value in seen.items()}
    function = imported(FUNCTION)
    added = function(given["points"], given["normals"], given["many_points"], given["many_normals"])[0]
    velocity = function(given["start"], mx.full((1,), 0.25), added)[0]
    fields = function(function(given["start"])[0], given["queries"])[0]
    theirs = np.concatenate([seen[f"field_{name}"] for name in native.FIELDS], axis=-1)[0]
    require({"velocity": relative_error(velocity, seen["velocity"]), "fields": relative_error(fields, theirs)}, 0.03)


if __name__ == "__main__":
    run_export(__doc__, export, check)
