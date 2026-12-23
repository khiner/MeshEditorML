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

`mesh2quads.extraction` is the extraction program of the authors' QuadTools with `EDITS`: `PLACING` and `DIVIDING`
replace how it divides the polygons, and it writes no result that is not within `REACH` and `AREA` of the mesh. Its
build needs `brew install cmake ninja libomp`.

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
# The share of the mesh's diagonal within which the mesh and the quads must be of each other.
REACH = 0.03
# The most area the quads may have, as a multiple of the mesh's. Quads folded over each other can stay within `REACH`.
AREA = 1.15
PLACING = """\
namespace
{
using Flat = std::array<double, 2>;

// A polygon of the layout: the border of a cluster
struct Border
{
    ptrdiff_t cluster;
    std::vector<ptrdiff_t> loop; // Mesh vertices in the direction of the cluster's faces
    std::vector<size_t> corners; // Places in the loop
};

// Makes each cluster a disk, whose border is one loop, and no deeper than half that loop's length: the grid of a
// polygon reaches little of a cluster that stands far out of its border. The faces of a cluster that edges do not
// join become clusters of their own, as do the faces without a cluster. Then a cluster with a hole, a handle, no
// border or too much depth is halved until its parts have none.
template <typename Real>
void disks(const MeshLib::Mesh3D<Real> &mesh, std::vector<ptrdiff_t> &clusters)
{
    const ptrdiff_t count = mesh.get_num_of_faces();
    const auto around = [&](ptrdiff_t face, const auto &visit)
    {
        auto edge = mesh.get_face(face)->edge;
        for (int i = 0; i < 3; i++, edge = edge->next)
            visit(edge);
    };
    std::vector<ptrdiff_t> parts(count, -1);
    std::vector<std::vector<ptrdiff_t>> unchecked;
    for (ptrdiff_t i = 0; i < count; i++)
    {
        if (parts[i] >= 0)
            continue;
        std::vector<ptrdiff_t> faces{i};
        parts[i] = static_cast<ptrdiff_t>(unchecked.size());
        for (size_t at = 0; at < faces.size(); at++)
            around(faces[at], [&](const auto edge)
                   {
                       const auto across = edge->pair->face;
                       if (across && parts[across->id] < 0 && clusters[across->id] == clusters[i])
                           parts[across->id] = parts[i], faces.push_back(across->id);
                   });
        unchecked.push_back(std::move(faces));
    }
    clusters = parts;
    ptrdiff_t cluster_count = static_cast<ptrdiff_t>(unchecked.size()), check = 0;
    std::vector<TinyVector<Real, 3>> centers(count, TinyVector<Real, 3>(0, 0, 0));
    for (ptrdiff_t i = 0; i < count; i++)
        around(i, [&](const auto edge) { centers[i] += edge->vert->pos / Real(3); });
    std::vector<ptrdiff_t> checked(mesh.get_num_of_vertices(), -1);
    std::vector<double> apart(count);
    std::vector<ptrdiff_t> nearest(count);
    // The lengths of the shortest ways through a cluster to each of its faces from the nearest of some of its faces,
    // and which of them that is. Returns the farthest face.
    using Faces = std::vector<ptrdiff_t>;
    const auto measure = [&](const Faces &from, const Faces &faces, std::vector<double> &lengths)
    {
        for (const auto face : faces)
            lengths[face] = std::numeric_limits<double>::infinity(), nearest[face] = -1;
        using Reached = std::pair<double, ptrdiff_t>;
        std::priority_queue<Reached, std::vector<Reached>, std::greater<>> next;
        for (const auto face : from)
            next.emplace(lengths[face] = 0., face), nearest[face] = face;
        ptrdiff_t last = from[0];
        while (!next.empty())
        {
            const double length = next.top().first;
            const ptrdiff_t face = next.top().second;
            next.pop();
            if (length > lengths[face])
                continue;
            last = face;
            around(face, [&](const auto edge)
                   {
                       const auto across = edge->pair->face;
                       if (!across || clusters[across->id] != clusters[face])
                           return;
                       const double to = length + (centers[across->id] - centers[face]).Length();
                       if (to < lengths[across->id])
                           next.emplace(lengths[across->id] = to, across->id), nearest[across->id] = nearest[face];
                   });
        }
        return last;
    };
    while (!unchecked.empty())
    {
        const auto faces = std::move(unchecked.back());
        unchecked.pop_back();
        // With V vertices, F faces and B edges on the border, a disk has 2V - F - B = 2: Euler's count, V - E + F = 1.
        ptrdiff_t vertices = 0, borders = 0;
        double border = 0;
        std::vector<ptrdiff_t> outer;
        for (const auto face : faces)
            around(face, [&](const auto edge)
                   {
                       if (std::exchange(checked[edge->vert->id], check) != check)
                           vertices++;
                       if (edge->pair->face && clusters[edge->pair->face->id] == clusters[face])
                           return;
                       borders++, border += (edge->vert->pos - edge->pair->vert->pos).Length();
                       if (outer.empty() || outer.back() != face)
                           outer.push_back(face);
                   });
        check++;
        const ptrdiff_t deepest = measure(outer.empty() ? std::vector<ptrdiff_t>{faces[0]} : outer, faces, apart);
        if (2 * vertices - static_cast<ptrdiff_t>(faces.size()) - borders == 2 && apart[deepest] <= border / 2)
            continue;
        // Each half is the faces nearest one of two faces far apart, so edges join it.
        const ptrdiff_t first = measure({deepest}, faces, apart), other = measure({first}, faces, apart);
        if (other == first) // No length is a number.
            std::exit(1);
        measure({first, other}, faces, apart);
        std::vector<ptrdiff_t> kept, moved;
        for (const auto face : faces)
            (nearest[face] == other ? moved : kept).push_back(face);
        for (const auto face : moved)
            clusters[face] = cluster_count;
        cluster_count++;
        unchecked.push_back(std::move(kept)), unchecked.push_back(std::move(moved));
    }
}

// The lengths along a path up to each of its points
template <typename Real>
std::vector<double> lengths(const std::vector<TinyVector<Real, 3>> &path)
{
    std::vector<double> along(path.size(), 0.);
    for (size_t i = 1; i < path.size(); i++)
        along[i] = along[i - 1] + (path[i] - path[i - 1]).Length();
    return along;
}

// The points that divide a path into `parts` equal lengths, without its ends
template <typename Real>
std::vector<TinyVector<Real, 3>> divided(const std::vector<TinyVector<Real, 3>> &path, size_t parts)
{
    const auto along = lengths(path);
    std::vector<TinyVector<Real, 3>> points;
    for (size_t i = 1, at = 1; i < parts; i++)
    {
        const double length = along.back() * i / parts;
        while (at + 1 < path.size() && along[at] < length)
            at++;
        const double span = along[at] - along[at - 1];
        const Real share = span > 0 ? (length - along[at - 1]) / span : 0;
        points.push_back(path[at - 1] + (path[at] - path[at - 1]) * share);
    }
    return points;
}

// The points of a cluster for the plane points `asked`. The cluster is laid in the plane with its border `loop` on
// `outline` and each other vertex at the weighted mean of its neighbors, so no triangle lies over another (Tutte).
// A point that rounding leaves in no triangle takes the nearest vertex.
template <typename Real>
void place(const MeshLib::Mesh3D<Real> &mesh, const std::vector<ptrdiff_t> &faces, const std::vector<ptrdiff_t> &loop,
           const std::vector<Flat> &outline, const std::vector<Flat> &asked, TinyVector<Real, 3> *placed)
{
    const auto corners = [&](ptrdiff_t face)
    {
        const auto edge = mesh.get_face(face)->edge;
        return std::array<ptrdiff_t, 3>{edge->pair->vert->id, edge->vert->id, edge->next->vert->id};
    };
    std::vector<ptrdiff_t> ids;
    for (const auto face : faces)
        for (const auto id : corners(face))
            ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    ids.shrink_to_fit();
    const auto local = [&](ptrdiff_t id)
    {
        return static_cast<int>(std::lower_bound(ids.begin(), ids.end(), id) - ids.begin());
    };
    const auto point = [&](int at) { return mesh.get_vertex(ids[at])->pos; };
    std::vector<std::array<int, 3>> triangles(faces.size());
    for (size_t i = 0; i < faces.size(); i++)
        for (int k = 0; k < 3; k++)
            triangles[i][k] = local(corners(faces[i])[k]);
    const int count = static_cast<int>(ids.size());
    std::vector<Flat> flat(count);
    std::vector<int> rows(count, 0); // A vertex's row in the system, or -1 on the border
    for (size_t i = 0; i < loop.size(); i++)
        flat[local(loop[i])] = outline[i], rows[local(loop[i])] = -1;
    int unknowns = 0;
    for (auto &row : rows)
        if (row == 0)
            row = unknowns++;
    const auto area = [](const Flat &a, const Flat &b, const Flat &c)
    {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    // Each edge pulls its ends together by the cotangents of the angles across it, kept positive as the mapping needs.
    // That alone gives a part that stands out of the cluster next to none of the plane, so the pulls at a vertex are
    // then divided by how much longer its triangles are on the surface than in the plane, until that evens out no
    // further (Yoshizawa, Belyaev and Seidel, "A fast and simple stretch-minimizing mesh parameterization").
    std::vector<double> cotangents, areas, slack(count, 1.);
    for (const auto &triangle : triangles)
    {
        for (int k = 0; k < 3; k++)
        {
            const auto a = point(triangle[(k + 1) % 3]) - point(triangle[k]);
            const auto b = point(triangle[(k + 2) % 3]) - point(triangle[k]);
            const double cotangent = double(a.Dot(b)) / std::max(double(a.Cross(b).Length()), 1e-300);
            cotangents.push_back(std::min(std::max(cotangent, 1e-3), 1e3));
            if (k == 0)
                areas.push_back(a.Cross(b).Length() / 2);
        }
    }
    double least = std::numeric_limits<double>::infinity();
    for (int pass = 0; unknowns > 0 && pass < 4; pass++)
    {
        std::vector<double> known(2 * static_cast<size_t>(unknowns), 0.);
        SparseMatrix_Double matrix;
        {
            // The lower triangle: the diagonal, then the rest, whose repeated entries add up
            std::vector<int> row(unknowns), column(unknowns);
            std::iota(row.begin(), row.end(), 0), std::iota(column.begin(), column.end(), 0);
            std::vector<double> weights(unknowns, 0.);
            for (size_t t = 0; t < triangles.size(); t++)
                for (int k = 0; k < 3; k++)
                {
                    const int i = triangles[t][(k + 1) % 3], j = triangles[t][(k + 2) % 3];
                    const double weight = cotangents[3 * t + k] / std::sqrt(slack[i] * slack[j]);
                    for (const auto &[from, to] : {std::pair(i, j), std::pair(j, i)})
                    {
                        if (rows[from] < 0)
                            continue;
                        weights[rows[from]] += weight;
                        if (rows[to] < 0)
                            known[rows[from]] += weight * flat[to][0],
                                known[unknowns + rows[from]] += weight * flat[to][1];
                        else if (rows[to] < rows[from])
                            row.push_back(rows[from]), column.push_back(rows[to]), weights.push_back(-weight);
                    }
                }
            SparseAttributes_t lower{};
            lower.triangle = SparseLowerTriangle, lower.kind = SparseSymmetric;
            const long entries = static_cast<long>(weights.size());
            matrix = SparseConvertFromCoordinate(unknowns, unknowns, entries, 1, lower, row.data(), column.data(),
                                                 weights.data());
        }
        auto factored = SparseFactor(SparseFactorizationCholesky, matrix);
        if (factored.status != SparseStatusOK)
            std::exit(1);
        SparseSolve(factored, DenseMatrix_Double{unknowns, 2, unknowns, {}, known.data()});
        SparseCleanup(factored), SparseCleanup(matrix);
        auto laid = flat;
        for (int at = 0; at < count; at++)
            if (rows[at] >= 0)
                laid[at] = {known[rows[at]], known[unknowns + rows[at]]};
        // Per triangle, the mean square of the lengths on the surface of unit steps in the plane
        std::vector<double> stretched(count, 0.), shares(count, 0.);
        double all = 0, whole = 0;
        for (size_t t = 0; t < triangles.size(); t++)
        {
            const auto &triangle = triangles[t];
            const Flat &a = laid[triangle[0]], &b = laid[triangle[1]], &c = laid[triangle[2]];
            const double twice = area(a, b, c);
            // On a line in the plane, as between vertices on one side of the outline
            if (areas[t] == 0 || twice < 1e-12)
                continue;
            const auto p = point(triangle[0]), q = point(triangle[1]), r = point(triangle[2]);
            const auto along = p * Real(b[1] - c[1]) + q * Real(c[1] - a[1]) + r * Real(a[1] - b[1]);
            const auto across = p * Real(c[0] - b[0]) + q * Real(a[0] - c[0]) + r * Real(b[0] - a[0]);
            const double stretch = double(along.SquaredLength() + across.SquaredLength()) / (2 * twice * twice);
            all += areas[t] * stretch, whole += areas[t];
            for (const int at : triangle)
                stretched[at] += areas[t] * stretch, shares[at] += areas[t];
        }
        if (!(all < least))
            break;
        least = all, flat = laid;
        for (int at = 0; at < count; at++)
            if (shares[at] > 0)
                slack[at] *= std::min(std::max(std::sqrt(stretched[at] / shares[at] * whole / all), 1e-3), 1e3);
    }
    std::vector<bool> found(asked.size(), false);
    for (const auto &triangle : triangles)
    {
        const Flat &a = flat[triangle[0]], &b = flat[triangle[1]], &c = flat[triangle[2]];
        const double whole = area(a, b, c);
        if (whole <= 0)
            continue;
        for (size_t i = 0; i < asked.size(); i++)
        {
            const double u = area(asked[i], b, c) / whole, v = area(a, asked[i], c) / whole;
            if (found[i] || std::min({u, v, 1 - u - v}) < -1e-9)
                continue;
            found[i] = true;
            const auto p = point(triangle[0]), q = point(triangle[1]), r = point(triangle[2]);
            placed[i] = p * Real(u) + q * Real(v) + r * Real(1 - u - v);
        }
    }
    for (size_t i = 0; i < asked.size(); i++)
    {
        if (found[i])
            continue;
        const auto apart = [&](int at) { return std::hypot(flat[at][0] - asked[i][0], flat[at][1] - asked[i][1]); };
        int nearest = 0;
        for (int at = 1; at < count; at++)
            if (apart(at) < apart(nearest))
                nearest = at;
        placed[i] = point(nearest);
    }
}

// The square of the distance from a point to a triangle (Ericson, "Real-Time Collision Detection", 5.1.5). Not a
// number for some triangles without area.
template <typename Real>
Real apart(const TinyVector<Real, 3> &p, const TinyVector<Real, 3> &a, const TinyVector<Real, 3> &b,
           const TinyVector<Real, 3> &c)
{
    const auto ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
    const Real d1 = ab.Dot(ap), d2 = ac.Dot(ap), d3 = ab.Dot(bp), d4 = ac.Dot(bp), d5 = ab.Dot(cp), d6 = ac.Dot(cp);
    if (d1 <= 0 && d2 <= 0)
        return ap.SquaredLength();
    if (d3 >= 0 && d4 <= d3)
        return bp.SquaredLength();
    if (d6 >= 0 && d5 <= d6)
        return cp.SquaredLength();
    const Real va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
        return (ap - ab * (d1 / (d1 - d3))).SquaredLength();
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return (ap - ac * (d2 / (d2 - d6))).SquaredLength();
    if (va <= 0 && d4 >= d3 && d5 >= d6)
        return (bp - (c - b) * ((d4 - d3) / (d4 - d3 + d5 - d6))).SquaredLength();
    return (ap - ab * (vb / (va + vb + vc)) - ac * (vc / (va + vb + vc))).SquaredLength();
}

// Points in cells of the size `reach`. A point leaves when a triangle within `reach` of it is taken.
template <typename Real>
struct Far
{
    using Point = TinyVector<Real, 3>;
    Point low;
    Real reach;
    ptrdiff_t counts[3];
    std::vector<std::vector<Point>> cells;
    size_t left = 0;

    Far(const Point &low, const Point &high, Real reach) : low(low), reach(reach)
    {
        for (int axis = 0; axis < 3; axis++)
            counts[axis] = static_cast<ptrdiff_t>((high[axis] - low[axis]) / reach) + 1;
        cells.resize(counts[0] * counts[1] * counts[2]);
    }
    // The cell of a point, or the nearest cell to a point outside them all
    ptrdiff_t cell(const Point &point, int axis) const
    {
        const Real along = std::floor((point[axis] - low[axis]) / reach);
        return static_cast<ptrdiff_t>(std::min(std::max(along, Real(0)), Real(counts[axis] - 1)));
    }
    void add(const Point &point)
    {
        cells[(cell(point, 0) * counts[1] + cell(point, 1)) * counts[2] + cell(point, 2)].push_back(point);
        left++;
    }
    void take(const Point &a, const Point &b, const Point &c)
    {
        // A long triangle is halved, so that few cells are within reach of each part.
        const Real ab = (b - a).SquaredLength(), bc = (c - b).SquaredLength(), ca = (a - c).SquaredLength();
        if (std::max({ab, bc, ca}) > reach * reach)
        {
            if (ab >= bc && ab >= ca)
                take(a, (a + b) / Real(2), c), take((a + b) / Real(2), b, c);
            else if (bc >= ca)
                take(a, b, (b + c) / Real(2)), take(a, (b + c) / Real(2), c);
            else
                take(a, b, (c + a) / Real(2)), take((c + a) / Real(2), b, c);
            return;
        }
        ptrdiff_t first[3], last[3];
        for (int axis = 0; axis < 3; axis++)
        {
            Point lowest = a, highest = a;
            lowest[axis] = std::min({a[axis], b[axis], c[axis]}) - reach;
            highest[axis] = std::max({a[axis], b[axis], c[axis]}) + reach;
            first[axis] = cell(lowest, axis), last[axis] = cell(highest, axis);
        }
        for (ptrdiff_t i = first[0]; i <= last[0]; i++)
            for (ptrdiff_t j = first[1]; j <= last[1]; j++)
                for (ptrdiff_t k = first[2]; k <= last[2]; k++)
                {
                    auto &points = cells[(i * counts[1] + j) * counts[2] + k];
                    for (size_t at = 0; at < points.size();)
                        if (apart(points[at], a, b, c) <= reach * reach)
                            points[at] = points.back(), points.pop_back(), left--;
                        else
                            at++;
                }
    }
};

// Whether the polygons have at most `most` times the mesh's area, points spread over the mesh are within `reach` of
// the polygons, and points spread over the polygons within it of the mesh. The points of a triangle are no farther
// apart than `reach`. A polygon is taken as triangles around its center.
template <typename Real>
bool follows(const MeshLib::Mesh3D<Real> &mesh, const std::vector<TinyVector<Real, 3>> &vertices,
             const std::vector<std::vector<size_t>> &polygons, Real reach, Real most)
{
    using Point = TinyVector<Real, 3>;
    const auto surface = [&](const auto &visit)
    {
        for (ptrdiff_t i = 0; i < mesh.get_num_of_faces(); i++)
        {
            const auto edge = mesh.get_face(i)->edge;
            visit(edge->pair->vert->pos, edge->vert->pos, edge->next->vert->pos);
        }
    };
    const auto layout = [&](const auto &visit)
    {
        for (const auto &polygon : polygons)
        {
            Point center(0, 0, 0);
            for (const auto corner : polygon)
                center += vertices[corner] / Real(polygon.size());
            for (size_t i = 0; i < polygon.size(); i++)
                visit(center, vertices[polygon[i]], vertices[polygon[(i + 1) % polygon.size()]]);
        }
    };
    Real surface_area = 0, layout_area = 0;
    surface([&](const Point &a, const Point &b, const Point &c) { surface_area += (b - a).Cross(c - a).Length() / 2; });
    layout([&](const Point &a, const Point &b, const Point &c) { layout_area += (b - a).Cross(c - a).Length() / 2; });
    // Areas that are numbers also leave every position a number.
    if (!(reach > 0 && std::isfinite(reach) && layout_area <= most * surface_area))
        return false;
    const Point low(mesh.xmin, mesh.ymin, mesh.zmin), high(mesh.xmax, mesh.ymax, mesh.zmax);
    Far<Real> off_layout(low, high, reach), off_surface(low, high, reach);
    const auto spread = [&](Far<Real> &far)
    {
        return [&](const Point &a, const Point &b, const Point &c)
        {
            const Real longest = std::max({(b - a).Length(), (c - b).Length(), (a - c).Length()});
            const int parts = std::max(1, static_cast<int>(std::ceil(longest / reach)));
            for (int i = 0; i < parts; i++)
                for (int j = 0; i + j < parts; j++)
                    far.add(a + (b - a) * ((i + Real(1) / 3) / parts) + (c - a) * ((j + Real(1) / 3) / parts));
        };
    };
    surface(spread(off_layout));
    layout([&](const Point &a, const Point &b, const Point &c) { off_layout.take(a, b, c); });
    if (off_layout.left > 0)
        return false;
    off_layout.cells = {};
    layout(spread(off_surface));
    surface([&](const Point &a, const Point &b, const Point &c) { off_surface.take(a, b, c); });
    return off_surface.left == 0;
}
} // namespace
"""
# Replaces the authors' division of the polygons, which moves each new vertex to the nearest point of its cluster: on a
# cluster that curves far from its polygon, that point is not where the vertex belongs.
DIVIDING = """\
    std::vector<std::vector<ptrdiff_t>> cluster_faces(cluster_count);
    std::vector<double> cluster_areas(cluster_count, 0.);
    for (ptrdiff_t i = 0; i < m_pmesh->get_num_of_faces(); i++)
    {
        const auto edge = m_pmesh->get_face(i)->edge;
        cluster_faces[face_cluster_ids[i]].push_back(i);
        const auto &corner = edge->pair->vert->pos;
        const auto twice = (edge->vert->pos - corner).Cross(edge->next->vert->pos - corner);
        cluster_areas[face_cluster_ids[i]] += twice.Length() / 2;
    }
    // Divide each polygon of n corners into n quads, and then the quads of a piece in four, a piece being the polygons
    // that corners join. The piece with the most surface to a quad is next, until that would pass the authors' most
    // count.
    struct Piece
    {
        double area = 0.;
        size_t quads = 0, sides = 2; // The parts of a polygon's side
    };
    std::vector<size_t> joined(quad_vertices.size());
    std::iota(joined.begin(), joined.end(), size_t(0));
    const auto piece_of = [&](size_t vertex)
    {
        while (joined[vertex] != vertex)
            vertex = joined[vertex] = joined[joined[vertex]];
        return vertex;
    };
    for (const auto &face : quad_faces)
        for (const auto vertex : face)
            joined[piece_of(vertex)] = piece_of(face[0]);
    std::map<size_t, Piece> pieces;
    size_t quad_count = 0;
    for (size_t f = 0; f < quad_faces.size(); f++)
    {
        auto &piece = pieces[piece_of(quad_faces[f][0])];
        piece.area += cluster_areas[borders[face_borders[f]].cluster];
        piece.quads += quad_faces[f].size(), quad_count += quad_faces[f].size();
    }
    for (Piece *next = nullptr;; next = nullptr)
    {
        for (auto &[vertex, piece] : pieces)
            if (!next || piece.area * next->quads > next->area * piece.quads)
                next = &piece;
        if (!next || quad_count + 3 * next->quads > 20000)
            break;
        quad_count += 3 * next->quads, next->quads *= 4, next->sides *= 2;
    }
    struct Laid
    {
        std::vector<size_t> corners; // In the loop's order
        std::vector<size_t> anchors; // The corners' places in the loop
        size_t first;                // Of its own points: the center, the lines to it, then each quad's
        size_t parts;                // Of each side
    };
    std::vector<Laid> laid(quad_faces.size());
    using Side = std::pair<size_t, size_t>;
    std::map<Side, size_t> side_points; // The first of a side's points, which start at its lower corner
    std::vector<TinyVector<Real, 3>> points = quad_vertices;
    std::vector<std::vector<size_t>> quads;
    for (size_t f = 0; f < quad_faces.size(); f++)
    {
        const Border &border = borders[face_borders[f]];
        auto &corners = laid[f].corners, &anchors = laid[f].anchors;
        size_t &first = laid[f].first;
        const auto corner_at = [&](size_t i)
        {
            return final_ids.at(border.loop[border.corners[i % border.corners.size()]]);
        };
        // Corners that an edge collapse joined are one corner, at the vertex it kept if that is on the loop.
        size_t start = 0;
        while (start < border.corners.size() && corner_at(start) == corner_at(start + border.corners.size() - 1))
            start++;
        for (size_t i = start; i < start + border.corners.size() && start < border.corners.size(); i++)
        {
            const size_t place = border.corners[i % border.corners.size()];
            if (corners.empty() || corners.back() != corner_at(i))
                corners.push_back(corner_at(i)), anchors.push_back(place);
            else if ((m_pmesh->get_vertex(border.loop[place])->pos - quad_vertices[corner_at(i)]).SquaredLength() == 0)
                anchors.back() = place;
        }
        const size_t n = corners.size(), parts = pieces[piece_of(quad_faces[f][0])].sides, half = parts / 2;
        laid[f].parts = parts;
        if (n < 3 || n != quad_faces[f].size())
            std::exit(1);
        for (size_t j = 0; j < n; j++)
        {
            const Side ends(std::minmax(corners[j], corners[(j + 1) % n]));
            const auto [side, added] = side_points.emplace(ends, points.size());
            if (!added)
                continue;
            std::vector<TinyVector<Real, 3>> path;
            for (size_t place = anchors[j];; place = (place + 1) % border.loop.size())
            {
                path.push_back(m_pmesh->get_vertex(border.loop[place])->pos);
                if (place == anchors[(j + 1) % n])
                    break;
            }
            if (corners[j] > corners[(j + 1) % n])
                std::reverse(path.begin(), path.end());
            const auto between = divided(path, parts);
            points.insert(points.end(), between.begin(), between.end());
        }
        first = points.size();
        points.resize(first + 1 + n * (half - 1) * half);
        // The point `steps` parts from corner j toward the next corner
        const auto on_side = [&](size_t j, size_t steps)
        {
            const size_t from = corners[j % n], to = corners[(j + 1) % n];
            const size_t first_point = side_points.at(Side(std::minmax(from, to)));
            return steps == 0 ? from : first_point + (from < to ? steps : parts - steps) - 1;
        };
        // In the quad at corner j: `a` steps toward the next corner and `b` toward the one before
        const auto at = [&](size_t j, size_t a, size_t b)
        {
            if (b == 0)
                return on_side(j, a);
            if (a == 0)
                return on_side(j + n - 1, parts - b);
            if (a == half && b == half)
                return first;
            if (a == half)
                return first + j * (half - 1) + b;
            if (b == half)
                return first + (j + n - 1) % n * (half - 1) + a;
            return first + n * (half - 1) + j * (half - 1) * (half - 1) + (a - 1) * (half - 1) + b;
        };
        for (size_t j = 0; j < n; j++)
            for (size_t a = 0; a < half; a++)
                for (size_t b = 0; b < half; b++)
                    quads.push_back({at(j, a, b), at(j, a + 1, b), at(j, a + 1, b + 1), at(j, a, b + 1)});
    }
    // With the solver's own threads, the sums of a solve vary from run to run. It reads this at its first call.
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
#pragma omp parallel for schedule(dynamic)
    for (ptrdiff_t f = 0; f < static_cast<ptrdiff_t>(laid.size()); f++)
    {
        const Border &border = borders[face_borders[f]];
        const auto &corners = laid[f].corners, &anchors = laid[f].anchors;
        const size_t first = laid[f].first, n = corners.size(), half = laid[f].parts / 2;
        // The polygon in the plane: its corners on a circle and its sides divided, both as the loop's lengths
        std::vector<std::vector<size_t>> places(n);
        std::vector<std::vector<double>> along(n);
        std::vector<double> turned(n + 1, 0.);
        for (size_t j = 0; j < n; j++)
        {
            std::vector<TinyVector<Real, 3>> path;
            for (size_t place = anchors[j];; place = (place + 1) % border.loop.size())
            {
                places[j].push_back(place), path.push_back(m_pmesh->get_vertex(border.loop[place])->pos);
                if (place == anchors[(j + 1) % n])
                    break;
            }
            along[j] = lengths(path);
            turned[j + 1] = turned[j] + along[j].back();
        }
        const auto corner = [&](size_t j)
        {
            const double angle = 2 * M_PI * turned[j % n] / turned[n];
            return Flat{std::cos(angle), std::sin(angle)};
        };
        const auto mixed = [](const Flat &a, const Flat &b, double t)
        {
            return Flat{a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t};
        };
        const auto middle = [&](size_t j) { return mixed(corner(j), corner(j + 1), .5); };
        Flat center{0., 0.};
        for (size_t j = 0; j < n; j++)
            center = {center[0] + corner(j)[0] / n, center[1] + corner(j)[1] / n};
        std::vector<Flat> outline(border.loop.size()), asked{center};
        for (size_t j = 0; j < n; j++)
            for (size_t i = 0; i + 1 < places[j].size(); i++)
            {
                const double share = along[j].back() > 0 ? along[j][i] / along[j].back() : 0.;
                outline[places[j][i]] = mixed(corner(j), corner(j + 1), share);
            }
        for (size_t j = 0; j < n; j++)
            for (size_t b = 1; b < half; b++)
                asked.push_back(mixed(middle(j), center, double(b) / half));
        for (size_t j = 0; j < n; j++)
            for (size_t a = 1; a < half; a++)
                for (size_t b = 1; b < half; b++)
                {
                    const Flat out = mixed(corner(j), middle(j), double(a) / half);
                    asked.push_back(mixed(out, mixed(middle(j + n - 1), center, double(a) / half), double(b) / half));
                }
        place(*m_pmesh, cluster_faces[border.cluster], border.loop, outline, asked, &points[first]);
    }
    quad_vertices = points, quad_faces = quads;
}
"""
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
        (
            "    std::vector<ptrdiff_t> cluster_center_face_ids;\n",
            """\
    std::vector<ptrdiff_t> cluster_center_face_ids;
    std::set<ptrdiff_t> middle_vertices; // Of borders that join the same two corners as another border
""",
        ),
    ),
    "src/quadlib/quadextraction/cdfdcdf2quadmesh.cpp": (
        (
            "#include <set>\n",
            "#include <array>\n#include <map>\n#include <numeric>\n#include <set>\n"
            "#include <Accelerate/Accelerate.h>\n",
        ),
        ("using namespace std::chrono;\n", "using namespace std::chrono;\n" + PLACING),
        (
            "        auto ext = GetFileExtension(filename);\n",
            f"""\
        const auto &mesh = *m_pmesh;
        const TinyVector<Real, 3> size(mesh.xmax - mesh.xmin, mesh.ymax - mesh.ymin, mesh.zmax - mesh.zmin);
        if (!follows(mesh, quad_vertices, quad_faces, Real({REACH}) * size.Length(), Real({AREA})))
            std::exit(1); // Not the mesh's surface
        auto ext = GetFileExtension(filename);
""",
        ),
        ("npy::inpzstream input(featurefile);", 'std::ifstream input(featurefile + "/cdf.npy");'),
        ('input.read<float>("', 'npy::tensor<float>(featurefile + "/', 5),
        (
            "    /////////////////////////////////////////////\n    std::vector<int> quad_vertex_type;",
            """\
    // A polygon has three corners or more. Until the border of a cluster has four, or no other vertices, it gets
    // another: first the vertex farthest from its middle, then the one farthest from the line between the corners
    // before and after it.
    const ptrdiff_t cluster_count = *std::max_element(face_cluster_ids.begin(), face_cluster_ids.end()) + 1;
    std::vector<char> bordered(cluster_count, false);
    for (ptrdiff_t i = 0; i < m_pmesh->get_num_of_edges(); i++)
    {
        const auto outer = [&](const auto edge)
        {
            return !edge->pair->face || face_cluster_ids[edge->pair->face->id] != face_cluster_ids[edge->face->id];
        };
        const auto first = m_pmesh->get_edge(i);
        if (!first->face || !outer(first) || std::exchange(bordered[face_cluster_ids[first->face->id]], true))
            continue;
        std::vector<ptrdiff_t> loop;
        std::vector<size_t> corners;
        auto edge = first;
        do
        {
            if (vertex_tags[edge->pair->vert->id])
                corners.push_back(loop.size());
            loop.push_back(edge->pair->vert->id);
            edge = edge->next;
            while (!outer(edge))
                edge = edge->pair->next;
        } while (edge != first);
        if (corners.size() >= 3)
            continue;
        const auto position = [&](size_t place) { return m_pmesh->get_vertex(loop[place % loop.size()])->pos; };
        if (corners.empty())
        {
            TinyVector<Real, 3> middle(0, 0, 0);
            for (size_t place = 0; place < loop.size(); place++)
                middle += position(place) / Real(loop.size());
            corners.push_back(0);
            for (size_t place = 1; place < loop.size(); place++)
                if ((position(place) - middle).SquaredLength() > (position(corners[0]) - middle).SquaredLength())
                    corners[0] = place;
            vertex_tags[loop[corners[0]]] = 1;
        }
        while (corners.size() < 4)
        {
            size_t side = 0, farthest = loop.size();
            Real most = -1;
            for (size_t j = 0; j < corners.size(); j++)
            {
                const size_t from = corners[j], to = corners[(j + 1) % corners.size()];
                const size_t steps = (to + loop.size() - from - 1) % loop.size() + 1;
                const auto line = position(from + steps) - position(from);
                for (size_t k = 1; k < steps; k++)
                {
                    const auto to = position(from + k) - position(from);
                    const Real length = line.SquaredLength();
                    const Real along = length > 0 ? std::clamp(to.Dot(line) / length, Real(0), Real(1)) : Real(0);
                    if (const Real apart = (to - line * along).SquaredLength(); apart > most)
                        most = apart, side = j, farthest = (from + k) % loop.size();
                }
            }
            if (farthest == loop.size())
                break;
            corners.insert(corners.begin() + side + 1, farthest);
            vertex_tags[loop[farthest]] = 1;
        }
    }
    std::vector<int> quad_vertex_type;""",
        ),
        (
            "    extract_trimesh_featurelines_using_cluster(vertex_feature_tag, feature_edge_loops);\n",
            "    disks(*m_pmesh, face_cluster_ids);\n"
            "    extract_trimesh_featurelines_using_cluster(vertex_feature_tag, feature_edge_loops);\n",
        ),
        (
            "(is_boundary_vertex && vertex_feature_tag[i]))\n",
            "(is_boundary_vertex && vertex_feature_tag[i]) || middle_vertices.count(i))\n",
        ),
        (
            "    std::vector<size_t> poly_vertex_ids;\n",
            """\
    std::vector<size_t> poly_vertex_ids;
    std::vector<Border> borders; // Of each polygon
    // Between two corners: the lowest and the middle vertex of a border that joins them; -1 where they share an edge
    std::map<std::pair<size_t, size_t>, std::pair<ptrdiff_t, ptrdiff_t>> middles;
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
                    ptrdiff_t vertex;            // In the mesh
                    std::vector<ptrdiff_t> side; // The vertices up to the next corner
                };
                std::vector<Corner> corners;
""",
        ),
        ("poly_vertex_ids.push_back(static_cast<size_t>(", "corners.push_back({static_cast<size_t>("),
        (
            "vertex_new_ids[edge->pair->vert->id]));\n",
            "vertex_new_ids[edge->pair->vert->id]), edge->pair->vert->id, {}});\n",
        ),
        (
            "                    edge->tag = true;\n                    auto next_edge",
            """\
                    if (vertex_new_ids[edge->pair->vert->id] < 0)
                        corners.back().side.push_back(edge->pair->vert->id);
                    edge->tag = true;
                    auto next_edge""",
        ),
        (
            "                if (poly_vertex_ids.size() >= 3)\n"
            "                    quad_faces.emplace_back(poly_vertex_ids);\n",
            """\
                for (const auto &corner : corners)
                    poly_vertex_ids.push_back(corner.id);
                for (size_t i = 0; i < corners.size(); i++)
                {
                    const auto &side = corners[i].side;
                    const ptrdiff_t lowest = side.empty() ? -1 : *std::min_element(side.begin(), side.end());
                    const ptrdiff_t middle = side.empty() ? -1 : side[side.size() / 2];
                    const size_t from = corners[i].id, to = corners[(i + 1) % corners.size()].id;
                    const std::pair<size_t, size_t> ends(std::minmax(from, to));
                    const auto [other, added] = middles.emplace(ends, std::pair(lowest, middle));
                    if (!added && other->second.first != lowest)
                        middle_vertices.insert(std::max(middle, other->second.second));
                }
                quad_faces.emplace_back(poly_vertex_ids);
                borders.push_back({face_cluster_ids[edge->face->id], {}, {}});
                for (const auto &corner : corners)
                {
                    borders.back().corners.push_back(borders.back().loop.size());
                    borders.back().loop.push_back(corner.vertex);
                    borders.back().loop.insert(borders.back().loop.end(), corner.side.begin(), corner.side.end());
                }
""",
        ),
        (
            "        quad_vertex_type = new_quad_vertex_type;\n",
            """\
        quad_vertex_type = new_quad_vertex_type;
        // The authors keep this list as it was, and then read it by the new indices.
        size_t referenced = 0;
        for (size_t i = 0; i < corresponding_mesh_vertex_ids.size(); i++)
            if (vertex_reference_tag[i])
                corresponding_mesh_vertex_ids[referenced++] = corresponding_mesh_vertex_ids[i];
        corresponding_mesh_vertex_ids.resize(referenced);
""",
        ),
        (
            "    bool nonmanifold_issue = ",
            """\
    // Two borders that join the same two corners would be one edge of the layout. Try again with a corner in the
    // middle of one of them.
    if (middle_vertices.size() != middle_count)
        return cdf_build_quad_patches();
    bool nonmanifold_issue = """,
        ),
        (
            "        return;\n    }\n\n    // collaspe short edges",
            """\
        std::exit(1); // Writing the coarse polygons would look like a result.
    }

    // collaspe short edges""",
        ),
        CONSTRUCTOR,
        (
            "        if (edge_info.edge_type > 0 && edge_info.edge_type != 3 && edge_info.edge_length >",
            "        // Of any kind: the vertex moves by the edge's length off the borders that meet at it.\n"
            "        // A triangle's edge stays: the triangle would go, and it is the only polygon of its cluster.\n"
            "        if (edge_info.min_face_degree == 3 || edge_info.edge_length >",
        ),
        (
            '    polymesh.add_property(f_max_face_edge_length, "f:max_face_edge_length");\n',
            """\
    polymesh.add_property(f_max_face_edge_length, "f:max_face_edge_length");
    OpenMesh::FPropHandleT<size_t> f_border;
    polymesh.add_property(f_border, "f:border");
    const auto corner_vertices = corresponding_mesh_vertex_ids; // The collapses change the list.
""",
        ),
        (
            "        polymesh.add_face(face_vertices);\n",
            """\
        const auto added = polymesh.add_face(face_vertices);
        if (!added.is_valid())
            std::exit(1);
        polymesh.property(f_border, added) = &f - quad_faces.data();
""",
        ),
        (
            "    quad_faces.reserve(polymesh.n_faces());\n",
            """\
    quad_faces.reserve(polymesh.n_faces());
    std::unordered_map<ptrdiff_t, size_t> final_ids; // From a corner's mesh vertex to the layout's vertex it became
    for (size_t i = 0; i < vertex_remap.size(); i++)
        final_ids[corner_vertices[i]] = id_remap[vertex_remap[i]];
    std::vector<size_t> face_borders;
""",
        ),
        (
            "        quad_faces.push_back(face);\n",
            "        quad_faces.push_back(face);\n        face_borders.push_back(polymesh.property(f_border, f));\n",
        ),
        (
            (
                "    // apply quad split subdivision and smoothing\n",
                '"fixed.ply"), fixed_vertices);\n}\n',
            ),
            DIVIDING,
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
            "CMAKE_EXE_LINKER_FLAGS": f"-L{OPENMP}/lib -lomp -framework Accelerate",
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
