#include "wr2_ocean/hull.hh"

#include <algorithm>
#include <cmath>
#include <map>

namespace wr2_ocean
{
    HullMesh HullMesh::Cylinder(double radius, double length, const Pose &pose, int around, double maxEdge)
    {
        HullMesh m;
        around = std::max(around, 6);
        // A polygon holds less area than its circle, so push the polygon out until they match and the volume is right
        const double polyArea = 0.5 * around * std::sin(2 * M_PI / around);
        const double r = radius * std::sqrt(M_PI / polyArea);
        // Length segments as long as the diagonal allows, and at least as long as the side of the polygon
        const double side = 2 * r * std::sin(M_PI / around);
        const double spacing = maxEdge > side * std::sqrt(2.0) ? std::sqrt(maxEdge * maxEdge - side * side) * 0.999 : side;
        const int rings = std::max(1, static_cast<int>(std::ceil(length / spacing)));

        for (int j = 0; j <= rings; ++j)
        {
            double z = -length / 2 + length * j / rings;
            for (int i = 0; i < around; ++i)
            {
                double a = 2 * M_PI * i / around;
                m.vertices.push_back(pose.CoordPositionAdd(Vec3(r * std::cos(a), r * std::sin(a), z)));
            }
        }
        for (int j = 0; j < rings; ++j)
        {
            for (int i = 0; i < around; ++i)
            {
                uint32_t a = j * around + i, b = j * around + (i + 1) % around;
                uint32_t c = a + around, d = b + around;
                m.triangles.push_back({a, b, d});
                m.triangles.push_back({a, d, c});
            }
        }
        // End caps as fans around a center vertex
        uint32_t bottom = m.vertices.size();
        m.vertices.push_back(pose.CoordPositionAdd(Vec3(0, 0, -length / 2)));
        uint32_t top = m.vertices.size();
        m.vertices.push_back(pose.CoordPositionAdd(Vec3(0, 0, length / 2)));
        for (int i = 0; i < around; ++i)
        {
            uint32_t a = i, b = (i + 1) % around;
            m.triangles.push_back({bottom, b, a});
            m.triangles.push_back({top, rings * around + a, rings * around + b});
        }
        m.Finalize();
        return m;
    }

    HullMesh HullMesh::Box(const Vec3 &size, const Pose &pose)
    {
        HullMesh m;
        const Vec3 h = size / 2;
        for (int i = 0; i < 8; ++i)
        {
            m.vertices.push_back(pose.CoordPositionAdd(Vec3(i & 1 ? h.X() : -h.X(), i & 2 ? h.Y() : -h.Y(),
                                                            i & 4 ? h.Z() : -h.Z())));
        }
        // outward winding for each face
        const std::array<std::array<uint32_t, 4>, 6> faces{{{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                                                            {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}}};
        for (const auto &f : faces)
        {
            m.triangles.push_back({f[0], f[1], f[2]});
            m.triangles.push_back({f[0], f[2], f[3]});
        }
        m.Finalize();
        return m;
    }

    HullMesh HullMesh::FromTriangles(const std::vector<Vec3> &verts, const std::vector<std::array<uint32_t, 3>> &tris,
                                     const Pose &pose, const Vec3 &scale)
    {
        HullMesh m;
        for (const auto &v : verts)
        {
            m.vertices.push_back(pose.CoordPositionAdd(Vec3(v.X() * scale.X(), v.Y() * scale.Y(), v.Z() * scale.Z())));
        }
        m.triangles = tris;
        m.Finalize();
        return m;
    }

    void HullMesh::Append(const HullMesh &other)
    {
        uint32_t offset = vertices.size();
        vertices.insert(vertices.end(), other.vertices.begin(), other.vertices.end());
        for (const auto &t : other.triangles)
        {
            triangles.push_back({t[0] + offset, t[1] + offset, t[2] + offset});
        }
        Finalize();
    }

    void HullMesh::Subdivide(double maxEdge)
    {
        if (maxEdge <= 0)
        {
            return;
        }
        const bool wasClosed = closed;
        for (int pass = 0; pass < 12; ++pass)
        {
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpoints;
            auto mid = [&](uint32_t a, uint32_t b) {
                auto key = std::minmax(a, b);
                auto it = midpoints.find(key);
                if (it != midpoints.end())
                {
                    return it->second;
                }
                uint32_t idx = vertices.size();
                vertices.push_back((vertices[a] + vertices[b]) / 2);
                midpoints[key] = idx;
                return idx;
            };
            std::vector<std::array<uint32_t, 3>> out;
            bool split = false;
            for (const auto &t : triangles)
            {
                double longest = std::max({(vertices[t[0]] - vertices[t[1]]).Length(),
                                           (vertices[t[1]] - vertices[t[2]]).Length(),
                                           (vertices[t[2]] - vertices[t[0]]).Length()});
                if (longest <= maxEdge)
                {
                    out.push_back(t);
                    continue;
                }
                split = true;
                uint32_t ab = mid(t[0], t[1]), bc = mid(t[1], t[2]), ca = mid(t[2], t[0]);
                out.push_back({t[0], ab, ca});
                out.push_back({ab, t[1], bc});
                out.push_back({ca, bc, t[2]});
                out.push_back({ab, bc, ca});
            }
            triangles.swap(out);
            if (!split)
            {
                break;
            }
        }
        Finalize();
        closed = wasClosed;  // splitting only one side of an edge leaves T junctions, but no gaps
    }

    void HullMesh::Finalize()
    {
        auto compute = [&]() {
            normals.clear();
            areas.clear();
            area = 0;
            double v6 = 0;
            Vec3 c = Vec3::Zero;
            for (const auto &t : triangles)
            {
                const Vec3 &a = vertices[t[0]], &b = vertices[t[1]], &d = vertices[t[2]];
                Vec3 n = (b - a).Cross(d - a);
                double len = n.Length();
                areas.push_back(len / 2);
                normals.push_back(len > 0 ? n / len : Vec3::Zero);
                area += len / 2;
                double tet = a.Dot(b.Cross(d));  // 6x signed volume of the tetrahedron with the origin
                v6 += tet;
                c += tet * (a + b + d) / 4;
            }
            volume = v6 / 6;
            centerOfVolume = v6 != 0 ? c / v6 : Vec3::Zero;
        };
        compute();
        if (volume < 0)
        {
            for (auto &t : triangles)
            {
                std::swap(t[1], t[2]);
            }
            compute();
        }
        std::map<std::pair<uint32_t, uint32_t>, int> edges;
        for (const auto &t : triangles)
        {
            for (int i = 0; i < 3; ++i)
            {
                edges[std::minmax(t[i], t[(i + 1) % 3])]++;
            }
        }
        closed = !triangles.empty() && std::all_of(edges.begin(), edges.end(), [](const auto &e) { return e.second == 2; });
    }

    namespace
    {
        struct Point
        {
            Vec3 p;
            double head;
        };

        // Integral of r * p over a triangle with linearly varying p: A/12 * (sum(p) sum(r) + sum(p_i r_i))
        Vec3 FirstMomentOfPressure(const Point &a, const Point &b, const Point &c, double area)
        {
            double sp = a.head + b.head + c.head;
            Vec3 sr = a.p + b.p + c.p;
            Vec3 spr = a.head * a.p + b.head * b.p + c.head * c.p;
            return area / 12.0 * (sp * sr + spr);
        }
    }

    HullForces ComputeHullForces(const HullMesh &hull, const Pose &linkPose, const Vec3 &linearVelocity,
                                 const Vec3 &angularVelocity, const OceanModel &ocean, double t,
                                 double windDragCoefficient)
    {
        HullForces out;
        const Vec3 origin = linkPose.Pos();
        const double rhoG = ocean.WaterDensity() * ocean.Gravity();
        const double rhoAir = ocean.AirDensity();

        // Pressure head at every vertex (meters of water, negative above the surface). The wave components are
        // picked once for the hull's highest point: the ones too small to matter there don't matter lower down,
        // so a deep hull only evaluates the long waves, or none
        thread_local std::vector<Point> points;
        thread_local std::vector<int> waves;
        points.resize(hull.vertices.size());
        double top = -1e18;
        for (size_t i = 0; i < hull.vertices.size(); ++i)
        {
            points[i].p = linkPose.CoordPositionAdd(hull.vertices[i]);
            top = std::max(top, points[i].p.Z());
        }
        ocean.SelectWaves(top, waves);
        for (auto &pt : points)
        {
            if (waves.empty())
            {
                pt.head = -pt.p.Z();
            }
            else
            {
                double eta;
                ocean.SurfaceAndPressureHead(pt.p, t, eta, pt.head, &waves);
            }
        }

        Vec3 wetCentroidSum = Vec3::Zero;
        auto addWet = [&](const Point &a, const Point &b, const Point &c, const Vec3 &n) {
            double area = (b.p - a.p).Cross(c.p - a.p).Length() / 2;
            if (area <= 0)
            {
                return;
            }
            // pressure pushes against the outward normal
            Vec3 f = -n * area * rhoG * (a.head + b.head + c.head) / 3.0;
            out.force += f;
            out.torque += -(FirstMomentOfPressure(a, b, c, area) - origin * area * (a.head + b.head + c.head) / 3.0)
                              .Cross(n) * rhoG;
            out.wetArea += area;
            wetCentroidSum += area * (a.p + b.p + c.p) / 3.0;
        };
        auto addDry = [&](const Point &a, const Point &b, const Point &c, const Vec3 &n) {
            double area = (b.p - a.p).Cross(c.p - a.p).Length() / 2;
            if (area <= 0)
            {
                return;
            }
            out.dryArea += area;
            if (windDragCoefficient <= 0)
            {
                return;
            }
            Vec3 centroid = (a.p + b.p + c.p) / 3.0;
            Vec3 wind = ocean.WindVelocity(centroid, t);
            if (wind == Vec3::Zero)
            {
                return;
            }
            Vec3 pointVel = linearVelocity + angularVelocity.Cross(centroid - origin);
            Vec3 rel = wind - pointVel;
            double speed = rel.Length();
            if (speed < 1e-6)
            {
                return;
            }
            // flat plate drag on the faces the wind hits
            double facing = -n.Dot(rel / speed);
            if (facing <= 0)
            {
                return;
            }
            Vec3 f = 0.5 * rhoAir * windDragCoefficient * area * facing * speed * rel;
            out.windForce += f;
            out.windTorque += (centroid - origin).Cross(f);
        };

        const auto &tris = hull.triangles;
        for (size_t ti = 0; ti < tris.size(); ++ti)
        {
            const Point &a = points[tris[ti][0]], &b = points[tris[ti][1]], &c = points[tris[ti][2]];
            const Vec3 n = linkPose.Rot().RotateVector(hull.normals[ti]);
            const bool wa = a.head >= 0, wb = b.head >= 0, wc = c.head >= 0;
            if (wa && wb && wc)
            {
                addWet(a, b, c, n);
                continue;
            }
            if (!wa && !wb && !wc)
            {
                addDry(a, b, c, n);
                continue;
            }
            // Cut the triangle at head = 0 into a wet and a dry polygon (a triangle and a quad, at most 4 points each)
            std::array<const Point *, 3> v{&a, &b, &c};
            std::array<Point, 4> wet, dry;
            int nWet = 0, nDry = 0;
            for (int i = 0; i < 3; ++i)
            {
                const Point &p = *v[i], &q = *v[(i + 1) % 3];
                if (p.head >= 0)
                {
                    wet[nWet++] = p;
                }
                else
                {
                    dry[nDry++] = p;
                }
                if ((p.head >= 0) != (q.head >= 0))
                {
                    double f = p.head / (p.head - q.head);
                    Point x{p.p + (q.p - p.p) * f, 0.0};
                    wet[nWet++] = x;
                    dry[nDry++] = x;
                }
            }
            for (int i = 1; i + 1 < nWet; ++i)
            {
                addWet(wet[0], wet[i], wet[i + 1], n);
            }
            for (int i = 1; i + 1 < nDry; ++i)
            {
                addDry(dry[0], dry[i], dry[i + 1], n);
            }
        }

        const double total = out.wetArea + out.dryArea;
        out.wetFraction = total > 0 ? out.wetArea / total : 0.0;
        out.wetCentroid = out.wetArea > 0 ? wetCentroidSum / out.wetArea : origin;
        out.displacedVolume = rhoG > 0 ? out.force.Z() / rhoG : 0.0;
        return out;
    }
}
