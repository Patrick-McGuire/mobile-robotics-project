#ifndef WR2_OCEAN_HULL_HH
#define WR2_OCEAN_HULL_HH

// A vehicle or boat hull as a closed triangle mesh, and the forces the water and air put on it.
//
// Buoyancy and wave forces come from integrating the water pressure (hydrostatic plus linear wave pressure, see
// OceanModel::PressureHead) over the wetted surface, with each triangle cut at the local wave surface. That gives
// the right buoyancy, center of buoyancy, freeboard and roll/pitch restoring for any hull shape, heave/pitch/roll
// in waves, and the Froude-Krylov wave force, without separate models for each. Dry triangles get wind drag.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>

#include "wr2_ocean/ocean_model.hh"

namespace wr2_ocean
{
    using Pose = gz::math::Pose3d;

    struct HullForces;
    class HullMesh;
    HullForces ComputeHullForces(const HullMesh &hull, const Pose &linkPose, const Vec3 &linearVelocity,
                                 const Vec3 &angularVelocity, const OceanModel &ocean, double t,
                                 double windDragCoefficient);

    class HullMesh
    {
    public:
        // Axis along the pose's local z, like an SDF cylinder. Includes end caps. The length is split into rings so
        // the panel diagonals are at most maxEdge (roughly square panels if maxEdge is 0 or smaller than the sides).
        // Long panels are fine: pressure is linear across them, and the waterline accuracy comes from 'around'.
        static HullMesh Cylinder(double radius, double length, const Pose &pose, int around = 16, double maxEdge = 0);
        static HullMesh Box(const Vec3 &size, const Pose &pose);
        // Any closed triangle mesh (e.g. loaded from a file), in its own frame, then posed and scaled
        static HullMesh FromTriangles(const std::vector<Vec3> &vertices, const std::vector<std::array<uint32_t, 3>> &triangles,
                                      const Pose &pose, const Vec3 &scale = Vec3::One);

        void Append(const HullMesh &other);
        // Splits triangles until no edge is longer than maxEdge, so pressure and the surface cut are resolved
        void Subdivide(double maxEdge);
        // Computes normals, areas and volume. Flips all triangles if they wind inward. Call after building.
        void Finalize();

        const std::vector<Vec3> &Vertices() const { return vertices; }
        const std::vector<std::array<uint32_t, 3>> &Triangles() const { return triangles; }
        double Area() const { return area; }
        double Volume() const { return volume; }                      // enclosed volume, m^3
        const Vec3 &CenterOfVolume() const { return centerOfVolume; }  // link frame
        bool Closed() const { return closed; }                         // every edge shared by exactly two triangles

    private:
        std::vector<Vec3> vertices;  // link frame
        std::vector<std::array<uint32_t, 3>> triangles;
        std::vector<Vec3> normals;   // link frame, outward
        std::vector<double> areas;
        double area{0};
        double volume{0};
        Vec3 centerOfVolume{0, 0, 0};
        bool closed{false};

        friend HullForces ComputeHullForces(const HullMesh &, const Pose &, const Vec3 &, const Vec3 &, const OceanModel &,
                                            double, double);
    };

    struct HullForces
    {
        Vec3 force{0, 0, 0};    // world frame, water pressure (buoyancy + waves)
        Vec3 torque{0, 0, 0};   // world frame, about the link origin
        Vec3 windForce{0, 0, 0};
        Vec3 windTorque{0, 0, 0};
        double wetArea{0};
        double dryArea{0};
        double wetFraction{0};           // wet area / total area
        Vec3 wetCentroid{0, 0, 0};       // world frame, area weighted; the link origin if dry
        double displacedVolume{0};       // vertical pressure force / (rho g), m^3
    };

    // ComputeHullForces (declared above): linkPose is the link frame in the world, linearVelocity the world velocity
    // of the link origin, angularVelocity in the world frame.
}

#endif  // WR2_OCEAN_HULL_HH
