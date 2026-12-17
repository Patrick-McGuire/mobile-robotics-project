#ifndef WR2_GZ_PLUGINS_OCEAN_PHYSICS_COMMON_HH
#define WR2_GZ_PLUGINS_OCEAN_PHYSICS_COMMON_HH

// Small helpers shared by the wr2 ocean physics plugins (Ocean, VehicleHydrodynamics, Fin, Thruster, Gps, DepthSensor)

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <set>
#include <string>

#include <gz/math/Vector3.hh>
#include <gz/sim/Entity.hh>
#include <sdf/Element.hh>

#include "wr2_ocean/ocean_model.hh"

namespace wr2_ocean_physics
{
    template <typename T>
    T Param(const std::shared_ptr<const sdf::Element> &sdf, const std::string &name, const T &def)
    {
        return sdf->Get<T>(name, def).first;
    }

    inline double Seconds(const std::chrono::steady_clock::duration &d)
    {
        return std::chrono::duration<double>(d).count();
    }

    // 0 in air, 1 in water, ramping over span (m) centered on the local surface
    inline double Wetness(const wr2_ocean::OceanModel &ocean, const gz::math::Vector3d &p, double t, double span)
    {
        double eta = ocean.SurfaceElevation(p.X(), p.Y(), t);
        if (span <= 0)
        {
            return p.Z() <= eta ? 1.0 : 0.0;
        }
        return std::clamp(0.5 + (eta - p.Z()) / span, 0.0, 1.0);
    }

    // The models a VehicleHydrodynamics acts on, so the Ocean system can warn about vehicles in the water that have
    // none (nothing holds them up: a stale install, or legacy plugins in a wr2 world). One set for the library
    inline std::mutex &HydrodynamicsModelsMutex()
    {
        static std::mutex m;
        return m;
    }
    inline std::set<gz::sim::Entity> &HydrodynamicsModels()
    {
        static std::set<gz::sim::Entity> models;
        return models;
    }
}

#endif  // WR2_GZ_PLUGINS_OCEAN_PHYSICS_COMMON_HH
