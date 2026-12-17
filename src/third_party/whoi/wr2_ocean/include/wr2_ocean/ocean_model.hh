#ifndef WR2_OCEAN_OCEAN_MODEL_HH
#define WR2_OCEAN_OCEAN_MODEL_HH

// The ocean every wr2 physics plugin asks: waves, currents, wind and water properties as functions of
// position and time. It's one instance per process (gazebo server), set up by the wr2 Ocean world system
// from ocean.yaml, so every plugin (hull, fins, thrusters, DVL, GPS, depth sensor) sees the same water.
// Without an Ocean system it's a calm sea with no current or wind, 1000 kg/m^3 water.
//
// Frames: world ENU, z up, mean sea surface at z = 0. Times are sim time in seconds.
//
// Waves: a fixed set of Gerstner components (wavenumber, direction, steepness never change once configured).
// What changes is each component's amplitude (crossfaded to new targets, SetTargetAmplitudes) and its frequency
// (Doppler shift from the live surface current). The model integrates each component's phase as time goes on
// (Advance), so neither kind of change makes the waves jump. The Ocean system publishes that state (Waves()) and
// the ocean shaders draw exactly it, so the ocean model is the one source of truth for the drawn sea too.
// Components whose amplitude has faded to nothing drop out of the active list, and each evaluation skips the
// components that are negligible at that depth, so unused or short components cost nothing deep down.
// Advance and the evaluation functions are meant to be called from the same thread (gazebo's update thread).

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <gz/math/Vector3.hh>

namespace wr2_ocean
{
    using Vec3 = gz::math::Vector3d;

    // Most wave components there can be: the ocean shaders' uniform arrays are this long
    constexpr int kMaxWaves = 16;

    // One component of the sea's fixed set of waves
    struct Wave
    {
        double amplitude{0};   // meters, at the start (the model crossfades it from there)
        double wavenumber{0};  // rad/m
        double omega{0};       // rad/s at load, with the Doppler shift from the configured surface current
        double dirX{1}, dirY{0};  // unit vector the wave travels along
        double steepness{0};   // Gerstner horizontal displacement factor, same as the shader
    };

    // The sea state the shaders draw, at one moment: every active component with its phase then.
    // theta(x, y, t') = wavenumber * (dir . (x, y)) - (phase + omega * (t' - time)),
    // amplitude(t') ~ amplitude + amplitudeRate * (t' - time) for t' close to time.
    struct WaveSnapshot
    {
        double time{0};
        struct Component
        {
            int index{0};  // in the configured component list
            double dirX{1}, dirY{0}, wavenumber{0}, amplitude{0}, amplitudeRate{0}, steepness{0}, phase{0},
                omega{0};
        };
        std::vector<Component> waves;
    };

    // Gridded current field: regular lattice in x/y (or lon/lat), z and optionally time, trilinear in space
    // and linear in time.
    class CurrentField
    {
    public:
        enum class OutOfBounds { Clamp, Zero };
        enum class TimeMode { Clamp, Loop };

        // Loads a CSV with a header row. Columns (any order):
        //   position: x,y (meters, local ENU) or lon,lat (degrees)
        //   vertical: z (meters, up) or depth (meters, down)
        //   time:     t (seconds), optional
        //   velocity: u,v (east, north m/s), w (up m/s) optional
        // The points must form a full regular grid (every combination of the unique coordinate values).
        // lat/lon are converted with an equirectangular approximation around originLatDeg/originLonDeg.
        // Throws std::runtime_error with a readable message on bad files.
        static std::shared_ptr<CurrentField> LoadCsv(const std::string &path, double originLatDeg,
                                                     double originLonDeg, OutOfBounds oob, TimeMode timeMode);

        Vec3 Sample(double x, double y, double z, double t) const;

        const std::vector<double> &Xs() const { return xs; }
        const std::vector<double> &Ys() const { return ys; }
        const std::vector<double> &Zs() const { return zs; }
        const std::vector<double> &Ts() const { return ts; }

    private:
        std::vector<double> xs, ys, zs, ts;  // sorted axes, x/y local meters
        std::vector<Vec3> data;               // index ((it * nz + iz) * ny + iy) * nx + ix
        OutOfBounds outOfBounds{OutOfBounds::Clamp};
        TimeMode timeMode{TimeMode::Clamp};
        bool geographic{false};
        double lat0{0}, lon0{0};

        Vec3 At(size_t ix, size_t iy, size_t iz, size_t it) const;
    };

    struct OceanConfig
    {
        std::vector<Wave> waves;  // the fixed components, at most kMaxWaves
        double rampUpTime{2.0};   // seconds for waves to grow at startup
        double activeThreshold{0.001};  // m: a component drops out below this amplitude, back in at twice it

        Vec3 constantCurrent{0, 0, 0};
        // depth below the local surface (m, positive down) -> current added on top, linearly interpolated,
        // held at the ends
        std::vector<std::pair<double, Vec3>> currentProfile;
        std::shared_ptr<CurrentField> currentField;

        Vec3 wind{0, 0, 0};            // m/s ENU, the direction the wind blows toward
        double windGustStd{0};          // m/s, per horizontal axis
        double windGustTimeConstant{5};  // s
        unsigned int windGustSeed{1};

        double waterDensity{1000};
        double airDensity{1.2};
        double gravity{9.81};
    };

    // Reads ocean.yaml. Relative field file paths are relative to the yaml file. Throws std::runtime_error.
    // originLat/Lon are only used for lat/lon current fields.
    OceanConfig LoadOceanConfig(const std::string &path, double originLatDeg = 0, double originLonDeg = 0);

    class OceanModel
    {
    public:
        // The process-wide ocean
        static OceanModel &Instance();

        // A separate ocean (e.g. one that only drives the drawn surface)
        OceanModel() = default;

        void Configure(const OceanConfig &config);
        OceanConfig Config() const;
        bool Configured() const { return configured; }

        // Live inputs, set by the Ocean system
        // Replaces the constant current (what /ocean_current has always meant)
        void SetCurrentOverride(const std::optional<Vec3> &current);
        void SetWindGust(const Vec3 &gust);

        // Moves the waves to time t: integrates each component's phase, updates the Doppler shift from the current
        // surface current, and updates which components are active. Going back in time (a sim reset) restarts the
        // waves from their configured state.
        void Advance(double t);

        // Crossfades every component's amplitude linearly from what it is at time t to amplitudes[i] over fadeTime
        // seconds (missing entries keep their target). Continuous however fast: amplitude is all that changes.
        void SetTargetAmplitudes(const std::vector<double> &amplitudes, double fadeTime, double t);

        // The active components and their phases at time t, what the shaders draw
        WaveSnapshot Waves(double t) const;
        size_t ActiveWaveCount() const { return active.size(); }

        // Surface height at (x, y), including the Gerstner horizontal shift, so it matches the drawn surface
        double SurfaceElevation(double x, double y, double t) const;

        // Hydrostatic plus linear wave pressure, as meters of water: -z + sum(a e^(k (z - eta)) cos(theta)).
        // 0 at the local surface, -z deep down, negative above the surface. The wave part dies off as e^(k z),
        // which is why a pressure sensor stops seeing short waves a little way down.
        double PressureHead(const Vec3 &p, double t) const;

        // Both at once, cheaper than calling them separately. waves: the components to use (SelectWaves), or null
        // to pick them for p's depth. Near the surface that's every active component, so eta is the drawn surface
        // there; deeper down eta leaves out waves too small to matter at that depth.
        void SurfaceAndPressureHead(const Vec3 &p, double t, double &eta, double &head,
                                    const std::vector<int> *waves = nullptr) const;

        // The active components that matter anywhere at or below height z (amplitude * e^(k (z - max wave height))
        // above ~0.1 mm). Callers evaluating many points pick once for the shallowest one.
        void SelectWaves(double z, std::vector<int> &out) const;

        // Linear (Airy) wave orbital velocity / acceleration, decaying as e^(k (z - eta)). Zero above the surface.
        Vec3 WaveVelocity(const Vec3 &p, double t) const;
        Vec3 WaveAcceleration(const Vec3 &p, double t) const;

        // Current: constant (or override) + depth profile + field. The profile follows the moving surface.
        Vec3 CurrentVelocity(const Vec3 &p, double t) const;

        // Current + wave orbital velocity below the surface, zero above it
        Vec3 WaterVelocity(const Vec3 &p, double t) const;

        // Wind + gust above the surface, zero below it
        Vec3 WindVelocity(const Vec3 &p, double t) const;

        // Water below the surface, air above
        double Density(const Vec3 &p, double t) const;
        double WaterDensity() const { return config.waterDensity; }
        double AirDensity() const { return config.airDensity; }
        double Gravity() const { return config.gravity; }

        // Upper bound on the surface height: the sum of the active amplitudes (their larger crossfade end)
        double MaxWaveHeight() const { return maxWaveHeight; }

    private:
        // Live state of one component
        struct WaveState
        {
            double fromAmplitude{0}, toAmplitude{0};  // crossfade, without the startup ramp
            double fadeStart{0}, fadeDuration{0};
            double omega{0};  // rad/s now, with the Doppler shift
            double phase{0};  // at stateTime
            bool active{false};
        };

        void ResetWaves();
        double Envelope(int i, double t) const;   // crossfaded amplitude, no ramp
        double Amplitude(int i, double t) const;  // with the startup ramp
        double Theta(int i, double x0, double y0, double t) const;
        double DopplerOmega(int i) const;
        void UpdateActive(double t);
        // Finds the undisplaced surface point whose Gerstner-shifted position is (x, y), using the given components,
        // and returns their phases there
        void Phases(double x, double y, double t, const std::vector<int> &waves, std::vector<double> &theta) const;
        double Ramp(double t) const;
        Vec3 ProfileCurrent(double depth) const;
        Vec3 SurfaceCurrent() const;

        OceanConfig config;
        std::atomic<bool> configured{false};

        std::vector<WaveState> state;
        std::vector<int> active;
        double stateTime{0};
        double maxWaveHeight{0};

        mutable std::mutex liveMutex;
        std::optional<Vec3> currentOverride;
        Vec3 windGust{0, 0, 0};
    };
}

#endif  // WR2_OCEAN_OCEAN_MODEL_HH
