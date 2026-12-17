#include "wr2_ocean/ocean_model.hh"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace wr2_ocean
{
    namespace
    {
        constexpr double kEarthRadius = 6371000.0;

        std::string Trim(const std::string &s)
        {
            size_t a = s.find_first_not_of(" \t\r\n");
            size_t b = s.find_last_not_of(" \t\r\n");
            return a == std::string::npos ? "" : s.substr(a, b - a + 1);
        }

        std::string Lower(std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
            return s;
        }

        // Index of the cell containing v and the fraction along it; false if outside the axis
        bool Locate(const std::vector<double> &axis, double v, size_t &i, double &f)
        {
            if (axis.size() == 1)
            {
                i = 0;
                f = 0;
                return v == axis[0];
            }
            if (v < axis.front() || v > axis.back())
            {
                return false;
            }
            auto it = std::upper_bound(axis.begin(), axis.end(), v);
            i = std::min<size_t>(std::distance(axis.begin(), it) - 1, axis.size() - 2);
            f = (v - axis[i]) / (axis[i + 1] - axis[i]);
            return true;
        }

        double ClampToAxis(const std::vector<double> &axis, double v)
        {
            return std::clamp(v, axis.front(), axis.back());
        }
    }

    // ------------------------------------------------------------------ CurrentField

    std::shared_ptr<CurrentField> CurrentField::LoadCsv(const std::string &path, double originLatDeg,
                                                        double originLonDeg, OutOfBounds oob, TimeMode timeMode)
    {
        std::ifstream file(path);
        if (!file)
        {
            throw std::runtime_error("current field: can't open " + path);
        }

        std::string line;
        std::vector<std::string> header;
        while (std::getline(file, line))
        {
            line = Trim(line);
            if (line.empty() || line[0] == '#')
            {
                continue;
            }
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, ','))
            {
                header.push_back(Lower(Trim(cell)));
            }
            break;
        }
        auto col = [&](const std::string &name) -> int {
            auto it = std::find(header.begin(), header.end(), name);
            return it == header.end() ? -1 : static_cast<int>(std::distance(header.begin(), it));
        };

        auto field = std::shared_ptr<CurrentField>(new CurrentField());
        field->outOfBounds = oob;
        field->timeMode = timeMode;
        int cx = col("x"), cy = col("y"), cz = col("z"), cdepth = col("depth"), ct = col("t");
        int clon = col("lon"), clat = col("lat"), cu = col("u"), cv = col("v"), cw = col("w");
        if (cx < 0 || cy < 0)
        {
            if (clon < 0 || clat < 0)
            {
                throw std::runtime_error("current field " + path + ": needs x,y or lon,lat columns");
            }
            field->geographic = true;
            field->lat0 = originLatDeg;
            field->lon0 = originLonDeg;
        }
        if (cz < 0 && cdepth < 0)
        {
            throw std::runtime_error("current field " + path + ": needs a z or depth column");
        }
        if (cu < 0 || cv < 0)
        {
            throw std::runtime_error("current field " + path + ": needs u and v columns");
        }

        struct Row
        {
            double x, y, z, t;
            Vec3 vel;
        };
        std::vector<Row> rows;
        size_t lineNo = 1;
        while (std::getline(file, line))
        {
            ++lineNo;
            line = Trim(line);
            if (line.empty() || line[0] == '#')
            {
                continue;
            }
            std::vector<double> values;
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, ','))
            {
                try
                {
                    values.push_back(std::stod(cell));
                }
                catch (const std::exception &)
                {
                    throw std::runtime_error("current field " + path + ": bad number on line " + std::to_string(lineNo));
                }
            }
            if (values.size() < header.size())
            {
                throw std::runtime_error("current field " + path + ": short row on line " + std::to_string(lineNo));
            }
            Row r;
            if (field->geographic)
            {
                // Grid axes stay in lon/lat (degrees) so a regular lon/lat grid stays regular
                r.x = values[clon];
                r.y = values[clat];
            }
            else
            {
                r.x = values[cx];
                r.y = values[cy];
            }
            r.z = cz >= 0 ? values[cz] : -values[cdepth];
            r.t = ct >= 0 ? values[ct] : 0.0;
            r.vel = Vec3(values[cu], values[cv], cw >= 0 ? values[cw] : 0.0);
            rows.push_back(r);
        }
        if (rows.empty())
        {
            throw std::runtime_error("current field " + path + ": no data rows");
        }

        auto axis = [&](auto get) {
            std::set<double> s;
            for (const auto &r : rows)
            {
                s.insert(get(r));
            }
            return std::vector<double>(s.begin(), s.end());
        };
        field->xs = axis([](const Row &r) { return r.x; });
        field->ys = axis([](const Row &r) { return r.y; });
        field->zs = axis([](const Row &r) { return r.z; });
        field->ts = axis([](const Row &r) { return r.t; });
        const size_t nx = field->xs.size(), ny = field->ys.size(), nz = field->zs.size(), nt = field->ts.size();
        if (nx * ny * nz * nt != rows.size())
        {
            throw std::runtime_error("current field " + path + ": " + std::to_string(rows.size()) +
                                     " rows don't form a full grid (" + std::to_string(nx) + " x " + std::to_string(ny) +
                                     " x " + std::to_string(nz) + " x " + std::to_string(nt) + ")");
        }
        field->data.assign(rows.size(), Vec3::Zero);
        std::vector<bool> filled(rows.size(), false);
        auto index = [&](const std::vector<double> &a, double v) {
            return static_cast<size_t>(std::distance(a.begin(), std::lower_bound(a.begin(), a.end(), v)));
        };
        for (const auto &r : rows)
        {
            size_t i = ((index(field->ts, r.t) * nz + index(field->zs, r.z)) * ny + index(field->ys, r.y)) * nx +
                       index(field->xs, r.x);
            if (filled[i])
            {
                throw std::runtime_error("current field " + path + ": duplicate grid point");
            }
            filled[i] = true;
            field->data[i] = r.vel;
        }
        return field;
    }

    Vec3 CurrentField::At(size_t ix, size_t iy, size_t iz, size_t it) const
    {
        return data[((it * zs.size() + iz) * ys.size() + iy) * xs.size() + ix];
    }

    Vec3 CurrentField::Sample(double x, double y, double z, double t) const
    {
        double gx = x, gy = y;
        if (geographic)
        {
            // local ENU meters -> lon/lat degrees
            gy = lat0 + y / kEarthRadius * 180.0 / M_PI;
            gx = lon0 + x / (kEarthRadius * std::cos(lat0 * M_PI / 180.0)) * 180.0 / M_PI;
        }
        double gz = z, gt = t;
        if (timeMode == TimeMode::Loop && ts.size() > 1)
        {
            double span = ts.back() - ts.front();
            gt = ts.front() + std::fmod(std::fmod(t - ts.front(), span) + span, span);
        }
        else
        {
            gt = ClampToAxis(ts, t);
        }
        if (outOfBounds == OutOfBounds::Clamp)
        {
            gx = ClampToAxis(xs, gx);
            gy = ClampToAxis(ys, gy);
            gz = ClampToAxis(zs, gz);
        }

        size_t ix, iy, iz, it;
        double fx, fy, fz, ft;
        if (!Locate(xs, gx, ix, fx) || !Locate(ys, gy, iy, fy) || !Locate(zs, gz, iz, fz) || !Locate(ts, gt, it, ft))
        {
            return Vec3::Zero;
        }
        const size_t dx = xs.size() > 1 ? 1 : 0, dy = ys.size() > 1 ? 1 : 0;
        const size_t dz = zs.size() > 1 ? 1 : 0, dt = ts.size() > 1 ? 1 : 0;
        Vec3 result = Vec3::Zero;
        for (int a = 0; a <= 1; ++a)
            for (int b = 0; b <= 1; ++b)
                for (int c = 0; c <= 1; ++c)
                    for (int d = 0; d <= 1; ++d)
                    {
                        double w = (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (c ? fz : 1 - fz) * (d ? ft : 1 - ft);
                        if (w == 0)
                        {
                            continue;
                        }
                        result += w * At(ix + a * dx, iy + b * dy, iz + c * dz, it + d * dt);
                    }
        return result;
    }

    // ------------------------------------------------------------------ config

    OceanConfig LoadOceanConfig(const std::string &path, double originLatDeg, double originLonDeg)
    {
        YAML::Node root;
        try
        {
            root = YAML::LoadFile(path);
        }
        catch (const std::exception &e)
        {
            throw std::runtime_error("ocean config " + path + ": " + e.what());
        }

        OceanConfig c;
        auto vec = [](const YAML::Node &n, const Vec3 &def) {
            if (!n)
            {
                return def;
            }
            auto v = n.as<std::vector<double>>();
            if (v.size() < 2 || v.size() > 3)
            {
                throw std::runtime_error("expected a 2 or 3 element vector");
            }
            return Vec3(v[0], v[1], v.size() > 2 ? v[2] : 0.0);
        };

        c.gravity = root["gravity"] ? root["gravity"].as<double>() : c.gravity;
        c.rampUpTime = root["ramp_up_time"] ? root["ramp_up_time"].as<double>() : c.rampUpTime;
        c.activeThreshold = root["active_threshold"] ? root["active_threshold"].as<double>() : c.activeThreshold;
        if (const auto water = root["water"])
        {
            c.waterDensity = water["density"] ? water["density"].as<double>() : c.waterDensity;
            c.airDensity = water["air_density"] ? water["air_density"].as<double>() : c.airDensity;
        }

        std::string dir = path.substr(0, path.find_last_of('/') + 1);
        if (const auto current = root["current"])
        {
            c.constantCurrent = vec(current["constant"], c.constantCurrent);
            if (const auto profile = current["profile"])
            {
                for (const auto &row : profile)
                {
                    auto v = row.as<std::vector<double>>();
                    if (v.size() < 3)
                    {
                        throw std::runtime_error("ocean config " + path + ": profile rows are [depth, east, north(, up)]");
                    }
                    c.currentProfile.emplace_back(v[0], Vec3(v[1], v[2], v.size() > 3 ? v[3] : 0.0));
                }
                std::sort(c.currentProfile.begin(), c.currentProfile.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
            }
            if (const auto fieldNode = current["field"])
            {
                std::string file = fieldNode["file"].as<std::string>();
                if (!file.empty() && file[0] != '/')
                {
                    file = dir + file;
                }
                auto oob = fieldNode["out_of_bounds"] && fieldNode["out_of_bounds"].as<std::string>() == "zero"
                               ? CurrentField::OutOfBounds::Zero : CurrentField::OutOfBounds::Clamp;
                auto tm = fieldNode["time"] && fieldNode["time"].as<std::string>() == "loop"
                              ? CurrentField::TimeMode::Loop : CurrentField::TimeMode::Clamp;
                c.currentField = CurrentField::LoadCsv(file, originLatDeg, originLonDeg, oob, tm);
            }
        }

        if (const auto wind = root["wind"])
        {
            c.wind = vec(wind["velocity"], c.wind);
            c.windGustStd = wind["gust_std"] ? wind["gust_std"].as<double>() : 0.0;
            c.windGustTimeConstant = wind["gust_time_constant"] ? wind["gust_time_constant"].as<double>() : 5.0;
            c.windGustSeed = wind["seed"] ? wind["seed"].as<unsigned int>() : 1;
        }

        // Waves last: the Doppler shift needs the surface current
        Vec3 surfaceCurrent = c.constantCurrent;
        if (!c.currentProfile.empty())
        {
            surfaceCurrent += c.currentProfile.front().second;  // shallowest row, held above it
        }
        if (const auto waves = root["waves"])
        {
            for (const auto &w : waves)
            {
                Wave wave;
                wave.amplitude = w["amplitude"].as<double>();
                double wavelength = w["wavelength"].as<double>();
                if (wavelength <= 0)
                {
                    throw std::runtime_error("ocean config " + path + ": wavelength must be positive");
                }
                wave.wavenumber = 2 * M_PI / wavelength;
                double heading = w["direction"].as<double>() * M_PI / 180.0;
                wave.dirX = std::cos(heading);
                wave.dirY = std::sin(heading);
                wave.steepness = w["steepness"] ? w["steepness"].as<double>() : 1.0;
                wave.omega = std::sqrt(c.gravity * wave.wavenumber) +
                             wave.wavenumber * (wave.dirX * surfaceCurrent.X() + wave.dirY * surfaceCurrent.Y());
                c.waves.push_back(wave);
            }
            if (c.waves.size() > static_cast<size_t>(kMaxWaves))
            {
                throw std::runtime_error("ocean config " + path + ": " + std::to_string(c.waves.size()) +
                                         " waves, the shaders take at most " + std::to_string(kMaxWaves));
            }
        }
        return c;
    }

    // ------------------------------------------------------------------ OceanModel

    OceanModel &OceanModel::Instance()
    {
        static OceanModel instance;
        return instance;
    }

    namespace
    {
        // Components below this contribution (m of head, or of surface height) are left out of an evaluation
        constexpr double kNegligible = 1e-4;
    }

    void OceanModel::Configure(const OceanConfig &c)
    {
        config = c;
        ResetWaves();
        configured = true;
    }

    OceanConfig OceanModel::Config() const
    {
        return config;
    }

    void OceanModel::SetCurrentOverride(const std::optional<Vec3> &current)
    {
        std::lock_guard<std::mutex> lock(liveMutex);
        currentOverride = current;
    }

    void OceanModel::SetWindGust(const Vec3 &gust)
    {
        std::lock_guard<std::mutex> lock(liveMutex);
        windGust = gust;
    }

    // ------------------------------------------------------------------ wave state

    void OceanModel::ResetWaves()
    {
        state.assign(config.waves.size(), WaveState{});
        for (size_t i = 0; i < state.size(); ++i)
        {
            state[i].fromAmplitude = state[i].toAmplitude = config.waves[i].amplitude;
            state[i].omega = config.waves[i].omega;
            // before the first Advance every component with an amplitude counts, so the model can be evaluated
            // at any time without being advanced (theta = k d.x - omega t, as the shaders always had it)
            state[i].active = std::abs(config.waves[i].amplitude) >= config.activeThreshold;
        }
        stateTime = 0;
        active.clear();
        maxWaveHeight = 0;
        for (size_t i = 0; i < state.size(); ++i)
        {
            if (state[i].active)
            {
                active.push_back(static_cast<int>(i));
                maxWaveHeight += std::abs(config.waves[i].amplitude);
            }
        }
    }

    Vec3 OceanModel::SurfaceCurrent() const
    {
        Vec3 surface;
        {
            std::lock_guard<std::mutex> lock(liveMutex);
            surface = currentOverride ? *currentOverride : config.constantCurrent;
        }
        if (!config.currentProfile.empty())
        {
            surface += config.currentProfile.front().second;  // shallowest row, held above it
        }
        return surface;
    }

    double OceanModel::DopplerOmega(int i) const
    {
        const auto &w = config.waves[i];
        const Vec3 u = SurfaceCurrent();
        return std::sqrt(config.gravity * w.wavenumber) + w.wavenumber * (w.dirX * u.X() + w.dirY * u.Y());
    }

    void OceanModel::Advance(double t)
    {
        if (t < stateTime - 1e-9)
        {
            ResetWaves();  // sim reset
        }
        const double dt = t - stateTime;
        for (size_t i = 0; i < state.size(); ++i)
        {
            auto &st = state[i];
            // the phase keeps going for inactive components too, so they come back where they'd be
            st.phase = std::fmod(st.phase + st.omega * dt, 2 * M_PI);
            st.omega = DopplerOmega(static_cast<int>(i));
        }
        stateTime = t;
        UpdateActive(t);
    }

    void OceanModel::UpdateActive(double t)
    {
        active.clear();
        maxWaveHeight = 0;
        for (size_t i = 0; i < state.size(); ++i)
        {
            auto &st = state[i];
            const double a = std::abs(Amplitude(static_cast<int>(i), t));
            const double fadeEnds = std::max(std::abs(st.fromAmplitude), std::abs(st.toAmplitude));
            // Hysteresis, so a component near the threshold doesn't flicker in and out. One fading in (or growing
            // with the startup ramp) counts from the start, so it grows from zero instead of popping in; one fading
            // out drops out once it's below the threshold, too small to see or feel
            const double target = std::abs(st.toAmplitude);
            st.active = st.active ? !(a < config.activeThreshold && target < config.activeThreshold)
                                  : (a >= 2 * config.activeThreshold || target >= 2 * config.activeThreshold);
            if (st.active)
            {
                active.push_back(static_cast<int>(i));
                maxWaveHeight += fadeEnds;
            }
        }
    }

    void OceanModel::SetTargetAmplitudes(const std::vector<double> &amplitudes, double fadeTime, double t)
    {
        for (size_t i = 0; i < state.size() && i < amplitudes.size(); ++i)
        {
            auto &st = state[i];
            st.fromAmplitude = Envelope(static_cast<int>(i), t);
            st.toAmplitude = amplitudes[i];
            st.fadeStart = t;
            st.fadeDuration = std::max(fadeTime, 0.0);
        }
        UpdateActive(t);
    }

    double OceanModel::Envelope(int i, double t) const
    {
        const auto &st = state[i];
        if (st.fadeDuration <= 0 || t >= st.fadeStart + st.fadeDuration)
        {
            return t >= st.fadeStart ? st.toAmplitude : st.fromAmplitude;
        }
        const double f = std::clamp((t - st.fadeStart) / st.fadeDuration, 0.0, 1.0);
        return st.fromAmplitude + (st.toAmplitude - st.fromAmplitude) * f;
    }

    double OceanModel::Amplitude(int i, double t) const
    {
        return Envelope(i, t) * Ramp(t);
    }

    double OceanModel::Theta(int i, double x0, double y0, double t) const
    {
        const auto &w = config.waves[i];
        const auto &st = state[i];
        return w.wavenumber * (w.dirX * x0 + w.dirY * y0) - (st.phase + st.omega * (t - stateTime));
    }

    WaveSnapshot OceanModel::Waves(double t) const
    {
        WaveSnapshot snap;
        snap.time = t;
        constexpr double h = 0.01;
        for (int i : active)
        {
            const auto &w = config.waves[i];
            const auto &st = state[i];
            WaveSnapshot::Component c;
            c.index = i;
            c.dirX = w.dirX;
            c.dirY = w.dirY;
            c.wavenumber = w.wavenumber;
            c.amplitude = Amplitude(i, t);
            c.amplitudeRate = (Amplitude(i, t + h) - c.amplitude) / h;
            c.steepness = w.steepness;
            c.phase = std::fmod(st.phase + st.omega * (t - stateTime), 2 * M_PI);
            c.omega = st.omega;
            snap.waves.push_back(c);
        }
        return snap;
    }

    void OceanModel::SelectWaves(double z, std::vector<int> &out) const
    {
        out.clear();
        const double zRel = std::min(z - maxWaveHeight, 0.0);  // the least deep a point at z can be
        for (int i : active)
        {
            const auto &st = state[i];
            const double a = std::max(std::abs(st.fromAmplitude), std::abs(st.toAmplitude));
            if (a * std::exp(config.waves[i].wavenumber * zRel) >= kNegligible)
            {
                out.push_back(i);
            }
        }
    }

    // ------------------------------------------------------------------ evaluation

    double OceanModel::Ramp(double t) const
    {
        return config.rampUpTime > 0 ? 1.0 - std::exp(-std::max(t, 0.0) / config.rampUpTime) : 1.0;
    }

    void OceanModel::Phases(double x, double y, double t, const std::vector<int> &waves,
                            std::vector<double> &theta) const
    {
        theta.resize(waves.size());
        // The shader draws the undisplaced point X0 at X0 - sum(q a d sin(theta(X0))). Find the X0 that lands on
        // (x, y), a few fixed point iterations is plenty for sensible steepness
        thread_local std::vector<double> qa;
        qa.resize(waves.size());
        for (size_t j = 0; j < waves.size(); ++j)
        {
            qa[j] = config.waves[waves[j]].steepness * Amplitude(waves[j], t);
        }
        double x0 = x, y0 = y;
        for (int iter = 0; iter < 3; ++iter)
        {
            double sx = 0, sy = 0;
            for (size_t j = 0; j < waves.size(); ++j)
            {
                const auto &w = config.waves[waves[j]];
                double s = qa[j] * std::sin(Theta(waves[j], x0, y0, t));
                sx += s * w.dirX;
                sy += s * w.dirY;
            }
            x0 = x + sx;
            y0 = y + sy;
        }
        for (size_t j = 0; j < waves.size(); ++j)
        {
            theta[j] = Theta(waves[j], x0, y0, t);
        }
    }

    double OceanModel::SurfaceElevation(double x, double y, double t) const
    {
        if (active.empty())
        {
            return 0.0;
        }
        thread_local std::vector<double> theta;
        Phases(x, y, t, active, theta);
        double eta = 0;
        for (size_t j = 0; j < active.size(); ++j)
        {
            eta += Amplitude(active[j], t) * std::cos(theta[j]);
        }
        return eta;
    }

    void OceanModel::SurfaceAndPressureHead(const Vec3 &p, double t, double &eta, double &head,
                                            const std::vector<int> *waves) const
    {
        thread_local std::vector<int> picked;
        if (!waves)
        {
            SelectWaves(p.Z(), picked);
            waves = &picked;
        }
        eta = 0;
        head = -p.Z();
        if (waves->empty())
        {
            return;
        }
        thread_local std::vector<double> theta, amp, cosTheta;
        Phases(p.X(), p.Y(), t, *waves, theta);
        amp.resize(waves->size());
        cosTheta.resize(waves->size());
        for (size_t j = 0; j < waves->size(); ++j)
        {
            amp[j] = Amplitude((*waves)[j], t);
            cosTheta[j] = std::cos(theta[j]);
            eta += amp[j] * cosTheta[j];
        }
        const double zRel = std::min(p.Z() - eta, 0.0);
        for (size_t j = 0; j < waves->size(); ++j)
        {
            head += amp[j] * std::exp(config.waves[(*waves)[j]].wavenumber * zRel) * cosTheta[j];
        }
    }

    double OceanModel::PressureHead(const Vec3 &p, double t) const
    {
        double eta, head;
        SurfaceAndPressureHead(p, t, eta, head);
        return head;
    }

    Vec3 OceanModel::WaveVelocity(const Vec3 &p, double t) const
    {
        thread_local std::vector<int> waves;
        SelectWaves(p.Z(), waves);
        if (waves.empty())
        {
            return Vec3::Zero;
        }
        thread_local std::vector<double> theta;
        Phases(p.X(), p.Y(), t, waves, theta);
        double eta = 0;
        for (size_t j = 0; j < waves.size(); ++j)
        {
            eta += Amplitude(waves[j], t) * std::cos(theta[j]);
        }
        const double zRel = p.Z() - eta;
        if (zRel > 0)
        {
            return Vec3::Zero;
        }
        Vec3 v = Vec3::Zero;
        for (size_t j = 0; j < waves.size(); ++j)
        {
            const auto &w = config.waves[waves[j]];
            // orbital speed uses the intrinsic frequency, relative to the water the wave travels in
            double omega0 = std::sqrt(config.gravity * w.wavenumber);
            double amp = Amplitude(waves[j], t) * omega0 * std::exp(w.wavenumber * zRel);
            double c = std::cos(theta[j]), s = std::sin(theta[j]);
            v += Vec3(amp * c * w.dirX, amp * c * w.dirY, amp * s);
        }
        return v;
    }

    Vec3 OceanModel::WaveAcceleration(const Vec3 &p, double t) const
    {
        thread_local std::vector<int> waves;
        SelectWaves(p.Z(), waves);
        if (waves.empty())
        {
            return Vec3::Zero;
        }
        thread_local std::vector<double> theta;
        Phases(p.X(), p.Y(), t, waves, theta);
        double eta = 0;
        for (size_t j = 0; j < waves.size(); ++j)
        {
            eta += Amplitude(waves[j], t) * std::cos(theta[j]);
        }
        const double zRel = p.Z() - eta;
        if (zRel > 0)
        {
            return Vec3::Zero;
        }
        Vec3 a = Vec3::Zero;
        for (size_t j = 0; j < waves.size(); ++j)
        {
            const auto &w = config.waves[waves[j]];
            double omega0 = std::sqrt(config.gravity * w.wavenumber);
            double amp = Amplitude(waves[j], t) * omega0 * state[waves[j]].omega * std::exp(w.wavenumber * zRel);
            double c = std::cos(theta[j]), s = std::sin(theta[j]);
            a += Vec3(amp * s * w.dirX, amp * s * w.dirY, -amp * c);
        }
        return a;
    }

    Vec3 OceanModel::ProfileCurrent(double depth) const
    {
        const auto &prof = config.currentProfile;
        if (prof.empty())
        {
            return Vec3::Zero;
        }
        if (depth <= prof.front().first)
        {
            return prof.front().second;
        }
        if (depth >= prof.back().first)
        {
            return prof.back().second;
        }
        auto it = std::upper_bound(prof.begin(), prof.end(), depth,
                                   [](double d, const auto &row) { return d < row.first; });
        const auto &hi = *it;
        const auto &lo = *(it - 1);
        double f = (depth - lo.first) / (hi.first - lo.first);
        return lo.second * (1 - f) + hi.second * f;
    }

    Vec3 OceanModel::CurrentVelocity(const Vec3 &p, double t) const
    {
        Vec3 current;
        {
            std::lock_guard<std::mutex> lock(liveMutex);
            current = currentOverride ? *currentOverride : config.constantCurrent;
        }
        if (!config.currentProfile.empty())
        {
            // the profile follows the moving surface, so a surface current doesn't vanish in a trough
            double eta = SurfaceElevation(p.X(), p.Y(), t);
            current += ProfileCurrent(std::max(eta - p.Z(), 0.0));
        }
        if (config.currentField)
        {
            current += config.currentField->Sample(p.X(), p.Y(), p.Z(), t);
        }
        return current;
    }

    Vec3 OceanModel::WaterVelocity(const Vec3 &p, double t) const
    {
        if (p.Z() > -maxWaveHeight && p.Z() > SurfaceElevation(p.X(), p.Y(), t))
        {
            return Vec3::Zero;
        }
        return CurrentVelocity(p, t) + WaveVelocity(p, t);
    }

    Vec3 OceanModel::WindVelocity(const Vec3 &p, double t) const
    {
        if (p.Z() < maxWaveHeight && p.Z() < SurfaceElevation(p.X(), p.Y(), t))
        {
            return Vec3::Zero;
        }
        std::lock_guard<std::mutex> lock(liveMutex);
        return config.wind + windGust;
    }

    double OceanModel::Density(const Vec3 &p, double t) const
    {
        const bool below = p.Z() <= -maxWaveHeight || (p.Z() <= maxWaveHeight &&
                                                         p.Z() <= SurfaceElevation(p.X(), p.Y(), t));
        return below ? config.waterDensity : config.airDensity;
    }
}
