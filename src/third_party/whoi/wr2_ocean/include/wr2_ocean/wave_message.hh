#ifndef WR2_OCEAN_WAVE_MESSAGE_HH
#define WR2_OCEAN_WAVE_MESSAGE_HH

// The sea state the Ocean system publishes for the ocean shaders (gz.msgs.Double_V on /ocean/waves by default):
//
//   [format (1), time (s), component count n, then n x kFields:
//    dirX, dirY, wavenumber (rad/m), amplitude (m), amplitude rate (m/s), steepness, phase (rad), omega (rad/s)]
//
// A component at sim time t' draws as theta = wavenumber * (dir . (x, y)) - (phase + omega * (t' - time)) with
// amplitude + amplitude rate * (t' - time), so a renderer can extrapolate smoothly between messages.
// Header only (no gz dependency) so both sides use the same layout.

#include <cstddef>
#include <vector>

#include "wr2_ocean/ocean_model.hh"

namespace wr2_ocean
{
    constexpr double kWaveMessageFormat = 1;
    constexpr size_t kWaveMessageFields = 8;

    inline std::vector<double> EncodeWaves(const WaveSnapshot &snap)
    {
        std::vector<double> d{kWaveMessageFormat, snap.time, static_cast<double>(snap.waves.size())};
        for (const auto &c : snap.waves)
        {
            d.insert(d.end(), {c.dirX, c.dirY, c.wavenumber, c.amplitude, c.amplitudeRate, c.steepness, c.phase,
                               c.omega});
        }
        return d;
    }

    // false if the data isn't a sea state this code understands
    inline bool DecodeWaves(const std::vector<double> &d, WaveSnapshot &snap)
    {
        if (d.size() < 3 || d[0] != kWaveMessageFormat)
        {
            return false;
        }
        const size_t n = static_cast<size_t>(d[2]);
        if (d.size() != 3 + n * kWaveMessageFields)
        {
            return false;
        }
        snap.time = d[1];
        snap.waves.resize(n);
        for (size_t i = 0; i < n; ++i)
        {
            const double *f = &d[3 + i * kWaveMessageFields];
            auto &c = snap.waves[i];
            c.index = static_cast<int>(i);
            c.dirX = f[0];
            c.dirY = f[1];
            c.wavenumber = f[2];
            c.amplitude = f[3];
            c.amplitudeRate = f[4];
            c.steepness = f[5];
            c.phase = f[6];
            c.omega = f[7];
        }
        return true;
    }
}

#endif  // WR2_OCEAN_WAVE_MESSAGE_HH
