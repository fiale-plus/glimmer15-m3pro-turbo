#pragma once
#include <array>

namespace glimmer {
class WidthController {
public:
    static constexpr std::array<unsigned,3> widths{1,8,16}; // telemetry buckets
    unsigned choose() {
        sampled_ = current_;
        if (trial_left_) return sampled_=16;
        if (current_ == 8 && since_probe_ >= cooldown_ && high_streak_ >= 3) {
            sampled_ = 16;
            trial_left_ = 2;
            since_probe_ = 0;
            stats16_ = {};
        }
        return sampled_;
    }
    void observe(unsigned committed, double ms) {
        if (sampled_ == 8) {
            ++since_probe_;
            // Avoid letting one unusually good first round seed a long-lived high signal.
            if (samples8_ < 8) ++samples8_;
            const double a = 1. / samples8_;
            tau8_ += a*(double(committed-1)-tau8_);
            s6_ += a*(double(committed >= 8)-s6_); // S_6 (zero-based) survives all 7 proposals.
            stats8_.add(committed,ms,a);
            if (tau8_ >= 4.2 || s6_ >= .40) ++high_streak_; else high_streak_=0;
        } else {
            stats16_.add(committed,ms,trial_left_ == 1 ? .5 : .125);
            if (trial_left_) {
                if (--trial_left_) return;
                if (stats16_.rate() > 1.03*stats8_.rate()) current_ = 16;
                // A failed probe on an exceptionally accepting run can retry sooner.
                cooldown_ = tau8_ >= 5.0 ? 4 : 20;
                high_streak_ = 0;
            } else if (stats16_.rate() < stats8_.rate()) {
                current_ = 8;
                cooldown_ = 12;
                since_probe_ = high_streak_ = 0;
            }
        }
    }
private:
    struct Estimate {
        double tokens=0, ms=0;
        void add(unsigned n, double t, double a) {
            if (!ms) a=1.;
            tokens+=a*(n-tokens); ms+=a*(t-ms);
        }
        double rate() const { return ms>0 ? tokens/ms : 0; }
    };
    Estimate stats8_, stats16_;
    unsigned current_=8, sampled_=8, since_probe_=0, cooldown_=6, trial_left_=0;
    unsigned samples8_=0, high_streak_=0;
    double tau8_=0, s6_=0;
};
} // namespace glimmer
