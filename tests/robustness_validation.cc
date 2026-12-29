/*
 * One context, or one CPU caller, through the situations a long-lived engine
 * meets, each followed by calculations that must still give the CPU
 * reference's areas bit for bit:
 *   - rejected input (non-finite coordinates, radii that are not positive,
 *     boxes no cell grid can cover), alone and in the middle of a batch;
 *   - systems that grow, shrink and change point count, algorithm and output,
 *     so that buffers are reallocated, reused and rerun after an overflow;
 *   - several contexts working at once on several threads.
 * Usage: robustness_validation cpu|cuda|vulkan
 */
#include "fastsasa.h"
#include "fastsasa_cpu.h"
#include "fastsasa_trajectory.h"
#include "test_env.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> failures(0);
bool on_cpu = false;

struct System {
    int atoms = 0;
    int frames = 0;
    std::vector<double> x, y, z, radii;
    std::vector<unsigned int> masks;
};

/* Protein-like density; every 50th atom nearly coincides with its
 * predecessor, and frames differ in extent. */
System make_system(int atoms, int frames, unsigned int seed)
{
    System s;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double box = std::cbrt(atoms / 0.05);

    s.atoms = atoms;
    s.frames = frames;
    for (int a = 0; a < atoms; ++a) {
        s.radii.push_back(1.5 + 0.5 * uniform(rng));
        s.masks.push_back(a % 11 == 0 ? 1u : a % 17 == 0 ? 2u : 0u);
    }
    for (int f = 0; f < frames; ++f) {
        const double stretch = 1.0 + 0.5 * (f % 3);
        for (int a = 0; a < atoms; ++a) {
            if (a % 50 == 49) {
                s.x.push_back(s.x.back() + 1.0e-5);
                s.y.push_back(s.y.back());
                s.z.push_back(s.z.back() - 1.0e-6);
            } else {
                s.x.push_back(box * stretch * uniform(rng));
                s.y.push_back(box * uniform(rng));
                s.z.push_back(box * uniform(rng) + 100.0 * f);
            }
        }
    }
    return s;
}

/* A centre inside a ring of 100 atoms: more arcs per slice than the GPU
 * Lee-Richards buffer holds, so the GPU hands those atoms to the CPU. */
System arc_overflow_system()
{
    System s;
    s.atoms = 101;
    s.frames = 1;
    for (int a = 0; a < 101; ++a) {
        const double angle = 2.0 * 3.14159265358979323846 * a / 100.0;
        s.x.push_back(a == 100 ? 0.0 : 3.0 * std::cos(angle));
        s.y.push_back(a == 100 ? 0.0 : 3.0 * std::sin(angle));
        s.z.push_back(0.0);
        s.radii.push_back(a == 100 ? 1.8 : 1.0);
        s.masks.push_back(1u);
    }
    return s;
}

struct Areas {
    std::vector<double> total, atom, selection;
};

/* Per-atom areas and totals in one call, selections in another. */
int calculate(fastsasa_context *context, const System &s, int points, int algorithm, Areas &out)
{
    fastsasa_topology topology = {s.radii.data(), nullptr, s.atoms, 0};
    fastsasa_soa_frames frames = {s.x.data(), s.y.data(), s.z.data(), s.frames};
    fastsasa_parameters parameters = {1.4, points, algorithm, FASTSASA_PRECISION_FP64};
    int status;

    out.total.assign(static_cast<size_t>(s.frames), -1.0);
    out.atom.assign(static_cast<size_t>(s.frames) * s.atoms, -1.0);
    out.selection.assign(static_cast<size_t>(s.frames) * 2u, -1.0);
    if (context == nullptr) {
        status = fastsasa_cpu_calc_trajectory_soa(&topology, &frames, &parameters, 4,
                                                  out.total.data(), out.atom.data(), nullptr);
        if (status != FASTSASA_SUCCESS) return status;
        return fastsasa_cpu_calc_trajectory_soa_selection(&topology, &frames, s.masks.data(), 2, &parameters, 4,
                                                          nullptr, out.selection.data());
    }
    status = fastsasa_context_calc_trajectory_soa(context, &topology, &frames, &parameters,
                                                  out.total.data(), out.atom.data(), nullptr);
    if (status != FASTSASA_SUCCESS) return status;
    return fastsasa_context_calc_trajectory_soa_selection(context, &topology, &frames, s.masks.data(), 2,
                                                          &parameters, nullptr, out.selection.data());
}

bool same(const std::vector<double> &a, const std::vector<double> &b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(double) * a.size()) == 0;
}

struct Case {
    std::string name;
    System system;
    int points;
    int algorithm;
    Areas expected;
};

void check(fastsasa_context *context, const Case &c, const char *when)
{
    Areas got;
    const int status = calculate(context, c.system, c.points, c.algorithm, got);

    if (status != FASTSASA_SUCCESS) {
        std::fprintf(stderr, "%s %s: %s %s\n", c.name.c_str(), when, fastsasa_status_string(status), fastsasa_last_error());
        ++failures;
    } else if (!same(got.atom, c.expected.atom) || !same(got.total, c.expected.total) ||
               !same(got.selection, c.expected.selection)) {
        std::fprintf(stderr, "%s %s: areas differ from the CPU reference\n", c.name.c_str(), when);
        ++failures;
    }
}

void reject(fastsasa_context *context, System system, const char *what, int points, const Case &after)
{
    Areas got;
    if (calculate(context, system, points, FASTSASA_ALGORITHM_SHRAKE_RUPLEY, got) == FASTSASA_SUCCESS) {
        std::fprintf(stderr, "%s was accepted\n", what);
        ++failures;
    }
    check(context, after, (std::string("after ") + what).c_str());
}

fastsasa_context *open_context()
{
    fastsasa_context *context = nullptr;
    if (!on_cpu && fastsasa_context_create(&context) != FASTSASA_SUCCESS) return nullptr;
    return context;
}

} // namespace

int main(int argc, char **argv)
{
    const std::string backend = argc > 1 ? argv[1] : "cpu";
    const int SR = FASTSASA_ALGORITHM_SHRAKE_RUPLEY;
    const int LR = FASTSASA_ALGORITHM_LEE_RICHARDS;

    on_cpu = backend == "cpu";
    setenv("FASTSASA_BACKEND", backend.c_str(), 1);
    fastsasa_context *context = open_context();
    if (!on_cpu && (context == nullptr || backend != fastsasa_context_backend(context) ||
                    fastsasa_context_set_precision(context, FASTSASA_PRECISION_FP64) != FASTSASA_SUCCESS)) {
        fastsasa_context_free(context);
        std::printf("robustness_validation,backend,%s,status,%s,reason,no_device\n", backend.c_str(),
                    std::getenv("FASTSASA_REQUIRE_GPU_TESTS") != nullptr ? "fail" : "skip");
        return std::getenv("FASTSASA_REQUIRE_GPU_TESTS") != nullptr ? 1 : 0;
    }

    /* sizes, frame counts, point counts and algorithms in an order that grows
     * and shrinks every buffer */
    std::vector<Case> cases;
    cases.push_back({"400 atoms x 40", make_system(400, 40, 1), 100, SR, {}});
    cases.push_back({"arc overflow", arc_overflow_system(), 20, LR, {}});
    cases.push_back({"9000 atoms x 2", make_system(9000, 2, 2), 100, SR, {}});
    cases.push_back({"1 atom x 3", make_system(1, 3, 3), 100, SR, {}});
    cases.push_back({"400 atoms x 5, 1000 points", make_system(400, 5, 4), 1000, SR, {}});
    cases.push_back({"3000 atoms, Lee-Richards", make_system(3000, 2, 5), 10, LR, {}});
    cases.push_back({"300 atoms x 200, 64 points", make_system(300, 200, 6), 64, SR, {}});
    cases.push_back({"500 atoms x 2, 1200 points", make_system(500, 2, 7), 1200, SR, {}});
    cases.push_back({"6000 atoms x 9", make_system(6000, 9, 8), 100, SR, {}});
    setenv("FASTSASA_CPU_KERNEL", "reference", 1);
    for (Case &c : cases) {
        if (calculate(nullptr, c.system, c.points, c.algorithm, c.expected) != FASTSASA_SUCCESS) {
            std::fprintf(stderr, "%s: CPU reference failed\n", c.name.c_str());
            return 1;
        }
    }
    setenv("FASTSASA_CPU_KERNEL", on_cpu ? "mask" : "", 1);

    for (int round = 0; round < 2; ++round) {
        for (const Case &c : cases) check(context, c, round == 0 ? "on a new context" : "on a used context");
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (int frames : {1, 60}) {
        const System good = make_system(400, frames, 9);
        const size_t late = good.x.size() - 7;     /* in the last frame */
        System bad = good;
        bad.y[late] = nan;
        reject(context, bad, "a NaN coordinate", 100, cases[0]);
        bad = good;
        bad.z[late] = -inf;
        reject(context, bad, "an infinite coordinate", 100, cases[6]);
        bad = good;
        bad.radii[3] = -2.0;                       /* with the probe: below zero */
        reject(context, bad, "a negative radius", 100, cases[2]);
        bad = good;
        bad.radii[5] = nan;
        reject(context, bad, "a NaN radius", 100, cases[4]);
        bad = good;
        bad.x[late] = 1.0e13;
        bad.y[late] = 1.0e13;
        if (on_cpu) {
            /* the CPU may cover such a box; it must only stay usable */
            Areas ignored;
            (void)calculate(context, bad, 100, SR, ignored);
            check(context, cases[0], "after an enormous box");
        } else {
            reject(context, bad, "an enormous box", 100, cases[0]);
        }
    }

    /* Every thread its own context, all at work together, each through the
     * cases from a different start. */
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            fastsasa_context *own = open_context();
            if (!on_cpu && own == nullptr) {
                std::fprintf(stderr, "thread %d: no context\n", t);
                ++failures;
                return;
            }
            for (size_t i = 0; i < 2 * cases.size(); ++i) {
                check(own, cases[(i + 2u * static_cast<size_t>(t)) % cases.size()], "beside three other threads");
            }
            fastsasa_context_free(own);
        });
    }
    for (std::thread &thread : threads) thread.join();
    check(context, cases[0], "after the threads");
    fastsasa_context_free(context);

    std::printf("robustness_validation,backend,%s,status,%s,failures,%d\n", backend.c_str(),
                failures == 0 ? "pass" : "fail", failures.load());
    return failures == 0 ? 0 : 1;
}
