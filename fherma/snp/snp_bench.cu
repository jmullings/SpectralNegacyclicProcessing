// A local, reproducible benchmark of the submitted answer.
//
// The platform's harness (fherma/main.cpp) times one call per case inside a
// process it starts and discards, so it reports each case and nothing across
// cases or points. This driver closes that gap and nothing else: it reads the
// same bundles, calls the same engine through snp/solve_api.h, and clocks the
// same boundaries.
//
// The one thing it must not get wrong is the barrier. swi_engine_run queues and
// returns; the platform's settle() stops the clock, not the next call. So every
// interval here is closed by snp_sync, and the two intervals it can print are:
//
//     run        the multiplication alone — what the platform scores
//     end_to_end h2d + run + d2h — what a caller actually pays
//
// Usage:
//     snp_bench <point dir> [--seeds N] [--reference] [--json out.json]
//
// With no --seeds the whole bundle is taken as given. --reference compares every
// coefficient of every case against snp/reference.hpp and exits non-zero on any
// disagreement.
#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "point.hpp"
#include "reference.hpp"
#include "solve_api.h"

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

struct Row {
    size_t index = 0;
    double h2d = 0.0, run = 0.0, d2h = 0.0, end_to_end = 0.0;
    bool verified = false;
    size_t mismatches = 0;
    double worst = 0.0;  // largest |c_got - c_want| mod q over the case
};

// mean and the sample standard deviation of what was measured. A 3-seed sample
// cannot support more than this, and saying so with a spread is more honest than
// quoting a mean alone.
void spread(const std::vector<double>& v, double& mean, double& sd) {
    mean = 0.0;
    if (v.empty()) { sd = 0.0; return; }
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    if (v.size() < 2) { sd = 0.0; return; }
    double acc = 0.0;
    for (double x : v) acc += (x - mean) * (x - mean);
    sd = std::sqrt(acc / static_cast<double>(v.size() - 1));
}

// |got - want| mod q, in words. Only meaningful when both are canonical, which
// the reference guarantees for its side and the engine's contract for the other.
double numeric_gap(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want,
                   const std::vector<uint32_t>& q) {
    mpz_t g, w, m, d;
    mpz_inits(g, w, m, d, nullptr);
    mpz_import(m, q.size(), -1, sizeof(uint32_t), 0, 0, q.data());
    double worst = 0.0;
    const size_t L = q.size();
    for (size_t at = 0; at < got.size(); at += L) {
        mpz_import(g, L, -1, sizeof(uint32_t), 0, 0, got.data() + at);
        mpz_import(w, L, -1, sizeof(uint32_t), 0, 0, want.data() + at);
        mpz_sub(d, g, w);
        // Distance on the ring, not on Z: q-1 and 0 are neighbours.
        if (mpz_sgn(d) < 0) {
            mpz_neg(d, d);
            mpz_sub(d, m, d);
        }
        if (mpz_cmp_d(d, worst) > 0) worst = mpz_get_d(d);
    }
    mpz_clears(g, w, m, d, nullptr);
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    std::string root_arg, json_out;
    long seeds = 0;
    bool do_reference = false;

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--seeds" && i + 1 < argc) seeds = std::atol(argv[++i]);
        else if (k == "--reference") do_reference = true;
        else if (k == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (k == "-h" || k == "--help") {
            std::printf(
                "usage: %s <point dir> [--seeds N] [--reference] [--json out.json]\n"
                "\n"
                "Bundles are the ones scripts/make_test_point.py writes and the\n"
                "FHERMA harness reads: manifest.json, point/q.bin, cases/NNNNNN/.\n"
                "Times are the multiplication alone and the whole round trip, each\n"
                "closed by a device barrier.\n",
                argv[0]);
            return 0;
        } else if (!k.empty() && k[0] == '-') {
            std::fprintf(stderr, "snp_bench: unknown option %s\n", k.c_str());
            return 2;
        } else if (root_arg.empty()) {
            root_arg = k;
        } else {
            std::fprintf(stderr, "snp_bench: more than one point directory\n");
            return 2;
        }
    }
    if (root_arg.empty()) {
        std::fprintf(stderr, "usage: solution <point directory>\n");
        return 2;
    }

    const snp::fs::path root(root_arg);
    snp::Point p;
    try {
        p = snp::read_point(root);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "snp_bench: %s\n", e.what());
        return 2;
    }

    const size_t cases = seeds > 0 ? static_cast<size_t>(seeds) : p.cases;
    if (cases > p.cases) {
        std::fprintf(stderr,
                     "snp_bench: asked for %zu case(s), the bundle holds %u\n",
                     cases, p.cases);
        return 2;
    }

    std::printf("[snp] B=%u N=%u W=%u L=%u cases=%zu reference=%s\n", p.B, p.N, p.W,
                p.L, cases, do_reference ? "on" : "off");

    const Clock::time_point setup_from = Clock::now();
    snp_state* st = snp_init(p.B, p.N, p.W, p.L, p.q.data());
    const double setup = seconds(setup_from, Clock::now());
    if (!st) {
        std::fprintf(stderr, "snp_bench: snp_init rejected the point\n");
        return 1;
    }
    const int K = snp_rns_limbs(st);
    std::printf("[snp] init_s=%.6f rns_limbs=%d\n", setup, K);

    std::vector<Row> rows;
    std::vector<double> runs, ends;
    std::vector<uint32_t> got(p.words());
    size_t total_mismatches = 0;
    double worst_gap = 0.0;
    int exit_code = 0;

    try {
        for (size_t i = 0; i < cases; ++i) {
            const snp::Case c = snp::read_case(root, i, p);
            Row row;
            row.index = i;

            // h2d is clocked alone: it is not part of the score, but it is part
            // of what a caller waits for, so it is measured rather than assumed.
            const auto t0 = Clock::now();
            snp_h2d(st, c.a.data(), c.b.data());
            snp_sync(st);
            const auto t1 = Clock::now();

            // The scored interval: queue the transform, then wait for it.
            const auto t2 = Clock::now();
            snp_run(st);
            snp_sync(st);
            const auto t3 = Clock::now();

            snp_d2h(st, got.data());
            const auto t4 = Clock::now();

            row.h2d = seconds(t0, t1);
            row.run = seconds(t2, t3);
            row.d2h = seconds(t3, t4);
            row.end_to_end = seconds(t0, t4);

            snp::write_answer(root, i, got);
            runs.push_back(row.run);
            ends.push_back(row.end_to_end);

            if (do_reference) {
                std::vector<uint32_t> want;
                snp::reference_negacyclic(c.a, c.b, p.B, p.N, p.L, p.q, want);
                size_t bad = 0;
                for (size_t at = 0; at < got.size(); ++at) {
                    if (got[at] != want[at]) ++bad;
                }
                row.verified = bad == 0;
                row.mismatches = bad;
                row.worst = numeric_gap(got, want, p.q);
                total_mismatches += bad;
                worst_gap = std::max(worst_gap, row.worst);
            }
            rows.push_back(row);

            std::printf("[snp] case %zu run=%.6fs end_to_end=%.6fs", i, row.run,
                        row.end_to_end);
            if (do_reference) {
                std::printf(" %s (%zu word%s differ)",
                            row.verified ? "MATCH" : "MISMATCH", row.mismatches,
                            row.mismatches == 1 ? "" : "s");
            }
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "snp_bench: %s\n", e.what());
        snp_free(st);
        return 1;
    }
    snp_free(st);

    double run_mean = 0.0, run_sd = 0.0, end_mean = 0.0, end_sd = 0.0;
    spread(runs, run_mean, run_sd);
    spread(ends, end_mean, end_sd);

    double run_min = runs.empty() ? 0.0 : *std::min_element(runs.begin(), runs.end());
    double run_max = runs.empty() ? 0.0 : *std::max_element(runs.begin(), runs.end());

    std::printf("\n[snp] %-10s %12s %12s %12s\n", "point", "run mean", "run sd",
                "end mean");
    std::printf("[snp] %-10s %12.6f %12.6f %12.6f\n",
                ("B" + std::to_string(p.B) + "-N" + std::to_string(p.N) + "-W" +
                 std::to_string(p.W))
                    .c_str(),
                run_mean * 1e3, run_sd * 1e3, end_mean * 1e3);
    if (do_reference) {
        if (total_mismatches == 0) {
            std::printf("[snp] reference: every coefficient of every case agrees\n");
        } else {
            std::printf("[snp] reference: %zu word(s) differ, worst |c-got - c-want|"
                        " mod q = %.0f\n",
                        total_mismatches, worst_gap);
            exit_code = 1;
        }
    }

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        if (!out) {
            std::fprintf(stderr, "snp_bench: cannot write %s\n", json_out.c_str());
            return 1;
        }
        out << std::setprecision(17);
        out << "{\"B\":" << p.B << ",\"N\":" << p.N << ",\"W\":" << p.W
            << ",\"L\":" << p.L << ",\"rns_limbs\":" << K << ",\"setup_s\":"
            << setup << ",\"reference\":" << (do_reference ? "true" : "false")
            << ",\"cases\":[";
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            if (i) out << ",";
            out << "{\"i\":" << r.index << ",\"h2d_s\":" << r.h2d
                << ",\"run_s\":" << r.run << ",\"d2h_s\":" << r.d2h
                << ",\"end_to_end_s\":" << r.end_to_end;
            if (do_reference) {
                out << ",\"verified\":" << (r.verified ? "true" : "false")
                    << ",\"mismatched_words\":" << r.mismatches
                    << ",\"worst_gap\":" << r.worst;
            }
            out << "}";
        }
        out << "],\"summary\":{\"run_mean_s\":" << run_mean << ",\"run_sd_s\":" << run_sd
            << ",\"run_min_s\":" << run_min << ",\"run_max_s\":" << run_max
            << ",\"end_to_end_mean_s\":" << end_mean << ",\"end_to_end_sd_s\":" << end_sd
            << ",\"cases\":" << rows.size() << "}}\n";
        std::printf("[snp] wrote %s\n", json_out.c_str());
    }

    return exit_code;
}
