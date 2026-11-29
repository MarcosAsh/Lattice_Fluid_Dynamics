/*
 * CLI parsing tests. No GL context needed.
 */

#include "../lib/cli.h"

#include <getopt.h>
#include <stdio.h>
#include <string.h>

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        tests_run++;                                                           \
        if (!(cond)) {                                                         \
            tests_failed++;                                                    \
            printf("  FAIL: %s (line %d)\n", msg, __LINE__);                   \
        }                                                                      \
    } while (0)

// Parse up to two arguments after a fake argv[0]
static int parse(CliOptions *opts, const char *arg0, const char *arg1) {
    char prog[] = "3d_fluid_simulation_car";
    char a0[600] = "", a1[600] = "";
    char *argv[4] = {prog, NULL, NULL, NULL};
    int argc = 1;
    if (arg0) {
        snprintf(a0, sizeof(a0), "%s", arg0);
        argv[argc++] = a0;
    }
    if (arg1) {
        snprintf(a1, sizeof(a1), "%s", arg1);
        argv[argc++] = a1;
    }
    optind = 0;
    opterr = 0;
    return cli_parse(argc, argv, opts);
}

static void test_defaults(void) {
    printf("test: defaults\n");
    CliOptions o;
    CHECK(parse(&o, NULL, NULL) == 0, "no args parses");
    CHECK(o.windSpeed == 1.0f, "default wind");
    CHECK(o.collisionMode == 2, "default collision");
    CHECK(o.gridX == 128 && o.gridY == 64 && o.gridZ == 64, "default grid");
    CHECK(o.spongeCells == -1, "default sponge is auto");
    CHECK(o.scaleFromCLI == 0, "scale not set");
    CHECK(o.seedSet == 0, "seed not set");
}

static void test_collision_operator(void) {
    printf("test: collision operator\n");
    CliOptions o;
    CHECK(parse(&o, NULL, NULL) == 0 && o.collisionOperator == CLI_OP_MRT,
          "default operator is mrt");
    CHECK(parse(&o, "--collision-operator=bgk", NULL) == 0 &&
              o.collisionOperator == CLI_OP_BGK,
          "bgk");
    CHECK(parse(&o, "--collision-operator=reg", NULL) == 0 &&
              o.collisionOperator == CLI_OP_REGULARIZED,
          "reg alias");
    CHECK(parse(&o, "--entropic", NULL) == 0 &&
              o.collisionOperator == CLI_OP_ENTROPIC,
          "--entropic alias");
    CHECK(parse(&o, "--collision-operator=bgk", "--mrt") == 0 &&
              o.collisionOperator == CLI_OP_MRT,
          "--mrt alias, last wins");
    CHECK(parse(&o, "--collision-operator=recursive", NULL) == 0 &&
              o.collisionOperator == CLI_OP_RECURSIVE &&
              strcmp(cli_operator_name(o.collisionOperator), "recursive") == 0,
          "recursive");
    CHECK(parse(&o, "--collision-operator=rr", NULL) == 0 &&
              o.collisionOperator == CLI_OP_RECURSIVE,
          "rr alias");
    CHECK(parse(&o, "--collision-operator=trt", NULL) != 0,
          "unknown operator rejected");
    CHECK(parse(&o, NULL, NULL) == 0 && o.tauFloor == 0.52f,
          "tau floor 0.52 by default");
    CHECK(parse(&o, "--tau-floor=0.505", NULL) == 0 && o.tauFloor == 0.505f,
          "--tau-floor");
    CHECK(parse(&o, "--tau-floor=0.5", NULL) != 0, "tau floor 0.5 rejected");
    CHECK(parse(&o, NULL, NULL) == 0 && o.strictReynolds == 0,
          "strict Re off by default");
    CHECK(parse(&o, "--strict-reynolds", NULL) == 0 && o.strictReynolds == 1,
          "--strict-reynolds");
}

static void test_valid_values(void) {
    printf("test: valid values\n");
    CliOptions o;
    CHECK(parse(&o, "--wind=2.5", NULL) == 0 && o.windSpeed == 2.5f,
          "float option");
    CHECK(parse(&o, "--wind=9", NULL) == 0 && o.windSpeed == 5.0f,
          "wind clamps to 5");
    CHECK(parse(&o, "--viz=99", NULL) == 0 &&
              o.visualizationMode == CLI_NUM_VIZ_MODES - 1,
          "viz clamps to last mode");
    CHECK(parse(&o, "--grid=64x32x16", NULL) == 0 && o.gridX == 64 &&
              o.gridY == 32 && o.gridZ == 16,
          "XxYxZ grid");
    CHECK(parse(&o, "--grid=128", NULL) == 0 && o.gridX == 128 &&
              o.gridY == 64 && o.gridZ == 64,
          "single number grid");
    CHECK(parse(&o, "-g", "32x16x16") == 0 && o.gridX == 32,
          "short grid option");
    CHECK(parse(&o, "--scale=0.5", NULL) == 0 && o.scaleFromCLI == 1 &&
              o.modelScale == 0.5f,
          "scale sets flag and value");
    CHECK(parse(&o, "--angle=25", NULL) == 0 &&
              strstr(o.modelPath, "ahmed_25deg") != NULL,
          "angle picks Ahmed model");
    CHECK(parse(&o, "--output=/tmp/frames", NULL) == 0 &&
              strcmp(o.outputPath, "/tmp/frames") == 0,
          "output path");
    CHECK(parse(&o, "--seed=42", NULL) == 0 && o.seedSet == 1 && o.seed == 42,
          "seed");
    CHECK(parse(&o, "--seed=0", NULL) == 0 && o.seedSet == 1 && o.seed == 0,
          "seed zero");
    CHECK(parse(&o, "--seed=4294967295", NULL) == 0 && o.seed == 4294967295u,
          "largest seed");
}

static void test_invalid_values(void) {
    printf("test: invalid values are rejected\n");
    CliOptions o;
    const char *bad[] = {
        "--wind=abc",
        "--wind=1.5x",
        "--wind=nan",
        "--wind=",
        "--duration=5.0",
        "--duration=99999999999",
        "--viz=two",
        "--grid=64x32",
        "--grid=0x32x32",
        "--grid=-64x32x32",
        "--grid=64x32x32x8",
        "--grid=64x32x",
        "--grid=1",
        "--scale=0",
        "--scale=-1",
        "--sponge=auto",
        "--bogus",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char msg[128];
        snprintf(msg, sizeof(msg), "rejects %s", bad[i]);
        CHECK(parse(&o, bad[i], NULL) == -1, msg);
    }

    const char *badSeeds[] = {"--seed=",
                              "--seed=abc",
                              "--seed=12x",
                              "--seed=-1",
                              "--seed=+5",
                              "--seed= 5",
                              "--seed=4294967296"};
    for (size_t i = 0; i < sizeof(badSeeds) / sizeof(badSeeds[0]); i++) {
        char msg[128];
        snprintf(msg, sizeof(msg), "rejects %s", badSeeds[i]);
        CHECK(parse(&o, badSeeds[i], NULL) == -1, msg);
    }

    char longPath[600];
    memset(longPath, 'a', sizeof(longPath) - 1);
    longPath[sizeof(longPath) - 1] = '\0';
    memcpy(longPath, "--model=", 8);
    CHECK(parse(&o, longPath, NULL) == -1, "rejects over-long path");
}

static void test_manifest_path(void) {
    printf("test: manifest path\n");
    CliOptions o;
    CHECK(parse(&o, NULL, NULL) == 0 && o.manifestPath[0] == '\0',
          "no manifest without output");
    CHECK(parse(&o, "--output=/tmp/run", NULL) == 0 &&
              strcmp(o.manifestPath, "/tmp/run/manifest.json") == 0,
          "defaults into the output directory");
    CHECK(parse(&o, "--output=/tmp/run", "--manifest=/tmp/m.json") == 0 &&
              strcmp(o.manifestPath, "/tmp/m.json") == 0,
          "explicit path wins");
}

static void test_converge_options(void) {
    printf("test: convergence options\n");
    CliOptions o;
    CHECK(parse(&o, NULL, NULL) == 0 && o.convergeTol == 0.0f &&
              o.convergeWindow == 20 && o.maxDuration == 0,
          "off by default");
    CHECK(parse(&o, "--converge=0.01", "--max-duration=30") == 0 &&
              o.convergeTol == 0.01f && o.renderDuration == 30,
          "max-duration sets the headless cap");
    CHECK(parse(&o, "--converge=0.01", "--duration=10") == 0 &&
              o.renderDuration == 10,
          "duration works as the cap");
    CHECK(parse(&o, "--converge=0.01", "--converge-window=8") == -1,
          "converge needs a headless run");
    CHECK(parse(&o, "--max-duration=30", NULL) == -1,
          "max-duration needs converge");
    CHECK(parse(&o, "--converge=0", "--duration=10") == -1, "zero tolerance");
    CHECK(parse(&o, "--converge=1.5", "--duration=10") == -1,
          "tolerance below 1");
    CHECK(parse(&o, "--converge-window=3", NULL) == -1, "window too small");
}

static void test_checkpoint_options(void) {
    printf("test: checkpoint options\n");
    CliOptions o;
    CHECK(parse(&o, NULL, NULL) == 0 && !o.checkpointPath[0] &&
              o.checkpointInterval == 0 && !o.restartPath[0],
          "off by default");
    CHECK(parse(&o, "--checkpoint=a.ckpt", "--checkpoint-interval=50") == 0 &&
              strcmp(o.checkpointPath, "a.ckpt") == 0 &&
              o.checkpointInterval == 50,
          "path and interval");
    CHECK(parse(&o, "--restart=b.ckpt", NULL) == 0 &&
              strcmp(o.restartPath, "b.ckpt") == 0,
          "restart path");
    CHECK(parse(&o, "--checkpoint-interval=50", NULL) == -1,
          "interval needs --checkpoint");
    CHECK(parse(&o, "--checkpoint=a", "--checkpoint-interval=0") == -1,
          "interval must be positive");
    CHECK(parse(&o, "--checkpoint=a", "--checkpoint-interval=x") == -1,
          "interval must be a number");
}

static void test_help(void) {
    printf("test: --help and --version ask for a clean exit\n");
    CliOptions o;
    CHECK(parse(&o, "--help", NULL) == 1, "--help returns 1");
    CHECK(parse(&o, "--version", NULL) == 1, "--version returns 1");
    const char *v = cli_version();
    CHECK(strstr(v, " (") != NULL && v[strlen(v) - 1] == ')',
          "version string has a git part");
}

int main(void) {
    printf("=== CLI Tests ===\n\n");
    test_defaults();
    test_collision_operator();
    test_valid_values();
    test_invalid_values();
    test_manifest_path();
    test_converge_options();
    test_checkpoint_options();
    test_help();
    printf("\n%d/%d checks passed\n", tests_run - tests_failed, tests_run);
    return tests_failed == 0 ? 0 : 1;
}
