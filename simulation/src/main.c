#define _USE_MATH_DEFINES
#include <SDL2/SDL.h>
#include <glad/gl.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

#include "../lib/gl_context.h"
#include "../lib/lbm.h"
#include "../lib/particle_system.h"
#include "../obj-file-loader/lib/model_loader.h"
#include "../lib/render_model.h"
#include "../lib/opengl_utils.h"
#include "../lib/config.h"
#include "../lib/ml_predict.h"
#include "../lib/superres.h"

#include "../lib/cli.h"
#include "../lib/convergence.h"
#include "../lib/drag_metrics.h"
#include "../lib/event_handlers.h"
#include "../lib/gl_helpers.h"
#include "../lib/manifest.h"
#include "../lib/model_bounds.h"
#include "../lib/view_matrix.h"
#include "../lib/vti_export.h"

#define GPU_PARTICLES MAX_PARTICLES

// Global model transform (definitions)
float g_modelScale = 1.0f;
float g_offsetX = 0.0f;
float g_offsetY = -0.1f;
float g_offsetZ = -0.9f;
float g_carRotationY = 360.0f;

// Camera rotation variables
float cameraAngleY = 0.0f;
float cameraAngleX = 0.3f;
float cameraDistance = 6.0f;
float cameraTargetX = -1.5f; // between car center and wake
float cameraTargetY = 0.0f;
float cameraTargetZ = 0.0f;

// Mouse control variables
int mouseDown = 0;
int middleMouseDown = 0;
int lastMouseX = 0;
int lastMouseY = 0;

// Visualization mode
float maxSpeed = 0.5f;

// LBM settings
int useLBM = 1;
LBMGrid *lbmGrid = NULL;
int lbmSubsteps = 10;

// Pause / single-step
int paused = 0;
int stepOnce = 0;

const char *vizModeNames[] = {"Depth",
                              "Velocity Magnitude",
                              "Velocity Direction",
                              "Particle Lifetime",
                              "Turbulence",
                              "Flow Progress",
                              "Vorticity",
                              "Pathlines",
                              "Pressure",
                              "Streamlines"};
const int numVizModes = CLI_NUM_VIZ_MODES;
_Static_assert(sizeof(vizModeNames) / sizeof(vizModeNames[0]) ==
                   CLI_NUM_VIZ_MODES,
               "vizModeNames out of sync with CLI_NUM_VIZ_MODES");

static float randUnit(void) {
    return (float)rand() / (float)RAND_MAX;
}

static void seedParticles(Particle *p, int count) {
    for (int i = 0; i < count; i++) {
        // Spread particles across the full domain so the flow looks
        // continuous from the first frame instead of a single wave.
        p[i].x = -4.0f + randUnit() * 8.0f;
        p[i].y = (randUnit() - 0.5f) * 2.6f;
        p[i].z = (randUnit() - 0.5f) * 2.6f;
        p[i].padding1 = 0.0f;
        p[i].vx = 0.3f + randUnit() * 0.1f;
        p[i].vy = 0.0f;
        p[i].vz = 0.0f;
        // Stagger lifetimes so particles respawn at different times
        // instead of all at once.
        p[i].life = 0.2f + randUnit() * 0.8f;
    }
}

static double monotonicSeconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Body cells in the solid mask, read back once before the main loop
static long countSolidCells(LBMGrid *grid) {
    int *solid = (int *)malloc((size_t)grid->totalCells * sizeof(int));
    if (!solid)
        return -1;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, grid->solidBuffer);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER,
                       0,
                       (size_t)grid->totalCells * sizeof(int),
                       solid);
    long n = 0;
    for (int i = 0; i < grid->totalCells; i++)
        n += solid[i] == 1;
    free(solid);
    return n;
}

#define TAG_RUN           CKPT_TAG('R', 'U', 'N', 'S')
#define TAG_CD            CKPT_TAG('C', 'D', 'S', 'R')
#define TAG_CL            CKPT_TAG('C', 'L', 'S', 'R')
#define RUN_STATE_VERSION 1

// Main loop state a restart needs, no padding so the bytes are defined
typedef struct {
    double cdSum, cdCorrSum, clSum;
    int32_t version;
    int32_t frameCount, outputFrameCount, cdStartFrame;
    int32_t cdSamples, cdHistoryCount, converged, unstableSamples;
    int32_t clCount, convCount, convRejected, convConverged;
    int32_t manConverged, manStopFrame;
    float cdEma;
    float cdHistory[CD_HISTORY_SIZE];
    // cd, cdCorr, cdEma, cl, cdPressure, cdFriction, tStar, flowThroughs
    float last[8];
    float pad;
} TunnelState;
_Static_assert(sizeof(TunnelState) ==
                   3 * sizeof(double) + 14 * 4 + (CD_HISTORY_SIZE + 10) * 4,
               "TunnelState has padding");

static int writeCheckpoint(const char *path,
                           LBMGrid *grid,
                           float u,
                           const char *model,
                           const TunnelState *ts,
                           const ConvergenceDetector *conv,
                           const float *clSeries,
                           char *err,
                           size_t errLen) {
    CkptHeader h;
    if (LBM_CheckpointHeader(grid, u, &h) != 0) {
        snprintf(err, errLen, "cannot hash the geometry");
        return -1;
    }
    const BuildInfo *b = cli_build_info();
    snprintf(h.model, sizeof(h.model), "%s", model);
    snprintf(h.commit, sizeof(h.commit), "%s", b->gitCommit);
    h.dirty = b->gitDirty;
    CkptWriter *w = ckpt_create(path, &h, err, errLen);
    if (!w)
        return -1;
    size_t cdBytes = (size_t)conv->count * sizeof(float);
    size_t clBytes = (size_t)ts->clCount * sizeof(float);
    if (LBM_SaveState(grid, w) || ckpt_begin_section(w, TAG_RUN, sizeof(*ts)) ||
        ckpt_write(w, ts, sizeof(*ts)) ||
        ckpt_begin_section(w, TAG_CD, cdBytes) ||
        ckpt_write(w, conv->samples, cdBytes) ||
        ckpt_begin_section(w, TAG_CL, clBytes) ||
        ckpt_write(w, clSeries, clBytes)) {
        snprintf(err, errLen, "cannot write %s", path);
        ckpt_abort(w);
        return -1;
    }
    return ckpt_commit(w, err, errLen);
}

// Reads n floats of a section into *buf, growing it to at least n
static int
readSeries(CkptReader *r, uint32_t tag, int n, float **buf, int *capacity) {
    uint64_t bytes;
    if (ckpt_find(r, tag, &bytes) || bytes != (uint64_t)n * sizeof(float))
        return -1;
    if (n > *capacity) {
        float *p = (float *)realloc(*buf, (size_t)n * sizeof(float));
        if (!p)
            return -1;
        *buf = p;
        *capacity = n;
    }
    return ckpt_read(r, *buf, (size_t)n * sizeof(float));
}

int main(int argc, char *argv[]) {
    CliOptions opts;
    int cliStatus = cli_parse(argc, argv, &opts);
    if (cliStatus != 0)
        return cliStatus > 0 ? 0 : 2;

    double startClock = monotonicSeconds();
    RunManifest man;
    manifest_init(&man, &opts);
    int wantManifest = opts.manifestPath[0] != '\0';
    {
        time_t now = time(NULL);
        struct tm utc;
        if (gmtime_r(&now, &utc))
            strftime(man.startTimeUtc,
                     sizeof(man.startTimeUtc),
                     "%Y-%m-%dT%H:%M:%SZ",
                     &utc);
    }

    printf("Starting 3D Fluid Simulation...\n");
    // --seed makes particle spawning repeatable; the LBM solve does not use
    // rand(), so drag results do not depend on it.
    unsigned int particleSeed =
        opts.seedSet ? opts.seed : (unsigned int)time(NULL);
    srand(particleSeed);
    man.particleSeed = (long long)particleSeed;

    float windSpeed = opts.windSpeed;
    int visualizationMode = opts.visualizationMode;
    int collisionMode = opts.collisionMode;
    int renderDuration = opts.renderDuration;
    char outputPath[256];
    strncpy(outputPath, opts.outputPath, sizeof(outputPath));
    outputPath[sizeof(outputPath) - 1] = '\0';
    char modelPath[512];
    strncpy(modelPath, opts.modelPath, sizeof(modelPath));
    modelPath[sizeof(modelPath) - 1] = '\0';
    int slantAngle = opts.slantAngle;
    float reynoldsNumber = opts.reynoldsNumber;
    int scaleFromCLI = opts.scaleFromCLI;
    if (scaleFromCLI)
        g_modelScale = opts.modelScale;
    int gridX = opts.gridX, gridY = opts.gridY, gridZ = opts.gridZ;
    float smagorinskyCs = opts.smagorinskyCs;
    int collisionOperator = opts.collisionOperator;
    float turbulenceIntensity = opts.turbulenceIntensity;
    int spongeCells = opts.spongeCells;
    char vtkOutputPath[256];
    strncpy(vtkOutputPath, opts.vtkOutputPath, sizeof(vtkOutputPath));
    vtkOutputPath[sizeof(vtkOutputPath) - 1] = '\0';
    int vtkInterval = opts.vtkInterval;
    int vtkStats = opts.vtkStats;
    int useSuperRes = opts.useSuperRes;
    char srWeightsPath[256];
    strncpy(srWeightsPath, opts.srWeightsPath, sizeof(srWeightsPath));
    srWeightsPath[sizeof(srWeightsPath) - 1] = '\0';
    char srNormPath[256];
    strncpy(srNormPath, opts.srNormPath, sizeof(srNormPath));
    srNormPath[sizeof(srNormPath) - 1] = '\0';

    // Print config
    printf("Configuration:\n");
    printf("  Version: %s\n", cli_version());
    printf("  Model: %s\n", modelPath);
    if (slantAngle > 0)
        printf("  Slant Angle: %d°\n", slantAngle);
    printf("  Wind Speed: %.1f m/s\n", windSpeed);
    printf("  Visualization: %d\n", visualizationMode);
    printf("  Collision: %d\n", collisionMode);
    if (reynoldsNumber > 0)
        printf("  Reynolds: %.0f\n", reynoldsNumber);

    if (collisionMode == 3 && !useLBM) {
        printf("  Voxel collision (mode 3) requires LBM; falling back to AABB "
               "(mode 1)\n");
        collisionMode = 1;
    }

    if (renderDuration > 0) {
        printf("  Render Mode: %d seconds to %s\n", renderDuration, outputPath);
    } else {
        printf("  Mode: Interactive\n");
    }

    // Create GL context: EGL for headless, SDL for interactive
    GLContext *glCtx;
    if (renderDuration > 0) {
        glCtx = GLContext_CreateHeadless(WIDTH, HEIGHT);
    } else {
        glCtx = GLContext_CreateInteractive(WIDTH, HEIGHT);
    }
    if (!glCtx) {
        printf("Failed to create GL context\n");
        return 1;
    }

    printf("OpenGL Version: %s\n", glGetString(GL_VERSION));
    printf("GLSL Version: %s\n", glGetString(GL_SHADING_LANGUAGE_VERSION));
    printf("Renderer: %s\n", glGetString(GL_RENDERER));
    man.glVendor = (const char *)glGetString(GL_VENDOR);
    man.glRenderer = (const char *)glGetString(GL_RENDERER);
    man.glVersion = (const char *)glGetString(GL_VERSION);

    if (renderDuration == 0)
        SDL_GL_SetSwapInterval(1);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    checkGLError("After initial GL setup");

    float aspect = (float)WIDTH / HEIGHT;
    float fov = 45.0f;
    float near = 0.1f;
    float far = 100.0f;
    float top = tanf(fov * 0.5f * M_PI / 180.0f) * near;
    float bottom = -top;
    float right = top * aspect;
    float left = -right;

    float projection[16] = {(2.0f * near) / (right - left),
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            (2.0f * near) / (top - bottom),
                            0.0f,
                            0.0f,
                            (right + left) / (right - left),
                            (top + bottom) / (top - bottom),
                            -(far + near) / (far - near),
                            -1.0f,
                            0.0f,
                            0.0f,
                            -(2.0f * far * near) / (far - near),
                            0.0f};

    float view[16];
    calculateViewMatrix(view,
                        cameraAngleY,
                        cameraAngleX,
                        cameraDistance,
                        cameraTargetX,
                        cameraTargetY,
                        cameraTargetZ);

    printf("Loading shaders...\n");
    GLuint particleShaderProgram =
        createShaderProgram("shaders/particle.vert", "shaders/particle.frag");
    if (particleShaderProgram == 0) {
        printf("Failed to create particle shader program\n");
        GLContext_Destroy(glCtx);
        return 1;
    }

    GLuint computeShaderProgram = createComputeShader("shaders/particle.comp");
    if (computeShaderProgram == 0) {
        printf("Failed to create compute shader program\n");
        glDeleteProgram(particleShaderProgram);
        GLContext_Destroy(glCtx);
        return 1;
    }

    checkGLError("After shader creation");

    glUseProgram(particleShaderProgram);
    GLint projectionLoc =
        glGetUniformLocation(particleShaderProgram, "projection");
    GLint viewLoc = glGetUniformLocation(particleShaderProgram, "view");
    GLint vizModeLoc =
        glGetUniformLocation(particleShaderProgram, "visualizationMode");
    GLint maxSpeedLoc = glGetUniformLocation(particleShaderProgram, "maxSpeed");

    printf("Particle shader uniform locations: projection=%d, view=%d, "
           "vizMode=%d, maxSpeed=%d\n",
           projectionLoc,
           viewLoc,
           vizModeLoc,
           maxSpeedLoc);

    if (projectionLoc != -1) {
        glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, projection);
    }

    checkGLError("After setting uniforms");

    printf("Loading 3D model: %s\n", modelPath);
    Model carModel = loadOBJ(modelPath);
    man.modelPath = modelPath;

    if (carModel.vertexCount == 0) {
        printf("Trying fallback path ../assets/...\n");
        man.modelPath = "../assets/3d-files/car-model.obj";
        carModel = loadOBJ(man.modelPath);
    }

    printf("Model loaded: %d vertices, %d faces\n",
           carModel.vertexCount,
           carModel.faceCount);

    // Compute model center and auto-center it
    if (carModel.vertexCount > 0) {
        float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
        float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;

        for (int i = 0; i < carModel.vertexCount; i++) {
            if (carModel.vertices[i].x < minX)
                minX = carModel.vertices[i].x;
            if (carModel.vertices[i].y < minY)
                minY = carModel.vertices[i].y;
            if (carModel.vertices[i].z < minZ)
                minZ = carModel.vertices[i].z;
            if (carModel.vertices[i].x > maxX)
                maxX = carModel.vertices[i].x;
            if (carModel.vertices[i].y > maxY)
                maxY = carModel.vertices[i].y;
            if (carModel.vertices[i].z > maxZ)
                maxZ = carModel.vertices[i].z;
        }

        float centerX = (minX + maxX) * 0.5f;
        float centerY = (minY + maxY) * 0.5f;
        float centerZ = (minZ + maxZ) * 0.5f;

        printf("Model raw bounds: (%.2f,%.2f,%.2f) to (%.2f,%.2f,%.2f)\n",
               minX,
               minY,
               minZ,
               maxX,
               maxY,
               maxZ);
        printf("Model center: (%.2f, %.2f, %.2f)\n", centerX, centerY, centerZ);

        // Auto-scale if not set via CLI
        float sizeX = maxX - minX;
        float sizeY = maxY - minY;
        float sizeZ = maxZ - minZ;
        float maxDim = fmaxf(sizeX, fmaxf(sizeY, sizeZ));

        if (!scaleFromCLI) {
            // Scale so largest dimension fits in ~2 world units. On a
            // 256x128x128 grid this gives ~24 cells across the body
            // height with ~3% blockage.
            g_modelScale = 2.4f / maxDim;
        }
        printf("Auto scale: %.6f (max dim: %.2f)\n", g_modelScale, maxDim);

        // Center model at origin first; the upstream shift is
        // applied after auto-rotation so it lands on the correct axis.
        g_offsetX = -centerX * g_modelScale;
        g_offsetY = -centerY * g_modelScale;
        g_offsetZ = -centerZ * g_modelScale;

        printf("Auto offset: (%.4f, %.4f, %.4f)\n",
               g_offsetX,
               g_offsetY,
               g_offsetZ);
    }

    // Auto-orient: rotate so the model's longest axis is
    // streamwise (x). If it's already in x, no rotation needed.
    // If the longest axis is z, rotate 90 to swap z->x.
    {
        float sizeX = 0, sizeZ = 0;
        if (carModel.vertexCount > 0) {
            float mnX = FLT_MAX, mxX = -FLT_MAX;
            float mnZ = FLT_MAX, mxZ = -FLT_MAX;
            for (int i = 0; i < carModel.vertexCount; i++) {
                float x = carModel.vertices[i].x * g_modelScale + g_offsetX;
                float z = carModel.vertices[i].z * g_modelScale + g_offsetZ;
                if (x < mnX)
                    mnX = x;
                if (x > mxX)
                    mxX = x;
                if (z < mnZ)
                    mnZ = z;
                if (z > mxZ)
                    mxZ = z;
            }
            sizeX = mxX - mnX;
            sizeZ = mxZ - mnZ;
        }
        if (sizeZ > sizeX) {
            g_carRotationY = 90.0f;
            printf("Auto-rotation: 90 deg (longest axis was z)\n");
        } else {
            g_carRotationY = 0.0f;
            printf("Auto-rotation: 0 deg (longest axis already x)\n");
        }
    }

    // Shift model upstream: place center at x=-2 in post-rotation
    // space.  The transform is rotate(scale*v + offset), so we need
    // the pre-rotation shift (dx, dz) whose image under the rotation
    // is (-2, 0).
    {
        float radY = g_carRotationY * (float)M_PI / 180.0f;
        g_offsetX += -2.0f * cosf(radY);
        g_offsetZ += 2.0f * sinf(radY);
    }

    CarBounds carBounds = computeModelBounds(&carModel,
                                             g_modelScale,
                                             g_offsetX,
                                             g_offsetY,
                                             g_offsetZ,
                                             g_carRotationY);

    printf("Creating triangle buffer...\n");
    int numTriangles = 0;
    GPUTriangle *triangleData = createTriangleBuffer(&carModel,
                                                     g_modelScale,
                                                     g_offsetX,
                                                     g_offsetY,
                                                     g_offsetZ,
                                                     g_carRotationY,
                                                     &numTriangles);

    GLuint triangleBuffer = 0;
    if (triangleData && numTriangles > 0) {
        glGenBuffers(1, &triangleBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, triangleBuffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     numTriangles * sizeof(GPUTriangle),
                     triangleData,
                     GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, triangleBuffer);
        printf("Uploaded %d triangles to GPU\n", numTriangles);
    }

    // Build spatial acceleration grid for per-triangle collision
    GLuint gridCellStartBuf = 0, gridCellCountBuf = 0, gridTriIdxBuf = 0;
    CollisionGrid collGrid = {0};

    if (triangleData && numTriangles > 0) {
        collGrid = buildCollisionGrid(triangleData,
                                      numTriangles,
                                      carBounds.minX,
                                      carBounds.minY,
                                      carBounds.minZ,
                                      carBounds.maxX,
                                      carBounds.maxY,
                                      carBounds.maxZ);

        glGenBuffers(1, &gridCellStartBuf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gridCellStartBuf);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     collGrid.totalCells * sizeof(int),
                     collGrid.cellStart,
                     GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, gridCellStartBuf);

        glGenBuffers(1, &gridCellCountBuf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gridCellCountBuf);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     collGrid.totalCells * sizeof(int),
                     collGrid.cellCount,
                     GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, gridCellCountBuf);

        glGenBuffers(1, &gridTriIdxBuf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gridTriIdxBuf);
        glBufferData(GL_SHADER_STORAGE_BUFFER,
                     collGrid.totalIndices * sizeof(int),
                     collGrid.triIndices,
                     GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, gridTriIdxBuf);

        printf("Collision grid: %dx%dx%d, %d index entries (%.1f KB)\n",
               COLL_GRID_RES,
               COLL_GRID_RES,
               COLL_GRID_RES,
               collGrid.totalIndices,
               collGrid.totalIndices * sizeof(int) / 1024.0f);
    }

    // Initialize LBM grid
    int lbmSizeX = gridX;
    int lbmSizeY = gridY;
    int lbmSizeZ = gridZ;

    // Lattice velocity fixed at Ma ~0.087 for stability.
    // (cs = 1/sqrt(3) ~ 0.577, so Ma = 0.05/0.577 = 0.087)
    float latticeVelocity = 0.05f;

    // Derive Reynolds number from wind speed when --reynolds is
    // not given. Scale: 200 * windSpeed, so wind=1 -> Re=200.
    // The tau clamp caps the effective Re on coarse grids.
    float scaleX = lbmSizeX / 8.0f;
    float charLength = (carBounds.maxX - carBounds.minX) * scaleX;

    if (reynoldsNumber <= 0) {
        reynoldsNumber = 200.0f * windSpeed;
        if (reynoldsNumber < 50.0f)
            reynoldsNumber = 50.0f;
    }

    float requestedRe = reynoldsNumber;
    float lbmViscosity = (latticeVelocity * charLength) / reynoldsNumber;
    float tau = 3.0f * lbmViscosity + 0.5f;
    // tau below the floor (0.52 unless --tau-floor) caps Re per grid
    float tauFloor = opts.tauFloor;
    if (tau < tauFloor) {
        lbmViscosity = (tauFloor - 0.5f) / 3.0f;
        tau = tauFloor;
        float actualRe = (latticeVelocity * charLength) / lbmViscosity;
        fprintf(stderr,
                "WARNING: requested Re %.0f needs tau %.4f < %.4f on this "
                "grid, running at Re %.0f instead\n",
                requestedRe,
                3.0f * latticeVelocity * charLength / requestedRe + 0.5f,
                tauFloor,
                actualRe);
        printf("WARNING: Re capped at %.0f (requested %.0f)\n",
               actualRe,
               requestedRe);
        if (opts.strictReynolds) {
            fprintf(stderr,
                    "ERROR: --strict-reynolds set, refusing to run at a "
                    "lower Re\n");
            GLContext_Destroy(glCtx);
            return 2;
        }
        reynoldsNumber = actualRe;
    }
    printf("Reynolds number: %.0f\n", reynoldsNumber);
    printf("  Char length: %.1f lattice units\n", charLength);
    printf("  Viscosity: %.6f\n", lbmViscosity);
    printf("  tau: %.4f\n", tau);
    printf("  CFL: %.4f\n", latticeVelocity);

    float refArea = 0.0f, bboxArea = 0.0f;
    float epsilon = 0.0f, blockageFactor = 1.0f;

    printf("Initializing LBM grid...\n");
    lbmGrid = LBM_Create(lbmSizeX, lbmSizeY, lbmSizeZ, lbmViscosity);
    // LBM_Create clamps to 0.52, --tau-floor may allow less
    if (lbmGrid && tau < lbmGrid->tau)
        lbmGrid->tau = tau;

    if (lbmGrid) {
        if (triangleData && numTriangles > 0) {
            // Use actual mesh for LBM solid
            LBM_SetSolidMesh(lbmGrid,
                             (float *)triangleData,
                             numTriangles,
                             carBounds.minX,
                             carBounds.minY,
                             carBounds.minZ,
                             carBounds.maxX,
                             carBounds.maxY,
                             carBounds.maxZ);
        } else {
            // Fallback to AABB
            LBM_SetSolidAABB(lbmGrid,
                             carBounds.minX,
                             carBounds.minY,
                             carBounds.minZ,
                             carBounds.maxX,
                             carBounds.maxY,
                             carBounds.maxZ);
        }

        // Ground plane is available via LBM_AddGroundPlane() but
        // disabled by default: it conflicts with periodic z-BC and
        // needs sufficient domain height (> 3x body height) plus
        // ground clearance to avoid dominating the drag signal.

        // Periodic lateral boundaries -- correct for external aero
        // when blockage ratio < 5%.
        lbmGrid->periodicYZ = 1;

        // Enable Smagorinsky SGS turbulence model by default.
        // Adds local eddy viscosity so we can simulate at
        // effectively higher Re on coarse grids.
        lbmGrid->useSmagorinsky = 1;
        lbmGrid->smagorinskyCs = smagorinskyCs;
        printf("Smagorinsky SGS enabled (Cs=%.2f), periodic YZ\n",
               lbmGrid->smagorinskyCs);

        // MRT by default, it is more stable than BGK at low tau
        lbmGrid->useRegularized = collisionOperator == CLI_OP_REGULARIZED;
        lbmGrid->useMRT = collisionOperator == CLI_OP_MRT;
        lbmGrid->useEntropic = collisionOperator == CLI_OP_ENTROPIC;
        lbmGrid->useRecursive = collisionOperator == CLI_OP_RECURSIVE;
        // Entropic supplies its own dissipation
        if (lbmGrid->useEntropic)
            lbmGrid->useSmagorinsky = 0;
        printf("Collision operator: %s%s\n",
               cli_operator_name(collisionOperator),
               lbmGrid->useSmagorinsky ? " + Smagorinsky" : "");

        if (turbulenceIntensity > 0.0f) {
            lbmGrid->turbulenceIntensity = turbulenceIntensity;
            printf("Inlet turbulence injection: TI=%.1f%%\n",
                   turbulenceIntensity * 100.0f);
        }

        // Average the boundary force over every LBM step between Cd
        // samples instead of taking instantaneous snapshots. On
        // coarse grids the snapshot noise dominates the drag signal
        // (observed ~60-70% relStd at 64-128 grids in the #155
        // convergence study).
        LBM_SetForceAveraging(lbmGrid, 1);
        printf("Force averaging enabled (Cd sampled as window mean)\n");

        // Outlet sponge: without it the Zou-He inlet and the
        // fixed-density outlet form a streamwise acoustic resonator
        // whose standing wave dominates Cd on coarse grids (#155
        // spectral analysis: Cd oscillates at exactly cs/2Lx).
        lbmGrid->spongeCells = (spongeCells < 0) ? gridX / 8 : spongeCells;
        if (lbmGrid->spongeCells > 0)
            printf("Outlet sponge enabled: %d cells (tau ramps to %.1f)\n",
                   lbmGrid->spongeCells,
                   lbmGrid->spongeTauMax);

        // Start at rest to match the inlet ramp
        if (!LBM_InitializeFlow(lbmGrid, 0.0f, 0.0f, 0.0f)) {
            fprintf(stderr, "FATAL: LBM flow initialization failed\n");
            LBM_Free(lbmGrid);
            return 1;
        }

        // Print effective Reynolds number
        {
            float sX = lbmGrid->sizeX / 8.0f;
            float charL = (carBounds.maxX - carBounds.minX) * sX;
            float latU = latticeVelocity;
            float nu = (lbmGrid->tau - 0.5f) / 3.0f;
            float re = (nu > 1e-10f) ? latU * charL / nu : 0;
            printf("Effective Re = %.0f "
                   "(U=%.3f, L=%.1f, nu=%.4f)\n",
                   re,
                   latU,
                   charL,
                   nu);
            man.reynoldsEffective = re;
        }
        printf("  Sample interval: %d lattice steps\n", lbmSubsteps);

        // Compute reference area and blockage BEFORE the main loop
        // (glFinish in the readback disrupts force computation if
        // called mid-loop).
        {
            float sY = lbmGrid->sizeY / 4.0f;
            float sZ = lbmGrid->sizeZ / 4.0f;
            bboxArea = (carBounds.maxY - carBounds.minY) * sY *
                       (carBounds.maxZ - carBounds.minZ) * sZ;
            // Mesh frontal area, the voxel staircase overestimates it
            float voxelArea = LBM_ComputeProjectedArea(lbmGrid, 0);
            refArea = (triangleData && numTriangles > 0)
                          ? LBM_MeshFrontalArea(
                                lbmGrid, (float *)triangleData, numTriangles)
                          : voxelArea;
            if (refArea < 1.0f)
                refArea = bboxArea;
            printf("Reference area: %.1f cells^2 (voxel %.1f)\n",
                   refArea,
                   voxelArea);
            epsilon = refArea / ((float)lbmGrid->sizeY * lbmGrid->sizeZ);
            blockageFactor = (1.0f - epsilon) * (1.0f - epsilon);
        }
        if (wantManifest)
            man.solidCells = countSolidCells(lbmGrid);

        printf("LBM initialized successfully\n");
    } else {
        printf("Warning: LBM initialization failed, using simple wind\n");
        useLBM = 0;
    }

    // Load ML surrogate model for instant Cd prediction.
    // Fails gracefully if weight files are missing.
    MLPredictor *mlModel = ML_Load("model.bin", "model_norm.bin");
    if (!mlModel)
        mlModel = ML_Load("ml/model.bin", "ml/model_norm.bin");
    if (!mlModel)
        mlModel = ML_Load("../ml/model.bin", "../ml/model_norm.bin");
    if (mlModel) {
        // Map model path to model_id (0=car, 1=ahmed25, 2=ahmed35)
        float modelId = 0.0f;
        if (strstr(modelPath, "ahmed_25") || strstr(modelPath, "ahmed25"))
            modelId = 1.0f;
        else if (strstr(modelPath, "ahmed_35") || strstr(modelPath, "ahmed35"))
            modelId = 2.0f;

        float mlCd, mlCl;
        ML_Predict(mlModel, windSpeed, reynoldsNumber, modelId, &mlCd, &mlCl);
        printf("ML estimate: Cd=%.3f Cl=%.3f (instant)\n", mlCd, mlCl);
    } else {
        printf("ML model not loaded (no weight files), "
               "skipping instant prediction\n");
    }

    // Super-resolution upscaler (optional)
    SuperResUpscaler *srUpscaler = NULL;
    if (useSuperRes) {
        srUpscaler =
            SR_Create(lbmSizeX, lbmSizeY, lbmSizeZ, srWeightsPath, srNormPath);
        if (srUpscaler) {
            int fineX, fineY, fineZ;
            SR_GetFineSize(srUpscaler, &fineX, &fineY, &fineZ);
            printf("Super-resolution: %dx%dx%d -> %dx%dx%d\n",
                   lbmSizeX,
                   lbmSizeY,
                   lbmSizeZ,
                   fineX,
                   fineY,
                   fineZ);
        } else {
            printf("Super-resolution: failed to initialize, "
                   "falling back to native resolution\n");
            useSuperRes = 0;
        }
    }

    // Get compute shader uniform locations
    glUseProgram(computeShaderProgram);
    GLint dtLoc = glGetUniformLocation(computeShaderProgram, "dt");
    GLint windLoc = glGetUniformLocation(computeShaderProgram, "wind");
    GLint carMinLoc = glGetUniformLocation(computeShaderProgram, "carMin");
    GLint carMaxLoc = glGetUniformLocation(computeShaderProgram, "carMax");
    GLint carCenterLoc =
        glGetUniformLocation(computeShaderProgram, "carCenter");
    GLint collisionModeLoc =
        glGetUniformLocation(computeShaderProgram, "collisionMode");
    GLint numTrianglesLoc =
        glGetUniformLocation(computeShaderProgram, "numTriangles");
    GLint useLBMLoc = glGetUniformLocation(computeShaderProgram, "useLBM");
    GLint lbmGridSizeLoc =
        glGetUniformLocation(computeShaderProgram, "lbmGridSize");
    GLint solidGridSizeLoc =
        glGetUniformLocation(computeShaderProgram, "solidGridSize");
    GLint timeLoc = glGetUniformLocation(computeShaderProgram, "time");
    GLint gridMinLoc = glGetUniformLocation(computeShaderProgram, "gridMin");
    GLint gridCellSizeLoc =
        glGetUniformLocation(computeShaderProgram, "gridCellSize");
    GLint gridResLoc = glGetUniformLocation(computeShaderProgram, "gridRes");
    GLint computeVizModeLoc =
        glGetUniformLocation(computeShaderProgram, "vizMode");

    printf("Compute shader uniform locations:\n");
    printf("  dt=%d, wind=%d, carMin=%d, carMax=%d, carCenter=%d\n",
           dtLoc,
           windLoc,
           carMinLoc,
           carMaxLoc,
           carCenterLoc);
    printf("  collisionMode=%d, numTriangles=%d, useLBM=%d, lbmGridSize=%d\n",
           collisionModeLoc,
           numTrianglesLoc,
           useLBMLoc,
           lbmGridSizeLoc);

    printf("Allocating %d particles on heap...\n", GPU_PARTICLES);
    Particle *particles = (Particle *)malloc(GPU_PARTICLES * sizeof(Particle));
    if (!particles) {
        printf("Failed to allocate particle memory!\n");
        freeModel(&carModel);
        glDeleteProgram(particleShaderProgram);
        glDeleteProgram(computeShaderProgram);
        GLContext_Destroy(glCtx);
        return 1;
    }

    seedParticles(particles, GPU_PARTICLES);

    printf("Creating particle buffer...\n");
    GLuint particleBuffer;
    glGenBuffers(1, &particleBuffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, particleBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
                 GPU_PARTICLES * sizeof(Particle),
                 particles,
                 GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, particleBuffer);
    checkGLError("After creating particle buffer");

    GLuint particleVAO;
    glGenVertexArrays(1, &particleVAO);
    glBindVertexArray(particleVAO);

    glBindBuffer(GL_ARRAY_BUFFER, particleBuffer);

    // Attr 0: position (vec3 at offset 0)
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE, sizeof(Particle), (void *)0);

    // Attr 1: flowSpeed (float at offset 12 -- stored in padding1)
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1,
                          1,
                          GL_FLOAT,
                          GL_FALSE,
                          sizeof(Particle),
                          (void *)(3 * sizeof(float)));

    // Attr 2: velocity (vec3 at offset 16)
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2,
                          3,
                          GL_FLOAT,
                          GL_FALSE,
                          sizeof(Particle),
                          (void *)(4 * sizeof(float)));

    // Attr 3: life (float at offset 28)
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3,
                          1,
                          GL_FLOAT,
                          GL_FALSE,
                          sizeof(Particle),
                          (void *)(7 * sizeof(float)));

    glBindVertexArray(0);
    checkGLError("After creating VAO");

// Streamline trail buffer and rendering setup
#define TRAIL_LEN 32
    GLuint trailBuffer;
    {
        size_t trailSize = GPU_PARTICLES * TRAIL_LEN * 4 * sizeof(float);
        void *trailZeros = calloc(1, trailSize);
        glGenBuffers(1, &trailBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, trailBuffer);
        glBufferData(
            GL_SHADER_STORAGE_BUFFER, trailSize, trailZeros, GL_DYNAMIC_COPY);
        free(trailZeros);
        printf("Trail buffer: %.1f MB (%d particles x %d points)\n",
               trailSize / (1024.0 * 1024.0),
               GPU_PARTICLES,
               TRAIL_LEN);
    }

    // Trail VAO (reads vec4 from trailBuffer)
    GLuint trailVAO;
    glGenVertexArrays(1, &trailVAO);
    glBindVertexArray(trailVAO);
    glBindBuffer(GL_ARRAY_BUFFER, trailBuffer);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
    glBindVertexArray(0);

    // Trail index buffer with primitive restart
    GLuint trailEBO;
    {
        int idxCount = GPU_PARTICLES * (TRAIL_LEN + 1);
        GLuint *indices = (GLuint *)malloc(idxCount * sizeof(GLuint));
        if (!indices) {
            printf("Failed to allocate index buffer\n");
            return 1;
        }
        int k = 0;
        for (int i = 0; i < GPU_PARTICLES; i++) {
            for (int j = 0; j < TRAIL_LEN; j++)
                indices[k++] = i * TRAIL_LEN + j;
            indices[k++] = 0xFFFFFFFF; // restart
        }
        glGenBuffers(1, &trailEBO);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, trailEBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                     k * sizeof(GLuint),
                     indices,
                     GL_STATIC_DRAW);
        free(indices);
    }

    // Trail shaders
    GLuint trailUpdateShader = createComputeShader("shaders/trail_update.comp");
    GLuint trailRenderProgram =
        createShaderProgram("shaders/trail.vert", "shaders/trail.frag");

    checkGLError("After trail setup");

    // RK4 streamline buffer and rendering setup
#define STREAMLINE_SEEDS 256
#define STREAMLINE_LEN   64
    GLuint streamlineBuffer;
    {
        size_t slSize = STREAMLINE_SEEDS * STREAMLINE_LEN * 4 * sizeof(float);
        void *slZeros = calloc(1, slSize);
        glGenBuffers(1, &streamlineBuffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, streamlineBuffer);
        glBufferData(
            GL_SHADER_STORAGE_BUFFER, slSize, slZeros, GL_DYNAMIC_COPY);
        free(slZeros);
    }

    // Streamline VAO (same layout as trail: vec4 per vertex)
    GLuint streamlineVAO;
    glGenVertexArrays(1, &streamlineVAO);
    glBindVertexArray(streamlineVAO);
    glBindBuffer(GL_ARRAY_BUFFER, streamlineBuffer);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
    glBindVertexArray(0);

    // Streamline EBO with primitive restart
    GLuint streamlineEBO;
    {
        int idxCount = STREAMLINE_SEEDS * (STREAMLINE_LEN + 1);
        GLuint *indices = (GLuint *)malloc(idxCount * sizeof(GLuint));
        if (!indices) {
            printf("Failed to allocate index buffer\n");
            return 1;
        }
        int k = 0;
        for (int i = 0; i < STREAMLINE_SEEDS; i++) {
            for (int j = 0; j < STREAMLINE_LEN; j++)
                indices[k++] = i * STREAMLINE_LEN + j;
            indices[k++] = 0xFFFFFFFF;
        }
        glGenBuffers(1, &streamlineEBO);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, streamlineEBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                     k * sizeof(GLuint),
                     indices,
                     GL_STATIC_DRAW);
        free(indices);
    }

    GLuint streamlineTraceShader =
        createComputeShader("shaders/streamline_trace.comp");

    checkGLError("After streamline setup");

    // Print GPU memory estimate
    {
        size_t lbmBytes = 0;
        if (lbmGrid) {
            size_t cells =
                (size_t)lbmGrid->sizeX * lbmGrid->sizeY * lbmGrid->sizeZ;
            lbmBytes += cells * 19 * sizeof(float) * 2; // f + fNew
            lbmBytes += cells * 4 * sizeof(float);      // velocity
            lbmBytes += cells * sizeof(int);            // solid
            lbmBytes += 4 * sizeof(int);                // force
        }
        size_t triBytes = numTriangles * sizeof(GPUTriangle);
        size_t particleBytes = GPU_PARTICLES * sizeof(Particle);
        size_t totalBytes = lbmBytes + triBytes + particleBytes;

        printf("\nGPU memory estimate:\n");
        if (lbmGrid) {
            printf("  LBM buffers:      %.1f MB (%dx%dx%d grid)\n",
                   lbmBytes / (1024.0 * 1024.0),
                   lbmGrid->sizeX,
                   lbmGrid->sizeY,
                   lbmGrid->sizeZ);
        }
        printf("  Triangle mesh:    %.1f MB (%d triangles)\n",
               triBytes / (1024.0 * 1024.0),
               numTriangles);
        printf("  Particle system:  %.1f MB (%d particles)\n",
               particleBytes / (1024.0 * 1024.0),
               GPU_PARTICLES);
        printf("  Total:            %.1f MB\n", totalBytes / (1024.0 * 1024.0));
    }

    printf("\n========================================\n");
    printf("Initialization complete. Starting main loop...\n");
    printf("========================================\n\n");
    printf("CONTROLS\n");
    printf("----------------------------------------\n");
    printf("Mouse drag:     Rotate camera\n");
    printf("Shift+drag:     Pan camera\n");
    printf("Middle drag:    Pan camera\n");
    printf("Scroll wheel:   Zoom in/out\n");
    printf("A/D:            Rotate left/right\n");
    printf("W/S:            Rotate up/down\n");
    printf("Q/E:            Zoom in/out (step)\n");
    printf("R:              Reset camera\n");
    printf("F1:             Front view\n");
    printf("F2:             Side view\n");
    printf("F3:             Top view\n");
    printf("F4:             Isometric view\n");
    printf("UP/DOWN:        Adjust wind speed\n");
    printf("LEFT/RIGHT:     Adjust max speed scale\n");
    printf("\nCOLLISION MODES:\n");
    printf("0:              Collision OFF\n");
    printf("1:              AABB collision (fast)\n");
    printf("2:              Per-triangle collision (accurate)\n");
    printf("\nVISUALIZATION MODES:\n");
    printf("V:              Cycle visualization mode\n");
    printf("3-9:            Select specific mode\n");
    printf("\nL:              Toggle LBM flow field\n");
    printf("SPACE:          Pause / resume simulation\n");
    printf("PERIOD:         Step one frame (while paused)\n");
    printf("ESC:            Quit\n");
    printf("----------------------------------------\n\n");

    int running = 1;
    Uint32 lastTime = SDL_GetTicks();
    int frameCount = 0;
    int outputFrameCount = 0;
    int maxFrames = (renderDuration > 0) ? renderDuration * 60 : 0;

    // Cd statistics for every run, --converge also stops on them
    int convergeOn = opts.convergeTol > 0.0f;
    const float cdEmaAlpha = 0.1f;
    int cdSamples = 0;
    double cdSum = 0.0, cdCorrSum = 0.0, clSum = 0.0;
    ConvergenceDetector conv = {0};
    if (conv_init(&conv, opts.convergeTol, opts.convergeWindow) != 0) {
        fprintf(stderr, "Failed to set up the Cd statistics\n");
        return 1;
    }
    if (convergeOn)
        printf("Convergence stopping: 95%% CI half-width under %g of the "
               "mean, checked every %d samples, cap=%d output frames\n",
               opts.convergeTol,
               opts.convergeWindow,
               maxFrames);

    // Convergence detection for auto-stop. CD_HISTORY_SIZE and
    // CD_SAMPLE_INTERVAL live in drag_metrics.h.
    float cdHistory[CD_HISTORY_SIZE] = {0};
    int cdHistoryCount = 0;
    int converged = 0;
    float cdEma = 0.0f;
    int unstableSamples = 0;

    // Lift along the shorter cross axis, z for Ahmed and y for the car
    int liftAxis =
        (carBounds.maxZ - carBounds.minZ < carBounds.maxY - carBounds.minY) ? 2
                                                                            : 1;

    // Cl time series for Strouhal extraction (dynamically grown)
    int clCapacity = 256;
    int clCount = 0;
    float *clSeries = (float *)malloc(clCapacity * sizeof(float));

    // Time-averaged turbulence statistics for VTK export (--vtk-stats).
    VTKStats *vtkStatsAcc = NULL;
    if (vtkStats && strlen(vtkOutputPath) > 0 && lbmGrid) {
        vtkStatsAcc = VTKStats_Create(lbmSizeX * lbmSizeY * lbmSizeZ);
        if (vtkStatsAcc)
            printf("VTK stats: time-averaging velocity for "
                   "mean/RMS/TKE export\n");
    }

    Surface surf;
    int surfOn = 0;
    float *surfBuf = NULL;
    if (opts.surfacePath[0] && lbmGrid && useLBM) {
        if (LBM_SurfaceCells(lbmGrid, 1, &surf) != 0 ||
            (triangleData && numTriangles > 0 &&
             surface_map_mesh(&surf, (float *)triangleData, numTriangles)) ||
            !(surfBuf = (float *)malloc((size_t)(surf.n > 0 ? surf.n : 1) * 4 *
                                        sizeof(float)))) {
            fprintf(stderr, "ERROR: --surface-output: setup failed\n");
            return 1;
        }
        surfOn = 1;
        printf("Surface output: %d cells, %d triangles, %d out of reach\n",
               surf.n,
               surf.ntri,
               surf.unowned);
    }

    // Cd start frame of a restarted run that is already sampling
    int pinnedCdStart = -1;
    int lastCheckpointFrame = -1;
    if (opts.restartPath[0]) {
        char err[CKPT_ERR_LEN];
        CkptHeader have, want;
        if (!lbmGrid || !useLBM) {
            fprintf(stderr, "ERROR: --restart needs the LBM solver\n");
            return 2;
        }
        CkptReader *r = ckpt_open(opts.restartPath, &have, err, sizeof(err));
        if (!r) {
            fprintf(stderr, "ERROR: --restart: %s\n", err);
            return 2;
        }
        if (LBM_CheckpointHeader(lbmGrid, latticeVelocity, &want) != 0) {
            fprintf(stderr, "ERROR: --restart: cannot hash the geometry\n");
            return 2;
        }
        snprintf(want.model, sizeof(want.model), "%s", man.modelPath);
        if (ckpt_check(&have, &want, err, sizeof(err)) != 0 ||
            LBM_LoadState(lbmGrid, r, err, sizeof(err)) != 0) {
            fprintf(stderr, "ERROR: --restart: %s\n", err);
            return 2;
        }
        if (strcmp(have.model, want.model) != 0)
            printf("WARNING: checkpoint model path %s differs, geometry "
                   "matches\n",
                   have.model);

        TunnelState ts;
        uint64_t bytes = 0;
        if (ckpt_find(r, TAG_RUN, &bytes) || bytes != sizeof(ts) ||
            ckpt_read(r, &ts, sizeof(ts)) || ts.version != RUN_STATE_VERSION) {
            fprintf(stderr,
                    "ERROR: --restart: run state section has %llu bytes, "
                    "expected %zu version %d\n",
                    (unsigned long long)bytes,
                    sizeof(ts),
                    RUN_STATE_VERSION);
            return 2;
        }
        if (readSeries(
                r, TAG_CD, ts.convCount, &conv.samples, &conv.capacity) ||
            readSeries(r, TAG_CL, ts.clCount, &clSeries, &clCapacity)) {
            fprintf(stderr, "ERROR: --restart: Cd or Cl series unreadable\n");
            return 2;
        }
        ckpt_close(r);

        conv.count = ts.convCount;
        conv.rejected = ts.convRejected;
        conv.converged = ts.convConverged;
        clCount = ts.clCount;
        frameCount = ts.frameCount;
        outputFrameCount = ts.outputFrameCount;
        cdSamples = ts.cdSamples;
        cdSum = ts.cdSum;
        cdCorrSum = ts.cdCorrSum;
        clSum = ts.clSum;
        cdEma = ts.cdEma;
        memcpy(cdHistory, ts.cdHistory, sizeof(cdHistory));
        cdHistoryCount = ts.cdHistoryCount;
        converged = ts.converged;
        unstableSamples = ts.unstableSamples;
        man.cd = ts.last[0];
        man.cdCorr = ts.last[1];
        man.cdEma = ts.last[2];
        man.cl = ts.last[3];
        man.cdPressure = ts.last[4];
        man.cdFriction = ts.last[5];
        man.tStar = ts.last[6];
        man.flowThroughs = ts.last[7];
        man.converged = ts.manConverged;
        man.stopFrame = ts.manStopFrame;
        if (frameCount >= ts.cdStartFrame - CD_SAMPLE_INTERVAL)
            pinnedCdStart = ts.cdStartFrame;
        lastCheckpointFrame = frameCount;

        snprintf(
            man.restartCommit, sizeof(man.restartCommit), "%s", have.commit);
        man.restartDirty = have.dirty;
        man.restartStep = have.step;
        man.restartFrame = frameCount;
        printf("Restarted from %s: frame %d, step %ld, %d Cd samples\n",
               opts.restartPath,
               frameCount,
               (long)have.step,
               cdSamples);
        if (maxFrames > 0 && outputFrameCount >= maxFrames) {
            fprintf(stderr,
                    "ERROR: --duration=%d is already reached by the "
                    "checkpoint (%d output frames)\n",
                    renderDuration,
                    outputFrameCount);
            return 2;
        }
    }

    // Everything the loop carries from one frame to the next
#define TUNNEL_STATE(ts, cdStart)                                              \
    do {                                                                       \
        memset(&(ts), 0, sizeof(ts));                                          \
        (ts).version = RUN_STATE_VERSION;                                      \
        (ts).frameCount = frameCount;                                          \
        (ts).outputFrameCount = outputFrameCount;                              \
        (ts).cdStartFrame = (cdStart);                                         \
        (ts).cdSamples = cdSamples;                                            \
        (ts).cdSum = cdSum;                                                    \
        (ts).cdCorrSum = cdCorrSum;                                            \
        (ts).clSum = clSum;                                                    \
        (ts).cdEma = cdEma;                                                    \
        memcpy((ts).cdHistory, cdHistory, sizeof(cdHistory));                  \
        (ts).cdHistoryCount = cdHistoryCount;                                  \
        (ts).converged = converged;                                            \
        (ts).unstableSamples = unstableSamples;                                \
        (ts).clCount = clCount;                                                \
        (ts).convCount = conv.count;                                           \
        (ts).convRejected = conv.rejected;                                     \
        (ts).convConverged = conv.converged;                                   \
        (ts).manConverged = man.converged;                                     \
        (ts).manStopFrame = man.stopFrame;                                     \
        float last_[8] = {man.cd,                                              \
                          man.cdCorr,                                          \
                          man.cdEma,                                           \
                          man.cl,                                              \
                          man.cdPressure,                                      \
                          man.cdFriction,                                      \
                          man.tStar,                                           \
                          man.flowThroughs};                                   \
        memcpy((ts).last, last_, sizeof(last_));                               \
    } while (0)

    int cdStartFrame = 0;
    int checkpointFailed = 0;

    while (running) {
        if (!paused || stepOnce)
            frameCount++;

        glClearColor(0.05f, 0.05f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            handle_sdl_event(&event,
                             &running,
                             &collisionMode,
                             &visualizationMode,
                             &windSpeed,
                             numTriangles,
                             frameCount);
        }

        calculateViewMatrix(view,
                            cameraAngleY,
                            cameraAngleX,
                            cameraDistance,
                            cameraTargetX,
                            cameraTargetY,
                            cameraTargetZ);

        Uint32 currentTime = SDL_GetTicks();
        float deltaTime = (currentTime - lastTime) / 1000.0f;
        lastTime = currentTime;

        // Cap deltaTime so particles don't explode after the skip phase
        // or any long stall. 60fps = 16.7ms, allow up to ~2 frames.
        if (deltaTime > 0.05f)
            deltaTime = 0.016f;

        // Run LBM simulation FIRST (skip when paused unless single-stepping)
        if (lbmGrid && useLBM && (!paused || stepOnce)) {
            // Ramp inlet velocity over first 300 frames (~5s) to avoid
            // impulsive acoustic startup that destabilizes low-tau runs.
            int rampFrames = 300;
            float rampFactor = (frameCount < rampFrames)
                                   ? (float)frameCount / (float)rampFrames
                                   : 1.0f;
            float currentInletVel = latticeVelocity * rampFactor;

            for (int i = 0; i < lbmSubsteps; i++) {
                LBM_Step(lbmGrid, currentInletVel, 0.0f, 0.0f);
            }

            // Super-resolution upscale after LBM step
            if (srUpscaler) {
                SR_Upscale(srUpscaler, LBM_GetVelocityBuffer(lbmGrid));
            }

            // Accumulate turbulence statistics once the startup ramp is
            // over, so the time-averaged fields exclude the transient.
            if (vtkStatsAcc && frameCount >= rampFrames) {
                VTKStats_Accumulate(vtkStatsAcc, lbmGrid);
            }

            // VTK field dump at specified interval
            if (strlen(vtkOutputPath) > 0 && frameCount % vtkInterval == 0) {
                writeVTI(lbmGrid, vtkStatsAcc, vtkOutputPath, frameCount);
            }
        }

        // Fast LBM-only convergence: skip particles and rendering
        // until the flow is developed enough for Cd measurement.
        // This is ~5x faster than rendering every frame.
        int rampEnd = 300;
        int flowThroughFrames =
            lbmGrid
                ? (int)(lbmGrid->sizeX / (latticeVelocity * lbmSubsteps * 2))
                : 150;
        cdStartFrame = rampEnd + 3 * flowThroughFrames;

        // For short headless runs, cap the skip so we still produce
        // some frames and Cd output rather than exiting with nothing.
        if (maxFrames > 0 && cdStartFrame >= maxFrames) {
            cdStartFrame = maxFrames * 2 / 3;
            if (cdStartFrame < rampEnd && maxFrames > rampEnd)
                cdStartFrame = rampEnd;
        }
        if (pinnedCdStart >= 0)
            cdStartFrame = pinnedCdStart;
        int skipRendering = (renderDuration > 0 && frameCount < cdStartFrame);

        // When the skip phase ends, reinitialize particles at the
        // inlet so they fill the domain naturally as the video plays.
        // Without this, particles sit frozen during the skip and get
        // immediately swept out when rendering resumes.
        if (!skipRendering && frameCount == cdStartFrame &&
            renderDuration > 0) {
            Particle *fresh =
                (Particle *)malloc(GPU_PARTICLES * sizeof(Particle));
            if (fresh) {
                seedParticles(fresh, GPU_PARTICLES);
                glBindBuffer(GL_SHADER_STORAGE_BUFFER, particleBuffer);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER,
                                0,
                                GPU_PARTICLES * sizeof(Particle),
                                fresh);
                free(fresh);
            }
        }

        if (!skipRendering) {
            // Now set up particle compute shader
            glUseProgram(computeShaderProgram);

            // Bind buffers
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, particleBuffer);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, triangleBuffer);

            // Bind LBM velocity and solid buffers if using LBM.
            // When super-resolution is active, particles sample the
            // upscaled fine velocity buffer instead.
            if (lbmGrid && useLBM) {
                GLuint velBuf = srUpscaler
                                    ? SR_GetFineVelocityBuffer(srUpscaler)
                                    : LBM_GetVelocityBuffer(lbmGrid);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, velBuf);
                glBindBufferBase(
                    GL_SHADER_STORAGE_BUFFER, 5, lbmGrid->solidBuffer);
            }

            // Set uniforms
            if (dtLoc != -1)
                glUniform1f(dtLoc, deltaTime);
            if (windLoc != -1)
                glUniform3f(windLoc, windSpeed * 0.5f, 0.0f, 0.0f);
            if (carMinLoc != -1)
                glUniform3f(
                    carMinLoc, carBounds.minX, carBounds.minY, carBounds.minZ);
            if (carMaxLoc != -1)
                glUniform3f(
                    carMaxLoc, carBounds.maxX, carBounds.maxY, carBounds.maxZ);
            if (carCenterLoc != -1)
                glUniform3f(carCenterLoc,
                            carBounds.centerX,
                            carBounds.centerY,
                            carBounds.centerZ);
            if (collisionModeLoc != -1)
                glUniform1i(collisionModeLoc, collisionMode);
            if (numTrianglesLoc != -1)
                glUniform1i(numTrianglesLoc, numTriangles);

            // LBM uniforms
            if (useLBMLoc != -1)
                glUniform1i(useLBMLoc, (useLBM && lbmGrid) ? 1 : 0);
            if (lbmGridSizeLoc != -1 && lbmGrid) {
                if (srUpscaler) {
                    int fx, fy, fz;
                    SR_GetFineSize(srUpscaler, &fx, &fy, &fz);
                    glUniform3i(lbmGridSizeLoc, fx, fy, fz);
                } else {
                    glUniform3i(lbmGridSizeLoc,
                                lbmGrid->sizeX,
                                lbmGrid->sizeY,
                                lbmGrid->sizeZ);
                }
            }
            // The solid mask stays on the LBM grid under --superres
            if (solidGridSizeLoc != -1 && lbmGrid)
                glUniform3i(solidGridSizeLoc,
                            lbmGrid->sizeX,
                            lbmGrid->sizeY,
                            lbmGrid->sizeZ);

            // Collision grid uniforms
            if (gridMinLoc != -1)
                glUniform3f(
                    gridMinLoc, collGrid.minX, collGrid.minY, collGrid.minZ);
            if (gridCellSizeLoc != -1)
                glUniform3f(gridCellSizeLoc,
                            collGrid.cellSizeX,
                            collGrid.cellSizeY,
                            collGrid.cellSizeZ);
            if (gridResLoc != -1)
                glUniform3i(
                    gridResLoc, COLL_GRID_RES, COLL_GRID_RES, COLL_GRID_RES);

            // Bind grid SSBOs
            if (gridCellStartBuf)
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, gridCellStartBuf);
            if (gridCellCountBuf)
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, gridCellCountBuf);
            if (gridTriIdxBuf)
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, gridTriIdxBuf);

            // Visualization mode for pressure coloring in compute
            if (computeVizModeLoc != -1)
                glUniform1i(computeVizModeLoc, visualizationMode);

            // Time uniform for randomness
            if (timeLoc != -1)
                glUniform1f(timeLoc, (float)SDL_GetTicks() / 1000.0f);

            // Dispatch particle compute (skip when paused unless
            // single-stepping)
            if (!paused || stepOnce) {
                glDispatchCompute((GPU_PARTICLES + 255) / 256, 1, 1);
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                                GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);

                // Update pathline trails after particle positions are written
                if (trailUpdateShader && visualizationMode == 7) {
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, trailBuffer);
                    glUseProgram(trailUpdateShader);
                    glUniform1i(
                        glGetUniformLocation(trailUpdateShader, "trailLen"),
                        TRAIL_LEN);
                    glUniform1i(
                        glGetUniformLocation(trailUpdateShader, "numParticles"),
                        GPU_PARTICLES);
                    glDispatchCompute((GPU_PARTICLES + 255) / 256, 1, 1);
                    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
                }

                // RK4 streamline trace (recompute every frame)
                if (streamlineTraceShader && visualizationMode == 9 &&
                    lbmGrid && useLBM) {
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,
                                     4,
                                     LBM_GetVelocityBuffer(lbmGrid));
                    glBindBufferBase(
                        GL_SHADER_STORAGE_BUFFER, 11, streamlineBuffer);
                    glUseProgram(streamlineTraceShader);
                    glUniform3i(glGetUniformLocation(streamlineTraceShader,
                                                     "lbmGridSize"),
                                lbmGrid->sizeX,
                                lbmGrid->sizeY,
                                lbmGrid->sizeZ);
                    glUniform1i(
                        glGetUniformLocation(streamlineTraceShader, "numSeeds"),
                        STREAMLINE_SEEDS);
                    glUniform1i(
                        glGetUniformLocation(streamlineTraceShader, "traceLen"),
                        STREAMLINE_LEN);
                    glDispatchCompute((STREAMLINE_SEEDS + 255) / 256, 1, 1);
                    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
                }
            }

            if (visualizationMode == 7 && trailRenderProgram) {
                // Pathline mode: render trails as line strips
                glUseProgram(trailRenderProgram);
                glUniformMatrix4fv(
                    glGetUniformLocation(trailRenderProgram, "projection"),
                    1,
                    GL_FALSE,
                    projection);
                glUniformMatrix4fv(
                    glGetUniformLocation(trailRenderProgram, "view"),
                    1,
                    GL_FALSE,
                    view);
                glUniform1i(
                    glGetUniformLocation(trailRenderProgram, "trailLen"),
                    TRAIL_LEN);
                glUniform1f(
                    glGetUniformLocation(trailRenderProgram, "maxSpeed"),
                    maxSpeed);

                glEnable(GL_PRIMITIVE_RESTART);
                glPrimitiveRestartIndex(0xFFFFFFFF);

                glBindVertexArray(trailVAO);
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, trailEBO);
                glDrawElements(GL_LINE_STRIP,
                               GPU_PARTICLES * (TRAIL_LEN + 1),
                               GL_UNSIGNED_INT,
                               0);

                glDisable(GL_PRIMITIVE_RESTART);
                checkGLError("After rendering pathlines");
            } else if (visualizationMode == 9 && trailRenderProgram) {
                // Streamline mode: render RK4 traces as line strips
                glUseProgram(trailRenderProgram);
                glUniformMatrix4fv(
                    glGetUniformLocation(trailRenderProgram, "projection"),
                    1,
                    GL_FALSE,
                    projection);
                glUniformMatrix4fv(
                    glGetUniformLocation(trailRenderProgram, "view"),
                    1,
                    GL_FALSE,
                    view);
                glUniform1i(
                    glGetUniformLocation(trailRenderProgram, "trailLen"),
                    STREAMLINE_LEN);
                glUniform1f(
                    glGetUniformLocation(trailRenderProgram, "maxSpeed"),
                    maxSpeed);

                glEnable(GL_PRIMITIVE_RESTART);
                glPrimitiveRestartIndex(0xFFFFFFFF);

                glBindVertexArray(streamlineVAO);
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, streamlineEBO);
                glDrawElements(GL_LINE_STRIP,
                               STREAMLINE_SEEDS * (STREAMLINE_LEN + 1),
                               GL_UNSIGNED_INT,
                               0);

                glDisable(GL_PRIMITIVE_RESTART);
                checkGLError("After rendering streamlines");
            } else {
                // Normal particle rendering (modes 0-6)
                glUseProgram(particleShaderProgram);
                if (viewLoc != -1)
                    glUniformMatrix4fv(viewLoc, 1, GL_FALSE, view);
                if (vizModeLoc != -1)
                    glUniform1i(vizModeLoc, visualizationMode);
                if (maxSpeedLoc != -1)
                    glUniform1f(maxSpeedLoc, maxSpeed);

                glBindVertexArray(particleVAO);
                glDrawArrays(GL_POINTS, 0, GPU_PARTICLES);
                checkGLError("After rendering particles");
            }

            // Render car model
            if (carModel.faceCount > 0) {
                glUseProgram(0);

                glMatrixMode(GL_PROJECTION);
                glPushMatrix();
                glLoadMatrixf(projection);

                glMatrixMode(GL_MODELVIEW);
                glPushMatrix();
                glLoadMatrixf(view);

                renderModel(&carModel);

                glPopMatrix();
                glMatrixMode(GL_PROJECTION);
                glPopMatrix();
                glMatrixMode(GL_MODELVIEW);

                checkGLError("After rendering model");
            }
        } // end skipRendering

        // The force accumulator has been integrating since step 0, so
        // flush it one sampling interval before Cd sampling begins.
        // Otherwise the first sample is a mean over the whole startup
        // transient instead of its own window.
        if (frameCount == cdStartFrame - CD_SAMPLE_INTERVAL &&
            frameCount >= 0 && lbmGrid && useLBM) {
            float dx, dy, dz;
            LBM_ComputeDragForce(lbmGrid, &dx, &dy, &dz);
            if (surfOn && LBM_SurfaceStart(lbmGrid, &surf) != 0) {
                fprintf(stderr, "Error: surface shader not loaded\n");
                surfOn = 0;
            }
        }

        // Compute and display drag coefficient every 20 frames
        // once the flow has developed (cdStartFrame computed above).
        if (frameCount >= cdStartFrame &&
            frameCount % CD_SAMPLE_INTERVAL == 0 && lbmGrid && useLBM) {
            // Compute force with pressure/friction decomposition
            float fx, fy, fz, px, py, pz;
            int forceSteps = lbmGrid->forceAccumCount;
            LBM_ComputeDragForceDecomposed(
                lbmGrid, &fx, &fy, &fz, &px, &py, &pz);
            // Same window as the drag, a restarted run starts here
            if (surfOn && lbmGrid->surfaceAccumulate) {
                int steps = LBM_SurfaceReadWindow(lbmGrid, surfBuf);
                float drag[3] = {fx, fy, fz};
                if (steps == forceSteps)
                    surface_add_window(&surf, surfBuf, steps, drag);
            } else if (surfOn && LBM_SurfaceStart(lbmGrid, &surf) != 0) {
                fprintf(stderr, "Error: surface shader not loaded\n");
                surfOn = 0;
            }

            // refArea, bboxArea, epsilon, blockageFactor computed at
            // init (see LBM initialization block above)

            float rho_0 = 1.0f;
            float dynP = 0.5f * rho_0 * latticeVelocity * latticeVelocity;
            float denom = dynP * refArea;
            // Signed so a reversed mean force stays visible
            float Cd = (denom > 1e-10f) ? fx / denom : 0.0f;
            float fLift = (liftAxis == 2) ? fz : fy;
            float fSide = (liftAxis == 2) ? fy : fz;
            float Cl = (denom > 1e-10f) ? fLift / denom : 0.0f;
            float Cside = (denom > 1e-10f) ? fSide / denom : 0.0f;

            int resetCells = 0, nanCells = 0;
            LBM_ReadDiagnostics(lbmGrid, &resetCells, &nanCells);
            if (resetCells > 0) {
                unstableSamples++;
                printf("  WARNING: %d cells reset by the stability guard "
                       "(%d NaN) in this window\n",
                       resetCells,
                       nanCells);
            }
            if (nanCells > 0 || !isfinite(fx)) {
                fprintf(stderr,
                        "ERROR: simulation diverged (NaN), Cd is invalid\n");
                printf("ERROR: simulation diverged (NaN), Cd is invalid\n");
                exit(3);
            }
            float CdPressure = (denom > 1e-10f) ? px / denom : 0.0f;
            float CdFriction = Cd - CdPressure;
            if (CdFriction < 0.0f)
                CdFriction = 0.0f;

            // Blockage correction (Pope & Harper 1966)
            float CdCorr = Cd * blockageFactor;

            // One-time diagnostic
            static int cdDiagPrinted = 0;
            if (!cdDiagPrinted) {
                float scaleY = lbmGrid->sizeY / 4.0f;
                float scaleZ = lbmGrid->sizeZ / 4.0f;
                float bodyLatY = (carBounds.maxY - carBounds.minY) * scaleY;
                float bodyLatZ = (carBounds.maxZ - carBounds.minZ) * scaleZ;
                printf("  Cd calculation breakdown:\n");
                printf("    Re = %.0f, U_lattice = %.4f, rho_0 = %.1f\n",
                       reynoldsNumber,
                       latticeVelocity,
                       rho_0);
                printf("    Body (lattice): %.1f x %.1f x %.1f cells\n",
                       charLength,
                       bodyLatY,
                       bodyLatZ);
                printf("    Projected area = %.1f cells^2 "
                       "(bbox = %.1f)\n",
                       refArea,
                       bboxArea);
                printf("    Blockage = %.1f%%, correction = %.3f "
                       "(Pope & Harper 1966)\n",
                       epsilon * 100.0f,
                       blockageFactor);
                if (fminf(bodyLatY, bodyLatZ) < 10.0f)
                    printf("    WARNING: body < 10 cells across -- Cd is "
                           "unreliable at this resolution\n");
                if (epsilon > 0.05f)
                    printf("    WARNING: blockage > 5%% -- confinement "
                           "inflates Cd\n");
                printf("    NOTE: published Ahmed body Cd ~0.3 is at "
                       "Re > 500k. Low-Re simulations give higher Cd.\n");
                cdDiagPrinted = 1;
            }

            // Exponential moving average tracks corrected Cd
            if (cdHistoryCount == 0) {
                cdEma = CdCorr;
            } else {
                cdEma = cdEmaAlpha * CdCorr + (1.0f - cdEmaAlpha) * cdEma;
            }

            int totalSteps = frameCount * lbmSubsteps;
            float tStar = (charLength > 0)
                              ? (float)totalSteps * latticeVelocity / charLength
                              : 0.0f;
            float flowThroughs =
                (lbmGrid && lbmGrid->sizeX > 0)
                    ? (float)totalSteps * latticeVelocity / lbmGrid->sizeX
                    : 0.0f;

            printf("  Drag Force: (%.4f, %.4f, %.4f),"
                   " Cd=%.3f Cd_corr=%.3f Cl=%.3f (avg=%.3f)"
                   " t*=%.3f flow-throughs=%.2f\n",
                   fx,
                   fy,
                   fz,
                   Cd,
                   CdCorr,
                   Cl,
                   cdEma,
                   tStar,
                   flowThroughs);
            printf("  Cd_pressure=%.3f Cd_friction=%.3f Cside=%.3f\n",
                   CdPressure,
                   CdFriction,
                   Cside);

            cdSamples++;
            cdSum += Cd;
            cdCorrSum += CdCorr;
            clSum += Cl;
            man.cd = Cd;
            man.cdCorr = CdCorr;
            man.cdEma = cdEma;
            man.cl = Cl;
            man.cdPressure = CdPressure;
            man.cdFriction = CdFriction;
            man.tStar = tStar;
            man.flowThroughs = flowThroughs;

            // Store Cl for Strouhal extraction
            if (clSeries) {
                if (clCount >= clCapacity) {
                    clCapacity *= 2;
                    float *tmp =
                        (float *)realloc(clSeries, clCapacity * sizeof(float));
                    if (tmp) {
                        clSeries = tmp;
                    } else {
                        clCapacity /= 2;
                    }
                }
                if (clCount < clCapacity)
                    clSeries[clCount++] = Cl;
            }

            if (conv_add(&conv, Cd)) {
                man.converged = 1;
                man.stopFrame = frameCount;
                printf("Convergence: reached at frame %d after %d samples\n",
                       frameCount,
                       conv.count);
                running = 0;
            }

            // Track Cd for convergence detection
            if (Cd > 0 && Cd < 1000) {
                cdHistory[cdHistoryCount % CD_HISTORY_SIZE] = Cd;
                cdHistoryCount++;

                if (cdHistoryCount >= CD_HISTORY_SIZE && !converged) {
                    float mean = 0;
                    for (int j = 0; j < CD_HISTORY_SIZE; j++)
                        mean += cdHistory[j];
                    mean /= CD_HISTORY_SIZE;

                    float var = 0;
                    for (int j = 0; j < CD_HISTORY_SIZE; j++) {
                        float d = cdHistory[j] - mean;
                        var += d * d;
                    }
                    float relStd =
                        sqrtf(var / CD_HISTORY_SIZE) / (mean + 1e-10f);

                    if (relStd < 0.01f) {
                        converged = 1;
                        printf("  Cd converged (mean=%.3f,"
                               " relStd=%.4f)\n",
                               mean,
                               relStd);
                        // Auto-stop in headless mode
                        if (maxFrames > 0 && !convergeOn) {
                            // Run 2 more seconds for clean video ending
                            int extra = 120;
                            if (outputFrameCount + extra < maxFrames)
                                maxFrames = outputFrameCount + extra;
                        }
                    }
                }
            }
        }

        if (maxFrames > 0 && outputFrameCount >= maxFrames) {
            printf("Render complete: %d frames\n", outputFrameCount);
            running = 0;
        }

        // Count frames even without --output so headless runs end
        if (!skipRendering && renderDuration > 0) {
            if (strlen(outputPath) > 0) {
                char framePath[512];
                snprintf(framePath,
                         sizeof(framePath),
                         "%s/frame_%05d.ppm",
                         outputPath,
                         outputFrameCount);
                saveFrameToPPM(framePath, WIDTH, HEIGHT);
            }
            outputFrameCount++;
        }

        if (opts.checkpointInterval > 0 && lbmGrid && useLBM &&
            frameCount % opts.checkpointInterval == 0 &&
            frameCount != lastCheckpointFrame) {
            TunnelState ts;
            TUNNEL_STATE(ts, cdStartFrame);
            char err[CKPT_ERR_LEN];
            if (writeCheckpoint(opts.checkpointPath,
                                lbmGrid,
                                latticeVelocity,
                                man.modelPath,
                                &ts,
                                &conv,
                                clSeries,
                                err,
                                sizeof(err)) == 0) {
                man.checkpointsWritten++;
                man.checkpointStep = lbmGrid->stepCount;
            } else {
                fprintf(stderr, "Error: checkpoint: %s\n", err);
                checkpointFailed = 1;
            }
            lastCheckpointFrame = frameCount;
        }

        stepOnce = 0;
        if (!skipRendering)
            GLContext_SwapBuffers(glCtx);
    }

    if (opts.checkpointPath[0] && lbmGrid && useLBM &&
        frameCount != lastCheckpointFrame) {
        TunnelState ts;
        TUNNEL_STATE(ts, cdStartFrame);
        char err[CKPT_ERR_LEN];
        if (writeCheckpoint(opts.checkpointPath,
                            lbmGrid,
                            latticeVelocity,
                            man.modelPath,
                            &ts,
                            &conv,
                            clSeries,
                            err,
                            sizeof(err)) == 0) {
            man.checkpointsWritten++;
            man.checkpointStep = lbmGrid->stepCount;
            printf("Checkpoint written to %s (step %d)\n",
                   opts.checkpointPath,
                   lbmGrid->stepCount);
        } else {
            fprintf(stderr, "Error: checkpoint: %s\n", err);
            checkpointFailed = 1;
        }
    }

    ConvStats convStats;
    conv_stats(&conv, &convStats);
    if (convergeOn && !conv.converged)
        printf("Convergence: not reached after %d samples (%s)\n",
               conv.count,
               conv_stop_reason(&convStats, opts.convergeTol));
    if (lbmGrid && useLBM)
        conv_print(stdout, &convStats);

    if (useLBM) {
        compute_strouhal(clSeries,
                         clCount,
                         lbmSubsteps,
                         charLength,
                         latticeVelocity,
                         &man.strouhal,
                         &man.sheddingFreq);
    }

    int exitCode = checkpointFailed ? 1 : 0;
    if (surfOn && surf.steps > 0) {
        float sY = lbmGrid->sizeY / 4.0f, sZ = lbmGrid->sizeZ / 4.0f;
        double centre[3] = {(carBounds.centerX + 4.0f) * scaleX,
                            (carBounds.centerY + 2.0f) * sY,
                            (carBounds.centerZ + 2.0f) * sZ};
        // Symmetry plane normal to the side axis
        int sideAxis = liftAxis == 2 ? 1 : 2;
        double cells[3], mesh[3], drag[3], unmapped[3];
        surface_totals(&surf, cells, mesh, drag, unmapped);
        if (surface_write(
                &surf, opts.surfacePath, latticeVelocity, sideAxis, centre) ==
            0) {
            printf("Surface written to %s: %ld steps, Fx cells %.6e mesh "
                   "%.6e drag %.6e\n",
                   opts.surfacePath,
                   surf.steps,
                   cells[0],
                   mesh[0],
                   drag[0]);
        } else {
            fprintf(stderr, "Error: could not write %s\n", opts.surfacePath);
            exitCode = 1;
        }
        man.surfaceSteps = surf.steps;
        man.surfaceWindows = surf.windows;
        man.surfaceTriangles = surf.ntri;
        man.surfaceUnmapped = surf.unowned;
        man.surfaceRhoRef = surface_reference_rho(&surf);
        for (int i = 0; i < surf.n; i++)
            man.surfaceCells += (surf.role[i] & SURF_BOUNDARY) != 0;
        memcpy(man.surfaceForceCells, cells, sizeof(cells));
        memcpy(man.surfaceForceMesh, mesh, sizeof(mesh));
        memcpy(man.surfaceForceDrag, drag, sizeof(drag));
    } else if (surfOn) {
        fprintf(stderr, "Error: no Cd samples, surface not written\n");
        exitCode = 1;
    }
    if (surfOn) {
        surface_free(&surf);
        free(surfBuf);
    }
    if (wantManifest) {
        man.wallSeconds = monotonicSeconds() - startClock;
        man.modelScale = g_modelScale;
        man.triangles = numTriangles;
        man.viscosity = lbmViscosity;
        man.tau = lbmGrid ? lbmGrid->tau : tau;
        man.latticeVelocity = latticeVelocity;
        man.reynolds = requestedRe;
        man.charLength = charLength;
        man.refArea = refArea;
        man.blockageFactor = blockageFactor;
        man.blockageRatio = epsilon;
        if (lbmGrid) {
            man.collisionOperator = cli_operator_name(collisionOperator);
            man.smagorinsky = lbmGrid->useSmagorinsky;
            man.periodicYZ = lbmGrid->periodicYZ;
            man.spongeCells = lbmGrid->spongeCells;
            man.lbmSteps = lbmGrid->stepCount;
        }
        man.frames = frameCount;
        man.outputFrames = outputFrameCount;
        man.substeps = lbmSubsteps;
        man.sampleIntervalFrames = CD_SAMPLE_INTERVAL;
        man.emaAlpha = cdEmaAlpha;
        man.cdSamples = cdSamples;
        if (cdSamples > 0) {
            man.cdMean = (float)(cdSum / cdSamples);
            man.cdCorrMean = (float)(cdCorrSum / cdSamples);
            man.clMean = (float)(clSum / cdSamples);
        }
        man.conv = convStats;
        if (manifest_write(opts.manifestPath, &man) == 0) {
            printf("Manifest written to %s\n", opts.manifestPath);
        } else {
            fprintf(stderr,
                    "Error: could not write manifest %s\n",
                    opts.manifestPath);
            exitCode = 1;
        }
    }

    printf("Cleaning up...\n");
    conv_free(&conv);
    free(particles);
    if (triangleData)
        free(triangleData);
    free(clSeries);
    free(collGrid.cellStart);
    free(collGrid.cellCount);
    free(collGrid.triIndices);
    freeModel(&carModel);
    if (vtkStatsAcc)
        VTKStats_Free(vtkStatsAcc);
    if (lbmGrid)
        LBM_Free(lbmGrid);
    if (mlModel)
        ML_Free(mlModel);
    if (srUpscaler)
        SR_Free(srUpscaler);
    glDeleteVertexArrays(1, &particleVAO);
    glDeleteBuffers(1, &particleBuffer);
    glDeleteVertexArrays(1, &trailVAO);
    glDeleteBuffers(1, &trailBuffer);
    glDeleteBuffers(1, &trailEBO);
    glDeleteVertexArrays(1, &streamlineVAO);
    glDeleteBuffers(1, &streamlineBuffer);
    glDeleteBuffers(1, &streamlineEBO);
    if (streamlineTraceShader)
        glDeleteProgram(streamlineTraceShader);
    if (trailUpdateShader)
        glDeleteProgram(trailUpdateShader);
    if (trailRenderProgram)
        glDeleteProgram(trailRenderProgram);
    if (triangleBuffer)
        glDeleteBuffers(1, &triangleBuffer);
    glDeleteProgram(particleShaderProgram);
    glDeleteProgram(computeShaderProgram);
    GLContext_Destroy(glCtx);

    printf("Cleanup complete. Exiting.\n");
    printf("Thanks for Running my project! If you liked it please consider "
           "contributing or leaving a star on GitHub!");
    if (unstableSamples > 0) {
        fprintf(stderr,
                "\nERROR: stability guard reset cells in %d Cd samples, "
                "drag is invalid\n",
                unstableSamples);
        if (exitCode == 0)
            exitCode = 4;
    }
    return exitCode;
}
