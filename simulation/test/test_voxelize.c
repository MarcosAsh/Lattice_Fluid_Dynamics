/*
 * Unit tests for the voxelizer. Pure CPU code -- no GL context needed.
 */

#define _USE_MATH_DEFINES

#include "../lib/voxelize.h"
#include "../obj-file-loader/lib/model_loader.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

/*
 * Build a watertight axis-aligned cube of half-extent h centered at the
 * origin, using 8 vertices and 12 triangles.
 */
static Model make_cube(float h) {
    Model m = {0};
    m.vertexCount = 8;
    m.faceCount = 12;
    m.vertices = (Vertex *)calloc(8, sizeof(Vertex));
    m.faces = (Face *)calloc(12, sizeof(Face));

    Vertex verts[8] = {
        {-h, -h, -h},
        {h, -h, -h},
        {h, h, -h},
        {-h, h, -h},
        {-h, -h, h},
        {h, -h, h},
        {h, h, h},
        {-h, h, h},
    };
    memcpy(m.vertices, verts, sizeof(verts));

    /* OBJ face indices are 1-based. */
    Face faces[12] = {
        {1, 2, 3},
        {1, 3, 4}, /* -Z */
        {5, 7, 6},
        {5, 8, 7}, /* +Z */
        {1, 5, 6},
        {1, 6, 2}, /* -Y */
        {4, 3, 7},
        {4, 7, 8}, /* +Y */
        {1, 4, 8},
        {1, 8, 5}, /* -X */
        {2, 6, 7},
        {2, 7, 3}, /* +X */
    };
    memcpy(m.faces, faces, sizeof(faces));
    return m;
}

/*
 * Build a thin rectangular slab that is longer in Z than in X,
 * so align_longest_x has to rotate it.
 */
static Model make_slab_z(void) {
    Model m = {0};
    m.vertexCount = 8;
    m.faceCount = 12;
    m.vertices = (Vertex *)calloc(8, sizeof(Vertex));
    m.faces = (Face *)calloc(12, sizeof(Face));

    float hx = 0.1f, hy = 0.2f, hz = 0.8f;
    Vertex verts[8] = {
        {-hx, -hy, -hz},
        {hx, -hy, -hz},
        {hx, hy, -hz},
        {-hx, hy, -hz},
        {-hx, -hy, hz},
        {hx, -hy, hz},
        {hx, hy, hz},
        {-hx, hy, hz},
    };
    memcpy(m.vertices, verts, sizeof(verts));

    Face faces[12] = {
        {1, 2, 3},
        {1, 3, 4},
        {5, 7, 6},
        {5, 8, 7},
        {1, 5, 6},
        {1, 6, 2},
        {4, 3, 7},
        {4, 7, 8},
        {1, 4, 8},
        {1, 8, 5},
        {2, 6, 7},
        {2, 7, 3},
    };
    memcpy(m.faces, faces, sizeof(faces));
    return m;
}

static void free_test_model(Model *m) {
    free(m->vertices);
    free(m->faces);
    memset(m, 0, sizeof(*m));
}

/* Test 1: a unit cube in solid mode should produce a (nearly) full grid. */
static void test_cube_solid(void) {
    printf("test_cube_solid\n");
    Model cube = make_cube(1.0f);

    VoxelGrid *g = Voxelize_FromModel(&cube, 16, 0.05f, 1, VOXELIZE_MODE_SOLID);
    CHECK(g != NULL, "voxelize returned non-null");
    if (g) {
        float frac = Voxelize_SolidFraction(g);
        CHECK(frac > 0.80f, "cube should be mostly solid");
        CHECK(frac <= 1.0f, "solid fraction <= 1");
        printf("  cube solid fraction: %.3f\n", frac);
        Voxelize_Free(g);
    }

    free_test_model(&cube);
}

/* Test 2: surface mode on a cube should produce a hollow shell. */
static void test_cube_surface(void) {
    printf("test_cube_surface\n");
    Model cube = make_cube(1.0f);

    VoxelGrid *g =
        Voxelize_FromModel(&cube, 16, 0.05f, 1, VOXELIZE_MODE_SURFACE);
    CHECK(g != NULL, "voxelize returned non-null");
    if (g) {
        float frac = Voxelize_SolidFraction(g);
        /* Shell of a 16^3 grid has maybe ~40-60% cells marked. */
        CHECK(frac > 0.20f && frac < 0.95f, "surface frac in plausible range");
        printf("  cube surface fraction: %.3f\n", frac);

        /* Center cell should be empty. */
        int R = g->resolution;
        int c = R / 2;
        uint8_t center = g->data[c + R * (c + R * c)];
        CHECK(center == 0, "surface mode leaves interior empty");
        Voxelize_Free(g);
    }

    free_test_model(&cube);
}

/* Test 3: align_longest_x on a Z-elongated slab should rotate it into X. */
static void test_align_longest_x(void) {
    printf("test_align_longest_x\n");
    Model slab = make_slab_z();
    int R = 32;

    VoxelGrid *g = Voxelize_FromModel(&slab, R, 0.05f, 1, VOXELIZE_MODE_SOLID);
    CHECK(g != NULL, "voxelize returned non-null");
    if (g) {
        /* After alignment, the slab should span more cells in X than in Z. */
        int x_min = R, x_max = -1, z_min = R, z_max = -1;
        for (int z = 0; z < R; z++) {
            for (int y = 0; y < R; y++) {
                for (int x = 0; x < R; x++) {
                    if (g->data[x + R * (y + R * z)]) {
                        if (x < x_min)
                            x_min = x;
                        if (x > x_max)
                            x_max = x;
                        if (z < z_min)
                            z_min = z;
                        if (z > z_max)
                            z_max = z;
                    }
                }
            }
        }
        int x_span = x_max - x_min;
        int z_span = z_max - z_min;
        printf("  x_span=%d z_span=%d\n", x_span, z_span);
        CHECK(x_span > z_span, "longest axis realigned to X");
        Voxelize_Free(g);
    }

    free_test_model(&slab);
}

/* Test 4: voxelization must be deterministic. */
static void test_determinism(void) {
    printf("test_determinism\n");
    Model cube = make_cube(1.0f);

    VoxelGrid *g1 =
        Voxelize_FromModel(&cube, 16, 0.05f, 1, VOXELIZE_MODE_SOLID);
    VoxelGrid *g2 =
        Voxelize_FromModel(&cube, 16, 0.05f, 1, VOXELIZE_MODE_SOLID);
    CHECK(g1 && g2, "both voxelizations succeeded");
    if (g1 && g2) {
        size_t n = 16 * 16 * 16;
        CHECK(memcmp(g1->data, g2->data, n) == 0,
              "two runs produce identical grids");
    }
    Voxelize_Free(g1);
    Voxelize_Free(g2);
    free_test_model(&cube);
}

/* Test 5: binary round-trip through Voxelize_WriteBinary. */
static void test_write_binary(void) {
    printf("test_write_binary\n");
    Model cube = make_cube(1.0f);
    VoxelGrid *g = Voxelize_FromModel(&cube, 8, 0.05f, 1, VOXELIZE_MODE_SOLID);
    CHECK(g != NULL, "voxelize ok");

    const char *path = "voxelize_test_tmp.voxbin";
    int rc = Voxelize_WriteBinary(g, path);
    CHECK(rc == 0, "write binary returns 0");

    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "file exists");
    if (f) {
        char magic[4];
        uint32_t version = 0, res = 0;
        size_t n_read = fread(magic, 1, 4, f);
        CHECK(n_read == 4 && magic[0] == 'V' && magic[1] == 'O' &&
                  magic[2] == 'X' && magic[3] == 'B',
              "magic header");
        n_read = fread(&version, sizeof(uint32_t), 1, f);
        CHECK(n_read == 1 && version == 1, "version == 1");
        n_read = fread(&res, sizeof(uint32_t), 1, f);
        CHECK(n_read == 1 && res == 8, "resolution == 8");

        size_t expected = 8 * 8 * 8;
        uint8_t *buf = (uint8_t *)malloc(expected);
        size_t got = fread(buf, 1, expected, f);
        CHECK(got == expected, "read full voxel payload");
        CHECK(memcmp(buf, g->data, expected) == 0, "payload round-trips");
        free(buf);
        fclose(f);
        remove(path);
    }

    Voxelize_Free(g);
    free_test_model(&cube);
}

/* Write `body` to `path`; returns 0 on success. */
static int write_text_file(const char *path, const char *body) {
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    fputs(body, f);
    fclose(f);
    return 0;
}

#define TETRA_VERTS "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 0 1\n"

/* Test 6: negative (relative) face indices resolve like absolute ones. */
static void test_obj_negative_indices(void) {
    printf("test_obj_negative_indices\n");
    const char *abs_path = "voxelize_test_abs.obj";
    const char *rel_path = "voxelize_test_rel.obj";
    const char *abs_obj = TETRA_VERTS "f 1 2 3\nf 1 2 4\nf 2 3 4\nf 1 3 4\n";
    const char *rel_obj =
        TETRA_VERTS "f -4 -3 -2\nf -4 -3 -1\nf -3 -2 -1\nf -4 -2 -1\n";
    CHECK(write_text_file(abs_path, abs_obj) == 0, "wrote absolute-index OBJ");
    CHECK(write_text_file(rel_path, rel_obj) == 0, "wrote relative-index OBJ");

    Model a = loadOBJ(abs_path);
    Model r = loadOBJ(rel_path);
    CHECK(a.faceCount == 4 && r.faceCount == 4, "both meshes load 4 faces");
    int same_faces = a.faceCount == r.faceCount;
    for (int i = 0; same_faces && i < a.faceCount; i++) {
        same_faces = a.faces[i].v1 == r.faces[i].v1 &&
                     a.faces[i].v2 == r.faces[i].v2 &&
                     a.faces[i].v3 == r.faces[i].v3;
    }
    CHECK(same_faces, "relative indices resolve to the absolute ones");

    VoxelGrid *ga = Voxelize_FromModel(&a, 16, 0.05f, 1, VOXELIZE_MODE_SOLID);
    VoxelGrid *gr = Voxelize_FromModel(&r, 16, 0.05f, 1, VOXELIZE_MODE_SOLID);
    CHECK(ga && gr, "both meshes voxelize");
    if (ga && gr) {
        CHECK(memcmp(ga->data, gr->data, 16 * 16 * 16) == 0,
              "relative and absolute meshes give the same grid");
    }
    Voxelize_Free(ga);
    Voxelize_Free(gr);
    freeModel(&a);
    freeModel(&r);
    remove(abs_path);
    remove(rel_path);
}

/* Test 7: an index of 0 or one past the vertices read so far is rejected. */
static void test_obj_bad_indices(void) {
    printf("test_obj_bad_indices\n");
    const char *path = "voxelize_test_bad.obj";
    const char *bad_faces[] = {"f 0 1 2\n", "f 1 2 5\n", "f -5 -1 -2\n"};
    for (size_t i = 0; i < sizeof(bad_faces) / sizeof(bad_faces[0]); i++) {
        char body[256];
        snprintf(body, sizeof(body), TETRA_VERTS "%s", bad_faces[i]);
        CHECK(write_text_file(path, body) == 0, "wrote bad-index OBJ");
        Model m = loadOBJ(path);
        CHECK(m.faces == NULL && m.faceCount == 0, "bad index rejects mesh");
        freeModel(&m);
    }
    remove(path);
}

static int write_fan_obj(const char *path, int vertices) {
    FILE *file = fopen(path, "w");
    if (!file)
        return -1;
    for (int i = 0; i < vertices; i++) {
        double angle = 2 * M_PI * i / vertices;
        fprintf(file, "v %.6f %.6f 0\n", cos(angle), sin(angle));
    }
    fputs("f", file);
    // A legal face line longer than 1024 bytes, with no final newline.
    for (int i = 1; i <= vertices; i++)
        fprintf(file, "                    %d", i);
    return fclose(file);
}

static void test_obj_long_face_line(void) {
    const char *path = "voxelize_test_long_face.obj";
    CHECK(write_fan_obj(path, 60) == 0, "wrote long-face OBJ");
    Model model = loadOBJ(path);
    CHECK(model.faceCount == 58,
          "the full 60-vertex face produces 58 triangles");
    if (model.faceCount == 58) {
        Face last = model.faces[57];
        CHECK(last.v1 == 1 && last.v2 == 59 && last.v3 == 60,
              "the last triangle keeps the vertices past the old line limit");
    }
    freeModel(&model);
    remove(path);
}

static void test_obj_rejects_faces_over_limit(void) {
    const char *path = "voxelize_test_large_face.obj";
    CHECK(write_fan_obj(path, 65) == 0, "wrote 65-vertex face");
    Model model = loadOBJ(path);
    CHECK(model.vertices == NULL && model.faces == NULL && model.faceCount == 0,
          "reject too many face vertices without returning a partial mesh");
    freeModel(&model);
    remove(path);
}

// A NUL byte in a line must not swallow the line after it.
static void test_obj_nul_in_line(void) {
    const char *path = "voxelize_test_nul.obj";
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL, "wrote OBJ with a NUL byte");
    if (!file)
        return;
    fputs("v 0 0 0\nv 1 0 0\nv 0 1 0\n", file);
    fwrite("#a\0b\n", 1, 5, file);
    fputs("f 1 2 3\n", file);
    fclose(file);
    Model model = loadOBJ(path);
    CHECK(model.faceCount == 1, "the face after a NUL byte is loaded");
    freeModel(&model);
    remove(path);
}

// Load a triangle whose face comes after a comment line of the given length.
static Model load_with_line(const char *path, int bytes) {
    FILE *file = fopen(path, "wb");
    if (!file)
        return (Model){0};
    fputs("v 0 0 0\nv 1 0 0\nv 0 1 0\n#", file);
    for (int i = 2; i < bytes; i++)
        fputc('x', file);
    fputs("\nf 1 2 3\n", file);
    fclose(file);
    Model model = loadOBJ(path);
    remove(path);
    return model;
}

static void test_obj_line_limit(void) {
    const char *path = "voxelize_test_long_line.obj";
    Model model = load_with_line(path, 1 << 20);
    CHECK(model.faceCount == 1, "a 1 MiB line is loaded");
    freeModel(&model);
    model = load_with_line(path, (1 << 20) + 1);
    CHECK(model.vertices == NULL && model.faces == NULL && model.faceCount == 0,
          "reject a longer line without returning a partial mesh");
    freeModel(&model);
}

static void test_obj_rejects_form_feed(void) {
    const char *path = "voxelize_test_ff.obj";
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL, "wrote OBJ with a form feed");
    if (!file)
        return;
    fputs("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 \f 2 3\n", file);
    fclose(file);
    Model model = loadOBJ(path);
    CHECK(model.faces == NULL && model.faceCount == 0,
          "a form feed is not read as the index after it");
    freeModel(&model);
    remove(path);
}

int main(void) {
    printf("voxelize unit tests\n");
    test_cube_solid();
    test_cube_surface();
    test_align_longest_x();
    test_determinism();
    test_write_binary();
    test_obj_negative_indices();
    test_obj_bad_indices();
    test_obj_long_face_line();
    test_obj_rejects_faces_over_limit();
    test_obj_nul_in_line();
    test_obj_line_limit();
    test_obj_rejects_form_feed();

    printf("%d/%d checks passed\n", tests_run - tests_failed, tests_run);
    return tests_failed == 0 ? 0 : 1;
}
