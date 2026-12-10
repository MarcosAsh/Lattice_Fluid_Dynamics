#include "../lib/model_loader.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Largest polygon we fan-triangulate; ample for any real OBJ face.
#define MAX_FACE_VERTS 64

// Longest line we accept; keeps a binary file given by mistake cheap.
#define MAX_LINE_BYTES (1 << 20)

// Read one whole line into reusable storage, including a final line with no
// newline. Returns 1 for a line, 0 for EOF, -1 for read/allocation errors
// and -2 for a line over MAX_LINE_BYTES.
static int readObjLine(FILE *file, char **line, size_t *capacity) {
    size_t length = 0;
    int c;
    // strlen would stop at a NUL byte inside the line, so count with getc.
    while ((c = getc(file)) != EOF) {
        if (length == MAX_LINE_BYTES)
            return -2;
        if (length + 2 > *capacity) {
            size_t grown = *capacity ? *capacity * 2 : 256;
            char *next = realloc(*line, grown);
            if (!next)
                return -1;
            *line = next;
            *capacity = grown;
        }
        (*line)[length++] = (char)c;
        if (c == '\n')
            break;
    }
    if (ferror(file))
        return -1;
    if (length == 0)
        return 0;
    (*line)[length] = '\0';
    return 1;
}

// Report a negative readObjLine status for the line after lineNumber.
static void reportReadError(const char *filePath, int lineNumber, int status) {
    fprintf(stderr,
            "Error: %s:%d: %s\n",
            filePath,
            lineNumber + 1,
            status == -2 ? "line too long" : "could not read line");
}

// Number of whitespace-separated vertex tokens on a face line (after 'f').
static int countFaceVerts(const char *line) {
    const char *p = line + 1; // skip the leading 'f'
    int n = 0;
    while (*p) {
        while (*p == ' ' || *p == '\t')
            p++;
        if (*p == '\0' || *p == '\n' || *p == '\r')
            break;
        if (++n > MAX_FACE_VERTS)
            break;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            p++;
        }
    }
    return n;
}

// Count exact allocations before loading. A polygon of k vertices needs k-2
// triangles, but faces past the supported limit must not be loaded partially.
static int countMesh(FILE *file,
                     const char *filePath,
                     char **line,
                     size_t *capacity,
                     int *vertexCount,
                     int *triangleCount) {
    int status, lineNumber = 0;
    while ((status = readObjLine(file, line, capacity)) > 0) {
        lineNumber++;
        if ((*line)[0] == 'v' && (*line)[1] == ' ') {
            (*vertexCount)++;
        } else if ((*line)[0] == 'f' && (*line)[1] == ' ') {
            int nv = countFaceVerts(*line);
            if (nv > MAX_FACE_VERTS) {
                fprintf(stderr,
                        "Error: %s:%d: face has more than %d vertices\n",
                        filePath,
                        lineNumber,
                        MAX_FACE_VERTS);
                return 0;
            }
            if (nv >= 3)
                *triangleCount += nv - 2;
        }
    }
    if (status < 0) {
        reportReadError(filePath, lineNumber, status);
        return 0;
    }
    return 1;
}

// Parse a single vertex index from OBJ face format and resolve it to a
// 1-based absolute index.
// Handles: "v", "v/vt", "v/vt/vn", "v//vn"
// A negative index counts back from the last vertex read so far (-1 is the
// most recent one), as written by Blender and several CAD exporters.
// Returns 1 on success, 0 if the index is missing, 0, or out of range.
static int parseVertexIndex(const char *token, int verticesSoFar, int *out) {
    int v = 0;
    // The token runs on into the rest of the line, so keep sscanf from
    // skipping a \f or \v into the next index.
    if (isspace((unsigned char)*token))
        return 0;
    if (sscanf(token, "%d", &v) != 1) // Just get the first number
        return 0;
    if (v < 0)
        v = verticesSoFar + v + 1;
    if (v < 1 || v > verticesSoFar)
        return 0;
    *out = v;
    return 1;
}

Model loadOBJ(const char *filePath) {
    Model model = {0};

    FILE *file = fopen(filePath, "r");
    if (!file) {
        fprintf(stderr, "Error: Could not open file %s\n", filePath);
        return model;
    }

    char *line = NULL;
    size_t capacity = 0;
    int vertexCount = 0, triangleCount = 0;
    if (!countMesh(
            file, filePath, &line, &capacity, &vertexCount, &triangleCount))
        goto fail;
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "Error: Could not rewind file %s\n", filePath);
        goto fail;
    }

    printf("File contains %d vertices and %d triangles.\n",
           vertexCount,
           triangleCount);

    model.vertices = (Vertex *)malloc(vertexCount * sizeof(Vertex));
    model.faces = (Face *)malloc(triangleCount * sizeof(Face));

    if ((vertexCount > 0 && !model.vertices) ||
        (triangleCount > 0 && !model.faces)) {
        fprintf(stderr, "Error: Out of memory!\n");
        goto fail;
    }

    int vertexIndex = 0, faceIndex = 0, lineNumber = 0, status;
    while ((status = readObjLine(file, &line, &capacity)) > 0) {
        lineNumber++;
        if (line[0] == 'v' && line[1] == ' ') {
            // Parse vertex (guarded like the face write below).
            if (vertexIndex < vertexCount) {
                sscanf(line,
                       "v %f %f %f",
                       &model.vertices[vertexIndex].x,
                       &model.vertices[vertexIndex].y,
                       &model.vertices[vertexIndex].z);
                vertexIndex++;
            }
        } else if (line[0] == 'f' && line[1] == ' ') {
            // Parse face. Handles f v, f v/vt, f v/vt/vn, and f v//vn, with
            // up to MAX_FACE_VERTS vertices. Polygons are fan-triangulated
            // (v0, vk, vk+1); the previous loader kept only each face's
            // first triangle, silently dropping half of every quad.
            int idx[MAX_FACE_VERTS];
            int nv = 0;

            char *ptr = line + 1; // skip 'f'
            while (*ptr) {
                while (*ptr == ' ' || *ptr == '\t')
                    ptr++;
                if (*ptr == '\0' || *ptr == '\n' || *ptr == '\r')
                    break;

                if (nv == MAX_FACE_VERTS) {
                    fprintf(stderr,
                            "Error: %s:%d: face has more than %d vertices\n",
                            filePath,
                            lineNumber,
                            MAX_FACE_VERTS);
                    goto fail;
                }
                const char *token = ptr;
                while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n' &&
                       *ptr != '\r')
                    ptr++;
                if (!parseVertexIndex(token, vertexIndex, &idx[nv])) {
                    fprintf(stderr,
                            "Error: %s:%d: invalid vertex index '%.*s' "
                            "(%d vertices defined so far)\n",
                            filePath,
                            lineNumber,
                            ptr - token > 63 ? 63 : (int)(ptr - token),
                            token,
                            vertexIndex);
                    goto fail;
                }
                nv++;
            }

            for (int k = 1; k + 1 < nv && faceIndex < triangleCount; k++) {
                model.faces[faceIndex].v1 = idx[0];
                model.faces[faceIndex].v2 = idx[k];
                model.faces[faceIndex].v3 = idx[k + 1];
                faceIndex++;
            }
        }
    }

    if (status < 0) {
        reportReadError(filePath, lineNumber, status);
        goto fail;
    }

    free(line);
    fclose(file);

    model.vertexCount = vertexIndex;
    model.faceCount = faceIndex;

    printf("Successfully loaded model with %d vertices and %d triangles.\n",
           vertexIndex,
           faceIndex);

    return model;

fail:
    fclose(file);
    free(line);
    freeModel(&model);
    return model;
}

void freeModel(Model *model) {
    free(model->vertices);
    free(model->faces);
    model->vertices = NULL;
    model->faces = NULL;
    model->vertexCount = 0;
    model->faceCount = 0;
}
