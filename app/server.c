// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026-present Steven Baumann
// https://github.com/SBNovaScript/nasm-learn-complex

/*
 * app/server.c — Minimal HTTP server for live MNIST inference
 *
 * Links directly with NASM-assembled neural network objects
 * (forward_sigmoid, forward_linear, softmax, etc.) for
 * zero-overhead inference. No framework dependencies.
 *
 * Routes:
 *   GET /          → serves app/index.html
 *   POST /predict  → receives 784 raw bytes, returns JSON probabilities
 *
 * Build: see app/Makefile
 * Usage: ./build/server [port] [weights_path] [html_path]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <signal.h>

/* NASM function declarations (SysV AMD64 ABI) */
extern void forward_sigmoid(double *input, double *weights, double *biases,
                            double *output, long in_count, long out_count);
extern void forward_linear(double *input, double *weights, double *biases,
                           double *output, long in_count, long out_count);
extern void softmax(double *input, double *output, long count);

/* Network dimensions — must match include/constants.inc */
#define INPUT_SIZE  784
#define HIDDEN_SIZE 32
#define OUTPUT_SIZE 10

/* Weight storage */
static double w_hidden[INPUT_SIZE * HIDDEN_SIZE];
static double b_hidden[HIDDEN_SIZE];
static double w_output[HIDDEN_SIZE * OUTPUT_SIZE];
static double b_output[OUTPUT_SIZE];

/* Inference scratch buffers */
static double input_buf[INPUT_SIZE];
static double hidden_out[HIDDEN_SIZE];
static double raw_output[OUTPUT_SIZE];
static double softmax_out[OUTPUT_SIZE];

/* HTML content loaded from file */
static char *html_content;
static size_t html_size;

static int load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen weights"); return -1; }

    size_t n = 0;
    n += fread(w_hidden, sizeof(double), INPUT_SIZE * HIDDEN_SIZE, f);
    n += fread(b_hidden, sizeof(double), HIDDEN_SIZE, f);
    n += fread(w_output, sizeof(double), HIDDEN_SIZE * OUTPUT_SIZE, f);
    n += fread(b_output, sizeof(double), OUTPUT_SIZE, f);
    fclose(f);

    size_t expected = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE +
                      HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE;
    if (n != expected) {
        fprintf(stderr, "Weight file incomplete: got %zu, expected %zu doubles\n",
                n, expected);
        return -1;
    }
    return 0;
}

static int load_html(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen html"); return -1; }
    fseek(f, 0, SEEK_END);
    html_size = (size_t)ftell(f);
    rewind(f);
    html_content = malloc(html_size);
    if (!html_content) { fclose(f); return -1; }
    if (fread(html_content, 1, html_size, f) != html_size) {
        fclose(f); free(html_content); return -1;
    }
    fclose(f);
    return 0;
}

/* Run full forward pass: pixels → probabilities */
static void infer(double *pixels, double *probs) {
    forward_sigmoid(pixels, w_hidden, b_hidden, hidden_out,
                    INPUT_SIZE, HIDDEN_SIZE);
    forward_linear(hidden_out, w_output, b_output, raw_output,
                   HIDDEN_SIZE, OUTPUT_SIZE);
    softmax(raw_output, probs, OUTPUT_SIZE);
}

static int read_exact(int fd, char *buf, size_t n) {
    size_t total = 0;
    while (total < n) {
        ssize_t r = read(fd, buf + total, n - total);
        if (r <= 0) return -1;
        total += (size_t)r;
    }
    return 0;
}

static void send_all(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, data + sent, len - sent);
        if (n <= 0) return;
        sent += (size_t)n;
    }
}

static void send_response(int fd, const char *status, const char *ctype,
                           const char *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "\r\n", status, ctype, body_len);
    if (hlen < 0 || (size_t)hlen >= sizeof(hdr)) return;
    send_all(fd, hdr, (size_t)hlen);
    if (body_len > 0) send_all(fd, body, body_len);
}

static void handle_predict(int fd, char *req, ssize_t reqlen) {
    /* Find Content-Length */
    char *cl = strstr(req, "Content-Length:");
    if (!cl) cl = strstr(req, "content-length:");
    if (!cl) {
        send_response(fd, "400 Bad Request", "text/plain",
                      "Missing Content-Length", 22);
        return;
    }
    int content_len = atoi(cl + 15);

    if (content_len != INPUT_SIZE) {
        char err[80];
        int elen = snprintf(err, sizeof(err),
                            "Expected %d bytes, got %d", INPUT_SIZE, content_len);
        if (elen < 0 || (size_t)elen >= sizeof(err)) return;
        send_response(fd, "400 Bad Request", "text/plain", err, (size_t)elen);
        return;
    }

    /* Find body after \r\n\r\n */
    char *body = strstr(req, "\r\n\r\n");
    if (!body) return;
    body += 4;

    size_t have = (size_t)(reqlen - (body - req));
    unsigned char pixels[INPUT_SIZE];

    if (have >= INPUT_SIZE) {
        memcpy(pixels, body, INPUT_SIZE);
    } else {
        memcpy(pixels, body, have);
        if (read_exact(fd, (char *)pixels + have, INPUT_SIZE - have) < 0)
            return;
    }

    /* Normalize [0,255] → [0.0, 1.0] */
    for (int i = 0; i < INPUT_SIZE; i++)
        input_buf[i] = pixels[i] / 255.0;

    /* Run NASM forward pass */
    infer(input_buf, softmax_out);

    /* JSON response */
    char json[512];
    int jlen = snprintf(json, sizeof(json),
        "{\"probs\":[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]}",
        softmax_out[0], softmax_out[1], softmax_out[2], softmax_out[3],
        softmax_out[4], softmax_out[5], softmax_out[6], softmax_out[7],
        softmax_out[8], softmax_out[9]);
    if (jlen < 0 || (size_t)jlen >= sizeof(json)) return;
    send_response(fd, "200 OK", "application/json", json, (size_t)jlen);
}

static void handle_client(int fd) {
    char req[8192];
    ssize_t n = read(fd, req, sizeof(req) - 1);
    if (n <= 0) { close(fd); return; }
    req[n] = '\0';

    char method[16], path[256];
    if (sscanf(req, "%15s %255s", method, path) != 2) {
        close(fd);
        return;
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        send_response(fd, "200 OK", "text/html", html_content, html_size);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/predict") == 0) {
        handle_predict(fd, req, n);
    } else if (strcmp(method, "OPTIONS") == 0) {
        char hdr[256];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Connection: close\r\n\r\n");
        if (hlen > 0 && (size_t)hlen < sizeof(hdr))
            send_all(fd, hdr, (size_t)hlen);
    } else {
        send_response(fd, "404 Not Found", "text/plain", "Not Found", 9);
    }

    close(fd);
}

int main(int argc, char *argv[]) {
    int port = 8080;
    const char *weights_path = "data/weights.bin";
    const char *html_path = "app/index.html";

    if (argc > 1) port = atoi(argv[1]);
    if (argc > 2) weights_path = argv[2];
    if (argc > 3) html_path = argv[3];

    printf("Loading weights from %s...\n", weights_path);
    if (load_weights(weights_path) < 0) return 1;
    printf("Loaded %d parameters\n",
           INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE +
           HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE);

    printf("Loading HTML from %s...\n", html_path);
    if (load_html(html_path) < 0) return 1;

    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port = htons((uint16_t)port),
        .sin_addr.s_addr = INADDR_ANY
    };

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind"); close(srv); return 1;
    }
    if (listen(srv, 16) < 0) {
        perror("listen"); close(srv); return 1;
    }

    printf("\n  http://localhost:%d\n\n", port);
    printf("Draw a digit and watch predictions update live.\n");
    printf("Press Ctrl+C to stop.\n\n");

    while (1) {
        int client = accept(srv, NULL, NULL);
        if (client < 0) continue;
        handle_client(client);
    }
}
